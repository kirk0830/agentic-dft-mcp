"""非默认算符表达式的 numpy 参考组合（``compose_hpsi``；ADR-0046 D2）。

**为什么单独一个模块**：这是本层唯一的数值组合（不是物理公式的新实现——逐项复用
:mod:`adm.scf.hamiltonian` 的参考核，只读），把它与表达式**状态/编辑**（``OperatorExpression``）
和 **act 分派**（``ExpressionOps``）分开，尺寸门（ADR-0028 §1，500 代码行）与阅读边界都更清楚。

口径（与默认快路径的同名物理量一致，差别只在浮点结合序与 FFT 往返次数）：

- 动能（``kinetic``）：G 空间对角乘 ``|G+k|²/2 · ψ``，无 FFT；重复项 = 该项倍数；
- 势项（``vloc``/``vh``/``vxc``）：每项各自升到 G 空间（``vxc`` 由实空间 ``vxc_grid`` 经
  ``fft_grid_to_g``），按**项序左结合**求和后**单次** scatter→IFFT→乘→FFT→gather；
- KB（``kb``）：矩阵自由 GEMV 三明治 ``P·(C·(P†ψ))/Ω``，逐物种 Dij 分块施加（25f-4 块契约，
  ``P·Σ_κ(D_κ·becp_κ)/Ω``），重复项 = 该项倍数；
- 三组按**首次出现的项序**累加（只影响浮点结合序，差异 ≪ 1e-12）。

操作数经 session 的既有读路径取（threads 视图 / gpu 快照 / mpi 归并），布局桥把驻留行序
（density 实/倒空间、wave 球内）翻成 numpy C-order 全网格——与 :mod:`adm.session._layout`
同一口径，禁在这里二次推导行序。

**计量**（wave-9/20d）：组耗时经 :func:`adm.session._metering.stopwatch` 归到该项名（``share="group"``：
组内共享一次算符作用，组内求和会重复计）。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from adm.scf.hamiltonian import hpsi_kb_blocks, hpsi_kinetic, hpsi_potential
from adm.scf.planewave import fft_grid_to_g

from . import _metering
from ._kb_blocks import kb_c_block_layout
from ._layout import density_g_rows, density_rows, scatter_rows, wave_rows

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

__all__ = ["POTENTIAL_KINDS", "compose_hpsi"]

#: 势项 kind：G 空间左结合求和后**单次** FFT 往返（默认表达的融合快路径正是这三项合一）。
POTENTIAL_KINDS: tuple[str, ...] = ("vloc", "vh", "vxc")

#: kind → 加法组（同组在一次 act 里只做一次算符作用：三势共享一次 FFT 往返）。
_GROUP_OF: dict[str, str] = {
    "kinetic": "kinetic",
    "vloc": "potential",
    "vh": "potential",
    "vxc": "potential",
    "kb": "kb",
}


def compose_hpsi(
    session: object,
    ik: int,
    coefficients: NDArray[np.complex128],
    kinds: Sequence[str],
    names: Sequence[str] | None = None,
) -> NDArray[np.complex128]:
    """按表达式项序组合内置项（非默认 act；复用 ``adm.scf.hamiltonian`` 参考核，只读）。

    ``names`` 与 ``kinds`` **逐位对应**（项名，供逐项 act 计量归因；缺省用 kind 当名）。
    """
    order = tuple(str(kind) for kind in kinds)
    labels = tuple(str(name) for name in names) if names else order
    batch = np.asarray(coefficients, dtype=np.complex128)
    grid_shape = (int(session.ngrid_x), int(session.ngrid_y), int(session.ngrid_z))
    npt = grid_shape[0] * grid_shape[1] * grid_shape[2]
    sphere_index = wave_rows(session, int(ik))
    begin, end = _metering.stopwatch(session)

    terms: dict[str, np.ndarray] = {}
    kinetic_count = order.count("kinetic")
    if kinetic_count:
        begin(_group_names(labels, order, ("kinetic",)))
        kinetic_term = np.asarray(hpsi_kinetic(batch, session.kinetic(ik)), dtype=np.complex128)
        terms["kinetic"] = kinetic_term * kinetic_count if kinetic_count > 1 else kinetic_term
        end()

    potential_items = [kind for kind in order if kind in POTENTIAL_KINDS]
    if potential_items:
        begin(_group_names(labels, order, POTENTIAL_KINDS))
        total_g: np.ndarray | None = None
        for kind in potential_items:
            values = _potential_g(session, kind, grid_shape, npt)
            total_g = values if total_g is None else total_g + values
        terms["potential"] = np.asarray(
            hpsi_potential(batch, total_g, sphere_index, grid_shape), dtype=np.complex128
        )
        end()

    kb_count = order.count("kb")
    if kb_count:
        begin(_group_names(labels, order, ("kb",)))
        blocks, offsets = kb_c_block_layout(session)
        kb_term = np.asarray(
            hpsi_kb_blocks(batch, session.kb_p(ik), blocks, offsets, float(session.volume)),
            dtype=np.complex128,
        )
        terms["kb"] = kb_term * kb_count if kb_count > 1 else kb_term
        end()

    result: np.ndarray | None = None
    seen: set[str] = set()
    for kind in order:
        group = _GROUP_OF[kind]
        if group in seen:
            continue
        seen.add(group)
        term = terms[group]
        result = term.copy() if result is None else result + term
    if result is None:  # pragma: no cover - OperatorExpression.remove 已禁止删到空
        raise ValueError("表达式为空：没有任何算符项可作用（要回默认请 op='reset'）")
    return result


def _group_names(
    labels: Sequence[str], order: Sequence[str], kinds: Sequence[str]
) -> list[str]:
    """该加法组的项名（组内共享一次算符作用；计量归因用）。"""
    return [label for label, kind in zip(labels, order) if kind in kinds]


def _potential_g(
    session: object,
    kind: str,
    grid_shape: tuple[int, int, int],
    npt: int,
) -> NDArray[np.complex128]:
    """单项势 → C-order 全网格 G 空间系数（density 行序桥 + ``fft_grid_to_g`` 归一化）。"""
    if kind == "vxc":
        # vxc 驻留在实空间（density 实空间行序）：先 scatter 到 C-order，再 fftn/npt 升到 G 空间。
        real_values = scatter_rows(
            np.asarray(session.vxc_grid(), dtype=np.float64), density_rows(session), npt
        )
        return np.asarray(fft_grid_to_g(real_values, grid_shape), dtype=np.complex128)
    source = session.vloc_g() if kind == "vloc" else session.vh_g()
    values = scatter_rows(
        np.asarray(source, dtype=np.complex128), density_g_rows(session), npt
    )
    return np.asarray(values, dtype=np.complex128)
