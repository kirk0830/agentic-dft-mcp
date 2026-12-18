"""非默认算符表达式的 numpy 参考组合（``compose_hpsi``；ADR-0046 D2；ADR-0060 D1/D11）。

**为什么单独一个模块**：这是本层唯一的**组合编排**（不是物理公式的新实现——逐项 act 复用
:mod:`adm.scf.hamiltonian` 的参考核，只读；种类契约与 act 动作在 :mod:`adm.session._expression_kinds`
注册表），把它与表达式**状态/编辑**（``OperatorExpression``）和 **act 分派**（``ExpressionOps``）
分开，尺寸门（ADR-0028 §1，500 代码行）与阅读边界都更清楚。

**查表组合**（ADR-0060 D11）：``compose_hpsi`` 不再认识具体 kind 名——每个 kind 的加法组
（``group``）与组级 ``combine`` 从注册表（:func:`kind_contract` / :func:`kind_combine`）查得，
单项 ``act`` 按 (kind, strategy) 经 :func:`resolve_strategy` / 策略表查得（省略 strategy ⇒
canonical，声明缺省非启发式）；同组的项只做一次算符作用（组内项序左结合求和 / 倍数积分），
组间按**首次出现的项序**累加。``strategies`` 与 ``kinds`` 逐位对应（缺省全 canonical），
数值口径逐位不变。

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

from . import _metering
from ._expression_kinds import POTENTIAL_KINDS, kind_combine, kind_contract, resolve_strategy
from ._layout import wave_rows

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

__all__ = ["POTENTIAL_KINDS", "compose_hpsi"]


def compose_hpsi(
    session: object,
    ik: int,
    coefficients: NDArray[np.complex128],
    kinds: Sequence[str],
    names: Sequence[str] | None = None,
    strategies: Sequence[str | None] | None = None,
) -> NDArray[np.complex128]:
    """按表达式项序组合内置项（非默认 act；复用 ``adm.scf.hamiltonian`` 参考核，只读）。

    ``names`` / ``strategies`` 与 ``kinds`` **逐位对应**（项名供计量归因；策略缺省全 canonical）。
    分派全查注册表（:mod:`adm.session._expression_kinds`）：按 ``group`` 分组、组级 ``combine``、
    单项按 (kind, strategy) 查 ``act``；本函数不含任何具体 kind 名。
    """
    order = tuple(str(kind) for kind in kinds)
    labels = tuple(str(name) for name in names) if names else order
    if strategies is None:
        raw_strategies: tuple[str | None, ...] = (None,) * len(order)
    else:
        raw_strategies = tuple(strategies)
        if len(raw_strategies) != len(order):
            raise ValueError(
                f"compose_hpsi 的 strategies 长度 {len(raw_strategies)} 与 kinds 长度 "
                f"{len(order)} 不逐位对应"
            )
    resolved = tuple(
        resolve_strategy(kind, strategy) for kind, strategy in zip(order, raw_strategies)
    )
    batch = np.asarray(coefficients, dtype=np.complex128)
    grid_shape = (int(session.ngrid_x), int(session.ngrid_y), int(session.ngrid_z))  # type: ignore[attr-defined]
    npt = grid_shape[0] * grid_shape[1] * grid_shape[2]
    sphere_index = wave_rows(session, int(ik))  # type: ignore[arg-type]
    begin, end = _metering.stopwatch(session)

    groups = tuple(str(kind_contract(kind)["group"]) for kind in order)
    group_order = tuple(dict.fromkeys(groups))
    terms: dict[str, np.ndarray] = {}
    for group in group_order:
        members = tuple(kind for kind, member in zip(order, groups) if member == group)
        member_strategies = tuple(
            strategy for kind, strategy, member in zip(order, resolved, groups) if member == group
        )
        member_labels = [label for label, member in zip(labels, groups) if member == group]
        combine = kind_combine(members[0])
        begin(member_labels)
        terms[group] = combine(
            session, int(ik), batch, members, member_strategies, grid_shape, npt, sphere_index
        )
        end()

    result: np.ndarray | None = None
    for group in group_order:
        term = terms[group]
        result = term.copy() if result is None else result + term
    if result is None:  # pragma: no cover - OperatorExpression.remove 已禁止删到空
        raise ValueError("表达式为空：没有任何算符项可作用（要回默认请 op='reset'）")
    return result
