"""小盒策略（``box_uniform`` / ``box_spherical``）与 ``vloc_sr`` / ``vloc_lr`` 的 act（wave-21/E4）。

**为什么单独一个模块**：:mod:`adm.session._expression_kinds` 已贴 ADR-0028 的 500 代码行硬门，
新 kind/策略的**数值 act 实现**放这里（注册表只引用函数，不承载实现）：

- :func:`kb_box_uniform` / :func:`kb_box_spherical` —— ``kb`` 种的两条小盒策略：薄委托
  :func:`adm.scf.hamiltonian.hpsi_kb_uniform` / ``hpsi_kb_spherical``（W1 盒求积核 + E3 驻留盒
  几何槽 + W3 球格点 setup），本层只做阶段 A 边界守卫与 ``kb`` 组操作数取用。
- :func:`vloc_sr_box` / :func:`vloc_lr_reciprocal` —— 范围分离 vloc 的两个 kind：
  ``vloc_sr`` = ``V_sr(r)·ψ(r)`` 的驻留盒实空间乘（复用 :func:`adm.scf.atom_box._atom_box_local_multiply`
  物理路径，mask 取驻留 ``box_mask`` 槽——Wang mask ``η`` 由 ``allocate_boxes`` 几何声明给定）；
  ``vloc_lr`` = 长程平滑部分 ``V_lr(G) = V_loc(G) − FFT[V_loc(r)·m(r)]``（消费既有倒空间 vloc
  驻留 ``vloc_g`` 与势组单次 FFT 往返）。两者之和逐点恒等 ``V_loc``（网格口径），连同既有
  ``kinetic``/``vh``/``vxc``/``kb`` 项表达范围分离局域势——取代旧单函数路线
  （wave-18 D1 旧范围分离单函数路线，wave-21/E4 已删除；机制 G 取代）。

**阶段 A 边界**（ADR-0062 K3；分支闭合，每支显式拒绝）：小盒路线限**正交胞 + Γ 点**
（``nk == 1`` 且 ``ik == 0``）。非 Γ 点或非正交胞 ⇒ ``ValueError`` 并指路非小盒路线
（``kb`` 的 ``strategy='reciprocal'`` / ``kind='vloc'`` 的倒空间 canonical）；GPU 轨由策略
``tracks`` 支持集在 add 边界显式拒绝（禁静默降级），act 侧 ``box_*`` 访问器再兜一层
``NotImplementedError``。

**数据面**（ADR-0056 §9）：act 期不重建任何几何（mix 消费 E3 驻留槽的零拷贝视图 / mpi 快照），
不重下推；``vloc_sr``/``vloc_lr`` 只对驻留 ``vloc_g`` 与 ``box_mask`` 做读。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from adm.scf.planewave import fft_g_to_grid, fft_grid_to_g

from ._kb_blocks import kb_c_block_layout
from ._layout import density_g_rows, scatter_rows

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

__all__ = ["kb_box_spherical", "kb_box_uniform", "vloc_lr_reciprocal", "vloc_sr_box"]


def _require_stage_a(session: object, ik: int, kind: str, strategy: str, fallback: str) -> None:
    """阶段 A 小盒边界：限 Γ 点 + 正交胞；其他显式拒绝并指路非小盒路线（分支闭合）。"""
    nk = int(getattr(session, "nk", 1))
    if nk != 1 or int(ik) != 0:
        raise ValueError(
            f"算符 kind={kind!r} strategy={strategy!r} 限 Γ 点（nk=1, ik=0；阶段 A 小盒边界）："
            f"收到 nk={nk}, ik={ik}；k≠0 请改用 {fallback}"
        )
    lattice = np.asarray(session.lattice(), dtype=np.float64).reshape(3, 3)  # type: ignore[attr-defined]
    lengths = np.diag(lattice)
    if not np.allclose(lattice, np.diag(lengths), rtol=0.0, atol=1e-10):
        raise ValueError(
            f"算符 kind={kind!r} strategy={strategy!r} 限正交胞（阶段 A 小盒边界）："
            f"session.lattice 须为对角阵；非正交胞请改用 {fallback}"
        )


def _vloc_g_full_grid(session: object, npt: int) -> NDArray[np.complex128]:
    """驻留 ``vloc_g``（density 倒空间行序）→ C-order 全网格 G 空间系数（同 ``_vloc_apply``）。"""
    return np.asarray(
        scatter_rows(
            np.asarray(session.vloc_g(), dtype=np.complex128),  # type: ignore[attr-defined]
            density_g_rows(session),  # type: ignore[arg-type]
            npt,
        ),
        dtype=np.complex128,
    )


def _box_mask_slices(session: object, boxes: Sequence[object]) -> tuple[NDArray[np.float64], ...]:
    """驻留 ``box_mask`` 按盒切片（E3 slot；不重建 mask、不重下推）。"""
    mask = np.asarray(session.box_mask(), dtype=np.float64).reshape(-1)  # type: ignore[attr-defined]
    sizes = [int(np.asarray(box.grid_indices).size) for box in boxes]  # type: ignore[attr-defined]
    edges = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)
    return tuple(mask[int(edges[index]) : int(edges[index + 1])] for index in range(len(boxes)))


def _box_indices(box: object) -> NDArray[np.int64]:
    return np.asarray(box.grid_indices, dtype=np.int64).reshape(-1)  # type: ignore[attr-defined]


def vloc_sr_box(
    session: object,
    ik: int,
    batch: NDArray[np.complex128],
    grid_shape: tuple[int, int, int],
    npt: int,
    sphere_index: NDArray[np.int32],
) -> NDArray[np.complex128]:
    """``vloc_sr`` 的 ``box_uniform`` act：``V_sr(r)·ψ(r)`` 的盒实空间乘 → FFT → 球内。

    ``V_sr(r) = V_loc(r)·m(r)``：``V_loc(r)`` 取驻留 ``vloc_g`` 的实空间采样（在盒格点处取值），
    ``m(r)`` 取驻留 ``box_mask``（Wang mask，``η`` 由 ``allocate_boxes`` 几何声明；E3 槽），
    经 :func:`adm.scf.atom_box.atom_box_apply` 的 l=0 路径（``_atom_box_local_multiply``：G 系数
    → scatter → 逆 FFT → 盒格点乘 → 累加进全局 C-order 场）后 ``fft_grid_to_g`` 取球内行。
    """
    from adm.scf.atom_box import OperatorDescription, atom_box_apply  # noqa: PLC0415（避开导入环）

    from ._boxes import require_boxes, resident_boxes  # noqa: PLC0415

    _require_stage_a(session, ik, "vloc_sr", "box_uniform", "kind='vloc'（倒空间 canonical）")
    require_boxes(session)
    boxes = resident_boxes(session)
    mask_slices = _box_mask_slices(session, boxes)
    vloc_real = np.asarray(
        fft_g_to_grid(_vloc_g_full_grid(session, npt), grid_shape), dtype=np.complex128
    ).real
    box_values = {
        0: tuple(
            np.ascontiguousarray(vloc_real[_box_indices(box)], dtype=np.float64) for box in boxes
        )
    }
    description = OperatorDescription(
        l_channels=[0], box_values=box_values, apply_mask=True, mask=mask_slices
    )
    field = atom_box_apply(description, boxes, np.asarray(batch), session)["local_field"]
    rows = np.asarray(sphere_index, dtype=np.int64).reshape(-1)
    return np.asarray(fft_grid_to_g(np.asarray(field), grid_shape), dtype=np.complex128)[:, rows]


def vloc_lr_reciprocal(
    session: object,
    ik: int,
    batch: NDArray[np.complex128],
    grid_shape: tuple[int, int, int],
    npt: int,
    sphere_index: NDArray[np.int32],
) -> NDArray[np.complex128]:
    """``vloc_lr`` 的 ``reciprocal`` act：势组 G 空间系数 ``V_lr(G)``（单次 FFT 往返由组 combine 做）。

    ``V_lr(G) = V_loc(G) − FFT[V_loc(r)·m(r)]``：第一项取驻留 ``vloc_g``（既有倒空间 vloc 路径），
    第二项是驻留 ``box_mask`` 上的短程部分（与 :func:`vloc_sr_box` 同一 ``V_sr(r)`` 网格口径），
    故 ``V_sr + V_lr = V_loc`` 逐点恒等（网格口径）。返回 C-order 全网格 G 空间系数，交势组
    ``_combine_summed`` 与 ``vh``/``vxc`` 左结合求和后单次 ``hpsi_potential`` 往返（组语义）。
    """
    from ._boxes import require_boxes, resident_boxes  # noqa: PLC0415

    _require_stage_a(session, ik, "vloc_lr", "reciprocal", "kind='vloc'（纯倒空间 vloc）")
    require_boxes(session)
    boxes = resident_boxes(session)
    mask_slices = _box_mask_slices(session, boxes)
    vloc_g = _vloc_g_full_grid(session, npt)
    vloc_real = np.asarray(fft_g_to_grid(vloc_g, grid_shape), dtype=np.complex128).real
    short_grid = np.zeros(npt, dtype=np.float64)
    for box, mask in zip(boxes, mask_slices, strict=True):
        indices = _box_indices(box)
        short_grid[indices] += vloc_real[indices] * mask
    return np.asarray(vloc_g - fft_grid_to_g(short_grid, grid_shape), dtype=np.complex128)


def kb_box_uniform(
    session: object,
    ik: int,
    batch: NDArray[np.complex128],
    grid_shape: tuple[int, int, int],
    npt: int,
    sphere_index: NDArray[np.int32],
) -> NDArray[np.complex128]:
    """``kb`` 的 ``box_uniform`` act：委托 :func:`adm.scf.hamiltonian.hpsi_kb_uniform`。"""
    from adm.scf.hamiltonian import hpsi_kb_uniform  # noqa: PLC0415

    _require_stage_a(session, ik, "kb", "box_uniform", "strategy='reciprocal'")
    blocks, offsets = kb_c_block_layout(session)  # type: ignore[arg-type]
    return np.asarray(
        hpsi_kb_uniform(
            batch,
            session.kb_p(ik),  # type: ignore[attr-defined]
            blocks,
            offsets,
            float(session.volume),  # type: ignore[attr-defined]
            session,
        ),
        dtype=np.complex128,
    )


def kb_box_spherical(
    session: object,
    ik: int,
    batch: NDArray[np.complex128],
    grid_shape: tuple[int, int, int],
    npt: int,
    sphere_index: NDArray[np.int32],
) -> NDArray[np.complex128]:
    """``kb`` 的 ``box_spherical`` act：委托 :func:`adm.scf.hamiltonian.hpsi_kb_spherical`。"""
    from adm.scf.hamiltonian import hpsi_kb_spherical  # noqa: PLC0415

    _require_stage_a(session, ik, "kb", "box_spherical", "strategy='reciprocal'")
    blocks, offsets = kb_c_block_layout(session)  # type: ignore[arg-type]
    return np.asarray(
        hpsi_kb_spherical(
            batch,
            session.kb_p(ik),  # type: ignore[attr-defined]
            blocks,
            offsets,
            float(session.volume),  # type: ignore[attr-defined]
            session,
        ),
        dtype=np.complex128,
    )
