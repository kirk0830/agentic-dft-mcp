"""CPU box 力/应力共享的**纯场 gather**接线（C21 从 ``_forces_box.py:68-163`` 提取）。

**一句话**：驻留实空间 slab（ρ(r) / v_xc(r)）→ 盒自有格点值 → 盒求积权重 + 1/Ω 归一化 →
既有 C19 ``gather_boxes_to_g``（**空矩**；力/应力加速路线均 part1-only，不消费矩）。

为什么单独模块（DRY，ADR-0027:55）：力（C20）与应力（C21）都用同一套盒场装配；唯一实现，
`_forces_box` 委托本模块（逐位硬门，禁第二套 gather 接线）。数据面（ADR-0056）：只读驻留
slab；盒值/缩放场是调用期 caller-owned 瞬态（≤ 2 个 O(ng) 场），不新增驻留 owner/wire/FFT。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ._box_coupling import _box_slab_rows
from ._expression_box import _threads_context
from ._layout import density_g_rows, density_rows, gather_rows

if TYPE_CHECKING:
    from numpy.typing import NDArray

__all__ = ["_density_g_vectors", "_field_boxes", "_gather_field_g"]


def _density_g_vectors(session: object) -> tuple[NDArray[np.float64], int]:
    """density G 行序的 active G 矢量 ``(active_rows, 3)``（与 C++ map_density 同序）。"""
    map_density = session.map_density()  # type: ignore[attr-defined]
    ng_per_k = np.asarray(map_density.ng_per_k, dtype=np.int64).reshape(-1)
    active_rows = int(ng_per_k[0]) if ng_per_k.size else 0
    triples = np.asarray(map_density.g_miller_index, dtype=np.float64).reshape(-1, 3)
    reciprocal = np.asarray(session.reciprocal(), dtype=np.float64).reshape(3, 3)  # type: ignore[attr-defined]
    g_cart = np.ascontiguousarray(triples @ reciprocal, dtype=np.float64)
    return np.ascontiguousarray(g_cart[:active_rows], dtype=np.float64), active_rows


def _field_boxes(
    session: object,
    owner: object,
    descriptor: dict,
    slab: NDArray[np.float64],
    what: str = "box 场",
) -> NDArray[np.complex128]:
    """驻留实空间 slab → 盒自有格点值 ``(1, Σnb)`` complex128（s=1 节点 / s≥2 refine / spline）。

    s=1 且节点对齐：直接复用既有 ``_box_slab_rows`` 缓存取 slab 行（零全网格拷贝）；
    其余：既有布局桥转 C-order，s≥2 以既有 ``fft_grid_to_g`` 取 G 系数后按 Miller 三元组嵌入
    过采样网格（与 ``_grid_field`` 同口径）再用既有 ``fft_g_to_grid``；最后按节点对齐性走既有
    ``gather_boxes_from_grid``（节点取值）或 ``upload_boxes_from_grid``（Hermite 上盒）。
    """
    refine = int(descriptor["stencil_grid_refine"])
    node_aligned = bool(descriptor["stencil_grid_node_aligned"])
    values = np.asarray(slab, dtype=np.float64).reshape(-1)
    if refine == 1 and node_aligned:
        slab_rows = _box_slab_rows(session, owner, descriptor)
        return np.ascontiguousarray(values[slab_rows], dtype=np.complex128)[np.newaxis, :]
    context = _threads_context(owner, what)
    grid_c = np.ascontiguousarray(
        gather_rows(values.astype(np.complex128), density_rows(session)), dtype=np.complex128
    )
    mesh_shape = (
        int(session.ngrid_x),  # type: ignore[attr-defined]
        int(session.ngrid_y),  # type: ignore[attr-defined]
        int(session.ngrid_z),  # type: ignore[attr-defined]
    )
    if refine == 1:
        stencil_grid = np.ascontiguousarray(grid_c[np.newaxis, :], dtype=np.complex128)
    else:
        from adm.scf.planewave import fft_g_to_grid, fft_grid_to_g  # noqa: PLC0415

        stencil_shape = tuple(int(axis) for axis in descriptor["stencil_grid_shape"])
        coeff_c = np.asarray(fft_grid_to_g(grid_c, mesh_shape), dtype=np.complex128).reshape(-1)
        rows = np.asarray(density_g_rows(session), dtype=np.int64).reshape(-1)
        if rows.size != coeff_c.size:
            raise RuntimeError(
                f"density G 行数 {rows.size} 与 FFT 网格点数 {coeff_c.size} 不符（布局漂移）"
            )
        coeff_rows = coeff_c[rows]
        triples = np.asarray(
            session.map_density().g_miller_index, dtype=np.int64  # type: ignore[attr-defined]
        ).reshape(-1, 3)
        shape_array = np.asarray(stencil_shape, dtype=np.int64)
        reduced = triples % shape_array
        refined_index = (
            (reduced[:, 0] * shape_array[1] + reduced[:, 1]) * shape_array[2] + reduced[:, 2]
        )
        refined_g = np.zeros(int(np.prod(shape_array)), dtype=np.complex128)
        refined_g[refined_index] = coeff_rows
        stencil_grid = np.ascontiguousarray(
            np.asarray(fft_g_to_grid(refined_g, stencil_shape), dtype=np.complex128)[np.newaxis, :]
        )
    if node_aligned:
        box_values = np.asarray(
            context.gather_boxes_from_grid(stencil_grid, 1), dtype=np.complex128  # type: ignore[attr-defined]
        )
    else:
        box_values = np.asarray(
            context.upload_boxes_from_grid(stencil_grid, 1), dtype=np.complex128  # type: ignore[attr-defined]
        )
    return np.ascontiguousarray(box_values, dtype=np.complex128)


def _gather_field_g(
    session: object,
    owner: object,
    descriptor: dict,
    slab: NDArray[np.float64],
    g_vectors: NDArray[np.float64],
    active_rows: int,
    what: str = "box 场",
) -> NDArray[np.complex128]:
    """ρ/v_xc slab → 盒求积 G 空间场（``(active_rows,)`` complex128）。

    盒值乘盒求积权重 ``w_p``（Bohr³）与 ``1/Ω``（连续 Fourier 系数归一化：``ρ(G) =
    (1/Ω)∫ρ e^{−iG·r}``，与 canonical ``fft_grid_to_g`` 同口径），再经 C19 共享内部实现的
    ``session.gather_boxes_to_g``（**空矩**：力/应力加速路线均 part1-only，不消费矩；矩核保留
    为 agent 显式方法开发/未来原语，ADR-0077 D3(a)/ADR-0056）。
    """
    box_values = _field_boxes(session, owner, descriptor, slab, what)
    weights = np.asarray(session.box_grid_weights(), dtype=np.float64).reshape(-1)  # type: ignore[attr-defined]
    if weights.size != int(box_values.shape[1]):
        raise ValueError(
            f"盒求积权重长 {weights.size} != 盒点数 {int(box_values.shape[1])}"
        )
    scale = weights / float(session.volume)  # type: ignore[attr-defined]
    scaled = np.ascontiguousarray(box_values * scale[np.newaxis, :], dtype=np.complex128)
    coefficients = np.asarray(
        session.gather_boxes_to_g(scaled, 1, int(active_rows), g_vectors),  # type: ignore[attr-defined]
        dtype=np.complex128,
    )
    if coefficients.shape != (1, int(active_rows)):
        raise RuntimeError(
            f"盒 gather 输出形状 {coefficients.shape} 与期望 (1, {active_rows}) 不符"
        )
    return np.ascontiguousarray(coefficients[0], dtype=np.complex128)
