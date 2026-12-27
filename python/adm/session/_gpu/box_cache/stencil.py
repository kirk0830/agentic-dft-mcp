"""GPU 轨盒缓存建表的几何/stencil 内核（cupy device，ADR-0078 D3）。

从 :mod:`adm.session._gpu.box_cache.build` 拆出的单一职责子模块（ADR-0028 §1 代码行硬门）：
Hermite 节点吸附/基函数（同 C++ ``calc_hermite_basis``）、stencil 表（同 C++
``build_interpolation_stencil``）、晶格逆、位移→半径/单位方向、盒格点位移分块。
纯 device 数值核，不含槽位/编排；调用方为 ``build``。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ..._box_descriptor import (
    SPHERICAL_BASES_PER_POINT,
    SPHERICAL_LAGRANGE_AXIS_WIDTH,
    SPHERICAL_WEIGHTS_PER_POINT,
)
from .slots import STENCIL_ENTRIES

if TYPE_CHECKING:
    from collections.abc import Sequence

    import cupy as cp

#: 单精度余量里的 ``double`` 机器 epsilon（``std::numeric_limits<double>::epsilon()``）。
_EPSILON = float(np.finfo(np.float64).eps)

#: 球格点局部 Lagrange 插值节点数（每轴 8 节点 = 位移 −3..+4）与基位移。
_LAGRANGE_NODES = SPHERICAL_LAGRANGE_AXIS_WIDTH
_LAGRANGE_BASE = 3.0


def _round_half_away(cupy, values: cp.ndarray) -> cp.ndarray:
    """``std::round`` 语义（半值远离零；cupy.round 是 half-to-even，须避）。"""
    return cupy.sign(values) * cupy.floor(cupy.abs(values) + 0.5)


def _round_fraction_to_node(
    cupy, fraction: cp.ndarray, grid_points: int
) -> cp.ndarray:
    """近节点分数确定性吸附（同 C++ ``round_fraction_to_node``；非有限原样传播）。"""
    extent = float(int(grid_points))
    scaled = fraction * extent
    nearest = _round_half_away(cupy, scaled)
    tolerance = 16.0 * _EPSILON * extent
    close = cupy.abs(scaled - nearest) <= tolerance
    snapped = nearest / extent
    wrapped = snapped - cupy.floor(snapped)
    snapped = cupy.where((snapped >= 1.0) | (snapped < 0.0), wrapped, snapped)
    return cupy.where(cupy.isfinite(fraction) & close, snapped, fraction)


def _hermite_axis(
    cupy, grid_points: int, fraction: cp.ndarray
) -> tuple[cp.ndarray, cp.ndarray, tuple, tuple]:
    """单轴 Hermite 基（同 C++ ``calc_hermite_basis``；均匀节点 k/n，k = 0..n）。

    Returns
        ``(node0, node1, weight0, weight1)``：相邻节点下标各 ``(npoints,)`` int64；
        权各 ``(value_coeff, derivative_coeff)`` 两张 ``(npoints,)``（区间外为端点线性外推支）。
    """
    extent = int(grid_points)
    nodes = cupy.arange(extent + 1, dtype=cupy.float64) / float(extent)
    snapped = _round_fraction_to_node(cupy, fraction, extent)
    below = snapped < nodes[0]
    above = snapped > nodes[extent]
    outside = below | above
    interval = cupy.clip(
        cupy.searchsorted(nodes, snapped, side="right") - 1, 0, extent - 1
    )
    second = interval + 1
    spacing = nodes[second] - nodes[interval]
    delta = (snapped - nodes[interval]) / spacing
    delta2 = delta * delta
    delta3 = delta2 * delta
    weight00 = 2.0 * delta3 - 3.0 * delta2 + 1.0
    weight10 = -2.0 * delta3 + 3.0 * delta2
    weight01 = (delta3 - 2.0 * delta2 + delta) * spacing
    weight11 = (delta3 - delta2) * spacing
    edge = cupy.where(below, 0, extent).astype(cupy.int64)
    weight00 = cupy.where(outside, 1.0, weight00)
    weight10 = cupy.where(outside, 0.0, weight10)
    weight01 = cupy.where(outside, snapped - nodes[edge], weight01)
    weight11 = cupy.where(outside, 0.0, weight11)
    node0 = cupy.where(outside, edge, interval).astype(cupy.int64)
    node1 = cupy.where(outside, edge, second).astype(cupy.int64)
    return node0, node1, (weight00, weight01), (weight10, weight11)


def _invert_cell(cupy, cell: cp.ndarray | np.ndarray) -> cp.ndarray:
    """晶格矢 3×3（行 = 晶格矢）的逆矩阵（同 C++ ``invert_cell`` 逐式同序；device 3×3）。"""
    matrix = cupy.asarray(cell, dtype=cupy.float64).reshape(3, 3)
    if not bool(cupy.asnumpy(cupy.all(cupy.isfinite(matrix)))):
        raise ValueError("stencil cell 含非有限分量（晶格矢须有限）")
    first_x, first_y, first_z = matrix[0, 0], matrix[0, 1], matrix[0, 2]
    second_x, second_y, second_z = matrix[1, 0], matrix[1, 1], matrix[1, 2]
    third_x, third_y, third_z = matrix[2, 0], matrix[2, 1], matrix[2, 2]
    determinant = (
        first_x * (second_y * third_z - second_z * third_y)
        - first_y * (second_x * third_z - second_z * third_x)
        + first_z * (second_x * third_y - second_y * third_x)
    )
    if float(cupy.asnumpy(determinant)) == 0.0:
        raise ValueError("stencil cell 奇异（det = 0），无法求逆")
    scale = 1.0 / determinant
    return cupy.stack(
        [
            scale * (second_y * third_z - second_z * third_y),
            scale * (first_z * third_y - first_y * third_z),
            scale * (first_y * second_z - first_z * second_y),
            scale * (second_z * third_x - second_x * third_z),
            scale * (first_x * third_z - first_z * third_x),
            scale * (first_z * second_x - first_x * second_z),
            scale * (second_x * third_y - second_y * third_x),
            scale * (first_y * third_x - first_x * third_y),
            scale * (first_x * second_y - first_y * second_x),
        ]
    ).reshape(3, 3)


def _fractional_coordinates(
    cupy, points: cp.ndarray, inverse: cp.ndarray
) -> tuple[cp.ndarray, cp.ndarray, cp.ndarray]:
    """笛卡尔坐标 → 分数坐标规约 [0,1)（同 C++ ``fractional_coordinates`` 逐式同序）。"""
    cart_x = points[:, 0]
    cart_y = points[:, 1]
    cart_z = points[:, 2]
    fraction_x = cart_x * inverse[0, 0] + cart_y * inverse[1, 0] + cart_z * inverse[2, 0]
    fraction_y = cart_x * inverse[0, 1] + cart_y * inverse[1, 1] + cart_z * inverse[2, 1]
    fraction_z = cart_x * inverse[0, 2] + cart_y * inverse[1, 2] + cart_z * inverse[2, 2]
    fraction_x = fraction_x - cupy.floor(fraction_x)
    fraction_y = fraction_y - cupy.floor(fraction_y)
    fraction_z = fraction_z - cupy.floor(fraction_z)
    return fraction_x, fraction_y, fraction_z


def _lagrange_columns(cupy, local: cp.ndarray, denom: Sequence[float]) -> list[cp.ndarray]:
    """单轴 8 节点 Lagrange 权（同 C++ ``build_spherical_lagrange_stencil`` 分子循环序）。"""
    columns = []
    for node in range(_LAGRANGE_NODES):
        numerator = cupy.ones_like(local)
        for other in range(_LAGRANGE_NODES):
            if other != node:
                numerator = numerator * (local - (float(other) - _LAGRANGE_BASE))
        columns.append(numerator / denom[node])
    return columns


def _spherical_lagrange_tables(
    cupy, points: cp.ndarray, grid_shape: Sequence[int], inverse: cp.ndarray
) -> tuple[cp.ndarray, cp.ndarray]:
    """球格点紧凑张量积插值表（同 C++ ``build_spherical_lagrange_stencil``；ADR-0085 增补 A2）。

    Returns
        ``(weights, bases)``：``weights`` 为 ``(n, 24)`` f64 = ``[Lx(0..7), Ly(0..7), Lz(0..7)]``
        一维 Lagrange 权，``bases`` 为 ``(n, 3)`` int64 = ``[b0_x, b0_y, b0_z]``（已 mod
        ngrid_axis 折回）；512 项由内核按 ``(Lx[a]·Ly[b])·Lz[c]`` 现场展开。
    """
    size_x, size_y, size_z = (int(axis) for axis in grid_shape)
    count = int(points.shape[0])
    weights = cupy.empty((count, SPHERICAL_WEIGHTS_PER_POINT), dtype=cupy.float64)
    bases = cupy.empty((count, SPHERICAL_BASES_PER_POINT), dtype=cupy.int64)
    if count == 0:
        return weights, bases
    denom = [
        float(np.prod([node - other for other in range(_LAGRANGE_NODES) if other != node]))
        for node in range(_LAGRANGE_NODES)
    ]
    fractions = _fractional_coordinates(cupy, points, inverse)
    axis_bases: list[cp.ndarray] = []
    axis_weights: list[list[cp.ndarray]] = []
    for fraction, grid_points in zip(fractions, (size_x, size_y, size_z)):
        extent = float(int(grid_points))
        scaled = _round_fraction_to_node(cupy, fraction, int(grid_points)) * extent
        finite = cupy.isfinite(scaled)
        safe = cupy.where(finite, scaled, 0.0)
        nearest = _round_half_away(cupy, safe)
        close = cupy.abs(safe - nearest) <= 32.0 * _EPSILON * extent
        snapped = cupy.mod(nearest, extent).astype(cupy.int64)
        floored = cupy.minimum(cupy.maximum(cupy.floor(safe), 0.0), extent - 1.0)
        axis_bases.append(cupy.where(close, snapped, floored.astype(cupy.int64)))
        local = cupy.where(close, 0.0, safe - floored)
        axis_weights.append(_lagrange_columns(cupy, cupy.where(finite, local, scaled), denom))
    for axis in range(3):
        weights[:, axis * _LAGRANGE_NODES:(axis + 1) * _LAGRANGE_NODES] = cupy.stack(
            axis_weights[axis], axis=1
        )
    return weights, cupy.stack(axis_bases, axis=1)


def _stencil_tables(
    cupy, points: cp.ndarray, grid_shape: Sequence[int], inverse: cp.ndarray
) -> tuple[cp.ndarray, cp.ndarray]:
    """几何插值 stencil（同 C++ ``build_interpolation_stencil``；``points`` = 绝对坐标 (n,3)）。

    Returns
        ``(weights, offsets)``：各 ``(n, 64)``（weights f64、offsets int64；列序
        k = node_slot·8 + table_index，乘序 ``(wx·wy)·wz``；偏移 = pad+wrap 表 C-order）。
    """
    count = int(points.shape[0])
    weights = cupy.empty((count, STENCIL_ENTRIES), dtype=cupy.float64)
    offsets = cupy.empty((count, STENCIL_ENTRIES), dtype=cupy.int64)
    if count == 0:
        return weights, offsets
    fraction_x, fraction_y, fraction_z = _fractional_coordinates(cupy, points, inverse)
    basis_x = _hermite_axis(cupy, int(grid_shape[0]), fraction_x)
    basis_y = _hermite_axis(cupy, int(grid_shape[1]), fraction_y)
    basis_z = _hermite_axis(cupy, int(grid_shape[2]), fraction_z)
    padded_y = int(grid_shape[1]) + 1
    padded_z = int(grid_shape[2]) + 1
    column = 0
    for slot_x in range(2):
        for slot_y in range(2):
            for slot_z in range(2):
                node_offset = (
                    (basis_x[slot_x] * padded_y + basis_y[slot_y]) * padded_z
                    + basis_z[slot_z]
                )
                weight_x = basis_x[2 + slot_x]
                weight_y = basis_y[2 + slot_y]
                weight_z = basis_z[2 + slot_z]
                for table_index in range(8):
                    deriv_x = table_index & 1
                    deriv_y = (table_index >> 1) & 1
                    deriv_z = (table_index >> 2) & 1
                    weights[:, column] = (
                        weight_x[deriv_x] * weight_y[deriv_y]
                    ) * weight_z[deriv_z]
                    offsets[:, column] = node_offset
                    column += 1
    return weights, offsets


def _displacement_radii_unit(
    cupy, deltas: cp.ndarray
) -> tuple[cp.ndarray, cp.ndarray]:
    """位移 → 半径与单位方向（同 C++ ``calc_displacement_radii_unit``；零向量给零方向）。"""
    delta_x = deltas[:, 0]
    delta_y = deltas[:, 1]
    delta_z = deltas[:, 2]
    radii = cupy.sqrt(delta_x * delta_x + delta_y * delta_y + delta_z * delta_z)
    positive = radii > 0.0
    safe = cupy.where(positive, radii, 1.0)
    unit = cupy.where(positive[:, None], deltas / safe[:, None], 0.0)
    return radii, unit
