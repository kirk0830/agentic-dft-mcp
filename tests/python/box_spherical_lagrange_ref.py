"""球格点紧凑张量积 Lagrange 插值的**测试内独立参考实现**（wave-39/W3I，ADR-0085 增补 A2）。

与生产侧（C++ ``build_spherical_lagrange_stencil`` / GPU ``_spherical_lagrange_tables``）不共享任何
代码：按卡面/头文件公开的数学契约逐式独立重写（吸附判据 ``32·eps·n``、基格点 ``b0``、局部参数
``u``、8 节点 ``−3..+4``、分母常量、乘序 ``(Lx·Ly)·Lz``、列序 ``e = (a·8+b)·8+c``、规范未 padded
网格下标 ``(ix·ny + iy)·nz + iz``）；驻留表为每点 24 个一维权 + 3 个基格点下标。

仅供 ``tests/python`` 下 spherical 测试导入（对角胞专用：``inverse`` 仅取对角项，与 C++
``fractional_coordinates`` 在正交胞上逐位等价）。
"""

from __future__ import annotations

import numpy as np

__all__ = ["AXIS_WIDTH", "lagrange_gather", "lagrange_table"]

#: 每轴 8 节点 Lagrange 与 compact 驻留表宽度。
AXIS_WIDTH = 8
#: ``double`` 机器 epsilon。
_EPS = float(np.finfo(np.float64).eps)
#: 1D 8 节点 Lagrange 常量分母 denom[j] = Π_{m≠j} (j − m)（节点位移 −3..+4）。
_DENOM = np.array(
    [np.prod([node - other for other in range(AXIS_WIDTH) if other != node], dtype=np.float64)
     for node in range(AXIS_WIDTH)],
    dtype=np.float64,
)


def _round_half_away(values: np.ndarray) -> np.ndarray:
    """``std::round`` 语义（半值远离零）。"""
    return np.sign(values) * np.floor(np.abs(values) + 0.5)


def _axis_base(fraction: np.ndarray, grid_points: int) -> tuple[np.ndarray, np.ndarray]:
    """单轴基格点 ``b0`` 与局部参数 ``u``（近节点吸附语义同 C++ ``round_fraction_to_node``）。"""
    extent = float(grid_points)
    scaled0 = fraction * extent
    nearest0 = _round_half_away(scaled0)
    close0 = np.abs(scaled0 - nearest0) <= 16.0 * _EPS * extent
    snapped = np.where(close0, nearest0 / extent, fraction)
    snapped = np.where(
        (snapped >= 1.0) | (snapped < 0.0), snapped - np.floor(snapped), snapped
    )
    scaled = snapped * extent
    nearest = _round_half_away(scaled)
    close = np.abs(scaled - nearest) <= 32.0 * _EPS * extent
    base = np.where(
        close,
        np.mod(nearest, extent),
        np.minimum(np.maximum(np.floor(scaled), 0.0), extent - 1.0),
    ).astype(np.int64)
    local = np.where(close, 0.0, scaled - np.floor(scaled))
    return base, local


def _fractions(points: np.ndarray, inverse: np.ndarray) -> list[np.ndarray]:
    """分数坐标规约 [0,1)（同 C++ ``fractional_coordinates`` 的逐项乘加序）。"""
    cart_x, cart_y, cart_z = points[:, 0], points[:, 1], points[:, 2]
    results = []
    for axis in range(3):
        fraction = (
            cart_x * inverse[0, axis]
            + cart_y * inverse[1, axis]
            + cart_z * inverse[2, axis]
        )
        results.append(fraction - np.floor(fraction))
    return results


def lagrange_table(
    points: np.ndarray, dims: tuple[int, int, int], inverse: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """返回紧凑驻留参考 ``(weights (npoint, 24), bases (npoint, 3) int64)``。"""
    size_x, size_y, size_z = (int(value) for value in dims)
    fractions = _fractions(points, inverse)
    axis_bases: list[np.ndarray] = []
    axis_weights: list[list[np.ndarray]] = []
    for fraction, extent in zip(fractions, (size_x, size_y, size_z)):
        base, local = _axis_base(fraction, int(extent))
        axis_bases.append(base)
        columns = []
        for node in range(AXIS_WIDTH):
            numerator = np.ones_like(local)
            for other in range(AXIS_WIDTH):
                if other != node:
                    numerator = numerator * (local - (float(other) - 3.0))
            columns.append(numerator / _DENOM[node])
        axis_weights.append(columns)
    count = int(points.shape[0])
    weights = np.empty((count, 3 * AXIS_WIDTH), dtype=np.float64)
    for axis in range(3):
        weights[:, axis * AXIS_WIDTH:(axis + 1) * AXIS_WIDTH] = np.stack(
            axis_weights[axis], axis=1
        )
    return weights, np.stack(axis_bases, axis=1)


def expand_512(
    weights: np.ndarray, bases: np.ndarray, dims: tuple[int, int, int]
) -> tuple[np.ndarray, np.ndarray]:
    """显式 512 展开参考：返回 ``(flat_w (n,512), flat_off (n,512) int64)``。"""
    size_x, size_y, size_z = (int(value) for value in dims)
    count = int(weights.shape[0])
    flat_w = np.empty((count, AXIS_WIDTH ** 3), dtype=np.float64)
    flat_off = np.empty((count, AXIS_WIDTH ** 3), dtype=np.int64)
    shifts = np.arange(-3, AXIS_WIDTH - 3, dtype=np.int64)
    for point in range(count):
        ix = np.mod(bases[point, 0] + shifts, size_x)
        iy = np.mod(bases[point, 1] + shifts, size_y)
        iz = np.mod(bases[point, 2] + shifts, size_z)
        lx = weights[point, 0:AXIS_WIDTH]
        ly = weights[point, AXIS_WIDTH:2 * AXIS_WIDTH]
        lz = weights[point, 2 * AXIS_WIDTH:3 * AXIS_WIDTH]
        column = 0
        for index_a in range(AXIS_WIDTH):
            for index_b in range(AXIS_WIDTH):
                xy = lx[index_a] * ly[index_b]
                for index_c in range(AXIS_WIDTH):
                    flat_w[point, column] = xy * lz[index_c]
                    flat_off[point, column] = (ix[index_a] * size_y + iy[index_b]) * size_z + iz[index_c]
                    column += 1
    return flat_w, flat_off


def lagrange_gather(
    field: np.ndarray, points: np.ndarray, dims: tuple[int, int, int], inverse: np.ndarray
) -> np.ndarray:
    """``field`` (prod(dims),) → 球格点值 (npoint,)（独立参考显式 512 展开、升序累加）。"""
    weights, bases = lagrange_table(points, dims, inverse)
    flat_w, flat_off = expand_512(weights, bases, dims)
    values = np.asarray(field).reshape(-1)
    return np.sum(flat_w * values[flat_off], axis=1)
