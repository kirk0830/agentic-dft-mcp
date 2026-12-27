"""W6-3b（ADR-0085 A3.3 G-A / G-B）共享测试夹具：点集、解析参考与跨轨对照常量。

唯一命名（其他测试文件以模块名导入，避免 sibling 裸名碰撞）。
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "CELL",
    "CUTOFF",
    "HARMONIC_L1",
    "K_CART",
    "RADIAL_A",
    "RADIAL_CUTOFF",
    "RADIAL_NODES",
    "YOUNG",
    "analytic_field",
    "grid_points",
    "interior_points",
    "l1_gradient_reference",
    "l1_values_reference",
    "mixed_points",
    "radial_derivative",
    "radial_nodes",
    "radial_value",
]

#: 正交测试胞（Bohr）与截断/波矢（setup 的最小输入）。
CELL = np.diag([6.0, 6.0, 6.0])
CUTOFF = 3.0
K_CART = np.zeros((1, 3), dtype=np.float64)
#: 解析径向函数 ``f(r) = exp(−a·r²)`` 的参数与样条节点（0 起，覆盖到截断外）。
RADIAL_A = 0.12
RADIAL_CUTOFF = 4.0
RADIAL_NODES = np.linspace(0.0, 4.4, 221)
YOUNG = 1.0 / np.sqrt(4.0 * np.pi)
HARMONIC_L1 = np.sqrt(3.0 / (4.0 * np.pi))


def radial_nodes() -> np.ndarray:
    return np.array(RADIAL_NODES, dtype=np.float64, copy=True)


def radial_value(radii: np.ndarray) -> np.ndarray:
    """解析径向值 ``f(r) = exp(−a·r²)``。"""
    return np.exp(-RADIAL_A * np.asarray(radii, dtype=np.float64) ** 2)


def radial_derivative(radii: np.ndarray) -> np.ndarray:
    """解析径向一阶导 ``f'(r) = −2·a·r·exp(−a·r²)``。"""
    radius = np.asarray(radii, dtype=np.float64)
    return -2.0 * RADIAL_A * radius * radial_value(radius)


def grid_points(shape: tuple[int, int, int], cell: np.ndarray | None = None) -> np.ndarray:
    """网格点笛卡尔坐标 ``(npt, 3)`` C-order（z 最快）。"""
    lattice = CELL if cell is None else np.asarray(cell, dtype=np.float64)
    nx, ny, nz = (int(axis) for axis in shape)
    axes = [np.arange(size, dtype=np.float64) / float(size) for size in (nx, ny, nz)]
    mesh = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    return mesh @ lattice


def mixed_points(
    shape: tuple[int, int, int], count: int = 37, node_count: int = 9, seed: int = 20261227
) -> tuple[np.ndarray, np.ndarray]:
    """混合点集：``node_count`` 个恰在网格节点上 + 其余随机非节点；返回 ``(points, node_ids)``。"""
    rng = np.random.default_rng(seed)
    nx, ny, nz = (int(axis) for axis in shape)
    node_triples = rng.integers(0, np.array([nx, ny, nz]), size=(node_count, 3))
    node_fraction = node_triples / np.asarray([nx, ny, nz], dtype=np.float64)
    offset_fraction = rng.uniform(0.07, 0.93, size=(count - node_count, 3))
    fractions = np.concatenate([node_fraction, offset_fraction], axis=0)
    points = np.ascontiguousarray(fractions @ CELL, dtype=np.float64)
    node_ids = np.arange(node_count, dtype=np.int64)
    return points, node_ids


def analytic_field(points: np.ndarray, center: np.ndarray | None = None) -> np.ndarray:
    """光滑解析场 ``f(r) = exp(−|r − c|² / (2·w²))``（w = 0.9 Bohr）。"""
    anchor = np.array([3.0, 3.0, 3.0]) if center is None else np.asarray(center)
    squared = np.sum((np.asarray(points, dtype=np.float64) - anchor) ** 2, axis=1)
    return np.exp(-squared / (2.0 * 0.9 ** 2))


def interior_points(
    shape: tuple[int, int, int], count: int = 24, margin: float = 4.2, seed: int = 20261228
) -> np.ndarray:
    """胞内远离周期边界的点（距每边界 ≥ ``margin·h``，避开周期折回插值的边界效应对照）。"""
    rng = np.random.default_rng(seed)
    spacing = CELL[0, 0] / float(shape[0])
    lower = margin * spacing
    upper = float(CELL[0, 0]) - margin * spacing
    return np.ascontiguousarray(rng.uniform(lower, upper, size=(count, 3)), dtype=np.float64)


def l1_values_reference(radii: np.ndarray, unit: np.ndarray) -> np.ndarray:
    """l=1 三行参考（D2 convention：``m = −1, 0, +1`` → ``√(3/4π)·(y, z, x)``）乘 ``f(r)``。

    返回 ``(3, npoint)``：行 0/1/2 = m=−1/0/+1。
    """
    direction = np.asarray(unit, dtype=np.float64).reshape(-1, 3)
    radial = radial_value(radii)
    return np.stack(
        [HARMONIC_L1 * radial * direction[:, 1], HARMONIC_L1 * radial * direction[:, 2],
         HARMONIC_L1 * radial * direction[:, 0]],
        axis=0,
    )


def l1_gradient_reference(radii: np.ndarray, unit: np.ndarray) -> np.ndarray:
    """``∇_r (f(r)·Y_1m)`` 独立解析参考，返回 ``(3·3, npoint)``（行 = ``3·row + comp``）。

    对 ``Y_1m = c·u_i``：``∇(f(r)·c·u_i) = c·(f'(r)·u_i·u + f(r)·(e_i − u_i·u)/r)``。
    """
    direction = np.asarray(unit, dtype=np.float64).reshape(-1, 3)
    radius = np.asarray(radii, dtype=np.float64).reshape(-1)
    radial = radial_value(radius)
    slope = radial_derivative(radius)
    safe = np.where(radius > 0.0, radius, 1.0)
    axes = (1, 2, 0)  # m = −1, 0, +1 → (y, z, x)
    rows = []
    for component_index in axes:
        inverse_radius = np.where(radius > 0.0, 1.0 / safe, 0.0)
        basis = np.zeros_like(direction)
        basis[:, component_index] = 1.0
        harmonic_gradient = HARMONIC_L1 * (basis - direction[:, component_index][:, None] * direction)
        value = HARMONIC_L1 * direction[:, component_index]
        gradient = (
            slope[:, None] * value[:, None] * direction
            + radial[:, None] * harmonic_gradient * inverse_radius[:, None]
        )
        rows.append(gradient.T)
    return np.concatenate(rows, axis=0)
