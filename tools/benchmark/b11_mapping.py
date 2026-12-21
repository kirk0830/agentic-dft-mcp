"""B11 核级微基准：均匀格点 ↔ 球格点 mapping 双向计时（bench-only 原型，非生产）。

口径（ADR-0065 + B11 卡）：**核级微基准**，与 act 级路线基准（``b11_routes``）分列，不混 B9 表。

- 均匀→球（现役 A2 核唯一样式）：``adm.scf.periodic_grid.build_interpolator`` 建 W2 三次样条
  句柄（O(npt)）+ ``interpolate_grid`` 逐球点求值（O(npts)）。
- 球→均匀（tools/ 内最小 scatter 原型）：球点值/权重按**单位分割**三线性权重（8 角，权重和=1）
  + 周期 wrap 散布回均匀网格；按 ``npt/Ω`` 归一使网格积分 = ``Σ_j f_j w_j``（电荷守恒构造）。
- 同几何同场两方向并列 + scaling（npt 扫 / natom 扫 / 球阶扫）；**仅报告，不设门**。
"""

from __future__ import annotations

import time

import numpy as np

from adm.scf.periodic_grid import build_interpolator, interpolate_grid
from adm.scf.quadrature import build_spherical_grid

#: 合成平滑周期场模（幅度, 整数倒格矢, 相位），所有配置共用同一场。
FIELD_MODES = (
    (0.30, (1, 0, 0), 0.2),
    (0.20, (0, 1, 0), 1.1),
    (0.15, (1, 1, 0), 2.3),
    (0.10, (0, 0, 2), 0.7),
)

#: 基几何：A3 H2（Bohr），立方胞 14。
CELL_SIZE = 14.0
POSITIONS = np.array([[4.0, 7.0, 7.0], [5.3, 7.4, 6.8]], dtype=np.float64)
RCUT = 6.0


def calc_field(points: np.ndarray, cell: np.ndarray) -> np.ndarray:
    """解析周期场 ``1 + Σ a cos(2π g·frac + φ)`` 在笛卡尔点 ``(n, 3)`` 上的值。"""
    fractions = np.asarray(points, dtype=np.float64) @ np.linalg.inv(np.asarray(cell))
    total = np.ones(fractions.shape[0], dtype=np.float64)
    for amplitude, triple, phase in FIELD_MODES:
        total += amplitude * np.cos(2.0 * np.pi * (fractions @ np.asarray(triple)) + phase)
    return total


def grid_points(grid_shape: tuple[int, int, int], cell: np.ndarray) -> np.ndarray:
    """网格点笛卡尔坐标 (npt, 3)（C 序、z 最快，与 FFT 展平序一致）。"""
    fractions = [np.arange(count, dtype=np.float64) / float(count) for count in grid_shape]
    stacked = np.stack(np.meshgrid(*fractions, indexing="ij"), axis=-1).reshape(-1, 3)
    return stacked @ np.asarray(cell, dtype=np.float64)


def sphere_points(
    positions: np.ndarray,
    cutoffs: np.ndarray,
    radial_order: int,
    angular_order: int,
) -> tuple[np.ndarray, np.ndarray]:
    """逐原子球点（相对球心）与权重拼成 (npts_total, 3)/(npts_total,)；返回总量。"""
    tables = {
        float(radius): build_spherical_grid(radial_order, angular_order, float(radius))
        for radius in np.unique(np.asarray(cutoffs, dtype=np.float64))
    }
    all_points, all_weights = [], []
    for center, radius in zip(np.atleast_2d(positions), np.asarray(cutoffs, dtype=np.float64)):
        local, weight = tables[float(radius)]
        all_points.append(local + np.asarray(center, dtype=np.float64))
        all_weights.append(weight)
    return np.concatenate(all_points, axis=0), np.concatenate(all_weights, axis=0)


def scatter_to_grid(
    points: np.ndarray,
    values: np.ndarray,
    weights: np.ndarray,
    grid_shape: tuple[int, int, int],
    cell: np.ndarray,
) -> np.ndarray:
    """球点值/权重 → 均匀网格（单位分割三线性权重 + 周期 wrap；最小原型）。

    沉积量 = ``value · weight · npt/Ω``，使网格积分 ``(Ω/npt)·Σ grid == Σ value·weight``
    （权重和=1 构造成立）。返回展平 (npt,) float64。
    """
    shape = np.asarray(grid_shape, dtype=np.int64)
    npt = int(np.prod(shape))
    volume = float(abs(np.linalg.det(np.asarray(cell, dtype=np.float64))))
    fractions = (np.asarray(points, dtype=np.float64) @ np.linalg.inv(cell)) % 1.0
    scaled = fractions * shape
    base = np.floor(scaled).astype(np.int64)
    residual = scaled - base
    deposit = np.asarray(values, dtype=np.float64) * np.asarray(weights, dtype=np.float64)
    deposit = deposit * (float(npt) / volume)
    flat = np.zeros(npt, dtype=np.float64)
    for corner in range(8):
        offset = np.array(
            [(corner >> bit) & 1 for bit in range(3)], dtype=np.int64
        )
        weight = np.prod(np.where(offset == 1, residual, 1.0 - residual), axis=1)
        indices = (base + offset[np.newaxis, :]) % shape
        index = (indices[:, 0], indices[:, 1], indices[:, 2])
        flat_index = np.ravel_multi_index(index, tuple(shape.tolist()))
        flat += np.bincount(flat_index, weights=deposit * weight, minlength=npt)
    return flat


def timed_call(function, repeats: int) -> tuple[float, float, float]:
    """1 次 warmup + ``repeats`` 次采样：返回 (median_ms, min_ms, result_from_warmup)。"""
    result = function()
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        function()
        samples.append((time.perf_counter() - start) * 1000.0)
    return float(np.median(samples)), float(np.min(samples)), result


def measure_case(
    positions: np.ndarray,
    cell: np.ndarray,
    grid_shape: tuple[int, int, int],
    radial_order: int,
    angular_order: int,
    repeats: int,
) -> dict:
    """同几何同场两方向计时并验证 scatter 电荷守恒。"""
    coords = np.atleast_2d(np.asarray(positions, dtype=np.float64))
    cutoffs = np.full(coords.shape[0], RCUT, dtype=np.float64)
    points, weights = sphere_points(coords, cutoffs, radial_order, angular_order)
    grid_xyz = grid_points(grid_shape, cell)
    field_grid = calc_field(grid_xyz, cell).reshape(grid_shape)
    field_grid = np.ascontiguousarray(field_grid)
    sphere_values = calc_field(points, cell)

    build_med, build_min, _ = timed_call(
        lambda: build_interpolator(field_grid, np.ascontiguousarray(cell)), repeats
    )
    handle = build_interpolator(field_grid, np.ascontiguousarray(cell))
    eval_med, eval_min, _ = timed_call(
        lambda: interpolate_grid(handle, np.ascontiguousarray(points)), repeats
    )
    interpolated = np.asarray(interpolate_grid(handle, np.ascontiguousarray(points)))
    end_to_end_med, end_to_end_min, _ = timed_call(
        lambda: interpolate_grid(
            build_interpolator(field_grid, np.ascontiguousarray(cell)),
            np.ascontiguousarray(points),
        ),
        repeats,
    )
    interp_scale = float(np.max(np.abs(sphere_values)))
    interp_rel_err = (
        float(np.max(np.abs(interpolated - sphere_values))) / interp_scale
        if interp_scale > 0.0 else None
    )
    scatter_med, scatter_min, scattered = timed_call(
        lambda: scatter_to_grid(points, sphere_values, weights, grid_shape, cell), repeats
    )
    volume = float(abs(np.linalg.det(cell)))
    grid_integral = volume / float(np.prod(grid_shape)) * float(np.sum(scattered))
    source_integral = float(np.sum(sphere_values * weights))
    conservation = abs(grid_integral - source_integral) / max(abs(source_integral), 1e-30)
    constant_points = np.ones(points.shape[0], dtype=np.float64)
    constant_grid = scatter_to_grid(points, constant_points, weights, grid_shape, cell)
    constant_error = abs(
        float(np.sum(constant_grid)) * volume / float(np.prod(grid_shape))
        - float(np.sum(weights))
    ) / float(np.sum(weights))
    npts_atom = points.shape[0] // coords.shape[0]
    return {
        "grid_shape": list(grid_shape),
        "npt": int(np.prod(grid_shape)),
        "natom": int(coords.shape[0]),
        "radial_order": int(radial_order),
        "angular_order": int(angular_order),
        "npts_per_atom": int(npts_atom),
        "npts_total": int(points.shape[0]),
        "uniform_to_sphere": {
            "build_median_ms": build_med,
            "build_min_ms": build_min,
            "eval_median_ms": eval_med,
            "eval_min_ms": eval_min,
            "total_median_ms": end_to_end_med,
            "total_min_ms": end_to_end_min,
            "total_measurement": "measured_build_then_eval_same_call",
            "sum_of_medians_estimate_ms": build_med + eval_med,
        },
        "sphere_to_uniform": {
            "scatter_median_ms": scatter_med,
            "scatter_min_ms": scatter_min,
        },
        "ratio_scatter_over_interp_total": scatter_med / max(end_to_end_med, 1e-12),
        "interp_rel_err": interp_rel_err,
        "scatter_charge_conservation_rel_err": conservation,
        "scatter_constant_rel_err": constant_error,
    }


def run_mapping_bench(repeats: int = 5) -> dict:
    """跑三组 scaling（npt 扫 / natom 扫 / 球阶扫）+ 基准配置。"""
    cell = np.ascontiguousarray(np.diag([CELL_SIZE] * 3))
    base = {"repeats": int(repeats), "cell_diag_bohr": CELL_SIZE, "rcut_bohr": RCUT}
    grid_sweep = [
        measure_case(POSITIONS, cell, (count,) * 3, 40, 25, repeats)
        for count in (17, 25, 33, 45, 65, 97, 125)
    ]
    natom_positions = [
        POSITIONS,
        np.array([[4.0, 7.0, 7.0], [5.3, 7.4, 6.8], [7.0, 5.0, 8.0], [8.2, 8.0, 5.2]]),
        np.array(
            [
                [3.0, 5.0, 5.0], [4.5, 5.5, 5.2], [6.0, 5.0, 5.4], [7.5, 5.5, 5.6],
                [9.0, 5.0, 5.8], [3.0, 8.5, 8.0], [4.5, 9.0, 8.2], [6.0, 8.5, 8.4],
            ]
        ),
    ]
    natom_sweep = [
        measure_case(coords, cell, (45, 45, 45), 40, 25, repeats)
        for coords in natom_positions
    ]
    order_sweep = [
        measure_case(POSITIONS, cell, (45, 45, 45), radial, angular, repeats)
        for radial, angular in ((40, 23), (40, 25), (40, 27), (62, 41), (62, 59), (104, 101))
    ]
    return {
        "caliber": "kernel_level_microbenchmark_not_act",
        "base": base,
        "baseline": measure_case(POSITIONS, cell, (45, 45, 45), 40, 25, repeats),
        "grid_sweep": grid_sweep,
        "natom_sweep": natom_sweep,
        "order_sweep": order_sweep,
        "scatter_prototype_note": (
            "unit-partition trilinear 8-corner weights + periodic wrap; numpy bincount; "
            "prototype not production C++"
        ),
    }
