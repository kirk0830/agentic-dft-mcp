"""AO 最小闭环自测公共夹具 + **独立参照**工具（不消费被测实现的公式）。

独立参照三件：
1. :func:`direct_two_center` —— 实空间三维求积（Lebedev 角向 × Gauss-Legendre 径向）直算
   ``⟨χ_a y_{l1m1} | O | χ_b y_{l2m2}⟩(R)``；O = 1（重叠）或 ``−½∇²``（动能，Ha，用高斯径向函数的
   解析拉普拉斯 ``−½∇²[χ_l y_lm] = χ_l·(α(2l+3) − 2α²r²)·y_lm``）；
2. :func:`gaussian_basis` —— 合成高斯径向 basis（可被 AO basis 契约写出并读回）；
3. :func:`brute_force_pairs` —— 周期镜像暴力枚举近邻对。
"""

from __future__ import annotations

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.interpolate import CubicSpline

from adm.ao_basis import (
    FORMAT,
    RADIAL_CONVENTION,
    SCHEMA_VERSION,
    SPHERICAL_HARMONICS,
    UNITS,
    write_basis,
)
from adm.scf.quadrature import build_lebedev_grid
from adm.scf.spherical_harmonic import calc_real_spherical_harmonic

#: 合成高斯 basis 的默认指数（与 :func:`gaussian_basis` 的默认一致）。
ALPHA = 0.5


def gaussian_radial(angular_momentum: int, grid: np.ndarray, alpha: float = ALPHA) -> np.ndarray:
    """``χ_l(r) = r^l e^{−α r²}`` 归一化到 ``∫|χ|²r²dr = 1``（解析归一，不依赖离散积分）。"""
    values = grid**angular_momentum * np.exp(-alpha * grid**2)
    norm = np.sqrt(np.sum(values**2 * grid**2) * (grid[1] - grid[0]))
    return values / norm


def gaussian_basis(
    path,
    angular_list: list[int],
    alpha: float = ALPHA,
    step: float = 0.01,
    rcut: float = 7.0,
    duplicate_first: bool = False,
):
    """写一个 ``radial_grid`` 形态的合成 AO basis 并读回（``duplicate_first`` 造线性相关轨道）。

    Args
        path: 写出路径（``.npz``）。
        angular_list: 逐轨道角动量列表（升序，即 ``meta.orbitals`` 的 (l, zeta) 序）。
        alpha: 高斯指数。
        step, rcut: 径向网格步长 / 截断（Bohr）。
        duplicate_first: True 时把前两条同 l 轨道写成**完全相同**的径向函数（造奇异 S）。

    Returns
        :class:`adm.ao_basis.AtomicOrbitalBasis`。
    """
    n_points = int(round(rcut / step)) + 1
    grid = np.arange(n_points, dtype=np.float64) * step
    ordered = sorted(angular_list)
    orbitals = []
    counts: dict[int, int] = {}
    for angular in ordered:
        zeta = counts.get(angular, 0)
        counts[angular] = zeta + 1
        orbitals.append({"l": int(angular), "zeta": zeta})
    arrays: dict[str, np.ndarray] = {"r": grid}
    for index, angular in enumerate(ordered):
        arrays[f"radial_chi_{index}"] = gaussian_radial(angular, grid, alpha)
    if duplicate_first:
        arrays["radial_chi_1"] = arrays["radial_chi_0"].copy()
    meta = {
        "format": FORMAT,
        "schema_version": SCHEMA_VERSION,
        "forms": ["radial_grid"],
        "species": "H",
        "lmax": max(ordered),
        "zeta_counts": [counts.get(angular, 0) for angular in range(max(ordered) + 1)],
        "orbitals": orbitals,
        "rcut": float(rcut),
        "sigma": None,
        "sigma_note": "synthetic test basis does not record sigma",
        "units": dict(UNITS),
        "radial_convention": dict(RADIAL_CONVENTION),
        "spherical_harmonics": dict(SPHERICAL_HARMONICS),
        "radial_grid": {"dr": float(step), "n_points": n_points, "includes_zero": True},
        "provenance": {
            "source": "unit-test",
            "source_files": [{"role": "orb", "path": "synthetic.orb", "sha256": "0" * 64}],
            "converter": "tests/python/test_ao/conftest.py",
            "converter_version": "1",
            "timestamp_utc": "2026-12-20T00:00:00+00:00",
            "parameters": {"alpha": alpha},
            "actions": [],
        },
    }
    return write_basis(path, meta, arrays)


def direct_two_center(
    basis,
    index_a: int,
    index_b: int,
    l1: int,
    m1: int,
    l2: int,
    m2: int,
    vector: np.ndarray,
    operator: str = "overlap",
    alpha: float = ALPHA,
    radial_nodes: int = 160,
    angular_order: int = 101,
    outer_radius: float = 14.0,
) -> float:
    """实空间三维求积直算两中心积分（**独立参照**）。

    Args
        basis: 合成高斯 basis（:func:`gaussian_basis` 的产物；径向采样表读自 ``arrays``）。
        index_a, index_b: 轨道下标。
        l1, m1, l2, m2: 两侧角动量/磁量子（``adm.scf.spherical_harmonic`` 约定）。
        vector: 位移 R（Bohr；第二个轨道心在 ``+R``）。
        operator: ``"overlap"``（1）或 ``"kinetic"``（``−½∇²``，Ha，用高斯解析拉普拉斯）。
        alpha: 合成基的高斯指数（动能参照需要它）。

    Returns
        float：积分值（Ha 制：动能 ``−½∇²``；重叠无量纲）。
    """
    points, angular_weights = build_lebedev_grid(angular_order)
    nodes, weights = leggauss(radial_nodes)
    radii = 0.5 * outer_radius * (nodes + 1.0)
    radial_weights = 0.5 * outer_radius * weights
    cartesian = (radii[:, np.newaxis, np.newaxis] * points[np.newaxis, :, :]).reshape(-1, 3)
    total_weights = np.outer(radial_weights * radii**2, angular_weights).reshape(-1)
    shifted = cartesian - np.asarray(vector, dtype=np.float64)
    radius_a = np.linalg.norm(cartesian, axis=1)
    radius_b = np.linalg.norm(shifted, axis=1)
    grid = np.asarray(basis.arrays["r"], dtype=np.float64)
    first = _sample(basis, index_a, grid, radius_a)
    second = _sample(basis, index_b, grid, radius_b)
    if operator == "kinetic":
        factor = alpha * (2.0 * l2 + 3.0) - 2.0 * alpha**2 * radius_b**2
        second = second * factor
    elif operator != "overlap":
        raise ValueError(f"unknown operator {operator!r}")
    harmonic_a = calc_real_spherical_harmonic(l1, m1, _calc_unit(cartesian))
    harmonic_b = calc_real_spherical_harmonic(l2, m2, _calc_unit(shifted))
    return float(np.sum(total_weights * first * harmonic_a * second * harmonic_b))


def brute_force_pairs(
    positions: np.ndarray,
    lattice: np.ndarray | None,
    cutoffs: np.ndarray,
    image_limit: int = 3,
) -> list[tuple[int, int, int, int, int]]:
    """暴力枚举近邻对（周期镜像 |offset| ≤ image_limit）：返回排序后的五元组列表。"""
    coords = np.asarray(positions, dtype=np.float64)
    cell = np.zeros((3, 3)) if lattice is None else np.asarray(lattice, dtype=np.float64)
    limit = 0 if lattice is None else int(image_limit)
    pairs: list[tuple[int, int, int, int, int]] = []
    for atom_i in range(coords.shape[0]):
        for atom_j in range(coords.shape[0]):
            for offset_x in range(-limit, limit + 1):
                for offset_y in range(-limit, limit + 1):
                    for offset_z in range(-limit, limit + 1):
                        offset = np.array([offset_x, offset_y, offset_z], dtype=np.float64)
                        distance = float(
                            np.linalg.norm(coords[atom_j] + offset @ cell - coords[atom_i])
                        )
                        if distance < cutoffs[atom_i] + cutoffs[atom_j]:
                            pairs.append((atom_i, atom_j, offset_x, offset_y, offset_z))
    return sorted(pairs)


def _sample(basis, index: int, grid: np.ndarray, radii: np.ndarray) -> np.ndarray:
    spline = CubicSpline(grid, np.asarray(basis.arrays[f"radial_chi_{index}"], dtype=np.float64),
                         extrapolate=False)
    return np.nan_to_num(np.asarray(spline(radii), dtype=np.float64))


def _calc_unit(cartesian: np.ndarray) -> np.ndarray:
    radii = np.linalg.norm(cartesian, axis=1)
    unit = np.zeros_like(cartesian)
    positive = radii > 0.0
    unit[positive] = cartesian[positive] / radii[positive, np.newaxis]
    return unit
