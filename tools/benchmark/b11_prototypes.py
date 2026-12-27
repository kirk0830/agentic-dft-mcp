"""B11 路线最小原型（bench-only，tools/ 内；不是生产实现）。

- 均匀 collocation 势块：``Σ_g φ_μ(g) V(g) φ_ν(g)·Ω/npt``（全网格乘积；φ 网格点值复用 A3
  ``adm.ao.rho.calc_orbital_grid_values`` 机器）。
- 球求积 + 域分离势块（可选路线原型）：``V = V_sr(径向解析上球) + V_smooth(网格插值上球)``；
  ``V_sr`` = 局域赝势短程核（``r·V_loc + Z·erf(r)``，smooth 合成系统为 ``-A e^{-(r/w)²}``），
  对格点/球点均按最小像距离直接求值。球求积/点值复用 A2 既有私有辅助（避免第二套核）。
"""

from __future__ import annotations

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.special import erf

from adm.ao.blocks import fold_to_k
from adm.ao.potential import (
    _orbital_values,
    _radial_evaluators,
    _resolve_quadrature,
)
from adm.ao.rho import _grid_points
from adm.ao.sparse import calc_dense
from adm.scf.periodic_grid import build_interpolator, interpolate_grid
from adm.scf.quadrature import integrate_boxes

__all__ = [
    "collocation_potential_blocks",
    "domain_split_potential_blocks",
    "compact_blocks_dense",
    "smooth_core_potential",
    "upf_core_potential",
]


def _lookup(values: dict, key: tuple) -> np.ndarray:
    try:
        return values[key]
    except KeyError:
        raise ValueError(f"orbital_values missing entry for {key}") from None


def collocation_potential_blocks(
    bases: tuple | list,
    atom_basis: np.ndarray,
    positions: np.ndarray,
    pairs: tuple[np.ndarray, np.ndarray, np.ndarray],
    field_grid: np.ndarray,
    cell: np.ndarray,
    orbital_values: dict[tuple[int, tuple[int, int, int]], np.ndarray],
) -> dict[tuple[int, int, tuple[int, int, int]], np.ndarray]:
    """均匀 collocation 势块最小原型：``block = (Ω/npt)·bra·diag(V)·ketᵀ``。

    键集/跳过判据与 A2 ``assemble_potential_blocks`` 相同（``|R| ≥ rcut_i+rcut_j`` 跳过）；
    ``orbital_values`` 由 :func:`adm.ao.rho.calc_orbital_grid_values` 预计算（setup-once）。
    """
    coords = np.atleast_2d(np.asarray(positions, dtype=np.float64))
    mapping = np.asarray(atom_basis, dtype=np.int64)
    cell_matrix = np.asarray(cell, dtype=np.float64)
    cutoffs = np.asarray(
        [float(bases[int(index)].meta["rcut"]) for index in mapping.tolist()], dtype=np.float64
    )
    field = np.asarray(field_grid, dtype=np.float64)
    npt = int(field.size)
    volume = float(abs(np.linalg.det(cell_matrix)))
    field_flat = np.ascontiguousarray(field).reshape(-1)
    factor = volume / float(npt)
    first, second, offsets = pairs
    blocks: dict[tuple[int, int, tuple[int, int, int]], np.ndarray] = {}
    for pair_index in range(first.size):
        atom_i = int(first[pair_index])
        atom_j = int(second[pair_index])
        offset = offsets[pair_index]
        vector = coords[atom_j] + offset.astype(np.float64) @ cell_matrix - coords[atom_i]
        if float(np.linalg.norm(vector)) >= cutoffs[atom_i] + cutoffs[atom_j]:
            continue
        bra = _lookup(orbital_values, (atom_i, (0, 0, 0)))
        ket = _lookup(
            orbital_values, (atom_j, tuple(int(value) for value in offset))
        )
        weighted = bra * field_flat[np.newaxis, :]
        blocks[(atom_i, atom_j, tuple(int(value) for value in offset))] = (
            factor * (weighted @ ket.T)
        )
    return blocks


def _minimum_image_norms(
    points: np.ndarray, center: np.ndarray, cell_matrix: np.ndarray | None
) -> np.ndarray:
    delta = points - np.asarray(center, dtype=np.float64)[np.newaxis, :]
    if cell_matrix is not None:
        fractions = delta @ np.linalg.inv(cell_matrix)
        fractions -= np.rint(fractions)
        delta = fractions @ cell_matrix
    return np.linalg.norm(delta, axis=1)


def smooth_core_potential(
    positions: np.ndarray,
    lattice: np.ndarray | None,
    amplitude: float,
    width: float,
):
    """平滑合成赝势短程核 ``-A·e^{-(r/w)²}`` 的径向解析求值器（最小像求和）。"""
    coords = np.atleast_2d(np.asarray(positions, dtype=np.float64))
    cell_matrix = None if lattice is None else np.asarray(lattice, dtype=np.float64)

    def evaluate(points: np.ndarray) -> np.ndarray:
        total = np.zeros(points.shape[0], dtype=np.float64)
        for center in coords:
            distance = _minimum_image_norms(points, center, cell_matrix)
            total -= amplitude * np.exp(-((distance / width) ** 2))
        return total

    return evaluate


def upf_core_potential(
    positions: np.ndarray,
    lattice: np.ndarray | None,
    radial_table: np.ndarray,
    local_radial: np.ndarray,
    z_valence: float,
):
    """UPF 局域赝势短程核 ``(r·V_loc + Z·erf(r))/r`` 的径向解析求值器（样条 + 最小像）。"""
    coords = np.atleast_2d(np.asarray(positions, dtype=np.float64))
    cell_matrix = None if lattice is None else np.asarray(lattice, dtype=np.float64)
    radii = np.asarray(radial_table, dtype=np.float64)
    local = np.asarray(local_radial, dtype=np.float64)
    short_hat = radii * local + float(z_valence) * erf(radii)
    spline = CubicSpline(radii, short_hat, extrapolate=False)
    slope_zero = float(spline.derivative()(0.0))
    last_radius = float(radii[-1])
    last_hat = float(short_hat[-1])

    def radial(distances: np.ndarray) -> np.ndarray:
        distance = np.asarray(distances, dtype=np.float64)
        near = distance < 1e-6
        far = distance > last_radius
        inside = ~(near | far)
        values = np.empty_like(distance)
        values[near] = slope_zero
        values[far] = last_hat / distance[far]
        values[inside] = spline(distance[inside]) / distance[inside]
        return values

    def evaluate(points: np.ndarray) -> np.ndarray:
        total = np.zeros(points.shape[0], dtype=np.float64)
        for center in coords:
            distance = _minimum_image_norms(points, center, cell_matrix)
            total += radial(distance)
        return total

    return evaluate


def domain_split_potential_blocks(
    bases: tuple | list,
    atom_basis: np.ndarray,
    positions: np.ndarray,
    lattice: np.ndarray | None,
    pairs: tuple[np.ndarray, np.ndarray, np.ndarray],
    field_grid: np.ndarray,
    cell: np.ndarray,
    core_calculator,
    sphere_cache,
    radial_order: int,
    angular_order: int,
    quadrature: object | None = None,
) -> dict[tuple[int, int, tuple[int, int, int]], np.ndarray]:
    """球求积 + 域分离最小原型：平滑成分网格插值上球 + 短程核径向直接上球。"""
    coords = np.atleast_2d(np.asarray(positions, dtype=np.float64))
    mapping = np.asarray(atom_basis, dtype=np.int64)
    cell_matrix = np.asarray(cell, dtype=np.float64)
    cutoffs = np.asarray(
        [float(bases[int(index)].meta["rcut"]) for index in mapping.tolist()], dtype=np.float64
    )
    sphere_grids = sphere_cache.get(coords, lattice, cutoffs, radial_order, angular_order)
    evaluators, radial_offsets = _radial_evaluators(bases)
    shape = tuple(int(count) for count in np.asarray(field_grid).shape)
    grid_xyz = _grid_points(shape, cell_matrix)
    core_grid = core_calculator(grid_xyz)
    smooth_grid = np.ascontiguousarray(
        np.asarray(field_grid, dtype=np.float64).reshape(shape) - core_grid.reshape(shape)
    )
    interpolator = build_interpolator(smooth_grid, np.ascontiguousarray(cell_matrix))
    resolved_quadrature, _comm = _resolve_quadrature(quadrature)
    field_cache: dict[int, np.ndarray] = {}
    ket_cache: dict[int, np.ndarray] = {}
    first, second, offsets = pairs
    blocks: dict[tuple[int, int, tuple[int, int, int]], np.ndarray] = {}
    for pair_index in range(first.size):
        atom_i = int(first[pair_index])
        atom_j = int(second[pair_index])
        offset = offsets[pair_index]
        vector = coords[atom_j] + offset.astype(np.float64) @ cell_matrix - coords[atom_i]
        if float(np.linalg.norm(vector)) >= cutoffs[atom_i] + cutoffs[atom_j]:
            continue
        basis_i, basis_j = int(mapping[atom_i]), int(mapping[atom_j])
        sphere = sphere_grids[cutoffs[atom_j]]
        ket_values = ket_cache.get(atom_j)
        if ket_values is None:
            ket_values = _orbital_values(
                bases[basis_j], evaluators, radial_offsets[basis_j], sphere.points
            )
            ket_cache[atom_j] = ket_values
        field_values = field_cache.get(atom_j)
        if field_values is None:
            global_points = np.ascontiguousarray(sphere.points + coords[atom_j])
            smooth_values = np.asarray(interpolate_grid(interpolator, global_points))
            core_values = np.asarray(core_calculator(global_points))
            field_values = smooth_values + core_values
            field_cache[atom_j] = field_values
        bra_values = _orbital_values(
            bases[basis_i], evaluators, radial_offsets[basis_i], sphere.points + vector
        )
        block = np.zeros((bra_values.shape[0], ket_values.shape[0]), dtype=np.float64)
        for column in range(ket_values.shape[0]):
            weighted = np.ascontiguousarray(field_values * ket_values[column])
            block[:, column] = integrate_boxes(
                resolved_quadrature,
                [sphere.points],
                [sphere.weights],
                [bra_values],
                [weighted],
            )[0]
        blocks[(atom_i, atom_j, tuple(int(value) for value in offset))] = block
    return blocks


def compact_blocks_dense(
    blocks: dict,
    bases: tuple | list,
    atom_basis: np.ndarray,
    lattice: np.ndarray | None,
) -> np.ndarray:
    """``(I,J,R)`` 块集 → Γ 点稠密矩阵（复用 A1 ``fold_to_k``/``calc_dense``）。"""
    matrices = fold_to_k({"potential": blocks}, lattice, None, bases, atom_basis)
    return calc_dense(matrices["potential"])
