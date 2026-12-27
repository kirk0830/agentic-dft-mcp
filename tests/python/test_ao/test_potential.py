"""AO 势矩阵元球求积单测（wave-23/A2 阶段 1–4 数值门）。

独立参照三件（不消费被测实现内部公式）：
1. 实空间三维直积参照（Lebedev × Gauss-Legendre，径向 spline 查值 + 核心实球谐）；
2. PW canonical 场参照：由同一场 buffer 的 FFT 系数重建周期场（``fft_grid_to_g``）；
3. 常数场 = ``V0 · S``（W1 无插值误差的纯求积对照，S 由 A1 表路线独立给出）。
"""

from __future__ import annotations

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.interpolate import CubicSpline
from scipy.linalg import eigh

from adm.ao.angular import build_gaunt_table
from adm.ao.blocks import add_pair_blocks, assemble_pair_blocks, fold_to_k
from adm.ao.neighbors import build_neighbor_pairs
from adm.ao.potential import (
    SphericalGridCache,
    assemble_potential_blocks,
    calc_sphere_orders,
)
from adm.ao.solve import solve_generalized
from adm.ao.sparse import calc_dense
from adm.ao.two_center import build_two_center_table
from adm.scf.periodic_grid import build_interpolator, interpolate_grid
from adm.scf.planewave import fft_grid_to_g
from adm.scf.quadrature import build_lebedev_grid, build_spherical_grid
from adm.scf.spherical_harmonic import calc_real_spherical_harmonic

from .conftest import ALPHA, direct_two_center, gaussian_basis

CELL_SIZE = 14.0
RCUT = 6.0
STEP = 0.01
FIELD_G_MAX = 0.9
#: 实测钉死（A2 记录）：N=193 网格下对 PW canonical 参照的最坏相对偏差 ~2e-9 以下。
PW_CANONICAL_REL_TOL = 1e-8
#: 实测钉死：常数场纯势块对独立实空间直积的最坏相对偏差 ~5e-11（门 1e-9）。
PURE_QUADRATURE_REL_TOL = 1e-9
#: 截断零域：rcut 球外贡献实测 <1e-11（门 1e-7）。
TRUNCATION_REL_TOL = 1e-7
#: 端到端 H_eff=T+V 本征值对稠密参照：稀释后实测 ~1e-10（门 1e-8）。
END_TO_END_EIG_REL_TOL = 1e-8


def _analytic_field(points: np.ndarray, cell_size: float = CELL_SIZE) -> np.ndarray:
    wave = 2.0 * np.pi / cell_size
    return (
        0.8
        + 0.4 * np.cos(wave * points[:, 0]) * np.cos(wave * points[:, 1])
        + 0.3 * np.cos(wave * points[:, 2])
    )


def _field_grid(grid_size: int, cell_size: float = CELL_SIZE) -> np.ndarray:
    axis = np.arange(grid_size, dtype=np.float64) * (cell_size / grid_size)
    wave = 2.0 * np.pi / cell_size
    cosine = np.cos(wave * axis)
    field = (
        0.8
        + 0.4 * cosine[:, None, None] * cosine[None, :, None]
        + 0.3 * cosine[None, None, :]
    )
    return np.ascontiguousarray(field, dtype=np.float64)


def _field_1d(grid_size: int, cell_size: float = CELL_SIZE) -> np.ndarray:
    axis = np.arange(grid_size, dtype=np.float64) * (cell_size / grid_size)
    cosine = np.cos(2.0 * np.pi / cell_size * axis)
    field = 0.8 + 0.5 * cosine[:, None, None] * np.ones((1, grid_size, grid_size))
    return np.ascontiguousarray(field, dtype=np.float64)


def _canonical_field(field_grid: np.ndarray, cell: np.ndarray):
    """同一场 buffer 的 PW canonical 场：FFT 系数重建的周期函数（不依赖球格点/插值）。"""
    shape = field_grid.shape
    coefficients = fft_grid_to_g(np.ascontiguousarray(field_grid.reshape(-1)), shape)
    threshold = 1e-13 * float(np.max(np.abs(coefficients)))
    selected = np.flatnonzero(np.abs(coefficients) > threshold)
    axes = [np.rint(np.fft.fftfreq(count) * count).astype(int) for count in shape]
    indices = np.stack(np.unravel_index(selected, shape), axis=1)
    triples = np.stack([axes[axis][indices[:, axis]] for axis in range(3)], axis=1)
    reciprocal = 2.0 * np.pi * np.linalg.inv(np.asarray(cell, dtype=np.float64)).T
    g_cart = triples @ reciprocal
    kept = coefficients[selected]

    def evaluate(points: np.ndarray) -> np.ndarray:
        values = np.empty(points.shape[0], dtype=np.float64)
        for start in range(0, points.shape[0], 20000):
            block = points[start : start + 20000]
            values[start : start + 20000] = np.real(np.exp(1j * (block @ g_cart.T)) @ kept)
        return values

    return evaluate


def _direct_orbital_values(basis, points: np.ndarray) -> np.ndarray:
    """独立参照的 AO 点值：basis 径向 spline × 核心实球谐（按布局行序）。"""
    radii = np.linalg.norm(points, axis=1)
    unit = np.zeros_like(points)
    positive = radii > 0.0
    unit[positive] = points[positive] / radii[positive, np.newaxis]
    grid = np.asarray(basis.arrays["r"], dtype=np.float64)
    limit = min(float(basis.meta["rcut"]), float(grid[-1]))
    rows = []
    for index, orbital in enumerate(basis.meta["orbitals"]):
        angular = int(orbital["l"])
        spline = CubicSpline(
            grid, np.asarray(basis.arrays[f"radial_chi_{index}"], dtype=np.float64),
            extrapolate=False,
        )
        radial = spline(radii)
        radial = np.where(radii > limit, 0.0, np.nan_to_num(radial))
        harmonic = np.stack(
            [calc_real_spherical_harmonic(angular, m, unit) for m in range(-angular, angular + 1)],
            axis=-1,
        )
        rows.append((radial[:, np.newaxis] * harmonic).T)
    return np.concatenate(rows, axis=0)


def _direct_potential_block(
    basis,
    vector: np.ndarray,
    ket_center: np.ndarray,
    field_eval,
    outer_radius: float = RCUT,
    angular_order: int = 71,
    radial_nodes: int = 120,
) -> np.ndarray:
    """实空间三维直积参照：ket 球（外半径可调）上独立求积。"""
    directions, angular_weights = build_lebedev_grid(angular_order)
    nodes, weights = leggauss(radial_nodes)
    radii = 0.5 * outer_radius * (nodes + 1.0)
    radial_weights = 0.5 * outer_radius * weights
    local = (radii[:, np.newaxis, np.newaxis] * directions[np.newaxis, :, :]).reshape(-1, 3)
    volume_weights = np.outer(radial_weights * radii**2, angular_weights).reshape(-1)
    ket = _direct_orbital_values(basis, local)
    bra = _direct_orbital_values(basis, local + vector)
    field = np.asarray(field_eval(local + ket_center), dtype=np.float64)
    return (bra * field[np.newaxis, :]) @ (volume_weights[:, np.newaxis] * ket.T)


def _positions() -> np.ndarray:
    return np.array([[4.0, 7.0, 7.0], [5.3, 7.4, 6.8]], dtype=np.float64)


def _cell() -> np.ndarray:
    return np.ascontiguousarray(np.diag([CELL_SIZE] * 3))


def _pair_blocks(
    tmp_path,
    angular_list,
    grid_size,
    positions=None,
    lattice=None,
    cell=None,
    cell_size: float = CELL_SIZE,
    field=None,
):
    basis = gaussian_basis(
        tmp_path / "basis.npz", list(angular_list), alpha=ALPHA, step=STEP, rcut=RCUT
    )
    coords = _positions() if positions is None else positions
    cell_matrix = _cell() if cell is None else cell
    mapping = np.zeros(coords.shape[0], dtype=np.int64)
    cutoffs = np.full(coords.shape[0], RCUT)
    pairs = build_neighbor_pairs(coords, lattice, cutoffs)
    radial_order, angular_order = calc_sphere_orders(max(angular_list), FIELD_G_MAX, RCUT)
    cache = SphericalGridCache()
    resolved_field = _field_grid(grid_size, cell_size) if field is None else field
    blocks = assemble_potential_blocks(
        [basis], mapping, coords, lattice, pairs, resolved_field,
        cell_matrix, cache, radial_order, angular_order,
    )
    return basis, coords, pairs, blocks, cache


def test_potential_block_matches_pw_canonical_reference(tmp_path):
    basis, coords, pairs, blocks, cache = _pair_blocks(tmp_path, [0, 1], 193)
    cell = _cell()
    canonical = _canonical_field(_field_grid(193), cell)
    sample = coords[:1] + np.array([[0.3, -0.4, 0.7], [-1.1, 0.2, 0.5]])
    # 场 buffer 的 PW canonical 表示与解析场一致（证明参照就是同 buffer 内容）。
    assert np.max(np.abs(canonical(sample) - _analytic_field(sample))) < 1e-11
    worst = 0.0
    for pair_index in range(pairs[0].size):
        atom_i = int(pairs[0][pair_index])
        atom_j = int(pairs[1][pair_index])
        offset = pairs[2][pair_index]
        vector = coords[atom_j] + offset.astype(np.float64) @ cell - coords[atom_i]
        reference = _direct_potential_block(
            basis, vector, coords[atom_j] + offset.astype(np.float64) @ cell, canonical
        )
        key = (atom_i, atom_j, tuple(int(value) for value in offset))
        relative = float(
            np.max(np.abs(blocks[key] - reference)) / np.max(np.abs(reference))
        )
        worst = max(worst, relative)
    assert worst < PW_CANONICAL_REL_TOL
    # 同几何重复装配 ⇒ 球表构建次数保持 1（球格点 setup-once，沿 A1b 计数判据）。
    radial_order, angular_order = calc_sphere_orders(1, FIELD_G_MAX, RCUT)
    repeated = assemble_potential_blocks(
        [basis], np.zeros(coords.shape[0], dtype=np.int64), coords, None, pairs,
        _field_grid(193), cell, cache, radial_order, angular_order,
    )
    assert cache.build_count == 1
    assert all(np.array_equal(blocks[key], repeated[key]) for key in blocks)


def test_pure_potential_constant_field_matches_independent_reference(tmp_path):
    basis, coords, pairs, blocks, _ = _pair_blocks(tmp_path, [0, 1], 17)
    cell = _cell()
    constant = np.full((17, 17, 17), 1.3, dtype=np.float64)
    mapping = np.zeros(coords.shape[0], dtype=np.int64)
    cache = SphericalGridCache()
    radial_order, angular_order = calc_sphere_orders(1, FIELD_G_MAX, RCUT)
    const_blocks = assemble_potential_blocks(
        [basis], mapping, coords, None, pairs, constant, cell, cache,
        radial_order, angular_order,
    )
    gaunt = build_gaunt_table(1)
    table = build_two_center_table([basis])
    table_blocks = assemble_pair_blocks([basis], mapping, gaunt, table, coords, None, pairs)
    for key, overlap in table_blocks["overlap"].items():
        relative = float(
            np.max(np.abs(const_blocks[key] - 1.3 * overlap)) / np.max(np.abs(overlap))
        )
        assert relative < PURE_QUADRATURE_REL_TOL
    reference = _direct_potential_block(
        basis, coords[1] - coords[0], coords[1],
        lambda points: np.full(points.shape[0], 1.3),
    )
    direct_relative = float(
        np.max(np.abs(const_blocks[(0, 1, (0, 0, 0))] - reference))
        / np.max(np.abs(reference))
    )
    assert direct_relative < PURE_QUADRATURE_REL_TOL


def test_truncation_outside_ket_sphere_contributes_exactly_zero(tmp_path):
    basis, coords, pairs, blocks, _ = _pair_blocks(tmp_path, [0, 1], 129)
    cell = _cell()
    canonical = _canonical_field(_field_grid(129), cell)
    vector = coords[1] - coords[0]
    inner = _direct_potential_block(basis, vector, coords[1], canonical, outer_radius=RCUT)
    outer = _direct_potential_block(basis, vector, coords[1], canonical, outer_radius=2.0 * RCUT)
    # φ_ν 在 rcut 外恒零 ⇒ 扩大积分球到 2·rcut 不改变积分（球外贡献精确 0）。
    assert np.max(np.abs(outer - inner)) / np.max(np.abs(inner)) < TRUNCATION_REL_TOL
    assert np.max(np.abs(blocks[(0, 1, (0, 0, 0))] - inner)) / np.max(np.abs(inner)) < 1e-7
    # 距离 ≥ rcut_i + rcut_j 的对被跳过（块集里不存在、贡献精确零）。
    far = np.array([[1.0, 1.0, 1.0], [13.0, 13.0, 13.0]], dtype=np.float64)
    far_pairs = build_neighbor_pairs(far, None, np.full(2, RCUT))
    assert not any(int(a) != int(b) for a, b in zip(far_pairs[0], far_pairs[1]))
    far_blocks = assemble_potential_blocks(
        [basis], np.zeros(2, dtype=np.int64), far, None, far_pairs, _field_grid(17), cell,
        SphericalGridCache(), 40, 19,
    )
    assert all(atom_i == atom_j for atom_i, atom_j, _ in far_blocks)


def test_interpolation_floor_and_cubic_convergence():
    cell = _cell()
    sphere_points, _ = build_spherical_grid(40, 19, RCUT)
    points = np.ascontiguousarray(sphere_points + _positions()[0])
    floors = {}
    for grid_size in (65, 129):
        field = _field_grid(grid_size)
        canonical = _canonical_field(field, cell)
        handle = build_interpolator(field, cell)
        interpolated = interpolate_grid(handle, points)
        exact = canonical(points)
        assert np.max(np.abs(exact - _analytic_field(points))) < 1e-11
        floors[grid_size] = float(
            np.max(np.abs(interpolated - exact)) / np.max(np.abs(exact))
        )
    # 设计陈述 ~2.2e-7 同量级（N=65 实测 ~4.2e-7）；三次样条 h⁴ 收敛（±2 倍误差）。
    assert 5e-8 < floors[65] < 2e-6
    assert floors[129] < floors[65] / 8.0


def test_periodic_mirror_blocks_match_reference_and_swap_symmetry(tmp_path):
    cell = np.ascontiguousarray(np.diag([20.0] * 3))
    positions = np.array([[1.0, 10.0, 10.0], [19.7, 10.4, 9.8]], dtype=np.float64)
    basis, coords, pairs, blocks, _ = _pair_blocks(
        tmp_path, [0], 193, positions=positions, lattice=cell, cell=cell,
        cell_size=20.0, field=_field_1d(193, 20.0),
    )
    assert pairs[0].size > 0 and np.any(pairs[2] != 0)
    canonical = _canonical_field(_field_1d(193, 20.0), cell)
    checked = 0
    for pair_index in range(pairs[0].size):
        atom_i = int(pairs[0][pair_index])
        atom_j = int(pairs[1][pair_index])
        offset = pairs[2][pair_index]
        key = (atom_i, atom_j, tuple(int(value) for value in offset))
        inverse = (atom_j, atom_i, tuple(int(-value) for value in offset))
        if inverse in blocks:
            # 实周期场的平移对称：两对球心不同导致求积节点不同，残差为求积误差量级。
            assert np.allclose(blocks[key].T, blocks[inverse], rtol=1e-5, atol=1e-9)
        if np.any(offset != 0) and checked == 0:
            vector = coords[atom_j] + offset.astype(np.float64) @ cell - coords[atom_i]
            ket_center = coords[atom_j] + offset.astype(np.float64) @ cell
            reference = _direct_potential_block(basis, vector, ket_center, canonical)
            relative = float(
                np.max(np.abs(blocks[key] - reference)) / np.max(np.abs(reference))
            )
            assert relative < PW_CANONICAL_REL_TOL
            checked += 1
    assert checked == 1


def test_end_to_end_hamiltonian_eigenvalues_match_dense_reference(tmp_path):
    basis = gaussian_basis(
        tmp_path / "basis.npz", [0], alpha=ALPHA, step=STEP, rcut=RCUT
    )
    coords = _positions()
    cell = _cell()
    mapping = np.zeros(coords.shape[0], dtype=np.int64)
    cutoffs = np.full(coords.shape[0], RCUT)
    pairs = build_neighbor_pairs(coords, None, cutoffs)
    gaunt = build_gaunt_table(0)
    table = build_two_center_table([basis])
    table_blocks = assemble_pair_blocks([basis], mapping, gaunt, table, coords, None, pairs)
    radial_order, angular_order = calc_sphere_orders(0, FIELD_G_MAX, RCUT)
    potential_blocks = assemble_potential_blocks(
        [basis], mapping, coords, None, pairs, _field_grid(129), cell,
        SphericalGridCache(), radial_order, angular_order,
    )
    assert set(potential_blocks) == set(table_blocks["kinetic"])
    blocks = {
        "overlap": table_blocks["overlap"],
        "hamiltonian": add_pair_blocks(table_blocks["kinetic"], potential_blocks),
    }
    matrices = fold_to_k(blocks, None, None, [basis], mapping)
    eigenpair = solve_generalized(
        matrices["hamiltonian"], matrices["overlap"], 2, method="dense"
    )
    canonical = _canonical_field(_field_grid(129), cell)
    s_ref = np.zeros((2, 2), dtype=np.float64)
    h_ref = np.zeros((2, 2), dtype=np.float64)
    for atom_i in range(2):
        for atom_j in range(2):
            vector = coords[atom_j] - coords[atom_i]
            overlap = direct_two_center(basis, 0, 0, 0, 0, 0, 0, vector, "overlap")
            kinetic = direct_two_center(basis, 0, 0, 0, 0, 0, 0, vector, "kinetic")
            potential = _direct_potential_block(basis, vector, coords[atom_j], canonical)
            s_ref[atom_i, atom_j] = overlap
            h_ref[atom_i, atom_j] = kinetic + float(potential[0, 0])
    reference = eigh(h_ref, s_ref, eigvals_only=True)
    assert np.max(np.abs(calc_dense(matrices["overlap"]) - s_ref)) / np.max(
        np.abs(s_ref)
    ) < 1e-8
    assert np.max(np.abs(calc_dense(matrices["hamiltonian"]) - h_ref)) / np.max(
        np.abs(h_ref)
    ) < 1e-8
    relative = float(
        np.max(np.abs(eigenpair.eigenvalues - reference)) / np.max(np.abs(reference))
    )
    assert relative < END_TO_END_EIG_REL_TOL
    assert eigenpair.converged
