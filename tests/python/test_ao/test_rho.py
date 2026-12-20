"""AO 密度矩阵与 ρ/V 场单测（wave-23/A3 阶段 1–2 数值判据）。

独立参照不消费被测模块内部公式：解析高斯积/点值、核心实球谐独立 AO 点值、解析余弦场 V_H、
解析合成赝势 ``V_loc(G)`` 与 UPF ``G=0`` α_Z 公式。容差全部实测钉死（见 A3 卡自测记录）。
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from adm.ao import (
    AoDensityMatrix,
    build_density_matrix,
    calc_orbital_grid_values,
    calc_rho_grid,
    calc_hartree_potential_grid,
    calc_local_potential_g,
    calc_total_potential_grid,
    run_minimal_loop,
)
from adm.ao.angular import build_gaunt_table
from adm.ao.blocks import assemble_pair_blocks, fold_to_k
from adm.ao.neighbors import build_neighbor_pairs
from adm.ao.solve import AoEigenPair
from adm.ao.sparse import calc_dense
from adm.ao.two_center import build_two_center_table
from adm.io import read_upf
from adm.scf.planewave import enumerate_planewaves

from .a3_helpers import (
    ALPHA,
    CELL_SIZE,
    POSITIONS,
    RCUT,
    STEP,
    analytic_local_potential_g,
    direct_orbital_values,
    get_cell,
    grid_points,
    smooth_pseudopotential,
)
from .conftest import gaussian_basis

#: 实测钉死（A3 记录）：s-only 点值对解析高斯公式最坏相对 8.0e-11。
RHO_ANALYTIC_REL_TOL = 1e-8
#: 实测钉死：N=33 网格电荷积分相对解析值 3.0e-10（门 1e-8）。
RHO_CHARGE_REL_TOL = 1e-8
#: 实测钉死：s+p 密度对独立直评相对 4.7e-18（门 1e-10）；电荷积分对占据和 9e-9 相对。
RHO_INDEPENDENT_REL_TOL = 1e-10
RHO_SP_CHARGE_REL_TOL = 1e-7
#: 实测钉死：解析余弦场 V_H 与 FFT 通道差 8.9e-15（门 1e-12）。
VH_ANALYTIC_ABS_TOL = 1e-12
#: 实测钉死：平滑合成赝势 vloc_g 对解析式最坏绝对差 3.05e-7（门 2e-6）。
VLOC_ANALYTIC_ABS_TOL = 2e-6
H_PP_PATH = Path(__file__).resolve().parents[2] / "data" / "H.LDA.UPF"


def _s_basis(tmp_path, name="s_basis.npz"):
    return gaussian_basis(tmp_path / name, [0], alpha=ALPHA, step=STEP, rcut=RCUT)


def _sp_basis(tmp_path, name="sp_basis.npz"):
    return gaussian_basis(tmp_path / name, [0, 1], alpha=ALPHA, step=STEP, rcut=RCUT)


def _pairs(cell):
    return build_neighbor_pairs(POSITIONS, cell, np.full(POSITIONS.shape[0], RCUT))


def _mapping():
    return np.zeros(POSITIONS.shape[0], dtype=np.int64)


def _grid_shape(cutoff_hartree: float) -> tuple[int, int, int]:
    pws = enumerate_planewaves(get_cell(), cutoff_hartree)
    return tuple(int(count) for count in pws["grid_shape"])


def test_build_density_matrix_from_eigenpair():
    coefficients = np.array([[0.8, 0.6], [0.6, -0.8]], dtype=np.float64)
    occupations = np.array([1.5, 0.5])
    eigenpair = AoEigenPair(
        eigenvalues=np.array([1.0, 2.0]),
        coefficients=coefficients,
        residuals=np.zeros(2),
        converged=True,
        route="dense",
    )
    density = build_density_matrix(eigenpair, occupations)
    assert isinstance(density, AoDensityMatrix)
    expected = (coefficients * occupations[np.newaxis, :]) @ coefficients.T
    assert np.array_equal(density.matrix, expected)
    assert density.n_electrons == pytest.approx(2.0)
    assert np.trace(density.matrix) == pytest.approx(2.0)
    # D 半正定（特征值 ≥ 0）且对角元 ≥ 0
    assert np.linalg.eigvalsh(density.matrix).min() > -1e-15
    with pytest.raises(ValueError):
        build_density_matrix(eigenpair, np.array([1.5, 0.5, 0.1]))
    with pytest.raises(ValueError):
        build_density_matrix(eigenpair, np.array([-1.0, 1.0]))
    with pytest.raises(ValueError):
        build_density_matrix(eigenpair, np.array([np.nan, 1.0]))
    with pytest.raises(ValueError):
        build_density_matrix(
            AoEigenPair(np.array([1.0]), np.array([1.0]), np.zeros(1), True, "dense"),
            np.array([1.0]),
        )


def test_rho_charge_conservation_and_analytic_gaussian(tmp_path):
    basis = _s_basis(tmp_path)
    cell = get_cell()
    mapping = _mapping()
    pairs = _pairs(cell)
    eigenpair = run_minimal_loop([basis], mapping, POSITIONS, lattice=cell, n_bands=2, method="dense")
    occupations = np.array([1.7, 0.3])
    density = build_density_matrix(eigenpair, occupations)
    scale = float(basis.arrays["radial_chi_0"][0])
    point_factor = scale * scale / (4.0 * math.pi)
    integral_factor = point_factor * (math.pi / (2.0 * ALPHA)) ** 1.5
    separation = float(np.linalg.norm(POSITIONS[1] - POSITIONS[0]))
    analytic_charge = integral_factor * (
        density.matrix[0, 0]
        + density.matrix[1, 1]
        + 2.0 * density.matrix[0, 1] * math.exp(-ALPHA * separation**2 / 2.0)
    )
    # 解析重叠矩阵对 A1 双中心表（独立路线）逐元吻合。
    gaunt = build_gaunt_table(0)
    table = build_two_center_table([basis])
    blocks = assemble_pair_blocks([basis], mapping, gaunt, table, POSITIONS, cell, pairs)
    overlap = calc_dense(fold_to_k({"s": blocks["overlap"]}, cell, None, [basis], mapping)["s"])
    analytic_overlap = integral_factor * math.exp(-ALPHA * separation**2 / 2.0)
    assert overlap[0, 1] == pytest.approx(analytic_overlap, rel=1e-9)
    assert overlap[0, 0] == pytest.approx(integral_factor, rel=1e-9)
    assert float(np.sum(density.matrix * overlap.T)) == pytest.approx(occupations.sum(), rel=1e-12)

    volume = CELL_SIZE**3
    errors = {}
    for size in (17, 33):
        shape = (size, size, size)
        rho = calc_rho_grid([basis], mapping, POSITIONS, cell, pairs, density, shape, cell)
        integral = float(np.sum(rho) * volume / float(size**3))
        errors[size] = abs(integral - analytic_charge) / analytic_charge
        assert np.all(np.isfinite(rho))
        assert rho.min() >= -1e-12 * rho.max()
    assert errors[33] < RHO_CHARGE_REL_TOL
    assert errors[17] > 100.0 * errors[33]  # 网格收敛（加密 2× 误差骤降）

    shape = (33, 33, 33)
    rho = calc_rho_grid([basis], mapping, POSITIONS, cell, pairs, density, shape, cell)
    points = grid_points(shape, cell)
    radius_0 = np.linalg.norm(points - POSITIONS[0], axis=1)
    radius_1 = np.linalg.norm(points - POSITIONS[1], axis=1)
    analytic = point_factor * (
        density.matrix[0, 0] * np.exp(-2.0 * ALPHA * radius_0**2)
        + density.matrix[1, 1] * np.exp(-2.0 * ALPHA * radius_1**2)
        + 2.0 * density.matrix[0, 1] * np.exp(-ALPHA * (radius_0**2 + radius_1**2))
    )
    mask = analytic > 1e-4 * analytic.max()
    relative = float(np.max(np.abs(rho[mask] - analytic[mask])) / analytic.max())
    assert relative < RHO_ANALYTIC_REL_TOL


def test_rho_matches_independent_direct_reference_sp_basis(tmp_path):
    basis = _sp_basis(tmp_path)
    cell = get_cell()
    mapping = _mapping()
    pairs = _pairs(cell)
    eigenpair = run_minimal_loop([basis], mapping, POSITIONS, lattice=cell, n_bands=4, method="dense")
    occupations = np.array([2.0, 1.0, 0.5, 0.0])
    density = build_density_matrix(eigenpair, occupations)
    shape = (33, 33, 33)
    rho = calc_rho_grid([basis], mapping, POSITIONS, cell, pairs, density, shape, cell)
    assert rho.min() >= -1e-12 * rho.max()
    integral = float(np.sum(rho) * CELL_SIZE**3 / float(np.prod(shape)))
    assert abs(integral - occupations.sum()) / occupations.sum() < RHO_SP_CHARGE_REL_TOL

    points = grid_points(shape, cell)
    generator = np.random.default_rng(3)
    indices = generator.choice(points.shape[0], 60, replace=False)
    selected = points[indices]
    orbitals = []
    for atom in range(POSITIONS.shape[0]):
        orbitals.append(direct_orbital_values(basis, selected - POSITIONS[atom]))
    reference = np.zeros(indices.size)
    for atom_i in range(POSITIONS.shape[0]):
        for atom_j in range(POSITIONS.shape[0]):
            block = density.matrix[atom_i * 4 : (atom_i + 1) * 4, atom_j * 4 : (atom_j + 1) * 4]
            reference += np.einsum("mn,mk,nk->k", block, orbitals[atom_i], orbitals[atom_j])
    relative = float(np.max(np.abs(rho[indices] - reference)) / np.max(np.abs(reference)))
    assert relative < RHO_INDEPENDENT_REL_TOL

    values = calc_orbital_grid_values([basis], mapping, POSITIONS, cell, pairs, shape, cell)
    assert set(values) == {(0, (0, 0, 0)), (1, (0, 0, 0))}
    repeated = calc_rho_grid(
        [basis], mapping, POSITIONS, cell, pairs, density, shape, cell, orbital_values=values
    )
    assert np.array_equal(rho, repeated)


def test_rho_and_grid_values_reject_bad_inputs(tmp_path):
    basis = _s_basis(tmp_path)
    cell = get_cell()
    mapping = _mapping()
    pairs = _pairs(cell)
    shape = (17, 17, 17)
    identity = np.eye(2)
    with pytest.raises(ValueError, match="real density matrix"):
        calc_rho_grid([basis], mapping, POSITIONS, cell, pairs, identity.astype(complex), shape, cell)
    with pytest.raises(ValueError, match="density matrix shape"):
        calc_rho_grid([basis], mapping, POSITIONS, cell, pairs, np.eye(3), shape, cell)
    with pytest.raises(ValueError, match="must match lattice"):
        calc_rho_grid([basis], mapping, POSITIONS, np.diag([10.0, 14.0, 14.0]), pairs,
                      identity, shape, cell)
    with pytest.raises(ValueError, match="missing entry"):
        calc_rho_grid([basis], mapping, POSITIONS, cell, pairs, identity, shape, cell,
                      orbital_values={})
    with pytest.raises(ValueError, match="grid_shape"):
        calc_rho_grid([basis], mapping, POSITIONS, cell, pairs, identity, (17, 17), cell)


def test_hartree_potential_matches_analytic_cosine():
    cell = get_cell()
    pws = enumerate_planewaves(cell, 6.0)
    shape = tuple(int(count) for count in pws["grid_shape"])
    npt = int(pws["npt"])
    g2 = pws["g2"]
    volume = float(pws["volume"])
    points = grid_points(shape, cell)
    wave = 2.0 * math.pi / CELL_SIZE
    density = 1.0 + 0.2 * np.cos(wave * points[:, 0])
    rho_g, vh_g = calc_hartree_potential_grid(density, g2, shape)
    assert vh_g[0] == 0.0  # G=0 背景中性化精确置零
    assert rho_g[0] == pytest.approx(1.0, abs=1e-13)
    # 唯一非零密度分量 G = ±b1（|G|² = wave²）：ρ(G)=0.1、V_H(G)=4π·0.1/G²。
    g1_sq = wave * wave
    nonzero = np.abs(vh_g) > 1e-12
    assert int(np.count_nonzero(nonzero)) == 2
    assert np.allclose(vh_g[nonzero], 4.0 * math.pi * 0.1 / g1_sq, rtol=1e-12)
    vh_r = calc_total_potential_grid(vh_g, np.zeros(npt), np.zeros(npt), shape)
    analytic = 2.0 * (4.0 * math.pi * 0.1 / g1_sq) * np.cos(wave * points[:, 0])
    assert float(np.max(np.abs(vh_r - analytic))) < VH_ANALYTIC_ABS_TOL
    assert abs(float(np.mean(vh_r))) < 1e-13
    # Parseval：E_H = ½ΩRe⟨ρ(G),V_H(G)⟩ = ½(Ω/npt)Σρ·V_H(r)。
    energy_fft = 0.5 * volume * float(np.real(np.vdot(rho_g, vh_g)))
    energy_grid = 0.5 * (volume / npt) * float(np.sum(density * vh_r))
    assert abs(energy_fft - energy_grid) / abs(energy_fft) < 1e-12


def test_total_potential_assembly_and_local_potential_analytic():
    cell = get_cell()
    pws = enumerate_planewaves(cell, 6.0)
    shape = tuple(int(count) for count in pws["grid_shape"])
    npt = int(pws["npt"])
    g_cart = pws["g_cart"]
    g2 = pws["g2"]
    volume = float(pws["volume"])
    pseudopotential = smooth_pseudopotential()
    vloc_g = calc_local_potential_g(g_cart, POSITIONS, pseudopotential, volume)
    analytic = analytic_local_potential_g(g_cart, POSITIONS, volume)
    assert float(np.max(np.abs(vloc_g - analytic))) < VLOC_ANALYTIC_ABS_TOL
    assert abs(vloc_g[0]) > 1e-4  # G=0 有限 α_Z 分量（与 Ewald 成对，必须保留）
    # G=0 常数平移：vloc_g[0] 加 c ⇒ V_total(r) 整体平移 c（Hartree）。
    points = grid_points(shape, cell)
    rho = 1.0 + 0.2 * np.cos(2.0 * math.pi / CELL_SIZE * points[:, 0])
    rho_g, vh_g = calc_hartree_potential_grid(rho, g2, shape)
    vxc = 0.3 * np.cos(2.0 * math.pi / CELL_SIZE * points[:, 2])
    base = calc_total_potential_grid(vh_g, vloc_g, vxc, shape)
    shifted_field = vloc_g.copy()
    shifted_field[0] += 0.123
    shifted = calc_total_potential_grid(vh_g, shifted_field, vxc, shape)
    assert float(np.max(np.abs((shifted - base) - 0.123))) < 1e-12
    with pytest.raises(ValueError, match="vxc_grid shape"):
        calc_total_potential_grid(vh_g, vloc_g, vxc[:-1], shape)
    with pytest.raises(ValueError, match="g2 shape"):
        calc_hartree_potential_grid(rho, g2[:-1], shape)


def test_local_potential_g_zero_matches_upf_formula():
    cell = get_cell()
    pws = enumerate_planewaves(cell, 6.0)
    g_cart = pws["g_cart"]
    volume = float(pws["volume"])
    pseudopotential = read_upf(H_PP_PATH)
    vloc_g = calc_local_potential_g(g_cart, POSITIONS, pseudopotential, volume)
    mesh = pseudopotential["mesh"]
    radii = np.asarray(mesh["r"], dtype=np.float64)
    weights = np.asarray(mesh["rab"], dtype=np.float64)
    local = np.asarray(pseudopotential["local"], dtype=np.float64)
    charge = float(pseudopotential["header"]["z_valence"])
    form_zero = float(np.sum(radii * (radii * local + charge) * weights))
    expected_zero = (4.0 * math.pi / volume) * form_zero * POSITIONS.shape[0]
    assert abs(float(np.real(vloc_g[0])) - expected_zero) < 1e-10 * max(1.0, abs(expected_zero))
    assert abs(float(np.imag(vloc_g[0]))) < 1e-14
    assert abs(float(np.real(vloc_g[0]))) > 1e-6  # 非零有限 α_Z
    with pytest.raises(ValueError, match="missing required field"):
        calc_local_potential_g(g_cart, POSITIONS, {"local": local}, volume)
