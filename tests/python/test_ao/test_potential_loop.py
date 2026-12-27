"""含势环 AO 端到端单测（wave-23/A3 阶段 3–4 数值判据：PW canonical 对拍/配对/换算/生命周期）。

容差全部实测钉死（A3 卡自测记录）：
- 平滑合成赝势系统（N=97 辅助网格）：本征值 1.04e-6 Ha、势块 1.24e-6 rel、能量恒等式 2.19e-6；
- 真实 ``H.LDA.UPF`` 局域赝势系统（N=65 网格，逐核平滑插值地板）：本征值 2.15e-5 Ha、
  势块 2.15e-5 rel、恒等式 3.13e-5（误差主导 = W2 三次样条插值硬核局部势，h⁴ 收敛）；
- 端到端总能量对 PW oracle（同密度 buffer）：6.2e-8 Ha（两路只差动能矩阵元表 vs FFT 表象）。
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from adm.ao import (
    AoSetupCache,
    HARTREE_TO_RYDBERG,
    assemble_energy_terms,
    calc_kinetic_energy,
    calc_rydberg_field,
    run_minimal_loop,
    run_potential_loop,
)
from adm.ao.angular import build_gaunt_table
from adm.ao.blocks import add_pair_blocks, assemble_pair_blocks, fold_to_k
from adm.ao.neighbors import build_neighbor_pairs
from adm.ao.potential import SphericalGridCache, assemble_potential_blocks
from adm.ao.solve import solve_dense_generalized, solve_generalized
from adm.ao.sparse import calc_dense
from adm.ao.two_center import build_two_center_table
from adm.io import read_upf
from adm.scf.ewald import calc_ewald_energy
from adm.scf.planewave import enumerate_planewaves

from .a3_helpers import (
    ALPHA,
    CELL_SIZE,
    POSITIONS,
    RCUT,
    STEP,
    analytic_local_potential_g,
    canonical_ao_matrices,
    direct_ewald_terms,
    get_cell,
    grid_points,
    smooth_pseudopotential,
)
from .conftest import gaussian_basis

#: 平滑合成赝势系统（cutoff 54 Ha → 97³ 辅助网格）：实测钉死 + ~4× 余量。
SMOOTH_EVAL_ABS_TOL_HA = 5e-6
SMOOTH_BLOCK_REL_TOL = 5e-6
SMOOTH_IDENTITY_ABS_TOL = 1e-5
SMOOTH_OVERLAP_ABS_TOL = 1e-8
SMOOTH_KINETIC_REL_TOL = 1e-6
SMOOTH_CHARGE_ABS_TOL = 1e-8
#: 真实 H.LDA.UPF 系统（cutoff 24 Ha → 65³ 网格）：实测钉死（硬核局部势插值地板）。
REAL_EVAL_ABS_TOL_HA = 1e-4
REAL_BLOCK_REL_TOL = 1e-4
REAL_IDENTITY_ABS_TOL = 2e-4
REAL_CHARGE_ABS_TOL = 1e-7
#: 端到端总能量对 PW oracle：实测钉死 6.2e-8（门 1e-6）。
TOTAL_ENERGY_ABS_TOL = 1e-6
#: Ewald 四项直接求和 vs 既有 kernel：实测同一 α 下 0（门 1e-10）；α 自动 vs 2.0 实测 <1e-7（门 1e-6）。
EWALD_FOUR_TERM_TOL = 1e-10
EWALD_ALPHA_TOL = 1e-6
#: 恒定势平移 = c·S 关系：实测 2.7e-13（门 1e-9）。
CONSTANT_SHIFT_TOL = 1e-9
#: Hartree→Ry 边界换算：实测 ×2 关系逐位（门 1e-12）；未换算出错路径差 0.69 Ha（门 1e-3）。
RYDBERG_REL_TOL = 1e-12
UNCONVERTED_PATH_MIN_ERROR = 1e-3
H_PP_PATH = Path(__file__).resolve().parents[2] / "data" / "H.LDA.UPF"
SMOOTH_CUTOFF = 54.0
REAL_CUTOFF = 24.0
SPHERE_ORDERS = (62, 59)


@pytest.fixture(scope="module")
def smooth_basis(tmp_path_factory):
    directory = tmp_path_factory.mktemp("a3-smooth")
    return gaussian_basis(directory / "basis.npz", [0], alpha=ALPHA, step=STEP, rcut=RCUT)


@pytest.fixture(scope="module")
def smooth_run(smooth_basis):
    cell = get_cell()
    mapping = np.zeros(POSITIONS.shape[0], dtype=np.int64)
    cache = AoSetupCache()
    spheres = SphericalGridCache()
    result = run_potential_loop(
        [smooth_basis],
        mapping,
        POSITIONS,
        cell,
        SMOOTH_CUTOFF,
        smooth_pseudopotential(),
        2.0,
        lattice=cell,
        n_bands=2,
        smearing_sigma=1e-3,
        method="dense",
        cache=cache,
        sphere_cache=spheres,
        radial_order=SPHERE_ORDERS[0],
        angular_order=SPHERE_ORDERS[1],
        max_iter=50,
        tol_drho=1e-10,
    )
    return {"result": result, "cache": cache, "spheres": spheres, "basis": smooth_basis}


@pytest.fixture(scope="module")
def real_run(tmp_path_factory):
    directory = tmp_path_factory.mktemp("a3-real")
    basis = gaussian_basis(directory / "basis.npz", [0], alpha=ALPHA, step=STEP, rcut=RCUT)
    cell = get_cell()
    mapping = np.zeros(POSITIONS.shape[0], dtype=np.int64)
    result = run_potential_loop(
        [basis],
        mapping,
        POSITIONS,
        cell,
        REAL_CUTOFF,
        read_upf(H_PP_PATH),
        2.0,
        lattice=cell,
        n_bands=2,
        smearing_sigma=1e-3,
        method="dense",
        max_iter=50,
        tol_drho=1e-10,
    )
    return {"result": result, "basis": basis}


def _folded_dense(blocks, key, basis):
    mapping = np.zeros(POSITIONS.shape[0], dtype=np.int64)
    matrices = fold_to_k({key: blocks}, get_cell(), None, [basis], mapping)
    return calc_dense(matrices[key])


def test_potential_loop_matches_pw_oracle_smooth(smooth_basis, smooth_run):
    result = smooth_run["result"]
    assert result["converged"] is True
    assert result["n_iterations"] <= 20
    assert result["drho"] <= 1e-10
    assert abs(result["charge"] - 2.0) < SMOOTH_CHARGE_ABS_TOL
    rho = result["rho_final_grid"]
    assert rho.min() >= -1e-12 * rho.max()

    cell = get_cell()
    overlap_or, kinetic_or, potential_or = canonical_ao_matrices(
        smooth_basis, POSITIONS, cell, result["grid_shape"], result["v_total_grid"]
    )
    oracle = solve_dense_generalized(
        kinetic_or + HARTREE_TO_RYDBERG * potential_or, overlap_or, 2
    )
    eigen_ha = 0.5 * result["eigenpair"].eigenvalues
    eigen_oracle_ha = 0.5 * oracle.eigenvalues
    assert float(np.max(np.abs(eigen_ha - eigen_oracle_ha))) < SMOOTH_EVAL_ABS_TOL_HA

    overlap_ao = calc_dense(result["matrices"]["overlap"])
    assert float(np.max(np.abs(overlap_ao - overlap_or))) < SMOOTH_OVERLAP_ABS_TOL
    table = build_two_center_table([smooth_basis])
    pairs = build_neighbor_pairs(POSITIONS, cell, np.full(POSITIONS.shape[0], RCUT))
    gaunt = build_gaunt_table(0)
    mapping = np.zeros(POSITIONS.shape[0], dtype=np.int64)
    table_blocks = assemble_pair_blocks(
        [smooth_basis], mapping, gaunt, table, POSITIONS, cell, pairs
    )
    kinetic_ao = _folded_dense(table_blocks["kinetic"], "kinetic", smooth_basis)
    relative_kinetic = float(
        np.max(np.abs(kinetic_ao - kinetic_or)) / np.max(np.abs(kinetic_or))
    )
    assert relative_kinetic < SMOOTH_KINETIC_REL_TOL
    potential_ao_ha = 0.5 * calc_dense(
        fold_to_k({"v": result["potential_blocks"]}, cell, None, [smooth_basis], mapping)["v"]
    )
    relative_potential = float(
        np.max(np.abs(potential_ao_ha - potential_or)) / np.max(np.abs(potential_or))
    )
    assert relative_potential < SMOOTH_BLOCK_REL_TOL

    terms = result["energy_terms"]
    identity = (
        terms["band"] - terms["hartree"] - terms["rho_vxc"] + terms["xc"] + terms["ewald"]
    )
    assert abs(identity - result["total_energy"]) < SMOOTH_IDENTITY_ABS_TOL

    oracle_kinetic = calc_kinetic_energy(result["density"], kinetic_or)
    oracle_band = float(np.sum(result["occupations"] * eigen_oracle_ha))
    oracle_terms, oracle_total, _ = assemble_energy_terms(
        result["rho_g"],
        result["vh_g"],
        result["vloc_g"],
        result["rho_grid"],
        result["rho_grid"],
        result["exc_grid"],
        result["vxc_grid"],
        result["volume"],
        oracle_kinetic,
        oracle_band,
        result["ewald_energy"],
        entropy=result["entropy"],
        smearing_sigma=1e-3,
    )
    assert abs(result["total_energy"] - oracle_total) < TOTAL_ENERGY_ABS_TOL
    for key in ("vloc", "hartree", "xc", "ewald", "nonlocal"):
        assert abs(terms[key] - oracle_terms[key]) < 1e-12
    assert abs(terms["band"] - oracle_terms["band"]) < SMOOTH_IDENTITY_ABS_TOL


def test_energy_terms_match_independent_canonical_formulas(smooth_run):
    result = smooth_run["result"]
    shape = result["grid_shape"]
    npt = int(np.prod(shape))
    volume = result["volume"]
    g2 = result["g2"]
    rho = result["rho_grid"]

    # 独立 numpy FFT + 文档公式的 ρ(G)、V_H(G)（不调 AO 封装）。
    rho_g = np.fft.fftn(rho.reshape(shape)).reshape(-1) / float(npt)
    assert float(np.max(np.abs(rho_g - result["rho_g"]))) < 1e-13
    vh_g = np.zeros_like(rho_g)
    nonzero = g2 > 0.0
    vh_g[nonzero] = 4.0 * math.pi * rho_g[nonzero] / g2[nonzero]
    assert vh_g[0] == 0.0
    assert float(np.max(np.abs(vh_g - result["vh_g"]))) < 1e-12

    terms = result["energy_terms"]
    e_vloc = volume * float(np.real(np.vdot(rho_g, result["vloc_g"])))
    e_hartree = 0.5 * volume * float(np.real(np.vdot(rho_g, vh_g)))
    e_xc = (volume / float(npt)) * float(np.sum(rho * result["exc_grid"]))
    assert abs(terms["vloc"] - e_vloc) < 1e-10
    assert abs(terms["hartree"] - e_hartree) < 1e-10
    assert abs(terms["xc"] - e_xc) < 1e-12
    assert terms["nonlocal"] == 0.0
    assert abs(terms["band"] - float(np.sum(result["occupations"] * 0.5 * result["eigenpair"].eigenvalues))) < 1e-12
    total_terms = sum(terms[key] for key in ("kinetic", "vloc", "hartree", "xc", "nonlocal", "ewald"))
    assert abs(total_terms - result["total_energy"]) < 1e-12

    # Ewald 四项成对：独立四项求和 vs 既有 kernel（同 α）与自动 α。
    cell = get_cell()
    charges = np.full(POSITIONS.shape[0], 1.0)
    cutoff_rho = 4.0 * SMOOTH_CUTOFF
    four = direct_ewald_terms(cell, POSITIONS, charges, cutoff_rho, alpha=2.0)
    kernel = calc_ewald_energy(cell, POSITIONS, charges, cutoff_rho, alpha=2.0)
    assert abs(four["total"] - kernel) < EWALD_FOUR_TERM_TOL
    assert abs(result["ewald_energy"] - four["total"]) < EWALD_ALPHA_TOL
    for component in ("real", "reciprocal", "background", "self"):
        assert np.isfinite(four[component]) and four[component] != 0.0

    # G=0 / α_Z 成对：G=0 置零 vloc 只精确改变 E_vloc 的 N_e·V_loc(0) 项；常数平移 = c·S。
    alpha_z = float(np.real(result["vloc_g"][0]))
    analytic_vloc = analytic_local_potential_g(result["g_cart"], POSITIONS, volume)
    assert abs(alpha_z - float(np.real(analytic_vloc[0]))) < 2e-6
    assert abs(alpha_z) > 1e-4
    assert abs(rho_g[0] - 2.0 / volume) < 1e-12  # G=0 电荷 = N_e/Ω
    vloc_zero = result["vloc_g"].copy()
    vloc_zero[0] = 0.0
    e_vloc_zero = volume * float(np.real(np.vdot(rho_g, vloc_zero)))
    # 实测 1.07e-11（ρ(G=0) 的 FFT 舍入）；门 1e-9。
    assert abs((e_vloc - e_vloc_zero) - 2.0 * alpha_z) < 1e-9

    cell_basis = smooth_run["basis"]
    pairs = build_neighbor_pairs(POSITIONS, cell, np.full(POSITIONS.shape[0], RCUT))
    mapping = np.zeros(POSITIONS.shape[0], dtype=np.int64)
    base_blocks = {}
    shifted_blocks = {}
    base_field = np.ascontiguousarray(
        calc_rydberg_field(result["v_total_grid"]).reshape(shape)
    )
    shifted_field = np.ascontiguousarray(
        calc_rydberg_field(result["v_total_grid"] - alpha_z).reshape(shape)
    )
    for label, field, target in (
        ("base", base_field, base_blocks),
        ("shift", shifted_field, shifted_blocks),
    ):
        blocks = assemble_potential_blocks(
            [cell_basis], mapping, POSITIONS, cell, pairs, field, cell,
            smooth_run["spheres"], SPHERE_ORDERS[0], SPHERE_ORDERS[1],
        )
        target.update(blocks)
    overlap = _folded_dense(
        assemble_pair_blocks(
            [cell_basis], mapping, build_gaunt_table(0), build_two_center_table([cell_basis]),
            POSITIONS, cell, pairs,
        )["overlap"],
        "s",
        cell_basis,
    )
    difference = np.zeros((2, 2))
    for key, block in shifted_blocks.items():
        difference[key[0], key[1]] = (block[0, 0] - base_blocks[key][0][0]) / HARTREE_TO_RYDBERG
    assert float(np.max(np.abs(difference + alpha_z * overlap))) < CONSTANT_SHIFT_TOL


def test_real_h_pseudopotential_end_to_end(real_run):
    result = real_run["result"]
    basis = real_run["basis"]
    assert result["converged"] is True
    assert abs(result["charge"] - 2.0) < REAL_CHARGE_ABS_TOL
    assert result["rho_final_grid"].min() >= -1e-12 * result["rho_final_grid"].max()

    cell = get_cell()
    overlap_or, kinetic_or, potential_or = canonical_ao_matrices(
        basis, POSITIONS, cell, result["grid_shape"], result["v_total_grid"]
    )
    oracle = solve_dense_generalized(
        kinetic_or + HARTREE_TO_RYDBERG * potential_or, overlap_or, 2
    )
    eigen_ha = 0.5 * result["eigenpair"].eigenvalues
    oracle_ha = 0.5 * oracle.eigenvalues
    assert float(np.max(np.abs(eigen_ha - oracle_ha))) < REAL_EVAL_ABS_TOL_HA

    mapping = np.zeros(POSITIONS.shape[0], dtype=np.int64)
    potential_ao_ha = 0.5 * calc_dense(
        fold_to_k({"v": result["potential_blocks"]}, cell, None, [basis], mapping)["v"]
    )
    relative_potential = float(
        np.max(np.abs(potential_ao_ha - potential_or)) / np.max(np.abs(potential_or))
    )
    assert relative_potential < REAL_BLOCK_REL_TOL

    terms = result["energy_terms"]
    identity = (
        terms["band"] - terms["hartree"] - terms["rho_vxc"] + terms["xc"] + terms["ewald"]
    )
    assert abs(identity - result["total_energy"]) < REAL_IDENTITY_ABS_TOL

    oracle_kinetic = calc_kinetic_energy(result["density"], kinetic_or)
    oracle_band = float(np.sum(result["occupations"] * oracle_ha))
    _, oracle_total, _ = assemble_energy_terms(
        result["rho_g"],
        result["vh_g"],
        result["vloc_g"],
        result["rho_grid"],
        result["rho_grid"],
        result["exc_grid"],
        result["vxc_grid"],
        result["volume"],
        oracle_kinetic,
        oracle_band,
        result["ewald_energy"],
        entropy=result["entropy"],
        smearing_sigma=1e-3,
    )
    assert abs(result["total_energy"] - oracle_total) < TOTAL_ENERGY_ABS_TOL

    # 真实 UPF 的 G=0 α_Z 有限非零，且与直接公式一致。
    mesh = read_upf(H_PP_PATH)["mesh"]
    radii = np.asarray(mesh["r"], dtype=np.float64)
    weights = np.asarray(mesh["rab"], dtype=np.float64)
    local = np.asarray(read_upf(H_PP_PATH)["local"], dtype=np.float64)
    form_zero = float(np.sum(radii * (radii * local + 1.0) * weights))
    expected_zero = (4.0 * math.pi / result["volume"]) * form_zero * POSITIONS.shape[0]
    assert abs(float(np.real(result["vloc_g"][0])) - expected_zero) < 1e-10 * abs(expected_zero)
    assert abs(float(np.real(result["vloc_g"][0]))) > 1e-6
    assert result["vh_g"][0] == 0.0


def test_hartree_to_rydberg_boundary_conversion(tmp_path):
    basis = gaussian_basis(tmp_path / "basis.npz", [0], alpha=ALPHA, step=STEP, rcut=RCUT)
    cell = get_cell()
    mapping = np.zeros(POSITIONS.shape[0], dtype=np.int64)
    pairs = build_neighbor_pairs(POSITIONS, cell, np.full(POSITIONS.shape[0], RCUT))
    pws = enumerate_planewaves(cell, 6.0)
    shape = tuple(int(count) for count in pws["grid_shape"])
    points = grid_points(shape, cell)
    wave = 2.0 * math.pi / CELL_SIZE
    field_ha = 0.5 + 0.4 * np.cos(wave * points[:, 0]) * np.cos(wave * points[:, 1])
    assert np.array_equal(calc_rydberg_field(field_ha), HARTREE_TO_RYDBERG * field_ha)
    blocks_ha = assemble_potential_blocks(
        [basis], mapping, POSITIONS, cell, pairs,
        np.ascontiguousarray(field_ha.reshape(shape)), cell, SphericalGridCache(),
        *SPHERE_ORDERS,
    )
    blocks_ry = assemble_potential_blocks(
        [basis], mapping, POSITIONS, cell, pairs,
        np.ascontiguousarray(calc_rydberg_field(field_ha).reshape(shape)), cell,
        SphericalGridCache(), *SPHERE_ORDERS,
    )
    for key, block in blocks_ha.items():
        assert np.allclose(blocks_ry[key], HARTREE_TO_RYDBERG * block, rtol=1e-14, atol=0.0)
    gaunt = build_gaunt_table(0)
    table = build_two_center_table([basis])
    table_blocks = assemble_pair_blocks([basis], mapping, gaunt, table, POSITIONS, cell, pairs)

    def solve(blocks):
        matrices = fold_to_k(
            {"overlap": table_blocks["overlap"], "hamiltonian": blocks},
            cell, None, [basis], mapping,
        )
        return solve_generalized(
            matrices["hamiltonian"], matrices["overlap"], 2, method="dense"
        )

    half_kinetic = {key: 0.5 * value for key, value in table_blocks["kinetic"].items()}
    eigen_ha = solve(add_pair_blocks(half_kinetic, blocks_ha))
    eigen_ry = solve(add_pair_blocks(table_blocks["kinetic"], blocks_ry))
    assert np.allclose(
        eigen_ry.eigenvalues, HARTREE_TO_RYDBERG * eigen_ha.eigenvalues, rtol=RYDBERG_REL_TOL
    )
    # 不换算（Hartree 场直接喂 Ry 动能）会给出错误谱——钉死换算方向不可省。
    wrong = solve(add_pair_blocks(table_blocks["kinetic"], blocks_ha))
    assert float(np.max(np.abs(wrong.eigenvalues - eigen_ry.eigenvalues))) > UNCONVERTED_PATH_MIN_ERROR

    matrix = np.asarray(eigen_ry.coefficients) @ np.asarray(eigen_ry.coefficients).T
    kinetic_dense = calc_dense(
        fold_to_k({"kinetic": table_blocks["kinetic"]}, cell, None, [basis], mapping)["kinetic"]
    )
    expected = 0.5 * float(np.sum(matrix * kinetic_dense.T))
    assert calc_kinetic_energy(matrix, kinetic_dense) == pytest.approx(expected)


def test_lifecycle_counts_and_geometry_invalidation(smooth_basis):
    cell = get_cell()
    mapping = np.zeros(POSITIONS.shape[0], dtype=np.int64)
    cache = AoSetupCache()
    spheres = SphericalGridCache()
    table = build_two_center_table([smooth_basis])
    pseudopotential = smooth_pseudopotential()
    kwargs = {
        "lattice": cell,
        "n_bands": 2,
        "smearing_sigma": 1e-3,
        "method": "dense",
        "table": table,
        "cache": cache,
        "sphere_cache": spheres,
        "radial_order": 40,
        "angular_order": 23,
        "max_iter": 30,
        "tol_drho": 1e-9,
    }
    first = run_potential_loop(
        [smooth_basis], mapping, POSITIONS, cell, 12.0, pseudopotential, 2.0, **kwargs
    )
    assert first["converged"] is True
    assert cache.neighbors.build_count == 1
    assert cache.gaunt.build_count == 1
    assert spheres.build_count == 1
    repeated = run_potential_loop(
        [smooth_basis], mapping, POSITIONS, cell, 12.0, pseudopotential, 2.0, **kwargs
    )
    assert cache.neighbors.build_count == 1
    assert cache.gaunt.build_count == 1
    assert spheres.build_count == 1
    assert repeated["total_energy"] == pytest.approx(first["total_energy"], rel=1e-14)
    shifted_positions = POSITIONS.copy()
    shifted_positions[0, 0] += 0.01
    moved = run_potential_loop(
        [smooth_basis], mapping, shifted_positions, cell, 12.0, pseudopotential, 2.0, **kwargs
    )
    assert cache.neighbors.build_count == 2
    assert spheres.build_count == 2
    assert cache.gaunt.build_count == 1  # Gaunt 只键控 lmax
    assert abs(moved["total_energy"] - first["total_energy"]) > 1e-9 * abs(
        first["total_energy"]
    )
    # 既有 run_minimal_loop 共享同一份 cache/table，几何未变 → 不再重建。
    loop = run_minimal_loop(
        [smooth_basis], mapping, shifted_positions, lattice=cell, table=table,
        method="dense", cache=cache,
    )
    assert cache.neighbors.build_count == 2
    assert cache.gaunt.build_count == 1
    assert loop.eigenvalues.size == 2


def test_potential_loop_rejects_bad_inputs(smooth_basis):
    cell = get_cell()
    mapping = np.zeros(POSITIONS.shape[0], dtype=np.int64)
    pseudopotential = smooth_pseudopotential()
    with pytest.raises(ValueError, match="must match lattice"):
        run_potential_loop(
            [smooth_basis], mapping, POSITIONS, cell, 12.0, pseudopotential, 2.0,
            lattice=np.diag([10.0, 14.0, 14.0]),
        )
    with pytest.raises(ValueError, match="cutoff_hartree"):
        run_potential_loop(
            [smooth_basis], mapping, POSITIONS, cell, -1.0, pseudopotential, 2.0, lattice=cell
        )
    with pytest.raises(ValueError, match="n_electrons"):
        run_potential_loop(
            [smooth_basis], mapping, POSITIONS, cell, 12.0, pseudopotential, 0.0, lattice=cell
        )
    with pytest.raises(ValueError, match="mix_factor"):
        run_potential_loop(
            [smooth_basis], mapping, POSITIONS, cell, 12.0, pseudopotential, 2.0,
            lattice=cell, mix_factor=0.0,
        )
    with pytest.raises(ValueError, match="rho_core_grid"):
        run_potential_loop(
            [smooth_basis], mapping, POSITIONS, cell, 12.0, pseudopotential, 2.0,
            lattice=cell, rho_core_grid=np.zeros(3),
        )
    with pytest.raises(ValueError):
        # 容量不足（n_bands·2 必须 > n_electrons，否则占据 kernel 无法定 Fermi 能）。
        run_potential_loop(
            [smooth_basis], mapping, POSITIONS, cell, 12.0, pseudopotential, 2.0,
            lattice=cell, n_bands=1,
        )
