"""G1 归约原语门：k 求和密度 / 占据数 / 能量装配 / 残差-收敛-混合（ADR-0039 T5a）。

数值契约以 ``run_scf``（冻结 oracle）为锚：§能量在自洽密度上复现其 ``energy_terms``（逐项对照，
加和顺序由 import 的 privates 固定）；§占据数在 ``σ=0`` 复现固定整数占据、``σ>0`` 与手工 padding
的 ``calc_occ_fermi_entropy`` 对照；§残差/收敛/混合与 ``_calc_drho``/``_check_convergence``/
``mix_rho`` 的解析式一致，且历史一律 caller-owned（返回值传递，不就地改）。
"""

from __future__ import annotations

import numpy as np
import pytest

from adm.scf import (
    calc_ewald_energy,
    calc_occ_fermi_entropy,
    calc_rho_from_core,
    calc_structure_factor,
    fft_g_to_grid,
    mix_rho as kernel_mix_rho,
)
from adm.session import (
    Session,
    accumulate_rho,
    calc_energy,
    calc_drho,
    calc_occupation,
    check_rho_e_conv,
    density_rows,
    init_gplusk_ekin_kb,
    fill_forces_staging,
    calc_vh_vloc_vxc,
    gather_rows,
    mix_rho,
    scatter_rows,
)
from adm.session._layout import mesh_point_count
from si_fixtures import (
    SI_ANGULAR,
    SI_CELL_BOHR,
    SI_CUTOFF_HARTREE,
    SI_CUTOFF_RHO,
    SI_EXPANSION,
    SI_KWEIGHTS,
    SI_NBAND,
    SI_OCCUPATION,
    SI_POSITIONS_BOHR,
    SI_SPECIES_INDEX,
    make_session,
)

ENERGY_TOL = 1e-6
DENSITY_TOL = 1e-6
#: 能量/密度归约 vs run_scf 的相对项（house norm ``atol + SCF_RTOL·|reference|``，卡 B ``assert_close``
#: 同形；复用卡 B ``ORACLE_RTOL = 1e-6`` 同值，禁重复校准；与 rank 无关，不接 MPI 分档）。
#: A1.7② 实测定档：本机 abk-py 归约链实测最坏 ``max|ΔE| = 3.93e-8`` @ scale 9.05（相对 4.3e-9）、
#: ``max|Δρ| = 4.18e-8`` @ scale 1.22e-1（相对 3.4e-7）⇒ 选定 1e-6，裕度 27×~230×（≥3×）。
#: 物理不变量（``Σρ`` / ``n_electrons``）与反证量（``not isclose``）保持纯绝对，不动。
SCF_RTOL = 1e-6
#: 同核现算 / 闭式解析式对照的相对项（house norm，卡 B ``GOLDEN_RTOL = 1e-10`` 同值禁用重复校准）。
#: A1.7② 实测定档：本机 abk-py 实测 dev ≤ 8.9e-16 @ scale O(1e0)，选定 1e-10，裕度 ≫3×。
ANALYTIC_RTOL = 1e-10
#: σ>0 分支的电子数取 6（4 条带容量 8，Fermi 能在谱内可括；固定整数占据分支仍用 8）。
SMEARING_ELECTRONS = 6.0
EIGEN_TOL_TIGHT = 1e-13


def _core_density(basis, pseudopotential, positions, volume):
    structure_factor = calc_structure_factor(np.asarray(basis["g_cart"]), positions)
    core_g = calc_rho_from_core(
        np.sqrt(np.asarray(basis["g2"], dtype=np.float64)),
        structure_factor,
        pseudopotential["mesh"]["r"],
        pseudopotential["mesh"]["rab"],
        np.asarray(pseudopotential["nlcc"], dtype=np.float64),
        float(volume),
    )
    return np.asarray(fft_g_to_grid(core_g, basis["grid_shape"])).real


@pytest.fixture(scope="module")
def si_energy(si_pseudopotential, si_basis, si_scf):
    """以 run_scf 自洽密度起跳：驻留链一次本征 ⇒ 归约原语复现其能量/占据/密度。"""
    pseudopotential = si_pseudopotential
    session = Session()
    session.setup(SI_CELL_BOHR.ravel(), SI_CUTOFF_HARTREE, np.zeros((1, 3)))
    session.allocate_eigensolve(SI_NBAND, SI_EXPANSION)
    session.allocate_kb(SI_ANGULAR, 2)
    session.allocate_rho()
    session.allocate_potential()
    session.allocate_forces(
        2,
        [SI_ANGULAR],
        [int(pseudopotential["mesh"]["r"].size)],
        np.array([1 if pseudopotential["nlcc"] is not None else 0], dtype=np.uint8),
        SI_SPECIES_INDEX,
        SI_CUTOFF_RHO,
    )
    fill_forces_staging(session, [pseudopotential], SI_SPECIES_INDEX, SI_POSITIONS_BOHR)
    init_gplusk_ekin_kb(
        session, [pseudopotential], SI_SPECIES_INDEX, SI_POSITIONS_BOHR, np.zeros((1, 3))
    )
    rho_val = np.asarray(si_scf["rho_grid"], dtype=np.float64)
    core_full = _core_density(si_basis, pseudopotential, SI_POSITIONS_BOHR, session.volume)
    calc_vh_vloc_vxc(
        session, rho_val, [pseudopotential], SI_SPECIES_INDEX, SI_POSITIONS_BOHR, core_full
    )
    session.potential_grid()
    session.push_rho_grid(gather_rows(rho_val, density_rows(session)))

    front = np.zeros_like(np.asarray(session.wfc(0)))
    picks = np.argsort(np.asarray(session.kinetic(0)), kind="stable")[:SI_NBAND]
    front[np.arange(picks.size), picks] = 1.0 + 0.0j
    session.push_wfc(0, front)
    status, converged, _niter = session.eigensolve(
        0, SI_NBAND, EIGEN_TOL_TIGHT, 200, SI_EXPANSION, si_basis["ng"]
    )
    assert bool(np.all(np.asarray(converged)))

    occupations, number_of_bands, fermi_energy, entropy = calc_occupation(
        session, SI_KWEIGHTS, float(si_scf["n_electrons"]), 0.0
    )
    ewald = calc_ewald_energy(
        SI_CELL_BOHR,
        SI_POSITIONS_BOHR,
        np.full(2, float(pseudopotential["header"]["z_valence"])),
        SI_CUTOFF_RHO,
    )
    energy = calc_energy(
        session,
        occupations,
        SI_KWEIGHTS,
        ewald,
        rho_val_grid=rho_val,
        rho_total_grid=rho_val + core_full,
        number_of_bands=number_of_bands,
    )
    yield {
        "session": session,
        "basis": si_basis,
        "scf": si_scf,
        "rho_val": rho_val,
        "core_full": core_full,
        "occupations": occupations,
        "number_of_bands": number_of_bands,
        "fermi_energy": fermi_energy,
        "entropy": entropy,
        "ewald": ewald,
        "energy": energy,
        "status": status,
    }
    session.clean()


# ---- 能量装配 ----------------------------------------------------------------------


def test_energy_terms_match_run_scf(si_energy) -> None:
    energy = si_energy["energy"]
    reference = si_energy["scf"]["energy_terms"]
    assert set(reference).issubset(energy)
    for key, expected in reference.items():
        assert np.isclose(energy[key], expected, rtol=SCF_RTOL, atol=ENERGY_TOL), key


def test_total_and_free_energy_match_run_scf(si_energy) -> None:
    energy = si_energy["energy"]
    scf = si_energy["scf"]
    assert np.isclose(energy["energy"], scf["energy"], rtol=SCF_RTOL, atol=ENERGY_TOL)
    assert np.isclose(energy["free_energy"], scf["free_energy"], rtol=SCF_RTOL, atol=ENERGY_TOL)
    assert energy["free_energy"] == energy["energy"]


def test_energy_reads_resident_density_by_default(si_energy) -> None:
    session = si_energy["session"]
    with_default = calc_energy(
        session,
        si_energy["occupations"],
        SI_KWEIGHTS,
        si_energy["ewald"],
        rho_total_grid=si_energy["rho_val"] + si_energy["core_full"],
    )
    explicit = si_energy["energy"]
    for key, value in explicit.items():
        assert np.isclose(with_default[key], value, rtol=ANALYTIC_RTOL, atol=1e-10), key


def test_xc_term_needs_total_density(si_energy) -> None:
    session = si_energy["session"]
    without_core = calc_energy(
        session,
        si_energy["occupations"],
        SI_KWEIGHTS,
        si_energy["ewald"],
        rho_val_grid=si_energy["rho_val"],
    )
    assert not np.isclose(without_core["xc"], si_energy["energy"]["xc"], rtol=0.0, atol=1e-6)
    for key in ("kinetic", "vloc", "hartree", "nonlocal", "ewald", "rho_vxc"):
        assert np.isclose(
            without_core[key], si_energy["energy"][key], rtol=ANALYTIC_RTOL, atol=1e-10
        ), key


# ---- 占据数 ------------------------------------------------------------------------


def test_occupation_integer_branch_matches_scf(si_energy) -> None:
    occupations = si_energy["occupations"]
    assert len(occupations) == 1
    assert np.array_equal(np.asarray(occupations[0]), SI_OCCUPATION)
    assert si_energy["number_of_bands"] == [SI_NBAND]
    assert si_energy["fermi_energy"] is None
    assert si_energy["entropy"] == 0.0
    assert np.array_equal(np.asarray(occupations[0]), np.asarray(si_energy["scf"]["occupation"]))


def test_occupation_smearing_branch_matches_kernel(si_energy) -> None:
    session = si_energy["session"]
    n_electrons = SMEARING_ELECTRONS
    sigma = 1e-3
    occupations, counts, fermi_energy, entropy = calc_occupation(
        session, SI_KWEIGHTS, n_electrons, sigma
    )
    spectrum = np.asarray(session.evals(0), dtype=np.float64)[np.newaxis, np.newaxis, :]
    expected_occ, expected_fermi, expected_entropy = calc_occ_fermi_entropy(
        spectrum, n_electrons, sigma, method="fermi-dirac", nspin=1, kweights=SI_KWEIGHTS
    )
    assert np.allclose(occupations[0], expected_occ[0, 0], rtol=ANALYTIC_RTOL, atol=1e-12)
    assert np.isclose(fermi_energy, expected_fermi, rtol=ANALYTIC_RTOL, atol=1e-12)
    assert np.isclose(entropy, expected_entropy, rtol=ANALYTIC_RTOL, atol=1e-12)
    assert counts == [int(np.count_nonzero(expected_occ[0, 0]))]
    assert entropy > 0.0
    assert np.isclose(float(np.sum(occupations[0])), n_electrons, atol=1e-9)


def test_occupation_pads_ragged_spectra(si_energy) -> None:
    """不同 k 的球大小不同：primitive 必须走 padding + valid_bands（不是 ``np.stack``）。"""
    session = si_energy["session"]
    evals_by_k = [np.array([-0.5, -0.1, 0.4, 1.2]), np.array([-0.45, -0.05, 0.5])]
    kweights = np.array([0.5, 0.5])
    n_electrons = 6.0
    sigma = 5e-2
    occupations, _counts, fermi_energy, entropy = calc_occupation(
        session, kweights, n_electrons, sigma, evals_by_k=evals_by_k
    )
    nbands = max(values.size for values in evals_by_k)
    spectrum = np.full((1, 2, nbands), np.nan)
    valid = np.zeros((1, 2, nbands), dtype=bool)
    for ik, values in enumerate(evals_by_k):
        spectrum[0, ik, : values.size] = values
        valid[0, ik, : values.size] = True
    expected_occ, expected_fermi, expected_entropy = calc_occ_fermi_entropy(
        spectrum,
        n_electrons,
        sigma,
        method="fermi-dirac",
        nspin=1,
        kweights=kweights,
        valid_bands=valid,
    )
    for ik, values in enumerate(evals_by_k):
        assert np.allclose(occupations[ik], expected_occ[0, ik, : values.size],
                           rtol=ANALYTIC_RTOL, atol=1e-12)
    assert np.isclose(fermi_energy, expected_fermi, rtol=ANALYTIC_RTOL, atol=1e-12)
    assert np.isclose(entropy, expected_entropy, rtol=ANALYTIC_RTOL, atol=1e-12)
    assert np.isclose(
        float(sum(kweights[ik] * np.sum(occupations[ik]) for ik in range(2))),
        n_electrons,
        atol=1e-9,
    )


# ---- k 求和密度 --------------------------------------------------------------------


def test_accumulate_rho_reproduces_scf_density(si_energy) -> None:
    session = si_energy["session"]
    npt = mesh_point_count(session)
    resident_before = np.asarray(session.rho_grid()).copy()
    accumulated = accumulate_rho(session, si_energy["occupations"], SI_KWEIGHTS)
    assert accumulated.shape == (npt,)
    assert not np.shares_memory(accumulated, session.rho_grid())
    assert np.allclose(accumulated, si_energy["rho_val"], rtol=SCF_RTOL, atol=DENSITY_TOL)
    assert not np.array_equal(np.asarray(session.rho_grid()), resident_before)
    electrons = float(np.sum(accumulated) * session.volume / npt)
    assert np.isclose(electrons, float(si_energy["scf"]["n_electrons"]), atol=1e-8)


def test_accumulate_rho_spin_leaves_resident_wfc_untouched() -> None:
    """自旋通道累加走 borrowed 操作数：不 ``push_wfc``，驻留 front 逐位不变且数值同源。"""
    session = make_session()
    session.allocate_eigensolve(SI_NBAND, SI_EXPANSION)
    npt = mesh_point_count(session)
    ng = int(session.map_wave(0).ngmax)
    generator = np.random.default_rng(7)
    wfc_by_channel = [
        [
            np.ascontiguousarray(
                generator.normal(size=(SI_NBAND, ng))
                + 1j * generator.normal(size=(SI_NBAND, ng))
            )
        ]
        for _ in range(2)
    ]
    session.push_wfc(0, wfc_by_channel[0][0])
    front_before = np.array(session.wfc(0))
    occupations = [[np.ones(SI_NBAND)], [np.ones(SI_NBAND)]]
    density = accumulate_rho(
        session, occupations, np.array([1.0]), wfc_by_channel=wfc_by_channel
    )
    assert density.shape == (npt, 2)
    assert np.all(density > 0.0)
    assert np.array_equal(session.wfc(0), front_before)
    session.rho_from_wfc(0, None, occupations[0][0])
    expected = scatter_rows(np.asarray(session.rho_grid()), density_rows(session), npt)
    assert np.allclose(density[:, 0], expected, rtol=0.0, atol=1e-14)


# ---- 残差 / 收敛 -------------------------------------------------------------------


def test_calc_drho_matches_analytic_formula(si_energy) -> None:
    session = si_energy["session"]
    npt = mesh_point_count(session)
    rho_new = si_energy["rho_val"]
    rho_old = rho_new + 1e-4 * np.cos(np.arange(npt, dtype=np.float64))
    n_electrons = float(si_energy["scf"]["n_electrons"])
    difference = rho_new - rho_old
    expected = float(
        np.sqrt(session.volume / npt * np.sum(difference**2)) / n_electrons
    )
    assert np.isclose(
        calc_drho(session, rho_new, rho_old, n_electrons), expected, rtol=ANALYTIC_RTOL, atol=1e-15
    )
    assert calc_drho(session, rho_new, rho_new, n_electrons) == 0.0


def test_check_rho_e_conv_requires_both_criteria() -> None:
    assert check_rho_e_conv(1e-9, 0.0, None, 1e-8, 1e-8) is False
    assert check_rho_e_conv(1e-7, 1.0, 1.0, 1e-8, 1e-8) is False
    assert check_rho_e_conv(1e-9, 1.0, 1.0 + 1e-6, 1e-8, 1e-8) is False
    assert check_rho_e_conv(1e-9, 1.0, 1.0 + 1e-9, 1e-8, 1e-8) is True


# ---- 混合 --------------------------------------------------------------------------


def test_mix_rho_first_step_is_linear() -> None:
    rho_in = np.ones(11)
    rho_out = np.full(11, 2.0)
    mixed, history = mix_rho(rho_out, rho_in, [], alpha=0.4)
    assert np.allclose(mixed, rho_in + 0.4 * (rho_out - rho_in), rtol=ANALYTIC_RTOL, atol=1e-15)
    assert np.allclose(mixed, kernel_mix_rho(rho_out, rho_in, [], method="pulay", alpha=0.4),
                       rtol=ANALYTIC_RTOL, atol=1e-15)
    assert len(history) == 1
    recorded_out, recorded_residual = history[0]
    assert np.shares_memory(recorded_out, rho_out)
    assert np.allclose(recorded_residual, rho_out - rho_in, rtol=0.0, atol=0.0)


def test_mix_rho_history_is_caller_owned_and_capped() -> None:
    history = []
    rho_old = np.linspace(0.5, 1.5, 7)
    electrons = float(np.sum(rho_old))
    for step in range(3):
        rho_new = rho_old + 0.1 * np.sin(step + np.arange(7))
        rho_new *= electrons / float(np.sum(rho_new))
        history_before = list(history)
        mixed, history = mix_rho(rho_new, rho_old, history, history_size=2)
        assert history is not history_before
        assert len(history) <= 2
        assert len(history) == min(step + 1, 2)
        assert np.isclose(float(np.sum(mixed)), electrons, rtol=0.0, atol=1e-9)
        rho_old = mixed


def test_mix_rho_rejects_unknown_method() -> None:
    with pytest.raises(ValueError):
        mix_rho(np.ones(3), np.zeros(3), [], method="damping")
