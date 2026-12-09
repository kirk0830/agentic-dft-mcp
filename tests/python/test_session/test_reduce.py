"""G1 归约原语门：k 求和密度 / 占据数 / 能量装配 / 残差-收敛-混合（ADR-0039 T5a）。

数值契约以 ``run_scf``（冻结 oracle）为锚：§能量在自洽密度上复现其 ``energy_terms``（逐项对照，
加和顺序由 import 的 privates 固定）；§占据数在 ``σ=0`` 复现固定整数占据、``σ>0`` 与手工 padding
的 ``calc_occ_fermi_entropy`` 对照；§残差/收敛/混合与 ``_calc_drho``/``_check_convergence``/
``mix_rho`` 的解析式一致，且历史一律 caller-owned（返回值传递，不就地改）。
"""

from __future__ import annotations

import numpy as np
import pytest

from abk.scf import (
    calc_ewald_energy,
    calc_occ_fermi_entropy,
    calc_rho_from_core,
    calc_structure_factor,
    fft_g_to_grid,
    mix_rho,
)
from abk.session import (
    Session,
    accumulate_rho,
    assemble_energy,
    calc_drho,
    calc_occupation_resident,
    check_convergence,
    density_rows,
    fill_band_cache,
    fill_forces_staging,
    fill_potential,
    gather_rows,
    mix_step,
)
from abk.session._layout import mesh_point_count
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
)

ENERGY_TOL = 1e-6
DENSITY_TOL = 1e-6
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
    session.prepare_eigensolve(SI_NBAND, SI_EXPANSION)
    session.prepare_kb(SI_ANGULAR, 2)
    session.prepare_rho()
    session.prepare_potential()
    session.prepare_forces(
        2,
        [SI_ANGULAR],
        [int(pseudopotential["mesh"]["r"].size)],
        np.array([1 if pseudopotential["nlcc"] is not None else 0], dtype=np.uint8),
        SI_SPECIES_INDEX,
        SI_CUTOFF_RHO,
    )
    fill_forces_staging(session, [pseudopotential], SI_SPECIES_INDEX, SI_POSITIONS_BOHR)
    fill_band_cache(
        session, [pseudopotential], SI_SPECIES_INDEX, SI_POSITIONS_BOHR, np.zeros((1, 3))
    )
    rho_val = np.asarray(si_scf["rho_grid"], dtype=np.float64)
    core_full = _core_density(si_basis, pseudopotential, SI_POSITIONS_BOHR, session.volume)
    fill_potential(
        session, rho_val, [pseudopotential], SI_SPECIES_INDEX, SI_POSITIONS_BOHR, core_full
    )
    session.potential_grid()
    session.rho_grid()[:] = gather_rows(rho_val, density_rows(session))

    front = session.wfc(0)
    front[:] = 0.0
    picks = np.argsort(np.asarray(session.kinetic(0)), kind="stable")[:SI_NBAND]
    front[np.arange(picks.size), picks] = 1.0 + 0.0j
    status, converged, _niter = session.eigensolve(
        0, SI_NBAND, EIGEN_TOL_TIGHT, 200, SI_EXPANSION, si_basis["ng"]
    )
    assert bool(np.all(np.asarray(converged)))

    occupations, number_of_bands, fermi_energy, entropy = calc_occupation_resident(
        session, SI_KWEIGHTS, float(si_scf["n_electrons"]), 0.0
    )
    ewald = calc_ewald_energy(
        SI_CELL_BOHR,
        SI_POSITIONS_BOHR,
        np.full(2, float(pseudopotential["header"]["z_valence"])),
        SI_CUTOFF_RHO,
    )
    energy = assemble_energy(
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
        assert np.isclose(energy[key], expected, rtol=0.0, atol=ENERGY_TOL), key


def test_total_and_free_energy_match_run_scf(si_energy) -> None:
    energy = si_energy["energy"]
    scf = si_energy["scf"]
    assert np.isclose(energy["energy"], scf["energy"], rtol=0.0, atol=ENERGY_TOL)
    assert np.isclose(energy["free_energy"], scf["free_energy"], rtol=0.0, atol=ENERGY_TOL)
    assert energy["free_energy"] == energy["energy"]


def test_energy_reads_resident_density_by_default(si_energy) -> None:
    session = si_energy["session"]
    with_default = assemble_energy(
        session,
        si_energy["occupations"],
        SI_KWEIGHTS,
        si_energy["ewald"],
        rho_total_grid=si_energy["rho_val"] + si_energy["core_full"],
    )
    explicit = si_energy["energy"]
    for key, value in explicit.items():
        assert np.isclose(with_default[key], value, rtol=0.0, atol=1e-10), key


def test_xc_term_needs_total_density(si_energy) -> None:
    session = si_energy["session"]
    without_core = assemble_energy(
        session,
        si_energy["occupations"],
        SI_KWEIGHTS,
        si_energy["ewald"],
        rho_val_grid=si_energy["rho_val"],
    )
    assert not np.isclose(without_core["xc"], si_energy["energy"]["xc"], rtol=0.0, atol=1e-6)
    for key in ("kinetic", "vloc", "hartree", "nonlocal", "ewald", "rho_vxc"):
        assert np.isclose(
            without_core[key], si_energy["energy"][key], rtol=0.0, atol=1e-10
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
    occupations, counts, fermi_energy, entropy = calc_occupation_resident(
        session, SI_KWEIGHTS, n_electrons, sigma
    )
    spectrum = np.asarray(session.evals(0), dtype=np.float64)[np.newaxis, np.newaxis, :]
    expected_occ, expected_fermi, expected_entropy = calc_occ_fermi_entropy(
        spectrum, n_electrons, sigma, method="fermi-dirac", nspin=1, kweights=SI_KWEIGHTS
    )
    assert np.allclose(occupations[0], expected_occ[0, 0], rtol=0.0, atol=1e-12)
    assert np.isclose(fermi_energy, expected_fermi, rtol=0.0, atol=1e-12)
    assert np.isclose(entropy, expected_entropy, rtol=0.0, atol=1e-12)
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
    occupations, _counts, fermi_energy, entropy = calc_occupation_resident(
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
                           rtol=0.0, atol=1e-12)
    assert np.isclose(fermi_energy, expected_fermi, rtol=0.0, atol=1e-12)
    assert np.isclose(entropy, expected_entropy, rtol=0.0, atol=1e-12)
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
    assert np.allclose(accumulated, si_energy["rho_val"], rtol=0.0, atol=DENSITY_TOL)
    assert not np.array_equal(np.asarray(session.rho_grid()), resident_before)
    electrons = float(np.sum(accumulated) * session.volume / npt)
    assert np.isclose(electrons, float(si_energy["scf"]["n_electrons"]), atol=1e-8)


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
        calc_drho(session, rho_new, rho_old, n_electrons), expected, rtol=0.0, atol=1e-15
    )
    assert calc_drho(session, rho_new, rho_new, n_electrons) == 0.0


def test_check_convergence_requires_both_criteria() -> None:
    assert check_convergence(1e-9, 0.0, None, 1e-8, 1e-8) is False
    assert check_convergence(1e-7, 1.0, 1.0, 1e-8, 1e-8) is False
    assert check_convergence(1e-9, 1.0, 1.0 + 1e-6, 1e-8, 1e-8) is False
    assert check_convergence(1e-9, 1.0, 1.0 + 1e-9, 1e-8, 1e-8) is True


# ---- 混合 --------------------------------------------------------------------------


def test_mix_step_first_step_is_linear() -> None:
    rho_in = np.ones(11)
    rho_out = np.full(11, 2.0)
    mixed, history = mix_step(rho_out, rho_in, [], alpha=0.4)
    assert np.allclose(mixed, rho_in + 0.4 * (rho_out - rho_in), rtol=0.0, atol=1e-15)
    assert np.allclose(mixed, mix_rho(rho_out, rho_in, [], method="pulay", alpha=0.4),
                       rtol=0.0, atol=1e-15)
    assert len(history) == 1
    recorded_out, recorded_residual = history[0]
    assert np.shares_memory(recorded_out, rho_out)
    assert np.allclose(recorded_residual, rho_out - rho_in, rtol=0.0, atol=0.0)


def test_mix_step_history_is_caller_owned_and_capped() -> None:
    history = []
    rho_old = np.linspace(0.5, 1.5, 7)
    electrons = float(np.sum(rho_old))
    for step in range(3):
        rho_new = rho_old + 0.1 * np.sin(step + np.arange(7))
        rho_new *= electrons / float(np.sum(rho_new))
        history_before = list(history)
        mixed, history = mix_step(rho_new, rho_old, history, history_size=2)
        assert history is not history_before
        assert len(history) <= 2
        assert len(history) == min(step + 1, 2)
        assert np.isclose(float(np.sum(mixed)), electrons, rtol=0.0, atol=1e-9)
        rho_old = mixed


def test_mix_step_rejects_unknown_method() -> None:
    with pytest.raises(ValueError):
        mix_step(np.ones(3), np.zeros(3), [], method="damping")
