"""G6 端到端单步门：以 run_scf 自洽密度为输入，C++ 驻留链复现同一 SCF 定点。

完整 SCF 循环归 T5；此处只做一步：收敛密度 → 三势 assembly（含 NLCC）→ 本征 → 新密度/
力，逐量与 run_scf oracle 对照，钉住"同一输入给同一输出"的接口契约。
"""

from __future__ import annotations

import numpy as np
import pytest

from si_fixtures import (
    SI_ANGULAR,
    SI_CUTOFF_RHO,
    SI_EXPANSION,
    SI_KWEIGHTS,
    SI_NBAND,
    SI_OCCUPATION,
    SI_POSITIONS_BOHR,
    density_from_wfc,
    ewald_alpha,
    init_gplusk_ekin_kb,
    fill_forces_staging,
    make_session,
    potential_staging,
    write_initial_guess,
)
from adm import _core
from adm.scf import calc_rho_from_core, calc_structure_factor, fft_g_to_grid


def _core_density(session, basis, pseudopotential) -> np.ndarray:
    """NLCC 芯密度（C-order 实空间，与 run_scf 的 XC 输入同口径：两原子结构因子）。"""
    structure_factor = calc_structure_factor(np.asarray(basis["g_cart"]), SI_POSITIONS_BOHR)
    core_g = calc_rho_from_core(
        np.sqrt(np.asarray(basis["g2"], dtype=np.float64)),
        structure_factor,
        pseudopotential["mesh"]["r"],
        pseudopotential["mesh"]["rab"],
        np.asarray(pseudopotential["nlcc"], dtype=np.float64),
        float(session.volume),
    )
    return np.asarray(fft_g_to_grid(core_g, basis["grid_shape"])).real


@pytest.fixture(scope="module")
def scf_step(si_pseudopotential, si_basis, si_scf):
    """run_scf 自洽密度起跳的一步：eigensolve + rho_from_wfc + forces。"""
    session = make_session()
    session.allocate_eigensolve(SI_NBAND, SI_EXPANSION)
    session.allocate_kb(SI_ANGULAR, 2)
    session.allocate_rho()
    session.allocate_potential()
    session.allocate_forces(
        2,
        [np.array([0, 1], dtype=np.int32)],
        [int(si_pseudopotential["mesh"]["r"].size)],
        np.array([1 if si_pseudopotential["nlcc"] is not None else 0], dtype=np.uint8),
        np.zeros(2, dtype=np.int32),
        SI_CUTOFF_RHO,
    )
    init_gplusk_ekin_kb(session, si_basis, si_pseudopotential)
    core_full = _core_density(session, si_basis, si_pseudopotential)
    staging = potential_staging(
        session, si_basis, np.asarray(si_scf["rho_grid"]), si_pseudopotential, core_full=core_full
    )
    write_initial_guess(session, 0)
    status, converged, niter = session.eigensolve(
        0, SI_NBAND, 1e-13, 200, SI_EXPANSION, si_basis["ng"]
    )
    rho_new = density_from_wfc(session, 0)
    session.rho_from_wfc(0, session.wfc(0), SI_OCCUPATION)
    forces_staging = fill_forces_staging(session, si_basis, si_pseudopotential)
    alpha = ewald_alpha(forces_staging["charges"])
    forces_status, forces = session.forces(
        np.zeros(2, dtype=np.int32),
        [np.array([0, 1], dtype=np.int32)],
        forces_staging["presence"],
        [SI_OCCUPATION],
        SI_KWEIGHTS,
        alpha,
    )
    return {
        "session": session,
        "status": status,
        "converged": converged,
        "niter": niter,
        "staging": staging,
        "rho_new": rho_new,
        "forces_status": forces_status,
        "forces": forces,
    }


def test_eigenvalues_match_run_scf(scf_step, si_scf) -> None:
    session = scf_step["session"]
    assert scf_step["status"] == _core.binding.DavidsonStatus.OK
    evals = np.asarray(session.evals(0)).copy()
    reference = np.asarray(si_scf["evals"])
    assert evals.shape == reference.shape
    assert np.allclose(evals, reference, rtol=0.0, atol=1e-8)


def test_density_step_is_a_fixed_point(scf_step, si_scf) -> None:
    rho_reference = np.asarray(si_scf["rho_grid"])
    residual = np.max(np.abs(np.asarray(scf_step["rho_new"]) - rho_reference))
    assert residual < 1e-7
    assert np.isclose(np.sum(scf_step["rho_new"]) * scf_step["session"].volume
                      / scf_step["rho_new"].size, si_scf["charge"], atol=1e-10)


def test_forces_match_run_scf(scf_step, si_scf) -> None:
    assert scf_step["forces_status"] == _core.binding.ForcesStatus.OK
    reference = np.asarray(si_scf["forces"])
    assert scf_step["forces"].shape == reference.shape
    assert np.allclose(scf_step["forces"], reference, rtol=0.0, atol=1e-7)
