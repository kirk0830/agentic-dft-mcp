"""ADR-0085 D2/D7：单一盒 Hψ 执行体贯通 ``hpsi`` / ``eigensolve``（threads 轨硬门）。

覆盖 W2 总契约 §4 的 threads 部分：算子公式恒等、Hermiticity、D7 同算子与 RR 衔接、
正交/非正交盒 SCF 自洽、canonical 逐位不变、守卫互斥与驻留 build_count 不增。
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np  # noqa: I001

REPO_ROOT = Path(__file__).resolve().parents[2]
for _extra in (REPO_ROOT / "python", REPO_ROOT / "tests" / "python"):
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

import pytest  # noqa: E402

pytest.importorskip("adm._core", reason="需要 C++ 扩展 adm._core（cmake --build build-py）")

from adm.io import read_upf  # noqa: E402
from adm.scf.hamiltonian import hpsi_kinetic, hpsi_potential_from_grid, hpsi_potential_grid  # noqa: E402
from adm.session import (  # noqa: E402
    Session,
    accumulate_rho,
    calc_density_residual_energy,
    density_rows,
    gather_rows,
    init_box_cache,
    init_gplusk_ekin_kb,
    init_vloc_lr_g,
    mix_rho,
    set_positions_charges,
    vloc_lr_g_descriptor,
)
from adm.session._box_cache import box_cache_descriptor  # noqa: E402
from adm.session._box_hpsi import prepare_box_operator, validate_strategy  # noqa: E402
from adm.session._expression_box import kb_box_spherical, kb_box_uniform, vloc_sr_box  # noqa: E402
from adm.session._layout import wave_rows  # noqa: E402
from adm.session._staging import calc_vh_vloc_vxc  # noqa: E402

DATA = REPO_ROOT / "tests" / "data" / "Si.pz-n-nc.UPF"
LATTICE = 8.0
CUTOFF = 1.0
RC = 2.5
ETA = 15.0
POSITIONS = np.array([[4.0, 4.0, 4.0]], dtype=np.float64)
SHEAR = np.array([[LATTICE, 0.5, 0.0], [0.0, LATTICE, 0.0], [0.0, 0.0, LATTICE]])
SPHERICAL_ORDERS = (6, 7)
LEAVES = {"box_uniform": kb_box_uniform, "box_spherical": kb_box_spherical}


@pytest.fixture(scope="module")
def si_upf() -> dict:
    return read_upf(DATA)


def _session(upf: dict, *, cell: np.ndarray | None = None, refine: int = 1,
             spherical: bool = False) -> Session:
    angular = np.array([int(beta["angular_momentum"]) for beta in upf["nonlocal"]["beta"]], dtype=np.int32)
    nmesh = int(np.asarray(upf["mesh"]["r"]).size)
    sides = np.eye(3) * LATTICE if cell is None else np.asarray(cell, dtype=np.float64)
    session = Session()
    session.setup(sides.ravel(), CUTOFF, np.zeros((1, 3)))
    session.allocate_eigensolve(2, 2)
    session.allocate_kb(angular, 1)
    session.allocate_potential()
    session.allocate_rho()
    session.allocate_forces(1, [angular], [nmesh], np.array([0], dtype=np.uint8),
                            np.zeros(1, dtype=np.int32), 4.0)
    set_positions_charges(session, POSITIONS, np.array([4.0]))
    init_gplusk_ekin_kb(session, [upf], np.zeros(1, dtype=np.int32), POSITIONS, np.zeros((1, 3)))
    declarations = {"spherical_radial_order": SPHERICAL_ORDERS[0],
                    "spherical_angular_order": SPHERICAL_ORDERS[1]}
    if refine > 1:
        declarations["box_refine_by_species"] = np.array([refine])
    session.allocate_boxes(np.array([RC]), eta=ETA, **declarations)
    init_box_cache(session, [upf])
    rho_val = np.full(int(session.ngrid_x * session.ngrid_y * session.ngrid_z), 4.0 / float(session.volume))
    calc_vh_vloc_vxc(session, rho_val, [upf], np.zeros(1, dtype=np.int32), POSITIONS)
    session.potential_grid()
    init_vloc_lr_g(session, "mask")
    return session


def _random_psi(session: Session, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    ng = int(wave_rows(session, 0).size)
    return np.ascontiguousarray(rng.standard_normal((2, ng)) + 1j * rng.standard_normal((2, ng)))


def _reference(session: Session, psi: np.ndarray, kb_strategy: str) -> np.ndarray:
    """独立 Python 参考组装：canonical 动能 + 组合势 + W1 盒 SR/KB 叶。"""
    grid_shape = (int(session.ngrid_x), int(session.ngrid_y), int(session.ngrid_z))
    npt = grid_shape[0] * grid_shape[1] * grid_shape[2]
    sphere_index = wave_rows(session, 0)
    total_g = np.asarray(session.vh_g()) + np.asarray(session.vxc_g()) + np.asarray(session.vloc_lr_g())
    potential_grid = hpsi_potential_grid(total_g, grid_shape)
    result = hpsi_kinetic(psi, session.kinetic(0))
    result = result + hpsi_potential_from_grid(psi, potential_grid, sphere_index, grid_shape)
    result = result + vloc_sr_box(session, 0, psi, grid_shape, npt, sphere_index)
    return result + LEAVES[kb_strategy](session, 0, psi, grid_shape, npt, sphere_index)


def _apply_box(session: Session, psi: np.ndarray, kb_strategy: str) -> np.ndarray:
    result = np.empty_like(psi)
    session.hpsi(0, psi, result, strategy="box", kb_strategy=kb_strategy)
    return result


def _hermiticity_gap(session: Session, kb_strategy: str, seed: int) -> float:
    psi = _random_psi(session, seed)
    phi = _random_psi(session, seed + 100)
    h_psi = _apply_box(session, psi, kb_strategy)
    h_phi = _apply_box(session, phi, kb_strategy)
    left = np.vdot(phi, h_psi)
    right = np.conj(np.vdot(psi, h_phi))
    return float(abs(left - right) / max(1.0, abs(left)))


@pytest.mark.parametrize("cell_name,refine,kb_strategy", [
    ("orthogonal", 1, "box_uniform"),
    ("orthogonal", 1, "box_spherical"),
    ("orthogonal", 2, "box_uniform"),
    ("orthogonal", 2, "box_spherical"),
    ("shear", 1, "box_uniform"),
    ("shear", 1, "box_spherical"),
    ("shear", 2, "box_uniform"),
])
def test_box_hpsi_formula_identity(si_upf: dict, cell_name: str, refine: int,
                                   kb_strategy: str) -> None:
    cell = None if cell_name == "orthogonal" else SHEAR
    session = _session(si_upf, cell=cell, refine=refine, spherical=kb_strategy == "box_spherical")
    psi = _random_psi(session, 13)
    computed = _apply_box(session, psi, kb_strategy)
    expected = _reference(session, psi, kb_strategy)
    relative = float(np.linalg.norm(computed - expected) / np.linalg.norm(expected))
    assert relative <= 1e-12
    assert np.all(np.isfinite(computed))


@pytest.mark.parametrize("cell_name,refine,kb_strategy", [
    ("orthogonal", 1, "box_uniform"),
    ("orthogonal", 1, "box_spherical"),
    ("orthogonal", 2, "box_uniform"),
    ("shear", 1, "box_uniform"),
    ("shear", 1, "box_spherical"),
])
def test_box_hpsi_hermiticity(si_upf: dict, cell_name: str, refine: int,
                              kb_strategy: str) -> None:
    cell = None if cell_name == "orthogonal" else SHEAR
    session = _session(si_upf, cell=cell, refine=refine, spherical=kb_strategy == "box_spherical")
    gap = _hermiticity_gap(session, kb_strategy, 29)
    assert gap <= 1e-12


def test_box_eigensolve_d7_and_rayleigh_ritz(si_upf: dict) -> None:
    session = _session(si_upf, spherical=True)
    session.allocate_eigensolve(1, 2)
    ng = int(wave_rows(session, 0).size)
    picks = np.argsort(np.asarray(session.kinetic(0)), kind="stable")[:1]
    front = np.zeros((1, ng), dtype=np.complex128)
    front[np.arange(1), picks] = 1.0 + 0.0j
    session.push_wfc(0, front)
    status, converged, niter, residuals = session.eigensolve(
        0, 1, 1e-7, 80, 2, 20, residual_tolerance=1e-8, strategy="box")
    assert status.name == "OK"
    assert bool(np.all(converged))
    assert niter < 80
    evals = np.asarray(session.evals(0))
    psi = np.asarray(session.wfc(0))
    h_psi = _apply_box(session, psi, "box_uniform")
    residual = float(np.linalg.norm(h_psi - evals[:, None] * psi) / np.linalg.norm(psi))
    assert residual <= max(1e-7, 10.0 * 1e-8)
    assert float(np.max(residuals)) <= 1e-7
    session.hpsi(0, psi, strategy="box")
    rr_status, rr_evals, _vcc, _hcc = session.rayleigh_ritz(0, 1)
    assert rr_status.name == "OK"
    assert np.all(np.isfinite(rr_evals))
    assert np.allclose(np.sort(rr_evals), np.sort(evals), rtol=1e-6)


def _scf_convergence(session: Session, upf: dict, *, iterations: int = 25) -> tuple[int, float, float]:
    occ = np.array([2.0])
    kweights = np.array([1.0])
    species_index = np.zeros(1, dtype=np.int32)
    ng = int(wave_rows(session, 0).size)
    picks = np.argsort(np.asarray(session.kinetic(0)), kind="stable")[:1]
    front = np.zeros((1, ng), dtype=np.complex128)
    front[np.arange(1), picks] = 1.0 + 0.0j
    session.push_wfc(0, front)
    npt = int(session.ngrid_x * session.ngrid_y * session.ngrid_z)
    rho = np.full(npt, 2.0 / float(session.volume))
    history: list = []
    previous_energy: float | None = None
    final_dr2 = float("inf")
    final_denergy = float("inf")
    used = iterations
    for step in range(iterations):
        calc_vh_vloc_vxc(session, rho, [upf], species_index, POSITIONS)
        session.potential_grid()
        status, converged, _niter, _res = session.eigensolve(
            0, 1, 1e-7, 60, 2, 20, residual_tolerance=1e-8, strategy="box")
        assert status.name == "OK" and bool(np.all(converged))
        energy = float(np.dot(occ, np.asarray(session.evals(0))))
        session.rho_from_wfc(0, np.asarray(session.wfc(0)), occ)
        rho_new = accumulate_rho(session, [occ], kweights)
        final_dr2 = calc_density_residual_energy(session, rho_new, rho)
        final_denergy = abs(energy - previous_energy) if previous_energy is not None else float("inf")
        previous_energy = energy
        used = step + 1
        if final_dr2 < 1e-8 and final_denergy < 1e-8:
            break
        rho, history = mix_rho(rho_new, rho, history, "pulay", 0.4, 8)
    return used, final_dr2, final_denergy


@pytest.mark.parametrize("case", ["orthogonal", "shear"])
def test_box_scf_self_consistent(si_upf: dict, case: str) -> None:
    cell = None if case == "orthogonal" else SHEAR
    session = _session(si_upf, cell=cell)
    session.allocate_eigensolve(1, 2)
    iterations, dr2, denergy = _scf_convergence(session, si_upf)
    assert dr2 < 1e-7
    assert denergy < 1e-7
    assert iterations < 25


def test_canonical_bitwise_unchanged(si_upf: dict) -> None:
    session = _session(si_upf, spherical=True)
    psi = _random_psi(session, 77)
    default_out = np.empty_like(psi)
    canonical_out = np.empty_like(psi)
    session.hpsi(0, psi, default_out)
    session.hpsi(0, psi, canonical_out, strategy="canonical")
    assert np.array_equal(default_out, canonical_out)
    session.push_wfc(0, psi)
    first = session.eigensolve(0, 2, 1e-6, 40, 2, 20)
    session.push_wfc(0, psi)
    second = session.eigensolve(0, 2, 1e-6, 40, 2, 20, strategy="canonical")
    assert first[0] == second[0]
    assert np.array_equal(first[1], second[1])
    assert first[2] == second[2]
    assert np.array_equal(first[3], second[3])
    assert np.array_equal(np.asarray(session.evals(0)), np.asarray(session.evals(0)))


def test_guards_and_residency(si_upf: dict) -> None:
    session = _session(si_upf, spherical=False)
    psi = _random_psi(session, 3)
    with pytest.raises(ValueError, match="bogus"):
        session.hpsi(0, psi, strategy="bogus")
    with pytest.raises(ValueError, match="bogus"):
        session.eigensolve(0, 2, 1e-6, 20, 2, 20, strategy="bogus")
    with pytest.raises(ValueError, match="kb_strategy"):
        session.hpsi(0, psi, strategy="box", kb_strategy="bogus")
    with pytest.raises(ValueError, match="二选一"):
        session.hpsi(0, psi, strategy="box", custom_contribution={"c": psi})
    with pytest.raises(ValueError, match="二选一"):
        session.edit_operator_expression("add", name="custom_c", kind="custom", contract={
            "inputs": ["psi"],
            "output": {"shape": ["nband", "ng_w(ik)"], "dtype": "complex128",
                       "units": "Hartree·系数", "layout": "C-order (nband, ng_w(ik))"},
            "physical_description": "测试自定义项"})
        session.hpsi(0, psi, strategy="box")
    session.edit_operator_expression("reset")
    with pytest.raises(NotImplementedError, match="use_nlcc"):
        prepare_box_operator(SimpleNamespace(nk=1, use_nlcc=True), 0, "box_uniform")
    with pytest.raises(ValueError, match="Γ"):
        prepare_box_operator(SimpleNamespace(nk=2, use_nlcc=False), 1, "box_uniform")
    assert validate_strategy(None, "box_uniform", default_strategy="canonical") == "canonical"
    assert validate_strategy("box", "box_spherical", default_strategy="canonical") == "box"
    desc = box_cache_descriptor(session)
    vdesc = vloc_lr_g_descriptor(session)
    for _ in range(2):
        session.hpsi(0, psi, strategy="box")
        session.eigensolve(0, 2, 1e-6, 20, 2, 20, strategy="box")
    assert box_cache_descriptor(session)["table_build_count"] == desc["table_build_count"]
    assert vloc_lr_g_descriptor(session)["build_count"] == vdesc["build_count"]
    assert np.all(np.isfinite(session.wfc(0)))


def test_missing_setup_guards(si_upf: dict) -> None:
    angular = np.array([int(beta["angular_momentum"]) for beta in si_upf["nonlocal"]["beta"]], dtype=np.int32)
    nmesh = int(np.asarray(si_upf["mesh"]["r"]).size)
    session = Session()
    session.setup((np.eye(3) * LATTICE).ravel(), CUTOFF, np.zeros((1, 3)))
    session.allocate_eigensolve(2, 2)
    session.allocate_kb(angular, 1)
    session.allocate_potential()
    session.allocate_rho()
    session.allocate_forces(1, [angular], [nmesh], np.array([0], dtype=np.uint8),
                            np.zeros(1, dtype=np.int32), 4.0)
    set_positions_charges(session, POSITIONS, np.array([4.0]))
    init_gplusk_ekin_kb(session, [si_upf], np.zeros(1, dtype=np.int32), POSITIONS, np.zeros((1, 3)))
    session.allocate_boxes(np.array([RC]), eta=ETA)
    with pytest.raises(RuntimeError, match="init_box_cache"):
        prepare_box_operator(session, 0, "box_uniform")
    init_box_cache(session, [si_upf])
    with pytest.raises(RuntimeError, match="球格点未 setup"):
        session.hpsi(0, _random_psi(session, 9), strategy="box", kb_strategy="box_spherical")
    with pytest.raises(RuntimeError, match="init_vloc_lr_g|vloc_lr"):
        session.hpsi(0, _random_psi(session, 9), strategy="box")
    set_positions_charges(session, POSITIONS + np.array([[0.05, 0.0, 0.0]]), np.array([4.0]))
    with pytest.raises(RuntimeError, match="positions 指纹"):
        prepare_box_operator(session, 0, "box_uniform")
