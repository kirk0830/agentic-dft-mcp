"""wave-25/G8：应力验证（零新核零新缝，仅 tests；I53③ 现态见证）。

I53 取证：GPU 应力已全 device（``GpuStressDevice`` → ``_gpu/stress.py`` 七原语 → ``stress_gpu``
设备核，becp reciprocal 且含 ∂P/∂ε 应变导数）；**无 strategy 维 / 无 box 拒支**，场来源已是
box part1 语义（borrow 单一实现）。故本卡应力侧只做见证（**禁新应力核/禁 box becp 注入**）：

1. **同收敛态**：GPU box 力（``strategy="box"``）与七项应力总装在同一紧收敛 H₂ 态上同时工作
   （box 力只读场来源与 KB 盒求积；应力走既有 device 核）；
2. **应力回归**：GPU 总应力 vs threads 总应力（各自独立 SCF，跨轨同容差档）；
3. **应力 FD 1e-3**（ADR-0067 D2）：GPU 总应力 vs ``validate_stress_fd`` 应变中心差分
   （``step_strain=1e-3`` / 容差 ``1e-3 Ha/Bohr³`` 档）。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from gpu_cases import Session, gpu_only

from adm.io import read_upf
from adm.scf import BOHR_PER_ANGSTROM
from adm.scf.ewald import _select_alpha
from adm.scf.input import prepare_input
from adm.scf.stress_analytic import ewald_reference
from adm.session import init_box_cache, init_vloc_lr_g, reference_scf
from adm.session._stress import allocate_stress, init_stress_staging, stress_terms
from adm.validation import validate_stress_fd

pytestmark = gpu_only

DATA = Path(__file__).resolve().parents[2] / "data"
PP_H = DATA / "H.LDA.UPF"
LENGTH = 16.0
CUTOFF = 8.0
SIGMA = 0.02
SPH_ORDERS = (40, 59)
TIGHT_SCF = {"max_iter": 100, "tol_drho": 1e-9, "tol_energy": 1e-9}
#: GPU 总应力 vs threads 总应力（两条独立 SCF 态；实测钉死地板，禁机器精度宣称）。
CROSS_TOL = 1e-8
#: 总应力 vs 全 SCF FD（壳层跳变；`validate_stress_fd` 缺省门）。
CLOSURE_TOL = 1e-3
POSITIONS_BOHR = np.array([[4.0, 8.0, 8.0], [12.0, 9.5, 10.5]])


def _config() -> dict:
    length_ang = LENGTH / BOHR_PER_ANGSTROM
    return {
        "cell": np.diag([length_ang] * 3),
        "atoms": {"symbols": ["H", "H"], "positions": POSITIONS_BOHR / BOHR_PER_ANGSTROM},
        "kmesh": [1, 1, 1],
        "cutoff": CUTOFF,
        "xc": "lda_pz",
        "pp_path": str(PP_H),
    }


def _occupations(reference: dict) -> list[np.ndarray]:
    items = reference["occupation"]
    if isinstance(items, np.ndarray) and items.ndim == 1:
        return [np.asarray(items, dtype=np.float64)]
    return [np.asarray(item, dtype=np.float64) for item in items]


def _stage_box_force(session: Session, bag: dict, prepared: dict, reference: dict) -> np.ndarray:
    """在同收敛态上装盒几何/缓存/窗并跑一次 GPU box 力（见证 box 力与应力同态共存）。"""
    angular = np.array(
        [int(item["angular_momentum"]) for item in bag["nonlocal"]["beta"]], dtype=np.int32
    )
    species_index = np.asarray(prepared["species_index"], dtype=np.int32)
    positions = np.asarray(session.positions(), dtype=np.float64).reshape(-1, 3)
    presence = np.array([1 if bag["nlcc"] is not None else 0], dtype=np.uint8)
    session.allocate_boxes(
        np.array([4.0]),
        eta=15.0,
        spherical_radial_order=SPH_ORDERS[0],
        spherical_angular_order=SPH_ORDERS[1],
        box_margin=0.0,
    )
    init_box_cache(session, [bag])
    init_vloc_lr_g(session, "mask")
    session.init_box_spectral(8)
    charges = np.asarray(session.charges(), dtype=np.float64)
    kweights = np.asarray(reference["kpoints"]["weights"], dtype=np.float64)
    alpha = _select_alpha(
        float(np.sum(charges)), np.sqrt(2.0 * float(session.forces_cutoff_rho_hartree))
    )
    status, forces = session.forces(
        species_index,
        [angular],
        presence,
        _occupations(reference),
        kweights,
        float(alpha),
        strategy="box",
    )
    assert status.name == "OK", status
    return np.asarray(forces, dtype=np.float64)


def _stress_total(session: Session, bag: dict, reference: dict) -> np.ndarray:
    """同收敛态的七项应力总装（GPU 轨走既有 device 核；无 strategy 维）。"""
    positions = np.asarray(session.positions(), dtype=np.float64).reshape(-1, 3)
    charges = np.asarray(session.charges(), dtype=np.float64).ravel()
    cell = np.asarray(session.lattice(), dtype=np.float64).reshape(3, 3)
    ewald = ewald_reference(cell, positions, charges, CUTOFF, float(session.volume))
    allocate_stress(session, float(ewald["alpha"]))
    init_stress_staging(session, bag, positions, charges, ewald)
    angular = np.array(
        [int(item["angular_momentum"]) for item in bag["nonlocal"]["beta"]], dtype=np.int32
    )
    kweights = np.asarray(reference["kpoints"]["weights"], dtype=np.float64)
    terms = stress_terms(
        session, _occupations(reference), kweights, reference["energy_terms"], [angular],
        ewald=ewald,
    )
    return np.asarray(terms.total, dtype=np.float64)


def _gpu_state() -> tuple[Session, dict, dict, np.ndarray, dict]:
    """GPU 轨：紧收敛 H₂ → box 力（同态）→ 应力总装。"""
    bag = read_upf(str(PP_H))
    prepared = prepare_input(_config())
    session = Session(backend="gpu")
    reference = reference_scf(
        session, prepared, use_nlcc=False, smearing_sigma=SIGMA, **TIGHT_SCF
    )
    assert reference["converged"] is True
    box_force = _stage_box_force(session, bag, prepared, reference)
    total = _stress_total(session, bag, reference)
    return session, bag, prepared, box_force, {"total": total, "reference": reference}


def _threads_total() -> np.ndarray:
    bag = read_upf(str(PP_H))
    prepared = prepare_input(_config())
    session = Session(backend="threads")
    try:
        reference = reference_scf(
            session, prepared, use_nlcc=False, smearing_sigma=SIGMA, **TIGHT_SCF
        )
        assert reference["converged"] is True
        return _stress_total(session, bag, reference)
    finally:
        session.clean()


def test_gpu_stress_works_at_box_force_state_and_matches_threads() -> None:
    """应力回归：同一 box 力收敛态上 GPU 总应力工作，且与 threads 总应力同容差档。"""
    session, _bag, _prepared, box_force, state = _gpu_state()
    try:
        gpu_total = state["total"]
        threads_total = _threads_total()
        magnitude = float(np.max(np.abs(threads_total)))
        deviation = float(np.max(np.abs(gpu_total - threads_total)))
        print(
            f"GPU_G8_STRESS box_force_max={float(np.max(np.abs(box_force))):.3e} "
            f"gpu_total_max={float(np.max(np.abs(gpu_total))):.3e} "
            f"cross_abs={deviation:.3e} threads_max={magnitude:.3e} "
            f"rel={deviation / max(magnitude, 1e-300):.3e}"
        )
        assert np.all(np.isfinite(gpu_total))
        assert float(np.max(np.abs(gpu_total))) > 1e-7, "总应力须非零（否则无区分度）"
        assert float(np.max(np.abs(box_force))) > 0.0, "box 力须在同态工作（非零）"
        assert deviation <= CROSS_TOL * max(magnitude, 1e-3)
    finally:
        session.clean()


def test_gpu_stress_closes_against_fd_at_box_force_state() -> None:
    """应力 FD 1e-3（ADR-0067 D2）：GPU 总应力（盒同态）vs 全 SCF 应变中心差分。"""
    session, _bag, _prepared, _box_force, state = _gpu_state()
    try:
        gpu_total = state["total"]
        result = validate_stress_fd(
            _config(),
            scf_kwargs={"smearing_sigma": SIGMA, "use_symmetry": False},
            components=[0, 1, 2],
        )
        finite_difference = np.asarray(result.finite_difference_stress, dtype=np.float64)
        deviation = np.abs(gpu_total - finite_difference)
        worst = float(np.nanmax(deviation))
        print(
            f"GPU_G8_STRESS_FD worst={worst:.3e} Ha/Bohr^3 "
            f"(tolerance {result.tolerance_hartree_per_bohr3:.1e}) "
            f"gpu_diag={np.diag(gpu_total)} fd_diag={np.diag(finite_difference)}"
        )
        assert np.all(np.isfinite(gpu_total))
        assert worst <= CLOSURE_TOL
    finally:
        session.clean()
