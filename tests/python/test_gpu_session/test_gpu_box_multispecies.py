"""GB-T1：GPU 轨多物种（nspin1 × lda_pz）势/盒力/盒态应力数值门（A1/A2/A3）。

覆盖硬门（全部 abk-gpu 真轨；镜像既有单物种门模式，不新造对拍框架）：

1. **A1 势分量直接对拍**：多物种 H+H+Si（无 NLCC H ＋ NLCC Si）staging 态，
   ``calc_vh_vloc_vxc`` GPU device 支 vs threads host 装配：``rho_g``/``vh_g``/``vloc_g``
   ≤1e-12、``vxc_grid`` ≤1e-12（含 NLCC 芯密度），实测地板打印。
2. **A2 盒力**：多物种盒力 vs threads box 力同态回放 ≤1e-12＋s 地板实测断言（本构型实测
   ``MULTI_BOX_FLOOR``）＋FD 锚（``validate_forces_fd``，0.1 eV/Å 档）。
3. **A3 盒态应力**：同一收敛态上 box 力工作＋GPU 总应力 vs threads 总应力（``CROSS_TOL``）
   ＋FD 闭合（``CLOSURE_TOL``）。

导入顺序：``numpy`` 先于 ``adm``（沿 ``gpu_cases`` 约定）；cupy 只在 GPU 真轨函数内导入。
"""

from __future__ import annotations

import numpy as np
import pytest
from box_force_cases import EV_PER_HARTREE_BOHR, same
from box_multispecies_cases import (
    PP_H,
    PP_SI,
    SIGMA,
    SPH_BASIC,
    SPH_REFINED,
    TOL,
    alpha_for,
    box_floor_errors,
    box_setup,
    make_config,
    normal_occupations,
    replay_box_force,
    run_box_force,
    scatter_g_fields,
    scatter_vxc,
    species_facts,
    stage_session,
    stress_total,
)
from gpu_cases import Session, gpu_only, gpu_session

from adm.scf.input import prepare_input
from adm.session import calc_vh_vloc_vxc, reference_scf
from adm.validation import validate_forces_fd, validate_stress_fd

pytestmark = gpu_only

SMALL_LENGTH = 10.0
SMALL_POSITIONS = np.array([[2.5, 5.0, 5.0], [4.0, 5.0, 5.0], [7.0, 5.2, 5.1]])
SMALL_RC = 2.5
MULTI_LENGTH = 12.0
MULTI_POSITIONS = np.array([[2.0, 6.0, 6.0], [10.0, 6.0, 6.0], [6.0, 1.8, 1.8]])
MULTI_RC = 3.5
#: 多物种 L=12 构型 s=1/s=2 实测 box vs canonical 误差（3e-4 含 33% 裕度；禁照抄单物种）。
MULTI_BOX_FLOOR = 3.0e-4
CROSS_TOL = 1e-8
CLOSURE_TOL = 1e-3
SCF_KWARGS = {"max_iter": 100, "tol_drho": 1e-9, "tol_energy": 1e-9}


def _multi_config(length: float, positions: np.ndarray) -> dict:
    return make_config(["H", "H", "Si"], positions, [str(PP_H), str(PP_SI)], length)


def _rel_diff(left: np.ndarray, right: np.ndarray) -> float:
    return float(np.linalg.norm(left - right) / max(float(np.linalg.norm(right)), 1e-300))


# ------------------------------------------------------------------ A1 device 势分量


def test_gpu_multispecies_potential_components_match_host() -> None:
    """A1：多物种 device 势分量（rho_g/vh_g/vloc_g/vxc_grid）直接对拍 host 装配 ≤1e-12。"""
    prepared = prepare_input(_multi_config(SMALL_LENGTH, SMALL_POSITIONS))
    facts = species_facts(prepared)
    positions = np.asarray(prepared["atom_positions"], dtype=np.float64)
    cpu = Session()
    try:
        rho_cpu, core_cpu = stage_session(cpu, prepared, facts, use_nlcc=True)
        calc_vh_vloc_vxc(
            cpu, rho_cpu, facts["bags"], facts["species_index"], positions,
            rho_core_grid=core_cpu, xc="lda_pz",
        )
        cpu_fields = scatter_g_fields(cpu)
        cpu_vxc = scatter_vxc(cpu)
    finally:
        cpu.clean()
    with gpu_session() as gpu:
        rho_gpu, core_gpu = stage_session(gpu, prepared, facts, use_nlcc=True)
        calc_vh_vloc_vxc(
            gpu, rho_gpu, facts["bags"], facts["species_index"], positions,
            rho_core_grid=core_gpu, xc="lda_pz",
        )
        gaps = {}
        for name in ("rho_g", "vh_g", "vloc_g"):
            got = np.asarray(getattr(gpu, name)(), dtype=np.complex128)
            gaps[name] = _rel_diff(got, cpu_fields[name])
            assert gaps[name] <= TOL, f"{name} 多物种跨轨相对差 {gaps[name]:.3e}"
        vxc_gap = float(
            np.max(np.abs(np.asarray(gpu.vxc_grid(), dtype=np.float64) - cpu_vxc))
        )
        print(
            f"GB_T1_A1 gaps={ {k: round(v, 18) for k, v in gaps.items()} } "
            f"vxc_abs={vxc_gap:.3e}"
        )
        assert vxc_gap <= TOL


# ------------------------------------------------------------------ A2 盒力


@pytest.fixture(scope="module")
def multi_state() -> dict:
    """A2/A3 多物种 L=12 构型收敛态（use_nlcc=True 供盒力含芯路径；单次 SCF 共用）。"""
    config = _multi_config(MULTI_LENGTH, MULTI_POSITIONS)
    prepared = prepare_input(config)
    facts = species_facts(prepared)
    session = Session(backend="gpu")
    reference = reference_scf(
        session, prepared, smearing_sigma=SIGMA, use_nlcc=True, **SCF_KWARGS
    )
    assert reference["converged"] is True
    state = {
        "session": session,
        "config": config,
        "prepared": prepared,
        "facts": facts,
        "occupations": normal_occupations(reference),
        "kweights": np.asarray(reference["kpoints"]["weights"], dtype=np.float64),
        "alpha": alpha_for(session),
    }
    try:
        yield state
    finally:
        session.clean()


def test_gpu_multispecies_box_force_floor(multi_state: dict) -> None:
    """A2：box vs canonical 力 s 地板实测断言（本构型实测地板＋s=2 收敛）。"""
    session = multi_state["session"]
    rc = np.array([MULTI_RC, MULTI_RC], dtype=np.float64)
    _canonical, errors = box_floor_errors(
        session,
        multi_state["facts"],
        multi_state["occupations"],
        multi_state["kweights"],
        multi_state["alpha"],
        rc,
        SPH_REFINED,
    )
    print(f"GB_T1_A2_FLOOR errors={ {k: f'{v:.3e}' for k, v in errors.items()} }")
    for refine, error in errors.items():
        assert 0.0 < error <= MULTI_BOX_FLOOR, f"s={refine} 误差 {error:.3e}"
    assert errors[2] < errors[1] / 2.0


def test_gpu_multispecies_box_force_matches_threads(multi_state: dict) -> None:
    """A2：同态回放 GPU box 力 vs threads box 力 ≤1e-12。"""
    session = multi_state["session"]
    rc = np.array([MULTI_RC, MULTI_RC], dtype=np.float64)
    box_setup(session, multi_state["facts"], rc, 1, SPH_REFINED)
    gpu_force = run_box_force(
        session,
        multi_state["facts"],
        multi_state["occupations"],
        multi_state["kweights"],
        multi_state["alpha"],
    )
    cpu_force = replay_box_force(
        session,
        multi_state["prepared"],
        multi_state["facts"],
        multi_state["occupations"],
        multi_state["kweights"],
        multi_state["alpha"],
        rc,
        1,
        SPH_REFINED,
    )
    deviation = same(gpu_force, cpu_force)
    print(
        f"GB_T1_A2_CROSS cpu_max={float(np.max(np.abs(cpu_force))):.6e} "
        f"rel={deviation:.3e} abs={float(np.max(np.abs(gpu_force - cpu_force))):.3e}"
    )
    assert np.all(np.isfinite(gpu_force))
    assert float(np.max(np.abs(cpu_force))) > 1e-6
    assert deviation <= TOL


def test_gpu_multispecies_box_force_fd_anchor(multi_state: dict) -> None:
    """A2：多物种 box 力 vs 全 SCF FD 力（0.1 eV/Å 档，沿既有 FD 锚先例）。"""
    session = multi_state["session"]
    rc = np.array([MULTI_RC, MULTI_RC], dtype=np.float64)
    box_setup(session, multi_state["facts"], rc, 1, SPH_REFINED)
    box = run_box_force(
        session,
        multi_state["facts"],
        multi_state["occupations"],
        multi_state["kweights"],
        multi_state["alpha"],
    )
    result = validate_forces_fd(
        multi_state["config"],
        components=[(0, 2)],
        scf_kwargs={"smearing_sigma": SIGMA, "use_symmetry": False},
    )
    finite_difference = np.asarray(result.finite_difference_force, dtype=np.float64)
    deviation = float(abs(box[0, 2] - finite_difference[0, 2]))
    print(
        f"GB_T1_A2_FD box={box[0, 2]:.6e} fd={finite_difference[0, 2]:.6e} "
        f"dev={deviation:.3e} Ha/Bohr ({deviation * EV_PER_HARTREE_BOHR:.3e} eV/Ang)"
    )
    assert deviation <= 0.1 / EV_PER_HARTREE_BOHR
    assert result.passed


# ------------------------------------------------------------------ A3 盒态应力


@pytest.fixture(scope="module")
def multi_stress_state() -> dict:
    """A3：多物种 L=10 收敛态（use_nlcc=False；盒力见证＋设备总应力取数）。"""
    config = _multi_config(SMALL_LENGTH, SMALL_POSITIONS)
    prepared = prepare_input(config)
    facts = species_facts(prepared)
    session = Session(backend="gpu")
    reference = reference_scf(
        session, prepared, smearing_sigma=SIGMA, use_nlcc=False, **SCF_KWARGS
    )
    assert reference["converged"] is True
    occupations = normal_occupations(reference)
    kweights = np.asarray(reference["kpoints"]["weights"], dtype=np.float64)
    alpha = alpha_for(session)
    box_setup(session, facts, np.array([SMALL_RC, SMALL_RC]), 1, SPH_BASIC)
    box_force = run_box_force(session, facts, occupations, kweights, alpha)
    total = stress_total(
        session,
        prepared,
        facts,
        occupations,
        kweights,
        reference["energy_terms"],
        use_nlcc=False,
    )
    state = {
        "session": session,
        "config": config,
        "prepared": prepared,
        "facts": facts,
        "reference": reference,
        "box_force": box_force,
        "total": total,
        "occupations": occupations,
        "kweights": kweights,
    }
    try:
        yield state
    finally:
        session.clean()


def _threads_stress(state: dict) -> np.ndarray:
    facts = state["facts"]
    cpu = Session(backend="threads")
    try:
        reference = reference_scf(
            cpu, state["prepared"], smearing_sigma=SIGMA, use_nlcc=False, **SCF_KWARGS
        )
        assert reference["converged"] is True
        occupations = normal_occupations(reference)
        kweights = np.asarray(reference["kpoints"]["weights"], dtype=np.float64)
        return stress_total(
            cpu,
            state["prepared"],
            facts,
            occupations,
            kweights,
            reference["energy_terms"],
            use_nlcc=False,
        )
    finally:
        cpu.clean()


def test_gpu_multispecies_box_stress_matches_threads(multi_stress_state: dict) -> None:
    """A3：同一 box 力收敛态上 GPU 总应力 vs threads 总应力（``CROSS_TOL``）。"""
    gpu_total = multi_stress_state["total"]
    threads_total = _threads_stress(multi_stress_state)
    magnitude = float(np.max(np.abs(threads_total)))
    deviation = float(np.max(np.abs(gpu_total - threads_total)))
    print(
        f"GB_T1_A3_CROSS box_force_max={float(np.max(np.abs(multi_stress_state['box_force']))):.3e} "
        f"gpu_total_max={float(np.max(np.abs(gpu_total))):.3e} "
        f"cross_abs={deviation:.3e} threads_max={magnitude:.3e} "
        f"rel={deviation / max(magnitude, 1e-300):.3e}"
    )
    assert np.all(np.isfinite(gpu_total))
    assert float(np.max(np.abs(gpu_total))) > 1e-7
    assert float(np.max(np.abs(multi_stress_state["box_force"]))) > 0.0
    assert deviation <= CROSS_TOL * max(magnitude, 1e-3)


def test_gpu_multispecies_box_stress_closes_against_fd(multi_stress_state: dict) -> None:
    """A3：多物种 GPU 总应力 vs 全 SCF 应变中心差分（``CLOSURE_TOL``）。"""
    gpu_total = multi_stress_state["total"]
    result = validate_stress_fd(
        multi_stress_state["config"],
        scf_kwargs={"smearing_sigma": SIGMA, "use_symmetry": False},
        components=[0, 1, 2],
    )
    finite_difference = np.asarray(result.finite_difference_stress, dtype=np.float64)
    worst = float(np.nanmax(np.abs(gpu_total - finite_difference)))
    print(
        f"GB_T1_A3_STRESS_FD worst={worst:.3e} Ha/Bohr^3 "
        f"(tolerance {result.tolerance_hartree_per_bohr3:.1e})"
    )
    assert np.all(np.isfinite(gpu_total))
    assert worst <= CLOSURE_TOL
