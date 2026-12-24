"""GB-T1：GPU 轨 nspin2×lda_pz×多物种 device 势直接门＋盒力＋盒态应力（A5）。

覆盖硬门（多物种夹具 H+H+Si：H 无 NLCC、Si 带 NLCC；镜像 N1 自旋门＋A2/A3/A4 模式）：

1. **device 势分量直接门**：``(npt, 2)`` 自旋价密度（ζ(r) ∈ [0, 0.6]）＋多物种 NLCC 芯，
   ``calc_vh_vloc_vxc`` GPU device 支 vs threads host 路：``rho_g``/``vh_g``/``vloc_g``
   ≤1e-12，``rho_total``/``exc_grid``/逐通道 ``vxc`` ≤1e-12；驻留单通道槽取通道 0，
   ``_record_vxc_meta`` 记 ``nspin=2``；两通道差异非零。
2. **盒力（均值势守卫路径）**：nspin2 多物种收敛态（``use_nlcc=False`` 避开 I55c 应力守卫
   入口）box vs canonical 力 s 地板实测断言＋GPU vs threads 同态回放 ≤1e-12＋FD 锚。
3. **盒态应力**：同一收敛态 GPU 总应力 vs threads 总应力（``CROSS_ABS_FLOOR + CROSS_TOL·max|σ|``）＋FD 闭合
   （``CLOSURE_TOL``）；应力走 ``stress_fields`` 的 per-channel 场（``use_nlcc=False``，
   避开 NLCC 应力守卫入口，如实登记）。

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
    concat_spin_occupations,
    make_config,
    replay_box_force,
    run_box_force,
    scatter_g_fields,
    scatter_vxc,
    species_facts,
    spin_channels,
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
MULTI_LENGTH = 12.0
MULTI_POSITIONS = np.array([[2.0, 6.0, 6.0], [10.0, 6.0, 6.0], [6.0, 1.8, 1.8]])
MULTI_RC = 3.5
#: nspin2 多物种 s=1/s=2 实测 box vs canonical 误差（2.28e-4 / 7.09e-5；3e-4 含裕度）。
SPIN_MULTI_FLOOR = 3.0e-4
#: 盒态 GPU vs threads 总应力跨轨判据：``CROSS_ABS_FLOOR + CROSS_TOL·max|σ|``（house norm）。
#: 定档（N3a2 实测，libxc 7.2.1，ADR-0082 D13/D9 登记地板）：nspin2×lda_pz 多物种盒态总应力
#: ``|σ|max = 1.418e-4``，而两轨**各自独立跑 SCF**（不同 FFT 后端＋不同迭代轨迹，
#: ``SCF_KWARGS`` 的 ``tol_drho=1e-9``）⇒ 实测 ``cross_abs = 1.305e-11``（相对 max|σ| = 9.2e-8）。
#: 旧式 ``1e-8·max(|σ|, 1e-3) = 1e-11`` 只留 0.77× 裕度（实测超 30%）。应力是对消主导量
#: （对角由 O(1) 的 ``ρ·v_xc`` 体积分相减得到），跨轨舍入落在绝对 1e-11 档是预期噪声而非物理错
#: （真公式错——漏项/错系数——在 1e-3..1e-4 档，见 ``CLOSURE_TOL``）。现取绝对地板 5e-11
#: （对实测 3.8× 裕度）＋相对项 1e-8·max|σ|；**FD 闭合门 ``CLOSURE_TOL`` 不放松**。
CROSS_ABS_FLOOR = 5e-11
CROSS_TOL = 1e-8
CLOSURE_TOL = 1e-3
SCF_KWARGS = {"max_iter": 100, "tol_drho": 1e-9, "tol_energy": 1e-9}


def _rel_diff(left: np.ndarray, right: np.ndarray) -> float:
    return float(np.linalg.norm(left - right) / max(float(np.linalg.norm(right)), 1e-300))


# ------------------------------------------------------------------ A5 能量/势直接门


def test_gpu_spin_species_potential_components_match_host() -> None:
    """A5：nspin2 多物种 device 势分量直接对拍 host 装配 ≤1e-12（含多物种 NLCC 芯）。"""
    config = make_config(
        ["H", "H", "Si"], SMALL_POSITIONS, [str(PP_H), str(PP_SI)], SMALL_LENGTH, nspin=2
    )
    prepared = prepare_input(config)
    facts = species_facts(prepared)
    positions = np.asarray(prepared["atom_positions"], dtype=np.float64)
    cpu = Session()
    try:
        rho_cpu, core_cpu = stage_session(cpu, prepared, facts, use_nlcc=True)
        total_max = float(np.max(rho_cpu))
        polarization = 0.6 * rho_cpu / total_max
        spin_up = 0.5 * rho_cpu * (1.0 + polarization)
        spin_rho = np.stack([spin_up, rho_cpu - spin_up], axis=-1)
        cpu_total, cpu_exc, cpu_vxc = calc_vh_vloc_vxc(
            cpu, spin_rho, facts["bags"], facts["species_index"], positions,
            rho_core_grid=core_cpu, xc="lda_pz",
        )
        cpu_fields = scatter_g_fields(cpu)
        cpu_slot = scatter_vxc(cpu)
        cpu_total = np.asarray(cpu_total, dtype=np.float64)
        cpu_exc = np.asarray(cpu_exc, dtype=np.float64)
        cpu_vxc = np.asarray(cpu_vxc, dtype=np.float64)
    finally:
        cpu.clean()
    with gpu_session() as gpu:
        _rho_gpu, core_gpu = stage_session(gpu, prepared, facts, use_nlcc=True)
        gpu_total, gpu_exc, gpu_vxc = calc_vh_vloc_vxc(
            gpu, spin_rho, facts["bags"], facts["species_index"], positions,
            rho_core_grid=core_gpu, xc="lda_pz",
        )
        gpu_total = np.asarray(gpu_total, dtype=np.float64)
        gpu_exc = np.asarray(gpu_exc, dtype=np.float64)
        gpu_vxc = np.asarray(gpu_vxc, dtype=np.float64)
        gaps = {}
        for name in ("rho_g", "vh_g", "vloc_g"):
            got = np.asarray(getattr(gpu, name)(), dtype=np.complex128)
            gaps[name] = _rel_diff(got, cpu_fields[name])
            assert gaps[name] <= TOL, f"{name} 跨轨相对差 {gaps[name]:.3e}"
        total_gap = float(np.max(np.abs(gpu_total - cpu_total)))
        exc_gap = _rel_diff(gpu_exc, cpu_exc)
        vxc_gap = _rel_diff(gpu_vxc, cpu_vxc)
        channel_gaps = [_rel_diff(gpu_vxc[:, ch], cpu_vxc[:, ch]) for ch in (0, 1)]
        slot_gap = _rel_diff(
            np.asarray(gpu.vxc_grid(), dtype=np.float64), cpu_slot
        )
        meta = dict(gpu._vxc_state["meta"])
        print(
            f"GB_T1_A5_ENERGY gaps={ {k: round(v, 18) for k, v in gaps.items()} } "
            f"total_abs={total_gap:.3e} exc_rel={exc_gap:.3e} vxc_rel={vxc_gap:.3e} "
            f"ch={ [round(v, 18) for v in channel_gaps] } slot_rel={slot_gap:.3e}"
        )
        assert gpu_total.shape == spin_rho.shape and gpu_vxc.shape == spin_rho.shape
        assert total_gap <= TOL and exc_gap <= TOL and vxc_gap <= TOL
        assert all(gap <= TOL for gap in channel_gaps)
        assert slot_gap <= TOL
        assert float(np.max(np.abs(gpu_vxc[:, 0] - gpu_vxc[:, 1]))) > 1e-3
        assert meta["nspin"] == 2 and meta["spin_index"] is None and meta["averaged"] is False


# ------------------------------------------------------------------ A5 盒力 + 盒态应力


@pytest.fixture(scope="module")
def spin_multi_state() -> dict:
    """A5：nspin2 多物种 L=12 收敛态（use_nlcc=False；盒力/应力门共用一次 SCF）。"""
    config = make_config(
        ["H", "H", "Si"], MULTI_POSITIONS, [str(PP_H), str(PP_SI)], MULTI_LENGTH, nspin=2
    )
    prepared = prepare_input(config)
    facts = species_facts(prepared)
    session = Session(backend="gpu")
    reference = reference_scf(
        session, prepared, smearing_sigma=SIGMA, use_nlcc=False, **SCF_KWARGS
    )
    assert reference["converged"] is True
    channels = spin_channels(reference)
    state = {
        "session": session,
        "config": config,
        "prepared": prepared,
        "facts": facts,
        "reference": reference,
        "channels": channels,
        "occupations": concat_spin_occupations(channels, int(session.nk)),
        "kweights": np.asarray(reference["kpoints"]["weights"], dtype=np.float64),
        "alpha": alpha_for(session),
    }
    try:
        yield state
    finally:
        session.clean()


def test_gpu_spin_species_box_force_floor(spin_multi_state: dict) -> None:
    """A5：nspin2 多物种 box vs canonical 力 s 地板实测断言。"""
    session = spin_multi_state["session"]
    rc = np.array([MULTI_RC, MULTI_RC], dtype=np.float64)
    _canonical, errors = box_floor_errors(
        session,
        spin_multi_state["facts"],
        spin_multi_state["occupations"],
        spin_multi_state["kweights"],
        spin_multi_state["alpha"],
        rc,
        SPH_REFINED,
    )
    print(f"GB_T1_A5_FLOOR errors={ {k: f'{v:.3e}' for k, v in errors.items()} }")
    for refine, error in errors.items():
        assert 0.0 < error <= SPIN_MULTI_FLOOR, f"s={refine} 误差 {error:.3e}"
    assert errors[2] < errors[1] / 2.0


def test_gpu_spin_species_box_force_matches_threads(spin_multi_state: dict) -> None:
    """A5：nspin2 多物种 GPU box 力 vs threads box 力 ≤1e-12（均值势守卫路径）。"""
    session = spin_multi_state["session"]
    meta = dict(session._vxc_state["meta"])
    assert meta["nspin"] == 2 and meta["averaged"] is True
    rc = np.array([MULTI_RC, MULTI_RC], dtype=np.float64)
    box_setup(session, spin_multi_state["facts"], rc, 1, SPH_REFINED)
    gpu_force = run_box_force(
        session,
        spin_multi_state["facts"],
        spin_multi_state["occupations"],
        spin_multi_state["kweights"],
        spin_multi_state["alpha"],
    )
    cpu_force = replay_box_force(
        session,
        spin_multi_state["prepared"],
        spin_multi_state["facts"],
        spin_multi_state["occupations"],
        spin_multi_state["kweights"],
        spin_multi_state["alpha"],
        rc,
        1,
        SPH_REFINED,
    )
    deviation = same(gpu_force, cpu_force)
    print(
        f"GB_T1_A5_CROSS cpu_max={float(np.max(np.abs(cpu_force))):.6e} "
        f"rel={deviation:.3e} abs={float(np.max(np.abs(gpu_force - cpu_force))):.3e}"
    )
    assert np.all(np.isfinite(gpu_force))
    assert float(np.max(np.abs(cpu_force))) > 1e-6
    assert deviation <= TOL


def test_gpu_spin_species_box_force_fd_anchor(spin_multi_state: dict) -> None:
    """A5：nspin2 多物种 box 力 vs 全 SCF FD 力（``use_nlcc=False`` 同口径）。"""
    session = spin_multi_state["session"]
    rc = np.array([MULTI_RC, MULTI_RC], dtype=np.float64)
    box_setup(session, spin_multi_state["facts"], rc, 1, SPH_REFINED)
    box = run_box_force(
        session,
        spin_multi_state["facts"],
        spin_multi_state["occupations"],
        spin_multi_state["kweights"],
        spin_multi_state["alpha"],
    )
    result = validate_forces_fd(
        spin_multi_state["config"],
        components=[(0, 2)],
        scf_kwargs={"smearing_sigma": SIGMA, "use_symmetry": False, "use_nlcc": False},
    )
    finite_difference = np.asarray(result.finite_difference_force, dtype=np.float64)
    deviation = float(abs(box[0, 2] - finite_difference[0, 2]))
    print(
        f"GB_T1_A5_FD box={box[0, 2]:.6e} fd={finite_difference[0, 2]:.6e} "
        f"dev={deviation:.3e} Ha/Bohr ({deviation * EV_PER_HARTREE_BOHR:.3e} eV/Ang)"
    )
    assert deviation <= 0.1 / EV_PER_HARTREE_BOHR
    assert result.passed


def _threads_stress(state: dict) -> np.ndarray:
    cpu = Session(backend="threads")
    try:
        reference = reference_scf(
            cpu, state["prepared"], smearing_sigma=SIGMA, use_nlcc=False, **SCF_KWARGS
        )
        assert reference["converged"] is True
        channels = spin_channels(reference)
        kweights = np.asarray(reference["kpoints"]["weights"], dtype=np.float64)
        return stress_total(
            cpu,
            state["prepared"],
            state["facts"],
            channels,
            kweights,
            reference["energy_terms"],
            use_nlcc=False,
            stress_state=reference["stress_fields"],
        )
    finally:
        cpu.clean()


def test_gpu_spin_species_box_state_stress_matches_threads(spin_multi_state: dict) -> None:
    """A5：nspin2 多物种盒态 GPU 总应力 vs threads 总应力（``CROSS_TOL``）。"""
    gpu_total = stress_total(
        spin_multi_state["session"],
        spin_multi_state["prepared"],
        spin_multi_state["facts"],
        spin_multi_state["channels"],
        spin_multi_state["kweights"],
        spin_multi_state["reference"]["energy_terms"],
        use_nlcc=False,
        stress_state=spin_multi_state["reference"]["stress_fields"],
    )
    threads_total = _threads_stress(spin_multi_state)
    magnitude = float(np.max(np.abs(threads_total)))
    deviation = float(np.max(np.abs(gpu_total - threads_total)))
    print(
        f"GB_T1_A5_STRESS gpu_total_max={float(np.max(np.abs(gpu_total))):.3e} "
        f"cross_abs={deviation:.3e} threads_max={magnitude:.3e} "
        f"rel={deviation / max(magnitude, 1e-300):.3e}"
    )
    assert np.all(np.isfinite(gpu_total))
    assert float(np.max(np.abs(gpu_total))) > 1e-7
    assert deviation <= CROSS_ABS_FLOOR + CROSS_TOL * magnitude


def test_gpu_spin_species_box_state_stress_closes_against_fd(spin_multi_state: dict) -> None:
    """A5：nspin2 多物种 GPU 总应力 vs 全 SCF 应变中心差分（``CLOSURE_TOL``）。"""
    gpu_total = stress_total(
        spin_multi_state["session"],
        spin_multi_state["prepared"],
        spin_multi_state["facts"],
        spin_multi_state["channels"],
        spin_multi_state["kweights"],
        spin_multi_state["reference"]["energy_terms"],
        use_nlcc=False,
        stress_state=spin_multi_state["reference"]["stress_fields"],
    )
    result = validate_stress_fd(
        spin_multi_state["config"],
        scf_kwargs={"smearing_sigma": SIGMA, "use_symmetry": False},
        components=[0, 1, 2],
    )
    finite_difference = np.asarray(result.finite_difference_stress, dtype=np.float64)
    worst = float(np.nanmax(np.abs(gpu_total - finite_difference)))
    print(
        f"GB_T1_A5_STRESS_FD worst={worst:.3e} Ha/Bohr^3 "
        f"(tolerance {result.tolerance_hartree_per_bohr3:.1e})"
    )
    assert np.all(np.isfinite(gpu_total))
    assert worst <= CLOSURE_TOL
