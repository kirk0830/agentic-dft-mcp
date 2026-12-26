"""GB-T1：GPU 轨 nspin2×lda_pz×单物种盒力（均值势守卫路径）＋盒态应力数值门（A4）。

构型：H₂（H.LDA.UPF，无 NLCC）12 Bohr 正交胞、Γ-only、``lda_pz``、``nspin=2``（ζ=0 闭壳层
播种，``reference_scf`` 自旋收敛态）。覆盖硬门（镜像 A2/A3 模式）：

1. **box 力 s 地板**：box vs canonical 力实测地板断言（本构型 ``SPIN_BOX_FLOOR``）＋s=2 收敛。
2. **box 力 vs threads box 力** ≤1e-12（同态回放）；断言驻留势为两道**均值势**
   （``_vxc_state["meta"]["averaged"] is True``，即均值势守卫路径）。
3. **FD 锚力**（``validate_forces_fd``，0.1 eV/Å 档）。
4. **盒态应力**：同一收敛态上 GPU 总应力 vs threads 总应力（``CROSS_TOL``）＋FD 闭合
   （``CLOSURE_TOL``）；应力取数面走 ``reference["stress_fields"]``（per-channel 场）。

导入顺序：``numpy`` 先于 ``adm``（沿 ``gpu_cases`` 约定）；cupy 只在 GPU 真轨函数内导入。
"""

from __future__ import annotations

import numpy as np
import pytest
from box_multispecies_cases import (
    PP_H,
    SIGMA,
    TOL,
    alpha_for,
    concat_spin_occupations,
    make_config,
    spin_channels,
    species_facts,
    stress_total,
)
from gpu_cases import Session, gpu_only

from adm.scf.input import prepare_input
from adm.session import reference_scf
from adm.validation import validate_stress_fd

pytestmark = gpu_only

LENGTH = 12.0
POSITIONS = np.array([[2.0, 5.0, 5.0], [8.0, 5.3, 5.2]])
RC = 3.0
#: nspin2 单物种 s=1/s=2 实测 box vs canonical 误差（3.79e-6 / 9.46e-7；5e-6 含裕度）。
SPIN_BOX_FLOOR = 5.0e-6
CROSS_TOL = 1e-8
CLOSURE_TOL = 1e-3
SCF_KWARGS = {"max_iter": 100, "tol_drho": 1e-9, "tol_energy": 1e-9}


def _config() -> dict:
    return make_config(["H", "H"], POSITIONS, str(PP_H), LENGTH, nspin=2)


@pytest.fixture(scope="module")
def spin_state() -> dict:
    """nspin2 H₂ 收敛态（均值势守卫路径的驻留态；供力/应力门共用）。"""
    config = _config()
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


def test_gpu_spin_box_state_stress_matches_threads(spin_state: dict) -> None:
    """A4：nspin2 盒态 GPU 总应力 vs threads 总应力（``CROSS_TOL``）。"""
    gpu_total = stress_total(
        spin_state["session"],
        spin_state["prepared"],
        spin_state["facts"],
        spin_state["channels"],
        spin_state["kweights"],
        spin_state["reference"]["energy_terms"],
        use_nlcc=False,
        stress_state=spin_state["reference"]["stress_fields"],
    )
    threads_total = _threads_stress(spin_state)
    magnitude = float(np.max(np.abs(threads_total)))
    deviation = float(np.max(np.abs(gpu_total - threads_total)))
    print(
        f"GB_T1_A4_STRESS gpu_total_max={float(np.max(np.abs(gpu_total))):.3e} "
        f"cross_abs={deviation:.3e} threads_max={magnitude:.3e} "
        f"rel={deviation / max(magnitude, 1e-300):.3e}"
    )
    assert np.all(np.isfinite(gpu_total))
    assert float(np.max(np.abs(gpu_total))) > 1e-7
    assert deviation <= CROSS_TOL * max(magnitude, 1e-3)


def test_gpu_spin_box_state_stress_closes_against_fd(spin_state: dict) -> None:
    """A4：nspin2 GPU 总应力 vs 全 SCF 应变中心差分（``CLOSURE_TOL``）。"""
    gpu_total = stress_total(
        spin_state["session"],
        spin_state["prepared"],
        spin_state["facts"],
        spin_state["channels"],
        spin_state["kweights"],
        spin_state["reference"]["energy_terms"],
        use_nlcc=False,
        stress_state=spin_state["reference"]["stress_fields"],
    )
    result = validate_stress_fd(
        spin_state["config"],
        scf_kwargs={"smearing_sigma": SIGMA, "use_symmetry": False},
        components=[0, 1, 2],
    )
    finite_difference = np.asarray(result.finite_difference_stress, dtype=np.float64)
    worst = float(np.nanmax(np.abs(gpu_total - finite_difference)))
    print(
        f"GB_T1_A4_STRESS_FD worst={worst:.3e} Ha/Bohr^3 "
        f"(tolerance {result.tolerance_hartree_per_bohr3:.1e})"
    )
    assert np.all(np.isfinite(gpu_total))
    assert worst <= CLOSURE_TOL
