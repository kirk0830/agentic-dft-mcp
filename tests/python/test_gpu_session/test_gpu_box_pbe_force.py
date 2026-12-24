"""GB-T1：GPU 轨 pbe×nspin1×单物种盒力数值门（A6；**wave-36/N3b 起 PBE 势走 device 支**）。

构型：单 Si（``Si_ONCV_PBE-1.0.upf``，PBE、无 NLCC）14 Bohr 正交胞、Γ-only。**势装配自
wave-36/N3b 起走 device 支**（``_staging.py`` 判据收 ``pbe``；device 谱梯度/散度＋device
libxc，见 ``tests/python/test_gpu_session/test_gpu_device_pbe.py``）；力核与盒求积同旧走
device 链。本门数值为 device 势＋device 力核下的实测（口径不变，数值随 FFT/泛函浮点路径
在 1e-12 档内重实测，见验收节）。

覆盖硬门（镜像 A2 模式，xc=pbe）：

1. **s 地板**：box vs canonical 力实测地板断言（本构型 ``PBE_BOX_FLOOR``）＋s=2 收敛。
2. **box 力 vs threads box 力** ≤1e-12（同态回放）。
3. **FD 锚力**（``validate_forces_fd``，0.1 eV/Å 档；``use_nlcc=False`` 同口径）。

导入顺序：``numpy`` 先于 ``adm``（沿 ``gpu_cases`` 约定）；cupy 只在 GPU 真轨函数内导入。
"""

from __future__ import annotations

import numpy as np
import pytest
from box_force_cases import EV_PER_HARTREE_BOHR, same
from box_multispecies_cases import (
    PP_SI_PBE,
    SIGMA,
    SPH_BASIC,
    TOL,
    alpha_for,
    box_floor_errors,
    box_setup,
    make_config,
    normal_occupations,
    replay_box_force,
    run_box_force,
    species_facts,
)
from gpu_cases import Session, gpu_only

from adm.scf.input import prepare_input
from adm.session import reference_scf
from adm.validation import validate_forces_fd

pytestmark = gpu_only

LENGTH = 14.0
POSITIONS = np.array([[5.0, 7.0, 7.2]])
RC = 3.5
#: PBE 单 Si s=1/s=2 实测 box vs canonical 误差（1.40e-6 / 5.94e-8；2e-6 含裕度）。
PBE_BOX_FLOOR = 2.0e-6
SCF_KWARGS = {"max_iter": 100, "tol_drho": 1e-9, "tol_energy": 1e-9}


def _config() -> dict:
    return make_config(["Si"], POSITIONS, str(PP_SI_PBE), LENGTH, xc="pbe")


@pytest.fixture(scope="module")
def pbe_state() -> dict:
    """PBE 单 Si 收敛态（device 势场＋device 力核；单次 SCF 共用）。"""
    config = _config()
    prepared = prepare_input(config)
    facts = species_facts(prepared)
    session = Session(backend="gpu")
    reference = reference_scf(
        session, prepared, smearing_sigma=SIGMA, use_nlcc=False, **SCF_KWARGS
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


def test_gpu_pbe_box_force_floor(pbe_state: dict) -> None:
    """A6：PBE box vs canonical 力 s 地板实测断言。"""
    session = pbe_state["session"]
    assert dict(session._vxc_state["meta"])["xc"] == "pbe"  # 钉 meta：pbe（N3b 起走 device 支）
    rc = np.array([RC], dtype=np.float64)
    _canonical, errors = box_floor_errors(
        session,
        pbe_state["facts"],
        pbe_state["occupations"],
        pbe_state["kweights"],
        pbe_state["alpha"],
        rc,
        SPH_BASIC,
    )
    print(f"GB_T1_A6_FLOOR errors={ {k: f'{v:.3e}' for k, v in errors.items()} }")
    for refine, error in errors.items():
        assert 0.0 < error <= PBE_BOX_FLOOR, f"s={refine} 误差 {error:.3e}"
    assert errors[2] < errors[1] / 2.0


def test_gpu_pbe_box_force_matches_threads(pbe_state: dict) -> None:
    """A6：PBE GPU box 力 vs threads box 力 ≤1e-12（同态回放）。"""
    session = pbe_state["session"]
    rc = np.array([RC], dtype=np.float64)
    box_setup(session, pbe_state["facts"], rc, 1, SPH_BASIC)
    gpu_force = run_box_force(
        session,
        pbe_state["facts"],
        pbe_state["occupations"],
        pbe_state["kweights"],
        pbe_state["alpha"],
    )
    cpu_force = replay_box_force(
        session,
        pbe_state["prepared"],
        pbe_state["facts"],
        pbe_state["occupations"],
        pbe_state["kweights"],
        pbe_state["alpha"],
        rc,
        1,
        SPH_BASIC,
    )
    deviation = same(gpu_force, cpu_force)
    print(
        f"GB_T1_A6_CROSS cpu_max={float(np.max(np.abs(cpu_force))):.6e} "
        f"rel={deviation:.3e} abs={float(np.max(np.abs(gpu_force - cpu_force))):.3e}"
    )
    assert np.all(np.isfinite(gpu_force))
    assert float(np.max(np.abs(cpu_force))) > 1e-6
    assert deviation <= TOL


def test_gpu_pbe_box_force_fd_anchor(pbe_state: dict) -> None:
    """A6：PBE box 力 vs 全 SCF FD 力（0.1 eV/Å 档，``use_nlcc=False`` 同口径）。"""
    session = pbe_state["session"]
    rc = np.array([RC], dtype=np.float64)
    box_setup(session, pbe_state["facts"], rc, 1, SPH_BASIC)
    box = run_box_force(
        session,
        pbe_state["facts"],
        pbe_state["occupations"],
        pbe_state["kweights"],
        pbe_state["alpha"],
    )
    result = validate_forces_fd(
        pbe_state["config"],
        components=[(0, 2)],
        scf_kwargs={"smearing_sigma": SIGMA, "use_symmetry": False, "use_nlcc": False},
    )
    finite_difference = np.asarray(result.finite_difference_force, dtype=np.float64)
    deviation = float(abs(box[0, 2] - finite_difference[0, 2]))
    print(
        f"GB_T1_A6_FD box={box[0, 2]:.6e} fd={finite_difference[0, 2]:.6e} "
        f"dev={deviation:.3e} Ha/Bohr ({deviation * EV_PER_HARTREE_BOHR:.3e} eV/Ang)"
    )
    assert deviation <= 0.1 / EV_PER_HARTREE_BOHR
    assert result.passed
