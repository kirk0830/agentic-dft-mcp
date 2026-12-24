"""wave-36/N3c（G3）：pbe 盒力门三组合（nspin1×多物种 / nspin2×单物种 / nspin2×多物种）。

镜像 GB-T1 A6 ``test_gpu_box_pbe_force.py``（s 地板 / vs threads ≤1e-12 / FD 锚 0.1 eV/Å）与
A5 ``test_gpu_box_spin_species.py``（nspin2 均值势守卫路径：``_vxc_state["meta"]["averaged"]``）。
构型：多物种 C+Si（``C_ONCV_PBE-1.0.upf`` / ``Si_ONCV_PBE-1.0.upf``，两 ONCV PBE 均无 NLCC 段，
``use_nlcc=False``）+ 单物种 Si PBE；Γ-only 正交胞。

PBE×nspin2 的噪声地板（ADR-0082 D13）：``reference_scf`` 与 FD 锚的 SCF 默认口径取
``adm.validation._scf_defaults.default_scf_kwargs(nspin, "pbe")``（仅 nspin2×pbe 的 ``tol_drho``
放到 ``NSPIN2_PBE_TOL_DRHO_FLOOR=1e-8``）；nspin1 用 A6 既有 ``SCF_KWARGS``。

覆盖硬门：

1. **s 地板**：box vs canonical 力实测地板断言（逐组合独立登记常量）＋s=2 收敛。
2. **box 力 vs threads box 力** ≤1e-12（同态回放）；nspin2 断言驻留势为两道均值势。
3. **FD 锚力**（``validate_forces_fd``，0.1 eV/Å 档；``use_nlcc=False`` 同口径）。

导入顺序：``numpy`` 先于 ``adm``（沿 ``gpu_cases`` 约定）；cupy 只在 GPU 真轨函数内导入。
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pytest
from box_force_cases import EV_PER_HARTREE_BOHR, same
from box_multispecies_cases import (
    PP_C_PBE,
    PP_SI_PBE,
    SIGMA,
    SPH_BASIC,
    SPH_REFINED,
    TOL,
    alpha_for,
    box_floor_errors,
    box_setup,
    concat_spin_occupations,
    make_config,
    normal_occupations,
    replay_box_force,
    run_box_force,
    species_facts,
    spin_channels,
)
from gpu_cases import Session, gpu_only

from adm.scf.input import prepare_input
from adm.session import reference_scf
from adm.validation import validate_forces_fd
from adm.validation._scf_defaults import default_scf_kwargs

pytestmark = gpu_only

MULTI_LENGTH = 12.0
MULTI_POSITIONS = np.array([[3.8, 6.2, 5.9], [7.8, 5.8, 6.3]])
SINGLE_LENGTH = 14.0
SINGLE_POSITIONS = np.array([[5.0, 7.0, 7.2]])
RC = 3.5
MULTI_PP_PATHS = [str(PP_C_PBE), str(PP_SI_PBE)]
SINGLE_SCF_KWARGS = {"max_iter": 100, "tol_drho": 1e-9, "tol_energy": 1e-9}
#: s=1/s=2 实测 box vs canonical 力地板（逐组合登记，禁照抄单物种数值；见卡验收节）。
#: nspin1_multi 实测 1.801e-4 / 5.714e-6 → 3e-4（1.67× 裕度）。
MULTI_NSPIN1_FLOOR = 3.0e-4
#: nspin2_single 实测 1.407e-6 / 6.814e-8 → 2e-6（1.42× 裕度，同 A6 单物种常数）。
SINGLE_NSPIN2_FLOOR = 2.0e-6
#: nspin2_multi 实测 1.801e-4 / 5.694e-6 → 3e-4（1.67× 裕度）。
MULTI_NSPIN2_FLOOR = 3.0e-4

CASES = (
    {
        "name": "nspin1_multi",
        "symbols": ["C", "Si"],
        "positions": MULTI_POSITIONS,
        "pp_path": MULTI_PP_PATHS,
        "length": MULTI_LENGTH,
        "nspin": 1,
        "orders": SPH_REFINED,
        "floor": MULTI_NSPIN1_FLOOR,
    },
    {
        "name": "nspin2_single",
        "symbols": ["Si"],
        "positions": SINGLE_POSITIONS,
        "pp_path": str(PP_SI_PBE),
        "length": SINGLE_LENGTH,
        "nspin": 2,
        "orders": SPH_BASIC,
        "floor": SINGLE_NSPIN2_FLOOR,
    },
    {
        "name": "nspin2_multi",
        "symbols": ["C", "Si"],
        "positions": MULTI_POSITIONS,
        "pp_path": MULTI_PP_PATHS,
        "length": MULTI_LENGTH,
        "nspin": 2,
        "orders": SPH_REFINED,
        "floor": MULTI_NSPIN2_FLOOR,
    },
)


@pytest.fixture(scope="module", params=CASES, ids=[case["name"] for case in CASES])
def pbe_box_state(request: pytest.FixtureRequest) -> Iterator[dict]:
    """组合 pbe 收敛态（device 势场＋device 力核；每组合一次 SCF 共用）。"""
    case = request.param
    config = make_config(
        case["symbols"], case["positions"], case["pp_path"], case["length"],
        xc="pbe", nspin=case["nspin"],
    )
    prepared = prepare_input(config)
    facts = species_facts(prepared)
    session = Session(backend="gpu")
    scf_kwargs = (
        default_scf_kwargs(2, "pbe")
        if case["nspin"] == 2
        else dict(SINGLE_SCF_KWARGS)
    )
    reference = reference_scf(
        session, prepared, smearing_sigma=SIGMA, use_nlcc=False, **scf_kwargs
    )
    assert reference["converged"] is True
    if case["nspin"] == 2:
        channels = spin_channels(reference)
        occupations = concat_spin_occupations(channels, int(session.nk))
    else:
        occupations = normal_occupations(reference)
    state = {
        "case": case,
        "session": session,
        "config": config,
        "prepared": prepared,
        "facts": facts,
        "occupations": occupations,
        "kweights": np.asarray(reference["kpoints"]["weights"], dtype=np.float64),
        "alpha": alpha_for(session),
        "rc": np.full(case["positions"].shape[0], RC, dtype=np.float64),
    }
    try:
        yield state
    finally:
        session.clean()


def test_gpu_pbe_box_force_floor(pbe_box_state: dict) -> None:
    """G3：pbe box vs canonical 力 s 地板实测断言（三组合各自登记地板）。"""
    case = pbe_box_state["case"]
    session = pbe_box_state["session"]
    assert session._vxc_state["xc"] == "pbe"
    _canonical, errors = box_floor_errors(
        session,
        pbe_box_state["facts"],
        pbe_box_state["occupations"],
        pbe_box_state["kweights"],
        pbe_box_state["alpha"],
        pbe_box_state["rc"],
        case["orders"],
    )
    print(f"N3C_G3_FLOOR {case['name']} errors={ {k: f'{v:.3e}' for k, v in errors.items()} }")
    for refine, error in errors.items():
        assert 0.0 < error <= float(case["floor"]), f"s={refine} 误差 {error:.3e}"
    assert errors[2] < errors[1] / 2.0


def test_gpu_pbe_box_force_matches_threads(pbe_box_state: dict) -> None:
    """G3：pbe GPU box 力 vs threads box 力 ≤1e-12（nspin2 走均值势守卫路径）。"""
    case = pbe_box_state["case"]
    session = pbe_box_state["session"]
    if case["nspin"] == 2:
        meta = dict(session._vxc_state["meta"])
        assert meta["nspin"] == 2 and meta["averaged"] is True
    box_setup(session, pbe_box_state["facts"], pbe_box_state["rc"], 1, case["orders"])
    gpu_force = run_box_force(
        session,
        pbe_box_state["facts"],
        pbe_box_state["occupations"],
        pbe_box_state["kweights"],
        pbe_box_state["alpha"],
    )
    cpu_force = replay_box_force(
        session,
        pbe_box_state["prepared"],
        pbe_box_state["facts"],
        pbe_box_state["occupations"],
        pbe_box_state["kweights"],
        pbe_box_state["alpha"],
        pbe_box_state["rc"],
        1,
        case["orders"],
    )
    deviation = same(gpu_force, cpu_force)
    print(
        f"N3C_G3_CROSS {case['name']} cpu_max={float(np.max(np.abs(cpu_force))):.6e} "
        f"rel={deviation:.3e} abs={float(np.max(np.abs(gpu_force - cpu_force))):.3e}"
    )
    assert np.all(np.isfinite(gpu_force))
    assert float(np.max(np.abs(cpu_force))) > 1e-6
    assert deviation <= TOL


def _fd_scf_kwargs(state: dict) -> dict:
    """FD 锚的 SCF 口径：nspin2×pbe 用 D13 地板（``default_scf_kwargs``），其余同 A4/A5/A6。"""
    options = {"smearing_sigma": SIGMA, "use_symmetry": False, "use_nlcc": False}
    if state["case"]["nspin"] == 2:
        return {**default_scf_kwargs(2, "pbe"), **options}
    return options


def test_gpu_pbe_box_force_fd_anchor(pbe_box_state: dict) -> None:
    """G3：pbe box 力 vs 全 SCF FD 力（0.1 eV/Å 档，``use_nlcc=False`` 同口径）。"""
    case = pbe_box_state["case"]
    session = pbe_box_state["session"]
    box_setup(session, pbe_box_state["facts"], pbe_box_state["rc"], 1, case["orders"])
    box = run_box_force(
        session,
        pbe_box_state["facts"],
        pbe_box_state["occupations"],
        pbe_box_state["kweights"],
        pbe_box_state["alpha"],
    )
    result = validate_forces_fd(
        pbe_box_state["config"],
        components=[(0, 2)],
        scf_kwargs=_fd_scf_kwargs(pbe_box_state),
    )
    finite_difference = np.asarray(result.finite_difference_force, dtype=np.float64)
    deviation = float(abs(box[0, 2] - finite_difference[0, 2]))
    print(
        f"N3C_G3_FD {case['name']} box={box[0, 2]:.6e} fd={finite_difference[0, 2]:.6e} "
        f"dev={deviation:.3e} Ha/Bohr ({deviation * EV_PER_HARTREE_BOHR:.3e} eV/Ang)"
    )
    assert deviation <= 0.1 / EV_PER_HARTREE_BOHR
    assert result.passed
