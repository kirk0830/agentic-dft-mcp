"""wave-36/N3c（G3，R2/W4-2 改写）：pbe 盒力门（nspin1×多物种 / nspin1×单物种）。

nspin=2 自旋分辨力基本门归 ADR-0085 D11 W6（本档显式 NotImplementedError 守卫）。
判据按 D4 改写为：范围分离近似观测记录＋跨轨一致性硬门（GPU vs threads ≤1e-12）＋
固定 ψ/ρ 的盒自身总能中心差分锚（PBE XC 场输入）。构型：C+Si / Si（ONCV PBE 无 NLCC）。
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pytest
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
    make_config,
    normal_occupations,
    replay_box_force,
    run_box_force,
    species_facts,
)
from gpu_cases import Session, gpu_only

from adm.scf.ewald import calc_ewald_energy
from adm.scf.input import prepare_input
from adm.session import (
    calc_energy,
    init_box_cache,
    init_vloc_lr_g,
    reference_scf,
    set_positions_charges,
)
from adm.session._layout import density_rows, gather_rows
from adm.session._staging import calc_vh_vloc_vxc

pytestmark = gpu_only

MULTI_LENGTH = 12.0
MULTI_POSITIONS = np.array([[3.8, 6.2, 5.9], [7.8, 5.8, 6.3]])
SINGLE_LENGTH = 14.0
SINGLE_POSITIONS = np.array([[5.0, 7.0, 7.2]])
RC = 4.0
MULTI_PP_PATHS = [str(PP_C_PBE), str(PP_SI_PBE)]
SCF_KWARGS = {"max_iter": 100, "tol_drho": 1e-9, "tol_energy": 1e-9}

CASES = (
    {
        "name": "nspin1_multi",
        "symbols": ["C", "Si"],
        "positions": MULTI_POSITIONS,
        "pp_path": MULTI_PP_PATHS,
        "length": MULTI_LENGTH,
        "orders": SPH_REFINED,
    },
    {
        "name": "nspin1_single",
        "symbols": ["Si"],
        "positions": SINGLE_POSITIONS,
        "pp_path": str(PP_SI_PBE),
        "length": SINGLE_LENGTH,
        "orders": SPH_BASIC,
    },
)


@pytest.fixture(scope="module", params=CASES, ids=[case["name"] for case in CASES])
def pbe_box_state(request: pytest.FixtureRequest) -> Iterator[dict]:
    """组合 pbe 收敛态（device 势场＋device 力核；每组合一次 SCF 共用）。"""
    case = request.param
    config = make_config(
        case["symbols"], case["positions"], case["pp_path"], case["length"], xc="pbe"
    )
    prepared = prepare_input(config)
    facts = species_facts(prepared)
    session = Session(backend="gpu")
    reference = reference_scf(
        session, prepared, smearing_sigma=SIGMA, use_nlcc=False, **SCF_KWARGS
    )
    assert reference["converged"] is True
    state = {
        "case": case,
        "session": session,
        "config": config,
        "prepared": prepared,
        "facts": facts,
        "occupations": normal_occupations(reference),
        "kweights": np.asarray(reference["kpoints"]["weights"], dtype=np.float64),
        "alpha": alpha_for(session),
        "rc": np.full(case["positions"].shape[0], RC, dtype=np.float64),
    }
    try:
        yield state
    finally:
        session.clean()


def test_gpu_pbe_box_force_floor(pbe_box_state: dict) -> None:
    """G3（改写）：pbe box vs canonical 力 s=1/s=2 范围分离观测记录。"""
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
    print(f"N3C_G3_FLOOR_OBS {case['name']} errors={ {k: f'{v:.3e}' for k, v in errors.items()} }")
    assert all(np.isfinite(value) and value >= 0.0 for value in errors.values())


def test_gpu_pbe_box_force_matches_threads(pbe_box_state: dict) -> None:
    """G3：pbe GPU box 力 vs threads box 力 ≤1e-12（nspin1 多物种/单物种）。"""
    case = pbe_box_state["case"]
    session = pbe_box_state["session"]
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
    deviation = float(np.max(np.abs(gpu_force - cpu_force)))
    print(
        f"N3C_G3_CROSS {case['name']} cpu_max={float(np.max(np.abs(cpu_force))):.6e} "
        f"abs={deviation:.3e}"
    )
    assert np.all(np.isfinite(gpu_force))
    assert float(np.max(np.abs(cpu_force))) > 1e-8
    assert deviation <= TOL


def test_gpu_pbe_box_force_fd_anchor(pbe_box_state: dict) -> None:
    """G3（改写）：固定 ψ/ρ 的盒自身总能中心差分 vs 解析盒力（逐原子代表分量）。"""
    case = pbe_box_state["case"]
    session = pbe_box_state["session"]
    facts = pbe_box_state["facts"]
    box_setup(session, facts, pbe_box_state["rc"], 1, case["orders"])
    positions = np.array(session.positions(), dtype=np.float64, copy=True).reshape(-1, 3)
    charges = np.array(session.charges(), dtype=np.float64, copy=True).reshape(-1)
    occ = np.asarray(pbe_box_state["occupations"][0], dtype=np.float64)
    count = int(np.count_nonzero(occ))
    rho_val = gather_rows(np.asarray(session.rho_grid()), density_rows(session))
    rho_total, exc, _vxc = calc_vh_vloc_vxc(
        session, rho_val, facts["bags"], facts["species_index"], positions, xc="pbe"
    )
    init_box_cache(session, facts["bags"])
    init_vloc_lr_g(session, "mask")
    box = run_box_force(
        session,
        facts,
        pbe_box_state["occupations"],
        pbe_box_state["kweights"],
        pbe_box_state["alpha"],
    )

    def energy_at(moved: np.ndarray) -> float:
        set_positions_charges(session, moved, charges)
        calc_vh_vloc_vxc(
            session, rho_val, facts["bags"], facts["species_index"], moved, xc="pbe"
        )
        init_box_cache(session, facts["bags"])
        init_vloc_lr_g(session, "mask")
        cell = np.asarray(session.lattice(), dtype=np.float64).reshape(3, 3)
        ewald = calc_ewald_energy(
            cell, moved, charges, float(session.forces_cutoff_rho_hartree)
        )
        return float(
            calc_energy(
                session, [occ], pbe_box_state["kweights"], ewald, strategy="box",
                kb_strategy="box_uniform", rho_val_grid=rho_val,
                rho_total_grid=rho_total, exc_grid=exc, number_of_bands=[count],
            )["energy"]
        )

    delta = 5e-4
    worst = 0.0
    for atom in range(positions.shape[0]):
        comp = 2
        values = []
        for sign in (1.0, -1.0):
            moved = positions.copy()
            moved[atom, comp] += sign * delta
            values.append(energy_at(moved))
        fd = -(values[0] - values[1]) / (2.0 * delta)
        worst = max(worst, float(abs(box[atom, comp] - fd)))
        print(
            f"N3C_G3_FD_ANCHOR {case['name']} atom={atom} box={box[atom, comp]:.6e} "
            f"fd={fd:.6e} dev={abs(box[atom, comp] - fd):.3e}"
        )
    assert worst <= 1e-5
