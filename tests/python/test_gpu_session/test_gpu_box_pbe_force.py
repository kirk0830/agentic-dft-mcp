"""GB-T1（R2/W4-2 改写）：GPU 轨 pbe×nspin1×单物种自洽盒力数值门。

原判据（对 canonical 全局能量 FD 锚 / 旧借场力 s 地板）已按 ADR-0085 D4 改写：
1. **范围分离近似观测**：新盒力 vs canonical 力 s=1/s=2 误差记录（不设逼近门）；
2. **跨轨硬门**：GPU box 力 vs threads box 力 ≤1e-12（同态回放，同一 D4 核）；
3. **固定场盒能量 FD 锚**：固定收敛 ψ/ρ 下对盒自身总能（PBE XC 网格输入）中心差分，
   对比解析自洽盒力（不再对 canonical 能量做 FD）。
"""

from __future__ import annotations

import numpy as np
import pytest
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

LENGTH = 14.0
POSITIONS = np.array([[5.0, 7.0, 7.2]])
RC = 4.0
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
    """A6（改写）：PBE box vs canonical 力 s=1/s=2 范围分离观测记录。"""
    session = pbe_state["session"]
    assert dict(session._vxc_state["meta"])["xc"] == "pbe"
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
    print(f"GB_T1_A6_FLOOR_OBS errors={ {k: f'{v:.3e}' for k, v in errors.items()} }")
    assert all(np.isfinite(value) and value >= 0.0 for value in errors.values())


def test_gpu_pbe_box_force_matches_threads(pbe_state: dict) -> None:
    """A6：PBE GPU box 力 vs threads box 力 ≤1e-12（同态回放；同一 D4 核）。"""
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
    deviation = float(np.max(np.abs(gpu_force - cpu_force)))
    print(
        f"GB_T1_A6_CROSS cpu_max={float(np.max(np.abs(cpu_force))):.6e} "
        f"abs={deviation:.3e}"
    )
    assert np.all(np.isfinite(gpu_force))
    assert deviation <= TOL


def test_gpu_pbe_box_force_fd_anchor(pbe_state: dict) -> None:
    """A6（改写）：固定 ψ/ρ 的盒自身能量中心差分 vs 解析盒力（PBE XC 场输入）。"""
    session = pbe_state["session"]
    facts = pbe_state["facts"]
    rc = np.array([RC], dtype=np.float64)
    box_setup(session, facts, rc, 1, SPH_BASIC)
    positions = np.array(session.positions(), dtype=np.float64, copy=True).reshape(-1, 3)
    charges = np.array(session.charges(), dtype=np.float64, copy=True).reshape(-1)
    occ = np.asarray(pbe_state["occupations"][0], dtype=np.float64)
    count = int(np.count_nonzero(occ))
    rho_val = gather_rows(np.asarray(session.rho_grid()), density_rows(session))
    rho_total, exc, _vxc = calc_vh_vloc_vxc(
        session, rho_val, facts["bags"], facts["species_index"], positions, xc="pbe"
    )
    init_box_cache(session, facts["bags"])
    init_vloc_lr_g(session, "mask")
    box = run_box_force(
        session, facts, pbe_state["occupations"], pbe_state["kweights"], pbe_state["alpha"]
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
                session, [occ], pbe_state["kweights"], ewald, strategy="box",
                kb_strategy="box_uniform", rho_val_grid=rho_val,
                rho_total_grid=rho_total, exc_grid=exc, number_of_bands=[count],
            )["energy"]
        )

    delta = 5e-4
    fd = np.zeros(3)
    for comp in range(3):
        values = []
        for sign in (1.0, -1.0):
            moved = positions.copy()
            moved[0, comp] += sign * delta
            values.append(energy_at(moved))
        fd[comp] = -(values[0] - values[1]) / (2.0 * delta)
    deviation = float(np.max(np.abs(box[0] - fd)))
    print(f"GB_T1_A6_FD_ANCHOR box={box[0]} fd={fd} dev={deviation:.3e}")
    assert deviation <= 1e-5
