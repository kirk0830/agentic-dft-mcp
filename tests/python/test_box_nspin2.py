"""ADR-0085 增补 A5 / A5.1（W6-1）：``nspin=2`` 盒策略 E/F/S threads 轨基本门。

覆盖：按通道盒 SCF 严格不动点、盒力/盒应力通道拼接与显式 ψ 契约、驻留 ``wfc`` 逐位保护、
零借场、单通道退化对拍（nspin=2 只占通道 0 == nspin=1 同 ψ 同占据）、守卫、以及
``nspin=2`` 自洽 FD 基本门（位置中心差分力 ≤1e-4 Ha/Bohr、应变中心差分应力 ≤1e-5 Ha/Bohr³）。
"""

from __future__ import annotations

import numpy as np
import pytest

from adm.scf.stress import STRAIN_COMPONENTS
from adm.scf.stress_analytic import ewald_reference
from adm.session import (
    calc_energy,
    calc_stress,
    set_positions_charges,
    stress_terms,
)
from box_force_state import (
    CHARGES,
    KWEIGHTS,
    POSITIONS,
    SPECIES,
    alpha_of,
    angular,
    read_upf_si,
)
from box_spin_state import (
    OCC0,
    OCC_FLAT,
    OCC_NESTED,
    cell_of,
    channel_rows_for_force,
    expand_for_outputs,
    initial_density,
    spin_box_stress,
    spin_box_stress_terms,
    spin_energy,
    spin_force,
    spin_run_scf,
    spin_session,
    spin_stress_state,
    strain_geometry,
)

UPF = read_upf_si()
STRATEGIES = ("box_uniform", "box_spherical")


@pytest.fixture(scope="module")
def upf() -> dict:
    return UPF


def _converged(kb_strategy: str, cell_name: str = "ortho") -> dict:
    """按通道盒 SCF 到严格不动点并扩容到拼接容量，返回收敛态与扩容后的网格。"""
    session = spin_session(UPF, cell=cell_of(cell_name))
    state = spin_run_scf(session, UPF, POSITIONS, initial_density(session), kb_strategy)
    rho_xc, exc, vxc = expand_for_outputs(session, UPF, POSITIONS, state["rho"])
    return {
        "session": session, "state": state, "rho_xc": rho_xc, "exc": exc, "vxc": vxc,
    }


@pytest.mark.parametrize("kb_strategy", STRATEGIES)
def test_nspin2_box_scf_converges_and_energy_nonzero(kb_strategy: str) -> None:
    """按通道盒 SCF 收敛（dr2/dE 双门）+ 盒能量有限且分项非全零。"""
    built = _converged(kb_strategy)
    session = built["session"]
    try:
        state = built["state"]
        assert state["iters"] < 80
        assert state["dr2"] < 1e-11
        assert not np.isfinite(state["denergy"]) or state["denergy"] < 1e-9
        energy = state["energy"]
        assert np.isfinite(energy["energy"])
        assert abs(energy["kinetic"]) > 1e-3
        assert abs(energy["nonlocal"]) > 1e-4
        assert abs(energy["xc"]) > 1e-3
        print(
            f"BOX_SPIN_SCF {kb_strategy} iters={state['iters']} dr2={state['dr2']:.2e} "
            f"dE={state['denergy']:.2e} E={energy['energy']:.8f}"
        )
        del session
    finally:
        built["session"].clean()


@pytest.mark.parametrize("kb_strategy", STRATEGIES)
def test_nspin2_box_force_explicit_and_resident_match(kb_strategy: str) -> None:
    """盒力：显式 ``wfc_by_channel`` 与驻留拼接前缀逐位/容差一致；驻留 ``wfc`` 逐位不变。"""
    built = _converged(kb_strategy)
    session = built["session"]
    state = built["state"]
    try:
        from adm.session import _box_borrow

        def forbid(*_args, **_kwargs):
            raise AssertionError("box nspin=2 力禁止借场 get_or_gather")

        original = _box_borrow.get_or_gather
        _box_borrow.get_or_gather = forbid
        try:
            alpha = alpha_of(session)
            channels = channel_rows_for_force(state["wfc"])
            wave_before = np.array(session.wfc(0), copy=True)
            force_explicit = spin_force(
                session, UPF, kb_strategy, alpha, wfc_by_channel=channels
            )
            assert np.array_equal(np.array(session.wfc(0)), wave_before)
            rows = np.concatenate(channels, axis=0)
            full = np.zeros(wave_before.shape, dtype=np.complex128)
            full[: rows.shape[0]] = rows
            session.push_wfc(0, np.ascontiguousarray(full))
            force_resident = spin_force(session, UPF, kb_strategy, alpha, wfc_by_channel=None)
            second = spin_force(session, UPF, kb_strategy, alpha, wfc_by_channel=None)
            assert np.array_equal(force_resident, second)
            assert float(np.max(np.abs(force_explicit))) > 1e-3
            assert float(np.max(np.abs(force_explicit - force_resident))) <= 1e-15
            print(
                f"BOX_SPIN_FORCE {kb_strategy} max|F|={float(np.max(np.abs(force_explicit))):.6f} "
                f"explicit_resident_diff={float(np.max(np.abs(force_explicit - force_resident))):.3e}"
            )
        finally:
            _box_borrow.get_or_gather = original
    finally:
        session.clean()


@pytest.mark.parametrize("kb_strategy", STRATEGIES)
def test_nspin2_box_stress_terms_and_state_protection(kb_strategy: str) -> None:
    """盒应力：``stress_terms`` 七项映射（local=S_sr+S_lr、nonlocal_kb=S_kb）与驻留状态保护。"""
    built = _converged(kb_strategy)
    session = built["session"]
    state = built["state"]
    try:
        wave_before = np.array(session.wfc(0), copy=True)
        evals_before = np.array(session.evals(0), copy=True)
        stress_state = spin_stress_state(state["rho"], built["vxc"], state["wfc"])
        terms = spin_box_stress_terms(
            session, UPF, kb_strategy, state["energy"], stress_state
        )
        matrix = spin_box_stress(
            session, UPF, kb_strategy, state["energy"], stress_state
        )
        repeat = spin_box_stress(
            session, UPF, kb_strategy, state["energy"], stress_state
        )
        assert np.array_equal(matrix, repeat)
        assert np.all(np.isfinite(matrix))
        assert float(np.max(np.abs(matrix))) > 1e-6
        assert np.allclose(terms.total, matrix)
        assert np.allclose(terms.local, terms.total - (
            terms.kinetic + terms.hartree + terms.xc + terms.nonlocal_kb + terms.ewald
        ))
        assert np.allclose(terms.nonlocal_kb, terms.nonlocal_kb.T)
        assert np.array_equal(np.array(session.wfc(0)), wave_before)
        assert np.array_equal(np.array(session.evals(0)), evals_before)
        print(
            f"BOX_SPIN_STRESS {kb_strategy} max|sigma|={float(np.max(np.abs(matrix))):.6e}"
        )
    finally:
        session.clean()


@pytest.mark.parametrize("kb_strategy", STRATEGIES)
def test_nspin2_single_channel_matches_nspin1(kb_strategy: str) -> None:
    """单通道退化对拍：通道 1 占据置 0、通道 0 同占据 ⇒ 盒 SR/KB 贡献与 nspin=1 同 ψ 一致。"""
    built = _converged(kb_strategy)
    session = built["session"]
    state = built["state"]
    try:
        occ0 = OCC0[: int(np.count_nonzero(OCC0))]
        wfc0 = np.ascontiguousarray(state["wfc"][0][0][: occ0.size])
        evals0 = np.ascontiguousarray(state["evals"][0][0][: occ0.size])
        cell = np.asarray(session.lattice(), dtype=np.float64).reshape(3, 3)
        ewald = float(
            __import__("adm.scf.ewald", fromlist=["calc_ewald_energy"]).calc_ewald_energy(
                cell, POSITIONS, CHARGES, float(session.forces_cutoff_rho_hartree)
            )
        )
        rho_spin = state["rho"]
        spin_energy_dict = spin_energy(
            session, UPF, POSITIONS, rho_spin, [[evals0], [np.zeros(0)]],
            [[wfc0], [np.zeros((0, wfc0.shape[1]), dtype=np.complex128)]],
            kb_strategy,
            occ_nested=[[occ0], [np.zeros(0)]],
        )
        # nspin=1 对照：驻留 wfc 前缀写通道 0 行、同一占据（其余行补零，零权不进和）
        full = np.zeros(np.array(session.wfc(0)).shape, dtype=np.complex128)
        full[: wfc0.shape[0]] = wfc0
        original = np.array(session.wfc(0), copy=True)
        session.push_wfc(0, full)
        try:
            single = calc_energy(
                session, [occ0], KWEIGHTS, ewald, strategy="box", kb_strategy=kb_strategy,
                number_of_bands=[int(occ0.size)],
            )
            flat = np.concatenate([occ0, np.zeros(4)])
            force_spin = spin_force(
                session, UPF, kb_strategy, alpha_of(session),
                wfc_by_channel=[
                    wfc0, np.zeros((0, wfc0.shape[1]), dtype=np.complex128)
                ],
                occ_flat=flat,
            )
            status, force_single = session.forces(
                SPECIES, [angular(UPF)], np.array([0], dtype=np.uint8), [occ0], KWEIGHTS,
                alpha_of(session), strategy="box", kb_strategy=kb_strategy,
            )
            assert status.name == "OK"
        finally:
            session.push_wfc(0, original)
        assert abs(spin_energy_dict["vloc"] - single["vloc"]) <= 1e-14
        assert abs(spin_energy_dict["nonlocal"] - single["nonlocal"]) <= 1e-14
        assert np.max(np.abs(force_spin - np.asarray(force_single))) <= 1e-14
        print(
            f"BOX_SPIN_SINGLE_CH {kb_strategy} dVloc="
            f"{abs(spin_energy_dict['vloc'] - single['vloc']):.3e} "
            f"dF={float(np.max(np.abs(force_spin - np.asarray(force_single)))):.3e}"
        )
    finally:
        session.clean()


@pytest.mark.parametrize("kb_strategy", ["box_uniform", "box_spherical"])
def test_nspin2_box_scf_fd_force(kb_strategy: str) -> None:
    """硬门 1（力）：解析盒力 vs nspin=2 盒自身 SCF 总能位置中心差分（目标 ≤1e-4 Ha/Bohr）。

    同一会话移位置跑腿（与 W4-2 同口径：盒锚固定在初始 ``positions``）；末了扩容到拼接容量后
    在参考构型上算解析盒力（显式通道行块）。
    """
    session = spin_session(UPF, cell=cell_of("ortho"))
    try:
        state = spin_run_scf(
            session, UPF, POSITIONS, initial_density(session), kb_strategy
        )
        delta = 5e-4
        legs: list[tuple[int, int, float]] = []
        floors: list[tuple[float, float, int]] = []
        for atom, comp in ((0, 0), (1, 1)):
            values = []
            for sign in (1.0, -1.0):
                moved = POSITIONS.copy()
                moved[atom, comp] += sign * delta
                leg_state = spin_run_scf(
                    session, UPF, moved, state["rho"], kb_strategy
                )
                floors.append(
                    (leg_state["dr2"], leg_state["denergy"], leg_state["iters"])
                )
                values.append(float(leg_state["energy"]["energy"]))
            legs.append((atom, comp, -(values[0] - values[1]) / (2.0 * delta)))
        expand_for_outputs(session, UPF, POSITIONS, state["rho"])
        force = spin_force(
            session, UPF, kb_strategy, alpha_of(session),
            wfc_by_channel=channel_rows_for_force(state["wfc"]),
        )
        assert float(np.max(np.abs(force))) > 1e-3
        worst = 0.0
        for atom, comp, fd in legs:
            worst = max(worst, float(abs(force[atom, comp] - fd)))
        print(
            f"BOX_SPIN_FORCE_FD {kb_strategy} worst={worst:.3e} "
            f"max|F|={float(np.max(np.abs(force))):.6f} step={delta:.1e} "
            f"floor_dr2={max(x[0] for x in floors):.2e} "
            f"floor_dE={max(x[1] for x in floors):.2e}"
        )
        assert worst <= 1e-4
    finally:
        session.clean()


@pytest.mark.parametrize(
    "kb_strategy,components",
    [
        ("box_uniform", ("xx", "yy", "zz", "yz", "xz", "xy")),
        ("box_spherical", ("xx", "xy")),
    ],
)
def test_nspin2_box_scf_fd_stress(kb_strategy: str, components: tuple[str, ...]) -> None:
    """硬门 1（应力）：解析盒应力 vs nspin=2 盒自身 SCF 总能应变中心差分（目标 ≤1e-5）。"""
    built = _converged(kb_strategy)
    session = built["session"]
    state = built["state"]
    try:
        stress_state = spin_stress_state(state["rho"], built["vxc"], state["wfc"])
        stress = spin_box_stress(
            session, UPF, kb_strategy, state["energy"], stress_state
        )
        assert float(np.max(np.abs(stress))) > 1e-6
        declaration = session.boxes_descriptor()["fractional_geometry_declaration"]
        step = 2e-4
        cell0 = cell_of("ortho")
        worst = 0.0
        floors = []
        for component in components:
            values = []
            for sign in (1.0, -1.0):
                cell, positions = strain_geometry(cell0, POSITIONS, component, sign * step)
                leg = spin_session(
                    UPF, cell=cell, positions=positions, declaration=declaration
                )
                try:
                    leg_state = spin_run_scf(
                        leg, UPF, positions, state["rho"], kb_strategy
                    )
                    floors.append((leg_state["dr2"], leg_state["denergy"], leg_state["iters"]))
                    values.append(float(leg_state["energy"]["energy"]))
                finally:
                    leg.clean()
            index = ("xx", "yy", "zz", "yz", "xz", "xy").index(component)
            row, column = STRAIN_COMPONENTS[index]
            fd = (values[0] - values[1]) / (2.0 * step) / float(session.volume)
            worst = max(worst, float(abs(stress[row, column] - fd)))
        print(
            f"BOX_SPIN_STRESS_FD {kb_strategy} worst={worst:.3e} "
            f"max|sigma|={float(np.max(np.abs(stress))):.5e} step={step:.1e} "
            f"floor_dr2={max(x[0] for x in floors):.2e} "
            f"floor_dE={max(x[1] for x in floors):.2e}"
        )
        assert worst <= 1e-5
    finally:
        session.clean()


def test_nspin2_box_guards() -> None:
    """守卫：NLCC / bogus 策略 / 容器形状 / 缺通道波函数 / 缺 stress_state / 位置未重算。"""
    built = _converged("box_uniform")
    session = built["session"]
    state = built["state"]
    try:
        alpha = alpha_of(session)
        channels = channel_rows_for_force(state["wfc"])
        with pytest.raises(NotImplementedError, match="NLCC|核芯"):
            session.forces(
                SPECIES, [angular(UPF)], np.array([1], dtype=np.uint8), [OCC_FLAT], KWEIGHTS,
                alpha, strategy="box",
            )
        session._impl.use_nlcc = True
        with pytest.raises(NotImplementedError, match="use_nlcc"):
            session.forces(
                SPECIES, [angular(UPF)], np.array([0], dtype=np.uint8), [OCC_FLAT], KWEIGHTS,
                alpha, strategy="box",
            )
        session._impl.use_nlcc = False
        with pytest.raises(ValueError, match="occupations_by_k"):
            session.forces(
                SPECIES, [angular(UPF)], np.array([0], dtype=np.uint8), [OCC_NESTED], KWEIGHTS,
                alpha, strategy="box",
            )
        with pytest.raises(ValueError, match="wfc_by_channel"):
            session.forces(
                SPECIES, [angular(UPF)], np.array([0], dtype=np.uint8), [OCC_FLAT], KWEIGHTS,
                alpha, strategy="box", wfc_by_channel=[channels[0], channels[0]],
            )
        with pytest.raises(ValueError, match="strategy"):
            session.forces(
                SPECIES, [angular(UPF)], np.array([0], dtype=np.uint8), [OCC_FLAT], KWEIGHTS,
                alpha, strategy="bogus",
            )
        with pytest.raises(ValueError, match="kb_strategy"):
            calc_energy(
                session, OCC_NESTED, KWEIGHTS, -2.8, nspin=2, strategy="box",
                kb_strategy="bogus", rho_val_grid=state["rho"], exc_grid=built["exc"],
                vxc_grid=built["vxc"], wfc_by_channel=state["wfc"],
                evals_by_channel=state["evals"],
            )
        with pytest.raises(ValueError, match="wfc_by_channel"):
            calc_energy(
                session, OCC_NESTED, KWEIGHTS, -2.8, nspin=2, strategy="box",
                rho_val_grid=state["rho"], exc_grid=built["exc"], vxc_grid=built["vxc"],
            )
        with pytest.raises(ValueError, match="rho_val_grid"):
            calc_energy(
                session, OCC_NESTED, KWEIGHTS, -2.8, nspin=2, strategy="box",
                wfc_by_channel=state["wfc"], evals_by_channel=state["evals"],
            )
        with pytest.raises(NotImplementedError, match="nspin"):
            calc_energy(
                session, [OCC_FLAT], KWEIGHTS, -2.8, nspin=3, strategy="box",
            )
        with pytest.raises(ValueError, match="stress_state"):
            session._vxc_state["nspin"] = 2
            try:
                calc_stress(
                    session, OCC_NESTED, KWEIGHTS,
                    {"hartree": 0.0, "xc": 0.0, "vloc": 0.0}, [angular(UPF)],
                    ewald=ewald_reference(
                        np.asarray(session.lattice(), dtype=np.float64).reshape(3, 3),
                        POSITIONS, CHARGES, float(session.forces_cutoff_rho_hartree),
                        float(session.volume),
                    ),
                    strategy="box",
                )
            finally:
                session._vxc_state["nspin"] = 1
        moved = POSITIONS + np.array([[0.05, 0.0, 0.0], [0.0, 0.0, 0.0]])
        set_positions_charges(session, moved, CHARGES)
        with pytest.raises(RuntimeError, match="positions 指纹"):
            spin_force(session, UPF, "box_uniform", alpha, wfc_by_channel=channels)
    finally:
        session.clean()


def test_nspin2_box_no_box_borrow_and_nspin1_state_intact() -> None:
    """盒 nspin=2 路径零借场；``nspin=2`` 调用不改变 nspin=1 盒力/盒应力数值（状态无污染）。"""
    from adm.session import _box_borrow

    built = _converged("box_uniform")
    session = built["session"]
    state = built["state"]
    original = _box_borrow.get_or_gather

    def forbid(*_args, **_kwargs):
        raise AssertionError("box nspin=2 禁止借场 get_or_gather")

    try:
        channels = channel_rows_for_force(state["wfc"])
        alpha = alpha_of(session)
        stress_state = spin_stress_state(state["rho"], built["vxc"], state["wfc"])
        before_energy = state["energy"]["energy"]
        baseline_single = calc_energy(
            session, [OCC_FLAT], KWEIGHTS, -2.8, strategy="box", kb_strategy="box_uniform"
        )
        _box_borrow.get_or_gather = forbid
        try:
            spin_force(session, UPF, "box_uniform", alpha, wfc_by_channel=channels)
            spin_box_stress(
                session, UPF, "box_uniform", state["energy"], stress_state
            )
            terms = stress_terms(
                session, OCC_NESTED, KWEIGHTS,
                {"hartree": state["energy"]["hartree"], "xc": state["energy"]["xc"],
                 "vloc": state["energy"]["vloc"]},
                [angular(UPF)],
                ewald=ewald_reference(
                    np.asarray(session.lattice(), dtype=np.float64).reshape(3, 3),
                    POSITIONS, CHARGES, float(session.forces_cutoff_rho_hartree),
                    float(session.volume),
                ),
                stress_state=stress_state, strategy="box",
            )
            assert np.all(np.isfinite(terms.total))
        finally:
            _box_borrow.get_or_gather = original
        after_single = calc_energy(
            session, [OCC_FLAT], KWEIGHTS, -2.8, strategy="box", kb_strategy="box_uniform"
        )
        assert all(after_single[key] == baseline_single[key] for key in baseline_single)
        assert np.isfinite(before_energy)
    finally:
        session.clean()
