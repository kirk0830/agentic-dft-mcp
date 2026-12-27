"""G5 零拷消费 + 原语独立门（证明 "skill 是可选组合、原语始终逐个暴露"，ADR-0039:126）。

§零拷：T5a 填充原语写的是**驻留视图**（``np.shares_memory`` 钉住同一缓冲），归约原语的累加缓冲 /
混合历史由调用方持有（返回值传递），能量装配不就地改输入。
§原语独立：本文件用 ``adm.session`` 的公开原语**从头写一个 SCF 循环**（不 import
``reference_scf``，也不 import 它的 ``_stage``），验证它收敛到与 ``run`` oracle 和
``reference_scf`` 相同的收敛量——参考环只是这串原语的组合，不是隐藏 monolith。
"""

from __future__ import annotations

import numpy as np
import pytest

from adm.scf import (
    calc_ewald_energy,
    enumerate_kpoints,
    enumerate_planewaves,
    get_davidson_conv_thr,
)
from adm.scf.davidson import DEFAULT_ENERGY_TOLERANCE, DEFAULT_EXPANSION_FACTOR
from adm.scf.schedule import SCF_SCHEDULE_FLOOR
from adm.scf.ewald import _select_alpha
from adm.scf.driver._setup import (
    DEFAULT_NBAND_SMEARING_FACTOR,
    _calc_number_of_bands,
    _setup_ewald,
)
from adm.io import read_upf
from adm.session import (
    Session,
    accumulate_rho,
    calc_density_residual_energy,
    calc_energy,
    calc_drho,
    calc_occupation,
    check_rho_e_conv,
    density_rows,
    init_gplusk_ekin_kb,
    fill_forces_staging,
    init_rho_from_atomic,
    calc_vh_vloc_vxc,
    gather_rows,
    mix_rho,
    init_wfc,
    solve_warm,
)
from adm.session._layout import mesh_point_count
from adm.session._reference import _angular_by_species, _flat_angular
from adm.session._staging import _species_mapping
from si_fixtures import (
    SI_ANGULAR,
    SI_CUTOFF_HARTREE,
    SI_EXPANSION,
    SI_NBAND,
    SI_POSITIONS_BOHR,
    SI_SPECIES_INDEX,
    make_session,
)
from .conftest import ORACLE_TOL, SCF_KWARGS, THREADING_FORCES_ATOL, run_reference
from test_scf.conftest import si_input

from adm.scf.input import prepare_input

#: 手写原语环对 oracle / reference 的能量绝对底（A1.7② 实测定档）。
#: CI PR#18 threading 轨（job 150971031780）实测 energy |mine−oracle| = 1.337e-8
#: （−9.052818907 vs −9.052818894），现界 abs=ORACLE_TOL=1e-8 ⇒ 选定 6e-8 → 裕度 **4.49×**（≥3×）。
#: 同因：两次独立 SCF 各收敛 1e-8，能量是导出量，差可达数倍收敛门。只改这两处能量断言；
#: charge/n_electrons 的纯绝对判据（物理不变量）与其余量不动。
ORACLE_ENERGY_ATOL = 6e-8

#: 手写原语环对 oracle 的 ``rho_grid`` 绝对底（A1.7② 实测定档）。
#: 单 OpenBLAS 0.3.26 环境下实测 rho_grid maxabs = 1.6104e-8（forces maxabs 1.281e-8
#: 已有 THREADING_FORCES_ATOL=6e-8；evals 2.53e-10 正常）。同因：两次独立 SCF 各收敛 1e-8，
#: rho_grid 为导出量，差可达数倍收敛门。选定 6e-8（与 THREADING_FORCES_ATOL /
#: ORACLE_ENERGY_ATOL 同档同因）→ 裕度 3.7×；只作用于本文件的 rho_grid 断言，
#: 不动全局 ORACLE_TOL 与其余断言。
THREADING_RHO_ATOL = 6e-8

#: 参考环与手写循环的轨迹一致性容差（同一批原语、同一加和顺序）。
SAME_COMPOSITION_TOL = 1e-8


@pytest.fixture(scope="module")
def staged_session(si_pseudopotential):
    """Si 全覆盖驻留 session：cache + 初始 ρ + 三势 staging（供零拷检查复用）。"""
    species = [si_pseudopotential]
    session = make_session()
    session.allocate_eigensolve(SI_NBAND, SI_EXPANSION)
    session.allocate_kb(SI_ANGULAR, 2)
    session.allocate_rho()
    session.allocate_potential()
    presence = np.array(
        [1 if si_pseudopotential["nlcc"] is not None else 0], dtype=np.uint8
    )
    session.allocate_forces(
        2,
        [SI_ANGULAR],
        [int(si_pseudopotential["mesh"]["r"].size)],
        presence,
        SI_SPECIES_INDEX,
        4.0 * SI_CUTOFF_HARTREE,
    )
    fill_forces_staging(session, species, SI_SPECIES_INDEX, SI_POSITIONS_BOHR)
    init_gplusk_ekin_kb(session, species, SI_SPECIES_INDEX, SI_POSITIONS_BOHR, np.zeros((1, 3)))
    rho_core = np.zeros(mesh_point_count(session))
    init_rho_from_atomic(session, species, SI_SPECIES_INDEX, SI_POSITIONS_BOHR, rho_core)
    yield {
        "session": session,
        "species": species,
        "rho_core": rho_core,
        "rho_grid": gather_rows(np.asarray(session.rho_grid()), density_rows(session)),
    }
    session.clean()


def test_init_rho_from_atomic_writes_resident_view_in_place(staged_session) -> None:
    session = staged_session["session"]
    rho_view = session.rho_grid()
    assert np.any(np.asarray(rho_view) != 0.0)
    init_rho_from_atomic(
        session,
        staged_session["species"],
        SI_SPECIES_INDEX,
        SI_POSITIONS_BOHR,
        staged_session["rho_core"],
    )
    assert np.shares_memory(rho_view, session.rho_grid())
    assert np.any(np.asarray(rho_view) != 0.0)


def test_calc_vh_vloc_vxc_writes_staging_views_in_place(staged_session) -> None:
    session = staged_session["session"]
    vh_view = session.vh_g()
    vloc_view = session.vloc_g()
    vxc_view = session.vxc_grid()
    calc_vh_vloc_vxc(
        session,
        staged_session["rho_grid"],
        staged_session["species"],
        SI_SPECIES_INDEX,
        SI_POSITIONS_BOHR,
        staged_session["rho_core"],
    )
    assert np.shares_memory(vh_view, session.vh_g())
    assert np.shares_memory(vloc_view, session.vloc_g())
    assert np.shares_memory(vxc_view, session.vxc_grid())
    assert np.any(np.asarray(vloc_view) != 0.0)
    assert np.any(np.asarray(vxc_view) != 0.0)


def test_accumulate_rho_uses_caller_owned_buffer(staged_session) -> None:
    session = staged_session["session"]
    init_wfc(session, 0, SI_NBAND)
    session.eigensolve(0, SI_NBAND, 1e-10, 100, SI_EXPANSION, int(session.map_wave(0).ngmax))
    buffer = np.zeros(mesh_point_count(session))
    returned = accumulate_rho(session, [np.full(SI_NBAND, 2.0)], np.array([1.0]), buffer)
    assert returned is buffer
    assert np.shares_memory(returned, buffer)
    assert np.sum(buffer) > 0.0


def test_calc_energy_does_not_mutate_inputs(staged_session) -> None:
    session = staged_session["session"]
    calc_vh_vloc_vxc(
        session,
        staged_session["rho_grid"],
        staged_session["species"],
        SI_SPECIES_INDEX,
        SI_POSITIONS_BOHR,
        staged_session["rho_core"],
    )
    session.potential_grid()
    init_wfc(session, 0, SI_NBAND)
    session.eigensolve(0, SI_NBAND, 1e-10, 100, SI_EXPANSION, int(session.map_wave(0).ngmax))
    occupations = [np.full(SI_NBAND, 2.0)]
    rho_val = np.array(staged_session["rho_grid"])
    rho_total = rho_val + staged_session["rho_core"]
    rho_val_before = rho_val.copy()
    rho_total_before = rho_total.copy()
    terms = calc_energy(
        session,
        occupations,
        np.array([1.0]),
        0.0,
        rho_val_grid=rho_val,
        rho_total_grid=rho_total,
        number_of_bands=[SI_NBAND],
    )
    assert np.array_equal(rho_val, rho_val_before)
    assert np.array_equal(rho_total, rho_total_before)
    assert "energy" in terms and "free_energy" in terms


def test_mix_rho_history_is_caller_owned(staged_session) -> None:
    rho_out = np.asarray(staged_session["rho_grid"], dtype=np.float64)
    rho_in = rho_out * 1.01
    history: list = []
    next_rho, updated = mix_rho(rho_out, rho_in, history, "linear", 0.4, 8)
    assert updated is not history
    assert len(updated) == 1
    assert updated[0][0] is rho_out
    assert not np.shares_memory(next_rho, rho_out)


def _run_manual_loop(config: dict) -> dict:
    """只用 ``adm.session`` 公开原语手写一次 Si Γ SCF（不触碰 ``reference_scf``）。

    顺序与 skill 文档一致：setup → allocate_* → 三组 init → init_wfc → 每代
    （calc_vh_vloc_vxc → potential_grid → 逐 k solve_warm → 占据 → ρ 累加 → 能量 → drho →
    dr2/get_davidson_conv_thr → 收敛 → mix）→ 力。任何一步都是独立原语调用（禁 fusion）。
    ``ethr_prev`` 同 ``reference_scf`` 是循环局部值（首轮锚值 = kernel 缺省 ``|Δε|`` 门），
    每代用公开原语 ``calc_density_residual_energy`` → ``get_davidson_conv_thr`` 调度下一轮
    ``solve_warm(energy_tolerance=ethr)``——本循环即 agent 逐轮编排的调度范本（ADR-0083 D11）。
    """
    species = [read_upf(path) for path in config["pp_paths"]]
    planewaves = enumerate_planewaves(config["cell"], config["cutoff_hartree"])
    kpoints = enumerate_kpoints(config["kmesh"], planewaves["reciprocal"])
    positions = np.asarray(config["atom_positions"], dtype=np.float64)
    species_index = np.asarray(config["species_index"], dtype=np.int32)
    kweights = np.asarray(kpoints["weights"], dtype=np.float64)
    angular_by_species = _angular_by_species(species)
    presence = np.array(
        [1 if pseudopotential["nlcc"] is not None else 0 for pseudopotential in species],
        dtype=np.uint8,
    )
    ewald_energy, atom_charges = _setup_ewald(
        config, positions, species, species_index, calc_ewald_energy
    )
    number_of_electrons = float(atom_charges.sum())
    nband = _calc_number_of_bands(
        number_of_electrons, 0.0, None, DEFAULT_NBAND_SMEARING_FACTOR, 1
    )
    cutoff_hartree = float(config["cutoff_hartree"])
    has_core = any(pseudopotential["nlcc"] is not None for pseudopotential in species)

    session = Session()
    try:
        session.setup(
            np.asarray(config["cell"], dtype=np.float64).ravel(),
            cutoff_hartree,
            np.asarray(kpoints["k_cart"], dtype=np.float64),
        )
        session.allocate_eigensolve(nband, DEFAULT_EXPANSION_FACTOR)
        session.allocate_kb(_flat_angular(_species_mapping(species, species_index)), 1)
        session.allocate_rho()
        session.allocate_potential()
        session.allocate_forces(
            positions.shape[0],
            angular_by_species,
            [int(pseudopotential["mesh"]["r"].size) for pseudopotential in species],
            presence,
            species_index,
            4.0 * cutoff_hartree,
        )
        fill_forces_staging(session, species, species_index, positions)
        init_gplusk_ekin_kb(session, species, species_index, positions, kpoints["k_cart"])
        rho_core = np.zeros(mesh_point_count(session)) if has_core else None
        init_rho_from_atomic(session, species, species_index, positions, rho_core)
        for ik in range(int(session.nk)):
            init_wfc(session, ik, nband)
        rho_grid = gather_rows(np.asarray(session.rho_grid()), density_rows(session))

        history: list = []
        drho_history: list[float] = []
        energy_history: list[float] = []
        previous_free_energy: float | None = None
        converged = False
        ethr_prev = float(DEFAULT_ENERGY_TOLERANCE)
        for _iteration in range(1, int(SCF_KWARGS["max_iter"]) + 1):
            calc_vh_vloc_vxc(session, rho_grid, species, species_index, positions, rho_core)
            session.potential_grid()
            evaluations = [
                solve_warm(session, ik, nband=nband, energy_tolerance=ethr_prev)[0]
                for ik in range(int(session.nk))
            ]
            occupations, number_of_bands, _fermi, entropy = calc_occupation(
                session, kweights, number_of_electrons, 0.0, evaluations, "fermi-dirac"
            )
            rho_new = accumulate_rho(session, occupations, kweights)
            rho_total = rho_grid if rho_core is None else rho_grid + rho_core
            terms = calc_energy(
                session,
                occupations,
                kweights,
                ewald_energy,
                entropy,
                0.0,
                rho_val_grid=rho_grid,
                rho_total_grid=rho_total,
                number_of_bands=number_of_bands,
            )
            drho = calc_drho(session, rho_new, rho_grid, number_of_electrons)
            drho_history.append(drho)
            energy_history.append(terms["energy"])
            dr2 = calc_density_residual_energy(session, rho_new, rho_grid)
            ethr_prev = get_davidson_conv_thr(
                ethr_prev, dr2, number_of_electrons, floor=SCF_SCHEDULE_FLOOR
            )
            converged = check_rho_e_conv(
                drho,
                terms["free_energy"],
                previous_free_energy,
                float(SCF_KWARGS["tol_drho"]),
                float(SCF_KWARGS["tol_energy"]),
            )
            previous_free_energy = terms["free_energy"]
            if converged:
                break
            rho_grid, history = mix_rho(rho_new, rho_grid, history, "pulay", 0.4, 8)

        session.push_rho_grid(gather_rows(rho_new, density_rows(session)))
        # 与 ``_reference._alpha`` 同规则（ADR-0030 A2）：``forces_cutoff_rho_hartree`` 已是
        # 密度截断（输入制备层施加过一次 NCPP 4×），故 g_max 只取 √(2·cutoff_ρ)，禁再乘 4。
        alpha = _select_alpha(
            float(np.sum(np.asarray(session.charges()))),
            np.sqrt(2.0 * session.forces_cutoff_rho_hartree),
        )
        status, forces = session.forces(
            species_index,
            angular_by_species,
            presence,
            [
                np.asarray(values)[: int(count)]
                for values, count in zip(occupations, number_of_bands)
            ],
            kweights,
            alpha,
        )
        charge = float(
            float(session.volume)
            / float(mesh_point_count(session))
            * np.sum(np.asarray(rho_grid))
        )
        return {
            "converged": converged,
            "n_iterations": len(drho_history),
            "energy": terms["energy"],
            "free_energy": terms["free_energy"],
            "entropy": entropy,
            "forces": np.asarray(forces),
            "charge": charge,
            "n_electrons": number_of_electrons,
            "rho_grid": np.asarray(rho_grid),
            "evals": evaluations[0],
            "occupation": occupations[0],
            "energy_history": np.asarray(energy_history),
            "drho_history": np.asarray(drho_history),
            "forces_status": status,
        }
    finally:
        session.clean()


@pytest.fixture(scope="module")
def manual_loop_result() -> dict:
    return _run_manual_loop(prepare_input(si_input()))


def test_primitive_loop_converges_like_oracle(manual_loop_result, si_oracle) -> None:
    """绕过 ``reference_scf`` 逐轮调原语 ⇒ 同一收敛量（能量绝对底见 ORACLE_ENERGY_ATOL）与电荷中性。"""
    manual = manual_loop_result
    assert manual["converged"] is True
    assert manual["n_iterations"] > 1
    assert manual["energy"] == pytest.approx(si_oracle["energy"], abs=ORACLE_ENERGY_ATOL)
    assert manual["charge"] == pytest.approx(manual["n_electrons"], abs=1e-8)
    assert manual["charge"] == pytest.approx(si_oracle["n_electrons"], abs=1e-8)
    # forces 用点定档（A1.7②）：实测 1.262e-8（PR#19 job 151009390220）→ 选定 6e-8 →
    # 裕度 4.75×，与 23k-h/i 同值同因同档（两独立 SCF 各收敛 1e-8，力为导出量）。
    # 其余量（rho_grid/evals/energy/charge）判据不动。
    assert np.allclose(manual["forces"], si_oracle["forces"], atol=THREADING_FORCES_ATOL, rtol=0.0)
    assert np.allclose(manual["rho_grid"], si_oracle["rho_grid"], atol=THREADING_RHO_ATOL, rtol=0.0)
    assert np.allclose(manual["evals"], np.asarray(si_oracle["evals"]), atol=ORACLE_TOL, rtol=0.0)


def test_primitive_loop_matches_reference_composition(manual_loop_result) -> None:
    """手写循环与 ``reference_scf`` 是**同一组合**：逐代能量轨迹一致（1e-8）。

    两条路径逐轮调同一批原语、同一 Pulay 参数与加和顺序（非两个独立实现），故总代数仍精确相等；
    与 oracle 对照的 18 vs 22 路径依赖问题不同（A1.3），此处不按该形态改。
    """
    reference = run_reference(si_input(), **SCF_KWARGS)
    manual = manual_loop_result
    reference_history = np.asarray(reference["energy_history"], dtype=np.float64)
    assert manual["energy_history"].size == reference_history.size
    assert np.allclose(manual["energy_history"], reference_history, atol=SAME_COMPOSITION_TOL)
    assert manual["energy"] == pytest.approx(reference["energy"], abs=ORACLE_ENERGY_ATOL)
    assert manual["n_iterations"] == reference["n_iterations"]
