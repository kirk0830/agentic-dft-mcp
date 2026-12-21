"""wave-23/B15 H8 同势多 act 命中计量场景驱动（bench-only）。

两形态严格分表（禁混排）：
1. ``agent_multi_act``：编辑/盒路会话、固定势输入、≥2 Davidson act × 多带（同势不同 trial ψ）；
2. ``threads_converged_scf``：既有参考编排自然收敛 SCF 对照（预期命中 ≈0）；
3. ``mpi_p1``：编辑/盒路 MPI P=1 多 act 的 FETCH 首测；
另加 selftest 场景：势输入变动必 miss、多 k 去 ik/保留 ik 对照与势表示逐位 k-无关性。
消费既有 ``b14_bench`` fixture/路线配置、``_reference`` 编排、``_metering``；不复制分解/积分核。
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
for _extra in (
    REPO_ROOT / "python",
    REPO_ROOT / "tests" / "python",
    REPO_ROOT / "tests" / "python" / "test_session",
):
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

from adm.scf.input import prepare_input  # noqa: E402
from adm.session import Session, _reference  # noqa: E402
from si_fixtures import si_input  # noqa: E402
from tools.benchmark import b14_bench  # noqa: E402
from tools.benchmark.b15_keys import memory_snapshot  # noqa: E402
from tools.benchmark.b15_tool import (  # noqa: E402
    instrument_potential,
    summarize_potential,
)

AGENT_ROUTES: tuple[str, ...] = ("expression_compose", "box_spherical", "box_uniform")
MPI_ROUTES: tuple[str, ...] = ("expression_compose", "box_spherical")
ACTION_COUNT = 4
ACTION_COUNT_MPI = 4


def fixture_config_kmesh(kmesh: list[int]) -> dict:
    """小 Si 正交 cubic 输入（同 B14 fixture）但指定 kmesh（多 k selftest）。"""
    raw = si_input(
        cell=np.eye(3) * b14_bench.CELL_ANGSTROM,
        atoms={
            "symbols": list(b14_bench.FIXTURE_SYMBOLS),
            "positions": b14_bench.FIXTURE_POSITIONS,
            "fractional": True,
        },
        kmesh=list(kmesh),
    )
    return prepare_input(raw)


def _trial_psi(ng: int, nband: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    values = rng.normal(size=(nband, ng)) + 1j * rng.normal(size=(nband, ng))
    return values / np.linalg.norm(values, axis=1, keepdims=True)


def _prepare_fixed_potentials(session: Session, route: str, staged: dict) -> None:
    b14_bench.configure_route(session, route, staged["species"])
    if route in b14_bench.BOX_ROUTES and str(getattr(session, "backend", "threads")) == "mpi":
        session.init_box_rank_plan()
    rho_in = np.asarray(staged["rho_grid"], dtype=np.float64)
    positions = np.asarray(staged["positions"], dtype=np.float64)
    _reference.calc_vh_vloc_vxc(
        session,
        rho_in,
        staged["species"],
        staged["species_index"],
        positions,
        staged["rho_core_grid"],
        xc=staged["xc"],
    )
    session.potential_grid()
    if route in b14_bench.BOX_ROUTES:
        session.init_vloc_lr_g()


def _stage_and_prepare(session: Session, config: dict, route: str) -> dict:
    staged = _reference._stage(session, config, **b14_bench.stage_kwargs())
    _prepare_fixed_potentials(session, route, staged)
    return staged


def _drive_actions(
    session: Session,
    nband: int,
    action_count: int,
    *,
    ik: int = 0,
    seed_base: int = 1000,
) -> tuple[np.ndarray, np.ndarray]:
    ng = int(session.wave_count(ik))
    psi = np.zeros((nband, ng), dtype=np.complex128)
    out = np.zeros_like(psi)
    for index in range(action_count):
        psi = _trial_psi(ng, nband, seed=seed_base + index)
        out = np.zeros_like(psi)
        session.hpsi(ik, psi, out)
    return psi, out


def agent_orchestration(route: str, *, action_count: int = ACTION_COUNT) -> dict:
    """形态 A1：agent 亲自多 act 编排（固定势输入，同势不同 trial ψ）。"""
    config = b14_bench.fixture_config()
    session = Session(n_threads=1)
    try:
        with instrument_potential(session, route=route, mode="agent_multi_act") as state:
            clock_start = perf_counter()
            staged = _stage_and_prepare(session, config, route)
            nband = int(staged["nband"])
            _drive_actions(session, nband, action_count, seed_base=1100)
            elapsed = perf_counter() - clock_start
            memory_end = memory_snapshot()
            summary = summarize_potential(
                state,
                elapsed_seconds=elapsed,
                memory={"start": state["started"], "end": memory_end},
                extra={
                    "n_acts_driven": action_count,
                    "nband": nband,
                    "fixed_potential_inputs": True,
                    "trial_psi_distinct_per_act": True,
                    "form": "agent_orchestrated_multi_act",
                },
            )
    finally:
        session.clean()
    return summary


def threads_converged_scf(route: str, *, max_iterations: int = 60) -> dict:
    """形态 A2 对照：既有参考编排自然收敛 SCF（每迭代势换代；Python 面 ≈1 act/迭代）。"""
    config = b14_bench.fixture_config()
    session = Session(n_threads=1)
    original_stage = _reference._stage
    original_calc = _reference.calc_vh_vloc_vxc
    holder: dict[str, Any] = {"initialized": False}

    def stage_wrapper(target: Session, config_input: dict, **options: Any) -> dict:
        staged = original_stage(target, config_input, **options)
        b14_bench.configure_route(target, route, staged["species"])
        return staged

    def calc_wrapper(target: Session, *arguments: Any, **kwargs: Any) -> Any:
        result = original_calc(target, *arguments, **kwargs)
        if route in b14_bench.BOX_ROUTES and not holder["initialized"]:
            target.init_vloc_lr_g()
            holder["initialized"] = True
        return result

    try:
        with instrument_potential(session, route=route, mode="threads_converged_scf") as state:
            clock_start = perf_counter()
            _reference._stage = stage_wrapper
            _reference.calc_vh_vloc_vxc = calc_wrapper
            try:
                result = _reference.reference_scf(
                    session,
                    config,
                    max_iter=max_iterations,
                    nband=b14_bench.NBAND,
                )
            finally:
                _reference._stage = original_stage
                _reference.calc_vh_vloc_vxc = original_calc
            elapsed = perf_counter() - clock_start
            memory_end = memory_snapshot()
            summary = summarize_potential(
                state,
                elapsed_seconds=elapsed,
                memory={"start": state["started"], "end": memory_end},
                extra={
                    "iterations": int(result["n_iterations"]),
                    "converged": bool(result["converged"]),
                    "energy": float(result["energy"]),
                    "final_drho": float(result["drho_history"][-1]),
                    "fixed_potential_inputs": False,
                    "form": "threads_natural_converged_scf_control",
                },
            )
    finally:
        session.clean()
    return summary


def _serial_server_binary() -> Path:
    candidates = (
        os.environ.get("ADM_SERVER_BIN_SERIAL"),
        str(REPO_ROOT / "build-server-off" / "server" / "adm_compute_server"),
        os.environ.get("ADM_SERVER_BIN"),
        str(REPO_ROOT / "build-server" / "server" / "adm_compute_server"),
    )
    for candidate in candidates:
        if candidate and Path(candidate).exists():
            return Path(candidate)
    raise RuntimeError("缺 MPI serial server 二进制（build-server-off/server/adm_compute_server）")


def mpi_serial_orchestration(route: str, *, action_count: int = ACTION_COUNT_MPI) -> dict:
    """形态 A3：编辑/盒路 MPI P=1 多 act，计 FETCH 次数/字节与同势可省 FETCH。"""
    config = b14_bench.fixture_config()
    session = Session(backend="mpi", n_ranks=1, server_binary=str(_serial_server_binary()))
    try:
        with instrument_potential(session, route=route, mode="mpi_p1") as state:
            clock_start = perf_counter()
            staged = _stage_and_prepare(session, config, route)
            nband = int(staged["nband"])
            _drive_actions(session, nband, action_count, seed_base=2100)
            elapsed = perf_counter() - clock_start
            memory_end = memory_snapshot()
            summary = summarize_potential(
                state,
                elapsed_seconds=elapsed,
                memory={"start": state["started"], "end": memory_end},
                extra={
                    "n_acts_driven": action_count,
                    "nband": nband,
                    "n_ranks": 1,
                    "fixed_potential_inputs": True,
                    "form": "mpi_p1_fetch_first_measurement",
                },
            )
    finally:
        impl = session._impl
        try:
            if not impl.closed:
                impl.clean()
        finally:
            close = getattr(impl, "close", None)
            if close is not None:
                close()
    return summary


def selftest_changes_expression(actions_per_segment: int = 2) -> dict:
    """selftest：同势 acts−1 命中；vh/vxc/vloc/positions 任一势输入变必 miss。"""
    import adm.session._expression_box as box_mod  # noqa: PLC0415
    import adm.session._expression_compose as compose_mod  # noqa: PLC0415
    import adm.session._expression_kinds as kinds_mod  # noqa: PLC0415

    config = b14_bench.fixture_config()
    session = Session(n_threads=1)
    original = {
        "compose_kind_combine": compose_mod.kind_combine,
        "kinds_scatter": kinds_mod.scatter_rows,
        "kinds_fft": kinds_mod.fft_grid_to_g,
        "kinds_pot_grid": kinds_mod.hpsi_potential_grid,
        "kinds_pot_from_grid": kinds_mod.hpsi_potential_from_grid,
        "box_scatter": box_mod.scatter_rows,
        "box_rpc": getattr(box_mod, "_box_rpc", None),
    }
    try:
        with instrument_potential(session, route="expression_compose", mode="selftest_input_changes") as state:
            clock_start = perf_counter()
            staged = _stage_and_prepare(session, config, "expression_compose")
            nband = int(staged["nband"])
            ng = int(session.wave_count(0))
            segments: dict[str, list[int]] = {}
            last_psi = np.zeros((nband, ng), dtype=np.complex128)
            last_out = np.zeros_like(last_psi)

            def segment(label: str) -> None:
                nonlocal last_psi, last_out
                start = len(state["acts"])
                last_psi, last_out = _drive_actions(
                    session, nband, actions_per_segment, seed_base=3100 + start * 10
                )
                segments[label] = list(range(start, len(state["acts"])))

            segment("baseline")
            vh = np.asarray(session.vh_g()).copy()
            vh[0] += 0.001 + 0.001j
            session.push_vh_g(vh)
            segment("vh_change")
            vxc = np.asarray(session.vxc_grid()).copy()
            vxc[0] += 0.001
            session.push_vxc_grid(vxc)
            segment("vxc_change")
            vloc = np.asarray(session.vloc_g()).copy()
            vloc[0] += 0.001 + 0.001j
            session.push_vloc_g(vloc)
            segment("vloc_change")
            moved = np.asarray(session.positions()).copy()
            moved[0, 0] += 0.01
            session.push_positions(moved)
            segment("positions_change")
            elapsed = perf_counter() - clock_start
            memory_end = memory_snapshot()
            summary = summarize_potential(
                state,
                elapsed_seconds=elapsed,
                memory={"start": state["started"], "end": memory_end},
                extra={
                    "segments": segments,
                    "actions_per_segment": actions_per_segment,
                    "form": "selftest_potential_input_changes",
                },
            )
        after_out = np.zeros_like(last_psi)
        session.hpsi(0, last_psi, after_out)
        restored_modules = all(
            getattr(module, attribute) is value
            for module, attribute, value in (
                (compose_mod, "kind_combine", original["compose_kind_combine"]),
                (kinds_mod, "scatter_rows", original["kinds_scatter"]),
                (kinds_mod, "fft_grid_to_g", original["kinds_fft"]),
                (kinds_mod, "hpsi_potential_grid", original["kinds_pot_grid"]),
                (kinds_mod, "hpsi_potential_from_grid", original["kinds_pot_from_grid"]),
                (box_mod, "scatter_rows", original["box_scatter"]),
            )
        )
        if original["box_rpc"] is not None:
            restored_modules = restored_modules and (getattr(box_mod, "_box_rpc") is original["box_rpc"])
        impl_own = set(session._impl.__dict__.keys())
        patched_left = [name for name in ("hpsi", "push_vh_g", "push_vxc_grid", "push_vloc_g",
                                          "push_positions", "push_vloc_lr_g") if name in impl_own]
        b15_left = [name for name in impl_own if name.startswith("_b15_")]
        summary["selftest_observations"] = {
            "restored_modules": bool(restored_modules),
            "restored_instance": not patched_left and not b15_left,
            "patched_left": patched_left,
            "b15_attrs_left": b15_left,
            "instrumentation_transparent_bitwise": bool(np.array_equal(last_out, after_out)),
        }
    finally:
        session.clean()
    return summary


def selftest_changes_box_lr(actions_per_segment: int = 2) -> dict:
    """selftest：vloc_lr 判据变化必 miss（push_vloc_lr_g bench-only 写版本）。"""
    config = b14_bench.fixture_config()
    session = Session(n_threads=1)
    try:
        with instrument_potential(session, route="box_spherical", mode="selftest_vloc_lr_change") as state:
            clock_start = perf_counter()
            staged = _stage_and_prepare(session, config, "box_spherical")
            nband = int(staged["nband"])
            segments: dict[str, list[int]] = {}

            def segment(label: str) -> None:
                start = len(state["acts"])
                _drive_actions(session, nband, actions_per_segment, seed_base=4100 + start * 10)
                segments[label] = list(range(start, len(state["acts"])))

            segment("baseline")
            lr_table = np.asarray(session.vloc_lr_g()).copy()
            lr_table[0] += 0.001 + 0.001j
            session.push_vloc_lr_g(lr_table)
            segment("vloc_lr_change")
            elapsed = perf_counter() - clock_start
            memory_end = memory_snapshot()
            summary = summarize_potential(
                state,
                elapsed_seconds=elapsed,
                memory={"start": state["started"], "end": memory_end},
                extra={
                    "segments": segments,
                    "actions_per_segment": actions_per_segment,
                    "form": "selftest_vloc_lr_input_change",
                },
            )
    finally:
        session.clean()
    return summary


def selftest_ik_copies() -> dict:
    """selftest：多 k（nk=2）同势，去 ik 单份 vs 保留 ik ×nk + 势表示逐位 k-无关性。"""
    config = fixture_config_kmesh([2, 1, 1])
    session = Session(n_threads=1)
    try:
        with instrument_potential(session, route="expression_compose", mode="selftest_ik") as state:
            clock_start = perf_counter()
            staged = _reference._stage(session, config, **b14_bench.stage_kwargs())
            b14_bench.configure_route(session, "expression_compose", staged["species"])
            rho_in = np.asarray(staged["rho_grid"], dtype=np.float64)
            positions = np.asarray(staged["positions"], dtype=np.float64)
            _reference.calc_vh_vloc_vxc(
                session,
                rho_in,
                staged["species"],
                staged["species_index"],
                positions,
                staged["rho_core_grid"],
                xc=staged["xc"],
            )
            session.potential_grid()
            nband = int(staged["nband"])
            for ik in range(int(session.nk)):
                _drive_actions(session, nband, 2, ik=ik, seed_base=5100 + ik * 10)
            elapsed = perf_counter() - clock_start
            memory_end = memory_snapshot()
            summary = summarize_potential(
                state,
                elapsed_seconds=elapsed,
                memory={"start": state["started"], "end": memory_end},
                extra={
                    "nk": int(session.nk),
                    "acts_per_k": 2,
                    "form": "selftest_ik_single_copy_vs_retained",
                },
            )
    finally:
        session.clean()
    return summary
