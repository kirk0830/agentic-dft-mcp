"""MCP 容量查询只取标量球长（status 下界与默认 eigensolve 子空间）。"""

from __future__ import annotations

import asyncio
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np  # noqa: I001  (numpy 先于 adm：与 mcp_cases 同一 BLAS 顺序)

REPO_ROOT = Path(__file__).resolve().parents[3]
for _extra in (
    REPO_ROOT / "python",
    REPO_ROOT / "tests" / "python",
    REPO_ROOT / "tests" / "python" / "test_session",
    REPO_ROOT / "tests" / "python" / "test_gpu_session",
    REPO_ROOT / "tests" / "python" / "test_mcp",
):
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

import pytest  # noqa: E402
from numpy.typing import NDArray  # noqa: E402

pytest.importorskip("fastmcp", reason="MCP 端到端测试需要 fastmcp（pip extra: mcp）")

from adm.mcp._fields import Sizing  # noqa: E402
from adm.mcp._metadata import status_string  # noqa: E402
from adm.mcp._registry import default_registry  # noqa: E402
from adm.mcp.server import build_server  # noqa: E402
from adm.scf import enumerate_kpoints, enumerate_planewaves  # noqa: E402
from adm.scf.input import prepare_input  # noqa: E402
from adm.session import Session  # noqa: E402
from adm.session import _bytes as session_bytes  # noqa: E402
from adm.session._bytes import _sizing_of  # noqa: E402
from fastmcp import Client  # noqa: E402
from mcp_server_cases import (  # noqa: E402
    Bridge,
    close_all_sessions,
    gpu_skip_reason,
    mpi_skip_reason,
)
from si_fixtures import (  # noqa: E402
    SI_ANGULAR,
    SI_CELL_BOHR,
    SI_CUTOFF_HARTREE,
    make_session,
)
from test_scf.conftest import si_input  # noqa: E402


pytestmark = pytest.mark.usefixtures("enable_all_groups")

BACKENDS = ("threads", "gpu", "mpi")
SESSION_ARGS: dict[str, dict[str, object]] = {
    "threads": {"n_threads": 1},
    "gpu": {"n_threads": 1},
    "mpi": {"n_ranks": 1, "rpc_timeout": 120.0},
}
KMESH = (3, 1, 1)
BAND = 4
FACTOR = 2
EIGEN_TOL = 1e-10
EIGEN_ITERS = 100
EXPLICIT = 16


def _skip_reason(backend: str) -> str | None:
    if backend == "gpu":
        return gpu_skip_reason()
    if backend == "mpi":
        return mpi_skip_reason()
    return None


def _config() -> dict[str, Any]:
    return prepare_input(si_input(kmesh=list(KMESH)))


async def _call(bridge: Bridge, tool: str, **arguments: object) -> dict[str, Any]:
    record = await bridge.call(tool, **arguments)
    assert "error" not in record, f"{tool}: {record.get('error')}"
    return record


async def _kmesh(bridge: Bridge, config: dict[str, Any]) -> list[list[float]]:
    cell = np.asarray(config["cell"], dtype=np.float64)
    record = await _call(
        bridge,
        "make_mp_kmesh",
        cell=cell.tolist(),
        divisions=[int(value) for value in config["kmesh"]],
    )
    return record["data"]["k_cart"]


async def _open(bridge: Bridge, backend: str) -> str:
    opened = await _call(bridge, "init_session", backend=backend, **SESSION_ARGS[backend])
    return str(opened["context"]["session_id"])


async def _allocate_groups(
    bridge: Bridge,
    session_id: str,
    config: dict[str, Any],
    species: dict[str, Any],
    k_cart: list[list[float]],
) -> None:
    cell = np.asarray(config["cell"], dtype=np.float64)
    positions = np.asarray(config["atom_positions"], dtype=np.float64)
    species_index = np.asarray(config["species_index"], dtype=np.int32)
    cutoff = float(config["cutoff_hartree"])
    base = [int(value) for value in species["angular_momenta"]]
    await _call(
        bridge,
        "setup",
        session_id=session_id,
        lattice=cell.ravel().tolist(),
        cutoff=cutoff,
        k_cart=k_cart,
    )
    await _call(
        bridge, "allocate_eigensolve", session_id=session_id, nband=BAND, expansion_factor=FACTOR
    )
    await _call(
        bridge,
        "allocate_kb",
        session_id=session_id,
        angular_momenta=base * int(positions.shape[0]),
        natom=1,
    )
    await _call(bridge, "allocate_rho", session_id=session_id)
    await _call(bridge, "allocate_potential", session_id=session_id)
    await _call(
        bridge,
        "allocate_forces",
        session_id=session_id,
        natom=int(positions.shape[0]),
        angular_by_species=[base],
        radial_sizes=[int(species["mesh_size"])],
        presence=[1 if species["has_nlcc"] else 0],
        species_index=species_index.tolist(),
        cutoff_rho_hartree=4.0 * cutoff,
    )


async def _initialize_fields(
    bridge: Bridge,
    session_id: str,
    config: dict[str, Any],
    upf_ref: str,
    species: dict[str, Any],
    k_cart: list[list[float]],
) -> None:
    positions = np.asarray(config["atom_positions"], dtype=np.float64)
    species_index = np.asarray(config["species_index"], dtype=np.int32)
    charges = [float(species["z_valence"])] * int(positions.shape[0])
    await _call(
        bridge,
        "set_positions_charges",
        session_id=session_id,
        positions=positions.tolist(),
        charges=charges,
    )
    await _call(
        bridge,
        "init_kbproj_vloc_core_tables",
        session_id=session_id,
        pseudopotential=upf_ref,
    )
    await _call(
        bridge,
        "init_gplusk_ekin_kb",
        session_id=session_id,
        pseudopotential=upf_ref,
        species_index=species_index.tolist(),
        positions=positions.tolist(),
        k_cart=k_cart,
    )
    atomic = await _call(
        bridge,
        "init_rho_from_atomic",
        session_id=session_id,
        pseudopotential=upf_ref,
        species_index=species_index.tolist(),
        positions=positions.tolist(),
    )
    for ik in range(len(k_cart)):
        await _call(bridge, "init_wfc", session_id=session_id, ik=ik, nband=BAND)
    await _call(
        bridge,
        "calc_vh_vloc_vxc",
        session_id=session_id,
        rho_val_grid=str(atomic["handles"]["rho_in"]),
        pseudopotential=upf_ref,
        species_index=species_index.tolist(),
        positions=positions.tolist(),
        rho_core_grid=atomic["handles"].get("rho_core_grid"),
    )
    await _call(bridge, "potential_grid", session_id=session_id)


async def _full_session(bridge: Bridge, backend: str) -> tuple[str, list[list[float]]]:
    config = _config()
    upf = await _call(bridge, "read_upf", path=str(config["pp_paths"][0]))
    k_cart = await _kmesh(bridge, config)
    session_id = await _open(bridge, backend)
    await _allocate_groups(bridge, session_id, config, upf["diagnostics"], k_cart)
    await _initialize_fields(
        bridge,
        session_id,
        config,
        str(upf["handles"]["artifact"]),
        upf["diagnostics"],
        k_cart,
    )
    return session_id, k_cart


def _blocked_map(self: Session, ik: int) -> object:
    raise AssertionError(f"容量路径不得回退到公开 map_wave(ik={ik})")


def _blocked_wave_count(self: Session, ik: int) -> int:
    raise AssertionError(f"显式 max_subspace 不得查询默认容量 ik={ik}")


def test_sizing_ng_w_matches_real_unequal_capacity(monkeypatch: pytest.MonkeyPatch) -> None:
    basis = enumerate_planewaves(SI_CELL_BOHR, SI_CUTOFF_HARTREE)
    k_cart = np.asarray(
        enumerate_kpoints(list(KMESH), basis["reciprocal"])["k_cart"], dtype=np.float64
    )
    session = make_session(k_cart)
    try:
        session.allocate_eigensolve(BAND, FACTOR)
        session.allocate_kb(SI_ANGULAR, 2)
        session.allocate_rho()
        session.allocate_potential()
        actual = tuple(int(session.map_wave(ik).ngmax) for ik in range(int(session.nk)))
        assert len(set(actual)) > 1
        calls: list[int] = []
        original = Session.wave_count

        def spy(self: Session, ik: int) -> int:
            calls.append(int(ik))
            return original(self, ik)

        with monkeypatch.context() as patch:
            patch.setattr(Session, "wave_count", spy)
            sizing = _sizing_of(session)
        assert sizing.ng_w == actual
        assert calls == list(range(int(session.nk)))
    finally:
        session.close()


@pytest.mark.parametrize("backend", BACKENDS)
def test_mcp_eigensolve_default_and_explicit_match_direct_path(
    backend: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    reason = _skip_reason(backend)
    if reason is not None:
        pytest.skip(reason)

    async def scenario() -> None:
        async with Client(build_server()) as client:
            bridge = Bridge(client)
            await bridge.listing()
            session_id, k_cart = await _full_session(bridge, backend)
            session = default_registry().get(session_id)
            capacities = tuple(int(session.map_wave(ik).ngmax) for ik in range(len(k_cart)))
            assert len(set(capacities)) > 1
            ik = int(np.argmax(capacities))
            capacity = capacities[ik]
            original_eigensolve = Session.eigensolve
            original_wave_count = Session.wave_count
            observed: list[tuple[int, int, float, int, int, int]] = []
            wave_calls: list[int] = []

            def spy_eigensolve(
                self: Session,
                ik_arg: int,
                nband: int,
                energy_tolerance: float,
                max_iterations: int,
                expansion_factor: int,
                max_subspace: int,
                *,
                hpsi_ready: bool = False,
                residual_tolerance: float = 1e-6,
                strategy: str = "canonical",
                kb_strategy: str = "box_uniform",
            ) -> tuple[object, NDArray[np.bool_], int, NDArray[np.float64]]:
                observed.append(
                    (
                        int(ik_arg),
                        int(nband),
                        float(energy_tolerance),
                        int(max_iterations),
                        int(expansion_factor),
                        int(max_subspace),
                    )
                )
                return original_eigensolve(
                    self,
                    ik_arg,
                    nband,
                    energy_tolerance,
                    max_iterations,
                    expansion_factor,
                    max_subspace,
                    hpsi_ready=hpsi_ready,
                    residual_tolerance=residual_tolerance,
                    strategy=strategy,
                    kb_strategy=kb_strategy,
                )

            def spy_wave_count(self: Session, index: int) -> int:
                wave_calls.append(int(index))
                return original_wave_count(self, index)

            monkeypatch.setattr(Session, "eigensolve", spy_eigensolve)
            monkeypatch.setattr(Session, "wave_count", spy_wave_count)

            await _call(bridge, "init_wfc", session_id=session_id, ik=ik, nband=BAND)
            status_ref, converged_ref, niter_ref, residual_ref = original_eigensolve(
                session, ik, BAND, EIGEN_TOL, EIGEN_ITERS, FACTOR, capacity
            )
            evals_ref = np.array(session.evals(ik), dtype=np.float64)

            await _call(bridge, "init_wfc", session_id=session_id, ik=ik, nband=BAND)
            observed.clear()
            wave_calls.clear()
            with monkeypatch.context() as patch:
                if backend != "threads":
                    patch.setattr(Session, "map_wave", _blocked_map)
                default = await _call(
                    bridge,
                    "eigensolve",
                    session_id=session_id,
                    ik=ik,
                    nband=BAND,
                    energy_tolerance=EIGEN_TOL,
                    max_iterations=EIGEN_ITERS,
                    expansion_factor=FACTOR,
                )
            assert wave_calls == [ik]
            assert observed[-1][-1] == capacity
            assert default["diagnostics"]["max_subspace"] == capacity
            assert default["diagnostics"]["status"] == status_string(status_ref)
            assert default["diagnostics"]["status_ok"] is True
            assert default["diagnostics"]["niter"] == int(niter_ref)
            assert default["diagnostics"]["converged_bands"] == int(np.count_nonzero(converged_ref))
            assert np.allclose(
                np.asarray(default["data"], dtype=np.float64),
                evals_ref,
                atol=EIGEN_TOL,
                rtol=0.0,
            )

            await _call(bridge, "init_wfc", session_id=session_id, ik=ik, nband=BAND)
            status_exp, converged_exp, niter_exp, residual_exp = original_eigensolve(
                session, ik, BAND, EIGEN_TOL, EIGEN_ITERS, FACTOR, EXPLICIT
            )
            evals_exp = np.array(session.evals(ik), dtype=np.float64)

            await _call(bridge, "init_wfc", session_id=session_id, ik=ik, nband=BAND)
            observed.clear()
            wave_calls.clear()
            with monkeypatch.context() as patch:
                patch.setattr(Session, "map_wave", _blocked_map)
                patch.setattr(Session, "wave_count", _blocked_wave_count)
                explicit = await _call(
                    bridge,
                    "eigensolve",
                    session_id=session_id,
                    ik=ik,
                    nband=BAND,
                    energy_tolerance=EIGEN_TOL,
                    max_iterations=EIGEN_ITERS,
                    expansion_factor=FACTOR,
                    max_subspace=EXPLICIT,
                )
            assert wave_calls == []
            assert observed[-1][-1] == EXPLICIT
            assert explicit["diagnostics"]["max_subspace"] == EXPLICIT
            assert explicit["diagnostics"]["status"] == status_string(status_exp)
            assert explicit["diagnostics"]["status_ok"] is True
            assert explicit["diagnostics"]["niter"] == int(niter_exp)
            assert explicit["diagnostics"]["converged_bands"] == int(
                np.count_nonzero(converged_exp)
            )
            assert np.allclose(
                np.asarray(explicit["data"], dtype=np.float64),
                evals_exp,
                atol=EIGEN_TOL,
                rtol=0.0,
            )
            await _call(bridge, "close", session_id=session_id)

    try:
        asyncio.run(scenario())
    finally:
        close_all_sessions()


def test_mpi_status_scalar_sizing_matches_old_lower_bound_with_lazy_layout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reason = _skip_reason("mpi")
    if reason is not None:
        pytest.skip(reason)

    async def scenario() -> None:
        async with Client(build_server()) as client:
            bridge = Bridge(client)
            await bridge.listing()
            config = _config()
            upf = await _call(bridge, "read_upf", path=str(config["pp_paths"][0]))
            k_cart = await _kmesh(bridge, config)
            session_id = await _open(bridge, "mpi")
            session = default_registry().get(session_id)
            try:
                await _allocate_groups(bridge, session_id, config, upf["diagnostics"], k_cart)
                old_sizing = replace(
                    _sizing_of(session),
                    ng_w=tuple(int(session.map_wave(ik).ngmax) for ik in range(int(session.nk))),
                )
                assert len(set(old_sizing.ng_w)) > 1
                sizing_targets: list[object] = []

                def old_rule_sizing(target: object) -> Sizing:
                    sizing_targets.append(target)
                    return old_sizing

                with monkeypatch.context() as patch:
                    patch.setattr(session_bytes, "_sizing_of", old_rule_sizing)
                    patch.setattr(Session, "wave_count", _blocked_wave_count)
                    before = await _call(bridge, "session_status", session_id=session_id)
                assert sizing_targets == [session]
                assert int(before["diagnostics"]["residency_bytes"]) > 0

                await _call(bridge, "clean", session_id=session_id)
                await _allocate_groups(bridge, session_id, config, upf["diagnostics"], k_cart)
                assert session._impl._layout_cache is None
                calls: list[int] = []
                original = Session.wave_count

                def spy(self: Session, ik: int) -> int:
                    calls.append(int(ik))
                    return original(self, ik)

                with monkeypatch.context() as patch:
                    patch.setattr(Session, "wave_count", spy)
                    patch.setattr(Session, "map_wave", _blocked_map)
                    after = await _call(bridge, "session_status", session_id=session_id)
                    assert calls == list(range(int(session.nk)))
                    calls.clear()
                    after_sizing = _sizing_of(session)
                    assert calls == list(range(int(session.nk)))
                assert session._impl._layout_cache is not None
                assert after["diagnostics"]["residency_bytes"] == before["diagnostics"]["residency_bytes"]
                assert after["ready_mask"] == before["ready_mask"]
                assert after["handles"] == before["handles"]
                assert after["scalars"] == before["scalars"]
                assert after_sizing.ng_w == old_sizing.ng_w

                await _call(bridge, "clean", session_id=session_id)
                cleaned = await bridge.call("session_status", session_id=session_id)
                assert cleaned["error"]["code"] == "session_closed"
                assert cleaned["handles"] == {}
            finally:
                if default_registry().find(session_id) is not None:
                    await bridge.call("close", session_id=session_id)

    try:
        asyncio.run(scenario())
    finally:
        close_all_sessions()


@pytest.mark.parametrize("backend", BACKENDS)
def test_mcp_eigensolve_error_contract(backend: str) -> None:
    reason = _skip_reason(backend)
    if reason is not None:
        pytest.skip(reason)

    async def scenario() -> None:
        async with Client(build_server()) as client:
            bridge = Bridge(client)
            await bridge.listing()
            config = _config()
            k_cart = await _kmesh(bridge, config)
            session_id = await _open(bridge, backend)
            try:
                not_setup = await bridge.call("eigensolve", session_id=session_id, ik=0)
                cell = np.asarray(config["cell"], dtype=np.float64)
                await _call(
                    bridge,
                    "setup",
                    session_id=session_id,
                    lattice=cell.ravel().tolist(),
                    cutoff=float(config["cutoff_hartree"]),
                    k_cart=k_cart,
                )
                negative = await bridge.call("eigensolve", session_id=session_id, ik=-1)
                out_of_range = await bridge.call(
                    "eigensolve", session_id=session_id, ik=len(k_cart)
                )
                await _call(bridge, "clean", session_id=session_id)
                closed = await bridge.call("eigensolve", session_id=session_id, ik=0)
                unknown = await bridge.call("eigensolve", session_id="s-unknown", ik=0)
                for record in (not_setup, negative, out_of_range, closed):
                    assert record["error"]["code"] == "primitive_error", record.get("error")
                    assert record["handles"] == {}
                    assert record["data"] is None
                assert unknown["error"]["code"] == "unknown_session"
                assert unknown["handles"] == {}
                assert unknown["data"] is None
            finally:
                if default_registry().find(session_id) is not None:
                    await bridge.call("close", session_id=session_id)

    try:
        asyncio.run(scenario())
    finally:
        close_all_sessions()
