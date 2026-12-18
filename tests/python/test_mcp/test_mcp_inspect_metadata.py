"""六默认大字段缺省 inspect 说明免取数的真实三轨回归。"""

from __future__ import annotations

import asyncio
import os
import sys
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np  # noqa: I001  (必须先于 adm；与 mcp_cases 同一 BLAS 口径)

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

pytest.importorskip("fastmcp", reason="MCP 端到端测试需要 fastmcp（pip extra: mcp）")

from adm import bulk_transport  # noqa: E402
from adm.mcp import _data as mcp_data  # noqa: E402
from adm.mcp._data import inspect_field as data_inspect_field  # noqa: E402
from adm.mcp._fields import FieldSpec, itemsize_of, spec_of_field  # noqa: E402
from adm.mcp._metadata import INLINE_ELEMENT_LIMIT  # noqa: E402
from adm.mcp._registry import default_registry  # noqa: E402
from adm.mcp.server import build_server  # noqa: E402
from adm.session import Session  # noqa: E402
from fastmcp import Client  # noqa: E402
from mcp_server_cases import (  # noqa: E402
    Bridge,
    close_all_sessions,
    gpu_skip_reason,
    mpi_skip_reason,
    prepared_input,
)
from si_fixtures import SI_ANGULAR  # noqa: E402
from test_mcp_transport_tracks import (  # noqa: E402
    _open_session,
    _pattern,
    _round_trip,
)

if TYPE_CHECKING:
    from numpy.typing import NDArray

BACKENDS = ("threads", "gpu", "mpi")
GRID_FIELDS = ("rho_grid", "potential_grid_field", "rho_g", "rho_complex")
WAVE_FIELDS = ("wfc", "hpsi_apply")
DEFAULT_FIELDS = GRID_FIELDS + WAVE_FIELDS
SMALL_BANDS = 14
LARGE_BANDS = 15
FACTOR = 2
SIX_NATOM = 2
KB_ANGULAR = [int(value) for value in SI_ANGULAR] * SIX_NATOM
CONTEXT = {"scf_step": 7, "spin": 1}

pytestmark = [
    pytest.mark.skipif(
        not bulk_transport.shm_available(),
        reason="/dev/shm 不可用：shm 真实往返无法真跑（不假通过）",
    ),
    pytest.mark.usefixtures("enable_all_groups"),
]


@pytest.fixture(autouse=True)
def _release_sessions() -> Iterator[None]:
    yield
    bulk_transport.detach_all()
    close_all_sessions()


def _skip_reason(backend: str) -> str | None:
    if backend == "gpu":
        return gpu_skip_reason()
    if backend == "mpi":
        return mpi_skip_reason()
    return None


async def _call(bridge: Bridge, tool: str, **arguments: object) -> dict[str, Any]:
    record = await bridge.call(tool, **arguments)
    assert "error" not in record, f"{tool}: {record.get('error')}"
    return record


def _setup_payload() -> tuple[list[float], float, list[list[float]]]:
    config = prepared_input()
    cell = np.asarray(config["cell"], dtype=np.float64)
    return cell.ravel().tolist(), float(config["cutoff_hartree"]), [[0.0, 0.0, 0.0]]


async def _allocate_groups(bridge: Bridge, session_id: str, nband: int) -> None:
    await _call(bridge, "allocate_eigensolve", session_id=session_id, nband=nband, expansion_factor=FACTOR)
    await _call(bridge, "allocate_kb", session_id=session_id, angular_momenta=KB_ANGULAR, natom=1)
    await _call(bridge, "allocate_potential", session_id=session_id)


async def _open_full_session(bridge: Bridge, backend: str, nband: int = LARGE_BANDS) -> str:
    session_id = await _open_session(bridge, backend)
    await _allocate_groups(bridge, session_id, nband)
    return session_id


async def _reopen_groups(bridge: Bridge, session_id: str, nband: int) -> None:
    lattice, cutoff, k_cart = _setup_payload()
    await _call(bridge, "setup", session_id=session_id, lattice=lattice, cutoff=cutoff, k_cart=k_cart)
    await _call(bridge, "allocate_rho", session_id=session_id)
    await _allocate_groups(bridge, session_id, nband)


def _field_arguments(field: str, transport: str | None) -> dict[str, Any]:
    arguments: dict[str, Any] = {"field": field, **CONTEXT}
    if field in WAVE_FIELDS:
        arguments["kpoint"] = 0
    if transport is not None:
        arguments["transport"] = transport
    return arguments


async def _inspect_fields(
    bridge: Bridge, session_id: str, fields: Sequence[str], transport: str | None
) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    for field in fields:
        arguments = _field_arguments(field, transport)
        records[field] = await _call(bridge, "inspect_field", session_id=session_id, **arguments)
    return records


def _without_cost(record: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in record.items() if key != "cost"}


def _assert_same_metadata(
    before: dict[str, dict[str, Any]],
    after: dict[str, dict[str, Any]],
    session_id: str,
    backend: str,
) -> None:
    assert set(before) == set(after)
    for field, expected in before.items():
        actual = after[field]
        assert _without_cost(expected) == _without_cost(actual), field
        assert actual["data"] is None and "transport" not in actual, field
        assert actual["context"]["backend"] == backend, field
        assert actual["context"]["scf_step"] == CONTEXT["scf_step"], field
        assert actual["context"]["spin"] == CONTEXT["spin"], field
        assert actual["context"]["kpoint"] == (0 if field in WAVE_FIELDS else None), field
        assert actual["handles"] == {field: f"buf://session/{session_id}/{field}"}, field
        elements = int(np.prod(actual["format"]["shape"]))
        expected_diagnostics = {"elements": elements, "bytes": elements * itemsize_of(spec_of_field(field))}
        assert actual["diagnostics"] == expected_diagnostics, field


def _spy_reads(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, int | None]]:
    reads: list[tuple[str, int | None]] = []
    original = mcp_data.read_field

    def spy(session: object, spec: FieldSpec, index: int | None) -> NDArray[np.generic]:
        reads.append((spec.name, index))
        return original(session, spec, index)

    monkeypatch.setattr(mcp_data, "read_field", spy)
    return reads


def _spy_backend_events(backend: str, monkeypatch: pytest.MonkeyPatch) -> list[object]:
    events: list[object] = []
    if backend == "gpu":
        from adm.session._gpu.session import GpuSession

        original_snapshot = GpuSession._snapshot

        def spy_snapshot(
            self: object, name: str, index: int | None = None
        ) -> NDArray[np.generic]:
            events.append((name, index))
            return original_snapshot(self, name, index)

        monkeypatch.setattr(GpuSession, "_snapshot", spy_snapshot)
    elif backend == "mpi":
        from adm.session._mpi.session import MpiSession

        original_call = MpiSession._call

        def spy_call(
            self: MpiSession, op: int, payload: Sequence[object] = ()
        ) -> tuple[int, list[object], str]:
            events.append(int(op))
            return original_call(self, op, payload)

        monkeypatch.setattr(MpiSession, "_call", spy_call)
    return events


def _fetch_field_count(events: Sequence[object]) -> int:
    from adm.rpc import ops

    return sum(1 for event in events if event == ops.OP_FETCH_FIELD)


def _assert_target_window(
    backend: str,
    reads: Sequence[tuple[str, int | None]],
    events: Sequence[object],
    expected: int,
) -> None:
    assert len(reads) == expected
    if backend == "gpu":
        assert len(events) == expected
    elif backend == "mpi":
        assert _fetch_field_count(events) == expected


async def _assert_small_inline(
    bridge: Bridge,
    session_id: str,
    reads: list[tuple[str, int | None]],
    large_elements: int,
) -> None:
    session = default_registry().get(session_id)
    ng = int(session.wave_count(0))
    shape = (SMALL_BANDS, ng)
    pattern = np.arange(int(np.prod(shape)), dtype=np.float64).reshape(shape) * 0.01 + 0.25j
    wfc_push = mcp_data.push_field(session_id, "wfc", pattern, kpoint=0, registry=default_registry())
    assert "error" not in wfc_push, wfc_push.get("error")
    evals = np.arange(SMALL_BANDS, dtype=np.float64) + 1.5
    evals_push = mcp_data.push_field(session_id, "evals", evals, kpoint=0, registry=default_registry())
    assert "error" not in evals_push, evals_push.get("error")
    reads.clear()
    evals_record = await _call(bridge, "inspect_field", session_id=session_id, field="evals", kpoint=0, **CONTEXT)
    wfc_record = await _call(bridge, "inspect_field", session_id=session_id, field="wfc", kpoint=0, **CONTEXT)
    assert [name for name, _ in reads] == ["evals", "wfc"]
    elements = int(np.prod(shape))
    assert elements <= INLINE_ELEMENT_LIMIT < large_elements
    assert wfc_record["format"]["shape"] == [SMALL_BANDS, ng]
    assert wfc_record["diagnostics"] == {
        "elements": elements,
        "bytes": elements * itemsize_of(spec_of_field("wfc")),
    }
    assert wfc_record["data"] is not None
    assert np.array_equal(np.asarray(wfc_record["data"]["real"]), pattern.real)
    assert np.array_equal(np.asarray(wfc_record["data"]["imag"]), pattern.imag)
    assert evals_record["data"] == evals.tolist()


@pytest.mark.parametrize("backend", BACKENDS)
def test_inspect_six_default_fields_skip_field_read(
    backend: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    reason = _skip_reason(backend)
    if reason is not None:
        pytest.skip(reason)

    async def scenario() -> None:
        async with Client(build_server()) as client:
            bridge = Bridge(client)
            await bridge.listing()
            session_id = await _open_full_session(bridge, backend)
            reads = _spy_reads(monkeypatch)
            events = _spy_backend_events(backend, monkeypatch)
            after_default = await _inspect_fields(bridge, session_id, DEFAULT_FIELDS, None)
            _assert_target_window(backend, reads, events, 0)
            reads.clear()
            events.clear()
            with monkeypatch.context() as patch:
                patch.setattr(mcp_data, "element_count", lambda *args, **kwargs: 0)
                before_default = await _inspect_fields(bridge, session_id, DEFAULT_FIELDS, None)
            _assert_target_window(backend, reads, events, len(DEFAULT_FIELDS))
            _assert_same_metadata(before_default, after_default, session_id, backend)
            reads.clear()
            events.clear()
            after_blank = await _inspect_fields(bridge, session_id, DEFAULT_FIELDS, "")
            _assert_target_window(backend, reads, events, 0)
            reads.clear()
            events.clear()
            with monkeypatch.context() as patch:
                patch.setattr(mcp_data, "element_count", lambda *args, **kwargs: 0)
                before_blank = await _inspect_fields(bridge, session_id, DEFAULT_FIELDS, "")
            _assert_target_window(backend, reads, events, len(DEFAULT_FIELDS))
            _assert_same_metadata(before_blank, after_blank, session_id, backend)
            await _call(bridge, "allocate_eigensolve", session_id=session_id, nband=SMALL_BANDS, expansion_factor=FACTOR)
            reads.clear()
            await _assert_small_inline(bridge, session_id, reads, int(after_default["wfc"]["diagnostics"]["elements"]))

    asyncio.run(scenario())


async def _assert_error_paths(bridge: Bridge, session_id: str, backend: str) -> None:
    unknown = await bridge.call("inspect_field", session_id="s-missing", field="rho_grid")
    assert unknown["error"]["code"] == "unknown_session"
    for code, arguments in (
        ("unknown_field", {"field": "rho"}),
        ("internal_field", {"field": "hpsi_rotated", "kpoint": 0}),
        ("missing_index", {"field": "wfc"}),
        ("missing_index", {"field": "core_form_factor"}),
        ("group_not_ready", {"field": "pwproj_p", "kpoint": 0}),
    ):
        record = await bridge.call("inspect_field", session_id=session_id, **arguments)
        assert record["error"]["code"] == code, (code, record.get("error"))
        assert record["handles"] == {} and record["data"] is None
    unreachable = await bridge.call("inspect_field", session_id=session_id, field="potential_g")
    if backend == "gpu":
        assert unreachable["error"]["code"] == "no_reader"
    else:
        assert unreachable["error"]["code"] == "unreachable_field"
    assert "potential_grid_field" in unreachable["error"]["message"]
    assert unreachable["handles"] == {} and unreachable["data"] is None


async def _allocate_forces_absent_core(bridge: Bridge, session_id: str) -> None:
    config = prepared_input()
    upf = await _call(bridge, "read_upf", path=str(config["pp_paths"][0]))
    species = upf["diagnostics"]
    positions = np.asarray(config["atom_positions"], dtype=np.float64)
    species_index = np.asarray(config["species_index"], dtype=np.int32)
    base = [int(value) for value in species["angular_momenta"]]
    await _call(
        bridge, "allocate_forces", session_id=session_id, natom=int(positions.shape[0]),
        angular_by_species=[base], radial_sizes=[int(species["mesh_size"])], presence=[0],
        species_index=species_index.tolist(), cutoff_rho_hartree=4.0 * float(config["cutoff_hartree"]),
    )


async def _assert_unknown_shape_and_projection(
    bridge: Bridge, session_id: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    await _allocate_forces_absent_core(bridge, session_id)
    reads = _spy_reads(monkeypatch)
    core_record = await _call(bridge, "inspect_field", session_id=session_id, field="core_form_factor", kappa=0)
    assert core_record["format"]["shape"] == [0]
    assert core_record["diagnostics"] == {"elements": 0, "bytes": 0}
    assert core_record["data"] == {"real": [], "imag": []}
    assert [name for name, _ in reads] == ["core_form_factor"]
    reads.clear()
    with monkeypatch.context() as patch:
        patch.setattr(mcp_data, "element_count", lambda *args, **kwargs: 0)
        before_kbp = await _call(bridge, "inspect_field", session_id=session_id, field="kb_p", kpoint=0)
    reads.clear()
    after_kbp = await _call(bridge, "inspect_field", session_id=session_id, field="kb_p", kpoint=0)
    assert [name for name, _ in reads] == ["kb_p"]
    assert _without_cost(before_kbp) == _without_cost(after_kbp)
    assert set(after_kbp["data"]) == {"real", "imag"}
    reads.clear()
    vloc_record = await _call(bridge, "inspect_field", session_id=session_id, field="vloc_form_factor", kappa=0)
    assert [name for name, _ in reads] == ["vloc_form_factor"]
    assert vloc_record["data"] is None
    assert vloc_record["diagnostics"]["elements"] > INLINE_ELEMENT_LIMIT


def _bad_index_outcome(session_id: str, kpoint: int) -> tuple[str, object]:
    try:
        record = data_inspect_field(
            session_id, "wfc", kpoint=kpoint, registry=default_registry()
        )
    except (TypeError, ValueError, IndexError, RuntimeError) as error:
        return ("exception", (type(error).__name__, str(error)))
    return ("metadata", _without_cost(record))


def _assert_bad_index_reads_original(
    session_id: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    reads = _spy_reads(monkeypatch)
    shape_calls: list[tuple[str, int | None]] = []
    original_shape = mcp_data.exact_shape

    def spy_shape(session: object, name: str, index: int | None = None) -> tuple[int, ...]:
        shape_calls.append((name, index))
        return original_shape(session, name, index)

    monkeypatch.setattr(mcp_data, "exact_shape", spy_shape)
    wave_calls: list[int] = []
    original_wave = Session.wave_count

    def spy_wave(self: Session, index: int) -> int:
        wave_calls.append(int(index))
        return original_wave(self, index)

    monkeypatch.setattr(Session, "wave_count", spy_wave)
    nk = int(default_registry().get(session_id).nk)
    for kpoint in (-1, nk):
        reads.clear()
        shape_calls.clear()
        wave_calls.clear()
        after = _bad_index_outcome(session_id, kpoint)
        assert shape_calls == [] and wave_calls == []
        assert len(reads) == 1
        reads.clear()
        with monkeypatch.context() as patch:
            patch.setattr(mcp_data, "element_count", lambda *args, **kwargs: 0)
            before = _bad_index_outcome(session_id, kpoint)
        assert before == after
        assert after[0] == "exception"
        assert len(reads) == 1


async def _assert_lifecycle(
    bridge: Bridge, session_id: str, backend: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = await _call(bridge, "inspect_field", session_id=session_id, field="rho_grid")
    reads = _spy_reads(monkeypatch)
    events = _spy_backend_events(backend, monkeypatch)
    await _call(bridge, "clean", session_id=session_id)
    cleaned = await bridge.call("inspect_field", session_id=session_id, field="rho_grid")
    assert cleaned["error"]["code"] == "group_not_ready"
    assert cleaned["handles"] == {} and cleaned["data"] is None
    await _reopen_groups(bridge, session_id, LARGE_BANDS)
    reads.clear()
    events.clear()
    after = await _call(bridge, "inspect_field", session_id=session_id, field="rho_grid")
    wfc = await _call(bridge, "inspect_field", session_id=session_id, field="wfc", kpoint=0)
    _assert_target_window(backend, reads, events, 0)
    assert _without_cost(after) == _without_cost(before)
    assert wfc["data"] is None and wfc["format"]["shape"][0] == LARGE_BANDS
    assert "transport" not in wfc
    closed = await bridge.call("close", session_id=session_id)
    assert "error" not in closed
    gone = await bridge.call("inspect_field", session_id=session_id, field="rho_grid")
    assert gone["error"]["code"] == "unknown_session"
    assert gone["handles"] == {} and gone["data"] is None


@pytest.mark.parametrize("backend", BACKENDS)
def test_inspect_preserves_errors_unknown_shape_and_lifecycle(
    backend: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    reason = _skip_reason(backend)
    if reason is not None:
        pytest.skip(reason)

    async def scenario() -> None:
        async with Client(build_server()) as client:
            bridge = Bridge(client)
            await bridge.listing()
            session_id = await _open_full_session(bridge, backend)
            try:
                await _assert_error_paths(bridge, session_id, backend)
                await _assert_unknown_shape_and_projection(bridge, session_id, monkeypatch)
                _assert_bad_index_reads_original(session_id, monkeypatch)
                await _assert_lifecycle(bridge, session_id, backend, monkeypatch)
            finally:
                if default_registry().find(session_id) is not None:
                    await bridge.call("close", session_id=session_id)

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", BACKENDS)
def test_large_handle_round_trip_and_explicit_transport(
    backend: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    reason = _skip_reason(backend)
    if reason is not None:
        pytest.skip(reason)

    async def scenario() -> None:
        async with Client(build_server()) as client:
            bridge = Bridge(client)
            await bridge.listing()
            session_id = await _open_session(bridge, backend)
            reads = _spy_reads(monkeypatch)
            try:
                default = await _call(bridge, "inspect_field", session_id=session_id, field="rho_grid")
                assert default["data"] is None and "transport" not in default
                assert default["handles"]["rho_grid"].startswith("buf://")
                assert reads == []
                explicit = await _call(
                    bridge, "inspect_field", session_id=session_id, field="rho_grid", transport="shm"
                )
                assert len(reads) == 1 and explicit["data"] is None
                assert explicit["transport"]["kind"] == bulk_transport.KIND_SHM
                names: list[str] = [str(explicit["transport"]["name"])]
                for field, complex_values in (("rho_grid", False), ("rho_g", True)):
                    result = await _round_trip(
                        bridge, session_id, field, complex_values=complex_values
                    )
                    names.append(str(result["name"]))
                    assert result["max_abs_diff"] == 0.0
                socket_record = await _call(
                    bridge, "inspect_field", session_id=session_id, field="rho_grid", transport="socket"
                )
                descriptor = socket_record["transport"]
                assert descriptor["kind"] == bulk_transport.KIND_SOCKET
                received = bulk_transport.recv_export(
                    descriptor["endpoint"], descriptor["token"], timeout=30.0
                )
                assert bulk_transport.wait_job(descriptor["token"], timeout=30.0)
                shape = tuple(int(value) for value in descriptor["shape"])
                assert np.array_equal(received, _pattern(shape, complex_values=False))
                reads.clear()
                bad = await bridge.call("inspect_field", session_id=session_id, field="rho_grid", transport="disk")
                assert bad["error"]["code"] == bulk_transport.BAD_KIND
                assert len(reads) == 1 and bad["data"] is None
                await _call(bridge, "clean", session_id=session_id)
                for name in names:
                    assert not os.path.exists(os.path.join(bulk_transport.SHM_ROOT, name))
                await _reopen_groups(bridge, session_id, SMALL_BANDS)
                fresh = await _call(
                    bridge, "inspect_field", session_id=session_id, field="rho_grid", transport="shm"
                )
                fresh_name = str(fresh["transport"]["name"])
                closed = await bridge.call("close", session_id=session_id)
                assert "error" not in closed
                assert not os.path.exists(os.path.join(bulk_transport.SHM_ROOT, fresh_name))
            finally:
                if default_registry().find(session_id) is not None:
                    await bridge.call("close", session_id=session_id)

    asyncio.run(scenario())
