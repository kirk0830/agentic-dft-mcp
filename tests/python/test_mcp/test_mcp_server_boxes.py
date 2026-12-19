"""wave-21/E3：MCP ``allocate_boxes`` 端到端（注册 / affordance / 调用 / inspect 读写 / 失效负例）。

走 in-process fastmcp Client（``enable_all_groups`` fixture 看全量 tool 面）。几何复用既有
``build_atom_boxes`` / ``build_mask`` / ``calc_mask_values``；数据面复用既有 ``inspect_field`` /
``push_field``（禁新造数据面）。
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import numpy as np  # noqa: I001  (必须先于 adm)

REPO_ROOT = Path(__file__).resolve().parents[3]
for _extra in (
    REPO_ROOT / "python",
    REPO_ROOT / "tests" / "python",
    REPO_ROOT / "tests" / "python" / "test_session",
    REPO_ROOT / "tests" / "python" / "test_gpu_session",
):
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

import pytest  # noqa: E402

pytest.importorskip("fastmcp", reason="MCP 端到端测试需要 fastmcp（pip extra: mcp）")

from adm.mcp.server import _SPEC, TOOL_NAMES, build_server  # noqa: E402
from adm.scf.atom_box import (  # noqa: E402
    build_atom_boxes,
    build_mask,
    calc_mask_values,
)
from fastmcp import Client  # noqa: E402
from mcp_server_cases import Bridge, close_all_sessions, gpu_skip_reason  # noqa: E402

pytestmark = pytest.mark.usefixtures("enable_all_groups")

LATTICE = 8.0
CUTOFF = 1.0
SHAPE = (9, 9, 9)
RC = 2.5


def _run(coroutine_factory):
    return asyncio.run(coroutine_factory())


async def _prepare_forces_session(bridge: Bridge) -> str:
    opened = await bridge.call("init_session", backend="threads", n_threads=1)
    session_id = str(opened["context"]["session_id"])
    await bridge.call(
        "setup",
        session_id=session_id,
        lattice=(np.eye(3) * LATTICE).ravel().tolist(),
        cutoff=CUTOFF,
        k_cart=[[0.0, 0.0, 0.0]],
    )
    await bridge.call("allocate_eigensolve", session_id=session_id, nband=2, expansion_factor=2)
    await bridge.call("allocate_kb", session_id=session_id, angular_momenta=[0], natom=1)
    await bridge.call(
        "allocate_forces",
        session_id=session_id,
        natom=1,
        angular_by_species=[[0]],
        radial_sizes=[4],
        presence=[0],
        species_index=[0],
        cutoff_rho_hartree=4.0,
    )
    await bridge.call(
        "set_positions_charges",
        session_id=session_id,
        positions=[[4.0, 4.0, 4.0]],
        charges=[4.0],
    )
    return session_id


def test_allocate_boxes_registered_core_with_affordance() -> None:
    assert "allocate_boxes" in TOOL_NAMES
    assert _SPEC["allocate_boxes"][3] == "core"
    assert _SPEC["allocate_boxes"][2]

    async def scenario() -> str:
        async with Client(build_server()) as client:
            bridge = Bridge(client)
            await bridge.listing()
            return bridge.describe("allocate_boxes")

    description = _run(scenario)
    assert description.strip()
    assert "可供性" in description
    assert "盒" in description
    assert "allocate_boxes" in description


def test_allocate_boxes_tool_end_to_end_inspect_push_and_invalidation() -> None:
    async def scenario() -> dict:
        async with Client(build_server()) as client:
            bridge = Bridge(client)
            session_id = await _prepare_forces_session(bridge)
            missing = await bridge.call("inspect_field", session_id=session_id, field="box_mask")
            allocated = await bridge.call(
                "allocate_boxes", session_id=session_id, rc_by_species=[RC], eta=15.0
            )
            inspected = await bridge.call(
                "inspect_field", session_id=session_id, field="box_mask"
            )
            values = np.asarray(inspected["data"], dtype=np.float64)
            pushed = await bridge.call(
                "push_field",
                session_id=session_id,
                field="box_mask",
                data=(values * 0.5).tolist(),
            )
            after_push = await bridge.call(
                "inspect_field", session_id=session_id, field="box_mask"
            )
            await bridge.call(
                "set_positions_charges",
                session_id=session_id,
                positions=[[4.3, 4.0, 4.0]],
                charges=[4.0],
            )
            stale = await bridge.call(
                "inspect_field", session_id=session_id, field="box_mask"
            )
            rebuilt = await bridge.call(
                "allocate_boxes", session_id=session_id, rc_by_species=[RC], eta=15.0
            )
            return {
                "session_id": session_id,
                "missing": missing,
                "allocated": allocated,
                "inspected": inspected,
                "pushed": pushed,
                "after_push": after_push,
                "stale": stale,
                "rebuilt": rebuilt,
            }

    record = _run(scenario)
    session_id = record["session_id"]
    missing = record["missing"]
    assert missing["error"]["code"] == "group_not_ready"
    assert any(item["action"] == "allocate_boxes" for item in missing["affordances"])

    allocated = record["allocated"]
    assert "error" not in allocated
    descriptor = allocated["data"]
    assert descriptor["nbox"] == 1
    assert descriptor["rc"] == [RC]
    assert descriptor["eta"] == 15.0
    assert len(descriptor["positions_fingerprint"]) == 64
    assert descriptor["handles"]["mask"] == f"buf://session/{session_id}/box_mask"
    assert allocated["handles"]["box_mask"] == f"buf://session/{session_id}/box_mask"
    assert allocated["diagnostics"]["ready_mask"] & (1 << 8)

    spacing = (LATTICE / SHAPE[0],) * 3
    lengths = (LATTICE,) * 3
    boxes = build_atom_boxes(
        np.array([[4.0, 4.0, 4.0]]),
        np.array([RC]),
        np.zeros(1, dtype=np.int64),
        SHAPE,
        spacing,
        lengths,
    )
    mesh = RC * np.arange(1, 201, dtype=np.float64) / 200.0
    table = build_mask(15.0, RC, mesh)
    expected_mask = np.concatenate(
        [calc_mask_values(table, mesh, [box], SHAPE, spacing, lengths)[0] for box in boxes]
    )
    inspected_values = np.asarray(record["inspected"]["data"], dtype=np.float64)
    assert np.array_equal(inspected_values, expected_mask)
    assert "error" not in record["pushed"]
    after_push = np.asarray(record["after_push"]["data"], dtype=np.float64)
    assert np.array_equal(after_push, expected_mask * 0.5)

    stale = record["stale"]
    assert stale["error"]["code"] == "primitive_error"
    assert "allocate_boxes" in stale["error"]["message"]
    assert "positions 指纹" in stale["error"]["message"]
    rebuilt = record["rebuilt"]
    assert "error" not in rebuilt
    assert rebuilt["data"]["positions_fingerprint"] != descriptor["positions_fingerprint"]
    close_all_sessions()


def test_allocate_boxes_rejects_gpu_track_via_tool() -> None:
    reason = gpu_skip_reason()
    if reason is not None:
        pytest.skip(reason)

    async def scenario() -> dict:
        async with Client(build_server()) as client:
            bridge = Bridge(client)
            opened = await bridge.call("init_session", backend="gpu", n_threads=1)
            session_id = str(opened["context"]["session_id"])
            return await bridge.call(
                "allocate_boxes", session_id=session_id, rc_by_species=[RC], eta=15.0
            )

    record = _run(scenario)
    assert record["error"]["code"] == "primitive_error"
    assert "declare-unsupported" in record["error"]["message"]
    close_all_sessions()


def test_allocate_boxes_tool_local_grid_declarations_and_new_fields() -> None:
    """wave-22/B1：MCP allocate_boxes 入参（refine/margin）同步 + 新场 inspect/push 数据面。"""

    async def scenario() -> dict:
        async with Client(build_server()) as client:
            bridge = Bridge(client)
            session_id = await _prepare_forces_session(bridge)
            refined = await bridge.call(
                "allocate_boxes",
                session_id=session_id,
                rc_by_species=[RC],
                eta=15.0,
                box_refine_by_species=[2],
                box_margin=1.25,
            )
            plain = await bridge.call(
                "allocate_boxes", session_id=session_id, rc_by_species=[RC], eta=15.0
            )
            inspected = await bridge.call(
                "inspect_field", session_id=session_id, field="box_grid_mask"
            )
            zeros = np.zeros(1728, dtype=np.float64)
            pushed = await bridge.call(
                "push_field",
                session_id=session_id,
                field="box_grid_mask",
                data=zeros.tolist(),
            )
            after_push = await bridge.call(
                "inspect_field", session_id=session_id, field="box_grid_mask"
            )
            return {
                "session_id": session_id,
                "refined": refined,
                "plain": plain,
                "inspected": inspected,
                "pushed": pushed,
                "after_push": after_push,
            }

    record = _run(scenario)
    refined = record["refined"]
    assert "error" not in refined
    data = refined["data"]
    assert data["box_refine_by_species"] == [2]
    assert data["box_margin"] == 1.25
    assert data["grid_shape"] == [[18, 18, 18]]
    assert data["grid_npt"] == [18**3]
    assert data["grid_npoint"] == 18**3
    assert len(data["grid_declaration_fingerprint"]) == 64
    assert "grid_mask" in data["handles"]
    session_id = record["session_id"]
    assert refined["handles"]["box_grid_mask"] == f"buf://session/{session_id}/box_grid_mask"
    assert refined["handles"]["box_grid_shape"] == f"buf://session/{session_id}/box_grid_shape"
    plain = record["plain"]
    assert "error" not in plain
    assert plain["data"]["box_refine_by_species"] == [1]
    assert plain["data"]["grid_shape"] == [[12, 12, 12]]
    assert plain["data"]["grid_npt"] == [12**3]
    inspected = record["inspected"]
    assert "error" not in inspected
    values = np.asarray(inspected["data"], dtype=np.float64)
    assert values.size == 12**3
    assert "error" not in record["pushed"]
    after = np.asarray(record["after_push"]["data"], dtype=np.float64)
    assert np.array_equal(after, np.zeros(12**3, dtype=np.float64))
    close_all_sessions()
