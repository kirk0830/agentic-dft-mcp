"""wave-21/E3：MCP ``allocate_boxes`` 端到端（注册 / affordance / 调用 / inspect 读写 / 失效负例）。

走 in-process fastmcp Client（``enable_all_groups`` fixture 看全量 tool 面）。数据面复用既有
``inspect_field`` / ``push_field``（禁新造数据面）。
〔wave-22/B5-del：旧全局子集几何四场（含旧盒 mask 场）的 MCP 端到端用例随其退役删去。〕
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
from fastmcp import Client  # noqa: E402
from mcp_server_cases import Bridge, close_all_sessions, gpu_skip_reason  # noqa: E402

pytestmark = pytest.mark.usefixtures("enable_all_groups")

LATTICE = 8.0
CUTOFF = 1.0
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


def test_allocate_boxes_gpu_track_points_to_forces_setup_via_tool() -> None:
    """GPU 轨盒几何已 device 化（G1）：缺 setup/forces 的调用显式指路，不再 declare-unsupported。"""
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
    assert "allocate_forces" in record["error"]["message"]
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


def test_allocate_boxes_marks_box_refine_as_precision_knob() -> None:
    """wave-23/B1：tool 描述 + 返回（描述符 data 与 diagnostics）标注 s 为精度旋钮。"""

    async def scenario() -> tuple[str, dict]:
        async with Client(build_server()) as client:
            bridge = Bridge(client)
            await bridge.listing()
            description = bridge.describe("allocate_boxes")
            session_id = await _prepare_forces_session(bridge)
            record = await bridge.call(
                "allocate_boxes",
                session_id=session_id,
                rc_by_species=[RC],
                eta=15.0,
                box_refine_by_species=[2],
            )
            return description, record

    description, record = _run(scenario)
    assert "精度旋钮" in description and "1e-14" in description
    assert "不是速度旋钮" in description
    data = record["data"]
    assert data["box_refine_precision_knob"] is True
    assert record["diagnostics"]["box_refine_precision_knob"] is True
    for note in (data["box_refine_precision_note"], record["diagnostics"]["box_refine_note"]):
        assert "精度旋钮" in note and "不是速度旋钮" in note
        assert "代数收敛" in note and "1e-14" in note
    close_all_sessions()
