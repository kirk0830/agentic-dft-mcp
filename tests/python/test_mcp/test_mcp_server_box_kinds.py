"""wave-21/E4：新 kind/策略（``vloc_sr`` / ``vloc_lr`` / kb ``box_uniform`` / ``box_spherical``）经 MCP。

走 in-process fastmcp Client（``enable_all_groups`` fixture 看全量 tool 面）；只验 **声明面与视图面**
（E2 面：``edit_operator_expression(strategy=…)`` + ``expression_view``/``session_status`` 折叠展示）
与 ``allocate_boxes`` 的球格点阶数入参（E4 描述符接口位）——数值面由
``tests/python/test_box_strategies.py`` 承担（threads 轨真会话）。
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
    REPO_ROOT / "tests" / "python" / "test_mcp",
):
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

import pytest  # noqa: E402

pytest.importorskip("fastmcp", reason="MCP 端到端测试需要 fastmcp（pip extra: mcp）")

from adm.mcp.server import build_server  # noqa: E402
from fastmcp import Client  # noqa: E402
from mcp_server_cases import Bridge, close_all_sessions, payload  # noqa: E402

pytestmark = pytest.mark.usefixtures("enable_all_groups")

LATTICE = 8.0
CUTOFF = 1.0
RC = 2.5
SPHERICAL_RADIAL = 12
SPHERICAL_ANGULAR = 17


@pytest.fixture(autouse=True)
def _release_sessions():
    yield
    close_all_sessions()


async def _ready_session(bridge: Bridge) -> str:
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
        positions=[[3.5, 3.9, 4.0]],
        charges=[4.0],
    )
    return session_id


async def _exercise() -> None:
    async with Client(build_server()) as client:
        bridge = Bridge(client)
        session_id = await _ready_session(bridge)
        try:
            boxed = payload(
                await client.call_tool(
                    "allocate_boxes",
                    {
                        "session_id": session_id,
                        "rc_by_species": [RC],
                        "eta": 15.0,
                        "spherical_radial_order": SPHERICAL_RADIAL,
                        "spherical_angular_order": SPHERICAL_ANGULAR,
                    },
                )
            )
            assert "error" not in boxed, boxed.get("error")
            descriptor = boxed["data"]
            assert descriptor["spherical_grid"]["radial_order"] == SPHERICAL_RADIAL
            assert descriptor["spherical_grid"]["angular_order"] == SPHERICAL_ANGULAR
            assert "spherical_points" in descriptor["handles"]

            added = payload(
                await client.call_tool(
                    "edit_operator_expression",
                    {
                        "session_id": session_id,
                        "op": "add",
                        "name": "kb_box",
                        "kind": "kb",
                        "strategy": "box_uniform",
                    },
                )
            )
            assert "error" not in added, added.get("error")
            item = added["data"]["items"][-1]
            assert item["kind"] == "kb" and item["strategy"] == "box_uniform"
            assert item["canonical"] == "reciprocal"
            assert item["strategies"] == ["reciprocal", "box_uniform", "box_spherical"]

            sr_item = payload(
                await client.call_tool(
                    "edit_operator_expression",
                    {
                        "session_id": session_id,
                        "op": "add",
                        "name": "vloc_sr_1",
                        "kind": "vloc_sr",
                    },
                )
            )
            assert "error" not in sr_item, sr_item.get("error")
            assert sr_item["data"]["items"][-1]["strategy"] == "box_uniform"
            assert sr_item["data"]["items"][-1]["canonical"] == "box_uniform"

            lr_item = payload(
                await client.call_tool(
                    "edit_operator_expression",
                    {
                        "session_id": session_id,
                        "op": "add",
                        "name": "vloc_lr_1",
                        "kind": "vloc_lr",
                        "strategy": "reciprocal",
                    },
                )
            )
            assert "error" not in lr_item, lr_item.get("error")

            status = await bridge.call("session_status", session_id=session_id)
            by_name = {entry["name"]: entry for entry in status["expression"]["items"]}
            assert by_name["vloc_sr_1"]["strategy"] == "box_uniform"
            assert by_name["vloc_lr_1"]["strategy"] == "reciprocal"
            assert by_name["kb_box"]["strategies"] == ["reciprocal", "box_uniform", "box_spherical"]
            assert "vloc_sr" in status["expression"]["builtin_kinds"]
            assert "vloc_lr" in status["expression"]["builtin_kinds"]

            bad = payload(
                await client.call_tool(
                    "edit_operator_expression",
                    {
                        "session_id": session_id,
                        "op": "add",
                        "name": "vloc_sr_bad",
                        "kind": "vloc_sr",
                        "strategy": "reciprocal",
                    },
                )
            )
            assert bad["error"]["code"] == "primitive_error"
            assert "不支持 strategy" in bad["error"]["message"]
            after = await bridge.call("session_status", session_id=session_id)
            assert "vloc_sr_bad" not in after["expression"]["names"]
        finally:
            await bridge.call("close", session_id=session_id)


def test_mcp_box_kinds_and_strategies_declared_and_folded_in_views() -> None:
    """新 kind 与 box_* 策略经 MCP 声明可见、视图折叠展示；非法策略在 add 边界显式报错。"""
    asyncio.run(_exercise())
