"""wave-21/E2：strategy 维经 MCP 的端到端面（threads 实测；gpu/mpi 沿既有 skip 口径）。

验证：``edit_operator_expression`` 参数面含可选 ``strategy``；合法值/省略 canonical 回传项记录
带 ``strategy`` / ``canonical`` / ``strategies``；未知策略在 add 边界显式报错（同构 error
metadata）；``session_status.expression`` 折叠展示同一组字段（不新增只读 tool）。
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import numpy as np  # noqa: I001  (必须先于 adm；见 mcp_cases 模块 docstring)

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


@pytest.fixture(autouse=True)
def _release_sessions():
    yield
    close_all_sessions()


async def _edit(client: Client, **arguments: object) -> dict:
    return payload(await client.call_tool("edit_operator_expression", arguments))


async def _exercise() -> None:
    async with Client(build_server()) as client:
        bridge = Bridge(client)
        opened = await bridge.call("init_session", backend="threads", n_threads=1)
        assert "error" not in opened, opened.get("error")
        session_id = str(opened["context"]["session_id"])
        try:
            explicit = await _edit(
                client,
                session_id=session_id,
                op="add",
                name="kinetic_extra",
                kind="kinetic",
                strategy="reciprocal",
            )
            assert "error" not in explicit, explicit.get("error")
            item = explicit["data"]["items"][-1]
            assert item["strategy"] == "reciprocal"
            assert item["canonical"] == "reciprocal"
            assert item["strategies"] == ["reciprocal"]

            omitted = await _edit(
                client,
                session_id=session_id,
                op="add",
                name="kinetic_second",
                kind="kinetic",
            )
            assert "error" not in omitted, omitted.get("error")
            assert omitted["data"]["items"][-1]["strategy"] == "reciprocal"

            status = await bridge.call("session_status", session_id=session_id)
            items = status["expression"]["items"]
            by_name = {entry["name"]: entry for entry in items}
            assert by_name["kinetic_extra"]["strategy"] == "reciprocal"
            assert by_name["kinetic"]["strategies"] == ["reciprocal"]

            bad = await _edit(
                client,
                session_id=session_id,
                op="add",
                name="bogus_item",
                kind="kinetic",
                strategy="box_uniform",
            )
            assert bad["error"]["code"] == "primitive_error"
            assert "不支持 strategy" in bad["error"]["message"]
            after = await bridge.call("session_status", session_id=session_id)
            assert "bogus_item" not in after["expression"]["names"]
        finally:
            await bridge.call("close", session_id=session_id)


def test_mcp_edit_strategy_and_status_fold_in_threads_track() -> None:
    """threads 轨 MCP 编辑/状态视图展示 strategy 字段；未知策略在 add 边界显式报错。"""
    asyncio.run(_exercise())
