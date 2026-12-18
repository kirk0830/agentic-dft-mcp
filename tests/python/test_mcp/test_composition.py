"""Wave D / D2：Server Composition（``build_composed_server`` 入口）。"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import numpy as np  # noqa: I001,F401  (必须先于 adm；见 mcp_cases 模块 docstring)

REPO_ROOT = Path(__file__).resolve().parents[3]
for _extra in (REPO_ROOT / "python", REPO_ROOT / "tests" / "python"):
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

import pytest  # noqa: E402

pytest.importorskip("fastmcp", reason="MCP 端到端测试需要 fastmcp（pip extra: mcp）")

from adm.mcp._visibility import GROUPS  # noqa: E402
from adm.mcp.compose import build_composed_server  # noqa: E402
from adm.mcp.server import TOOL_COUNT, TOOL_NAMES  # noqa: E402
from fastmcp import Client, FastMCP  # noqa: E402


def _run(coroutine_factory):
    return asyncio.run(coroutine_factory())


async def _names(client: Client) -> list[str]:
    return [tool.name for tool in await client.list_tools()]


def test_build_composed_server_returns_fastmcp_instance() -> None:
    """``build_composed_server`` 返回 ``FastMCP`` 实例。"""
    server = build_composed_server()
    assert isinstance(server, FastMCP)


def test_composed_server_exposes_main_server_tools() -> None:
    """组合 server 的 ``tools/list`` 含主 server 全部 tool（解锁全部组后）。"""

    async def scenario() -> list[str]:
        async with Client(build_composed_server()) as client:
            await client.call_tool("select_tool_group", {"groups": list(GROUPS)})
            return await _names(client)

    names = _run(scenario)
    assert len(names) == TOOL_COUNT + 1
    assert names == [*TOOL_NAMES, "select_tool_group"]
