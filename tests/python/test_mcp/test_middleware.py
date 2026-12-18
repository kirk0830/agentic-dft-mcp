"""Wave C / C1：可观测性 middleware（Logging / Timing / ToolStats）。"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Iterator
from types import SimpleNamespace

import pytest

from adm.mcp._middleware import (
    ToolStatsMiddleware,
    clear_tool_stats,
    get_tool_stats,
)


@pytest.fixture(autouse=True)
def _clear_stats() -> Iterator[None]:
    clear_tool_stats()
    yield
    clear_tool_stats()


def test_tool_stats_middleware_records_count_and_duration() -> None:
    """直接驱动 middleware：记录 tool 名、调用次数与正耗时。"""
    from fastmcp.server.middleware.middleware import MiddlewareContext

    middleware = ToolStatsMiddleware()
    context = MiddlewareContext(
        message=SimpleNamespace(name="demo_tool"), method="tools/call"
    )

    async def call_next(_context: object) -> str:
        await asyncio.sleep(0.005)
        return "ok"

    assert asyncio.run(middleware.on_call_tool(context, call_next)) == "ok"
    stats = get_tool_stats()
    assert stats["demo_tool"]["count"] == 1
    assert stats["demo_tool"]["avg_ms"] > 0
    assert stats["demo_tool"]["max_ms"] >= stats["demo_tool"]["avg_ms"]


def test_tool_call_through_server_increments_stats() -> None:
    """经真 MCP client 调 tool：统计记录该 tool 且计数递增。"""
    pytest.importorskip("fastmcp", reason="MCP 端到端测试需要 fastmcp（pip extra: mcp）")
    from adm.mcp.server import build_server  # noqa: PLC0415
    from fastmcp import Client  # noqa: PLC0415

    async def scenario() -> list[dict]:
        async with Client(build_server()) as client:
            called = await client.call_tool("list_sessions", {})
            text = "".join(
                block.text
                for block in getattr(called, "content", ())
                if getattr(block, "type", "") == "text"
            )
            json.loads(text)
            first = get_tool_stats().get("list_sessions")
            await client.call_tool("list_sessions", {})
            second = get_tool_stats().get("list_sessions")
            return [first, second]

    first, second = asyncio.run(scenario())
    assert first is not None and second is not None
    assert second["count"] == first["count"] + 1
    assert first["avg_ms"] >= 0
