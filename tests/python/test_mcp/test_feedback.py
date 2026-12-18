"""B3：Agent Feedback tool（``submit_feedback``）。"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Iterator

import pytest

from adm.mcp import _tools_feedback
from adm.mcp._tools_feedback import submit_feedback


@pytest.fixture(autouse=True)
def clear_feedback_log() -> Iterator[None]:
    """每个用例独占一份空日志（避免跨用例污染 feedback_id 断言）。"""
    _tools_feedback._FEEDBACK_LOG.clear()
    yield
    _tools_feedback._FEEDBACK_LOG.clear()


def test_submit_feedback_returns_received_and_logs() -> None:
    """调 submit_feedback 返回 status=received，并累积进 _FEEDBACK_LOG。"""
    result = asyncio.run(
        submit_feedback(
            category="missing_tool",
            description="缺少一个读 DOS 的 tool",
            context={"session_id": "s1", "tool": "inspect_field"},
        )
    )
    assert result["status"] == "received"
    assert result["feedback_id"] == 1
    assert result["message"] == "反馈已记录"
    assert len(_tools_feedback._FEEDBACK_LOG) == 1
    entry = _tools_feedback._FEEDBACK_LOG[0]
    assert entry["category"] == "missing_tool"
    assert entry["description"] == "缺少一个读 DOS 的 tool"
    assert entry["context"] == {"session_id": "s1", "tool": "inspect_field"}


def test_feedback_id_increments_and_context_defaults_to_empty_dict() -> None:
    """feedback_id 递增；未给 context 时落空 dict（不落 None）。"""
    first = asyncio.run(submit_feedback(category="bug", description="a"))
    second = asyncio.run(submit_feedback(category="suggestion", description="b"))
    assert first["feedback_id"] == 1
    assert second["feedback_id"] == 2
    assert len(_tools_feedback._FEEDBACK_LOG) == 2
    assert _tools_feedback._FEEDBACK_LOG[0]["context"] == {}


def test_submit_feedback_registered_and_visible_without_unlocking() -> None:
    """server 默认 tool 面即含 submit_feedback（无组，不受渐进式披露隐藏）。"""
    pytest.importorskip("fastmcp", reason="MCP 端到端测试需要 fastmcp（pip extra: mcp）")
    from adm.mcp.server import build_server  # noqa: PLC0415
    from fastmcp import Client  # noqa: PLC0415

    async def scenario() -> tuple[list[str], dict]:
        async with Client(build_server()) as client:
            names = [tool.name for tool in await client.list_tools()]
            called = await client.call_tool(
                "submit_feedback", {"category": "other", "description": "hello"}
            )
            payload = "".join(
                block.text for block in called.content if getattr(block, "type", "") == "text"
            )
            return names, json.loads(payload)

    names, payload = asyncio.run(scenario())
    assert "submit_feedback" in names
    assert payload["status"] == "received"
    assert payload["feedback_id"] == 1
