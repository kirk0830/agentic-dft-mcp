"""B5：Schema strictness（``strict_input_validation=True``）。"""

from __future__ import annotations

import asyncio
import json

import pytest

pytest.importorskip("fastmcp", reason="MCP 端到端测试需要 fastmcp（pip extra: mcp）")

from adm.mcp.server import build_server  # noqa: E402
from fastmcp import Client  # noqa: E402
from fastmcp.exceptions import ToolError  # noqa: E402


def _run(coroutine_factory):
    return asyncio.run(coroutine_factory())


def test_wrong_argument_type_rejected() -> None:
    """传错误类型参数（int 代替 str）⇒ 输入校验错误。"""

    async def scenario() -> None:
        async with Client(build_server()) as client:
            await client.call_tool("submit_feedback", {"category": 1, "description": "x"})

    with pytest.raises(ToolError) as raised:
        _run(scenario)
    assert "validation" in str(raised.value).lower()


def test_missing_required_argument_rejected() -> None:
    """缺失必填参数 ⇒ 输入校验错误。"""

    async def scenario() -> None:
        async with Client(build_server()) as client:
            await client.call_tool("submit_feedback", {"category": "bug"})

    with pytest.raises(ToolError) as raised:
        _run(scenario)
    assert "validation" in str(raised.value).lower()


def test_valid_arguments_work() -> None:
    """正确参数正常工作（返回 received）。"""

    async def scenario() -> dict:
        async with Client(build_server()) as client:
            called = await client.call_tool(
                "submit_feedback", {"category": "suggestion", "description": "ok"}
            )
            text = "".join(
                block.text for block in called.content if getattr(block, "type", "") == "text"
            )
            return json.loads(text)

    payload = _run(scenario)
    assert payload["status"] == "received"
