"""Wave C / C4：tool 列表分页（list_tools_paged）。"""

from __future__ import annotations

import asyncio
import json

import pytest

pytest.importorskip("fastmcp", reason="MCP 端到端测试需要 fastmcp（pip extra: mcp）")

from adm.mcp.server import build_server  # noqa: E402
from fastmcp import Client  # noqa: E402


def _payload(called: object) -> dict:
    text = "".join(
        block.text
        for block in getattr(called, "content", ())
        if getattr(block, "type", "") == "text"
    )
    return json.loads(text)


def test_list_tools_paged_returns_requested_page_size() -> None:
    """page_size=5 返回 5 个 tool，total/total_pages 正确。"""

    async def scenario() -> tuple[dict, int]:
        async with Client(build_server()) as client:
            total = len(await client.list_tools())
            payload = _payload(
                await client.call_tool("list_tools_paged", {"page": 0, "page_size": 5})
            )
            return payload, total

    payload, total = asyncio.run(scenario())
    assert len(payload["tools"]) == 5
    assert payload["page"] == 0
    assert payload["page_size"] == 5
    assert payload["total"] == total
    assert payload["total_pages"] == (total + 4) // 5
    assert all("name" in tool and "description" in tool for tool in payload["tools"])


def test_list_tools_paged_second_page_differs_from_first() -> None:
    """page=1 返回第二页（与第一页不重叠）。"""

    async def scenario() -> tuple[dict, dict]:
        async with Client(build_server()) as client:
            first = _payload(
                await client.call_tool("list_tools_paged", {"page": 0, "page_size": 5})
            )
            second = _payload(
                await client.call_tool("list_tools_paged", {"page": 1, "page_size": 5})
            )
            return first, second

    first, second = asyncio.run(scenario())
    assert second["page"] == 1
    first_names = {tool["name"] for tool in first["tools"]}
    second_names = {tool["name"] for tool in second["tools"]}
    assert len(second["tools"]) == 5
    assert first_names.isdisjoint(second_names)
