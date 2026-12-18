"""B1：MCP Resource「SCF 物理指南」（@mcp.resource 只读数据端点）。"""

from __future__ import annotations

import asyncio

import pytest

pytest.importorskip("fastmcp", reason="MCP Resource 测试需要 fastmcp（pip extra: mcp）")

from adm.mcp._resources import SCF_PHYSICS_GUIDE  # noqa: E402
from adm.mcp.server import build_server  # noqa: E402
from fastmcp import Client  # noqa: E402

RESOURCE_URI = "adm://scf-physics-guide"


def _run(coroutine_factory):
    return asyncio.run(coroutine_factory())


def test_list_resources_includes_scf_physics_guide() -> None:
    """``list_resources`` 至少返回 1 个，且含 SCF 物理指南的元数据。"""

    async def scenario() -> list[object]:
        async with Client(build_server()) as client:
            return await client.list_resources()

    resources = _run(scenario)
    assert len(resources) >= 1
    guide = next(item for item in resources if str(item.uri) == RESOURCE_URI)
    assert guide.name == "SCF 物理指南"
    assert "SCF" in str(guide.description)
    assert str(guide.mime_type) == "text/markdown"


def test_read_resource_returns_markdown_guide() -> None:
    """``read_resource`` 返回 markdown 内容（含核心循环/单位制）。"""

    async def scenario() -> str:
        async with Client(build_server()) as client:
            contents = await client.read_resource(RESOURCE_URI)
            return "".join(str(block.text) for block in contents)

    text = _run(scenario)
    assert text == SCF_PHYSICS_GUIDE
    assert "SCF 自洽场物理指南" in text
    assert "Hartree" in text
    assert "Bohr" in text
