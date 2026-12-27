"""B1：MCP Resource「SCF 物理指南」（@mcp.resource 只读数据端点）。"""

from __future__ import annotations

import asyncio

import pytest

pytest.importorskip("fastmcp", reason="MCP Resource 测试需要 fastmcp（pip extra: mcp）")

from adm.mcp._range_sep_guide import RANGE_SEP_RECIPE_GUIDE  # noqa: E402
from adm.mcp._resources import SCF_PHYSICS_GUIDE  # noqa: E402
from adm.mcp.server import build_server  # noqa: E402
from fastmcp import Client  # noqa: E402

RESOURCE_URI = "adm://scf-physics-guide"
RANGE_SEP_URI = "adm://range-separation-guide"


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


def test_list_resources_includes_range_separation_guide() -> None:
    """W6-4：``adm://range-separation-guide`` 资源元数据（name/mime）可见。"""

    async def scenario() -> list[object]:
        async with Client(build_server()) as client:
            return await client.list_resources()

    resources = _run(scenario)
    assert len(resources) >= 1
    guide = next(item for item in resources if str(item.uri) == RANGE_SEP_URI)
    assert guide.name == "原子中心算子范围分离实现指南"
    assert str(guide.mime_type) == "text/markdown"


def test_read_resource_returns_range_separation_recipe() -> None:
    """``read_resource`` 返回与 ``RANGE_SEP_RECIPE_GUIDE`` 逐字相等的配方文档。"""

    async def scenario() -> str:
        async with Client(build_server()) as client:
            contents = await client.read_resource(RANGE_SEP_URI)
            return "".join(str(block.text) for block in contents)

    text = _run(scenario)
    assert text == RANGE_SEP_RECIPE_GUIDE
    assert "掩码范围分离实现指南" in text
