"""27a-impl：MCP 工具面渐进式披露（ADR-0057，fastmcp v4 原生 per-session visibility）。

默认只暴露 ``core`` 组 14 个 tool + 3 个无组始终可见 tool + 导航 tool
``select_tool_group`` = 18 个；agent 调 ``select_tool_group(groups=[...])``（走
``ctx.enable_components``）解锁更多组；``select_tool_group`` 无 tag，不受全局 disable 影响。

本模块**不吃** conftest 的 ``enable_all_groups`` fixture：从头看默认小面。
"""

from __future__ import annotations

import asyncio
import json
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
from adm.mcp.server import _SPEC, TOOL_COUNT, TOOL_NAMES, build_server  # noqa: E402
from fastmcp import Client  # noqa: E402

#: 默认可见的 core 组（会话管理与分配）；从注册清单反推，不另抄一份。
CORE_TOOLS: tuple[str, ...] = tuple(name for name, entry in _SPEC.items() if entry[3] == "core")
NAVIGATION_TOOL = "select_tool_group"
KERNEL_TOOLS: tuple[str, ...] = tuple(name for name, entry in _SPEC.items() if entry[3] == "kernel")
UNGROUPED_TOOLS: tuple[str, ...] = tuple(name for name, entry in _SPEC.items() if not entry[3])
DEFAULT_TOOL_COUNT = len(CORE_TOOLS) + len(UNGROUPED_TOOLS) + 1  # + 导航 tool
ALWAYS_VISIBLE_NAV = ("select_stage", "list_tools_paged", NAVIGATION_TOOL)


def _run(coroutine_factory):
    return asyncio.run(coroutine_factory())


def _payload(called: object) -> dict:
    text = "".join(
        block.text
        for block in getattr(called, "content", ())
        if getattr(block, "type", "") == "text"
    )
    return json.loads(text)


async def _list_names(client: Client) -> list[str]:
    return [tool.name for tool in await client.list_tools()]


def test_default_list_tools_exposes_core_plus_navigation() -> None:
    """默认 ``tools/list`` = core 组 14 个 + 3 个无组始终可见 tool + ``select_tool_group`` = 18 个。"""

    async def scenario() -> list[str]:
        async with Client(build_server()) as client:
            return await _list_names(client)

    names = _run(scenario)
    assert len(names) == DEFAULT_TOOL_COUNT
    expected = [
        name for name in TOOL_NAMES
        if name in CORE_TOOLS or name in ("submit_feedback", "select_stage", "list_tools_paged")
    ] + [NAVIGATION_TOOL]
    assert names == expected


def test_select_tool_group_unlocks_kernel_group() -> None:
    """解锁 kernel 组后 ``tools/list`` 增量为 kernel 组成员数（含网格/谱/球格点/盒原语十枚）。"""

    async def scenario() -> tuple[dict, list[str]]:
        async with Client(build_server()) as client:
            called = await client.call_tool("select_tool_group", {"groups": ["kernel"]})
            return _payload(called), await _list_names(client)

    result, names = _run(scenario)
    assert result["enabled"] == ["kernel"]
    enabled = [entry["name"] for entry in result["available"] if entry["enabled"]]
    assert enabled == ["core", "kernel"]
    assert len(names) == DEFAULT_TOOL_COUNT + len(KERNEL_TOOLS)
    assert set(names) == (
        set(CORE_TOOLS) | set(KERNEL_TOOLS) | {"submit_feedback", *ALWAYS_VISIBLE_NAV}
    )


def test_enable_all_groups_exposes_full_surface() -> None:
    """启用全部 8 组后暴露全部 _SPEC tool + 始终可见的导航 tool。"""

    async def scenario() -> list[str]:
        async with Client(build_server()) as client:
            await client.call_tool("select_tool_group", {"groups": list(GROUPS)})
            return await _list_names(client)

    names = _run(scenario)
    assert len(names) == TOOL_COUNT + 1
    assert names == list(TOOL_NAMES) + [NAVIGATION_TOOL]


def test_select_tool_group_without_args_reports_group_status() -> None:
    """无参调用返回 8 个组的状态（组内 tool 数合计 = 分组成员数；默认仅 core 启用）。"""

    async def scenario() -> dict:
        async with Client(build_server()) as client:
            called = await client.call_tool("select_tool_group", {})
            return _payload(called)

    payload = _run(scenario)
    available = payload["available"]
    assert [entry["name"] for entry in available] == list(GROUPS)
    assert sum(entry["tool_count"] for entry in available) == TOOL_COUNT - len(UNGROUPED_TOOLS)
    assert [entry["name"] for entry in available if entry["enabled"]] == ["core"]
    assert all(entry["description"] for entry in available)


def test_navigation_tool_is_always_visible() -> None:
    """``select_tool_group`` 不在任何组内：默认与解锁后都可见。"""

    async def scenario() -> tuple[list[str], list[str]]:
        async with Client(build_server()) as client:
            default_names = await _list_names(client)
            await client.call_tool("select_tool_group", {"groups": ["data"]})
            return default_names, await _list_names(client)

    default_names, unlocked_names = _run(scenario)
    assert NAVIGATION_TOOL in default_names
    assert NAVIGATION_TOOL in unlocked_names


def test_unknown_group_returns_error_without_partial_enable() -> None:
    """无效组名回 ``error`` 段、不崩溃；混入有效组也不部分启用（可见面仍默认面）。"""

    async def scenario() -> tuple[dict, dict, list[str]]:
        async with Client(build_server()) as client:
            unknown = _payload(
                await client.call_tool("select_tool_group", {"groups": ["no_such_group"]})
            )
            mixed = _payload(
                await client.call_tool(
                    "select_tool_group", {"groups": ["kernel", "no_such_group"]}
                )
            )
            return unknown, mixed, await _list_names(client)

    unknown, mixed, names = _run(scenario)
    for result in (unknown, mixed):
        assert result["error"]["code"] == "unknown_group"
        assert "no_such_group" in result["error"]["message"]
        assert [entry["name"] for entry in result["available"] if entry["enabled"]] == ["core"]
    assert len(names) == DEFAULT_TOOL_COUNT
