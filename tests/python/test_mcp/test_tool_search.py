"""Wave D / D1：BM25 tool 搜索（fastmcp 内置 ``BM25SearchTransform``）。"""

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

from adm.mcp.server import _SEARCH_ALWAYS_VISIBLE, _SPEC, build_server  # noqa: E402
from fastmcp import Client  # noqa: E402

SYNTHETIC_TOOLS = ("search_tools", "execute_tool")


def _run(coroutine_factory):
    return asyncio.run(coroutine_factory())


async def _names(client: Client) -> list[str]:
    return [tool.name for tool in await client.list_tools()]


async def _search(client: Client, query: str) -> list[dict]:
    called = await client.call_tool("search_tools", {"query": query})
    text = "".join(
        block.text
        for block in getattr(called, "content", ())
        if getattr(block, "type", "") == "text"
    )
    return json.loads(text)


def test_search_mode_lists_only_always_visible_plus_synthetic() -> None:
    """搜索模式 ``tools/list`` = always_visible 真实 tool + ``search_tools`` / ``execute_tool``。"""

    async def scenario() -> list[str]:
        async with Client(build_server(search=True)) as client:
            return await _names(client)

    names = _run(scenario)
    real_pinned = {name for name in _SEARCH_ALWAYS_VISIBLE if name not in SYNTHETIC_TOOLS}
    assert set(names) == real_pinned | set(SYNTHETIC_TOOLS)
    assert "eigensolve" not in names


def test_search_tools_finds_kernel_group() -> None:
    """``search_tools("eigensolve")`` 返回 kernel 组相关 tool。"""

    async def scenario() -> list[dict]:
        async with Client(build_server(search=True)) as client:
            return await _search(client, "eigensolve")

    results = _run(scenario)
    names = [entry["name"] for entry in results]
    kernel_tools = {name for name, entry in _SPEC.items() if entry[3] == "kernel"}
    assert "eigensolve" in names
    assert kernel_tools & set(names)


def test_search_tools_finds_core_group() -> None:
    """``search_tools("session")`` 返回 core 组相关 tool。"""

    async def scenario() -> list[dict]:
        async with Client(build_server(search=True)) as client:
            return await _search(client, "session")

    results = _run(scenario)
    names = [entry["name"] for entry in results]
    core_tools = {name for name, entry in _SPEC.items() if entry[3] == "core"}
    assert core_tools & set(names)


def test_search_tools_max_results_is_respected() -> None:
    """``search_max_results`` 限制单次搜索返回条数。"""

    async def scenario() -> list[dict]:
        async with Client(build_server(search=True, search_max_results=3)) as client:
            return await _search(client, "session")

    results = _run(scenario)
    assert 0 < len(results) <= 3


def test_search_mode_execute_tool_runs_hidden_tool() -> None:
    """隐藏 tool 可通过 ``execute_tool(name, arguments)`` 代理调用。"""

    async def scenario() -> dict:
        async with Client(build_server(search=True)) as client:
            called = await client.call_tool(
                "execute_tool", {"name": "list_sessions", "arguments": {}}
            )
            text = "".join(
                block.text
                for block in getattr(called, "content", ())
                if getattr(block, "type", "") == "text"
            )
            return json.loads(text)

    payload = _run(scenario)
    assert payload["quantity"] == "sessions"
    assert payload["data"] == {"sessions": []}


def test_env_var_enables_search_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    """``ADM_MCP_SEARCH=1`` 使默认 ``build_server()`` 进入搜索模式。"""

    monkeypatch.setenv("ADM_MCP_SEARCH", "1")

    async def scenario() -> list[str]:
        async with Client(build_server()) as client:
            return await _names(client)

    names = _run(scenario)
    assert set(SYNTHETIC_TOOLS) <= set(names)
