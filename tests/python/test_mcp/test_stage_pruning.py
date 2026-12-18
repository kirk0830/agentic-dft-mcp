"""Wave C / C2：stage-level tool pruning（select_stage）。"""

from __future__ import annotations

import asyncio
import json

import pytest

pytest.importorskip("fastmcp", reason="MCP 端到端测试需要 fastmcp（pip extra: mcp）")

from adm.mcp._visibility import STAGES  # noqa: E402
from adm.mcp.server import _SPEC, build_server  # noqa: E402
from fastmcp import Client  # noqa: E402


def _payload(called: object) -> dict:
    text = "".join(
        block.text
        for block in getattr(called, "content", ())
        if getattr(block, "type", "") == "text"
    )
    return json.loads(text)


def _tools_of(group: str) -> set[str]:
    return {name for name, entry in _SPEC.items() if entry[3] == group}


async def _list_names(client: Client) -> set[str]:
    return {tool.name for tool in await client.list_tools()}


def test_select_stage_prep_unlocks_prep_group() -> None:
    """select_stage('prep') 解锁 prep 组 tool。"""

    async def scenario() -> tuple[dict, set[str]]:
        async with Client(build_server()) as client:
            called = await client.call_tool("select_stage", {"stage": "prep"})
            return _payload(called), await _list_names(client)

    payload, names = asyncio.run(scenario())
    assert payload["stage"] == "prep"
    assert payload["enabled_groups"] == STAGES["prep"]
    assert _tools_of("prep") <= names
    enabled = [entry["name"] for entry in payload["available"] if entry["enabled"]]
    assert "prep" in enabled


def test_select_stage_scf_loop_unlocks_core_kernel_scf() -> None:
    """select_stage('scf_loop') 解锁 core + kernel + scf。"""

    async def scenario() -> tuple[dict, set[str]]:
        async with Client(build_server()) as client:
            called = await client.call_tool("select_stage", {"stage": "scf_loop"})
            return _payload(called), await _list_names(client)

    payload, names = asyncio.run(scenario())
    assert payload["enabled_groups"] == STAGES["scf_loop"]
    for group in ("core", "kernel", "scf"):
        assert _tools_of(group) <= names
    enabled = {entry["name"] for entry in payload["available"] if entry["enabled"]}
    assert {"core", "kernel", "scf"} <= enabled


def test_select_stage_unknown_returns_error() -> None:
    """未知 stage 返回 error 段，不崩溃。"""

    async def scenario() -> dict:
        async with Client(build_server()) as client:
            return _payload(
                await client.call_tool("select_stage", {"stage": "no_such_stage"})
            )

    payload = asyncio.run(scenario())
    assert payload["error"]["code"] == "unknown_stage"


def test_select_stage_always_visible() -> None:
    """select_stage 无组，默认即可见。"""

    async def scenario() -> set[str]:
        async with Client(build_server()) as client:
            return await _list_names(client)

    names = asyncio.run(scenario())
    assert "select_stage" in names
