"""wave-17 PoC：``execute_sequence`` 批量执行（语义等价性 + 多步 + 引用解析）。

序列执行器在进程内逐条复用 ``_SPEC`` 里已注册的 tool（``@wired`` 包装），故与直接调用的
差异只应出现在每条结果自带的 ``cost`` 计时上——语义等价性断言先剥掉 ``cost`` 再比较。
"""

from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path

import numpy as np  # noqa: I001,F401  (必须先于 adm；见 mcp_cases 模块 docstring)

REPO_ROOT = Path(__file__).resolve().parents[3]
for _extra in (REPO_ROOT / "python", REPO_ROOT / "tests" / "python"):
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

import pytest  # noqa: E402

pytest.importorskip("fastmcp", reason="MCP 端到端测试需要 fastmcp（pip extra: mcp）")

from adm.mcp._sequence import resolve_references  # noqa: E402
from adm.mcp.server import build_server  # noqa: E402
from fastmcp import Client  # noqa: E402


def _run(coroutine_factory):
    return asyncio.run(coroutine_factory())


def _payload(called: object) -> dict:
    text = "".join(
        block.text
        for block in getattr(called, "content", ())
        if getattr(block, "type", "") == "text"
    )
    return json.loads(text)


def _semantic(record: dict) -> dict:
    """剥掉计时 ``cost``（唯一允许的差异），供语义等价性比较。"""
    return {key: value for key, value in record.items() if key != "cost"}


# --------------------------------------------------------------------------------------
# 引用解析（纯函数）
# --------------------------------------------------------------------------------------


def test_resolve_references_single_and_field() -> None:
    prev = [{"evals": [1.0, 2.0], "ctx": {"id": "s1"}}, {"evals": [3.0]}]
    assert resolve_references({"a": "$prev[0]"}, prev)["a"] == prev[0]
    assert resolve_references({"a": "$prev[0].evals"}, prev)["a"] == [1.0, 2.0]
    assert resolve_references({"plain": "hello", "n": 3}, prev) == {
        "plain": "hello",
        "n": 3,
    }


def test_resolve_references_comma_list() -> None:
    prev = [{"evals": [1.0, 2.0]}, {"evals": [3.0, 4.0]}]
    resolved = resolve_references({"evals_by_k": "$prev[0].evals,$prev[1].evals"}, prev)
    assert resolved["evals_by_k"] == [[1.0, 2.0], [3.0, 4.0]]


def test_resolve_references_rejects_bad_references() -> None:
    with pytest.raises(ValueError, match="Invalid reference"):
        resolve_references({"a": "$prev[notanindex]"}, [{"x": 1}])
    with pytest.raises(ValueError, match="out of range"):
        resolve_references({"a": "$prev[2].x"}, [{"x": 1}])
    with pytest.raises(ValueError, match="Field missing"):
        resolve_references({"a": "$prev[0].missing"}, [{"x": 1}])


# --------------------------------------------------------------------------------------
# 端到端（in-process server）
# --------------------------------------------------------------------------------------


def test_execute_sequence_matches_direct_call() -> None:
    """单步序列 = 直接调用（剥掉 cost 后逐字相等）。"""

    async def scenario() -> tuple[dict, dict]:
        async with Client(build_server()) as client:
            opened = _payload(
                await client.call_tool(
                    "init_session", {"backend": "threads", "n_threads": 1}
                )
            )
            session_id = str(opened["context"]["session_id"])
            try:
                direct = _payload(
                    await client.call_tool("session_status", {"session_id": session_id})
                )
                seq = _payload(
                    await client.call_tool(
                        "execute_sequence",
                        {
                            "calls": [
                                {"tool": "session_status", "args": {"session_id": session_id}}
                            ],
                            "steps": 1,
                        },
                    )
                )
                return direct, seq
            finally:
                await client.call_tool("close", {"session_id": session_id})

    direct, seq = _run(scenario)
    assert seq["steps"] == 1
    assert seq["calls_per_step"] == 1
    assert len(seq["results"]) == 1 and len(seq["results"][0]) == 1
    assert _semantic(seq["results"][0][0]) == _semantic(direct)


def test_execute_sequence_resolves_prev_reference() -> None:
    """``$prev[0].context.session_id`` 把 init_session 的会话 id 喂给下一步。"""

    async def scenario() -> tuple[dict, list[str]]:
        async with Client(build_server()) as client:
            seq = _payload(
                await client.call_tool(
                    "execute_sequence",
                    {
                        "calls": [
                            {"tool": "init_session", "args": {"backend": "threads"}},
                            {
                                "tool": "session_status",
                                "args": {"session_id": "$prev[0].context.session_id"},
                            },
                        ],
                        "steps": 1,
                    },
                )
            )
            ids = [
                str(row[0]["context"]["session_id"]) for row in seq.get("results", [])
            ]
            for session_id in ids:
                await client.call_tool("close", {"session_id": session_id})
            return seq, ids

    seq, ids = _run(scenario)
    first, second = seq["results"][0]
    assert ids == [str(first["context"]["session_id"])]
    assert second["quantity"] == "session_status"
    assert second["context"]["session_id"] == first["context"]["session_id"]
    assert not second.get("error")


def test_execute_sequence_shares_session_id_and_multiple_steps() -> None:
    """顶层 ``session_id`` 自动注入子调用；``steps=N`` 重复执行 N 次且引用按步重置。"""

    async def scenario() -> tuple[dict, list[str]]:
        async with Client(build_server()) as client:
            opened = _payload(
                await client.call_tool(
                    "init_session", {"backend": "threads", "n_threads": 1}
                )
            )
            session_id = str(opened["context"]["session_id"])
            try:
                seq = _payload(
                    await client.call_tool(
                        "execute_sequence",
                        {
                            "session_id": session_id,
                            "calls": [{"tool": "session_status", "args": {}}],
                            "steps": 5,
                        },
                    )
                )
                return seq, [session_id]
            finally:
                await client.call_tool("close", {"session_id": session_id})

    seq, ids = _run(scenario)
    assert seq["steps"] == 5
    assert seq["calls_per_step"] == 1
    assert len(seq["results"]) == 5
    reference = _semantic(seq["results"][0][0])
    for row in seq["results"]:
        assert len(row) == 1
        assert _semantic(row[0]) == reference
        assert row[0]["context"]["session_id"] == ids[0]


def test_execute_sequence_rejects_unknown_tool() -> None:
    """未知 tool 名回同构 ``error`` 段（``unknown_tool`` + step/call 定位）。"""

    async def scenario() -> dict:
        async with Client(build_server()) as client:
            return _payload(
                await client.call_tool(
                    "execute_sequence",
                    {"calls": [{"tool": "no_such_tool", "args": {}}], "steps": 1},
                )
            )

    payload = _run(scenario)
    assert payload["error"]["code"] == "unknown_tool"
    assert payload["step"] == 0
    assert payload["call"] == 0
    assert "no_such_tool" in payload["error"]["message"]


def test_execute_sequence_reports_bad_reference_with_location() -> None:
    """引用越界/字段不存在回 ``bad_reference``，并带 failure 定位。"""

    async def scenario() -> dict:
        async with Client(build_server()) as client:
            return _payload(
                await client.call_tool(
                    "execute_sequence",
                    {
                        "calls": [
                            {"tool": "list_sessions", "args": {}},
                            {"tool": "session_status", "args": {"session_id": "$prev[0].nope"}},
                        ],
                        "steps": 1,
                    },
                )
            )

    payload = _run(scenario)
    assert payload["error"]["code"] == "bad_reference"
    assert "nope" in payload["error"]["message"]


def test_execute_sequence_batch_not_slower_than_sequential() -> None:
    """往返开销冒烟：批量 10 次 vs 逐步 10 次（PoC 只记录，不强制加速）。"""

    async def scenario() -> tuple[float, float]:
        async with Client(build_server()) as client:
            opened = _payload(
                await client.call_tool(
                    "init_session", {"backend": "threads", "n_threads": 1}
                )
            )
            session_id = str(opened["context"]["session_id"])
            try:
                start = time.perf_counter()
                for _ in range(10):
                    await client.call_tool(
                        "session_status", {"session_id": session_id}
                    )
                sequential = time.perf_counter() - start

                start = time.perf_counter()
                await client.call_tool(
                    "execute_sequence",
                    {
                        "session_id": session_id,
                        "calls": [{"tool": "session_status", "args": {}}] * 10,
                        "steps": 1,
                    },
                )
                batch = time.perf_counter() - start
                return sequential, batch
            finally:
                await client.call_tool("close", {"session_id": session_id})

    sequential, batch = _run(scenario)
    print(f"Sequential: {sequential:.3f}s, Batch: {batch:.3f}s")
    assert sequential > 0.0 and batch > 0.0
