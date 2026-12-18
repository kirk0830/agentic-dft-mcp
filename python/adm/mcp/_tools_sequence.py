"""MCP tool：批量执行 tool 调用序列（录制-重放 PoC）。

Agent 已知调用顺序时，一次 ``execute_sequence`` 传回 call list，server 在进程内逐条复用
``_SPEC`` 里已注册的 tool 实现（即 ``@wired`` 原语），减少 MCP/RPC 往返。本 tool 只做调度与
引用解析，**禁**任何数值运算；每条子调用的返回仍是原 tool 的自描述 metadata。
"""

from __future__ import annotations

import inspect
from typing import Any

from ._sequence import resolve_references
from ._wiring import tool_error

__all__ = ["execute_sequence"]


def _spec() -> dict[str, tuple[Any, Any, tuple[str, ...], str]]:
    """延迟 import ``_SPEC``（避免 server ↔ tool 模块循环 import）。"""
    from .server import _SPEC

    return _SPEC


async def execute_sequence(
    session_id: str = "",
    calls: list[dict[str, Any]] | None = None,
    steps: int = 1,
) -> dict:
    """批量执行 tool 调用序列（录制-重放），减少往返开销。

    Args
        session_id: 会话 ID（所有未显式给 ``session_id`` 的子调用共享它）。
        calls: 调用列表，每项 ``{"tool": "tool_name", "args": {...}}``；args 里可用
            ``$prev[i].field``（支持 ``$prev[i].a.b`` 嵌套路径）引用同一步序列里第 i 条
            调用返回值的该字段（整份返回用 ``$prev[i]``），逗号分隔多个引用拼成 list。
        steps: 重复执行次数（默认 1 = 执行一次序列）；每次重复内引用只指本次重复的前序结果。

    Returns
        ``{"steps": int, "calls_per_step": int, "results": [[step1_result, ...], ...]}``；
        子调用失败（未知 tool / 引用解析错 / 执行异常）时回同构 ``error`` 段，并带
        ``step`` / ``call`` 定位（执行异常另带 ``partial_results``）。
    """
    if calls is None:
        return tool_error(
            "execute_sequence",
            "bad_argument",
            "calls 必填：调用列表，每项 {\"tool\": \"tool_name\", \"args\": {...}}",
            session_id=session_id,
            actions=("session_status", "inspect_field"),
        )
    if int(steps) < 1:
        return tool_error(
            "execute_sequence",
            "bad_argument",
            f"steps 必须 >= 1，收到 {steps}",
            session_id=session_id,
            actions=("session_status", "inspect_field"),
        )

    spec = _spec()
    all_results: list[list[Any]] = []
    for step_idx in range(int(steps)):
        step_results: list[Any] = []
        for call_idx, call in enumerate(calls):
            tool_name = str(call.get("tool", ""))
            raw_args = call.get("args") or {}
            try:
                resolved_args = resolve_references(dict(raw_args), step_results)
            except ValueError as error:
                record = tool_error(
                    "execute_sequence",
                    "bad_reference",
                    str(error),
                    session_id=session_id,
                    actions=("session_status", "inspect_field"),
                )
                record.update({"step": step_idx, "call": call_idx})
                return record
            if "session_id" not in resolved_args and session_id:
                resolved_args["session_id"] = session_id
            if tool_name not in spec:
                record = tool_error(
                    "execute_sequence",
                    "unknown_tool",
                    f"Unknown tool: {tool_name}",
                    session_id=session_id,
                    actions=("session_status", "inspect_field"),
                )
                record.update({"step": step_idx, "call": call_idx})
                return record
            fn = spec[tool_name][0]
            try:
                result = fn(**resolved_args)
                if inspect.isawaitable(result):
                    result = await result
            except Exception as error:  # noqa: BLE001 统一翻成同构 error 段
                record = tool_error(
                    "execute_sequence",
                    "execution_error",
                    f"{type(error).__name__}: {error}",
                    session_id=session_id,
                    actions=("session_status", "inspect_field"),
                )
                record.update(
                    {"step": step_idx, "call": call_idx, "partial_results": all_results}
                )
                return record
            step_results.append(result)
        all_results.append(step_results)

    return {
        "steps": int(steps),
        "calls_per_step": len(calls),
        "results": all_results,
    }
