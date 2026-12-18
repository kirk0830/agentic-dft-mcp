"""自定义 middleware：tool 调用统计（补充 fastmcp 内置 LoggingMiddleware）。

ADR-0057 后续（Wave C）：fastmcp 自带 ``LoggingMiddleware`` / ``TimingMiddleware`` 负责日志与
耗时；本模块只补一份进程内聚合统计（每个 tool 的调用次数 / 平均耗时 / 最大耗时），供测试与
诊断查询（``get_tool_stats``）。不改变任何 tool 的返回值。
"""

from __future__ import annotations

import time
from collections import Counter
from typing import Any

from fastmcp.server.middleware.middleware import CallNext, Middleware, MiddlewareContext

_CALL_COUNTS: Counter = Counter()
_CALL_DURATIONS: dict[str, list[float]] = {}


class ToolStatsMiddleware(Middleware):
    """记录每个 tool 的调用次数和耗时分布。"""

    async def on_call_tool(
        self, context: MiddlewareContext, call_next: CallNext
    ) -> Any:
        tool_name = (
            context.message.name if hasattr(context.message, "name") else "unknown"
        )
        start = time.perf_counter()
        try:
            result = await call_next(context)
            return result
        finally:
            duration = time.perf_counter() - start
            _CALL_COUNTS[tool_name] += 1
            _CALL_DURATIONS.setdefault(tool_name, []).append(duration)


def get_tool_stats() -> dict[str, dict]:
    """返回 tool 调用统计（测试/诊断用）。"""
    return {
        name: {
            "count": _CALL_COUNTS[name],
            "avg_ms": round(sum(durs) / len(durs) * 1000, 2) if durs else 0,
            "max_ms": round(max(durs) * 1000, 2) if durs else 0,
        }
        for name, durs in _CALL_DURATIONS.items()
    }


def clear_tool_stats() -> None:
    """清空统计（测试用）。"""
    _CALL_COUNTS.clear()
    _CALL_DURATIONS.clear()
