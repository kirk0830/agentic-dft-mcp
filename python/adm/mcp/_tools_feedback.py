"""Agent 反馈 tool：报告缺失能力或建议（ADR-0057 后续）。"""

from __future__ import annotations

from typing import Any

from ._wiring import wired

_FEEDBACK_LOG: list[dict] = []


@wired
async def submit_feedback(
    category: str,
    description: str,
    context: dict[str, Any] | None = None,
) -> dict:
    """提交反馈（缺失能力/建议/问题）。

    Args:
        category: 反馈类别（missing_tool / bug / suggestion / other）
        description: 详细描述
        context: 可选上下文（当前 session_id / tool 名等）
    """
    entry = {
        "category": category,
        "description": description,
        "context": context or {},
    }
    _FEEDBACK_LOG.append(entry)
    return {
        "status": "received",
        "feedback_id": len(_FEEDBACK_LOG),
        "message": "反馈已记录",
    }
