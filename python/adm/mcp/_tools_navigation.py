"""MCP 导航 tool：``select_tool_group``（始终可见，不在任何组；ADR-0057）。

- 无参：返回 8 个组的状态（组名/描述/是否已启用/组内 tool 数）。
- 传 ``groups``：用 fastmcp 的 per-session visibility 解锁指定组（自动发
  ``ToolListChangedNotification``，不需手动 notify），返回新状态。
- 未知组名：不改变可见性，返回 ``error`` 段（不崩溃）。

模块**运行期不 import ``fastmcp``**（与 ``adm.mcp`` 其余 tool 模块同一口径）：``Context`` 类型在
注册时由 :func:`bind_context` 注入模块全局名，供 fastmcp 的 ``typing.get_type_hints`` 解析做注入。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from . import _visibility

if TYPE_CHECKING:
    from fastmcp import Context

__all__ = ["bind_context", "select_tool_group"]


def bind_context(context_type: Any) -> None:
    """把 fastmcp 的 ``Context`` 类型注入模块全局名（使 ``ctx`` 注解可被解析注入）。"""
    globals()["Context"] = context_type


async def select_tool_group(groups: list[str] | None = None, ctx: Context | None = None) -> dict:
    """列出可用 tool 组，或启用指定组解锁其 tool（渐进式披露）。

    Args
        groups: 要启用的组名列表；``None`` = 只查询状态，不改变本会话可见的 tool 面。
    """
    unknown = sorted({str(group) for group in groups or () if group not in _visibility.GROUPS})
    if unknown:
        known = ", ".join(_visibility.GROUPS)
        return {
            "error": {
                "code": "unknown_group",
                "message": f"未知组名：{', '.join(unknown)}；可用组：{known}",
            },
            "available": await _visibility.group_status(ctx),
        }
    if groups:
        await ctx.enable_components(tags=set(groups))
        return {"enabled": sorted(set(groups)), "available": await _visibility.group_status(ctx)}
    return {"available": await _visibility.group_status(ctx)}
