"""MCP 工具面渐进式披露的组元数据与会话可见性查询（ADR-0057）。

85 个 tool 分 8 组（组名 → 中文描述）。默认只暴露 ``core``（14 个会话管理与分配）+ 始终可见的
导航 tool ``select_tool_group``：注册时每个 tool 打 ``tags={组名}``，server 全局 ``disable`` 非 core
组；``select_tool_group`` 用 fastmcp 的 per-session ``ctx.enable_components`` 解锁。可见性状态
本体在 fastmcp 里（本模块不持任何 enabled 集合），本模块只留组描述 + 按会话反推组状态。

**不 import ``fastmcp``**：``ctx`` 由调用方（tool）传入，``fastmcp.Context`` 只在注册期经
:func:`adm.mcp._tools_navigation.bind_context` 注入。
"""

from __future__ import annotations

from collections import Counter
from typing import Any

#: 组名 → 中文描述（导航 tool 返回给 agent）。
GROUPS: dict[str, str] = {
    "core": "会话管理与缓冲区分配（默认启用）",
    "expression": "算符表达式编辑（会话状态）",
    "mod": "admmod 持久化：保存/加载/列举个人 mod 包",
    "prep": "setup 前备料：赝势/k 网格/平面波/能带/核势/对称性",
    "kernel": (
        "热点核原语：本征求解/波函数/势/力/应力/投影/谱求和/网格求积与插值/球格点构造/"
        "盒格点 FFT·NUFFT·盒↔全局耦合"
    ),
    "scf": "非热点 SCF 数值原语：占据/密度/能量/混合/初始化/势组合/收敛阈值调度/密度残差能量",
    "data": "数据平面：检查与写回驻留场",
    "validation": "性能报告与数值验证：SCF 收敛/力/应力有限差分",
}

#: SCF 阶段 → 需要的组（agent 可按阶段一次性解锁）。
STAGES: dict[str, list[str]] = {
    "prep": ["prep"],
    "setup": ["core"],
    "init": ["core", "prep"],
    "scf_loop": ["core", "kernel", "scf"],
    "post": ["core", "kernel", "validation"],
    "full": [
        "core",
        "expression",
        "mod",
        "prep",
        "kernel",
        "scf",
        "data",
        "validation",
    ],
}


async def enable_stage(ctx: Any, stage: str) -> dict:
    """按 SCF 阶段解锁 tool 组。"""
    if stage not in STAGES:
        return {
            "error": {
                "code": "unknown_stage",
                "message": f"未知阶段：{stage}；可用：{list(STAGES)}",
            }
        }
    groups = STAGES[stage]
    await ctx.enable_components(tags=set(groups))
    return {
        "stage": stage,
        "enabled_groups": groups,
        "available": await group_status(ctx),
    }


def _spec_members() -> tuple[dict[str, set[str]], Counter]:
    """``_SPEC`` 的组 → tool 名集合 + 每组 tool 数（tool 注册清单的唯一来源）。"""
    from .server import _SPEC

    members: dict[str, set[str]] = {name: set() for name in GROUPS}
    counts: Counter = Counter()
    for tool_name, entry in _SPEC.items():
        group = str(entry[3])
        counts[group] += 1
        if group in members:
            members[group].add(tool_name)
    return members, counts


async def group_status(ctx: Any) -> list[dict]:
    """本会话里所有组的状态（组名/描述/是否已启用/组内 tool 数）。

    fastmcp 的 visibility 是 per-session 状态：用 ``await ctx.fastmcp.list_tools()``（当前会话
    可见的 tool）反推——组内 tool 全部可见即该组已启用。
    """
    members, counts = _spec_members()
    visible = {tool.name for tool in await ctx.fastmcp.list_tools()}
    return [
        {
            "name": name,
            "description": description,
            "enabled": bool(members[name]) and members[name] <= visible,
            "tool_count": int(counts.get(name, 0)),
        }
        for name, description in GROUPS.items()
    ]
