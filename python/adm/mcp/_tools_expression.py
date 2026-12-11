"""MCP tool 族：算符表达式（1 个）——``edit_operator_expression``（ADR-0046 D2，wave-9/20b）。

算符表达式（``H = K + Vloc + Vh + Vxc + KB``，只加号）是**会话状态数据**：本 tool 只做入参解析 +
metadata 打包，项校验/惰性语义/act 路径全在 :class:`adm.session.Session` 的原语里（ADR-0042 D2 薄
包装纪律）。编辑**不产生数值**：表达式视图与数值结果都从会话状态读，大数组仍只走句柄
（本 tool 返回的全是小标量/小记录，``data`` 内联）。

视图（项名/kind/顺序/契约/是否默认/act 路径）也折叠进 ``session_status`` 的 ``expression`` 段——
agent 每轮读一次状态即可知道当前算符和，不必为"看一眼"再调本 tool。
"""

from __future__ import annotations

from adm.session import Session

from ._registry import default_registry
from ._wiring import tool_meta, wired

__all__ = ["edit_operator_expression"]


@wired
def edit_operator_expression(
    session_id: str,
    op: str = "reset",
    name: str | None = None,
    kind: str | None = None,
) -> dict:
    """见 ``adm.session.Session.edit_operator_expression``。"""
    session = default_registry().get(session_id)
    view = session.edit_operator_expression(str(op), name=name, kind=kind)
    return tool_meta(
        "edit_operator_expression",
        Session.edit_operator_expression,
        session,
        session_id,
        quantity="operator_expression",
        units="",
        symbol="H",
        values=view,
        actions=("hpsi", "session_status"),
    )
