"""MCP tool 族：算符表达式（1 个）——``edit_operator_expression``（ADR-0046 D2，wave-9/20b）。

算符表达式（``H = K + Vloc + Vh + Vxc + KB``，只加号）是**会话状态数据**：本 tool 只做入参解析 +
metadata 打包，项校验/惰性语义/act 路径全在 :class:`adm.session.Session` 的原语里（ADR-0042 D2 薄
包装纪律）。编辑**不产生数值**：表达式视图与数值结果都从会话状态读，大数组仍只走句柄
（本 tool 返回的全是小标量/小记录，``data`` 内联）。

**结构快路径的 table 解析**（wave-9/20d，ADR-0046 D5）：``contract`` 里带
``structure="g_diagonal"`` 时，``contract["table"]`` 是对角表的**引用**（会话槽句柄 / 备料句柄 /
内联数值）。本 tool 把它解析成 numpy 存进会话槽（``materialise`` → ``buf://`` 句柄，供 agent 复核），
并把同一份数组交给原语（表驻留会话内存，不进 JSON metadata）——server 侧据此**单轮**执行该项，
无 awaiting、无 client 往返。

视图（项名/kind/顺序/契约/是否默认/act 路径）也折叠进 ``session_status`` 的 ``expression`` 段——
agent 每轮读一次状态即可知道当前算符和，不必为"看一眼"再调本 tool。
"""

from __future__ import annotations

from adm.session import Session

from ._registry import default_registry
from ._values import resolve_array
from ._wiring import materialise, tool_meta, wired

__all__ = ["edit_operator_expression"]


def _resolve_table(session_id: str, name: str | None, contract: object) -> tuple[object, object]:
    """``contract["table"]`` 引用 → ``(ndarray, 合同副本)``；非结构项原样返回 ``(None, contract)``。

    解析后的表存进会话槽（``<项名>.table``）并把合同里的引用换成句柄：metadata 里是 ``buf://``
    字符串，数组本体只交原语（禁把大数组塞进 JSON）。
    """
    if not isinstance(contract, dict) or not str(contract.get("structure") or "").strip():
        return None, contract
    declared = dict(contract)
    values = resolve_array(declared.get("table"), session_id)
    declared["table"] = materialise(session_id, f"{str(name)}.table", values)
    return values, declared


@wired
def edit_operator_expression(
    session_id: str,
    op: str = "reset",
    name: str | None = None,
    kind: str | None = None,
    contract: dict | None = None,
    strategy: str | None = None,
) -> dict:
    """见 ``adm.session.Session.edit_operator_expression``。

    ``kind="custom"`` 必须带 ``contract``（wave-9/20c）：``inputs``（驻留操作数名 + ``psi``）/
    ``output``（``shape``/``dtype``/``units``/``layout``）/ 可选 ``physical_description``。契约只
    存元数据，**代码永不进 server**——agent 在客户端自己算贡献，经 ``hpsi(custom_contribution=...)``
    提交（两轮协议第二段）。

    加 ``structure="g_diagonal"`` 即声明**结构快路径**（wave-9/20d）：``table`` 给对角表（会话槽
    句柄 / 内联一维数组，长度 = ``ng_w(ik)``），该项由 server 侧单轮执行（``table(G)·ψ``；GPU 轨
    在 device 上乘）——无操作数导出、无贡献回传。

    ``strategy``（op='add'，内置 kind 可选）：合法值 = 该项契约的 ``strategies`` 词表；省略 ⇒
    固定成文 ``canonical``（非启发式）；未知策略 / 当前会话轨不支持在 add 边界显式报错。
    """
    session = default_registry().get(session_id)
    table, declared = _resolve_table(session_id, name, contract)
    view = session.edit_operator_expression(
        str(op), name=name, kind=kind, contract=declared, table=table, strategy=strategy
    )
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
