"""MCP 层：自定义项两轮协议的电平接线（ADR-0046 D4；wave-9/20c）。

本模块只做三件事，**无物理、无公式**（ADR-0042 D2 薄包装纪律）：

1. **找自定义项**：从 ``session.expression_view()`` 的 ``items`` 里筛 ``kind="custom"`` 的记录
   （项序 = act 的累加序；契约/操作数/格式全在记录里，单一来源是
   :mod:`adm.session._expression_custom`）。
2. **phase 1 导出操作数**：按每项 ``contract.inputs`` 声明，把驻留场当前值经 20a
   :mod:`adm.bulk_transport` 导出（shm 首选 / socket 退路），回 transport 描述符给 agent；
   操作数取值复用 :func:`adm.session._expression_custom.operand_value`（与 act 读同一条路）。
3. **phase 2 解析贡献**：``custom_contribution={项名: 句柄/内联/shm 载荷}`` → numpy（shm 载荷
   attach→拷出→立即 unlink），再交回 session 做契约校验与左结合累加（校验/累加的**唯一**实现
   在 session 侧，本层不重复判断）。

**为什么不在 session 层做导出**：``adm.session`` 不依赖 ``adm.mcp``（句柄/槽表/transport 都是
MCP 数据平面的概念），故两轮协议的"传输"半段在这里，"声明 + 校验 + 数值"半段在 session。
"""

from __future__ import annotations

from collections.abc import Mapping
from time import perf_counter
from typing import TYPE_CHECKING

import numpy as np

from adm import bulk_transport
from adm.session._expression_custom import (
    APPLIED,
    AWAITING,
    CUSTOM_KIND,
    CUSTOM_OPERANDS,
    CUSTOM_OUTPUT_DTYPE,
    FLOAT_ORDER_NOTE,
    OPERAND_EXPORT_NOTE,
    STRUCTURED,
    ContractViolation,
    operand_value,
)

from ._performance import meter_for
from ._values import resolve_array, transport_payload

if TYPE_CHECKING:
    from collections.abc import Sequence

__all__ = [
    "applied_block",
    "awaiting_block",
    "custom_items",
    "export_operands",
    "pending_of",
    "resolve_contributions",
    "structured_block",
    "structured_items",
]


def custom_items(session: object) -> list[dict[str, object]]:
    """表达式里走**两轮协议**的自定义项记录（按项序；结构项不在其中，它们 server 侧单轮执行）。"""
    view = session.expression_view()
    return [
        dict(item)
        for item in view.get("items", ())
        if str(item.get("kind")) == CUSTOM_KIND and not item.get("structure")
    ]


def structured_items(session: object) -> list[dict[str, object]]:
    """表达式里**结构快路径**项记录（按项序；``structure`` 声明 + 表指纹）。"""
    view = session.expression_view()
    return [
        dict(item)
        for item in view.get("items", ())
        if str(item.get("kind")) == CUSTOM_KIND and item.get("structure")
    ]


def structured_block(items: Sequence[Mapping[str, object]]) -> dict[str, object]:
    """结构快路径项的 metadata 块（单轮：``status="structured_fast_path"``，无 pending）。"""
    return {
        "status": STRUCTURED,
        "items": [
            {
                "name": str(item["name"]),
                "order": int(item.get("order", 0)),
                "structure": str(item.get("structure")),
                "act": str(item.get("act")),
                "table": dict((item.get("contract") or {}).get("table") or {}),
            }
            for item in items
        ],
        "pending": None,
        "note": (
            "结构声明是数据不是代码：server 侧单轮执行（table(G)·ψ 对角乘），"
            "无操作数导出、无贡献回传；GPU 轨在 device 上乘。要两轮 client 环请去掉 structure"
        ),
        "float_order": FLOAT_ORDER_NOTE,
    }


def pending_of(session: object) -> dict[str, object] | None:
    """当前 pending act 的 JSON 视图（无 pending 即 ``None``；单一来源在 session 侧）。"""
    return session.expression_view().get("pending")


def export_operands(
    session: object,
    session_id: str,
    ik: int,
    items: Sequence[Mapping[str, object]],
    coefficients: object = None,
) -> list[dict[str, object]]:
    """phase 1：逐项导出 ``contract.inputs`` 声明的操作数，回每项的描述符块。

    段名 = ``custom<表达式序号>-<操作数名>``（与 agent 起的项名无关，故任意项名都不破命名约束；
    同一 ``(session, field)`` 重复 export 原地覆盖，旧 view 须重取）。导出值一律是**当前驻留值**
    的副本（shm 写入），agent attach 后只读。

    导出耗时与字节数记进性能计量（``custom_rounds`` 的 ``phase1_export_ms`` + ``transport`` 账）。
    """
    begin = perf_counter()
    exported: list[dict[str, object]] = []
    for item in items:
        contract = item.get("contract") or {}
        order = int(item.get("order", 0))
        operands: dict[str, object] = {}
        for operand in contract.get("inputs", ()):
            name = str(operand)
            values = operand_value(session, name, int(ik), coefficients)
            record = bulk_transport.export(
                values, session_id=str(session_id), field=f"custom{order}-{name}"
            )
            spec = CUSTOM_OPERANDS[name]
            record["operand"] = name
            record["units"] = str(spec["units"])
            record["description"] = str(spec["description"])
            if spec.get("species"):
                record["block_offsets"] = [
                    int(value) for value in session.kb_c_block_offsets()
                ]
            operands[name] = record
            meter_for(str(session_id)).note_transport(
                "export", str(record.get("kind")), int(record.get("nbytes", 0)), "hpsi.custom_export"
            )
        exported.append(
            {
                "name": str(item["name"]),
                "order": order,
                "kind": CUSTOM_KIND,
                "format": dict(item.get("format") or {}),
                "contract": dict(contract),
                "operands": operands,
            }
        )
    meter_for(str(session_id)).round_phase1(
        int(ik), [str(item["name"]) for item in items], (perf_counter() - begin) * 1000.0
    )
    return exported


def awaiting_block(
    session: object,
    session_id: str,
    ik: int,
    items: Sequence[Mapping[str, object]],
    coefficients: object = None,
) -> dict[str, object]:
    """phase 1 的 metadata 块：``status`` + 操作数描述符 + pending 视图 + 浮点口径。"""
    return {
        "status": AWAITING,
        "ik": int(ik),
        "items": export_operands(session, session_id, int(ik), items, coefficients),
        "pending": pending_of(session),
        "float_order": FLOAT_ORDER_NOTE,
        "operand_note": OPERAND_EXPORT_NOTE,
    }


def applied_block(
    ik: int,
    items: Sequence[Mapping[str, object]],
    resolved: Mapping[str, object],
) -> dict[str, object]:
    """phase 2 的 metadata 块：已累加的项序 + 各贡献 shape/dtype/nbytes + 浮点口径。"""
    contributions: list[dict[str, object]] = []
    for item in items:
        name = str(item["name"])
        array = np.asarray(resolved[name])
        contributions.append(
            {
                "name": name,
                "shape": [int(value) for value in array.shape],
                "dtype": array.dtype.name,
                "nbytes": int(array.nbytes),
            }
        )
    return {
        "status": APPLIED,
        "ik": int(ik),
        "item_order": [str(item["name"]) for item in items],
        "contributions": contributions,
        "pending": None,
        "float_order": FLOAT_ORDER_NOTE,
    }


def resolve_contributions(
    contributions: object,
    session_id: str,
    shape: Sequence[int],
) -> dict[str, object]:
    """``custom_contribution`` 入参 → numpy：会话槽句柄 / 内联载荷 / shm 载荷三种形。

    socket 载荷（异步收发）在这里**显式拒绝**：贡献必须随提交那一刻到达（两轮协议的第二段是
    同步 act），异步通道与本语义不相容。dtype 声明不是 ``complex128`` 的 shm 载荷同样显式报错
    （同构 ``contract_violation``，不静默转换）。形状/项名校验交给 session 侧
    （:func:`adm.session._expression_custom.validate_contributions`），本层只做搬运。
    """
    if not isinstance(contributions, Mapping):
        raise ContractViolation(
            "custom_contribution 需要 {项名: 句柄或内联/shm 载荷}；"
            f"收到 {type(contributions).__name__}"
        )
    resolved: dict[str, object] = {}
    for key, value in contributions.items():
        name = str(key)
        payload = transport_payload(value) if isinstance(value, dict) else None
        if payload is None:
            resolved[name] = resolve_array(value, session_id)
            continue
        kind, record = payload
        if kind != "shm":
            raise bulk_transport.TransportError(
                bulk_transport.BAD_KIND,
                f"自定义项 {name!r} 的贡献不能用 socket 载荷提交：phase 2 是同步 act，"
                "贡献须随本次调用到达（用 adm.bulk_transport.import_payload(...) 的 shm 载荷、"
                "会话槽句柄或内联 {real, imag}）",
            )
        declared = record.get("dtype")
        if declared is not None and np.dtype(str(declared)) != np.dtype(CUSTOM_OUTPUT_DTYPE):
            raise ContractViolation(
                f"自定义项 {name!r} 的贡献 shm 载荷 dtype={np.dtype(str(declared)).name!r}，"
                f"契约声明 {CUSTOM_OUTPUT_DTYPE!r}（不静默转换）"
            )
        dims = record.get("shape")
        resolved[name] = bulk_transport.consume_import(
            record.get(bulk_transport.SHM_KEY),
            shape if dims is None else dims,
            CUSTOM_OUTPUT_DTYPE,
        )
        meter_for(str(session_id)).note_transport(
            "import", "shm", int(np.asarray(resolved[name]).nbytes), "hpsi.custom_contribution"
        )
    return resolved
