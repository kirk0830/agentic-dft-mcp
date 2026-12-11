"""会话侧计量钩子：算符项 act 的次数/耗时（ADR-0046 D5「性能理智面」；wave-9/20d）。

**为什么在 session 侧**：逐项 act 的真实耗时只有求值点知道（:func:`adm.session._expression.compose_hpsi`
的组求值、结构化项的 server 侧对角乘、GPU 的对角乘）。本模块只提供**便宜的钩子**：

- 计量对象挂在 :class:`adm.session._expression.OperatorExpression` 的 ``_meter`` 上（三轨的
  ``__init__`` 都构造该对象 ⇒ 零改动接入；没有该对象的轻量宿主一律静默跳过，**永不因计量失败**）。
- 常开但廉价：每次 act 只做几次 ``perf_counter()`` 与字典自增，无分配、无环形数组拷贝；
  **禁引入观测者效应**（ADR-0046 D5 钉死：不跑合成 benchmark 循环）。
- 容量有界：逐项累计表按项名（项名数由表达式长度决定，天然有界），最近 act 历史是
  ``deque(maxlen=ITEM_HISTORY)``。``clean`` 走 :func:`clear_meter` 清零（MCP 层报告同时清零自己的环）。

**数值归因口径**（报告里逐项标注，不假装精确）：内置项按**加法组**求值（三势共享一次 FFT 往返、
重复动能项一次乘），故组内每个项都记同一个组耗时并标 ``share="group"``（组内求和会重复计，
排名请看 ``acts`` 与组标签）；结构化项与自定义项是独占耗时，标 ``share="structured"`` /
``"export"`` / ``"validate"``。诚实的计量优于好看的数字。
"""

from __future__ import annotations

from collections import deque
from time import perf_counter

#: 逐项累计表之外保留的最近 act 条数（有界；schema §10 写明容量）。
ITEM_HISTORY = 64


def new_meter() -> dict:
    """一份空计量表（挂在 ``OperatorExpression._meter``）。"""
    return {
        "acts": 0,
        "act_ms": 0.0,
        "structured_acts": 0,
        "structured_ms": 0.0,
        "items": {},
        "history": deque(maxlen=ITEM_HISTORY),
    }


def meter_of(session: object) -> dict | None:
    """session → 它的表达式计量表；没有表达式状态的对象返回 ``None``（钩子全部静默）。"""
    meter = getattr(getattr(session, "_expression", None), "_meter", None)
    return meter if isinstance(meter, dict) else None


def clear_meter(session: object) -> None:
    """清零（``clean`` 的语义：计量随驻留资源一起丢，物理态不受影响）。"""
    meter = meter_of(session)
    if meter is None:
        return
    meter["acts"] = 0
    meter["act_ms"] = 0.0
    meter["structured_acts"] = 0
    meter["structured_ms"] = 0.0
    meter["items"].clear()
    meter["history"].clear()


def _item_record(meter: dict, name: str, kind: str = "") -> dict:
    key = str(name)
    record = meter["items"].get(key)
    if record is None:
        record = {"name": key, "kind": str(kind), "acts": 0, "ms": 0.0, "structured": False, "share": ""}
        meter["items"][key] = record
    elif kind and not record["kind"]:
        record["kind"] = str(kind)
    return record


def note_act(
    session: object,
    ms: float,
    items: object = (),
    *,
    structured: bool = False,
    structured_items: object = (),
) -> None:
    """记一次 act：总耗时 + 每项调用数（``items`` = ``(项名, kind)`` 序列）。

    ``structured=True`` 时只有 ``structured_items`` 里的项名被标成结构快路径项（同一 act 里的
    内置组项仍算参考组合路径——否则报告会把 kinetic/vloc/… 也列进 ``structured.items``）。
    """
    meter = meter_of(session)
    if meter is None:
        return
    elapsed = float(ms)
    declared = {str(name) for name in structured_items}
    meter["acts"] += 1
    meter["act_ms"] += elapsed
    if structured:
        meter["structured_acts"] += 1
        meter["structured_ms"] += elapsed
    for entry in items:
        name, kind = entry
        record = _item_record(meter, str(name), str(kind))
        record["acts"] += 1
        if structured and str(name) in declared:
            record["structured"] = True
    meter["history"].append(
        {
            "act": int(meter["acts"]),
            "ms": round(elapsed, 4),
            "path": "structured" if structured else "reference",
        }
    )


def note_item_ms(session: object, name: str, ms: float, share: str = "exclusive") -> None:
    """给某记录一项耗时；``share`` 说明归因口径（``group`` 组内共享 / ``structured`` 独占 / …）。"""
    meter = meter_of(session)
    if meter is None:
        return
    record = _item_record(meter, str(name))
    record["ms"] += float(ms)
    record["share"] = str(share)


def stopwatch(session: object) -> tuple:
    """组计时器 ``(begin, end)``：``begin(names)`` 记起点，``end()`` 把耗时归到这些项（组共享）。"""
    meter = meter_of(session)
    state: dict = {"start": None, "names": ()}

    def begin(names: object = ()) -> None:
        if meter is None:
            return
        state["start"] = perf_counter()
        state["names"] = tuple(str(name) for name in names)

    def end() -> None:
        if meter is None or state["start"] is None:
            return
        elapsed = (perf_counter() - state["start"]) * 1000.0
        for name in state["names"]:
            note_item_ms(session, name, elapsed, share="group")
        state["start"] = None

    return begin, end


def snapshot(session: object) -> dict:
    """计量视图（JSON 友好；无计量宿主返回零值，报告不因轨而异形）。"""
    meter = meter_of(session)
    if meter is None:
        return {
            "acts": 0,
            "act_ms": 0.0,
            "mean_act_ms": 0.0,
            "structured_acts": 0,
            "structured_ms": 0.0,
            "items": [],
            "history": [],
        }
    acts = int(meter["acts"])
    total = float(meter["act_ms"])
    return {
        "acts": acts,
        "act_ms": round(total, 4),
        "mean_act_ms": round(total / acts, 4) if acts else 0.0,
        "structured_acts": int(meter["structured_acts"]),
        "structured_ms": round(float(meter["structured_ms"]), 4),
        "items": [dict(record) for record in meter["items"].values()],
        "history": [dict(record) for record in meter["history"]],
    }


__all__ = [
    "ITEM_HISTORY",
    "clear_meter",
    "meter_of",
    "new_meter",
    "note_act",
    "note_item_ms",
    "snapshot",
    "stopwatch",
]
