"""性能理智面（ADR-0046 D5；wave-9/20d）：``cost`` 计时 + 会话计量 + ``performance_report`` 数据。

**三条硬口径**（卡内契约）：

1. **每回传带 ``cost``**（零新 tool）：:func:`start_cost` / :func:`finish_cost` 由
   :func:`adm.mcp._wiring.wired` 装配层调用，成功与失败回传都带 ``cost.wall_ms``。计时常开但廉价
   （一次 ``perf_counter`` + 一次字典自增）。GPU 轨在边界显式 ``deviceSynchronize`` 并另报
   ``device_ms``（CUDA event）——**禁裸墙钟低估异步核**。
2. **计量不可伪造**：调用数/耗时由本模块在 tool 边界与 session 求值点（:mod:`adm.session._metering`）
   记录，agent 无法写入；报告只读（唯一例外是 ``reset`` 清计量，物理态不变）。
3. **有界**：每会话一个 :class:`SessionMeter`，最近调用环 ``RING_CAPACITY`` 条、自定义项两轮环
   ``ROUND_CAPACITY`` 条；``clean`` 清零，``close`` 连计量一起丢。

**矫正 affordance 由数据生成**（:func:`suggestions`）：热项 → 声明结构快路径；热原语 → 考虑固化/
合并调用；transport 占比高 → 批处理。文本 + 证据都从计量数字来（单一来源），不是提示词自觉。
"""

from __future__ import annotations

from collections import deque
from time import perf_counter

# 注：会话侧常量（ITEM_HISTORY / CUSTOM_KIND）在函数内惰性导入——本模块被 mcp 包最早
# 加载（_data 顶层链），此刻 adm.session 尚未初始化，顶层导入会与 _prep 反向引用成环。

#: 每会话最近调用环容量（schema §10 写明；报告 ``capacity.ring`` 回读）。
RING_CAPACITY = 256
#: 自定义项两轮环容量（phase1 导出 / agent 间隙 / phase2 校验累加的拆分记录）。
ROUND_CAPACITY = 64
#: ``performance_report(window=...)`` 缺省回传的最近调用条数（上限 = :data:`RING_CAPACITY`）。
RECENT_DEFAULT = 32


def _impl_of(session: object) -> object:
    """facade 或 backend 实现（``Session`` 持 ``_impl``；直接传实现类时原样返回）。"""
    return getattr(session, "_impl", session)


def start_cost(session: object | None) -> tuple[float, object]:
    """计时起点：墙钟 + （GPU 轨）排空设备并记 CUDA event 起点。

    有 workspace 的 GPU 会话先 ``deviceSynchronize``（把之前排队的 device 工作排干，否则墙钟会把
    上一次的核时间算进来）；没有设备上下文时 ``handle=None``，只报墙钟。
    """
    stamp = perf_counter()
    handle = None
    impl = _impl_of(session)
    workspace = getattr(impl, "_workspace", None)
    if workspace is not None:
        try:
            cupy = workspace.cupy
            cupy.cuda.runtime.deviceSynchronize()
            begin = cupy.cuda.Event()
            begin.record()
            handle = (cupy, begin)
        except Exception:  # noqa: BLE001 - 计时永不打断 tool
            handle = None
    return stamp, handle


def finish_cost(start: tuple[float, object]) -> dict:
    """计时终点 → ``cost`` 段（GPU 轨追加 ``device_ms``：CUDA event 实测的 device 时间）。"""
    stamp, handle = start
    cost: dict = {
        "wall_ms": round((perf_counter() - stamp) * 1000.0, 4),
        "clock": "perf_counter",
    }
    if handle is not None:
        cupy, begin = handle
        try:
            end = cupy.cuda.Event()
            end.record()
            cupy.cuda.runtime.deviceSynchronize()
            # CuPy 13.x 的 ``cupy.cuda.Event`` 只有 done/ptr/record/synchronize（无 elapsed_time），
            # 计时走 CUDA runtime 的 ``eventElapsedTime``（毫秒）。
            elapsed = cupy.cuda.runtime.eventElapsedTime(begin.ptr, end.ptr)
            cost["device_ms"] = round(float(elapsed), 4)
            cost["clock"] = "perf_counter+device_sync"
            cost["device_synchronized"] = True
        except Exception:  # noqa: BLE001 - 计时永不打断 tool
            cost["device_ms"] = None
    return cost


class SessionMeter:
    """一个会话（或进程级）的计量环：逐 tool 调用、transport 账、自定义项两轮拆分。"""

    def __init__(self) -> None:
        self.calls: dict[str, dict] = {}
        self.ring: deque = deque(maxlen=RING_CAPACITY)
        self.rounds: deque = deque(maxlen=ROUND_CAPACITY)
        self.transport: dict = {
            "exports": 0,
            "imports": 0,
            "bytes_out": 0,
            "bytes_in": 0,
            "copies": 0,
            "channels": {"shm": 0, "socket": 0},
            "by_tool": {},
        }
        self.sequence = 0
        self._open_round: dict | None = None

    # ---- 记账 ---------------------------------------------------------------------
    def record(self, tool: str, cost: dict, *, error: bool = False, backend: str = "") -> None:
        """一次 tool 调用（成功/失败同一形状；``cost`` 是 :func:`finish_cost` 的产出）。"""
        self.sequence += 1
        wall = float(cost.get("wall_ms", 0.0))
        name = str(tool)
        record = self.calls.get(name)
        if record is None:
            record = {"tool": name, "count": 0, "total_ms": 0.0, "max_ms": 0.0, "errors": 0}
            self.calls[name] = record
        record["count"] += 1
        record["total_ms"] += wall
        record["max_ms"] = max(float(record["max_ms"]), wall)
        if error:
            record["errors"] += 1
        self.ring.append(
            {
                "seq": int(self.sequence),
                "tool": name,
                "wall_ms": wall,
                "device_ms": cost.get("device_ms"),
                "ok": not error,
                "backend": str(backend),
            }
        )

    def note_transport(self, direction: str, kind: str, nbytes: int, tool: str) -> None:
        """一次 bulk transport 段搬运（``direction`` = ``export`` 下发 / ``import`` 回收）。"""
        size = int(nbytes)
        if direction == "export":
            self.transport["exports"] += 1
            self.transport["bytes_out"] += size
        else:
            self.transport["imports"] += 1
            self.transport["bytes_in"] += size
        self.transport["copies"] += 1
        channel = "shm" if str(kind) == "shm" else "socket"
        self.transport["channels"][channel] += 1
        bucket = self.transport["by_tool"].setdefault(
            str(tool), {"tool": str(tool), "exports": 0, "imports": 0, "bytes": 0}
        )
        bucket["exports" if direction == "export" else "imports"] += 1
        bucket["bytes"] += size

    def round_phase1(self, ik: int, names: object, export_ms: float) -> None:
        """两轮协议 phase 1：导出操作数耗时 + 起点（``agent_gap_ms`` 从这里算）。"""
        self._open_round = {
            "ik": int(ik),
            "item_names": [str(name) for name in names],
            "phase1_export_ms": round(float(export_ms), 4),
            "phase1_at": perf_counter(),
        }

    def round_phase2(self, resolve_ms: float, *, applied: bool) -> None:
        """phase 2：收贡献耗时 + agent 间隙（``phase1`` 起点到现在，含 agent 计算与传输）。"""
        opening = self._open_round
        if opening is None:
            return
        record = {
            "ik": int(opening["ik"]),
            "item_names": list(opening["item_names"]),
            "phase1_export_ms": opening["phase1_export_ms"],
            "agent_gap_ms": round((perf_counter() - opening["phase1_at"]) * 1000.0, 4),
            "phase2_resolve_ms": round(float(resolve_ms), 4),
            "applied": bool(applied),
        }
        record["cycle_ms"] = round(
            record["phase1_export_ms"] + record["phase2_resolve_ms"], 4
        )
        self.rounds.append(record)
        self._open_round = None

    def clear(self) -> None:
        """清零（``clean`` 语义：计量环与聚合全丢，物理态不变）。"""
        self.calls.clear()
        self.ring.clear()
        self.rounds.clear()
        self.transport = {
            "exports": 0,
            "imports": 0,
            "bytes_out": 0,
            "bytes_in": 0,
            "copies": 0,
            "channels": {"shm": 0, "socket": 0},
            "by_tool": {},
        }
        self.sequence = 0
        self._open_round = None

    # ---- 报告 ---------------------------------------------------------------------
    def tool_rows(self) -> list[dict]:
        """逐 tool 聚合行（按累计耗时降序；报告与进程级小节共用）。"""
        tools = sorted(self.calls.values(), key=lambda item: float(item["total_ms"]), reverse=True)
        return [_tool_row(record) for record in tools]

    def report(
        self,
        *,
        worker: dict,
        rpc: dict | None = None,
        backend: str = "",
        window: int = RECENT_DEFAULT,
    ) -> dict:
        """报告数据（只读）：逐 tool 聚合 + 逐项 act + transport + 两轮拆分 + 建议。"""
        from adm.session._metering import ITEM_HISTORY  # 惰性：见文件头注

        limit = max(1, min(int(window), RING_CAPACITY))
        tools = self.tool_rows()
        items = sorted(worker.get("items", ()), key=lambda item: float(item["ms"]), reverse=True)
        recent = list(self.ring)[-limit:]
        rounds = list(self.rounds)
        data = {
            "capacity": {
                "ring": RING_CAPACITY,
                "rounds": ROUND_CAPACITY,
                "item_history": ITEM_HISTORY,
            },
            "backend": str(backend),
            "tools": tools,
            "hot_tools": tools[:8],
            "acts": worker,
            "hot_items": items[:8],
            "transport": {
                "exports": self.transport["exports"],
                "imports": self.transport["imports"],
                "bytes_out": self.transport["bytes_out"],
                "bytes_in": self.transport["bytes_in"],
                "copies": self.transport["copies"],
                "channels": dict(self.transport["channels"]),
                "by_tool": sorted(
                    self.transport["by_tool"].values(),
                    key=lambda item: int(item["bytes"]),
                    reverse=True,
                ),
            },
            "custom_rounds": rounds,
            "structured": _structured_block(worker, backend),
            "recent": recent,
            "suggestions": suggestions(tools, items, self.transport, rounds),
        }
        if rpc is not None:
            data["rpc"] = rpc
        return data


def _tool_row(record: dict) -> dict:
    """逐 tool 聚合行（均值从累计算，不另存）。"""
    count = int(record["count"])
    total = float(record["total_ms"])
    return {
        "tool": str(record["tool"]),
        "count": count,
        "total_ms": round(total, 4),
        "mean_ms": round(total / count, 4) if count else 0.0,
        "max_ms": round(float(record["max_ms"]), 4),
        "errors": int(record.get("errors", 0)),
    }


def _structured_block(worker: dict, backend: str) -> dict:
    """结构快路径汇总（bulk transport 往返恒 0；MPI 现状单独诚实注明）。"""
    block = {
        "acts": int(worker.get("structured_acts", 0)),
        "ms": round(float(worker.get("structured_ms", 0.0)), 4),
        "bulk_transport_roundtrips": 0,
        "items": [record for record in worker.get("items", ()) if record.get("structured")],
        "note": (
            "结构项（structure 声明）由 server 侧单轮执行：不导出操作数、不回传贡献 ⇒ "
            "bulk transport 往返 = 0（对照两轮 client 环的 transport.exports/imports）"
        ),
    }
    if str(backend) == "mpi":
        block["note"] += (
            "；mpi 轨：server 侧执行需新 wire op（本卡零 C++ 改动）⇒ 该轨结构项走 client 参考组合"
            "（ψ 经 FETCH_FIELD 取回），快路径待 wire 扩展"
        )
    return block


def suggestions(
    tools: object,
    items: object,
    transport: dict,
    rounds: object,
) -> list[dict]:
    """矫正建议（**由计量数字生成**：测量 → 建议 → agent 自选动作 → 再测量）。"""
    from adm.session._expression_custom import CUSTOM_KIND  # 惰性：见文件头注

    out: list[dict] = []
    agent_items = [item for item in items if item.get("kind") == CUSTOM_KIND and not item.get("structured")]
    if agent_items:
        hot = agent_items[0]
        out.append(
            {
                "kind": "declare_structure",
                "action": "edit_operator_expression",
                "rationale": (
                    "热项是两轮 client 环的自定义项：若它是 G 空间对角乘，把 contract 加 "
                    "structure='g_diagonal' 即由 server 侧单轮执行（无操作数导出、无贡献回传）"
                ),
                "evidence": {
                    "item": str(hot["name"]),
                    "acts": int(hot["acts"]),
                    "item_ms": round(float(hot["ms"]), 4),
                    "transport_rounds": len(rounds),
                },
            }
        )
    if tools:
        hot_tool = tools[0]
        count = int(hot_tool["count"])
        if count >= 8:
            out.append(
                {
                    "kind": "solidify",
                    "action": str(hot_tool["tool"]),
                    "rationale": (
                        "热原语累计耗时最大（调用数 ≥ 8）：考虑固化/合并调用（晋升候选由计量数据"
                        "浮现，不靠提示词自觉）"
                    ),
                    "evidence": {
                        "tool": str(hot_tool["tool"]),
                        "count": count,
                        "total_ms": round(float(hot_tool["total_ms"]), 4),
                    },
                }
            )
    total_bytes = int(transport["bytes_out"]) + int(transport["bytes_in"])
    moves = int(transport["exports"]) + int(transport["imports"])
    if moves >= 4 or total_bytes >= 4 * 1024 * 1024:
        out.append(
            {
                "kind": "batch_transport",
                "action": "inspect_field",
                "rationale": (
                    "transport 占比高：批量取数（一次 transport 拿整块）或合并多次小搬运，"
                    "避免来回搬小数组"
                ),
                "evidence": {
                    "moves": moves,
                    "bytes": total_bytes,
                    "channels": dict(transport["channels"]),
                },
            }
        )
    return out


_METERS: dict[str, SessionMeter] = {}
_GLOBAL = SessionMeter()


def meter_for(session_id: str | None) -> SessionMeter:
    """会话计量环（``session_id`` 缺省 = 进程级环：无会话 tool 与解析失败都记在这里）。"""
    if session_id is None:
        return _GLOBAL
    key = str(session_id)
    meter = _METERS.get(key)
    if meter is None:
        meter = SessionMeter()
        _METERS[key] = meter
    return meter


def process_meter() -> SessionMeter:
    """进程级计量环（``performance_report`` 里与会话环并列展示，失败调用不隐身）。"""
    return _GLOBAL


def forget_meter(session_id: str) -> None:
    """会话关闭：连计量一起丢（旧 id 不再有报告）。"""
    _METERS.pop(str(session_id), None)


__all__ = [
    "RECENT_DEFAULT",
    "RING_CAPACITY",
    "ROUND_CAPACITY",
    "SessionMeter",
    "finish_cost",
    "forget_meter",
    "meter_for",
    "process_meter",
    "start_cost",
    "suggestions",
]
