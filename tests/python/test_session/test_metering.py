"""wave-9/20d：性能理智面的**计量层**单测（纯 Python，无 ``_core``、无 MCP SDK、无 SCF）。

被测两块（ADR-0046 D5「性能真值 oracle」的存储与汇总半段）：

1. :mod:`adm.session._metering` —— 会话侧的**便宜钩子**：逐项 act 次数/耗时、组共享归因
   （``share="group"``）、结构化项独占归因（``share="structured"``）、``stopwatch`` 组计时、
   有界历史（``ITEM_HISTORY``）、``clear_meter`` 清零（物理态不经手）。
2. :class:`adm.mcp._performance.SessionMeter` —— 逐 tool 聚合 + 有界环形 + transport 账 +
   两轮协议拆分 + 报告窗口 + 矫正建议（建议文本与证据都从计量数字生成，不是提示词自觉）。

三条不可让步的口径（卡内契约）：

- **有界**：环形满即丢最旧，``seq`` 仍单调；``recent`` 窗口上限 = 环形容量。
- **清零 = 只清计量**：本模块只碰计量对象，任何测试都不触碰物理驻留量（无 ``_core`` 依赖）。
- **诚实**：组共享归因会重复计（报告标 ``share``），结构化项与两轮拆分是独占耗时。

数值面（三轨两轮 act / ``g_diagonal`` 快路径对独立参考 ≤1e-12、GPU event 计时、MPI 双时钟）
在 ``tests/python/test_mcp/test_mcp_performance.py`` 与 ``test_mcp_performance_structured.py``。
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
for _extra in (REPO_ROOT / "python", REPO_ROOT / "tests" / "python"):
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

import pytest  # noqa: E402

from adm.mcp._performance import (  # noqa: E402
    RECENT_DEFAULT,
    RING_CAPACITY,
    ROUND_CAPACITY,
    SessionMeter,
    finish_cost,
    forget_meter,
    meter_for,
    process_meter,
    start_cost,
    suggestions,
)
from adm.session import _metering  # noqa: E402
from adm.session._expression_custom import CUSTOM_KIND, STRUCTURED_ACT  # noqa: E402


class _Host:
    """最小计量宿主（``meter_of`` 只读 ``session._expression._meter``）。"""

    def __init__(self) -> None:
        self._expression = types.SimpleNamespace(_meter=_metering.new_meter())


def _worker(
    acts: int = 0,
    items: tuple = (),
    structured_acts: int = 0,
    structured_ms: float | None = None,
) -> dict:
    """报告入参的「逐项 act」小节（形状与 :func:`_metering.snapshot` 一致）。"""
    custom = [dict(record) for record in items]
    return {
        "acts": acts,
        "act_ms": float(acts),
        "mean_act_ms": 1.0 if acts else 0.0,
        "structured_acts": structured_acts,
        "structured_ms": float(structured_acts) if structured_ms is None else float(structured_ms),
        "items": custom,
        "history": [],
    }


def _tool(tool: str, count: int, total_ms: float, errors: int = 0) -> dict:
    return {
        "tool": tool,
        "count": count,
        "total_ms": total_ms,
        "mean_ms": round(total_ms / count, 4) if count else 0.0,
        "max_ms": total_ms,
        "errors": errors,
    }


def _cost(wall_ms: float) -> dict:
    return {"wall_ms": wall_ms, "clock": "perf_counter"}


# --------------------------------------------------------------------------------------
# 1. 会话侧钩子（_metering）
# --------------------------------------------------------------------------------------


def test_hooks_are_silent_without_meter_host() -> None:
    """没有 ``_expression._meter`` 的宿主：钩子全静默、``snapshot`` 回同形零值（报告不因轨而异形）。"""
    bare = object()
    assert _metering.meter_of(bare) is None
    _metering.note_act(bare, 1.0, (("a", "kinetic"),))
    _metering.note_item_ms(bare, "a", 1.0)
    begin, end = _metering.stopwatch(bare)
    begin(("a",))
    end()
    _metering.clear_meter(bare)  # 不抛
    empty = _metering.snapshot(bare)
    host = _Host()
    _metering.clear_meter(host)
    assert set(empty) == set(_metering.snapshot(host))
    assert empty["acts"] == 0 and empty["items"] == [] and empty["history"] == []


def test_note_act_accumulates_and_attributes_structured() -> None:
    """act 总数/耗时/逐项次数累加；``structured=True`` 只标 ``structured_items`` 点名的项。"""
    host = _Host()
    _metering.note_act(host, 2.0, (("alpha", CUSTOM_KIND), ("kinetic", "kinetic")))
    _metering.note_act(
        host,
        3.5,
        (("diag", CUSTOM_KIND), ("kinetic", "kinetic")),
        structured=True,
        structured_items=("diag",),
    )
    view = _metering.snapshot(host)
    assert view["acts"] == 2
    assert view["act_ms"] == pytest.approx(5.5)
    assert view["mean_act_ms"] == pytest.approx(2.75)
    assert view["structured_acts"] == 1
    assert view["structured_ms"] == pytest.approx(3.5)
    records = {record["name"]: record for record in view["items"]}
    assert records["alpha"]["acts"] == 1 and records["alpha"]["structured"] is False
    assert records["diag"]["acts"] == 1 and records["diag"]["structured"] is True
    assert records["diag"]["kind"] == CUSTOM_KIND
    assert records["kinetic"]["acts"] == 2, "同一 act 里的内置组项也要计次"
    assert records["kinetic"]["structured"] is False, (
        "内置组项不是结构快路径项（否则报告把 kinetic/vloc/… 也列进 structured.items）"
    )
    assert [entry["path"] for entry in view["history"]] == ["reference", "structured"]


def test_note_act_history_is_bounded() -> None:
    """最近 act 历史有界（``ITEM_HISTORY``）；累计计数不受环形丢旧影响。"""
    host = _Host()
    for _ in range(_metering.ITEM_HISTORY + 10):
        _metering.note_act(host, 0.1)
    view = _metering.snapshot(host)
    assert view["acts"] == _metering.ITEM_HISTORY + 10
    assert len(view["history"]) == _metering.ITEM_HISTORY
    assert view["history"][-1]["act"] == _metering.ITEM_HISTORY + 10


def test_note_item_ms_accumulates_and_share() -> None:
    """逐项耗时累加并记归因口径（``exclusive`` 缺省 / ``structured`` 独占）。"""
    host = _Host()
    _metering.note_item_ms(host, "diag", 1.25, share="structured")
    _metering.note_item_ms(host, "diag", 0.75, share="structured")
    record = _metering.snapshot(host)["items"][0]
    assert record["name"] == "diag"
    assert record["ms"] == pytest.approx(2.0)
    assert record["share"] == "structured"


def test_stopwatch_attributes_group_elapsed_once() -> None:
    """组计时：一次算符作用归到组内**每个**项名（同值、``share="group"``）；``end`` 不重复计。"""
    host = _Host()
    begin, end = _metering.stopwatch(host)
    end()  # 未 begin：静默
    begin(("vloc", "vh", "vxc"))
    end()
    end()  # 二次 end：静默
    records = {record["name"]: record for record in _metering.snapshot(host)["items"]}
    assert set(records) == {"vloc", "vh", "vxc"}
    elapsed = records["vloc"]["ms"]
    assert elapsed > 0.0
    assert records["vh"]["ms"] == elapsed and records["vxc"]["ms"] == elapsed
    assert all(record["share"] == "group" for record in records.values())


def test_clear_meter_zeroes_but_keeps_shape() -> None:
    """``clear`` 清零（``clean`` 语义）：计数/项表/历史全空，计量表结构不变（可继续计）。"""
    host = _Host()
    _metering.note_act(host, 1.0, (("a", CUSTOM_KIND),), structured=True)
    _metering.clear_meter(host)
    view = _metering.snapshot(host)
    assert view["acts"] == 0 and view["structured_acts"] == 0
    assert view["items"] == [] and view["history"] == []
    _metering.note_act(host, 2.0, (("a", CUSTOM_KIND),))
    assert _metering.snapshot(host)["acts"] == 1


# --------------------------------------------------------------------------------------
# 2. 计量环（SessionMeter）：逐 tool 聚合 / 有界 / transport / 两轮拆分
# --------------------------------------------------------------------------------------


def test_record_aggregates_count_mean_max_and_errors() -> None:
    """同一 tool 多次调用聚合：次数/累计/最大/失败数；``mean`` 从累计算（不另存）。"""
    meter = SessionMeter()
    meter.record("hpsi", _cost(10.0), backend="threads")
    meter.record("hpsi", _cost(30.0), error=True, backend="threads")
    row = meter.report(worker=_worker())["tools"][0]
    assert row["tool"] == "hpsi" and row["count"] == 2
    assert row["total_ms"] == pytest.approx(40.0)
    assert row["mean_ms"] == pytest.approx(20.0)
    assert row["max_ms"] == pytest.approx(30.0)
    assert row["errors"] == 1
    assert [entry["ok"] for entry in meter.report(worker=_worker())["recent"]] == [True, False]


def test_ring_is_bounded_and_sequence_monotonic() -> None:
    """环形满即丢最旧（容量 ``RING_CAPACITY``）；``seq`` 反映真实调用序，不回卷。"""
    meter = SessionMeter()
    for index in range(RING_CAPACITY + 40):
        meter.record("session_status", _cost(0.5 + index))
    view = meter.report(worker=_worker())
    assert len(view["recent"]) == RECENT_DEFAULT < RING_CAPACITY
    assert view["capacity"]["ring"] == RING_CAPACITY
    assert view["capacity"]["rounds"] == ROUND_CAPACITY
    assert view["capacity"]["item_history"] == _metering.ITEM_HISTORY
    assert meter.calls["session_status"]["count"] == RING_CAPACITY + 40
    assert list(meter.ring)[-1]["seq"] == RING_CAPACITY + 40
    assert list(meter.ring)[0]["seq"] == 41


def test_report_window_is_clamped_to_ring_capacity() -> None:
    """``window`` 下限 1、上限 = 环形容量（报告不外泄超容量细节）。"""
    meter = SessionMeter()
    for _ in range(RING_CAPACITY + 5):
        meter.record("hpsi", _cost(1.0))
    assert len(meter.report(worker=_worker(), window=0)["recent"]) == 1
    assert len(meter.report(worker=_worker(), window=5)["recent"]) == 5
    assert len(meter.report(worker=_worker(), window=10**6)["recent"]) == RING_CAPACITY


def test_transport_ledger_counts_bytes_channels_and_tools() -> None:
    """transport 账：导出/回收次数、双方向字节、拷贝次数、shm 与 socket 通道分布、逐 tool 分解。"""
    meter = SessionMeter()
    meter.note_transport("export", "shm", 800, "hpsi.custom_export")
    meter.note_transport("export", "shm", 200, "hpsi.custom_export")
    meter.note_transport("import", "shm", 400, "hpsi.custom_contribution")
    meter.note_transport("export", "socket", 900, "inspect_field")
    block = meter.report(worker=_worker())["transport"]
    assert block["exports"] == 3 and block["imports"] == 1
    assert block["bytes_out"] == 1900 and block["bytes_in"] == 400
    assert block["copies"] == 4
    assert block["channels"] == {"shm": 3, "socket": 1}
    assert [row["tool"] for row in block["by_tool"]] == [
        "hpsi.custom_export",
        "inspect_field",
        "hpsi.custom_contribution",
    ]
    assert block["by_tool"][0]["exports"] == 2 and block["by_tool"][0]["bytes"] == 1000
    assert block["by_tool"][2]["imports"] == 1


def test_round_split_records_cycle_and_gap() -> None:
    """两轮拆分：``cycle = phase1 + phase2``，``agent_gap`` 从 phase 1 起点算（含 agent 自算）。"""
    meter = SessionMeter()
    meter.round_phase1(0, ["alpha_k"], 1.5)
    meter.round_phase2(2.5, applied=True)
    record = meter.report(worker=_worker())["custom_rounds"][0]
    assert record["ik"] == 0 and record["item_names"] == ["alpha_k"]
    assert record["phase1_export_ms"] == pytest.approx(1.5)
    assert record["phase2_resolve_ms"] == pytest.approx(2.5)
    assert record["cycle_ms"] == pytest.approx(4.0)
    assert record["agent_gap_ms"] >= 0.0
    assert record["applied"] is True
    meter.round_phase2(9.0, applied=True)  # 无 phase 1：静默
    assert len(meter.report(worker=_worker())["custom_rounds"]) == 1


def test_round_ring_is_bounded() -> None:
    """两轮环满即丢最旧（``ROUND_CAPACITY``）。"""
    meter = SessionMeter()
    for index in range(ROUND_CAPACITY + 3):
        meter.round_phase1(index % 2, [f"item{index}"], 0.1)
        meter.round_phase2(0.2, applied=True)
    rounds = meter.report(worker=_worker())["custom_rounds"]
    assert len(rounds) == ROUND_CAPACITY
    assert rounds[-1]["item_names"] == [f"item{ROUND_CAPACITY + 2}"]


def test_clear_zeroes_every_counter() -> None:
    """``clear``（``clean``/``reset`` 共用）：聚合、环形、transport、序号、未闭合轮全清。"""
    meter = SessionMeter()
    meter.record("hpsi", _cost(5.0))
    meter.note_transport("export", "shm", 10, "hpsi.custom_export")
    meter.round_phase1(0, ["a"], 1.0)
    meter.clear()
    view = meter.report(worker=_worker())
    assert view["tools"] == [] and view["recent"] == [] and view["custom_rounds"] == []
    assert view["transport"]["copies"] == 0
    assert view["transport"]["channels"] == {"shm": 0, "socket": 0}
    assert meter.sequence == 0
    meter.round_phase2(1.0, applied=True)  # 未闭合轮被清：静默
    assert meter.report(worker=_worker())["custom_rounds"] == []


def test_report_ranks_tools_and_items_by_cost() -> None:
    """热项排名：``tools``/``hot_tools`` 按累计耗时降序，``hot_items`` 按项耗时降序。"""
    meter = SessionMeter()
    meter.record("eigensolve", _cost(40.0))
    meter.record("hpsi", _cost(10.0))
    meter.record("session_status", _cost(0.2))
    items = (
        {"name": "cheap", "kind": CUSTOM_KIND, "acts": 9, "ms": 0.5, "structured": False, "share": ""},
        {"name": "hot", "kind": CUSTOM_KIND, "acts": 2, "ms": 30.0, "structured": False, "share": ""},
    )
    view = meter.report(worker=_worker(acts=2, items=items))
    assert [row["tool"] for row in view["tools"]] == ["eigensolve", "hpsi", "session_status"]
    assert [row["name"] for row in view["hot_items"]] == ["hot", "cheap"]
    assert len(view["hot_tools"]) == len(view["tools"])


def test_structured_block_is_transport_free_and_honest_on_mpi() -> None:
    """结构快路径汇总：bulk transport 往返恒 0（对照两轮环的 exports/imports）；mpi 现状注明。"""
    structured = {
        "name": "diag",
        "kind": CUSTOM_KIND,
        "acts": 2,
        "ms": 3.0,
        "structured": True,
        "share": "structured",
        "act": STRUCTURED_ACT,
    }
    meter = SessionMeter()
    block = meter.report(
        worker=_worker(acts=2, items=(structured,), structured_acts=2, structured_ms=3.0),
        backend="threads",
    )["structured"]
    assert block["acts"] == 2 and block["ms"] == pytest.approx(3.0)
    assert block["bulk_transport_roundtrips"] == 0
    assert [row["name"] for row in block["items"]] == ["diag"]
    assert "0" in block["note"]
    mpi_note = meter.report(
        worker=_worker(acts=2, items=(structured,), structured_acts=2, structured_ms=3.0),
        backend="mpi",
    )["structured"]["note"]
    assert "wire" in mpi_note and "client 参考组合" in mpi_note


# --------------------------------------------------------------------------------------
# 3. 矫正 affordance（由计量数字生成）
# --------------------------------------------------------------------------------------


def test_suggestion_declare_structure_only_for_two_round_custom_items() -> None:
    """热项是两轮环自定义项 → 建议声明 ``structure``；已经是结构项的项不再建议。"""
    two_round = {"name": "alpha_k", "kind": CUSTOM_KIND, "acts": 4, "ms": 12.0, "structured": False}
    declared = {
        "name": "diag",
        "kind": CUSTOM_KIND,
        "acts": 4,
        "ms": 12.0,
        "structured": True,
    }
    rounds = [{"ik": 0}, {"ik": 0}]
    payload = {"exports": 0, "imports": 0, "bytes_out": 0, "bytes_in": 0, "channels": {}}
    hot = suggestions([], [two_round], payload, rounds)
    assert [entry["kind"] for entry in hot] == ["declare_structure"]
    assert hot[0]["action"] == "edit_operator_expression"
    assert hot[0]["evidence"]["item"] == "alpha_k"
    assert "g_diagonal" in hot[0]["rationale"]
    assert suggestions([], [declared], payload, rounds) == []


def test_suggestion_solidify_and_batch_transport() -> None:
    """热原语调用数 ≥ 8 → 建议固化；transport 搬运次数 ≥ 4 或字节 ≥ 4 MiB → 建议批处理。"""
    quiet = {"exports": 0, "imports": 0, "bytes_out": 0, "bytes_in": 0, "channels": {}}
    assert suggestions([_tool("hpsi", 7, 70.0)], [], quiet, []) == []
    solidify = suggestions([_tool("hpsi", 8, 80.0)], [], quiet, [])
    assert [entry["kind"] for entry in solidify] == ["solidify"]
    assert solidify[0]["evidence"]["count"] == 8
    moves = suggestions([], [], {**quiet, "exports": 4, "channels": {"shm": 4}}, [])
    assert [entry["kind"] for entry in moves] == ["batch_transport"]
    big = suggestions([], [], {**quiet, "imports": 1, "bytes_in": 4 * 1024 * 1024}, [])
    assert [entry["kind"] for entry in big] == ["batch_transport"]


# --------------------------------------------------------------------------------------
# 4. 计量环注册表与 cost 计时入口
# --------------------------------------------------------------------------------------


def test_meter_registry_is_per_session_and_forgettable() -> None:
    """``meter_for`` 按 session id 稳定；``None`` = 进程级环；``forget_meter`` 让旧 id 失效。"""
    assert meter_for(None) is process_meter()
    first = meter_for("session-a")
    assert meter_for("session-a") is first
    assert meter_for("session-b") is not first
    forget_meter("session-a")
    assert meter_for("session-a") is not first


def test_start_and_finish_cost_report_wall_clock() -> None:
    """``start_cost``/``finish_cost``：常规宿主只回墙钟（无 device 字段）；无会话也可计时。"""
    for host in (None, object()):
        stamp = start_cost(host)
        cost = finish_cost(stamp)
        assert cost["clock"] == "perf_counter"
        assert cost["wall_ms"] >= 0.0
        assert "device_ms" not in cost
