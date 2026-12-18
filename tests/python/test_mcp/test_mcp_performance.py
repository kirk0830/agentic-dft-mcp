"""wave-9/20d 门：``cost`` 全覆盖 + ``performance_report`` 正确性 + 诚实计量（GPU event / MPI 双时钟）。

**被测路径（全部走 ``tools/call``；测试扮演 agent，不在测试里绕过 tool 面）**

1. **``cost`` 全覆盖**：每一次 tool 回传（成功与失败）都带 ``cost.wall_ms``（+ ``clock``）；GPU 轨
   另带 CUDA event 实测的 ``device_ms``（异步核不用裸墙钟低估）。抽代表性 tool 集：有会话的成功/
   失败、无会话的备料失败、报告自身。
2. **报告正确性**：逐原语调用数 / 累计 / 均值 / 最大（均值从累计算）；热项按累计耗时降序；
   ``recent`` 窗口（默认 32、上限 = 环形容量 256）；``capacity`` 回读（环形/两轮/项历史）；
   会话内 tool 与进程级 ring 分开（``process_calls`` 不隐去无会话调用）。
3. **``reset`` 只清计量**：清零前后同一 ``hpsi`` 的驻留结果**逐位相同**（物理态不被计量清零触动），
   清零后报告从零起算（只留 ``reset`` 那次自身调用）。
4. **``clean`` 清零**：``clean`` 后会话计量全空；随后失败调用仍带 ``cost``（失败不隐身）。
5. **GPU event 计时**：``hpsi`` 的 ``cost.device_ms`` 非零且 ≤ 墙钟（CUDA event 实测）。
6. **MPI 双时钟**：client 往返墙钟**必报**（缺省即报）；server 核内耗时走 opt-in（缺省关，
   帧序列与缺省一致 = 不新增 wire 帧；开启后附**客户端估计**并标 ``exact=false``）。

数值面（``g_diagonal`` 快路径 vs 两轮环 × 三轨）在 ``test_mcp_performance_structured.py``；
计量层单测（环形有界 / 建议生成 / 归因口径）在 ``tests/python/test_session/test_metering.py``。

运行（abk-gpu + MCP SDK + GPU/MPI 环境）：

    python -m pytest tests/python/test_mcp/test_mcp_performance.py -q
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import numpy as np  # noqa: I001  (必须先于 adm；见 mcp_cases 模块 docstring)

REPO_ROOT = Path(__file__).resolve().parents[3]
for _extra in (
    REPO_ROOT / "python",
    REPO_ROOT / "tests" / "python",
    REPO_ROOT / "tests" / "python" / "test_session",
    REPO_ROOT / "tests" / "python" / "test_gpu_session",
    REPO_ROOT / "tests" / "python" / "test_mcp",
):
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

import pytest  # noqa: E402

pytest.importorskip("fastmcp", reason="MCP 端到端测试需要 fastmcp（pip extra: mcp）")

from adm.mcp._performance import RING_CAPACITY, ROUND_CAPACITY  # noqa: E402
from adm.mcp._values import resolve_array  # noqa: E402
from adm.mcp.server import build_server  # noqa: E402
from adm.session import _metering  # noqa: E402
from fastmcp import Client  # noqa: E402
from mcp_server_cases import (  # noqa: E402
    SCF_KWARGS,
    Bridge,
    close_all_sessions,
    gpu_skip_reason,
    mpi_skip_reason,
    payload,
    prepared_input,
    wire,
)
from si_fixtures import si_input  # noqa: E402


pytestmark = pytest.mark.usefixtures("enable_all_groups")

#: 代表性 tool 集（有会话成功 / 有会话失败 / 无会话失败 / 报告自身）。
SUCCESS_TOOLS = ("session_status", "list_sessions", "performance_report")


@pytest.fixture(autouse=True)
def _release_sessions():
    """每用例收尾：关会话 + 清备料/会话槽表（句柄与 shm 段跨用例失效，防串味）。"""
    yield
    close_all_sessions()


def _assert_cost(record: dict, label: str, *, device: bool = False) -> None:
    """回传必须带 ``cost``：``wall_ms`` 非负浮点 + ``clock`` 名；GPU 轨在 device 边界另带事实。"""
    assert "cost" in record, f"{label}: 回传没有 cost（计时没有被常开装配层装上）"
    cost = record["cost"]
    assert isinstance(cost.get("wall_ms"), float), f"{label}: cost.wall_ms 不是浮点"
    assert cost["wall_ms"] >= 0.0, f"{label}: cost.wall_ms 为负"
    assert isinstance(cost.get("clock"), str) and cost["clock"], f"{label}: cost.clock 缺失"
    if device:
        assert cost.get("device_synchronized") is True, f"{label}: GPU 轨没有显式同步"
        assert cost.get("device_ms") is not None, f"{label}: GPU 轨缺 device_ms（事件计时没生效）"
    else:
        assert "device_ms" not in cost, f"{label}: 无 device 上下文不该有 device_ms"


async def _edit(client: Client, **arguments: object) -> dict:
    """``edit_operator_expression``（``name`` 与 ``Bridge.call`` 的位置参数同名，直连 client）。"""
    return payload(await client.call_tool("edit_operator_expression", arguments))


async def _scf(bridge: Bridge, session_id: str) -> None:
    """skill SCF 铺好驻留量（单进程 threads/gpu/mpi 轨通用；慢腿只在需要实测 device 时用）。"""
    report = await bridge.call(
        "run_scf_to_convergence",
        session_id=session_id,
        config=wire(si_input()),
        use_nlcc=False,
        **SCF_KWARGS,
    )
    assert "error" not in report, report.get("error")
    assert report["data"]["converged"] is True, "SCF 未收敛——本门前提不成立"


async def _cost_coverage() -> dict:
    """抽代表性 tool 集：成功 / 有会话失败 / 无会话失败都带 ``cost``（报告自身也在内）。"""
    async with Client(build_server()) as client:
        bridge = Bridge(client)
        opened = await bridge.call("init_session", backend="threads", n_threads=1)
        session_id = str(opened["context"]["session_id"])
        try:
            # ``list_sessions`` 不收 ``session_id``（fastmcp 客户端按 schema 校验入参，多给即报错）。
            success = {
                name: await bridge.call(
                    name, **({} if name == "list_sessions" else {"session_id": session_id})
                )
                for name in SUCCESS_TOOLS
            }
            bad_session = {
                "status": await bridge.call("session_status", session_id="ghost-session"),
                "hpsi": await bridge.call("hpsi", session_id="ghost-session", ik=0),
            }
            bad_edit = await bridge.call(
                "edit_operator_expression", session_id=session_id, op="bogus"
            )
            bad_prep = await bridge.call(
                "make_mp_kmesh", cell="buf://session/ghost/rho_grid", divisions=[1, 1, 1]
            )
        finally:
            await bridge.call("close", session_id=session_id)
    return {
        "opened": opened,
        "success": success,
        "bad_session": bad_session,
        "bad_edit": bad_edit,
        "bad_prep": bad_prep,
    }


def test_every_returned_record_carries_cost_on_success_and_failure() -> None:
    """成功与失败回传同一形状：``cost.wall_ms`` + ``clock``；失败仍回 ``error.code``（不隐身）。"""
    measured = asyncio.run(_cost_coverage())
    _assert_cost(measured["opened"], "init_session")
    for name, record in measured["success"].items():
        assert "error" not in record, f"{name}: {record.get('error')}"
        _assert_cost(record, name)
    for label, record in measured["bad_session"].items():
        assert "error" in record, f"{label}: 未知会话没有回错误"
        assert record["error"]["code"] == "unknown_session"
        _assert_cost(record, label)
    assert measured["bad_edit"]["error"]["code"] == "primitive_error"
    _assert_cost(measured["bad_edit"], "edit_operator_expression")
    assert measured["bad_prep"]["error"]["code"] == "bad_argument"
    _assert_cost(measured["bad_prep"], "make_mp_kmesh")


async def _report_counts() -> dict:
    """会话内逐 tool 计数/均值：清零起点 → 三次 status + 一次列表 → 报告读回。"""
    async with Client(build_server()) as client:
        bridge = Bridge(client)
        opened = await bridge.call("init_session", backend="threads", n_threads=1)
        session_id = str(opened["context"]["session_id"])
        try:
            await bridge.call("performance_report", session_id=session_id, reset=True)
            for _ in range(3):
                await bridge.call("session_status", session_id=session_id)
            await _edit(client, session_id=session_id, op="reset")
            await bridge.call("list_sessions")  # 无 session 首参：只进进程级环
            report = (await bridge.call("performance_report", session_id=session_id))["data"]
            windowed = (
                await bridge.call("performance_report", session_id=session_id, window=1)
            )["data"]
        finally:
            await bridge.call("close", session_id=session_id)
    return {"report": report, "windowed": windowed}


def test_report_counts_means_ranking_and_window() -> None:
    """逐原语计数/累计/均值/最大正确；热项降序；``recent`` 窗口与 ``capacity`` 回读。"""
    measured = asyncio.run(_report_counts())
    data = measured["report"]
    rows = {row["tool"]: row for row in data["tools"]}
    assert rows["session_status"]["count"] == 3
    assert rows["edit_operator_expression"]["count"] == 1
    assert "list_sessions" not in rows, "无 session 首参的 tool 进进程级环，不该混进会话环"
    assert rows["performance_report"]["count"] == 1, "reset 那次自身调用也要计上"
    for row in data["tools"]:
        assert row["count"] >= 1
        assert row["mean_ms"] == pytest.approx(row["total_ms"] / row["count"], abs=1e-4)
        assert row["max_ms"] >= row["mean_ms"] - 1e-9
        assert row["errors"] == 0
    totals = [row["total_ms"] for row in data["tools"]]
    assert totals == sorted(totals, reverse=True), "热项排名必须按累计耗时降序"
    assert data["hot_tools"] == data["tools"][:8]
    assert data["capacity"] == {
        "ring": RING_CAPACITY,
        "rounds": ROUND_CAPACITY,
        "item_history": _metering.ITEM_HISTORY,
    }
    recent = data["recent"]
    assert [entry["tool"] for entry in recent] == [
        "performance_report", "session_status", "session_status", "session_status",
        "edit_operator_expression",
    ]
    assert [entry["seq"] for entry in recent] == sorted(entry["seq"] for entry in recent)
    assert all(entry["backend"] == "threads" for entry in recent)
    assert data["scope"]["session_id"] is not None
    assert [entry["tool"] for entry in measured["windowed"]["recent"]] == ["performance_report"]
    process_tools = {row["tool"] for row in data["process_calls"]}
    assert {"init_session", "list_sessions"} <= process_tools, (
        "无会话 tool 走进程级环，不该隐身"
    )


async def _reset_semantics() -> dict:
    """``reset`` 只清计量：清零前后同一 ``hpsi`` 的驻留结果逐位相同。"""
    async with Client(build_server()) as client:
        bridge = Bridge(client)
        opened = await bridge.call("init_session", backend="threads", n_threads=1)
        session_id = str(opened["context"]["session_id"])
        try:
            await _scf(bridge, session_id)
            # 非默认表达式才走 reference composition（逐项 act 计量的求值点）。
            await _edit(client, session_id=session_id, op="remove", name="kb")
            before = await bridge.call("hpsi", session_id=session_id, ik=0)
            before_values = np.array(
                resolve_array(
                    before["handles"]["hpsi_apply"], session_id, from_resident=True, index=0
                ),
                dtype=np.complex128,
                copy=True,
            )
            with_acts = (await bridge.call("performance_report", session_id=session_id))["data"]
            cleared = (
                await bridge.call("performance_report", session_id=session_id, reset=True)
            )["data"]
            after = await bridge.call("hpsi", session_id=session_id, ik=0)
            after_values = np.array(
                resolve_array(
                    after["handles"]["hpsi_apply"], session_id, from_resident=True, index=0
                ),
                dtype=np.complex128,
                copy=True,
            )
            fresh = (await bridge.call("performance_report", session_id=session_id))["data"]
        finally:
            await bridge.call("close", session_id=session_id)
    return {
        "before_values": before_values,
        "after_values": after_values,
        "with_acts": with_acts,
        "cleared": cleared,
        "fresh": fresh,
    }


def test_reset_clears_metering_but_not_physical_state() -> None:
    """清零只清计量（报告从零起算），物理驻留量不动：清零前后 ``hpsi`` 结果逐位相同。"""
    measured = asyncio.run(_reset_semantics())
    assert measured["with_acts"]["acts"]["acts"] >= 1, "SCF/hpsi 之后应有 act 计量"
    assert measured["cleared"]["reset"] is True
    assert measured["cleared"]["acts"]["acts"] >= 1, "reset 回传的是清零前那一刻的数字"
    assert measured["fresh"]["acts"]["acts"] == 1, "清零后只有新的一次 act 可见"
    assert measured["fresh"]["custom_rounds"] == []
    rows = {row["tool"]: row["count"] for row in measured["fresh"]["tools"]}
    assert rows.get("hpsi") == 1
    assert rows.get("performance_report") == 1, "清零本身那次 performance_report 要重新计"
    assert np.array_equal(measured["before_values"], measured["after_values"]), (
        "reset 动了物理态——计量清零不该触动任何驻留数值"
    )


async def _clean_semantics() -> dict:
    """``clean`` 清零计量；clean 后的失败调用仍带 ``cost``（失败不隐身）。"""
    async with Client(build_server()) as client:
        bridge = Bridge(client)
        opened = await bridge.call("init_session", backend="threads", n_threads=1)
        session_id = str(opened["context"]["session_id"])
        try:
            await _scf(bridge, session_id)
            await _edit(client, session_id=session_id, op="remove", name="kb")
            await bridge.call("hpsi", session_id=session_id, ik=0)
            before = (await bridge.call("performance_report", session_id=session_id))["data"]
            await bridge.call("clean", session_id=session_id)
            after = (await bridge.call("performance_report", session_id=session_id))["data"]
            failed = await bridge.call("hpsi", session_id=session_id, ik=0)
            tail = (await bridge.call("performance_report", session_id=session_id))["data"]
        finally:
            await bridge.call("close", session_id=session_id)
    return {"before": before, "after": after, "failed": failed, "tail": tail}


def test_clean_zeroes_session_meter_and_failures_keep_cost() -> None:
    """``clean`` 后计量环全空（``acts``/``tools``）；clean 后的失败回传仍带 ``cost`` 与失败计数。"""
    measured = asyncio.run(_clean_semantics())
    assert measured["before"]["acts"]["acts"] >= 1
    after_rows = {row["tool"]: row["count"] for row in measured["after"]["tools"]}
    assert after_rows == {"clean": 1}, (
        f"clean 没有清掉会话计量环（之后只剩 clean 自身那次调用）：{after_rows}"
    )
    assert measured["after"]["acts"]["acts"] == 0
    assert "error" in measured["failed"], "clean 之后 hpsi 应显式报错（组未就绪）"
    assert "cost" in measured["failed"]
    rows = {row["tool"]: row for row in measured["tail"]["tools"]}
    assert rows["hpsi"]["count"] == 1 and rows["hpsi"]["errors"] == 1, (
        "失败调用必须计进计量环（否则报告会假装一切正常）"
    )


@pytest.mark.timeout(1800)
def test_gpu_event_timing_is_measured_and_bounded() -> None:
    """GPU 轨 ``hpsi``：``cost.device_ms`` 非零（CUDA event 实测）且不超过墙钟。"""
    reason = gpu_skip_reason()
    if reason is not None:
        pytest.skip(reason)

    async def scenario() -> dict:
        async with Client(build_server()) as client:
            bridge = Bridge(client)
            opened = await bridge.call("init_session", backend="gpu", n_threads=1)
            session_id = str(opened["context"]["session_id"])
            try:
                await _scf(bridge, session_id)
                hpsi = await bridge.call("hpsi", session_id=session_id, ik=0)
            finally:
                await bridge.call("close", session_id=session_id)
        return {"opened": opened, "hpsi": hpsi}

    measured = asyncio.run(scenario())
    _assert_cost(measured["opened"], "init_session")  # 会话未建立：无 device 上下文
    _assert_cost(measured["hpsi"], "hpsi", device=True)
    cost = measured["hpsi"]["cost"]
    assert cost["clock"] == "perf_counter+device_sync"
    assert float(cost["device_ms"]) > 0.0, "device_ms 为 0 或负：事件计时没有量到 device 工作"
    assert float(cost["device_ms"]) <= float(cost["wall_ms"]) + 1.0, (
        "device_ms 超过墙钟：起点没有先排空设备（把上一次的核时间也算进来了）"
    )


@pytest.mark.timeout(1800)
def test_mpi_double_clock_opt_in_is_default_off(monkeypatch: pytest.MonkeyPatch) -> None:
    """MPI 双时钟：client 往返缺省即报；opt-in 只加估计，缺省 wire 帧序列逐字不变。"""
    reason = mpi_skip_reason()
    if reason is not None:
        pytest.skip(reason)

    from adm.rpc import ops
    from adm.session._mpi import process as mpi_process

    original = mpi_process.ServerProcess.call
    frames: list[tuple[int, tuple]] = []

    def recorder(self: object, op: int, fields: tuple = ()) -> tuple:
        frames.append((int(op), tuple(fields)))
        return original(self, op, fields)

    monkeypatch.setattr(mpi_process.ServerProcess, "call", recorder)

    async def scenario(meter_server: bool) -> dict:
        frames.clear()
        async with Client(build_server()) as client:
            bridge = Bridge(client)
            opened = await bridge.call(
                "init_session", backend="mpi", n_ranks=1, rpc_timeout=120.0,
                meter_server=meter_server,
            )
            assert "error" not in opened, opened.get("error")
            session_id = str(opened["context"]["session_id"])
            try:
                await bridge.call("session_status", session_id=session_id)
                report = (await bridge.call("performance_report", session_id=session_id))["data"]
            finally:
                await bridge.call("close", session_id=session_id)
        census = list(frames)
        return {"opened": opened, "rpc": report["rpc"], "frames": census}

    off = asyncio.run(scenario(False))
    on = asyncio.run(scenario(True))

    assert off["rpc"]["server_clock"]["opt_in"] is False
    assert off["rpc"]["server_clock"]["source"] == "unavailable"
    assert off["rpc"]["clock"] == "client_rpc_roundtrip"
    assert off["rpc"]["calls"] >= 1 and off["rpc"]["mean_ms"] >= 0.0
    assert off["rpc"]["by_op"], "client 往返逐操作码分解为空"
    assert on["rpc"]["server_clock"]["opt_in"] is True
    assert on["rpc"]["server_clock"]["exact"] is False, "客户端估计不能自称精确"
    assert float(on["rpc"]["server_clock"]["baseline_ms"]) > 0.0
    assert float(on["rpc"]["server_clock"]["estimate_ms"]) >= 0.0

    off_ops = [op for op, _fields in off["frames"]]
    on_ops = [op for op, _fields in on["frames"]]
    baseline = [int(ops.OP_FETCH_METADATA)] * 3
    assert off_ops[0] == int(ops.OP_INIT)
    assert on_ops[:4] == [int(ops.OP_INIT)] + baseline, (
        f"opt-in 只该在 INIT 后加 3 次空转基线探针，实际前四帧：{on_ops[:4]}"
    )
    assert on_ops[4:] == off_ops[1:], (
        f"opt-in 改了缺省帧序列：off={off_ops[1:]} on={on_ops[4:]}（默认帧必须逐位不变）"
    )
    assert on["frames"][0] == off["frames"][0], "INIT 帧载荷被计量旗标改了（默认帧必须逐位不变）"
    assert on["frames"][4:] == off["frames"][1:], "opt-in 改了后续帧的操作码或载荷"
    assert all(fields == () for _op, fields in on["frames"][1:4]), "基线探针不该带载荷"
