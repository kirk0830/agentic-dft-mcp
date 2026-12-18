"""wave-17：MPI 轨 ``execute_sequence`` 批量 RPC（``OP_EXEC_SEQUENCE``）验收测试。

覆盖：
1. MCP 层：MPI 轨一整步 N 次热点原语 tool 调用 = **1 次 RPC 帧**（rpc 计量 calls +1，
   by_op 出现 ``exec_sequence``），结果 metadata 与逐步调用逐字等价（剥掉 ``cost``）；
2. 数值等价性：批量 vs 逐步执行同一组 FFT 往返（``grid_to_g`` / ``g_to_grid``）后驻留场逐位一致；
3. 错误提前停手：子调用被服务端语义拒绝（status 0x0100）→ 立即返回错误、后续子调用不执行；
4. 回退：含 ``$prev`` 引用 / 非白名单 tool 的步骤仍走逐步路径（语义与 PoC 一致）；
5. 协议面：``MpiSession.batch_call`` 的多子调用单帧、白名单拒绝（0x0101）、早退与可恢复性。

缺 fastmcp / server 二进制 / mpirun / 动态库不全一律显式 skip（绝不假装通过）。
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path

import numpy as np  # noqa: I001  (必须先于 adm；见 mcp_cases 模块 docstring)

REPO_ROOT = Path(__file__).resolve().parents[3]
for _extra in (
    REPO_ROOT / "python",
    REPO_ROOT / "tests" / "python",
    REPO_ROOT / "tests" / "python" / "test_session",
    REPO_ROOT / "tests" / "python" / "test_gpu_session",
):
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

import pytest  # noqa: E402

pytest.importorskip("fastmcp", reason="MCP 端到端测试需要 fastmcp（pip extra: mcp）")
pytest.importorskip("msgpack", reason="MPI 批量 RPC 测试需要 rpc extra（msgpack codec）")

from adm.mcp._registry import default_registry  # noqa: E402
from adm.mcp.server import build_server  # noqa: E402
from adm.rpc import codec, ops  # noqa: E402
from adm.session import Session  # noqa: E402
from adm.session._mpi.transport import RpcStatusError  # noqa: E402
from fastmcp import Client  # noqa: E402
from mcp_server_cases import Bridge, mpi_skip_reason  # noqa: E402
from si_fixtures import SI_CELL_BOHR, SI_CUTOFF_HARTREE  # noqa: E402

pytestmark = pytest.mark.usefixtures("enable_all_groups")

#: 测试用 nband / expansion（≥2：Davidson ndim=2 契约；本套用例不跑 eigensolve 数值）。
NBAND = 4
EXPANSION = 2
#: 服务端语义拒绝状态（与 ``adm.session._mpi.transport.SEMANTIC_STATUS_BAND`` 同带：0x0100 起）。
HOT_NOT_READY = 0x0100
HOT_BAD_REQUEST = 0x0101


def _run(coroutine_factory):
    return asyncio.run(coroutine_factory())


def _payload(called: object) -> dict:
    text = "".join(
        block.text
        for block in getattr(called, "content", ())
        if getattr(block, "type", "") == "text"
    )
    return json.loads(text)


def _semantic(record: dict) -> dict:
    """剥掉计时 ``cost``（唯一允许的差异），供语义等价性比较。"""
    return {key: value for key, value in record.items() if key != "cost"}


def _server_binary() -> str:
    raw = os.environ.get("ADM_SERVER_BIN", "build-server/server/adm_compute_server")
    path = Path(raw)
    return str(path if path.is_absolute() else REPO_ROOT / path)


def _require_mpi() -> None:
    reason = mpi_skip_reason()
    if reason is not None:
        pytest.skip(reason)


def _rpc_calls(report: dict) -> int:
    return int(report["data"]["rpc"]["calls"])


def _by_op_calls(report: dict, name: str) -> int:
    for row in report["data"]["rpc"]["by_op"]:
        if row.get("op") == name:
            return int(row["calls"])
    return 0


async def _open_minimal_session(bridge: Bridge) -> tuple[str, int]:
    """setup + eigensolve/kb/rho/potential 分配的最小 MPI 会话（返回 session_id 与 npt）。"""
    opened = await bridge.call("init_session", backend="mpi", n_ranks=1, rpc_timeout=120.0)
    assert "error" not in opened, opened.get("error")
    session_id = str(opened["context"]["session_id"])
    cell = np.asarray(SI_CELL_BOHR, dtype=np.float64)
    setup = await bridge.call(
        "setup",
        session_id=session_id,
        lattice=cell.ravel().tolist(),
        cutoff=float(SI_CUTOFF_HARTREE),
        k_cart=[0.0, 0.0, 0.0],
    )
    assert "error" not in setup, setup.get("error")
    await bridge.call(
        "allocate_eigensolve", session_id=session_id, nband=NBAND, expansion_factor=EXPANSION
    )
    await bridge.call("allocate_kb", session_id=session_id, angular_momenta=[0, 1], natom=2)
    await bridge.call("allocate_rho", session_id=session_id)
    await bridge.call("allocate_potential", session_id=session_id)
    session = default_registry().get(session_id)
    npt = int(session.ngrid_x) * int(session.ngrid_y) * int(session.ngrid_z)
    return session_id, npt


# --------------------------------------------------------------------------------------
# MCP 层：N 次 tool 调用 = 1 次 RPC（rpc 计量实证）
# --------------------------------------------------------------------------------------


def test_execute_sequence_mpi_batch_rpc() -> None:
    """MPI 轨：5 次热点原语 tool 调用打包成 1 帧（rpc calls 只 +1），结果与逐步等价。"""
    _require_mpi()

    async def scenario() -> dict:
        async with Client(build_server()) as client:
            bridge = Bridge(client)
            session_id, _npt = await _open_minimal_session(bridge)
            try:
                await bridge.call("session_status", session_id=session_id)  # 预热元数据缓存
                calls = [
                    {"tool": "potential_grid", "args": {}},
                    {"tool": "grid_to_g", "args": {}},
                    {"tool": "g_to_grid", "args": {}},
                    {"tool": "potential_grid", "args": {}},
                    {"tool": "grid_to_g", "args": {}},
                ]
                before = await bridge.call("performance_report", session_id=session_id)
                seq = await bridge.call(
                    "execute_sequence", session_id=session_id, calls=calls, steps=1
                )
                after = await bridge.call("performance_report", session_id=session_id)
                direct = [
                    await bridge.call(call["tool"], session_id=session_id) for call in calls
                ]
                return {"seq": seq, "before": before, "after": after, "direct": direct}
            finally:
                await bridge.call("close", session_id=session_id)

    got = _run(scenario)
    seq = got["seq"]
    assert "error" not in seq, seq.get("error")
    assert seq["steps"] == 1 and seq["calls_per_step"] == 5
    rows = seq["results"][0]
    assert len(rows) == 5
    # 1 帧 = 只多 1 次 RPC（OP_EXEC_SEQUENCE）；逐 op 计量里出现 exec_sequence。
    assert _rpc_calls(got["after"]) - _rpc_calls(got["before"]) == 1, got["after"]["data"]["rpc"]
    assert (
        _by_op_calls(got["after"], "exec_sequence")
        - _by_op_calls(got["before"], "exec_sequence")
        == 1
    )
    for batch_row, direct_row in zip(rows, got["direct"], strict=True):
        assert _semantic(batch_row) == _semantic(direct_row)


# --------------------------------------------------------------------------------------
# 数值等价性：批量 vs 逐步（同一组 FFT 往返后驻留场逐位一致）
# --------------------------------------------------------------------------------------


def test_execute_sequence_mpi_numeric_equivalence() -> None:
    """批量与逐步执行同一 ``grid_to_g → g_to_grid → grid_to_g`` 序列：驻留场逐位一致。"""
    _require_mpi()

    async def scenario() -> dict:
        async with Client(build_server()) as client:
            bridge = Bridge(client)
            session_id, npt = await _open_minimal_session(bridge)
            try:
                ramp = np.arange(npt, dtype=np.float64) / float(max(npt, 1))
                pattern = {"real": (0.125 * ramp).tolist(), "imag": (0.0625 * ramp).tolist()}
                pushed = await bridge.call(
                    "push_field", session_id=session_id, field="rho_complex", data=pattern
                )
                assert "error" not in pushed, pushed.get("error")
                calls = [
                    {"tool": "grid_to_g", "args": {}},
                    {"tool": "g_to_grid", "args": {}},
                    {"tool": "grid_to_g", "args": {}},
                ]
                before = await bridge.call("performance_report", session_id=session_id)
                batch = await bridge.call(
                    "execute_sequence", session_id=session_id, calls=calls, steps=1
                )
                after = await bridge.call("performance_report", session_id=session_id)
                session = default_registry().get(session_id)
                batch_rho_g = np.asarray(session.rho_g()).copy()
                batch_rho_complex = np.asarray(session.rho_complex()).copy()
                await bridge.call(
                    "push_field", session_id=session_id, field="rho_complex", data=pattern
                )
                direct_rows = [
                    await bridge.call(call["tool"], session_id=session_id) for call in calls
                ]
                direct_rho_g = np.asarray(session.rho_g()).copy()
                direct_rho_complex = np.asarray(session.rho_complex()).copy()
                return {
                    "batch": batch,
                    "before": before,
                    "after": after,
                    "direct_rows": direct_rows,
                    "batch_rho_g": batch_rho_g,
                    "direct_rho_g": direct_rho_g,
                    "batch_rho_complex": batch_rho_complex,
                    "direct_rho_complex": direct_rho_complex,
                }
            finally:
                await bridge.call("close", session_id=session_id)

    got = _run(scenario)
    batch = got["batch"]
    assert "error" not in batch, batch.get("error")
    for batch_row, direct_row in zip(
        batch["results"][0], got["direct_rows"], strict=True
    ):
        assert _semantic(batch_row) == _semantic(direct_row)
    assert np.array_equal(got["batch_rho_g"], got["direct_rho_g"])
    assert np.array_equal(got["batch_rho_complex"], got["direct_rho_complex"])
    assert _rpc_calls(got["after"]) - _rpc_calls(got["before"]) == 1


# --------------------------------------------------------------------------------------
# 错误提前停手：子调用被服务端语义拒绝（status 0x0100）→ 立即返回错误
# --------------------------------------------------------------------------------------


def test_execute_sequence_mpi_early_exit_on_rejection() -> None:
    """未 allocate_potential：首条 potential_grid 被拒 → 立即停手（第 2 条不执行）。"""
    _require_mpi()

    async def scenario() -> dict:
        async with Client(build_server()) as client:
            bridge = Bridge(client)
            opened = await bridge.call("init_session", backend="mpi", n_ranks=1, rpc_timeout=120.0)
            session_id = str(opened["context"]["session_id"])
            try:
                cell = np.asarray(SI_CELL_BOHR, dtype=np.float64)
                await bridge.call(
                    "setup",
                    session_id=session_id,
                    lattice=cell.ravel().tolist(),
                    cutoff=float(SI_CUTOFF_HARTREE),
                    k_cart=[0.0, 0.0, 0.0],
                )
                await bridge.call("session_status", session_id=session_id)  # 预热元数据缓存
                calls = [
                    {"tool": "potential_grid", "args": {}},
                    {"tool": "potential_grid", "args": {}},
                ]
                before = await bridge.call("performance_report", session_id=session_id)
                seq = await bridge.call(
                    "execute_sequence", session_id=session_id, calls=calls, steps=1
                )
                after = await bridge.call("performance_report", session_id=session_id)
                alive = await bridge.call("session_status", session_id=session_id)
                return {"seq": seq, "before": before, "after": after, "alive": alive}
            finally:
                await bridge.call("close", session_id=session_id)

    got = _run(scenario)
    seq = got["seq"]
    assert seq["error"]["code"] == "execution_error"
    assert seq["step"] == 0 and seq["call"] == 0
    assert f"status=0x{HOT_NOT_READY:04x}" in seq["error"]["message"]
    assert "1 条子调用未执行" in seq["error"]["message"]
    assert seq["partial_results"] == [[]]
    # 提前停手仍只有 1 次 RPC；语义拒绝可恢复（连接与会话仍存活）。
    assert _rpc_calls(got["after"]) - _rpc_calls(got["before"]) == 1
    assert "error" not in got["alive"]


# --------------------------------------------------------------------------------------
# 回退逐步路径：$prev 引用 / 非白名单 tool
# --------------------------------------------------------------------------------------


def test_execute_sequence_mpi_falls_back_when_not_batchable() -> None:
    """含 $prev 引用或非白名单 tool 的步骤回退逐步路径（既有语义不变）。"""
    _require_mpi()

    async def scenario() -> dict:
        async with Client(build_server()) as client:
            bridge = Bridge(client)
            session_id, _npt = await _open_minimal_session(bridge)
            try:
                referenced = await bridge.call(
                    "execute_sequence",
                    session_id=session_id,
                    calls=[
                        {"tool": "session_status", "args": {}},
                        {
                            "tool": "potential_grid",
                            "args": {"session_id": "$prev[0].context.session_id"},
                        },
                    ],
                    steps=1,
                )
                unknown = await bridge.call(
                    "execute_sequence",
                    session_id=session_id,
                    calls=[
                        {"tool": "potential_grid", "args": {}},
                        {"tool": "no_such_tool", "args": {}},
                    ],
                    steps=1,
                )
                return {"referenced": referenced, "unknown": unknown}
            finally:
                await bridge.call("close", session_id=session_id)

    got = _run(scenario)
    referenced = got["referenced"]
    assert "error" not in referenced, referenced.get("error")
    first, second = referenced["results"][0]
    assert first["quantity"] == "session_status"
    assert second["quantity"] == "potential_grid_field"
    unknown = got["unknown"]
    assert unknown["error"]["code"] == "unknown_tool"
    assert unknown["step"] == 0 and unknown["call"] == 1


# --------------------------------------------------------------------------------------
# 协议面：MpiSession.batch_call 直接契约（单帧 / 白名单拒绝 / 早退 / 可恢复）
# --------------------------------------------------------------------------------------


def test_batch_call_direct_contract() -> None:
    """``batch_call`` 多子调用一帧、白名单拒绝（0x0101）、早退与可恢复性。"""
    _require_mpi()
    session = Session(backend="mpi", n_ranks=1, server_binary=_server_binary(), rpc_timeout=120.0)
    try:
        cell = np.asarray(SI_CELL_BOHR, dtype=np.float64)
        session.setup(cell.ravel(), float(SI_CUTOFF_HARTREE), np.zeros((1, 3), dtype=np.float64))
        impl = session._impl
        grid_call = (ops.OP_POTENTIAL_GRID, codec.encode_payload(ops.OP_POTENTIAL_GRID, []))
        to_g_call = (ops.OP_GRID_TO_G, codec.encode_payload(ops.OP_GRID_TO_G, [None, None]))
        # 未 allocate_potential：首条被拒（0x0100）⇒ 服务端停手，第二条不执行。
        early = impl.batch_call([grid_call, to_g_call])
        assert len(early) == 1
        status, _fields, message = codec.decode_reply(ops.OP_POTENTIAL_GRID, early[0])
        assert status == HOT_NOT_READY and "PREPARE_POTENTIAL" in message
        # 白名单：非热点子 op（CLEAN）整帧被拒（外层 0x0101，可恢复，连接仍活）。
        with pytest.raises(RpcStatusError) as caught:
            impl.batch_call([(ops.OP_CLEAN, codec.encode_payload(ops.OP_CLEAN, []))])
        assert caught.value.op == ops.OP_EXEC_SEQUENCE
        assert caught.value.status == HOT_BAD_REQUEST
        assert caught.value.recoverable is True
        # 备料后两条都成功；子回复与单发同 schema 可解。
        session.allocate_rho()
        session.allocate_potential()
        replies = impl.batch_call([grid_call, to_g_call])
        assert len(replies) == 2
        for (op, _request), reply in zip([grid_call, to_g_call], replies, strict=True):
            status, _fields, _message = codec.decode_reply(op, reply)
            assert status == 0
        impl.potential_grid()  # 可恢复：拒绝未拆链，会话原语照常可用
    finally:
        session.close()
