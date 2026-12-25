"""MCP tool：批量执行 tool 调用序列（录制-重放 PoC + MPI 批量 RPC，wave-17）。

Agent 已知调用顺序时，一次 ``execute_sequence`` 传回 call list，server 在进程内逐条复用
``_SPEC`` 里已注册的 tool 实现（即 ``@wired`` 原语），减少 MCP/RPC 往返。本 tool 只做调度与
引用解析，**禁**任何数值运算；每条子调用的返回仍是原 tool 的自描述 metadata。

**MPI 轨批量 RPC（wave-17）**：会话 backend 为 ``"mpi"`` 且某一步的**全部**子调用都落在
单 RPC 热点原语白名单（``_BATCH_ENCODERS``）里、又不含 ``$prev`` 引用时，该步编码成 **1 个**
``OP_EXEC_SEQUENCE`` 帧（server 侧循环分派），再用预取子回复驱动原 tool 实现构造 metadata
（与逐步路径逐字同形）。任一条件不满足 ⇒ 该步整体回退既有逐步路径（语义不变）。

批量路径的错误语义与逐步路径的唯一差别：子调用被服务端语义拒绝（status ≥ 0x0100）时 server
**立即停手**（卡「不继续后续子调用」），本 tool 回同构 ``error`` 段（``execution_error``，带
``step`` / ``call`` 与到该步为止的 ``partial_results``）；内核枚举非 OK（status ≤ 6）不是失败。
"""

from __future__ import annotations

import inspect
from typing import Any

from adm.scf.davidson import (
    DEFAULT_ENERGY_TOLERANCE,
    DEFAULT_EXPANSION_FACTOR,
    DEFAULT_MAX_ITERATIONS,
    DEFAULT_RESIDUAL_TOLERANCE,
)

from ._sequence import resolve_references
from ._wiring import session_of, tool_error

__all__ = ["execute_sequence"]

#: 批量路径的单条计划项：`(op, fields, encoded_payload, tool_name, resolved_args)`。
_BatchPlan = list[tuple[int, list[object], bytes, str, dict[str, Any]]]


def _rpc_ops() -> Any:
    """延迟 import ``adm.rpc.ops``：``adm.rpc`` 包 ``__init__`` 会拉 msgpack codec（纯 numpy
    或 threads-only 环境不得在 MCP 层导入期就需要它），故只在 MPI 批量路径内按需导入。"""
    from adm.rpc import ops

    return ops


def _spec() -> dict[str, tuple[Any, Any, tuple[str, ...], str]]:
    """延迟 import ``_SPEC``（避免 server ↔ tool 模块循环 import）。"""
    from .server import _SPEC

    return _SPEC


# ---- MPI 批量路径：白名单编码器（tool 参数 → 单条热点原语 RPC 的 fields） ------------------
def _optional_none(args: dict[str, Any], keys: tuple[str, ...]) -> bool:
    """可选键只能缺省或显式 None（批量路径不解析句柄/内联数组操作数，留给逐步路径）。"""
    return all(args.get(key) is None for key in keys)


def _encode_potential_grid(
    session: object, args: dict[str, Any]
) -> tuple[int, list[object]] | None:
    if set(args) != {"session_id"}:
        return None
    return _rpc_ops().OP_POTENTIAL_GRID, []


def _encode_accept_wfc(session: object, args: dict[str, Any]) -> tuple[int, list[object]] | None:
    if not set(args) <= {"session_id", "ik"}:
        return None
    return _rpc_ops().OP_ACCEPT_WFC, [int(args.get("ik", 0))]


def _encode_rayleigh_ritz(
    session: object, args: dict[str, Any]
) -> tuple[int, list[object]] | None:
    if not set(args) <= {"session_id", "ik", "nband"}:
        return None
    nband = args.get("nband")
    band = int(session.nband) if not nband else int(nband)  # type: ignore[attr-defined]
    return _rpc_ops().OP_RAYLEIGH_RITZ, [int(args.get("ik", 0)), band]


def _encode_eigensolve(session: object, args: dict[str, Any]) -> tuple[int, list[object]] | None:
    allowed = {
        "session_id",
        "ik",
        "nband",
        "energy_tolerance",
        "max_iterations",
        "expansion_factor",
        "max_subspace",
        "residual_tolerance",
    }
    if not set(args) <= allowed:
        return None
    ik = int(args.get("ik", 0))
    nband = args.get("nband")
    band = int(session.nband) if not nband else int(nband)  # type: ignore[attr-defined]
    subspace = args.get("max_subspace")
    if subspace is None:
        subspace = int(session.wave_count(ik))  # type: ignore[attr-defined]
    return _rpc_ops().OP_EIGENSOLVE, [
        ik,
        band,
        float(args.get("energy_tolerance", DEFAULT_ENERGY_TOLERANCE)),
        int(args.get("max_iterations", DEFAULT_MAX_ITERATIONS)),
        int(args.get("expansion_factor", DEFAULT_EXPANSION_FACTOR)),
        int(subspace),
        float(args.get("residual_tolerance", DEFAULT_RESIDUAL_TOLERANCE)),
    ]


def _encode_hpsi(session: object, args: dict[str, Any]) -> tuple[int, list[object]] | None:
    if not set(args) <= {"session_id", "ik", "psi", "result", "custom_contribution"}:
        return None
    if not _optional_none(args, ("psi", "result", "custom_contribution")):
        return None
    view = session.expression_view()  # type: ignore[attr-defined]
    if not bool(view.get("is_default")):
        return None
    return _rpc_ops().OP_HPSI, [int(args.get("ik", 0)), None, None]


def _encode_grid_to_g(session: object, args: dict[str, Any]) -> tuple[int, list[object]] | None:
    if not set(args) <= {"session_id", "field_grid", "field_g"}:
        return None
    if not _optional_none(args, ("field_grid", "field_g")):
        return None
    return _rpc_ops().OP_GRID_TO_G, [None, None]


def _encode_g_to_grid(session: object, args: dict[str, Any]) -> tuple[int, list[object]] | None:
    if not set(args) <= {"session_id", "field_g", "field_grid"}:
        return None
    if not _optional_none(args, ("field_g", "field_grid")):
        return None
    return _rpc_ops().OP_G_TO_GRID, [None, None]


#: tool 名 → 批量编码器。只收「单次调用恰对应一个热点原语 RPC、参数形态完全可判」的 tool；
#: 其余（力/应力/投影/数据平面/会话管理）自然回退逐步路径。
_BATCH_ENCODERS: dict[str, Any] = {
    "potential_grid": _encode_potential_grid,
    "accept_wfc": _encode_accept_wfc,
    "rayleigh_ritz": _encode_rayleigh_ritz,
    "eigensolve": _encode_eigensolve,
    "hpsi": _encode_hpsi,
    "grid_to_g": _encode_grid_to_g,
    "g_to_grid": _encode_g_to_grid,
}


def _has_reference(value: object) -> bool:
    """参数里是否含 ``$prev`` 引用（批量路径各子调用互不依赖，引用只能逐步路径）。"""
    if isinstance(value, str):
        return "$prev[" in value
    if isinstance(value, dict):
        return any(_has_reference(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return any(_has_reference(item) for item in value)
    return False


def _mpi_batch_host(session_id: str) -> tuple[object, object] | None:
    """``(facade_session, MpiSession)``；非 MPI / 未知会话 / 无批量面 ⇒ None（回退逐步路径）。"""
    if not session_id:
        return None
    try:
        session = session_of(session_id)
    except LookupError:
        return None
    if str(getattr(session, "backend", "")) != "mpi":
        return None
    impl = getattr(session, "_impl", None)
    for name in ("batch_call", "prime_sub_reply", "clear_sub_reply"):
        if not callable(getattr(impl, name, None)):
            return None
    return session, impl


def _batch_plan(
    session: object, calls: list[dict[str, Any]], session_id: str
) -> _BatchPlan | None:
    """整步可批量则返回逐项计划；任一 call 不可批量（未知 tool/有引用/参数形态不符）⇒ None。"""
    from adm.rpc import codec

    plan: _BatchPlan = []
    for call in calls:
        if not isinstance(call, dict):
            return None
        tool_name = str(call.get("tool", ""))
        encoder = _BATCH_ENCODERS.get(tool_name)
        if encoder is None:
            return None
        raw_args = call.get("args") or {}
        if not isinstance(raw_args, dict) or _has_reference(raw_args):
            return None
        args = dict(raw_args)
        if "session_id" not in args:
            args["session_id"] = session_id
        if str(args.get("session_id", "")) != str(session_id):
            return None
        try:
            request = encoder(session, args)
            if request is None:
                return None
            op, fields = request
            encoded = codec.encode_payload(int(op), list(fields))
        except Exception:  # noqa: BLE001 任一编码/形态问题都回退逐步路径（那里报错语义不变）
            return None
        plan.append((int(op), list(fields), encoded, tool_name, args))
    return plan


def _batch_error(
    message: str, session_id: str, step_idx: int, call_idx: int, partial: list[list[Any]]
) -> dict:
    record = tool_error(
        "execute_sequence",
        "execution_error",
        message,
        session_id=session_id,
        actions=("session_status", "inspect_field"),
    )
    record.update({"step": step_idx, "call": call_idx, "partial_results": partial})
    return record


async def _run_batch_step(
    impl: object,
    plan: _BatchPlan,
    spec: dict[str, tuple[Any, Any, tuple[str, ...], str]],
    session_id: str,
    step_idx: int,
    all_results: list[list[Any]],
) -> tuple[list[Any] | None, dict | None]:
    """一帧批量执行一整步：返回 ``(step_results, None)`` 或 ``(None, error_record)``。"""
    from adm.rpc import codec

    try:
        replies = impl.batch_call([(op, encoded) for op, _fields, encoded, _tool, _args in plan])  # type: ignore[attr-defined]
    except Exception as error:  # noqa: BLE001 整帧被拒（如外层 status=0x0101）：同构 error 段
        return None, _batch_error(
            f"{type(error).__name__}: {error}（整帧批量请求被拒，无单条子调用定位）",
            session_id,
            step_idx,
            -1,
            all_results,
        )
    complete = len(replies) == len(plan)
    if len(replies) > len(plan):
        return None, _batch_error(
            f"批量回复条数 {len(replies)} 超过子调用数 {len(plan)}（协议异常）",
            session_id,
            step_idx,
            -1,
            all_results,
        )
    results: list[Any] = []
    for index, reply_payload in enumerate(replies if complete else replies[:-1]):
        op, fields, _encoded, tool_name, args = plan[index]
        impl.prime_sub_reply(op, fields, codec.decode_reply(op, reply_payload))  # type: ignore[attr-defined]
        fn = spec[tool_name][0]
        try:
            result = fn(**args)
            if inspect.isawaitable(result):
                result = await result
        except Exception as error:  # noqa: BLE001 统一翻成同构 error 段（同逐步路径）
            impl.clear_sub_reply()  # type: ignore[attr-defined]
            return None, _batch_error(
                f"{type(error).__name__}: {error}",
                session_id,
                step_idx,
                index,
                all_results + [results],
            )
        if impl.clear_sub_reply():  # type: ignore[attr-defined]
            return None, _batch_error(
                f"批量序列第 {index} 条子调用（{tool_name}）未消费预取子回复"
                "（参数形态与批量编码不符）",
                session_id,
                step_idx,
                index,
                all_results + [results],
            )
        results.append(result)
    if not complete:
        failed = len(replies) - 1
        op, _fields, _encoded, tool_name, _args = plan[failed]
        status, _out, message = codec.decode_reply(op, replies[failed])
        return None, _batch_error(
            f"批量序列第 {failed} 条子调用（{tool_name}）被服务端拒绝："
            f"status=0x{status:04x}：{message}；其后 {len(plan) - len(replies)} 条子调用未执行",
            session_id,
            step_idx,
            failed,
            all_results + [results],
        )
    return results, None


async def execute_sequence(
    session_id: str = "",
    calls: list[dict[str, Any]] | None = None,
    steps: int = 1,
) -> dict:
    """批量执行 tool 调用序列（录制-重放），MPI 轨自动走批量 RPC。

    Args
        session_id: 会话 ID（所有未显式给 ``session_id`` 的子调用共享它）。
        calls: 调用列表，每项 ``{"tool": "tool_name", "args": {...}}``；args 里可用
            ``$prev[i].field``（支持 ``$prev[i].a.b`` 嵌套路径）引用同一步序列里第 i 条
            调用返回值的该字段（整份返回用 ``$prev[i]``），逗号分隔多个引用拼成 list。
        steps: 重复执行次数（默认 1 = 执行一次序列）；每次重复内引用只指本次重复的前序结果。

    Returns
        ``{"steps": int, "calls_per_step": int, "results": [[step1_result, ...], ...]}``；
        子调用失败（未知 tool / 引用解析错 / 执行异常）时回同构 ``error`` 段，并带
        ``step`` / ``call`` 定位（执行异常另带 ``partial_results``）。

    MPI 轨批量 RPC（wave-17）：某一步的全部子调用都在单 RPC 热点原语白名单里、且不含
    ``$prev`` 引用时，该步打包成 **1 个** ``OP_EXEC_SEQUENCE`` 帧一次执行（N 次调用 = 1 次
    RPC），结果 metadata 与逐步路径同形；否则该步回退逐步路径。服务端语义拒绝（status ≥
    0x0100）时批量路径提前停手：返回 ``error.code="execution_error"``，``call`` = 被拒子调用
    下标，``partial_results`` 含到该步已成功的子结果，其后子调用未执行。
    """
    if calls is None:
        return tool_error(
            "execute_sequence",
            "bad_argument",
            "calls 必填：调用列表，每项 {\"tool\": \"tool_name\", \"args\": {...}}",
            session_id=session_id,
            actions=("session_status", "inspect_field"),
        )
    if int(steps) < 1:
        return tool_error(
            "execute_sequence",
            "bad_argument",
            f"steps 必须 >= 1，收到 {steps}",
            session_id=session_id,
            actions=("session_status", "inspect_field"),
        )

    spec = _spec()
    host = _mpi_batch_host(session_id)
    all_results: list[list[Any]] = []
    for step_idx in range(int(steps)):
        plan = None if host is None else _batch_plan(host[0], calls, session_id)
        if plan is not None:
            batch_results, error = await _run_batch_step(
                host[1], plan, spec, session_id, step_idx, all_results
            )
            if error is not None:
                return error
            assert batch_results is not None  # error is None ⇒ 结果已就绪
            all_results.append(batch_results)
            continue
        step_results: list[Any] = []
        for call_idx, call in enumerate(calls):
            tool_name = str(call.get("tool", ""))
            raw_args = call.get("args") or {}
            try:
                resolved_args = resolve_references(dict(raw_args), step_results)
            except ValueError as error:
                record = tool_error(
                    "execute_sequence",
                    "bad_reference",
                    str(error),
                    session_id=session_id,
                    actions=("session_status", "inspect_field"),
                )
                record.update({"step": step_idx, "call": call_idx})
                return record
            if "session_id" not in resolved_args and session_id:
                resolved_args["session_id"] = session_id
            if tool_name not in spec:
                record = tool_error(
                    "execute_sequence",
                    "unknown_tool",
                    f"Unknown tool: {tool_name}",
                    session_id=session_id,
                    actions=("session_status", "inspect_field"),
                )
                record.update({"step": step_idx, "call": call_idx})
                return record
            fn = spec[tool_name][0]
            try:
                result = fn(**resolved_args)
                if inspect.isawaitable(result):
                    result = await result
            except Exception as error:  # noqa: BLE001 统一翻成同构 error 段
                record = tool_error(
                    "execute_sequence",
                    "execution_error",
                    f"{type(error).__name__}: {error}",
                    session_id=session_id,
                    actions=("session_status", "inspect_field"),
                )
                record.update(
                    {"step": step_idx, "call": call_idx, "partial_results": all_results}
                )
                return record
            step_results.append(result)
        all_results.append(step_results)

    return {
        "steps": int(steps),
        "calls_per_step": len(calls),
        "results": all_results,
    }
