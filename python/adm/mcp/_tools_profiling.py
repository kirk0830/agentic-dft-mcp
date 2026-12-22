"""MCP tool 族：性能时间维观测（2 个）——``gantt_tool`` + ``flamegraph_tool``（ADR-0075 D7）。

**只读**：observer 只给既有写点事件/版本/计数器打时间戳（ADR-0072），不新增生产 wire / owner /
缓存 / 第二套版本失效，不改任何物理量；报告由 observer 的既有事件机械汇总而成。``flamegraph_tool``
spawn 有界子进程用 py-spy 采样**代表性 SCF**（非 attach server PID，非当前会话本身）。大输出
（events 全文 / SVG / HTML / 火焰图 SVG / raw / 热点 JSON 全文）落 scratch 路径回传，不内联
（ADR-0056 §3.2）。
"""

from __future__ import annotations

from typing import Any

from ._profiling import (
    DURATION_DEFAULT,
    EVENT_INLINE_DEFAULT,
    FLAMEGRAPH_OBSERVER_NAME,
    RATE_DEFAULT,
    observer_for,
    observer_of,
    sample_flamegraph,
)
from ._registry import default_registry
from ._wiring import backend_of, global_meta, wired

__all__ = ["SPEC", "flamegraph_tool", "gantt_tool"]


@wired
def gantt_tool(session_id: str, inline_events: int = EVENT_INLINE_DEFAULT) -> dict:
    """只读汇总**驻留会话**的跨步生命周期甘特（时间维观测：写点事件时间戳 + SVG/HTML 路径）。

    首次调用即在该会话实例上 arm 一个**只读 observer**（只给既有写点事件打时间戳：wfc 版本 /
    psinkr iFFT 计数 / 势写点版本与指纹 / 盒几何描述符 / context build_count；不新增生产 wire /
    owner / 缓存 / 第二套版本失效，不改任何物理量）；之后 agent 每跑一步，既有写事件被记录；再次
    调用返回累计事件、计数与甘特图路径。``clean``/``close`` 时 observer 自动卸下。

    步边界 = 每次 ``push_rho_complex`` 写入（每迭代势循环的首个既有写入；MCP 层无 driver 级钩子，
    不 monkeypatch 驱动）。无时间戳钩子处（FFT 工作区、``_stage`` 内部、内部表达式路径的 psinkr
    复用）如实标 ``unavailable``，不伪造轨迹。

    参数：
        session_id: 会话 id（经 ``init_session`` 登记）。
        inline_events: 内联回传的最近事件条数（缺省 64）；完整事件在 ``paths.events``。

    返回 ``data``：``events``（最近 ``inline_events`` 条）+ ``counts``（by_buffer / by_kind /
    row_event_counts）+ ``paths``（events JSON / SVG / HTML 的 scratch 路径）+ ``unavailable`` +
    ``key_rows`` / ``step_count`` / ``elapsed_s``。**只读**：调用前后驻留数组、版本、计数逐位不变。
    """
    session = default_registry().get(str(session_id))
    fresh = observer_of(str(session_id)) is None
    observer = observer_for(str(session_id), session)
    payload = observer.payload()
    artifacts = observer.render()
    events = payload["events"]
    limit = max(0, int(inline_events))
    data = {
        "observer": payload["observer"],
        "session_id": str(session_id),
        "backend": backend_of(session),
        "armed_now": fresh,
        "key_rows": payload["key_rows"],
        "unavailable": payload["unavailable"],
        "step_boundary": payload["step_boundary"],
        "step_count": len(payload["step_boundaries"]),
        "events_total": len(events),
        "events_inline": min(limit, len(events)),
        "events": events[-limit:] if limit else [],
        "counts": {
            "by_buffer": payload["event_counts_by_buffer"],
            "by_kind": payload["event_counts_by_kind"],
            "row_event_counts": artifacts["row_event_counts"],
        },
        "paths": {
            "events": artifacts["events_path"],
            "svg": artifacts["svg_path"],
            "html": artifacts["html_path"],
        },
        "render_unavailable": artifacts["render_unavailable"],
        "elapsed_s": payload["elapsed_s"],
    }
    return global_meta(
        "gantt_tool",
        gantt_tool,
        quantity="lifecycle_gantt",
        units="s",
        values=data,
        actions=("session_status", "performance_report"),
    )


@wired
def flamegraph_tool(
    session_id: str,
    route: str = "default",
    duration: float = DURATION_DEFAULT,
    rate: int = RATE_DEFAULT,
) -> dict:
    """采样代表性 SCF 子进程的 py-spy 火焰图与热点（时间维观测；独立子进程，非当前会话本身）。

    spawn **有界独立子进程**：``py-spy record --native`` 采样代表性 SCF 驱动（正交 2 原子 Si
    原胞 Γ-only、真实 SCF 原语链、少量步数；与 agent 当前驻留会话**完全解耦**，不 attach server
    PID，不读写会话态）。返回火焰图 SVG / raw folded 栈 / 热点 JSON 的 scratch **路径** + 有界
    内联热点排名（全文走路径，不内联）。采样的是工具驱动的代表性 SCF（真实 py-spy ``--native``
    采样覆盖 Python + C++ native 栈，非伪造/非 cProfile）；热点比例与 workload 无关故有指导意义，
    但**不是该会话本身**的采样。

    参数：
        session_id: 会话 id（经 ``init_session`` 登记；仅用于上下文与输出命名）。
        route: 代表性 SCF 算符路线（``default`` / ``reciprocal`` / ``kb_box_uniform`` /
            ``kb_box_spherical`` / ``vloc_sr_lr`` / ``full_h_box``）。
        duration: 采样时长上限（秒；缺省 10，上限 35，越界显式拒绝）。
        rate: 采样率上限（Hz；缺省 200，上限 200，越界显式拒绝）。

    返回 ``data``：``sampling``（实际 rate/duration 与上限、py-spy 路径）/ ``representative_scf``
    （子进程自报的迭代数/能量）/ ``hotspots``（有界内联排名，全文见 ``paths.hotspots``）/
    ``paths``（svg / raw / hotspots / driver）。**只读**：不新增 wire/owner，不改会话驻留态。
    """
    session = default_registry().get(str(session_id))
    sampled = sample_flamegraph(str(session_id), route=route, duration=duration, rate=rate)
    data = {
        "observer": FLAMEGRAPH_OBSERVER_NAME,
        "session_id": str(session_id),
        "backend": backend_of(session),
        "sampled": "representative_scf",
        "note": (
            "samples a representative SCF in an independent subprocess; "
            "NOT this agent session (async attach to a live session is a later increment)"
        ),
        "route": sampled["route"],
        "sampling": sampled["sampling"],
        "representative_scf": sampled["representative_scf"],
        "hotspots": sampled["hotspots"],
        "hotspots_inline_top": sampled["hotspots_inline_top"],
        "paths": sampled["paths"],
    }
    return global_meta(
        "flamegraph_tool",
        flamegraph_tool,
        quantity="flamegraph_hotspots",
        units="s",
        values=data,
        actions=("session_status", "performance_report"),
    )


#: ``server._SPEC`` 的登记（与 server.py 的表同形：tool 名 → (实现, 描述来源, 可供性, 组名)）。
#: 独立成表只为让 server.py 的代码行数硬门（ADR-0028 §1）不因新增登记而超限。
SPEC: dict[str, tuple[Any, Any, tuple[str, ...], str]] = {
    "gantt_tool": (
        gantt_tool,
        gantt_tool,
        ("session_status", "performance_report"),
        "validation",
    ),
    "flamegraph_tool": (
        flamegraph_tool,
        flamegraph_tool,
        ("session_status", "performance_report"),
        "validation",
    ),
}
