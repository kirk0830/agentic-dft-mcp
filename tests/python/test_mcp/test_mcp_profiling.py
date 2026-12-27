"""C17/C18 门：MCP 性能时间维观测工具（ADR-0075 D7）。

**C17 ``gantt_tool``（跨步生命周期甘特，只读 observer）**

**被测路径（全部走 ``tools/call``；测试扮演 agent，不在测试里绕过 tool 面）**

1. **注册与 metadata 契约**：``_SPEC`` 加行（validation 组）→ ``register`` 挂载；回传
   ``quantity=lifecycle_gantt`` / ``units=s`` / ``affordances=(session_status, performance_report)``
   + ``cost``；SVG/HTML/events 落 scratch 路径，大输出不内联。
2. **只读门**：arm + 两次 ``gantt_tool`` 调用前后驻留物理量（wfc / rho / 三势 / evals）、写点版本、
   ``_vloc_g_fingerprint`` 与 impl 属性集合**逐位不变**；observer 只包本会话实例方法（不碰类/模块）。
3. **事件源 = 既有写事件**（ADR-0072）：``push_rho_complex`` 步边界、``push_wfc``/``accept_wfc``
   的 wfc 版本与 psinkr 作废、势写点版本变化才 invalidate；无钩子处（``fft_workspace`` /
   ``_stage`` 内部 / 内部表达式 psinkr 复用）如实标 unavailable，不伪造事件。
4. **跨步生命周期**：盒几何/盒缓存/rank 计划/vloc_lr_g/psinkr 的 alloc → reuse-hit → refresh →
   invalidate → clean release 全轨迹。
5. **arm/卸下 + 无新 wire 见证**：首调 arm，``clean`` 保留 observer，``close`` 卸下并还原实例方法；
   ``performance_report`` 的 transport 账不变（threads 无 rpc），且 ``gantt_tool`` 自身被 wired 计量。
6. **未知会话**：同构错误 metadata（``unknown_session`` + affordances）。

**C18 ``flamegraph_tool``（py-spy 火焰图，spawn 有界子进程采样代表性 SCF）**

7. **注册与 metadata 契约**：``_SPEC`` 加行（validation 组）+ ``quantity=flamegraph_hotspots`` /
   ``units=s`` / affordances / ``cost``；采样的是**独立子进程里的代表性 SCF**（非该会话本身，
   如实注明）。
8. **真实 py-spy 采样（非伪造）**：raw folded 栈含驱动/``adm`` 帧与 native ``adm::`` 符号；
   SVG 是 py-spy flamegraph 输出；热点 JSON 复用 ``summarize`` 且全文落路径，内联排名有界。
9. **spawn 有界与安全**：duration/rate 越界显式拒绝；输出落 scratch（不污染 HOME）；会话驻留态
   逐位不变；server 自身未被 ptrace attach（``TracerPid == 0``）且调用后仍可服务。

**禁计时断言**：只断言事件/计数/路径/逐位态/产物内容，不断言墙钟或耗时数值（ADR-0075 D6 / 0069 D6）。

运行（abk-py + MCP SDK）：

    python -m pytest tests/python/test_mcp/test_mcp_profiling.py -q
"""

from __future__ import annotations

import asyncio
import json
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

from adm.io import read_upf  # noqa: E402
from adm.mcp._profiling import (  # noqa: E402
    DURATION_DEFAULT,
    DURATION_MAX,
    FLAMEGRAPH_OBSERVER_NAME,
    HOTSPOT_INLINE_TOP,
    HOTSPOT_TOP,
    KEY_ROWS,
    RATE_DEFAULT,
    RATE_MAX,
    observer_of,
)
from adm.mcp._registry import default_registry  # noqa: E402
from adm.mcp.server import _SPEC, TOOL_NAMES, build_server  # noqa: E402
from adm.session import (  # noqa: E402
    Session,
    _potential_group,
    _psinkr,
    init_pwproj_tables,
    set_positions_charges,
)
from fastmcp import Client  # noqa: E402
from mcp_server_cases import Bridge, close_all_sessions  # noqa: E402

pytestmark = pytest.mark.usefixtures("enable_all_groups")

LATTICE = 8.0
CUTOFF = 1.0
RC = 2.5
ETA = 15.0
SI_PP = REPO_ROOT / "tests" / "data" / "Si.pz-n-nc.UPF"
WRAPPED_NAMES = ("push_rho_complex", "push_wfc", "close", "clean")
INLINE_DEFAULT = 64


@pytest.fixture(autouse=True)
def _release_sessions():
    """每用例收尾：关会话（顺带卸下 observer）+ 清备料/会话槽表。"""
    yield
    close_all_sessions()


def _run(coroutine_factory):
    return asyncio.run(coroutine_factory())


async def _open_session(bridge: Bridge) -> tuple[object, str, object, int, int]:
    """经 MCP ``init_session`` 开 threads 会话并备料（setup + 四组 + 力组 + pwproj 表；不建盒）。"""
    opened = await bridge.call("init_session", backend="threads", n_threads=1)
    session_id = str(opened["context"]["session_id"])
    session = default_registry().get(session_id)
    upf = read_upf(SI_PP)
    angular = np.array(
        [int(item["angular_momentum"]) for item in upf["nonlocal"]["beta"]], dtype=np.int32
    )
    nmesh = int(np.asarray(upf["mesh"]["r"]).size)
    session.setup((np.eye(3) * LATTICE).ravel(), CUTOFF, np.zeros((1, 3)))
    session.allocate_eigensolve(2, 2)
    session.allocate_kb(angular, 1)
    session.allocate_rho()
    session.allocate_potential()
    session.allocate_forces(
        1, [angular], [nmesh], np.zeros(1, dtype=np.uint8), np.zeros(1, dtype=np.int32), 4.0
    )
    set_positions_charges(session, np.array([[4.0, 4.0, 4.0]]), np.array([4.0]))
    init_pwproj_tables(session, [upf])
    ng = int(session.map_wave(0).ngmax)
    session.push_kinetic(0, np.linspace(0.1, 2.0, ng))
    npt = int(session.ngrid_x) * int(session.ngrid_y) * int(session.ngrid_z)
    return session, session_id, upf, npt, ng


def _snapshot(session: object) -> dict:
    """驻留物理量 + 既有写点版本/计数 + impl 属性集合快照（逐位比较用）。"""
    impl = getattr(session, "_impl", session)
    return {
        "wfc": session.wfc(0).copy(),
        "evals": session.evals(0).copy(),
        "rho_grid": session.rho_grid().copy(),
        "rho_complex": session.rho_complex().copy(),
        "vh_g": session.vh_g().copy(),
        "vxc_grid": session.vxc_grid().copy(),
        "vloc_g": session.vloc_g().copy(),
        "wfc_version": int(_psinkr.wfc_version_of(impl, 0)),
        "potential_versions": {
            field: _potential_group.potential_version_of(impl, field)
            for field in ("vh", "vxc", "vloc_lr_write")
        },
        "vloc_fingerprint": getattr(impl, "_vloc_g_fingerprint", None),
        "impl_attrs": sorted(vars(impl)),
        "slot_absent": getattr(impl, _potential_group._SLOT_ATTR, None) is None,
    }


def _assert_bitwise_same(before: dict, after: dict) -> None:
    for key, value in before.items():
        other = after[key]
        if isinstance(value, np.ndarray):
            assert np.array_equal(value, other), f"{key} 被 gantt_tool 改动（非逐位）"
        else:
            assert value == other, f"{key} 被 gantt_tool 改动：{value!r} → {other!r}"


def test_gantt_registration_and_metadata_contract() -> None:
    """``_SPEC`` 加行（validation 组）+ 回传 metadata 五要素 + 产物落路径不内联。"""

    async def scenario():
        async with Client(build_server()) as client:
            bridge = Bridge(client)
            opened = await bridge.call("init_session", backend="threads", n_threads=1)
            session_id = str(opened["context"]["session_id"])
            first = await bridge.call("gantt_tool", session_id=session_id)
            second = await bridge.call("gantt_tool", session_id=session_id)
            return first, second, session_id

    assert "gantt_tool" in TOOL_NAMES
    assert _SPEC["gantt_tool"][2] == ("session_status", "performance_report")
    assert _SPEC["gantt_tool"][3] == "validation"
    first, second, session_id = _run(scenario)
    assert first["quantity"] == "lifecycle_gantt"
    assert first["units"] == "s"
    assert "cost" in first, "wired 未装 cost 计量"
    assert [item["action"] for item in first["affordances"]] == [
        "session_status",
        "performance_report",
    ]
    data = first["data"]
    assert data["observer"] == "mcp_profiling_gantt"
    assert data["session_id"] == session_id
    assert data["backend"] == "threads"
    assert data["key_rows"] == list(KEY_ROWS)
    assert data["armed_now"] is True, "首调必须 arm observer"
    assert second["data"]["armed_now"] is False, "已 arm 时不得重复 arm"
    paths = data["paths"]
    for name in ("events", "svg", "html"):
        assert Path(paths[name]).exists(), f"缺产物 {name}"
    assert Path(paths["svg"]).read_text().lstrip().startswith(("<?xml", "<svg"))
    html = Path(paths["html"]).read_text()
    assert "<svg" in html and "not fabricated" in html
    assert json.loads(Path(paths["events"]).read_text())["events"] == data["events"]
    assert data["events_inline"] <= INLINE_DEFAULT
    assert len(data["events"]) == data["events_inline"]
    assert data["render_unavailable"] == ""


def test_gantt_readonly_physics_bitwise_unchanged() -> None:
    """arm + 两次 gantt_tool 调用前后驻留物理量/版本/指纹/impl 属性逐位不变。"""

    async def scenario():
        async with Client(build_server()) as client:
            bridge = Bridge(client)
            session, session_id, _upf, npt, _ng = await _open_session(bridge)
            session.push_wfc(0, np.ones((2, int(session.map_wave(0).ngmax)), dtype=np.complex128))
            session.push_rho_complex(np.full(npt, 0.5, dtype=np.complex128))
            session.push_vh_g(np.full(npt, 0.1, dtype=np.complex128))
            session.push_vxc_grid(np.full(npt, 0.2, dtype=np.float64))
            session.push_vloc_g(np.full(npt, 0.3, dtype=np.complex128))
            before = _snapshot(session)
            await bridge.call("gantt_tool", session_id=session_id)
            armed = _snapshot(session)
            await bridge.call("gantt_tool", session_id=session_id)
            after = _snapshot(session)
            return before, armed, after

    before, armed, after = _run(scenario)
    _assert_bitwise_same(before, armed)
    _assert_bitwise_same(before, after)


def test_gantt_events_from_existing_write_events_and_unavailable() -> None:
    """步边界/势写点/wfc 版本事件来自既有写事件；unavailable 如实标不伪造。"""

    async def scenario():
        async with Client(build_server()) as client:
            bridge = Bridge(client)
            session, session_id, _upf, npt, ng = await _open_session(bridge)
            first = await bridge.call("gantt_tool", session_id=session_id)
            rho = np.zeros(npt, dtype=np.complex128)
            session.push_rho_complex(rho)
            session.push_rho_complex(rho)
            session.push_vh_g(np.full(npt, 0.1, dtype=np.complex128))
            session.push_vxc_grid(np.full(npt, 0.2, dtype=np.float64))
            session.push_wfc(0, np.ones((2, ng), dtype=np.complex128))
            second = await bridge.call("gantt_tool", session_id=session_id)
            return first, second

    first, second = _run(scenario)
    assert first["data"]["events_total"] == 0
    data = second["data"]
    assert data["step_count"] == 2, "步边界 = 每次 push_rho_complex 写入"
    assert data["counts"]["by_buffer"]["_scf_boundary"] == 2
    assert data["counts"]["by_buffer"]["rho"] == 2
    assert data["counts"]["by_kind"]["marker"] == 2
    primitives = {event["primitive"] for event in data["events"]}
    assert {"push_rho_complex", "push_vh_g", "push_vxc_grid", "push_wfc"} <= primitives
    # 势写点版本变化才 invalidate（既有 note_potential_write 事件）；wfc 版本 bump 作废 psinkr
    assert data["counts"]["by_buffer"]["potential_slots"] == 2
    assert data["counts"]["by_buffer"]["potential_total_g"] == 2
    assert data["counts"]["by_buffer"]["psinkr"] == 1
    kinds = {event["kind"] for event in data["events"]}
    assert {"marker", "refresh", "invalidate"} <= kinds
    # 无钩子处如实标 unavailable，且不伪造该行事件
    unavailable = data["unavailable"]
    assert {"fft_workspace", "stage_internals", "psinkr_internal_reuse"} <= set(unavailable)
    assert "fft_workspace" not in data["counts"]["by_buffer"]
    assert data["counts"]["row_event_counts"]["fft_workspace"] == {}
    svg = Path(data["paths"]["svg"]).read_text()
    assert "not fabricated" in svg and "fft_workspace" in svg
    assert "not fabricated" in Path(data["paths"]["html"]).read_text()


def test_gantt_cross_step_lifecycle_build_reuse_invalidate_release() -> None:
    """跨步生命周期轨迹：alloc → reuse-hit → refresh → invalidate → clean release。"""

    async def scenario():
        async with Client(build_server()) as client:
            bridge = Bridge(client)
            session, session_id, upf, npt, ng = await _open_session(bridge)
            await bridge.call("gantt_tool", session_id=session_id)  # arm（此刻尚未建盒表）
            session.allocate_boxes(
                np.array([RC]), eta=ETA, spherical_radial_order=6, spherical_angular_order=7
            )
            session.init_box_cache([upf])
            session.init_box_cache([upf])
            session.init_box_rank_plan()
            session.push_vloc_g(np.full(npt, 0.3, dtype=np.complex128))
            session.init_vloc_lr_g("mask")
            session.init_vloc_lr_g("mask")
            session.push_wfc(0, np.ones((2, ng), dtype=np.complex128))
            session.ensure_psinkr(0, 0)
            session.ensure_psinkr(0, 0)
            session.allocate_boxes(np.array([RC * 1.2]), eta=ETA)
            built = await bridge.call("gantt_tool", session_id=session_id)
            session.clean()
            cleaned = await bridge.call("gantt_tool", session_id=session_id)
            return built, cleaned

    built, cleaned = _run(scenario)
    rows = built["data"]["counts"]["row_event_counts"]
    assert rows["box_geometry"] == {"alloc": 1, "refresh": 1}, "盒几何 alloc → 描述符变 refresh"
    assert rows["box_s1"] == {"alloc": 1, "reuse-hit": 1}, "S1 样条 build → 同键 reuse-hit"
    assert rows["box_s2"]["alloc"] == 2 and rows["box_s2"]["reuse-hit"] == 1
    assert rows["wfc"] == {"refresh": 1}
    assert rows["psinkr"] == {"invalidate": 1, "refresh": 1, "reuse-hit": 1}
    assert rows["potential_total_g"] == {"invalidate": 1}
    by_buffer = built["data"]["counts"]["by_buffer"]
    assert by_buffer["box_rank_plan"] == 1, "rank 计划 alloc 事件"
    assert by_buffer["vloc_lr_g"] == 2, "vloc_lr_g build → 同键 reuse-hit"
    vloc_kinds = [
        event["kind"] for event in built["data"]["events"] if event["buffer"] == "vloc_lr_g"
    ]
    assert vloc_kinds == ["alloc", "reuse-hit"]
    kinds = set(built["data"]["counts"]["by_kind"])
    assert {"alloc", "reuse-hit", "refresh", "invalidate"} <= kinds
    cleaned_kinds = cleaned["data"]["counts"]["by_kind"]
    assert cleaned_kinds.get("release", 0) >= 5, "clean 释放已分配缓冲（release 事件）"
    assert cleaned["data"]["armed_now"] is False, "clean 不应卸下 observer"


def test_gantt_arm_clean_close_no_new_wire_and_class_untouched() -> None:
    """arm/卸下生命周期 + 无新 wire 见证（transport 账不变、类方法未被改）+ 大输出走路径。"""

    class_method_before = Session.push_rho_complex

    async def scenario():
        async with Client(build_server()) as client:
            bridge = Bridge(client)
            session, session_id, _upf, npt, _ng = await _open_session(bridge)
            report_before = await bridge.call("performance_report", session_id=session_id)
            first = await bridge.call("gantt_tool", session_id=session_id)
            report_after = await bridge.call("performance_report", session_id=session_id)
            armed_names = [name for name in WRAPPED_NAMES if name in session.__dict__]
            observer_armed = observer_of(session_id) is not None
            session.push_rho_complex(np.zeros(npt, dtype=np.complex128))
            for _ in range(40):
                session.push_rho_complex(np.zeros(npt, dtype=np.complex128))
            big = await bridge.call("gantt_tool", session_id=session_id)
            await bridge.call("close", session_id=session_id)
            return {
                "first": first,
                "big": big,
                "report_before": report_before,
                "report_after": report_after,
                "armed_names": armed_names,
                "observer_armed": observer_armed,
                "observer_after_close": observer_of(session_id) is not None,
                "wrappers_left": [name for name in WRAPPED_NAMES if name in session.__dict__],
            }

    out = _run(scenario)
    assert Session.push_rho_complex is class_method_before, "observer 禁改类方法"
    assert out["observer_armed"] is True
    assert set(out["armed_names"]) == set(WRAPPED_NAMES)
    assert out["observer_after_close"] is False
    assert out["wrappers_left"] == [], "close 后实例方法必须还原"
    assert out["first"]["data"]["armed_now"] is True
    # 无新 wire：bulk transport 账不变，threads 轨无 rpc 段；gantt_tool 自身被 wired 计量
    before_t = out["report_before"]["data"]["transport"]
    after_t = out["report_after"]["data"]["transport"]
    assert before_t["exports"] == after_t["exports"] == 0
    assert before_t["imports"] == after_t["imports"] == 0
    assert "rpc" not in out["report_after"]["data"]
    tool_names = [row["tool"] for row in out["report_after"]["data"]["tools"]]
    assert "gantt_tool" in tool_names
    # 大输出走路径不内联：事件全文落 JSON 文件，内联截断到缺省上限
    big = out["big"]["data"]
    assert big["events_total"] >= 80
    assert big["events_inline"] == INLINE_DEFAULT
    assert len(big["events"]) == INLINE_DEFAULT
    assert big["step_count"] == 41
    full = json.loads(Path(big["paths"]["events"]).read_text())
    assert len(full["events"]) == big["events_total"]
    assert Path(big["paths"]["svg"]).stat().st_size > 0


def test_gantt_unknown_session_is_error_metadata() -> None:
    """未知 session → 同构错误 metadata（unknown_session + affordances），不抛给 MCP 框架。"""

    async def scenario():
        async with Client(build_server()) as client:
            bridge = Bridge(client)
            return await bridge.call("gantt_tool", session_id="missing")

    record = _run(scenario)
    assert record["error"]["code"] == "unknown_session"
    assert record["affordances"], "错误面必须带下一步 affordances"
    assert "cost" in record


# ---- C18：flamegraph_tool（spawn 有界子进程 py-spy 采样代表性 SCF） -------------------


def _tracer_pid() -> int:
    """本进程的 ``TracerPid``（0 = 未被 ptrace attach；server 自身安全见证）。"""
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("TracerPid:"):
            return int(line.split(":", 1)[1].strip())
    return 0


def test_flamegraph_registration_metadata_and_real_sampling() -> None:
    """``_SPEC`` validation 组 + 真实 py-spy 采样（native 栈非伪造）+ 大输出走路径 + 只读/安全。"""

    assert "flamegraph_tool" in TOOL_NAMES
    assert _SPEC["flamegraph_tool"][2] == ("session_status", "performance_report")
    assert _SPEC["flamegraph_tool"][3] == "validation"
    assert DURATION_MAX <= 35.0 and RATE_MAX <= 200
    assert DURATION_DEFAULT <= DURATION_MAX and RATE_DEFAULT <= RATE_MAX
    tracer_before = _tracer_pid()

    async def scenario():
        async with Client(build_server()) as client:
            bridge = Bridge(client)
            session, session_id, _upf, npt, ng = await _open_session(bridge)
            session.push_wfc(0, np.ones((2, ng), dtype=np.complex128))
            session.push_rho_complex(np.full(npt, 0.5, dtype=np.complex128))
            before = _snapshot(session)
            record = await bridge.call(
                "flamegraph_tool",
                session_id=session_id,
                route="default",
                duration=5.0,
                rate=100,
            )
            after = _snapshot(session)
            status = await bridge.call("session_status", session_id=session_id)
            return record, before, after, status, session_id

    record, before, after, status, session_id = _run(scenario)
    assert "error" not in record, record.get("error")
    assert record["quantity"] == "flamegraph_hotspots"
    assert record["units"] == "s"
    assert "cost" in record, "wired 未装 cost 计量"
    assert [item["action"] for item in record["affordances"]] == [
        "session_status",
        "performance_report",
    ]
    data = record["data"]
    assert data["observer"] == FLAMEGRAPH_OBSERVER_NAME
    assert data["session_id"] == session_id
    assert data["backend"] == "threads"
    assert data["sampled"] == "representative_scf"
    assert "independent subprocess" in data["note"] and "NOT this agent session" in data["note"]
    assert data["route"] == "default"
    # spawn 有界：实际 rate/duration 不越上限（沿 B19 预算）
    sampling = data["sampling"]
    assert sampling["native"] is True
    assert sampling["rate_hz"] <= RATE_MAX and sampling["duration_s"] <= DURATION_MAX
    assert sampling["target"] == "representative_scf_subprocess"
    # 真实 SCF 跑过（子进程驱动自报迭代数/能量，非合成 microbenchmark）
    rep = data["representative_scf"]
    assert rep["system"] == "si-cubic"
    assert rep["route"] == "default"
    assert rep["iterations"] >= 1
    assert rep["nband"] == 4 and rep["nk"] == 1
    # 产物路径存在且是真实 py-spy 输出（SVG + raw folded 栈）
    paths = data["paths"]
    for name in ("svg", "raw", "hotspots", "driver"):
        assert Path(paths[name]).is_file(), f"缺产物 {name}"
    svg = Path(paths["svg"]).read_text()
    assert svg.lstrip().startswith(("<?xml", "<svg"))
    raw_lines = Path(paths["raw"]).read_text().splitlines()
    assert raw_lines, "raw folded 栈为空"
    assert any("scf_driver" in line or "adm/" in line for line in raw_lines), "非代表性 SCF 驱动栈"
    assert any("adm::" in line for line in raw_lines), "native 栈（adm:: 符号）缺失/被伪造"
    # 热点 JSON：全文落路径（summarize 复用），内联排名有界（大输出不内联）
    hotspots = json.loads(Path(paths["hotspots"]).read_text())
    assert hotspots["samples_total"] > 0
    assert hotspots["raw"] == str(Path(paths["raw"]))
    assert hotspots["top_self"] and hotspots["top_cumulative"]
    assert hotspots["self_by_category"]
    assert len(hotspots["top_self"]) <= HOTSPOT_TOP
    inline = data["hotspots"]
    assert inline["samples_total"] == hotspots["samples_total"]
    assert len(inline["top_self"]) <= HOTSPOT_INLINE_TOP
    assert len(inline["top_cumulative"]) <= HOTSPOT_INLINE_TOP
    assert "svg" not in data and "raw" not in data, "大输出必须走路径"
    # 输出落 scratch，不污染 HOME
    scratch = Path(paths["svg"]).parent
    assert "adm-flamegraph" in scratch.name
    assert scratch != Path.home()
    assert Path(paths["hotspots"]).parent == scratch
    # 只读：会话驻留态逐位不变；server 调用后仍可服务；自身未被 ptrace attach
    _assert_bitwise_same(before, after)
    assert "error" not in status
    assert _tracer_pid() == tracer_before == 0


@pytest.mark.parametrize(
    ("kwargs", "fragment"),
    [
        ({"duration": DURATION_MAX + 1.0}, "duration"),
        ({"duration": 0.0}, "duration"),
        ({"rate": RATE_MAX + 1}, "rate"),
        ({"rate": 0}, "rate"),
        ({"route": "no_such_route"}, "route"),
    ],
)
def test_flamegraph_bounds_and_route_validation(kwargs: dict, fragment: str) -> None:
    """duration/rate 越界与未知 route 显式拒绝（不静默放宽，不 spawn 采样）。"""

    async def scenario():
        async with Client(build_server()) as client:
            bridge = Bridge(client)
            opened = await bridge.call("init_session", backend="threads", n_threads=1)
            session_id = str(opened["context"]["session_id"])
            return await bridge.call("flamegraph_tool", session_id=session_id, **kwargs)

    record = _run(scenario)
    assert record["error"]["code"] == "primitive_error"
    assert fragment in record["error"]["message"]
    assert record["affordances"], "错误面必须带下一步 affordances"


def test_flamegraph_unknown_session_is_error_metadata() -> None:
    """未知 session → 同构错误 metadata（unknown_session + affordances），不 spawn 采样。"""

    async def scenario():
        async with Client(build_server()) as client:
            bridge = Bridge(client)
            return await bridge.call("flamegraph_tool", session_id="missing")

    record = _run(scenario)
    assert record["error"]["code"] == "unknown_session"
    assert record["affordances"], "错误面必须带下一步 affordances"
    assert "cost" in record
