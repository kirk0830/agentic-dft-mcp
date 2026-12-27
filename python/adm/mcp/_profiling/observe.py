"""MCP 层性能时间维观测：驻留会话的跨步生命周期甘特（只读 observer，ADR-0075 D7）。

observer **只给既有写点事件打时间戳**：数据源全部是既有版本/计数器/描述符（ADR-0072 的
``wfc_version_of`` / ``psinkr_refresh_count`` / ``potential_version_of`` / ``_vloc_g_fingerprint``、
``CpuCalculationContext`` 的 build_count 系列、``boxes_descriptor()``），不新增生产 wire / owner /
缓存 / 第二套版本失效机制，不改任何物理量（只读门：调用前后驻留数组、版本、计数逐位不变）。

**安装方式**：在**该会话的 facade 实例**上包一层（per-instance，不碰类与模块全局，跨会话隔离；
``restore()`` 完全卸下，``clean``/``close`` 时自动卸）。无时间戳钩子处（FFT 工作区、``_stage``
内部、内部表达式路径的 psinkr 复用）如实标 ``unavailable``，不伪造轨迹。

**步边界**：MCP 层没有 driver 级 ``calc_vh_vloc_vxc`` 钩子（不 monkeypatch 驱动），故以
``push_rho_complex``（每迭代势循环的首个既有写入）记一条 ``_scf_boundary`` 标记。

包内分工：本模块 = 只读 observer + 会话→observer 表；:mod:`.sources` = 既有数据源读取；
:mod:`.render` = SVG/HTML 渲染与 scratch 落盘（大输出走路径不内联）。
"""

from __future__ import annotations

import tempfile
import time
from pathlib import Path

import numpy as np

from adm.session import _psinkr

from .sources import (
    _boxes_snapshot,
    _build_counter,
    _build_kind,
    _counts,
    _ifft_count,
    _impl_of,
    _npt,
    _potential_version,
    _slot_counts,
    _vloc_fingerprint,
    _wfc_version,
)

__all__ = [
    "BUILD_COUNTER_TO_ROW",
    "EVENT_INLINE_DEFAULT",
    "KEY_ROWS",
    "OBSERVER_NAME",
    "STEP_BOUNDARY",
    "SessionObserver",
    "UNAVAILABLE_NOTES",
    "UNAVAILABLE_ROWS",
    "forget_observer",
    "observer_for",
    "observer_of",
]

#: observer 名（进 payload / metadata 的 ``data.observer``）。
OBSERVER_NAME = "mcp_profiling_gantt"
#: ``gantt_tool`` 内联回传的最近事件条数缺省（完整事件走 ``events_path``）。
EVENT_INLINE_DEFAULT = 64
#: 甘特关键大缓冲行（顺序即甘特 y 轴序；与 B19 观察器同表）。
KEY_ROWS = (
    "wfc",
    "rho",
    "psinkr",
    "potential_total_g",
    "potential_v_r",
    "box_s1",
    "box_s2",
    "box_geometry",
    "fft_workspace",
)
#: 无既有写点/版本钩子的行（如实标 unavailable，不伪造轨迹）。
UNAVAILABLE_ROWS = {
    "fft_workspace": (
        "unavailable: FFT plan/workspace owned inside CpuCalculationContext; no public "
        "timestamp/write-event/version hook (ADR-0072 does not expose one) - not fabricated"
    )
}
#: 有钩子缺口但非整行的诚实注记（进 payload ``unavailable``）。
UNAVAILABLE_NOTES = {
    "stage_internals": (
        "no public timestamp hook between allocate_forces and the first push_rho_complex: "
        "_reference._stage setup/table/Bessel/rho-init internals appear as a timeline gap "
        "(not fabricated); init_box_cache / init_vloc_lr_g boundaries are timestamped"
    ),
    "psinkr_internal_reuse": (
        "psinkr reuse-hit from internal expression paths has no facade-level hook: only "
        "iFFT refreshes are timestamped (psinkr_refresh_count delta); not fabricated"
    ),
}
#: context build_count 计数器 → 甘特行（S1 样条 / S2 盒表 / 球格点表）。
BUILD_COUNTER_TO_ROW = {
    "box_spline_build_count": "box_s1",
    "box_table_build_count": "box_s2",
    "spherical_table_build_count": "box_s2",
}
#: 步边界标记（每次 ``push_rho_complex`` = 一个 SCF 迭代势循环的首个既有写入）。
STEP_BOUNDARY = {
    "primitive": "push_rho_complex",
    "buffer": "_scf_boundary",
    "note": (
        "MCP has no driver-level calc_vh_vloc_vxc hook (no driver monkeypatch): each "
        "push_rho_complex write marks a step boundary"
    ),
}


# ---- 只读 observer（per-instance 包装，可 restore） ---------------------------------


class SessionObserver:
    """驻留会话 facade 实例上的只读事件观察器（只 timestamp 既有写点事件）。"""

    def __init__(self, session_id: str, session: object) -> None:
        self.session_id = str(session_id)
        self.session = session
        self.events: list[dict] = []
        self.patches: list[tuple[str, object, bool]] = []
        self.t0 = time.perf_counter()
        self.step = 0
        self.act: str | None = None
        self.allocated: set[str] = set()
        self.released: set[str] = set()
        self.potential_stored = False
        self.installed = False
        self.scratch: Path | None = None

    # ---- 事件记录 ----
    def emit(self, kind: str, buffer: str, primitive: str, **extra: object) -> dict:
        event = {
            "seq": len(self.events) + 1,
            "t": round(time.perf_counter() - self.t0, 6),
            "kind": kind,
            "buffer": buffer,
            "primitive": primitive,
            "scf_step": self.step,
            "act": self.act,
        }
        if extra:
            event.update(extra)
        self.events.append(event)
        if kind == "alloc":
            self.allocated.add(buffer)
        if kind == "release":
            self.released.add(buffer)
        return event

    def release_all(self, primitive: str) -> None:
        for buffer in sorted(self.allocated):
            if buffer not in self.released and buffer not in UNAVAILABLE_ROWS:
                self.emit("release", buffer, primitive, reason="clean_or_close")

    # ---- 安装 / 卸下（只在本会话实例上） ----
    def _patch(self, name: str, factory: object) -> bool:
        original = getattr(self.session, name, None)
        if not callable(original):
            return False
        had_own = name in getattr(self.session, "__dict__", {})
        setattr(self.session, name, factory(original))  # type: ignore[operator]
        self.patches.append((name, original, had_own))
        return True

    def restore(self) -> None:
        for name, original, had_own in reversed(self.patches):
            if had_own:
                setattr(self.session, name, original)
            elif name in getattr(self.session, "__dict__", {}):
                delattr(self.session, name)
        self.patches.clear()
        self.installed = False

    def install(self) -> None:
        """装只读包装（幂等；只包 facade 实例方法，不碰类/模块全局）。"""
        if self.installed:
            return
        self._wrap_alloc()
        self._wrap_writes()
        self._wrap_psinkr()
        self._wrap_lifecycle()
        self.installed = True

    # ---- 分配 / 盒几何 / 盒表 ----
    def _wrap_alloc(self) -> None:
        self._patch("setup", self._alloc_handler("session_setup", "setup"))
        self._patch("allocate_kb", self._alloc_handler("kb_group", "allocate_kb"))
        self._patch("allocate_forces", self._alloc_handler("forces_group", "allocate_forces"))
        self._patch("allocate_rho", self._alloc_handler("rho", "allocate_rho", npt=True))
        self._patch("allocate_eigensolve", self._eigensolve_alloc_handler())
        self._patch("allocate_potential", self._potential_alloc_handler())
        self._patch("allocate_boxes", self._boxes_handler())
        self._patch("init_box_cache", self._box_cache_handler())
        self._patch("init_box_rank_plan", self._build_counter_handler(
            "box_rank_plan", "init_box_rank_plan", "box_rank_build_count"))
        self._patch("init_vloc_lr_g", self._build_counter_handler(
            "vloc_lr_g", "init_vloc_lr_g", "vloc_lr_build_count", npt=True))

    def _alloc_handler(self, buffer: str, primitive: str, *, npt: bool = False):
        def handler(original: object):
            def wrapper(*args: object, **kwargs: object) -> object:
                result = original(*args, **kwargs)  # type: ignore[operator]
                extra = {"npt": _npt(self.session)} if npt else {}
                self.emit("alloc", buffer, primitive, **extra)
                return result

            return wrapper

        return handler

    def _eigensolve_alloc_handler(self):
        def handler(original: object):
            def wrapper(nband: object, expansion_factor: object, *args: object, **kwargs: object):
                result = original(nband, expansion_factor, *args, **kwargs)  # type: ignore[operator]
                self.emit("alloc", "wfc", "allocate_eigensolve", nband=int(nband),
                          nk=int(getattr(self.session, "nk", 0)), npt=_npt(self.session))
                self.emit("invalidate", "psinkr", "allocate_eigensolve",
                          reason="wfc version table reset by allocate_eigensolve")
                return result

            return wrapper

        return handler

    def _potential_alloc_handler(self):
        def handler(original: object):
            def wrapper(*args: object, **kwargs: object) -> object:
                result = original(*args, **kwargs)  # type: ignore[operator]
                npt = _npt(self.session)
                self.emit("alloc", "potential_slots", "allocate_potential", npt=npt)
                self.emit("alloc", "potential_v_r", "allocate_potential", npt=npt)
                return result

            return wrapper

        return handler

    def _boxes_handler(self):
        def handler(original: object):
            def wrapper(*args: object, **kwargs: object) -> object:
                before = _boxes_snapshot(self.session)
                result = original(*args, **kwargs)  # type: ignore[operator]
                after = _boxes_snapshot(self.session)
                kind = "alloc" if before is None and after is not None else (
                    "refresh" if before != after else "reuse-hit")
                spherical = bool(kwargs.get("spherical_radial_order")
                                 or kwargs.get("spherical_angular_order"))
                self.emit(kind, "box_geometry", "allocate_boxes", spherical=spherical,
                          npt=_npt(self.session), descriptor_changed=before != after)
                return result

            return wrapper

        return handler

    def _box_cache_handler(self):
        def handler(original: object):
            def wrapper(*args: object, **kwargs: object) -> object:
                before = {name: _build_counter(self.session, name) for name in BUILD_COUNTER_TO_ROW}
                result = original(*args, **kwargs)  # type: ignore[operator]
                after = {name: _build_counter(self.session, name) for name in BUILD_COUNTER_TO_ROW}
                changed: set[str] = set()
                for counter, row in BUILD_COUNTER_TO_ROW.items():
                    delta = after[counter] - before[counter]
                    if delta > 0:
                        kind = "alloc" if before[counter] == 0 else "refresh"
                        self.emit(kind, row, "init_box_cache", counter=counter, delta=delta)
                        changed.add(row)
                for row in ("box_s1", "box_s2"):
                    if row not in changed:
                        self.emit("reuse-hit", row, "init_box_cache", reason="same_key_shortcut")
                return result

            return wrapper

        return handler

    def _build_counter_handler(self, buffer: str, primitive: str, counter: str, *,
                               npt: bool = False):
        def handler(original: object):
            def wrapper(*args: object, **kwargs: object) -> object:
                before = _build_counter(self.session, counter)
                result = original(*args, **kwargs)  # type: ignore[operator]
                after = _build_counter(self.session, counter)
                extra = {"npt": _npt(self.session)} if npt else {}
                self.emit(_build_kind(before, after), buffer, primitive,
                          delta=after - before, **extra)
                return result

            return wrapper

        return handler

    # ---- 势 / 密度 / 波函数写点 ----
    def _wrap_writes(self) -> None:
        self._patch("potential_grid", self._potential_grid_handler())
        self._patch("push_vh_g", self._potential_write_handler("push_vh_g", "vh"))
        self._patch("push_vxc_grid", self._potential_write_handler("push_vxc_grid", "vxc"))
        self._patch("push_vloc_g", self._potential_write_handler("push_vloc_g", None))
        self._patch("push_rho_complex", self._rho_cycle_handler())
        self._patch("push_rho_grid", self._rho_handler("push_rho_grid"))
        self._patch("push_rho_g", self._rho_handler("push_rho_g"))
        self._patch("push_wfc", self._wfc_write_handler("push_wfc"))
        self._patch("accept_wfc", self._wfc_write_handler("accept_wfc", with_values=False))
        self._patch("eigensolve", self._eigensolve_handler())
        self._patch("hpsi", self._hpsi_handler())
        self._patch("rho_from_wfc", self._rho_handler("rho_from_wfc", with_values=False))

    def _potential_grid_handler(self):
        def handler(original: object):
            def wrapper(*args: object, **kwargs: object) -> object:
                result = original(*args, **kwargs)  # type: ignore[operator]
                self.emit("refresh", "potential_v_r", "potential_grid", npt=_npt(self.session))
                return result

            return wrapper

        return handler

    def _potential_write_handler(self, primitive: str, field: str | None):
        def handler(original: object):
            def wrapper(values: object, *args: object, **kwargs: object) -> object:
                before = (_potential_version(self.session, field) if field
                          else _vloc_fingerprint(self.session))
                nbytes = int(np.asarray(values).nbytes)
                result = original(values, *args, **kwargs)  # type: ignore[operator]
                after = (_potential_version(self.session, field) if field
                         else _vloc_fingerprint(self.session))
                changed = before != after
                self.emit("refresh", "potential_slots", primitive, bytes=nbytes,
                          version_changed=bool(changed))
                if changed:
                    for row in ("potential_total_g", "potential_v_r"):
                        self.emit("invalidate", row, primitive,
                                  reason="potential write version/fingerprint changed")
                return result

            return wrapper

        return handler

    def _rho_cycle_handler(self):
        def handler(original: object):
            def wrapper(values: object, *args: object, **kwargs: object) -> object:
                self.step += 1
                self.emit("marker", STEP_BOUNDARY["buffer"], "push_rho_complex",
                          label=f"scf_step_{self.step}")
                nbytes = int(np.asarray(values).nbytes)
                result = original(values, *args, **kwargs)  # type: ignore[operator]
                self.emit("refresh", "rho", "push_rho_complex", bytes=nbytes,
                          npt=_npt(self.session))
                return result

            return wrapper

        return handler

    def _rho_handler(self, primitive: str, *, with_values: bool = True):
        def handler(original: object):
            def wrapper(*args: object, **kwargs: object) -> object:
                nbytes = int(np.asarray(args[-1]).nbytes) if with_values and args else 0
                result = original(*args, **kwargs)  # type: ignore[operator]
                self.emit("refresh", "rho", primitive, bytes=nbytes, npt=_npt(self.session))
                return result

            return wrapper

        return handler

    def _wfc_write_handler(self, primitive: str, *, with_values: bool = True):
        def handler(original: object):
            def wrapper(ik: object, *args: object, **kwargs: object) -> object:
                before = _wfc_version(self.session, int(ik))  # type: ignore[arg-type]
                nbytes = int(np.asarray(args[0]).nbytes) if with_values and args else 0
                result = original(ik, *args, **kwargs)  # type: ignore[operator]
                after = _wfc_version(self.session, int(ik))  # type: ignore[arg-type]
                self.emit("refresh", "wfc", primitive, ik=int(ik), bytes=nbytes,  # type: ignore[arg-type]
                          wfc_version_before=before, wfc_version_after=after)
                if after != before:
                    self.emit("invalidate", "psinkr", primitive,
                              reason=f"wfc_version bumped by {primitive}")
                return result

            return wrapper

        return handler

    def _eigensolve_handler(self):
        def handler(original: object):
            def wrapper(ik: object, *args: object, **kwargs: object) -> object:
                point = int(ik)  # type: ignore[arg-type]
                before = _wfc_version(self.session, point)
                previous = self.act
                self.act = f"eigensolve:ik{point}"
                try:
                    result = original(ik, *args, **kwargs)  # type: ignore[operator]
                finally:
                    self.act = previous
                after = _wfc_version(self.session, point)
                self.emit("refresh", "wfc", "eigensolve", ik=point,
                          wfc_version_before=before, wfc_version_after=after)
                if after != before:
                    self.emit("invalidate", "psinkr", "eigensolve",
                              reason="wfc_version bumped by eigensolve OK accept")
                return result

            return wrapper

        return handler

    def _hpsi_handler(self):
        def handler(original: object):
            def wrapper(ik: object, *args: object, **kwargs: object) -> object:
                point = int(ik)  # type: ignore[arg-type]
                refresh_before = _ifft_count(self.session)
                hits_before, misses_before = _slot_counts(self.session)
                previous = self.act
                self.act = f"hpsi:ik{point}"
                try:
                    result = original(ik, *args, **kwargs)  # type: ignore[operator]
                finally:
                    self.act = previous
                refresh_after = _ifft_count(self.session)
                if refresh_after > refresh_before:
                    self.emit("refresh", "psinkr", "hpsi", ik=point,
                              delta=refresh_after - refresh_before,
                              wfc_version=_wfc_version(self.session, point),
                              npt=_npt(self.session))
                hits_after, misses_after = _slot_counts(self.session)
                self._emit_slot_delta(hits_after - hits_before, misses_after - misses_before)
                return result

            return wrapper

        return handler

    def _emit_slot_delta(self, hits: int, misses: int) -> None:
        """势组驻留槽既有 hit/miss 计数差 → 甘特事件（不新算、不改槽）。"""
        if hits <= 0 and misses <= 0:
            return
        npt = _npt(self.session)
        if hits > 0:
            for row in ("potential_total_g", "potential_v_r"):
                self.emit("reuse-hit", row, "potential_group_lookup", hits=hits, npt=npt)
        if misses > 0:
            kind = "refresh" if self.potential_stored else "alloc"
            self.potential_stored = True
            for row in ("potential_total_g", "potential_v_r"):
                self.emit(kind, row, "potential_group_store", misses=misses, npt=npt,
                          owner="python_impl_session_slot", bytes=int(npt) * 16)

    # ---- psinkr 惰性块（既有 psinkr_refresh_count 差） ----
    def _wrap_psinkr(self) -> None:
        self._patch("ensure_psinkr", self._psinkr_handler("ensure_psinkr"))
        self._patch("psinkr", self._psinkr_handler("psinkr"))
        self._patch("invalidate_psinkr", self._psinkr_invalidate_handler())
        self._patch("push_psinkr", self._psinkr_push_handler())

    def _psinkr_handler(self, primitive: str):
        def handler(original: object):
            def wrapper(*args: object, **kwargs: object) -> object:
                state = _psinkr._state(_impl_of(self.session)) or {}
                point = int(args[0]) if args else int(state.get("ik", 0) or 0)
                band = int(args[1]) if len(args) > 1 else int(state.get("iband", 0) or 0)
                before = _ifft_count(self.session)
                result = original(*args, **kwargs)  # type: ignore[operator]
                after = _ifft_count(self.session)
                version = _wfc_version(self.session, point)
                if after > before:
                    self.emit("refresh", "psinkr", primitive, ik=point, band=band,
                              delta=after - before, wfc_version=version,
                              npt=_npt(self.session))
                else:
                    self.emit("reuse-hit", "psinkr", primitive, ik=point, band=band,
                              wfc_version=version, note="same_tag_zero_ifft")
                return result

            return wrapper

        return handler

    def _psinkr_invalidate_handler(self):
        def handler(original: object):
            def wrapper(ik: object = None, *args: object, **kwargs: object) -> object:
                self.emit("invalidate", "psinkr", "invalidate_psinkr",
                          ik=None if ik is None else int(ik),  # type: ignore[arg-type]
                          reason="explicit invalidate_psinkr")
                return original(ik, *args, **kwargs)  # type: ignore[operator]

            return wrapper

        return handler

    def _psinkr_push_handler(self):
        def handler(original: object):
            def wrapper(values: object, *args: object, **kwargs: object) -> object:
                nbytes = int(np.asarray(values).nbytes)
                result = original(values, *args, **kwargs)  # type: ignore[operator]
                self.emit("refresh", "psinkr", "push_psinkr", bytes=nbytes,
                          npt=_npt(self.session))
                return result

            return wrapper

        return handler

    # ---- 生命周期（clean / close） ----
    def _wrap_lifecycle(self) -> None:
        self._patch("clean", self._clean_handler())
        self._patch("close", self._close_handler())

    def _clean_handler(self):
        def handler(original: object):
            def wrapper(*args: object, **kwargs: object) -> object:
                result = original(*args, **kwargs)  # type: ignore[operator]
                self.release_all("clean")
                self.allocated.clear()
                self.released.clear()
                return result

            return wrapper

        return handler

    def _close_handler(self):
        def handler(original: object):
            def wrapper(*args: object, **kwargs: object) -> object:
                result = original(*args, **kwargs)  # type: ignore[operator]
                self.release_all("close")
                self.restore()
                forget_observer(self.session_id)
                return result

            return wrapper

        return handler

    # ---- payload / 产物 ----
    def payload(self) -> dict:
        return {
            "observer": OBSERVER_NAME,
            "session_id": self.session_id,
            "key_rows": list(KEY_ROWS),
            "unavailable": {**UNAVAILABLE_ROWS, **UNAVAILABLE_NOTES},
            "step_boundary": dict(STEP_BOUNDARY),
            "step_boundaries": [
                event for event in self.events
                if event["buffer"] == STEP_BOUNDARY["buffer"] and event["kind"] == "marker"
            ],
            "events": list(self.events),
            "event_counts_by_buffer": _counts(self.events),
            "event_counts_by_kind": _counts(self.events, key="kind"),
            "elapsed_s": round(time.perf_counter() - self.t0, 6),
        }

    def render(self) -> dict:
        """落盘 events JSON + SVG/HTML 到本会话 scratch（大输出走路径不内联）。"""
        from .render import write_artifacts  # noqa: PLC0415（render 依赖本模块常量，延迟避环）

        if self.scratch is None:
            self.scratch = Path(tempfile.mkdtemp(prefix=f"adm-gantt-{self.session_id}-"))
        return write_artifacts(self.payload(), self.scratch)


# ---- 会话 → observer 表（首次调用即 arm；close 自动卸） ------------------------------

_OBSERVERS: dict[str, SessionObserver] = {}


def observer_of(session_id: str) -> SessionObserver | None:
    """已 arm 的 observer（未 arm 即 ``None``）。"""
    return _OBSERVERS.get(str(session_id))


def observer_for(session_id: str, session: object) -> SessionObserver:
    """取（或首建并 arm）该会话的 observer：首次调用在该会话实例上装只读包装。"""
    key = str(session_id)
    observer = _OBSERVERS.get(key)
    if observer is not None and observer.session is session:
        return observer
    if observer is not None:
        observer.restore()
    observer = SessionObserver(key, session)
    _OBSERVERS[key] = observer
    observer.install()
    return observer


def forget_observer(session_id: str) -> None:
    """卸下并忘掉该会话的 observer（``close`` 语义：会话载体已收）。"""
    observer = _OBSERVERS.pop(str(session_id), None)
    if observer is not None:
        observer.restore()
