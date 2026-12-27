"""wave-23/B15 H8 同势多 act 命中计量工具层（bench-only，不改生产）。

tool 进程内 monkeypatch：钩住势组组合（``_expression_compose.kind_combine`` 包装
``_expression_kinds._combine_summed``）、势操作数原语计数（scatter / 前向 FFT / 逆 FFT /
盒 RPC）、势输入写点指纹（vh/vxc bench-only 内容指纹；vloc_g 消费 C5 记录摘要；
positions 消费 C6a 版本；vloc_lr 消费描述符判据 + bench-only 写版本）、MPI ``_read/_refresh``
计数；退出即逆序恢复并清理 bench-only 属性。**不建生产缓存/寿命槽/写事件**：原型键只计
命中与否，不保存/复用任何大数组；每 act 仍调原生产组合（用于逐位透明与成本实测）。
"""

from __future__ import annotations

import importlib
from contextlib import contextmanager
from typing import Any, Callable, Iterator, Mapping, Sequence

import numpy as np

from adm.session import _metering
from tools.benchmark.b15_keys import (
    B15_ATTRS,
    array_fingerprint,
    empty_cost,
    empty_mpi,
    key_components,
    key_digest,
    memory_snapshot,
    owner_of,
)

__all__ = [
    "instrument_potential",
    "summarize_potential",
]

#: 逐场写点计数键（仅报告用）。
_PUSH_FIELDS: dict[str, str] = {
    "push_vh_g": "vh",
    "push_vxc_grid": "vxc",
    "push_vloc_g": "vloc",
    "push_positions": "positions",
    "push_vloc_lr_g": "vloc_lr",
}


def _patch_attribute(
    state: dict[str, Any], owner: Any, name: str, factory: Callable[[Any], Any]
) -> bool:
    """通用 monkeypatch（模块/类属性）；记录原值供逆序恢复。"""
    original = getattr(owner, name, None)
    if original is None or not callable(original):
        return False
    had_own = name in getattr(owner, "__dict__", {})
    state["patches"].append((owner, name, original, had_own))
    setattr(owner, name, factory(original))
    return True


def _patch_instance(
    state: dict[str, Any], owner: Any, name: str, factory: Callable[[Any], Any]
) -> bool:
    """实例属性 monkeypatch（bound method 原始值；wrapper 签名 *arguments）。"""
    original = getattr(owner, name, None)
    if original is None or not callable(original):
        return False
    had_own = name in getattr(owner, "__dict__", {})
    state["patches"].append((owner, name, original, had_own))
    setattr(owner, name, factory(original))
    return True


def _register_variant(
    state: dict[str, Any],
    variant: str,
    slot: Any,
    components: Mapping[str, Any],
    cost: Mapping[str, int],
    npt: int,
) -> dict[str, Any]:
    """单当前版本槽：同 slot 同内容键 ⇒ 命中（免重建）；不同 ⇒ 拆旧建新（不保留历史）。"""
    digest = key_digest(components)
    state["keys"][digest] = dict(components)
    store = state["stores"][variant]
    entry = store.get(slot)
    if entry is not None and entry["key_id"] == digest:
        hit = True
        avoided = dict(entry["cost"])
    else:
        hit = False
        entry = {
            "key_id": digest,
            "key": dict(components),
            "cost": dict(cost),
            "entry_bytes": int(2 * 16 * npt),
        }
        store[slot] = entry
        avoided = empty_cost()
    peaks = state["peaks"][variant]
    entries = len(store)
    retained = sum(int(item["entry_bytes"]) for item in store.values())
    peaks["entries"] = max(int(peaks["entries"]), entries)
    peaks["retained_bytes"] = max(int(peaks["retained_bytes"]), retained)
    return {
        "hit": bool(hit),
        "key_id": digest,
        "avoided": avoided,
        "entries": entries,
        "retained_bytes": retained,
    }


def _finalize_action(state: dict[str, Any], action: dict[str, Any]) -> None:
    """act 退出：若本次 act 确有势组构建，则登记两套原型键（去 ik / 保留 ik）命中。"""
    cost = dict(action["cost"])
    if action["built"] and action["key_single"] is not None:
        build_cost = {key: value for key, value in cost.items() if key != "band_roundtrip_calls"}
        action["variants"] = {
            "ik_single_copy": _register_variant(
                state, "ik_single_copy", None, action["key_single"], build_cost, state["npt"]
            ),
            "ik_retained_x_nk": _register_variant(
                state,
                "ik_retained_x_nk",
                int(action["ik"]),
                action["key_retained"],
                build_cost,
                state["npt"],
            ),
        }
    else:
        action["variants"] = {}
    action.pop("key_single", None)
    action.pop("key_retained", None)
    state["acts"].append(action)


def _summarize_variant(state: dict[str, Any], variant: str) -> dict[str, Any]:
    hits = 0
    misses = 0
    avoided = empty_cost()
    observed = empty_cost()
    for action in state["acts"]:
        info = action["variants"].get(variant)
        if info is None:
            continue
        if info["hit"]:
            hits += 1
            for key, value in info["avoided"].items():
                avoided[key] = int(avoided.get(key, 0)) + int(value)
        else:
            misses += 1
        for key, value in action["cost"].items():
            observed[key] = int(observed.get(key, 0)) + int(value)
    peaks = state["peaks"][variant]
    return {
        "acts_with_potential_build": hits + misses,
        "hits": hits,
        "misses": misses,
        "entries_peak": int(peaks["entries"]),
        "retained_bytes_peak_logical": int(peaks["retained_bytes"]),
        "entry_bytes": int(2 * 16 * state["npt"]),
        "avoided_if_h8": avoided,
        "observed_actual_totals": observed,
    }


def _summarize(
    state: dict[str, Any],
    *,
    elapsed_seconds: float,
    memory: Mapping[str, Mapping[str, int]],
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    impl = state["impl"]
    variants = {
        name: _summarize_variant(state, name)
        for name in ("ik_single_copy", "ik_retained_x_nk")
    }
    result: dict[str, Any] = {
        "route": state["route"],
        "backend": state["backend"],
        "mode": state["mode"],
        "npt": int(state["npt"]),
        "grid_shape": list(state["grid_shape"]),
        "entry_bytes_formula": "2*16*npt (total_g + V(r), logical; not allocated by prototype)",
        "acts": state["acts"],
        "variants": variants,
        "keys": state["keys"],
        "writes": dict(state["counters"]["writes"]),
        "mpi_fetch": {
            **state["mpi"],
            "potential_build_full_read_calls": int(
                sum(action["cost"]["fetch_full_read_calls"] for action in state["acts"])
            ),
            "potential_build_full_read_bytes": int(
                sum(action["cost"]["fetch_full_read_bytes"] for action in state["acts"])
            ),
        },
        "timing_report_only": {
            "wall_seconds_scenario": float(elapsed_seconds),
            "metering_snapshot": _metering.snapshot(impl),
            "timing_assertions": False,
            "clock_note": "single continuous perf_counter around each scenario; not sum of medians",
        },
        "memory": {
            "rss_hwm_start": dict(memory.get("start", {})),
            "rss_hwm_end": dict(memory.get("end", {})),
            "note": "RSS/HWM separate; HWM not live peak, RSS delta not memcpy measurement",
        },
    }
    if extra:
        result["extra"] = dict(extra)
    return result


@contextmanager
def instrument_potential(
    session: Any, *, route: str, mode: str
) -> Iterator[dict[str, Any]]:
    """安装 bench-only 势组计量 instrumentation；退出即恢复全部 monkeypatch 与 bench 属性。"""
    impl = owner_of(session)
    backend = str(getattr(session, "backend", "threads"))
    shape = (int(impl.ngrid_x), int(impl.ngrid_y), int(impl.ngrid_z))
    state: dict[str, Any] = {
        "session": session,
        "impl": impl,
        "backend": backend,
        "route": route,
        "mode": mode,
        "npt": shape[0] * shape[1] * shape[2],
        "grid_shape": shape,
        "patches": [],
        "owner_attrs": [],
        "acts": [],
        "keys": {},
        "stores": {"ik_single_copy": {}, "ik_retained_x_nk": {}},
        "peaks": {
            "ik_single_copy": {"entries": 0, "retained_bytes": 0},
            "ik_retained_x_nk": {"entries": 0, "retained_bytes": 0},
        },
        "current_act": None,
        "next_action": 1,
        "in_build": False,
        "in_refresh": False,
        "counters": {
            "hpsi_potential_grid_calls": 0,
            "writes": {name: {"calls": 0, "bytes": 0} for name in _PUSH_FIELDS.values()},
        },
        "mpi": empty_mpi(),
        "started": memory_snapshot(),
    }
    for attribute in B15_ATTRS:
        if hasattr(impl, attribute):
            state["owner_attrs"].append((attribute, True, getattr(impl, attribute)))
        else:
            state["owner_attrs"].append((attribute, False, None))
    try:
        _install(state)
        yield state
    finally:
        _restore(state)
        for attribute, existed, value in state["owner_attrs"]:
            if existed:
                setattr(impl, attribute, value)
            elif hasattr(impl, attribute):
                delattr(impl, attribute)


def _install(state: dict[str, Any]) -> None:
    kinds_mod = importlib.import_module("adm.session._expression_kinds")
    compose_mod = importlib.import_module("adm.session._expression_compose")
    box_mod = importlib.import_module("adm.session._expression_box")
    potential_kinds = frozenset(kinds_mod.POTENTIAL_KINDS)

    def combine_factory(original: Callable[..., Any]) -> Callable[..., Any]:
        def wrapper(session: Any, ik: int, batch: Any, kinds: Sequence[str],
                    strategies: Sequence[str], grid_shape: Any, npt: int, sphere_index: Any) -> Any:
            if not all(str(kind) in potential_kinds for kind in kinds):
                return original(session, ik, batch, kinds, strategies, grid_shape, npt, sphere_index)
            action = state["current_act"]
            if action is None:
                return original(session, ik, batch, kinds, strategies, grid_shape, npt, sphere_index)
            if action["key_single"] is None:
                owner = state["impl"]
                action["key_single"] = key_components(owner, kinds, strategies, int(ik), include_ik=False)
                action["key_retained"] = key_components(owner, kinds, strategies, int(ik), include_ik=True)
                action["kinds"] = [str(kind) for kind in kinds]
                action["strategies"] = [str(strategy) for strategy in strategies]
            before = int(state["counters"]["hpsi_potential_grid_calls"])
            state["in_build"] = True
            try:
                result = original(session, ik, batch, kinds, strategies, grid_shape, npt, sphere_index)
            finally:
                state["in_build"] = False
            if int(state["counters"]["hpsi_potential_grid_calls"]) > before:
                action["built"] = True
            return result
        return wrapper

    _patch_attribute(
        state, compose_mod, "kind_combine",
        lambda original: lambda kind: combine_factory(original(kind)),
    )

    def scatter_factory(original: Callable[..., Any]) -> Callable[..., Any]:
        def wrapper(*arguments: Any, **kwargs: Any) -> Any:
            result = original(*arguments, **kwargs)
            action = state["current_act"]
            if state["in_build"] and action is not None:
                cost = action["cost"]
                cost["scatter_calls"] += 1
                cost["scatter_bytes"] += int(np.asarray(result).nbytes)
            return result
        return wrapper

    _patch_attribute(state, kinds_mod, "scatter_rows", scatter_factory)
    _patch_attribute(state, box_mod, "scatter_rows", scatter_factory)

    def fft_factory(original: Callable[..., Any]) -> Callable[..., Any]:
        def wrapper(*arguments: Any, **kwargs: Any) -> Any:
            action = state["current_act"]
            if state["in_build"] and action is not None:
                action["cost"]["forward_fft_calls"] += 1
            return original(*arguments, **kwargs)
        return wrapper

    _patch_attribute(state, kinds_mod, "fft_grid_to_g", fft_factory)

    def potential_grid_factory(original: Callable[..., Any]) -> Callable[..., Any]:
        def wrapper(potential_g: Any, grid_shape: Any) -> Any:
            state["counters"]["hpsi_potential_grid_calls"] += 1
            action = state["current_act"]
            if state["in_build"] and action is not None:
                action["cost"]["inverse_fft_calls"] += 1
            total_digest = array_fingerprint(potential_g)
            result = original(potential_g, grid_shape)
            if action is not None:
                action["total_g_sha"] = total_digest
                action["v_r_sha"] = array_fingerprint(result)
            return result
        return wrapper

    _patch_attribute(state, kinds_mod, "hpsi_potential_grid", potential_grid_factory)

    def from_grid_factory(original: Callable[..., Any]) -> Callable[..., Any]:
        def wrapper(*arguments: Any, **kwargs: Any) -> Any:
            action = state["current_act"]
            if action is not None:
                action["cost"]["band_roundtrip_calls"] += 1
            return original(*arguments, **kwargs)
        return wrapper

    _patch_attribute(state, kinds_mod, "hpsi_potential_from_grid", from_grid_factory)

    def box_rpc_factory(original: Callable[..., Any]) -> Callable[..., Any]:
        def wrapper(*arguments: Any, **kwargs: Any) -> Any:
            result = original(*arguments, **kwargs)
            action = state["current_act"]
            if action is not None:
                nbytes = int(np.asarray(result).nbytes)
                action["box_rpc_calls_act"] = int(action.get("box_rpc_calls_act", 0)) + 1
                if state["in_build"]:
                    action["cost"]["box_rpc_calls"] += 1
                    action["cost"]["box_rpc_bytes"] += nbytes
            return result
        return wrapper

    if hasattr(box_mod, "_box_rpc"):
        _patch_attribute(state, box_mod, "_box_rpc", box_rpc_factory)

    for push_name, field in _PUSH_FIELDS.items():
        _patch_instance(state, state["impl"], push_name, _push_factory(state, push_name, field))
        if push_name == "push_vloc_lr_g" and state["session"] is not state["impl"]:
            _patch_instance(state, state["session"], push_name, _push_factory(state, push_name, field))

    _patch_instance(state, state["impl"], "hpsi", _hpsi_factory(state))
    if state["backend"] == "mpi":
        _install_mpi(state)


def _push_factory(state: dict[str, Any], push_name: str, field: str) -> Callable[[Any], Any]:
    def factory(original: Callable[..., Any]) -> Callable[..., Any]:
        def wrapper(*arguments: Any, **kwargs: Any) -> Any:
            values = kwargs.get("values", arguments[-1] if arguments else None)
            array = np.asarray(values) if values is not None else None
            result = original(*arguments, **kwargs)
            slot = state["counters"]["writes"][field]
            slot["calls"] += 1
            if array is not None:
                slot["bytes"] += int(array.nbytes)
            if field == "vh":
                setattr(state["impl"], "_b15_vh_fp", array_fingerprint(array))
            elif field == "vxc":
                setattr(state["impl"], "_b15_vxc_fp", array_fingerprint(array))
            elif field == "vloc_lr":
                old = int(getattr(state["impl"], "_b15_vloc_lr_wversion", 0) or 0)
                setattr(state["impl"], "_b15_vloc_lr_wversion", old + 1)
            return result
        return wrapper
    return factory


def _hpsi_factory(state: dict[str, Any]) -> Callable[[Any], Any]:
    def factory(original: Callable[..., Any]) -> Callable[..., Any]:
        def wrapper(*arguments: Any, **kwargs: Any) -> Any:
            ik = int(arguments[0] if arguments else kwargs.get("ik", 0))
            psi = arguments[1] if len(arguments) > 1 else kwargs.get("psi")
            impl = state["impl"]
            shape = (int(impl.ngrid_x), int(impl.ngrid_y), int(impl.ngrid_z))
            state["grid_shape"] = shape
            state["npt"] = shape[0] * shape[1] * shape[2]
            action = {
                "act_index": int(state["next_action"]),
                "ik": ik,
                "trial_psi_sha": array_fingerprint(psi),
                "psi_given": psi is not None,
                "built": False,
                "key_single": None,
                "key_retained": None,
                "kinds": [],
                "strategies": [],
                "cost": empty_cost(),
                "fetch_act_calls": 0,
                "fetch_act_bytes": 0,
                "fetch_full_act_calls": 0,
                "fetch_full_act_bytes": 0,
                "refresh_act_calls": 0,
                "box_rpc_calls_act": 0,
                "total_g_sha": None,
                "v_r_sha": None,
                "variants": {},
            }
            state["next_action"] += 1
            state["current_act"] = action
            try:
                result = original(*arguments, **kwargs)
            finally:
                state["current_act"] = None
                _finalize_action(state, action)
            return result
        return wrapper
    return factory


def _install_mpi(state: dict[str, Any]) -> None:
    try:
        cls = importlib.import_module("adm.session._mpi.session").MpiSession
    except Exception:
        return
    state["mpi"]["hooks_installed"] = True

    def read_factory(original: Callable[..., Any]) -> Callable[..., Any]:
        def wrapper(self: Any, name: str, index: Any = None, *arguments: Any, **kwargs: Any) -> Any:
            result = original(self, name, index, *arguments, **kwargs)
            array = np.asarray(result)
            nbytes = int(array.nbytes)
            entry = state["mpi"]
            entry["read_calls"] += 1
            entry["read_bytes"] += nbytes
            full_grid = int(array.size) >= int(state["npt"])
            if full_grid:
                entry["full_grid_read_calls"] += 1
                entry["full_grid_read_bytes"] += nbytes
            if state["in_refresh"]:
                entry["refresh_read_calls"] += 1
            field = entry["by_field"].setdefault(str(name), {"calls": 0, "bytes": 0, "full_grid_calls": 0})
            field["calls"] += 1
            field["bytes"] += nbytes
            field["full_grid_calls"] += int(full_grid)
            action = state["current_act"]
            if action is not None:
                action["fetch_act_calls"] += 1
                action["fetch_act_bytes"] += nbytes
                action["fetch_read_calls_act"] = int(action.get("fetch_read_calls_act", 0)) + 1
                if full_grid:
                    action["fetch_full_act_calls"] += 1
                    action["fetch_full_act_bytes"] += nbytes
                    if state["in_build"]:
                        action["cost"]["fetch_full_read_calls"] += 1
                        action["cost"]["fetch_full_read_bytes"] += nbytes
                if state["in_build"]:
                    action["cost"]["fetch_read_calls"] += 1
                    action["cost"]["fetch_read_bytes"] += nbytes
            return result
        return wrapper

    _patch_attribute(state, cls, "_read", read_factory)

    def refresh_factory(original: Callable[..., Any]) -> Callable[..., Any]:
        def wrapper(self: Any, name: str, index: Any = None) -> Any:
            state["mpi"]["refresh_calls"] += 1
            action = state["current_act"]
            if action is not None:
                action["refresh_act_calls"] += 1
            state["in_refresh"] = True
            try:
                return original(self, name, index)
            finally:
                state["in_refresh"] = False
        return wrapper

    _patch_attribute(state, cls, "_refresh", refresh_factory)


def _restore(state: dict[str, Any]) -> None:
    for owner, name, original, had_own in reversed(state["patches"]):
        if had_own:
            setattr(owner, name, original)
        elif hasattr(owner, name):
            delattr(owner, name)
    state["patches"].clear()


def summarize_potential(state: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
    """供场景驱动在退出 instrument 后汇总（state 已恢复 patches，计数仍保留）。"""
    return _summarize(state, **kwargs)
