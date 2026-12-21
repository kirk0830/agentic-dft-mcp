"""wave-23/B14 逻辑事件 trace 计量（bench-only，不改生产）。

tool 层 monkeypatch/装饰器（安装即启用、退出恢复；默认不安装零开销）记录七类写事件、build_count
族对齐、守卫 sha256/调用计数、act 缓存与 ψ 身份命中/未命中、scatter/新数组分配计数、可写视图
递出计数、MPI fetch/push 计数钩子；耗时经既有 ``_metering`` stopwatch/snapshot 归因。事件只带
小型元数据（形状/dtype/字节/调用方/owner/原因），不快照大数组。逻辑甘特/错配/寿命外延分析在
本模块；渲染、排名与候选方向在 ``b14_bench``。计时只报告，不做断言。
"""

from __future__ import annotations

import hashlib
import importlib
import sys
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np

from adm.session import _metering

REPO_ROOT = Path(__file__).resolve().parents[2]
ROUTES: tuple[str, ...] = ("default_pw", "expression_compose", "box_spherical", "box_uniform")
LEVEL_ORDER: dict[str, int] = {"setup": 0, "ion_step": 1, "scf": 2, "act": 3, "band": 4}
_SPEC_TEXT = (
    "setup|setup|C++ CpuCalculationContext|I15 SETUP; box_geometry|ion_step|C++ context + Python descriptor|I12 H3/residency;"
    "spherical_table|setup|C++ context|H23 spherical setup-once; box_s1_splines|setup|C++ context|C2 s1_key;"
    "box_s2_table|ion_step|C++ context|I12 S2 uniform per ion step; box_rank_plan|setup|C++ context|I15 box_rank_plan;"
    "box_fft_plan|setup|C++ context|C2 shape key; box_spectral_handle|setup|C++ context|I15 BoxSpectral;"
    "refined_fft_slot|setup|C++ context|C2 refined FFT; vloc_lr_g|ion_step|C++ context|I15 vloc_lr_g;"
    "rho_grid|scf|C++ context|I15 rho grid; rho_group|scf|C++ context|I15 rho group;"
    "potential_v_r|scf|C++ context|I15 V(r)/H8; potential_slots|scf|C++ context|I15 potential slots;"
    "wfc_front_back|scf|C++ context|I15 wfc front/back; wfc_back|act|C++ context|I15 wfc_back/RR;"
    "hpsi_band|band|caller workspace|I15 hpsi band; kb_group|ion_step|C++ context|I15 kb_p/kinetic;"
    "forces_group|ion_step|C++ context|I15 forces staging; positions|ion_step|C++ context|I15 positions;"
    "act_scope_cache|act|_layout act scope dict|C1 disclosure 8; psinkr_block|band|C++ context|I15 psinkr / D6.4;"
    "resident_wfc_identity|scf|_expression_box|I15 H10; guard_require_boxes|ion_step|_boxes.residency|I12 H5;"
    "guard_require_box_cache|ion_step|_box_cache|I12 H5; guard_vloc_lr_key|ion_step|_vloc_lr|I12 H6;"
    "act_cache_lookup|act|_layout|C1 act cache; vloc_lr_g_consumption_scatter|ion_step|_expression_box|I12 H6;"
    "scatter_rows|band|_layout|I15 scatter; box_cache_tables|ion_step|C++ context|I12 S2"
)
STATIC_LIFECYCLE: dict[str, dict[str, str]] = {row[0]: {"period": row[1], "owner": row[2], "source": row[3]} for row in (entry.strip().split("|") for entry in _SPEC_TEXT.split(";"))}
EVENT_CLASSES: dict[str, str] = {"accept_slot_switch": "accept/front-back slot switch", "push_write": "explicit push_* writeback", "kernel_overwrite": "kernel overwrite write (rho_from_wfc->rho_grid, potential_grid->V(r))", "ion_move": "ion movement (positions write)", "same_value_reentry": "same-value re-entry", "clean_reset": "clean / re-setup", "expression_change": "potential / expression change"}
DIRECTION_BY_KIND: dict[str, tuple[str, str]] = {"push_write": ("host", "host->resident"), "ion_move": ("host", "host->resident"), "kernel_overwrite": ("resident", "resident in-place"), "accept_slot_switch": ("resident", "resident pointer swap"), "recompute": ("resident", "resident rebuild"), "reuse_skip": ("resident", "resident reuse/skip"), "reuse": ("resident", "resident reuse"), "allocate": ("resident", "resident allocate"), "free": ("resident", "resident free"), "setup_entry": ("host", "host setup down-push"), "clean_entry": ("host", "host clean"), "expression_change": ("host", "host expression state"), "generation_notice": ("host", "facade generation state"), "act_apply": ("resident", "resident act"), "act_band_eval": ("resident", "resident band act"), "identity_check": ("resident", "resident identity scan"), "scatter": ("host", "resident->host scatter"), "eigensolve": ("resident", "resident eigensolve"), "rayleigh_ritz": ("resident", "resident RR")}
VIEW_ACCESSORS: tuple[str, ...] = tuple("wfc wfc_back evals hpsi_apply kinetic g_shifted kb_p rho_grid rho_complex rho_g potential_grid_field vh_g vloc_g vxc_grid vxc_complex vxc_g positions charges vloc_form_factor core_form_factor box_grid_origin box_grid_spacing box_grid_shape box_grid_weights box_grid_mask box_spherical_points box_spherical_weights box_beta_y_uniform box_beta_y_spherical box_short_values box_upload_weights box_upload_offsets spherical_upload_weights spherical_upload_offsets vloc_lr_g psinkr".split())
BUILD_COUNTERS: dict[str, str] = dict(item.split("=") for item in "box_rank_build_count=box_rank_plan box_spline_build_count=box_s1_splines box_table_build_count=box_s2_table spherical_table_build_count=spherical_table refined_fft_build_count=refined_fft_slot vloc_lr_build_count=vloc_lr_g box_fft_build_count=box_fft_plan box_spectral_build_count=box_spectral_handle".split())
PUSH_QUANTITY: dict[str, str] = dict(item.split("=") for item in "rho_grid=rho_grid rho_complex=rho_group rho_g=rho_group vh_g=potential_slots vloc_g=potential_slots vxc_grid=potential_slots wfc=wfc_front_back evals=wfc_front_back positions=positions charges=forces_group kinetic=kb_group g_shifted=kb_group vloc_form_factor=forces_group core_form_factor=forces_group".split())
BUILD_STEPS: dict[str, tuple[str, tuple[str, ...]]] = {"allocate_boxes": ("_boxes_descriptor", ("box_geometry",)), "init_box_cache": ("_box_cache_descriptor", ("box_s1_splines", "box_s2_table", "spherical_table")), "init_vloc_lr_g": ("_vloc_lr_descriptor", ("vloc_lr_g",))}


def _backend_of(session: Any) -> Any: return getattr(session, "_impl", session)


def _caller(depth: int = 2) -> str:
    frame = sys._getframe(depth)
    try:
        text = str(Path(frame.f_code.co_filename).relative_to(REPO_ROOT))
    except ValueError:
        text = frame.f_code.co_filename
    return f"{text}:{frame.f_lineno} {frame.f_code.co_name}"


def _level(tokens: Sequence[str]) -> str:
    for token in reversed(tokens):
        for prefix, name in (("band", "band"), ("act", "act"), ("scf", "scf"), ("ion_move", "ion_step")):
            if token.startswith(prefix):
                return name
    return "setup"


def _period_key(tokens: Sequence[str], period: str) -> tuple[str, ...]:
    cuts = LEVEL_ORDER[period]
    key = [token for token in tokens if (token.startswith("band") and cuts >= 4) or (token.startswith("act") and cuts >= 3) or (token.startswith("scf") and cuts >= 2) or (token == "ion_move" and cuts >= 1)]
    return tuple(key) or ("root",)


def _push_quantity(field: str) -> str:
    return "box_cache_tables" if field.startswith("box_") or field.startswith("spherical_upload") else PUSH_QUANTITY.get(field, f"push:{field}")


def _record(state: dict, kind: str, quantity: str, **fields: Any) -> dict:
    tokens = list(state["scope"])
    band_override = fields.pop("band_override", None)
    if band_override is not None:
        tokens.append(f"band:{int(band_override)}")
    parsed = {"scf": None, "act": None, "band": None}
    for token in tokens:
        tag, _, value = token.partition(":")
        if tag in parsed and value.isdigit():
            parsed[tag] = int(value)
    parsed_scf, parsed_act, parsed_band = parsed["scf"], parsed["act"], parsed["band"]
    spec = STATIC_LIFECYCLE.get(quantity, {})
    initiator, direction = DIRECTION_BY_KIND.get(kind, ("resident", "resident"))
    event = {"seq": len(state["events"]) + 1, "kind": kind, "quantity": quantity, "scope": "/".join(tokens) if tokens else "root", "route": state["route"], "backend": state["backend"], "mode": state["mode"], "scf": parsed_scf, "act": parsed_act, "band": parsed_band, "ik": fields.pop("ik", None), "spin": fields.pop("spin", 0), "primitive": fields.pop("primitive", ""), "caller": fields.pop("caller", None) or _caller(3), "owner": fields.pop("owner", spec.get("owner", "unknown")), "shape": fields.pop("shape", None), "dtype": fields.pop("dtype", None), "bytes": int(fields.pop("bytes", 0) or 0), "initiator": fields.pop("initiator", initiator), "direction": fields.pop("direction", direction), "same_value": fields.pop("same_value", None), "delta": fields.pop("delta", None), "reason": fields.pop("reason", "")}
    event.update(fields)
    state["events"].append(event)
    return event


def enter_scope(state: dict, label: str) -> None: state["scope"].append(label)


def exit_scope(state: dict) -> None:
    if state["scope"]:
        state["scope"].pop()


def _count_node(state: dict, quantity: str, amount: int = 1) -> None:
    entry = state["counters"]["nodes"].setdefault(quantity, {"calls": 0, "by_level": {}})
    entry["calls"] += int(amount)
    level = _level(state["scope"])
    entry["by_level"][level] = int(entry["by_level"].get(level, 0)) + int(amount)


def _patch(state: dict, owner: Any, name: str, factory: Callable[[Any], Any]) -> bool:
    original = getattr(owner, name, None)
    if original is None or not callable(original):
        return False
    state["patches"].append((owner, name, original, name in getattr(owner, "__dict__", {})))
    setattr(owner, name, factory(original))
    return True


def _make_wrapper(state: dict, label: str, after: Callable | None = None, before: Callable | None = None) -> Callable:
    def factory(original: Any) -> Callable:
        def wrapper(*arguments: Any, **kwargs: Any) -> Any:
            previous = before(arguments, kwargs) if before is not None else None
            state["counters"]["calls"][label] = int(state["counters"]["calls"].get(label, 0)) + 1
            state["begin"]((label,))
            try:
                result = original(*arguments, **kwargs)
            finally:
                state["end"]()
            if after is not None:
                after(arguments, kwargs, result, previous)
            return result
        return wrapper
    return factory


def _record_after(state: dict, kind: str, quantity: str, reason: str) -> Callable:
    def after(arguments: Any, kwargs: Any, result: Any, previous: Any) -> None:
        _record(state, kind, quantity, reason=reason)
    return after


def _build_counts(state: dict) -> dict[str, int]:
    context = getattr(state["session_backend"], "_context", None)
    counts: dict[str, int] = {}
    for prop, quantity in BUILD_COUNTERS.items():
        try:
            counts[quantity] = int(getattr(context, prop, 0)) if context is not None else 0
        except (TypeError, ValueError):
            counts[quantity] = 0
    return counts


def _context_array(state: dict, field: str, index_arguments: Sequence[Any]) -> np.ndarray | None:
    context = getattr(state["session_backend"], "_context", None)
    getter = getattr(context, field, None) if context is not None else None
    if getter is None:
        return None
    try:
        return np.asarray(getter(*index_arguments)).reshape(-1)
    except Exception:
        return None


def _patch_views(state: dict, backend: Any) -> None:
    for name in VIEW_ACCESSORS:
        if getattr(backend, name, None) is None:
            continue

        def make_view(original: Any, accessor: str = name) -> Callable:
            def wrapper(*arguments: Any, **kwargs: Any) -> Any:
                result = original(*arguments, **kwargs)
                if isinstance(result, np.ndarray):
                    views, slot = state["counters"]["views"], state["counters"]["views"]["by_name"].setdefault(accessor, {"calls": 0, "bytes": 0})
                    views["calls"] += 1
                    views["bytes"] += int(result.nbytes)
                    views["writeable_calls"] += int(bool(result.flags.writeable))
                    slot["calls"] += 1
                    slot["bytes"] += int(result.nbytes)
                return result
            return wrapper

        _patch(state, backend, name, make_view)


def _make_push_wrapper(state: dict, push_name: str, field: str) -> Callable:
    def factory(original: Any) -> Callable:
        def wrapper(*arguments: Any, **kwargs: Any) -> Any:
            values = kwargs.get("values", arguments[-1] if arguments else None)
            index_arguments = tuple(arguments[:-1]) if arguments else ()
            array = np.asarray(values) if values is not None else None
            nbytes = int(array.nbytes) if array is not None else 0
            before_array = _context_array(state, field, index_arguments) if array is not None and not field.startswith("stress_") else None
            counts = state["counters"]["push_fields"].setdefault(field, {"calls": 0, "bytes": 0, "same_value": 0})
            counts["calls"] += 1
            counts["bytes"] += nbytes
            version_before = int(state["wfc_version"](int(arguments[0]))) if field == "wfc" and arguments else None
            result = original(*arguments, **kwargs)
            state["counters"]["calls"][f"push_{field}"] = int(state["counters"]["calls"].get(f"push_{field}", 0)) + 1
            same = None
            if before_array is not None and array is not None and before_array.size == array.size:
                same = bool(np.array_equal(before_array, array.reshape(-1)))
            if same is True:
                counts["same_value"] += 1
            extra: dict[str, Any] = {} if version_before is None else {"wfc_version_before": version_before, "wfc_version_after": int(state["wfc_version"](int(arguments[0])))}
            _record(state, "ion_move" if field == "positions" else "push_write", _push_quantity(field), primitive=push_name, shape=list(array.shape) if array is not None else None, dtype=str(array.dtype) if array is not None else None, bytes=nbytes, same_value=same, reason="same_value_reentry" if same else "explicit_push_writeback", ik=int(arguments[0]) if field in ("wfc", "evals", "g_shifted", "kinetic") and arguments else None, **extra)
            return result
        return wrapper
    return factory


def _make_build_wrapper(state: dict, step_name: str, descriptor_name: str, expected_q: Sequence[str]) -> Callable:
    def factory(original: Any) -> Callable:
        def wrapper(*arguments: Any, **kwargs: Any) -> Any:
            before = _build_counts(state)
            desc_before = id(getattr(state["session_backend"], descriptor_name, None))
            result = original(*arguments, **kwargs)
            state["counters"]["calls"][step_name] = int(state["counters"]["calls"].get(step_name, 0)) + 1
            after = _build_counts(state)
            desc_after = id(getattr(state["session_backend"], descriptor_name, None))
            changed = {q: after[q] - before.get(q, 0) for q in after if after[q] != before.get(q, 0)}
            emitted: set[str] = set()
            for quantity, delta in sorted(changed.items()):
                if delta > 0:
                    _record(state, "recompute", quantity, primitive=step_name, delta=int(delta), reason="build_count_increased")
                    emitted.add(quantity)
            if step_name == "allocate_boxes":
                if desc_after == desc_before:
                    _record(state, "reuse_skip", "box_geometry", primitive=step_name, reason="same_declaration_shortcut", same_value=True)
                elif "box_geometry" not in emitted:
                    _record(state, "recompute", "box_geometry", primitive=step_name, delta=1, reason="geometry_rebuilt")
            else:
                for quantity in expected_q:
                    if quantity not in emitted:
                        _record(state, "reuse_skip", quantity, primitive=step_name, reason="same_key_shortcut", same_value=True)
            return result
        return wrapper
    return factory


def _patch_pushes(state: dict, backend: Any) -> None:
    for name in sorted(item for item in dir(backend) if item.startswith("push_")):
        if callable(getattr(backend, name, None)):
            _patch(state, backend, name, _make_push_wrapper(state, name, name[5:]))


def _generation_after(state: dict, session: Any, primitive: str) -> Callable:
    def after(arguments: Any, kwargs: Any, result: Any, previous: Any) -> None:
        guard = getattr(session, "_vxc_state", None)
        now = int(guard.get("generation", 0)) if isinstance(guard, dict) else 0
        if now != previous:
            _record(state, "generation_notice", "density_generation", primitive=primitive, delta=now - previous, reason="C4_density_generation_bump", generation_before=previous, generation_after=now)
    return after


def _patch_core(state: dict, session: Any, backend: Any) -> None:
    def npt() -> int:
        return int(backend.ngrid_x) * int(backend.ngrid_y) * int(backend.ngrid_z)

    def signature() -> list[list[str]]:
        return [[str(item["name"]), str(item["kind"]), str(item.get("strategy", ""))] for item in backend.expression_view()["items"]]

    def after_accept(arguments: Any, kwargs: Any, result: Any, previous: Any) -> None:
        ik = int(arguments[0]) if arguments else 0
        _record(state, "accept_slot_switch", "wfc_front_back", primitive="accept_wfc", ik=ik, reason="accept_front_back_swap", wfc_version_before=previous, wfc_version_after=int(state["wfc_version"](ik)))

    def after_eigensolve(arguments: Any, kwargs: Any, result: Any, previous: Any) -> None:
        ik = int(arguments[0]) if arguments else 0
        after = int(state["wfc_version"](ik))
        if str(getattr(result[0], "name", "")) == "OK" and after != previous:
            _record(state, "eigensolve", "wfc_front_back", primitive="eigensolve", ik=ik, reason="eigensolve_ok_internal_accept", wfc_version_before=previous, wfc_version_after=after)

    def after_rho(arguments: Any, kwargs: Any, result: Any, previous: Any) -> None:
        _record(state, "kernel_overwrite", "rho_grid", primitive="rho_from_wfc", ik=int(arguments[0]) if arguments else 0, shape=[npt()], dtype="float64", bytes=npt() * 8, reason="rho_from_wfc_covers_rho_grid")

    def after_potential(arguments: Any, kwargs: Any, result: Any, previous: Any) -> None:
        _record(state, "kernel_overwrite", "potential_v_r", primitive="potential_grid", shape=[npt()], dtype="complex128", bytes=npt() * 16, reason="potential_assembly_overwrites_V_r")

    def after_hpsi(arguments: Any, kwargs: Any, result: Any, previous: Any) -> None:
        ik = int(arguments[0]) if arguments else 0
        nband = int(getattr(backend, "nband", 0))
        ng = int(getattr(backend, "wave_count", lambda _: 0)(ik))
        reason = "c++_fast_path" if bool(getattr(getattr(backend, "_expression", None), "is_default", True)) else "expression_compose"
        _record(state, "act_apply", "act_apply", primitive="hpsi", ik=ik, shape=[nband, ng], dtype="complex128", bytes=nband * ng * 16, reason=reason)
        for band in range(nband):
            _record(state, "act_band_eval", "hpsi_band", primitive="hpsi", ik=ik, band_override=band, shape=[ng], dtype="complex128", bytes=ng * 16, reason=reason)

    def after_rayleigh(arguments: Any, kwargs: Any, result: Any, previous: Any) -> None:
        ik = int(arguments[0]) if arguments else 0
        nband = int(getattr(backend, "nband", 0))
        ng = int(getattr(backend, "wave_count", lambda _: 0)(ik))
        _record(state, "rayleigh_ritz", "wfc_back", primitive="rayleigh_ritz", ik=ik, shape=[nband, ng], dtype="complex128", bytes=nband * ng * 16, reason="rayleigh_ritz_writes_back")

    def after_expression(arguments: Any, kwargs: Any, result: Any, previous: Any) -> None:
        after = signature()
        _record(state, "expression_change", "expression", primitive="edit_operator_expression", same_value=previous == after, reason="operator_expression_edit", before=previous, after=after)

    def before_generation(arguments: Any, kwargs: Any) -> int:
        guard = getattr(session, "_vxc_state", None)
        return int(guard.get("generation", 0)) if isinstance(guard, dict) else 0

    version_before = lambda arguments, kwargs: int(state["wfc_version"](int(arguments[0]) if arguments else 0))
    _patch(state, backend, "setup", _make_wrapper(state, "setup", _record_after(state, "setup_entry", "setup", "setup_rebuild")))
    _patch(state, backend, "clean", _make_wrapper(state, "clean", _record_after(state, "clean_entry", "setup", "clean_release")))
    for name, quantity in (("allocate_eigensolve", "wfc_front_back"), ("allocate_kb", "kb_group"), ("allocate_rho", "rho_group"), ("allocate_potential", "potential_slots"), ("allocate_forces", "forces_group")):
        _patch(state, backend, name, _make_wrapper(state, name, _record_after(state, "allocate", quantity, "group_allocate")))
    _patch(state, backend, "accept_wfc", _make_wrapper(state, "accept_wfc", after_accept, version_before))
    _patch(state, backend, "eigensolve", _make_wrapper(state, "eigensolve", after_eigensolve, version_before))
    _patch(state, backend, "rho_from_wfc", _make_wrapper(state, "rho_from_wfc", after_rho))
    _patch(state, backend, "potential_grid", _make_wrapper(state, "potential_grid", after_potential))
    _patch(state, backend, "hpsi", _make_wrapper(state, "hpsi", after_hpsi))
    _patch(state, backend, "rayleigh_ritz", _make_wrapper(state, "rayleigh_ritz", after_rayleigh))
    _patch(state, backend, "edit_operator_expression", _make_wrapper(state, "edit_operator_expression", after_expression, lambda a, k: signature()))
    for name in ("rho_from_wfc", "g_to_grid"):
        _patch(state, session, name, _make_wrapper(state, f"facade:{name}", _generation_after(state, session, name), before_generation))


def _patch_build_steps(state: dict) -> None:
    access, residency, boxes, cache, vloc_lr = (importlib.import_module(name) for name in ("adm.session._boxes.access", "adm.session._boxes.residency", "adm.session._boxes", "adm.session._box_cache", "adm.session._vloc_lr"))
    owner_map: dict[str, list[Any]] = {"allocate_boxes": [access, residency, boxes], "init_box_cache": [cache], "init_vloc_lr_g": [vloc_lr]}
    for step_name, (descriptor_name, expected_q) in BUILD_STEPS.items():
        for owner in owner_map[step_name]:
            _patch(state, owner, step_name, _make_build_wrapper(state, step_name, descriptor_name, expected_q))


def _patch_instrumented(state: dict) -> None:
    layout, psinkr, compose, kinds, box, residency, boxes, cache, vloc_lr = (importlib.import_module(name) for name in ("adm.session._layout", "adm.session._psinkr", "adm.session._expression_compose", "adm.session._expression_kinds", "adm.session._expression_box", "adm.session._boxes.residency", "adm.session._boxes", "adm.session._box_cache", "adm.session._vloc_lr"))

    def count_factory(quantity: str) -> Callable:
        def factory(original: Any) -> Callable:
            def wrapper(*arguments: Any, **kwargs: Any) -> Any:
                _count_node(state, quantity)
                return original(*arguments, **kwargs)
            return wrapper
        return factory

    for owner in (residency, boxes, box):
        _patch(state, owner, "require_boxes", count_factory("guard_require_boxes"))
    for owner in (cache, vloc_lr):
        _patch(state, owner, "require_box_cache", count_factory("guard_require_box_cache"))
    _patch(state, vloc_lr, "require_vloc_lr_g", count_factory("guard_vloc_lr_key"))
    _patch(state, vloc_lr, "_vloc_lr_key", count_factory("guard_vloc_lr_key"))

    def digest_factory(original: Any) -> Callable:
        def wrapper(*arguments: Any, **kwargs: Any) -> Any:
            entry = state["counters"]["sha256"]
            entry["calls"] += 1
            level = _level(state["scope"])
            entry["by_level"][level] = int(entry["by_level"].get(level, 0)) + 1
            return original(*arguments, **kwargs)
        return wrapper

    state["patches"].append((hashlib, "sha256", hashlib.sha256, True))
    setattr(hashlib, "sha256", digest_factory(hashlib.sha256))

    def lookup_factory(original: Any) -> Callable:
        def wrapper(*arguments: Any, **kwargs: Any) -> Any:
            result = original(*arguments, **kwargs)
            _count_node(state, "act_cache_lookup")
            state["counters"]["act_cache"]["hits" if result is not None else "misses"] += 1
            return result
        return wrapper

    for owner in (layout, kinds, compose, box):
        _patch(state, owner, "_act_cache_of", lookup_factory)

    @contextmanager
    def hooked_cache_scope(session_object: Any) -> Iterator[dict]:
        state["counters"]["act_cache"]["entries"] += 1
        original_context = layout._act_cache(session_object)
        _record(state, "allocate", "act_scope_cache", primitive="_act_cache", reason="act_scope_cache_enter")
        cache_dict = original_context.__enter__()
        try:
            if state["lifetime_extension"] and state["extended_cache"] is not None:
                cache_dict.update(state["extended_cache"])
                _record(state, "reuse", "act_scope_cache", primitive="_act_cache", reason="lifetime_extension_injection", extended_lifetime=True)
            yield cache_dict
        finally:
            if state["lifetime_extension"] and state["extended_cache"] is None:
                state["extended_cache"] = dict(cache_dict)
                _record(state, "write", "act_scope_cache", primitive="_act_cache", reason="lifetime_extension_retain", extended_lifetime=True)
            else:
                _record(state, "free", "act_scope_cache", primitive="_act_cache", reason="act_scope_cache_exit")
            original_context.__exit__(None, None, None)

    _patch(state, compose, "_act_cache", lambda _original: hooked_cache_scope)

    def identity_factory(original: Any) -> Callable:
        def wrapper(*arguments: Any, **kwargs: Any) -> Any:
            result = original(*arguments, **kwargs)
            hit = result is not None
            _count_node(state, "resident_wfc_identity")
            state["counters"]["identity"]["hits" if hit else "misses"] += 1
            _record(state, "identity_check", "resident_wfc_identity", primitive="_resident_wfc_offset", reason="resident_view_hit" if hit else "non_view_fallback")
            return result
        return wrapper

    _patch(state, box, "_resident_wfc_offset", identity_factory)

    def scatter_factory(original: Any) -> Callable:
        def wrapper(*arguments: Any, **kwargs: Any) -> Any:
            call_site = _caller(2)
            result = original(*arguments, **kwargs)
            quantity = "vloc_lr_g_consumption_scatter" if "vloc_lr_reciprocal" in call_site else "scatter_rows"
            array = np.asarray(result)
            _count_node(state, quantity)
            state["counters"]["allocations"]["scatter_calls"] += 1
            state["counters"]["allocations"]["scatter_bytes"] += int(array.nbytes)
            _record(state, "scatter", quantity, primitive="scatter_rows", shape=list(array.shape), dtype=str(array.dtype), bytes=int(array.nbytes), caller=call_site, reason="scatter_new_array")
            return result
        return wrapper

    for owner in (layout, psinkr, kinds, box, compose):
        _patch(state, owner, "scatter_rows", scatter_factory)

    def ensure_factory(original: Any) -> Callable:
        def wrapper(session_object: Any, ik: int, band: int) -> Any:
            context = getattr(_backend_of(session_object), "_context", None)
            before = int(getattr(context, "psinkr_refresh_count", 0)) if context is not None else 0
            result = original(session_object, ik, band)
            after = int(getattr(context, "psinkr_refresh_count", 0)) if context is not None else 0
            kind = "recompute" if after > before else "reuse_skip"
            _record(state, kind, "psinkr_block", primitive="ensure_psinkr", ik=int(ik), band_override=int(band), delta=after - before if kind == "recompute" else None, same_value=kind == "reuse_skip", reason="band_or_version_change_ifft" if kind == "recompute" else "same_label_zero_ifft")
            return result
        return wrapper

    for owner in (psinkr, box):
        _patch(state, owner, "ensure_psinkr", ensure_factory)


def _patch_allocations(state: dict) -> None:
    for name in ("zeros", "empty", "ones"):
        def make_alloc(original: Any, alloc_name: str = name) -> Callable:
            def wrapper(*arguments: Any, **kwargs: Any) -> Any:
                result = original(*arguments, **kwargs)
                if isinstance(result, np.ndarray):
                    slot = state["counters"]["allocations"][f"np_{alloc_name}"]
                    level = _level(state["scope"])
                    slot["calls"] += 1
                    slot["bytes"] += int(result.nbytes)
                    slot["by_level"][level] = int(slot["by_level"].get(level, 0)) + 1
                return result
            return wrapper
        _patch(state, np, name, make_alloc)


def _patch_mpi(state: dict) -> None:
    try:
        cls = getattr(importlib.import_module("adm.session._mpi.session"), "MpiSession", None)
    except Exception:
        cls = None
    state["counters"]["mpi"]["hooks_installed"] = cls is not None
    if cls is None:
        return
    for name, metric in (("_read", "fetch"), ("_write", "push"), ("_refresh", "refresh")):
        if not hasattr(cls, name):
            continue
        original = getattr(cls, name)

        def factory(original: Any, metric_name: str = metric) -> Callable:
            def wrapper(self: Any, *arguments: Any, **kwargs: Any) -> Any:
                counters = state["counters"]["mpi"]
                if metric_name == "push" and len(arguments) >= 2:
                    counters["push_bytes"] += int(np.asarray(arguments[1]).nbytes)
                result = original(self, *arguments, **kwargs)
                if metric_name == "fetch":
                    counters["fetch_calls"] += 1
                    counters["fetch_bytes"] += int(np.asarray(result).nbytes)
                elif metric_name == "push":
                    counters["push_calls"] += 1
                else:
                    counters["refresh_calls"] += 1
                return result
            return wrapper
        setattr(cls, name, factory(original))
        state["patches"].append((cls, name, original, True))


@contextmanager
def instrument(session: Any, *, route: str, mode: str, lifetime_extension: bool = False) -> Iterator[dict]:
    """安装 bench-only instrumentation；退出时恢复全部 monkeypatch（默认不安装即零开销）。"""
    backend = _backend_of(session)
    begin, end = _metering.stopwatch(backend)
    wfc_version = lambda ik: importlib.import_module("adm.session._psinkr").wfc_version_of(backend, ik)
    state: dict[str, Any] = {"session": session, "session_backend": backend, "route": route, "mode": mode, "backend": str(getattr(session, "backend", "threads")), "scope": ["setup"], "events": [], "patches": [], "lifetime_extension": bool(lifetime_extension), "extended_cache": None, "wfc_version": wfc_version, "start_build_counts": {}, "start_refresh": 0, "start_version": 0, "final_refresh": 0, "final_version": 0, "begin": begin, "end": end, "counters": {"calls": {}, "nodes": {}, "push_fields": {}, "views": {"calls": 0, "bytes": 0, "writeable_calls": 0, "by_name": {}}, "act_cache": {"hits": 0, "misses": 0, "entries": 0}, "identity": {"hits": 0, "misses": 0}, "allocations": {"np_zeros": {"calls": 0, "bytes": 0, "by_level": {}}, "np_empty": {"calls": 0, "bytes": 0, "by_level": {}}, "np_ones": {"calls": 0, "bytes": 0, "by_level": {}}, "scatter_calls": 0, "scatter_bytes": 0}, "sha256": {"calls": 0, "by_level": {}}, "mpi": {"hooks_installed": False, "fetch_calls": 0, "fetch_bytes": 0, "push_calls": 0, "push_bytes": 0, "refresh_calls": 0}}}
    try:
        state["start_build_counts"] = _build_counts(state)
        state["start_refresh"] = int(getattr(getattr(backend, "_context", None), "psinkr_refresh_count", 0))
        state["start_version"] = int(wfc_version(0))
        _patch_views(state, backend)
        _patch_pushes(state, backend)
        _patch_core(state, session, backend)
        _patch_build_steps(state)
        _patch_instrumented(state)
        _patch_allocations(state)
        _patch_mpi(state)
        yield state
    finally:
        for owner, name, original, had_own in reversed(state["patches"]):
            if had_own:
                setattr(owner, name, original)
            elif hasattr(owner, name):
                delattr(owner, name)
        state["patches"].clear()


def _alignment(events: list[dict], build_delta: dict[str, int], state: dict) -> dict:
    recompute_delta: dict[str, int] = {}
    recompute_events: dict[str, int] = {}
    for event in events:
        if event["kind"] == "recompute" and event["quantity"] in BUILD_COUNTERS.values():
            recompute_delta[event["quantity"]] = recompute_delta.get(event["quantity"], 0) + int(event.get("delta") or 0)
            recompute_events[event["quantity"]] = recompute_events.get(event["quantity"], 0) + 1
    checks: dict[str, dict] = {}
    for quantity in sorted(set(BUILD_COUNTERS.values())):
        expected, recorded = int(build_delta.get(quantity, 0)), int(recompute_delta.get(quantity, 0))
        checks[quantity] = {"build_count_delta": expected, "event_delta_sum": recorded, "recompute_events": int(recompute_events.get(quantity, 0)), "aligned": expected == recorded}
    psinkr_recompute = sum(int(event.get("delta") or 0) for event in events if event["quantity"] == "psinkr_block" and event["kind"] == "recompute")
    refresh_delta = int(state["final_refresh"]) - int(state["start_refresh"])
    checks["psinkr_refresh_count"] = {"event_delta_sum": psinkr_recompute, "refresh_count_delta": refresh_delta, "final_refresh_count": int(state["final_refresh"]), "aligned": psinkr_recompute == refresh_delta}
    wfc_events = sum(1 for event in events if event["kind"] in ("accept_slot_switch", "eigensolve") or (event["kind"] == "push_write" and event["primitive"] == "push_wfc"))
    version_delta = int(state["final_version"]) - int(state["start_version"])
    checks["wfc_version"] = {"bump_events": int(wfc_events), "wfc_version_delta": version_delta, "final_version": int(state["final_version"]), "aligned": wfc_events == version_delta}
    return {"checks": checks, "all_aligned": all(bool(item["aligned"]) for item in checks.values())}


def analyze_gantt(events: list[dict], counters: dict, *, route: str) -> dict:
    spans: dict[str, dict] = {}
    for event in events:
        quantity = event["quantity"]
        span = spans.setdefault(quantity, {"first": event["seq"], "last": event["seq"], "count": 0, "kinds": {}, "levels": {}, "scopes": []})
        span["last"] = event["seq"]
        span["count"] += 1
        span["kinds"][event["kind"]] = span["kinds"].get(event["kind"], 0) + 1
        level = _level(event["scope"].split("/"))
        span["levels"][level] = span["levels"].get(level, 0) + 1
        if event["scope"] not in span["scopes"]:
            span["scopes"].append(event["scope"])
    structural = {"recompute", "allocate", "kernel_overwrite", "push_write", "accept_slot_switch", "ion_move"}
    mismatches: list[dict] = []
    for quantity, spec in STATIC_LIFECYCLE.items():
        observed: dict[str, int] = {}
        for event in events:
            if event["quantity"] == quantity and event["kind"] in structural:
                level = _level(event["scope"].split("/"))
                observed[level] = observed.get(level, 0) + 1
        node = counters["nodes"].get(quantity)
        if node:
            for level, count in node["by_level"].items():
                observed[level] = observed.get(level, 0) + int(count)
        if observed:
            deepest = max(observed, key=lambda level: LEVEL_ORDER.get(level, -1))
            if LEVEL_ORDER.get(deepest, -1) > LEVEL_ORDER[spec["period"]]:
                mismatches.append({"quantity": quantity, "expected_period": spec["period"], "observed_levels": observed, "owner": spec["owner"], "source": spec["source"], "highlight": "▒"})
    warnings: list[dict] = []
    open_spans: dict[str, list[dict]] = {}
    closing = {"free", "invalidate", "clean_entry"}
    overwrite_kinds = {"recompute", "kernel_overwrite", "push_write", "accept_slot_switch", "ion_move", "setup_entry"}
    for event in events:
        quantity = event["quantity"]
        spec = STATIC_LIFECYCLE.get(quantity)
        if spec is None:
            continue
        kind = event["kind"]
        key = _period_key(event["scope"].split("/"), spec["period"])
        if kind in closing:
            open_spans.pop(quantity, None)
            continue
        spans_open = open_spans.setdefault(quantity, [])
        if kind == "allocate":
            spans_open.append({"key": key, "scope": event["scope"], "start_seq": event["seq"]})
        elif kind == "reuse":
            stale = next((span for span in spans_open if span["key"] != key), None)
            if stale is not None:
                warnings.append({"quantity": quantity, "expected_period": spec["period"], "first_scope": stale["scope"], "extended_scope": event["scope"], "reason": event.get("reason", ""), "kind": kind, "extended_lifetime": bool(event.get("extended_lifetime", False)), "highlight": "▒"})
        elif kind in overwrite_kinds:
            open_spans[quantity] = [{"key": key, "scope": event["scope"], "start_seq": event["seq"]}]
    return {"route": route, "spans": spans, "mismatches": mismatches, "lifetime_warnings": warnings, "lifetime_extension_detected": bool(warnings), "mismatch_detected": bool(mismatches)}


def summarize(state: dict, *, elapsed_seconds: float, extra: dict[str, Any] | None = None) -> dict:
    """把一次 instrumentation 运行折成 JSON 友好结果（事件 + 计数 + 对齐 + 甘特分析）。"""
    backend = state["session_backend"]
    events, counters = state["events"], state["counters"]
    end_counts = _build_counts(state)
    start_counts = state["start_build_counts"]
    build_delta = {q: end_counts[q] - int(start_counts.get(q, 0)) for q in end_counts}
    result: dict[str, Any] = {"route": state["route"], "mode": state["mode"], "backend": state["backend"], "wall_seconds": float(elapsed_seconds), "events": events, "event_count": len(events), "counters": counters, "build_counts": {"start": start_counts, "end": end_counts, "delta": build_delta}, "alignment": _alignment(events, build_delta, state), "timing": _metering.snapshot(backend), "gantt": analyze_gantt(events, counters, route=state["route"]), "build_count_family": end_counts, "resident_bytes": int(getattr(backend, "residency_bytes", 0))}
    if extra:
        result["extra"] = extra
    return result
