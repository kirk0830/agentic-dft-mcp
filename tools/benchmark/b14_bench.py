"""wave-23/B14 两步多 act 真实生命周期计量与动态甘特（bench-only 自测 driver）。

四路分表（默认 PW / 编辑表达式 / 球盒 / 均匀盒）× 两模式（固定输入回放 / 自然收敛 SCF），
小 Si 正交 cubic fixture、OMP1；消费既有参考编排（``_reference``）与计量设施（``_metering`` /
build_count 族 / ``psinkr_refresh_count`` / ``wfc_version``），instrumentation 全部在
:mod:`tools.benchmark.b14_trace` 的 tool 层 monkeypatch 内、退出即恢复。禁改生产/测试/配置。
渲染、排名、候选方向（证据方向，不实施）在本模块；计时只报告禁断言。
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
for _extra in (REPO_ROOT / "python", REPO_ROOT / "tests" / "python", REPO_ROOT / "tests" / "python" / "test_session"):
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

from adm.scf.davidson import (  # noqa: E402
    DEFAULT_ENERGY_TOLERANCE,
    DEFAULT_EXPANSION_FACTOR,
    DEFAULT_MAX_ITERATIONS,
    DEFAULT_RESIDUAL_TOLERANCE,
)
from adm.scf.input import prepare_input  # noqa: E402
from adm.scf.driver._setup import DEFAULT_NBAND_SMEARING_FACTOR  # noqa: E402
from adm.session import Session, _psinkr, _reference  # noqa: E402
from si_fixtures import si_input  # noqa: E402
from tools.benchmark.b14_trace import (  # noqa: E402
    EVENT_CLASSES,
    ROUTES,
    enter_scope,
    exit_scope,
    instrument,
    summarize,
)

CELL_ANGSTROM = 4.5
FIXTURE_POSITIONS = [[0.25, 0.25, 0.25], [0.75, 0.75, 0.75]]
FIXTURE_SYMBOLS = ["Si", "Si"]
NBAND = 4
NACTS = 2
BOX_RC = 2.2
BOX_ETA = 15.0
SPHERICAL_RADIAL = 6
SPHERICAL_ANGULAR = 7
BOX_ROUTES = ("box_spherical", "box_uniform")
MOVE_DISPLACEMENT = 0.05


def fixture_config() -> dict:
    """小 Si 正交 cubic 输入 → prepare_input 归一化 config（Bohr / Hartree）。"""
    raw = si_input(cell=np.eye(3) * CELL_ANGSTROM,
                   atoms={"symbols": list(FIXTURE_SYMBOLS), "positions": FIXTURE_POSITIONS, "fractional": True})
    return prepare_input(raw)


def stage_kwargs() -> dict[str, Any]:
    return {"energy_tolerance": DEFAULT_ENERGY_TOLERANCE, "residual_tolerance": DEFAULT_RESIDUAL_TOLERANCE,
            "max_eigen_iterations": DEFAULT_MAX_ITERATIONS,
            "expansion_factor": DEFAULT_EXPANSION_FACTOR, "use_nlcc": True, "smearing_sigma": 0.0,
            "smearing_method": "fermi-dirac", "nband": NBAND, "nband_smearing_factor": DEFAULT_NBAND_SMEARING_FACTOR}


def box_keywords(route: str) -> dict[str, Any]:
    if route == "box_spherical":
        return {"spherical_radial_order": SPHERICAL_RADIAL, "spherical_angular_order": SPHERICAL_ANGULAR}
    return {}


def configure_route(session: Session, route: str, species_tables: list[dict]) -> None:
    """路线声明：默认 PW / 编辑表达式（非默认顺序，物理同）/ 球盒 / 均匀盒。"""
    if route == "default_pw":
        session.edit_operator_expression("reset")
        return
    if route == "expression_compose":
        session.edit_operator_expression("reset")
        session.edit_operator_expression("remove", name="vloc")
        session.edit_operator_expression("add", name="vloc", kind="vloc")
        return
    session.allocate_boxes(np.array([BOX_RC], dtype=np.float64), eta=BOX_ETA, **box_keywords(route))
    session.init_box_cache(species_tables)
    strategy = "box_spherical" if route == "box_spherical" else "box_uniform"
    session.edit_operator_expression("reset")
    session.edit_operator_expression("remove", name="vloc")
    session.edit_operator_expression("remove", name="kb")
    session.edit_operator_expression("add", name="vloc_sr", kind="vloc_sr")
    session.edit_operator_expression("add", name="vloc_lr", kind="vloc_lr")
    session.edit_operator_expression("add", name="kb", kind="kb", strategy=strategy)


def _box_reentry(session: Session, route: str, species_tables: list[dict]) -> None:
    """同声明/同键重入探针：allocate_boxes + init_box_cache + init_vloc_lr_g 应零重建。"""
    session.allocate_boxes(np.array([BOX_RC], dtype=np.float64), eta=BOX_ETA, **box_keywords(route))
    session.init_box_cache(species_tables)
    session.init_vloc_lr_g()


def _generation_step(session: Session, staged: dict, route: str, rho_in: np.ndarray, positions: np.ndarray,
                     state: dict, *, step: int) -> dict:
    """一个固定几何 SCF 步：势 staging → potential_grid → act×N → 占据/密度/能量/残差。"""
    rho_xc_total, exc_grid, _vxc = _reference.calc_vh_vloc_vxc(
        session, rho_in, staged["species"], staged["species_index"], positions, staged["rho_core_grid"], xc=staged["xc"])
    session.potential_grid()
    if step == 1 and route in BOX_ROUTES:
        session.init_vloc_lr_g()
    if step == 2 and route in BOX_ROUTES:
        _box_reentry(session, route, staged["species"])
    for act in range(1, NACTS + 1):
        enter_scope(state, f"act:{act}")
        session.hpsi(0, None, None)
        session.rayleigh_ritz(0, int(staged["nband"]))
        exit_scope(state)
    session.accept_wfc(0)
    evals = np.asarray(session.evals(0))[: int(staged["nband"])]
    occupations, number_of_bands, _fermi, entropy = _reference.calc_occupation(
        session, staged["kweights"], staged["number_of_electrons"], 0.0, [evals], "fermi-dirac")
    rho_new = _reference.accumulate_rho(session, occupations, staged["kweights"])
    terms = _reference.calc_energy(
        session, occupations, staged["kweights"], staged["ewald_energy"], entropy, 0.0,
        rho_val_grid=rho_in, rho_total_grid=rho_xc_total, exc_grid=exc_grid, number_of_bands=number_of_bands)
    drho = _reference.calc_drho(session, rho_new, rho_in, staged["number_of_electrons"])
    converged = _reference.check_rho_e_conv(drho, terms["free_energy"], None, 1e-8, 1e-8)
    return {"rho_new": rho_new, "energy": float(terms["energy"]), "drho": float(drho), "converged": bool(converged)}


def _capture_finals(session: Session, state: dict) -> None:
    context = getattr(session._impl, "_context", None)
    state["final_refresh"] = int(getattr(context, "psinkr_refresh_count", 0))
    state["final_version"] = int(_psinkr.wfc_version_of(session._impl, 0))


def _clean_reset_phase(session: Session, state: dict, cell: np.ndarray, cutoff: float, k_cart: np.ndarray) -> None:
    enter_scope(state, "clean_reset")
    session.clean()
    session.setup(np.asarray(cell, dtype=np.float64).ravel(), float(cutoff), np.asarray(k_cart, dtype=np.float64))
    exit_scope(state)


def fixed_replay(route: str, *, lifetime_extension: bool = False) -> dict:
    """固定输入回放：同输入重复喂原语（两步），覆盖七类写事件与 ion_move/clean_reset 探针。"""
    config = fixture_config()
    session = Session(n_threads=1)
    try:
        with instrument(session, route=route, mode="fixed_replay", lifetime_extension=lifetime_extension) as state:
            clock_start = time.perf_counter()
            staged = _reference._stage(session, config, **stage_kwargs())
            configure_route(session, route, staged["species"])
            rho_in = np.asarray(staged["rho_grid"], dtype=np.float64)
            positions = np.asarray(staged["positions"], dtype=np.float64)
            if route in BOX_ROUTES:
                _reference.calc_vh_vloc_vxc(session, rho_in, staged["species"], staged["species_index"],
                                            positions, staged["rho_core_grid"], xc=staged["xc"])
                session.potential_grid()
                session.init_vloc_lr_g()
            step_records: list[dict] = []
            for step in (1, 2):
                enter_scope(state, f"scf:{step}")
                step_records.append(_generation_step(session, staged, route, rho_in, positions, state, step=step))
                exit_scope(state)
            enter_scope(state, "ion_move")
            moved = positions.copy()
            moved[:, 0] += MOVE_DISPLACEMENT
            session.push_positions(moved)
            if route in BOX_ROUTES:
                session.allocate_boxes(np.array([BOX_RC], dtype=np.float64), eta=BOX_ETA, **box_keywords(route))
                session.init_box_cache(staged["species"])
                _reference.calc_vh_vloc_vxc(session, rho_in, staged["species"], staged["species_index"],
                                            moved, staged["rho_core_grid"], xc=staged["xc"])
                session.potential_grid()
                session.init_vloc_lr_g()
            exit_scope(state)
            _capture_finals(session, state)
            _clean_reset_phase(session, state, config["cell"], config["cutoff_hartree"],
                               np.asarray(staged["kpoints"]["k_cart"], dtype=np.float64))
            elapsed = time.perf_counter() - clock_start
            return summarize(state, elapsed_seconds=elapsed, extra={
                "lifetime_extension_injection": bool(lifetime_extension), "fixed_input_same_rho_repeated": True,
                "nband": NBAND, "nacts": NACTS,
                "steps": [{"energy": r["energy"], "drho": r["drho"], "converged": r["converged"]} for r in step_records],
            })
    finally:
        session.close()


def converged_scf(route: str, *, max_iterations: int = 60, lifetime_extension: bool = False) -> dict:
    """自然收敛 SCF（既有 reference_scf；路线/盒 setup 经 tool 层 wrapper，不改参考编排）。"""
    config = fixture_config()
    session = Session(n_threads=1)
    original_stage, original_potential, original_solve = _reference._stage, _reference.calc_vh_vloc_vxc, _reference.solve_warm
    holder: dict[str, Any] = {"generation": 0, "initialized": False, "staged": None}
    try:
        with instrument(session, route=route, mode="converged_scf", lifetime_extension=lifetime_extension) as state:
            def stage_wrapper(target: Session, config_input: dict, **options: Any) -> dict:
                staged = original_stage(target, config_input, **options)
                configure_route(target, route, staged["species"])
                holder["staged"] = staged
                return staged

            def potential_wrapper(*arguments: Any, **kwargs: Any) -> Any:
                while state["scope"] and state["scope"][-1].startswith(("scf:", "act:")):
                    exit_scope(state)
                holder["generation"] = int(holder["generation"]) + 1
                enter_scope(state, f"scf:{holder['generation']}")
                out = original_potential(*arguments, **kwargs)
                if route in BOX_ROUTES and not holder["initialized"]:
                    saved_scope = list(state["scope"])
                    state["scope"] = ["setup"]
                    try:
                        arguments[0].init_vloc_lr_g()
                    finally:
                        state["scope"] = saved_scope
                    holder["initialized"] = True
                return out

            def solve_wrapper(*arguments: Any, **kwargs: Any) -> Any:
                enter_scope(state, "act:1")
                try:
                    return original_solve(*arguments, **kwargs)
                finally:
                    exit_scope(state)

            _reference._stage, _reference.calc_vh_vloc_vxc, _reference.solve_warm = stage_wrapper, potential_wrapper, solve_wrapper
            clock_start = time.perf_counter()
            try:
                result = _reference.reference_scf(
                    session, config, max_iter=max_iterations, nband=NBAND, energy_tolerance=DEFAULT_ENERGY_TOLERANCE,
                    max_eigen_iterations=DEFAULT_MAX_ITERATIONS, expansion_factor=DEFAULT_EXPANSION_FACTOR)
            finally:
                elapsed = time.perf_counter() - clock_start
                _reference._stage, _reference.calc_vh_vloc_vxc, _reference.solve_warm = original_stage, original_potential, original_solve
            while state["scope"] and state["scope"][-1].startswith(("scf:", "act:")):
                exit_scope(state)
            _capture_finals(session, state)
            staged = holder["staged"]
            _clean_reset_phase(session, state, config["cell"], config["cutoff_hartree"],
                               np.asarray(staged["kpoints"]["k_cart"], dtype=np.float64))
            return summarize(state, elapsed_seconds=elapsed, extra={
                "iterations": int(result["n_iterations"]), "converged": bool(result["converged"]),
                "energy": float(result["energy"]), "final_drho": float(result["drho_history"][-1]),
                "fixed_input_same_rho_repeated": False, "nband": NBAND,
                "nacts": "internal eigensolve acts + solve_warm residual hpsi (C++ acts not individually traced)",
            })
    finally:
        session.close()


def event_coverage(events: list[dict]) -> dict[str, Any]:
    """七类写事件覆盖摘要（accept/eigensolve 计 accept 类；same_value/reuse_skip 计同值重入）。"""
    counts: dict[str, int] = {name: 0 for name in EVENT_CLASSES}
    for event in events:
        kind = event["kind"]
        if kind in counts:
            counts[kind] += 1
        if kind == "eigensolve":
            counts["accept_slot_switch"] += 1
        if (kind == "reuse_skip" and event.get("same_value") is True) or (kind in ("push_write", "ion_move") and event.get("same_value") is True):
            counts["same_value_reentry"] += 1
        if kind in ("clean_entry", "setup_entry"):
            counts["clean_reset"] += 1
    return {"classes": {name: {"description": EVENT_CLASSES[name], "count": counts[name], "covered": counts[name] > 0} for name in EVENT_CLASSES},
            "all_covered": all(counts[name] > 0 for name in EVENT_CLASSES),
            "generation_notice": sum(1 for event in events if event["kind"] == "generation_notice")}


def render_ascii(analysis: dict) -> str:
    spans = analysis["spans"]
    if not spans:
        return "(no events)"
    max_seq = max(int(span["last"]) for span in spans.values())
    width = 60
    mismatch_q = {item["quantity"] for item in analysis["mismatches"]}
    warning_q = {item["quantity"] for item in analysis["lifetime_warnings"]}
    lines = ["ASCII logical gantt (x = logical event seq, not wall clock)",
             f"scale: 1 char ~ {max(1, max_seq // width)} events; '#'=active span, '▒'=mismatch/lifetime warning"]
    for quantity in sorted(spans):
        span = spans[quantity]
        first, last = int(span["first"]), int(span["last"])
        start_col = int((first - 1) * width / max(max_seq, 1))
        end_col = max(start_col + 1, int(last * width / max(max_seq, 1)))
        mark = "▒" if quantity in mismatch_q or quantity in warning_q else "#"
        bar = "." * start_col + mark * min(end_col - start_col, width - start_col) + "." * max(0, width - end_col)
        flag = "MISMATCH" if quantity in mismatch_q else ("LIFETIME" if quantity in warning_q else "")
        lines.append(f"{quantity:<32} [{first:>4}-{last:>4}] {bar} {flag}".rstrip())
    return "\n".join(lines)


def render_mermaid(analysis: dict) -> str:
    spans = analysis["spans"]
    mismatch_q = {item["quantity"] for item in analysis["mismatches"]}
    warning_q = {item["quantity"] for item in analysis["lifetime_warnings"]}
    lines = ["gantt", "    dateFormat X", "    axisFormat %s", "    title B14 logical lifecycle trace (event seq, not wall clock)"]
    for quantity in sorted(spans):
        span = spans[quantity]
        flag = "MISMATCH" if quantity in mismatch_q else ("LIFETIME_WARNING" if quantity in warning_q else "")
        lines.append(f"    section {quantity}")
        lines.append(f"    {quantity} {flag}".strip() + f" :e{span['first']}, {int(span['first'])}, {int(span['last'])}")
    return "\n".join(lines)


def rank_evidence(result: dict) -> list[dict]:
    """成本/计数排名表（按 meter 项累计耗时降序，再按调用/计数降序；只报告，无断言）。"""
    rows: list[dict] = []
    call_counts = result["counters"]["calls"]
    for item in result["timing"].get("items", []):
        name = str(item.get("name", ""))
        rows.append({"name": name, "kind": str(item.get("kind", "")) or "meter_item",
                     "acts_or_calls": int(item.get("acts", 0)) or int(call_counts.get(name, 0)),
                     "ms": float(item.get("ms", 0.0)), "share": str(item.get("share", "")), "by_level": {}})
    for quantity, entry in result["counters"]["nodes"].items():
        rows.append({"name": quantity, "kind": "instrumented_counter", "acts_or_calls": int(entry["calls"]),
                     "ms": 0.0, "share": "count_only", "by_level": dict(entry["by_level"])})
    for name, entry in call_counts.items():
        rows.append({"name": name, "kind": "primitive_calls", "acts_or_calls": int(entry),
                     "ms": 0.0, "share": "count_only", "by_level": {}})
    rows.sort(key=lambda row: (-row["ms"], -row["acts_or_calls"], row["name"]))
    return rows


def summarize_candidates(results: dict[str, dict], injection: dict) -> dict:
    """据排名给 ≤1 去冗余 + ≤1 寿命合同候选（证据方向，不实施；默认/编辑/盒适用性分开）。"""
    redundancy_options: list[dict] = []
    lifetime_warnings: list[dict] = []
    applicability: dict[str, dict] = {}
    for key, result in results.items():
        analysis = result["gantt"]
        for mismatch in analysis["mismatches"]:
            quantity = mismatch["quantity"]
            counts = result["counters"]["nodes"].get(quantity, {})
            redundancy_options.append({
                "quantity": quantity, "expected_period": mismatch["expected_period"], "owner": mismatch["owner"],
                "source": mismatch["source"], "route_mode": key, "observed_levels": mismatch["observed_levels"],
                "calls": int(counts.get("calls", sum(mismatch["observed_levels"].values()))),
                "event_hits": int(sum(mismatch["observed_levels"].values())),
            })
        for warning in analysis["lifetime_warnings"]:
            lifetime_warnings.append({**warning, "route_mode": key})
        applicability[key] = {
            "mismatch_quantities": sorted(item["quantity"] for item in analysis["mismatches"]),
            "lifetime_warnings": bool(analysis["lifetime_warnings"]),
            "guard_calls": int(sum(result["counters"]["nodes"].get(name, {}).get("calls", 0)
                                   for name in ("guard_require_boxes", "guard_require_box_cache", "guard_vloc_lr_key"))),
            "sha256_calls": int(result["counters"]["sha256"]["calls"]),
            "act_cache_hits": int(result["counters"]["act_cache"]["hits"]),
            "act_cache_entries": int(result["counters"]["act_cache"]["entries"]),
            "identity_hits": int(result["counters"]["identity"]["hits"]),
            "identity_misses": int(result["counters"]["identity"]["misses"]),
        }
    redundancy_options.sort(key=lambda item: (-item["calls"], -item["event_hits"], item["quantity"]))
    selected_redundancy = redundancy_options[0] if redundancy_options else None
    if selected_redundancy is not None:
        evidence = results.get(selected_redundancy["route_mode"], {})
        selected_redundancy["route_evidence"] = {
            "sha256_calls": int(evidence.get("counters", {}).get("sha256", {}).get("calls", 0)),
            "guard_calls_total": int(applicability[selected_redundancy["route_mode"]]["guard_calls"]),
            "scatter_calls": int(evidence.get("counters", {}).get("allocations", {}).get("scatter_calls", 0)),
            "views_bytes": int(evidence.get("counters", {}).get("views", {}).get("bytes", 0)),
        }
    selected_lifetime = lifetime_warnings[0] if lifetime_warnings else None
    if selected_lifetime is None:
        best_hits, best_key = -1, None
        for key, result in results.items():
            hits = int(result["counters"]["act_cache"]["hits"])
            if hits > best_hits:
                best_hits, best_key = hits, key
        selected_lifetime = {
            "quantity": "act_scope_cache", "expected_period": "act",
            "owner": "_layout _act_cache / _expression_kinds potential_group",
            "source": "I15 H8 candidate + injected lifetime-extension probe", "route_mode": best_key,
            "reason": "cross_act_extension_requires_lifetime_contract", "act_cache_hits": max(best_hits, 0),
            "injection_probe": {"triggered": bool(injection["gantt"]["lifetime_extension_detected"]),
                                 "probe_key": "box_spherical:fixed_replay_injection",
                                 "note": "injection retains act-1 cache into act-2 and warns; baseline does not extend"},
        }
    return {"redundancy_candidate": selected_redundancy, "lifetime_contract_candidate": selected_lifetime,
            "applicability_by_route_mode": applicability,
            "candidate_pool_sizes": {"redundancy": len(redundancy_options), "lifetime": len(lifetime_warnings)},
            "note": "evidence direction only; no implementation, no speedup promise; default/edited/box applicability split above"}


def environment_record() -> dict:
    def repository_output(arguments: list[str]) -> str:
        try:
            return subprocess.run(["git", *arguments], cwd=str(REPO_ROOT), check=False, capture_output=True, text=True).stdout.strip()
        except Exception:
            return ""

    return {
        "python": sys.version.split()[0], "platform": platform.platform(),
        "git_head": repository_output(["rev-parse", "--short", "HEAD"]),
        "git_status_short": repository_output(["status", "--short"]).splitlines(),
        "thread_env": {key: os.environ.get(key) for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")},
        "routes": list(ROUTES),
        "fixture": {
            "species": FIXTURE_SYMBOLS, "cell_angstrom": CELL_ANGSTROM, "positions_fractional": FIXTURE_POSITIONS,
            "cutoff_hartree": 8.0, "nband": NBAND, "nacts": NACTS, "box_rc": BOX_RC, "box_eta": BOX_ETA,
            "spherical_orders": [SPHERICAL_RADIAL, SPHERICAL_ANGULAR],
            "orthogonal_cell_note": "box local grid stage A requires diagonal lattice; small cubic Si fixture",
        },
    }


def unique_output_path(path: Path) -> Path:
    if not path.exists():
        return path
    stem, suffix = path.stem, path.suffix
    for index in range(2, 100):
        candidate = path.with_name(f"{stem}-run{index}{suffix}")
        if not candidate.exists():
            return candidate
    raise RuntimeError(f"无法为 {path} 找到未占用的新文件名")


def run_tool_selftest(results: dict[str, dict], injection: dict) -> dict:
    checks: list[dict] = []

    def check(name: str, passed: bool, detail: Any) -> None:
        checks.append({"name": name, "passed": bool(passed), "detail": detail})

    check("results_nonempty", len(results) >= len(ROUTES) * 2, list(results))
    check("alignment_all", all(result["alignment"]["all_aligned"] for result in results.values()),
          {key: result["alignment"]["checks"] for key, result in results.items()})
    merged: dict[str, int] = {}
    for result in results.values():
        for name, entry in result["event_coverage"]["classes"].items():
            merged[name] = merged.get(name, 0) + int(entry["count"])
    check("seven_event_classes_covered", all(merged.get(name, 0) > 0 for name in merged), merged)
    check("c4_generation_notice_visible", sum(r["event_coverage"]["generation_notice"] for r in results.values()) > 0,
          {key: result["event_coverage"]["generation_notice"] for key, result in results.items()})
    box = results.get("box_spherical:fixed_replay")
    if box is not None:
        spherical = [e for e in box["events"] if e["quantity"] == "spherical_table" and e["kind"] == "recompute"]
        uniform_s2 = [e for e in box["events"] if e["quantity"] == "box_s2_table" and e["kind"] == "recompute"]
        spline = [e for e in box["events"] if e["quantity"] == "box_s1_splines" and e["kind"] == "recompute"]
        check("h23_spherical_setup_once", len(spherical) == 1 and all(e["scope"] == "setup" for e in spherical),
              {"count": len(spherical), "scopes": [e["scope"] for e in spherical]})
        check("uniform_s2_rebuilt_per_ion_step", any("ion_move" in e["scope"] for e in uniform_s2),
              {"recompute_scopes": [e["scope"] for e in uniform_s2]})
        check("s1_splines_setup_once", len(spline) == 1 and spline[0]["scope"] == "setup", {"count": len(spline)})
        check("box_guards_present", box["counters"]["nodes"].get("guard_require_boxes", {}).get("calls", 0) > 0,
              box["counters"]["nodes"].get("guard_require_boxes", {}))
        check("box_mismatch_highlighted", bool(box["gantt"]["mismatch_detected"]),
              [m["quantity"] for m in box["gantt"]["mismatches"]])
    default = results.get("default_pw:fixed_replay")
    if default is not None:
        check("default_route_fast_path", any(e["kind"] == "act_apply" and e.get("reason") == "c++_fast_path" for e in default["events"]),
              [e.get("reason") for e in default["events"] if e["kind"] == "act_apply"][:4])
        check("default_route_no_box_guards", default["counters"]["nodes"].get("guard_require_boxes", {}).get("calls", 0) == 0,
              default["counters"]["nodes"].get("guard_require_boxes", {}))
    edited = results.get("expression_compose:fixed_replay")
    if edited is not None:
        check("edited_route_compose_path", any(e["kind"] == "act_apply" and e.get("reason") == "expression_compose" for e in edited["events"]),
              [e.get("reason") for e in edited["events"] if e["kind"] == "act_apply"][:4])
        check("edited_route_act_cache_used", edited["counters"]["act_cache"]["hits"] > 0, edited["counters"]["act_cache"])
    check("views_explicit_surface_not_sealed", sum(r["counters"]["views"]["writeable_calls"] for r in results.values()) > 0,
          {key: result["counters"]["views"]["calls"] for key, result in results.items()})
    check("lifetime_extension_warning_triggered",
          bool(injection["gantt"]["lifetime_extension_detected"])
          and any(w["quantity"] == "act_scope_cache" for w in injection["gantt"]["lifetime_warnings"]),
          {"warnings": injection["gantt"]["lifetime_warnings"]})
    if box is not None:
        check("no_false_lifetime_warning_in_baseline", not box["gantt"]["lifetime_extension_detected"], box["gantt"]["lifetime_warnings"])
    check("mpi_hooks_interface_present", "hooks_installed" in default.get("counters", {}).get("mpi", {}) if default else False,
          default.get("counters", {}).get("mpi", {}) if default else {})
    return {"checks": checks, "passed": all(item["passed"] for item in checks)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="B14 lifecycle trace metering bench-only")
    parser.add_argument("--out", default="~/data/adm-bench-pp/b14-lifecycle-trace-2026-12-21.json")
    parser.add_argument("--routes", default=",".join(ROUTES))
    parser.add_argument("--max-iter", dest="max_iterations", type=int, default=60)
    arguments = parser.parse_args(argv)
    routes = [item.strip() for item in arguments.routes.split(",") if item.strip()]
    results: dict[str, dict] = {}
    for route in routes:
        for mode, call in (("fixed_replay", lambda r=route: fixed_replay(r)),
                           ("converged_scf", lambda r=route: converged_scf(r, max_iterations=arguments.max_iterations))):
            key = f"{route}:{mode}"
            results[key] = call()
            result = results[key]
            result["key"] = key
            result["event_coverage"] = event_coverage(result["events"])
            result["ascii_gantt"] = render_ascii(result["gantt"])
            result["mermaid_gantt"] = render_mermaid(result["gantt"])
            print(f"[b14] {key} events={result['event_count']} aligned={result['alignment']['all_aligned']} "
                  f"mismatch={result['gantt']['mismatch_detected']} lifetime={result['gantt']['lifetime_extension_detected']}")
    injection = fixed_replay("box_spherical", lifetime_extension=True)
    injection["key"] = "box_spherical:fixed_replay_injection"
    injection["event_coverage"] = event_coverage(injection["events"])
    injection["ascii_gantt"] = render_ascii(injection["gantt"])
    injection["mermaid_gantt"] = render_mermaid(injection["gantt"])
    selftest = run_tool_selftest(results, injection)
    aggregated = {
        "environment": environment_record(),
        "config": {
            "routes": routes, "max_iterations": int(arguments.max_iterations),
            "clock": "single continuous perf_counter around each replay call (not sum of medians)",
            "timing_assertions": False,
            "instrumentation": "tool-layer monkeypatch only; restored on exit; zero overhead when not installed",
        },
        "results": results, "lifetime_extension_injection": injection, "selftest": selftest,
        "rankings": {key: rank_evidence(result) for key, result in results.items()},
        "candidate_directions": summarize_candidates(results, injection),
        "untraced_or_missing": [
            "C++ internal Davidson acts (default PW eigensolve) are not individually eventized; only Python session primitives are traced",
            "MPI fetch/push counters are tool-layer hooks on MpiSession._read/_write/_refresh; no MPI run was executed (threads/OMP1 only)",
            "GPU track not run (box/vloc_lr/psinkr declare-unsupported)",
            "converged box/edited routes exercise expression hpsi in solve_warm guard residual; C++ eigensolve internal acts remain default path",
            "new-array allocation counters wrap numpy zeros/empty/ones at Python layer (C++ kernel allocations not included)",
            "sha256 evaluation count wraps hashlib.sha256 calls (C++ hashing not included; all current guard hashing is Python)",
            "init_vloc_lr_g in converged mode is initialized after first vloc_g push and recorded under setup scope (setup-chain semantics)",
            "STATIC_LIFECYCLE is the same I12/I15 quantity set; no second decomposition introduced",
        ],
    }
    out_path = unique_output_path(Path(os.path.expanduser(arguments.out)))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(aggregated, indent=2, allow_nan=False, sort_keys=True, default=str))
    print(f"[b14] selftest_passed={selftest['passed']} out={out_path}")
    if not selftest["passed"]:
        print(f"[b14] failed checks: {[item['name'] for item in selftest['checks'] if not item['passed']]}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
