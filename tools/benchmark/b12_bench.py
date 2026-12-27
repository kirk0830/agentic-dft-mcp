"""wave-23/B12 局部球/方盒/restriction 实验入口（bench-only，不改生产）。

父进程按 OMP 档逐档 spawn 子进程（三线程键仅子进程 env 注入，不 export 全局）；worker 在
运行前记录实际环境（含 commit 与 dirty 文件），执行最小矩阵、独立参照校准、正反配对小例
与共享 W2 成本，结果写入仓外新 JSON（默认不覆盖既有文件）。
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from adm.ao.neighbors import build_neighbor_pairs
from adm.ao_basis import AtomicOrbitalBasis
from adm.scf.periodic_grid import build_interpolator, interpolate_grid
from tools.benchmark.b12_local_grids import (
    BOX_SPACINGS, CELL_SIZE, POSITIONS, RCUT, SHIFTED_POSITIONS, SOURCE_GRIDS,
    SPHERE_ORDERS, array_memory_report, assemble_blocks, block_error, build_field_handle,
    build_geometry, case_budget_estimate, field_error, make_cell, make_quadrature,
    prepare_orbital_cache, sample_field_values,
)
from tools.benchmark.b12_reference import (
    CONSTANT_FIELD_VALUE, array_digest, block_digest, build_grid_field, build_reference_blocks,
    calc_field_primary, calc_field_secondary, collect_lifecycle_diagnostics,
    constant_truncation_checks, field_modes_summary, forward_reverse_pairing, gate_summary,
    make_basis, summarize_diagnostics,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
THREAD_KEYS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
FIELD_FUNCTIONS = {"primary": calc_field_primary, "secondary": calc_field_secondary}
TIMING_KEYS = (
    "setup_geometry_ms", "setup_orbitals_ms", "setup_total_ms", "refresh_primary_ms",
    "repeat_primary_ms", "intervention_write_ms", "refresh_secondary_ms",
    "repeat_secondary_ms", "lifecycle_total_ms",
)


def environment_record(thread_level: int | None) -> dict:
    """worker 启动后记录真实环境：commit + dirty 文件 + 线程环境（不读 UPF）。"""
    cpu_model = "unknown"
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.lower().startswith("model name"):
                cpu_model = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    head = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
                          capture_output=True, text=True).stdout.strip()
    branch = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "--abbrev-ref", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    status = subprocess.run(["git", "-C", str(REPO_ROOT), "status", "--porcelain",
                             "--untracked-files=normal"], capture_output=True, text=True).stdout.splitlines()
    scipy_version = "unknown"
    try:
        import scipy  # noqa: PLC0415
        scipy_version = scipy.__version__
    except Exception:
        pass
    return {
        "timestamp_local": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "hostname": platform.node(),
        "cpu_model": cpu_model, "cpu_count": os.cpu_count(),
        "loadavg_1_5_15": list(os.getloadavg()) if hasattr(os, "getloadavg") else None,
        "platform": platform.platform(), "git_commit": head, "git_branch": branch,
        "git_dirty_files": status, "python": sys.version.split()[0], "numpy": np.__version__,
        "scipy": scipy_version, "omp_threads": None if thread_level is None else int(thread_level),
        "thread_env": {key: os.environ.get(key) for key in THREAD_KEYS},
        "thread_env_consistent": thread_level is not None and all(
            os.environ.get(key) == str(thread_level) for key in THREAD_KEYS)}


def config_record(arguments: argparse.Namespace) -> dict:
    return {
        "thread_levels": [int(v) for v in arguments.omp.split(",") if v.strip()],
        "repeats": int(arguments.repeats), "warmup": 1,
        "geometry": {"cell_diag_bohr": CELL_SIZE, "n_atoms": 2,
                     "main_positions_bohr": POSITIONS.tolist(),
                     "shifted_positions_bohr": SHIFTED_POSITIONS.tolist(), "rcut_bohr": RCUT},
        "basis": "s-only gaussian radial_grid rcut=6 Bohr; alpha=0.5 main, alpha=2.0 narrow",
        "source_grids": list(SOURCE_GRIDS), "sphere_orders": [list(i) for i in SPHERE_ORDERS],
        "box_spacings_bohr": list(BOX_SPACINGS),
        "fields": "fixed analytic periodic V1; V2 = V1 + declared higher modes (same array in-place)",
        "memory_limit_bytes": 2 * 1024 * 1024 * 1024}


def build_case_matrix() -> list[dict]:
    """正交扫描矩阵（38 例/线程）：main a0.5 21 + main a2.0 14 + shifted a0.5 3。"""
    cases: list[dict] = []

    def append_case(geometry: str, alpha: float, grid: int, route: str,
                    orders: tuple[int, int] | None = None, spacing: float | None = None) -> None:
        tag = f"{geometry}_a{alpha}_g{grid}_{route}"
        if orders is not None: tag += f"_{orders[0]}_{orders[1]}"
        if spacing is not None: tag += f"_{spacing}"
        cases.append({"case_id": tag, "geometry": geometry, "alpha": float(alpha), "source_grid": int(grid),
                      "route": route, "sphere_orders": None if orders is None else [int(orders[0]), int(orders[1])],
                      "box_spacing": None if spacing is None else float(spacing), "mesh_shape": [int(grid)] * 3})

    def append_route_group(geometry: str, alpha: float, grids: tuple[int, ...]) -> None:
        for grid in grids:
            for orders in SPHERE_ORDERS: append_case(geometry, alpha, grid, "sphere", orders=orders)
            for spacing in BOX_SPACINGS: append_case(geometry, alpha, grid, "box", spacing=spacing)
            append_case(geometry, alpha, grid, "restriction")

    append_route_group("main", 0.5, tuple(SOURCE_GRIDS))
    append_route_group("main", 2.0, (65, 125))
    append_case("shifted", 0.5, 65, "sphere", orders=(62, 41))
    append_case("shifted", 0.5, 65, "box", spacing=0.2)
    append_case("shifted", 0.5, 65, "restriction")
    return cases


def geometry_positions(geometry: str) -> np.ndarray:
    if geometry == "main":
        return POSITIONS.copy()
    if geometry == "shifted":
        return SHIFTED_POSITIONS.copy()
    raise ValueError(f"unknown geometry {geometry!r}")


def prepare_context() -> dict:
    cell = make_cell()
    positions = {"main": geometry_positions("main"), "shifted": geometry_positions("shifted")}
    pairs = {name: build_neighbor_pairs(coords, cell, np.full(coords.shape[0], RCUT))
             for name, coords in positions.items()}
    fields: dict[tuple[int, str], np.ndarray] = {}
    for grid in SOURCE_GRIDS:
        shape = (grid, grid, grid)
        fields[(grid, "primary")] = build_grid_field(shape, cell, calc_field_primary)
        fields[(grid, "secondary")] = build_grid_field(shape, cell, calc_field_secondary)
    return {"cell": cell, "positions": positions, "pairs": pairs, "fields": fields}


def prepare_references(
    context: dict, bases: dict[float, AtomicOrbitalBasis]
) -> tuple[dict, dict, dict, dict]:
    cell = context["cell"]
    references: dict = {}
    reference_info: dict = {}
    constant_checks: dict = {}
    constant_blocks: dict = {}
    for geometry in ("main", "shifted"):
        coords = context["positions"][geometry]
        pair_table = context["pairs"][geometry]
        alphas = (0.5, 2.0) if geometry == "main" else (0.5,)
        for alpha in alphas:
            for field_name, field_function in FIELD_FUNCTIONS.items():
                ref_blocks, self_check = build_reference_blocks(
                    bases[alpha], coords, cell, pair_table, field_function)
                references[(geometry, alpha, field_name)] = ref_blocks
                reference_info[f"{geometry}_a{alpha}_{field_name}"] = self_check
            checks, blocks = constant_truncation_checks(
                bases[alpha], coords, cell, pair_table)
            constant_checks[f"{geometry}_a{alpha}"] = checks
            constant_blocks[(geometry, alpha)] = blocks
    return references, reference_info, constant_checks, constant_blocks


def evaluate_case_accuracy(
    case: dict, context: dict, bases: dict[float, AtomicOrbitalBasis], references: dict,
    constant_blocks: dict, quadrature: object,
) -> tuple[dict, dict]:
    """精度分列 + 小块/8点独立见证 + 三 route 局部常数场 V0 检查（不计入生命周期）。"""
    counters: dict = {}; validation_counters: dict = {}
    witness_counters: dict = {}; constant_counters: dict = {}
    cell, geometry = context["cell"], case["geometry"]
    coords, pairs = context["positions"][geometry], context["pairs"][geometry]
    orders = None if case["sphere_orders"] is None else tuple(case["sphere_orders"])
    state = build_geometry(case["route"], coords, cell, cell, tuple(case["mesh_shape"]),
                           orders, case["box_spacing"], RCUT, counters)
    orbital_cache = prepare_orbital_cache(
        state, [bases[case["alpha"]]], np.zeros(coords.shape[0], dtype=np.int64),
        cell, pairs, np.full(coords.shape[0], RCUT), counters)
    probe_count = min(8, int(state["atoms"][0]["global"].shape[0]))
    probe_points = np.ascontiguousarray(state["atoms"][0]["global"][:probe_count], dtype=np.float64)
    field_blocks: dict = {}; witness_fields: dict = {}; last_values = last_field_grid = None
    for field_name, field_function in FIELD_FUNCTIONS.items():
        field_grid = context["fields"][(case["source_grid"], field_name)]
        handle = build_field_handle(field_grid, cell, case["route"], counters)
        mapped_values = sample_field_values(state, field_grid, handle, counters)
        analytic_values = {idx: np.ascontiguousarray(field_function(atom["global"], cell))
                           for idx, atom in enumerate(state["atoms"])}
        direct_blocks = assemble_blocks(orbital_cache, analytic_values, quadrature, counters)
        mapped_blocks = assemble_blocks(orbital_cache, mapped_values, quadrature, counters)
        reference = references[(geometry, case["alpha"], field_name)]
        record = {"quadrature_err": block_error(direct_blocks, reference),
                  "mapping_point_err": field_error(mapped_values, analytic_values),
                  "mapping_integral_err": block_error(mapped_blocks, direct_blocks),
                  "total_err": block_error(mapped_blocks, reference),
                  "field_handle_builds": 1 if handle is not None else 0}
        if case["route"] == "restriction":
            atom = state["atoms"][0]; indices = atom["indices"]
            grid_at_index = field_grid[indices[:, 0], indices[:, 1], indices[:, 2]]
            record["node_max_distance"] = state["node_max_distance"]
            record["index_vs_grid_max_abs"] = float(np.max(
                np.abs(mapped_values[0] - np.asarray(grid_at_index, dtype=np.float64))))
            count = min(128, atom["global"].shape[0])
            probe = np.ascontiguousarray(atom["global"][:count], dtype=np.float64)
            validation_handle = build_field_handle(field_grid, cell, "box", validation_counters)
            spline_values = np.asarray(interpolate_grid(validation_handle, probe))
            record["direct_vs_spline_max_abs"] = float(
                np.max(np.abs(mapped_values[0][:count] - spline_values)))
            probe_indices = atom["indices"][:probe_count]
            probe_expected = np.ascontiguousarray(field_grid[
                probe_indices[:, 0], probe_indices[:, 1], probe_indices[:, 2]], dtype=np.float64)
            witness_counters["restriction_direct_probe_calls"] = int(
                witness_counters.get("restriction_direct_probe_calls", 0)) + 1
        else:
            witness_handle = build_field_handle(field_grid, cell, case["route"], witness_counters)
            probe_expected = np.ascontiguousarray(
                interpolate_grid(witness_handle, probe_points), dtype=np.float64)
            witness_counters["probe_interpolate_calls"] = int(
                witness_counters.get("probe_interpolate_calls", 0)) + 1
            witness_handle = None
        witness_fields[field_name] = {
            "blocks": {key: np.ascontiguousarray(value, dtype=np.float64)
                       for key, value in mapped_blocks.items()},
            "block_digest": block_digest(mapped_blocks), "probe_expected": probe_expected,
            "probe_expected_digest": array_digest({"probe_expected": probe_expected})}
        field_blocks[field_name] = record
        last_values, last_field_grid = mapped_values, field_grid
    memory = array_memory_report(
        state, orbital_cache, last_values, last_field_grid,
        1 if case["route"] == "restriction" else 2,
        int(counters.get("field_handle_builds", 0))
        + int(witness_counters.get("field_handle_builds", 0))
        + int(validation_counters.get("field_handle_builds", 0)))
    constant_grid = np.full(tuple(case["mesh_shape"]), CONSTANT_FIELD_VALUE, dtype=np.float64)
    constant_handle = (None if case["route"] == "restriction"
                       else build_field_handle(constant_grid, cell, case["route"], constant_counters))
    constant_values = sample_field_values(state, constant_grid, constant_handle, constant_counters)
    constant_local = assemble_blocks(orbital_cache, constant_values, quadrature, constant_counters)
    constant_record = {
        "constant_value": CONSTANT_FIELD_VALUE,
        "local_constant_err": block_error(constant_local, constant_blocks[(geometry, case["alpha"])])}
    witness = {"probe_points": probe_points, "fields": witness_fields}
    witness_summary = {
        "probe_point_count": int(probe_count),
        "block_digests": {name: item["block_digest"] for name, item in witness_fields.items()},
        "probe_expected_digests": {
            name: item["probe_expected_digest"] for name, item in witness_fields.items()}}
    result = {
        "fields": field_blocks, "accuracy_counts": counters, "validation_counts": validation_counters,
        "witness_counts": witness_counters, "constant_check_counts": constant_counters,
        "constant_field": constant_record, "memory": memory, "witness_summary": witness_summary}
    return result, witness


def run_lifecycle_trial(
    case: dict,
    context: dict,
    bases: dict[float, AtomicOrbitalBasis],
    quadrature: object,
    witness: dict,
) -> dict:
    """一次完整生命周期试次：正式计时含 setup/V1 刷新/干预写/V2 刷新/6 act；诊断在计时后。"""
    counters: dict = {}
    diagnostic_counters: dict = {}
    cell, geometry = context["cell"], case["geometry"]
    coords, pairs = context["positions"][geometry], context["pairs"][geometry]
    field_v1 = context["fields"][(case["source_grid"], "primary")]
    field_v2 = context["fields"][(case["source_grid"], "secondary")]
    field_work = np.ascontiguousarray(field_v1.copy(), dtype=np.float64)
    timings: dict[str, float] = {}
    start_total = time.perf_counter()
    start = time.perf_counter()
    state = build_geometry(
        case["route"], coords, cell, cell, tuple(case["mesh_shape"]),
        None if case["sphere_orders"] is None else tuple(case["sphere_orders"]),
        case["box_spacing"], RCUT, counters)
    timings["setup_geometry_ms"] = (time.perf_counter() - start) * 1000.0
    start = time.perf_counter()
    orbital_cache = prepare_orbital_cache(
        state, [bases[case["alpha"]]], np.zeros(coords.shape[0], dtype=np.int64),
        cell, pairs, np.full(coords.shape[0], RCUT), counters)
    timings["setup_orbitals_ms"] = (time.perf_counter() - start) * 1000.0
    timings["setup_total_ms"] = timings["setup_geometry_ms"] + timings["setup_orbitals_ms"]
    start = time.perf_counter()
    handle_old = build_field_handle(field_work, cell, case["route"], counters)
    values_old = sample_field_values(state, field_work, handle_old, counters)
    blocks_old = assemble_blocks(orbital_cache, values_old, quadrature, counters)
    timings["refresh_primary_ms"] = (time.perf_counter() - start) * 1000.0
    start = time.perf_counter()
    for _ in range(2):
        assemble_blocks(orbital_cache, values_old, quadrature, counters)
    timings["repeat_primary_ms"] = (time.perf_counter() - start) * 1000.0
    start = time.perf_counter()
    field_work[...] = field_v2
    timings["intervention_write_ms"] = (time.perf_counter() - start) * 1000.0
    start = time.perf_counter()
    handle_new = build_field_handle(field_work, cell, case["route"], counters)
    values_new = sample_field_values(state, field_work, handle_new, counters)
    blocks_new = assemble_blocks(orbital_cache, values_new, quadrature, counters)
    timings["refresh_secondary_ms"] = (time.perf_counter() - start) * 1000.0
    start = time.perf_counter()
    for _ in range(2):
        assemble_blocks(orbital_cache, values_new, quadrature, counters)
    timings["repeat_secondary_ms"] = (time.perf_counter() - start) * 1000.0
    timings["lifecycle_total_ms"] = (time.perf_counter() - start_total) * 1000.0
    probe_count = int(witness["probe_points"].shape[0])
    state_probe = np.ascontiguousarray(
        state["atoms"][0]["global"][:probe_count], dtype=np.float64)
    diagnostics = collect_lifecycle_diagnostics(
        case["case_id"], case["route"], cell, handle_old, handle_new,
        values_old, values_new, blocks_old, blocks_new, witness, state_probe,
        diagnostic_counters)
    finite = bool(all(np.all(np.isfinite(v)) for group in (blocks_old.values(), blocks_new.values(),
                                                           values_old.values(), values_new.values())
                      for v in group))
    return {"timings": timings, "counters": counters, "diagnostic_counts": diagnostic_counters,
            "diagnostics": diagnostics, "finite": finite,
            "points_per_atom": [int(atom["global"].shape[0]) for atom in state["atoms"]]}


def summarize_trials(warmup: dict, repeats: list[dict]) -> dict:
    timings = {}
    for key in TIMING_KEYS:
        values = [trial["timings"][key] for trial in repeats]
        timings[key] = {"median": float(np.median(values)), "min": float(np.min(values)),
                        "values": [float(v) for v in values]}
    counter_keys = sorted({key for trial in repeats for key in trial["counters"]})
    counts_per_trial = [dict(trial["counters"]) for trial in repeats]
    counts_consistent = all(
        all(counts_per_trial[0].get(key) == item.get(key) for key in counter_keys)
        for item in counts_per_trial)
    diagnostic_keys = sorted({key for trial in repeats for key in trial["diagnostic_counts"]})
    diagnostic_counts = [dict(trial["diagnostic_counts"]) for trial in repeats]
    diagnostic_consistent = all(
        all(diagnostic_counts[0].get(key) == item.get(key) for key in diagnostic_keys)
        for item in diagnostic_counts)
    return {"warmup": warmup, "repeats": repeats, "median_timings_ms": timings,
            "counts_per_trial": counts_per_trial, "counts_consistent": bool(counts_consistent),
            "diagnostic_counts_per_trial": diagnostic_counts,
            "diagnostic_counts_consistent": bool(diagnostic_consistent),
            "diagnostics": summarize_diagnostics(repeats),
            "finite_all_trials": bool(warmup["finite"] and all(t["finite"] for t in repeats))}


def run_case_lifecycle(
    case: dict,
    context: dict,
    bases: dict[float, AtomicOrbitalBasis],
    quadrature: object,
    repeats: int,
    witness: dict,
) -> dict:
    warmup = run_lifecycle_trial(case, context, bases, quadrature, witness)
    trials = [run_lifecycle_trial(case, context, bases, quadrature, witness)
              for _ in range(repeats)]
    return summarize_trials(warmup, trials)


def measure_build_cost(field_grid: np.ndarray, cell: np.ndarray, repeats: int) -> dict:
    samples = []
    calls = 1
    build_interpolator(np.ascontiguousarray(field_grid), cell)
    for _ in range(repeats):
        start = time.perf_counter()
        build_interpolator(np.ascontiguousarray(field_grid), cell)
        samples.append((time.perf_counter() - start) * 1000.0)
        calls += 1
    return {"median_ms": float(np.median(samples)), "min_ms": float(np.min(samples)),
            "build_calls": int(calls), "repeats": int(repeats)}


def measure_shared_interpolators(context: dict, repeats: int) -> dict:
    cell = context["cell"]
    return {f"g{grid}_{field_name}": measure_build_cost(
        context["fields"][(grid, field_name)], cell, repeats)
        for grid in SOURCE_GRIDS for field_name in ("primary", "secondary")}


def run_shared_lifecycle(
    context: dict, bases: dict[float, AtomicOrbitalBasis], quadrature: object, repeats: int
) -> dict:
    """代表例：sphere(62,41) 与 box 0.2 在同一 65³ 场句柄上共享两轮生命周期成本。"""
    alpha, grid = 0.5, 65
    trials = []
    for _ in range(repeats + 1):
        counters: dict = {}
        cell, coords = context["cell"], context["positions"]["main"]
        pairs = context["pairs"]["main"]
        field_work = np.ascontiguousarray(context["fields"][(grid, "primary")].copy(), dtype=np.float64)
        start_total = time.perf_counter(); start = time.perf_counter()
        state_sphere = build_geometry("sphere", coords, cell, cell, (grid,) * 3, (62, 41), None, RCUT, counters)
        state_box = build_geometry("box", coords, cell, cell, (grid,) * 3, None, 0.2, RCUT, counters)
        cache_sphere = prepare_orbital_cache(
            state_sphere, [bases[alpha]], np.zeros(coords.shape[0], dtype=np.int64),
            cell, pairs, np.full(coords.shape[0], RCUT), counters)
        cache_box = prepare_orbital_cache(
            state_box, [bases[alpha]], np.zeros(coords.shape[0], dtype=np.int64),
            cell, pairs, np.full(coords.shape[0], RCUT), counters)
        setup_ms = (time.perf_counter() - start) * 1000.0
        start = time.perf_counter()
        handle_old = build_field_handle(field_work, cell, "sphere", counters)
        values_sphere = sample_field_values(state_sphere, field_work, handle_old, counters)
        values_box = sample_field_values(state_box, field_work, handle_old, counters)
        blocks_sphere = assemble_blocks(cache_sphere, values_sphere, quadrature, counters)
        blocks_box = assemble_blocks(cache_box, values_box, quadrature, counters)
        refresh_primary = (time.perf_counter() - start) * 1000.0
        start = time.perf_counter()
        for _ in range(2):
            assemble_blocks(cache_sphere, values_sphere, quadrature, counters)
            assemble_blocks(cache_box, values_box, quadrature, counters)
        repeat_primary = (time.perf_counter() - start) * 1000.0
        field_work[...] = context["fields"][(grid, "secondary")]
        start = time.perf_counter()
        handle_new = build_field_handle(field_work, cell, "sphere", counters)
        values_sphere_new = sample_field_values(state_sphere, field_work, handle_new, counters)
        values_box_new = sample_field_values(state_box, field_work, handle_new, counters)
        blocks_sphere_new = assemble_blocks(cache_sphere, values_sphere_new, quadrature, counters)
        blocks_box_new = assemble_blocks(cache_box, values_box_new, quadrature, counters)
        refresh_secondary = (time.perf_counter() - start) * 1000.0
        start = time.perf_counter()
        for _ in range(2):
            assemble_blocks(cache_sphere, values_sphere_new, quadrature, counters)
            assemble_blocks(cache_box, values_box_new, quadrature, counters)
        repeat_secondary = (time.perf_counter() - start) * 1000.0
        total_ms = (time.perf_counter() - start_total) * 1000.0
        finite = bool(all(np.all(np.isfinite(b)) for blocks in
                          (blocks_sphere, blocks_box, blocks_sphere_new, blocks_box_new)
                          for b in blocks.values()))
        trials.append({"timings": {
            "setup_both_ms": setup_ms, "refresh_primary_shared_ms": refresh_primary,
            "repeat_primary_both_ms": repeat_primary, "refresh_secondary_shared_ms": refresh_secondary,
            "repeat_secondary_both_ms": repeat_secondary, "lifecycle_total_ms": total_ms},
            "counters": counters, "finite": finite})
    warmup, repeats_list = trials[0], trials[1:]
    medians = {key: float(np.median([t["timings"][key] for t in repeats_list]))
               for key in repeats_list[0]["timings"]}
    return {"scope": "representative shared W2 handle for sphere+box on main alpha0.5 65^3",
            "warmup": warmup, "repeats": repeats_list, "median_timings_ms": medians,
            "counts_per_trial": [t["counters"] for t in repeats_list],
            "finite_all_trials": bool(warmup["finite"] and all(t["finite"] for t in repeats_list))}


def run_worker(arguments: argparse.Namespace) -> dict:
    quadrature, _comm = make_quadrature()
    context = prepare_context()
    with tempfile.TemporaryDirectory(prefix="adm-b12-basis-") as directory:
        folder = Path(directory)
        bases = {0.5: make_basis(folder, 0.5), 2.0: make_basis(folder, 2.0)}
        references, reference_info, constant_checks, constant_blocks = prepare_references(
            context, bases)
        pairing = {route: forward_reverse_pairing(route) for route in ("sphere", "box")}
        cases_result: dict = {}
        for case in build_case_matrix():
            budget = case_budget_estimate(
                case["route"], context["positions"][case["geometry"]], tuple(case["mesh_shape"]),
                None if case["sphere_orders"] is None else tuple(case["sphere_orders"]),
                case["box_spacing"], RCUT)
            if not budget["within_limit"]:
                raise RuntimeError(f"case {case['case_id']} exceeds 2GB working-set budget")
            accuracy, witness = evaluate_case_accuracy(
                case, context, bases, references, constant_blocks, quadrature)
            lifecycle = run_case_lifecycle(
                case, context, bases, quadrature, int(arguments.repeats), witness)
            cases_result[case["case_id"]] = {"case": case, "accuracy": accuracy,
                                             "lifecycle": lifecycle, "budget": budget}
        shared_estimates = [
            case_budget_estimate("sphere", context["positions"]["main"], (65, 65, 65), (62, 41), None, RCUT),
            case_budget_estimate("box", context["positions"]["main"], (65, 65, 65), None, 0.2, RCUT)]
        shared_sum = int(sum(item["total_estimate_nbytes"] for item in shared_estimates))
        shared_budget = {"sum_of_two_case_estimates_nbytes": shared_sum,
                         "limit_nbytes": int(shared_estimates[0]["limit_nbytes"]),
                         "within_limit": bool(shared_sum <= shared_estimates[0]["limit_nbytes"])}
        if not shared_budget["within_limit"]:
            raise RuntimeError("shared lifecycle exceeds 2GB working-set budget")
        shared_builds = measure_shared_interpolators(context, int(arguments.repeats))
        shared_lifecycle = run_shared_lifecycle(context, bases, quadrature, int(arguments.repeats))
    return {
        "field_modes": field_modes_summary(), "reference_self_consistency": reference_info,
        "constant_truncation_checks": constant_checks, "forward_reverse_pairing": pairing,
        "cases": cases_result, "gate_summary": gate_summary(cases_result, reference_info),
        "shared_interpolator_builds": shared_builds, "shared_lifecycle": shared_lifecycle,
        "shared_lifecycle_budget": shared_budget, "quadrature_setup_count": 1,
        "notes": [
            "accuracy, lifecycle and diagnostics are timed/counted separately; diagnostics run after timing stop",
            "lifecycle counters reset per trial; warmup recorded separately; median/min over repeats only",
            "budget checked first per case before accuracy/lifecycle allocation; estimate is peak-concurrent estimate not measured live peak",
            "constant V0=1.3 local integration uses case state/AO/W1 and independent constant reference blocks; not in lifecycle timing",
            "shared_interpolator_builds measures build cost per source grid; shared_lifecycle is one representative case",
            "dense forward/reverse oracle not timed and not a production inverse"],
    }


def unique_output_path(path: Path) -> Path:
    if not path.exists():
        return path
    suffix = 2
    while True:
        candidate = path.with_name(f"{path.stem}-run{suffix}{path.suffix}")
        if not candidate.exists():
            return candidate
        suffix += 1


def run_child(thread_level: int, arguments: argparse.Namespace, folder: Path) -> dict:
    output_path = folder / f"b12-omp{thread_level}.json"
    command = [sys.executable, "-m", "tools.benchmark.b12_bench", "--worker", "--omp", str(thread_level),
               "--repeats", str(arguments.repeats), "--out", str(output_path)]
    env = dict(os.environ)
    for key in THREAD_KEYS: env[key] = str(thread_level)
    python_path = [str(REPO_ROOT / "python"), str(REPO_ROOT)]
    if env.get("PYTHONPATH"): python_path.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(python_path)
    result = subprocess.run(command, env=env, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"B12 worker omp={thread_level} failed rc={result.returncode}: "
                           f"{result.stderr[-2000:]}")
    return json.loads(output_path.read_text())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--omp", default="1,4", help="comma separated OMP levels")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--out", required=True)
    parser.add_argument("--worker", action="store_true")
    arguments = parser.parse_args(argv)
    if arguments.worker:
        thread_level = int(arguments.omp.split(",")[0]) if arguments.omp else 1
        environment = environment_record(thread_level)
        payload = run_worker(arguments)
        Path(arguments.out).write_text(json.dumps(
            {"environment": environment, "results": payload},
            indent=2, allow_nan=False, sort_keys=True))
        return 0
    thread_levels = [int(v) for v in arguments.omp.split(",") if v.strip()]
    aggregated: dict[str, object] = {
        "config": config_record(arguments), "environment_parent": environment_record(None),
        "runs": {}, "bench_card": "wave-23/B12"}
    with tempfile.TemporaryDirectory(prefix="adm-b12-run-") as directory:
        folder = Path(directory)
        for level in thread_levels:
            aggregated["runs"][f"omp_{level}"] = run_child(level, arguments, folder)
    out_path = unique_output_path(Path(os.path.expanduser(arguments.out)))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(aggregated, indent=2, allow_nan=False, sort_keys=True))
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
