"""wave-23/B13 同源场 mapping 精度、完整成本与共享寿命实验（bench-only，不改生产）。"""

from __future__ import annotations

import argparse, json, os, subprocess, sys, tempfile, time
from pathlib import Path

import numpy as np

from adm.scf.periodic_grid import interpolate_grid
from tools.benchmark.b12_bench import (
    REPO_ROOT, THREAD_KEYS, environment_record, geometry_positions,
    prepare_context as prepare_b12_context, unique_output_path,
)
from tools.benchmark.b12_local_grids import (
    CELL_SIZE, MEMORY_LIMIT_BYTES, POSITIONS, RCUT, SHIFTED_POSITIONS, assemble_blocks, block_error,
    build_field_handle, build_geometry, field_error, make_quadrature, prepare_orbital_cache,
    sample_field_values,
)
from tools.benchmark.b12_reference import (
    CONSISTENCY_TOL, CONSTANT_FIELD_VALUE, array_digest, block_consistency, block_digest,
    build_reference_blocks, constant_truncation_checks, field_modes_summary, make_basis,
    summarize_diagnostics,
)
from tools.benchmark.b13_fields import (
    BUDGET_MARGIN, build_embedding_index, build_field_context, build_g_vectors, increment_counter,
    dataset_field_functions, estimate_case_budget, expected_lifecycle_counts, record_timing, mapping_round, memory_record,
    nonsparse_spectrum_witness, prepare_spectral, release_retained, run_tool_selftest,
    sha256_array, source_coefficients, spectral_box_geometry, spectral_sum_probe, split_spectral_values,
    support_domain_record, symmetry_residual,
)

CANDIDATES = ("w2", "zero_fill2", "zero_fill3", "spectral_w12", "spectral_w8")
GROUPS = (("low_mode", "main", 0.5), ("low_mode", "main", 2.0), ("low_mode", "shifted", 0.5), ("nonsparse", "main", 0.5))
LOW_GRIDS, NONSPARSE_GRIDS = (65, 125), (17, 33, 65)
BASE_TIMING_KEYS = ("input_copy_ms", "setup_geometry_ms", "setup_orbitals_ms", "setup_resources_ms",
                    "setup_total_ms", "refresh_primary_ms", "repeat_primary_ms", "intervention_write_ms",
                    "release_primary_ms", "refresh_secondary_ms", "repeat_secondary_ms", "lifecycle_total_ms")


def build_case_matrix() -> list[dict]:
    """有限矩阵 64 例：low main a0.5 28 + low main a2.0 7 + shifted a0.5 7 + nonsparse 22。"""
    cases: list[dict] = []

    def append_case(dataset, geometry, alpha, grid, route, candidate, orders=None, spacing=None):
        layout = f"s{orders[0]}_{orders[1]}" if route == "sphere" else f"b{spacing}"
        cases.append({"case_id": f"{dataset}_{geometry}_a{alpha}_g{grid}_{route}_{layout}_{candidate}",
                      "dataset": dataset, "geometry": geometry, "alpha": float(alpha), "source_grid": int(grid), "route": route,
                      "candidate": candidate, "sphere_orders": None if orders is None else [int(orders[0]), int(orders[1])],
                      "box_spacing": None if spacing is None else float(spacing),
                      "zero_fill_factor": int(candidate[-1]) if candidate.startswith("zero_fill") else None,
                      "spectral_width": int(candidate.split("w")[-1]) if candidate.startswith("spectral") else None, "mesh_shape": [int(grid)] * 3})

    def append_layout(dataset, geometry, alpha, grid, route, orders=None, spacing=None):
        for candidate in ("w2", "zero_fill2", "zero_fill3"):
            append_case(dataset, geometry, alpha, grid, route, candidate, orders, spacing)
        if route == "box" and (grid == 65 or spacing == 0.2):
            append_case(dataset, geometry, alpha, grid, route, "spectral_w12", None, spacing)

    for grid in LOW_GRIDS:
        for orders in ((40, 23), (62, 41)):
            append_layout("low_mode", "main", 0.5, grid, "sphere", orders=orders)
        for spacing in (0.35, 0.2):
            append_layout("low_mode", "main", 0.5, grid, "box", spacing=spacing)
    for geometry, alpha, orders, spacing in (("main", 2.0, (62, 41), None), ("main", 2.0, None, 0.2),
                                             ("shifted", 0.5, (62, 41), None), ("shifted", 0.5, None, 0.2)):
        append_layout("low_mode", geometry, alpha, 65, "sphere" if orders else "box", orders=orders, spacing=spacing)
    for grid in NONSPARSE_GRIDS:
        append_layout("nonsparse", "main", 0.5, grid, "sphere", orders=(62, 41))
        append_layout("nonsparse", "main", 0.5, grid, "box", spacing=0.2)
    append_case("low_mode", "main", 0.5, 65, "box", "spectral_w8", None, 0.2)
    append_case("nonsparse", "main", 0.5, 33, "box", "spectral_w8", None, 0.2)
    return cases

def group_name(case: dict) -> str: return f"{case['dataset']}_{case['geometry']}_a{case['alpha']}"


def expected_counts(cases: list[dict]) -> dict:
    counts: dict = {}
    for case in cases:
        key = (group_name(case), case["route"], case["candidate"]); counts[key] = counts.get(key, 0) + 1
    return counts


def prepare_context() -> dict:
    context = build_field_context(prepare_b12_context(), NONSPARSE_GRIDS)
    context["context_fields_nbytes"] = int(sum(int(a.nbytes) for a in context["fields"].values())); return context


def prepare_references(context: dict, bases: dict) -> tuple[dict, dict, dict, dict, dict]:
    """独立 GL×Lebedev 参照（high/low 自收敛）+ 常数/扩域检查 + 生成成本。"""
    cell, references, info, checks, constant_blocks, costs = context["cell"], {}, {}, {}, {}, {}
    for dataset, geometry, alpha in GROUPS:
        coords, pairs = context["positions"][geometry], context["pairs"][geometry]
        for field_name, function in dataset_field_functions(dataset)[0].items():
            start = time.perf_counter()
            blocks, self_check = build_reference_blocks(bases[alpha], coords, cell, pairs, function)
            costs[f"{dataset}|{geometry}|a{alpha}|{field_name}"] = (time.perf_counter() - start) * 1000.0
            references[(dataset, geometry, alpha, field_name)], info[f"{dataset}|{geometry}|a{alpha}|{field_name}"] = blocks, self_check
        if (geometry, alpha) not in checks:
            start = time.perf_counter()
            checks[(geometry, alpha)], constant_blocks[(geometry, alpha)] = constant_truncation_checks(bases[alpha], coords, cell, pairs)
            costs[f"constant|{geometry}|a{alpha}"] = (time.perf_counter() - start) * 1000.0
    return references, info, checks, constant_blocks, costs

def evaluate_case_accuracy(case: dict, context: dict, bases: dict, references: dict,
                           constant_blocks: dict, quadrature: object) -> tuple[dict, dict]:
    """独立精度路径：误差分列、fresh 小块/≤8 点见证、快照/刷新诊断、常数场检查。"""
    route, dataset, candidate = case["route"], case["dataset"], case["candidate"]
    geometry, alpha, grid = case["geometry"], float(case["alpha"]), int(case["source_grid"])
    cell, coords, pairs = context["cell"], context["positions"][geometry], context["pairs"][geometry]
    counters, constant_counters, diagnostic_counters = {}, {}, {}
    state = build_geometry(route, coords, cell, cell, tuple(case["mesh_shape"]),
                           None if case["sphere_orders"] is None else tuple(case["sphere_orders"]), case["box_spacing"], RCUT, counters)
    orbital_cache = prepare_orbital_cache(state, [bases[alpha]], np.zeros(coords.shape[0], dtype=np.int64), cell, pairs, np.full(coords.shape[0], RCUT), counters)
    functions, resources = dataset_field_functions(dataset)[0], {}
    if candidate.startswith("zero_fill"):
        resources["embedding_index"] = build_embedding_index(grid, int(case["zero_fill_factor"])); increment_counter(counters, "embedding_index_builds")
    if candidate.startswith("spectral"):
        box_geometry = spectral_box_geometry(state)
        resources.update({"box_geometry": box_geometry, "g_vectors": build_g_vectors((grid,) * 3, cell)})
        resources.update(prepare_spectral(int(case["spectral_width"]), box_geometry))
        for key in ("box_geometry_calls", "g_vector_builds", "spectral_prepare_calls"):
            increment_counter(counters, key)
    probe_count = min(8, int(state["atoms"][0]["global"].shape[0])); probe_points = np.ascontiguousarray(state["atoms"][0]["global"][:probe_count], dtype=np.float64)
    work = np.ascontiguousarray(context["fields"][(dataset, grid, "primary")].copy(), dtype=np.float64)
    fields, witness_fields, previous, primary_probe, last_values = {}, {}, None, None, None
    for field_index, field_name in enumerate(("primary", "secondary")):
        if field_index == 1:
            work[...] = context["fields"][(dataset, grid, field_name)]
        snapshot: dict = {}
        if field_index == 1 and previous is not None:
            if not candidate.startswith("spectral"):
                after_write = np.asarray(interpolate_grid(previous["retained"][0], probe_points), dtype=np.float64)
                increment_counter(diagnostic_counters, "handle_probe_interpolate_calls")
                diff = float(np.max(np.abs(after_write - previous["probe"])))
                snapshot.update({"old_handle_after_write_vs_primary_probe_max_abs": diff, "old_handle_snapshot_stable": bool(diff <= CONSISTENCY_TOL)})
            release_retained(previous["retained"], diagnostic_counters)
        round_result = mapping_round(candidate, work, state, orbital_cache, cell, resources, quadrature, counters)
        mapped_values, mapped_blocks = round_result["values"], round_result["blocks"]; last_values = mapped_values
        analytic_values = {i: np.ascontiguousarray(functions[field_name](atom["global"], cell), dtype=np.float64) for i, atom in enumerate(state["atoms"])}
        direct_blocks = assemble_blocks(orbital_cache, analytic_values, quadrature, counters)
        probe_values, analytic_probe = np.ascontiguousarray(mapped_values[0][:probe_count], dtype=np.float64), np.ascontiguousarray(analytic_values[0][:probe_count], dtype=np.float64)
        record = {"quadrature_err": block_error(direct_blocks, references[(dataset, geometry, alpha, field_name)]),
                  "mapping_point_err": field_error(mapped_values, analytic_values), "mapping_integral_err": block_error(mapped_blocks, direct_blocks),
                  "total_err": block_error(mapped_blocks, references[(dataset, geometry, alpha, field_name)]),
                  "symmetry_residual": symmetry_residual(mapped_blocks), "mapping_info": round_result["info"],
                  "source_field_sha256": context["hashes"][f"{dataset}|{grid}|{field_name}"]}
        if candidate.startswith(("zero_fill", "spectral")):
            coefficient = source_coefficients(work); increment_counter(diagnostic_counters, "spectral_probe_coefficient_calls")
            g_vectors = resources.get("g_vectors")
            if g_vectors is None: g_vectors = build_g_vectors((grid,) * 3, cell)
            expected_probe = spectral_sum_probe(coefficient, g_vectors, probe_points); increment_counter(diagnostic_counters, "spectral_probe_calls")
            record["spectral_sum_probe_err"] = field_error({0: probe_values}, {0: np.ascontiguousarray(expected_probe[0].real)})
            record["spectral_sum_probe_imag_max_abs"] = float(np.max(np.abs(expected_probe[0].imag)))
        if field_index == 0:
            primary_probe = probe_values
        else:
            assert primary_probe is not None
            old_err = float(field_error({0: primary_probe}, {0: analytic_probe})["max_abs"])
            new_err = float(field_error({0: probe_values}, {0: analytic_probe})["max_abs"])
            diff = float(np.max(np.abs(probe_values - primary_probe)))
            snapshot.update({"old_primary_probe_vs_secondary_analytic_max_abs": old_err, "new_secondary_probe_vs_secondary_analytic_max_abs": new_err,
                             "primary_vs_secondary_probe_max_abs": diff, "refresh_reflects_secondary": bool(diff > CONSISTENCY_TOL and new_err < old_err)})
            if candidate.startswith("spectral"):
                build_count = int(resources["handle"].window_build_count)
                snapshot.update({"geometry_cache_window_build_count": build_count, "geometry_cache_reused": bool(build_count == 1 and int(counters.get("spectral_prepare_calls", 0)) == 1)})
            record["snapshot_refresh_diagnostic"] = snapshot
        fields[field_name] = record
        witness_fields[field_name] = {"blocks": {k: np.ascontiguousarray(v, dtype=np.float64) for k, v in mapped_blocks.items()}, "block_digest": block_digest(mapped_blocks),
                                      "probe_expected": probe_values, "probe_expected_digest": array_digest({field_name: probe_values})}
        previous = {"retained": round_result["retained"], "probe": probe_values}
    if previous is not None:
        release_retained(previous["retained"], diagnostic_counters)
    constant_round = mapping_round(candidate, np.full((grid, grid, grid), CONSTANT_FIELD_VALUE), state, orbital_cache, cell, resources,
                                   quadrature, constant_counters, prefix="constant")
    constant_values = constant_round["values"]
    constant_record = {"constant_value": CONSTANT_FIELD_VALUE, "matrix_err": block_error(constant_round["blocks"], constant_blocks[(geometry, alpha)]),
                       "point_err": field_error(constant_values, {i: np.full(v.shape[0], CONSTANT_FIELD_VALUE) for i, v in constant_values.items()}),
                       "mapping_info": constant_round["info"]}
    release_retained(constant_round["retained"], diagnostic_counters)
    result = {"fields": fields, "accuracy_counts": counters, "constant_check_counts": constant_counters,
              "diagnostic_counts": diagnostic_counters, "constant_field": constant_record, "support_domain": support_domain_record(state),
              "memory": memory_record(state, orbital_cache, last_values, case, resources),
              "witness_summary": {"probe_point_count": int(probe_count), "block_digests": {n: i["block_digest"] for n, i in witness_fields.items()},
                                  "probe_expected_digests": {n: i["probe_expected_digest"] for n, i in witness_fields.items()}}}
    return result, {"probe_points": probe_points, "fields": witness_fields}

def run_lifecycle_trial(case: dict, context: dict, bases: dict, quadrature: object, witness: dict) -> dict:
    """完整两轮试次：输入复制→setup→V1→重复 act→写入→显式释放→V2→重复 act→stop。"""
    timings, counters, diagnostic_counters = {key: 0.0 for key in BASE_TIMING_KEYS}, {}, {}
    cell, geometry = context["cell"], case["geometry"]
    coords, pairs = context["positions"][geometry], context["pairs"][geometry]
    dataset, grid, candidate = case["dataset"], int(case["source_grid"]), case["candidate"]
    start_total = time.perf_counter()
    start = time.perf_counter(); field_work = np.ascontiguousarray(context["fields"][(dataset, grid, "primary")].copy(), dtype=np.float64); increment_counter(counters, "input_copy_calls"); record_timing(timings, "input_copy_ms", start)
    start = time.perf_counter()
    state = build_geometry(case["route"], coords, cell, cell, tuple(case["mesh_shape"]),
                           None if case["sphere_orders"] is None else tuple(case["sphere_orders"]), case["box_spacing"], RCUT, counters)
    record_timing(timings, "setup_geometry_ms", start)
    start = time.perf_counter()
    orbital_cache = prepare_orbital_cache(state, [bases[float(case["alpha"])]], np.zeros(coords.shape[0], dtype=np.int64), cell, pairs, np.full(coords.shape[0], RCUT), counters)
    record_timing(timings, "setup_orbitals_ms", start)
    start = time.perf_counter(); resources: dict = {}
    if candidate.startswith("zero_fill"):
        resources["embedding_index"] = build_embedding_index(grid, int(case["zero_fill_factor"])); increment_counter(counters, "embedding_index_builds")
    if candidate.startswith("spectral"):
        box_geometry = spectral_box_geometry(state)
        resources.update({"box_geometry": box_geometry, "g_vectors": build_g_vectors((grid,) * 3, cell)})
        resources.update(prepare_spectral(int(case["spectral_width"]), box_geometry))
        for key in ("box_geometry_calls", "g_vector_builds", "spectral_prepare_calls"):
            increment_counter(counters, key)
        if int(resources["window_bytes"]) + int(resources["plan_bytes"]) > MEMORY_LIMIT_BYTES:
            raise RuntimeError(f"case {case['case_id']}: reported spectral bytes exceed 2 GiB")
    record_timing(timings, "setup_resources_ms", start)
    timings["setup_total_ms"] = timings["setup_geometry_ms"] + timings["setup_orbitals_ms"] + timings["setup_resources_ms"]
    start = time.perf_counter(); round_primary = mapping_round(candidate, field_work, state, orbital_cache, cell, resources, quadrature, counters, timings, "primary"); timings["refresh_primary_ms"] = (time.perf_counter() - start) * 1000.0
    start = time.perf_counter()
    for _ in range(2):
        assemble_blocks(orbital_cache, round_primary["values"], quadrature, counters)
    timings["repeat_primary_ms"] = (time.perf_counter() - start) * 1000.0
    start = time.perf_counter(); field_work[...] = context["fields"][(dataset, grid, "secondary")]; increment_counter(counters, "intervention_write_calls"); timings["intervention_write_ms"] = (time.perf_counter() - start) * 1000.0
    start = time.perf_counter(); release_retained(round_primary["retained"], counters); timings["release_primary_ms"] = (time.perf_counter() - start) * 1000.0
    start = time.perf_counter(); round_secondary = mapping_round(candidate, field_work, state, orbital_cache, cell, resources, quadrature, counters, timings, "secondary"); timings["refresh_secondary_ms"] = (time.perf_counter() - start) * 1000.0
    start = time.perf_counter()
    for _ in range(2):
        assemble_blocks(orbital_cache, round_secondary["values"], quadrature, counters)
    timings["repeat_secondary_ms"] = (time.perf_counter() - start) * 1000.0
    timings["lifecycle_total_ms"] = (time.perf_counter() - start_total) * 1000.0
    values_primary, blocks_primary = round_primary["values"], round_primary["blocks"]
    values_secondary, blocks_secondary = round_secondary["values"], round_secondary["blocks"]
    probe_count = int(witness["probe_points"].shape[0])
    timed_primary = np.ascontiguousarray(values_primary[0][:probe_count], dtype=np.float64)
    timed_secondary = np.ascontiguousarray(values_secondary[0][:probe_count], dtype=np.float64)
    consistency_primary = block_consistency(blocks_primary, witness["fields"]["primary"]["blocks"])
    consistency_secondary = block_consistency(blocks_secondary, witness["fields"]["secondary"]["blocks"])
    diagnostics = {"timed_vs_accuracy_primary_consistent": bool(consistency_primary["consistent"]), "timed_vs_accuracy_primary_max_abs": consistency_primary["max_abs"],
                   "timed_vs_accuracy_secondary_consistent": bool(consistency_secondary["consistent"]), "timed_vs_accuracy_secondary_max_abs": consistency_secondary["max_abs"],
                   "timed_probe_primary_max_abs": float(field_error({0: timed_primary}, {0: witness["fields"]["primary"]["probe_expected"]})["max_abs"]),
                   "timed_probe_secondary_max_abs": float(field_error({0: timed_secondary}, {0: witness["fields"]["secondary"]["probe_expected"]})["max_abs"]),
                   "timed_probe_primary_digest": array_digest({"primary": timed_primary}), "timed_probe_secondary_digest": array_digest({"secondary": timed_secondary}),
                   "timed_block_digest_primary": block_digest(blocks_primary), "timed_block_digest_secondary": block_digest(blocks_secondary),
                   "spectral_prepare_calls": int(counters.get("spectral_prepare_calls", 0))}
    if candidate.startswith("spectral"):
        diagnostics["spectral_window_build_count"] = int(resources["handle"].window_build_count)
        diagnostics["spectral_geometry_reused"] = bool(diagnostics["spectral_prepare_calls"] == 1 and diagnostics["spectral_window_build_count"] == 1)
    release_retained(round_secondary["retained"], diagnostic_counters)
    expected = expected_lifecycle_counts(case, orbital_cache)
    finite = bool(all(np.all(np.isfinite(v)) for group in (blocks_primary.values(), blocks_secondary.values(), values_primary.values(), values_secondary.values()) for v in group))
    return {"timings": timings, "counters": counters, "diagnostic_counts": diagnostic_counters, "diagnostics": diagnostics, "finite": finite,
            "counts_match_derived": bool(all(int(counters.get(k, 0)) == v for k, v in expected.items())), "expected_counts": expected,
            "points_per_atom": [int(a["global"].shape[0]) for a in state["atoms"]]}

def summarize_trials(warmup: dict, repeats: list[dict]) -> dict:
    timings = {key: {"median": float(np.median([t["timings"][key] for t in repeats])), "min": float(np.min([t["timings"][key] for t in repeats])),
                     "values": [t["timings"][key] for t in repeats]} for key in repeats[0]["timings"]}
    counts = [dict(t["counters"]) for t in repeats]; diagnostic_counts = [dict(t["diagnostic_counts"]) for t in repeats]
    consistent = lambda table: bool(all(all(int(i.get(k, 0)) == int(table[0].get(k, 0)) for k in {x for r in table for x in r}) for i in table))
    return {"warmup": warmup, "repeats": repeats, "median_timings_ms": timings, "counts_per_trial": counts, "counts_consistent": consistent(counts),
            "diagnostic_counts_per_trial": diagnostic_counts, "diagnostic_counts_consistent": consistent(diagnostic_counts), "diagnostics": summarize_diagnostics(repeats),
            "counts_match_derived_all": bool(all(t["counts_match_derived"] for t in repeats)), "finite_all_trials": bool(warmup["finite"] and all(t["finite"] for t in repeats))}

def _case_gate_valid(result: dict) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    if result.get("status") != "executed":
        return False, [f"status={result.get('status')}"]
    candidate = str(result.get("case", {}).get("candidate", ""))
    accuracy = result.get("accuracy") or {}
    for field_name in ("primary", "secondary"):
        record = (accuracy.get("fields") or {}).get(field_name)
        if not isinstance(record, dict):
            reasons.append(f"missing_field_{field_name}"); continue
        for key in ("quadrature_err", "mapping_point_err", "mapping_integral_err", "total_err"):
            error = record.get(key)
            if not isinstance(error, dict):
                reasons.append(f"missing_{field_name}_{key}"); continue
            if error.get("finite") is not True: reasons.append(f"nonfinite_{field_name}_{key}")
            if key != "mapping_point_err" and int(error.get("missing_keys", 1)) != 0: reasons.append(f"missing_keys_{field_name}_{key}")
        symmetry = record.get("symmetry_residual") or {}
        if symmetry.get("finite") is not True or int(symmetry.get("missing_partner_keys", 1)) != 0: reasons.append(f"symmetry_invalid_{field_name}")
        info = record.get("mapping_info") or {}
        if candidate.startswith(("zero_fill", "spectral")):
            if info.get("retained_all_coefficients") is not True or int(info.get("coefficient_count", 0)) != int(result["case"]["source_grid"]) ** 3:
                reasons.append(f"coefficients_not_full_{field_name}")
        if field_name == "secondary":
            snapshot = record.get("snapshot_refresh_diagnostic") or {}
            key = "geometry_cache_reused" if candidate.startswith("spectral") else "old_handle_snapshot_stable"
            if snapshot.get(key) is not True: reasons.append(f"{key}_false_{field_name}")
            if snapshot.get("refresh_reflects_secondary") is not True: reasons.append(f"refresh_not_secondary_{field_name}")
    constant = accuracy.get("constant_field") or {}; matrix_err, point_err = constant.get("matrix_err") or {}, constant.get("point_err") or {}
    if matrix_err.get("finite") is not True or int(matrix_err.get("missing_keys", 1)) != 0: reasons.append("constant_matrix_invalid")
    if point_err.get("finite") is not True: reasons.append("constant_point_nonfinite")
    if (accuracy.get("support_domain") or {}).get("support_domain_ok") is not True: reasons.append("support_domain_not_covered")
    lifecycle = result.get("lifecycle") or {}
    for key in ("finite_all_trials", "counts_consistent", "counts_match_derived_all", "diagnostic_counts_consistent"):
        if lifecycle.get(key) is not True: reasons.append(f"lifecycle_{key}")
    diagnostics = lifecycle.get("diagnostics") or {}
    for key in ("timed_vs_accuracy_primary_consistent", "timed_vs_accuracy_secondary_consistent"):
        if diagnostics.get(key) is not True: reasons.append(f"diagnostic_{key}")
    for key in ("timed_probe_primary_max_abs", "timed_probe_secondary_max_abs"):
        value = diagnostics.get(key); value = value.get("max") if isinstance(value, dict) else value
        if value is None or float(value) > CONSISTENCY_TOL: reasons.append(f"diagnostic_{key}={value!r}")
    for key in ("timed_block_digest_primary", "timed_block_digest_secondary", "timed_probe_primary_digest", "timed_probe_secondary_digest"):
        if (diagnostics.get(key) or {}).get("all_equal") is not True: reasons.append(f"digest_not_equal_{key}")
    if candidate.startswith("spectral") and diagnostics.get("spectral_geometry_reused") is not True: reasons.append("spectral_geometry_not_reused")
    return (not reasons), reasons

def _oracle_entry(reference_checks: dict, key: str, threshold: float) -> dict:
    record = reference_checks.get(key) or {}
    max_rel, required = record.get("max_rel"), float(threshold) / 10.0
    return {"max_abs": record.get("max_abs"), "max_rel": None if max_rel is None else float(max_rel), "required_below": required,
            "sufficient": bool(record.get("finite") is True and max_rel is not None and float(max_rel) < required and int(record.get("missing_keys", 0)) == 0),
            "reference_present": bool(record)}

def gate_summary(cases_result: dict, reference_checks: dict, matrix_cases: list[dict]) -> dict:
    """按 dataset+geometry+alpha 隔离任务，组内按点集路线 × 候选 × 门统计 joint 状态。"""
    expected = expected_counts(matrix_cases)
    gates = (("1e-4", 1e-4), ("1e-6", 1e-6), ("1e-8", 1e-8))
    tasks = {f"{d}_{g}_a{a}": {"dataset": d, "geometry": g, "alpha": float(a), "routes": {}} for d, g, a in GROUPS}
    for task_name, task in sorted(tasks.items()):
        dataset, geometry, alpha = task["dataset"], task["geometry"], task["alpha"]
        for route in ("sphere", "box"):
            for candidate in CANDIDATES:
                expected_n = int(expected.get((task_name, route, candidate), 0))
                if expected_n == 0:
                    continue
                group = [(c["case_id"], cases_result.get(c["case_id"])) for c in matrix_cases
                         if group_name(c) == task_name and c["route"] == route and c["candidate"] == candidate]
                scanned, budget_ids, missing_ids, invalid = [], [], [], []
                for case_id, result in group:
                    if result is None: missing_ids.append(case_id)
                    elif result.get("status") == "budget_exceeded": budget_ids.append(case_id)
                    elif result.get("status") != "executed": invalid.append({"case_id": case_id, "reasons": [f"status={result.get('status')}: {result.get('reason')}"]})
                    else:
                        scanned.append((case_id, result))
                        valid, reasons = _case_gate_valid(result)
                        if not valid: invalid.append({"case_id": case_id, "reasons": reasons})
                invalid_ids = {item["case_id"] for item in invalid}
                valid_ids = {cid for cid, _ in scanned if cid not in invalid_ids}
                coverage = {"expected_configs": expected_n, "scanned_configs": len(scanned), "valid_configs": len(valid_ids),
                            "budget_exceeded_case_ids": sorted(budget_ids), "missing_case_ids": sorted(missing_ids), "invalid_cases": invalid}
                gate_entries = {}
                for gate_name, gate_value in gates:
                    oracle = {name: _oracle_entry(reference_checks, f"{dataset}|{geometry}|a{alpha}|{name}", gate_value) for name in ("primary", "secondary")}
                    oracle_ok = all(item["sufficient"] for item in oracle.values())
                    candidates = []
                    for case_id, result in scanned:
                        if case_id in valid_ids:
                            fields = result["accuracy"]["fields"]
                            primary_rel, secondary_rel = fields["primary"]["total_err"].get("max_rel"), fields["secondary"]["total_err"].get("max_rel")
                            if primary_rel is not None and secondary_rel is not None and float(primary_rel) < gate_value and float(secondary_rel) < gate_value:
                                candidates.append((float(result["lifecycle"]["median_timings_ms"]["lifecycle_total_ms"]["median"]), case_id, result))
                    incomplete = len(scanned) < expected_n or len(valid_ids) < expected_n
                    status = "unscanned" if (not scanned or incomplete) else ("oracle_insufficient" if not oracle_ok else ("met" if candidates else "not_met"))
                    scanned_status = "unscanned" if not scanned else ("oracle_insufficient" if not oracle_ok else ("met" if candidates else "not_met"))
                    best = min(candidates, key=lambda item: item[0]) if candidates else None
                    min_config = min_errors = None
                    if best is not None:
                        best_case, best_fields = best[2]["case"], best[2]["accuracy"]["fields"]
                        min_config = {"case_id": best[1], "geometry": best_case["geometry"], "alpha": best_case["alpha"], "source_grid": best_case["source_grid"],
                                      "sphere_orders": best_case["sphere_orders"], "box_spacing": best_case["box_spacing"], "candidate": best_case["candidate"]}
                        min_errors = {"primary_total_err": best_fields["primary"]["total_err"], "secondary_total_err": best_fields["secondary"]["total_err"]}
                    gate_entries[gate_name] = {"threshold": gate_value, "status": status, "scanned_scope_status": scanned_status, "oracle": oracle,
                                               "oracle_sufficient": oracle_ok, "coverage": coverage, "candidates_count": len(candidates),
                                               "candidate_case_ids": sorted(i[1] for i in candidates), "min_lifecycle_total_ms": None if best is None else best[0],
                                               "min_cost_config": min_config, "min_candidate_errors": min_errors,
                                               "cost_scope": "full two-round lifecycle cost; joint requires both fields and oracles"}
                tasks[task_name]["routes"].setdefault(route, {}).setdefault("candidates", {})[candidate] = {"coverage": coverage, "gates": gate_entries}
    return {"tasks": tasks, "notes": ["tasks isolated by dataset+geometry+alpha; candidates compared only inside same task+route",
                                      "statuses: met / not_met (scanned scope) / unscanned (missing or budget_exceeded) / oracle_insufficient",
                                      "joint requires same case primary and secondary below gate and both oracles below gate/10",
                                      "budget_exceeded rows remain in coverage with explicit reason; not mathematical failure"]}

def run_shared_trial(context: dict, bases: dict, quadrature: object, variant: str) -> dict:
    """共享寿命对照：低模 main a0.5 N65 sphere(62,41)+box0.2，共享句柄 vs 同试次顺序各自构建。"""
    alpha, grid, cell = 0.5, 65, context["cell"]
    coords, pairs = context["positions"]["main"], context["pairs"]["main"]
    source_primary = context["fields"][("low_mode", grid, "primary")]
    source_secondary = context["fields"][("low_mode", grid, "secondary")]
    counters: dict = {}
    timings = {key: 0.0 for key in ("input_copy_ms", "setup_geometry_ms", "setup_orbitals_ms", "setup_total_ms", "refresh_primary_ms",
                                    "repeat_primary_ms", "intervention_write_ms", "release_primary_ms", "refresh_secondary_ms",
                                    "repeat_secondary_ms", "lifecycle_total_ms")}
    start_total = time.perf_counter()
    start = time.perf_counter(); field_work = np.ascontiguousarray(source_primary.copy(), dtype=np.float64); increment_counter(counters, "input_copy_calls"); timings["input_copy_ms"] = (time.perf_counter() - start) * 1000.0
    start = time.perf_counter()
    states = {name: build_geometry(name, coords, cell, cell, (grid,) * 3, (62, 41) if name == "sphere" else None, 0.2 if name == "box" else None, RCUT, counters) for name in ("sphere", "box")}
    timings["setup_geometry_ms"] = (time.perf_counter() - start) * 1000.0
    start = time.perf_counter()
    caches = {name: prepare_orbital_cache(states[name], [bases[alpha]], np.zeros(coords.shape[0], dtype=np.int64), cell, pairs, np.full(coords.shape[0], RCUT), counters) for name in ("sphere", "box")}
    timings["setup_orbitals_ms"] = (time.perf_counter() - start) * 1000.0
    timings["setup_total_ms"] = timings["setup_geometry_ms"] + timings["setup_orbitals_ms"]

    def map_both(field_grid: np.ndarray):
        values, blocks = {}, {}
        if variant == "shared":
            handle = build_field_handle(field_grid, cell, "sphere", counters)
            for name in ("sphere", "box"):
                values[name] = sample_field_values(states[name], field_grid, handle, counters)
                blocks[name] = assemble_blocks(caches[name], values[name], quadrature, counters)
            return values, blocks, [handle]
        for name in ("sphere", "box"):
            handle = build_field_handle(field_grid, cell, name, counters)
            values[name] = sample_field_values(states[name], field_grid, handle, counters)
            blocks[name] = assemble_blocks(caches[name], values[name], quadrature, counters)
            release_retained([handle], counters)
        return values, blocks, []

    start = time.perf_counter(); values_primary, blocks_primary, retained = map_both(field_work); timings["refresh_primary_ms"] = (time.perf_counter() - start) * 1000.0
    start = time.perf_counter()
    for _ in range(2): [assemble_blocks(caches[name], values_primary[name], quadrature, counters) for name in ("sphere", "box")]
    timings["repeat_primary_ms"] = (time.perf_counter() - start) * 1000.0
    start = time.perf_counter(); field_work[...] = source_secondary; increment_counter(counters, "intervention_write_calls"); timings["intervention_write_ms"] = (time.perf_counter() - start) * 1000.0
    start = time.perf_counter(); release_retained(retained, counters); timings["release_primary_ms"] = (time.perf_counter() - start) * 1000.0
    start = time.perf_counter(); values_secondary, blocks_secondary, retained_new = map_both(field_work); timings["refresh_secondary_ms"] = (time.perf_counter() - start) * 1000.0
    start = time.perf_counter()
    for _ in range(2): [assemble_blocks(caches[name], values_secondary[name], quadrature, counters) for name in ("sphere", "box")]
    timings["repeat_secondary_ms"] = (time.perf_counter() - start) * 1000.0
    timings["lifecycle_total_ms"] = (time.perf_counter() - start_total) * 1000.0
    release_retained(retained_new, counters)
    digests = {f"{prefix}_{name}": block_digest(blocks[name]) for prefix, blocks in (("primary", blocks_primary), ("secondary", blocks_secondary)) for name in ("sphere", "box")}
    finite = bool(all(np.all(np.isfinite(v)) for blocks in (blocks_primary, blocks_secondary) for block in blocks.values() for v in block.values()))
    return {"variant": variant, "timings": timings, "counters": counters, "digests": digests, "finite": finite}

def run_shared_lifecycle(context: dict, bases: dict, quadrature: object, variant: str, repeats: int) -> dict:
    warmup = run_shared_trial(context, bases, quadrature, variant)
    trials = [run_shared_trial(context, bases, quadrature, variant) for _ in range(int(repeats))]
    medians = {key: {"median": float(np.median([t["timings"][key] for t in trials])), "min": float(np.min([t["timings"][key] for t in trials]))} for key in trials[0]["timings"]}
    counts = [dict(t["counters"]) for t in trials]; counter_keys = sorted({k for t in trials for k in t["counters"]})
    return {"variant": variant, "warmup": warmup, "repeats": trials, "median_timings_ms": medians, "counts_per_trial": counts,
            "counts_consistent": bool(all(all(int(i.get(k, 0)) == int(counts[0].get(k, 0)) for k in counter_keys) for i in counts)),
            "finite_all_trials": bool(warmup["finite"] and all(t["finite"] for t in trials)), "digests_equal_across_repeats": bool(all(t["digests"] == trials[0]["digests"] for t in trials))}

def shared_budget_record(context: dict, workers: int) -> dict:
    cases = [{"route": "sphere", "source_grid": 65, "sphere_orders": [62, 41], "box_spacing": None, "candidate": "w2"}, {"route": "box", "source_grid": 65, "sphere_orders": None, "box_spacing": 0.2, "candidate": "w2"}]
    peak = int(sum(estimate_case_budget(c, context["context_fields_nbytes"], 4, workers)["peak_working_set_estimate_nbytes"] for c in cases))
    estimate = int(peak * BUDGET_MARGIN)
    return {"two_route_peak_estimate_nbytes": peak, "with_margin_nbytes": estimate, "limit_nbytes": int(MEMORY_LIMIT_BYTES), "within_limit": bool(estimate <= MEMORY_LIMIT_BYTES), "workers": int(workers), "scope": "two-route static pre-allocation estimate; not measured live peak"}

def run_worker(arguments: argparse.Namespace) -> dict:
    workers = int(os.environ.get("OMP_NUM_THREADS", "1") or "1")
    selftest = run_tool_selftest()
    if not selftest["passed"]:
        raise RuntimeError(f"B13 tool selftest failed: {selftest['failures']}")
    quadrature, _comm = make_quadrature()
    context, matrix_cases = prepare_context(), build_case_matrix()
    with tempfile.TemporaryDirectory(prefix="adm-b13-basis-") as directory:
        folder = Path(directory)
        bases = {0.5: make_basis(folder, 0.5), 2.0: make_basis(folder, 2.0)}
        references, reference_checks, constant_checks, constant_blocks, reference_costs = prepare_references(context, bases)
        cases_result: dict = {}
        for case in matrix_cases:
            budget = estimate_case_budget(case, context["context_fields_nbytes"], len(context["pairs"][case["geometry"]][0]), workers)
            if not budget["within_limit"]:
                cases_result[case["case_id"]] = {"case": case, "status": "budget_exceeded", "reason": "pre-allocation 2 GiB estimate exceeded; allocation not attempted", "budget": budget}
                continue
            try:
                accuracy, witness = evaluate_case_accuracy(case, context, bases, references, constant_blocks, quadrature)
                cases_result[case["case_id"]] = {"case": case, "status": "executed", "budget": budget, "accuracy": accuracy,
                                                 "lifecycle": summarize_trials(run_lifecycle_trial(case, context, bases, quadrature, witness),
                                                                  [run_lifecycle_trial(case, context, bases, quadrature, witness) for _ in range(int(arguments.repeats))])}
            except Exception as error:  # noqa: BLE001
                cases_result[case["case_id"]] = {"case": case, "status": "error", "reason": f"{type(error).__name__}: {error}", "budget": budget}
        shared_budget = shared_budget_record(context, workers)
        if shared_budget["within_limit"]:
            shared = {variant: run_shared_lifecycle(context, bases, quadrature, variant, int(arguments.repeats)) for variant in ("shared", "control_sequential")}
            shared["digest_equal_between_variants"] = bool(shared["shared"]["repeats"][0]["digests"] == shared["control_sequential"]["repeats"][0]["digests"])
        else:
            shared = {"status": "budget_exceeded", "budget": shared_budget}
        source_unchanged = all(sha256_array(array) == context["hashes"][f"{key[0]}|{key[1]}|{key[2]}"] for key, array in context["fields"].items())
    executed = [v for v in cases_result.values() if v["status"] == "executed"]; max_of = lambda getter, sequence: max((int(getter(v)) for v in sequence if getter(v) is not None), default=0)
    memory_summary = {
        "max_budget_with_margin_nbytes": max((int(v["budget"]["with_margin_nbytes"]) for v in cases_result.values()), default=0),
        "max_case_owned_array_nbytes": max_of(lambda v: v["accuracy"]["memory"]["case_owned_array_nbytes"], executed),
        "max_w2_handle_8table_estimate_nbytes": max_of(lambda v: v["accuracy"]["memory"]["w2_handle_8table_estimate_nbytes"], executed),
        "max_spectral_reported_bytes": max_of(lambda v: None if v["accuracy"]["memory"]["spectral_reported_bytes"] is None else int(v["accuracy"]["memory"]["spectral_reported_bytes"]["window_bytes"]) + int(v["accuracy"]["memory"]["spectral_reported_bytes"]["plan_bytes"]), executed),
        "max_process_peak_rss_kb": max_of(lambda v: v["accuracy"]["memory"]["process_peak_rss_kb"], executed),
        "context_fields_nbytes": int(context["context_fields_nbytes"]), "limit_nbytes": int(MEMORY_LIMIT_BYTES),
        "note": "estimates, report-point owned bytes, C++ reported bytes and cumulative HWM kept separate"}
    return {
        "tool_selftest": selftest,
        "field_context": {"hashes": context["hashes"], "dataset_metadata": context["dataset_metadata"], "low_mode_modes": field_modes_summary(),
                          "nonsparse_spectrum_witness": nonsparse_spectrum_witness(context["fields"], NONSPARSE_GRIDS), "source_fields_unchanged_after_matrix": bool(source_unchanged),
                          "source_hash_sets": {f"{k[0]}|{k[1]}|{n}": sorted({v["accuracy"]["fields"][n]["source_field_sha256"] for v in executed if v["case"]["dataset"] == k[0] and v["case"]["source_grid"] == k[1]}) for k in sorted({(v["case"]["dataset"], v["case"]["source_grid"]) for v in executed}) for n in ("primary", "secondary")}},
        "reference_self_consistency": reference_checks, "reference_generation_ms": reference_costs,
        "constant_truncation_checks": {f"{k[0]}|a{k[1]}": v for k, v in constant_checks.items()},
        "matrix": {"case_count": len(matrix_cases), "case_ids": [c["case_id"] for c in matrix_cases], "expected_counts": {f"{k[0]}|{k[1]}|{k[2]}": v for k, v in expected_counts(matrix_cases).items()}},
        "cases": cases_result, "gate_summary": gate_summary(cases_result, reference_checks, matrix_cases),
        "shared_lifecycle": shared, "shared_lifecycle_budget": shared_budget, "memory_summary": memory_summary,
        "notes": ["diagnostics run after timing stop; formal lifecycle releases V1 large intermediates before V2 and never holds two large W2 tables",
                  "timed blocks/probes compared with independent accuracy witness; counters reset per trial",
                  "spectral candidate keeps geometry/window/plan cache across rounds; coefficients refreshed each round",
                  "zero-fill/spectral consume full native N^3 coefficients; spectral_sum only for small-point checks",
                  "reference self-convergence < gate/10 per field; budget_exceeded rows retained with reason"]}

def config_record(arguments: argparse.Namespace) -> dict:
    return {"thread_levels": [int(v) for v in arguments.omp.split(",") if v.strip()], "repeats": int(arguments.repeats), "warmup": 1,
            "geometry": {"cell_diag_bohr": CELL_SIZE, "n_atoms": 2, "main_positions_bohr": POSITIONS.tolist(), "shifted_positions_bohr": SHIFTED_POSITIONS.tolist(), "rcut_bohr": RCUT},
            "basis": "s-only gaussian radial_grid rcut=6 Bohr; alpha=0.5 main/shifted/nonsparse, alpha=2.0 narrow",
            "datasets": {"low_mode": list(LOW_GRIDS), "nonsparse": list(NONSPARSE_GRIDS)}, "candidates": list(CANDIDATES),
            "matrix_case_count": len(build_case_matrix()), "memory_limit_bytes": int(MEMORY_LIMIT_BYTES), "budget_margin": float(BUDGET_MARGIN)}

def run_child(thread_level: int, arguments: argparse.Namespace, folder: Path) -> dict:
    output_path = folder / f"b13-omp{thread_level}.json"
    command = [sys.executable, "-m", "tools.benchmark.b13_bench", "--worker", "--omp", str(thread_level), "--repeats", str(arguments.repeats), "--out", str(output_path)]
    env = dict(os.environ)
    for key in THREAD_KEYS:
        env[key] = str(thread_level)
    python_path = [str(REPO_ROOT / "python"), str(REPO_ROOT)] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else [])
    env["PYTHONPATH"] = os.pathsep.join(python_path)
    result = subprocess.run(command, env=env, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"B13 worker omp={thread_level} failed rc={result.returncode}: {result.stderr[-2000:]}")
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
        Path(arguments.out).write_text(json.dumps({"environment": environment, "results": run_worker(arguments)}, indent=2, allow_nan=False, sort_keys=True))
        return 0
    aggregated: dict = {"config": config_record(arguments), "environment_parent": environment_record(None), "runs": {}, "bench_card": "wave-23/B13"}
    with tempfile.TemporaryDirectory(prefix="adm-b13-run-") as directory:
        folder = Path(directory)
        for level in [int(v) for v in arguments.omp.split(",") if v.strip()]:
            aggregated["runs"][f"omp_{level}"] = run_child(level, arguments, folder)
    out_path = unique_output_path(Path(os.path.expanduser(arguments.out)))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(aggregated, indent=2, allow_nan=False, sort_keys=True))
    print(f"wrote {out_path}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
