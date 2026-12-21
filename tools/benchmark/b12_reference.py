"""B12 独立参照、解析周期场与正反配对小例（bench-only 实验调用方）。

- 解析场 V1 复用 B11 的 ``FIELD_MODES``/``calc_field``；V2 在同一场数组上显式原地写入
  V1 加高频已知周期模（报告最大模与各源网格 Nyquist）。
- 独立参照消费 ``tests/python/test_ao/test_potential.py:_direct_potential_block``
  （GL×Lebedev + 独立 AO 评估）；两个更高阶档自收敛。
- 正反配对仅小网格（5³，目标点 ≤96）稠密 B oracle：通过公开 W2 对单位基向量 build+eval
  形成完整 B（含系数构建），deposit=(1/dV)·B†·W·rho_local，验证
  dV<deposit,V_global>=<rho_local,B·V_global>_W、B1=1、线性性、常数/电荷守恒。
  该密集 oracle 不进入路线计时，也不代表大网格逆映射性能。
"""

from __future__ import annotations

import hashlib
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np

from adm.ao_basis import AtomicOrbitalBasis
from adm.scf.periodic_grid import build_interpolator, interpolate_grid
from tools.benchmark.b11_mapping import FIELD_MODES, calc_field, grid_points
from tools.benchmark.b12_local_grids import (
    BOX_SPACINGS,
    CELL_SIZE,
    POSITIONS,
    RCUT,
    SOURCE_GRIDS,
    SPHERE_ORDERS,
    block_error,
    build_geometry,
    field_error,
    make_cell,
)

#: V2 在 V1 基础上显式增加的高频周期模（仍低于 33³ 的 Nyquist=16）。
SECONDARY_MODES = (
    (0.20, (3, 2, 1), 0.4),
    (0.15, (5, 0, 2), 1.3),
    (0.10, (0, 4, 3), 2.0),
)
REF_ANGULAR_HIGH = 101
REF_RADIAL_HIGH = 160
REF_ANGULAR_LOW = 71
REF_RADIAL_LOW = 120
PAIR_TOL = 1e-10
CONSISTENCY_TOL = 1e-12
SMALL_GRID_SHAPE = (5, 5, 5)
CONSTANT_FIELD_VALUE = 1.3


def calc_field_primary(points: np.ndarray, cell: np.ndarray) -> np.ndarray:
    """V1 固定解析周期场（复用 B11 ``calc_field``，低 Fourier 模）。"""
    return np.asarray(calc_field(points, cell), dtype=np.float64)


def calc_field_secondary(points: np.ndarray, cell: np.ndarray) -> np.ndarray:
    """V2：V1 加高频模（同一解析族，供原地干预后的显式刷新验证）。"""
    fractions = np.asarray(points, dtype=np.float64) @ np.linalg.inv(
        np.asarray(cell, dtype=np.float64)
    )
    total = calc_field_primary(points, cell)
    for amplitude, triple, phase in SECONDARY_MODES:
        total = total + amplitude * np.cos(
            2.0 * np.pi * (fractions @ np.asarray(triple, dtype=np.float64)) + phase
        )
    return np.asarray(total, dtype=np.float64)


def field_modes_summary() -> dict:
    """报告 V1/V2 模清单、最大模分量与各源网格 Nyquist。"""
    primary = [[float(a), list(g), float(p)] for a, g, p in FIELD_MODES]
    secondary = [[float(a), list(g), float(p)] for a, g, p in SECONDARY_MODES]
    all_modes = [tuple(g) for _, g, _ in FIELD_MODES] + [tuple(g) for _, g, _ in SECONDARY_MODES]
    max_component = int(max(max(abs(value) for value in triple) for triple in all_modes))
    nyquist = {str(n): [n // 2, n // 2, n // 2] for n in (33, 65, 125)}
    return {
        "primary_modes": primary,
        "secondary_modes": secondary,
        "max_abs_mode_component": max_component,
        "source_grid_nyquist": nyquist,
        "note": "all modes stay below the coarsest 33^3 Nyquist=16",
    }


def build_grid_field(
    grid_shape: tuple[int, int, int],
    cell: np.ndarray,
    field_function: Callable[[np.ndarray, np.ndarray], np.ndarray],
) -> np.ndarray:
    """在源网格节点上采样解析场，返回 (nx,ny,nz) C 连续 float64（FFT/C 序）。"""
    shape_tuple = tuple(int(value) for value in grid_shape)
    points = grid_points(shape_tuple, np.asarray(cell, dtype=np.float64))
    values = np.asarray(field_function(points, cell), dtype=np.float64)
    return np.ascontiguousarray(values.reshape(shape_tuple), dtype=np.float64)


def load_test_helpers() -> dict[str, object]:
    """按路径/包载入只读测试夹具（独立参照与合成高斯 basis 写入器）。"""
    repo_root = Path(__file__).resolve().parents[2]
    tests_dir = repo_root / "tests" / "python"
    if str(tests_dir) not in sys.path:
        sys.path.insert(0, str(tests_dir))
    import test_ao.conftest as test_conftest  # noqa: PLC0415
    import test_ao.test_potential as test_potential  # noqa: PLC0415

    return {"conftest": test_conftest, "test_potential": test_potential}


def make_basis(folder: Path, alpha: float) -> AtomicOrbitalBasis:
    """合成 s-only 高斯 basis（rcut=6 Bohr；alpha=0.5 主例 / alpha=2.0 窄 AO）。"""
    helpers = load_test_helpers()
    path = Path(folder) / f"b12-basis-alpha{alpha}.npz"
    return helpers["conftest"].gaussian_basis(
        path, [0], alpha=float(alpha), step=0.01, rcut=RCUT
    )


def pair_geometry(
    atom_i: int,
    atom_j: int,
    offset: np.ndarray,
    positions: np.ndarray,
    cell: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """返回 (vector=ket_image-bra, ket_center=coords[j]+offset@cell)。"""
    coords = np.atleast_2d(np.asarray(positions, dtype=np.float64))
    cell_matrix = np.asarray(cell, dtype=np.float64)
    ket_center = coords[atom_j] + np.asarray(offset, dtype=np.float64) @ cell_matrix
    return ket_center - coords[atom_i], ket_center


def build_reference_blocks(
    basis: AtomicOrbitalBasis,
    positions: np.ndarray,
    cell: np.ndarray,
    pairs: tuple[np.ndarray, np.ndarray, np.ndarray],
    field_function: Callable[[np.ndarray, np.ndarray], np.ndarray],
) -> tuple[dict, dict]:
    """独立 GL×Lebedev 参照块（高阶档）+ 两个更高阶档自收敛对照。"""
    helpers = load_test_helpers()
    direct_block = helpers["test_potential"]._direct_potential_block
    field_eval = lambda points: np.asarray(field_function(points, cell), dtype=np.float64)
    first, second, offsets = pairs
    high_blocks: dict = {}
    low_blocks: dict = {}
    for pair_index in range(first.size):
        atom_i = int(first[pair_index])
        atom_j = int(second[pair_index])
        offset = offsets[pair_index]
        vector, ket_center = pair_geometry(atom_i, atom_j, offset, positions, cell)
        if float(np.linalg.norm(vector)) >= 2.0 * RCUT:
            continue
        key = (atom_i, atom_j, tuple(int(value) for value in offset))
        high_blocks[key] = np.asarray(
            direct_block(
                basis,
                vector,
                ket_center,
                field_eval,
                outer_radius=RCUT,
                angular_order=REF_ANGULAR_HIGH,
                radial_nodes=REF_RADIAL_HIGH,
            ),
            dtype=np.float64,
        )
        low_blocks[key] = np.asarray(
            direct_block(
                basis,
                vector,
                ket_center,
                field_eval,
                outer_radius=RCUT,
                angular_order=REF_ANGULAR_LOW,
                radial_nodes=REF_RADIAL_LOW,
            ),
            dtype=np.float64,
        )
    return high_blocks, block_error(low_blocks, high_blocks)


def constant_truncation_checks(
    basis: AtomicOrbitalBasis,
    positions: np.ndarray,
    cell: np.ndarray,
    pairs: tuple[np.ndarray, np.ndarray, np.ndarray],
    value: float = CONSTANT_FIELD_VALUE,
) -> tuple[dict, dict]:
    """常数场 V0 独立内积检查 + 扩大积分域（2·rcut）零贡献检查；返回 (检查, 独立常数参考块)。"""
    helpers = load_test_helpers()
    direct_block = helpers["test_potential"]._direct_potential_block
    first, second, offsets = pairs
    constant_blocks: dict = {}
    expanded_blocks: dict = {}
    unit_blocks: dict = {}
    for pair_index in range(first.size):
        atom_i = int(first[pair_index])
        atom_j = int(second[pair_index])
        offset = offsets[pair_index]
        vector, ket_center = pair_geometry(atom_i, atom_j, offset, positions, cell)
        if float(np.linalg.norm(vector)) >= 2.0 * RCUT:
            continue
        key = (atom_i, atom_j, tuple(int(v) for v in offset))
        constant_blocks[key] = np.asarray(
            direct_block(
                basis, vector, ket_center,
                lambda points, val=float(value): np.full(points.shape[0], val),
                outer_radius=RCUT, angular_order=REF_ANGULAR_HIGH, radial_nodes=REF_RADIAL_HIGH,
            ),
            dtype=np.float64,
        )
        expanded_blocks[key] = np.asarray(
            direct_block(
                basis, vector, ket_center,
                lambda points, val=float(value): np.full(points.shape[0], val),
                outer_radius=2.0 * RCUT, angular_order=REF_ANGULAR_HIGH,
                radial_nodes=REF_RADIAL_HIGH,
            ),
            dtype=np.float64,
        )
        unit_blocks[key] = np.asarray(
            direct_block(
                basis, vector, ket_center,
                lambda points: np.ones(points.shape[0], dtype=np.float64),
                outer_radius=RCUT, angular_order=REF_ANGULAR_HIGH, radial_nodes=REF_RADIAL_HIGH,
            ),
            dtype=np.float64,
        )
    scaled_unit = {key: float(value) * block for key, block in unit_blocks.items()}
    checks = {
        "constant_value": float(value),
        "truncation_expanded_domain": block_error(expanded_blocks, constant_blocks),
        "reference_internal_linear_self_consistency": block_error(scaled_unit, constant_blocks),
        "reference_internal_linear_self_consistency_note": "compares two independent-reference constructions (V0*unit vs constant); reference-internal identity, not a route check",
    }
    return checks, constant_blocks


def vector_check(computed: np.ndarray, reference: np.ndarray) -> dict:
    """向量/矩阵检查：相对与绝对误差分列，各自对 1e-10 判定。"""
    left = np.asarray(computed, dtype=np.float64)
    right = np.asarray(reference, dtype=np.float64)
    max_abs = float(np.max(np.abs(left - right))) if left.size else 0.0
    scale = float(np.max(np.abs(right))) if right.size else 0.0
    max_rel = max_abs / scale if scale > 0.0 else None
    return {
        "max_abs": max_abs,
        "max_rel": max_rel,
        "pass_abs": bool(max_abs <= PAIR_TOL),
        "pass_rel": bool(max_rel is not None and max_rel <= PAIR_TOL),
    }


def scalar_check(left: float, right: float) -> dict:
    """标量配对检查：相对与绝对误差分列。"""
    max_abs = abs(float(left) - float(right))
    scale = max(abs(float(left)), abs(float(right)), 1e-30)
    max_rel = max_abs / scale
    return {
        "max_abs": max_abs,
        "max_rel": max_rel,
        "pass_abs": bool(max_abs <= PAIR_TOL),
        "pass_rel": bool(max_rel <= PAIR_TOL),
    }


def block_consistency(computed: dict, reference: dict, tolerance: float = CONSISTENCY_TOL) -> dict:
    """执行一致性对照（相对+绝对，起点 tolerance）：只验证同任务执行一致，非连续 oracle。"""
    error = block_error(computed, reference)
    max_rel = error["max_rel"]
    consistent = bool(error["finite"] and int(error["missing_keys"]) == 0
                      and float(error["max_abs"]) <= tolerance
                      and (max_rel is None or float(max_rel) <= tolerance))
    return {"max_abs": error["max_abs"], "max_rel": max_rel, "missing_keys": error["missing_keys"],
            "finite": error["finite"], "tolerance": float(tolerance), "consistent": consistent}


def array_digest(arrays: dict[str, np.ndarray]) -> dict:
    """小数值见证 digest（按名排序 + float64 字节 sha256 + 值计数/绝对和）。"""
    digest = hashlib.sha256(); n_values = 0; sum_abs = 0.0
    for name in sorted(arrays):
        values = np.ascontiguousarray(arrays[name], dtype=np.float64)
        digest.update(name.encode("utf-8")); digest.update(values.tobytes())
        n_values += int(values.size); sum_abs += float(np.sum(np.abs(values)))
    return {"sha256": digest.hexdigest(), "n_values": n_values, "sum_abs": sum_abs}


def block_digest(blocks: dict) -> dict:
    """块集数值 digest（键以 repr 规范化）。"""
    return array_digest({repr(key): np.asarray(value, dtype=np.float64)
                         for key, value in sorted(blocks.items())})


def collect_lifecycle_diagnostics(
    case_id: str, route: str, cell: np.ndarray, handle_old: object | None, handle_new: object | None,
    values_old: dict[int, np.ndarray], values_new: dict[int, np.ndarray],
    blocks_old: dict[tuple[int, int, tuple[int, int, int]], np.ndarray],
    blocks_new: dict[tuple[int, int, tuple[int, int, int]], np.ndarray],
    witness: dict, state_probe_points: np.ndarray, diagnostic_counters: dict,
) -> dict:
    """计时停止后的独立诊断：timed/accuracy 一致性、句柄快照、刷新对应与真实解析误差。"""
    probe_points = np.ascontiguousarray(witness["probe_points"], dtype=np.float64)
    probe_count = int(probe_points.shape[0])
    probe_match = field_error({0: np.ascontiguousarray(state_probe_points, dtype=np.float64)},
                              {0: probe_points})
    if not bool(probe_match["finite"]) or float(probe_match["max_abs"]) > CONSISTENCY_TOL:
        raise RuntimeError(f"case {case_id}: lifecycle probe points mismatch: {probe_match}")
    timed_primary = block_consistency(blocks_old, witness["fields"]["primary"]["blocks"])
    timed_secondary = block_consistency(blocks_new, witness["fields"]["secondary"]["blocks"])
    if not (timed_primary["consistent"] and timed_secondary["consistent"]):
        raise RuntimeError(f"case {case_id}: timed blocks differ from accuracy witness: "
                           f"primary={timed_primary}, secondary={timed_secondary}")
    old_sample = np.ascontiguousarray(values_old[0][:probe_count], dtype=np.float64)
    new_sample = np.ascontiguousarray(values_new[0][:probe_count], dtype=np.float64)
    old_after = (np.asarray(interpolate_grid(handle_old, probe_points), dtype=np.float64)
                 if handle_old is not None else old_sample.copy())
    new_after = (np.asarray(interpolate_grid(handle_new, probe_points), dtype=np.float64)
                 if handle_new is not None else new_sample.copy())
    diagnostic_counters["handle_probe_interpolate_calls"] = int(
        diagnostic_counters.get("handle_probe_interpolate_calls", 0)
    ) + (handle_old is not None) + (handle_new is not None)
    if route == "restriction":
        diagnostic_counters["restriction_array_probe_reads"] = int(
            diagnostic_counters.get("restriction_array_probe_reads", 0)) + 2
    witness_primary = np.asarray(witness["fields"]["primary"]["probe_expected"], dtype=np.float64)
    witness_secondary = np.asarray(witness["fields"]["secondary"]["probe_expected"], dtype=np.float64)
    old_witness = float(np.max(np.abs(old_after - witness_primary)))
    old_sample_witness = float(np.max(np.abs(old_sample - witness_primary)))
    old_after_sample = float(np.max(np.abs(old_after - old_sample)))
    new_witness = float(np.max(np.abs(new_after - witness_secondary)))
    old_consistent = bool(old_witness <= CONSISTENCY_TOL and old_sample_witness <= CONSISTENCY_TOL
                          and old_after_sample <= CONSISTENCY_TOL)
    new_consistent = bool(new_witness <= CONSISTENCY_TOL)
    primary_analytic = calc_field_primary(probe_points, cell)
    secondary_analytic = calc_field_secondary(probe_points, cell)
    return {
        "probe_points_max_abs": float(probe_match["max_abs"]), "probe_points_match_state": True,
        "timed_vs_accuracy_consistent": True, "timed_digest_primary": block_digest(blocks_old),
        "timed_digest_secondary": block_digest(blocks_new),
        "timed_vs_accuracy_primary_max_abs": timed_primary["max_abs"],
        "timed_vs_accuracy_primary_max_rel": timed_primary["max_rel"],
        "timed_vs_accuracy_secondary_max_abs": timed_secondary["max_abs"],
        "timed_vs_accuracy_secondary_max_rel": timed_secondary["max_rel"],
        "old_handle_snapshot_consistent": old_consistent,
        "old_handle_after_vs_primary_witness_max_abs": old_witness,
        "old_handle_after_vs_old_v1_sample_max_abs": old_after_sample,
        "old_v1_sample_vs_primary_witness_max_abs": old_sample_witness,
        "new_handle_matches_secondary": new_consistent,
        "new_handle_vs_secondary_witness_max_abs": new_witness,
        "refresh_reflects_secondary": new_consistent,
        "witness_secondary_vs_primary_max_abs": float(np.max(np.abs(witness_secondary - witness_primary))),
        "analytic_interp_old_handle_vs_primary": field_error({0: old_after}, {0: primary_analytic}),
        "analytic_interp_new_handle_vs_secondary": field_error({0: new_after}, {0: secondary_analytic}),
        "analytic_interp_old_v1_sample_vs_primary": field_error({0: old_sample}, {0: primary_analytic}),
        "analytic_interp_new_v2_sample_vs_secondary": field_error({0: new_sample}, {0: secondary_analytic}),
    }


def summarize_diagnostics(trials: list[dict]) -> dict:
    """按试次汇总诊断：布尔全真、数值取 max/min、digest 全等。"""
    if not trials: return {}
    summary: dict = {}
    for key in sorted(trials[0]["diagnostics"]):
        values = [trial["diagnostics"].get(key) for trial in trials]; first = values[0]
        if isinstance(first, bool):
            summary[key] = bool(all(value is True for value in values))
        elif isinstance(first, (int, float)):
            numbers = [float(value) for value in values if value is not None]
            summary[key] = {"max": max(numbers), "min": min(numbers), "values": numbers} if numbers else None
        elif isinstance(first, dict):
            summary[key] = {"first": first, "all_equal": all(value == first for value in values)}
        else: summary[key] = first
    return summary


def _expected_config_counts(geometry: str, alpha: float) -> dict[str, int]:
    if (geometry, alpha) == ("shifted", 0.5):
        return {"sphere": 1, "box": 1, "restriction": 1}
    grids = len(SOURCE_GRIDS) if (geometry, alpha) == ("main", 0.5) else (
        2 if (geometry, alpha) == ("main", 2.0) else 0)
    return {"sphere": grids * len(SPHERE_ORDERS), "box": grids * len(BOX_SPACINGS), "restriction": grids}


def _case_gate_valid(result: dict) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    fields = (result.get("accuracy") or {}).get("fields") or {}
    for field_name in ("primary", "secondary"):
        record = fields.get(field_name)
        if not isinstance(record, dict):
            reasons.append(f"missing_field_{field_name}"); continue
        for key in ("quadrature_err", "mapping_point_err", "mapping_integral_err", "total_err"):
            error = record.get(key)
            if not isinstance(error, dict):
                reasons.append(f"missing_{field_name}_{key}"); continue
            if error.get("finite") is not True:
                reasons.append(f"nonfinite_{field_name}_{key}")
            if key != "mapping_point_err" and int(error.get("missing_keys", 1)) != 0:
                reasons.append(f"missing_keys_{field_name}_{key}")
    lifecycle = result.get("lifecycle") or {}
    if lifecycle.get("finite_all_trials") is not True:
        reasons.append("lifecycle_nonfinite")
    if lifecycle.get("counts_consistent") is not True:
        reasons.append("lifecycle_counts_inconsistent")
    diagnostics = lifecycle.get("diagnostics") or {}
    if not diagnostics:
        reasons.append("missing_lifecycle_diagnostics")
    for key in ("timed_vs_accuracy_consistent", "old_handle_snapshot_consistent",
                "new_handle_matches_secondary", "refresh_reflects_secondary", "probe_points_match_state"):
        if diagnostics.get(key) is not True:
            reasons.append(f"diagnostic_{key}={diagnostics.get(key)!r}")
    return (not reasons), reasons


def _oracle_entry(reference_metrics: dict, reference_key: str, threshold: float) -> dict:
    record = reference_metrics.get(reference_key) or {}
    max_rel = record.get("max_rel")
    required = float(threshold) / 10.0
    sufficient = bool(record.get("finite") is True and max_rel is not None
                      and float(max_rel) < required and int(record.get("missing_keys", 0)) == 0)
    return {"max_abs": record.get("max_abs"), "max_rel": None if max_rel is None else float(max_rel),
            "required_below": required, "sufficient": sufficient, "reference_present": bool(record)}


def gate_summary(cases: dict, reference_metrics: dict) -> dict:
    """按 geometry+alpha 隔离物理任务，组内分 primary/secondary/joint x route x 三门。"""
    gates = {"1e-4": 1e-4, "1e-6": 1e-6, "1e-8": 1e-8}
    grouped: dict[tuple[str, float], list[tuple[str, dict]]] = {}
    for case_id, result in sorted(cases.items()):
        case = result["case"]
        grouped.setdefault((str(case["geometry"]), float(case["alpha"])), []).append((case_id, result))
    tasks: dict = {}
    for (geometry, alpha), entries in sorted(grouped.items()):
        expected = _expected_config_counts(geometry, alpha)
        task: dict = {"geometry": geometry, "alpha": float(alpha), "coverage": {}, "routes": {}}
        for route in ("sphere", "box", "restriction"):
            route_entries = [(cid, res) for cid, res in entries if res["case"]["route"] == route]
            validity = {cid: _case_gate_valid(res) for cid, res in route_entries}
            invalid = [{"case_id": cid, "reasons": reasons}
                       for cid, (valid, reasons) in validity.items() if not valid]
            coverage = task["coverage"][route] = {
                "expected_configs": int(expected.get(route, 0)), "scanned_configs": len(route_entries),
                "valid_configs": len(route_entries) - len(invalid), "invalid_cases": invalid}
            gates_by_mode: dict = {}
            for mode in ("primary", "secondary", "joint"):
                required_fields = ("primary",) if mode == "primary" else (
                    ("secondary",) if mode == "secondary" else ("primary", "secondary"))
                gate_entries: dict = {}
                for gate_name, gate_value in gates.items():
                    oracle = {field: _oracle_entry(
                        reference_metrics, f"{geometry}_a{alpha}_{field}", gate_value)
                        for field in required_fields}
                    oracle_ok = all(item["sufficient"] for item in oracle.values())
                    candidates: list[tuple[float, str, dict]] = []
                    for cid, result in route_entries:
                        if not validity[cid][0]:
                            continue
                        fields = result["accuracy"]["fields"]
                        primary_rel = fields["primary"]["total_err"].get("max_rel")
                        secondary_rel = fields["secondary"]["total_err"].get("max_rel")
                        if primary_rel is None or secondary_rel is None:
                            continue
                        meets = (float(primary_rel) < gate_value if mode == "primary" else (
                            float(secondary_rel) < gate_value if mode == "secondary" else
                            (float(primary_rel) < gate_value and float(secondary_rel) < gate_value)))
                        if meets:
                            cost = float(result["lifecycle"]["median_timings_ms"]
                                         ["lifecycle_total_ms"]["median"])
                            candidates.append((cost, cid, result))
                    if coverage["scanned_configs"] == 0 or coverage["scanned_configs"] < coverage["expected_configs"]:
                        status = "unscanned"
                    elif not oracle_ok:
                        status = "oracle_insufficient"
                    elif coverage["valid_configs"] < coverage["expected_configs"]:
                        status = "unscanned"
                    elif candidates:
                        status = "met"
                    else:
                        status = "not_met"
                    best = min(candidates, key=lambda item: item[0]) if candidates else None
                    min_config = min_errors = None
                    if best is not None:
                        best_case = best[2]["case"]
                        min_config = {"case_id": best[1], "geometry": best_case["geometry"],
                                      "alpha": best_case["alpha"], "source_grid": best_case["source_grid"],
                                      "sphere_orders": best_case["sphere_orders"],
                                      "box_spacing": best_case["box_spacing"]}
                        best_fields = best[2]["accuracy"]["fields"]
                        min_errors = {"primary_total_err": best_fields["primary"]["total_err"],
                                      "secondary_total_err": best_fields["secondary"]["total_err"]}
                    gate_entries[gate_name] = {
                        "threshold": gate_value, "status": status, "required_fields": list(required_fields),
                        "oracle": oracle, "oracle_sufficient": oracle_ok, "coverage": coverage,
                        "candidates_count": len(candidates),
                        "candidate_case_ids": sorted(item[1] for item in candidates),
                        "min_lifecycle_total_ms": None if best is None else best[0],
                        "min_cost_config": min_config, "min_candidate_errors": min_errors,
                        "cost_scope": (
                            "two-round lifecycle cost (setup+V1+V2); joint gate required for two-round same-accuracy claim"
                            if mode == "joint" else
                            "cost covers two-round lifecycle (setup+V1+V2), not a two-round precision claim")}
                gates_by_mode[mode] = gate_entries
            task["routes"][route] = gates_by_mode
        tasks[f"{geometry}_a{alpha}"] = task
    return {"tasks": tasks, "notes": [
        "tasks isolated by geometry+alpha; routes compared only inside same task",
        "statuses: met / not_met (scanned scope) / unscanned (missing expected) / oracle_insufficient",
        "joint requires same case primary and secondary both below gate and each oracle below gate/10",
        "invalid cases (nonfinite/missing/failed diagnostics) excluded from gate candidates"]}


def forward_reverse_pairing(route: str) -> dict:
    """小网格稠密 B oracle：验证 dV<deposit,V>=<rho,BV>_W 等（不进入路线计时）。"""
    cell = make_cell(CELL_SIZE)
    positions = POSITIONS[:1].copy()
    shape_tuple = SMALL_GRID_SHAPE
    counters: dict = {}
    if route == "sphere":
        state = build_geometry(
            "sphere", positions, cell, cell, shape_tuple, (4, 3), None, 0.5, counters
        )
    elif route == "box":
        state = build_geometry(
            "box", positions, cell, cell, shape_tuple, None, 0.5, 0.5, counters
        )
    else:
        raise ValueError(f"pairing supports sphere/box, got {route!r}")
    target_points = state["atoms"][0]["global"]
    weights = state["atoms"][0]["weights"]
    target_count = int(target_points.shape[0])
    if target_count > 96:
        raise ValueError(f"pairing target count {target_count} exceeds 96")
    grid_size = tuple(int(value) for value in shape_tuple)
    npt_global = int(np.prod(grid_size))
    dV = float(abs(np.linalg.det(cell))) / float(npt_global)
    basis_matrix = np.empty((target_count, npt_global), dtype=np.float64)
    for column in range(npt_global):
        unit = np.zeros(npt_global, dtype=np.float64)
        unit[column] = 1.0
        handle = build_interpolator(
            np.ascontiguousarray(unit.reshape(grid_size), dtype=np.float64), cell
        )
        basis_matrix[:, column] = np.asarray(interpolate_grid(handle, target_points))
    ones_global = np.ones(npt_global, dtype=np.float64)
    ones_target = np.ones(target_count, dtype=np.float64)
    constant_check = vector_check(basis_matrix @ ones_global, ones_target)
    generator = np.random.default_rng(20261221)
    random_global = generator.normal(size=npt_global)
    random_local = generator.normal(size=target_count)
    direct_handle = build_interpolator(
        np.ascontiguousarray(random_global.reshape(grid_size), dtype=np.float64), cell
    )
    direct_values = np.asarray(interpolate_grid(direct_handle, target_points))
    linearity_check = vector_check(basis_matrix @ random_global, direct_values)
    weighted_local = weights * random_local
    deposit = (basis_matrix.T @ weighted_local) / dV
    lhs = dV * float(np.dot(deposit, random_global))
    rhs = float(np.dot(weighted_local, basis_matrix @ random_global))
    pairing_check = scalar_check(lhs, rhs)
    constant_local = np.ones(target_count, dtype=np.float64)
    deposit_constant = (basis_matrix.T @ (weights * constant_local)) / dV
    lhs_constant = dV * float(np.dot(deposit_constant, ones_global))
    rhs_constant = float(np.dot(weights * constant_local, basis_matrix @ ones_global))
    charge_check = scalar_check(lhs_constant, rhs_constant)
    deposit_sum = dV * float(np.sum(deposit_constant))
    weight_sum = float(np.sum(weights))
    charge_conservation = scalar_check(deposit_sum, weight_sum)
    return {
        "route": route, "target_count": target_count, "grid_shape": list(grid_size), "dV": dV,
        "weight_sum": weight_sum,
        "weight_sum_expected_volume": float((4.0 / 3.0) * np.pi * 0.5**3 if route == "sphere"
                                            else target_count * 0.5**3),
        "b1_equals_1": constant_check, "linearity": linearity_check,
        "energy_pairing": pairing_check, "constant_charge_pairing": charge_check,
        "charge_conservation": charge_conservation,
        "note": "dense B oracle built by public W2 unit-vector build+eval; not a production inverse",
    }
