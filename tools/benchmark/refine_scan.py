"""B20 refine s 扫描：内存预检、精度对等/收敛拟合与 digest 稳定性（bench-only 窄用途）。

消费 ``tools/bench_box_fft.py --natom-scan`` 的既有输出结构；不改生产核/wire/策略。
精度对等判据按任务卡参考 ≤1e-6（相对 canonical ``kb_reciprocal``），并逐 s 记录实测
``rel_err``；ADR-0067 D2/D3 明确 s 档代数收敛、不可达机器精度，故本模块只做实测比较与
条件性外推（标注未实测），不假设阈值可达、不拍脑袋改判据。
"""

from __future__ import annotations

import contextlib
import math
import time

from .bench_analysis import loglog_fit, rss_maxrss_mib

PARITY_THRESHOLD = 1e-6
BOX_ROUTES = ("kb_box_uniform", "kb_box_spherical")
GEOM_KEYS = ("nbox", "grid_npoint", "npoint_sph_total", "ng", "npt", "box_refine",
             "cache_bytes", "spherical_cache_bytes", "coupling_cache_bytes", "refined_fft_bytes")


def _refine_estimate(geometry: dict, refine: int, scale: float, nband: int) -> dict:
    """单个 (natom, s) 逻辑缓冲线性外推（沿 B16 口径；非 live 峰）。"""
    tables = sum(float(geometry.get(key, 0)) for key in
                 ("cache_bytes", "spherical_cache_bytes", "coupling_cache_bytes"))
    npt = int(round(float(geometry.get("npt", 0)) * scale))
    ng = int(round(float(geometry.get("ng", 0)) * scale))
    grid_work = npt * 16 * 8
    wave_work = int(nband) * ng * 16 * 4
    refined = int(round(float(geometry.get("refined_fft_bytes", 0)) * scale))
    per_rank = int(round(tables * scale)) + refined + grid_work + wave_work
    return {"refine": int(refine), "npt": npt, "ng": ng, "tables_bytes": int(round(tables * scale)),
            "refined_fft_logical_bytes": refined, "grid_work_bytes": grid_work,
            "wave_work_bytes": wave_work, "per_rank_logical_bytes": per_rank,
            "total_logical_bytes": per_rank}


def refine_preflight(ref_geoms: dict[int, dict], *, ref_natom: int, natoms: list[int], nband: int,
                     max_total_bytes: int = 8 * 2**30,
                     max_per_rank_bytes: int = 2 * 2**30) -> dict:
    """由小 case 逐 s 几何线性外推 natom 逻辑缓冲预算（总 8GiB / 单 rank 2GiB）。"""
    estimates = []
    for natom in sorted({int(v) for v in natoms}):
        for refine in sorted(ref_geoms):
            row = _refine_estimate(ref_geoms[refine], refine, natom / max(1, int(ref_natom)), nband)
            within_total = row["total_logical_bytes"] <= int(max_total_bytes)
            within_rank = row["per_rank_logical_bytes"] <= int(max_per_rank_bytes)
            estimates.append({"natom": natom, **row, "within_total": within_total,
                              "within_per_rank": within_rank})
    allowed = [[row["natom"], row["refine"]] for row in estimates
               if row["within_total"] and row["within_per_rank"]]
    shrunk = [[row["natom"], row["refine"]] for row in estimates
              if not (row["within_total"] and row["within_per_rank"])]
    return {"kind": "static_estimate_from_small_case_not_resident_peak",
            "reference_natom": int(ref_natom), "nband": int(nband),
            "thresholds": {"total_bytes": int(max_total_bytes),
                           "per_rank_bytes": int(max_per_rank_bytes)},
            "estimates": estimates, "allowed_pairs": allowed, "shrunk_pairs": shrunk,
            "note": "linear natom scaling from small-case per-s geometry; conservative logical estimate"}


def run_natom_scan(spec: dict, helpers: dict) -> tuple[dict, dict]:
    """逐 (natom, s) 建会话并测路线；含小 case 内存预检与墙钟预算停止标记。"""
    backend, element = spec["backend"], spec["element"]
    ecut = float(spec["ecut"])
    orders = tuple(helpers["system_table"][element]["orders"])
    refines = sorted({int(v) for v in spec["refines"]})
    natoms = sorted({int(v) for v in spec["natoms"]})
    nband = int(spec["nband"])
    deadline = (time.monotonic() + float(spec["wall_budget_s"])) if spec.get("wall_budget_s") else None
    preflight: dict = {"enabled": bool(spec.get("memory_preflight")), "status": "disabled"}
    allowed: set[tuple[int, int]] | None = None
    max_total = int(spec.get("max_total_bytes", 8 * 2**30))
    max_per_rank = int(spec.get("max_per_rank_bytes", 2 * 2**30))
    rss_limit_mib = float(spec.get("rss_stop_mib", 16 * 1024.0))
    rss_exceeded = False
    if preflight["enabled"]:
        pre_geoms, pre_spec = {}, dict(spec, level=int(spec["level"]))
        for refine in refines:
            lengths, positions = helpers["supercell"](element, 2)
            local = dict(pre_spec, refine=refine, cell_lengths=lengths.tolist(),
                         positions=positions.tolist())
            local["threads" if backend == "threads" else "ranks"] = int(spec["level"])
            local["omp_threads"] = int(spec["level"]) if backend == "mpi" else 1
            ctx = None
            try:
                ctx = helpers["prepare_session"](backend, element, ecut, orders, nband, local,
                                                 spec["pp_dir"])
                pre_geoms[refine] = ctx["geometry"]
            except Exception as exc:
                pre_geoms[refine] = {"error": f"{type(exc).__name__}: {exc}"}
            finally:
                if ctx is not None:
                    with contextlib.suppress(Exception):
                        ctx["session"].close()
        valid = {s: g for s, g in pre_geoms.items() if "error" not in g}
        preflight = {"enabled": True, "status": "ok" if valid else "failed",
                     "reference_natom": 2, "geometries": pre_geoms,
                     "analysis": refine_preflight(valid, ref_natom=2, natoms=natoms, nband=nband,
                                                  max_total_bytes=max_total,
                                                  max_per_rank_bytes=max_per_rank)
                     if valid else None}
        if valid:
            allowed = {tuple(pair) for pair in preflight["analysis"]["allowed_pairs"]}
    output: dict[str, dict] = {}
    for natom in natoms:
        lengths, positions = helpers["supercell"](element, natom)
        entries: dict[str, dict] = {}
        for refine in refines:
            if rss_exceeded:
                entries[str(refine)] = {"refine": refine, "status": "not_run_actual_memory",
                    "reason": f"worker ru_maxrss exceeded {rss_limit_mib:g}MiB"}
                continue
            if allowed is not None and (natom, refine) not in allowed:
                entries[str(refine)] = {"refine": refine, "status": "not_run_shrunk_memory_budget",
                    "reason": f"preflight logical estimate exceeds total {max_total / 2**30:g}GiB "
                              f"or per-rank {max_per_rank / 2**30:g}GiB"}
                continue
            if deadline is not None and time.monotonic() >= deadline:
                entries[str(refine)] = {"refine": refine, "status": "not_run_wall_budget_exceeded"}
                continue
            local, ctx = dict(spec, refine=refine, cell_lengths=lengths.tolist(),
                              positions=positions.tolist()), None
            local["threads" if backend == "threads" else "ranks"] = int(spec["level"])
            local["omp_threads"] = int(spec["level"]) if backend == "mpi" else 1
            try:
                ctx = helpers["prepare_session"](backend, element, ecut, orders, nband, local,
                                                 spec["pp_dir"])
                entries[str(refine)] = {"refine": refine, "geometry": ctx["geometry"],
                    "orders": ctx["orders"],
                    "setup_s": {k: float(v) for k, v in ctx["timings"].items()},
                    "thread_policy": helpers.get("thread_policy", lambda *_: None)(
                        {**spec, "omp_threads": local.get("omp_threads", 1)}, backend, local),
                    "routes": helpers["measure_routes"](ctx, list(spec["routes"]), int(spec["reps"])),
                    "rss_maxrss_mib": rss_maxrss_mib()}
                if entries[str(refine)]["rss_maxrss_mib"] > rss_limit_mib:
                    rss_exceeded = True
                    entries[str(refine)]["rss_limit_exceeded"] = True
            except Exception as exc:
                entries[str(refine)] = {"refine": refine, "error": f"{type(exc).__name__}: {exc}"}
            finally:
                if ctx is not None:
                    with contextlib.suppress(Exception):
                        ctx["session"].close()
        output[str(natom)] = entries
    return output, preflight


def _route_rows(results: dict) -> tuple[list[dict], list[dict]]:
    """把 natom_scan results 摊平为逐 (natom, s, route) 行与未跑项清单。"""
    rows, not_run = [], []
    for natom_key, entries in sorted(results.items(), key=lambda kv: int(kv[0])):
        if not isinstance(entries, dict):
            continue
        for refine_key, entry in sorted(entries.items(), key=lambda kv: int(kv[0])):
            if not isinstance(entry, dict):
                continue
            base = {"natom": int(natom_key), "refine": int(refine_key)}
            if "routes" not in entry:
                not_run.append({**base, "status": entry.get("status") or "error",
                                "reason": entry.get("reason") or entry.get("error")})
                continue
            geom = entry.get("geometry") or {}
            geom_fields = {key: geom.get(key) for key in GEOM_KEYS}
            geom_fields["sum_pts_box"] = geom.get("grid_npoint")
            for route, route_entry in (entry.get("routes") or {}).items():
                if not isinstance(route_entry, dict):
                    continue
                rows.append({**base, "route": route, **geom_fields,
                             "status": route_entry.get("status", "error"),
                             "finite": route_entry.get("finite"),
                             "median_ms": route_entry.get("median_ms"),
                             "min_ms": route_entry.get("min_ms"),
                             "times_ms": route_entry.get("times_ms"),
                             "rel_err": route_entry.get("rel_err"),
                             "abs_err": route_entry.get("abs_err"),
                             "digest": route_entry.get("digest"),
                             "reference": route_entry.get("reference")})
    return rows, not_run


def _error_points(rows: list[dict]) -> dict[tuple[int, str], list[tuple[int, float, dict]]]:
    points: dict[tuple[int, str], list[tuple[int, float, dict]]] = {}
    for row in rows:
        rel = row.get("rel_err")
        if row.get("status") != "ok" or rel is None or not (rel > 0.0):
            continue
        points.setdefault((int(row["natom"]), str(row["route"])), []).append(
            (int(row["refine"]), float(rel), row))
    for series in points.values():
        series.sort(key=lambda item: item[0])
    return points


def _convergence_points(series: list[tuple[int, float, dict]]) -> dict:
    slope, intercept = loglog_fit([(s, rel) for s, rel, _ in series])
    return {"s_values": [s for s, _, _ in series],
            "rel_err_values": [rel for _, rel, _ in series],
            "n_points": len(series), "slope": slope, "intercept_loglog": intercept,
            "exponent_p": None if slope is None else float(-slope),
            "fit_kind": "loglog_rel_err_vs_s" if len(series) >= 2 else "insufficient_points",
            "note": "2 点拟合弱证据；不外推整点" if len(series) == 2 else None}


def _parity_points(series: list[tuple[int, float, dict]], threshold: float,
                   fit: dict) -> dict:
    passing = [(s, rel) for s, rel, _ in series if rel <= threshold]
    best_s, best_rel = min(((s, rel) for s, rel, _ in series), key=lambda item: (item[1], item[0]))
    s_parity = min(s for s, _ in passing) if passing else None
    parity_rel = next(rel for s, rel in passing if s == s_parity) if passing else None
    slope = fit.get("slope")
    needed = None
    if s_parity is None and slope is not None and slope < 0:
        try:
            needed = float(best_s * (threshold / best_rel) ** (1.0 / slope))
        except OverflowError:
            needed = None
        if needed is not None and not math.isfinite(needed):
            needed = None
    return {"s_parity": s_parity, "parity_rel_err": parity_rel, "reached": bool(passing),
            "best_s": int(best_s), "best_rel_err": float(best_rel),
            "s_needed_conditional": needed,
            "s_needed_kind": None if needed is None else "loglog_fit_extrapolation_not_measured"}


def _speed_points(rows: list[dict], routes: tuple[str, ...]) -> dict:
    refs = {(int(row["natom"]), int(row["refine"])): row for row in rows
            if row.get("route") == "kb_reciprocal" and row.get("median_ms")}
    speed: dict[str, dict] = {}
    for route in routes:
        natoms = sorted({int(r["natom"]) for r in rows if r.get("route") == route})
        for natom in natoms:
            box_rows = sorted([r for r in rows if r.get("route") == route
                               and int(r["natom"]) == natom and r.get("median_ms")],
                              key=lambda r: int(r["refine"]))
            by_s = {}
            for row in box_rows:
                s = int(row["refine"])
                ref_row = refs.get((natom, s))
                if not ref_row:
                    continue
                box_ms, ref_ms = float(row["median_ms"]), float(ref_row["median_ms"])
                by_s[str(s)] = {
                    "box_median_ms": box_ms, "ref_median_ms": ref_ms,
                    "speedup_ref_over_box": None if box_ms <= 0 else ref_ms / box_ms,
                    "rel_err": row.get("rel_err"), "status": row.get("status")}
            speed[f"{natom}.{route}"] = {"by_s": by_s,
                "note": "speedup>1 表示盒快于倒空间；只报告实测，不断言计时门"}
    return speed


def refine_scan_analysis(scan: dict, *, parity_threshold: float = PARITY_THRESHOLD) -> dict:
    """从 natom_scan 结果提取逐 (natom, s, route) 表、收敛拟合、s_parity 与逐 s 比速。"""
    tracks: dict[str, object] = {}
    preflight: dict[str, object] = {}
    for track in ("threads", "mpi"):
        for level_name, payload in (scan.get(track) or {}).items():
            if not isinstance(payload, dict):
                continue
            key = f"{track}.{level_name}"
            preflight[key] = payload.get("preflight")
            results = payload.get("results") if isinstance(payload.get("results"), dict) else {}
            rows, not_run = _route_rows(results)
            series_map = _error_points(rows)
            convergence, parity = {}, {}
            for (natom, route), series in sorted(series_map.items()):
                label = f"{natom}.{route}"
                fit = _convergence_points(series)
                convergence[label] = {"route": route, "natom": natom, **fit}
                parity[label] = {"route": route, "natom": natom,
                                 "threshold": float(parity_threshold),
                                 **_parity_points(series, float(parity_threshold), fit)}
            tracks[key] = {"rows": rows, "not_run": not_run, "convergence": convergence,
                           "parity": parity, "speed": _speed_points(rows, BOX_ROUTES)}
    return {"parity_threshold": float(parity_threshold),
            "criterion": "smallest measured s with box rel_err <= parity_threshold relative to "
                         "canonical kb_reciprocal; parity_threshold=1e-6 是任务卡参考判据而非 "
                         "ADR-0067 数值合同（ADR-0067 D2/D3 只定 algebraic、不可达机器精度），"
                         "实测值逐 s 记录，未达时 s_parity=None，条件外推标注未实测",
            "tracks": tracks, "preflight": preflight}


def digest_stability(scan_a: dict, scan_b: dict) -> dict:
    """同 P 两次运行的 digest/status 一致性（时间抖动不设门）。"""
    compared, mismatches = 0, []
    for track in ("threads", "mpi"):
        for level_name in (scan_a.get(track) or {}):
            left = ((scan_a[track][level_name] or {}).get("results") or {})
            right = (((scan_b.get(track) or {}).get(level_name) or {}).get("results") or {})
            for natom_key, entries in left.items():
                for refine_key, entry in (entries or {}).items():
                    other = ((right.get(natom_key) or {}).get(refine_key) or {})
                    for route, route_entry in ((entry or {}).get("routes") or {}).items():
                        compared += 1
                        other_entry = (other.get("routes") or {}).get(route) or {}
                        if (route_entry.get("digest") != other_entry.get("digest")
                                or route_entry.get("status") != other_entry.get("status")):
                            mismatches.append({"track": f"{track}.{level_name}",
                                "natom": natom_key, "refine": refine_key, "route": route,
                                "left": [route_entry.get("digest"), route_entry.get("status")],
                                "right": [other_entry.get("digest"), other_entry.get("status")]})
    return {"compared": compared, "stable": not mismatches, "mismatches": mismatches,
            "note": "same-P 重复运行 digest/status 稳定；计时抖动不设门"}
