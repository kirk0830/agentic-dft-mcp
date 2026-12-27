"""会话级基准分析辅助（wave-23/B10）：环境钉死元数据 + natom log-log 标度/截距/交叉点。

从 ``tools/bench_box_fft.py`` 抽出（保持脚本代码行上限 ≤500）；只报告，不含计时断言。
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np


def json_default(value: object) -> object:
    """JSON 默认序列化（numpy 标量/数组；从 bench_box_fft 原样移入）。"""
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"not JSON serializable: {type(value).__name__}")


def print_summary(results: dict) -> None:
    """把收集结果打成一览（人眼可读；完整数据在 JSON；从 bench_box_fft 原样移入）。"""
    for track in ("threads", "mpi"):
        for level_name, level_data in (results.get(track) or {}).items():
            if not isinstance(level_data, dict) or "error" in level_data:
                print(f"== {track} {level_name}: {level_data.get('error') if isinstance(level_data, dict) else level_data}")
                continue
            for element, by_ecut in level_data.get("cases", {}).items():
                for ecut, case in by_ecut.items():
                    if "error" in case:
                        print(f"== {track} {level_name} {element} {ecut}Ry ERROR {case['error']}")
                        continue
                    parts = []
                    for name, entry in case["routes"].items():
                        if "error" in entry:
                            parts.append(f"{name}=ERROR")
                        elif not entry.get("finite", True):
                            parts.append(f"{name}=NaN({entry.get('median_ms', 0.0):.2f}ms)")
                        else:
                            err = entry.get("rel_err")
                            parts.append(f"{name}={entry['median_ms']:.3f}ms/"
                                         + ("ref" if err == 0.0 else (f"{err:.2e}" if err is not None else "?")))
                    print(f"-- {track} {level_name} {element} {ecut}Ry ng={case['geometry']['ng']} npt={case['geometry']['npt']} | " + "  ".join(parts))


def binary_info(path: Path) -> dict:
    stat = path.stat()
    return {"path": str(path), "size_bytes": stat.st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "mtime_local": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(stat.st_mtime))}


def _fftw_version(repo_root: Path) -> str:
    roots = [os.environ.get("ADM_DEPS_ROOT"), str(Path.home() / "data/micromamba/envs/adm-deps")]
    for root in roots:
        if not root:
            continue
        for meta in sorted((Path(root) / "conda-meta").glob("fftw-*.json")):
            try:
                return str(json.loads(meta.read_text()).get("version", "unknown"))
            except (OSError, ValueError):
                continue
    return "unknown"


def environment_info(elements: list[str], pp_dir: str, repo_root: Path) -> dict:
    """钉死环境的元数据（CPU/负载/uptime/commit/版本/赝势 sha256/dirty 清单/二进制）。"""
    cpu_model, uptime_s = "unknown", None
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.lower().startswith("model name"):
                cpu_model = line.split(":", 1)[1].strip(); break
        uptime_s = float(Path("/proc/uptime").read_text().split()[0])
    except (OSError, ValueError, IndexError):
        pass
    git_head = subprocess.run(["git", "-C", str(repo_root), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    branch = subprocess.run(["git", "-C", str(repo_root), "rev-parse", "--abbrev-ref", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", str(repo_root), "status", "--porcelain"], capture_output=True, text=True).stdout.splitlines()
    pseudopotentials = {}
    for element in elements:
        path = Path(pp_dir) / f"{element}.upf"
        if path.exists():
            pseudopotentials[element] = {"path": str(path), "size_bytes": path.stat().st_size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    servers = {}
    for label, rel in (("parallel", "build-server/server/adm_compute_server"),
                       ("serial", "build-server-off/server/adm_compute_server")):
        candidate = repo_root / rel
        if candidate.exists():
            servers[label] = binary_info(candidate)
    return {"timestamp_local": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "hostname": platform.node(),
        "cpu_model": cpu_model, "cpu_count": os.cpu_count(), "uptime_s": uptime_s,
        "loadavg_1_5_15": list(os.getloadavg()) if hasattr(os, "getloadavg") else None,
        "git_commit": git_head, "git_branch": branch, "git_dirty_files": dirty,
        "fftw_version": _fftw_version(repo_root), "server_binaries": servers,
        "python": sys.version.split()[0], "numpy": np.__version__,
        "platform": platform.platform(), "pp_dir": str(pp_dir), "pseudopotentials": pseudopotentials,
        "adm_module_loaded": "ADM_DEPS_ROOT" in os.environ, "ld_library_path_set": "LD_LIBRARY_PATH" in os.environ}


def loglog_fit(points: list[tuple[float, float]]) -> tuple[float | None, float | None]:
    """最小二乘 log-log 拟合：返回 (slope, intercept)（只取正有限点）。"""
    pairs = [(np.log(x), np.log(y)) for x, y in points if x > 0 and y > 0 and np.isfinite(y)]
    if len(pairs) < 2:
        return None, None
    slope, intercept = np.polyfit(*zip(*pairs), 1)
    return float(slope), float(intercept)


def crossing(points: list[tuple[float, float, float]]) -> dict:
    """(natom, box_ms, ref_ms) 序列上找 box<=ref 的交叉点（log-log 线性插值）。"""
    diffs = [(n, float(np.log(box / ref))) for n, box, ref in sorted(points, key=lambda row: row[0])
             if box > 0 and ref > 0]
    if not diffs:
        return {"crossed": None}
    if diffs[0][1] <= 0.0:
        return {"crossed": True, "natom": None, "note": "box faster at smallest sampled natom"}
    for (n0, d0), (n1, d1) in zip(diffs, diffs[1:]):
        if d1 <= 0.0 < d0:
            return {"crossed": True, "natom": float(np.exp(np.log(n0) + d0 / (d0 - d1) * np.log(n1 / n0))),
                    "bracket": [n0, n1]}
    return {"crossed": False, "note": "no crossing in sampled natoms"}


def extrapolated_crossing(box_fit: tuple[float | None, float | None], ref_fit: tuple[float | None, float | None]) -> dict | None:
    """由 log-log 拟合直线外推 box==ref 的交叉 natom（未实测，仅条件性示意）。"""
    sb, ib = box_fit; sr, ir = ref_fit
    if sb is None or sr is None or sb >= sr:
        return None
    log_n = (ir - ib) / (sb - sr)
    if log_n <= 0.0:
        return None
    return {"natom": float(np.exp(log_n)), "kind": "loglog_fit_extrapolation_not_measured"}


def natom_scan_analysis(scan: dict) -> dict:
    """从 natom 扫描结果提取逐 (轨/档, s, 路线) 的斜率/截距/交叉点与外推交叉点。"""
    analysis: dict[str, object] = {}
    for track in ("threads", "mpi"):
        for level_name, payload in (scan.get(track) or {}).items():
            results = payload.get("results") if isinstance(payload, dict) else None
            if not isinstance(results, dict):
                continue
            refs, ref_series = {}, []
            for natom_key, entries in results.items():
                entry = ((entries.get("1") or {}).get("routes") or {}).get("kb_reciprocal")
                if isinstance(entry, dict) and entry.get("median_ms"):
                    refs[int(natom_key)] = float(entry["median_ms"])
                    ref_series.append((float(natom_key), float(entry["median_ms"])))
            ref_fit = loglog_fit(ref_series)
            block: dict[str, object] = {}
            for refine_key in next(iter(results.values()), {}).keys():
                for route in ("kb_box_uniform", "kb_box_spherical", "kb_reciprocal"):
                    series = []
                    for natom_key, entries in results.items():
                        entry = ((entries.get(refine_key) or {}).get("routes") or {}).get(route)
                        if isinstance(entry, dict) and entry.get("median_ms") and entry.get("finite", True):
                            series.append((float(natom_key), float(entry["median_ms"])))
                    slope, intercept = loglog_fit(series)
                    block[f"{route}.s{refine_key}"] = {
                        "slope": slope, "intercept_loglog": intercept,
                        "amplitude_at_natom1_ms": None if intercept is None else float(np.exp(intercept)),
                        "crossing_vs_kb_reciprocal": crossing(
                            [(n, t, refs[n]) for n, t in series if n in refs and route != "kb_reciprocal"]),
                        "extrapolated_crossing_vs_kb_reciprocal": None if route == "kb_reciprocal"
                        else extrapolated_crossing((slope, intercept), ref_fit)}
            analysis[f"{track}.{level_name}"] = block
    return analysis

def omp_env(omp_threads: int) -> dict[str, str]:
    """per-rank/thread-track 三键线程 env（复用 thread_policy 的唯一键表）。"""
    from adm.thread_policy import THREAD_ENV_KEYS

    value = int(omp_threads)
    if value < 1:
        raise ValueError(f"omp_threads 必须为正整数（收到 {omp_threads!r}）")
    return {key: str(value) for key in THREAD_ENV_KEYS}


def plan_matrix_tiers(rank_levels, omp_levels, *, fft_threads=1, budget=None) -> list[dict]:
    """P×OMP 矩阵档位与严格预算判定（P×OMP×FFTW ≤ budget；超限列 budget_rejected 不启动）。"""
    if budget is None:
        from adm.thread_policy import resolve_cpu_budget

        budget = resolve_cpu_budget()
    budget = int(budget)
    fft = int(fft_threads)
    if budget < 1 or fft < 1:
        raise ValueError(f"budget/fft_threads 必须为正整数（budget={budget}, fft={fft}）")
    tiers: list[dict] = []
    for ranks in [int(v) for v in rank_levels]:
        for omp in [int(v) for v in omp_levels]:
            if ranks < 1 or omp < 1:
                raise ValueError(f"ranks/omp_threads 必须为正整数（ranks={ranks}, omp={omp}）")
            product = ranks * omp * fft
            accepted = product <= budget
            tiers.append({
                "label": f"ranks_{ranks}_omp_{omp}", "ranks": ranks, "omp_threads": omp, "fft_threads": fft,
                "product": product, "budget": budget, "status": "accepted" if accepted else "budget_rejected",
                "reason": None if accepted else f"P×OMP×FFTW={ranks}×{omp}×{fft}={product} > budget={budget}（严格政策拒绝，不启动）",
                "env": omp_env(omp)})
    return tiers


def preflight_memory_plan(
    geometry: dict, natoms, *, nband: int, rank_levels,
    max_total_bytes: int = 8 * 2**30, max_per_rank_bytes: int = 2 * 2**30,
) -> dict:
    """由小 case 几何线性外推逻辑缓冲预算（总 8GiB / 单 rank 2GiB 阈值；非 live 峰）。"""
    ref_natom = max(1, int(geometry.get("natom", 1)))
    max_ranks = max([int(v) for v in rank_levels] or [1])
    tables_base = sum(
        float(geometry.get(key, 0)) for key in ("cache_bytes", "spherical_cache_bytes", "coupling_cache_bytes")
    )
    estimates: dict[str, dict] = {}
    for natom in sorted({int(v) for v in natoms}):
        scale = natom / ref_natom
        npt = int(round(float(geometry.get("npt", 0)) * scale))
        ng = int(round(float(geometry.get("ng", 0)) * scale))
        tables = int(round(tables_base * scale))
        refined = int(round(float(geometry.get("refined_fft_bytes", 0)) * scale))
        grid_work = npt * 16 * 8
        wave_work = int(nband) * ng * 16 * 4
        per_rank = tables + refined + grid_work // max(1, max_ranks) + wave_work
        total = max_ranks * per_rank
        estimates[str(natom)] = {
            "natom": natom, "npt": npt, "ng": ng, "replicated_tables_bytes": tables,
            "refined_fft_logical_bytes": refined, "grid_work_bytes": grid_work, "wave_work_bytes": wave_work,
            "per_rank_logical_bytes": int(per_rank), "total_logical_bytes": int(total),
            "within_total": bool(total <= int(max_total_bytes)), "within_per_rank": bool(per_rank <= int(max_per_rank_bytes))}
    allowed = [n for n in sorted({int(v) for v in natoms})
               if estimates[str(n)]["within_total"] and estimates[str(n)]["within_per_rank"]]
    shrunk = [n for n in sorted({int(v) for v in natoms}) if n not in allowed]
    return {"kind": "static_estimate_from_small_case_not_resident_peak", "reference_natom": ref_natom,
            "nband": int(nband), "max_ranks_assumed": max_ranks,
            "thresholds": {"total_bytes": int(max_total_bytes), "per_rank_bytes": int(max_per_rank_bytes)},
            "estimates": estimates, "allowed_natoms": allowed, "shrunk_natoms": shrunk,
            "note": "linear natom scaling of replicated tables + grid/wave work from small-case geometry; conservative logical estimate, not live peak or malloc count"}


def meter_transport(transport):
    """只读 transport 计数（消费既有 mpi_measure.instrument，不改生产/wire）。"""
    from .mpi_measure import instrument

    return instrument(transport)


_OP_FIELDS = ("frames", "seconds", "sent_bytes", "recv_bytes")


def _zero_op() -> dict:
    return {"frames": 0, "seconds": 0.0, "sent_bytes": 0, "recv_bytes": 0}


def counter_snapshot(stats: dict | None) -> dict | None:
    """transport 计数累计快照（深拷贝 by_op；非观测调用）。"""
    if stats is None:
        return None
    return {"frames": int(stats["frames"]), "sent_bytes": int(stats["sent_bytes"]),
            "recv_bytes": int(stats["recv_bytes"]), "rpc_seconds": float(stats["rpc_seconds"]),
            "by_op": {str(op): {key: entry[key] for key in _OP_FIELDS} for op, entry in stats["by_op"].items()}}


def counter_delta(before: dict | None, after: dict | None) -> dict | None:
    """两个快照之差（setup/act 窗口分开；只保留非零 op）。"""
    if before is None or after is None:
        return None
    by_op = {}
    for op in sorted(set(before["by_op"]) | set(after["by_op"])):
        left = before["by_op"].get(op, _zero_op())
        right = after["by_op"].get(op, _zero_op())
        entry = {key: right[key] - left[key] for key in _OP_FIELDS}
        if any(entry.values()):
            by_op[op] = entry
    return {"frames": after["frames"] - before["frames"], "sent_bytes": after["sent_bytes"] - before["sent_bytes"],
            "recv_bytes": after["recv_bytes"] - before["recv_bytes"],
            "rpc_seconds": after["rpc_seconds"] - before["rpc_seconds"], "by_op": by_op}


BOX_ROUTES = ("kb_box_uniform", "kb_box_spherical", "vloc_sr_lr")


def geometry_act_gate(route: str, act_rpc: dict | None) -> dict:
    """act 窗口几何 fetch/upload 零门（box 路线实际观测 op 级 FETCH/PUSH=0）。"""
    if act_rpc is None:
        return {"status": "unavailable", "reason": "no_transport_counters_threads_track"}
    fetch = act_rpc.get("by_op", {}).get("0x0301", _zero_op())
    push = act_rpc.get("by_op", {}).get("0x0302", _zero_op())
    if route in BOX_ROUTES:
        passed = int(fetch["frames"]) == 0 and int(push["frames"]) == 0
        return {
            "status": "pass" if passed else "fail", "checked": "actual_transport_op_level",
            "fetch_field_frames": int(fetch["frames"]), "push_field_frames": int(push["frames"]),
            "rule": "box strategy act window FETCH_FIELD/PUSH_FIELD frames must be 0（几何 fetch/upload 零门）",
        }
    return {
        "status": "static_only_op_level_cannot_distinguish_field_id",
        "checked": "actual_transport_op_level_total_fetch_push",
        "fetch_field_frames": int(fetch["frames"]), "push_field_frames": int(push["frames"]),
        "note": "canonical reciprocal route static path fetches coefficient/potential fields (kb_p/kb_c_block/vloc_g), not box geometry; field id not separately observed",
    }


def _collective_item(op: str, count: int, nbytes: int, note: str) -> dict:
    return {"op": op, "count": int(count), "bytes": int(nbytes), "note": note}


def logical_static_collectives(route: str, geometry: dict, nband: int, ranks: int) -> dict:
    """rank 内 collective 次数/字节逻辑静态公式（已核算法推算，标 logical/static 非实测）。"""
    base = {"kind": "logical_static_from_audited_algorithms_not_measured", "route": route,
            "ranks": int(ranks), "nband": int(nband)}
    if route in ("kb_reciprocal", "vloc_reciprocal"):
        return {**base, "per_band_items": [], "per_act": {"collective_calls": 0, "bytes": 0, "items": []},
                "note": "canonical reference path = client-side numpy; no audited server/kernel collectives; transport FETCH_FIELD actual counted separately; server-internal FETCH_FIELD gather not audited"}
    if ranks <= 1:
        return {**base, "per_band_items": [], "per_act": {"collective_calls": 0, "bytes": 0, "items": []},
                "note": "P=1: audited box_kernels collective branches skipped (allgather size=1 trivial)"}
    npt, ng, kb_rank = int(geometry["npt"]), int(geometry["ng"]), int(geometry["kb_rank"])
    refine = int(geometry.get("box_refine", 1))
    stencil_npt = npt * refine**3
    common = [
        _collective_item("allgather_local_rows_int64", 1, 8 * ranks,
                         "single_band_batch_guard gather_local_counts: allgather 1 int64/rank (listing P*8)"),
        _collective_item("allreduce_votes_int64_nband", 1, 8 * int(nband),
                         "resident_wave_band conditional guard (eigensolve_ready & wfc allocated): allreduce nband int64"),
        _collective_item("gatherv_full_grid_complex", 1, npt * 16,
                         "assemble_stencil_grid: gatherv slab -> full C-order grid (npt complex128)"),
        _collective_item("bcast_full_grid_complex", 1, npt * 16,
                         "assemble_stencil_grid: bcast full C-order grid rank0 (npt complex128)"),
    ]
    reply = [
        _collective_item("allgather_reply_local_rows_int64", 1, 8 * ranks,
                         "assemble_wave_reply gather_local_counts"),
        _collective_item("gatherv_reply_complex", 1, ng * 16,
                         "assemble_wave_reply local complex rows total ng"),
        _collective_item("gatherv_reply_int32_glb", 1, ng * 4,
                         "assemble_wave_reply local g_index_glb total ng"),
    ]
    if route in ("kb_box_uniform", "kb_box_spherical"):
        band_items = common + [
            _collective_item("allgather_integrate_guard_3size_t", 1, 24,
                             "integrate_boxes guard_inputs allgather 3 size_t/rank (send 24 bytes/rank)"),
            _collective_item("allreduce_integrate_becp_complex", 1, kb_rank * 16,
                             "integrate_boxes allreduce results rows = kb_rank complex128"),
            _collective_item("allreduce_hpsi_kb_inject_scalar_int32", 1, 4,
                             "hpsi_kb becp_input inject branch scalar allreduce (1 int32)"),
        ] + reply
    elif route == "vloc_sr_lr":
        band_items = common + [
            _collective_item("allreduce_vloc_sr_stencil_complex", 1, stencil_npt * 16,
                             "vloc_sr_apply allreduce full grid (s^3*npt complex128)"),
        ] + reply + [
            _collective_item("allreduce_vloc_lr_full_grid_complex", 1, npt * 16,
                             "vloc_lr_extract allreduce full grid (npt complex128; coarse grid)"),
        ]
    else:
        return {**base, "per_band_items": [], "per_act": {"collective_calls": 0, "bytes": 0, "items": []},
                "note": f"no audited static collective formula for route {route!r}（不冒充实测）"}
    per_act_items = [{**item, "count": item["count"] * int(nband), "bytes": item["bytes"] * int(nband),
                      "per": "nband × per-band (box members force per-band loop in compose_hpsi)"}
                     for item in band_items]
    return {**base, "per_band_items": band_items,
            "per_act": {"collective_calls": sum(x["count"] for x in per_act_items),
                        "bytes": sum(x["bytes"] for x in per_act_items),
                        "items": per_act_items},
            "note": "logical/static formula from audited server/box_kernels.cpp + box_quadrature.cpp + hpsi_kb; excludes distributed FFT internal rank exchange, FETCH_FIELD internal gather, transport frames (actual counted separately)"}


def rss_maxrss_mib() -> float:
    """当前进程峰值 RSS（MiB，ru_maxrss；只附记，不作 live 峰/malloc 证据）。"""
    import resource

    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def effective_thread_policy(spec: dict, backend: str, local: dict) -> dict:
    """线程有效政策记录（实际 worker env + per-rank OMP 声明 + FFTW 线程）。"""
    from adm.thread_policy import THREAD_ENV_KEYS

    return {"backend": backend, "session_fftw_threads": 1,
            "mpi_per_rank_omp": int(spec.get("omp_threads", 1)) if backend == "mpi" else None,
            "threads_track_omp": int(local.get("threads", 1)) if backend == "threads" else None,
            "worker_env_threads": {key: os.environ.get(key) for key in THREAD_ENV_KEYS},
            "adm_thread_budget_env": os.environ.get("ADM_THREAD_BUDGET"),
            "adm_thread_strict_env": os.environ.get("ADM_THREAD_STRICT"),
            "mpi_ranks": int(local.get("ranks", 1)) if backend == "mpi" else None}


def route_entry(samples, values, *, act_rpc=None, expression_edit_rpc=None) -> dict:
    """路线输出统计与 digest（样本全保留；非有限标 invalid_nonfinite 不删记录）。"""
    array = np.asarray(values, dtype=np.complex128)
    finite = bool(np.all(np.isfinite(array)))
    return {
        "median_ms": float(np.median(samples) * 1000.0), "min_ms": float(np.min(samples) * 1000.0),
        "times_ms": [float(v * 1000.0) for v in samples], "finite": finite,
        "status": "ok" if finite else "invalid_nonfinite",
        "digest": hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest(),
        "act_rpc": act_rpc, "expression_edit_rpc": expression_edit_rpc,
        "values": array,
    }


def error_pair(computed, reference) -> tuple[float | None, float | None]:
    """(absolute max|Δ|, relative max|Δ|/max|ref|)；非有限返回 (None, None)。"""
    left, right = np.asarray(computed), np.asarray(reference)
    if not (np.all(np.isfinite(left)) and np.all(np.isfinite(right))):
        return None, None
    scale = float(np.max(np.abs(right)))
    absolute = float(np.max(np.abs(left - right)))
    return absolute, (None if scale <= 0.0 else absolute / scale)


def finalize_route_entry(entry: dict, reference_name: str, reference_values) -> dict:
    """补参考路线名、绝对/相对 canonical 误差并移除 values（保留失败记录与状态）。"""
    entry["reference"] = reference_name
    absolute, relative = error_pair(entry["values"], reference_values) if reference_values is not None else (None, None)
    entry["abs_err"], entry["rel_err"] = absolute, relative
    if entry.get("status") == "ok" and relative is None and reference_values is not None:
        entry["status"] = "invalid_reference_nonfinite"
    entry.pop("values", None)
    return entry


def add_parallel_matrix_args(parser) -> None:
    parser.add_argument("--parallel-matrix", action="store_true", help="bounded P×OMP small-box matrix (B16)")
    parser.add_argument("--pm-element", default="Fe", help="preferred element (local UPF or legal Si fallback)")
    parser.add_argument("--pm-ranks", default="1,2,4")
    parser.add_argument("--pm-omp", default="1,4")
    parser.add_argument("--pm-anchor-natom", type=int, default=8)
    parser.add_argument("--pm-size-natoms", default="2,32")
    parser.add_argument("--pm-ecut", type=float, default=60.0)
    parser.add_argument("--pm-wall-budget", type=float, default=900.0)
    parser.add_argument("--pm-routes", default="kb_reciprocal,kb_box_uniform,kb_box_spherical,vloc_reciprocal,vloc_sr_lr")


def write_results_json(path, results: dict, json_default) -> None:
    if not path:
        return
    out_path = Path(path).expanduser()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=1, allow_nan=False, default=json_default))


def _extract_case(payload: dict | None, element: str, ecut: float) -> dict:
    cases = (payload or {}).get("cases") or {}
    return ((cases.get(element) or {}).get(str(float(ecut))) or {})


def run_parallel_matrix_cli(args, results: dict, helpers: dict) -> dict:
    """有界 P×OMP 矩阵主流程（父进程逐档串行、预算拒绝、预检预测、墙钟门、raw r0 分列）。"""
    start = time.monotonic()
    deadline = start + float(args.pm_wall_budget)
    split = lambda text: [item.strip() for item in str(text).split(",") if item.strip()]  # noqa: E731
    pm = results.setdefault("parallel_matrix", {})
    requested = str(args.pm_element)
    pp_dir = Path(os.path.expanduser(args.pp_dir))
    element = next((el for el in [requested] + ([] if requested == "Si" else ["Si"])
                    if (pp_dir / f"{el}.upf").exists()), None)
    if element is None:
        pm["error"] = f"no local UPF for {requested} or Si in {pp_dir}"
        return pm
    pp_meta = helpers["pp_meta"](element, str(pp_dir), True)
    fallback = None if element == requested else f"requested {requested}.upf absent; legal Si fallback"
    from adm.thread_policy import resolve_cpu_budget

    budget = int(resolve_cpu_budget())
    ranks = [int(v) for v in split(args.pm_ranks)]
    omps = [int(v) for v in split(args.pm_omp)]
    tiers = plan_matrix_tiers(ranks, omps, fft_threads=1, budget=budget)
    routes = split(args.pm_routes)
    anchor = int(args.pm_anchor_natom)
    sizes = [int(v) for v in split(args.pm_size_natoms)]
    all_natoms = [anchor] + [n for n in sizes if n != anchor]
    accepted = [tier for tier in tiers if tier["status"] == "accepted"]
    pm.update({
        "enabled": True, "goal": "实空间盒 natom/ecut 时间优势交叉点（有界当前树；含 C16 复用现状）",
        "pseudopotential": {"element": element, "requested": requested, "fallback_note": fallback,
                            "pp_dir": str(pp_dir), "upf_path": pp_meta.get("path"),
                            "upf_sha256": pp_meta.get("sha256"), "mesh_r0": pp_meta.get("mesh_r0"),
                            "cutoff_radius_bohr": pp_meta.get("cutoff_radius_bohr"),
                            "radial_zero_node": pp_meta.get("radial_zero_node"),
                            "workaround_note": "matrix 用显式 benchmark-only workaround；raw r0=0 单列 probe，禁改 reader/核"},
        "policy": {"budget": budget, "fftw_threads": 1, "formula": "P×OMP×FFTW ≤ budget",
                   "strict_env": "ADM_THREAD_STRICT=1", "client_worker_threads": 1,
                   "rejected_policy": "budget_rejected 档不启动；禁关 strict/虚报/临时抬预算"},
        "tiers": {tier["label"]: tier for tier in tiers},
        "budget_rejected": [tier["label"] for tier in tiers if tier["status"] == "budget_rejected"],
        "matrix": {}, "unrun": [], "preflight": None, "raw_r0_probe": None,
        "phase_split": {"compute": "unavailable", "collective": "unavailable",
                        "reason": "无内部 collective 计时钩子；socket RPC 总耗时不是 collective；总时间减 socket 也不是纯计算"},
        "wall_budget_seconds": float(args.pm_wall_budget), "elapsed_seconds": None,
    })
    results.setdefault("config", {})["parallel_matrix"] = {
        "element": element, "ranks": ranks, "omps": omps, "all_natoms": all_natoms,
        "anchor_natom": anchor, "ecut_ry": float(args.pm_ecut), "nband": int(args.nband),
        "reps": int(args.reps), "routes": routes, "refine": int(args.box_refine),
        "workaround": True, "budget": budget,
    }
    reason = helpers["mpi_ready"]()
    if reason is not None:
        pm["error"] = f"mpi unavailable: {reason}"
        return pm
    if not accepted:
        pm["error"] = "no accepted matrix tier under budget"
        return pm
    worker_env = {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
                  "ADM_THREAD_BUDGET": str(budget), "ADM_THREAD_STRICT": "1"}
    write_out = helpers.get("write_out") or (lambda: None)

    def spec_for(natom: int, tier: dict, route_list: list, reps: int, workaround: bool, meter: bool = True) -> dict:
        lengths, positions = helpers["supercell"](element, int(natom))
        return {"mode": "measure", "systems": [element], "ecuts": [float(args.pm_ecut)],
                "nband": int(args.nband), "reps": int(reps), "routes": list(route_list),
                "pp_dir": str(pp_dir), "workaround": bool(workaround), "orders": {},
                "refine": int(args.box_refine), "cell_lengths": lengths.tolist(),
                "positions": positions.tolist(), "natom": int(natom),
                "omp_threads": int(tier["omp_threads"]), "meter_transport": bool(meter),
                "backend": "mpi", "level": int(tier["ranks"])}

    def remaining() -> float:
        return max(1.0, min(7200.0, deadline - time.monotonic()))

    pre_tier = next((t for t in accepted if t["ranks"] == 1 and t["omp_threads"] == 1), accepted[0])
    pre_natom = min(all_natoms)
    pre_spec = spec_for(pre_natom, pre_tier, [], 1, True, True)
    pre_payload = helpers["spawn"](pre_spec, worker_env, remaining())
    pre_case = _extract_case(pre_payload, element, float(args.pm_ecut))
    pre_geom = pre_case.get("geometry")
    if not pre_geom:
        pm["preflight"] = {"status": "failed", "payload": pre_payload, "spec": pre_spec}
        for natom in all_natoms:
            for tier in (accepted if natom == anchor else [t for t in accepted if t["omp_threads"] == 1]):
                pm["matrix"].setdefault(str(natom), {})[tier["label"]] = {
                    "tier": tier, "status": "not_run_preflight_failed"}
        pm["elapsed_seconds"] = time.monotonic() - start
        write_out()
        return pm
    estimates = preflight_memory_plan(pre_geom, all_natoms, nband=int(args.nband), rank_levels=ranks)
    pm["preflight"] = {"status": "ok", "natom": pre_natom, "geometry": pre_geom,
                       "setup_s": pre_case.get("setup_s"), "estimates": estimates,
                       "allowed_natoms": estimates["allowed_natoms"],
                       "shrunk_natoms": estimates["shrunk_natoms"]}
    allowed = set(estimates["allowed_natoms"])
    for natom in all_natoms:
        planned = accepted if natom == anchor else [t for t in accepted if t["omp_threads"] == 1]
        for tier in planned:
            label, cell_key = tier["label"], str(natom)
            if natom not in allowed:
                entry = {"tier": tier, "status": "not_run_shrunk_memory_budget",
                         "reason": f"preflight estimate exceeds threshold for natom={natom}"}
                pm["matrix"].setdefault(cell_key, {})[label] = entry
                pm["unrun"].append({"natom": natom, "label": label, "reason": entry["reason"]})
                continue
            if time.monotonic() >= deadline:
                entry = {"tier": tier, "status": "not_run_wall_budget_exceeded"}
                pm["matrix"].setdefault(cell_key, {})[label] = entry
                pm["unrun"].append({"natom": natom, "label": label, "reason": entry["status"]})
                continue
            spec = spec_for(natom, tier, routes, int(args.reps), True, True)
            payload = helpers["spawn"](spec, worker_env, remaining())
            status = "ok" if not payload.get("error") else (
                "timeout" if "TimeoutExpired" in str(payload.get("error")) else "worker_error")
            entry = {"tier": tier, "status": status, "spec_summary": {
                "natom": natom, "ecut_ry": float(args.pm_ecut), "nband": int(args.nband),
                "reps": int(args.reps), "routes": routes, "refine": int(args.box_refine),
                "workaround": True, "omp_threads": int(tier["omp_threads"]),
                "ranks": int(tier["ranks"]), "fftw_threads": 1,
                "worker_env": worker_env, "per_rank_env": tier["env"]}, "payload": payload}
            pm["matrix"].setdefault(cell_key, {})[label] = entry
            print(f"-- matrix natom={natom} {label} status={status} elapsed={time.monotonic() - start:.1f}s",
                  flush=True)
            write_out()
    if time.monotonic() < deadline:
        raw_route = next((route for route in routes if route in BOX_ROUTES), routes[0] if routes else "kb_box_uniform")
        reference = (helpers.get("route_reference") or {}).get(raw_route)
        raw_routes = [raw_route] + ([reference] if reference and reference != raw_route else [])
        raw_spec = spec_for(pre_natom, pre_tier, raw_routes, 1, False, True)
        raw_payload = helpers["spawn"](raw_spec, worker_env, remaining())
        pm["raw_r0_probe"] = {"natom": pre_natom, "tier": pre_tier, "workaround": False,
                              "spec_summary": {"element": element, "ecut_ry": float(args.pm_ecut),
                                               "nband": int(args.nband), "routes": raw_routes},
                              "payload": raw_payload,
                              "note": "raw r[0]=0 UPF probe（非有限标 invalid 保留）；与矩阵 workaround 结果分列"}
    else:
        pm["raw_r0_probe"] = {"status": "not_run_wall_budget_exceeded"}
    pm["elapsed_seconds"] = time.monotonic() - start
    write_out()
    return pm
