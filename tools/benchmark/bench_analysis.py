"""会话级基准分析辅助（wave-23/B10）：环境钉死元数据 + natom log-log 标度/截距/交叉点。

从 ``tools/bench_box_fft.py`` 抽出（保持脚本代码行上限 ≤500）；只报告，不含计时断言。
"""

from __future__ import annotations

import hashlib
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np


def environment_info(elements: list[str], pp_dir: str, repo_root: Path) -> dict:
    """钉死环境的元数据（CPU/负载/uptime/commit/版本/赝势 sha256）。"""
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
    pseudopotentials = {}
    for element in elements:
        path = Path(pp_dir) / f"{element}.upf"
        if path.exists():
            pseudopotentials[element] = {"path": str(path), "size_bytes": path.stat().st_size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    return {"timestamp_local": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "hostname": platform.node(),
        "cpu_model": cpu_model, "cpu_count": os.cpu_count(), "uptime_s": uptime_s,
        "loadavg_1_5_15": list(os.getloadavg()) if hasattr(os, "getloadavg") else None,
        "git_commit": git_head, "git_branch": branch, "python": sys.version.split()[0], "numpy": np.__version__,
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
