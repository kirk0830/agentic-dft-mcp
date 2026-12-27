"""MCP 层性能时间维观测：py-spy 火焰图采样 + raw folded 栈热点汇总（ADR-0075 D7）。

**复用 B19 bench 算法（唯一实现，机制 G）**：本模块是 ``b19_rank_hotspots.py`` 的
``parse_raw`` / ``summarize`` / ``classify`` / ``_top`` 的生产落点（``py-spy --format raw``
folded 栈 → 热点 JSON；native 帧原样保留，不伪造符号），外加 **spawn 有界子进程**采样封装：
``py-spy record --native`` 采样**独立子进程**里跑的代表性 SCF（真实 SCF 原语链，非合成
microbenchmark），**不 attach 本 MCP server 进程**（用户裁决路径 a：避免自采样环形/阻塞，
server 自身不被 ptrace-stop）。

采样是**进程级只读观测**：不新增生产 wire / owner / FFT / 融合 / 寿命外延，不改任何驻留态；
大输出（SVG / raw / 热点 JSON 全文）落 scratch 路径回传，不内联（ADR-0056 §3.2）。
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

__all__ = [
    "CATEGORIES",
    "DURATION_DEFAULT",
    "DURATION_MAX",
    "FLAMEGRAPH_OBSERVER_NAME",
    "HOTSPOT_INLINE_TOP",
    "HOTSPOT_TOP",
    "RATE_DEFAULT",
    "RATE_MAX",
    "REPRESENTATIVE_SYSTEM",
    "ROUTES",
    "SCF_MAX_ITER_CAP",
    "SCF_MAX_ITER_DEFAULT",
    "SCF_MAX_SECONDS_DEFAULT",
    "classify",
    "parse_raw",
    "py_spy_path",
    "sample_flamegraph",
    "short_function",
    "summarize",
]

#: 观测器名（进 payload 的 ``data.observer``）。
FLAMEGRAPH_OBSERVER_NAME = "mcp_profiling_flamegraph"
#: 代表性体系（与 B19 si-cubic 同口径：正交 2 原子 Si 4.5 Å，Γ-only，8.0 Ha，lda_pz）。
REPRESENTATIVE_SYSTEM = "si-cubic"
#: 代表性 SCF 可选的算符路线（与 B19 驱动同表；``default`` 为缺省驻留 C++ 快路径表达式）。
ROUTES = (
    "default",
    "reciprocal",
    "kb_box_uniform",
    "kb_box_spherical",
    "vloc_sr_lr",
    "full_h_box",
)
#: 采样时长/速率上限（沿 B19：≤35s / ≤200 Hz；超限显式拒绝，不静默放宽）。
DURATION_DEFAULT = 10.0
DURATION_MAX = 35.0
RATE_DEFAULT = 200
RATE_MAX = 200
RATE_MIN = 1
#: 热点 JSON 的路径文件排名长度 / 内联排名长度（内联有界，全文走路径）。
HOTSPOT_TOP = 30
HOTSPOT_INLINE_TOP = 10
#: 子进程代表性 SCF 的步数/墙钟上限（有界：少量 SCF 步，不是合成循环）。
SCF_MAX_ITER_DEFAULT = 8
SCF_MAX_ITER_CAP = 16
SCF_MAX_SECONDS_DEFAULT = 8.0
#: B19 已验证的 py-spy 版本（既有安装，无新安装）。
PY_SPY_VERSION = "0.4.4"

#: 帧分类表（与 B19 同表；native 帧按符号/模块归类，不伪造符号名）。
CATEGORIES = (
    "native_adm",
    "native_numpy_blas",
    "native_other",
    "python_adm_session",
    "python_adm_scf",
    "python_adm_other",
    "python_other",
    "python_frozen",
    "unknown",
)


def classify(frame: str) -> str:
    """单帧 → 类别（native 帧原样保留；仅按符号/模块名归类，不发明符号）。"""
    native = (
        ".so" in frame
        or frame.lstrip().startswith("0x")
        or "(python3" in frame
        or frame.startswith("adm::")
    )
    if native:
        if "adm::" in frame or "_core.cpython" in frame:
            return "native_adm"
        if any(
            token in frame
            for token in ("numpy", "libopenblas", "libgomp", "libgfortran", "libm")
        ):
            return "native_numpy_blas"
        return "native_other"
    if "<frozen" in frame:
        return "python_frozen"
    if "(adm/session/" in frame:
        return "python_adm_session"
    if "(adm/scf/" in frame:
        return "python_adm_scf"
    if "(adm/" in frame:
        return "python_adm_other"
    if ".py:" in frame or frame.endswith(")") and "(" in frame:
        return "python_other"
    return "unknown"


def short_function(frame: str) -> str:
    """帧 → 短函数名（去文件名/行号，仅留函数部分）。"""
    return frame.split(" (", 1)[0].strip() or frame


def parse_raw(
    raw_path: Path,
    exclude_substrings: tuple[str, ...] = (),
    require_substrings: tuple[str, ...] = (),
) -> dict:
    """``py-spy --format raw`` folded 栈文件 → 累计/自耗时/分类聚合（B19 同算法）。"""
    total = 0
    excluded_samples = 0
    stacks = 0
    excluded_stacks = 0
    cumulative: dict[str, int] = {}
    self_time: dict[str, int] = {}
    self_category: dict[str, int] = {}
    function_cumulative: dict[str, int] = {}
    function_self: dict[str, int] = {}
    for line in Path(raw_path).read_text(errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            stack_text, count_text = line.rsplit(" ", 1)
            count = int(count_text)
        except ValueError:
            continue
        frames = [item for item in stack_text.split(";") if item]
        if not frames:
            continue
        if require_substrings and not all(
            any(sub in frame for frame in frames) for sub in require_substrings
        ):
            excluded_samples += count
            excluded_stacks += 1
            continue
        if exclude_substrings and any(
            sub in frame for frame in frames for sub in exclude_substrings
        ):
            excluded_samples += count
            excluded_stacks += 1
            continue
        stacks += 1
        total += count
        seen: set[str] = set()
        seen_function: set[str] = set()
        for frame in frames:
            if frame not in seen:
                cumulative[frame] = cumulative.get(frame, 0) + count
                seen.add(frame)
            function = short_function(frame)
            if function not in seen_function:
                function_cumulative[function] = function_cumulative.get(function, 0) + count
                seen_function.add(function)
        leaf = frames[-1]
        self_time[leaf] = self_time.get(leaf, 0) + count
        function_self[short_function(leaf)] = function_self.get(short_function(leaf), 0) + count
        category = classify(leaf)
        self_category[category] = self_category.get(category, 0) + count
    return {
        "raw": str(raw_path),
        "stacks": stacks,
        "samples_total": total,
        "excluded_stacks": excluded_stacks,
        "excluded_samples": excluded_samples,
        "exclude_substrings": list(exclude_substrings),
        "require_substrings": list(require_substrings),
        "cumulative": cumulative,
        "self": self_time,
        "function_cumulative": function_cumulative,
        "function_self": function_self,
        "self_by_category": self_category,
    }


def _top(mapping: dict[str, int], total: int, top: int) -> list[dict]:
    """聚合表 → 降序前 ``top`` 行（带占比与帧类别）。"""
    rows = sorted(mapping.items(), key=lambda item: (-item[1], item[0]))[:top]
    return [
        {
            "frame": frame,
            "samples": int(samples),
            "pct": round(100.0 * samples / total, 2) if total else 0.0,
            "category": (
                classify(frame)
                if ("(" in frame or frame.startswith("0x") or frame.startswith("adm::"))
                else "python_function"
            ),
        }
        for frame, samples in rows
    ]


def summarize(parsed: dict, top: int = HOTSPOT_TOP) -> dict:
    """解析结果 → 热点 JSON（B19 同形；工具返回与落盘复用同一函数，禁第二套）。"""
    total = int(parsed["samples_total"])
    category_pct = {
        name: {
            "samples": int(samples),
            "pct": round(100.0 * samples / total, 2) if total else 0.0,
        }
        for name, samples in sorted(parsed["self_by_category"].items(), key=lambda item: -item[1])
    }
    return {
        "raw": parsed["raw"],
        "stacks": parsed["stacks"],
        "samples_total": total,
        "excluded_stacks": int(parsed.get("excluded_stacks", 0)),
        "excluded_samples": int(parsed.get("excluded_samples", 0)),
        "exclude_substrings": parsed.get("exclude_substrings", []),
        "require_substrings": parsed.get("require_substrings", []),
        "top_cumulative": _top(parsed["cumulative"], total, top),
        "top_self": _top(parsed["self"], total, top),
        "top_cumulative_by_function": _top(parsed["function_cumulative"], total, top),
        "top_self_by_function": _top(parsed["function_self"], total, top),
        "self_by_category": category_pct,
    }


def py_spy_path() -> Path:
    """既有 py-spy 可执行（B19 安装路径；缺失时回落 PATH 上的 ``py-spy``，不新安装）。"""
    pinned = Path.home() / "soft" / "py-spy" / PY_SPY_VERSION / "bin" / "py-spy"
    if pinned.is_file():
        return pinned
    found = shutil.which("py-spy")
    if found:
        return Path(found)
    raise RuntimeError(
        f"py-spy not found at {pinned} or on PATH (B19 installed {PY_SPY_VERSION}; no new install)"
    )


def _bounded(name: str, value: object, low: float, high: float) -> float:
    """参数硬边界：越界显式拒绝（不静默截断，保证 spawn 有界）。"""
    number = float(value)
    if not (low <= number <= high):
        raise ValueError(f"{name} 必须在 [{low:g}, {high:g}] 内（收到 {value!r}）")
    return number


def _scratch_dir(session_id: str) -> Path:
    """scratch 目录（按 session_id 命名；落系统临时目录，不污染 HOME）。"""
    token = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(session_id))[:48] or "session"
    return Path(tempfile.mkdtemp(prefix=f"adm-flamegraph-{token}-"))


def _child_env() -> dict[str, str]:
    """子进程环境：保证可 import ``adm``（源码树 python/）+ 采样单线程条件（仅子进程）。"""
    env = dict(os.environ)
    python_root = str(Path(__file__).resolve().parents[3])
    parts = [item for item in env.get("PYTHONPATH", "").split(os.pathsep) if item]
    if python_root not in parts:
        parts.insert(0, python_root)
    env["PYTHONPATH"] = os.pathsep.join(parts)
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        env[key] = "1"
    return env


def _run_py_spy(
    py_spy: Path,
    out_path: Path,
    fmt: str,
    route: str,
    duration: float,
    rate: float,
    meta_path: Path,
    env: dict[str, str],
) -> None:
    """跑一次有界 ``py-spy record --native``（采样独立子进程里的代表性 SCF 驱动）。"""
    command = [
        str(py_spy),
        "record",
        "--native",
        "-r",
        f"{rate:g}",
        "-o",
        str(out_path),
        "--format",
        fmt,
        "--duration",
        f"{duration:g}",
        "--",
        sys.executable,
        "-m",
        "adm.mcp._profiling.scf_driver",
        "--route",
        str(route),
        "--max-iter",
        str(SCF_MAX_ITER_DEFAULT),
        "--max-seconds",
        f"{max(0.25, duration - 1.0):g}",
        "--meta-out",
        str(meta_path),
    ]
    try:
        completed = subprocess.run(
            command,
            env=env,
            capture_output=True,
            text=True,
            timeout=duration + 15.0,
            check=False,
        )
    except subprocess.TimeoutExpired as error:
        raise RuntimeError(
            f"py-spy record ({fmt}) timed out after {duration + 15.0:g}s (sample incomplete)"
        ) from error
    except OSError as error:
        raise RuntimeError(f"py-spy record ({fmt}) could not start: {error}") from error
    if completed.returncode != 0 or not out_path.is_file() or out_path.stat().st_size == 0:
        raise RuntimeError(
            f"py-spy record ({fmt}) failed: rc={completed.returncode} "
            f"stderr={completed.stderr[-300:]!r}"
        )


def sample_flamegraph(
    session_id: str,
    route: str = "default",
    duration: float = DURATION_DEFAULT,
    rate: int = RATE_DEFAULT,
) -> dict:
    """spawn 有界子进程采样代表性 SCF → SVG/raw/hotspot 路径 + 复用 ``summarize`` 的热点 JSON。

    返回 dict：``route`` / ``sampling``（实际 rate/duration 与上限、py-spy 路径）/
    ``representative_scf``（子进程驱动自报的迭代数/能量）/ ``hotspots``（有界内联排名，
    ``HOTSPOT_INLINE_TOP`` 行）/ ``paths``（SVG / raw / 热点 JSON 全文 / driver meta，均在
    scratch）。两遍采样（SVG 与 raw 各一遍）是因为 py-spy 单次 record 只出一种格式；两遍都是
    真实 py-spy 采样，不另写第二套火焰图渲染算法。
    """
    if route not in ROUTES:
        raise ValueError(f"unknown route {route!r}; available: {list(ROUTES)}")
    bounded_duration = _bounded("duration", duration, 0.5, DURATION_MAX)
    bounded_rate = _bounded("rate", rate, RATE_MIN, RATE_MAX)
    py_spy = py_spy_path()
    scratch = _scratch_dir(session_id)
    svg_path = scratch / f"flamegraph-{route}.svg"
    raw_path = scratch / f"flamegraph-{route}.raw"
    hotspot_path = scratch / f"hotspots-{route}.json"
    meta_path = scratch / f"driver-{route}.json"
    env = _child_env()
    _run_py_spy(
        py_spy, svg_path, "flamegraph", route, bounded_duration, bounded_rate, meta_path, env
    )
    _run_py_spy(py_spy, raw_path, "raw", route, bounded_duration, bounded_rate, meta_path, env)
    if not meta_path.is_file():
        raise RuntimeError("representative SCF driver produced no metadata (sampling incomplete)")
    meta = json.loads(meta_path.read_text())
    parsed = parse_raw(raw_path)
    hotspot_path.write_text(json.dumps(summarize(parsed, top=HOTSPOT_TOP), indent=1))
    return {
        "route": route,
        "sampling": {
            "py_spy": str(py_spy),
            "py_spy_version": PY_SPY_VERSION,
            "native": True,
            "rate_hz": bounded_rate,
            "rate_max_hz": RATE_MAX,
            "duration_s": bounded_duration,
            "duration_max_s": DURATION_MAX,
            "runs": 2,
            "target": "representative_scf_subprocess",
            "scratch": str(scratch),
        },
        "representative_scf": meta,
        "hotspots": summarize(parsed, top=HOTSPOT_INLINE_TOP),
        "hotspots_inline_top": HOTSPOT_INLINE_TOP,
        "paths": {
            "svg": str(svg_path),
            "raw": str(raw_path),
            "hotspots": str(hotspot_path),
            "driver": str(meta_path),
        },
    }
