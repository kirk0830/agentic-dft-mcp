"""三配置独立子进程测量矩阵（16a-7-T6）。

关键约束：``OPENBLAS_NUM_THREADS`` 必须在 numpy import 前设、FFTW planner 是**进程级全局**
（``Session(n_threads=k)`` 一次配置）。故每个 (负载, 配置) 组合在**独立子进程**里跑两路径，
env 由父进程经 ``subprocess`` 传入。

配置：
  ① ``serial``  全串行 BLAS=1 + FFTW=1（隔离驻留/FFTW-vs-pocketfft/消冗余 FFT 收益）
  ② ``matched`` BLAS=12 + FFTW=1（与 oracle 同 BLAS 线程）
  ③ ``fftw2..fftw12`` BLAS=12 + FFTW 线程扫描（含与 BLAS 过订阅对照）

用法（父进程）：
    python tools/benchmark/matrix.py --mode run-matrix --reps 3 \\
        --out /tmp/abk-benchmark-t6/records.jsonl

子进程入口（由父进程自动调用）：
    python tools/benchmark/matrix.py --mode run-config --case A_Gamma --config serial ...
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
PYTHON_DIR = REPO_ROOT / "python"
for _path in (str(REPO_ROOT), str(PYTHON_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

#: 配置表：blas = OPENBLAS 线程数，fft = Session(n_threads) / FFTW 线程数。
CONFIGS: dict[str, dict] = {
    "serial": {"blas": 1, "fft": 1, "note": "全串行：BLAS=1 + FFTW=1"},
    "matched": {"blas": 12, "fft": 1, "note": "matched：BLAS=12 + FFTW=1"},
    "fftw2": {"blas": 12, "fft": 2, "note": "FFTW=2 + BLAS=12"},
    "fftw4": {"blas": 12, "fft": 4, "note": "FFTW=4 + BLAS=12"},
    "fftw6": {"blas": 12, "fft": 6, "note": "FFTW=6 + BLAS=12"},
    "fftw12": {"blas": 12, "fft": 12, "note": "FFTW=12 + BLAS=12（过订阅对照）"},
}

DEFAULT_CONFIG_ORDER = ("serial", "matched", "fftw2", "fftw4", "fftw6", "fftw12")


def _child_env(config: dict) -> dict:
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{PYTHON_DIR}:{REPO_ROOT}"
    env["PYTHONHASHSEED"] = "0"
    threads = str(int(config["blas"]))
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        env[key] = threads
    return env


def _median_index(runs: list[dict]) -> int:
    order = sorted(range(len(runs)), key=lambda index: runs[index]["wall_seconds"])
    return order[len(order) // 2]


def _summarize_path(runs: list[dict]) -> dict:
    walls = sorted(float(run["wall_seconds"]) for run in runs)
    chosen = runs[_median_index(runs)]
    return {
        "wall_median": walls[len(walls) // 2],
        "wall_min": walls[0],
        "wall_max": walls[-1],
        "iterations": [int(run["iterations"]) for run in runs],
        "converged": [bool(run["converged"]) for run in runs],
        "energy": float(chosen["energy"]),
        "mem_peak_mib": float(runs[-1]["mem_peak_mib"]),
        "session_init_seconds": float(chosen.get("session_init_seconds", 0.0)),
        "phases": chosen["phases"],
    }


def run_config(case_name: str, config_name: str, reps: int) -> dict:
    """在子进程内跑一个 (负载, 配置)：warm-up 1 + ``reps`` 次两路径 + 正确性门 + 微基准。"""
    from abk.scf.input import prepare_input
    from tools.benchmark import cases, timing

    import numpy as np

    spec = cases.get(case_name)
    if config_name not in CONFIGS:
        raise KeyError(f"未知配置 {config_name!r}；可选：{sorted(CONFIGS)}")
    config_meta = CONFIGS[config_name]
    n_threads = int(config_meta["fft"])
    data = spec["data"]
    scf_kwargs = spec["scf_kwargs"]
    config = prepare_input(data)
    patched = timing.install()

    # warm-up（各自 1 次，不计入统计）
    timing.run_oracle(data, scf_kwargs)
    timing.run_reference(config, scf_kwargs, n_threads)

    oracle_runs: list[dict] = []
    reference_runs: list[dict] = []
    oracle_result: dict = {}
    reference_result: dict = {}
    for _ in range(int(reps)):
        oracle_summary, oracle_result = timing.run_oracle(data, scf_kwargs)
        reference_summary, reference_result = timing.run_reference(config, scf_kwargs, n_threads)
        oracle_runs.append(oracle_summary)
        reference_runs.append(reference_summary)

    correctness = timing.compare(oracle_result, reference_result)
    kernel = timing.measure_fft_kernel(config, n_threads)
    reuse = timing.run_multistep(config, scf_kwargs, n_threads, 3) if spec.get("reuse") else None
    summary_oracle = _summarize_path(oracle_runs)
    summary_reference = _summarize_path(reference_runs)
    return {
        "case": case_name,
        "config": config_name,
        "blas_threads": int(config_meta["blas"]),
        "fft_threads": n_threads,
        "reps": int(reps),
        "patched_symbols": patched,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "system": {
            "nk": int(oracle_result["kpoints"]["nk"]),
            "npt": int(oracle_result["pws"]["npt"]),
            "ng": int(oracle_result["pws"]["ng"]),
            "natom": int(np.asarray(oracle_result["forces"]).shape[0]),
        },
        "oracle": summary_oracle,
        "resident": summary_reference,
        "speedup": (
            summary_oracle["wall_median"] / summary_reference["wall_median"]
            if summary_reference["wall_median"]
            else None
        ),
        "correctness": correctness,
        "fft_kernel": kernel,
        "reuse": reuse,
        "mem_peak_mib": timing.mem_peak_mib(),
    }


def run_matrix(
    case_order: list[str], config_order: list[str], reps: int, out_path: Path
) -> int:
    """父进程：逐 (负载, 配置) 起独立子进程，JSONL 追加，失败不丢弃已得结果。"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("")
    script = Path(__file__).resolve()
    failures: list[dict] = []
    total = len(case_order) * len(config_order)
    index = 0
    for case_name in case_order:
        for config_name in config_order:
            index += 1
            command = [
                sys.executable,
                str(script),
                "--mode",
                "run-config",
                "--case",
                case_name,
                "--config",
                config_name,
                "--reps",
                str(int(reps)),
                "--out",
                str(out_path),
            ]
            start = time.perf_counter()
            print(f"[{index}/{total}] {case_name} / {config_name} ...", flush=True)
            process = subprocess.run(
                command,
                env=_child_env(CONFIGS[config_name]),
                capture_output=True,
                text=True,
            )
            elapsed = time.perf_counter() - start
            if process.returncode != 0:
                failures.append(
                    {
                        "case": case_name,
                        "config": config_name,
                        "returncode": int(process.returncode),
                        "stderr_tail": process.stderr[-2000:],
                    }
                )
                print(f"  FAILED rc={process.returncode} ({elapsed:.1f}s)", flush=True)
                print(process.stderr[-2000:], flush=True)
            else:
                print(f"  done {elapsed:.1f}s", flush=True)
    if failures:
        print(f"{len(failures)} 个组合失败：{failures}", flush=True)
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="16a-7-T6 benchmark 矩阵")
    parser.add_argument("--mode", choices=("run-config", "run-matrix"), required=True)
    parser.add_argument("--case", help="run-config：负载名")
    parser.add_argument("--config", help="run-config：配置名")
    parser.add_argument("--reps", type=int, default=3, help="计时重复次数（中位数/极差）")
    parser.add_argument(
        "--cases",
        default=None,
        help="run-matrix：逗号分隔负载序（缺省 = cases.DEFAULT_CASE_ORDER）",
    )
    parser.add_argument(
        "--configs",
        default=None,
        help="run-matrix：逗号分隔配置序（缺省 = serial,matched,fftw2,fftw4,fftw6,fftw12）",
    )
    parser.add_argument("--out", required=True, help="JSONL 输出路径")
    args = parser.parse_args(argv)

    if args.mode == "run-config":
        if not args.case or not args.config:
            parser.error("run-config 需要 --case 与 --config")
        record = run_config(args.case, args.config, args.reps)
        line = json.dumps(record, sort_keys=True)
        with Path(args.out).open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
        print(line, flush=True)
        return 0

    from tools.benchmark import cases

    case_order = (
        [item for item in args.cases.split(",") if item]
        if args.cases
        else list(cases.DEFAULT_CASE_ORDER)
    )
    config_order = (
        [item for item in args.configs.split(",") if item]
        if args.configs
        else list(DEFAULT_CONFIG_ORDER)
    )
    return run_matrix(case_order, config_order, args.reps, Path(args.out))


if __name__ == "__main__":
    raise SystemExit(main())
