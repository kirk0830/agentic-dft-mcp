"""三配置独立子进程测量矩阵（16a-7-T6）+ MPI 轨配置（16a-7-M4）。

关键约束：``OPENBLAS_NUM_THREADS`` 必须在 numpy import 前设、FFTW planner 是**进程级全局**
（``Session(n_threads=k)`` 一次配置）。故每个 (负载, 配置) 组合在**独立子进程**里跑两路径，
env 由父进程经 ``subprocess`` 传入。

threads 轨配置（T6，原样保留）：
  ① ``serial``  全串行 BLAS=1 + FFTW=1（隔离驻留/FFTW-vs-pocketfft/消冗余 FFT 收益）
  ② ``matched`` BLAS=12 + FFTW=1（与 oracle 同 BLAS 线程）
  ③ ``fftw2..fftw12`` BLAS=12 + FFTW 线程扫描（含与 BLAS 过订阅对照）

MPI 轨配置（M4，ADR-0041 D8，``Session(backend="mpi", n_ranks=P, env=...)``）：
  ``mpi_p1`` / ``mpi_p2`` / ``mpi_p4``：P×BLAS×FFTW ≤ 12（P=1/2/4，每 rank BLAS 12/6/3、FFTW 1）。
  per-rank 配额经 ``env`` 注入 server 子进程（facade 把 ``env`` 透传给 ``mpirun`` 的进程环境）。

用法（父进程）：
    python tools/benchmark/matrix.py --mode run-matrix --reps 3 \\
        --out /tmp/adm-benchmark-t6/records.jsonl
    python tools/benchmark/matrix.py --mode run-matrix --reps 3 --configs mpi_p1,mpi_p2,mpi_p4 \\
        --out /tmp/adm-benchmark-m4/records.jsonl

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

#: 配置表：blas = OPENBLAS 线程数（MPI 轨为**每 rank**），fft = Session(n_threads) / FFTW 线程数，
#: ranks = MPI rank 数（缺省 ⇒ threads 轨）。``P×blas×fft ≤ 12`` 是核数配额（ADR-0041 D5/D8）。
CONFIGS: dict[str, dict] = {
    "serial": {"blas": 1, "fft": 1, "note": "全串行：BLAS=1 + FFTW=1"},
    "matched": {"blas": 12, "fft": 1, "note": "matched：BLAS=12 + FFTW=1"},
    "fftw2": {"blas": 12, "fft": 2, "note": "FFTW=2 + BLAS=12"},
    "fftw4": {"blas": 12, "fft": 4, "note": "FFTW=4 + BLAS=12"},
    "fftw6": {"blas": 12, "fft": 6, "note": "FFTW=6 + BLAS=12"},
    "fftw12": {"blas": 12, "fft": 12, "note": "FFTW=12 + BLAS=12（过订阅对照）"},
    "mpi_p1": {"ranks": 1, "blas": 12, "fft": 1, "note": "MPI P=1（1×BLAS12×FFTW1）"},
    "mpi_p2": {"ranks": 2, "blas": 6, "fft": 1, "note": "MPI P=2（2×BLAS6×FFTW1）"},
    "mpi_p4": {"ranks": 4, "blas": 3, "fft": 1, "note": "MPI P=4（4×BLAS3×FFTW1）"},
}

DEFAULT_CONFIG_ORDER = ("serial", "matched", "fftw2", "fftw4", "fftw6", "fftw12")
#: MPI 轨配置序（M4；与 threads 轨分开跑，threads 基线原样保留对照）。
MPI_CONFIG_ORDER = ("mpi_p1", "mpi_p2", "mpi_p4")

#: 紧容差主门（ADR-0041 D8）：判据不放宽，只把 SCF 容差收紧到 1e-12 并提高迭代上限。
TIGHT_TOL = 1e-12
TIGHT_MAX_ITER = 400


def _child_env(config: dict) -> dict:
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{PYTHON_DIR}:{REPO_ROOT}"
    env["PYTHONHASHSEED"] = "0"
    threads = str(int(config["blas"]))
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        env[key] = threads
    return env


def rank_env(config: dict) -> dict[str, str] | None:
    """MPI 轨的 per-rank 配额（经 ``MpiSession(env=...)`` 注入 server 子进程）；threads 轨无。"""
    if config.get("ranks") is None:
        return None
    threads = str(int(config["blas"]))
    return {key: threads for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")}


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


def tight_kwargs(spec: dict) -> dict:
    """把该负载的 SCF 容差收紧到主门口径（``max_iter`` 一并提高，否则 1e-12 会撞迭代上限）。"""
    kwargs = dict(spec["scf_kwargs"])
    kwargs.update(tol_drho=TIGHT_TOL, tol_energy=TIGHT_TOL, max_iter=TIGHT_MAX_ITER)
    return kwargs


def run_tight_gate(case_name: str, config_name: str, spec: dict, config: dict) -> dict:
    """紧 tol 正确性主门：一次 oracle + 一次驻留，判据仍是 ``compare(atol=1e-8)``（不放宽）。

    与计时口径**分开**（计时用 cases 的标准容差）：这里只问"两路径在紧容差下是否收敛到同一处"。
    MPI 轨的驻留跑法/配额与计时时完全相同，故门同时验证了 harness 的 lane 分派。
    """
    from tools.benchmark import timing

    meta = CONFIGS[config_name]
    kwargs = tight_kwargs(spec)
    oracle_summary, oracle_result = timing.run_oracle(spec["data"], kwargs)
    reference_summary, reference_result = timing.run_reference(
        config, kwargs, int(meta["fft"]), ranks=meta.get("ranks"), env=rank_env(meta)
    )
    return {
        "case": case_name,
        "config": config_name,
        "tolerance": {"tol_drho": TIGHT_TOL, "tol_energy": TIGHT_TOL, "max_iter": TIGHT_MAX_ITER},
        "correctness": timing.compare(oracle_result, reference_result),
        "l2": timing.density_l2(oracle_result, reference_result),
        "iterations": [int(oracle_summary["iterations"]), int(reference_summary["iterations"])],
        "converged": [bool(oracle_summary["converged"]), bool(reference_summary["converged"])],
        "wall_seconds": [
            float(oracle_summary["wall_seconds"]),
            float(reference_summary["wall_seconds"]),
        ],
    }


def run_config(case_name: str, config_name: str, reps: int) -> dict:
    """在子进程内跑一个 (负载, 配置)：warm-up 1 + ``reps`` 次两路径 + 正确性门 + 微基准。

    ``config`` 带 ``ranks`` ⇒ 驻留路径走 MPI 轨（``Session(backend="mpi", ...)``），并额外跑紧 tol
    主门；threads 轨（T6 原样）不跑紧门、不加字段。
    """
    from adm.scf.input import prepare_input
    from tools.benchmark import cases, timing

    import numpy as np

    spec = cases.get(case_name)
    if config_name not in CONFIGS:
        raise KeyError(f"未知配置 {config_name!r}；可选：{sorted(CONFIGS)}")
    config_meta = CONFIGS[config_name]
    n_threads = int(config_meta["fft"])
    ranks = config_meta.get("ranks")
    per_rank_env = rank_env(config_meta)
    data = spec["data"]
    scf_kwargs = spec["scf_kwargs"]
    config = prepare_input(data)
    patched = timing.install()

    # warm-up（各自 1 次，不计入统计）
    timing.run_oracle(data, scf_kwargs)
    timing.run_reference(config, scf_kwargs, n_threads, ranks=ranks, env=per_rank_env)

    oracle_runs: list[dict] = []
    reference_runs: list[dict] = []
    oracle_result: dict = {}
    reference_result: dict = {}
    for _ in range(int(reps)):
        oracle_summary, oracle_result = timing.run_oracle(data, scf_kwargs)
        reference_summary, reference_result = timing.run_reference(
            config, scf_kwargs, n_threads, ranks=ranks, env=per_rank_env
        )
        oracle_runs.append(oracle_summary)
        reference_runs.append(reference_summary)

    correctness = timing.compare(oracle_result, reference_result)
    kernel = timing.measure_fft_kernel(config, n_threads, ranks=ranks, env=per_rank_env)
    reuse = (
        timing.run_multistep(config, scf_kwargs, n_threads, 3, ranks=ranks, env=per_rank_env)
        if spec.get("reuse")
        else None
    )
    summary_oracle = _summarize_path(oracle_runs)
    summary_reference = _summarize_path(reference_runs)
    record = {
        "case": case_name,
        "config": config_name,
        "backend": "mpi" if ranks is not None else "threads",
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
        "l2": timing.density_l2(oracle_result, reference_result),
        "fft_kernel": kernel,
        "reuse": reuse,
        "mem_peak_mib": timing.mem_peak_mib(),
    }
    if ranks is not None:
        record["ranks"] = int(ranks)
        record["rank_env"] = dict(per_rank_env or {})
        record["tight_gate"] = run_tight_gate(case_name, config_name, spec, config)
    return record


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
    parser = argparse.ArgumentParser(description="16a-7 benchmark 矩阵（T6 threads + M4 MPI）")
    parser.add_argument("--mode", choices=("run-config", "run-gate", "run-matrix"), required=True)
    parser.add_argument("--case", help="run-config / run-gate：负载名")
    parser.add_argument("--config", help="run-config / run-gate：配置名")
    parser.add_argument("--reps", type=int, default=3, help="计时重复次数（中位数/极差）")
    parser.add_argument(
        "--cases",
        default=None,
        help="run-matrix：逗号分隔负载序（缺省 = cases.DEFAULT_CASE_ORDER）",
    )
    parser.add_argument(
        "--configs",
        default=None,
        help="run-matrix：逗号分隔配置序（缺省 = serial,matched,fftw2,fftw4,fftw6,fftw12；"
        "MPI 轨用 mpi_p1,mpi_p2,mpi_p4）",
    )
    parser.add_argument("--out", required=True, help="JSONL 输出路径")
    args = parser.parse_args(argv)

    if args.mode in ("run-config", "run-gate"):
        if not args.case or not args.config:
            parser.error(f"{args.mode} 需要 --case 与 --config")
        if args.mode == "run-config":
            record = run_config(args.case, args.config, args.reps)
        else:
            from adm.scf.input import prepare_input
            from tools.benchmark import cases

            spec = cases.get(args.case)
            record = run_tight_gate(args.case, args.config, spec, prepare_input(spec["data"]))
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
