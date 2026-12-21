"""wave-23/B11 基准入口：mapping 方向微基准 + AO 路线 act 级基准（bench-only）。

父进程按 OMP 档逐档 spawn 子进程（脚本内 subprocess env 注入三键线程配额，**不** export 到全局）；
子进程跑 ``b11_mapping``/``b11_routes`` 并回写 JSON，父进程合并环境元数据后写出原始 JSON
（约定仓外长期存档 ``~/data/adm-bench-pp/b11-*-2026-12-21.json``）。

用法（在 abk-py 环境、仓库根）：

    python -m tools.benchmark.b11_bench --mode mapping --omp 1,4 \\
        --out ~/data/adm-bench-pp/b11-mapping-2026-12-21.json
    python -m tools.benchmark.b11_bench --mode routes --omp 1,4 --repeats 5 \\
        --out ~/data/adm-bench-pp/b11-routes-2026-12-21.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
H_UPF_PATH = REPO_ROOT / "tests" / "data" / "H.LDA.UPF"
THREAD_KEYS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
DEFAULT_SYSTEMS = "smooth,real_h"


def environment_record(thread_level: int | None) -> dict:
    """钉死环境元数据（时间/主机/CPU/负载/版本/HEAD/UPF sha256/线程档）。"""
    cpu_model = "unknown"
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.lower().startswith("model name"):
                cpu_model = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    head = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
    branch = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "--abbrev-ref", "HEAD"],
        capture_output=True, text=True,
    ).stdout.strip()
    scipy_version = "unknown"
    try:
        import scipy  # noqa: PLC0415

        scipy_version = scipy.__version__
    except Exception:
        pass
    upf = {
        "path": str(H_UPF_PATH),
        "sha256": hashlib.sha256(H_UPF_PATH.read_bytes()).hexdigest(),
        "size_bytes": H_UPF_PATH.stat().st_size,
    }
    return {
        "timestamp_local": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "hostname": platform.node(),
        "cpu_model": cpu_model,
        "cpu_count": os.cpu_count(),
        "loadavg_1_5_15": list(os.getloadavg()) if hasattr(os, "getloadavg") else None,
        "platform": platform.platform(),
        "git_commit": head,
        "git_branch": branch,
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "scipy": scipy_version,
        "omp_threads": None if thread_level is None else int(thread_level),
        "thread_env": {key: os.environ.get(key) for key in THREAD_KEYS},
        "upf": upf,
    }


def config_record(arguments: argparse.Namespace) -> dict:
    return {
        "mode": arguments.mode,
        "thread_levels": [int(v) for v in arguments.omp.split(",") if v.strip()],
        "repeats": int(arguments.repeats),
        "systems": [s.strip() for s in arguments.systems.split(",") if s.strip()],
        "domain_split": not bool(arguments.no_domain_split),
        "geometry": {"cell_diag_bohr": 14.0, "n_atoms": 2, "positions_bohr": [
            [4.0, 7.0, 7.0], [5.3, 7.4, 6.8]
        ]},
        "ecutrho_factor": 4.0,
        "n_bands": 2,
        "smearing_sigma_ha": 1e-3,
        "psi_seed": "N/A (density-matrix AO pipeline; SCF init from kinetic eigenpair)",
        "cutoff_sweeps_hartree": {
            "smooth": [6.0, 12.0, 24.0, 54.0],
            "real_h": [6.0, 12.0, 24.0, 48.0, 96.0],
        },
        "sphere_orders_fixed": {"smooth": [104, 101], "real_h": [186, 131]},
        "sphere_order_sweep": [[40, 23], [40, 25], [40, 27], [62, 41], [62, 59], [104, 101]],
        "setup_chain": (
            "basis write/read (gaussian s-only rcut 6) -> read_upf/smooth pp -> "
            "run_potential_loop (two-center S/T table, neighbors, gaunt, orbital grid "
            "values, SCF to tol_drho 1e-10, v_total_grid Hartree) -> pairs -> "
            "SphericalGridCache prewarm -> calc_orbital_grid_values -> PW canonical oracle"
        ),
    }


def run_worker(arguments: argparse.Namespace) -> dict:
    from tools.benchmark.b11_mapping import run_mapping_bench  # noqa: PLC0415
    from tools.benchmark.b11_routes import run_routes_bench  # noqa: PLC0415

    payload: dict[str, object] = {}
    if arguments.mode in ("mapping", "all"):
        payload["mapping"] = run_mapping_bench(repeats=int(arguments.repeats))
    if arguments.mode in ("routes", "all"):
        payload["routes"] = run_routes_bench(
            {
                "repeats": int(arguments.repeats),
                "systems": [s.strip() for s in arguments.systems.split(",") if s.strip()],
                "domain_split": not bool(arguments.no_domain_split),
            }
        )
    return payload


def _spawn_child(
    thread_level: int, arguments: argparse.Namespace, scratch_folder: Path
) -> dict:
    output_path = scratch_folder / f"b11-omp{thread_level}.json"
    command = [
        sys.executable, "-m", "tools.benchmark.b11_bench",
        "--worker", "--mode", arguments.mode, "--omp", str(thread_level),
        "--repeats", str(arguments.repeats),
        "--systems", arguments.systems, "--out", str(output_path),
    ]
    if arguments.no_domain_split:
        command.append("--no-domain-split")
    env = dict(os.environ)
    for key in THREAD_KEYS:
        env[key] = str(thread_level)
    python_path = [str(REPO_ROOT / "python"), str(REPO_ROOT)]
    if env.get("PYTHONPATH"):
        python_path.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(python_path)
    result = subprocess.run(command, env=env, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"B11 worker omp={thread_level} failed rc={result.returncode}: "
            f"{result.stderr[-2000:]}"
        )
    return json.loads(output_path.read_text())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("mapping", "routes", "all"), default="all")
    parser.add_argument("--omp", default="1", help="comma separated OMP levels")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--systems", default=DEFAULT_SYSTEMS)
    parser.add_argument("--no-domain-split", action="store_true")
    parser.add_argument("--out", required=True)
    parser.add_argument("--worker", action="store_true")
    arguments = parser.parse_args(argv)
    if arguments.worker:
        thread_level = int(arguments.omp.split(",")[0]) if arguments.omp else 1
        environment = environment_record(thread_level)
        payload = run_worker(arguments)
        Path(arguments.out).write_text(
            json.dumps(
                {"environment": environment, "results": payload},
                indent=2,
                allow_nan=False,
                sort_keys=True,
            )
        )
        return 0
    thread_levels = [int(v) for v in arguments.omp.split(",") if v.strip()]
    aggregated: dict[str, object] = {
        "config": config_record(arguments),
        "environment_parent": environment_record(None),
        "runs": {},
        "bench_card": "wave-23/B11",
    }
    with tempfile.TemporaryDirectory(prefix="adm-b11-run-") as directory:
        scratch_folder = Path(directory)
        for level in thread_levels:
            child = _spawn_child(level, arguments, scratch_folder)
            aggregated["runs"][f"omp_{level}"] = {
                "environment": child["environment"],
                "results": child["results"],
            }
    out_path = Path(os.path.expanduser(arguments.out))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(aggregated, indent=2, allow_nan=False, sort_keys=True))
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
