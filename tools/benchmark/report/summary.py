"""报告数据层：相位分组常量、相位求和、记录加载、环境元数据、派生汇总（16a-7-T6）。"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]

#: 顶层相位分组（互不重叠；嵌套子相位归 ``SUB_LABELS``）。label 带路径前缀 ``py:`` / ``res:``。
PY_GROUPS: dict[str, list[str]] = {
    "setup": [
        "setup:prepare_input",
        "setup:read_upf",
        "setup:_setup_geometry",
        "setup:_setup_kpoints",
        "setup:_setup_k_bases",
        "setup:_setup_kb_data",
        "setup:_setup_ewald",
        "setup:_setup_initial_rho",
        "setup:_setup_core_density",
        "setup:_check_occupied_bands",
        "setup:_calc_number_of_bands",
    ],
    "potential": ["potential:hartree", "potential:xc", "potential:assemble"],
    "eigensolve": ["eigensolve:total"],
    "occupation": ["occupation:total"],
    "density": ["density:total"],
    "energy": ["energy:total"],
    "convergence": ["convergence:drho", "convergence:mixing"],
    "forces": ["forces:total"],
}
RES_GROUPS: dict[str, list[str]] = {
    "setup": ["stage:total"],
    "potential": ["potential:staging", "potential:assembly"],
    "eigensolve": ["eigensolve:total"],
    "occupation": ["occupation:total"],
    "density": ["density:total"],
    "energy": ["energy:total"],
    "convergence": ["convergence:drho", "convergence:check", "convergence:mixing"],
    "forces": ["forces:total"],
}
PY_SUBS: dict[str, list[str]] = {
    "hpsi": ["sub:hpsi"],
    "hpsi_potential": ["sub:hpsi_potential"],
    "hpsi_kinetic": ["sub:hpsi_kinetic"],
    "rayleigh_ritz": ["sub:rayleigh_ritz"],
    "davidson": ["sub:davidson"],
    "calc_rho_from_wfc": ["sub:calc_rho_from_wfc"],
    "fft_G_to_R": ["sub:fft_G_to_R"],
    "fft_R_to_G": ["sub:fft_R_to_G"],
}
RES_SUBS: dict[str, list[str]] = {
    "hpsi": ["sub:hpsi"],
    "eigensolve": ["sub:eigensolve"],
    "rayleigh_ritz": ["sub:rayleigh_ritz"],
    "rho_from_wfc": ["sub:rho_from_wfc"],
    "fft_G_to_R": ["sub:fft_G_to_R"],
    "fft_R_to_G": ["sub:fft_R_to_G"],
}


def seconds(phases: dict, labels: list[str], prefix: str) -> float:
    return float(sum(phases.get(prefix + label, {}).get("seconds", 0.0) for label in labels))


def calls(phases: dict, labels: list[str], prefix: str) -> int:
    return int(sum(phases.get(prefix + label, {}).get("calls", 0) for label in labels))


def median(values: list[float]) -> float:
    ordered = sorted(float(value) for value in values)
    return ordered[len(ordered) // 2]


def load_records(path: Path) -> list[dict]:
    files = sorted(path.glob("*.jsonl")) if path.is_dir() else [path]
    records = []
    for file in files:
        for line in file.read_text(encoding="utf-8").splitlines():
            if line.strip():
                records.append(json.loads(line))
    return records


def add_derived(record: dict) -> None:
    for path, prefix, groups, subs in (
        ("oracle", "py:", PY_GROUPS, PY_SUBS),
        ("resident", "res:", RES_GROUPS, RES_SUBS),
    ):
        phases = record[path]["phases"]
        record[path]["groups"] = {
            name: seconds(phases, labels, prefix) for name, labels in groups.items()
        }
        record[path]["group_calls"] = {
            name: calls(phases, labels, prefix) for name, labels in groups.items()
        }
        record[path]["subs"] = {
            name: {
                "seconds": seconds(phases, labels, prefix),
                "calls": calls(phases, labels, prefix),
                "ms_per_call": (
                    1e3 * seconds(phases, labels, prefix) / calls(phases, labels, prefix)
                    if calls(phases, labels, prefix)
                    else 0.0
                ),
            }
            for name, labels in subs.items()
        }
        record[path]["iterations_median"] = median(record[path]["iterations"])


def record_lookup(summary: dict, case: str, config: str) -> dict | None:
    for record in summary["records"]:
        if record["case"] == case and record["config"] == config:
            return record
    return None


def _git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
        ).strip()
    except Exception:  # noqa: BLE001 - 环境元数据缺失不应中断报告
        return "unknown"


def _linked_lines(pattern: str) -> list[str]:
    try:
        import abk

        core = Path(abk.__file__).parent
        library = next(core.glob("_core*.so"))
        output = subprocess.check_output(["ldd", str(library)], text=True)
        return [line.strip() for line in output.splitlines() if pattern in line]
    except Exception:  # noqa: BLE001
        return []


def _library_path(line: str) -> str:
    return line.split("=>")[-1].split("(")[0].strip()


def _blas_version() -> str:
    try:
        import numpy as np

        dependencies = np.show_config(mode="dicts").get("Build Dependencies", {}).get("blas", {})
        label = f"{dependencies.get('name', 'unknown')} {dependencies.get('version', 'unknown')}"
    except Exception:  # noqa: BLE001
        label = "unknown"
    linked = [_library_path(line) for line in _linked_lines("openblas")]
    return f"{label} ({', '.join(linked)})" if linked else label


def _fftw_version() -> str:
    linked = [_library_path(line) for line in _linked_lines("fftw")]
    return ", ".join(linked) if linked else "unknown"


def build_environment(records: list[dict]) -> dict:
    import numpy as np

    timestamps = sorted(record["timestamp"] for record in records)
    total_bytes = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    return {
        "date_range": [timestamps[0], timestamps[-1]] if timestamps else [],
        "host": platform.node(),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "memory_gib": round(total_bytes / 1024**3, 1),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "blas": _blas_version(),
        "fftw": _fftw_version(),
        "git_sha": _git_sha(),
        "repo": str(REPO_ROOT),
    }


def build_summary(records: list[dict]) -> dict:
    for record in records:
        add_derived(record)
    cases: list[str] = []
    configs: list[str] = []
    for record in records:
        if record["case"] not in cases:
            cases.append(record["case"])
        if record["config"] not in configs:
            configs.append(record["config"])
    correctness: dict[str, Any] = {}
    for case in cases:
        worst = max(
            (record["correctness"]["worst"] for record in records if record["case"] == case),
            default=None,
        )
        passing = all(
            record["correctness"]["pass"] for record in records if record["case"] == case
        )
        correctness[case] = {"worst": worst, "pass": passing}
    return {
        "environment": build_environment(records),
        "cases": cases,
        "configs": configs,
        "correctness": correctness,
        "records": records,
    }
