"""Stage M M4 报告的**来源与配置**两节：环境元数据、复现命令、配置矩阵、负载定义。

从 :mod:`tools.benchmark.mpi_sections` **机械拆出**（ADR-0028 500 代码行门）：只做"记录 → GFM 表"
的渲染，格式化原语（``table`` / ``num`` / ``ordered_values`` / ``LANE_LABELS``）与其余小节仍在
``mpi_sections``，故本模块单向依赖它（无循环导入），由 :mod:`tools.benchmark.mpi_report` 组装。
环境元数据复用 T6 的 :func:`tools.benchmark.report.summary.build_environment`（同一口径）。
"""

from __future__ import annotations

from tools.benchmark import cases as case_defs
from tools.benchmark.mpi_sections import LANE_LABELS, num, ordered_values, table
from tools.benchmark.report.summary import build_environment


def environment_lines(records: list[dict]) -> list[str]:
    env = build_environment(records)
    timestamps = env["date_range"]
    rows = [
        ["测量时间", " ~ ".join(timestamps) if timestamps else "n/a"],
        ["主机 / 平台", f"{env['host']} / {env['platform']}"],
        ["CPU / 内存", f"{env['cpu_count']} 核 / {env['memory_gib']} GiB"],
        ["Python / numpy", f"{env['python']} / {env['numpy']}"],
        ["BLAS", env["blas"]],
        ["FFTW", env["fftw"]],
        ["git sha", f"`{env['git_sha']}`"],
        ["仓库", env["repo"]],
        ["MPI 实现", "Open MPI 4.1.6（`~/data/micromamba/envs/adm-deps` conda env 前缀；`OPAL_PREFIX` 必须导出）"],
    ]
    return ["## 环境与可复现性", ""] + table(["项", "值"], rows) + [""]


def reproduce_lines(records: list[dict], name: str) -> list[str]:
    """逐字复现：矩阵 / P=1 钉门（逐负载）/ 通信 microbench（逐负载 × ranks）/ 报告生成。"""
    configs = ",".join(ordered_values(records, "config"))
    cases = ordered_values(records, "case")
    lines = [
        "复现命令（仓库根；先导出依赖伪根，否则 server 会在 READY 前挂死）：",
        "```bash",
        "P=~/data/micromamba/envs/adm-deps",
        "export PATH=$P/bin:$PATH "
        "LD_LIBRARY_PATH=$P/lib/x86_64-linux-gnu:$P/lib/x86_64-linux-gnu/openblas-pthread "
        "OPAL_PREFIX=$P",
        "# 计时 + 正确性门（每 (负载, 配置) 独立子进程串行；warm-up 1 + 计时 3 次取中位数）",
        f"python tools/benchmark/matrix.py --mode run-matrix --reps 3 --cases {','.join(cases)} \\",
        f"    --configs {configs} --out /tmp/adm-benchmark-m4/records.jsonl",
        "# P=1 逐位钉门（每负载一份，追加到同一 JSONL）",
    ]
    for case in cases:
        lines += [
            f"python -m tools.benchmark.mpi_measure --mode p1-pin --case {case} \\",
            "    --out /tmp/adm-benchmark-m4/p1_pin.jsonl",
        ]
    lines.append("# 通信成本 microbench（每负载 × ranks 1,2,4，追加到同一 JSONL）")
    for case in cases:
        lines += [
            f"python -m tools.benchmark.mpi_measure --mode comm --case {case} --ranks 1,2,4 \\",
            "    --out /tmp/adm-benchmark-m4/comm.jsonl",
        ]
    lines += [
        "# 报告",
        "python -m tools.benchmark.mpi_report --records /tmp/adm-benchmark-m4/records.jsonl \\",
        "    --comm /tmp/adm-benchmark-m4/comm.jsonl --pin /tmp/adm-benchmark-m4/p1_pin.jsonl \\",
        f"    --outdir .qoder/benchmarks --name {name}",
        "```",
        "线程配额：MPI 轨每 rank 的 `OPENBLAS_NUM_THREADS`/`OMP_NUM_THREADS` 经 "
        "`MpiSession(env=...)` 注入 server 子进程，P×BLAS×FFTW ≤ 12（核数）；threads 轨沿用 T6 "
        "口径（`Session(n_threads=...)` 设进程级 FFTW planner，BLAS 线程由父进程 env 给）。",
        "",
    ]
    return lines


def config_lines(records: list[dict]) -> list[str]:
    rows = []
    for config in ordered_values(records, "config"):
        sample = next(record for record in records if record["config"] == config)
        rows.append(
            [
                f"`{config}`",
                str(sample.get("ranks", "—")),
                str(sample["blas_threads"]),
                str(sample["fft_threads"]),
                LANE_LABELS.get(config, ""),
            ]
        )
    return ["## 配置矩阵（P×BLAS×FFTW ≤ 12 核配额）", ""] + table(
        ["配置", "ranks", "BLAS/rank", "FFTW/rank", "说明"], rows
    ) + [""]


def case_lines(records: list[dict]) -> list[str]:
    """负载定义表（`cases.py` 只读消费：体系 / k 网格 / 截断 / 原子数 / 收敛门）。"""
    rows = []
    for name in ordered_values(records, "case"):
        spec = case_defs.get(name)
        data, kwargs = spec["data"], spec["scf_kwargs"]
        symbols = data["atoms"]["symbols"]
        formula = "+".join(f"{symbol}×{symbols.count(symbol)}" for symbol in dict.fromkeys(symbols))
        rows.append(
            [
                f"`{name}`",
                formula,
                "x".join(str(k) for k in data["kmesh"]),
                num(data["cutoff"], 1),
                str(len(symbols)),
                f"{kwargs['tol_drho']:.0e} / {kwargs['tol_energy']:.0e}",
                spec.get("note", ""),
            ]
        )
    return ["## 负载定义（`tools/benchmark/cases.py` 只读消费）", ""] + table(
        ["负载", "体系", "k 网格", "截断 Ha", "原子数", "tol_drho / tol_energy", "说明"], rows
    ) + [""]
