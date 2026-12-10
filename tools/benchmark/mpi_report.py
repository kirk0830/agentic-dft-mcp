"""Stage M M4 报告汇总：matrix / comm / p1-pin 三份 JSONL → ``.qoder/benchmarks`` md + 精简 JSON。

只做**数据整形**，不重算任何物理量：所有数字都来自
:mod:`tools.benchmark.matrix`（耗时 / 正确性门 / L2 / 紧 tol 主门）与
:mod:`tools.benchmark.mpi_measure`（P=1 钉门 / 通信成本）。表格渲染在
:mod:`tools.benchmark.mpi_sections`（正确性门 / 头条 / 扩展 / 核 / 通信 / 复用 / caveat）与
:mod:`tools.benchmark.mpi_provenance`（环境 / 复现命令 / 配置 / 负载）；环境元数据复用 T6 的
:func:`tools.benchmark.report.summary.build_environment`（同一口径，避免两套说法）。

诚实纪律（ADR-0041 D8）：不预设加速及格线、不隐藏负收益、标准 tol 的 FAIL 原样列出、
单节点测量不外推。

用法::

    python -m tools.benchmark.mpi_report --records /tmp/adm-benchmark-m4/records.jsonl \\
        --comm /tmp/adm-benchmark-m4/comm.jsonl --pin /tmp/adm-benchmark-m4/p1_pin.jsonl \\
        --outdir .qoder/benchmarks --name stage-m-mpi-benchmark
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from tools.benchmark import mpi_provenance, mpi_sections, mpi_verdict
from tools.benchmark.report.summary import build_environment, load_records


def build_report(
    records: list[dict], comm: list[dict], pins: list[dict], name: str
) -> tuple[str, dict]:
    """md 与精简 JSON（环境 + 各门 + 记录本体）。"""
    lines: list[str] = [
        f"# Stage M M4：MPI 计算服务器实测（{name}）",
        "",
        "> 诚实口径：本文件只列**实测**数字。不预设加速及格线；负收益、FAIL、口径差异一律如实列出。"
        "被测负载均为 nspin=1 / lda_pz / 无对称 / 单节点。MPI 轨 = 纯 socket 客户端 + "
        "`mpirun -n P` 的 C++ SPMD 计算服务器（ADR-0041），不是同一进程内的线程。",
        "",
    ]
    lines += mpi_verdict.verdict_lines(records, comm)
    lines += mpi_provenance.environment_lines(records)
    lines += mpi_provenance.reproduce_lines(records, name)
    lines += mpi_provenance.config_lines(records)
    lines += mpi_provenance.case_lines(records)
    lines += mpi_sections.tight_gate_lines(records)
    lines += mpi_sections.standard_gate_lines(records)
    lines += mpi_sections.p1_lines(pins, records)
    lines += mpi_sections.headline_lines(records)
    lines += mpi_sections.scaling_lines(records)
    lines += mpi_sections.kernel_lines(records)
    lines += mpi_sections.comm_lines(comm)
    lines += mpi_sections.reuse_lines(records)
    lines += mpi_verdict.caveat_lines(records, comm, pins)
    payload: dict[str, Any] = {
        "environment": build_environment(records),
        "cases": mpi_sections.ordered_values(records, "case"),
        "configs": mpi_sections.ordered_values(records, "config"),
        "tight_gate": {
            f"{record['case']}/{record['config']}": record["tight_gate"]
            for record in records
            if record.get("tight_gate")
        },
        "p1_pin": pins,
        "comm": comm,
        "records": records,
    }
    return "\n".join(lines).rstrip() + "\n", payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage M M4 报告汇总")
    parser.add_argument("--records", required=True, help="matrix JSONL（计时 + 门）")
    parser.add_argument("--comm", default=None, help="通信 microbench JSONL")
    parser.add_argument("--pin", default=None, help="P=1 钉门 JSONL")
    parser.add_argument("--outdir", default=".qoder/benchmarks", help="输出目录")
    parser.add_argument("--name", default="stage-m-mpi-benchmark", help="输出文件名（无扩展）")
    args = parser.parse_args(argv)

    records = load_records(Path(args.records))
    if not records:
        parser.error(f"未找到 matrix 记录：{args.records}")
    comm = load_records(Path(args.comm)) if args.comm else []
    pins = load_records(Path(args.pin)) if args.pin else []
    markdown, payload = build_report(records, comm, pins, args.name)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    md_path = outdir / f"{args.name}.md"
    json_path = outdir / f"{args.name}.json"
    md_path.write_text(markdown, encoding="utf-8")
    json_path.write_text(json.dumps(payload, indent=1, sort_keys=True), encoding="utf-8")
    print(f"wrote {md_path}")
    print(f"wrote {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
