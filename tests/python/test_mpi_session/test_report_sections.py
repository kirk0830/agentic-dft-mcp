"""M4 报告层门：结论定性器 / FAIL 归类器 / 复现命令清单的正确性（不含性能断言）。

报告里"PASS / FAIL artifact / 负收益"这些文字必须**由数据算出**才有可信度，故钉住三处纯函数：

- ``mpi_verdict.span``：区间串只取有效值、固定小数位（无有效值时返回 ``None``，调用方省略整句）。
- ``mpi_verdict._classify_failures``：标准 tol 的 FAIL 按①停止点差（同案 threads 轨也 FAIL）
  /②边际收敛（同配置紧 tol PASS）/③其余 三类归档，三类互斥且不静默丢条目。
- ``mpi_provenance.reproduce_lines``：报告里的复现命令必须对**每个**负载都给出 P=1 钉门与
  comm microbench 的命令（漏一个负载即等于报告不可复现）。
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
for _path in (str(REPO_ROOT), str(REPO_ROOT / "python")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from tools.benchmark import mpi_provenance, mpi_verdict  # noqa: E402


def _record(
    case: str,
    config: str,
    *,
    ranks: int | None,
    worst: float,
    gate_worst: float | None = None,
) -> dict:
    record = {
        "case": case,
        "config": config,
        "ranks": ranks,
        "correctness": {"worst": worst, "pass": worst <= 1e-8},
        "resident": {"wall_median": 1.0},
        "oracle": {"wall_median": 1.0},
        "timestamp": "2026-12-10T00:00:00+0800",
        "blas_threads": 12,
        "fft_threads": 1,
    }
    if gate_worst is not None:
        record["tight_gate"] = {
            "correctness": {"worst": gate_worst, "pass": gate_worst <= 1e-8},
        }
    return record


def test_span_filters_missing_values() -> None:
    assert mpi_verdict.span([0.5, 0.9], 2) == "0.50–0.90"
    assert mpi_verdict.span([None, None]) is None
    assert mpi_verdict.span([None, 2.0]) == "2.00–2.00"


def test_classify_failures_three_exclusive_buckets() -> None:
    records = [
        # threads 轨 D 案 FAIL（停止点差的对照源）
        _record("D_sup222", "matched", ranks=None, worst=3.2e-7),
        # 停止点差：同案 threads 轨也 FAIL，即使有自己的紧 tol 门
        _record("D_sup222", "mpi_p1", ranks=1, worst=3.2e-7, gate_worst=6.8e-10),
        # 边际收敛：只有该配置超门 + 同配置紧 tol PASS
        _record("A_Gamma", "mpi_p4", ranks=4, worst=1.71e-8, gate_worst=2.8e-11),
        # PASS 条目不进任何桶
        _record("A_Gamma", "mpi_p1", ranks=1, worst=2.4e-10, gate_worst=3.0e-11),
        # 紧 tol 也 FAIL 的条目落"其余"，不假装已定性
        _record("B_222", "mpi_p2", ranks=2, worst=5e-7, gate_worst=5e-7),
    ]
    shared, marginal, other = mpi_verdict._classify_failures(records)
    assert len(shared) == 2 and all("D_sup222" in item for item in shared)
    assert len(marginal) == 1 and "A_Gamma` / `mpi_p4" in marginal[0]
    assert len(other) == 1 and "B_222` / `mpi_p2" in other[0]
    total_fail = sum(1 for record in records if not record["correctness"]["pass"])
    assert len(shared) + len(marginal) + len(other) == total_fail


def test_reproduce_lines_cover_every_case() -> None:
    records = [
        _record(case, config, ranks=ranks, worst=1e-10, gate_worst=1e-11)
        for case in ("A_Gamma", "D_sup222")
        for config, ranks in (("matched", None), ("mpi_p1", 1), ("mpi_p4", 4))
    ]
    lines = mpi_provenance.reproduce_lines(records, "stage-m-mpi-benchmark")
    text = "\n".join(lines)
    for case in ("A_Gamma", "D_sup222"):
        assert f"--mode p1-pin --case {case}" in text
        assert f"--mode comm --case {case} --ranks 1,2,4" in text
    assert "--configs matched,mpi_p1,mpi_p4" in text
    assert "--name stage-m-mpi-benchmark" in text
    assert "OPAL_PREFIX=$P" in text
