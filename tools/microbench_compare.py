#!/usr/bin/env python3
"""adm C++ 微基准对照工具（ADR-0065 D2/D5，wave-22/B9）。

读一份或多份报告 JSON（bench/reports/<date>-omp<N>.json），对照入库 baseline
（缺省 bench/baseline/microbench-baseline.json），按 (kernel, case, size, threads) 匹配，
输出相对差 %。只报告不设门：

  - 相对退化 >20%（缺省阈值）打印告警，退出码仍为 0；
  - `--strict`：存在退化时退出码 1（人工调查用，不进 CI）；
  - 缺基线的 case 打印“无基线”，不崩；
  - digest 变更打印“基准失效”提示（数值变更，非性能问题），不计入退化；
  - `--update-baseline --reason "<原因>"` 合并写入新基线（**无 reason 拒绝**，禁红就重录；
    报告取 --baseline 指向路径或显式路径）。

用法：
  python3 tools/microbench_compare.py bench/reports/2026-12-20-omp1.json
  python3 tools/microbench_compare.py r1.json r2.json --strict
  python3 tools/microbench_compare.py r1.json r2.json --update-baseline --reason "有意优化：..."
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

DEFAULT_BASELINE = Path("bench/baseline/microbench-baseline.json")
DEFAULT_THRESHOLD_PERCENT = 20.0


def case_key(case: dict) -> tuple:
    """匹配键：kernel/case/size/threads（ADR-0065 D4/D5 同机同配置口径）。"""
    return (case.get("kernel"), case.get("case"), case.get("size"), case.get("threads"))


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def report_cases(report: dict) -> dict[tuple, dict]:
    return {case_key(case): case for case in report.get("cases", [])}


def format_label(key: tuple) -> str:
    kernel, case_name, size_label, threads = key
    return f"kernel={kernel} case={case_name} size={size_label} threads={threads}"


def compare_report(report_path: Path, report: dict, baseline: dict, threshold: float,
                   strict: bool) -> tuple[int, int]:
    """返回 (退化计数, digest 失效计数)。"""
    baseline_cases = report_cases(baseline)
    degradations = 0
    expired = 0
    print(f"=== 对照报告：{report_path}")
    for key, case in report_cases(report).items():
        base_case = baseline_cases.get(key)
        if base_case is None:
            print(f"无基线: {format_label(key)}")
            continue
        baseline_median = float(base_case.get("median_ms", 0.0))
        report_median = float(case.get("median_ms", 0.0))
        if base_case.get("digest") != case.get("digest"):
            expired += 1
            print(
                f"基准失效（digest 变更，数值有变）: {format_label(key)} "
                f"baseline={base_case.get('digest')} report={case.get('digest')}"
            )
            continue
        if baseline_median <= 0.0:
            print(f"无基线（baseline median_ms <= 0）: {format_label(key)}")
            continue
        diff_percent = (report_median - baseline_median) / baseline_median * 100.0
        status = "ok"
        if diff_percent > threshold:
            status = f"退化告警（>{threshold:.0f}%）"
            degradations += 1
        print(
            f"{status}: {format_label(key)} baseline={baseline_median:.6f}ms "
            f"report={report_median:.6f}ms diff={diff_percent:+.2f}%"
        )
    report_keys = set(report_cases(report))
    report_tiers = {key[3] for key in report_keys}
    missing_in_report = sorted(
        key for key in baseline_cases
        if key not in report_keys and key[3] in report_tiers
    )
    if missing_in_report:
        print(f"提示：baseline 中 {len(missing_in_report)} 条同线程档 case 未出现在本报告")
    return degradations, expired


def update_baseline(report_paths: list[Path], baseline_path: Path, reason: str) -> int:
    if not reason.strip():
        print("错误：--update-baseline 必须提供非空 --reason（禁无理由重录基线）", file=sys.stderr)
        return 2
    merged: dict[tuple, dict] = {}
    profile: dict | None = None
    thread_tiers: set[int] = set()
    for path in report_paths:
        report = load_json(path)
        if profile is None:
            profile = dict(report.get("profile", {}))
        else:
            for key in ("cpu", "compiler", "fftw", "commit"):
                if report.get("profile", {}).get(key) != profile.get(key):
                    print(
                        f"警告：报告机器 profile 的 {key} 与其他报告不一致（以首份为准）",
                        file=sys.stderr,
                    )
                    break
        for key, case in report_cases(report).items():
            merged[key] = case
            if isinstance(case.get("threads"), int):
                thread_tiers.add(case["threads"])
    baseline = {
        "profile": profile or {},
        "thread_tiers": sorted(thread_tiers),
        "update_reason": reason.strip(),
        "cases": [merged[key] for key in sorted(merged, key=lambda item: str(item))],
    }
    baseline_path.parent.mkdir(parents=True, exist_ok=True)
    with baseline_path.open("w", encoding="utf-8") as handle:
        json.dump(baseline, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print(f"已更新基线：{baseline_path}（reason: {reason.strip()}）")
    return 0


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="adm C++ 微基准报告对照（只报告不设门）")
    parser.add_argument("reports", nargs="+", type=Path, help="报告 JSON 路径（一份或多份）")
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE, help="baseline JSON 路径")
    parser.add_argument("--strict", action="store_true", help="存在退化时退出码 1")
    parser.add_argument("--update-baseline", action="store_true", help="把报告合并写入 baseline")
    parser.add_argument("--reason", default="", help="更新 baseline 的原因（必填）")
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD_PERCENT,
                        help="相对退化告警阈值 %%（缺省 20）")
    return parser.parse_args()


def main() -> int:
    arguments = parse_arguments()
    for report_path in arguments.reports:
        if not report_path.is_file():
            print(f"错误：报告文件不存在：{report_path}", file=sys.stderr)
            return 2
    if arguments.update_baseline:
        return update_baseline(arguments.reports, arguments.baseline, arguments.reason)
    if not arguments.baseline.is_file():
        print(f"错误：基线文件不存在：{arguments.baseline}", file=sys.stderr)
        return 2
    baseline = load_json(arguments.baseline)
    total_degradations = 0
    total_expired = 0
    for report_path in arguments.reports:
        report = load_json(report_path)
        degradations, expired = compare_report(report_path, report, baseline,
                                               arguments.threshold, arguments.strict)
        total_degradations += degradations
        total_expired += expired
    print(f"=== 汇总：退化告警 {total_degradations} 条，digest 失效 {total_expired} 条")
    if arguments.strict and total_degradations > 0:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
