"""wave-23/B15 H8 同势多 act 命中计量（bench-only 自测 driver）。

只产生计量证据：不实施 H8（不建生产寿命槽/不改 act 缓存/不补生产写事件），不改生产/测试/配置；
两形态分表（agent 编排命中窗 vs threads 自然收敛对照≈0）+ MPI P=1 FETCH 首测；计数法，
时钟只报告禁断言。JSON 仓外新名禁覆盖；大数组不进 JSON。
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
for _extra in (
    REPO_ROOT / "python",
    REPO_ROOT / "tests" / "python",
    REPO_ROOT / "tests" / "python" / "test_session",
):
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

from tools.benchmark import b14_bench  # noqa: E402
from tools.benchmark.b15_scenarios import (  # noqa: E402
    ACTION_COUNT,
    AGENT_ROUTES,
    MPI_ROUTES,
    agent_orchestration,
    mpi_serial_orchestration,
    selftest_changes_box_lr,
    selftest_changes_expression,
    selftest_ik_copies,
    threads_converged_scf,
)
from tools.benchmark.b15_keys import unique_output_path  # noqa: E402


def _segments_valid(summary: dict) -> tuple[bool, dict]:
    segments = summary["extra"]["segments"]
    acts = summary["acts"]
    details = {}
    valid = True
    first_keys = []
    for label, indices in segments.items():
        first, second = indices[0], indices[1]
        first_hit = bool(acts[first]["variants"]["ik_single_copy"]["hit"])
        second_hit = bool(acts[second]["variants"]["ik_single_copy"]["hit"])
        first_key = acts[first]["variants"]["ik_single_copy"]["key_id"]
        first_keys.append(first_key)
        details[label] = {"first_hit": first_hit, "second_hit": second_hit, "key_id": first_key}
        valid = valid and (not first_hit) and second_hit
    details["distinct_segment_keys"] = len(set(first_keys)) == len(first_keys)
    valid = valid and details["distinct_segment_keys"]
    return valid, details


def run_selftest(results: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []

    def check(name: str, passed: bool, detail: Any) -> None:
        checks.append({"name": name, "passed": bool(passed), "detail": detail})

    agent = results["agent_multi_act"]
    for route, summary in agent.items():
        variant = summary["variants"]["ik_single_copy"]
        with_ik = summary["variants"]["ik_retained_x_nk"]
        action_count = int(summary["extra"]["n_acts_driven"])
        obs = variant["observed_actual_totals"]
        avoided = variant["avoided_if_h8"]
        build_acts = max(int(variant["acts_with_potential_build"]), 1)
        expected_scatter = int(obs["scatter_calls"] // build_acts) * int(variant["hits"])
        check(
            f"agent_multi_act[{route}]_same_potential_hits_acts_minus_1",
            variant["hits"] == action_count - 1 and variant["misses"] == 1,
            {"acts": action_count, "hits": variant["hits"], "misses": variant["misses"]},
        )
        check(
            f"agent_multi_act[{route}]_retained_one_entry_formula",
            variant["entries_peak"] == 1
            and variant["retained_bytes_peak_logical"] == variant["entry_bytes"]
            and variant["entry_bytes"] == 2 * 16 * int(summary["npt"]),
            {
                "npt": summary["npt"],
                "entry_bytes": variant["entry_bytes"],
                "retained_bytes_peak_logical": variant["retained_bytes_peak_logical"],
            },
        )
        check(
            f"agent_multi_act[{route}]_avoided_rebuild_counts",
            avoided["scatter_calls"] > 0
            and avoided["forward_fft_calls"] > 0
            and avoided["inverse_fft_calls"] > 0
            and avoided["scatter_calls"] == expected_scatter,
            {"avoided": avoided, "observed_per_act": obs, "misses": variant["misses"]},
        )
        check(
            f"agent_multi_act[{route}]_nk1_ik_variants_equal",
            with_ik["hits"] == variant["hits"] and with_ik["misses"] == variant["misses"]
            and with_ik["entries_peak"] == variant["entries_peak"],
            {"single": variant, "retained": with_ik},
        )
        psi_hashes = [act["trial_psi_sha"] for act in summary["acts"]]
        check(
            f"agent_multi_act[{route}]_distinct_trial_psi_per_act",
            len(psi_hashes) == action_count and len(set(psi_hashes)) == len(psi_hashes)
            and all(act["psi_given"] for act in summary["acts"]),
            {"psi_digests": psi_hashes},
        )

    converged = results["threads_converged_scf"]
    for route, summary in converged.items():
        variant = summary["variants"]["ik_single_copy"]
        check(
            f"threads_converged_scf[{route}]_hit_approx_zero",
            variant["hits"] == 0,
            {"hits": variant["hits"], "misses": variant["misses"], "iterations": summary["extra"]["iterations"]},
        )
        check(
            f"threads_converged_scf[{route}]_converged",
            bool(summary["extra"]["converged"]),
            {"iterations": summary["extra"]["iterations"], "final_drho": summary["extra"]["final_drho"]},
        )

    edit_change = results["selftest_scenarios"]["input_changes_edit"]
    edit_valid, edit_details = _segments_valid(edit_change)
    check("selftest_potential_input_changes_edit_miss_then_hit", edit_valid, edit_details)
    obs = edit_change["selftest_observations"]
    check("instrumentation_restored_modules", bool(obs["restored_modules"]), obs)
    check("instrumentation_restored_instance", bool(obs["restored_instance"]), obs)
    check("instrumentation_transparent_bitwise", bool(obs["instrumentation_transparent_bitwise"]), obs)

    box_change = results["selftest_scenarios"]["input_changes_box_lr"]
    box_valid, box_details = _segments_valid(box_change)
    check("selftest_potential_input_changes_box_lr_miss_then_hit", box_valid, box_details)

    ik_summary = results["selftest_scenarios"]["ik_single_vs_retained"]
    single = ik_summary["variants"]["ik_single_copy"]
    retained = ik_summary["variants"]["ik_retained_x_nk"]
    acts = ik_summary["acts"]
    total_digests = {act["total_g_sha"] for act in acts}
    potential_digests = {act["v_r_sha"] for act in acts}
    entry_bytes = int(single["entry_bytes"])
    check(
        "ik_single_copy_vs_retained_counts_and_bytes",
        single["hits"] == 3 and single["misses"] == 1 and single["entries_peak"] == 1
        and single["retained_bytes_peak_logical"] == entry_bytes
        and retained["hits"] == 2 and retained["misses"] == 2 and retained["entries_peak"] == 2
        and retained["retained_bytes_peak_logical"] == 2 * entry_bytes,
        {"single": single, "retained": retained, "entry_bytes": entry_bytes},
    )
    check(
        "ik_single_copy_potential_representation_bitwise_k_independent",
        len(total_digests) == 1 and len(potential_digests) == 1
        and None not in total_digests and None not in potential_digests,
        {"total_g_sha": sorted(str(item) for item in total_digests),
         "v_r_sha": sorted(str(item) for item in potential_digests), "acts": len(acts)},
    )

    mpi = results["mpi_p1"]
    mpi_valid = True
    mpi_detail = {}
    for route, summary in mpi.items():
        if summary.get("skipped") or "variants" not in summary:
            mpi_valid = False
            mpi_detail[route] = summary
            continue
        variant = summary["variants"]["ik_single_copy"]
        avoided = variant["avoided_if_h8"]
        mpi_fetch = summary["mpi_fetch"]
        per_miss_calls = int(avoided["fetch_full_read_calls"] // max(variant["hits"], 1))
        valid = (
            bool(mpi_fetch["hooks_installed"])
            and int(mpi_fetch["read_calls"]) > 0
            and int(mpi_fetch["potential_build_full_read_calls"]) > 0
            and int(avoided["fetch_full_read_calls"]) == per_miss_calls * int(variant["hits"])
            and per_miss_calls > 0
            and int(avoided["fetch_full_read_bytes"]) > 0
        )
        mpi_valid = mpi_valid and valid
        mpi_detail[route] = {
            "hits": variant["hits"],
            "misses": variant["misses"],
            "avoided_fetch_full_read_calls": avoided["fetch_full_read_calls"],
            "avoided_fetch_full_read_bytes": avoided["fetch_full_read_bytes"],
            "avoided_box_rpc_calls": avoided["box_rpc_calls"],
            "avoided_box_rpc_bytes": avoided["box_rpc_bytes"],
            "observed_potential_build_full_read_calls": mpi_fetch["potential_build_full_read_calls"],
            "observed_potential_build_full_read_bytes": mpi_fetch["potential_build_full_read_bytes"],
            "read_calls_total": mpi_fetch["read_calls"],
            "read_bytes_total": mpi_fetch["read_bytes"],
        }
    check("mpi_p1_fetch_first_measurement", mpi_valid, mpi_detail)

    check(
        "timing_report_only_no_assertions",
        config["timing_assertions"] is False
        and all(
            summary["timing_report_only"]["timing_assertions"] is False
            for group in (results["agent_multi_act"], results["threads_converged_scf"])
            for summary in group.values()
        ),
        {"timing_assertions": config["timing_assertions"]},
    )
    return {"checks": checks, "passed": all(item["passed"] for item in checks)}


def build_rankings(results: dict[str, Any]) -> dict[str, Any]:
    rows: dict[str, list[dict[str, Any]]] = {"agent_multi_act": [], "threads_converged_scf": [], "mpi_p1": []}
    for group, bucket in rows.items():
        for route, summary in results[group].items():
            if "variants" not in summary:
                bucket.append({"route": route, "skipped": True, "error": summary})
                continue
            variant = summary["variants"]["ik_single_copy"]
            avoided = variant["avoided_if_h8"]
            obs = variant["observed_actual_totals"]
            bucket.append({
                "route": route,
                "backend": summary["backend"],
                "hits": variant["hits"],
                "misses": variant["misses"],
                "acts_with_potential_build": variant["acts_with_potential_build"],
                "entries_peak": variant["entries_peak"],
                "entry_bytes": variant["entry_bytes"],
                "retained_bytes_peak_logical": variant["retained_bytes_peak_logical"],
                "avoided_scatter_calls": avoided["scatter_calls"],
                "avoided_forward_fft_calls": avoided["forward_fft_calls"],
                "avoided_inverse_fft_calls": avoided["inverse_fft_calls"],
                "observed_scatter_calls": obs["scatter_calls"],
                "observed_forward_fft_calls": obs["forward_fft_calls"],
                "observed_inverse_fft_calls": obs["inverse_fft_calls"],
                "avoided_fetch_full_read_calls": avoided["fetch_full_read_calls"],
                "avoided_fetch_full_read_bytes": avoided["fetch_full_read_bytes"],
                "avoided_box_rpc_calls": avoided["box_rpc_calls"],
                "avoided_box_rpc_bytes": avoided["box_rpc_bytes"],
                "observed_fetch_act_calls": sum(act["fetch_act_calls"] for act in summary["acts"]),
                "observed_fetch_act_bytes": sum(act["fetch_act_bytes"] for act in summary["acts"]),
            })
        bucket.sort(key=lambda row: (-int(row.get("hits", 0)), -int(row.get("avoided_scatter_calls", 0)), row["route"]))
    return rows


def build_verdict(results: dict[str, Any]) -> dict[str, Any]:
    agent_evidence = build_rankings(results)["agent_multi_act"]
    converged_evidence = build_rankings(results)["threads_converged_scf"]
    mpi_evidence = build_rankings(results)["mpi_p1"]
    agent_hits_present = bool(agent_evidence) and all(
        int(row.get("hits", 0)) > 0 and int(row.get("avoided_scatter_calls", 0)) > 0
        for row in agent_evidence
    )
    recommendation = "implement" if agent_hits_present else "close"
    agent_entries = [int(row["entry_bytes"]) for row in agent_evidence if "entry_bytes" in row]
    agent_peaks = [int(row["retained_bytes_peak_logical"]) for row in agent_evidence if "retained_bytes_peak_logical" in row]
    measured_entry_bytes = max(agent_entries) if agent_entries else 0
    measured_peak_bytes = max(agent_peaks) if agent_peaks else 0
    return {
        "recommendation": recommendation,
        "basis": (
            "agent-orchestrated edit/box multi-act hit window has measured hits=acts-1 and avoided rebuild counts; "
            "threads natural-converged SCF control has measured hits; kept one current entry per logical key slot"
        ),
        "agent_orchestration_evidence": agent_evidence,
        "threads_converged_evidence": converged_evidence,
        "mpi_fetch_benefit_separate": {
            "routes": mpi_evidence,
            "note": (
                "MPI P=1 first measurement; measured _read/_refresh reads and potential-build full-grid reads; "
                "box vloc_lr leaf is server RPC counted under avoided_box_rpc_* (separate from _read)"
            ),
        },
        "budget_cap_recommendation": {
            "measured_entry_bytes_max": int(measured_entry_bytes),
            "measured_retained_bytes_peak_logical_max": int(measured_peak_bytes),
            "suggested_cap": "one current version entry (2*16*npt bytes); reject caching/degrade if retained_bytes > cap",
            "rationale": (
                "ADR-0074 D6 retained formula is 2*16*npt per entry; measured small-fixture peak is listed above; "
                "no fabricated production-scale claim (ADR examples npt~2.16e5/~6.9MB and npt~4.8e6/~154MB are external notes)"
            ),
        },
        "scope_note": (
            "edit/box routes only; default PW fast path not in H8 scope; natural converged SCF gives no hit window; "
            "no H8 production implementation was performed (bench-only prototype key)"
        ),
    }


def environment_record() -> dict[str, Any]:
    def repository_output(arguments: list[str]) -> str:
        try:
            return subprocess.run(
                ["git", *arguments], cwd=str(REPO_ROOT), check=False, capture_output=True, text=True
            ).stdout.strip()
        except Exception:
            return ""

    server_bin = REPO_ROOT / "build-server-off" / "server" / "adm_compute_server"
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "repo_root": str(REPO_ROOT),
        "git_head": repository_output(["rev-parse", "--short", "HEAD"]),
        "git_status_short": repository_output(["status", "--short"]).splitlines(),
        "git_diff_stat": repository_output(["diff", "--stat"]).splitlines(),
        "thread_env": {
            key: os.environ.get(key)
            for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
        },
        "server_binary_serial": {"path": str(server_bin), "exists": server_bin.exists()},
        "fixture": {
            "species": list(b14_bench.FIXTURE_SYMBOLS),
            "cell_angstrom": b14_bench.CELL_ANGSTROM,
            "positions_fractional": b14_bench.FIXTURE_POSITIONS,
            "cutoff_hartree": 8.0,
            "nband": b14_bench.NBAND,
            "nacts_agent": ACTION_COUNT,
            "box_rc": b14_bench.BOX_RC,
            "box_eta": b14_bench.BOX_ETA,
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="B15 H8 same-potential hit metering bench-only")
    parser.add_argument("--out", default="~/data/adm-bench-pp/b15-h8-hit-2026-12-21-b15.json")
    parser.add_argument("--max-iter", dest="max_iterations", type=int, default=60)
    arguments = parser.parse_args(argv)
    results: dict[str, Any] = {
        "agent_multi_act": {},
        "threads_converged_scf": {},
        "mpi_p1": {},
        "selftest_scenarios": {},
    }
    for route in AGENT_ROUTES:
        results["agent_multi_act"][route] = agent_orchestration(route)
        print(f"[b15] agent_multi_act[{route}] hits={results['agent_multi_act'][route]['variants']['ik_single_copy']['hits']}")
    for route in AGENT_ROUTES:
        results["threads_converged_scf"][route] = threads_converged_scf(route, max_iterations=arguments.max_iterations)
        summary = results["threads_converged_scf"][route]
        print(
            f"[b15] threads_converged_scf[{route}] hits={summary['variants']['ik_single_copy']['hits']} "
            f"iters={summary['extra']['iterations']}"
        )
    for route in MPI_ROUTES:
        try:
            results["mpi_p1"][route] = mpi_serial_orchestration(route)
            print(f"[b15] mpi_p1[{route}] fetch_full={results['mpi_p1'][route]['mpi_fetch']['potential_build_full_read_calls']}")
        except Exception as error:  # 显式记录未测轨，不伪装通过
            results["mpi_p1"][route] = {"skipped": True, "error": repr(error)}
            print(f"[b15] mpi_p1[{route}] SKIPPED {error!r}")
    results["selftest_scenarios"]["input_changes_edit"] = selftest_changes_expression()
    results["selftest_scenarios"]["input_changes_box_lr"] = selftest_changes_box_lr()
    results["selftest_scenarios"]["ik_single_vs_retained"] = selftest_ik_copies()
    config = {
        "routes_agent": list(AGENT_ROUTES),
        "routes_mpi": list(MPI_ROUTES),
        "max_iterations": int(arguments.max_iterations),
        "timing_assertions": False,
        "clock": "single continuous perf_counter around each scenario; not sum of medians",
        "instrumentation": "tool-layer monkeypatch only; restored on exit; zero overhead when not installed",
        "h8_implemented": False,
        "production_edits": "none (bench-only tools added; production delete list empty)",
    }
    selftest = run_selftest(results, config)
    aggregated = {
        "environment": environment_record(),
        "config": config,
        "results": results,
        "rankings": build_rankings(results),
        "selftest": selftest,
        "verdict": build_verdict(results),
        "untraced_or_missing": [
            "MPI P>1 not run (only P=1 serial server measured)",
            "GPU track not run (box/vloc_lr/psinkr declare-unsupported)",
            "C++ internal Davidson acts not individually traced; only Python session hpsi/potential-group path",
            "natural converged SCF on edit/box routes uses C++ eigensolve internal default path; Python-face hpsi residual acts counted",
            "MPI box route vloc_lr leaf is server RPC OP_BOX_VLOC_LR counted separately from _read (not _read/_refresh FETCH)",
            "RSS/HWM read via resource+/proc; not live peak and not memcpy measurement",
            "prototype key never retains total_g/V(r) arrays; retained bytes are logical formula 2*16*npt, not actual allocation",
        ],
    }
    out_path = unique_output_path(Path(os.path.expanduser(arguments.out)))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(aggregated, indent=2, allow_nan=False, sort_keys=True, default=str))
    print(f"[b15] selftest_passed={selftest['passed']} out={out_path}")
    if not selftest["passed"]:
        failed = [item["name"] for item in selftest["checks"] if not item["passed"]]
        print(f"[b15] failed checks: {failed}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
