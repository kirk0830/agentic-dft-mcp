"""M4 harness 门：MPI 计时/门判据器自身的正确性（不含性能断言）。

本卡把 T6 的 threads 计时器扩到 MPI 轨，新增的三处判据器必须有测试钉住，否则报告里的
"通过"没有可信来源：

- ``timing.session_options``：``ranks=None`` 走 threads 轨（参数原样）、给了 ranks 走 MPI 轨
  （``backend/n_ranks/env``）。两轨分支不得互相污染。
- ``matrix.rank_env``：MPI 轨 per-rank 配额只设三个线程数变量；threads 轨返回 ``None``。
- 全部 MPI 配置满足 ``P×BLAS×FFTW ≤ 12``（核数配额，ADR-0041 D5/D8）。
- ``timing.density_l2``：``sqrt(V/npt·ΣΔρ²)/N_e`` 与 ``_calc_drho`` 同口径（解析值对拍）。
- P=1 逐位钉门端到端：非 Davidson 路径 ``maxabs == 0``、Davidson ``evals`` 跨进程差 ≤1e-10、
  全链收敛量 ≤1e-8（缺 server 二进制 / mpirun 时 skip，不冒充通过）。
"""

from __future__ import annotations

import copy
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
for _path in (str(REPO_ROOT), str(REPO_ROOT / "python")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from tools.benchmark import bench_analysis, matrix, mpi_measure, refine_scan, timing  # noqa: E402

SERVER_BIN = REPO_ROOT / os.environ.get(
    "ADM_SERVER_BIN", "build-server/server/adm_compute_server"
)


def test_session_options_two_lanes() -> None:
    """threads 轨参数原样（仅 backend/n_threads）；MPI 轨带 n_ranks/env，且 env 是副本。"""
    assert timing.session_options(7) == {"backend": "threads", "n_threads": 7}
    env = {"OPENBLAS_NUM_THREADS": "3"}
    mpi = timing.session_options(1, 4, env)
    assert mpi == {"backend": "mpi", "n_ranks": 4, "env": env}
    assert mpi["env"] is not env, "env 必须拷贝，避免调用方后续改写污染已构造参数"


def test_rank_env_threads_lane_is_none() -> None:
    """threads 轨不注入 per-rank env（T6 口径原样，靠父进程 env）。"""
    assert matrix.rank_env(matrix.CONFIGS["matched"]) is None
    assert matrix.rank_env(matrix.CONFIGS["serial"]) is None


def test_rank_env_sets_three_thread_counts() -> None:
    """MPI 轨每 rank 只设 OPENBLAS/OMP/MKL 三个线程数，值等于该配置的 blas。"""
    for name in matrix.MPI_CONFIG_ORDER:
        config = matrix.CONFIGS[name]
        env = matrix.rank_env(config)
        assert env is not None
        assert set(env) == {"OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"}
        assert {value for value in env.values()} == {str(int(config["blas"]))}


def test_mpi_configs_respect_core_budget() -> None:
    """所有 MPI 配置 P×BLAS×FFTW ≤ 12（本机核数），且每 rank 至少 1 线程。"""
    for name in matrix.MPI_CONFIG_ORDER:
        config = matrix.CONFIGS[name]
        budget = int(config["ranks"]) * int(config["blas"]) * int(config["fft"])
        assert int(config["ranks"]) >= 1
        assert int(config["blas"]) >= 1
        assert int(config["fft"]) >= 1
        assert budget <= 12, f"{name}: P×BLAS×FFTW = {budget} 超 12 核配额"


def test_lane_env_caps_blas_by_cpu_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    """lane_env 按 ADM_THREAD_BUDGET 封顶 per-rank BLAS（CI 4 核），不改 matrix.CONFIGS。"""
    configs_before = copy.deepcopy(matrix.CONFIGS)
    for budget, expected in ((4, {1: 4, 2: 2, 4: 1}), (12, {1: 12, 2: 6, 4: 3})):
        monkeypatch.setenv("ADM_THREAD_BUDGET", str(budget))
        for ranks, threads in expected.items():
            assert mpi_measure.lane_env(ranks) == {
                "OPENBLAS_NUM_THREADS": str(threads),
                "OMP_NUM_THREADS": str(threads),
                "MKL_NUM_THREADS": str(threads),
            }, f"budget={budget} ranks={ranks}"
    assert matrix.CONFIGS == configs_before


def test_density_l2_matches_same_caliber_formula() -> None:
    """解析对拍：``l2_drho == sqrt(V/npt · ΣΔρ²)/N_e``；max-norm 列独立单列。"""
    oracle = {
        "pws": {"volume": 100.0, "npt": 4},
        "n_electrons": 8.0,
        "rho_grid": np.zeros(4),
        "forces": np.zeros(3),
    }
    reference = {
        "rho_grid": np.array([1.0, -1.0, 0.0, 0.0]),
        "forces": np.array([0.25, -0.5, 0.0]),
    }
    l2 = timing.density_l2(oracle, reference)
    expected = float(np.sqrt(100.0 / 4 * 2.0) / 8.0)
    assert l2["l2_drho"] == pytest.approx(expected, rel=1e-15)
    assert l2["maxabs_drho"] == pytest.approx(1.0)
    assert l2["maxabs_forces"] == pytest.approx(0.5)
    assert (l2["npt"], l2["n_electrons"]) == (4, 8.0)


def test_p1_pin_bitwise_and_davidson_bound() -> None:
    """P=1 逐位钉门：25 个渲染字段（含 25e-1b pwproj 径向三场）逐位相同；Davidson 边界 ≤1e-10；全链 ≤1e-8。"""
    if not SERVER_BIN.exists():
        pytest.skip(f"缺 server 二进制：{SERVER_BIN}")
    if shutil.which("mpirun") is None:
        pytest.skip("缺 mpirun（SPMD server 需要 MPI 运行时）")
    if not os.environ.get("OPAL_PREFIX"):
        pytest.skip("未导出依赖伪根（OPAL_PREFIX 缺失），server 起不到 READY")
    pin = mpi_measure.p1_pin(case_name="A_Gamma", ranks=1)
    assert set(pin["bitwise"]) == set(mpi_measure.FIELD_SPECS)
    assert pin["bitwise_worst"] == 0.0, f"P=1 非 Davidson 路径应逐位相同：{pin['bitwise']}"
    assert pin["davidson_evals_maxabs"] <= 1e-10, pin["davidson_evals_maxabs"]
    assert pin["chain"]["correctness"]["pass"], pin["chain"]["correctness"]
    assert pin["chain"]["l2"]["l2_drho"] <= 1e-8, pin["chain"]["l2"]


GEOM = {"natom": 2, "npt": 1000, "ng": 100, "kb_rank": 8, "box_refine": 1, "nband": 2,
        "cache_bytes": 1000, "spherical_cache_bytes": 2000, "coupling_cache_bytes": 3000,
        "refined_fft_bytes": 0}


def _stats(frames: int = 0, by_op: dict | None = None) -> dict:
    return {"frames": frames, "sent_bytes": 0, "recv_bytes": 0, "rpc_seconds": 0.0, "by_op": by_op or {}}


def _op(frames: int, sent: int = 0, recv: int = 0) -> dict:
    return {"frames": frames, "seconds": 0.0, "sent_bytes": sent, "recv_bytes": recv}


def test_matrix_plan_budget_rejection() -> None:
    tiers = bench_analysis.plan_matrix_tiers([1, 2, 4], [1, 4], fft_threads=1, budget=12)
    by_label = {tier["label"]: tier for tier in tiers}
    assert len(tiers) == 6
    assert by_label["ranks_4_omp_4"]["status"] == "budget_rejected"
    assert by_label["ranks_4_omp_4"]["product"] == 16
    assert "budget=12" in by_label["ranks_4_omp_4"]["reason"]
    accepted = [label for label, tier in by_label.items() if tier["status"] == "accepted"]
    assert set(accepted) == {"ranks_1_omp_1", "ranks_1_omp_4", "ranks_2_omp_1",
                             "ranks_2_omp_4", "ranks_4_omp_1"}
    assert by_label["ranks_2_omp_4"]["env"] == bench_analysis.omp_env(4)
    tight = {tier["label"]: tier["status"] for tier in bench_analysis.plan_matrix_tiers([1, 2, 4], [1, 4], budget=4)}
    assert tight["ranks_1_omp_4"] == "accepted" and tight["ranks_2_omp_4"] == "budget_rejected"


def test_omp_env_and_legacy_default() -> None:
    assert bench_analysis.omp_env(1) == {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    assert set(bench_analysis.omp_env(4).values()) == {"4"}
    with pytest.raises(ValueError, match="omp_threads"):
        bench_analysis.omp_env(0)


def test_preflight_memory_plan_shrink_and_allow() -> None:
    ok = bench_analysis.preflight_memory_plan(GEOM, [2, 8, 32], nband=2, rank_levels=[1, 2, 4])
    assert ok["allowed_natoms"] == [2, 8, 32] and ok["shrunk_natoms"] == []
    big = dict(GEOM, cache_bytes=300 * 2**20)
    shrunk = bench_analysis.preflight_memory_plan(big, [2, 32], nband=2, rank_levels=[4])
    assert 32 in shrunk["shrunk_natoms"] and 2 not in shrunk["shrunk_natoms"]


def test_logical_static_collectives_formula() -> None:
    box = bench_analysis.logical_static_collectives("kb_box_uniform", GEOM, 2, 2)
    assert box["kind"] == "logical_static_from_audited_algorithms_not_measured"
    assert box["per_act"]["collective_calls"] == 20 and box["per_act"]["bytes"] > 0
    assert bench_analysis.logical_static_collectives("kb_box_uniform", GEOM, 2, 1)["per_act"]["collective_calls"] == 0
    vloc = bench_analysis.logical_static_collectives("vloc_sr_lr", GEOM, 2, 2)
    assert any(item["op"] == "allreduce_vloc_lr_full_grid_complex" for item in vloc["per_act"]["items"])
    canonical = bench_analysis.logical_static_collectives("kb_reciprocal", GEOM, 2, 2)
    assert canonical["per_act"]["collective_calls"] == 0


def test_transport_window_delta_and_geometry_gate() -> None:
    before = bench_analysis.counter_snapshot(_stats(1, {"0x0301": _op(1, 0, 16)}))
    after = bench_analysis.counter_snapshot(_stats(3, {"0x0301": _op(1, 0, 16), "0x0216": _op(2, 32, 64)}))
    delta = bench_analysis.counter_delta(before, after)
    assert delta["frames"] == 2 and delta["by_op"]["0x0216"]["frames"] == 2
    assert delta["by_op"]["0x0216"]["sent_bytes"] == 32
    assert bench_analysis.geometry_act_gate("kb_box_uniform", delta)["status"] == "pass"
    fetch = bench_analysis.counter_delta(after, bench_analysis.counter_snapshot(_stats(4, {"0x0301": _op(2, 0, 32)})))
    assert bench_analysis.geometry_act_gate("kb_box_uniform", fetch)["status"] == "fail"
    assert bench_analysis.geometry_act_gate("kb_reciprocal", delta)["status"].startswith("static_only")
    assert bench_analysis.geometry_act_gate("kb_box_uniform", None)["status"] == "unavailable"


def test_route_entry_json_stats_and_measure_routes_windows() -> None:
    entry = bench_analysis.finalize_route_entry(
        bench_analysis.route_entry([0.1, 0.3], np.array([1.0 + 1j, 2.0])), "ref", np.array([1.0 + 1j, 2.0]))
    assert entry["median_ms"] == pytest.approx(200.0) and entry["min_ms"] == pytest.approx(100.0)
    assert entry["finite"] and entry["status"] == "ok" and len(entry["digest"]) == 64
    assert entry["abs_err"] == 0.0 and entry["rel_err"] == 0.0 and "values" not in entry
    bad = bench_analysis.finalize_route_entry(bench_analysis.route_entry([0.1], np.array([np.nan, 1.0])), "x", None)
    assert bad["status"] == "invalid_nonfinite" and bad["rel_err"] is None

    sys.path.insert(0, str(REPO_ROOT / "tools"))
    import bench_box_fft  # noqa: PLC0415

    stats = _stats(0, {})
    class FakeSession:
        def edit_operator_expression(self, *args, **kwargs):
            pass
        def hpsi(self, ik, psi, out):
            out[:] = psi
            stats["frames"] += 1
            stats["by_op"]["0x0216"] = {k: v + 1 if k == "frames" else v for k, v in
                                        stats["by_op"].get("0x0216", _op(0)).items()}
    ctx = {"session": FakeSession(), "psi": np.ones((2, 4), dtype=np.complex128),
           "out": np.zeros((2, 4), dtype=np.complex128), "geometry": dict(GEOM, npt=4, ng=4, kb_rank=2),
           "ranks": 2, "counters": stats}
    routes = bench_box_fft._measure_routes(ctx, ["kb_reciprocal", "kb_box_uniform"], 2)
    assert routes["kb_reciprocal"]["act_rpc"]["frames"] == 3
    assert routes["kb_box_uniform"]["act_rpc"]["frames"] == 3
    assert routes["kb_box_uniform"]["act_rpc"]["by_op"]["0x0216"]["frames"] == 3
    assert routes["kb_box_uniform"]["geometry_act_gate"]["status"] == "pass"
    assert routes["kb_box_uniform"]["logical_collectives"]["per_act"]["collective_calls"] > 0
    assert len(routes["kb_box_uniform"]["times_ms"]) == 2
    assert routes["kb_box_uniform"]["rel_err"] == 0.0


def test_prepare_session_mpi_passes_real_per_rank_omp(monkeypatch: pytest.MonkeyPatch) -> None:
    pp_dir = Path.home() / "data/adm-bench-pp/nc-sr-05_pbe_stringent_upf"
    if not (pp_dir / "Fe.upf").exists():
        pytest.skip(f"缺本地 Fe UPF：{pp_dir}")
    sys.path.insert(0, str(REPO_ROOT / "tools"))
    import bench_box_fft  # noqa: PLC0415

    captured = {}
    class FakeSession:
        def __init__(self, **kwargs):
            captured.update(kwargs)
            raise RuntimeError("stop-after-constructor")
    monkeypatch.setattr("adm.session.Session", FakeSession)
    for spec, expected in (({"ranks": 2, "omp_threads": 4, "workaround": True}, "4"),
                           ({"ranks": 2, "workaround": True}, "1")):
        with pytest.raises(RuntimeError, match="stop-after-constructor"):
            bench_box_fft._prepare_session("mpi", "Fe", 60.0, (24, 29), 2, spec, str(pp_dir))
        assert captured["backend"] == "mpi" and captured["n_threads"] == 1 and captured["n_ranks"] == 2
        assert captured["env"] == bench_analysis.omp_env(int(expected))


def _refine_geom(**overrides: object) -> dict:
    geom = {"nbox": 2, "grid_npoint": 1000, "npoint_sph_total": 500, "ng": 100, "npt": 1000,
            "box_refine": 1, "cache_bytes": 10 * 2**20, "spherical_cache_bytes": 0,
            "coupling_cache_bytes": 0, "refined_fft_bytes": 0}
    geom.update(overrides)
    return geom


def _route_entry(median_ms: float, rel_err: float, digest: str) -> dict:
    return {"status": "ok", "finite": True, "median_ms": median_ms, "min_ms": median_ms,
            "times_ms": [median_ms], "rel_err": rel_err, "abs_err": rel_err, "digest": digest}


def _refine_scan() -> dict:
    entries_8 = {
        "1": {"geometry": _refine_geom(), "routes": {
            "kb_reciprocal": _route_entry(14.0, 0.0, "ref"),
            "kb_box_uniform": _route_entry(4.0, 3.6e-3, "u1")}},
        "2": {"geometry": _refine_geom(box_refine=2), "routes": {
            "kb_reciprocal": _route_entry(12.0, 0.0, "ref"),
            "kb_box_uniform": _route_entry(23.0, 5.0e-4, "u2")}},
        "4": {"geometry": _refine_geom(box_refine=4), "routes": {
            "kb_reciprocal": _route_entry(11.0, 0.0, "ref"),
            "kb_box_uniform": _route_entry(300.0, 5.8e-5, "u4")}},
    }
    entries_32 = {"1": {"geometry": _refine_geom(), "routes": {
        "kb_reciprocal": _route_entry(900.0, 0.0, "ref"),
        "kb_box_uniform": _route_entry(55.0, 3.6e-3, "u1")}},
        "2": {"refine": 2, "status": "not_run_shrunk_memory_budget", "reason": "over"}}
    return {"mpi": {"mpi_1": {"results": {"8": entries_8, "32": entries_32},
                              "preflight": {"enabled": True}}}}


def test_refine_scan_analysis_parity_fit_and_speed() -> None:
    analysis = refine_scan.refine_scan_analysis(_refine_scan())
    block = analysis["tracks"]["mpi.mpi_1"]
    parity = block["parity"]["8.kb_box_uniform"]
    assert parity["reached"] is False and parity["s_parity"] is None
    assert parity["best_s"] == 4 and parity["best_rel_err"] == pytest.approx(5.8e-5)
    assert parity["s_needed_conditional"] > 4 and "extrapolation" in parity["s_needed_kind"]
    fit = block["convergence"]["8.kb_box_uniform"]
    assert fit["n_points"] == 3 and fit["exponent_p"] == pytest.approx(3.0, rel=0.1)
    speed = block["speed"]["8.kb_box_uniform"]["by_s"]
    assert speed["1"]["speedup_ref_over_box"] == pytest.approx(3.5)
    assert speed["2"]["speedup_ref_over_box"] == pytest.approx(12.0 / 23.0)
    assert block["not_run"][0]["status"] == "not_run_shrunk_memory_budget"
    loose = refine_scan.refine_scan_analysis(_refine_scan(), parity_threshold=1e-4)
    assert loose["tracks"]["mpi.mpi_1"]["parity"]["8.kb_box_uniform"]["s_parity"] == 4


def test_refine_preflight_shrinks_over_threshold() -> None:
    geoms = {1: _refine_geom(cache_bytes=200 * 2**20),
             2: _refine_geom(box_refine=2, cache_bytes=600 * 2**20)}
    plan = refine_scan.refine_preflight(geoms, ref_natom=2, natoms=[2, 8, 32], nband=2)
    assert [2, 1] in plan["allowed_pairs"] and [8, 1] in plan["allowed_pairs"]
    assert [8, 2] in plan["shrunk_pairs"] and [32, 1] in plan["shrunk_pairs"]
    assert plan["thresholds"]["per_rank_bytes"] == 2 * 2**30


def test_refine_preflight_thresholds_configurable() -> None:
    geoms = {1: _refine_geom(cache_bytes=200 * 2**20),
             2: _refine_geom(box_refine=2, cache_bytes=600 * 2**20)}
    strict = refine_scan.refine_preflight(geoms, ref_natom=2, natoms=[8], nband=2)
    assert [8, 2] in strict["shrunk_pairs"]
    relaxed = refine_scan.refine_preflight(geoms, ref_natom=2, natoms=[8], nband=2,
                                           max_total_bytes=8 * 2**30,
                                           max_per_rank_bytes=6 * 2**30)
    assert [8, 2] in relaxed["allowed_pairs"] and not relaxed["shrunk_pairs"]
    assert relaxed["thresholds"]["per_rank_bytes"] == 6 * 2**30


def test_run_natom_scan_thresholds_and_rss_guard() -> None:
    calls: list[tuple[int, int]] = []

    def fake_prepare(backend, element, ecut, orders, nband, spec, pp_dir):
        calls.append((len(spec["positions"]), int(spec["refine"])))
        cache = 600 * 2**20 if int(spec["refine"]) == 2 else 10 * 2**20
        geom = _refine_geom(box_refine=int(spec["refine"]), cache_bytes=cache,
                            npt=1000 * len(spec["positions"]) // 2,
                            ng=100 * len(spec["positions"]) // 2)
        class Session:
            def close(self) -> None:
                pass
        return {"session": Session(), "geometry": geom, "orders": [24, 29],
                "timings": {"setup": 0.01}}

    helpers = {"prepare_session": fake_prepare,
               "measure_routes": lambda ctx, routes, reps: {"kb_reciprocal": _route_entry(1.0, 0.0, "r")},
               "supercell": lambda element, natom: (np.ones(3), np.zeros((natom, 3))),
               "system_table": {"Fe": {"orders": [24, 29]}}}
    base = {"backend": "threads", "element": "Fe", "ecut": 60.0, "nband": 2, "reps": 1,
            "routes": ["kb_reciprocal"], "pp_dir": "unused", "workaround": True,
            "natoms": [8], "refines": [1, 2], "level": 1, "wall_budget_s": 0,
            "memory_preflight": True}
    relaxed = {**base, "max_total_bytes": 8 * 2**30, "max_per_rank_bytes": 6 * 2**30}
    results, preflight = refine_scan.run_natom_scan(relaxed, helpers)
    assert preflight["analysis"]["thresholds"]["per_rank_bytes"] == 6 * 2**30
    assert (8, 2) in calls
    assert results["8"]["2"]["rss_maxrss_mib"] >= 0.0
    calls.clear()
    guarded = {**base, "max_per_rank_bytes": 6 * 2**30, "rss_stop_mib": 0.0}
    results, _ = refine_scan.run_natom_scan(guarded, helpers)
    assert results["8"]["2"]["status"] == "not_run_actual_memory"
    assert (8, 2) not in calls


def test_refine_scan_conditional_extrapolation_overflow_safe() -> None:
    entries = {"1": {"geometry": _refine_geom(), "routes": {
        "kb_reciprocal": _route_entry(14.0, 0.0, "ref"),
        "kb_box_uniform": _route_entry(4.0, 3.20e-3, "u1")}},
        "2": {"geometry": _refine_geom(box_refine=2), "routes": {
        "kb_reciprocal": _route_entry(12.0, 0.0, "ref"),
        "kb_box_uniform": _route_entry(23.0, 3.19e-3, "u2")}}}
    scan = {"mpi": {"mpi_1": {"results": {"8": entries}, "preflight": {"enabled": True}}}}
    parity = refine_scan.refine_scan_analysis(scan)["tracks"]["mpi.mpi_1"]["parity"]["8.kb_box_uniform"]
    assert parity["s_parity"] is None and parity["s_needed_conditional"] is None


def test_digest_stability_detects_mismatch() -> None:
    scan = _refine_scan()
    same = refine_scan.digest_stability(scan, _refine_scan())
    assert same["stable"] and same["compared"] == 8 and not same["mismatches"]
    changed = _refine_scan()
    changed["mpi"]["mpi_1"]["results"]["8"]["2"]["routes"]["kb_box_uniform"]["digest"] = "other"
    bad = refine_scan.digest_stability(scan, changed)
    assert not bad["stable"] and bad["mismatches"][0]["route"] == "kb_box_uniform"


def test_run_natom_scan_preflight_skips_without_fetch() -> None:
    calls: list[tuple[int, int]] = []

    def fake_prepare(backend, element, ecut, orders, nband, spec, pp_dir):
        calls.append((len(spec["positions"]), int(spec["refine"])))
        cache = 600 * 2**20 if int(spec["refine"]) == 2 else 10 * 2**20
        geom = _refine_geom(box_refine=int(spec["refine"]), cache_bytes=cache,
                            npt=1000 * len(spec["positions"]) // 2,
                            ng=100 * len(spec["positions"]) // 2)
        class Session:
            def close(self) -> None:
                pass
        return {"session": Session(), "geometry": geom, "orders": [24, 29],
                "timings": {"setup": 0.01}}

    helpers = {"prepare_session": fake_prepare,
               "measure_routes": lambda ctx, routes, reps: {"kb_reciprocal": _route_entry(1.0, 0.0, "r")},
               "supercell": lambda element, natom: (np.ones(3), np.zeros((natom, 3))),
               "system_table": {"Fe": {"orders": [24, 29]}}}
    spec = {"backend": "threads", "element": "Fe", "ecut": 60.0, "nband": 2, "reps": 1,
            "routes": ["kb_reciprocal"], "pp_dir": "unused", "workaround": True,
            "natoms": [8], "refines": [1, 2], "level": 1, "wall_budget_s": 0,
            "memory_preflight": True}
    results, preflight = refine_scan.run_natom_scan(spec, helpers)
    assert preflight["reference_natom"] == 2 and preflight["status"] == "ok"
    assert results["8"]["1"]["routes"]["kb_reciprocal"]["digest"] == "r"
    assert results["8"]["2"]["status"] == "not_run_shrunk_memory_budget"
    assert (2, 1) in calls and (2, 2) in calls and (8, 1) in calls and (8, 2) not in calls
