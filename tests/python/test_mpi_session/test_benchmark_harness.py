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

from tools.benchmark import matrix, mpi_measure, timing  # noqa: E402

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
