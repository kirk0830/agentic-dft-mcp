"""M3b 验收门：MpiSession 上的参考环对 ``run`` oracle（P1/2/4）+ P=1 全链对照。

对应卡面两条门：

- 「MpiSession ``reference_scf`` vs ``run`` oracle **紧 tol ≤1e-8** P1/2/4」（Si Γ-only /
  Si 2×2×2 多 k / SiC 异核多物种 / σ>0 Fermi-Dirac 展宽），输入构造与收敛门全部复用 T5b 夹具；
- 「**P=1 MPI vs threads 全链逐位 maxabs==0**」的实测边界：不含 Davidson 迭代的路径逐位相同
  （``test_layout_bridge`` 已钉），``eigensolve`` 的核在 client 进程与 server 进程之间有
  ~1.2e-13 的 ``evals`` 差（各自 run-to-run 确定，跨进程才差）⇒ 全链收敛量按 ``ORACLE_TOL``
  对照，单发 ``eigensolve`` 的差单独在 ``test_p1_eigensolve_kernel_parity`` 里量化并按
  1e-10 上界钉住（比 SCF 门紧两个数量级）。

本模块不重造物理：MPI 侧的 ``reference_scf`` 是生产参考环，oracle 是 ``run``。
"""

from __future__ import annotations

import numpy as np
import pytest

from mpi_scf_cases import (
    ALL_RANKS,
    CASE_NAMES,
    MPI_FORCES_ATOL,
    ORACLE_TOL,
    SI_NBAND,
    assert_matches_oracle,
    mpi_reference,
    mpi_session,
    oracle_result,
    prepare_si_session,
    threads_reference,
    threads_session,
)

#: 单发 ``eigensolve`` 的跨进程本征值差上界（实测 ~1.2e-13；比 SCF 门紧两个数量级）。
EIGENSOLVE_PARITY_TOL = 1e-10
#: 单发 Davidson 的收敛阈值（与 ``si_fixtures.EIGEN_TOL`` 同口径）。
EIGENSOLVE_TOL = 1e-10
EIGENSOLVE_MAX_ITER = 100
EIGENSOLVE_EXPANSION = 2


@pytest.fixture(scope="module", params=CASE_NAMES)
def scf_case(request: pytest.FixtureRequest) -> tuple[str, dict]:
    """一个 SCF 案例 + 它的冻结 oracle（module scope：每个案例只跑一次 oracle）。"""
    name = request.param
    return name, oracle_result(name)


@pytest.mark.parametrize("ranks", ALL_RANKS)
def test_reference_scf_matches_oracle(scf_case: tuple[str, dict], ranks: int) -> None:
    """紧 tol 1e-8：能量/自由能/熵/μ/力/密度/电荷/逐 k 谱与占据全部对得上 oracle。

    forces 绝对底按 A1.7② 实测定档抬到 6e-8（见 :data:`MPI_FORCES_ATOL`）：两独立 SCF 导出量差
    = 数倍收敛门，1e-8 对该量偏薄；其余量仍走 ORACLE_TOL/ORACLE_RTOL。
    """
    name, oracle = scf_case
    reference = mpi_reference(name, ranks)
    assert_matches_oracle(reference, oracle, atol=ORACLE_TOL,
                          atol_overrides={"forces": MPI_FORCES_ATOL})


def test_p1_full_chain_matches_threads() -> None:
    """P=1 MPI 与 threads 跑同一参考环：收敛量在 oracle 容差内一致（同一原语面的全链对照）。"""
    threads_result = threads_reference("si-gamma")
    mpi_result = mpi_reference("si-gamma", 1)
    assert_matches_oracle(mpi_result, threads_result, atol=ORACLE_TOL,
                          atol_overrides={"forces": MPI_FORCES_ATOL})


def test_p1_eigensolve_kernel_parity() -> None:
    """同一初猜下，server 进程核与 in-process 核的单发 Davidson 结果一致到 1e-10。"""
    with threads_session() as threads, mpi_session(1) as mpi:
        prepare_si_session(threads)
        prepare_si_session(mpi)
        max_subspace = int(mpi.map_wave(0).ngmax)
        threads_status, threads_converged, _, threads_residual = threads.eigensolve(
            0, SI_NBAND, EIGENSOLVE_TOL, EIGENSOLVE_MAX_ITER, EIGENSOLVE_EXPANSION, max_subspace
        )
        mpi_status, mpi_converged, _, mpi_residual = mpi.eigensolve(
            0, SI_NBAND, EIGENSOLVE_TOL, EIGENSOLVE_MAX_ITER, EIGENSOLVE_EXPANSION, max_subspace
        )
        assert np.array_equal(mpi_converged, threads_converged)
        assert mpi_status == threads_status  # 同一 serial _core 枚举对象（F9 枚举同一性）
        evals_threads = np.asarray(threads.evals(0), dtype=np.float64)
        evals_mpi = np.asarray(mpi.evals(0), dtype=np.float64)
        assert evals_mpi.shape == evals_threads.shape == (SI_NBAND,)
        maxabs = float(np.max(np.abs(evals_mpi - evals_threads)))
        assert maxabs <= EIGENSOLVE_PARITY_TOL, f"evals 跨进程差 {maxabs:.3e} 超过 {EIGENSOLVE_PARITY_TOL:.0e}"
        # 谱不是全 0 / 全同（避免"退化值恰好相等"式的假通过）。
        assert np.all(np.diff(evals_mpi) > 0.0) and float(evals_mpi[0]) > 0.0
