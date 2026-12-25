"""dr2 能量型密度残差在 MPI 轨（P=1/2/4）的跨轨门。

``adm.session.calc_density_residual_energy`` 是 host 侧原语：只读会话几何（npt / grid_shape /
volume / G 网格）＋一次 host 正 FFT 与归约，**不**调 RPC 热点原语、也不写驻留场。故同一组
密度输入在 P=1/2/4 与 threads 轨上必须**逐位**相等（同一 numpy FFT、同一 C-order 的 G 布局桥，
几何标量经 metadata 取同值）。
"""

from __future__ import annotations

import numpy as np
import pytest
from mpi_scf_cases import ALL_RANKS, assert_bitwise, mpi_session, si_setup_args, threads_session

from adm.session import calc_density_residual_energy


def _setup(session) -> None:
    """Si Γ 几何 setup（lattice 展平为一维 9 项——threads 轨 setup 的一维契约）。"""
    cell, cutoff, k_cart = si_setup_args()
    session.setup(np.asarray(cell, dtype=np.float64).ravel(), cutoff, k_cart)


def _density_pair(session) -> tuple[np.ndarray, np.ndarray]:
    """C-order 全网格的两个密度（确定性随机；与线程轨对照的同一组输入）。"""
    npt = int(session.ngrid_x) * int(session.ngrid_y) * int(session.ngrid_z)
    rng = np.random.default_rng(20261225)
    return 1.1 + 0.07 * rng.normal(size=npt), 0.8 + 0.04 * rng.normal(size=npt)


def _threads_reference() -> tuple[float, np.ndarray, np.ndarray]:
    with threads_session() as threads:
        _setup(threads)
        rho_out, rho_in = _density_pair(threads)
        return calc_density_residual_energy(threads, rho_out, rho_in), rho_out, rho_in


@pytest.mark.parametrize("ranks", ALL_RANKS)
def test_dr2_matches_threads_bitwise(ranks: int) -> None:
    """MPI 轨 dr2 与 threads 轨逐位相同（P=1/2/4 同值）。"""
    reference, rho_out, rho_in = _threads_reference()
    with mpi_session(ranks) as session:
        _setup(session)
        value = calc_density_residual_energy(session, rho_out, rho_in)
    assert reference > 0.0
    assert_bitwise("MPI dr2", np.asarray([value]), np.asarray([reference]))


def test_dr2_leaves_resident_rho_g_untouched_on_mpi() -> None:
    """MPI 轨不 clobber 驻留 ``rho_g()``（dr2 用 host FFT，不走 server 侧 grid_to_g 写点）。"""
    with mpi_session(2) as session:
        _setup(session)
        npt = int(session.ngrid_x) * int(session.ngrid_y) * int(session.ngrid_z)
        marker = np.arange(npt, dtype=np.float64) + 1j * np.arange(npt, dtype=np.float64)
        session.push_rho_g(marker)
        before = np.asarray(session.rho_g()).copy()
        rho_out, rho_in = _density_pair(session)
        value = calc_density_residual_energy(session, rho_out, rho_in)
        assert value > 0.0
        assert_bitwise("MPI rho_g 未被覆写", np.asarray(session.rho_g()), before)
