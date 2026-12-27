"""dr2 原语 GPU device 轨交叉门（``calc_density_residual_energy`` vs threads 轨）。

GPU 轨（cuFFT device，只回标量）与 threads 轨（numpy FFT）在同一组输入上必须给同一 dr2：
cuFFT 与 pocketfft 只在浮点舍入上不同（同 GPU FFT 契约），故按 1e-12 量级相对容差对照。
另外钉住 device 支的解析锚点与零密度语义（device 上算、只回标量，无 device→host 大往返）。
"""

from __future__ import annotations

import numpy as np
import pytest
from gpu_cases import gpu_only, gpu_session, si_setup_args

from adm.session import calc_density_residual_energy
from adm.session._layout import mesh_point_count
from si_fixtures import make_session

pytestmark = gpu_only

#: GPU↔threads 交叉相对容差（cuFFT vs pocketfft 舍入；与 GPU FFT 交叉同档）。
CROSS_RTOL = 1e-12


def _cosine_density(session, amplitude: float) -> np.ndarray:
    nx, ny, nz = int(session.ngrid_x), int(session.ngrid_y), int(session.ngrid_z)
    phase = 2.0 * np.pi * np.arange(nx, dtype=np.float64) / nx
    profile = amplitude * np.cos(phase)
    return (profile[:, None, None] * np.ones((1, ny, nz))).reshape(-1)


def test_gpu_matches_threads_on_random_delta() -> None:
    """同一随机 Δρ：GPU device 轨与 threads 轨 dr2 相对差 ≤ 1e-12。"""
    threads = make_session()
    try:
        with gpu_session() as gpu:
            gpu.setup(*si_setup_args())
            npt = mesh_point_count(gpu)
            rng = np.random.default_rng(20261225)
            rho_out = 1.2 + 0.08 * rng.normal(size=npt)
            rho_in = 0.9 + 0.05 * rng.normal(size=npt)
            reference = calc_density_residual_energy(threads, rho_out, rho_in)
            value = calc_density_residual_energy(gpu, rho_out, rho_in)
            assert reference > 0.0
            assert value == pytest.approx(reference, rel=CROSS_RTOL, abs=0.0)
    finally:
        threads.clean()


def test_gpu_matches_threads_on_spin_total_density() -> None:
    """``nspin = 2`` 输入（总密度口径）跨轨一致。"""
    threads = make_session()
    try:
        with gpu_session() as gpu:
            gpu.setup(*si_setup_args())
            npt = mesh_point_count(gpu)
            rng = np.random.default_rng(11)
            out_spin = np.stack(
                [0.7 + 0.04 * rng.normal(size=npt), 0.3 + 0.04 * rng.normal(size=npt)], -1
            )
            in_spin = np.stack(
                [0.6 + 0.03 * rng.normal(size=npt), 0.25 + 0.03 * rng.normal(size=npt)], -1
            )
            reference = calc_density_residual_energy(threads, out_spin, in_spin)
            value = calc_density_residual_energy(gpu, out_spin, in_spin)
            assert value == pytest.approx(reference, rel=CROSS_RTOL, abs=0.0)
    finally:
        threads.clean()


def test_gpu_single_mode_analytic_and_zero() -> None:
    """device 支的解析锚点（单模 ``π·Ω·A²/|b_1|²``）与零密度 = 0。"""
    with gpu_session() as gpu:
        gpu.setup(*si_setup_args())
        reciprocal = np.asarray(gpu.reciprocal(), dtype=np.float64).reshape(3, 3)
        g0_squared = float(reciprocal[0] @ reciprocal[0])
        npt = mesh_point_count(gpu)
        amplitude = 2.5
        delta = _cosine_density(gpu, amplitude)
        value = calc_density_residual_energy(gpu, delta, np.zeros(npt))
        expected = np.pi * float(gpu.volume) * amplitude**2 / g0_squared
        assert value == pytest.approx(expected, rel=CROSS_RTOL, abs=0.0)
        assert calc_density_residual_energy(gpu, delta, delta) == 0.0
