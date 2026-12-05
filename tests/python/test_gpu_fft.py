"""GPU（cuFFT）FFT 原语自测：与 numpy 参考实现同契约（任务卡 wave-2/20）。

被测：``python/abk/scf/planewave_gpu.py``（``fft_grid_to_g`` / ``fft_g_to_grid`` 的 GPU 版）。

无 cupy 或设备/cuFFT 不可用时整个模块 skip（**abk-py 环境没有 cupy**，故常规套件里这些用例
全部跳过，不影响 numpy 基线）。要真正跑起来需要装 cupy 的环境，见任务卡与
``docs/design/python-scf-flow.md`` 的 GPU FFT 段。

正确性判据（任务卡硬门）：
- round-trip 恒等 ``fft_g_to_grid(fft_grid_to_g(x)) ≈ x``，容差 1e-12；
- GPU vs numpy 交叉：cuFFT 与 pocketfft 只差浮点舍入，容差 1e-12（**非逐位**）；
- 批量 (nbands, npt) 与逐带单场一致；实场输入给出与 numpy 相同的厄米对称 G 分量。
"""

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))

from abk.scf import planewave as pw  # noqa: E402  (须在 sys.path 修正后导入)
from abk.scf import planewave_gpu as pwg  # noqa: E402

cupy = pytest.importorskip("cupy")

pytestmark = pytest.mark.skipif(
    not pwg.gpu_available(), reason="cupy 设备/cuFFT 不可用（无 GPU、驱动或版本不匹配）"
)

#: Si 参考网格（wave-2/19 的 21³ padded 网格，npt = 9261）。
GRID_SHAPE = (21, 21, 21)
NPT = int(np.prod(GRID_SHAPE))
#: cuFFT vs pocketfft 的舍入差容差（任务卡 1e-12；两者数学上逐位相同的变换）。
TOL = 1e-12


def test_gpu_fft_round_trip_is_identity():
    rng = np.random.default_rng(20250601)
    coefficients = rng.normal(size=NPT) + 1j * rng.normal(size=NPT)
    grid = pwg.fft_g_to_grid(coefficients, GRID_SHAPE)
    back = pwg.fft_grid_to_g(grid, GRID_SHAPE)
    assert isinstance(back, np.ndarray)
    assert np.max(np.abs(back - coefficients)) < TOL


def test_gpu_fft_matches_numpy_forward_and_inverse():
    rng = np.random.default_rng(20250602)
    field = rng.normal(size=NPT) + 1j * rng.normal(size=NPT)
    gpu_g = pwg.fft_grid_to_g(field, GRID_SHAPE)
    cpu_g = pw.fft_grid_to_g(field, GRID_SHAPE)
    scale = np.max(np.abs(cpu_g))
    assert np.max(np.abs(gpu_g - cpu_g)) < TOL * scale

    back_gpu = pwg.fft_g_to_grid(cpu_g, GRID_SHAPE)
    back_cpu = pw.fft_g_to_grid(cpu_g, GRID_SHAPE)
    assert np.max(np.abs(back_gpu - back_cpu)) < TOL * np.max(np.abs(back_cpu))


def test_gpu_fft_batch_matches_single_band():
    rng = np.random.default_rng(20250603)
    batch = rng.normal(size=(4, NPT)) + 1j * rng.normal(size=(4, NPT))
    batched = pwg.fft_grid_to_g(batch, GRID_SHAPE)
    assert batched.shape == batch.shape
    for ib in range(batch.shape[0]):
        single = pwg.fft_grid_to_g(batch[ib], GRID_SHAPE)
        assert np.max(np.abs(batched[ib] - single)) < TOL * np.max(np.abs(single))


def test_gpu_fft_real_field_is_hermitian_like_numpy():
    rng = np.random.default_rng(20250604)
    real_field = rng.normal(size=NPT)
    gpu_g = pwg.fft_grid_to_g(real_field, GRID_SHAPE).reshape(GRID_SHAPE)
    cpu_g = pw.fft_grid_to_g(real_field, GRID_SHAPE).reshape(GRID_SHAPE)
    assert np.max(np.abs(gpu_g - cpu_g)) < TOL * np.max(np.abs(cpu_g))
    # Ĝ(-G) = Ĝ*(G)：在网格上用 -G 取模翻转后共轭比对
    flipped = np.conj(np.roll(np.flip(gpu_g), 1, axis=(0, 1, 2)))
    assert np.max(np.abs(flipped - gpu_g)) < TOL * np.max(np.abs(gpu_g))


def test_gpu_fft_device_input_returns_device_array():
    """cupy 输入 → cupy 输出（零拷贝语义：调用方决定数据驻留）。"""
    rng = np.random.default_rng(20250605)
    host = rng.normal(size=NPT) + 1j * rng.normal(size=NPT)
    device = cupy.asarray(host)
    device_g = pwg.fft_grid_to_g(device, GRID_SHAPE)
    assert isinstance(device_g, cupy.ndarray)
    assert np.max(np.abs(cupy.asnumpy(device_g) - pw.fft_grid_to_g(host, GRID_SHAPE))) < TOL
