"""adm.pw.spectral_sum 绑定（wave-21/W4，ADR-0063 D3）：任意点集波函数取值核。

从 test_bindings_pw.py 按关注点拆出的独立文件（该文件加入本卡绑定测试后超过 ADR-0028 的
Python 500 代码行硬门）：只覆盖 ``adm.pw.spectral_sum``（解析锚点、numpy 直接求和对照、
空批/ng=0、跨块边界、负例拒绝、NaN 传播、GIL 释放）。
"""

import numpy as np
import pytest

import adm


# ---- wave-21/W4：任意点集谱求和核（adm.pw.spectral_sum）----

def _spectral_reference(coefficients, g_vectors, points):
    """numpy 直接求和参照：ψ[b,p] = Σ_g c[b,g]·exp(+i G_g·r_p)（无 1/√Ω）。"""
    phase = np.exp(1j * (points @ g_vectors.T))
    return coefficients @ phase.T


def test_spectral_sum_single_plane_wave_and_hand_computed():
    """解析锚点：单 G 平面波 c·e^{iG·r} 精确 + 多 G 手算小例 + 相位符号 +i 锚定。"""
    # 单 G：两带、四点（含原点 ⇒ 相位 1 ⇒ 结果逐位等于系数）。
    g_vectors = np.array([[0.4, -0.8, 1.3]], dtype=np.float64)
    coefficients = np.array([[1.0 + 0.0j], [0.5 - 0.25j]], dtype=np.complex128)
    points = np.array(
        [[0.0, 0.0, 0.0], [1.2, -0.5, 0.3], [2.0, 0.0, -1.0], [-0.7, 0.9, 0.2]],
        dtype=np.float64,
    )
    got = adm.pw.spectral_sum(coefficients, g_vectors, points)
    assert got.shape == (2, 4) and got.dtype == np.complex128
    expected = coefficients @ np.exp(1j * (points @ g_vectors.T)).T
    np.testing.assert_allclose(got, expected, rtol=0.0, atol=1e-14)
    assert got[0, 0] == coefficients[0, 0] and got[1, 0] == coefficients[1, 0]

    # 相位符号锚点：G = (π/2, 0, 0)、r = (1, 0, 0) ⇒ exp(+iπ/2) = +i（错用 −i 会变 −i）。
    half_pi_g = np.array([[np.pi / 2, 0.0, 0.0]], dtype=np.float64)
    sign = adm.pw.spectral_sum(
        np.array([[1.0 + 0.0j]], dtype=np.complex128),
        half_pi_g,
        np.array([[1.0, 0.0, 0.0]], dtype=np.float64),
    )
    np.testing.assert_allclose(sign, np.array([[1.0j]]), rtol=0.0, atol=1e-14)

    # 多 G 手算：G = {(0,0,0), (1,0,0)}；r0 = (π/2, 0, 0) 相位 (1, i)，r1 = (0,0,0) 相位 (1, 1)。
    # band0 = (2−i, 0.5+0.25i) → r0 = 1.75 − 0.5i、r1 = 2.5 − 0.75i；
    # band1 = (1+i, −2i)       → r0 = 3 + i、r1 = 1 − i。
    multi_g = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float64)
    multi_c = np.array(
        [[2.0 - 1.0j, 0.5 + 0.25j], [1.0 + 1.0j, 0.0 - 2.0j]], dtype=np.complex128
    )
    multi_r = np.array([[np.pi / 2, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float64)
    hand = adm.pw.spectral_sum(multi_c, multi_g, multi_r)
    expected_hand = np.array(
        [[1.75 - 0.5j, 2.5 - 0.75j], [3.0 + 1.0j, 1.0 - 1.0j]], dtype=np.complex128
    )
    np.testing.assert_allclose(hand, expected_hand, rtol=0.0, atol=1e-14)


def test_spectral_sum_matches_numpy_direct_sum_and_new_output():
    """随机问题对 numpy 直接求和（容差 1e-12，实测 ~1e-15：仅 BLAS 归约序差）+ 新数组出参。"""
    generator = np.random.default_rng(20261219)
    coefficients = generator.standard_normal((3, 37)) + 1j * generator.standard_normal((3, 37))
    g_vectors = generator.standard_normal((37, 3)) * 1.5
    points = generator.standard_normal((13, 3)) * 2.0
    coefficient_copy = coefficients.copy()
    got = adm.pw.spectral_sum(coefficients, g_vectors, points)
    assert got.shape == (3, 13) and got.dtype == np.complex128
    assert got.base is None  # 新分配数组
    assert not np.shares_memory(got, coefficients)
    assert not np.shares_memory(got, points)
    assert np.array_equal(coefficients, coefficient_copy)  # 入参只读、不被改写
    reference = _spectral_reference(coefficients, g_vectors, points)
    np.testing.assert_allclose(got, reference, rtol=0.0, atol=1e-12)


def test_spectral_sum_empty_batches_ng_zero_and_chunk_boundary():
    """空批三分支语义显式 + 分块边界（n 跨块）逐点对照 numpy 参照。"""
    generator = np.random.default_rng(7)
    g_vectors = generator.standard_normal((5, 3))
    coefficients = generator.standard_normal((2, 5)) + 1j * generator.standard_normal((2, 5))
    points = generator.standard_normal((3, 3))

    # nbands = 0 / n = 0：空批（结果形保留声明形状）。
    no_bands = adm.pw.spectral_sum(
        np.zeros((0, 5), dtype=np.complex128), g_vectors, points
    )
    assert no_bands.shape == (0, 3) and no_bands.dtype == np.complex128
    no_points = adm.pw.spectral_sum(
        coefficients, g_vectors, np.zeros((0, 3), dtype=np.float64)
    )
    assert no_points.shape == (2, 0) and no_points.dtype == np.complex128
    # ng = 0：空和 ⇒ 全零（不做未初始化返回）。
    zero_g = adm.pw.spectral_sum(
        np.zeros((2, 0), dtype=np.complex128),
        np.zeros((0, 3), dtype=np.float64),
        points,
    )
    assert zero_g.shape == (2, 3)
    assert np.array_equal(zero_g, np.zeros((2, 3), dtype=np.complex128))

    # 分块边界：ng = 20000 → 块点数上限 ≤ 2e6/ng = 100（单线程最坏情况），n = 120 必跨块；
    # 对照 numpy 直接求和（实测最大绝对差 ~6e-12，判据 1e-9）。
    ng = 20000
    band_count = 2
    point_count = 120
    big_g = generator.standard_normal((ng, 3))
    big_c = generator.standard_normal((band_count, ng)) + 1j * generator.standard_normal(
        (band_count, ng)
    )
    big_points = generator.standard_normal((point_count, 3)) * 3.0
    chunked = adm.pw.spectral_sum(big_c, big_g, big_points)
    reference = _spectral_reference(big_c, big_g, big_points)
    assert chunked.shape == (band_count, point_count)
    worst = float(np.max(np.abs(chunked - reference)))
    assert worst < 1e-9, f"跨块结果偏离 numpy 参照：max_abs_diff={worst:.3e}"
    assert abs(chunked[-1, -1]) > 1e-9  # 尾点非平凡（防尾部漏算）


def test_spectral_sum_rejects_bad_inputs():
    """负例：形状 / dtype / 非连续 / 非 numpy 一律显式拒绝（不隐式拷贝）。"""
    g_vectors = np.zeros((4, 3), dtype=np.float64)
    coefficients = np.ones((2, 4), dtype=np.complex128)
    points = np.zeros((5, 3), dtype=np.float64)

    # dtype 不符 / list / 非 C 连续。
    with pytest.raises(TypeError):
        adm.pw.spectral_sum(coefficients.astype(np.complex64), g_vectors, points)
    with pytest.raises(TypeError):
        adm.pw.spectral_sum(
            np.ascontiguousarray(coefficients.real, dtype=np.float64), g_vectors, points
        )
    with pytest.raises(TypeError):
        adm.pw.spectral_sum(coefficients.tolist(), g_vectors, points)
    with pytest.raises(TypeError):
        adm.pw.spectral_sum(coefficients, g_vectors.astype(np.float32), points)
    with pytest.raises(TypeError):
        adm.pw.spectral_sum(coefficients, g_vectors.tolist(), points)
    with pytest.raises(TypeError):
        adm.pw.spectral_sum(coefficients, g_vectors, points.tolist())
    with pytest.raises(ValueError):
        adm.pw.spectral_sum(np.asfortranarray(coefficients), g_vectors, points)
    with pytest.raises(ValueError):
        adm.pw.spectral_sum(
            coefficients, g_vectors, np.zeros((5, 6), dtype=np.float64)[:, ::2]
        )
    # 形状不符：1-D coefficients / 列数 ≠ 3 / ng 不一致 / 点数维度错。
    with pytest.raises(ValueError):
        adm.pw.spectral_sum(coefficients.reshape(-1), g_vectors, points)
    with pytest.raises(ValueError):
        adm.pw.spectral_sum(
            np.ones((2, 2, 4), dtype=np.complex128), g_vectors, points
        )
    with pytest.raises(ValueError):
        adm.pw.spectral_sum(coefficients, np.zeros((4, 2), dtype=np.float64), points)
    with pytest.raises(ValueError):
        adm.pw.spectral_sum(coefficients, np.zeros((5, 3), dtype=np.float64), points)
    with pytest.raises(ValueError):
        adm.pw.spectral_sum(coefficients, g_vectors, np.zeros((5, 2), dtype=np.float64))
    with pytest.raises(ValueError):
        adm.pw.spectral_sum(coefficients, g_vectors, points.reshape(-1))


def test_spectral_sum_nan_propagates():
    """分支闭合：坐标/G 矢量/系数含 NaN/∞ 不抛异常，按浮点语义传播 NaN。"""
    g_vectors = np.array([[0.3, -0.4, 0.5], [1.1, 0.2, -0.6]], dtype=np.float64)
    coefficients = np.array([[1.0 - 0.5j, 0.25 + 0.75j]], dtype=np.complex128)
    points = np.array(
        [
            [0.5, 0.25, -0.75],
            [np.nan, 0.0, 0.0],
            [np.inf, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    got = adm.pw.spectral_sum(coefficients, g_vectors, points)
    assert np.isfinite(got[0, 0])
    assert np.isnan(got[0, 1]) or np.isnan(got[0, 1].imag)
    assert np.isnan(got[0, 2]) or np.isnan(got[0, 2].imag)

    bad_g = g_vectors.copy()
    bad_g[0, 1] = np.nan
    bad_got = adm.pw.spectral_sum(coefficients, bad_g, points[:1])
    assert np.isnan(bad_got[0, 0]) or np.isnan(bad_got[0, 0].imag)

    bad_c = coefficients.copy()
    bad_c[0, 0] = complex(np.nan, 0.0)
    band_got = adm.pw.spectral_sum(
        np.vstack((bad_c, coefficients)), g_vectors, points[:1]
    )
    assert np.isnan(band_got[0, 0]) or np.isnan(band_got[0, 0].imag)
    assert np.isfinite(band_got[1, 0])


def test_spectral_sum_releases_gil():
    """GIL：计算段释放（背景 Python 线程在核执行期间持续推进）。"""
    import threading

    generator = np.random.default_rng(11)
    coefficients = generator.standard_normal((1, 2000)) + 1j * generator.standard_normal(
        (1, 2000)
    )
    g_vectors = generator.standard_normal((2000, 3))
    points = generator.standard_normal((4000, 3))
    counter = [0]
    stop = threading.Event()

    def spin() -> None:
        while not stop.is_set():
            counter[0] += 1

    worker = threading.Thread(target=spin)
    worker.start()
    try:
        before = counter[0]
        adm.pw.spectral_sum(coefficients, g_vectors, points)
        after = counter[0]
    finally:
        stop.set()
        worker.join()
    assert after - before > 1000, f"核执行期间 GIL 未释放（during={after - before}）"
