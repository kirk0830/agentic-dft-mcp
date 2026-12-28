"""H1 C++ 短程核 ``calc_hartree_multipole_sr`` 直接门：双模式对拍、分块一致、异常参数。

- 纯 Python 参考（Horner 系数 + 公开 ``calc_real_spherical_harmonic``）**只写在测试里**
  （C++ 核是唯一生产短程路径；本文件不引入第二套生产实现）。
- 多极模式（``l_max > 0``，多张表 ``n_table > 1``）与基线模式（``l_max = 0, n_table = 1``）都测。
- 参数校验全部抛 ``ValueError``（不崩进程）。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.interpolate import CubicSpline

REPO_ROOT = Path(__file__).resolve().parents[3]
for _extra in (REPO_ROOT / "python", REPO_ROOT / "tests" / "python"):
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

pytest.importorskip("adm._core", reason="需要 C++ 扩展 adm._core")

from adm import _core  # noqa: E402
from adm.scf.spherical_harmonic import calc_real_spherical_harmonic  # noqa: E402

KERNEL = _core.binding.calc_hartree_multipole_sr


def channel_pairs(l_max: int) -> list[tuple[int, int]]:
    """通道序 ``l`` 升序外层、``m = −l..l`` 升序内层（与 C++ 核填充顺序一致）。"""
    return [(l, m) for l in range(int(l_max) + 1) for m in range(-l, l + 1)]


def python_sr_reference(
    points: np.ndarray,
    centers: np.ndarray,
    table_idx: np.ndarray,
    r_v: np.ndarray,
    coeffs: np.ndarray,
    l_max: int,
    r_cut: float,
    c_bg: float,
) -> np.ndarray:
    """纯 Python 短程参考（``coeffs`` 布局 ``(n_table, n_ch, n_seg, 4)`` 降幂 Horner）。"""
    out = np.full(points.shape[0], float(c_bg), dtype=np.float64)
    channels = channel_pairs(l_max)
    for j, center in enumerate(np.asarray(centers, dtype=np.float64)):
        diff = points - center[None, :]
        dist = np.linalg.norm(diff, axis=1)
        near = dist < float(r_cut)
        if not np.any(near):
            continue
        d_near = dist[near]
        positive = d_near > 0.0
        safe = np.where(positive, d_near, 1.0)
        units = np.where(positive[:, None], diff[near] / safe[:, None], 0.0)
        seg = np.clip(np.searchsorted(r_v, d_near, side="right") - 1, 0, r_v.size - 2)
        u = d_near - r_v[seg]
        table = int(table_idx[j])
        acc = np.zeros(d_near.size, dtype=np.float64)
        for index, (l, m) in enumerate(channels):
            c = coeffs[table, index, seg, :]
            poly = ((c[:, 0] * u + c[:, 1]) * u + c[:, 2]) * u + c[:, 3]
            acc += poly * calc_real_spherical_harmonic(l, m, units)
        out[near] += acc
    return out


def make_random_tables(rng: np.random.Generator, l_max: int, n_table: int, n_rv: int = 201):
    """随机可微系数表（指数衰减到尾部，避免 ``r_cut`` 内截断干扰）。"""
    r_v = np.arange(n_rv, dtype=np.float64) * 0.05
    n_ch = (l_max + 1) ** 2
    values = rng.normal(size=(n_table, n_rv, n_ch)) * np.exp(-r_v)[:, None]
    stacked = np.stack(
        [CubicSpline(r_v, values[t], axis=0).c for t in range(n_table)], axis=0
    )
    return r_v, np.ascontiguousarray(np.transpose(stacked, (0, 3, 2, 1)))


def test_kernel_multipole_mode_matches_python_reference():
    rng = np.random.default_rng(11)
    r_v, coeffs = make_random_tables(rng, 3, 2)
    centers = rng.normal(scale=2.0, size=(6, 3))
    table_idx = np.array([0, 1, 1, 0, 1, 0], dtype=np.int64)
    points = rng.normal(scale=3.0, size=(160, 3))
    points[0] = centers[0]  # 零距离点：l>=1 球谐按公开零向量口径为 0
    got = KERNEL(points, centers, table_idx, r_v, coeffs, 3, 5.0, -0.13)
    want = python_sr_reference(points, centers, table_idx, r_v, coeffs, 3, 5.0, -0.13)
    assert got.shape == (160,)
    assert got.dtype == np.float64
    np.testing.assert_allclose(got, want, atol=1e-12, rtol=0.0)


def test_kernel_scalar_baseline_mode_matches_python_reference():
    rng = np.random.default_rng(17)
    r_v, coeffs = make_random_tables(rng, 0, 1, 101)
    assert coeffs.shape == (1, 1, 100, 4)
    centers = rng.normal(scale=1.5, size=(5, 3))
    table_idx = np.zeros(5, dtype=np.int64)
    points = rng.normal(scale=2.5, size=(120, 3))
    got = KERNEL(points, centers, table_idx, r_v, coeffs, 0, 3.0, 0.25)
    want = python_sr_reference(points, centers, table_idx, r_v, coeffs, 0, 3.0, 0.25)
    np.testing.assert_allclose(got, want, atol=1e-12, rtol=0.0)


def test_kernel_chunk_size_invariance():
    rng = np.random.default_rng(23)
    r_v, coeffs = make_random_tables(rng, 2, 2, 81)
    centers = rng.normal(scale=2.0, size=(4, 3))
    table_idx = np.array([0, 1, 0, 1], dtype=np.int64)
    points = rng.normal(scale=3.0, size=(77, 3))
    one = KERNEL(points, centers, table_idx, r_v, coeffs, 2, 4.0, -0.5, chunk_size=1)
    many = KERNEL(points, centers, table_idx, r_v, coeffs, 2, 4.0, -0.5, chunk_size=1024)
    np.testing.assert_allclose(one, many, atol=1e-13, rtol=0.0)


def test_kernel_rejects_bad_inputs():
    rng = np.random.default_rng(29)
    r_v, coeffs = make_random_tables(rng, 1, 1, 41)
    centers = np.zeros((2, 3))
    table_idx = np.zeros(2, dtype=np.int64)
    points = rng.normal(size=(8, 3))
    with pytest.raises(ValueError):  # 非 C 连续输入
        KERNEL(np.asfortranarray(points), centers, table_idx, r_v, coeffs, 1, 3.0, 0.0)
    with pytest.raises(ValueError):  # l_max 与 coeffs 通道数不匹配
        KERNEL(points, centers, table_idx, r_v, coeffs, 2, 3.0, 0.0)
    with pytest.raises(ValueError):  # 负 r_cut
        KERNEL(points, centers, table_idx, r_v, coeffs, 1, -1.0, 0.0)
    with pytest.raises(ValueError):  # r_v 非严格递增
        KERNEL(points, centers, table_idx, r_v[::-1].copy(), coeffs, 1, 3.0, 0.0)
    with pytest.raises(ValueError):  # 坏 shape
        KERNEL(points[:, :2], centers, table_idx, r_v, coeffs, 1, 3.0, 0.0)
    with pytest.raises(ValueError):  # 表索引越界
        KERNEL(points, centers, np.array([5, 0], dtype=np.int64), r_v, coeffs, 1, 3.0, 0.0)
    with pytest.raises(ValueError):  # chunk_size 非正
        KERNEL(points, centers, table_idx, r_v, coeffs, 1, 3.0, 0.0, chunk_size=0)
    with pytest.raises(ValueError):  # centers 行宽不是 3
        KERNEL(points, centers[:, :2].copy(), table_idx, r_v, coeffs, 1, 3.0, 0.0)
