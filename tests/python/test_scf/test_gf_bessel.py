"""通用 j_l（ADR-0052 D3）参考实现验收：对 scipy 交叉 + l=0,1 旧路径逐位哨兵。

``l=1`` 旧路径在 ``x≈1e-8..3e-2`` 有既已存在的相消误差（逐位锁定不可改），
故 tight scipy 对照的 x 网格避开该窄带；``l≥2`` 的新级数/递推分支覆盖含 1e-8 的全程。
"""

import numpy as np
import pytest
from scipy.special import spherical_jn

from adm.scf import calc_spherical_bessel


#: l=0,1 旧路径逐位哨兵可用的 x 网格（避开 l=1 闭式的相消窄带 1e-8..3e-2）。
LEGACY_SAFE_X = np.array([0.0, 1e-12, 1e-9, 0.1, 0.5, 1.0, 5.0, 20.0, 100.0])
#: l≥2 通用分支全程网格（含 0、1e-8 小 x 级数分支、x~100 大 x 递推分支）。
GENERAL_X = np.array([0.0, 1e-8, 1e-5, 1e-3, 0.01, 0.5, 1.0, 5.0, 20.0, 100.0])


def test_general_l_matches_scipy_spherical_jn():
    """l=2..20 × 全程网格对 scipy rtol≤1e-12（含 x=0 解析极限）。"""
    for angular_momentum in range(2, 21):
        actual = calc_spherical_bessel(angular_momentum, GENERAL_X)
        expected = spherical_jn(angular_momentum, GENERAL_X)
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-13)


def test_legacy_l01_still_matches_scipy_on_safe_grid():
    """l=0,1 旧路径在避相消网格上仍对 scipy rtol≤1e-12。"""
    for angular_momentum in (0, 1):
        actual = calc_spherical_bessel(angular_momentum, LEGACY_SAFE_X)
        expected = spherical_jn(angular_momentum, LEGACY_SAFE_X)
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-13)


def test_legacy_l01_paths_are_bitwise_unchanged():
    """l=0,1 分支与旧实现逐位 array_equal（golden 硬门）。"""
    values = np.linspace(0.0, 100.0, 501)
    expected_j0 = np.sinc(values / np.pi)
    near_zero = np.abs(values) < 1e-8
    safe = np.where(near_zero, 1.0, values)
    expected_j1 = np.sin(safe) / safe**2 - np.cos(safe) / safe
    expected_j1[near_zero] = values[near_zero] / 3.0
    assert np.array_equal(calc_spherical_bessel(0, values), expected_j0)
    assert np.array_equal(calc_spherical_bessel(1, values), expected_j1)


def test_general_l_zero_limit_is_exact():
    """x=0：j₀(0)=1，l≥1 取 0（不产生 NaN）。"""
    zero = np.array([0.0])
    assert calc_spherical_bessel(0, zero)[0] == pytest.approx(1.0)
    for angular_momentum in range(1, 21):
        assert calc_spherical_bessel(angular_momentum, zero)[0] == 0.0


def test_invalid_arguments_raise_value_error():
    """负 l / 负 x 显式报错（本仓库消费者恒给非负自变量）。"""
    with pytest.raises(ValueError, match="l>=0"):
        calc_spherical_bessel(-1, np.array([1.0]))
    with pytest.raises(ValueError, match="x>=0"):
        calc_spherical_bessel(2, np.array([-1.0]))
