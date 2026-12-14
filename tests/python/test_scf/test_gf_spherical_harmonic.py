"""一般 l 实球谐（ADR-0052 D2 convention）验收：l≤2 笛卡尔锚点 + 正交归一数值积分 + l≤1 与 kb 一致。"""

import numpy as np
import pytest

from adm.scf import calc_real_spherical_harmonic
from adm.scf.kb import _real_spherical_harmonic


@pytest.fixture
def unit_vectors():
    """非轴对齐单位方向（避免 x/y/z 分量为零掩盖 m 错位）。"""
    raw = np.array([
        [0.3, 0.4, 0.5],
        [-0.2, 0.5, 0.8],
        [0.6, -0.7, 0.2],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 0.0],
    ])
    return raw / np.linalg.norm(raw, axis=1, keepdims=True)


def test_l01_matches_kb_private_helper(unit_vectors):
    """l≤1 对 kb.py 私有 helper ≤1e-15（kb.py 本卡一字不动）。"""
    for angular_momentum in (0, 1):
        for magnetic in range(-angular_momentum, angular_momentum + 1):
            actual = calc_real_spherical_harmonic(angular_momentum, magnetic, unit_vectors)
            expected = _real_spherical_harmonic(angular_momentum, magnetic, unit_vectors)
            assert np.max(np.abs(actual - expected)) <= 1e-15


def test_l0_l1_cartesian_anchors(unit_vectors):
    """l=0：1/√(4π)；l=1 (m=−1,0,+1)=√(3/4π)·(y,z,x)/r（全正号）。"""
    x, y, z = unit_vectors.T
    np.testing.assert_allclose(
        calc_real_spherical_harmonic(0, 0, unit_vectors),
        np.full(unit_vectors.shape[0], 1.0 / np.sqrt(4.0 * np.pi)),
        rtol=1e-14,
    )
    factor = np.sqrt(3.0 / (4.0 * np.pi))
    for magnetic, component in ((-1, y), (0, z), (1, x)):
        np.testing.assert_allclose(
            calc_real_spherical_harmonic(1, magnetic, unit_vectors),
            factor * component,
            rtol=1e-14,
            atol=1e-15,
        )


def test_l2_cartesian_anchors(unit_vectors):
    """l=2 (m=−2,−1,0,+1,+2) = (xy, yz, (3z²−r²)/2, xz, (x²−y²)/2)/r² 乘 D2 归一常数。"""
    x, y, z = unit_vectors.T
    one = np.ones_like(x)  # 单位向量 r²=1
    anchors = {
        -2: np.sqrt(15.0 / (4.0 * np.pi)) * x * y / one,
        -1: np.sqrt(15.0 / (4.0 * np.pi)) * y * z / one,
        0: np.sqrt(5.0 / (4.0 * np.pi)) * (3.0 * z**2 - one) / (2.0 * one),
        1: np.sqrt(15.0 / (4.0 * np.pi)) * x * z / one,
        2: np.sqrt(15.0 / (4.0 * np.pi)) * (x**2 - y**2) / (2.0 * one),
    }
    for magnetic, expected in anchors.items():
        actual = calc_real_spherical_harmonic(2, magnetic, unit_vectors)
        np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=1e-15)


def test_orthonormality_numerical_integration():
    """∫y_lm·y_l'm' dΩ = δ_mm'（cosθ Gauss-Legendre × φ 均匀，l≤4，rtol≤1e-12）。"""
    n_theta, n_phi = 200, 400
    cos_theta, weight_theta = np.polynomial.legendre.leggauss(n_theta)
    phi = (np.arange(n_phi) + 0.5) * 2.0 * np.pi / n_phi
    sin_theta = np.sqrt(1.0 - cos_theta**2)
    directions = np.stack([
        np.outer(sin_theta, np.cos(phi)),
        np.outer(sin_theta, np.sin(phi)),
        np.outer(cos_theta, np.ones(n_phi)),
    ], axis=-1).reshape(-1, 3)
    d_phi = 2.0 * np.pi / n_phi
    for angular_momentum in range(0, 5):
        harmonics = {
            magnetic: calc_real_spherical_harmonic(
                angular_momentum, magnetic, directions
            ).reshape(n_theta, n_phi)
            for magnetic in range(-angular_momentum, angular_momentum + 1)
        }
        for left, left_values in harmonics.items():
            for right, right_values in harmonics.items():
                integral = np.sum(weight_theta[:, None] * left_values * right_values) * d_phi
                expected = 1.0 if left == right else 0.0
                np.testing.assert_allclose(integral, expected, rtol=1e-12, atol=1e-12)


def test_invalid_quantum_numbers_raise(unit_vectors):
    """负 l / |m|>l / 形状非法显式报错。"""
    with pytest.raises(ValueError, match="l>=0"):
        calc_real_spherical_harmonic(-1, 0, unit_vectors)
    with pytest.raises(ValueError, match="\\|m\\|<=l"):
        calc_real_spherical_harmonic(1, 2, unit_vectors)
    with pytest.raises(ValueError, match="n, 3"):
        calc_real_spherical_harmonic(0, 0, np.ones((3, 2)))


def test_zero_vector_l_ge_1_zeroed_l0_isotropic():
    """零向量（G+k=0，取向无定义）：l≥1 → 0，l=0 → 各向同性常数（C++ 权威契约对齐）。"""
    directions = np.array([[0.0, 0.0, 0.0], [-0.0, 0.0, -0.0], [0.0, 0.0, 1.0]])
    constant = 1.0 / np.sqrt(4.0 * np.pi)
    harmonic_zero = calc_real_spherical_harmonic(0, 0, directions)
    np.testing.assert_array_equal(harmonic_zero[:2], np.full(2, constant))
    assert harmonic_zero[2] == pytest.approx(constant, rel=1e-15)
    for angular_momentum in (1, 2, 3):
        for magnetic in range(-angular_momentum, angular_momentum + 1):
            values = calc_real_spherical_harmonic(
                angular_momentum, magnetic, directions
            )
            assert values[0] == 0.0, (angular_momentum, magnetic)
            assert values[1] == 0.0, (angular_momentum, magnetic)
            assert np.isfinite(values[2]), (angular_momentum, magnetic)
