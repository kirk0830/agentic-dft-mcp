"""AO 角向单测（wave-23/A1 阶段 1 前段）：实 Gaunt（Lebedev）+ 正则立体谐。

门 1（阶段 1 判据）：角向积分对**解析 Gaunt 特殊值**；选择规则违例恒 0。
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.special import sph_harm_y

from adm.ao.angular import LEBEDEV_ORDERS, build_gaunt_table, calc_solid_harmonic
from adm.scf.quadrature import build_lebedev_grid

GAUNT_LIMIT = 2


@pytest.fixture(scope="module")
def gaunt() -> dict:
    return build_gaunt_table(GAUNT_LIMIT)


def _entry(gaunt, l1, m1, l2, m2, l3, m3) -> float:
    return float(gaunt[(l1, l2, l3)][m1 + l1, m2 + l2, m3 + l3])


def test_gaunt_for_y00_equals_one_over_sqrt_four_pi(gaunt):
    y00 = 1.0 / np.sqrt(4.0 * np.pi)
    assert _entry(gaunt, 0, 0, 0, 0, 0, 0) == pytest.approx(y00, abs=1e-15)
    for angular in range(1, GAUNT_LIMIT + 1):
        for magnetic in range(-angular, angular + 1):
            assert _entry(gaunt, angular, magnetic, angular, magnetic, 0, 0) == pytest.approx(
                y00, abs=1e-14
            )


def test_gaunt_analytic_low_degree_value(gaunt):
    """``∫ y10·y10·y20 dΩ`` 解析值：``(3/4π)·√(5/16π)·2π·∫_{-1}^1 u²(3u²−1)du``。"""
    coefficient = (3.0 / (4.0 * np.pi)) * np.sqrt(5.0 / (16.0 * np.pi)) * 2.0 * np.pi
    analytic = coefficient * (3.0 * 2.0 / 5.0 - 2.0 / 3.0)
    assert _entry(gaunt, 1, 0, 1, 0, 2, 0) == pytest.approx(analytic, abs=1e-14)


def test_gaunt_orthogonality_kills_cross_magnetic_terms(gaunt):
    """``∫ y_{1,1}·y_{1,−1}·y_{0,0} = 0``（不同 m 的实球谐正交）。"""
    assert _entry(gaunt, 1, 1, 1, -1, 0, 0) == 0.0


def test_gaunt_table_covers_only_allowed_triples(gaunt):
    """表只含三角条件 + 偶宇称三元组（其他组合不建表）。"""
    expected = {
        (l1, l2, l3)
        for l1 in range(GAUNT_LIMIT + 1)
        for l2 in range(GAUNT_LIMIT + 1)
        for l3 in range(abs(l1 - l2), l1 + l2 + 1, 2)
    }
    assert set(gaunt) == expected
    for key, block in gaunt.items():
        l1, l2, l3 = key
        assert block.shape == (2 * l1 + 1, 2 * l2 + 1, 2 * l3 + 1)
        assert np.all(np.isfinite(block))


def test_gaunt_m_selection_rule_gives_exact_zeros(gaunt):
    """``|m3| ∉ {|m1|+|m2|, ||m1|−|m2||}`` 的元**精确** 0（稀疏性判据）。"""
    for (l1, l2, l3), block in gaunt.items():
        m1 = np.arange(-l1, l1 + 1)[:, None, None]
        m2 = np.arange(-l2, l2 + 1)[None, :, None]
        m3 = np.arange(-l3, l3 + 1)[None, None, :]
        allowed = (
            (np.abs(m3) == np.abs(m1) + np.abs(m2))
            | (np.abs(m3) == np.abs(np.abs(m1) - np.abs(m2)))
        )
        assert np.all(block[~allowed] == 0.0)
        assert np.any(block[allowed] != 0.0)


def test_gaunt_is_symmetric_under_permutation(gaunt):
    """三个球谐乘积的积分对 (l,m) 三元组全对称。"""
    for (l1, l2, l3), block in gaunt.items():
        if (l2, l1, l3) not in gaunt:
            continue
        transposed = np.transpose(block, (1, 0, 2))
        assert np.allclose(gaunt[(l2, l1, l3)], transposed, rtol=0.0, atol=1e-14)
        if (l1, l3, l2) in gaunt and (l3, l1, l2) in gaunt:
            reordered = np.transpose(block, (0, 2, 1))
            assert np.allclose(gaunt[(l1, l3, l2)], reordered, rtol=0.0, atol=1e-14)


def test_gaunt_matches_repo_harmonic_convention():
    """系数继承本仓球谐约定：``y_repo = (−1)^|m| y_scipy``（CS 相位差的直接证据）。"""
    points, _ = build_lebedev_grid(11)
    theta = np.arccos(np.clip(points[:, 2], -1.0, 1.0))
    phi = np.arctan2(points[:, 1], points[:, 0])
    for angular in range(0, 3):
        for magnetic in range(-angular, angular + 1):
            scipy_value = sph_harm_y(angular, abs(magnetic), theta, phi)
            if magnetic > 0:
                reference = np.sqrt(2.0) * scipy_value.real
            elif magnetic < 0:
                reference = np.sqrt(2.0) * scipy_value.imag
            else:
                reference = scipy_value.real
            repo = calc_solid_harmonic(angular, points)[:, magnetic + angular]
            sign = (-1) ** abs(magnetic)
            assert np.allclose(repo, sign * reference, rtol=0.0, atol=1e-13)


def test_solid_harmonic_is_homogeneous_degree_l():
    direction = np.array([[0.3, -0.4, 0.87]])
    direction = direction / np.linalg.norm(direction)
    for angular in range(0, 4):
        base = calc_solid_harmonic(angular, direction)[0]
        for scale in (0.5, 2.0, 3.7):
            scaled = calc_solid_harmonic(angular, scale * direction)[0]
            assert np.allclose(scaled, base * scale**angular, rtol=1e-13, atol=1e-15)
    zero = calc_solid_harmonic(2, np.zeros((1, 3)))[0]
    assert np.all(zero == 0.0)
    assert calc_solid_harmonic(0, np.zeros((1, 3)))[0, 0] == pytest.approx(
        1.0 / np.sqrt(4.0 * np.pi), abs=1e-15
    )


def test_lebedev_order_q_is_exact_to_degree_q():
    """``lebedev_rule(order)`` 的多项式精确次数 = ``order``（Gaunt order 选择的依据）。

    奇 order（3/7/11/17/31）：``order−1`` 次（偶）精确，``order+1`` 次（偶）不再精确。
    """
    for order in (3, 7, 11, 17, 31):
        points, weights = build_lebedev_grid(order)
        exact = float(np.sum(weights * points[:, 0] ** (order - 1)))
        assert exact == pytest.approx(4.0 * np.pi / order, abs=1e-12)
        failed = float(np.sum(weights * points[:, 0] ** (order + 1)))
        assert abs(failed - 4.0 * np.pi / (order + 2)) > 1e-12
    assert LEBEDEV_ORDERS == tuple(sorted(LEBEDEV_ORDERS))
    assert build_lebedev_grid(LEBEDEV_ORDERS[-1])[1].sum() == pytest.approx(4.0 * np.pi, abs=1e-12)


def test_build_gaunt_table_rejects_bad_limit():
    with pytest.raises(ValueError):
        build_gaunt_table(-1)
    with pytest.raises(ValueError):
        build_gaunt_table(1.5)
    with pytest.raises(ValueError):
        build_gaunt_table(True)


def test_gaunt_zero_threshold_separates_zeros_from_nonzeros():
    """数值零阈值与真非零元之间有明显间隙（阈值取值依据）。"""
    table = build_gaunt_table(4)
    magnitudes = np.abs(np.concatenate([block.ravel() for block in table.values()]))
    magnitudes = magnitudes[magnitudes > 0.0]
    assert magnitudes[magnitudes <= 1e-12].size == 0 or magnitudes[magnitudes <= 1e-12].max() <= 1e-15
    assert np.sum((magnitudes > 1e-12) & (magnitudes < 1e-3)) == 0
    assert magnitudes[magnitudes > 1e-12].min() > 1e-3
