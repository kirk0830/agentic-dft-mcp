"""AO 径向单测（wave-23/A1 阶段 1 后段）：k 空间球贝塞尔变换（FFT / 直接求积）+ R→0 极限。

门 1（阶段 1 判据）：采样解析高斯真值（``∫|χ|²r²dr=1`` 的高斯，``F_0`` 与重叠 ``e^{−αR²/2}``
有闭式）；``R→0`` 极限对解析式；FFT 与直接求积两条路径一致。
"""

from __future__ import annotations

import numpy as np
import pytest

from adm.ao.radial import (
    FFT_MAX_L,
    FFT_MIN_RADIUS,
    OPERATOR_OVERLAP,
    OPERATOR_KINETIC,
    _calc_profile_direct,
    _calc_profile_fft,
    calc_coupling_values,
    calc_k_grid,
    calc_profile_from_source,
    calc_radial_fourier,
    calc_trapezoid_weights,
)

ALPHA = 0.5
STEP = 0.01
RCUT = 7.0
N_POINTS = int(round(2.0 * RCUT / STEP)) + 1  # 表网格覆盖 [0, 2·rcut]


def _grid() -> np.ndarray:
    return np.arange(N_POINTS, dtype=np.float64) * STEP


def _gaussian_s(grid: np.ndarray) -> np.ndarray:
    values = np.exp(-ALPHA * grid**2)
    return values / np.sqrt(np.sum(values**2 * grid**2) * STEP)


def _gaussian_p(grid: np.ndarray) -> np.ndarray:
    values = grid * np.exp(-ALPHA * grid**2)
    return values / np.sqrt(np.sum(values**2 * grid**2) * STEP)


def test_k_grid_duality_and_weights():
    k_grid = calc_k_grid(STEP, N_POINTS)
    spacing = k_grid[1] - k_grid[0]
    assert STEP * spacing == pytest.approx(np.pi / (N_POINTS - 1), rel=1e-15)
    assert k_grid[0] == 0.0 and k_grid[-1] == pytest.approx(np.pi / STEP, rel=1e-12)
    weights = calc_trapezoid_weights(STEP, N_POINTS)
    assert weights[0] == pytest.approx(0.5 * STEP) and weights[-1] == pytest.approx(0.5 * STEP)
    assert weights.sum() == pytest.approx(STEP * (N_POINTS - 1), rel=1e-15)
    # 梯形规则对一次多项式精确：Σ w r = r_max²/2
    grid = _grid()
    assert float(weights @ grid) == pytest.approx(0.5 * (grid[-1]) ** 2, rel=1e-12)
    with pytest.raises(ValueError):
        calc_k_grid(0.0, 10)
    with pytest.raises(ValueError):
        calc_k_grid(0.01, 1)


def test_radial_fourier_matches_analytic_gaussian():
    """s 高斯：``F_0(k) = √(2/π)·N·√π/(4α^{3/2})·e^{−k²/(4α)}``（解析）。"""
    grid = _grid()
    values = _gaussian_s(grid)
    fourier = calc_radial_fourier(values, 0, STEP)
    k_grid = calc_k_grid(STEP, N_POINTS)
    amplitude = np.sqrt(2.0 / np.pi) * np.sum(values * grid**2 * STEP)  # F_0(0)
    analytic = amplitude * np.exp(-k_grid**2 / (4.0 * ALPHA))
    assert fourier[0] == pytest.approx(amplitude, rel=1e-14)
    assert np.allclose(fourier[:200], analytic[:200], rtol=1e-12, atol=1e-14)
    assert np.max(np.abs(fourier[k_grid < 5.0] - analytic[k_grid < 5.0])) < 1e-12


def test_radial_fourier_p_orbital_zero_at_origin_and_direct_fallback():
    """``F_1(0) = 0``；l ≥ 2 走直接求积（唯一球贝塞尔核）。"""
    grid = _grid()
    values = _gaussian_p(grid)
    fourier = calc_radial_fourier(values, 1, STEP)
    assert fourier[0] == 0.0
    k_grid = calc_k_grid(STEP, N_POINTS)
    from adm.scf.bessel import calc_spherical_bessel

    weights = calc_trapezoid_weights(STEP, N_POINTS)
    expected = np.sqrt(2.0 / np.pi) * (
        calc_spherical_bessel(1, np.outer(k_grid[:50], grid)) @ (weights * grid**2 * values)
    )
    assert np.allclose(fourier[:50], expected, rtol=1e-10, atol=1e-12)


def test_coupling_profile_equals_analytic_overlap_for_s_gaussians():
    """同 α 同 l=0 高斯对：重叠 ``S(R) = e^{−αR²/2}`` ⇒ 表值 ``G_0(R) = S(R)``。"""
    grid = _grid()
    values = _gaussian_s(grid)
    fourier = calc_radial_fourier(values, 0, STEP)
    profile = calc_coupling_values(fourier, fourier, 0, STEP, OPERATOR_OVERLAP)
    radius = grid
    analytic = np.exp(-ALPHA * radius**2 / 2.0)
    assert profile[0] == pytest.approx(1.0, abs=1e-12)
    mask = radius <= 5.0
    assert np.allclose(profile[mask], analytic[mask], rtol=1e-9, atol=1e-12)


def test_coupling_profile_kinetic_matches_analytic_gaussian():
    """动能：同 α s 高斯对 ``⟨χ|−∇²|χ(R)⟩`` 解析值（解析拉普拉斯后对 r 解析积分）。"""
    grid = _grid()
    values = _gaussian_s(grid)
    fourier = calc_radial_fourier(values, 0, STEP)
    profile = calc_coupling_values(fourier, fourier, 0, STEP, OPERATOR_KINETIC)
    # ⟨χ|−∇²|χ(R)⟩ = ∫ dk k⁴ F(k)² j_0(kR) 的解析式（高斯 FT 已知，k 积分高斯）：
    #   ∫_0^∞ k⁴ e^{−k²/(2α)} dk = (3/8)√π (2α)^{5/2} → R=0 归一值
    k_grid = calc_k_grid(STEP, N_POINTS)
    value_at_zero = (
        np.sum(calc_trapezoid_weights(k_grid[1], N_POINTS) * k_grid**4
               * fourier**2)
    )
    assert profile[0] == pytest.approx(value_at_zero, rel=1e-12)
    assert profile[0] == pytest.approx(3.0 * ALPHA, rel=1e-8)  # ⟨−∇²⟩ = 3α
    assert profile[0] / profile[grid <= 5.0][1] > 0.0
    assert np.isfinite(profile).all()


def test_fft_path_and_direct_path_agree_for_l_zero_and_one():
    """FFT 正弦/余弦路径与直接求积回退对同一离散求和等价（l = 0, 1）。"""
    grid = _grid()
    values = _gaussian_s(grid)
    fourier = calc_radial_fourier(values, 0, STEP)
    k_grid = calc_k_grid(STEP, N_POINTS)
    weights = calc_trapezoid_weights(k_grid[1], N_POINTS)
    source = weights * k_grid**2 * fourier * fourier
    radii = grid[1:]
    for angular in (0, 1):
        fft_values = _calc_profile_fft(source, angular, STEP, radii)
        direct_values = _calc_profile_direct(source, angular, k_grid, radii)
        scale = np.maximum(np.abs(direct_values), 1e-12)
        assert np.allclose(fft_values, direct_values, rtol=1e-10, atol=1e-12), (
            angular,
            float(np.max(np.abs(fft_values - direct_values) / scale)),
        )
    assert FFT_MAX_L == 1


def test_profile_switches_to_direct_path_below_fft_minimum_radius():
    """``R < FFT_MIN_RADIUS`` 时走直接求积（小 R 公式 1/R³ 抵消不稳）。"""
    assert FFT_MIN_RADIUS > 0.0
    fine_step = 1e-4  # radial[1] = 1e-4 < FFT_MIN_RADIUS ⇒ 走直接求积
    fine_points = N_POINTS
    grid = np.arange(fine_points, dtype=np.float64) * fine_step
    rcut_step = np.pi / ((fine_points - 1) * fine_step)
    assert grid[1] < FFT_MIN_RADIUS and rcut_step > 0.0
    values = np.exp(-ALPHA * grid**2)
    values /= np.sqrt(np.sum(values**2 * grid**2) * fine_step)
    fourier = calc_radial_fourier(values, 0, fine_step)
    k_grid = calc_k_grid(fine_step, fine_points)
    weights = calc_trapezoid_weights(k_grid[1], fine_points)
    source = weights * k_grid**2 * fourier * fourier
    profile = calc_profile_from_source(source, 1, fine_step)
    direct = _calc_profile_direct(source, 1, k_grid, grid[1:])
    assert np.allclose(profile[1:], direct, rtol=1e-12, atol=1e-14)


def test_profile_r_zero_limit_matches_radial_overlap():
    """``G_0(0) = ∫ r²dr χ_a χ_b``（Parseval）+ ``l ≥ 1`` 的 ``(2l+1)!!`` 因子。"""
    grid = _grid()
    first = _gaussian_s(grid)
    second = _gaussian_p(grid)
    fourier_first = calc_radial_fourier(first, 0, STEP)
    fourier_second = calc_radial_fourier(second, 1, STEP)
    profile_ss = calc_coupling_values(fourier_first, fourier_first, 0, STEP, OPERATOR_OVERLAP)
    assert profile_ss[0] == pytest.approx(float(np.sum(grid**2 * first * first * STEP)), rel=1e-12)
    k_grid = calc_k_grid(STEP, N_POINTS)
    weights = calc_trapezoid_weights(k_grid[1], N_POINTS)
    for angular in range(0, 4):
        profile = calc_coupling_values(
            fourier_first, fourier_second, angular, STEP, OPERATOR_OVERLAP
        )
        double_factorial = 1.0
        for step in range(1, angular + 1):
            double_factorial *= 2.0 * step + 1.0
        expected = float(
            np.sum(weights * k_grid ** (angular + 2) * fourier_first * fourier_second)
        ) / double_factorial
        assert profile[0] == pytest.approx(expected, rel=1e-12)


def test_coupling_values_rejects_bad_input():
    grid = _grid()
    fourier = calc_radial_fourier(_gaussian_s(grid), 0, STEP)
    with pytest.raises(ValueError):
        calc_coupling_values(fourier, fourier, 0, STEP, "unknown-operator")
    with pytest.raises(ValueError):
        calc_coupling_values(fourier, fourier, -1, STEP, OPERATOR_OVERLAP)
    with pytest.raises(ValueError):
        calc_coupling_values(fourier, fourier[:10], 0, STEP, OPERATOR_OVERLAP)
    with pytest.raises(ValueError):
        calc_radial_fourier(np.zeros(1), 0, STEP)
    with pytest.raises(ValueError):
        calc_radial_fourier(np.zeros((2, 2)), 0, STEP)
