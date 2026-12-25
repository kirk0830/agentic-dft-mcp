"""dr2 能量型密度残差原语（``adm.session.calc_density_residual_energy``）的解析/边界门。

物理：``dr2 = E_H[Δρ] = ½·Ω·Re⟨Δρ(G), vh_Δρ(G)⟩``（Hartree，**未**÷电子数；``G = 0`` 排除）。

解析锚点（独立于实现）：立方/任意晶格网格上单模 ``Δρ(r) = A·cos(G0·r)``（``G0`` ＝ 倒格基矢
``b_1``，Miller (1,0,0)）→ 离散 FT 只有 ``±G0`` 两个系数 ``A/2`` ⇒
``dr2 = ½·Ω·(4π/|G0|²)·2·(A/2)² = π·Ω·A²/|G0|²``。另加逐 G 稠密求和对照与边界门
（``G=0`` 平移不变、零密度、二次型对称、``nspin=2`` 总密度口径、入参形状校验、驻留场不被覆写）。
"""

from __future__ import annotations

import numpy as np
import pytest

from adm.scf import calc_vhartree, enumerate_planewaves, fft_grid_to_g
from adm.scf.residual_energy import (
    calc_density_residual_energy as calc_shared_residual_energy,
)
from adm.scf.residual_energy import calc_hartree_energy
from adm.session import calc_density_residual_energy
from adm.session._layout import mesh_point_count
from si_fixtures import SI_CELL_BOHR, SI_CUTOFF_HARTREE, make_session

#: 解析/稠密对照的相对容差（同一公式两条实现：numpy FFT 求和 vs 闭式，实测 ~1e-16）。
ANALYTIC_RTOL = 1e-12


@pytest.fixture(scope="module")
def grid():
    """只做 setup 的 Si threads 轨会话（dr2 只需网格几何：npt/grid_shape/volume/G 网格）。"""
    session = make_session()
    yield session
    session.clean()


def _cosine_density(session, amplitude: float, offset: float = 0.0) -> np.ndarray:
    """C-order 全网格单模 ``A·cos(2π x/nx) + offset``（Miller (1,0,0) 模）。"""
    nx, ny, nz = int(session.ngrid_x), int(session.ngrid_y), int(session.ngrid_z)
    phase = 2.0 * np.pi * np.arange(nx, dtype=np.float64) / nx
    profile = amplitude * np.cos(phase) + offset
    return (profile[:, None, None] * np.ones((1, ny, nz))).reshape(-1)


def test_single_mode_matches_analytic(grid) -> None:
    """单模解析锚点：``dr2 = π·Ω·A²/|b_1|²``。"""
    reciprocal = np.asarray(grid.reciprocal(), dtype=np.float64).reshape(3, 3)
    g0_squared = float(reciprocal[0] @ reciprocal[0])
    amplitude = 2.5
    npt = mesh_point_count(grid)
    delta = _cosine_density(grid, amplitude)
    dr2 = calc_density_residual_energy(grid, delta, np.zeros(npt))
    expected = np.pi * float(grid.volume) * amplitude**2 / g0_squared
    assert dr2 == pytest.approx(expected, rel=ANALYTIC_RTOL, abs=0.0)


def test_matches_dense_coulomb_sum(grid) -> None:
    """独立稠密参考：逐 G 求 ``½·Ω·Σ_{G≠0}(4π/|G|²)|Δρ(G)|²``（QE 原式）。"""
    pws = enumerate_planewaves(SI_CELL_BOHR, SI_CUTOFF_HARTREE)
    assert tuple(pws["grid_shape"]) == (grid.ngrid_x, grid.ngrid_y, grid.ngrid_z)
    npt = mesh_point_count(grid)
    rng = np.random.default_rng(20261225)
    rho_out = 0.75 + 0.05 * rng.normal(size=npt)
    rho_in = 0.5 + 0.02 * rng.normal(size=npt)
    dr2 = calc_density_residual_energy(grid, rho_out, rho_in)
    rho_g = np.asarray(fft_grid_to_g(rho_out - rho_in, tuple(pws["grid_shape"])))
    g2 = np.asarray(pws["g2"], dtype=np.float64)
    nonzero = g2 > 0.0
    expected = 0.5 * float(grid.volume) * 4.0 * np.pi * float(
        np.sum(np.abs(rho_g[nonzero]) ** 2 / g2[nonzero])
    )
    assert dr2 == pytest.approx(expected, rel=ANALYTIC_RTOL, abs=0.0)


def test_g_zero_component_is_excluded(grid) -> None:
    """``G = 0`` 排除：给 Δρ 加任意常数平移不改变 dr2。"""
    npt = mesh_point_count(grid)
    delta = _cosine_density(grid, 1.75)
    baseline = calc_density_residual_energy(grid, delta, np.zeros(npt))
    shifted = calc_density_residual_energy(grid, delta + 3.25, np.zeros(npt))
    assert shifted == pytest.approx(baseline, rel=ANALYTIC_RTOL, abs=0.0)


def test_zero_density_is_zero(grid) -> None:
    """零密度残差（``rho_out == rho_in``）恒 0。"""
    npt = mesh_point_count(grid)
    density = _cosine_density(grid, 2.0, offset=0.5)
    assert calc_density_residual_energy(grid, density, density) == 0.0


def test_quadratic_form_is_sign_symmetric(grid) -> None:
    """二次型对称：``dr2(−Δρ) == dr2(Δρ)``。"""
    npt = mesh_point_count(grid)
    rho_out = _cosine_density(grid, 1.5, offset=0.25)
    rho_in = _cosine_density(grid, -0.5, offset=0.5)
    forward = calc_density_residual_energy(grid, rho_out, rho_in)
    backward = calc_density_residual_energy(grid, rho_in, rho_out)
    assert forward > 0.0
    assert backward == pytest.approx(forward, rel=ANALYTIC_RTOL, abs=0.0)


def test_spin_input_uses_total_density(grid) -> None:
    """``nspin = 2`` 输入按**总密度**计 dr2（QE 磁化 λ=1 项未实现，登记延伸）。"""
    npt = mesh_point_count(grid)
    rng = np.random.default_rng(7)
    out_spin = np.stack([0.6 + 0.03 * rng.normal(size=npt), 0.4 + 0.03 * rng.normal(size=npt)], -1)
    in_spin = np.stack([0.55 + 0.02 * rng.normal(size=npt), 0.35 + 0.02 * rng.normal(size=npt)], -1)
    spin_value = calc_density_residual_energy(grid, out_spin, in_spin)
    total_value = calc_density_residual_energy(
        grid, out_spin.sum(axis=-1), in_spin.sum(axis=-1)
    )
    assert spin_value == total_value


def test_does_not_touch_resident_fields() -> None:
    """不覆写驻留场：``rho_g()`` / ``rho_complex()`` 在 dr2 前后逐位不变（防 clobber 的守卫）。"""
    session = make_session()
    try:
        npt = mesh_point_count(session)
        session.allocate_rho()
        marker_complex = np.full(npt, 0.25 + 0.125j, dtype=np.complex128)
        marker_g = np.arange(npt, dtype=np.float64) + 1j * (0.5 * np.arange(npt, dtype=np.float64))
        session.push_rho_complex(marker_complex)
        session.push_rho_g(marker_g)
        delta = _cosine_density(session, 1.25)
        value = calc_density_residual_energy(session, delta, np.zeros(npt))
        assert value > 0.0
        assert np.array_equal(np.asarray(session.rho_complex()), marker_complex)
        assert np.array_equal(np.asarray(session.rho_g()), marker_g)
    finally:
        session.clean()


@pytest.mark.parametrize("shape_kind", ("short", "long", "three_channels", "scalar"))
def test_rejects_bad_density_shape(grid, shape_kind: str) -> None:
    """形状不符显式 ``ValueError``（不静默展平/截断）。"""
    npt = mesh_point_count(grid)
    bad = {
        "short": np.zeros(npt - 1),
        "long": np.zeros(npt + 1),
        "three_channels": np.zeros((npt, 3)),
        "scalar": np.zeros(()),
    }[shape_kind]
    with pytest.raises(ValueError):
        calc_density_residual_energy(grid, bad, np.zeros(npt))


def test_shared_kernel_matches_session_primitive_and_hartree_quadratic(grid) -> None:
    """scf 层共享 dr2 纯核（session/run 同消费）与 session 原语／E_H 二次型逐式一致。"""
    pws = enumerate_planewaves(SI_CELL_BOHR, SI_CUTOFF_HARTREE)
    grid_shape = tuple(pws["grid_shape"])
    npt = mesh_point_count(grid)
    rng = np.random.default_rng(20261225)
    rho_out = 0.6 + 0.04 * rng.normal(size=npt)
    rho_in = 0.5 + 0.03 * rng.normal(size=npt)
    difference = rho_out - rho_in
    g2 = np.asarray(pws["g2"], dtype=np.float64)
    volume = float(grid.volume)
    shared = calc_shared_residual_energy(difference, grid_shape, g2, volume)
    primitive = calc_density_residual_energy(grid, rho_out, rho_in)
    assert shared == pytest.approx(primitive, rel=ANALYTIC_RTOL, abs=0.0)
    rho_g = np.asarray(fft_grid_to_g(difference, grid_shape), dtype=np.complex128)
    vh_g = calc_vhartree(rho_g, g2)
    assert calc_hartree_energy(rho_g, vh_g, volume) == pytest.approx(
        0.5 * volume * float(np.real(np.vdot(rho_g, vh_g))), rel=ANALYTIC_RTOL, abs=0.0
    )
