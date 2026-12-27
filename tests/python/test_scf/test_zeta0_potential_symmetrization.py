"""ζ=0 精确自旋对称化 XC 势（ADR-0082 D14）的单元门。

被测：``adm.scf.potential`` 的判据/对称化辅助（``_closed_shell_density`` /
``_symmetrize_closed_shell_potential`` / ``_symmetrize_closed_shell_sigma_potential``）、两个自旋
XC 核（``calc_exc_vxc_lda_spin`` / ``calc_exc_vxc_gga_spin_libxc``）与应力通量场
``adm.scf.stress_xc_spin.gga_flux_field`` 的对称化接线。

契约（ADR-0082 D14，用户裁决）：
- **仅严格 ζ=0**（``nspin=2`` 且 ``ρ_up == ρ_down`` **逐位**）两通道取平均——恢复闭壳层本应有的
  物理自旋对称不变量（libxc 7.2.1 ``GGA_C_PBE`` 在 ζ=0 给 ``vrho_up/vrho_down`` ≤1 ulp 的数值
  伪影，经 Davidson 放大成假磁化）；判据是位相等不是容差，任何真磁体系（ζ≠0，哪怕只差 1 ulp）
  与 ``nspin=1`` **逐位不变**。
"""

import numpy as np
import pytest

from adm.scf import calc_grid_gradient, libxc
from adm.scf.potential import (
    _closed_shell_density,
    _symmetrize_closed_shell_potential,
    _symmetrize_closed_shell_sigma_potential,
    calc_exc_vxc_gga_spin_libxc,
    calc_exc_vxc_lda_spin,
)
from adm.scf.stress_xc_spin import gga_flux_field

try:
    libxc.library_path()
    _HAS_LIBXC = True
except OSError:  # 依赖前缀缺失：libxc 端到端用例跳过（判据/辅助用例仍跑）
    _HAS_LIBXC = False

needs_libxc = pytest.mark.skipif(not _HAS_LIBXC, reason="找不到 C libxc（libxc.so.15）")

#: 真空判据（与内核逐字一致）：总密度 ρ_up + ρ_down > 1e-14 才占据。
VACUUM_THRESHOLD = 1e-14


def _cubic_grid(npts):
    """a = 2π（Bohr）立方晶胞 + (nz,ny,nx) 网格：返回 (coords, g_cart, grid_shape)。"""
    shape = (npts, npts, npts)
    spacing = 2.0 * np.pi / npts
    axes = [np.arange(npts) * spacing for _ in range(3)]
    coords = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    frequencies = [np.rint(np.fft.fftfreq(npts) * npts).astype(np.int64) for _ in range(3)]
    triples = np.stack(np.meshgrid(*frequencies, indexing="ij"), axis=-1).reshape(-1, 3)
    return coords, triples.astype(np.float64), shape


COORDS, G_CART, GRID_SHAPE = _cubic_grid(5)
NPT = COORDS.shape[0]


def _smooth_total(coords):
    """光滑正总密度（与 ``test_potential_gga_spin`` 同一形态）。"""
    return 1.0 + 0.4 * np.cos(coords[:, 0]) + 0.2 * np.cos(coords[:, 1] + coords[:, 2])


def _equal_channel_density():
    total = _smooth_total(COORDS)
    return np.stack([total / 2.0, total / 2.0], axis=-1)


# --------------------------------------------------------------------- 判据与辅助：严格 ζ=0
def test_closed_shell_predicate_is_strict_bitwise_zeta_zero():
    """判据是**逐位**相等（零容差）：1 ulp 的通道差即判否，nspin=1 也判否。"""
    values = np.linspace(0.1, 2.0, 32)
    equal = np.stack([values, values], axis=-1)
    assert _closed_shell_density(equal)
    one_ulp = equal.copy()
    one_ulp[7, 1] = np.nextafter(one_ulp[7, 1], np.inf)
    assert not _closed_shell_density(one_ulp)
    assert not _closed_shell_density(values[:, None])


def test_symmetrize_helpers_are_noops_outside_strict_zeta_zero():
    """真磁（1 ulp 差）与 nspin=1：辅助原样返回（逐位），不平均、不复制。"""
    values = np.linspace(0.1, 2.0, 32)
    equal = np.stack([values, values], axis=-1)
    one_ulp = equal.copy()
    one_ulp[7, 1] = np.nextafter(one_ulp[7, 1], np.inf)
    potential = np.stack([values * 0.5, values * 0.5], axis=-1)
    potential[7, 1] = np.nextafter(potential[7, 1], np.inf)
    assert _symmetrize_closed_shell_potential(one_ulp, potential) is potential
    single = np.stack([potential[:, 0]], axis=-1)
    assert _symmetrize_closed_shell_potential(values[:, None], single) is single
    sigma_potential = np.stack([values, 2.0 * values, values], axis=-1)
    sigma_potential[3, 0] = np.nextafter(sigma_potential[3, 0], np.inf)
    assert _symmetrize_closed_shell_sigma_potential(one_ulp, sigma_potential) is sigma_potential
    assert _symmetrize_closed_shell_sigma_potential(values[:, None], sigma_potential) is (
        sigma_potential
    )


def test_symmetrize_helpers_average_channels_at_strict_zeta_zero():
    """严格 ζ=0：两通道取平均（``0.5·(a+b)``）；σ 只平均 ``uu/dd``，``ud`` 不动。"""
    values = np.linspace(0.1, 2.0, 32)
    equal = np.stack([values, values], axis=-1)
    asymmetric = np.stack([values, values + 1.0], axis=-1)
    symmetrized = _symmetrize_closed_shell_potential(equal, asymmetric)
    expected = 0.5 * (asymmetric[:, 0] + asymmetric[:, 1])
    assert np.array_equal(symmetrized[:, 0], expected)
    assert np.array_equal(symmetrized[:, 0], symmetrized[:, 1])
    sigma_potential = np.stack([values, 2.0 * values, 3.0 * values], axis=-1)
    sigma = _symmetrize_closed_shell_sigma_potential(equal, sigma_potential)
    assert np.array_equal(sigma[:, 0], 0.5 * (values + 3.0 * values))
    assert np.array_equal(sigma[:, 0], sigma[:, 2])
    assert np.array_equal(sigma[:, 1], 2.0 * values)


# ------------------------------------------------------------------- 核级接线：ζ=0 恢复对称
@needs_libxc
def test_lda_spin_zeta0_potential_channels_are_bitwise_equal():
    """LDA 自旋核在严格 ζ=0 返回逐位相等的两通道势（``nspin=2`` 闭壳层物理对称）。"""
    density = _equal_channel_density()
    _, vxc = calc_exc_vxc_lda_spin(density)
    assert vxc.shape == density.shape
    assert np.array_equal(vxc[:, 0], vxc[:, 1])


@needs_libxc
def test_gga_spin_zeta0_potential_and_flux_channels_are_bitwise_equal():
    """GGA 自旋核在严格 ζ=0 返回逐位相等的两通道势，通量场同源对称。

    根因钉死：libxc 7.2.1 ``GGA_C_PBE`` 直接求值在 ζ=0 给 ``vrho_up/vrho_down`` ≤1 ulp 的差
    （实测 ~6.9e-17，非零点数 >0）；核的对称化把这对伪影平均回同一值。
    """
    density = _equal_channel_density()
    gradient = calc_grid_gradient(density[:, 0], G_CART, GRID_SHAPE)
    sigma = np.stack(
        [np.einsum("ia,ia->i", gradient, gradient)] * 3, axis=-1
    )
    raw = libxc.calc_gga_exc_vxc_spin(density, sigma, 2, libxc.GGA_C_PBE)
    occupied = density.sum(axis=-1) > VACUUM_THRESHOLD
    raw_asymmetry = np.abs(raw[1][occupied, 0] - raw[1][occupied, 1])
    assert np.any(raw_asymmetry > 0.0) and np.max(raw_asymmetry) <= 1e-15

    _, vxc = calc_exc_vxc_gga_spin_libxc(density, G_CART, GRID_SHAPE)
    assert vxc.shape == density.shape
    assert np.array_equal(vxc[:, 0], vxc[:, 1])
    computed_gradient, flux = gga_flux_field(density, G_CART, GRID_SHAPE)
    assert np.array_equal(computed_gradient[:, 0], computed_gradient[:, 1])
    assert np.array_equal(flux[:, 0], flux[:, 1])


# --------------------------------------------------- 真磁（ζ≠0）与 nspin=1：逐位不变（无对称化）
@needs_libxc
def test_true_magnetic_potential_is_not_symmetrized():
    """均匀磁化密度（σ=0 ⇒ 无通量项，``v_xc == vrho``）：真磁势 == libxc 原始值逐位不变。"""
    density = np.stack([np.full(NPT, 0.6), np.full(NPT, 0.4)], axis=-1)
    occupied = density.sum(axis=-1) > VACUUM_THRESHOLD

    lda_x = libxc.calc_exc_vxc_spin(density, 2, libxc.LDA_X)
    lda_c = libxc.calc_exc_vxc_spin(density, 2, libxc.LDA_C_PZ)
    _, lda_vxc = calc_exc_vxc_lda_spin(density)
    expected_lda = np.where(occupied[:, None], lda_x[1] + lda_c[1], 0.0)
    assert np.array_equal(lda_vxc, expected_lda)
    assert not np.array_equal(lda_vxc[:, 0], lda_vxc[:, 1])

    sigma = np.zeros((NPT, 3))
    gga_x = libxc.calc_gga_exc_vxc_spin(density, sigma, 2, libxc.GGA_X_PBE)
    gga_c = libxc.calc_gga_exc_vxc_spin(density, sigma, 2, libxc.GGA_C_PBE)
    _, gga_vxc = calc_exc_vxc_gga_spin_libxc(density, G_CART, GRID_SHAPE)
    expected_gga = np.where(occupied[:, None], gga_x[1] + gga_c[1], 0.0)
    assert np.array_equal(gga_vxc, expected_gga)
    assert not np.array_equal(gga_vxc[:, 0], gga_vxc[:, 1])
    # 均匀密度无梯度 ⇒ 通量场为谱求导舍入噪声零（≤1e-12，与应力核的均匀气退化同量级）。
    _, flux = gga_flux_field(density, G_CART, GRID_SHAPE)
    assert float(np.max(np.abs(flux))) <= 1e-12


@needs_libxc
def test_one_ulp_asymmetric_density_is_not_symmetrized():
    """通道只差 1 ulp（真磁）⇒ 判否，势不取平均（1 ulp 通道不对称原样保留）。"""
    density = _equal_channel_density()
    assert _closed_shell_density(density)
    one_ulp = density.copy()
    one_ulp[0, 1] = np.nextafter(one_ulp[0, 1], np.inf)
    assert not _closed_shell_density(one_ulp)
    _, vxc = calc_exc_vxc_gga_spin_libxc(one_ulp, G_CART, GRID_SHAPE)
    assert not np.array_equal(vxc[:, 0], vxc[:, 1])
