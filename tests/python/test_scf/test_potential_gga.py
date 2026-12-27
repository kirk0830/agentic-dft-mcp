"""GGA PBE 交换关联能量 + 势（任务卡 BL-gga-02）。

被测：``adm.scf.potential.calc_exc_vxc_gga_libxc``（libxc GGA + 谱梯度/散度势）及其两块
积木 ``adm.scf.planewave.calc_grid_gradient`` / ``calc_grid_divergence``。

判据（任务卡硬门 + ADR-0031）：

- **v_xc = δE_xc/δρ 的中心差分硬门**：``E_xc = ∫ρ·ε_xc dr`` 对 ρ(r) 逐点扰动（h=1e-5），
  数值导数必须逐点等于解析 ``v_xc``（含散度项）。这钉死散度势的**符号与因子 2**，且是离
  散网格上的**精确**恒等式（FFT 平移不变 ⇒ ∇ 的伴随是 −∇），故容差只受 FD 截断限制。
- 对照量级：漏散度项（v_xc = vrho only）与错因子 2（v_xc = vrho − ½∇·A）的偏差都应比容差
  大若干量级——两者都被本文件抓死（证明硬门不是空断言）。
- 解析锚点：均匀气 σ=0 退化（PBE 交换 → LDA 交换 F_x(0)=1；PBE 相关 → **PW92** 而非 PZ81，
  诚实归因）；增强因子 F_x(s) 闭式；单余弦密度的 ∇ρ 闭式；真空掩码。
- 网格约定与 C++ 侧统一：立方晶胞 a = 2π（Bohr）⇒ 倒格矢 = 整数频率，数组形状取
  ``(nz, ny, nx)`` 使 numpy 的 C 序展平恰是 C++ 的 ``[iz][iy][ix]`` slab 序（golden 通道复用）。
"""

import numpy as np
import pytest

from adm.scf import (
    calc_exc_vxc_gga_libxc,
    calc_grid_divergence,
    calc_grid_gradient,
    libxc,
)
from adm.scf.planewave import fft_grid_to_g

#: 真空判据（与 ``calc_exc_vxc_lda_pz`` / ``calc_exc_vxc_lda_libxc`` 逐字一致）。
VACUUM_THRESHOLD = 1e-14
#: FD 硬门容差（相对 max|v_xc|）：实测 ~4e-10，h=1e-5 时截断误差 ~h²。
FD_TOL = 1e-8
#: 解析锚点容差（numpy FFT 与闭式的舍入）。
ANALYTIC_TOL = 1e-12
#: 手工组装 vs 管线（同一 libxc 求值路径）的相对项（口径 ``_relative_difference`` 分母含 1 绝对地板）。
#: A1.7② 实测定档 + 跨构建补底：本机 abk-py + libxc 5.2.3 实测逐位/相对 ≤ 1e-15（模块判据记录）；
#: 旧硬编码 1e-15 无跨构建余量 ⇒ 选定 1e-13，与卡 A ``gga`` 族 ELEMENTWISE_TOL 同值（禁重复校准），
#: 裕度本机 ≥100×（≥3×）。跨构建差异与 rank 无关（非归约量）⇒ 两档同值，不接 MPI 分档。
ASSEMBLY_TOL = 1e-13
#: FD 步长（中心差分；h=1e-5 时截断 h²·f'''/6，远小于容差）。
FD_STEP = 1e-5
#: PBE 增强因子的两个常数（Perdew-Burke-Ernzerhof 1996）。
PBE_KAPPA = 0.804
PBE_MU = 0.2195149727645171

try:
    _LIBXC_PATH = libxc.library_path()
except OSError:  # 依赖前缀缺失/未设 ADM_LIBXC_PATH：C++ 侧仍由 ctest 覆盖同一接入
    _LIBXC_PATH = None

pytestmark = pytest.mark.skipif(
    _LIBXC_PATH is None, reason="找不到 C libxc（libxc.so.15）；见 adm.scf.libxc.library_path"
)


def _cubic_grid(npts):
    """a = 2π（Bohr）立方晶胞 + (nz,ny,nx) 网格：返回 (coords, g_cart, grid_shape)。"""
    shape = (npts, npts, npts)
    length = 2.0 * np.pi
    spacing = length / npts
    axes = [np.arange(npts) * spacing for _ in range(3)]
    coords = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    frequencies = [
        np.rint(np.fft.fftfreq(npts) * npts).astype(np.int64) for _ in range(3)
    ]
    triples = np.stack(np.meshgrid(*frequencies, indexing="ij"), axis=-1).reshape(-1, 3)
    return coords, triples.astype(np.float64), shape


COORDS, G_CART, GRID_SHAPE = _cubic_grid(5)
NPT = COORDS.shape[0]
#: 立方晶胞体积（Bohr³）与每个格点的积分权重 dV = Ω/npt。
VOLUME = (2.0 * np.pi) ** 3
DV = VOLUME / NPT


def _density(coords):
    """光滑正密度（三个方向的谐波叠加，最小 ~0.25 Bohr⁻³），覆盖多个 σ 量级。"""
    return (
        1.0
        + 0.4 * np.cos(coords[:, 0])
        + 0.2 * np.cos(coords[:, 1] + coords[:, 2])
        + 0.15 * np.sin(2.0 * coords[:, 2])
    )


def _relative_difference(actual, expect):
    actual = np.asarray(actual, dtype=np.float64)
    expect = np.asarray(expect, dtype=np.float64)
    return float(np.max(np.abs(actual - expect)) / max(1.0, float(np.max(np.abs(expect)))))


def _energy(rho_grid):
    """E_xc = ∫ρ ε_xc dr（离散：dV·Σ ρ ε）。"""
    exc, _ = calc_exc_vxc_gga_libxc(rho_grid, G_CART, GRID_SHAPE)
    return DV * float(np.sum(rho_grid * exc))


def _gga_pieces(rho_grid):
    """(exc, vrho, vsigma, gradient, divergence)——FD 证据与抗变异需要拆开的中间量。"""
    gradient = calc_grid_gradient(rho_grid, G_CART, GRID_SHAPE)
    sigma = np.einsum("ia,ia->i", gradient, gradient)
    exchange = libxc.calc_gga_exc_vxc(rho_grid, sigma, libxc.GGA_X_PBE)
    correlation = libxc.calc_gga_exc_vxc(rho_grid, sigma, libxc.GGA_C_PBE)
    flux = 2.0 * (exchange[2] + correlation[2])[:, None] * gradient
    divergence = calc_grid_divergence(flux, G_CART, GRID_SHAPE)
    return exchange[0] + correlation[0], exchange[1] + correlation[1], exchange[2] + correlation[2], gradient, divergence


def test_gradient_matches_analytic_single_cosine():
    """∇ρ 的闭式：ρ = 1 + 0.4cos(x0) ⇒ ∇ρ = (−0.4 sin(x0), 0, 0)。"""
    density = 1.0 + 0.4 * np.cos(COORDS[:, 0])
    gradient = calc_grid_gradient(density, G_CART, GRID_SHAPE)
    assert _relative_difference(gradient[:, 0], -0.4 * np.sin(COORDS[:, 0])) <= ANALYTIC_TOL
    assert np.max(np.abs(gradient[:, 1:])) <= ANALYTIC_TOL


def test_divergence_matches_analytic_vector_field():
    """∇·A 的闭式：A = (c·cos(x1+x2), d·sin(x1), e·cos(2x2)) ⇒ d·cos(x1) − 2e·sin(2x2)。"""
    c, d, e = 0.7, -0.3, 0.45
    field = np.stack(
        [
            c * np.cos(COORDS[:, 1] + COORDS[:, 2]),
            d * np.sin(COORDS[:, 1]),
            e * np.cos(2.0 * COORDS[:, 2]),
        ],
        axis=1,
    )
    divergence = calc_grid_divergence(field, G_CART, GRID_SHAPE)
    analytic = d * np.cos(COORDS[:, 1]) - 2.0 * e * np.sin(2.0 * COORDS[:, 2])
    assert _relative_difference(divergence, analytic) <= ANALYTIC_TOL
    # 常矢量场的散度必须严格为 0（G=0 分量的 iG = 0）。
    assert np.max(np.abs(calc_grid_divergence(np.ones((NPT, 3)), G_CART, GRID_SHAPE))) <= 1e-14


def test_vxc_is_the_functional_derivative_of_exc_by_finite_difference():
    """**硬门**：中心差分 δE_xc/δρ 逐点对上解析 v_xc（含散度项）。

    同时给出偏差量级：漏散度（vrho only）与错因子 2（½∇·A）都被抓（> FD_TOL 的 1e4 倍）。
    """
    density = _density(COORDS)
    _, vxc = calc_exc_vxc_gga_libxc(density, G_CART, GRID_SHAPE)
    _, vrho, _, _, divergence = _gga_pieces(density)
    scale = float(np.max(np.abs(vxc)))

    for index in (0, 17, 40, 62, 88, 113, 124):
        plus = density.copy()
        minus = density.copy()
        plus[index] += FD_STEP
        minus[index] -= FD_STEP
        finite_difference = (_energy(plus) - _energy(minus)) / (2.0 * FD_STEP) / DV
        deviation = abs(finite_difference - vxc[index])
        assert deviation <= FD_TOL * scale, (
            f"点 {index}: FD {finite_difference:.12e} vs 解析 {vxc[index]:.12e} 差 {deviation:.3e}"
        )

    # 证据：漏散度项 / 错因子 2 的偏差量级远大于 FD 容差（硬门不是空断言）。
    missing_divergence = float(np.max(np.abs(vrho - vxc)))
    half_divergence = float(np.max(np.abs(0.5 * divergence)))
    assert missing_divergence > 1e4 * FD_TOL * scale, missing_divergence
    assert half_divergence > 1e4 * FD_TOL * scale, half_divergence


def test_uniform_gas_degenerates_to_lda_with_pw92_correlation_base():
    """σ=0 退化：交换 → LDA_X（F_x(0)=1）；相关 → **PW92**（GGA_C_PBE 的 base），不是 PZ81。"""
    density = np.full(NPT, 0.7)
    exc, vxc = calc_exc_vxc_gga_libxc(density, G_CART, GRID_SHAPE)
    assert np.max(np.abs(calc_grid_gradient(density, G_CART, GRID_SHAPE))) <= ANALYTIC_TOL

    exchange_lda = libxc.calc_exc_vxc(density, libxc.LDA_X)
    pw92 = libxc.calc_exc_vxc(density, libxc.LDA_C_PW)
    pz81 = libxc.calc_exc_vxc(density, libxc.LDA_C_PZ)
    reference = exchange_lda[0] + pw92[0]
    difference_pw = float(np.max(np.abs(exc - reference)))
    difference_pz = float(np.max(np.abs(exc - (exchange_lda[0] + pz81[0]))))
    # PBE 的局域相关 = PW92（残差只是 libxc 内部 PW92 求值路径，~1e-6 量级）；
    # 与 PZ81 的差大三个量级 ⇒ 不是"退化到我们硬编码的 PZ"。
    assert difference_pw <= 1e-5, difference_pw
    assert difference_pz > 1e3 * difference_pw, (difference_pw, difference_pz)
    # 均匀气没有梯度 ⇒ 散度项为 0，v_xc == vrho。
    assert _relative_difference(vxc, exchange_lda[1] + pw92[1]) <= 1e-4


def test_enhancement_factor_matches_analytic_fx_of_s():
    """F_x(s) = 1 + κ − κ/(1 + μ s²/κ)，s = |∇ρ|/(2 k_F ρ)：把谱梯度与 PBE 增强因子串起来。"""
    density = 1.0 + 0.4 * np.cos(COORDS[:, 0])  # 梯度已知
    gradient = calc_grid_gradient(density, G_CART, GRID_SHAPE)
    sigma = np.einsum("ia,ia->i", gradient, gradient)
    exchange = libxc.calc_gga_exc_vxc(density, sigma, libxc.GGA_X_PBE)[0]
    exchange_lda = libxc.calc_exc_vxc(density, libxc.LDA_X)[0]

    fermi = (3.0 * np.pi**2 * density) ** (1.0 / 3.0)
    s_squared = sigma / (4.0 * fermi**2 * density**2)
    analytic = 1.0 + PBE_KAPPA - PBE_KAPPA / (1.0 + PBE_MU * s_squared / PBE_KAPPA)
    assert _relative_difference(exchange / exchange_lda, analytic) <= 1e-10
    # s 在 (0, 0.5) 内非退化：F_x ≥ 1（零梯度点恰为 1，F_x(0)=1），有限处严格 > 1。
    assert np.all(analytic >= 1.0) and np.all(s_squared >= 0.0)
    assert np.any(analytic > 1.0) and np.any(s_squared > 0.0)


def test_vacuum_mask_zeroes_fields_and_vsigma_flux():
    """ρ ≤ 1e-14 的点 exc/vxc = 0；真空的 vsigma 不进通量（否则谱散度摊到全网格）。"""
    density = _density(COORDS)
    vacuum = np.array([0, 5, 40, 77, 124])
    density[vacuum] = 1e-15
    exc, vxc = calc_exc_vxc_gga_libxc(density, G_CART, GRID_SHAPE)
    occupied = density > VACUUM_THRESHOLD
    assert np.all(exc[~occupied] == 0.0) and np.all(vxc[~occupied] == 0.0)
    assert np.all(np.isfinite(exc[occupied])) and np.all(np.isfinite(vxc[occupied]))
    # 占据点的场仍与未打洞的密度同量级（掩码没有把谱散度变成 NaN/inf）。
    reference_exc, reference_vxc = calc_exc_vxc_gga_libxc(_density(COORDS), G_CART, GRID_SHAPE)
    assert np.max(np.abs(exc[occupied] - reference_exc[occupied])) < 1.0
    assert np.max(np.abs(vxc[occupied] - reference_vxc[occupied])) < 1.0


def test_non_finite_density_is_rejected():
    """FFT 是全网格算子：单个 NaN/Inf 会污染全局，显式拒绝而不是静默产出 NaN 场。"""
    density = _density(COORDS)
    for poison in (np.nan, np.inf, -np.inf):
        broken = density.copy()
        broken[3] = poison
        with pytest.raises(ValueError, match="non-finite"):
            calc_exc_vxc_gga_libxc(broken, G_CART, GRID_SHAPE)


def test_single_functional_sum_is_reproducible_and_masked():
    """本函数 = 两个泛函逐点求和（x 前 c 后），且真空与占据点严格按掩码分开。"""
    density = _density(COORDS)
    exc, vxc = calc_exc_vxc_gga_libxc(density, G_CART, GRID_SHAPE)
    again = calc_exc_vxc_gga_libxc(density, G_CART, GRID_SHAPE)
    assert np.array_equal(exc, again[0]) and np.array_equal(vxc, again[1])
    # GGA 场恒为负（PBE 交换关联能/势在 ρ>0 处均 < 0）。
    assert np.all(exc < 0.0) and np.all(vxc < 0.0)
    # 与手工组装（同一组积木）逐位一致。
    piece_exc, vrho, vsigma, gradient, divergence = _gga_pieces(density)
    assert np.array_equal(exc, piece_exc)
    assert _relative_difference(vxc, vrho - divergence) <= ASSEMBLY_TOL


def test_gradient_grid_contract_rejects_bad_shapes():
    density = _density(COORDS)
    with pytest.raises(ValueError):
        calc_grid_gradient(density[:-1], G_CART, GRID_SHAPE)
    with pytest.raises(ValueError):
        calc_grid_gradient(density, G_CART[:-1], GRID_SHAPE)
    with pytest.raises(ValueError):
        calc_grid_divergence(np.ones((NPT, 2)), G_CART, GRID_SHAPE)
    # fft_grid_to_g 仍是同一约定（谱求导只是它的 iG 加权）。
    assert fft_grid_to_g(density, GRID_SHAPE).shape == (NPT,)
