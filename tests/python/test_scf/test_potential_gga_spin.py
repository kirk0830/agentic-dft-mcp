"""GGA PBE 共线自旋极化（nspin=2）交换关联能量 + 上下势（任务卡 BL-spin-02）。

被测：``adm.scf.potential.calc_exc_vxc_gga_spin_libxc``、``adm.scf.libxc.calc_gga_exc_vxc_spin``
（libxc GGA nspin=2 的 σ 三分量交错契约）与既有的谱求导积木（每自旋调一次）。

判据（任务卡硬门 + 接口先行实测）：

- **2-channel FD 硬门**：``E_xc = ∫(ρ_up+ρ_down)ε_xc dr`` 对 ``ρ_up(r)`` 与 ``ρ_down(r)``
  **各自独立**中心差分（h=1e-5），须分别逐点等于 ``v_up`` / ``v_down``（含交叉通量散度项）。
  离散自洽（∇ 与 ∇· 同一 iG 算子、Dᵀ=−D）⇒ 这是网格上的精确恒等式，容差只受 FD 截断限制。
- **布局钉死**：libxc 的 nspin=2 σ 是**每格点交错** [σ_uu, σ_ud, σ_dd]。用两条闭式身份钉死：
  交换的精确自旋标度（且交换的 ``vsigma_ud`` 恒为 0）、PBE 相关只经 ``S = σ_uu+2σ_ud+σ_dd``
  依赖 σ（故 ``vsigma_ud = 2·vsigma_uu = 2·vsigma_dd``）。分块排布会同时违反两条。
- **反证量级**：漏交叉项（去掉 ``vsigma_ud·∇ρ_down``）、错系数（``vsigma_uu`` 不乘 2）、
  漏散度（只用 vrho）、上下势交换，四者的偏差都必须远大于 FD 容差（硬门不是空断言）。
- **ζ=0 退化**：``ρ_up = ρ_down = ρ/2`` ⇒ ``σ_uu = σ_ud = σ_dd = σ_unpol/4``，spin 管线须
  退化到非极化 ``calc_exc_vxc_gga_libxc``（BL-gga-02）。
- 解析锚点：均匀气 σ=0（交换 → LDA_X 自旋标度；相关 → **PW92** 极化而非 PZ81）、全极化
  ζ=1 端点、真空**总密度**掩码（单通道低于阈值但总和高于仍真算）、上下势不对称。
- ``nspin=1`` 是同一内核的超集（与非极化 GGA 逐位相同）；非法 nspin/尺寸在 init 前拒绝。
"""

import numpy as np
import pytest

from adm.scf import (
    calc_exc_vxc_gga_libxc,
    calc_exc_vxc_gga_spin_libxc,
    calc_grid_divergence,
    calc_grid_gradient,
    libxc,
)

#: 真空判据（与内核逐字一致）：总密度 ρ_up + ρ_down > 1e-14 才占据。
VACUUM_THRESHOLD = 1e-14
#: 2-channel FD 硬门容差（相对 max|v|）：h=1e-5 时截断 ~h²，实测 ≤ 1.3e-9。
FD_TOL = 1e-8
#: FD 步长（中心差分）。
FD_STEP = 1e-5
#: 解析/降级锚点容差（numpy FFT 与闭式的舍入）。
ANALYTIC_TOL = 1e-12
#: 布局身份判据（相对 ``max|Δ|/max(1, max|期望|)``，分母已含 1 绝对地板）：同一 libxc 的两条
#: 求值路径，本机实测 ≤ 2e-16（模块 docstring 记录）；旧 1e-14 跨 libxc 构建余量薄 ⇒
#: A1.7② 实测定档 + 跨构建补底，选定 **1e-13**，与卡 A ``gga_spin`` 族同值（禁重复校准），
#: 裕度本机 ≥500×（≥3×）。跨构建差异与 rank 无关（非归约量）⇒ 两档同值，不接 MPI 分档。
LAYOUT_TOL = 1e-13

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
    spacing = 2.0 * np.pi / npts
    axes = [np.arange(npts) * spacing for _ in range(3)]
    coords = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    frequencies = [np.rint(np.fft.fftfreq(npts) * npts).astype(np.int64) for _ in range(3)]
    triples = np.stack(np.meshgrid(*frequencies, indexing="ij"), axis=-1).reshape(-1, 3)
    return coords, triples.astype(np.float64), shape


COORDS, G_CART, GRID_SHAPE = _cubic_grid(5)
NPT = COORDS.shape[0]
DV = (2.0 * np.pi) ** 3 / NPT


def _spin_density(coords):
    """与 ``tools/gen_xc_gga_spin_golden.py`` 逐字一致的 ``(npt, 2)`` 光滑正密度。"""
    spin_up = 0.5 + 0.2 * np.cos(coords[:, 0]) + 0.1 * np.cos(coords[:, 1] + coords[:, 2])
    spin_down = 0.5 + 0.15 * np.cos(coords[:, 2] + 0.7) - 0.08 * np.sin(2.0 * coords[:, 1])
    return np.stack([spin_up, spin_down], axis=-1)


def _relative_difference(actual, expect):
    actual = np.asarray(actual, dtype=np.float64)
    expect = np.asarray(expect, dtype=np.float64)
    return float(np.max(np.abs(actual - expect)) / max(1.0, float(np.max(np.abs(expect)))))


def _energy(spin_density):
    """E_xc = ∫(ρ_up+ρ_down)·ε_xc dr（离散：dV·Σ 总密度·exc）。"""
    exc, _ = calc_exc_vxc_gga_spin_libxc(spin_density, G_CART, GRID_SHAPE)
    return DV * float(np.sum(spin_density.sum(axis=-1) * exc))


def _gga_spin_pieces(spin_density):
    """(exc, vrho, vsigma, grad_up, grad_down, div_up, div_down)——FD 证据与反证需要拆开的量。"""
    grad_up = calc_grid_gradient(spin_density[..., 0], G_CART, GRID_SHAPE)
    grad_down = calc_grid_gradient(spin_density[..., 1], G_CART, GRID_SHAPE)
    sigma = np.stack(
        [
            np.einsum("ia,ia->i", grad_up, grad_up),
            np.einsum("ia,ia->i", grad_up, grad_down),
            np.einsum("ia,ia->i", grad_down, grad_down),
        ],
        axis=-1,
    )
    exchange = libxc.calc_gga_exc_vxc_spin(spin_density, sigma, 2, libxc.GGA_X_PBE)
    correlation = libxc.calc_gga_exc_vxc_spin(spin_density, sigma, 2, libxc.GGA_C_PBE)
    occupied = spin_density.sum(axis=-1) > VACUUM_THRESHOLD
    vsigma = np.where(occupied[:, None], exchange[2] + correlation[2], 0.0)
    flux_up = 2.0 * vsigma[:, 0:1] * grad_up + vsigma[:, 1:2] * grad_down
    flux_down = vsigma[:, 1:2] * grad_up + 2.0 * vsigma[:, 2:3] * grad_down
    return (
        exchange[0] + correlation[0],
        exchange[1] + correlation[1],
        vsigma,
        grad_up,
        grad_down,
        calc_grid_divergence(flux_up, G_CART, GRID_SHAPE),
        calc_grid_divergence(flux_down, G_CART, GRID_SHAPE),
    )


def test_libxc_spin_layout_is_interleaved_per_point():
    """布局硬门：交错 σ[uu,ud,dd] 的两条闭式身份（分块排布会同时破坏它们）。"""
    density = _spin_density(COORDS)
    grad_up = calc_grid_gradient(density[..., 0], G_CART, GRID_SHAPE)
    grad_down = calc_grid_gradient(density[..., 1], G_CART, GRID_SHAPE)
    sigma = np.stack(
        [
            np.einsum("ia,ia->i", grad_up, grad_up),
            np.einsum("ia,ia->i", grad_up, grad_down),
            np.einsum("ia,ia->i", grad_down, grad_down),
        ],
        axis=-1,
    )
    exchange = libxc.calc_gga_exc_vxc_spin(density, sigma, 2, libxc.GGA_X_PBE)
    correlation = libxc.calc_gga_exc_vxc_spin(density, sigma, 2, libxc.GGA_C_PBE)

    # ① 交换的精确自旋标度：f_x = ½[f(2ρ_up,4σ_uu) + f(2ρ_down,4σ_dd)]，逐点（含归一）。
    up_plain = libxc.calc_gga_exc_vxc(2.0 * density[:, 0], 4.0 * sigma[:, 0], libxc.GGA_X_PBE)
    down_plain = libxc.calc_gga_exc_vxc(
        2.0 * density[:, 1], 4.0 * sigma[:, 2], libxc.GGA_X_PBE
    )
    total = density.sum(axis=-1)
    scaled = (density[:, 0] * up_plain[0] + density[:, 1] * down_plain[0]) / total
    assert _relative_difference(exchange[0], scaled) <= LAYOUT_TOL
    # 交换的 vsigma：∂f/∂σ_uu = 2·vsigma_unpol(2ρ_up,4σ_uu)，且 σ_ud 不出现（恒 0）。
    assert _relative_difference(exchange[2][:, 0], 2.0 * up_plain[2]) <= LAYOUT_TOL
    assert _relative_difference(exchange[2][:, 2], 2.0 * down_plain[2]) <= LAYOUT_TOL
    assert np.max(np.abs(exchange[2][:, 1])) == 0.0
    assert _relative_difference(exchange[1][:, 0], up_plain[1]) <= LAYOUT_TOL
    assert _relative_difference(exchange[1][:, 1], down_plain[1]) <= LAYOUT_TOL

    # ② PBE 相关只经 S = σ_uu + 2σ_ud + σ_dd：交换 σ_ud 的分配方式后 exc/vrho 不变，
    #    且 vsigma_ud = 2·vsigma_uu = 2·vsigma_dd（交错序的 1:2:1）。
    total_sigma = sigma[:, 0] + 2.0 * sigma[:, 1] + sigma[:, 2]
    redistributed = np.stack(
        [0.4 * total_sigma, 0.2 * total_sigma, 0.2 * total_sigma], axis=-1
    )
    again = libxc.calc_gga_exc_vxc_spin(density, redistributed, 2, libxc.GGA_C_PBE)
    assert _relative_difference(correlation[0], again[0]) <= LAYOUT_TOL
    assert _relative_difference(correlation[1], again[1]) <= LAYOUT_TOL
    assert np.max(np.abs(correlation[2][:, 1] - 2.0 * correlation[2][:, 0])) <= LAYOUT_TOL
    assert np.max(np.abs(correlation[2][:, 1] - 2.0 * correlation[2][:, 2])) <= LAYOUT_TOL


def test_potential_is_functional_derivative_for_each_spin_channel():
    """**2-channel FD 硬门**：δE_xc/δρ_up 与 δE_xc/δρ_down 各自独立中心差分对上 v_up/v_down。"""
    density = _spin_density(COORDS)
    _, vxc = calc_exc_vxc_gga_spin_libxc(density, G_CART, GRID_SHAPE)
    _, vrho, _, grad_up, grad_down, divergence_up, divergence_down = _gga_spin_pieces(density)
    scale = float(np.max(np.abs(vxc)))

    for index in (0, 17, 40, 62, 88, 113, 124):
        for channel in (0, 1):
            plus = density.copy()
            minus = density.copy()
            plus[index, channel] += FD_STEP
            minus[index, channel] -= FD_STEP
            finite_difference = (_energy(plus) - _energy(minus)) / (2.0 * FD_STEP) / DV
            deviation = abs(finite_difference - vxc[index, channel])
            assert deviation <= FD_TOL * scale, (
                f"点 {index} 通道 {channel}: FD {finite_difference:.12e} vs 解析 "
                f"{vxc[index, channel]:.12e} 差 {deviation:.3e}"
            )

    # 反证量级（每条都比 FD 容差大 ≥1e4 倍）：漏散度 / 漏交叉项 / 错系数 2 / 上下势交换。
    _, _, vsigma, _, _, _, _ = _gga_spin_pieces(density)
    missing_divergence = float(np.max(np.abs(vrho - vxc)))
    missing_cross = float(
        np.max(
            np.abs(
                calc_grid_divergence(2.0 * vsigma[:, 0:1] * grad_up, G_CART, GRID_SHAPE)
                - divergence_up
            )
        )
    )
    wrong_coefficient = float(
        np.max(
            np.abs(
                calc_grid_divergence(
                    vsigma[:, 0:1] * grad_up + vsigma[:, 1:2] * grad_down, G_CART, GRID_SHAPE
                )
                - divergence_up
            )
        )
    )
    swapped = float(np.max(np.abs(vxc[:, 0] - vxc[:, 1])))
    for name, deviation in (
        ("漏散度", missing_divergence),
        ("漏交叉项", missing_cross),
        ("错系数 2", wrong_coefficient),
        ("上下势交换", swapped),
    ):
        assert deviation > 1e4 * FD_TOL * scale, (name, deviation, FD_TOL * scale)


def test_zeta_zero_degenerates_to_unpolarized_gga():
    """ζ=0（ρ_up=ρ_down=ρ/2）退化到非极化 GGA PBE（对拍 BL-gga-02，实测 ≤4.4e-16）。"""
    total = _spin_density(COORDS).sum(axis=-1)
    spin_density = np.stack([total / 2.0, total / 2.0], axis=-1)
    exc, vxc = calc_exc_vxc_gga_spin_libxc(spin_density, G_CART, GRID_SHAPE)
    reference_exc, reference_vxc = calc_exc_vxc_gga_libxc(total, G_CART, GRID_SHAPE)
    assert _relative_difference(exc, reference_exc) <= LAYOUT_TOL
    assert _relative_difference(vxc[:, 0], reference_vxc) <= LAYOUT_TOL
    assert _relative_difference(vxc[:, 1], reference_vxc) <= LAYOUT_TOL
    # σ 三分量在 ζ=0 且 ∇ρ_up = ∇ρ_down = ∇ρ/2 时相等（σ_unpol/4）。
    grad_up = calc_grid_gradient(spin_density[..., 0], G_CART, GRID_SHAPE)
    grad_down = calc_grid_gradient(spin_density[..., 1], G_CART, GRID_SHAPE)
    assert np.max(np.abs(grad_up - grad_down)) <= ANALYTIC_TOL


def test_uniform_gas_uses_spin_scaled_exchange_and_pw92_correlation():
    """σ=0 均匀气：交换 → LDA_X（精确自旋标度）；相关 → **PW92** 极化（不是 PZ81）。"""
    total = np.full(NPT, 0.8)
    for polarization in (0.0, 0.3, 0.7, 1.0):
        spin_up = 0.5 * total * (1.0 + polarization)
        density = np.stack([spin_up, total - spin_up], axis=-1)
        exc, vxc = calc_exc_vxc_gga_spin_libxc(density, G_CART, GRID_SHAPE)
        assert np.max(np.abs(calc_grid_gradient(density[..., 0], G_CART, GRID_SHAPE))) <= ANALYTIC_TOL
        exchange_lda = libxc.calc_exc_vxc_spin(density, 2, libxc.LDA_X)
        pw92 = libxc.calc_exc_vxc_spin(density, 2, libxc.LDA_C_PW)
        pz81 = libxc.calc_exc_vxc_spin(density, 2, libxc.LDA_C_PZ)
        assert _relative_difference(exc, exchange_lda[0] + pw92[0]) <= 1e-6
        difference_pw = float(np.max(np.abs(exc - (exchange_lda[0] + pw92[0]))))
        difference_pz = float(np.max(np.abs(exc - (exchange_lda[0] + pz81[0]))))
        assert difference_pz > 1e2 * max(difference_pw, 1e-12), (difference_pw, difference_pz)
        # 均匀气无梯度 ⇒ 散度项为 0，v_σ == vrho_σ。
        assert _relative_difference(vxc, exchange_lda[1] + pw92[1]) <= 1e-4


def test_full_polarization_endpoint_is_finite_and_masked():
    """全极化 ζ=1（ρ_down=0）端点：势有限、与多数自旋交换标度一致；单通道零不产生 NaN。"""
    density = _spin_density(COORDS).copy()
    density[:, 1] = 0.0
    exc, vxc = calc_exc_vxc_gga_spin_libxc(density, G_CART, GRID_SHAPE)
    assert np.all(np.isfinite(exc)) and np.all(np.isfinite(vxc))
    assert np.all(exc < 0.0) and np.all(vxc[:, 0] < 0.0)
    # 全极化交换能（每粒子）= ε_x_unpol(2ρ_up)：精确自旋标度 E_x[ρ_up,0] = ½E_x[2ρ_up]。
    total = density[:, 0]
    up_plain = libxc.calc_gga_exc_vxc(2.0 * total, np.zeros(NPT), libxc.GGA_X_PBE)
    exchange_only = libxc.calc_gga_exc_vxc_spin(density, np.zeros((NPT, 3)), 2, libxc.GGA_X_PBE)
    assert _relative_difference(exchange_only[0], up_plain[0]) <= LAYOUT_TOL


def test_vacuum_mask_uses_total_density():
    """真空按**总密度**掩码：两通道都低于阈值 → 0；单通道低于阈值但总和高于 → 仍真算。"""
    density = _spin_density(COORDS)
    vacuum = np.array([0, 5, 40, 77, 124])
    density[vacuum, :] = 1e-15  # 两通道合计 2e-15 < 阈值
    exc, vxc = calc_exc_vxc_gga_spin_libxc(density, G_CART, GRID_SHAPE)
    assert np.all(exc[vacuum] == 0.0) and np.all(vxc[vacuum] == 0.0)
    assert np.all(np.isfinite(exc)) and np.all(np.isfinite(vxc))

    # 单通道 1e-15、另一通道 0.6：总密度在阈值之上 ⇒ 该点必须照算（不是每自旋掩码）。
    mixed = _spin_density(COORDS)
    mixed[3] = [1e-15, 0.6]
    mixed[9] = [0.6, 1e-15]
    mixed_exc, mixed_vxc = calc_exc_vxc_gga_spin_libxc(mixed, G_CART, GRID_SHAPE)
    for index in (3, 9):
        assert mixed_exc[index] != 0.0 and np.isfinite(mixed_exc[index])
        assert np.all(np.isfinite(mixed_vxc[index]))


def test_nspin_superset_and_contract_validation():
    """nspin=1 与非极化 GGA 逐位相同；非法 nspin/尺寸/非有限密度在 init 前拒绝（不 abort）。"""
    total = _spin_density(COORDS).sum(axis=-1)
    sigma = np.einsum("ia,ia->i", calc_grid_gradient(total, G_CART, GRID_SHAPE),
                      calc_grid_gradient(total, G_CART, GRID_SHAPE))
    spin = libxc.calc_gga_exc_vxc_spin(total[:, None], sigma[:, None], 1, libxc.GGA_X_PBE)
    plain = libxc.calc_gga_exc_vxc(total, sigma, libxc.GGA_X_PBE)
    assert np.array_equal(spin[0], plain[0])
    assert np.array_equal(spin[1][:, 0], plain[1])
    assert np.array_equal(spin[2][:, 0], plain[2])
    exc, vxc = calc_exc_vxc_gga_spin_libxc(total[:, None], G_CART, GRID_SHAPE)
    reference_exc, reference_vxc = calc_exc_vxc_gga_libxc(total, G_CART, GRID_SHAPE)
    assert np.array_equal(exc, reference_exc) and np.array_equal(vxc[:, 0], reference_vxc)

    # nspin/σ 通道数在 xc_func_init 之前校验（libxc 对非法 nspin 直接 assert 中止进程）。
    with pytest.raises(ValueError, match="nspin"):
        libxc.calc_gga_exc_vxc_spin(total[:, None], sigma[:, None], 3, libxc.GGA_X_PBE)
    # 尺寸**自洽**的非法 nspin：末轴长 nspin（rho 末轴 3、sigma 末轴 6）⇒ 形状/尺寸校验
    # 全部放行，唯一拦截点是 init 前的 nspin 白名单。移除该白名单后 libxc init 会对
    # nspin ∉ {1,2} assert 中止进程，故本用例独立钉住白名单（上一条末轴不符会先被形状校验
    # 拦下，无法区分白名单是否还在）。
    with pytest.raises(ValueError, match="nspin"):
        libxc.calc_gga_exc_vxc_spin(
            np.zeros((total.size, 3)), np.zeros((total.size, 6)), 3, libxc.GGA_X_PBE
        )
    with pytest.raises(ValueError):
        libxc.calc_gga_exc_vxc_spin(total[:, None], sigma, 2, libxc.GGA_X_PBE)
    with pytest.raises(ValueError):
        libxc.calc_gga_exc_vxc_spin(total, sigma[:, None], 2, libxc.GGA_X_PBE)
    with pytest.raises(ValueError, match="nspin"):
        calc_exc_vxc_gga_spin_libxc(total, G_CART, GRID_SHAPE)[0]


def test_non_finite_density_is_rejected():
    """FFT 是全网格算子：单个 NaN/Inf 会污染全局，显式拒绝而不是静默产出 NaN 场。"""
    density = _spin_density(COORDS)
    for poison in (np.nan, np.inf, -np.inf):
        broken = density.copy()
        broken[3, 1] = poison
        with pytest.raises(ValueError, match="non-finite"):
            calc_exc_vxc_gga_spin_libxc(broken, G_CART, GRID_SHAPE)


def test_manual_assembly_matches_pipeline_bitwise():
    """管线 = 三个 spin 积木 + 每自旋散度的手工组装（逐位一致，防管线内私货）。"""
    density = _spin_density(COORDS)
    exc, vxc = calc_exc_vxc_gga_spin_libxc(density, G_CART, GRID_SHAPE)
    piece_exc, vrho, _, _, _, divergence_up, divergence_down = _gga_spin_pieces(density)
    assert _relative_difference(exc, piece_exc) <= LAYOUT_TOL
    assert _relative_difference(vxc[:, 0], vrho[:, 0] - divergence_up) <= LAYOUT_TOL
    assert _relative_difference(vxc[:, 1], vrho[:, 1] - divergence_down) <= LAYOUT_TOL
