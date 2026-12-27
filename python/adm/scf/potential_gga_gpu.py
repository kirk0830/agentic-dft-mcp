"""GGA（PBE）XC 势/通量场的 cupy device 核（wave-36/N3b，ADR-0082 D1/D4/D11 路线 C）。

**路线 C：公式权威 = libxc 7.2.1 单一来源**（device 求值，见 :mod:`adm.scf.libxc_device`）。
本模块只做设备侧的谱求导、σ 收缩、coupling、掩码与组合——**逐式镜像** host 契约
:func:`adm.scf.potential.calc_exc_vxc_gga_spin_libxc` /
:func:`adm.scf.stress_xc_spin.gga_flux_field`（CG-A0 3.7 十项合同点全部照搬，禁闭式复刻
泛函、禁新造物理）：

1. x 前 c 后两次 libxc 求值再求和（``GGA_X_PBE`` + ``GGA_C_PBE``，无合并 id）；
2. σ 语义：``nspin=1`` 标量收缩 ``∇ρ·∇ρ``、``nspin=2`` 上三角 ``[σ_uu, σ_ud, σ_dd]``；
3. ``zk`` 按总密度归一（libxc 给出，本模块不做归一）；
4. 阈值双关闭（由 :mod:`adm.scf.libxc` 的 0.0 常量经 setter 钉死）；
5. **真空掩码按总密度** ``ρ_up + ρ_down > 1e-14``（nspin=1 即 ``ρ > 1e-14``）先于通量：
   ``vsigma`` 掩到占据点（真空 ``vsigma ∝ ρ^{-4/3}`` 的噪声不得经谱散度摊到全网格）；
6. 通量组合 ``A_a = Σ_b C_ab·∇ρ_b``，``C_aa = 2·vsigma_aa``、``C_ab = vsigma_ab``
   （对角 2× 交叉 1×），``einsum("...ab,...bi->...ai")``；
7. 每自旋独立谱散度 ＋ ``v_xc = vrho − ∇·A`` ＋ 输出再掩码（掩码用**总密度**）；
8. 非有限密度**显式拒绝**（FFT 是全网格算子，单个 NaN/Inf 污染全局；与 host GGA 同）；
9. ζ=0 闭壳层（两通道**逐位**相等）自旋对称化（ADR-0082 D14，与 host 同源）：
   ``v_xc`` 两通道取平均、``vsigma_uu/vsigma_dd`` 取平均（通量场与势同源一致）；
10. 与 host 的谱算子逐式同构（:mod:`adm.scf.planewave_gpu` 的``IFFT(iG·FFT)``）。

**数值地板（实测，ADR-0067 D2 禁机器精度宣称）**：device libxc 与 host（同版本 7.2.1）在
良态区逐点相对差 ≤1.2e-14（GB-X1 与本仓源码构建实测一致，0 点 >1e-12）；``ζ=±1`` 端点
``GGA_C_PBE`` 的 ``vrho`` 登记地板 4.95e-11（ADR-0082 D9，本仓实测同值，见测试常量）。
"""

from __future__ import annotations

from . import libxc, libxc_device, planewave_gpu

__all__ = [
    "OCCUPIED_THRESHOLD",
    "calc_exc_vxc_gga_spin",
    "gga_flux_field",
]

#: 占据判据（**总密度** > 1e-14；与 :mod:`adm.scf.potential` / ``stress_xc_spin`` 逐字一致）。
OCCUPIED_THRESHOLD = 1e-14


def _import_cupy():
    """延迟导入 cupy：本模块必须在没有 cupy 的环境里也能被导入（abk-py 无 cupy）。"""
    try:
        import cupy
    except ImportError as error:  # pragma: no cover - 仅无 cupy 的环境走到
        raise ImportError(
            "adm.scf.potential_gga_gpu 需要 cupy（GGA device 路径为 GPU 轨专属）："
            "pip install cupy-cuda12x -i https://pypi.tuna.tsinghua.edu.cn/simple"
        ) from error
    return cupy


def _check_density(cupy, rho_spin, label):
    """``(npt, nspin)`` 设备密度（通道末轴）＋ 形状守卫 ＋ 非有限拒绝（合同点 8）。"""
    if not isinstance(rho_spin, cupy.ndarray):
        raise TypeError(f"{label} 必须是 cupy 设备数组，收到 {type(rho_spin).__name__}")
    density = cupy.asarray(rho_spin, dtype=cupy.float64)
    if density.ndim != 2 or int(density.shape[-1]) not in libxc.SUPPORTED_NSPIN:
        raise ValueError(
            f"{label} 须为 (npt, nspin) 且 nspin ∈ {libxc.SUPPORTED_NSPIN}，"
            f"收到形状 {tuple(density.shape)}"
        )
    if not bool(cupy.all(cupy.isfinite(density))):
        raise ValueError(
            f"{label} contains non-finite values: the spectral gradient spreads them over the "
            "whole FFT grid (GGA is not elementwise)"
        )
    return density


def _gga_spin_gradient(cupy, density, g_cart, grid_shape):
    """逐自旋通道谱梯度，``(npt, nspin, 3)``（镜像 host ``potential._gga_spin_gradient``）。"""
    return cupy.stack(
        [
            planewave_gpu.calc_grid_gradient(density[:, channel], g_cart, grid_shape)
            for channel in range(int(density.shape[-1]))
        ],
        axis=-2,
    )


def _gga_spin_sigma(cupy, gradient):
    """``σ_ab = ∇ρ_a·∇ρ_b`` 上三角分量（末轴 ``[σ_uu, σ_ud, σ_dd]``，与 libxc 交错序一致）。"""
    channel_count = int(gradient.shape[-2])
    pairs = [(a, b) for a in range(channel_count) for b in range(a, channel_count)]
    return cupy.stack(
        [
            cupy.einsum("...i,...i->...", gradient[..., a, :], gradient[..., b, :])
            for a, b in pairs
        ],
        axis=-1,
    )


def _gga_spin_coupling(cupy, sigma_potential):
    """通量系数矩阵 ``C_ab``（对角 2×、交叉 1×；镜像 host ``potential._gga_spin_coupling``）。"""
    if int(sigma_potential.shape[-1]) == 1:
        return 2.0 * sigma_potential[..., :, None]
    cross = sigma_potential[..., 1]
    first_row = cupy.stack([2.0 * sigma_potential[..., 0], cross], axis=-1)
    second_row = cupy.stack([cross, 2.0 * sigma_potential[..., 2]], axis=-1)
    return cupy.stack([first_row, second_row], axis=-2)


def _closed_shell_density(cupy, density):
    """ζ=0（闭壳层）判据：``nspin=2`` 且两通道**逐位**相等（ADR-0082 D14，零容差）。"""
    return int(density.shape[-1]) == 2 and bool(
        cupy.array_equal(density[:, 0], density[:, 1])
    )


def _symmetrize_closed_shell_potential(cupy, density, potential):
    """ζ=0 时两通道 XC 势取平均（恢复闭壳层物理自旋对称；否则原样返回）。"""
    if not _closed_shell_density(cupy, density):
        return potential
    symmetric = 0.5 * (potential[..., 0] + potential[..., 1])
    return cupy.stack([symmetric, symmetric], axis=-1)


def _symmetrize_closed_shell_sigma_potential(cupy, density, sigma_potential):
    """ζ=0 时 ``vsigma_uu ↔ vsigma_dd`` 取平均（``vsigma_ud`` 不动；否则原样返回）。"""
    if not _closed_shell_density(cupy, density):
        return sigma_potential
    symmetric = 0.5 * (sigma_potential[..., 0] + sigma_potential[..., 2])
    return cupy.stack([symmetric, sigma_potential[..., 1], symmetric], axis=-1)


def _pbe_potentials(cupy, density, sigma):
    """x + c 两次 device 求值（x 前 c 后）＋ 总密度掩码 ＋ ζ=0 σ 对称化。

    Returns
        ``(energy, potential, sigma_potential, occupied)``：``energy`` ``(npt,)``（ε_xc 之和）、
        ``potential`` ``(npt, nspin)``（vrho 之和）、``sigma_potential`` ``(npt, σ分量)``
        （**已掩码到占据点**并做 ζ=0 对称化）、``occupied`` ``(npt,)`` bool（总密度 > 1e-14）。
    """
    nspin = int(density.shape[-1])
    exchange = libxc_device.calc_gga_exc_vxc_spin(density, sigma, nspin, libxc.GGA_X_PBE)
    correlation = libxc_device.calc_gga_exc_vxc_spin(density, sigma, nspin, libxc.GGA_C_PBE)
    occupied = density.sum(axis=-1) > OCCUPIED_THRESHOLD
    # 通量只在占据点非零：真空 vsigma 的数值噪声不得经谱散度扩散到全网格（合同点 5）。
    sigma_potential = cupy.where(occupied[..., None], exchange[2] + correlation[2], 0.0)
    sigma_potential = _symmetrize_closed_shell_sigma_potential(cupy, density, sigma_potential)
    return exchange[0] + correlation[0], exchange[1] + correlation[1], sigma_potential, occupied


def gga_flux_field(rho_spin, g_cart, grid_shape):
    """GGA 通量场 ``A_s = Σ_b C_ab·∇ρ_b`` 与每通道梯度（**device**，镜像 host ``gga_flux_field``）。

    与 host :func:`adm.scf.stress_xc_spin.gga_flux_field` 逐式同构（同一批 coupling/掩码/对称化
    helper 的 device 对物）：``vsigma`` 按总密度掩码到占据点，ζ=0 闭壳层走同一对称化。

    Args
        rho_spin: ``(npt, nspin)`` **设备**价密度（每通道，Bohr⁻³）。
        g_cart: ``(npt, 3)`` 全网格倒格矢（Bohr⁻¹；FFT 频率序，device 槽 ``grid_g_cart``）。
        grid_shape: FFT 网格各轴点数。

    Returns
        ``(gradient, flux)``：各 ``(npt, nspin, 3)`` 设备数组。``nspin = 1`` 时与势管线
        ``2·vsigma·∇ρ`` 逐位同源（同一 ``_gga_spin_coupling``）。
    """
    cupy = _import_cupy()
    density = _check_density(cupy, rho_spin, "rho_spin")
    gradient = _gga_spin_gradient(cupy, density, g_cart, grid_shape)
    sigma = _gga_spin_sigma(cupy, gradient)
    _energy, _potential, sigma_potential, _occupied = _pbe_potentials(cupy, density, sigma)
    flux = cupy.einsum("...ab,...bi->...ai", _gga_spin_coupling(cupy, sigma_potential), gradient)
    return gradient, flux


def calc_exc_vxc_gga_spin(rho_spin, g_cart, grid_shape):
    """GGA PBE 的 ``ε_xc`` 与自旋分辨 ``v_xc``（**device**，镜像 host ``calc_exc_vxc_gga_spin_libxc``）。

    逐式同构 host 契约（``nspin ∈ {1, 2}``；``nspin = 1`` 是超集退化）：

        ∇ρ_σ（谱梯度）→ σ 上三角 → libxc device 求值（x + c）→ vsigma 掩码/对称化 →
        A_s = Σ_b C_ab·∇ρ_b → 每自旋独立谱散度 → v_xc^s = vrho_s − ∇·A_s → 掩码/对称化

    Args
        rho_spin: ``(npt, nspin)`` **设备**密度（Bohr⁻³，通道末轴）。
        g_cart: ``(npt, 3)`` 全网格倒格矢（Bohr⁻¹）。
        grid_shape: FFT 网格各轴点数。

    Returns
        ``(exc, vxc)``：设备数组，``exc`` 形状 ``(npt,)``（每粒子 Hartree/电子）、``vxc`` 形状
        ``(npt, nspin)``（Hartree）。调用方负责 :math:`E_{xc} = ∫(ρ_up+ρ_down)ε_{xc} dr`。

    Raises
        TypeError: 入参不是 cupy 设备数组。
        ValueError: 形状不符 / ``nspin`` 非法 / 密度含非有限值（合同点 8）。
        OSError: 找不到 CUDA 构建，或与已载 libxc 不同路径（D10④）。
    """
    cupy = _import_cupy()
    density = _check_density(cupy, rho_spin, "rho_spin")
    nspin = int(density.shape[-1])
    gradient = _gga_spin_gradient(cupy, density, g_cart, grid_shape)
    sigma = _gga_spin_sigma(cupy, gradient)
    energy, potential, sigma_potential, occupied = _pbe_potentials(cupy, density, sigma)
    flux = cupy.einsum("...ab,...bi->...ai", _gga_spin_coupling(cupy, sigma_potential), gradient)
    divergence = cupy.stack(
        [
            planewave_gpu.calc_grid_divergence(flux[:, channel, :], g_cart, grid_shape)
            for channel in range(nspin)
        ],
        axis=-1,
    )
    exc = cupy.where(occupied, energy, 0.0)
    vxc = cupy.where(occupied[..., None], potential - divergence, 0.0)
    return exc, _symmetrize_closed_shell_potential(cupy, density, vxc)
