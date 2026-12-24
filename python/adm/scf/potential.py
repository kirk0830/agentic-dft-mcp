"""势能 kernel：Hartree、LDA-PZ 交换关联、UPF 局域势（numpy 参考实现，ADR-0017 step2/3）。

另有 libxc 7.2.1 求值的 XC 场：LDA（:func:`calc_exc_vxc_lda_libxc`，BL-gga-01）、
GGA PBE（:func:`calc_exc_vxc_gga_libxc`，BL-gga-02，含实空间散度势）、共线自旋极化的
LDA（:func:`calc_exc_vxc_lda_spin`，BL-spin-01：``nspin`` 通道末轴，上下势不同）与共线
自旋极化的 GGA PBE（:func:`calc_exc_vxc_gga_spin_libxc`，BL-spin-02：每自旋谱梯度 + 交叉
通量 ``2·vsigma_uu·∇ρ_up + vsigma_ud·∇ρ_down`` 的散度）。两个自旋核在**严格 ζ=0 闭壳层**
（``ρ_up == ρ_down`` 逐位）时把两通道 XC 势取平均恢复物理自旋对称（ADR-0082 D14，见
:func:`_symmetrize_closed_shell_potential`）；真磁 ``ζ ≠ 0`` 与 ``nspin = 1`` 逐位不变。

全部输入输出为**内部单位**（Hartree / Bohr，RULES §5）；UPF 能量量的 Ry→Hartree 换算已在
I/O 边界（``adm.io.read_upf``）完成，本模块不做任何单位换算。

约定（与 :mod:`adm.scf.planewave` 一致）：``ρ(G) = (1/volume)∫ρ(r)e^{-iG·r}dr``，
``V(r) = Σ_G V(G)e^{iG·r}``，故 ``vh(G) = 4πρ(G)/|G|²``。
"""

from __future__ import annotations

import math

import numpy as np

from . import libxc
from .bessel import calc_radial_bessel_transform
from .planewave import calc_grid_divergence, calc_grid_gradient

#: Perdew-Zunger (1981) 对 Ceperley-Alder 均匀电子气相关能的参数化（Hartree，e²=1）。
_PZ_A = 0.0311
_PZ_B = -0.048
_PZ_C = 0.0020
_PZ_D = -0.0116
_PZ_GAMMA = -0.1423
_PZ_BETA1 = 1.0529
_PZ_BETA2 = 0.3334


def calc_structure_factor(g_cart, atom_positions, weights=None):
    """结构因子 ``S(G) = Σ_a w_a e^{-iG·R_a}``（离子位置，Bohr；``w_a`` 默认 1）。

    Args
        g_cart: (npt, 3) 倒格矢（Bohr⁻¹）。
        atom_positions: (natom, 3) 笛卡尔坐标（Bohr）。
        weights: (natom,) 可选逐原子权重（无量纲）。``None``（默认）⇒ 单位权重，走原式
            ``.sum(axis=1)`` 逐位不变；给定则按 ``Σ_a weights[a]·e^{-iG·R_a}`` 加权求和
            （per-species mask / 自旋 ζ_a / Ewald 电荷 Z_a 共用的同一内核算子，MS-02）。

    Returns
        (npt,) complex128。``G = 0`` 处取 ``Σ_a weights[a]``（``None`` 时为 ``natom``，实数）。

    Raises
        ValueError: ``atom_positions`` 形状不符，或 ``weights`` 不是 ``(natom,)``／含非有限值。
    """
    vectors = np.asarray(g_cart, dtype=np.float64)
    positions = np.asarray(atom_positions, dtype=np.float64)
    if positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError(f"atom_positions must be (natom, 3), got {positions.shape}")
    if weights is None:
        # 单位权重：保持原式（求和序与逐位结果都是既有契约，不可改成 matmul/乘 1 再求和）。
        return np.exp(-1j * (vectors @ positions.T)).sum(axis=1)
    weight_vector = np.asarray(weights, dtype=np.float64)
    natom = positions.shape[0]
    if weight_vector.shape != (natom,):
        raise ValueError(f"weights must be (natom,) = ({natom},), got {weight_vector.shape}")
    if not np.all(np.isfinite(weight_vector)):
        raise ValueError("weights contains non-finite values")
    phase_matrix = np.exp(-1j * (vectors @ positions.T))
    phase_matrix *= weight_vector  # (natom,) 广播到 (npt, natom)；就地乘不另分配
    return phase_matrix.sum(axis=1)


def calc_vhartree(rho_g, g2):
    """Hartree 势 ``vh(G) = 4πρ(G)/|G|²``（Hartree）；``G = 0`` 分量取 0。

    ``G = 0`` 的置零即"中性化"：周期体系里电子与补偿正电荷背景的 ``G = 0`` 库仑项精确抵消，
    保留它会让 ``1/G²`` 发散。周期性由 FFT 网格隐式承担，不需要额外处理。

    Args
        rho_g: (npt,) 密度倒空间系数（``fft_grid_to_g`` 的输出）。
        g2: (npt,) ``|G|²``（Bohr⁻²）。

    Returns
        (npt,) complex128 的 ``vh_G``。
    """
    density_g = np.asarray(rho_g)
    squared = np.asarray(g2, dtype=np.float64)
    vh_g = np.zeros_like(density_g, dtype=np.complex128)
    nonzero = squared > 0.0
    vh_g[nonzero] = 4.0 * np.pi * density_g[nonzero] / squared[nonzero]
    return vh_g


def calc_exc_vxc_lda_pz(rho_grid):
    """LDA（Perdew-Zunger 1981 参数化）的 ``ε_xc`` 与 ``v_xc``，逐点解析。

    Args
        rho_grid: 实空间密度网格（Bohr⁻³）。

    Returns
        ``(exc_grid, vxc_grid)``：每粒子交换关联能（Hartree/电子）与交换关联势（Hartree）。
        密度低于 ``1e-14`` 的点（真空）取 0，避免 ``rs -> ∞``。

    交换：``εx = -(3/4)(3/π)^{1/3} ρ^{1/3}``、``vx = (4/3)εx``。
    相关（PZ）：``rs < 1`` 用 ``A ln rs + B + C rs ln rs + D rs``，``rs ≥ 1`` 用
    ``γ/(1 + β1√rs + β2 rs)``；``v_c = ε_c - (rs/3) dε_c/drs`` 的等价闭式（见代码）。
    调用方负责 :math:`E_{xc} = ∫ρ ε_{xc} dr`（不是 ``∫ρ v_xc``）。
    """
    density = np.asarray(rho_grid, dtype=np.float64)
    exc_grid = np.zeros_like(density)
    vxc_grid = np.zeros_like(density)

    occupied = density > 1e-14
    rho = density[occupied]
    if rho.size == 0:
        return exc_grid, vxc_grid

    rs = (3.0 / (4.0 * np.pi * rho)) ** (1.0 / 3.0)

    # 交换（LDA，均匀电子气）
    exchange_energy = -0.75 * (3.0 / np.pi) ** (1.0 / 3.0) * rho ** (1.0 / 3.0)
    exchange_potential = 4.0 / 3.0 * exchange_energy

    correlation_energy = np.empty_like(rho)
    correlation_potential = np.empty_like(rho)
    sqrt_rs = np.sqrt(rs)

    low = rs < 1.0
    if np.any(low):
        rs_low = rs[low]
        log_rs = np.log(rs_low)
        correlation_energy[low] = (
            _PZ_A * log_rs + _PZ_B + _PZ_C * rs_low * log_rs + _PZ_D * rs_low
        )
        correlation_potential[low] = (
            _PZ_A * log_rs
            + (_PZ_B - _PZ_A / 3.0)
            + (2.0 / 3.0) * _PZ_C * rs_low * log_rs
            + (2.0 * _PZ_D - _PZ_C) / 3.0 * rs_low
        )
    high = ~low
    if np.any(high):
        sqrt_high = sqrt_rs[high]
        denominator = 1.0 + _PZ_BETA1 * sqrt_high + _PZ_BETA2 * rs[high]
        energy_high = _PZ_GAMMA / denominator
        correlation_energy[high] = energy_high
        numerator = 1.0 + (7.0 / 6.0) * _PZ_BETA1 * sqrt_high + (4.0 / 3.0) * _PZ_BETA2 * rs[high]
        correlation_potential[high] = energy_high * numerator / denominator

    exc_grid[occupied] = exchange_energy + correlation_energy
    vxc_grid[occupied] = exchange_potential + correlation_potential
    return exc_grid, vxc_grid


def calc_exc_vxc_lda_libxc(rho_grid):
    """LDA 的 ``ε_xc`` 与 ``v_xc``，**由 C libxc 7.2.1 求值**（接入管线，ADR-0031）。

    与 :func:`calc_exc_vxc_lda_pz` 是同一物理量的两个来源（同为 ``LDA_X`` + ``LDA_C_PZ``）：
    本函数调 libxc 的 ``xc_lda_exc_vxc``，那一支是闭式硬编码。对拍实测相对差 ~2e-16（同一
    参数化，只差浮点求值路径）；``rs = 1`` 处两支的 ~3e-5 跳变两者一致——那是 PZ81 拟合本身
    的跳变，不是实现差异。本卡只验证接入管线，**不翻** ``run`` 的默认后端（留 GGA 卡裁决）。

    Args
        rho_grid: 实空间密度网格（Bohr⁻³）。

    Returns
        ``(exc_grid, vxc_grid)``：每粒子交换关联能（Hartree/电子）与交换关联势（Hartree）。
        真空判据与 :func:`calc_exc_vxc_lda_pz` 逐字一致（``ρ > 1e-14`` 才算占据，否则两场取 0）。

    Raises
        OSError: 找不到 C libxc（``ADM_LIBXC_PATH`` / 依赖前缀，见 :mod:`adm.scf.libxc`）。
    """
    density = np.asarray(rho_grid, dtype=np.float64)
    exchange = libxc.calc_exc_vxc(density, libxc.LDA_X)
    correlation = libxc.calc_exc_vxc(density, libxc.LDA_C_PZ)
    # 与 calc_exc_vxc_lda_pz 同一判据（字面量 1e-14，那边保持原样不动）：真空/NaN 取 0。
    occupied = density > 1e-14
    return np.where(occupied, exchange[0] + correlation[0], 0.0), np.where(
        occupied, exchange[1] + correlation[1], 0.0
    )


def _closed_shell_density(rho_spin_grid):
    """ζ=0（闭壳层）判据：``nspin=2`` 且两自旋通道**逐位**相等（``ρ_up == ρ_down``，零容差）。

    **判据是精确位相等，不是容差比较**（ADR-0082 D14）：只有闭壳层（``ζ ≡ 0``，自旋通道严格
    对称）才进入 :func:`_symmetrize_closed_shell_potential`；任何真磁体系（``ζ ≠ 0``，哪怕
    只在个别格点差 1 ulp）逐位判否 ⇒ 原样返回、势场一字不动。``nspin=1``（通道末轴长 1）
    也判否 ⇒ 非极化路径完全不受影响。
    """
    return rho_spin_grid.shape[-1] == 2 and np.array_equal(
        rho_spin_grid[..., 0], rho_spin_grid[..., 1]
    )


def _symmetrize_closed_shell_potential(rho_spin_grid, potential_grid):
    """ζ=0 时把 XC 势两自旋通道取平均，恢复闭壳层的**物理自旋对称不变量**（ADR-0082 D14）。

    **物理正当性契约**：闭壳层（``ρ_up == ρ_down``）本应自旋对称（``v_xc^up == v_xc^down``）。
    libxc 7.2.1 的 ``GGA_C_PBE`` 逐自旋通道独立求值，在 ζ=0 给 ``vrho_up/vrho_down`` 差 ≤1 ulp
    （实测 max 6.9e-17；5.2.3 逐位相等）——这是数值伪影**非物理**。1 ulp 的不对称经 Davidson
    本征求解（收敛判据无残差范数，近简并带可分叉，BL-davidson-residual-criterion）放大成
    虚假通道磁化 1e-3 与 SCF 极限环。故本函数**只恢复物理不变量**（对称化 = 两通道平均，
    对已相等的通道是逐位恒等操作 ``0.5·(a+a) == a``），不是「改物理凑一致」：势的泛函内容
    （libxc 求值、散度项、真空掩码）一字未改，只把本应相等的「左右」自旋通道钉到同一值。

    条件生效：仅 :func:`_closed_shell_density` 判真（``nspin=2`` 且两通道逐位相等）；否则原样
    返回 ``potential_grid``（真磁 ``ζ ≠ 0`` 与 ``nspin=1`` 逐位不变）。LDA / GGA 通用。
    """
    if not _closed_shell_density(rho_spin_grid):
        return potential_grid
    symmetric = 0.5 * (potential_grid[..., 0] + potential_grid[..., 1])
    return np.stack([symmetric, symmetric], axis=-1)


def _symmetrize_closed_shell_sigma_potential(rho_spin_grid, sigma_potential):
    """ζ=0 时 σ 偏导的通道对称化：``vsigma_uu ↔ vsigma_dd`` 取平均（``vsigma_ud`` 不动）。

    自旋翻转（``up ↔ down``）下 σ 上三角分量 ``[uu, ud, dd]`` 互换首末项，故闭壳层的物理
    对称性要求 ``vsigma_uu == vsigma_dd``。7.2.1 实测 PBE 两者已逐位相等（本函数为恒等操作）；
    对称化在此只为**保证**通量场 ``A_s = Σ_b C_ab·∇ρ_b`` 与对称化后的势同源一致（``A_up ==
    A_down``，见 :func:`_gga_spin_coupling`），不留给未来版本再次引入通道不对称的机会。
    判据同 :func:`_closed_shell_density`（严格 ζ=0；否则原样返回）。
    """
    if not _closed_shell_density(rho_spin_grid):
        return sigma_potential
    symmetric = 0.5 * (sigma_potential[..., 0] + sigma_potential[..., 2])
    return np.stack([symmetric, sigma_potential[..., 1], symmetric], axis=-1)


def calc_exc_vxc_lda_spin(rho_spin_grid):
    """共线自旋极化 LDA 的 ``ε_xc`` 与自旋分辨 ``v_xc``，由 C libxc 7.2.1 求值（BL-spin-01）。

    物理（原子单位 Hartree/Bohr，RULES §5；ADR-0008 共线 LSDA，``nspin`` 是密度分量数）：

    - 输入末轴是自旋通道：``rho_spin_grid[..., 0] = ρ_up``、``[..., 1] = ρ_down``（``nspin = 1``
      时只有一列，即非极化）。**总密度** ``ρ = ρ_up + ρ_down``；每粒子能量 ``zk`` 按它归一。
    - ``E_xc = ∫ ρ(r)·ε_xc(ρ_up, ρ_down) dr``，``ε_xc = ε_x + ε_c``（``LDA_X`` + ``LDA_C_PZ``，
      x 前 c 后，与非极化 :func:`calc_exc_vxc_lda_libxc` 同一求和顺序）。
    - ``v_xc^σ = δE_xc/δρ_σ``（``σ = up/down``）：交换按**精确自旋标度**，相关按 PZ81 的 ζ 插值，
      故 ``ρ_up ≠ ρ_down`` 时上下势不同（libxc 直接给出两个偏导，本函数只做掩码/求和）。
    - 真空：``ρ_up + ρ_down > 1e-14`` 才算占据（**总密度**判据，与
      :func:`calc_exc_vxc_lda_libxc` 的 ``ρ > 1e-14`` 在 ``nspin = 1`` 时逐字一致）；否则
      ``exc`` 与该点的两个 ``vxc`` 分量都取 0。libxc 的 ``dens_threshold`` 关掉（0），真空语义
      只由本掩码定义。
    - **ζ=0 自旋对称化**（ADR-0082 D14）：输入密度两通道**逐位相等**（严格闭壳层）时，返回的
      ``vxc`` 两通道取平均（恢复闭壳层的物理自旋对称不变量，见
      :func:`_symmetrize_closed_shell_potential`）；``nspin = 1`` 与真磁 ``ζ ≠ 0`` 逐位不变。

    Args
        rho_spin_grid: 密度（Bohr⁻³），形状 ``(..., nspin)``，``nspin ∈ {1, 2}``。

    Returns
        ``(exc_grid, vxc_grid)``：``exc_grid`` 形状 ``(...)``（每粒子能量，Hartree/电子）；
        ``vxc_grid`` 形状 ``(..., nspin)``（``v_xc^up`` / ``v_xc^down``，Hartree）。调用方负责
        :math:`E_{xc} = ∫ρ ε_{xc} dr`（**不是** ``∫ρ v_xc``）。

    Raises
        ValueError: ``nspin`` 非法或末轴长度不等于 ``nspin``（见 :func:`adm.scf.libxc.calc_exc_vxc_spin`）。
        OSError: 找不到 C libxc（见 :mod:`adm.scf.libxc`）。
    """
    density = np.asarray(rho_spin_grid, dtype=np.float64)
    if density.ndim < 2 or density.shape[-1] not in libxc.SUPPORTED_NSPIN:
        raise ValueError(
            f"rho_spin_grid 须为 (..., nspin) 且 nspin ∈ {libxc.SUPPORTED_NSPIN}，"
            f"收到形状 {density.shape}"
        )
    nspin = density.shape[-1]
    exchange = libxc.calc_exc_vxc_spin(density, nspin, libxc.LDA_X)
    correlation = libxc.calc_exc_vxc_spin(density, nspin, libxc.LDA_C_PZ)
    occupied = density.sum(axis=-1) > 1e-14
    exc_grid = np.where(occupied, exchange[0] + correlation[0], 0.0)
    vxc_grid = np.where(occupied[..., None], exchange[1] + correlation[1], 0.0)
    return exc_grid, _symmetrize_closed_shell_potential(density, vxc_grid)


def calc_exc_vxc_gga_libxc(rho_grid, g_cart, grid_shape):
    """GGA PBE 的 ``ε_xc`` 与 ``v_xc``，**由 C libxc 7.2.1 求值 + 本仓库做散度势**。

    单卡范围 = PBE 交换关联（``GGA_X_PBE`` 101 + ``GGA_C_PBE`` 130，无合并 id，x + c 两次
    求和）；``nspin = 1``。

    物理（原子单位 Hartree/Bohr，RULES §5；推导与 FD 钉死见任务卡 BL-gga-02）：

    - ``σ(r) = ∇ρ·∇ρ``（Bohr⁻⁸，标量收缩）；``∇ρ`` 由谱梯度
      :func:`adm.scf.planewave.calc_grid_gradient` 给出（``iG`` 乘 FFT 系数）。
    - ``E_xc = ∫ ρ(r)·ε_xc(ρ, σ) dr``；libxc 的 ``zk`` 就是 ``ε_xc``（每粒子）。
    - ``v_xc = δE_xc/δρ = vrho − ∇·(2·vsigma·∇ρ)``，其中 ``vrho = ∂(ρε)/∂ρ``、
      ``vsigma = ∂(ρε)/∂σ``。**libxc 只给这两个偏导，散度项是本函数组装的**（谱散度
      :func:`adm.scf.planewave.calc_grid_divergence`）。因子 2 来自 ``σ`` 的二次型
      （``∂σ/∂∇ρ = 2∇ρ``），符号来自分部积分；二者在离散网格上也是**精确**的泛函导数
      （平移不变 FFT ⇒ ``∇`` 的伴随是 ``−∇``），故 ``v_xc`` 能逐点对上 ``E_xc`` 的中心差分。

    真空：``ρ ≤ 1e-14`` 的点 ``exc = vxc = 0``（判据与
    :func:`calc_exc_vxc_lda_libxc` 逐字一致）。**梯度项另行掩码**：``vsigma`` 在低密度区
    数值上会放大（GGA 的 vsigma ∝ ρ^{-4/3} 量级），若让真空的 ``vsigma`` 参与通量，谱散度
    会把真空噪声摊到全网格；故通量 ``2·vsigma·∇ρ`` 只在占据点非零（``vsigma`` 掩码到 0），
    与 ``exc`` 求和域严格一致——这也是 FD 硬门成立的前提。

    Args
        rho_grid: 实空间密度网格（Bohr⁻³），形状任意、末维长 = ``prod(grid_shape)``。
        g_cart: (npt, 3) 倒格矢（Bohr⁻¹，FFT 频率序，``enumerate_planewaves(...)["g_cart"]``）。
        grid_shape: FFT 网格各轴点数（``enumerate_planewaves(...)["grid_shape"]``）。

    Returns
        ``(exc_grid, vxc_grid)``：与 ``rho_grid`` 同形的每粒子交换关联能（Hartree/电子）与
        交换关联势（Hartree）。调用方负责 :math:`E_{xc} = ∫ρ ε_{xc} dr`。

    Raises
        ValueError: 形状不符，或密度含非有限值（FFT 是全网格算子，单个 NaN/Inf 会污染全局，
            与 elementwise 的 LDA 不同——显式拒绝而非静默产出 NaN 场）。
        OSError: 找不到 C libxc（见 :mod:`adm.scf.libxc`）。
    """
    density = np.asarray(rho_grid, dtype=np.float64)
    if not np.all(np.isfinite(density)):
        raise ValueError("rho_grid contains non-finite values: the spectral gradient spreads them "
                         "over the whole FFT grid (GGA is not elementwise)")
    gradient = calc_grid_gradient(density, g_cart, grid_shape)
    sigma = np.einsum("...a,...a->...", gradient, gradient)
    exchange = libxc.calc_gga_exc_vxc(density, sigma, libxc.GGA_X_PBE)
    correlation = libxc.calc_gga_exc_vxc(density, sigma, libxc.GGA_C_PBE)
    occupied = density > 1e-14
    # 通量只在占据点非零：真空的 vsigma 数值噪声不得经谱散度扩散到全网格（见 docstring）。
    sigma_potential = np.where(occupied, exchange[2] + correlation[2], 0.0)
    flux = 2.0 * sigma_potential[..., None] * gradient
    divergence = calc_grid_divergence(flux, g_cart, grid_shape)
    exc_grid = np.where(occupied, exchange[0] + correlation[0], 0.0)
    vxc_grid = np.where(occupied, exchange[1] + correlation[1] - divergence, 0.0)
    return exc_grid, vxc_grid


def _gga_spin_coupling(sigma_potential):
    """通量系数矩阵 ``C_ab = ∂(ρε)/∂σ_ab`` 的差分权重：``A_a = Σ_b C_ab·∇ρ_b``。

    ``C_aa = 2·vsigma_aa``（σ_aa = ∇ρ_a·∇ρ_a 的二次型，``∂σ_aa/∂∇ρ_a = 2∇ρ_a``）、
    ``C_ab = vsigma_ab``（σ_ab = ∇ρ_a·∇ρ_b 的双线性交叉项，对任一侧的偏导都是另一侧的梯度）。
    系数 2 与 1 是本函数唯一承载的物理，由 2-channel FD 硬门钉死（见
    ``tests/python/test_scf/test_potential_gga_spin.py``）。
    """
    if sigma_potential.shape[-1] == 1:
        return 2.0 * sigma_potential[..., :, None]
    cross = sigma_potential[..., 1]
    first_row = np.stack([2.0 * sigma_potential[..., 0], cross], axis=-1)
    second_row = np.stack([cross, 2.0 * sigma_potential[..., 2]], axis=-1)
    return np.stack([first_row, second_row], axis=-2)


def _gga_spin_gradient(density, g_cart, grid_shape):
    """逐自旋通道的谱梯度，形状 ``(..., npt, nspin, 3)``（channel 轴在 ``-2``）。"""
    return np.stack(
        [
            calc_grid_gradient(density[..., channel], g_cart, grid_shape)
            for channel in range(density.shape[-1])
        ],
        axis=-2,
    )


def _gga_spin_sigma(gradient):
    """``σ_ab = ∇ρ_a·∇ρ_b`` 的上三角分量（末轴 ``[uu, ud, dd]``，与 libxc 交错序一致）。"""
    channel_count = gradient.shape[-2]
    pairs = [(a, b) for a in range(channel_count) for b in range(a, channel_count)]
    return np.stack(
        [
            np.einsum("...i,...i->...", gradient[..., a, :], gradient[..., b, :])
            for a, b in pairs
        ],
        axis=-1,
    )


def calc_exc_vxc_gga_spin_libxc(rho_spin_grid, g_cart, grid_shape):
    """共线自旋极化 GGA PBE 的 ``ε_xc`` 与自旋分辨 ``v_xc``（BL-spin-02）。

    单卡范围 = PBE 交换关联（``GGA_X_PBE`` 101 + ``GGA_C_PBE`` 130，x + c 两次求和），
    ``nspin ∈ {1, 2}``（``nspin = 1`` 是同一内核的超集，逐位退化到
    :func:`calc_exc_vxc_gga_libxc`）。

    物理（原子单位 Hartree/Bohr，RULES §5；ADR-0008 共线）：

    - 输入末轴是自旋通道（``rho_spin_grid[..., 0] = ρ_up``、``[..., 1] = ρ_down``），网格轴在
      其前、末维长 = ``prod(grid_shape)``（与 :func:`calc_exc_vxc_gga_libxc` 同一展平约定）。
    - 每通道独立谱梯度 ``∇ρ_σ``，再合成 σ 的上三角分量
      ``σ_uu = ∇ρ_up·∇ρ_up``、``σ_ud = ∇ρ_up·∇ρ_down``、``σ_dd = ∇ρ_down·∇ρ_down``
      （Bohr⁻⁸，**每格点交错的三个分量**，本地 libxc 7.2.1 实测排布）。
    - ``E_xc = ∫(ρ_up + ρ_down)·ε_xc dr``（libxc 的 ``zk`` 按**总密度**归一）。
    - 交叉通量（GGA 自旋的核心；系数来自 σ 的二次型/双线性，符号来自分部积分）：

          A_up   = 2·vsigma_uu·∇ρ_up +   vsigma_ud·∇ρ_down
          A_down =   vsigma_ud·∇ρ_up + 2·vsigma_dd·∇ρ_down

      ``v_xc^σ = δE_xc/δρ_σ = vrho_σ − ∇·A_σ``（每自旋独立谱散度）。
    - 真空：``ρ_up + ρ_down > 1e-14`` 才算占据（**总密度**判据，同
      :func:`calc_exc_vxc_lda_spin`）；该点的 ``exc`` 与两个通道的 ``vxc`` 都取 0。
      ``vsigma`` 另行掩码到占据点（理由同 :func:`calc_exc_vxc_gga_libxc`：真空的 vsigma
      ∝ ρ^{-4/3}，让谱散度把噪声摊到全网格会破坏 FD 硬门）。
    - **ζ=0 自旋对称化**（ADR-0082 D14）：输入密度两通道**逐位相等**（严格闭壳层）时，``vxc``
      两通道取平均、``vsigma_uu/vsigma_dd`` 取平均（通量场 ``A`` 与势同源一致，见
      :func:`_symmetrize_closed_shell_potential` / :func:`_symmetrize_closed_shell_sigma_potential`）；
      ``nspin = 1`` 与真磁 ``ζ ≠ 0`` 逐位不变。

    Args
        rho_spin_grid: 密度（Bohr⁻³），形状 ``(..., npt, nspin)``。
        g_cart: (npt, 3) 倒格矢（Bohr⁻¹，FFT 频率序）。
        grid_shape: FFT 网格各轴点数。

    Returns
        ``(exc_grid, vxc_grid)``：``exc_grid`` 形状 ``(..., npt)``（Hartree/电子）、
        ``vxc_grid`` 形状 ``(..., npt, nspin)``（``v_xc^up``/``v_xc^down``，Hartree）。
        调用方负责 :math:`E_{xc} = ∫(ρ_up+ρ_down) ε_{xc} dr`。

    Raises
        ValueError: 形状不符、``nspin`` 非法，或密度含非有限值（FFT 是全网格算子，单个
            NaN/Inf 会污染全局——与 LDA 的 elementwise 不同，显式拒绝）。
        OSError: 找不到 C libxc（见 :mod:`adm.scf.libxc`）。
    """
    density = np.asarray(rho_spin_grid, dtype=np.float64)
    if density.ndim < 2 or density.shape[-1] not in libxc.SUPPORTED_NSPIN:
        raise ValueError(
            f"rho_spin_grid 须为 (..., npt, nspin) 且 nspin ∈ {libxc.SUPPORTED_NSPIN}，"
            f"收到形状 {density.shape}"
        )
    if not np.all(np.isfinite(density)):
        raise ValueError("rho_spin_grid contains non-finite values: the spectral gradient spreads "
                         "them over the whole FFT grid (GGA is not elementwise)")
    nspin = density.shape[-1]
    gradient = _gga_spin_gradient(density, g_cart, grid_shape)
    sigma = _gga_spin_sigma(gradient)
    exchange = libxc.calc_gga_exc_vxc_spin(density, sigma, nspin, libxc.GGA_X_PBE)
    correlation = libxc.calc_gga_exc_vxc_spin(density, sigma, nspin, libxc.GGA_C_PBE)
    occupied = density.sum(axis=-1) > 1e-14
    # 通量只在占据点非零：真空 vsigma 数值噪声不得经谱散度扩散到全网格（见 docstring）。
    sigma_potential = np.where(occupied[..., None], exchange[2] + correlation[2], 0.0)
    sigma_potential = _symmetrize_closed_shell_sigma_potential(density, sigma_potential)
    flux = np.einsum("...ab,...bi->...ai", _gga_spin_coupling(sigma_potential), gradient)
    # 每自旋独立谱散度（calc_grid_divergence 只收单通道矢量场，通道维在此展开）。
    divergence = np.stack(
        [
            calc_grid_divergence(flux[..., channel, :], g_cart, grid_shape)
            for channel in range(nspin)
        ],
        axis=-1,
    )
    exc_grid = np.where(occupied, exchange[0] + correlation[0], 0.0)
    vxc_grid = np.where(occupied[..., None], exchange[1] + correlation[1] - divergence, 0.0)
    return exc_grid, _symmetrize_closed_shell_potential(density, vxc_grid)


def _erf_grid(values):
    """``erf`` 逐点求值：标准库 ``math.erf`` 向量化（本层不引入 scipy 依赖）。"""
    data = np.asarray(values, dtype=np.float64)
    function = np.fromiter(
        (math.erf(value) for value in data.ravel()), dtype=np.float64, count=data.size
    )
    return function.reshape(data.shape)


def calc_vloc(g_cart, structure_factor, mesh_r, mesh_rab, local_radial, volume, z_valence):
    """UPF 局域赝势在倒空间的值（**长程 ``−Z/r`` 尾巴解析扣除**，含 ``G = 0`` 分量）。

    赝势局域项的尾部是裸库仑 ``V_loc(r) = −Z/r``（远大于芯半径处严格成立，本赝势到
    ``r_max ≈ 100.6`` Bohr 仍如此），直接对表做 ``j₀`` 变换是**条件收敛**的：``∫₀^{r_max}``
    的截断振荡主导小 ``G`` 分量，价电子因此被过束缚。做法是减去已知长程项
    ``Z·erf(r)/r`` 再解析加回其傅里叶变换（``r → ∞`` 时 ``aux1`` 指数衰减）：

        aux1(r)  = r·V_loc(r) + Z·erf(r)
        I(G)     = ∫ aux1(r)·sin(Gr)/G dr = ∫ aux1(r)·r·j₀(Gr) dr      (G ≠ 0)
        V_loc(G) = S(G)·(4π/Ω)·[I(G) − Z·exp(−G²/4)/G²]

    ``erf`` 的自变量是裸 ``r``（Bohr），参数 1 是纯数值技巧（减去与加回精确对消，结果与之
    无关）；它**不是** :func:`adm.scf.ewald.calc_ewald_energy` 的收敛参数 ``α``，两者不可统一。

    ``G = 0`` 分量是短程势的全空间平均（文献记作 α_Z）：

        V_loc(0) = S(0)·(4π/Ω)·∫[r²·V_loc(r) + Z·r] dr

    有限（``−Z/r`` 的 ``∫r²V dr`` 与 ``+Z·r`` 精确对消）。它必须留在哈密顿量里：那是所有
    ``G`` 的常数平移（本征值整体偏移 ``V_loc(0)``，电荷密度不变），对应的能量由调用方按
    含 ``G = 0`` 分量的 ``⟨ρ(G), V_loc(G)⟩`` 一致计入。库仑 ``G = 0`` 发散由背景中性化吸收
    （Hartree ``G = 0`` 置零 + Ewald 背景项），**不**在此处加发散项。

    径向积分直接用 UPF 自带网格与权重（``Σ f(r_i)·rab_i``，见 docs/design/upf-parser.md §5），
    不插值；``j₀`` 的第二个 ``r`` 就是 UPF 表的 ``r`` 测度。

    Args
        g_cart: (npt, 3) 倒格矢（Bohr⁻¹）。
        structure_factor: (npt,) ``S(G)``（:func:`calc_structure_factor` 的输出，**单位权重**；
            Ewald 的电荷权重结构因子是另一个量，见 :mod:`adm.scf.ewald`）。
        mesh_r / mesh_rab: (nmesh,) 赝势径向网格与积分权重（Bohr）。
        local_radial: (nmesh,) ``V_loc(r)``（**Hartree**，``read_upf`` 已换算）。
        volume: 晶胞体积（Bohr³）。
        z_valence: 赝势价电子数 ``Z``（Hartree 下 ``e² = 1``，即长程项 ``−Z/r`` 的系数；
            ``read_upf(...)["header"]["z_valence"]``）。核单-κ 形：所有传入原子同一个 ``Z``；
            多物种由驱动层逐物种调用累加（已交付，ADR-0033 决策3）。

    Returns
        (npt,) complex128 的 ``V_loc(G)``（``G = 0`` 分量有限，见上）。
    """
    vectors = np.asarray(g_cart, dtype=np.float64)
    g_norm = np.linalg.norm(vectors, axis=1)
    radial = np.asarray(mesh_r, dtype=np.float64)
    weights = np.asarray(mesh_rab, dtype=np.float64)
    local = np.asarray(local_radial, dtype=np.float64)
    if not (radial.shape == weights.shape == local.shape):
        raise ValueError("mesh_r, mesh_rab and local_radial must share one shape")
    charge = float(z_valence)
    if charge < 0.0:
        raise ValueError(f"z_valence must be non-negative, got {charge}")

    # 短程化：r·V + Z·erf(r) 在 r 大于芯半径后指数衰减到 0，把 −Z/r 的条件收敛换成良态积分。
    short_range = radial * local + charge * _erf_grid(radial)
    # 1/G·∫r·V·sin(Gr)dr = ∫(r·V)·r·j₀(Gr)dr —— r² 已吸收进 r·V，测度不再乘 r²。
    radial_sum = calc_radial_bessel_transform(short_range * radial * weights, radial, 0, g_norm)

    # 加回 Z·erf(r)/r 的解析傅里叶变换（erf 参数 1 ⇒ exp(−G²/4)/G²）。
    form_factor = radial_sum.copy()
    nonzero = g_norm > 0.0
    form_factor[nonzero] -= charge * np.exp(-0.25 * g_norm[nonzero] ** 2) / g_norm[nonzero] ** 2
    # G = 0：短程平均 (4π/Ω)∫(r²V + Z r)dr（有限，见 docstring）。
    form_factor[~nonzero] = float(np.sum(radial * (radial * local + charge) * weights))

    vloc_g = (4.0 * np.pi / volume) * form_factor * np.asarray(
        structure_factor, dtype=np.complex128
    )
    return vloc_g
