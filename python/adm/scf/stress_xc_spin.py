"""解析应力的 XC **自旋（nspin=2 共线）/ GGA（PBE）** 组装 + numpy 参考核（wave-7/18e）。

C++ 侧三核已建成验收（契约 ``include/adm/scf/stress.h:152-262``），本模块是同一套代数的
numpy 参考核 + 组装入口：

- :func:`calc_stress_gga_flux`（镜像 ``calc_stress_gga_flux``）：
  ``σ^flux_ij = −(1/npt)·Σ_r A_i·(∂_jρ)``，``A = 2·vsigma·∇ρ``；
- :func:`calc_stress_xc_spin`（镜像 ``calc_stress_xc_spin``）：
  ``σ^xc,spin_ij = +δ_ij·(E_xc − Σ_s∫v_xc^s·ρ_s)/Ω``（**纯对角**）；
- :func:`calc_stress_flux_spin`（镜像 ``calc_stress_flux_spin``）：
  ``σ^flux,spin_ij = −(1/npt)·Σ_r[A_up,i·∂_jρ_up + A_down,i·∂_jρ_down]``。

三个核都逐位对 ``tests/data/stress_gga*/`` 的 C++ golden（解析值 ≤1e-12、对 golden 的固定 G
集合 FD ≤1e-6），见 ``tests/python/test_stress_spin_gga.py``。

**为什么通量核消费 ``A`` 而不是 ``vsigma``**：``vsigma`` 有"能量密度导数 ``∂(ρε)/∂σ``"与
"每粒子 ``∂ε/∂σ``"两种语义（差因子 2 的陷阱）。``A`` 是势管线里已被 2-channel FD 硬门验证过的
通量场，直接消费绕开该歧义（与 C++ 同一裁决）。:func:`gga_flux_field` 复用
:mod:`adm.scf.potential` 的**同一批** helper（``_gga_spin_gradient`` / ``_gga_spin_sigma`` /
``_gga_spin_coupling``）+ 同一 PBE libxc 求值 + 同一**总密度**掩码，故 ``A`` 与 SCF 的
``v_xc`` 同源，不另起炉灶。

**XC 标量的同源口径**：``E_xc`` 与 ``Σ_s∫v_xc^s·ρ_s`` 在生产路径（
:func:`adm.scf.stress_analytic.stress_state_from_reference`、
:func:`adm.scf.stress_run.stress_state_from_result`）直接取参考 SCF 的
``energy_terms["xc"]`` / ``energy_terms["rho_vxc"]``——**与 run 的能量项逐位同源**。
state 未给这两个标量时才由同一批势核从密度现算（golden/oracle 与逐项对照路径）。

**正交组合**：本模块只碰 XC 项（依赖**总密度**与**逐通道价密度**，与物种无关）；逐物种的
局域/KB/NLCC 三项在 :mod:`adm.scf.stress_multispecies`，两者无共享状态 ⇒ 组合是直积
（力的 ``_forces.py`` 先例）。ζ=0（``ρ_up = ρ_down``）时自旋核逐位退化到 nspin=1 核。

``state`` 的增量键（其余键同 :func:`adm.scf.stress_analytic.calc_stress_analytic`）：

- ``xc``：``"lda_pz"``（缺省）或 ``"pbe"``（GGA，与 run 的 ``xc`` 同口径）。
- ``rho_spin_grid``：``(npt, nspin)`` 价密度（Bohr⁻³，C-order 展平网格，通道末轴）；
  缺省（``None``）= nspin=1 且密度在 ``rho_grid``。
- ``xc_energy`` / ``rho_vxc_integral``：参考 SCF 的 ``E_xc`` 与 ``Σ_s∫v_xc^s·ρ_s``（Hartree）；
  缺省则由密度现算。
- ``grid_g_cart`` / ``grid_shape``：**全网格**倒格矢 ``(npt, 3)`` 与 FFT 形状（谱梯度的入参；
  ``g_cart`` 是球内 G，两者不同）。
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from . import libxc
from .potential import (
    _gga_spin_coupling,
    _gga_spin_gradient,
    _gga_spin_sigma,
    _symmetrize_closed_shell_sigma_potential,
    calc_exc_vxc_gga_libxc,
    calc_exc_vxc_gga_spin_libxc,
    calc_exc_vxc_lda_spin,
)

#: 占据判据（**总密度** > 1e-14；与 :mod:`adm.scf.potential` 的势核掩码逐字一致）。
OCCUPIED_THRESHOLD = 1e-14

#: 支持的 ``xc`` 键（与 :data:`adm.scf.input.SUPPORTED_XC` 同集合；本模块只分派 LDA/GGA 两支）。
SUPPORTED_XC = ("lda_pz", "pbe")


# --------------------------------------------------------------------------------- 输入校验
def _cartesian_field(values, label, *, channels=False):
    """``(npt, 3)``（或 ``channels=True`` 时 ``(npt, nspin, 3)``）实空间矢量场 + 有限性校验。

    C++ 侧把三分量拆成三个 span（``flux_x``/``flux_y``/``flux_z``），numpy 侧用末轴 3 表达同一个
    张量——契约同形，只是打包方式随语言习惯。
    """
    field = np.asarray(values, dtype=np.float64)
    expected = 3 if channels else 2
    if field.ndim != expected or field.shape[-1] != 3:
        shape = "(npt, nspin, 3)" if channels else "(npt, 3)"
        raise ValueError(f"{label} must be {shape}, got {field.shape}")
    if not np.all(np.isfinite(field)):
        raise ValueError(f"{label} contains non-finite values")
    return field


def _channel_density(values, label):
    """``(npt, nspin)`` 每通道密度场 + 有限性校验（``nspin`` ∈ {1, 2}）。"""
    density = np.asarray(values, dtype=np.float64)
    if density.ndim != 2 or density.shape[-1] not in (1, 2):
        raise ValueError(f"{label} must be (npt, nspin) with nspin in (1, 2), got {density.shape}")
    if not np.all(np.isfinite(density)):
        raise ValueError(f"{label} contains non-finite values")
    return density


# ------------------------------------------------------------------------------------- 三个核
def calc_stress_gga_flux(flux_cart, gradient_cart, npt):
    """GGA 通量项（镜像 ``calc_stress_gga_flux``）：``σ^flux_ij = −(1/npt)·Σ_r A_i·(∂_jρ)``。

    ``A`` 是 ``calc_gga_flux`` 已算好的通量场（``2·vsigma·∇ρ``），``∇ρ`` 是谱梯度输出；本核只做
    逐格点张量收缩，**无新谱算子、无 FFT**。对角项**不含**在本核（完整 GGA XC 应力 = 对角核
    :func:`calc_stress_xc_spin` + 本核）。``∇ρ = 0``（均匀气）时逐位输出 0。

    Args
        flux_cart: ``(npt, 3)`` 通量场 ``A``（Hartree/Bohr³ 量纲由势核给出）。
        gradient_cart: ``(npt, 3)`` 密度梯度 ``∇ρ``（Bohr⁻⁴）。
        npt: **全局**网格点数；``1/npt`` 是离散测度 ``Ω/npt`` 与 ``1/Ω`` 的对消（只除一次）。

    Returns
        ``(3, 3)`` 对称应力矩阵（Hartree/Bohr³，拉伸为正，Voigt 序 ``xx/yy/zz/yz/xz/xy``）。
    """
    flux = _cartesian_field(flux_cart, "flux_cart")
    gradient = _cartesian_field(gradient_cart, "gradient_cart")
    points = int(npt)
    if points <= 0:
        raise ValueError(f"npt must be positive, got {npt}")
    if flux.shape != gradient.shape:
        raise ValueError(f"flux {flux.shape} and gradient {gradient.shape} shapes differ")
    return -np.einsum("ni,nj->ij", flux, gradient) / float(points)


def calc_stress_xc_diagonal(xc_energy, rho_vxc_integral, volume):
    """XC 的**纯对角**项 ``σ^xc_ij = +δ_ij·(E_xc − Σ_s∫v_xc^s·ρ_s)/Ω``。

    对角性的来源：价密度在非对角应变下无稀释（``∂ρ_v/∂ε_ij = −δ_ij·ρ_v``），故只有对角分量。
    GGA 梯度对各向异性贡献在通量项（:func:`calc_stress_gga_flux` /
    :func:`calc_stress_flux_spin`），不进本式。
    """
    energy = float(xc_energy)
    integral = float(rho_vxc_integral)
    cell_volume = float(volume)
    if not np.isfinite(energy) or not np.isfinite(integral):
        raise ValueError("xc_energy and rho_vxc_integral must be finite")
    if not np.isfinite(cell_volume) or cell_volume <= 0.0:
        raise ValueError(f"volume must be positive and finite, got {volume}")
    return np.eye(3) * (energy - integral) / cell_volume


def calc_stress_xc_spin(xc_energy, vxc_spin, rho_spin, volume, npt):
    """自旋（nspin=2 共线）per-channel 对角项（镜像 ``calc_stress_xc_spin``）。

    ``v_xc^s = vrho_s − ∇·A_s`` 是**完整** GGA 自旋势（只喂 ``vrho`` 会漏通量散度，U8 陷阱），
    ``ρ_s`` 是每通道价密度；``Σ_s∫v_s ρ_s`` 用离散测度 ``Ω/npt`` 求和后只除一次 ``Ω``。
    """
    potential = _channel_density(vxc_spin, "vxc_spin")
    density = _channel_density(rho_spin, "rho_spin")
    points = int(npt)
    if points <= 0:
        raise ValueError(f"npt must be positive, got {npt}")
    if potential.shape != density.shape:
        raise ValueError(f"vxc_spin {potential.shape} and rho_spin {density.shape} differ")
    integral = float(volume) / float(points) * float(np.sum(potential * density))
    return calc_stress_xc_diagonal(xc_energy, integral, volume)


def calc_stress_flux_spin(flux_spin, gradient_spin, npt):
    """自旋 GGA **交叉通道**通量项（镜像 ``calc_stress_flux_spin``）。

    ``σ^flux,spin_ij = −(1/npt)·Σ_r[A_up,i·∂_jρ_up + A_down,i·∂_jρ_down]``，其中
    ``A_up = 2·vsigma_uu·∇ρ_up + vsigma_ud·∇ρ_down``、``A_down = vsigma_ud·∇ρ_up +
    2·vsigma_dd·∇ρ_down``（交叉通道 ``vsigma_ud`` **无因子 2**，系数已由 ``A`` 吸收）。

    ``nspin = 1``（``flux_spin`` 形状 ``(npt, 1, 3)``）时逐位退化回
    :func:`calc_stress_gga_flux`（ζ=0 退化锚点）。
    """
    flux = _cartesian_field(flux_spin, "flux_spin", channels=True)
    gradient = _cartesian_field(gradient_spin, "gradient_spin", channels=True)
    points = int(npt)
    if points <= 0:
        raise ValueError(f"npt must be positive, got {npt}")
    if flux.shape != gradient.shape:
        raise ValueError(f"flux {flux.shape} and gradient {gradient.shape} shapes differ")
    return -np.einsum("nsa,nsb->ab", flux, gradient) / float(points)


# ------------------------------------------------------------------------------ 场与组装入口
def gga_flux_field(rho_spin, g_cart, grid_shape):
    """GGA 通量场 ``A_s = Σ_b C_ab·∇ρ_b``（``(npt, nspin, 3)``）与每通道梯度。

    ``C_aa = 2·vsigma_aa``、``C_ab = vsigma_ab``（``σ`` 的二次型/双线性偏导），由
    :func:`adm.scf.potential._gga_spin_coupling` 给出——与 SCF 势核**同一函数**，故 ``A`` 与
    ``v_xc = vrho − ∇·A`` 的 ``A`` 同源。``vsigma`` 按**总密度**掩码到占据点（真空点的 vsigma
    ∝ ρ^{-4/3} 会把噪声经谱散度摊到全网格，破坏 FD 硬门）。ζ=0 闭壳层（两通道逐位相等）时
    ``vsigma_uu/vsigma_dd`` 与势核走同一对称化（ADR-0082 D14，
    :func:`adm.scf.potential._symmetrize_closed_shell_sigma_potential`），保证 ``A`` 与对称化后
    的 ``v_xc`` 同源一致（真磁 ``ζ ≠ 0`` / ``nspin = 1`` 逐位不变）。

    Args
        rho_spin: ``(npt, nspin)`` 价密度（每通道，Bohr⁻³）。
        g_cart: ``(npt, 3)`` **全网格**倒格矢（Bohr⁻¹，FFT 频率序）。
        grid_shape: FFT 网格各轴点数。

    Returns
        ``(gradient, flux)``：各 ``(npt, nspin, 3)``。``nspin = 1`` 时与势管线
        ``2·vsigma·∇ρ`` 逐位相同。
    """
    density = _channel_density(rho_spin, "rho_spin")
    gradient = _gga_spin_gradient(density, g_cart, grid_shape)
    sigma = _gga_spin_sigma(gradient)
    nspin = density.shape[-1]
    exchange = libxc.calc_gga_exc_vxc_spin(density, sigma, nspin, libxc.GGA_X_PBE)
    correlation = libxc.calc_gga_exc_vxc_spin(density, sigma, nspin, libxc.GGA_C_PBE)
    occupied = density.sum(axis=-1) > OCCUPIED_THRESHOLD
    sigma_potential = np.where(occupied[..., None], exchange[2] + correlation[2], 0.0)
    sigma_potential = _symmetrize_closed_shell_sigma_potential(density, sigma_potential)
    return gradient, np.einsum("...ab,...bi->...ai", _gga_spin_coupling(sigma_potential), gradient)


def _grid_inputs(state, points):
    """全网格谱梯度入参 ``(g_cart, grid_shape)``（缺即报错，不猜）。"""
    if "grid_g_cart" not in state or "grid_shape" not in state:
        raise ValueError(
            "GGA stress needs the full-grid spectral inputs 'grid_g_cart' (npt, 3) and "
            "'grid_shape': the flux field A = 2·vsigma·∇ρ is a spectral-gradient quantity "
            "(state['g_cart'] is the sphere, not the FFT grid)"
        )
    g_cart = np.asarray(state["grid_g_cart"], dtype=np.float64)
    if g_cart.shape != (int(points), 3):
        raise ValueError(f"grid_g_cart must be ({int(points)}, 3), got {g_cart.shape}")
    return g_cart, tuple(int(value) for value in np.asarray(state["grid_shape"]).ravel())


def _xc_grids(rho_spin, xc, g_cart, grid_shape):
    """逐次 XC 求值（``exc`` 与 ``vxc``），与 run 的 XC 注入点逐字同源。

    ``nspin=1`` + ``pbe`` 用 :func:`adm.scf.potential.calc_exc_vxc_gga_libxc`、``nspin=2`` +
    ``pbe`` 用 :func:`adm.scf.potential.calc_exc_vxc_gga_spin_libxc`、``lda_pz`` 用
    :func:`adm.scf.potential.calc_exc_vxc_lda_spin`（``nspin=1`` 时逐位退化 LDA-PZ 标量式）。
    ``exc`` 按**总密度**归一（``ε_xc`` 的定义），``vxc`` 是每通道势。
    """
    if xc == "pbe":
        if g_cart is None:
            raise ValueError("GGA XC evaluation needs the full-grid 'grid_g_cart' / 'grid_shape'")
        if rho_spin.shape[-1] == 1:
            exc, vxc = calc_exc_vxc_gga_libxc(rho_spin[:, 0], g_cart, grid_shape)
            return exc, vxc[:, None]
        return calc_exc_vxc_gga_spin_libxc(rho_spin, g_cart, grid_shape)
    exc, vxc = calc_exc_vxc_lda_spin(rho_spin)
    return exc, vxc


def calc_stress_xc_terms(state: Mapping[str, Any], volume: float) -> tuple:
    """XC 项的组装（自旋/GGA）：返回 ``(xc, xc_flux)`` 两个 ``(3, 3)``。

    ``xc`` = 对角项 **加** 通量项（与 C++ 的加法扩展口径一致：完整 GGA XC 应力 = 对角核 + 通量核）；
    ``xc_flux`` 是其中通量项（LDA 时为零矩阵），只为逐项诊断/钉死用，**不再进总装**
    （``StressAnalytic.total`` 的七项之和已含在 ``xc`` 里）。

    标量口径：state 给出 ``xc_energy`` / ``rho_vxc_integral``（生产路径 = 参考 SCF 的
    ``energy_terms["xc"]`` / ``energy_terms["rho_vxc"]``）即**直接用**，保证与 run 能量项
    同源；缺哪个就由同一批势核从密度现算那个（golden/oracle 路径）。

    Raises
        ValueError: ``xc`` 不在 :data:`SUPPORTED_XC`、密度形状不符、GGA 缺全网格谱入参。
    """
    xc = str(state.get("xc", "lda_pz"))
    if xc not in SUPPORTED_XC:
        raise ValueError(f"xc={xc!r} unsupported; expected one of {SUPPORTED_XC}")
    spin_density = state.get("rho_spin_grid")
    if spin_density is None:
        if "rho_grid" not in state:
            raise ValueError("XC stress needs 'rho_spin_grid' (npt, nspin) or 'rho_grid' (npt,)")
        rho_spin = np.asarray(state["rho_grid"], dtype=np.float64)[:, None]
    else:
        rho_spin = _channel_density(spin_density, "rho_spin_grid")
    points = rho_spin.shape[0]
    g_cart = grid_shape = None
    flux = np.zeros((3, 3))
    if xc == "pbe":
        g_cart, grid_shape = _grid_inputs(state, points)
        gradient, flux_field = gga_flux_field(rho_spin, g_cart, grid_shape)
        flux = (calc_stress_gga_flux(flux_field[:, 0], gradient[:, 0], points)
                if rho_spin.shape[-1] == 1
                else calc_stress_flux_spin(flux_field, gradient, points))
    xc_energy = state.get("xc_energy")
    rho_vxc = state.get("rho_vxc_integral")
    if xc_energy is None or rho_vxc is None:
        exc, vxc = _xc_grids(rho_spin, xc, g_cart, grid_shape)
        weight = float(volume) / float(points)
        if xc_energy is None:
            xc_energy = weight * float(np.sum(rho_spin.sum(axis=-1) * exc))
        if rho_vxc is None:
            rho_vxc = weight * float(np.sum(vxc * rho_spin))
    diagonal = calc_stress_xc_diagonal(xc_energy, rho_vxc, volume)
    return diagonal + flux, flux
