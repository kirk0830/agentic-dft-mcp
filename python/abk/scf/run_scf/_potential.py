"""每迭代的势装配：``ρ_val(G)`` / ``v_H(G)`` / XC 三个实空间量 / 总势 ``V(G)``。

``V`` 与 k 无关（``⟨G+k|V|G'+k⟩ = V(G−G')``），故每步建一次、各 k 只按自己的 G 差矢索引。
这里不做能量积分（那是 :mod:`._energy`），也不做对称化/混合。

**自旋通道末轴**（ADR-0032 决策2/4）：``rho_grid`` / ``vxc_grid`` / 返回的 ``V`` 都接受
``(npt,)``（nspin=1，既有单通道路径）或 ``(npt, nspin)``（共线自旋，``nspin ∈ {1, 2}``，
通道是末轴，与自旋 XC 核逐字一致）。``(npt,)`` 分支**逐字保留**原表达式（既有 SCF 轨迹逐位
不变）；自旋分支把自旋无关的芯密度按 ``ρ_core/nspin`` 均分给各通道后逐通道调注入点。
Hartree 势仍只用**总**价密度（``_calc_hartree_potential`` 收 ``(npt,)``，自旋时由调用方传
``ρ_up + ρ_down``）：两通道的 ``H`` 因此只差 ``v_xc^σ``（ADR-0008）。
"""

from __future__ import annotations

import numpy as np

from ..planewave import fft_grid_to_g

#: 共线自旋的通道数（ADR-0032：``nspin`` 是密度分量数；非共线 4 不在本批）。
SUPPORTED_NSPIN = (1, 2)


def _check_spin_grid(values, name):
    """规整通道末轴容器并返回 ``(array, nspin)``：``(npt,)`` → nspin=1、``(npt,nspin)`` → nspin。

    通道末轴 ``(npt, nspin)`` 是唯一规范索引序（ADR-0032 决策2），非法维数/通道数立即
    ``ValueError``（不静默按轴猜）。势装配与本征分派共用这一处校验（单一来源）。
    """
    array = np.asarray(values)
    if array.ndim == 1:
        return array, 1
    if array.ndim == 2 and array.shape[-1] in SUPPORTED_NSPIN:
        return array, array.shape[-1]
    raise ValueError(
        f"{name} must be (npt,) or (npt, nspin={SUPPORTED_NSPIN}), got {array.shape}"
    )


def _call_exc_vxc(calc_exc_vxc, rho_grid, g_cart, grid_shape):
    """调 XC 注入点（ADR-0032 决策4 的注入契约）：LDA ``f(ρ)`` / GGA ``f(ρ, g_cart, grid_shape)``。

    ``g_cart``/``grid_shape`` 必须成对给出（GGA 谱梯度需要网格度量）；两者都缺省时就是既有
    LDA 单参调用——签名与行为逐位不变。本卡只接 LDA（``calc_exc_vxc_lda_spin``），GGA 进
    ``run_scf`` 的参数位在此**预留**，避免 GGA 卡二次改契约。
    """
    if (g_cart is None) != (grid_shape is None):
        raise ValueError(
            "g_cart and grid_shape must be provided together (GGA XC injection contract)"
        )
    if g_cart is None:
        return calc_exc_vxc(rho_grid)
    return calc_exc_vxc(rho_grid, g_cart, grid_shape)


def _calc_hartree_potential(rho_grid, g2, grid_shape, calc_vhartree):
    """``ρ_val(G)`` 与 Hartree 势 ``v_H(G)``（只用价密度：芯电荷的库仑效应在局域势里）。

    ``rho_grid`` 是**总**价密度 ``(npt,)``（自旋时 = ``ρ_up + ρ_down``，由调用方求和）：Hartree
    只看总电荷，故它与自旋通道数无关，两通道共享同一份 ``v_H``（ADR-0008）。
    """
    rho_g = fft_grid_to_g(rho_grid, grid_shape)
    return rho_g, calc_vhartree(rho_g, g2)


def _calc_xc_grids(rho_grid, rho_core_grid, calc_exc_vxc, *, g_cart=None, grid_shape=None):
    """XC 的三个实空间量：``ρ_xc = ρ_val + ρ_core/nspin``（NLCC）、``ε_xc(r)``、``v_xc(r)``。

    芯密度与自旋无关，自旋时每个通道各加 ``ρ_core/nspin``（docs/design/python-scf-flow.md
    「NLCC 分通道」约定），故两通道的芯贡献之和恰为整份 ``ρ_core``；``nspin=1`` 时
    ``ρ_core/1`` 就是既有单通道表达式（逐位不变）。

    Args
        rho_grid: ``(npt,)`` 价密度或 ``(npt, nspin)`` 自旋分辨价密度（Bohr⁻³）。
        rho_core_grid: ``(npt,)`` NLCC 芯密度（自旋无关；赝势无 NLCC 段时全零）。
        calc_exc_vxc: XC 注入点（``calc_exc_vxc_lda_pz`` / ``calc_exc_vxc_lda_spin``；GGA 形参
            预留见 :func:`_call_exc_vxc`）。
        g_cart / grid_shape: GGA 预留（成对给出才转发给注入点）。

    Returns
        ``(rho_total_grid, exc_grid, vxc_grid)``：输入密度形状的 ``ρ_xc``、``(npt,)`` 的每粒子
        ``ε_xc`` 与**与输入同形**的 ``v_xc``（自旋时 ``(npt, nspin)``，通道末轴）。
    """
    density, nspin = _check_spin_grid(rho_grid, "rho_grid")
    core = np.asarray(rho_core_grid)
    if density.ndim == 1:
        rho_total_grid = density + core
    else:
        if core.shape != (density.shape[0],):
            raise ValueError(
                f"rho_core_grid must be (npt,) = ({density.shape[0]},) for a spin density, "
                f"got {core.shape}"
            )
        rho_total_grid = density + (core / nspin)[:, np.newaxis]
    exc_grid, vxc_grid = _call_exc_vxc(calc_exc_vxc, rho_total_grid, g_cart, grid_shape)
    return rho_total_grid, exc_grid, vxc_grid


def _assemble_potential(vh_g, vxc_grid, vloc_g, grid_shape):
    """总势 ``V(G) = v_H + v_xc + v_loc``（与 k 无关：每步建一次，各 k 只按自己的 G 差矢索引）。

    ``v_H``（总密度）与 ``v_loc`` **自旋无关**（ADR-0008：两通道的 ``H`` 只差 ``v_xc^σ``），
    故两通道逐位共享同一份；自旋通道只在 ``v_xc^σ`` 上分道。``vxc_grid`` 是 ``(npt,)`` 时返回
    ``(npt,)``（既有路径逐位不变），是 ``(npt, nspin)`` 时返回 ``(npt, nspin)`` 的堆叠势
    （通道末轴，ADR-0032 决策2）。
    """
    values, nspin = _check_spin_grid(vxc_grid, "vxc_grid")
    if values.ndim == 1:
        return vh_g + fft_grid_to_g(values, grid_shape) + vloc_g
    channels = [
        vh_g + fft_grid_to_g(values[:, ispin], grid_shape) + vloc_g
        for ispin in range(nspin)
    ]
    return np.stack(channels, axis=-1)
