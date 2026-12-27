"""密度残差能量：``dr2 = E_H[Δρ] = ½·Ω·Re⟨Δρ(G), vh_Δρ(G)⟩``（ADR-0083 D9/D11 共享纯核）。

session 原语 :func:`adm.session.calc_density_residual_energy` 与参考驱动
:func:`adm.scf.run` 的自适应阈值调度（ADR-0083 D8/D11）同消费这一个公式核（机制 G：禁第二套
dr2）。GPU device 支在 :mod:`adm.session._gpu.residual_act` 逐式镜像（cupy 上折叠只回标量）。

复用：正 FFT :func:`adm.scf.planewave.fft_grid_to_g`、Hartree 势
:func:`adm.scf.potential.calc_vhartree`（``G = 0 → 0`` 即 QE 的 ``G ≠ 0`` 求和）、E_H 二次型
:func:`calc_hartree_energy`（与 ``driver._energy._calc_energy_terms`` 同一实现）。
"""

from __future__ import annotations

import numpy as np

from .planewave import fft_grid_to_g
from .potential import calc_vhartree

__all__ = ["calc_density_residual_energy", "calc_hartree_energy"]


def calc_hartree_energy(rho_g: np.ndarray, vh_g: np.ndarray, volume: float) -> float:
    """Hartree 二次型 ``E_H = ½·Ω·Re⟨ρ(G), vh(G)⟩``（Hartree；``ρ``/``vh`` 同一归一化约定）。

    ``rho_g`` / ``vh_g`` 是 ``(npt,)`` 倒空间系数（:func:`adm.scf.planewave.fft_grid_to_g` /
    :func:`adm.scf.potential.calc_vhartree` 的输出）；``volume`` 是晶胞体积 Ω（Bohr³）。本式是
    能量装配（``driver._energy._calc_energy_terms`` 的 ``hartree`` 项）与密度残差能量
    （:func:`calc_density_residual_energy`）的唯一实现（禁第二套二次型）。
    """
    return float(0.5 * float(volume) * np.real(np.vdot(rho_g, vh_g)))


def calc_density_residual_energy(
    delta_rho: np.ndarray, grid_shape: tuple[int, ...], g2: np.ndarray, volume: float
) -> float:
    """``dr2 = E_H[Δρ]``（Hartree，**未** ÷ 电子数；``G = 0`` 天然排除）。

    物理：把 ``Δρ = ρ_out − ρ_in`` 的库仑（Hartree）能量当密度残差量：
    ``½·Ω·Σ_{G≠0}(4π/|G|²)|Δρ(G)|²``；给 ``Δρ`` 加任意常数平移不改变它（
    :func:`adm.scf.potential.calc_vhartree` 的 ``G=0 → 0`` 对应 QE 的 ``G ≠ 0`` 求和）。
    每电子误差估计的 ``÷ max(1, n_electrons)`` 由
    :func:`adm.scf.schedule.get_davidson_conv_thr` 律内做（本核不除，保持能量型未归一的口径）。

    Args
        delta_rho: (npt,) 实空间密度差 ``ρ_out − ρ_in``（C-order 全网格，Bohr⁻³）；调用方按自己
            的数据面成差，本核只做公式（FFT → ``calc_vhartree`` → E_H 二次型）。
        grid_shape: FFT 网格形状 ``(nx, ny, nz)``。
        g2: (npt,) ``|G|²``（Bohr⁻²）。
        volume: 晶胞体积 Ω（Bohr³）。

    Returns
        ``dr2``（Python float，Hartree，≥ 0）：零密度差恒 0；二次型对 Δρ 符号对称。
    """
    rho_g = np.asarray(fft_grid_to_g(delta_rho, grid_shape), dtype=np.complex128)
    vh_g = calc_vhartree(rho_g, g2)
    return calc_hartree_energy(rho_g, vh_g, volume)
