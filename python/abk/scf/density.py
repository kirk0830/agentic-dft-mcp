"""密度 kernel：从波函数 / 从原子赝密度累积电荷密度（numpy 参考实现，ADR-0017 step2/3）。

命名依据 docs/design/scf-algorithms.md（同量多法带来源：``calc_rho_from_wfc`` vs
``calc_rho_from_atomic``）。单位 Hartree / Bohr：密度 Bohr⁻³，倒空间密度系数按
``ρ(G) = (1/volume)∫ρ(r)e^{-iG·r}dr``（:mod:`abk.scf.planewave` 的 FFT 归一化）。
"""

from __future__ import annotations

import numpy as np

from .bessel import calc_radial_bessel_transform
from .planewave import fft_g_to_grid


def calc_rho_from_wfc(wfc_g, occupation, volume, grid_shape):
    """``ρ(r) = Σ_i f_i |ψ_i(r)|²``，由展平 FFT 网格上的波函数系数累积。

    ``ψ(r) = (1/√volume) Σ_G ψ_G e^{iG·r}``：FFT 逆变换自带 ``Σ_G ψ_G e^{iG·r}``，再除 ``√volume``。

    Args
        wfc_g: (nbands, npt) 波函数系数（npt = ``prod(grid_shape)``，球外分量须为 0）。
        occupation: (nbands,) 占据数（含自旋简并，闭壳层为 2）。
        volume: 晶胞体积（Bohr³）。
        grid_shape: FFT 网格形状。

    Returns
        (npt,) float64 实空间密度（Bohr⁻³）。归一化 ``Σ_r ρ·dV = Σ_i f_i``。
    """
    coefficients = np.asarray(wfc_g)
    weights = np.asarray(occupation, dtype=np.float64)
    if coefficients.ndim != 2:
        raise ValueError(f"wfc_g must be (nbands, npt), got {coefficients.shape}")
    if weights.shape != (coefficients.shape[0],):
        raise ValueError(
            f"occupation length {weights.shape} != nbands {coefficients.shape[0]}"
        )
    psi_grid = fft_g_to_grid(coefficients, grid_shape) / np.sqrt(volume)
    return np.sum(weights[:, None] * np.abs(psi_grid) ** 2, axis=0)


def calc_rho_from_atomic(g_norm, structure_factor, mesh_r, mesh_rab, rhoatom, volume):
    """原子赝密度叠加的**倒空间**电荷密度（SCF 初始猜测）。

    UPF 的 ``PP_RHOATOM`` 是 ``4πr²ρ(r)`` 径向密度（docs/design/upf-parser.md §8），故

        ρ_atom(G) = (1/volume) ∫ 4πr²ρ(r) j₀(Gr) dr = (1/volume) Σ_k rhoatom_k·j₀(G·r_k)·rab_k

    Args
        g_norm: (npt,) ``|G|``（Bohr⁻¹）。
        structure_factor: (npt,) ``S(G)``（原子位置已并入）。
        mesh_r / mesh_rab: (nmesh,) 径向网格与权重（Bohr）。
        rhoatom: (nmesh,) ``4πr²ρ`` 径向密度（Bohr⁻¹）。
        volume: 晶胞体积（Bohr³）。

    Returns
        (npt,) complex128：``ρ(G)``。``G = 0`` 分量即 ``z_valence·natom/volume``（均匀背景），
        由 ``S(0) = natom`` 自动给出。
    """
    radial = np.asarray(mesh_r, dtype=np.float64)
    weights = np.asarray(mesh_rab, dtype=np.float64)
    radial_density = np.asarray(rhoatom, dtype=np.float64)
    if not (radial.shape == weights.shape == radial_density.shape):
        raise ValueError("mesh_r, mesh_rab and rhoatom must share one shape")
    radial_sum = calc_radial_bessel_transform(
        radial_density * weights, radial, 0, np.asarray(g_norm, dtype=np.float64)
    )
    return radial_sum * np.asarray(structure_factor, dtype=np.complex128) / volume


def calc_rho_from_core(g_norm, structure_factor, mesh_r, mesh_rab, core_radial, volume):
    """NLCC 芯密度叠加的**倒空间**电荷密度 ``ρ_core(G)``（只进 XC，不进 Hartree）。

    UPF 的 ``PP_NLCC`` 是**体密度** ρ_c（Bohr⁻³，不含 4πr²，见 docs/design/upf-parser.md §10.4），故

        ρ_core(G) = (4π/volume) ∫ r²ρ_c(r) j₀(Gr) dr
                  = (1/volume) Σ_k [4π r_k²ρ_c(r_k)]·j₀(G·r_k)·rab_k

    即先用 ``4πr²`` 把体密度转成 :func:`calc_rho_from_atomic` 约定的径向密度再委托给它。
    **不归一化**：``4π∫r²ρ_c dr``（有效部分芯电荷）是文件设计值（Si TM 为 1.6976，不是 10），
    任何缩放都会改变 XC 泛函的输入密度。

    Args
        g_norm: (npt,) ``|G|``（Bohr⁻¹）。
        structure_factor: (npt,) ``S(G)``（原子位置已并入）。
        mesh_r / mesh_rab: (nmesh,) 径向网格与权重（Bohr）。
        core_radial: (nmesh,) 体密度 ρ_c(r)（Bohr⁻³；``nlcc=None`` 时调用方不得调用本函数）。
        volume: 晶胞体积（Bohr³）。

    Returns
        (npt,) complex128：``ρ_core(G)``。``G = 0`` 分量即 ``N_eff·natom/volume``（芯电荷均匀背景）。
    """
    radial = np.asarray(mesh_r, dtype=np.float64)
    weights = np.asarray(mesh_rab, dtype=np.float64)
    core_density = np.asarray(core_radial, dtype=np.float64)
    if not (radial.shape == weights.shape == core_density.shape):
        raise ValueError("mesh_r, mesh_rab and core_radial must share one shape")
    # 体密度 → 4πr²ρ 径向密度（PP_RHOATOM 约定），之后的测度/结构因子/体积归一完全相同。
    radial_density = 4.0 * np.pi * radial * radial * core_density
    return calc_rho_from_atomic(
        g_norm, structure_factor, mesh_r, mesh_rab, radial_density, volume
    )
