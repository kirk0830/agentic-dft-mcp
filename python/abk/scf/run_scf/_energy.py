"""能量项：三项 k-求和能量（动能 / KB 非局域 / 带能）与 ``E_total`` / Mermin ``F`` 装配。

``E_total`` 的加和顺序（kinetic + vloc + hartree + xc + nonlocal + ewald）与 k 求和顺序是
数值契约，勿重排（ADR-0027 禁则 4：数值内核不做 I/O、不校验、不打印）。
"""

from __future__ import annotations

import numpy as np

from ._eigensolve import EigensolverStrategy
from ._occupation import _occupied_bands


def _calc_kinetic_energy(k_bases, evecs_all, occupations, number_of_bands, kweights):
    """``T_s = Σ_k w_k Σ_n f_nk⟨ψ_nk|T|ψ_nk⟩``（球内逐 G 对角，``kinetic = |G+k|²/2``）。"""
    kinetic_energy = 0.0
    for ik, basis in enumerate(k_bases):
        wfc_sphere, occupied = _occupied_bands(evecs_all, occupations, number_of_bands, ik)
        kinetic_energy += kweights[ik] * float(
            occupied @ (np.abs(wfc_sphere) ** 2 @ basis["kinetic"])
        )
    return float(kinetic_energy)


def _calc_nonlocal_energy(
    kb_data, evecs_all, occupations, number_of_bands, kweights, volume, eigensolver
):
    """``E_nl = Σ_k w_k Σ_n f_nk⟨ψ_nk|H_KB,k|ψ_nk⟩``（两条策略同一物理，均不物化 ng×ng）。

    - ``DENSE``（golden）：``kb_data[ik]`` 是 ``ng×ng`` 算符，三明治按 einsum 收缩。
    - ``MATRIX_FREE``（生产）：``kb_data[ik] = (P, C)``，用二次型
      ``⟨ψ|H_KB|ψ⟩ = (1/Ω)·becp†·C·becp``（``becp = P†ψ``）——与
      :func:`abk.scf.hamiltonian.hpsi_kb` 的 ``(1/Ω)P·C·P†`` 同口径（``1/Ω`` 只在这里乘一次；
      ``calc_kb_factorization`` 不乘）。``O(ng·rank + rank²)`` 存储，**不出现 ng×ng**。
    """
    nonlocal_energy = 0.0
    dense = eigensolver is EigensolverStrategy.DENSE
    for ik, static in enumerate(kb_data):
        wfc_sphere, occupied = _occupied_bands(evecs_all, occupations, number_of_bands, ik)
        if dense:
            nonlocal_energy += kweights[ik] * float(
                np.real(
                    np.einsum(
                        "i,ij,jk,ik->",
                        occupied,
                        wfc_sphere.conj(),
                        static,
                        wfc_sphere,
                    )
                )
            )
            continue
        projectors, coupling = static
        overlaps = wfc_sphere @ projectors.conj()  # becp = P†ψ：(nband, rank)
        nonlocal_energy += kweights[ik] * float(
            np.real(
                np.einsum(
                    "n,nr,rs,ns->",
                    occupied,
                    overlaps.conj(),
                    coupling,
                    overlaps,
                )
            )
        ) / volume
    return float(nonlocal_energy)


def _calc_band_energy(evals_all, occupations, number_of_bands, kweights):
    """``E_band = Σ_k w_k Σ_n f_nk ε_nk``（含 ``V_loc(G=0)·N_e``，仅供交叉核对）。"""
    band_energy = 0.0
    for ik, values in enumerate(evals_all):
        nband = number_of_bands[ik]
        band_energy += kweights[ik] * float(occupations[ik][:nband] @ values[:nband])
    return float(band_energy)


def _calc_energy_terms(
    rho_g,
    vh_g,
    vloc_g,
    rho_grid,
    rho_total_grid,
    exc_grid,
    vxc_grid,
    volume,
    cell_volume_per_point,
    kinetic_energy,
    nonlocal_energy,
    band_energy,
    ewald_energy,
    entropy,
    smearing_sigma,
):
    """能量各项 + 内部能 ``E_total`` + Mermin 自由能 ``F = E − σ·S``（独立积分，不用本征值和代替）。

    ``E_xc`` 是 ρ_total 的泛函；``∫ρv_xc`` 仍取 ρ_val（``δE_xc/δρ_val = v_xc(ρ_total)``），这样
    恒等式 ``E = Σf·ε − E_H − ∫ρ_val·v_xc + E_xc`` 在自洽处依然成立。``E_total`` 的加和顺序
    （kinetic + vloc + hartree + xc + nonlocal + ewald）是数值契约，勿重排。
    """
    vloc_energy = float(volume * np.real(np.vdot(rho_g, vloc_g)))
    hartree_energy = float(0.5 * volume * np.real(np.vdot(rho_g, vh_g)))
    xc_energy = float(cell_volume_per_point * np.sum(rho_total_grid * exc_grid))
    rho_vxc_integral = float(cell_volume_per_point * np.sum(rho_grid * vxc_grid))
    total_energy = (
        kinetic_energy
        + vloc_energy
        + hartree_energy
        + xc_energy
        + nonlocal_energy
        + ewald_energy
    )
    free_energy = total_energy - smearing_sigma * entropy
    energy_terms = {
        "kinetic": kinetic_energy,
        "vloc": vloc_energy,
        "hartree": hartree_energy,
        "xc": xc_energy,
        "nonlocal": nonlocal_energy,
        "ewald": ewald_energy,
        "band": band_energy,
        "rho_vxc": rho_vxc_integral,
    }
    return energy_terms, total_energy, free_energy
