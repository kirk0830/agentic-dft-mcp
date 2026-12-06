"""密度步骤：``ρ(r) = Σ_k w_k Σ_n f_nk|ψ_nk(r)|²``（k 求和，权重与求和顺序即契约）。

自旋（ADR-0032 决策2）：``nspin=2`` 时逐 k 把两通道占据带装成 ``(nspin, nbands, npt)`` 再调
:func:`abk.scf.density.calc_rho_from_wfc_spin`，返回通道末轴的 ``(npt, nspin)``。``nspin=1`` 的
单通道路径**逐字保留**原表达式（既有 SCF 轨迹逐位不变）。
"""

from __future__ import annotations

import numpy as np

from ._occupation import _occupied_bands


def _split_density_equally(total_density, nspin):
    """把总密度按通道均分：``(npt,) → (npt, nspin)``，每通道 ``ρ_total/nspin``（ζ=0 对称）。

    BL-spin-06a 只有对称（ζ=0）起点：初始播种与总密度混合后的还原共用这一条均分口径，故
    ``ρ_up = ρ_down = ρ_total/2``（磁矩播种破对称与磁矩独立混合留 BL-spin-06b，ADR-0032 决策3）。
    """
    share = np.asarray(total_density, dtype=np.float64) / float(nspin)
    return np.stack([share] * nspin, axis=-1)


def _assemble_band_wfc(evecs_all, occupations, number_of_bands, ik, basis, npt, nspin):
    """第 ``ik`` 个 k 的占据带系数与占据数：单通道 ``(nbands, npt)`` 或自旋 ``(nspin, nbands, npt)``。

    单通道是既有逐 k 注入契约（``calc_rho`` 收到该 k 的 ``(nbands, npt)``，逐位不变）；自旋时
    把两通道堆到首轴（:func:`abk.scf.density.calc_rho_from_wfc_spin` 的规整张量契约）。各通道的
    占据带数**可以不同**（展宽时按通道各自下溢）：取最大者做 ``nbands``，较短通道的空位补零
    系数与零占据（零占据不贡献密度，也不改变其余算术）。
    """
    if nspin == 1:
        wfc_sphere, occupied = _occupied_bands(evecs_all, occupations, number_of_bands, ik)
        wfc_g = np.zeros((wfc_sphere.shape[0], npt), dtype=np.complex128)
        wfc_g[:, basis["sphere_index"]] = wfc_sphere
        return wfc_g, occupied
    channels = [
        _occupied_bands(evecs_all, occupations, number_of_bands, ik, ispin)
        for ispin in range(nspin)
    ]
    nbands = max(wfc_sphere.shape[0] for wfc_sphere, _ in channels)
    coefficients = np.zeros((nspin, nbands, npt), dtype=np.complex128)
    band_occupations = np.zeros((nspin, nbands))
    for ispin, (wfc_sphere, occupied) in enumerate(channels):
        # 高级索引把球内维放到最前（(ng, nband)），故系数转置后写入。
        coefficients[ispin, : wfc_sphere.shape[0], basis["sphere_index"]] = wfc_sphere.T
        band_occupations[ispin, : occupied.size] = occupied
    return coefficients, band_occupations


def _calc_rho_from_bands(
    k_bases,
    evecs_all,
    occupations,
    number_of_bands,
    kweights,
    volume,
    npt,
    grid_shape,
    calc_rho,
    nspin=1,
):
    """``ρ(r) = Σ_k w_k Σ_n f_nk|ψ_nk(r)|²``（k 求和，权重与求和顺序即契约）。

    ψ 的 k 相位在 ``|·|²`` 中消去，故每 k 只需把 ``u_nk = Σ_G c e^{iG·r}``（周期部分）放回
    FFT 网格再取模方。

    自旋（``nspin=2``）时返回 ``(npt, nspin)``：``calc_rho`` 收到该 k 的 ``(nspin, nbands, npt)``
    并返回 ``(npt, nspin)``（通道末轴，ADR-0032 决策2）。``nspin=1`` 返回 ``(npt,)``，与既有逐位相同。
    """
    rho_grid = np.zeros(npt) if nspin == 1 else np.zeros((npt, nspin))
    for ik, basis in enumerate(k_bases):
        coefficients, band_occupations = _assemble_band_wfc(
            evecs_all, occupations, number_of_bands, ik, basis, npt, nspin
        )
        rho_grid += kweights[ik] * calc_rho(coefficients, band_occupations, volume, grid_shape)
    return rho_grid
