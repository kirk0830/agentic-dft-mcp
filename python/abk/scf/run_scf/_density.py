"""密度步骤：``ρ(r) = Σ_k w_k Σ_n f_nk|ψ_nk(r)|²``（k 求和，权重与求和顺序即契约）。"""

from __future__ import annotations

import numpy as np

from ._occupation import _occupied_bands


def _calc_rho_from_bands(
    k_bases, evecs_all, occupations, number_of_bands, kweights, volume, npt, grid_shape, calc_rho
):
    """``ρ(r) = Σ_k w_k Σ_n f_nk|ψ_nk(r)|²``（k 求和，权重与求和顺序即契约）。

    ψ 的 k 相位在 ``|·|²`` 中消去，故每 k 只需把 ``u_nk = Σ_G c e^{iG·r}``（周期部分）放回
    FFT 网格再取模方。
    """
    rho_grid = np.zeros(npt)
    for ik, basis in enumerate(k_bases):
        wfc_sphere, occupied = _occupied_bands(evecs_all, occupations, number_of_bands, ik)
        wfc_g = np.zeros((wfc_sphere.shape[0], npt), dtype=np.complex128)
        wfc_g[:, basis["sphere_index"]] = wfc_sphere
        rho_grid += kweights[ik] * calc_rho(wfc_g, occupied, volume, grid_shape)
    return rho_grid
