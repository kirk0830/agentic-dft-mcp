"""每迭代的势装配：``ρ_val(G)`` / ``v_H(G)`` / XC 三个实空间量 / 总势 ``V(G)``。

``V`` 与 k 无关（``⟨G+k|V|G'+k⟩ = V(G−G')``），故每步建一次、各 k 只按自己的 G 差矢索引。
这里不做能量积分（那是 :mod:`._energy`），也不做对称化/混合。
"""

from __future__ import annotations

from ..planewave import fft_grid_to_g


def _calc_hartree_potential(rho_grid, g2, grid_shape, calc_vhartree):
    """``ρ_val(G)`` 与 Hartree 势 ``v_H(G)``（只用价密度：芯电荷的库仑效应在局域势里）。"""
    rho_g = fft_grid_to_g(rho_grid, grid_shape)
    return rho_g, calc_vhartree(rho_g, g2)


def _calc_xc_grids(rho_grid, rho_core_grid, calc_exc_vxc):
    """XC 的三个实空间量：``ρ_total = ρ_val + ρ_core``（NLCC）、``ε_xc(r)``、``v_xc(r)``。"""
    rho_total_grid = rho_grid + rho_core_grid
    exc_grid, vxc_grid = calc_exc_vxc(rho_total_grid)
    return rho_total_grid, exc_grid, vxc_grid


def _assemble_potential(vh_g, vxc_grid, vloc_g, grid_shape):
    """总势 ``V(G) = v_H + v_xc + v_loc``（与 k 无关：每步建一次，各 k 只按自己的 G 差矢索引）。"""
    return vh_g + fft_grid_to_g(vxc_grid, grid_shape) + vloc_g
