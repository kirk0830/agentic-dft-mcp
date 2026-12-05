"""收敛后的 Hellmann-Feynman 力步骤：装配 :func:`abk.scf.forces.calc_forces` 的输入。

平面波基与原子位置无关，故位置导数只作用在哈密顿量上；自洽处的隐式项（波函数/密度弛豫）
相消。力的输入是**单原子**径向变换（结构因子置 1），晶体量 = 单原子量 × ``S(G)``。
"""

from __future__ import annotations

import numpy as np

from ..density import calc_rho_from_core
from ..potential import calc_vloc


def _calc_hellmann_feynman_forces(
    config,
    positions,
    volume,
    pws,
    grid_shape,
    rho_new_grid,
    vxc_grid,
    pseudopotential,
    mesh,
    z_valence,
    g_norm,
    use_nlcc,
    has_nlcc,
    evecs_all,
    occupations,
    number_of_bands,
    k_bases,
    kpoints,
    atom_charges,
    calc_forces,
):
    """收敛态的 Hellmann-Feynman 显式位置导数（见 :mod:`abk.scf.forces`）。

    力的输入是**单原子**径向变换（结构因子置 1）：晶体量 = 单原子量 × ``S(G)``，相位的
    ``−iG`` 导数留在 ``forces.py`` 里。这里用同一批 kernel 生成，保证与 ``V_loc(G)`` /
    ``ρ_core(G)`` 只差一个 ``S(G)``。
    """
    unit_structure_factor = np.ones(pws["npt"], dtype=np.complex128)
    vloc_form_factor = calc_vloc(
        pws["g_cart"],
        unit_structure_factor,
        mesh["r"],
        mesh["rab"],
        pseudopotential["local"],
        volume,
        z_valence,
    )
    vxc_final_grid = None
    core_form_factor = None
    if use_nlcc and has_nlcc:
        core_form_factor = calc_rho_from_core(
            g_norm,
            unit_structure_factor,
            mesh["r"],
            mesh["rab"],
            pseudopotential["nlcc"],
            volume,
        )
        # 复用循环最后一轮算出的 v_xc（配对的是该轮的 ρ_in）：收敛处 ρ_in 与 ρ_out 只差
        # O(drho)，对力的影响远低于离散误差，而 `calc_exc_vxc` 的**每次迭代一次**的调用语义
        # 保持不变。
        vxc_final_grid = vxc_grid
    # 每 k 只把**占据非零的前缀带**交给力（σ = 0 时是固定的 N_e/2 个带）。
    wfc_bands = [evecs_all[ik][:, : number_of_bands[ik]].T for ik in range(len(k_bases))]
    band_occupations = [
        occupations[ik][: number_of_bands[ik]] for ik in range(len(k_bases))
    ]
    return calc_forces(
        config["cell"],
        positions,
        volume,
        pws["g_cart"],
        grid_shape,
        rho_new_grid,
        vxc_final_grid,
        vloc_form_factor,
        core_form_factor,
        pseudopotential["nonlocal"]["beta"],
        pseudopotential["nonlocal"]["dij"],
        mesh["r"],
        mesh["rab"],
        wfc_bands,
        band_occupations,
        [basis["gk_cart"] for basis in k_bases],
        kpoints["weights"],
        atom_charges,
        4.0 * config["cutoff_hartree"],
    )
