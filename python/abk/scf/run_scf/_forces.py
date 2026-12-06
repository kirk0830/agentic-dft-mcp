"""收敛后的 Hellmann-Feynman 力步骤：装配 :func:`abk.scf.forces.calc_forces` 的输入。

平面波基与原子位置无关，故位置导数只作用在哈密顿量上；自洽处的隐式项（波函数/密度弛豫）
相消。力的输入是**单原子**径向变换（结构因子置 1），晶体量 = 单原子量 × ``S(G)``。

**自旋（BL-spin-07）**：``calc_forces`` 的 19 参签名与四项实现**零改**，自旋力全部在这里装配——
HF 力是固定 ``ρ_σ``/``ψ_σ`` 的显式位置导数，而 ``v_loc``/Hartree/KB/Ewald **自旋无关**（ADR-0008）：

- **局域项**对价密度**线性** ⇒ 喂总价密度 ``ρ_up + ρ_down``；
- **v_xc 只进 NLCC 芯力**（``ρ_core`` 刚性随原子移动，自旋无关）；芯密度按
  ``ρ_total^σ = ρ_val^σ + ρ_core/2`` 分通道进 XC，故 ``δE_xc/δρ_core = (v_xc↑ + v_xc↓)/2``
  ⇒ 喂**通道平均** ``vxc.mean(-1)``（整份 ``ρ_core``、不再除 ``nspin``）；
- **KB 力**对 ``Σ_σ Σ_n f_nkσ⟨ψ_nkσ|V_KB|ψ_nkσ⟩`` **线性** ⇒ 逐 k **拼接两通道带 + 占据**，
  单次 kernel 调用的逐带求和即自动 ``Σ_σ``（占据已含 ``degeneracy = 2/nspin``，ζ=0 的双通道
  = 2 × 单通道，退化 ``nspin=1``）。
"""

from __future__ import annotations

import numpy as np

from ..density import calc_rho_from_core
from ..potential import calc_vloc
from ._occupation import _occupied_bands


def _assemble_force_bands(evecs_all, occupations, number_of_bands, k_bases, nspin=1):
    """逐 k 的占据带系数与占据数：``nspin=1`` 直取前缀带；自旋时**逐 k 拼接两通道**。

    ``forces.py`` 的 KB 力对 ``Σ_σ Σ_n f_nkσ⟨ψ_nkσ|V_KB|ψ_nkσ⟩`` 线性，故每 k 把两通道的带
    堆进同一份 ``(nband_up + nband_down, ng)`` 系数矩阵、占据同理拼接，单次调用的逐带求和
    就自动完成 ``Σ_σ``。占据已含 ``degeneracy = 2/nspin``（``nspin=2`` 时每带 1 电子），
    拼接**不引入额外因子**。``nspin=1`` 分支逐字保留既有表达式（既有 SCF 力逐位不变）。
    """
    if nspin == 1:
        return (
            [evecs_all[ik][:, : number_of_bands[ik]].T for ik in range(len(k_bases))],
            [occupations[ik][: number_of_bands[ik]] for ik in range(len(k_bases))],
        )
    channels_per_k = [
        [
            _occupied_bands(evecs_all, occupations, number_of_bands, ik, ispin)
            for ispin in range(nspin)
        ]
        for ik in range(len(k_bases))
    ]
    return (
        [np.concatenate([bands for bands, _ in channels], axis=0) for channels in channels_per_k],
        [
            np.concatenate([values for _, values in channels], axis=0)
            for channels in channels_per_k
        ],
    )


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
    nspin=1,
):
    """收敛态的 Hellmann-Feynman 显式位置导数（见 :mod:`abk.scf.forces`）。

    力的输入是**单原子**径向变换（结构因子置 1）：晶体量 = 单原子量 × ``S(G)``，相位的
    ``−iG`` 导数留在 ``forces.py`` 里。这里用同一批 kernel 生成，保证与 ``V_loc(G)`` /
    ``ρ_core(G)`` 只差一个 ``S(G)``。

    自旋装配见模块文档：``rho_new_grid`` 给 ``(npt, nspin)`` 时先求总价密度、``vxc_grid``
    取通道平均（只影响 NLCC 芯力），带/占据逐 k 拼接（KB 力自动 ``Σ_σ``）。
    """
    density_grid = rho_new_grid if nspin == 1 else np.asarray(rho_new_grid).sum(axis=-1)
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
        # 保持不变。自旋时 v_xc 只进 NLCC 芯力，δE_xc/δρ_core = (v↑+v↓)/2 ⇒ 通道平均。
        vxc_final_grid = vxc_grid if nspin == 1 else np.asarray(vxc_grid).mean(axis=-1)
    wfc_bands, band_occupations = _assemble_force_bands(
        evecs_all, occupations, number_of_bands, k_bases, nspin
    )
    return calc_forces(
        config["cell"],
        positions,
        volume,
        pws["g_cart"],
        grid_shape,
        density_grid,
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
