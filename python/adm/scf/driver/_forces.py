"""收敛后的 Hellmann-Feynman 力步骤：装配 :func:`adm.scf.forces.calc_forces` 的输入。

平面波基与原子位置无关，故位置导数只作用在哈密顿量上；自洽处的隐式项（波函数/密度弛豫）
相消。力的输入是**单原子**径向变换（结构因子置 1），晶体量 = 单原子量 × ``S(G)``。

**自旋（BL-spin-07）**：``calc_forces`` 的签名为 19 个位置参数 + keyword-only
``species_index``，四项 kernel 实现**零改**——自旋力全部在这里装配：HF 力是固定
``ρ_σ``/``ψ_σ`` 的显式位置导数，而 ``v_loc``/Hartree/KB/Ewald **自旋无关**（ADR-0008）：

- **局域项**对价密度**线性** ⇒ 喂总价密度 ``ρ_up + ρ_down``；
- **v_xc 只进 NLCC 芯力**（``ρ_core`` 刚性随原子移动，自旋无关）；芯密度按
  ``ρ_total^σ = ρ_val^σ + ρ_core/2`` 分通道进 XC，故 ``δE_xc/δρ_core = (v_xc↑ + v_xc↓)/2``
  ⇒ 喂**通道平均** ``vxc.mean(-1)``（整份 ``ρ_core``、不再除 ``nspin``）；
- **KB 力**对 ``Σ_σ Σ_n f_nkσ⟨ψ_nkσ|V_KB|ψ_nkσ⟩`` **线性** ⇒ 逐 k **拼接两通道带 + 占据**，
  单次 kernel 调用的逐带求和即自动 ``Σ_σ``（占据已含 ``degeneracy = 2/nspin``，ζ=0 的双通道
  = 2 × 单通道，退化 ``nspin=1``）。

**多物种（MS-08a/MS-08b）**：局域/NLCC/KB 形状因子逐物种（``S ≡ 1``）生成，``calc_forces`` 按
``species_index`` scatter；Ewald 用逐原子 charges 一次调用（决策9 抗放大）。
"""

from __future__ import annotations

from collections.abc import Callable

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
    config: dict,
    positions: np.ndarray,
    volume: float,
    pws: dict,
    grid_shape: tuple[int, ...],
    rho_new_grid: np.ndarray,
    vxc_grid: np.ndarray,
    species: list[dict],
    g_norm: np.ndarray,
    use_nlcc: bool,
    evecs_all: list,
    occupations: list,
    number_of_bands: list,
    k_bases: list[dict],
    kpoints: dict,
    atom_charges: np.ndarray,
    calc_forces: Callable[..., np.ndarray],
    nspin: int = 1,
) -> np.ndarray:
    """收敛态的 Hellmann-Feynman 显式位置导数（见 :mod:`adm.scf.forces`）。

    力的输入是**单原子**径向变换（结构因子置 1）：晶体量 = 单原子量 × ``S(G)``，相位的
    ``−iG`` 导数留在 ``forces.py`` 里。这里用同一批 kernel 生成，保证与 ``V_loc(G)`` /
    ``ρ_core(G)`` 只差一个 ``S(G)``。

    逐物种生成 ``local``/``NLCC`` 形状因子（各自的 ``mesh``/``local``/``nlcc``/``z_valence``，
    ``S ≡ 1`` 的新循环——**不复用**带 ``S_κ`` 的 ``_vloc_from_species``，那里有零点无法反解）；
    KB 输入（``betas/dij/mesh``）同样逐物种列表，由 ``calc_forces`` 按物种原子子集 scatter。

    自旋装配见模块文档：``rho_new_grid`` 给 ``(npt, nspin)`` 时先求总价密度、``vxc_grid``
    取通道平均（只影响 NLCC 芯力），带/占据逐 k 拼接（KB 力自动 ``Σ_σ``）。
    """
    density_grid = rho_new_grid if nspin == 1 else np.asarray(rho_new_grid).sum(axis=-1)
    unit_structure_factor = np.ones(pws["npt"], dtype=np.complex128)
    vloc_form_factors = [
        calc_vloc(
            pws["g_cart"],
            unit_structure_factor,
            pseudopotential["mesh"]["r"],
            pseudopotential["mesh"]["rab"],
            pseudopotential["local"],
            volume,
            float(pseudopotential["header"]["z_valence"]),
        )
        for pseudopotential in species
    ]
    species_has_nlcc = [pseudopotential["nlcc"] is not None for pseudopotential in species]
    vxc_final_grid = None
    if use_nlcc and any(species_has_nlcc):
        core_form_factors = [
            calc_rho_from_core(
                g_norm,
                unit_structure_factor,
                pseudopotential["mesh"]["r"],
                pseudopotential["mesh"]["rab"],
                pseudopotential["nlcc"],
                volume,
            )
            if has_core
            else None
            for pseudopotential, has_core in zip(species, species_has_nlcc)
        ]
        # 复用循环最后一轮算出的 v_xc（配对的是该轮的 ρ_in）：收敛处 ρ_in 与 ρ_out 只差
        # O(drho)，对力的影响远低于离散误差，而 `calc_exc_vxc` 的**每次迭代一次**的调用语义
        # 保持不变。自旋时 v_xc 只进 NLCC 芯力，δE_xc/δρ_core = (v↑+v↓)/2 ⇒ 通道平均。
        vxc_final_grid = vxc_grid if nspin == 1 else np.asarray(vxc_grid).mean(axis=-1)
    else:
        core_form_factors = [None] * len(species)
    wfc_bands, band_occupations = _assemble_force_bands(
        evecs_all, occupations, number_of_bands, k_bases, nspin
    )
    # KB 力（betas/dij/mesh）逐物种：``calc_forces`` 按 ``species_index`` 的原子子集 scatter，
    # 全局带（wfc/occupations/gk/kweights）物种无关，由 ``calc_forces`` 原样透传每次 kernel 调用。
    return calc_forces(
        config["cell"],
        positions,
        volume,
        pws["g_cart"],
        grid_shape,
        density_grid,
        vxc_final_grid,
        vloc_form_factors,
        core_form_factors,
        [pseudopotential["nonlocal"]["beta"] for pseudopotential in species],
        [pseudopotential["nonlocal"]["dij"] for pseudopotential in species],
        [pseudopotential["mesh"]["r"] for pseudopotential in species],
        [pseudopotential["mesh"]["rab"] for pseudopotential in species],
        wfc_bands,
        band_occupations,
        [basis["gk_cart"] for basis in k_bases],
        kpoints["weights"],
        atom_charges,
        4.0 * config["cutoff_hartree"],
        species_index=config["species_index"],
    )
