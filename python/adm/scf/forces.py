"""Hellmann-Feynman 解析力（numpy 参考实现，wave-2/15；ADR-0016 的 E/F/stress 计算器）。

**没有 Pulay 力**：平面波基 ``e^{i(G+k)·r}`` 与原子位置无关（基函数不随原子移动），故位置导数
只作用在哈密顿量上。自洽处波函数与密度的隐式弛豫项相消（总能对 ``ρ``/``ψ``/``f`` 变分为零），
力 = **显式位置导数**（内部单位 Hartree / Bohr，RULES §5；eV/Å 只在 ``adm.ase`` 边界换算）：

    F_a = -∂E/∂R_a |_{ρ,ψ,f} = F_a^loc + F_a^nl + F_a^Ewald + F_a^NLCC

四项与公式（逐项独立函数，可单独做有限差分对照）：

1. **局域** :func:`calc_force_local` ——
   ``E_loc = Ω Re Σ_G ρ*(G) ṽ_loc(G) S(G)``，``S(G) = Σ_a e^{-iG·R_a}``；``ṽ_loc`` 是
   **单原子**径向变换（``calc_vloc(..., S = 1)``，含长尾扣除与 ``G = 0`` 均值）。只有结构因子
   的相位依赖位置，故

       F_a^loc = -Ω Re Σ_G ρ*(G) ṽ_loc(G)·(−iG)·e^{-iG·R_a}

   ``G = 0`` 分量为零（``−iG = 0``）：``α_Z`` 那类常数平移**不产生力**，与"绝对零点几何无关"一致。

2. **非局域 KB** :func:`calc_force_nonlocal` —— 投影子
   ``⟨G|β_i^a⟩ ∝ e^{-iG·R_a}``，只有相位依赖 ``R_a``：``∂β_i^a/∂R_a = −i(G+k)·β_i^a``。
   用投影系数 ``A_i = Σ_G β_i^a(G+k)* ψ_nk(G)`` 表示：

       F_a^nl = -Σ_k w_k Σ_n f_nk (1/Ω) Σ_{ij} D_ij Re[conj(u_i)·A_j + conj(A_i)·u_j]
       u_i = ∂A_i/∂R_a = i Σ_G (G+k) β_i^a(G+k)* ψ_nk(G)

   **逐原子**展开投影子（沿用 :mod:`adm.scf.kb` 的 ``S(G−G')`` 结构，勿回退秩 1 的
   ``S(G)S*(G')``）；``(G+k)`` 是球贝塞尔变换与球谐的自变量，所以 ``u_i`` 里的是 ``G+k`` 而非 ``G``。

3. **Ewald** :func:`calc_force_ewald` —— 只对**依赖位置**的两项求导：
   实空间 ``erfc(√α r)/r``（``r = |R + τ_a − τ_b|``）与倒空间 ``|S_Z(G)|²`` 的相位；
   ``Σ_{G=0}``（背景）与 ``Σ_self`` 与几何无关，导数为 0：

       F_a^Ewald = -½ [∂Σ_R/∂τ_a + ∂Σ_G/∂τ_a]

4. **NLCC** :func:`calc_force_nlcc` —— ``ρ_core`` 刚性随原子移动，只进 XC；XC 势对
   ``ρ_total = ρ_val + ρ_core`` 变分给出

       F_a^NLCC = -∫ v_xc(ρ_total)·∂ρ_core/∂R_a dr

   与局域力同构（把 ``ρ`` 换成 ``v_xc``、把 ``ṽ_loc`` 换成 ``ρ_core`` 的单原子径向变换），
   因为 ``∂ρ_core(G)/∂R_a`` 也只有一个相位导数。``ρ_core`` 不进 Hartree，那里没有对应项。

**σ > 0（有限温度）**：上面算的是变分量（Mermin 自由能 ``F = E − σS``）的导数，也就是 AIMD 要
用的力；``E`` 与 ``F`` 的差 ``σS`` 的几何依赖不进入力。``σ = 0`` 时 ``F ≡ E``，两者同一个量。

**有效范围**：力只在自洽处有意义（未收敛的密度/波函数给的是"某一迭代步"的显式导数，不含隐式
项相消）。有限差分验证见 ``tests/python/test_forces.py``（分项冻结场对照 + 整体 SCF 中心差分）。
"""

from __future__ import annotations

import math

import numpy as np

from .bessel import calc_radial_bessel_transform
from .ewald import _RADIUS_FACTOR, _select_alpha
from .kb import _real_spherical_harmonic
from .planewave import fft_grid_to_g


def _calc_form_factor_force(atom_positions, g_cart, field_g, form_factor, volume):
    """``-Ω Re Σ_G field*(G)·f(G)·(−iG)·e^{-iG·R_a}``（局域力与 NLCC 力共用的代数）。

    ``f`` 是某个**刚性随原子平移**的球对称量的单原子倒空间变换（局域赝势或芯密度），
    ``field`` 是对它求导时被当成常数的场（电子密度或 XC 势）。两者共同点是"结构因子
    ``S(G) = Σ_a e^{-iG·R_a}`` 的相位导数"这一条链。

    Args
        atom_positions: (natom, 3) 笛卡尔坐标（Bohr）。
        g_cart: (npt, 3) 倒格矢（Bohr⁻¹）。
        field_g: (npt,) complex，``field(G)``。
        form_factor: (npt,) complex 或 real，单原子变换 ``f(G)``（``S = 1`` 时的 kernel 输出）。
        volume: 晶胞体积（Bohr³）。

    Returns
        (natom, 3) float64（Hartree / Bohr）。
    """
    positions = np.asarray(atom_positions, dtype=np.float64)
    if positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError(f"atom_positions must be (natom, 3), got {positions.shape}")
    vectors = np.asarray(g_cart, dtype=np.float64)
    if vectors.ndim != 2 or vectors.shape[1] != 3:
        raise ValueError(f"g_cart must be (npt, 3), got {vectors.shape}")
    field = np.asarray(field_g, dtype=np.complex128)
    factor = np.asarray(form_factor, dtype=np.complex128)
    if field.shape != factor.shape or field.shape != (vectors.shape[0],):
        raise ValueError(
            f"field_g {field.shape} / form_factor {factor.shape} do not match "
            f"g_cart ({vectors.shape[0]},)"
        )
    # -∂E/∂R_a = -Ω Re Σ_G field*(G) f(G) (−iG) e^{-iG·R_a}；把不依赖原子的部分先合成一个权重。
    weight = -float(volume) * np.conj(field) * factor  # (npt,)
    phases = np.exp(-1j * (vectors @ positions.T))  # (npt, natom)
    contributions = weight[:, None, None] * (-1j * vectors[:, :, None]) * phases[:, None, :]
    return np.real(contributions.sum(axis=0)).T  # (natom, 3)


def calc_force_local(atom_positions, g_cart, density_g, vloc_form_factor, volume):
    """局域赝势力 ``F_a^loc``（Hartree / Bohr）。

    Args
        atom_positions: (natom, 3) 离子坐标（Bohr）。
        g_cart: (npt, 3) 展平 FFT 网格上的倒格矢（Bohr⁻¹）。
        density_g: (npt,) 自洽价密度 ``ρ_val(G)``（``fft_grid_to_g`` 的约定）。
        vloc_form_factor: (npt,) **单原子**局域势
            ``calc_vloc(g_cart, ones, mesh_r, mesh_rab, local, volume, z_valence)``
            ——即 ``S ≡ 1`` 时的返回值，等于晶体 ``V_loc(G)`` 除掉结构因子。
        volume: 晶胞体积（Bohr³）。

    Returns
        (natom, 3) float64。``G = 0`` 分量贡献为 0（``−iG`` 为零），故局域势的常数平移不产生力。
    """
    return _calc_form_factor_force(atom_positions, g_cart, density_g, vloc_form_factor, volume)


def calc_force_nlcc(atom_positions, g_cart, vxc_g, core_form_factor, volume):
    """NLCC 力 ``F_a^NLCC = −∫ v_xc(ρ_total)·∂ρ_core/∂R_a dr``（Hartree / Bohr）。

    ``ρ_core`` 刚性随原子移动（``ρ_core(G) = f_c(G)·S(G)``），XC 势来自 ``ρ_total``；推导与
    :func:`calc_force_local` 同构（把电子密度换成 ``v_xc``、把局域势换成芯密度的单原子变换）。

    Args
        atom_positions: (natom, 3) 离子坐标（Bohr）。
        g_cart: (npt, 3) 倒格矢（Bohr⁻¹）。
        vxc_g: (npt,) complex，``v_xc(G)``（``ρ_total = ρ_val + ρ_core`` 处取值）。
        core_form_factor: (npt,) ``ρ_core`` 的**单原子**倒空间变换
            （``calc_rho_from_core(g_norm, ones, mesh_r, mesh_rab, nlcc, volume)``）。
        volume: 晶胞体积（Bohr³）。

    Returns
        (natom, 3) float64。赝势无 ``PP_NLCC`` 段（``nlcc is None``）时调用方应跳过本项。
    """
    return _calc_form_factor_force(atom_positions, g_cart, vxc_g, core_form_factor, volume)


def _calc_kb_channel_sides(betas, atom_positions, g_cart, mesh_r, mesh_rab):
    """按 ``(l, m)`` 通道展开 KB 投影子，返回逐原子的 ``side = β̃·e^{-iG·R_a}``。

    结构与 :func:`adm.scf.kb.calc_kb_operator` **逐行一致**（同一套 ``4π(−1i)^l Y_lm`` 因子、
    同一 ``r·β`` 表的径向积分、``l ≥ 1`` 在 ``G = 0`` 强制为 0、逐原子相位）。这里有意复用
    :mod:`adm.scf.kb` 的球谐实现——若两处的投影子不完全相同，本模块算出的就不是**那个**能量
    算符的导数，有限差分立刻会把差异暴露出来。

    Args
        betas: ``read_upf(...)["nonlocal"]["beta"]``。
        atom_positions: (natom, 3) 离子坐标（Bohr）。
        g_cart: (ng, 3) 该 k 的 ``G + k``（Bohr⁻¹）。
        mesh_r / mesh_rab: (nmesh,) 赝势径向网格与权重（Bohr）。

    Returns
        list：每个 ``(l, m)`` 通道一个 dict，键 ``projectors``（该 ``l`` 的投影子下标列表）与
        ``sides``（(natom, len(projectors), ng) complex）。
    """
    vectors = np.asarray(g_cart, dtype=np.float64)
    if vectors.ndim != 2 or vectors.shape[1] != 3:
        raise ValueError(f"g_cart must be (ng, 3), got {vectors.shape}")
    radial = np.asarray(mesh_r, dtype=np.float64)
    weights = np.asarray(mesh_rab, dtype=np.float64)
    positions = np.asarray(atom_positions, dtype=np.float64)
    g_norm = np.linalg.norm(vectors, axis=1)
    # G = 0 的取向无定义；该类分量对 l ≥ 1 的 FT 恒为 0，给零向量避免 0/0（与 kb.py 同）。
    safe_norm = np.where(g_norm > 0.0, g_norm, 1.0)
    unit_vectors = vectors / safe_norm[:, None]
    atom_phases = np.exp(-1j * (vectors @ positions.T))  # (ng, natom)

    angular_momenta = [int(data["angular_momentum"]) for data in betas]
    radial_fourier = []
    for data, angular_momentum in zip(betas, angular_momenta):
        table = np.asarray(data["radial"], dtype=np.float64)
        if table.shape != radial.shape:
            raise ValueError(f"beta radial length {table.shape} != mesh {radial.shape}")
        radial_fourier.append(
            calc_radial_bessel_transform(
                table * radial * weights, radial, angular_momentum, g_norm
            )
        )

    groups = []
    for angular_momentum in sorted(set(angular_momenta)):
        projectors = [
            index for index, value in enumerate(angular_momenta) if value == angular_momentum
        ]
        phase = (-1j) ** angular_momentum
        for magnetic in range(-angular_momentum, angular_momentum + 1):
            harmonic = _real_spherical_harmonic(angular_momentum, magnetic, unit_vectors)
            fourier = {}
            for projector in projectors:
                values = 4.0 * np.pi * phase * harmonic * radial_fourier[projector]
                if angular_momentum > 0:  # G = 0 处 j_l(0) = 0，取向无意义
                    values = np.where(g_norm > 0.0, values, 0.0)
                fourier[projector] = values
            sides = np.stack(
                [
                    np.stack([fourier[projector] * atom_phases[:, atom] for projector in projectors])
                    for atom in range(positions.shape[0])
                ]
            )
            groups.append({"projectors": projectors, "sides": sides})
    return groups


def calc_force_nonlocal(betas, dij, atom_positions, mesh_r, mesh_rab, volume,
                        wfc_bands, occupations, gk_cart, kweights):
    """Kleinman-Bylander 非局域力 ``F_a^nl``（Hartree / Bohr）。

    ``E_nl = Σ_k w_k Σ_n f_nk ψ_nk† H_nl,k ψ_nk``，其中 ``H_nl`` 的矩阵元由逐原子投影子
    ``side_i^a(G+k) = β̃_i(G+k) e^{-i(G+k)·R_a}`` 组装（见 :func:`_calc_kb_channel_sides`）。
    只有相位依赖 ``R_a``：``∂side_i^a/∂R_a = −i(G+k)·side_i^a``，故

        F_a^nl = −(1/Ω) Σ_k w_k Σ_n f_nk Σ_{lm} Σ_{ij} D_ij
                 Re[ conj(u_i)·A_j + conj(A_i)·u_j ]，  A_i = Σ_G conj(side_i^a)·ψ_nk
                 u_i = i Σ_G (G+k) conj(side_i^a)·ψ_nk

    其中 ``u_i`` 是 ``∂A_i/∂R_a``（三分量复向量，含 ``(G+k)`` 因子）。

    Args
        betas / dij: UPF 的 ``nonlocal`` 段（``dij`` Hartree）。
        atom_positions: (natom, 3) 离子坐标（Bohr）。
        mesh_r / mesh_rab: (nmesh,) 赝势径向网格与权重（Bohr）。
        volume: 晶胞体积（Bohr³）。
        wfc_bands: 长度 nk 的序列，每项 (nband_i, ng_i) complex（**该 k 球内**的占据带系数，
            行是带、列是平面波）。
        occupations: 长度 nk 的序列，每项 (nband_i,) 占据数（含自旋简并；可为分数）。
        gk_cart: 长度 nk 的序列，每项 (ng_i, 3) 该 k 的 ``G + k``（Bohr⁻¹）。
        kweights: (nk,) k 点权重（``Σ_k w_k = 1``）。

    Returns
        (natom, 3) float64。
    """
    coupling = np.asarray(dij, dtype=np.float64)
    number_of_proj = len(betas)
    if coupling.shape != (number_of_proj, number_of_proj):
        raise ValueError(f"dij shape {coupling.shape} does not match {number_of_proj} projectors")
    positions = np.asarray(atom_positions, dtype=np.float64)
    if positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError(f"atom_positions must be (natom, 3), got {positions.shape}")
    weights = np.asarray(kweights, dtype=np.float64).reshape(-1)
    if not (len(wfc_bands) == len(occupations) == len(gk_cart) == weights.size):
        raise ValueError(
            f"per-k lists disagree: wfc {len(wfc_bands)}, occupations {len(occupations)}, "
            f"gk_cart {len(gk_cart)}, kweights {weights.size}"
        )

    force = np.zeros((positions.shape[0], 3), dtype=np.float64)
    for ik, vectors in enumerate(gk_cart):
        coefficients = np.asarray(wfc_bands[ik], dtype=np.complex128)
        occupations_k = np.asarray(occupations[ik], dtype=np.float64).reshape(-1)
        if coefficients.ndim != 2 or coefficients.shape[0] != occupations_k.size:
            raise ValueError(
                f"k point {ik}: wfc_bands shape {coefficients.shape} does not match "
                f"{occupations_k.size} occupations"
            )
        if coefficients.shape[1] != np.asarray(vectors).shape[0]:
            raise ValueError(
                f"k point {ik}: wfc_bands has {coefficients.shape[1]} plane waves but "
                f"gk_cart has {np.asarray(vectors).shape[0]}"
            )
        # 占据 f_nk 只出现**一次**（`f_n ⟨ψ_n|H|ψ_n⟩`），所以不能先乘进系数——那会变成 f_n²。
        # 占据留在二次型外面按带加权。
        groups = _calc_kb_channel_sides(betas, positions, vectors, mesh_r, mesh_rab)
        for group in groups:
            sides = group["sides"]  # (natom, nproj_l, ng)
            projectors = group["projectors"]
            block = coupling[np.ix_(projectors, projectors)]  # (nproj_l, nproj_l)
            # A[a,p,n] = Σ_G conj(side)·ψ；u[a,p,n,r] = i Σ_G (G+k)_r conj(side)·ψ
            projection = np.einsum("apg,ng->apn", sides.conj(), coefficients)
            gradient = 1j * np.einsum(
                "apg,ng,gr->apnr", sides.conj(), coefficients, np.asarray(vectors, dtype=np.float64)
            )
            quadratic = np.einsum(
                "pq,apnr,aqn,n->ar", block, gradient.conj(), projection, occupations_k
            ) + np.einsum("pq,apn,aqnr,n->ar", block, projection.conj(), gradient, occupations_k)
            force -= weights[ik] * quadratic.real / float(volume)
    return force


def calc_force_ewald(cell, atom_positions, charges, cutoff_rho_hartree, alpha=None):
    """离子-离子 Ewald 力 ``F_a^Ewald``（Hartree / Bohr）。

    只对依赖位置的项求导（``E_Ewald = ½(Σ_R + Σ_G − Σ_{G=0} − Σ_self)``，见
    :func:`adm.scf.ewald.calc_ewald_energy`）：

    实空间（``f(r) = erfc(√α r)/r``，``f'(r) = −erfc(√α r)/r² − (2√α/√π)e^{−αr²}/r``）::

        ∂Σ_R/∂τ_a = 2 Σ_R Σ_b Z_a Z_b f'(r)·(R+τ_a−τ_b)/r

    倒空间（``S_Z(G) = Σ_a Z_a e^{iG·τ_a}``）::

        ∂Σ_G/∂τ_a = (4π/Ω) Σ_{G≠0} 2 Re[S_Z*(G)·Z_a·iG·e^{iG·τ_a}]·e^{−G²/4α}/G²

    背景项 ``Σ_{G=0}`` 与自能 ``Σ_self`` 与几何无关，导数为 0。α 与能量侧取自同一规则
    （:func:`adm.scf.ewald._select_alpha`），这样能量与力的截断误差在有限差分里同步抵消。

    Args
        cell: (3, 3) 晶格矢量（行，Bohr）。
        atom_positions: (natom, 3) 离子坐标（Bohr）。
        charges: (natom,) 每原子价电荷 ``Z_a``。
        cutoff_rho_hartree: 电荷密度截断（Hartree，``G_max = √(2·cutoff_rho)``），须与
            :func:`calc_ewald_energy` 的调用一致。
        alpha: Ewald 分裂参数（Bohr⁻²）；``None`` = 按能量侧规则自动选取。

    Returns
        (natom, 3) float64。整体平移不改变各原子受力，且 ``Σ_a F_a = 0``（到收敛精度）。

    Raises
        ValueError: 形状不合法、体积为零、``alpha`` 非正，或自动选取失败（同能量侧）。
    """
    cell_rows = np.asarray(cell, dtype=np.float64)
    if cell_rows.shape != (3, 3):
        raise ValueError(f"cell must be (3, 3), got {cell_rows.shape}")
    volume = float(abs(np.linalg.det(cell_rows)))
    if volume <= 0.0:
        raise ValueError("cell is degenerate (zero volume)")
    reciprocal = 2.0 * np.pi * np.linalg.inv(cell_rows).T

    positions = np.asarray(atom_positions, dtype=np.float64)
    if positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError(f"atom_positions must be (natom, 3), got {positions.shape}")
    atom_charges = np.asarray(charges, dtype=np.float64).reshape(-1)
    if atom_charges.shape != (positions.shape[0],):
        raise ValueError(
            f"charges shape {atom_charges.shape} != number of atoms {positions.shape[0]}"
        )

    g_max = math.sqrt(2.0 * float(cutoff_rho_hartree))
    if alpha is None:
        alpha = _select_alpha(float(atom_charges.sum()), g_max)
    splitting = float(alpha)
    if splitting <= 0.0:
        raise ValueError(f"alpha must be positive, got {splitting}")
    root_alpha = math.sqrt(splitting)

    force = np.zeros_like(positions)

    # ---- 实空间：∂Σ_R/∂τ_a（同一批晶格平移与原子对，排除 r → 0 的自能项）
    r_max = _RADIUS_FACTOR / root_alpha
    width = np.ceil(r_max * np.linalg.norm(reciprocal, axis=1) / (2.0 * np.pi)).astype(int)
    charge_pairs = np.outer(atom_charges, atom_charges)
    for n1 in range(-width[0], width[0] + 1):
        for n2 in range(-width[1], width[1] + 1):
            for n3 in range(-width[2], width[2] + 1):
                translation = n1 * cell_rows[0] + n2 * cell_rows[1] + n3 * cell_rows[2]
                separation = translation + positions[:, None, :] - positions[None, :, :]
                distance = np.linalg.norm(separation, axis=-1)
                keep = (distance <= r_max) & (distance > 1e-12)
                if not np.any(keep):
                    continue
                selected = distance[keep]
                erfc = np.fromiter(
                    (math.erfc(root_alpha * value) for value in selected),
                    dtype=np.float64,
                    count=selected.size,
                )
                derivative = -erfc / selected**2 - (
                    2.0 * root_alpha / math.sqrt(np.pi) * np.exp(-splitting * selected**2) / selected
                )
                # f'(r)/r 乘上位移矢量即 f'(r)·r̂；同一对出现两次（a 为第一/第二下标）故总因子 2。
                radial_weight = np.zeros_like(distance)
                radial_weight[keep] = charge_pairs[keep] * derivative / selected
                force += 2.0 * np.einsum("ab,abr->ar", radial_weight, separation)

    # ---- 倒空间：∂Σ_G/∂τ_a（球内整数三元组，判据与能量侧逐位一致）
    half_width = np.ceil(g_max * np.linalg.norm(cell_rows, axis=1) / (2.0 * np.pi)).astype(int)
    triples = np.stack(
        np.meshgrid(*[np.arange(-width, width + 1) for width in half_width], indexing="ij"),
        axis=-1,
    ).reshape(-1, 3)
    g_cart = triples @ reciprocal
    g_norm = np.linalg.norm(g_cart, axis=1)
    inside = (g_norm > 0.0) & (g_norm <= g_max * (1.0 + 1e-12))
    if np.any(inside):
        selected = g_cart[inside]
        magnitude = g_norm[inside]
        weighted = np.exp(1j * (selected @ positions.T)) @ atom_charges  # S_Z(G)
        damping = np.exp(-0.25 * magnitude**2 / splitting) / magnitude**2
        # ∂|S_Z|²/∂τ_a = 2 Re[S_Z*·Z_a·iG·e^{iG·τ_a}]
        phases = np.exp(1j * (selected @ positions.T)) * atom_charges[None, :]  # (ng, natom)
        derivative = 2.0 * np.real(
            np.conj(weighted)[:, None, None]
            * (1j * selected[:, :, None])
            * phases[:, None, :]
            * damping[:, None, None]
        )  # (ng, 3, natom)
        force += (4.0 * np.pi / volume) * derivative.sum(axis=0).T

    return -0.5 * force


def _requires_vxc(core_form_factor: np.ndarray | list[np.ndarray | None] | None) -> bool:
    """``vxc_grid`` 是否必需：有**任一**非 ``None`` 的芯形状因子。

    逐物种 ``list`` 允许项为 ``None``（无 NLCC 的物种，如 ``H.LDA.UPF``）；"整袋无芯"（全
    ``None``）与"漏给 v_xc"分开判定，不把双语义压进一个 ``is None``。
    """
    if isinstance(core_form_factor, (list, tuple)):
        return any(factor is not None for factor in core_form_factor)
    return core_form_factor is not None


def _local_force_scatter(
    species_index: np.ndarray,
    atom_positions: np.ndarray,
    g_cart: np.ndarray,
    density_g: np.ndarray,
    vloc_form_factor: list[np.ndarray],
    volume: float,
) -> np.ndarray:
    """逐物种局域力：``forces[mask_κ] += calc_force_local(positions[mask_κ], …, vloc_κ)``。

    ``species_index`` 是**本分项**的分组下标（单物种形态归一后传全 0，即一个覆盖全原子的组）。
    ``_calc_form_factor_force`` 的逐原子行只依赖自身 ``R_a``（无跨原子耦合），故按物种子集喂
    kernel 与喂全原子再取行等价；``calc_force_local`` 一字不改（ADR-0033 决策3）。
    """
    index = np.asarray(species_index)
    positions = np.asarray(atom_positions)
    forces = np.zeros((positions.shape[0], 3), dtype=np.float64)
    for kappa, factor in enumerate(vloc_form_factor):
        mask = index == kappa
        forces[mask] += calc_force_local(positions[mask], g_cart, density_g, factor, volume)
    return forces


def _nlcc_force_scatter(
    species_index: np.ndarray,
    atom_positions: np.ndarray,
    g_cart: np.ndarray,
    vxc_g: np.ndarray,
    core_form_factor: list[np.ndarray | None],
    volume: float,
) -> np.ndarray:
    """逐物种 NLCC 力：``None`` 项（无芯物种）跳过，其原子行该分项保持 0。

    ``species_index`` 同 :func:`_local_force_scatter`：本分项的分组下标（单物种形态归一后全 0）。
    """
    index = np.asarray(species_index)
    positions = np.asarray(atom_positions)
    forces = np.zeros((positions.shape[0], 3), dtype=np.float64)
    for kappa, factor in enumerate(core_form_factor):
        if factor is None:
            continue
        mask = index == kappa
        forces[mask] += calc_force_nlcc(positions[mask], g_cart, vxc_g, factor, volume)
    return forces


def _per_species_factors(
    factors: np.ndarray | list[np.ndarray | None] | None,
) -> list[np.ndarray | None]:
    """单物种形态（``ndarray``/``None``）归一为 list-of-1；逐物种 ``list`` 原样。

    归一化只是输入格式适配（同 ``pp_path`` 的 str/list/dict 多态），装配仍**一律**走逐物种
    scatter loop：``nspecies == 1`` 时 mask 全真，由构造逐位退化（ADR-0033 决策3）。
    """
    return list(factors) if isinstance(factors, (list, tuple)) else [factors]


def _species_groups(
    value: np.ndarray | list | None,
    species_index: np.ndarray | None,
    natom: int,
) -> np.ndarray:
    """该分项的物种分组下标：逐物种 ``list`` ⇒ 调用方 ``species_index``；单物种形态 ⇒ 单组全 0。

    单物种形态（``ndarray``）对**全部**原子生效（"袋里只有一种赝势"），故分组是覆盖全原子的
    一组——喂 list-of-1 + 全真 mask 与直调 kernel 等值，且不受调用方 ``species_index`` 影响。
    """
    if isinstance(value, (list, tuple)):
        return np.asarray(species_index)
    return np.zeros(natom, dtype=int)


def _per_species_kb(
    betas: list[dict] | list[list[dict]],
    dij: np.ndarray | list[np.ndarray],
    mesh_r: np.ndarray | list[np.ndarray],
    mesh_rab: np.ndarray | list[np.ndarray],
) -> tuple[
    list[list[dict]] | list[dict], list[np.ndarray], list[np.ndarray], list[np.ndarray]
]:
    """单物种 KB 形态（``ndarray``）归一为 list-of-1；逐物种 ``list`` 原样返回。

    逐物种判据只能取 ``dij``/``mesh`` 的 ``list`` 形态：``betas`` 在单物种下也是 ``list[dict]``，
    与 ``list[list[dict]]`` 同型，不能自己判别。
    """
    if isinstance(dij, (list, tuple)):
        return betas, dij, mesh_r, mesh_rab
    return [betas], [dij], [mesh_r], [mesh_rab]


def calc_forces(
    cell: np.ndarray,
    atom_positions: np.ndarray,
    volume: float,
    g_cart: np.ndarray,
    grid_shape: tuple[int, ...],
    rho_val_grid: np.ndarray,
    vxc_grid: np.ndarray | None,
    vloc_form_factor: np.ndarray | list[np.ndarray],
    core_form_factor: np.ndarray | list[np.ndarray | None] | None,
    betas: list[dict] | list[list[dict]],
    dij: np.ndarray | list[np.ndarray],
    mesh_r: np.ndarray | list[np.ndarray],
    mesh_rab: np.ndarray | list[np.ndarray],
    wfc_bands: list[np.ndarray],
    occupations: list[np.ndarray],
    gk_cart: list[np.ndarray],
    kweights: np.ndarray,
    charges: np.ndarray,
    cutoff_rho_hartree: float,
    *,
    species_index: np.ndarray | None = None,
) -> np.ndarray:
    """四项 Hellmann-Feynman 力之和（Hartree / Bohr），``(natom, 3)``。

    ``run_scf`` 的注入点（签名即契约，ADR-0017 step3）：替换本函数即可接入别的位置导数方案
    （例如把某一项换成学习型模型），只要返回同一形状/单位的数组。

    Args
        cell: (3, 3) 晶格矢量（行，Bohr）。
        atom_positions: (natom, 3) 离子坐标（Bohr）。
        volume: 晶胞体积（Bohr³）。
        g_cart: (npt, 3) 展平 FFT 网格上的倒格矢（Bohr⁻¹）。
        grid_shape: FFT 网格形状（``fft_grid_to_g`` 需要）。
        rho_val_grid: (npt,) 自洽**价**密度网格（Bohr⁻³；``Σ_r ρ·Ω/npt = N_e``）。
        vxc_grid: (npt,) XC 势网格（Hartree，取自 ``ρ_total``）；无芯形状因子时可传 ``None``。
        vloc_form_factor: 局域势的单原子倒空间变换（``calc_vloc``，``S ≡ 1``）。``(npt,)``
            数组 = 单物种（归一化为 list-of-1 后走同一条逐物种 loop，逐位不变）；``list``
            （长度 nspecies）= 逐物种（按 ``species_index`` scatter）。
        core_form_factor: ``ρ_core`` 的单原子倒空间变换（``calc_rho_from_core``，``S ≡ 1``）。
            ``(npt,)`` 数组 = 单物种（同上归一化）；``list``（长度 nspecies）逐项可为 ``None``
            （无 NLCC 物种，其原子行该分项为 0）；整袋无芯可传 ``None``（该分项跳过）。
        betas / dij: UPF ``nonlocal`` 段。``list`` ``dij``（长度 nspecies）= 逐物种（每项是该物种
            自己的 ``nonlocal.beta`` / ``dij``，按 ``species_index`` 的原子子集 scatter）；
            ``ndarray`` ``dij`` = 单物种（归一化为 list-of-1）。
        mesh_r / mesh_rab: 赝势径向网格与权重（Bohr）。``list``（长度 nspecies）逐物种，与
            ``betas``/``dij`` 同一条多态判据（``betas`` 在单物种下也是 ``list[dict]``，故用
            ``dij``/``mesh`` 的 ``list`` 形态区分逐物种）。
        wfc_bands: 长度 nk 的序列，(nband_i, ng_i) 复（该 k 球内的占据带系数）。
        occupations: 长度 nk 的序列，(nband_i,) 占据数。
        gk_cart: 长度 nk 的序列，(ng_i, 3) 该 k 的 ``G + k``。
        kweights: (nk,) k 点权重。
        charges: (natom,) 每原子价电荷（Ewald 已逐原子，**只调用一次**，不随物种数放大）。
        cutoff_rho_hartree: 电荷密度截断（Hartree），Ewald 项的 ``G_max``。
        species_index: (natom,) 原子 → 物种下标（keyword-only）；form factor 或 KB 输入为逐物种
            ``list`` 时必需。``None`` ⇒ 单物种：所有 list 输入归一化为 list-of-1、mask 全真
            （逐位不变）。

    Returns
        (natom, 3) float64（Hartree / Bohr）。只在自洽处有意义（见模块 docstring）。

    Raises
        ValueError: form factor 或 ``betas``/``dij``/``mesh`` 给成逐物种 ``list`` 却缺
            ``species_index``；或任一非 ``None`` 芯形状因子却缺 ``vxc_grid``（NLCC 分项会被
            静默丢掉）。
    """
    per_species_inputs = any(
        isinstance(value, (list, tuple))
        for value in (vloc_form_factor, core_form_factor, dij)
    )
    if per_species_inputs and species_index is None:
        raise ValueError(
            "species_index is required when form factors or betas/dij/mesh are per-species lists"
        )
    # 先校验契约：有芯密度就必须给 v_xc（否则 NLCC 分项会被静默丢掉）。
    if _requires_vxc(core_form_factor) and vxc_grid is None:
        raise ValueError("vxc_grid is required when core_form_factor is given (NLCC force)")
    positions = np.asarray(atom_positions)
    if positions.ndim != 2 or positions.shape[1] != 3:
        # 归一化需要 natom 造分组下标，故形状先于 kernel 校验（消息与各 kernel 一致）。
        raise ValueError(f"atom_positions must be (natom, 3), got {positions.shape}")
    natom = positions.shape[0]
    density_g = fft_grid_to_g(rho_val_grid, grid_shape)
    forces = _local_force_scatter(
        _species_groups(vloc_form_factor, species_index, natom),
        positions, g_cart, density_g, _per_species_factors(vloc_form_factor), volume,
    )
    # KB 项逐物种：每物种喂自己的 betas/dij/mesh + 自己的原子子集（原子行相互独立，ADR-0033
    # 决策3 kernel 零改）；波函数/占据/gk/权重是全局带，原样透传每次调用。
    kb_betas, kb_dij, kb_mesh_r, kb_mesh_rab = _per_species_kb(betas, dij, mesh_r, mesh_rab)
    kb_groups = _species_groups(dij, species_index, natom)
    for kappa in range(len(kb_dij)):
        mask = kb_groups == kappa
        forces[mask] += calc_force_nonlocal(
            kb_betas[kappa], kb_dij[kappa], positions[mask], kb_mesh_r[kappa],
            kb_mesh_rab[kappa], volume, wfc_bands, occupations, gk_cart, kweights,
        )
    # Ewald 逐原子 charges、全原子一次调用（决策9：逐物种调用会漏跨物种对并放大 nspecies 倍）。
    forces += calc_force_ewald(cell, positions, charges, cutoff_rho_hartree)
    if _requires_vxc(core_form_factor):
        vxc_g = fft_grid_to_g(vxc_grid, grid_shape)
        forces += _nlcc_force_scatter(
            _species_groups(core_form_factor, species_index, natom),
            positions, g_cart, vxc_g, _per_species_factors(core_form_factor), volume,
        )
    return forces
