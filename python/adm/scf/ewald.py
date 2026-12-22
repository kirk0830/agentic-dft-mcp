"""Ewald 离子-离子能（numpy 参考实现，公式来源 docs/tasks/wave-0/10-report-vloc-tail-ewald.md §3）。

为什么需要它：电子-离子项里的局域势 ``G = 0`` 平均值（α_Z）与离子-离子排斥必须**成对**计入，
否则总能含一个只依赖几何的任意常数。本模块只负责离子-离子那一半。

公式（Hartree，``e² = 1``；距离 Bohr、``G`` Bohr⁻¹、``Ω`` Bohr³）：

    E_Ewald = ½ (Σ_R + Σ_G − Σ_{G=0} − Σ_self)
    Σ_G     = (4π/Ω) Σ_{G≠0} |S_Z(G)|²/G² · exp(−G²/4α),  S_Z(G) = Σ_a Z_a e^{iG·τ_a}
    Σ_R     = Σ_R Σ_{a,b}′ Z_a Z_b · erfc(√α·|R+τ_a−τ_b|)/|R+τ_a−τ_b|
    Σ_{G=0} = (4π/Ω) · Q²/(4α),   Q = Σ_a Z_a（每晶胞）
    Σ_self  = 2√(α/π) Σ_a Z_a²

要点（易错，勿"优化"）：

- 结构因子这里是**电荷权重** ``S_Z``，与 :func:`adm.scf.potential.calc_structure_factor`
  的**单位权重** ``S``（局域势用）不是同一个量。
- ``4π/Ω`` 只乘倒空间项与 ``G = 0`` 背景项；**自能项不被 ``4π/Ω`` 缩放**（它是每原子的局域自能）。
- ``G = 0`` 背景项只对应一个分量：当前 Γ-only 串行直接加一次；分布式归属留 MPI 波次。
- 收敛参数 ``α`` 与 :func:`adm.scf.potential.calc_vloc` 里 ``erf(r)`` 的隐式参数 1 **数学上独立**，
  两者不可统一（前者是 Ewald 分裂宽度，后者是该积分里"减一点再加一点"的数值技巧）。
"""

from __future__ import annotations

import math

import numpy as np

#: α 选取规则（报告 §3.4）：从 2.90 Bohr⁻² 起每次 −0.10，直到倒空间截断误差 < 1e-7 Hartree。
_ALPHA_INIT = 2.90
_ALPHA_STEP = 0.10
#: α 下界：只在倒空间截断低到无法满足误差门限时触发（报错而不是静默返回坏数）。
_ALPHA_MIN = 0.10
#: 倒空间截断误差门限（Hartree）。
_ERROR_TOLERANCE = 1e-7
#: 实空间截断 ``r_max = 4/√α``：``erfc(4) ≈ 1.5e-8`` 已经足够小。
_RADIUS_FACTOR = 4.0


def _select_alpha(charge_total, g_max):
    """按报告 §3.4 从 2.90 递减 0.10 选 ``α``，使倒空间截断误差 ``err < 1e-7`` Hartree。

    ``err = 2·Q²·√(2α/π)·erfc(G_max/(2√α))``（``Q`` = 每晶胞总电荷）。``α`` 越小，倒空间高斯
    ``exp(−G²/4α)`` 衰减越慢（截断误差小）而实空间 ``r_max = 4/√α`` 越大——两条求和此消彼长。

    Raises
        ValueError: ``α`` 降到 ``0.10`` 仍不满足门限（``G_max`` 太小 / 电荷太多），此时公式不会给出
            可信的离子-离子能，必须由调用方提高截断。
    """
    alpha = _ALPHA_INIT
    while True:
        # 浮点累减会让最后一步 0.20−0.10 落到 0.0999…<0.10：把边界档钳回字面值再评估。
        if alpha < _ALPHA_MIN:
            alpha = _ALPHA_MIN
        error = (
            2.0
            * charge_total**2
            * math.sqrt(2.0 * alpha / np.pi)
            * math.erfc(g_max / (2.0 * math.sqrt(alpha)))
        )
        if error < _ERROR_TOLERANCE:
            return alpha
        if alpha == _ALPHA_MIN:
            raise ValueError(
                f"Ewald: no alpha >= {_ALPHA_MIN} meets the {_ERROR_TOLERANCE} Ha truncation "
                f"error bound (Q={charge_total}, G_max={g_max}); raise the charge-density cutoff"
            )
        alpha -= _ALPHA_STEP


def _calc_reciprocal_sum(cell, reciprocal, volume, positions, charges, g_max, alpha):
    """倒空间项 ``Σ_G``（``G ≠ 0``，含电荷结构因子与高斯阻尼）。"""
    # 只需球内整数三元组：Ewald 不做 FFT，故不走 enumerate_planewaves 的 padded 网格
    # （那会为抗混叠多分配 (4×)³ 的点，纯浪费）。|h_i| = |G·a_i|/2π ≤ G_max|a_i|/2π。
    half_width = np.ceil(g_max * np.linalg.norm(cell, axis=1) / (2.0 * np.pi)).astype(int)
    triples = np.stack(
        np.meshgrid(*[np.arange(-width, width + 1) for width in half_width], indexing="ij"),
        axis=-1,
    ).reshape(-1, 3)
    g_cart = triples @ reciprocal
    g_norm = np.linalg.norm(g_cart, axis=1)
    # 浮点容差：恰在球面的分量不应因舍入被丢掉。
    inside = (g_norm > 0.0) & (g_norm <= g_max * (1.0 + 1e-12))
    if not np.any(inside):
        return 0.0
    selected = g_cart[inside]
    magnitude = g_norm[inside]
    # 电荷权重结构因子（与 calc_structure_factor 的单位权重不同）；|S|² 与相因子符号约定无关。
    weighted = np.exp(1j * (selected @ positions.T)) @ charges
    damping = np.exp(-0.25 * magnitude**2 / alpha) / magnitude**2
    return float((4.0 * np.pi / volume) * np.sum(np.abs(weighted) ** 2 * damping))


def _calc_real_sum(cell, reciprocal, positions, charges, alpha):
    """实空间项 ``Σ_R``：``erfc(√α r)/r`` 对所有晶格平移与原子对求和，排除 ``r = 0`` 自身项。"""
    r_max = _RADIUS_FACTOR / math.sqrt(alpha)
    # |n_i| = |R·b_i|/2π ≤ r_max|b_i|/2π；遍历该立方体内的整数组即可覆盖 |R+Δτ| ≤ r_max 的所有壳层。
    width = np.ceil(r_max * np.linalg.norm(reciprocal, axis=1) / (2.0 * np.pi)).astype(int)
    charge_pairs = np.outer(charges, charges)
    root_alpha = math.sqrt(alpha)
    total = 0.0
    for n1 in range(-width[0], width[0] + 1):
        for n2 in range(-width[1], width[1] + 1):
            for n3 in range(-width[2], width[2] + 1):
                translation = n1 * cell[0] + n2 * cell[1] + n3 * cell[2]
                distance = np.linalg.norm(
                    translation + positions[:, None, :] - positions[None, :, :], axis=-1
                )
                # r → 0 只出现在 R = 0 且 a = b，即被排除的自能项；其余距离都 > 0。
                keep = (distance <= r_max) & (distance > 1e-12)
                if not np.any(keep):
                    continue
                selected = distance[keep]
                screened = np.fromiter(
                    (math.erfc(root_alpha * value) / value for value in selected),
                    dtype=np.float64,
                    count=selected.size,
                )
                total += float(np.sum(charge_pairs[keep] * screened))
    return total


def calc_ewald_energy(cell, atom_positions, charges, cutoff_rho_hartree, alpha=None):
    """离子-离子（Ewald）总能，四项配对，``E = ½(Σ_R + Σ_G − Σ_{G=0} − Σ_self)``（Hartree）。

    Args
        cell: (3, 3) 晶格矢量（行是 ``a_i``，Bohr）。
        atom_positions: (natom, 3) 离子笛卡尔坐标（Bohr）。
        charges: (natom,) 每原子价电荷 ``Z_a``（Hartree 下 = ``z_valence``）。
        cutoff_rho_hartree: 电荷密度截断（Hartree）。倒空间求和到 ``G_max = √(2·cutoff_rho)``，
            即 ``|G|²/2 ≤ cutoff_rho`` 的球（模守恒赝势取 ``4×cutoff_wfc``）。
        alpha: Ewald 分裂参数（Bohr⁻²）。``None`` 时按报告 §3.4 的规则自动选取（2.90 −0.10 …
            直到 ``err < 1e-7``）；显式取值只用于测试/诊断，须与 ``G_max`` 匹配（``α`` 过大时
            倒空间球截断会主导结果）。

    Returns
        float：``E_Ewald``（Hartree）。与 ``α`` 无关（在 ``G_max`` 支撑得住的前提下）。

    Raises
        ValueError: 形状不合法、体积为零、``α`` 非正，或自动选取时 ``G_max`` 太小。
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

    reciprocal_sum = _calc_reciprocal_sum(
        cell_rows, reciprocal, volume, positions, atom_charges, g_max, splitting
    )
    real_sum = _calc_real_sum(cell_rows, reciprocal, positions, atom_charges, splitting)

    charge_total = float(atom_charges.sum())
    background = (4.0 * np.pi / volume) * charge_total**2 / (4.0 * splitting)
    self_energy = 2.0 * math.sqrt(splitting / np.pi) * float(np.sum(atom_charges**2))

    return 0.5 * (real_sum + reciprocal_sum - background - self_energy)
