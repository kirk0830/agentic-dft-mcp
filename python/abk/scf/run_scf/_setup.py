"""setup 步骤（循环外一次；校验集中在此边界，产物一律返回值）。

输入契约校验（赝势/元素/闭壳层/k 球容量）、平面波球与 FFT 网格、结构因子与 ``V_loc(G)``、
k 点（全 MP 网格或 ir-k）、各 k 的球与 KB 矩阵、Ewald 能、初始猜测 ``ρ``、NLCC 芯密度。
每个函数的产物都是返回值，不写任何跨迭代状态（ADR-0027 禁则 1.5：禁半初始化态）。
"""

from __future__ import annotations

import numpy as np

from ..density import calc_rho_from_atomic, calc_rho_from_core
from ..kpoints import enumerate_kpoints
from ..planewave import enumerate_planewaves, enumerate_planewaves_at_k, fft_g_to_grid
from ..potential import calc_structure_factor
from ..symmetry import calc_ir_kpoints, calc_symmetry_ops


def _validate_pseudopotential(pseudopotential, config):
    """赝势与输入的匹配校验（NC / LDA / PP_LOCAL / PP_DIJ / 单物种 / 元素一致），违法即 raise。"""
    header = pseudopotential["header"]
    if header["pseudo_type"] != "NC":
        raise NotImplementedError(
            f"pseudo_type={header['pseudo_type']!r}: reference flow only handles norm-conserving NC"
        )
    if not header["functional"].upper().startswith("LDA"):
        raise ValueError(
            f"pseudopotential functional {header['functional']!r} does not match xc={config['xc']!r}"
        )
    if pseudopotential["local"] is None:
        raise ValueError("pseudopotential has no PP_LOCAL section (required by the reference flow)")
    if pseudopotential["nonlocal"]["dij"] is None:
        raise ValueError("pseudopotential has no PP_DIJ section (required for KB projectors)")

    symbols = set(config["symbols"])
    if len(symbols) != 1:
        raise NotImplementedError(
            f"reference flow assumes a single species, got {sorted(symbols)}"
        )
    if symbols.pop() != header["element"]:
        raise ValueError(
            f"atoms symbols {config['symbols'][0]!r} != pseudopotential element "
            f"{header['element']!r}"
        )


def _setup_geometry(config, pseudopotential, calc_vloc):
    """平面波球 + FFT 网格、结构因子、局域势 ``V_loc(G)``、``|G|``（几何与赝势决定，循环外一次）。"""
    pws = enumerate_planewaves(config["cell"], config["cutoff_hartree"])
    volume = pws["volume"]
    mesh = pseudopotential["mesh"]
    positions = config["atom_positions"]
    structure_factor = calc_structure_factor(pws["g_cart"], positions)
    z_valence = float(pseudopotential["header"]["z_valence"])
    vloc_g = calc_vloc(
        pws["g_cart"],
        structure_factor,
        mesh["r"],
        mesh["rab"],
        pseudopotential["local"],
        volume,
        z_valence,
    )
    g_norm = np.linalg.norm(pws["g_cart"], axis=1)
    return pws, structure_factor, vloc_g, g_norm


def _setup_kpoints(config, pws, use_symmetry, symprec):
    """k 点与（可选的）空间群操作：全 MP 网格，或 ``use_symmetry`` 的 ir-k + 不等权重。

    每个 k 只是在这张 FFT 网格的 G 上按 ``|G+k|²/2 ≤ cutoff`` 重选球；``kmesh=(1,1,1)`` 时
    逐位退回 Γ 球。对称约化路径（ADR-0018）改用 ir-k + 权重，并在每步把密度投回对称子空间；
    默认走完整网格，保证既有基线逐位不变。
    """
    if use_symmetry:
        symmetry_ops = calc_symmetry_ops(
            config["cell"], config["atom_positions"], config["symbols"], symprec=symprec
        )
        return calc_ir_kpoints(config["kmesh"], pws["reciprocal"], symmetry_ops), symmetry_ops
    return enumerate_kpoints(config["kmesh"], pws["reciprocal"]), None


def _setup_k_bases(pws, config, kpoints):
    """各 k 的平面波球（``ng`` 随 k 变；FFT 网格与 Γ 球来自 pws，网格与 k 无关）。"""
    return [
        enumerate_planewaves_at_k(
            pws["integer_triples"], pws["g_cart"], config["cutoff_hartree"], k_vector
        )
        for k_vector in kpoints["k_cart"]
    ]


def _setup_kb_matrices(k_bases, pseudopotential, positions, mesh, volume, calc_kb):
    """KB 算符逐 k 建一次（只依赖几何与赝势，不随密度变）。

    投影子的自变量是 ``G+k``，结构因子仍是 ``S(G−G')``（由 ``calc_kb_operator`` 内部的逐原子
    相位涌现，勿回退秩 1 形式）。
    """
    return [
        calc_kb(
            pseudopotential["nonlocal"]["beta"],
            pseudopotential["nonlocal"]["dij"],
            positions,
            basis["gk_cart"],
            mesh["r"],
            mesh["rab"],
            volume,
        )
        for basis in k_bases
    ]


def _setup_ewald(config, positions, z_valence, calc_ewald):
    """离子-离子 Ewald 能（只依赖几何与赝势，循环外一次，与 k 无关）+ 原子电荷表。

    倒空间球由**电荷密度**截断给出（模守恒赝势 ``ecutrho = 4×ecutwfc``，与波函数截断分开）；
    它与 :func:`_calc_energy_terms` 里的 ``V_loc(G=0)·N_e`` 成对出现，单独缺任一项都会让总能含
    一个仅依赖几何的任意常数（docs/design/python-scf-flow.md §6）。
    """
    atom_charges = np.full(len(config["symbols"]), z_valence)
    ewald_energy = calc_ewald(
        config["cell"], positions, atom_charges, 4.0 * config["cutoff_hartree"]
    )
    return ewald_energy, atom_charges


def _check_occupied_bands(number_of_electrons, k_bases, kpoints):
    """闭壳层（价电子数偶数）与各 k 球容量校验，返回每 k 的占据带数。"""
    if abs(number_of_electrons / 2.0 - round(number_of_electrons / 2.0)) > 1e-9:
        raise ValueError(
            f"{number_of_electrons} valence electrons: reference flow is closed-shell only"
        )
    number_of_occupied = int(round(number_of_electrons / 2.0))
    for ik, basis in enumerate(k_bases):
        if basis["ng"] < number_of_occupied:
            raise ValueError(
                f"k point {ik} (k={kpoints['k_cart'][ik].tolist()}) has only {basis['ng']} "
                f"plane waves, fewer than the {number_of_occupied} occupied bands"
            )
    return number_of_occupied


def _setup_initial_rho(structure_factor, mesh, pseudopotential, volume, grid_shape, g_norm):
    """初始猜测：原子赝密度叠加（PP_RHOATOM，``4πr²ρ`` 径向约定）→ 实空间 ρ。"""
    if pseudopotential["rhoatom"] is None:
        raise ValueError("pseudopotential has no PP_RHOATOM section (needed for the initial guess)")
    rho_g = calc_rho_from_atomic(
        g_norm, structure_factor, mesh["r"], mesh["rab"], pseudopotential["rhoatom"], volume
    )
    return np.real(fft_g_to_grid(rho_g, grid_shape))


def _setup_core_density(
    use_nlcc, has_nlcc, g_norm, structure_factor, mesh, pseudopotential, volume, grid_shape, npt
):
    """NLCC 的芯密度 ρ_c(r)（只依赖几何与赝势，循环外一次；关闭或赝势无 NLCC 段时全零）。

    G 空间路线复用 bessel/结构因子机器。ρ_c 短程衰减（无 −Z/r 长尾），FT 收敛良好，不需要
    长程尾巴扣除。
    """
    if use_nlcc and has_nlcc:
        rho_core_g = calc_rho_from_core(
            g_norm, structure_factor, mesh["r"], mesh["rab"], pseudopotential["nlcc"], volume
        )
        return np.real(fft_g_to_grid(rho_core_g, grid_shape))
    return np.zeros(npt)
