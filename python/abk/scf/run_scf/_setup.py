"""setup 步骤（循环外一次；校验集中在此边界，产物一律返回值）。

输入契约校验（赝势/元素/闭壳层/k 球容量）、平面波球与 FFT 网格、结构因子与 ``V_loc(G)``、
k 点（全 MP 网格或 ir-k）、各 k 的球与 KB 矩阵、Ewald 能、初始猜测 ``ρ``、NLCC 芯密度。
每个函数的产物都是返回值，不写任何跨迭代状态（ADR-0027 禁则 1.5：禁半初始化态）。
"""

from __future__ import annotations

import numpy as np

from ..density import (
    calc_rho_from_atomic,
    calc_rho_from_core,
    calc_rho_from_wfc,
    calc_rho_from_wfc_spin,
)
from ..hamiltonian import calc_kb_factorization
from ..kb import calc_kb_operator
from ..kpoints import enumerate_kpoints
from ..planewave import enumerate_planewaves, enumerate_planewaves_at_k, fft_g_to_grid
from ..potential import (
    calc_exc_vxc_gga_libxc,
    calc_exc_vxc_gga_spin_libxc,
    calc_exc_vxc_lda_pz,
    calc_exc_vxc_lda_spin,
    calc_structure_factor,
)
from ..symmetry import calc_ir_kpoints, calc_symmetry_ops
from ._eigensolve import EigensolverStrategy

#: nband 自动策略的展宽余量（ADR-0025 决策 4：QE-like，占据带数 × 1.4 向上取整）。
DEFAULT_NBAND_SMEARING_FACTOR = 1.4

#: ``xc`` 键 → UPF 泛函标记须含的 token（docs/design/pp-data.md：赝势的生成泛函必须与 XC
#: 泛函同族，混配会让价电子能量系统性偏移）。标记是 UPF 里的字面量，同一家族有多种写法
#: （LDA 样本写 ``"LDA"``、H.LDA.UPF 写 ``"PWLDA"``、PBE 样本写 ``"PBE"``），故按 token
#: 包含判定，不逐文件枚举别名。
_XC_FUNCTIONAL_TOKENS = {"lda_pz": "LDA", "pbe": "PBE"}


def _is_gga(xc):
    """``xc`` 键是否选 GGA（决定 XC 注入点拿 ``(ρ, g_cart, grid_shape)`` 还是单参 ``ρ``）。"""
    return xc == "pbe"


def _validate_pp_content(pp, xc):
    """单个赝势的内容门（物种无关：NC / 泛函同族 / PP_LOCAL / PP_DIJ），违法即 raise。"""
    header = pp["header"]
    if header["pseudo_type"] != "NC":
        raise NotImplementedError(
            f"pseudo_type={header['pseudo_type']!r}: reference flow only handles norm-conserving NC"
        )
    # 泛函门按 ``xc`` 匹配（BL-spin-08；pp-data.md「赝势泛函须匹配 XC 泛函」）：LDA 与 PBE
    # 失配（任一方向）都拒绝，而不是"放宽接受 PBE 赝势"——用 PBE 赝势配 LDA XC 的能量
    # 系统性偏移，宁可显式报错。
    token = _XC_FUNCTIONAL_TOKENS[xc]
    if token not in header["functional"].upper():
        raise ValueError(
            f"pseudopotential functional {header['functional']!r} does not match "
            f"xc={xc!r} (expected a {token} functional: the pseudopotential's "
            "generating functional must match the XC functional)"
        )
    if pp["local"] is None:
        raise ValueError("pseudopotential has no PP_LOCAL section (required by the reference flow)")
    if pp["nonlocal"]["dij"] is None:
        raise ValueError("pseudopotential has no PP_DIJ section (required for KB projectors)")


def _validate_species_bag(species, config):
    """逐物种校验袋（ADR-0033 决策1/2）：袋序 == ``species_symbols`` 序、逐 i 元素一致、逐 PP 内容门。

    不再假设单物种：物种数 >1 的袋只要逐项通过即视为**装载/校验就绪**（SCF 流本身仍单物种，
    流级守卫在驱动里）。元素失配仍按 ``ValueError`` 明确拒绝（禁则 5：不静默错配赝势）。
    """
    symbols = config["species_symbols"]
    if len(species) != len(symbols):
        raise ValueError(
            f"pseudopotential species {len(species)} != species symbols "
            f"{len(symbols)} {symbols}"
        )
    for pp, symbol in zip(species, symbols):
        element = pp["header"]["element"]
        if element != symbol:
            raise ValueError(
                f"species symbol {symbol!r} != pseudopotential element {element!r}"
            )
        _validate_pp_content(pp, config["xc"])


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


def _resolve_calc_kb(calc_kb, eigensolver):
    """KB 注入点缺省值按策略解析（``None`` = 用该策略的默认 kernel）。

    两种 KB kernel 的**契约不同**（不是同一函数的两个版本）：稠密 :func:`abk.scf.kb.calc_kb_operator`
    收 ``volume``、返回 ``ng×ng`` 算符；矩阵自由 :func:`abk.scf.hamiltonian.calc_kb_factorization`
    不收 ``volume``（``1/Ω`` 在 ``hpsi_kb`` 里乘）、返回 ``(P, C)``。故默认值按策略取；显式传入的
    callable 原样使用（签名须匹配当前策略）。
    """
    if calc_kb is not None:
        return calc_kb
    return calc_kb_operator if eigensolver is EigensolverStrategy.DENSE else calc_kb_factorization


def _resolve_calc_exc_vxc(calc_exc_vxc, nspin, xc):
    """XC 注入点缺省值随 ``xc`` × ``nspin`` 二维解析（``None`` = 该泛函/自旋的默认核）。

    三种缺省核的**输入契约不同**（ADR-0032 决策4）：LDA 核收单参 ``(npt,)`` 密度；GGA 核多收
    ``g_cart``/``grid_shape``（谱梯度/散度）。``xc`` 键决定参数形状（见 :func:`_is_gga`，
    驱动按它决定是否把两个 GGA 关键字转发给 :func:`.abk.scf.run_scf._potential._calc_xc_grids`），
    ``nspin`` 决定通道末轴：

    - ``xc="lda_pz"``：非极化 :func:`abk.scf.potential.calc_exc_vxc_lda_pz`（``(npt,)`` →
      ``((npt,), (npt,))``）/ 极化 :func:`abk.scf.potential.calc_exc_vxc_lda_spin`
      （``(npt, nspin)`` → ``((npt,), (npt, nspin))``）。``nspin=1`` 的缺省值与既有逐位相同
      （默认值不变，故既有 SCF 轨迹不动）。
    - ``xc="pbe"``：非极化 :func:`abk.scf.potential.calc_exc_vxc_gga_libxc` / 极化
      :func:`abk.scf.potential.calc_exc_vxc_gga_spin_libxc`（后者 ``nspin=1`` 时逐位退化前者，
      但驱动按 ``nspin`` 选更窄的核，与非极化路径逐位一致）。
    - 显式传入的 callable 原样使用（须匹配 ``xc`` 选定的参数形状与 ``nspin`` 的通道末轴，否则
      形状不匹配会立即报错，而不是静默给错物理）。
    """
    if calc_exc_vxc is not None:
        return calc_exc_vxc
    if xc == "pbe":
        return calc_exc_vxc_gga_spin_libxc if nspin == 2 else calc_exc_vxc_gga_libxc
    return calc_exc_vxc_lda_spin if nspin == 2 else calc_exc_vxc_lda_pz


def _resolve_calc_rho(calc_rho, nspin):
    """密度注入点缺省值随 ``nspin`` 解析（``None`` = 该自旋通道数的默认 kernel）。

    ``nspin=1`` 是逐 k ``(nbands, npt) → (npt,)`` 的 :func:`abk.scf.density.calc_rho_from_wfc`（既有
    契约逐位不变）；``nspin=2`` 是 :func:`abk.scf.density.calc_rho_from_wfc_spin`，逐 k 收到
    ``(nspin, nbands, npt)`` 并返回通道末轴 ``(npt, nspin)``（ADR-0032 决策2）。
    """
    if calc_rho is not None:
        return calc_rho
    return calc_rho_from_wfc_spin if nspin == 2 else calc_rho_from_wfc


def _check_spin_symmetry(nspin, use_symmetry):
    """自旋 × 对称约化的组合未验收（ADR-0032 决策6）：``nspin=2`` 时拒绝 ``use_symmetry=True``。

    自旋极化破时间反演，对称约化需 ``time_reversal=False`` 接线，而自旋+对称组合的物理正确性
    尚无 ADR 覆盖（留后续卡）。此处**显式拒绝**，而不是静默走一条未验收的路径。
    """
    if nspin == 2 and use_symmetry:
        raise NotImplementedError(
            "nspin=2 with use_symmetry=True is not supported yet (spin polarization breaks "
            "time-reversal symmetry; ADR-0032). Run the spin SCF with use_symmetry=False"
        )


def _check_spin_seeding(nspin, initial_magnetization, z_valence):
    """初始磁矩播种的物理上限校验（BL-spin-06b；ADR-0032 决策1a）：``|m_a| ≤ z_valence``。

    播种按原子加权结构因子 ``S_σ(G) = Σ_a e^{-iG·R_a}(1 ± ζ_a)/2``、``ζ_a = m_a/z_valence``
    落地（:func:`_magnetization_structure_factor`），故 ``ζ_a ∈ [−1, 1]`` 是「权重非负、单原子
    磁矩不超过其价电子数」的物理上限；``|m_a| > z_valence`` 会给出非物理的负权重（反向电荷），
    此处**显式拒绝**而不是静默钳制。``nspin=1`` 的非零磁矩已由输入层拒绝（BL-spin-03），
    ``None``（省略）无约束。

    Raises
        ValueError: ``nspin=2`` 且某个 ``|m_a| > z_valence``。
    """
    if initial_magnetization is None:
        return
    moment = np.asarray(initial_magnetization, dtype=np.float64)
    if nspin != 2:
        return
    limit = abs(float(z_valence))
    if np.any(np.abs(moment) > limit + 1e-12):
        raise ValueError(
            f"initial_magnetization {moment.tolist()} exceeds the physical limit |m_a| <= "
            f"z_valence={limit:g} (the seeding weight (1±m_a/z_valence)/2 must stay non-negative)"
        )


def _setup_kb_data(k_bases, pseudopotential, positions, mesh, volume, calc_kb, eigensolver):
    """KB 静态数据逐 k 建一次（只依赖几何与赝势，不随密度变）。

    投影子的自变量是 ``G+k``，结构因子仍是 ``S(G−G')``（由 KB kernel 内部的逐原子相位涌现，勿
    回退秩 1 形式）。``volume`` 只喂稠密算符（``calc_kb_operator`` 自己乘 ``1/Ω``）；矩阵自由分解
    不乘，``1/Ω`` 留在 :func:`abk.scf.hamiltonian.hpsi_kb` 里乘一次。
    """
    volume_arguments = (volume,) if eigensolver is EigensolverStrategy.DENSE else ()
    return [
        calc_kb(
            pseudopotential["nonlocal"]["beta"],
            pseudopotential["nonlocal"]["dij"],
            positions,
            basis["gk_cart"],
            mesh["r"],
            mesh["rab"],
            *volume_arguments,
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


def _check_occupied_bands(number_of_electrons, k_bases, kpoints, nspin=1, smearing_sigma=0.0):
    """电子数与各 k 球容量校验，返回**每通道**占据带数。

    ``nspin=1`` 保持闭壳层约束（价电子数偶数，``N_e/2`` 个带各 2 电子；奇数立即 ``ValueError``，
    消息不变）。``nspin=2``（开壳层，ADR-0032 决策1a）解除偶数约束：每通道每带 1 电子，
    **每通道**占据带数是 ``ceil(N_e/2)``（偶数时与 ``N_e/2`` 相同）。奇数 ``N_e`` 在
    ``σ = 0`` 的固定整数占据下无解（两通道必须等带数、共享 μ，无法给出 ``N_e`` 个电子），故
    显式拒绝并指向展宽；``σ > 0`` 的分数占据由共享 μ 自然处理（H 单电子即此路）。
    """
    electrons = float(number_of_electrons)
    if nspin == 1:
        if abs(electrons / 2.0 - round(electrons / 2.0)) > 1e-9:
            raise ValueError(
                f"{number_of_electrons} valence electrons: reference flow is closed-shell only"
            )
        number_of_occupied = int(round(electrons / 2.0))
    else:
        if smearing_sigma <= 0.0 and abs(electrons / 2.0 - round(electrons / 2.0)) > 1e-9:
            raise ValueError(
                f"{number_of_electrons} valence electrons with nspin=2: open-shell odd electron "
                "count needs fractional occupations; set smearing_sigma > 0 (fixed integer "
                "occupations of the shared Fermi level require an even count)"
            )
        number_of_occupied = int(np.ceil(electrons / 2.0))
    for ik, basis in enumerate(k_bases):
        if basis["ng"] < number_of_occupied:
            raise ValueError(
                f"k point {ik} (k={kpoints['k_cart'][ik].tolist()}) has only {basis['ng']} "
                f"plane waves, fewer than the {number_of_occupied} occupied bands"
            )
    return number_of_occupied


def _calc_number_of_bands(
    number_of_electrons,
    smearing_sigma,
    nband=None,
    smearing_factor=DEFAULT_NBAND_SMEARING_FACTOR,
    nspin=1,
):
    """每 k 请求的能带数（ADR-0025 决策 4）：显式覆盖 > 展宽余量 > 固定占据带数。

    - 显式 ``nband`` 原样生效（可配置覆盖点）；
    - ``smearing_sigma > 0``：``ceil(smearing_factor·n_occupied)``（QE-like 展宽尾余量）；
    - ``smearing_sigma = 0``：``n_occupied``（整数占据只需占据带）。

    这里 ``n_occupied`` 是**每通道**占据带数（``nspin=1`` 为 ``N_e/2``，逐位不变；``nspin=2``
    为 ``ceil(N_e/2)`` —— 每通道每带 1 电子）。两通道各求同样的带数，展宽下溢的通道多出来的带
    只是零占据（占据 kernel 的 ``valid_bands``/前缀口径已按通道独立）。

    **与占据 kernel 解耦**（ADR-0025 决策 3）：这里只决定向本征求解器请求多少带；电荷是否精确由
    :func:`abk.scf.occupation.calc_occ_fermi_entropy` 的求根保证（带数属本征求解器侧）。
    """
    if nband is not None:
        return int(nband)
    occupied = number_of_electrons / 2.0
    if nspin == 2:
        occupied = float(np.ceil(occupied))
    if smearing_sigma > 0.0:
        return int(np.ceil(smearing_factor * occupied))
    return int(round(occupied))


def _check_number_of_bands(nband, k_bases, number_of_occupied, kpoints):
    """护栏：``nband`` 不得少于占据带数（否则占据态放不下）、不得超出各 k 球平面波数（容量）。"""
    if nband < number_of_occupied:
        raise ValueError(
            f"nband {nband} is fewer than the {number_of_occupied} occupied bands: "
            "the occupied states would not fit in the spectrum"
        )
    for ik, basis in enumerate(k_bases):
        if basis["ng"] < nband:
            raise ValueError(
                f"k point {ik} (k={kpoints['k_cart'][ik].tolist()}) has only {basis['ng']} "
                f"plane waves, fewer than the requested {nband} bands"
            )


def _rho_grid_from_structure_factor(
    structure_factor, mesh, pseudopotential, volume, grid_shape, g_norm
):
    """``S(G) → ρ(r)``：原子赝密度（PP_RHOATOM，``4πr²ρ`` 径向约定）乘结构因子后逆 FFT 到实空间。"""
    if pseudopotential["rhoatom"] is None:
        raise ValueError("pseudopotential has no PP_RHOATOM section (needed for the initial guess)")
    rho_g = calc_rho_from_atomic(
        g_norm, structure_factor, mesh["r"], mesh["rab"], pseudopotential["rhoatom"], volume
    )
    return np.real(fft_g_to_grid(rho_g, grid_shape))


def _setup_initial_rho(structure_factor, mesh, pseudopotential, volume, grid_shape, g_norm):
    """初始猜测：原子赝密度叠加（PP_RHOATOM，``4πr²ρ`` 径向约定）→ 实空间 ρ（ζ=0 的**总**密度）。"""
    return _rho_grid_from_structure_factor(
        structure_factor, mesh, pseudopotential, volume, grid_shape, g_norm
    )


def _magnetization_structure_factor(g_cart, atom_positions, initial_magnetization, z_valence):
    """磁矩加权结构因子 ``S_m(G) = Σ_a e^{-iG·R_a}·ζ_a``（``ζ_a = m_a/z_valence``）。

    它是播种破对称的全部内容（BL-spin-06b，ADR-0032 决策1a，选项A「加权结构因子复用
    :func:`abk.scf.density.calc_rho_from_atomic`」）：单物种流下所有原子共享同一径向形状因子
    ``F(G)``，故

        ρ_up(G) = F(G)·(S + S_m)(G)/(2·volume)、ρ_down(G) = F(G)·(S − S_m)(G)/(2·volume)

    即 ``S_σ = Σ_a e^{-iG·R_a}(1 ± ζ_a)/2``。``G = 0`` 处 ``S_m(0) = Σ_a m_a/z_valence``，
    于是 ``∫(ρ_up − ρ_down)dr = Σ_a m_a``（径向形状因子 ``∫4πr²ρdr = z_valence``）。

    ``|ζ_a| ≤ 1`` 由 :func:`_check_spin_seeding` 保证（权重非负）。

    Args
        g_cart: (npt, 3) 倒格矢（Bohr⁻¹）。
        atom_positions: (natom, 3) 笛卡尔坐标（Bohr）。
        initial_magnetization: (natom,) 每原子初始磁矩（μ_B）。
        z_valence: 价电子数（单物种，标量）。

    Returns
        (npt,) complex128：``S_m(G)``（``ζ = 0`` 时恰为全零）。
    """
    moment = np.asarray(initial_magnetization, dtype=np.float64)
    if moment.shape != (len(atom_positions),):
        raise ValueError(
            f"initial_magnetization must be ({len(atom_positions)},), got {moment.shape}"
        )
    zeta = moment / float(z_valence)
    # 与 :func:`abk.scf.potential.calc_structure_factor` 同一相位约定，逐原子权重换成 ζ_a。
    phases = np.exp(
        -1j * (np.asarray(g_cart, dtype=np.float64) @ np.asarray(atom_positions).T)
    )
    return phases @ zeta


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
