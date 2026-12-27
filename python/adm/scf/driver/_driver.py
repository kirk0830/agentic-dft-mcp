"""SCF 薄编排驱动（ADR-0027 禁则 2/4）：持循环代际局部值、管 k 池生命周期、按序调步骤函数。

整体物理语义（k 点 / 占据 / NLCC / 能量零点 / 力的契约）见包文档 :mod:`adm.scf.driver`。
本文件只做编排：``setup`` → 每迭代〔势 → 本征 → 占据 → 密度 → 能量 → 收敛 → 混合〕→ 力 →
返回 dict。每步产物都是**返回值**，不经对象成员或模块全局承载跨迭代状态（ADR-0027 禁则 1/3）。

本征阈值调度（ADR-0083 D8/D11）：每步把总密度差 Δρ 的 Hartree 能量型残差 ``dr2`` 经
:func:`adm.scf.schedule.get_davidson_conv_thr` 更新下一轮 Davidson 的 ``|Δε|`` 门
（``ethr_prev`` 是循环局部值，首轮锚值 = :data:`DEFAULT_ENERGY_TOLERANCE`，只收紧不放宽；
残差第二门 ``residual_tolerance`` 保持静态可达档缺省）。本收敛行为是 ADR-0083 D11 对
F-SEAM(i) 的**部分豁免**（故意变更，非 seam 漂移）；其余公式语义冻结不变。

替换点解析规则 = "用在哪打在哪"：本文件解析 ``read_upf`` 与 setup 用的 ``calc_vloc``，
:mod:`._forces` 另解析它自己的 ``calc_vloc``；包 ``__init__.py`` 只是重导出，改它不生效。
"""

from __future__ import annotations

import multiprocessing
from collections.abc import Callable

import numpy as np

from adm.io import read_upf

from ..davidson import DEFAULT_ENERGY_TOLERANCE, davidson
from ..ewald import calc_ewald_energy
from ..forces import calc_forces
from ..input import prepare_input
from ..linear_algebra import diagonalize
from ..mixing import mix_rho
from ..occupation import calc_occ_fermi_entropy
from ..potential import calc_vhartree, calc_vloc
from ..residual_energy import calc_density_residual_energy
from ..schedule import SCF_SCHEDULE_FLOOR, get_davidson_conv_thr
from ._convergence import (
    _calc_step_residuals,
    _check_convergence,
    _check_watch_options,
    _record_residual_history,
    _watch_step,
)
from ._density import (
    _calc_rho_from_bands,
    _mix_iteration_density,
    _split_density_by_magnetization,
    _split_density_equally,
    _split_iteration_density,
)
from ._eigensolve import EigensolverStrategy, _check_eigensolver, _solve_eigenvalues
from ._energy import (
    _calc_band_energy,
    _calc_energy_terms,
    _calc_kinetic_energy,
    _calc_nonlocal_energy,
)
from ._forces import _calc_hellmann_feynman_forces
from ._io import _print_iteration, _print_nlcc_disabled
from ._kparallel import _check_n_workers, _close_k_pool, _make_k_pool
from ._matrixfree import _summarize_eigen
from ._occupation import _calc_occupation
from ._potential import _assemble_potential, _calc_hartree_potential, _calc_xc_grids
from ._result import _assemble_result
from ._setup import (
    DEFAULT_NBAND_SMEARING_FACTOR,
    _calc_number_of_bands,
    _check_number_of_bands,
    _check_occupied_bands,
    _check_spin_seeding,
    _is_gga,
    _magnetization_factors_from_species,
    _resolve_calc_exc_vxc,
    _resolve_calc_kb,
    _resolve_calc_rho,
    _rho_grid_from_species,
    _setup_core_density,
    _setup_ewald,
    _setup_geometry,
    _setup_initial_rho,
    _setup_k_bases,
    _setup_kb_data,
    _setup_kpoints,
    _validate_species_bag,
)
from ._symmetry import _symmetrize_forces, _symmetrize_iteration_density


#: 混合外层振荡检测 / 停滞早停的默认参数（ADR-0054 D1/D2；默认值由实现卡实测选定）。
DEFAULT_OSC_SLOPE_THR = 0.01
DEFAULT_OSC_WINDOW = 40
DEFAULT_STALL_SLOPE_THR = 0.01
DEFAULT_STALL_STEPS = 10
DEFAULT_DIVERGENCE_FACTOR = 10.0
#: log10(drho) 的下限（ζ=0 磁矩路 drho 恰为 0，避免 -inf）。
RESIDUAL_LOG_FLOOR = 1e-300


def run(
    data: dict,
    *,
    max_iter: int = 100,
    tol_drho: float = 1e-8,
    tol_energy: float = 1e-8,
    mix_method: str = "pulay",
    mix_alpha: float = 0.4,
    mix_alpha_spin: float | None = None,
    history_size: int = 8,
    osc_detect: bool = True,
    osc_slope_thr: float = DEFAULT_OSC_SLOPE_THR,
    osc_window: int = DEFAULT_OSC_WINDOW,
    stall_detect: bool = True,
    stall_slope_thr: float = DEFAULT_STALL_SLOPE_THR,
    stall_steps: int = DEFAULT_STALL_STEPS,
    divergence_factor: float = DEFAULT_DIVERGENCE_FACTOR,
    use_nlcc: bool = True,
    smearing_sigma: float = 0.0,
    smearing_method: str = "fermi-dirac",
    use_symmetry: bool = True,
    symprec: float = 1e-5,
    n_workers: int = 1,
    verbose: bool = False,
    eigensolver: EigensolverStrategy = EigensolverStrategy.MATRIX_FREE,
    nband: int | None = None,
    nband_smearing_factor: float = DEFAULT_NBAND_SMEARING_FACTOR,
    calc_vhartree: Callable[..., np.ndarray] = calc_vhartree,
    calc_exc_vxc: Callable[..., tuple] | None = None,
    calc_kb: Callable[..., object] | None = None,
    calc_rho: Callable[..., np.ndarray] | None = None,
    calc_ewald: Callable[..., float] = calc_ewald_energy,
    calc_occ_fermi_entropy: Callable[..., tuple] = calc_occ_fermi_entropy,
    mix: Callable[..., tuple] = mix_rho,
    diagonalize_kernel: Callable[..., tuple] = diagonalize,
    davidson_kernel: Callable[..., tuple] = davidson,
    calc_forces: Callable[..., np.ndarray] = calc_forces,
) -> dict:
    """跑一次 SCF（默认 ``use_symmetry=True``：MP 网格折叠为 ir-k；``False`` 为全 MP k 网格；
    ``kmesh=[1,1,1]`` 两种都是 Γ-only），返回能量与收敛信息（Hartree / Bohr）。

    函数级语义（逐参数/键完整契约见各 kernel 与 :mod:`adm.scf.driver` 包文档）：
    - **XC**（BL-spin-08）：``xc ∈ {"lda_pz"(缺省), "pbe"}``；GGA 注入点额外收到成对
      ``g_cart``/``grid_shape``（ADR-0032 决策4）；赝势泛函须与 ``xc`` 同族（setup 拒绝失配）。
    - **自旋**（ADR-0032）：``nspin=2`` 走共线自旋 SCF——价密度通道末轴 ``(npt, 2)``、共享唯一
      Fermi μ；``initial_magnetization``（每原子 μ_B）按逐物种加权结构因子播种（无播种 ⇒ ζ=0
      对称起点，逐位退化 ``nspin=1``）；混合分总密度（``mix_alpha``）/磁矩（``mix_alpha_spin``）
      两路、独立 Pulay 历史，``drho`` 取两路较大者；``use_symmetry=True`` 走磁群
      （ADR-0018 增补 D1–D11）。``nspin=1``（缺省）路径逐位不变（形状即分派）。
    - **本征阈值调度**（ADR-0083 D8/D11）：每迭代把总密度差 ``Δρ`` 的 Hartree 能量型残差
      ``dr2`` 经 :func:`adm.scf.schedule.get_davidson_conv_thr` 更新下一轮矩阵自由 Davidson 的
      ``|Δε|`` 门（首轮锚值 = :data:`adm.scf.davidson.DEFAULT_ENERGY_TOLERANCE`，只收紧不放宽；
      下限 :data:`adm.scf.schedule.SCF_SCHEDULE_FLOOR` = 5e-12 Ha，避开冻结 Davidson 的秩亏护栏）；
      残差第二门 ``residual_tolerance`` 保持静态可达档缺省（1e-5 Ha）。这是 ADR-0083 D11 对
      F-SEAM(i) 的**部分豁免**（故意收敛行为变更，非 seam 漂移）；其余公式语义冻结不变。

    Args
        data: 原始输入 dict（Å 输入，契约见 :mod:`adm.scf.input`；边界换算 Bohr）；``kmesh`` 是
            完整 MP 网格；自旋键 ``nspin ∈ {1,2}`` 与 ``initial_magnetization``（每原子 μ_B，
            标量广播，要求 ``|m_a| ≤ Z_κ(a)``）在输入层/本驱动校验。
        max_iter / tol_drho / tol_energy: 迭代上限与收敛门（``drho`` 与 ``|ΔF|`` 双过）。
        mix_method / mix_alpha / history_size / mix_alpha_spin: 密度混合；``mix_alpha_spin=None``
            跟随 ``mix_alpha``（只对 ``nspin=2`` 磁矩一路有意义）。
        osc_detect / osc_slope_thr / osc_window: 振荡检测 + DIIS 历史重启（ADR-0054 D1；两路
            独立跟踪 ``log10(drho_channel)`` 窗口最小二乘斜率，超阈且残差 > ``tol_drho`` 时清空
            该通道历史、下步退化为线性混合）。
        stall_detect / stall_slope_thr / stall_steps / divergence_factor: 停滞/发散早停
            （ADR-0054 D2；``converged=False`` 且 ``convergence_diagnostics["early_stop"]`` 给
            诊断；首步残差 ≤ ``tol_drho`` 的零起点通道不参与 divergence ratio，ADR-0082 D13）。
        use_nlcc: 是否把 ``PP_NLCC`` 芯密度叠加进 XC 输入密度 ``ρ_total``（无 NLCC 段时无效；
            ρ_c 永不进 Hartree / 混合 / 收敛判据）。
        smearing_sigma / smearing_method: ``σ = k_B T``（Hartree；``0`` = 固定整数占据，``>0`` =
            分数占据 + Mermin 自由能 ``F = E − σ·S``）；方法 ``"fermi-dirac"`` / ``"gaussian"``。
        use_symmetry / symprec: 是否走对称约化路径（ADR-0018，默认 ``True`` = ir-k + 每步密度
            对称化 + 收敛后力投影到不变子空间；``False`` = 全 MP 网格旧基线；理想位力严格为 0
            靠力投影）；``symprec`` 是 spglib 探测容差（Bohr，仅 ``use_symmetry``）。
        n_workers: k 并行 worker 数（仅 ``DENSE`` 合理；``>1`` 用进程池分发 H 装配+对角化，与
            串行逐位相同）。
        verbose: 每步打印 ``iter`` / ``drho`` / ``energy`` / ``free_energy``。
        eigensolver: :class:`EigensolverStrategy`（``MATRIX_FREE`` 默认 = ``hpsi``+RR+Davidson，
            永不物化 ng×ng；``DENSE`` = 全谱 ``diagonalize_kernel``，小 ng golden/原子基）；
            ``evals``/``occupation`` 长度随策略变（``nband`` vs ``ng``）；非法值立即 ``ValueError``
            （ADR-0027 禁则 5）。
        nband / nband_smearing_factor: 每 k 能带数（``None`` = 自动策略，ADR-0025 决策 4：
            ``σ=0 → N_e/2``、``σ>0 → ceil(factor·N_e/2)``，默认 1.4）。
        calc_vhartree / calc_exc_vxc / calc_kb / calc_rho / calc_ewald / calc_occ_fermi_entropy /
            mix / diagonalize_kernel / davidson_kernel / calc_forces: **ML 注入点**与测试替换点
            （callable 契约见各 kernel docstring）。``calc_kb``/``calc_rho`` 逐 k 调用；
            ``calc_kb``、``calc_exc_vxc``、``calc_rho`` 的 ``None`` 缺省按策略/nspin/xc 解析
            （LDA-PZ / PBE 与自旋核逐一对应，GGA 成对转发 ``g_cart``/``grid_shape``，BL-spin-08）；
            ``calc_occ_fermi_entropy`` 每步收规整张量 ``(nspin, nk, nbands)`` + ``valid_bands``
            掩码（返回未乘 k 权重的占据）；``calc_forces`` 收敛后调用一次（19 数组位置参数 +
            keyword-only ``species_index``）。

    Returns
        dict：

        - ``energy`` / ``free_energy`` / ``entropy`` / ``fermi_energy``：内部能（``E = F + σS``）、
          Mermin 自由能（``F = E − σS``）、电子熵、统一 Fermi 能（``σ = 0`` 为 ``None``）。
        - ``energy_terms``：``kinetic`` / ``vloc`` / ``hartree`` / ``xc`` / ``nonlocal`` /
          ``ewald`` / ``band`` / ``rho_vxc``（``band`` = Σf·ε 与 ``rho_vxc`` 仅交叉核对；
          ``xc`` 按 ``ρ_total``、``∫ρ_val·v_xc`` 按价密度；恒等式 ``E = Σf·ε − E_H −
          ∫ρ_val·v_xc + E_xc + E_Ewald`` 仅在自洽处成立）。
        - ``evals`` / ``occupation``：本征值与占据（``MATRIX_FREE`` 给最低 ``nband``，``DENSE``
          全谱；``nk == 1`` 一维、多 k per-k list；``nspin=2`` 多自旋轴，单 k 为逐通道列表；
          展宽时占据覆盖该 k 谱且 ``Σ_k w_k Σ_n f_nk = n_electrons``）。
        - ``kpoints``：k 点枚举（``use_symmetry=True`` 是 ir-k dict，``False`` 是全网格）。
        - ``forces``：(natom, 3) Hartree / Bohr，Hellmann-Feynman 四项和（``converged = False``
          时只是末轮显式位置导数）；默认已投到对称不变子空间（投影后理想位严格为 0）；σ > 0
          对应自由能导数；``nspin=2`` 按自旋装配（总价密度 + 通道平均 ``v_xc`` + 逐 k 拼接）。
        - ``rho_grid`` / ``rho_spin`` / ``total_moment``：收敛**价**密度（默认已对称化，始终总
          价密度 ``ρ_up + ρ_down``）、``nspin=2`` 通道末轴 ``(npt, 2)``（``nspin=1`` 为 ``None``）、
          总磁矩（μ_B）。
        - ``drho_history`` / ``energy_history``：逐迭代收敛残差（自旋取总/磁矩较大者）与内部能。
        - ``convergence_diagnostics``：``drho_rho_history`` / ``drho_m_history``（``nspin=1`` 为
          ``None``）/ ``restarts`` / ``early_stop`` / ``eigen``（ADR-0083 D7 本征诊断，未收敛
          不硬停）/ ``params``。
        - ``n_iterations`` / ``converged`` / ``charge``（应等于价电子数）、``pws``（Γ 球与 FFT
          网格枚举）、``config``（归一化输入）。

    Raises
        ValueError: 输入不自洽（赝势/元素/泛函族/闭壳层电子数/``kmesh``/带数/自旋播种/
            ``nspin=2`` + ``σ = 0`` 的奇数电子数）。
        NotImplementedError: 非模守恒 PP、``xc`` 不在 ``SUPPORTED_XC``。
    """
    # ---- setup（校验在这一边界；产物全部是局部值）---------------------------------------
    config = prepare_input(data)
    # 自旋通道数（输入层已校验 ∈ {1,2}）：注入点缺省值与对称约化的可用性都随它解析（ADR-0032）。
    nspin = config["nspin"]
    # XC 注入点按 xc × nspin 二维解析（BL-spin-08）：lda_pz → LDA 核、pbe → GGA 核（参数形状不同）。
    calc_exc_vxc = _resolve_calc_exc_vxc(calc_exc_vxc, nspin, config["xc"])
    calc_rho = _resolve_calc_rho(calc_rho, nspin)
    # 本征策略先校验（非法值立即报错，不静默回退）；KB 注入点的缺省值随策略解析。
    eigensolver = _check_eigensolver(eigensolver)
    calc_kb = _resolve_calc_kb(calc_kb, eigensolver)
    # k 并行 worker 数先校验（非法值立即报错，不静默回退）；实际并发数在 k 点数确定后取 min。
    n_workers = _check_n_workers(n_workers)
    # PP 数据袋（ADR-0033 决策2）：每物种一份自包含 read_upf dict，袋序 == species_symbols 序
    # （MS-01 已按 symbols 首现序派生 pp_paths）；装载与逐物种校验（MS-03）。下游数值流全部
    # 经 ``species`` + ``config["species_index"]`` 逐物种装配（MS-04..MS-10），故多物种直接放开。
    species = [read_upf(path) for path in config["pp_paths"]]
    _validate_species_bag(species, config)
    # NLCC 接入 XC 的打印旗标（控制开关见 use_nlcc）；芯密度本身在 _setup_core_density 里按物种
    # 逐项判定 has_nlcc_κ（ADR-0033 决策8）。any-species 在 nspecies==1 时退化为单元素判定。
    has_nlcc = any(pp["nlcc"] is not None for pp in species)

    positions = config["atom_positions"]
    pws, species_structure_factors, vloc_g, g_norm = _setup_geometry(
        config, species, config["species_index"], calc_vloc
    )
    grid_shape = tuple(pws["grid_shape"])
    # GGA 注入契约（ADR-0032 决策4 / BL-spin-08）：``g_cart``/``grid_shape`` **成对**转发给
    # XC 注入点（GGA 谱梯度需要两者），LDA 时都不传——``_call_exc_vxc`` 的成对校验因此保持
    # 单参调用，既有 LDA 轨迹逐位不变。只在循环外建一次（每步只做引用透传）。
    xc_grid_kwargs = (
        {"g_cart": pws["g_cart"], "grid_shape": grid_shape} if _is_gga(config["xc"]) else {}
    )
    npt = pws["npt"]
    volume = pws["volume"]
    cell_volume_per_point = volume / float(np.prod(grid_shape))
    kpoints, symmetry_ops = _setup_kpoints(config, pws, use_symmetry, symprec)
    weights = kpoints["weights"]
    k_bases = _setup_k_bases(pws, config, kpoints)
    kb_data = _setup_kb_data(
        k_bases, species, config["species_index"], positions, volume, calc_kb, eigensolver
    )
    ewald_energy, atom_charges = _setup_ewald(
        config, positions, species, config["species_index"], calc_ewald
    )
    # 播种的逐原子上限（|m_a| ≤ Z_κ(a)）用 Ewald 同源的 atom_charges（ADR-0033 决策8，单一来源），
    # 故在 _setup_ewald 之后校验。
    _check_spin_seeding(nspin, config["initial_magnetization"], atom_charges)
    # 电子数 = 离子总电荷 Σ_a Z_κ(a)（ADR-0033 决策8）：与 Ewald 的 Q = ΣZ 同一口径，电荷中性
    # 由构造成立。z_valence 是整数值时同物种求和与 "z·natom" 逐位相同（小数也精确可表示），
    # 故 ``nspecies == 1`` 全链路逐位退化（决策3）。
    number_of_electrons = float(atom_charges.sum())
    number_of_occupied = _check_occupied_bands(
        number_of_electrons, k_bases, kpoints, nspin, smearing_sigma
    )
    # 每 k 请求的能带数（ADR-0025 决策 4；只对矩阵自由策略生效，稠密策略给全谱）。
    request_nband = _calc_number_of_bands(
        number_of_electrons, smearing_sigma, nband, nband_smearing_factor, nspin
    )
    if eigensolver is EigensolverStrategy.MATRIX_FREE:
        _check_number_of_bands(request_nband, k_bases, number_of_occupied, kpoints)
    rho_grid = _setup_initial_rho(
        species_structure_factors, species, volume, grid_shape, g_norm
    )
    if nspin == 2:
        # 初始磁矩播种破对称（BL-spin-06b，ADR-0032 决策1a）：ρ_mag = F(G)·S_m(G)/Ω 与总密度同
        # 一条赝密度路线（复用 calc_rho_from_atomic），再按 (ρ_total, m) 拆成两通道。无播种 /
        # 全零播种走均分——ζ=0 与 nspin=1 逐位退化。
        initial_magnetization = config["initial_magnetization"]
        if initial_magnetization is None or not np.any(initial_magnetization):
            rho_grid = _split_density_equally(rho_grid, nspin)
        else:
            # 逐原子 ζ_a = m_a/Z_κ(a) + 逐物种径向形状因子（ADR-0033 决策8/A14）：ρ_mag = Σ_κ F_κ·S_m_κ，
            # 数值 kernel 与总密度同一条 calc_rho_from_atomic 路线（复用 MS-04 的逐物种求和）。
            magnetization_factors = _magnetization_factors_from_species(
                pws["g_cart"],
                positions,
                initial_magnetization,
                atom_charges,
                config["species_index"],
            )
            magnetization_grid = _rho_grid_from_species(
                g_norm, magnetization_factors, species, volume, grid_shape
            )
            rho_grid = _split_density_by_magnetization(rho_grid, magnetization_grid, nspin)
    rho_core_grid = _setup_core_density(
        use_nlcc, g_norm, species_structure_factors, species, volume, grid_shape, npt
    )

    # ---- 循环代际量（全部是驱动局部值，经显式入参/返回值在步骤间传递）---------------------
    _check_watch_options(
        osc_detect, osc_slope_thr, osc_window, stall_detect, stall_slope_thr, stall_steps,
        divergence_factor,
    )
    drho_history = []
    energy_history = []
    history = []
    # 磁矩一路的独立 Pulay 历史（ADR-0032 决策3 的两 α；仅 nspin=2 使用，各自 (npt,) 向量）。
    history_spin = []
    # 振荡检测/早停状态（ADR-0054 D1/D2；全部是循环代际局部值，经返回值传递）。
    rho_slope_window = []
    moment_slope_window = []
    rho_stall_count = 0
    moment_stall_count = 0
    drho_rho_initial = None
    drho_m_initial = None
    convergence_diagnostics = {
        "drho_rho_history": [],
        "drho_m_history": [] if nspin == 2 else None,
        "restarts": [],
        "early_stop": None,
        # 本征层诊断（ADR-0083 D7）：矩阵自由路径每次求解后更新，如实暴露 NOT_CONVERGED
        # 标志 + 逐带收敛位/残差范数统计，**默认不因本征未收敛硬停 SCF**（冷启动不硬失败）。
        "eigen": None,
        "params": {
            "osc_detect": bool(osc_detect),
            "osc_slope_thr": float(osc_slope_thr),
            "osc_window": int(osc_window),
            "stall_detect": bool(stall_detect),
            "stall_slope_thr": float(stall_slope_thr),
            "stall_steps": int(stall_steps),
            "divergence_factor": float(divergence_factor),
        },
    }
    converged = False
    previous_energy = None
    # 自适应本征阈值（ADR-0083 D8/D11）：ethr_prev 同 previous_energy/history 是循环代际局部值；
    # 首轮锚值 = kernel 缺省 |Δε| 门，之后每代由 dr2 经 QE ethr 律只收紧。
    ethr_prev = float(DEFAULT_ENERGY_TOLERANCE)
    single_k = kpoints["nk"] == 1
    # 暖启动（矩阵自由策略）：上一代本征矢是循环代际局部值，经入参传给本征求解步骤，
    # 不经对象成员或模块全局承载（ADR-0027 禁则 1）。首代 ``None`` ⇒ 求解器用自由电子式起点。
    evecs_previous = None

    # k 并行（wave-2/19）：per-k 的 H 装配 + 对角化是 embarrassingly parallel，用进程池分发；
    # worker 数 ≤ min(n_workers, nk, cpu_count)。``n_workers=1``（默认）不建池（串行基线逐位不变）。
    # 只在稠密策略下建池：矩阵自由策略的 k 并行协调不在本卡范围（wave-4/07）。
    k_workers = min(n_workers, int(kpoints["nk"]), multiprocessing.cpu_count())
    k_pool = (
        _make_k_pool(k_workers, k_bases, kb_data, grid_shape, diagonalize_kernel)
        if k_workers > 1 and eigensolver is EigensolverStrategy.DENSE
        else None
    )

    try:
        for iteration in range(1, max_iter + 1):
            # 自旋无关的项（Hartree / v_loc / KB）与总密度混合只看**总**价密度（ADR-0008/0032）；
            # 磁矩是混合的独立一路（ADR-0032 决策3），两者在每步入口都从 (npt, nspin) 现拆。
            rho_total_grid_in, moment_grid_in = _split_iteration_density(rho_grid, nspin)
            rho_g, vh_g = _calc_hartree_potential(
                rho_total_grid_in, pws["g2"], grid_shape, calc_vhartree
            )
            rho_total_grid, exc_grid, vxc_grid = _calc_xc_grids(
                rho_grid, rho_core_grid, calc_exc_vxc, **xc_grid_kwargs
            )
            potential_g = _assemble_potential(vh_g, vxc_grid, vloc_g, grid_shape)

            evals_all, evecs_all, eigen_diagnostics = _solve_eigenvalues(
                k_bases,
                kb_data,
                potential_g,
                grid_shape,
                diagonalize_kernel,
                k_pool,
                eigensolver,
                request_nband,
                evecs_previous,
                volume,
                davidson_kernel,
                energy_tolerance=ethr_prev,
            )
            convergence_diagnostics["eigen"] = _summarize_eigen(eigen_diagnostics)
            evecs_previous = evecs_all
            occupations, number_of_bands, fermi_energy, entropy = _calc_occupation(
                evals_all,
                number_of_electrons,
                number_of_occupied,
                smearing_sigma,
                smearing_method,
                weights,
                calc_occ_fermi_entropy,
                nspin,
            )

            rho_new_grid = _calc_rho_from_bands(
                k_bases, evecs_all, occupations, number_of_bands, weights, volume, npt,
                grid_shape, calc_rho, nspin,
            )
            kinetic_energy = _calc_kinetic_energy(
                k_bases, evecs_all, occupations, number_of_bands, weights, nspin
            )
            nonlocal_energy = _calc_nonlocal_energy(
                kb_data, evecs_all, occupations, number_of_bands, weights, volume,
                eigensolver, nspin,
            )
            band_energy = _calc_band_energy(
                evals_all, occupations, number_of_bands, weights, nspin
            )
            # 总密度与磁化密度都按对称群投影（ADR-0018 增补 D3）：总密度是自旋标量（Θ 恒等、
            # 无符号），磁化密度带 (−1)^θ 符号；ζ=0 时 m ≡ 0 ⇒ 对称化后仍恒 0（退化 nspin=1）。
            rho_new_total, moment_grid_new = _symmetrize_iteration_density(
                rho_new_grid, nspin, symmetry_ops, pws["integer_triples"], grid_shape
            )

            energy_terms, total_energy, free_energy = _calc_energy_terms(
                rho_g,
                vh_g,
                vloc_g,
                rho_grid,
                rho_total_grid,
                exc_grid,
                vxc_grid,
                volume,
                cell_volume_per_point,
                kinetic_energy,
                nonlocal_energy,
                band_energy,
                ewald_energy,
                entropy,
                smearing_sigma,
            )
            difference = rho_new_total - rho_total_grid_in
            # 磁矩残差并入收敛判据（ADR-0032 决策3）：与总密度同一归一口径、取较大者——否则
            # 总密度已收敛而磁矩仍在漂移的迭代会被误判为收敛。ζ=0 时磁矩残差恰为 0。
            difference_spin = (
                None if moment_grid_new is None else moment_grid_new - moment_grid_in
            )
            drho, drho_rho, drho_moment = _calc_step_residuals(
                difference, difference_spin, cell_volume_per_point, number_of_electrons
            )
            # 自适应本征阈值（ADR-0083 D8/D11）：dr2＝总密度差 Δρ 的 Hartree 能量型残差（共享
            # 纯核）；QE ethr 律只收紧（ethr_prev 循环局部值，首轮锚值 = 缺省 |Δε| 门）。
            dr2 = calc_density_residual_energy(difference, grid_shape, pws["g2"], volume)
            ethr_prev = get_davidson_conv_thr(
                ethr_prev, dr2, number_of_electrons, floor=SCF_SCHEDULE_FLOOR
            )
            (
                drho_history,
                energy_history,
                convergence_diagnostics,
                drho_rho_initial,
                drho_m_initial,
            ) = _record_residual_history(
                drho,
                drho_rho,
                drho_moment,
                total_energy,
                drho_history,
                energy_history,
                convergence_diagnostics,
                drho_rho_initial,
                drho_m_initial,
            )
            if verbose:
                _print_iteration(iteration, drho, total_energy, free_energy, entropy)

            converged = _check_convergence(drho, free_energy, previous_energy, tol_drho, tol_energy)
            previous_energy = free_energy
            if converged:
                break
            (
                rho_slope_window,
                rho_stall_count,
                moment_slope_window,
                moment_stall_count,
                rho_restart_slope,
                moment_restart_slope,
                early_stop,
            ) = _watch_step(
                iteration,
                drho_rho,
                drho_moment,
                drho_rho_initial,
                drho_m_initial,
                tol_drho=tol_drho,
                divergence_factor=divergence_factor,
                osc_detect=osc_detect,
                osc_slope_thr=osc_slope_thr,
                osc_window=osc_window,
                stall_detect=stall_detect,
                stall_slope_thr=stall_slope_thr,
                stall_steps=stall_steps,
                floor=RESIDUAL_LOG_FLOOR,
                rho_slope_window=rho_slope_window,
                rho_stall_count=rho_stall_count,
                moment_slope_window=moment_slope_window,
                moment_stall_count=moment_stall_count,
            )
            if rho_restart_slope is not None:
                history = []
                convergence_diagnostics["restarts"].append(
                    {"iteration": iteration, "channel": "rho", "slope": rho_restart_slope}
                )
            if moment_restart_slope is not None:
                history_spin = []
                convergence_diagnostics["restarts"].append(
                    {"iteration": iteration, "channel": "m", "slope": moment_restart_slope}
                )
            if early_stop is not None:
                convergence_diagnostics["early_stop"] = early_stop
                break
            # 混合走**两路**（ADR-0032 决策3）：总密度用 mix_alpha、磁矩用 mix_alpha_spin，各一套
            # 历史（复用现有 mix kernel 零改——每路都只收 (npt,) 向量），混合后按 (ρ_total, m)
            # 重组回 (npt, nspin)。ζ=0 时 m ≡ 0，磁矩一路恒 0、重组逐位退化均分。
            rho_grid, history, history_spin = _mix_iteration_density(
                rho_new_total,
                rho_total_grid_in,
                difference,
                moment_grid_new,
                moment_grid_in,
                difference_spin,
                nspin,
                history,
                history_spin,
                mix_method,
                mix_alpha,
                mix_alpha_spin,
                history_size,
                mix,
            )
    finally:
        _close_k_pool(k_pool)

    if has_nlcc and not use_nlcc and verbose:
        _print_nlcc_disabled()

    # ---- 力（wave-2/15 / BL-spin-07）：收敛态的 Hellmann-Feynman 显式位置导数 ------------------
    # 自旋（BL-spin-07）：v_loc/Hartree/KB/Ewald 自旋无关（ADR-0008）⇒ 局域项喂总价密度、
    # v_xc 只进 NLCC 芯力取通道平均（δE_xc/δρ_core = (v↑+v↓)/2）、KB 力逐 k 拼接两通道带+占据
    # （占据已含 degeneracy=2/nspin，拼接自动 Σ_σ）。force kernel 四项实现零改；多物种局域/NLCC
    # 形状因子（MS-08a）在 _forces 里逐物种生成，calc_forces 按 species_index scatter。
    forces = _calc_hellmann_feynman_forces(
        config, positions, volume, pws, grid_shape,
        rho_new_total if nspin == 1 else rho_new_grid, vxc_grid,
        species, g_norm, use_nlcc, evecs_all,
        occupations, number_of_bands, k_bases, kpoints, atom_charges, calc_forces,
        nspin=nspin,
    )
    # 对称投影对 nspin=1/2 都成立（总力自旋无关，ADR-0018 增补 D5）：op 集对 nspin=2 是磁群
    # （θ 不动力；判据 m_{g(a)}=(−1)^θ m_a 已由探测保证，核空间群 op 不在 op 集里）。
    if symmetry_ops is not None:
        forces = _symmetrize_forces(forces, config, positions, symmetry_ops)

    # 返回契约：``rho_grid`` 始终是总价密度（向后兼容），自旋通道另给 ``rho_spin``（ADR-0032 决策6）。
    rho_grid_total = rho_grid if nspin == 1 else rho_grid.sum(axis=-1)
    rho_spin = None if nspin == 1 else rho_grid
    total_moment = (
        0.0
        if nspin == 1
        else float(cell_volume_per_point * np.sum(rho_spin[..., 0] - rho_spin[..., 1]))
    )
    charge = float(cell_volume_per_point * np.sum(rho_grid_total))
    return _assemble_result(
        total_energy, free_energy, entropy, fermi_energy, energy_terms, forces, evals_all,
        occupations, kpoints, drho_history, energy_history, converged, charge, rho_grid_total,
        number_of_electrons, pws, config, nspin, single_k, rho_spin, total_moment,
        convergence_diagnostics,
    )
