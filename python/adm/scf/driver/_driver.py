"""SCF 薄编排驱动（ADR-0027 禁则 2/4）：持循环代际局部值、管 k 池生命周期、按序调步骤函数。

整体物理语义（k 点 / 占据 / NLCC / 能量零点 / 力的契约）见包文档 :mod:`adm.scf.driver`。
本文件只做编排：``setup`` → 每迭代〔势 → 本征 → 占据 → 密度 → 能量 → 收敛 → 混合〕→ 力 →
返回 dict。每步产物都是**返回值**，不经对象成员或模块全局承载跨迭代状态（ADR-0027 禁则 1/3）。

替换点解析规则 = "用在哪打在哪"：本文件解析 ``read_upf`` 与 setup 用的 ``calc_vloc``，
:mod:`._forces` 另解析它自己的 ``calc_vloc``；包 ``__init__.py`` 只是重导出，改它不生效。
"""

from __future__ import annotations

import multiprocessing
from collections.abc import Callable

import numpy as np

from adm.io import read_upf

from ..davidson import davidson
from ..ewald import calc_ewald_energy
from ..forces import calc_forces
from ..input import prepare_input
from ..linear_algebra import diagonalize
from ..mixing import mix_rho
from ..occupation import calc_occ_fermi_entropy
from ..potential import calc_vhartree, calc_vloc
from ._convergence import (
    _calc_drho_channels,
    _check_convergence,
    _check_watch_options,
    _early_stop_on_divergence,
    _evaluate_channel,
    _mix_density,
)
from ._density import (
    _calc_rho_from_bands,
    _split_density_by_magnetization,
    _split_density_equally,
    _split_total_and_magnetization,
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
from ._symmetry import _symmetrize_density, _symmetrize_forces, _symmetrize_magnetization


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
    """跑一次 SCF（默认对称约化 ``use_symmetry=True``：MP 网格折叠为 ir-k；``use_symmetry=False``
    是全 MP k 网格，``kmesh=[1,1,1]`` 两种都是 Γ-only），返回能量与收敛信息（全部 Hartree / Bohr）。

    XC 后端由输入 ``xc`` 选（BL-spin-08）：``"lda_pz"``（**默认**，LDA-PZ）或 ``"pbe"``
    （GGA-PBE，opt-in；libxc 求值 + 谱梯度/散度势，见 :mod:`adm.scf.potential`）。GGA 时 XC
    注入点额外收到 ``g_cart``/``grid_shape``（ADR-0032 决策4 的成对契约），能量/密度/力的装配
    与 LDA 同一套形状泛化表达式；赝势的泛函须与 ``xc`` 同族（LDA ↔ PBE 失配在 setup 拒绝）。

    自旋（ADR-0032，BL-spin-06a/06b）：输入 ``nspin=2`` 时走**共线自旋 SCF**——价密度是通道末轴的
    ``(npt, 2)``（``ρ_up`` / ``ρ_down``），两通道共享唯一 Fermi μ（固定总电子数，磁矩自洽涌现）；
    ``Hartree``/``v_loc``/``KB`` 自旋无关（ADR-0008），两通道的 ``H`` 只差 ``v_xc^σ``。
    初始磁矩 ``initial_magnetization``（每原子 μ_B）按**逐物种加权结构因子**播种破对称
    （``ρ_σ(G) ∝ Σ_κ Σ_{a∈κ} e^{-iG·R_a}(1 ± m_a/Z_κ(a))/2``，复用 :func:`calc_rho_from_atomic`）：
    无播种（``None`` 或全零）时起点是 ζ=0 对称解（``ρ_up = ρ_down = ρ_total/2``，逐位退化
    ``nspin=1`` 的轨迹）；非零播种则从偏离对称的密度出发，收敛到磁矩自洽的极小。
    混合分**两路**（ADR-0032 决策3）：总密度 ``ρ_total = ρ_up + ρ_down`` 用 ``mix_alpha``、
    磁矩 ``m = ρ_up − ρ_down`` 用 ``mix_alpha_spin``，各自一套 Pulay 历史（复用同一 mix kernel），
    混合后按 ``ρ_up = (ρ_total + m)/2`` 重组；``drho`` 判据取总密度残差与磁矩残差**较大者**
    （否则磁矩未收敛也会判绿）。``nspin=2`` + ``use_symmetry=True`` 走**磁群**路（ADR-0018 增补
    D1–D11，见 ``use_symmetry`` 参数说明）；解析力按自旋装配给出（BL-spin-07：总价密度 +
    通道平均 ``v_xc`` + 逐 k 拼接两通道 KB 带/占据）。
    ``nspin=1``（默认）的整条路径**逐位不变**（形状即分派，与引入自旋前同一表达式）。

    Args
        data: 原始输入 dict（Angstrom 输入，契约见 :mod:`adm.scf.input`）；内部按 RULES §5
            在边界换算到 Bohr。``kmesh`` 是完整 MP 网格尺寸；默认 ``use_symmetry=True`` 时
            对称约化为 ir-k（``use_symmetry=False`` 保留全网格）。自旋键 ``nspin``
            （∈ {1, 2}，缺省 1）与 ``initial_magnetization``（每原子 μ_B，标量广播；``nspin=2``
            时要求 ``|m_a| ≤ Z_κ(a)``）由输入层/本驱动校验（BL-spin-03/06b，MS-09）。
        max_iter: 最大 SCF 迭代数。
        tol_drho: 密度残差收敛阈值（``drho`` 定义见下）。
        tol_energy: 总能量变化收敛阈值（Hartree）。
        mix_method / mix_alpha / history_size: 密度混合方法与历史上限。
        mix_alpha_spin: 磁矩一路的混合系数（ADR-0032 决策3 的两 α）；``None``（默认）跟随
            ``mix_alpha``。只对 ``nspin=2`` 有意义：总密度与磁矩各自线性/Pulay 混合，
            ``m = 0``（ζ=0）时磁矩一路恒为 0，混合无损。
        osc_detect: 是否在混合外层做振荡检测 + DIIS 历史重启（ADR-0054 D1，默认启用）。
            对总密度与磁矩两路**独立**跟踪最近 ``osc_window`` 步的 log10(drho_channel) 最小二乘
            斜率；斜率 > ``osc_slope_thr`` 且该通道残差 > ``tol_drho`` 时清空该通道的 DIIS 历史，
            下一步退化为线性混合（α）后重新积累。可通过本选项关闭。
        osc_slope_thr: 振荡判定的斜率阈值（log10(drho) 量级/步；默认 ``0.01``，即窗口内残差
            每步增长约 2.3%% 以上才判振荡；由实现卡实测选定，保守到不触发当前所有通过轨迹）。
        osc_window: 斜率拟合的滑动窗口长度（默认 ``40``；长窗口把短瞬态噪声平均掉，只留持续增长）。
        stall_detect: 是否启用停滞/发散早停（ADR-0054 D2，默认启用）。任一通道斜率 >
            ``stall_slope_thr`` 连续 ``stall_steps`` 步，或某通道 drho >
            ``divergence_factor × 该通道首步 drho`` 时提前终止，``converged=False`` 并在
            ``convergence_diagnostics["early_stop"]`` 给出诊断。**零起点通道**
            （首步残差 ≤ ``tol_drho``，如 ζ=0 磁矩通道 m≡0 起步）不参与该 ratio（ADR-0082 D13）。
        stall_slope_thr: 停滞判定的斜率阈值（默认 ``0.01``，与振荡阈值同级）。
        stall_steps: 连续满足停滞条件的窗口评估次数（默认 ``10``；给重启留出修复时间）。
        divergence_factor: 发散早停倍数（相对该通道首步 drho；默认 ``10.0``，``0`` = 关闭；
            首步残差 ≤ ``tol_drho`` 的零起点通道不参与该 ratio）。
        use_nlcc: 赝势带 ``PP_NLCC`` 时是否把芯密度叠加进 XC 的输入密度（``ρ_total``）。赝势无
            NLCC 段（``core_correction=F`` / ONCV 样本）时该项无效，``ρ_total = ρ_val``。
            无论开关，ρ_c 都**不进** Hartree、也不进混合与收敛判据。
        smearing_sigma: 温度展宽 ``σ = k_B T``（Hartree）。``0``（默认）= 关：固定整数占据
            （闭壳层每带 2 电子，每个 k 的每个占据带 2 电子），行为与 wave-2/09 逐位一致；
            ``> 0`` = 开：占据变为分数（:func:`calc_occ_fermi_entropy`，Fermi 能跨全部 k 统一），
            能量组装改按 Mermin 自由能 `F = E − σ·S`（ADR-0008 的收敛方案）。wave-2/10 实测
            ``0.02 Ha`` 让 Si Γ-only 自洽收敛。
        smearing_method: ``"fermi-dirac"`` 或 ``"gaussian"``（公式见 :mod:`adm.scf.occupation`）。
        use_symmetry: 是否走**对称约化**路径（ADR-0018，修订 ADR-0008 的"不做对称约化"）。
            ``True``（默认，wave-26 S1 翻转）= 用 :func:`adm.scf.symmetry.calc_ir_kpoints`
            折叠出 ir-k + 权重（k 数大降，
            金刚石 3×3×3 是 27 → 4），并在每步把密度投回空间群对称子空间
            （:func:`adm.scf.symmetry.calc_symmetrized_rho_g`），收敛后把力投到空间群的
            **不变子空间**（:func:`adm.scf.symmetry.calc_symmetrized_forces`）。
            ``False`` = 完整 MP 网格、无密度对称化（wave-2/03~17 的旧基线，需显式对照时用）。
            **两件事分工不同**：密度对称化让自洽解与能量/局域类力项变对称（偶数网格的
            2×2×2 残力来源里，局域/NLCC/Ewald 三项都靠这一步），但**非局域力的 k 求和不协变**
            （``F(R^{-T}k) = M_R F(k)``，"代表点 × 轨道大小"丢掉了轨道内的群平均，理想位会出
            3.5 eV/Å 的假力），那一步只能靠力投影修掉——投影后理想位严格为 0。代价是每步多
            两次 FFT。**``nspin=2`` 同路**（ADR-0018 增补 D1–D11，磁群完整）：op 集由种子磁矩
            探测（非零 ⇒ Shubnikov 磁群、逐 op θ；全零 ⇒ 非磁全空间群 + Θ 恒在），总密度按
            :func:`adm.scf.symmetry.calc_symmetrized_rho_g`、磁化密度按
            :func:`adm.scf.symmetry.calc_symmetrized_magnetization_g`（(−1)^θ 符号）对称化，
            ζ=0 时 m ≡ 0 退化到 nspin=1 的同一结果。
        symprec: 只用于 ``use_symmetry=True``（默认）：spglib 的空间群探测容差，**单位同内部长度**
            （Bohr；1e-5 Bohr 比 spglib 默认的 1e-5 Å 更严，理想结构远在容差内）。
        n_workers: k 并行的 worker 数（wave-2/19）。``1``（默认）= 当前进程串行跑 k 循环，
            行为与引入并行前**逐位相同**；``> 1`` = 用 ``multiprocessing`` 把每个 k 的
            "装配 H + 对角化"分发到子进程，实际 worker 数取 ``min(n_workers, nk, cpu_count)``。
            仅 per-k 的 H 装配与对角化并行，其余（势矩阵每步一次、密度 k-求和、占据/全局 μ、
            混合、收敛判据）仍在父进程串行——那是必须按 k 顺序累加的全局量。Linux 用 fork，
            子进程 COW 继承 k 球 / KB 矩阵 / 几何，不 pickle 大数组；无 fork 的平台退回 spawn。
            并行与串行给出**逐位相同**的结果（同一个 :func:`_calc_hamiltonian` + 确定性的
            ``eigh``，k 求和顺序也不变），故它只是提速开关，不是数值方案切换。
            **只对 ``DENSE`` 策略有意义**：``MATRIX_FREE``（默认）本卡不做 k 并行协调
            （wave-4/07），传 ``> 1`` 也不建池（矩阵自由路径已比稠密 ``eigh`` 快，且进程池是稠密
            路径的 H 装配设施）。
        verbose: 每步打印 ``iter`` / ``drho`` / ``energy`` / ``free_energy``。
        eigensolver: 本征求解策略（:class:`adm.scf.driver._eigensolve.EigensolverStrategy`）：
            ``MATRIX_FREE``（**默认**，ADR-0017 翻转，PW 生产路径）= ``hpsi`` + Rayleigh-Ritz +
            block Davidson，**永不物化 ng×ng**（ADR-0023）；``DENSE`` = 装配 ``ng×ng`` ``H`` 后
            全谱对角化（``diagonalize_kernel``），只作小 ng golden 与未来原子基路线。
            **返回契约随策略变**（有意变更）：``evals`` / ``occupation``（``σ > 0``）长度由
            ``ng`` 变为 ``nband``（``MATRIX_FREE`` 只给最低 ``nband`` 个本征对）；
            能量 / 密度 / 力 / 电荷在浮点舍入内不变（实测小 ng 与 ``DENSE`` 差 ~1e-10）。
            非枚举成员立即 ``ValueError``（ADR-0027 禁则 5：拼错不得静默落默认）。
        nband: 每 k 请求的能带数（只对 ``MATRIX_FREE`` 生效；``DENSE`` 给全谱，忽略此项）。
            ``None``（默认）= 自动策略（ADR-0025 决策 4，见 ``nband_smearing_factor``）。
        nband_smearing_factor: 自动策略在 ``smearing_sigma > 0`` 时的展宽余量倍数
            （``nband = ceil(factor·N_e/2)``，默认 1.4，QE-like）。展宽尾越重（σ 大 / 体系小）
            越需要余量：带数不足会让被截掉的占据尾丢失电子，``charge`` 不再精确等于 ``N_e``
            （驱动侧的带数只决定谱的范围，电荷精确性仍由占据 kernel 的求根保证）。
        calc_vhartree / calc_exc_vxc / calc_kb / calc_rho / calc_ewald /
            calc_occ_fermi_entropy / mix / diagonalize_kernel / davidson_kernel / calc_forces:
            **ML 注入点**与测试替换点（callable，契约见各 kernel docstring）。``calc_kb`` 与
            ``calc_rho`` 现在**逐 k 调用**（``calc_kb`` 收到该 k 的 ``G+k``，``calc_rho`` 收到
            该 k 的波函数），k 权重与 k 求和留在驱动里，注入点的签名不变。``calc_kb``、
            ``calc_exc_vxc`` 与 ``calc_rho`` 的**缺省值按 nspin / 策略解析**（``None`` = 默认
            kernel）：``calc_kb`` → ``DENSE`` 用 :func:`adm.scf.kb.calc_kb_operator`（收
            ``volume``，返回 ``ng×ng``），``MATRIX_FREE`` 用
            :func:`adm.scf.hamiltonian.calc_kb_factorization`（不收 ``volume``，返回 ``(P, C)``）；
            ``calc_exc_vxc`` → 缺省值按 ``xc`` × ``nspin`` 二维解析（``None`` = 默认 kernel）：
            ``xc="lda_pz"`` 时 ``nspin=1`` 用非极化 ``calc_exc_vxc_lda_pz``（``(npt,) →
            (exc, vxc)``）、``nspin=2`` 用极性 ``calc_exc_vxc_lda_spin``（``(npt,nspin) →
            (exc, vxc(npt,nspin))``，ADR-0032 决策4）；``xc="pbe"`` 时同形分派到
            ``calc_exc_vxc_gga_libxc`` / ``calc_exc_vxc_gga_spin_libxc``（各多收 ``g_cart`` /
            ``grid_shape`` 两个关键字，由驱动按 ``xc`` 成对转发，BL-spin-08）；``calc_rho`` →
            ``nspin=1`` 用 ``calc_rho_from_wfc``、``nspin=2`` 用
            ``calc_rho_from_wfc_spin``（``(nspin,nbands,npt) → (npt,nspin)``）。显式传入的 callable
            原样使用，签名须匹配当前策略/自旋通道数/XC 参数形状。``davidson_kernel`` 是矩阵自由策略的
            ``apply_h → (evals, psi, hpsi, niter, converged)`` 注入点（契约见
            :func:`adm.scf.davidson.davidson`）。
            ``calc_occ_fermi_entropy`` 每步调用一次，收到
            **规整张量**（ADR-0025）：本征值 ``(nspin, nk, nbands)``（各 k 不同 ``ng`` 已 pad 到最大
            ``ng``，无效位填 ``nan``）、``nspin``、``kweights``、以及标出真实本征值的 ``valid_bands``
            掩码；返回的占据与谱同形、未乘 k 权重（驱动按 ``ng`` 切回每 k 一维数组再乘 ``w_k``）。
            ``calc_forces`` 在收敛
            后调用一次（契约见 :func:`adm.scf.forces.calc_forces`：19 个独立数组位置参数 +
            keyword-only ``species_index``，返回 (natom, 3) Hartree / Bohr）；``nspin=2`` 时同样
            调用（BL-spin-07 的自旋装配：喂总价密度、通道平均 ``v_xc``、逐 k 拼接两通道带/占据，
            见 :mod:`._forces`）。

    Returns
        dict：

        - ``energy``：总电子能（Hartree）``T_s + E_e-ion + E_H + E_xc + E_nl + E_Ewald``，
          占据为分数时它就是有限温度下的内部能 ``E_total = F + σ·S``。各项对 k 加权
          （``T_s`` / ``E_e-ion`` 的差矢部分 / ``E_nl`` 按 ``Σ_k w_k`` 求和；``E_H`` / ``E_xc``
          用 k-求和后的总密度；``E_Ewald`` 只依赖几何）。
          离子-离子 Ewald 能与局域势 ``G = 0`` 平均值配对计入，故**不含**依赖几何的任意常数
          （见 docs/design/python-scf-flow.md §6）。
        - ``free_energy``：``F = E_total − σ·S``（Mermin 变分量；``σ = 0`` 时等于 ``energy``）。
        - ``entropy``：电子熵 ``S``（自然对数单位；``σ = 0`` 时为 0）。
        - ``fermi_energy``：Fermi 能 ``μ``（Hartree，跨全部 k 统一）；``σ = 0``（无展宽）时为
          ``None``。
        - ``energy_terms``：``kinetic`` / ``vloc``（含 ``G=0`` 项）/ ``hartree`` / ``xc`` /
          ``nonlocal`` / ``ewald`` / ``band``（``band`` = Σf·ε，含 ``V_loc(G=0)·N_e``，仅作交叉
          核对，不进 ``energy``）；``rho_vxc`` = ∫ρ_val·v_xc dr，用于核对恒等式
          ``E = Σf·ε - E_H - ∫ρ_val·v_xc + E_xc + E_Ewald``（仅在自洽处成立，k 加权后同样成立）。
          ``xc`` 是 ``∫ρ_total·ε_xc(ρ_total)dr``（NLCC 开时 ρ_total ≠ ρ_val）。
        - ``evals``：本征值（Hartree）。长度 = 该策略给出的谱——``MATRIX_FREE``（默认）是
          **最低 ``nband`` 个**（球内本征求解只求占据带及其展宽余量，ADR-0023/0025），
          ``DENSE`` 是全部平面波（``ng``，golden）。``nk == 1``（Γ）时是 (nband,) 数组；
          多 k 时是**每 k 一个数组**的 list（各 k 的 ``nband`` 相同，稠密下各 k 的 ``ng`` 可不同）。
          ``occupation``：占据数——无展宽时只有占据带前缀（``[2, 2, ...]``，长度 = 占据带数），
          展宽时为**该 k 谱上**的分数占据（长度 = 该 k 的 ``evals`` 长度）；``nk == 1`` 时是一维
          数组，多 k 时是每 k 一个数组（``Σ_k w_k Σ_n occupation_nk = n_electrons``）。
          ``nspin=2`` 时两者多一层自旋轴（``[ispin]``，通道末值语义同 :mod:`._result`）：
          单 k 是逐通道一维数组的列表，多 k 是 ``[ispin][ik]``。
        - ``kpoints``：k 点枚举结果。``use_symmetry=True``（默认）时是
          :func:`adm.scf.symmetry.calc_ir_kpoints` 的输出（``nk`` 是 **ir-k 数**，另有
          ``nk_full`` / ``orbit_sizes`` / ``mapping`` / ``n_ops_used``，权重 ``Σ w = 1``）；
          ``use_symmetry=False`` 时是 :func:`enumerate_kpoints` 的输出（``kmesh`` / ``nk`` /
          ``k_fractional`` / ``k_cart`` / ``weights``）。``nk == 1`` 时 ``evals`` / ``occupation``
          仍是一维数组（Γ-only 契约不变）。
        - ``forces``：(natom, 3) Hartree / Bohr，``F_a = −∂E/∂R_a``（Hellmann-Feynman 四项之和，
          见 :mod:`adm.scf.forces`）。只在自洽处有意义：``converged = False`` 时它只是最后一轮
          的显式位置导数（缺隐式项相消）。σ > 0 时它对应 Mermin 自由能 ``F`` 的导数（AIMD 用的力）。
          ``use_symmetry=True``（默认）时它已投到空间群的不变子空间（``calc_symmetrized_forces``）：
          这是 ir-k 路径的**必需组成部分**（否则非局域力的 k 求和口径不协变），投影后满足
          ``M_g^T F_{g(a)} = F_a``，理想位严格为 0。``nspin=2`` 时按自旋装配给出同一形状
          （BL-spin-07）：局域/Ewald 项自旋无关（喂总价密度）、``v_xc`` 只进 NLCC 芯力取通道
          平均 ``(v↑+v↓)/2``、KB 力逐 k 拼接两通道带/占据（占据含 ``degeneracy``，自动 ``Σ_σ``）。
        - ``rho_grid``：(npt,) 收敛的**价**密度网格（Bohr⁻³，``use_symmetry=True`` 默认时已对称化），
          ``Σ_r ρ·Ω/npt = n_electrons``。``E_H``/``E_xc`` 由它的 G 空间表示给出，故对照两条路径
          的"密度是否同一个"直接比它即可（wave-2/18 的 ir-vs-full-grid 验收）。``nspin=2`` 时它
          仍是**总价密度** ``ρ_up + ρ_down``（向后兼容，ase/stress 透传不感知）。
        - ``rho_spin``：``nspin=2`` 时是通道末轴的 ``(npt, nspin)`` 价密度（``[..., 0] = ρ_up``、
          ``[..., 1] = ρ_down``，ADR-0032 决策2）；``nspin=1`` 时是 ``None``（无自旋分量）。
        - ``total_moment``：总磁矩 ``∫(ρ_up − ρ_down)dr``（单位 μ_B，``Ω/npt`` 体积权重）；
          ``nspin=1`` 时恒为 ``0.0``。它由自洽解涌现（播种只给起点）：无播种时约为 0，
          有非零播种且自洽解磁性时停在那个极小（如单 H 原子 ≈ 1 μ_B）。
        - ``drho_history``：逐迭代的收敛残差；``nspin=2`` 时是总密度残差与磁矩残差
          （同一体积/电子数归一）的**较大者**（磁矩未收敛不得判绿）。
        - ``convergence_diagnostics``：收敛诊断子 dict（ADR-0054 D2）：``drho_rho_history``
          （总密度残差逐迭代轨迹）、``drho_m_history``（磁矩残差轨迹；``nspin=1`` 为 ``None``）、
          ``restarts``（DIIS 历史重启事件列表：``iteration``/``channel``/``slope``）、
          ``early_stop``（停滞/发散早停诊断；未触发为 ``None``）、``params``（实际生效参数）。
        - ``energy_history``：逐迭代内部能 ``E``。
        - ``n_iterations`` / ``converged`` / ``charge``（∫ρdr，应等于价电子数）。
        - ``pws``：**Γ 球**与 FFT 网格的枚举结果（网格与 k 无关；各 k 的球见 ``kpoints`` 与
          内部 ``enumerate_planewaves_at_k``）；``config``：归一化后的输入。

    Raises
        ValueError: 输入不自洽（赝势缺 PP_LOCAL/PP_DIJ、元素与原子符号不符、赝势泛函与 ``xc``
            不同族、闭壳层电子数、``kmesh`` 非法、某个 k 的平面波数少于占据带数、``nspin=2``
            的 ``|m_a| > Z_κ(a)``、``nspin=2`` + ``σ = 0`` 的奇数电子数）。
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
            if nspin == 1:
                rho_total_grid_in = rho_grid
                moment_grid_in = None
            else:
                rho_total_grid_in, moment_grid_in = _split_total_and_magnetization(rho_grid)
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
            if nspin == 1:
                rho_new_total, moment_grid_new = rho_new_grid, None
            else:
                rho_new_total, moment_grid_new = _split_total_and_magnetization(rho_new_grid)
            if symmetry_ops is not None:
                rho_new_total = _symmetrize_density(
                    rho_new_total, symmetry_ops, pws["integer_triples"], grid_shape
                )
                if nspin == 2:
                    moment_grid_new = _symmetrize_magnetization(
                        moment_grid_new, symmetry_ops, pws["integer_triples"], grid_shape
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
            difference_spin = None
            if nspin == 2:
                difference_spin = moment_grid_new - moment_grid_in
            drho_rho, drho_moment = _calc_drho_channels(
                difference, difference_spin, cell_volume_per_point, number_of_electrons
            )
            drho = drho_rho if drho_moment is None else max(drho_rho, drho_moment)
            drho_history.append(drho)
            energy_history.append(total_energy)
            convergence_diagnostics["drho_rho_history"].append(drho_rho)
            if drho_moment is not None:
                convergence_diagnostics["drho_m_history"].append(drho_moment)
            if drho_rho_initial is None:
                drho_rho_initial = drho_rho
                drho_m_initial = drho_moment
            if verbose:
                _print_iteration(iteration, drho, total_energy, free_energy, entropy)

            converged = _check_convergence(drho, free_energy, previous_energy, tol_drho, tol_energy)
            previous_energy = free_energy
            if converged:
                break
            if osc_detect or stall_detect:
                early_stop = _early_stop_on_divergence(
                    iteration, drho_rho, drho_moment, drho_rho_initial, drho_m_initial,
                    divergence_factor, tol_drho,
                )
                if early_stop is not None:
                    convergence_diagnostics["early_stop"] = early_stop
                    break
            if osc_detect or stall_detect:
                rho_slope_window, rho_stall_count, osc_slope, stall_slope = _evaluate_channel(
                    drho_rho, rho_slope_window, rho_stall_count, tol_drho=tol_drho,
                    osc_slope_thr=osc_slope_thr, osc_window=osc_window,
                    stall_slope_thr=stall_slope_thr, stall_steps=stall_steps,
                    floor=RESIDUAL_LOG_FLOOR,
                )
                if osc_slope is not None and osc_detect:
                    history = []
                    rho_slope_window = []
                    rho_stall_count = 0
                    convergence_diagnostics["restarts"].append(
                        {"iteration": iteration, "channel": "rho", "slope": osc_slope}
                    )
                if stall_slope is not None and stall_detect:
                    convergence_diagnostics["early_stop"] = {
                        "reason": "stall", "channel": "rho", "iteration": iteration,
                        "slope": stall_slope,
                    }
                    break
                if nspin == 2 and drho_moment is not None:
                    moment_slope_window, moment_stall_count, osc_slope, stall_slope = (
                        _evaluate_channel(
                            drho_moment, moment_slope_window, moment_stall_count,
                            tol_drho=tol_drho, osc_slope_thr=osc_slope_thr,
                            osc_window=osc_window, stall_slope_thr=stall_slope_thr,
                            stall_steps=stall_steps, floor=RESIDUAL_LOG_FLOOR,
                        )
                    )
                    if osc_slope is not None and osc_detect:
                        history_spin = []
                        moment_slope_window = []
                        moment_stall_count = 0
                        convergence_diagnostics["restarts"].append(
                            {"iteration": iteration, "channel": "m", "slope": osc_slope}
                        )
                    if stall_slope is not None and stall_detect:
                        convergence_diagnostics["early_stop"] = {
                            "reason": "stall", "channel": "m", "iteration": iteration,
                            "slope": stall_slope,
                        }
                        break
            # 混合走**两路**（ADR-0032 决策3）：总密度用 mix_alpha、磁矩用 mix_alpha_spin，各一套
            # 历史（复用现有 mix kernel 零改——每路都只收 (npt,) 向量），混合后按 (ρ_total, m)
            # 重组回 (npt, nspin)。ζ=0 时 m ≡ 0，磁矩一路恒 0、重组逐位退化均分。
            rho_grid, history = _mix_density(
                rho_new_total, rho_total_grid_in, difference, history, mix_method, mix_alpha,
                history_size, mix,
            )
            if nspin == 2:
                alpha_spin = mix_alpha if mix_alpha_spin is None else mix_alpha_spin
                moment_grid, history_spin = _mix_density(
                    moment_grid_new, moment_grid_in, difference_spin, history_spin, mix_method,
                    alpha_spin, history_size, mix,
                )
                rho_grid = _split_density_by_magnetization(rho_grid, moment_grid, nspin)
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
