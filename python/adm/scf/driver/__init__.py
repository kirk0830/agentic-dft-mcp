"""SCF 驱动（Python 参考流程，ADR-0017 step2/3；C++ 侧无全驱动，只热点核 + 原语，ADR-0036/0038/0039）。

改名声明的依据：ADR-0024 增补（2026-12-23 改名波次）——包 ``driver/``＋函数 ``run``，
clean break 无别名（旧名不留）；**数值语义零改**（F-SEAM 冻结的是数值/语义，不是名字）。

自由函数 + 独立局部量（ADR-0009/0015，无 god object）：scheme/partition/mapping 在参考实现里
退化为 :func:`adm.scf.planewave.enumerate_planewaves` 的输出；``vloc``/``vh``/``vxc``/``rho``/
``psi``/``evals``/``occ``/能量标量全部是循环内的局部量，显式传递。

结构（wave-4/05，ADR-0026 单一职责 / ADR-0027 禁则 1/2/4）：本模块 = **薄编排驱动**
:func:`run`（持有循环代际的局部值、管理 k 进程池生命周期、按序调用步骤函数）+ 一组**单职责
free function 步骤**（setup / 每迭代 / 收敛后三组）。步骤产物一律是**返回值**，不经对象成员或模块
全局承载跨迭代状态；数值步骤不校验、不打印、不分派——校验在 ``_validate_*`` / ``_check_*`` 边界，
verbose 打印在 ``_print_*`` I/O 边界，本征求解策略分派在 :func:`_solve_eigenvalues`
（``eigensolver`` 参数是 :class:`EigensolverStrategy` 枚举：**``MATRIX_FREE`` 为生产默认**
（ADR-0017 翻转，wave-4/06），``DENSE`` 保留作小 ng golden 与未来原子基路线）。

返回契约（wave-4/06 **有意变更**）：``evals`` 长度由 ``ng`` 变为 ``nband``（矩阵自由策略只给
最低 ``nband`` 个本征对，``nband`` 按 ADR-0025 决策 4 自动或显式指定）；能量 / 密度 / 力 /
电荷不变（小 ng 实测与稠密策略差 ~1e-10）。PW 生产路径**永不物化 ng×ng**（ADR-0023 铁门）。

ML 注入点 = 关键字参数（签名即契约，ADR-0009/0017 step3）：``calc_vhartree``、``calc_exc_vxc``、
``calc_kb``、``calc_rho``、``calc_occ_fermi_entropy``、``mix``、``diagonalize_kernel``、
``davidson_kernel`` 都可以换成
别的
callable（例如神经网络预测的 XC 势或密度），只要求保持数组契约。

范围：LDA-PZ / **ir-k + 密度对称化（``use_symmetry=True``，默认，ADR-0018）或完整
Monkhorst-Pack k 网格（``use_symmetry=False``）** / 闭壳层 / 模守恒 NC 赝势 /
单物种 / 可选 NLCC；解析力（Hellmann-Feynman，wave-2/15）在收敛后由
:func:`adm.scf.forces.calc_forces` 给出；应力不在这里算——它需要变胞后重跑本驱动，
见 :func:`adm.scf.stress.calc_stress`（有限差分应变导数，wave-2/16）；无 GGA。**k 并行**
（wave-2/19）：``n_workers > 1`` 时每个 k 的 H 装配 + 对角化用 ``multiprocessing`` 分发
（Linux fork；默认 ``n_workers = 1`` 完全串行，与既有基线逐位相同），其余流程（势矩阵、
密度 k-求和、占据/全局 μ、混合、收敛判据、力）仍在父进程串行。PW(G)/band 并行与 GPU 留后续卡。

k 点（wave-2/14，ADR-0008；wave-2/18 加对称约化；wave-26 S1 默认翻转）：输入
``kmesh = (n1, n2, n3)`` 展开成 ``nk = n1n2n3`` 个等权 k 点（``w_k = 1/nk``，
:func:`adm.scf.kpoints.enumerate_kpoints`，仅 ``use_symmetry=False``）。
``use_symmetry=True``（默认，ADR-0018）时改用 :func:`adm.scf.symmetry.calc_ir_kpoints` 的 **ir-k +
不等权重**（``Σ_k w_k = 1``，轨道大小 / 网格点数），每步把密度投回对称子空间
（:func:`adm.scf.symmetry.calc_symmetrized_rho_g`；修偶数网格的对称破缺；nspin=2 时磁化密度另走
:func:`adm.scf.symmetry.calc_symmetrized_magnetization_g`，逐 op Θ 符号），收敛后把力投到
不变子空间（:func:`adm.scf.symmetry.calc_symmetrized_forces`；ir-k 的 k 求和对矢量量不协变，
不投影会留假力，见该函数 docstring）。每个 k 有自己的
平面波球
``|G+k|²/2 ≤ cutoff``（:func:`adm.scf.planewave.enumerate_planewaves_at_k`，``ng`` 随 k 变），
但**势能矩阵与 k 无关**（``⟨G+k|V|G'+k⟩ = V(G−G')``），故每步只建一次再按各 k 的 G 差矢索引；
非局域 KB 的 β̃ 在 ``G+k`` 上取值（结构因子仍是 ``S(G−G')``）。占据由**全局唯一** Fermi 能定
（``Σ_k w_k Σ_n f_nk = N_e``），密度 ``ρ(r) = Σ_k w_k Σ_n f_nk|ψ_nk(r)|²``，能量各项按 ``w_k``
求和（``E_H``/``E_xc`` 用 k-求和后的总密度，``E_Ewald`` 是几何量、循环外一次）。``kmesh =
(1,1,1)`` 退化到单 Γ 点（``use_symmetry=False`` 时与引入 k 点前**逐位相同**；默认对称约化
也会对 Γ-only 做密度对称化与力投影，轨迹改变量级 ~2.6e-8 Ha，容差内物理等价）。

占据与自由能（wave-2/10）：``smearing_sigma > 0`` 时占据由
:func:`adm.scf.occupation.calc_occ_fermi_entropy` 给出**分数**占据（Fermi-Dirac / Gaussian，ADR-0008），
并组装 Mermin 有限温度泛函 ``F = E_total − σ·S``；**``F`` 是变分量**，故收敛判据里的能量变化用
``|ΔF|``，而返回的 ``energy`` 仍是内部能 ``E_total``（自洽处两者差 ``σ·S``）。``smearing_sigma =
0``（默认）退化为固定整数占据（每带 2 电子），与 wave-2/09 逐位一致——默认值保持不变是为了不动
既有基线数值；需要退化流形/金属式体系的稳健收敛时显式给 ``smearing_sigma``（本卡实测
0.02 Ha，见 docs/design/python-scf-flow.md §7）。

NLCC（wave-2/08）：``PP_NLCC`` 的体密度 ρ_c 经 :func:`calc_rho_from_core` 叠加成 ``ρ_core(G)``，
XC 泛函的输入改为 ``ρ_total = ρ_val + ρ_core``；**Hartree/Poisson 仍只用 ρ_val**（芯电荷的库仑
效应已吸收进赝势局域项），密度混合与收敛判据、电荷守恒也仍按 ρ_val。ρ_c **不归一化**
（``4π∫r²ρ_c dr`` 是有效部分芯设计值，见 docs/tasks/wave-0/09-report-nlcc-normalization.md）。

共线自旋（BL-spin-06a/06b，ADR-0032）：输入 ``nspin=2`` 时价密度是通道末轴 ``(npt, 2)``，两通道
**共享唯一** Fermi 能（固定总电子数，磁矩自洽涌现），每通道的整数占据是 ``degeneracy = 2/nspin``
（展宽时亦然，kernel 只此一处含简并）；Hartree / ``v_loc`` / KB 自旋无关，两通道的 ``H`` 只差
``v_xc^σ``，本征问题按 per-(k,spin) 独立求解。**磁矩自洽涌现**（06b）：初始磁矩按加权结构因子
播种破对称（``ρ_σ(G) ∝ Σ_a e^{-iG·R_a}(1 ± m_a/z_valence)/2``，复用 ``calc_rho_from_atomic``），
混合分**两路**——总价密度与磁矩 ``m = ρ_up − ρ_down`` 各用一个 α、各一套 Pulay 历史（mix kernel
零改），收敛残差取总密度与磁矩残差的较大者。ζ=0（无播种 / 全零播种）时起点按
``ρ_up = ρ_down = ρ_total/2`` 均分、磁矩恒 0，整条轨迹与 ``nspin=1`` 逐位退化。``nspin=2`` 开壳层
（``N_e`` 奇）需 ``smearing_sigma > 0``（共享 μ 的分数占据）；自旋解析力按驱动装配给出
（BL-spin-07：总价密度 + 通道平均 ``v_xc`` + 逐 k 拼接两通道 KB 带/占据，forces kernel 零改）、
``nspin=2`` 也可以走 ``use_symmetry=True``（ADR-0018 增补 D1–D11：磁群完整——非磁共线 ζ=0 退化到
全空间群＋Θ，磁序走 Shubnikov 磁群，ir-k 折叠逐 op θ、密度/磁化对称化与力投影 op 集换磁群）。返回契约是
**加法扩展**：``rho_grid`` 仍是总价密度，另给 ``rho_spin`` 与 ``total_moment``（``nspin=1``
分别为 ``None`` / 0）。

能量零点（wave-2/09）：局域势的长程 ``−Z/r`` 尾巴在 :func:`calc_vloc` 里解析扣除（小 ``G`` 分量
不再被截断振荡污染），``V_loc(G=0)`` 平均值保留进哈密顿量，离子-离子项由
:func:`adm.scf.ewald.calc_ewald_energy` 计入。三者缺一都会让总能含一个只依赖几何的常数。

力（wave-2/15）：收敛后按 Hellmann-Feynman 算 ``forces``（(natom, 3)，Hartree / Bohr），四项
局域 / KB / Ewald / NLCC 的公式与"为什么没有 Pulay 力"见 :mod:`adm.scf.forces`。平面波基与原子
位置无关，故位置导数只作用在哈密顿量上；自洽处的隐式项（波函数/密度弛豫）相消。

包结构（ADR-0028 文件级包化：本文件**只重导出**，不承载业务逻辑；每个子模块代码部分 ≤500 行，
各自单一关注点）。导入路径 ``adm.scf.driver``（公开面 ``from adm.scf import run``，深路径
``adm.scf.driver._xxx``；ADR-0024 增补 clean break，不留旧名别名）：

==========================  ==========================================================
:mod:`._setup`      setup 步骤（校验边界 / 平面波球 / k 点 / KB / Ewald / 初始 ρ / ρ_core）
:mod:`._kparallel`  k 并行进程池与 worker 入口（fork-COW 上下文收据、BLAS 线程钉 1）
:mod:`._dense`      稠密哈密顿量原语（``H = diag|G+k|²/2 + V + H_KB``）
:mod:`._eigensolve` 本征求解分派点（唯一分派处；策略 = :class:`EigensolverStrategy` 枚举；
                   自旋时 per-(k,spin) 外层通道循环，返回多一层自旋轴）
:mod:`._matrixfree` 矩阵自由策略（``hpsi`` + Rayleigh-Ritz + block Davidson；生产默认）
:mod:`._potential`  每迭代势装配（ρ(G) / v_H(G) / XC 实空间量 / 总势 V(G)；通道末轴自旋堆叠）
:mod:`._occupation` 占据数（固定整数 / 温度展宽）与"占据带前缀"取用口径
:mod:`._density`    密度 ``ρ(r) = Σ_k w_k Σ_n f_nk|ψ_nk|²``
:mod:`._energy`     三项 k-求和能量 + ``E_total`` / Mermin ``F`` 装配
:mod:`._convergence` 密度残差 / 收敛判据 / 混合
:mod:`._symmetry`   对称化（总密度/磁化密度投回对称子空间、力投到不变子空间）
:mod:`._forces`     收敛后的 Hellmann-Feynman 力
:mod:`._result`     返回 dict 装配
:mod:`._io`         verbose 打印（唯一 I/O 边界）
:mod:`._driver`     薄编排驱动 ``run``
==========================  ==========================================================

注入点（``calc_vhartree`` 等）与 ``calc_vloc`` / ``read_upf`` 由**使用它们的那一层**解析：
替换点请打在 :mod:`._driver` / 相应步骤子模块上（本包命名空间只是重导出，改它不生效）。
"""

from __future__ import annotations

from adm.io import read_upf

from ..density import calc_rho_from_atomic, calc_rho_from_core, calc_rho_from_wfc
from ..ewald import calc_ewald_energy
from ..forces import calc_forces
from ..input import prepare_input
from ..kb import calc_kb_operator
from ..kpoints import enumerate_kpoints
from ..linear_algebra import diagonalize
from ..mixing import mix_rho
from ..occupation import calc_occ_fermi_entropy
from ..planewave import (
    enumerate_planewaves,
    enumerate_planewaves_at_k,
    fft_g_to_grid,
    fft_grid_to_g,
)
from ..potential import calc_exc_vxc_lda_pz, calc_structure_factor, calc_vhartree, calc_vloc
from ..symmetry import (
    calc_ir_kpoints,
    calc_symmetrized_forces,
    calc_symmetrized_magnetization_g,
    calc_symmetrized_rho_g,
    calc_symmetry_ops,
)
from ._convergence import _calc_drho, _calc_spin_drho, _check_convergence, _mix_density
from ._dense import _calc_hamiltonian, _calc_potential_matrix, _solve_k_point_local
from ._density import (
    _assemble_band_wfc,
    _calc_rho_from_bands,
    _split_density_by_magnetization,
    _split_density_equally,
    _split_total_and_magnetization,
)
from ._driver import run
from ._eigensolve import EigensolverStrategy, _check_eigensolver, _solve_eigenvalues
from ._energy import (
    _calc_band_energy,
    _calc_energy_terms,
    _calc_kinetic_energy,
    _calc_nonlocal_energy,
)
from ._forces import _calc_hellmann_feynman_forces
from ._io import _print_iteration, _print_nlcc_disabled
from ._kparallel import (
    _check_n_workers,
    _close_k_pool,
    _k_worker_main,
    _limit_worker_blas_threads,
    _make_k_pool,
    _solve_k_point,
)
from ._matrixfree import (
    _calc_apply_h,
    _calc_initial_guess,
    _calc_rayleigh_ritz_once,
    _solve_k_point_matrixfree,
    _solve_matrixfree_all,
)
from ._occupation import (
    _calc_occupation,
    _calc_occupation_smearing,
    _channel_indices,
    _channel_view,
    _occupied_bands,
    _pad_spectra,
)
from ._potential import _assemble_potential, _calc_hartree_potential, _calc_xc_grids
from ._result import _assemble_result
from ._setup import (
    DEFAULT_NBAND_SMEARING_FACTOR,
    _calc_number_of_bands,
    _check_number_of_bands,
    _check_occupied_bands,
    _resolve_calc_exc_vxc,
    _resolve_calc_kb,
    _resolve_calc_rho,
    _setup_core_density,
    _setup_ewald,
    _setup_geometry,
    _setup_initial_rho,
    _setup_k_bases,
    _setup_kb_data,
    _setup_kpoints,
    _validate_pp_content,
    _validate_species_bag,
)
from ._symmetry import _symmetrize_density, _symmetrize_forces, _symmetrize_magnetization

# 公开名只有驱动本身；下面的 ``_`` 前缀重导出是**向后兼容**的旧模块命名空间
# （``adm.scf.driver.<步骤函数>``，测试按单职责步骤函数单测时用它，ADR-0027 禁则 6）。
__all__ = ["run"]
