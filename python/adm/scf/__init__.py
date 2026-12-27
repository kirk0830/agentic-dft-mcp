"""adm.scf —— SCF 参考流程（numpy kernels，ADR-0017 step2/3 Python-first）。

与 C++ 侧语义目录 ``src/scf`` 对应（ADR-0014 语义子模块映射）。这里的一切都是**参考实现**：
直白 numpy、单进程、无 CUDA，用于跑通整条流程并为后续 C++ kernels 提供对照；不是性能路径。

    from adm.scf import run
    result = run({"cell": ..., "atoms": ..., "kmesh": [1, 1, 1],
                      "cutoff": 8.0, "xc": "lda_pz", "pp_path": "tests/data/Si.pz-n-nc.UPF"})

``kmesh`` 是**完整 Monkhorst-Pack 网格**尺寸（无对称性约化，ADR-0008）：``[1, 1, 1]`` 是
Γ-only（与引入 k 点前逐位相同），``[2, 2, 2]`` 展开成 8 个等权 k 点。

kernel 清单（全部 free function，独立数组参数，可单独测试或整体替换）：

======================  ==========================================================
:func:`enumerate_planewaves`   Γ 点平面波球 + FFT 网格
:func:`enumerate_planewaves_at_k`  给定 k 的平面波球（|G+k|²/2 ≤ cutoff）
:func:`enumerate_kpoints`     完整 Monkhorst-Pack 网格（无对称性约化）+ 权重
:func:`fft_grid_to_g` / :func:`fft_g_to_grid`  实↔倒空间（归一化约定见模块文档）
:func:`calc_kinetic`          动能算符（G 表象对角 |G|²/2，Hartree）
:func:`calc_vhartree`         Hartree 势 4πρ/G²（G=0 中和）
:func:`calc_hartree_energy`   Hartree 二次型 E_H = ½Ω·Re⟨ρ(G),vh(G)⟩（唯一实现）
:func:`calc_density_residual_energy`  密度残差能量 dr2 = E_H[Δρ]（session/run 共享公式核）
:func:`calc_exc_vxc_lda_pz`   LDA-PZ 的 ε_xc 与 v_xc（解析）
:func:`calc_exc_vxc_lda_libxc` 同一 LDA 场的 libxc 7.2.1 来源（ctypes，接入管线验证）
:func:`calc_exc_vxc_lda_spin` 共线自旋极化 LDA 场（nspin 通道末轴，上下势不同；BL-spin-01）
:func:`calc_exc_vxc_gga_libxc` GGA PBE 场：libxc 求值 + 谱梯度/散度势（BL-gga-02）
:func:`calc_exc_vxc_gga_spin_libxc` 共线自旋极化 GGA PBE 场（每自旋梯度 + 交叉通量散度，BL-spin-02）
:func:`calc_grid_gradient` / :func:`calc_grid_divergence` 谱求导（iG·FFT，∇ρ 与 ∇·A）
:func:`calc_vloc`             UPF 局域势（长尾解析扣除 + G=0，× 结构因子）
:func:`calc_ewald_energy`     离子-离子 Ewald 能（四项配对，α 无关）
:func:`calc_kb_operator`      Kleinman-Bylander 非局域算符（DIJ + r×β 的 FT）
:func:`calc_real_spherical_harmonic`  一般 l 实球谐（ADR-0052 D2 convention）
:func:`calc_pwproj`  通用 ⟨G｜f⟩ 投影系数（列序 (l,ζ,m,atom)）
:func:`hpsi`                  哈密顿量作用 Hψ（矩阵自由：动能 + 局域势 + KB，numpy）
:func:`calc_rho_from_wfc`     从波函数累积密度
:func:`calc_rho_from_wfc_spin` 自旋分辨价电子密度（通道末轴 (npt,nspin)；BL-spin-04）
:func:`calc_rho_from_atomic`  原子赝密度叠加的初始猜测
:func:`calc_rho_from_core`    NLCC 芯密度叠加（ρ_core(G)，只进 XC）
:func:`calc_occ_fermi_entropy`  温度展宽的分数占据 + Fermi 能 + 电子熵（可 k 加权）
:func:`calc_symmetry_ops`    空间群操作（spglib 探测；符号/分数坐标约定见模块文档）
:func:`calc_ir_kpoints`      完整 MP 网格 → 不可约 k（ir-k）+ 权重（Σw = 1）
:func:`calc_symmetrized_rho_g`  倒空间密度对称化（含非简并平移相位）
:func:`calc_symmetrized_magnetization_g`  磁化密度的磁群对称化（逐 op (−1)^θ 符号）
:func:`calc_symmetrized_forces`  力的空间群投影（ir-k 路径必需，见模块文档）
:func:`calc_force_local`      局域赝势力（结构因子相位导数）
:func:`calc_force_nonlocal`   KB 非局域力（逐原子投影子的位置导数）
:func:`calc_force_ewald`      离子-离子 Ewald 力（实+倒空间，自能/背景不求导）
:func:`calc_force_nlcc`       NLCC 芯密度力（ρ_core 刚性随原子移动）
:func:`calc_forces`           四项力之和（run 的注入点）
:func:`calc_stress`           有限差分应变导数应力（12 次 run，Ha/Bohr³）
:func:`calc_strained_geometry`  应变变形后的晶胞与原子坐标
:func:`calc_strain_tensor`    分量 → 对称应变张量
:func:`mix_rho`               密度混合（linear / 简单 Pulay）
:func:`diagonalize`           广义本征原语（numpy eigh）
:func:`rayleigh_ritz`         Rayleigh-Ritz 子空间对角化（hcc/scc + 广义本征 + vccᵀ 旋转）
:func:`davidson`              block Davidson 迭代本征求解（不正交广义/增量扩增/Teter 预条件）
:func:`teter_preconditioner`  Teter 对角预条件因子 P(x)（x = kinetic，Hartree）
:func:`get_davidson_conv_thr` Davidson 收敛阈自适应调度（无状态纯函数，QE ethr 律，Hartree）
:func:`run`                   SCF 驱动（ML 注入点 = 关键字参数；全 MP k 网格）
:class:`EigensolverStrategy`  本征求解策略枚举（``MATRIX_FREE`` 生产默认 / ``DENSE`` golden）
======================  ==========================================================
"""

from .bessel import calc_spherical_bessel
from .pwproj import calc_pwproj
from .density import (
    calc_rho_from_atomic,
    calc_rho_from_core,
    calc_rho_from_wfc,
    calc_rho_from_wfc_spin,
)
from .ewald import calc_ewald_energy
from .forces import (
    calc_force_ewald,
    calc_force_local,
    calc_force_nlcc,
    calc_force_nonlocal,
    calc_forces,
)
from .input import BOHR_PER_ANGSTROM, HARTREE_TO_EV, prepare_input, read_input
from .hamiltonian import (
    calc_kb_factorization,
    hpsi,
    hpsi_kb,
    hpsi_kb_blocks,
    hpsi_kinetic,
    hpsi_potential,
    hpsi_vloc_vh_vxc,
)
from .kpoints import enumerate_kpoints
from .linear_algebra import diagonalize
from .davidson import davidson, teter_preconditioner
from .schedule import get_davidson_conv_thr
from .rayleigh_ritz import rayleigh_ritz
from .stress import calc_strain_tensor, calc_strained_geometry, calc_stress
from .mixing import mix_linear, mix_pulay, mix_rho
from .occupation import calc_occ_fermi_entropy
from .kb import calc_kb_operator
from .planewave import (
    calc_grid_divergence,
    calc_grid_gradient,
    calc_kinetic,
    enumerate_planewaves,
    enumerate_planewaves_at_k,
    fft_g_to_grid,
    fft_grid_to_g,
)
from .potential import (
    calc_exc_vxc_gga_libxc,
    calc_exc_vxc_gga_spin_libxc,
    calc_exc_vxc_lda_libxc,
    calc_exc_vxc_lda_pz,
    calc_exc_vxc_lda_spin,
    calc_structure_factor,
    calc_vhartree,
    calc_vloc,
)
from .residual_energy import calc_density_residual_energy, calc_hartree_energy
from .driver import EigensolverStrategy, run
from .spherical_harmonic import calc_real_spherical_harmonic
from .symmetry import (
    calc_ir_kpoints,
    calc_symmetrized_forces,
    calc_symmetrized_magnetization_g,
    calc_symmetrized_rho_g,
    calc_symmetry_ops,
)
from .g_series import eval_g_field_on_points  # noqa: E402
from .vloc_sr_points import eval_vloc_sr_on_points  # noqa: E402

__all__ = [
    "BOHR_PER_ANGSTROM",
    "EigensolverStrategy",
    "HARTREE_TO_EV",
    "calc_exc_vxc_gga_libxc",
    "calc_exc_vxc_gga_spin_libxc",
    "calc_exc_vxc_lda_libxc",
    "calc_exc_vxc_lda_pz",
    "calc_exc_vxc_lda_spin",
    "calc_density_residual_energy",
    "calc_ewald_energy",
    "calc_force_ewald",
    "calc_force_local",
    "calc_force_nlcc",
    "calc_force_nonlocal",
    "calc_forces",
    "calc_pwproj",
    "calc_ir_kpoints",
    "calc_kb_factorization",
    "calc_kb_operator",
    "calc_grid_divergence",
    "calc_grid_gradient",
    "calc_hartree_energy",
    "calc_kinetic",
    "calc_occ_fermi_entropy",
    "calc_real_spherical_harmonic",
    "calc_rho_from_atomic",
    "calc_rho_from_core",
    "calc_rho_from_wfc",
    "calc_rho_from_wfc_spin",
    "calc_spherical_bessel",
    "calc_strain_tensor",
    "calc_strained_geometry",
    "calc_stress",
    "calc_structure_factor",
    "calc_symmetrized_forces",
    "calc_symmetrized_magnetization_g",
    "calc_symmetrized_rho_g",
    "calc_symmetry_ops",
    "calc_vhartree",
    "calc_vloc",
    "davidson",
    "diagonalize",
    "enumerate_kpoints",
    "enumerate_planewaves",
    "enumerate_planewaves_at_k",
    "eval_g_field_on_points",
    "eval_vloc_sr_on_points",
    "fft_g_to_grid",
    "fft_grid_to_g",
    "get_davidson_conv_thr",
    "hpsi",
    "hpsi_kb",
    "hpsi_kb_blocks",
    "hpsi_kinetic",
    "hpsi_potential",
    "hpsi_vloc_vh_vxc",
    "mix_linear",
    "mix_pulay",
    "mix_rho",
    "prepare_input",
    "rayleigh_ritz",
    "read_input",
    "run",
    "teter_preconditioner",
]
