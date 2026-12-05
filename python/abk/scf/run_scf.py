"""SCF 驱动（Python 参考流程，ADR-0017 step2/3；C++ ``run_scf`` 为 ADR-0015 的 end state）。

自由函数 + 独立局部量（ADR-0009/0015，无 god object）：scheme/partition/mapping 在参考实现里
退化为 :func:`abk.scf.planewave.enumerate_planewaves` 的输出；``vloc``/``vh``/``vxc``/``rho``/
``psi``/``evals``/``occ``/能量标量全部是循环内的局部量，显式传递。

结构（wave-4/05，ADR-0026 单一职责 / ADR-0027 禁则 1/2/4）：本模块 = **薄编排驱动**
:func:`run_scf`（持有循环代际的局部值、管理 k 进程池生命周期、按序调用步骤函数）+ 一组**单职责
free function 步骤**（setup / 每迭代 / 收敛后三组）。步骤产物一律是**返回值**，不经对象成员或模块
全局承载跨迭代状态；数值步骤不校验、不打印、不分派——校验在 ``_validate_*`` / ``_check_*`` 边界，
verbose 打印在 ``_print_*`` I/O 边界，本征求解策略分派在 :func:`_solve_eigenvalues`
（默认稠密策略；矩阵自由策略在 wave-4/06 以同契约实现接入，驱动不改）。

ML 注入点 = 关键字参数（签名即契约，ADR-0009/0017 step3）：``calc_vhartree``、``calc_exc_vxc``、
``calc_kb``、``calc_rho``、``calc_occ_fermi_entropy``、``mix``、``diagonalize_kernel`` 都可以换成
别的
callable（例如神经网络预测的 XC 势或密度），只要求保持数组契约。

范围：LDA-PZ / **完整 Monkhorst-Pack k 网格（无对称性约化，默认）或 ir-k + 密度对称化
（``use_symmetry=True``，ADR-0018）** / 闭壳层 / 模守恒 NC 赝势 /
单物种 / 可选 NLCC；解析力（Hellmann-Feynman，wave-2/15）在收敛后由
:func:`abk.scf.forces.calc_forces` 给出；应力不在这里算——它需要变胞后重跑本驱动，
见 :func:`abk.scf.stress.calc_stress`（有限差分应变导数，wave-2/16）；无 GGA。**k 并行**
（wave-2/19）：``n_workers > 1`` 时每个 k 的 H 装配 + 对角化用 ``multiprocessing`` 分发
（Linux fork；默认 ``n_workers = 1`` 完全串行，与既有基线逐位相同），其余流程（势矩阵、
密度 k-求和、占据/全局 μ、混合、收敛判据、力）仍在父进程串行。PW(G)/band 并行与 GPU 留后续卡。

k 点（wave-2/14，ADR-0008；wave-2/18 加对称约化）：输入 ``kmesh = (n1, n2, n3)`` 展开成
``nk = n1n2n3`` 个等权 k 点（``w_k = 1/nk``，:func:`abk.scf.kpoints.enumerate_kpoints`）。
``use_symmetry=True``（ADR-0018）时改用 :func:`abk.scf.symmetry.calc_ir_kpoints` 的 **ir-k +
不等权重**（``Σ_k w_k = 1``，轨道大小 / 网格点数），每步把密度投回空间群对称子空间
（:func:`abk.scf.symmetry.calc_symmetrized_rho_g`；修偶数网格的对称破缺），收敛后把力投到
不变子空间（:func:`abk.scf.symmetry.calc_symmetrized_forces`；ir-k 的 k 求和对矢量量不协变，
不投影会留假力，见该函数 docstring）。每个 k 有自己的
平面波球
``|G+k|²/2 ≤ cutoff``（:func:`abk.scf.planewave.enumerate_planewaves_at_k`，``ng`` 随 k 变），
但**势能矩阵与 k 无关**（``⟨G+k|V|G'+k⟩ = V(G−G')``），故每步只建一次再按各 k 的 G 差矢索引；
非局域 KB 的 β̃ 在 ``G+k`` 上取值（结构因子仍是 ``S(G−G')``）。占据由**全局唯一** Fermi 能定
（``Σ_k w_k Σ_n f_nk = N_e``），密度 ``ρ(r) = Σ_k w_k Σ_n f_nk|ψ_nk(r)|²``，能量各项按 ``w_k``
求和（``E_H``/``E_xc`` 用 k-求和后的总密度，``E_Ewald`` 是几何量、循环外一次）。``kmesh =
(1,1,1)`` 退化到单 Γ 点，与引入 k 点前**逐位相同**（k 循环在 ``k = 0``、``w = 1`` 时代数恒等）。

占据与自由能（wave-2/10）：``smearing_sigma > 0`` 时占据由
:func:`abk.scf.occupation.calc_occ_fermi_entropy` 给出**分数**占据（Fermi-Dirac / Gaussian，ADR-0008），
并组装 Mermin 有限温度泛函 ``F = E_total − σ·S``；**``F`` 是变分量**，故收敛判据里的能量变化用
``|ΔF|``，而返回的 ``energy`` 仍是内部能 ``E_total``（自洽处两者差 ``σ·S``）。``smearing_sigma =
0``（默认）退化为固定整数占据（每带 2 电子），与 wave-2/09 逐位一致——默认值保持不变是为了不动
既有基线数值；需要退化流形/金属式体系的稳健收敛时显式给 ``smearing_sigma``（本卡实测
0.02 Ha，见 docs/design/python-scf-flow.md §7）。

NLCC（wave-2/08）：``PP_NLCC`` 的体密度 ρ_c 经 :func:`calc_rho_from_core` 叠加成 ``ρ_core(G)``，
XC 泛函的输入改为 ``ρ_total = ρ_val + ρ_core``；**Hartree/Poisson 仍只用 ρ_val**（芯电荷的库仑
效应已吸收进赝势局域项），密度混合与收敛判据、电荷守恒也仍按 ρ_val。ρ_c **不归一化**
（``4π∫r²ρ_c dr`` 是有效部分芯设计值，见 docs/tasks/wave-0/09-report-nlcc-normalization.md）。

能量零点（wave-2/09）：局域势的长程 ``−Z/r`` 尾巴在 :func:`calc_vloc` 里解析扣除（小 ``G`` 分量
不再被截断振荡污染），``V_loc(G=0)`` 平均值保留进哈密顿量，离子-离子项由
:func:`abk.scf.ewald.calc_ewald_energy` 计入。三者缺一都会让总能含一个只依赖几何的常数。

力（wave-2/15）：收敛后按 Hellmann-Feynman 算 ``forces``（(natom, 3)，Hartree / Bohr），四项
局域 / KB / Ewald / NLCC 的公式与"为什么没有 Pulay 力"见 :mod:`abk.scf.forces`。平面波基与原子
位置无关，故位置导数只作用在哈密顿量上；自洽处的隐式项（波函数/密度弛豫）相消。
"""

from __future__ import annotations

import multiprocessing

import numpy as np

from abk.io import read_upf

from .density import calc_rho_from_atomic, calc_rho_from_core, calc_rho_from_wfc
from .ewald import calc_ewald_energy
from .forces import calc_forces
from .input import prepare_input
from .linear_algebra import diagonalize
from .mixing import mix_rho
from .kb import calc_kb_operator
from .kpoints import enumerate_kpoints
from .occupation import calc_occ_fermi_entropy
from .planewave import enumerate_planewaves, enumerate_planewaves_at_k, fft_g_to_grid, fft_grid_to_g
from .potential import calc_exc_vxc_lda_pz, calc_structure_factor, calc_vhartree, calc_vloc
from .symmetry import (
    calc_ir_kpoints,
    calc_symmetrized_forces,
    calc_symmetrized_rho_g,
    calc_symmetry_ops,
)


# ---------------------------------------------------------------------------------------
# 稠密哈密顿量的原语（本卡不重写；矩阵自由策略在 wave-4/06 另立同契约实现）
# ---------------------------------------------------------------------------------------


def _calc_potential_matrix(potential_g, sphere_triples, grid_shape):
    """把 ``V(G)``（展平 FFT 网格）转成平面波球内的矩阵 ``H_ij = V(G_i - G_j)``。

    ``enumerate_planewaves`` 的整数三元组按 FFT 频率序排列，故三元组 ``h`` 的展平位置就是
    ``h mod grid_shape``；``G_i - G_j`` 越界时按 ``grid_shape`` 取模（周期性由 FFT 网格承担）。

    ``sphere_triples`` 是**某个 k 的球内**三元组（各 k 不同），但 ``V`` 只依赖差矢
    ``G_i - G_j``（k 在差里消去，见模块 docstring），所以 ``potential_g`` 对全部 k 共用。
    """
    triples = np.asarray(sphere_triples)
    shape = tuple(grid_shape)
    difference = (triples[:, None, :] - triples[None, :, :]) % np.asarray(shape)
    flat = np.ravel_multi_index(difference.reshape(-1, 3).T, shape)
    size = triples.shape[0]
    return np.asarray(potential_g)[flat].reshape(size, size)


def _calc_hamiltonian(basis, kb_matrix, potential_g, grid_shape):
    """某个 k 的哈密顿量：``H = δ_ij·|G_i+k|²/2 + V(G_i−G_j) + H_KB,k[i,j]``。

    三项相加的顺序固定（``diag + V + KB``），串行与并行 worker 走同一个函数，故并行结果与
    串行**逐位相同**（``eigh`` 对同一输入的输出是确定的）。``potential_g`` 与 ``kb_matrix``
    由调用方提供：前者每步在父进程装配一次、全部 k 共用；后者循环外逐 k 建一次。
    """
    return (
        np.diag(basis["kinetic"])
        + _calc_potential_matrix(potential_g, basis["sphere_triples"], grid_shape)
        + kb_matrix
    )


def _pad_spectra(evals_all):
    """把各 k 的本征值列表 pad 成统一 ``nbands`` 的 ``(1, nk, nbands)`` 张量 + 有效带掩码。

    :func:`abk.scf.occupation.calc_occ_fermi_entropy` 只认规整张量（ADR-0025 决策 1），而稠密
    路径每个 k 的平面波球不一样大（``ng`` 随 k 变）。这里 pad 到最大 ``ng``，把无效位标进
    ``valid_bands``：占据 kernel 只对掩码内的态解电荷，故 pad 值（``nan``）不参与任何求和，
    也不占容量——不依赖"哨兵本征值足够高以致占据下溢成 0"这种隐性约定。
    """
    widths = np.array([values.size for values in evals_all], dtype=np.intp)
    nbands = int(widths.max())
    spectrum = np.full((1, widths.size, nbands), np.nan)
    valid_bands = np.zeros((1, widths.size, nbands), dtype=bool)
    for ik, values in enumerate(evals_all):
        spectrum[0, ik, : values.size] = values
        valid_bands[0, ik, : values.size] = True
    return spectrum, valid_bands


def _check_n_workers(n_workers):
    """校验 ``n_workers``（正整数），非法值尽早报错，不静默回退。"""
    if isinstance(n_workers, bool) or not isinstance(n_workers, (int, np.integer)):
        raise ValueError(f"n_workers must be a positive integer, got {n_workers!r}")
    if int(n_workers) < 1:
        raise ValueError(f"n_workers must be >= 1, got {n_workers!r}")
    return int(n_workers)


# ---------------------------------------------------------------------------------------
# k 并行（wave-2/19；本卡保留其行为逐位不变，重构归 wave-4/07）
# ---------------------------------------------------------------------------------------

# fork 出的 worker 通过 COW 继承这份静态状态（k 球、KB 矩阵、对角化 callable），
# 避免每步把大数组 pickle 进子进程；每次迭代只需传当步的 potential_g（npt 长度）。
_K_WORKER_STATE = {}


def _init_k_worker(state):
    """``Pool`` 的 initializer：把静态状态挂到本进程的模块全局（fork 时为 COW 副本）。

    同时把子进程的 BLAS 线程数钉到 1：k 并行的并行度已经在**进程**层，每个 worker 再开
    ``cpu_count`` 个 BLAS 线程只会过度订阅；更糟的是 fork 后继承的 BLAS 线程池在子进程里
    会退化（实测 numpy 2.5 / OpenBLAS 0.3.34：283² 的 ``eigh`` 从 ~4 ms 变 ~1.5 s）。
    非 OpenBLAS 后端 / 加载失败时静默跳过，不影响正确性。
    """
    global _K_WORKER_STATE
    _K_WORKER_STATE = state
    _limit_worker_blas_threads()


def _limit_worker_blas_threads():
    """把本进程的 OpenBLAS 线程数设为 1（best effort，失败静默）。"""
    import ctypes
    import ctypes.util

    candidates = ["libopenblas.so.0", "libopenblas.so"]
    found = ctypes.util.find_library("openblas")
    if found:
        candidates.append(found)
    for candidate in candidates:
        try:
            library = ctypes.CDLL(candidate)
        except OSError:
            continue
        for name in (
            "openblas_set_num_threads",
            "openblas_set_num_threads64_",
            "scipy_openblas_set_num_threads",
        ):
            if hasattr(library, name):
                getattr(library, name)(1)
                return
    return


def _solve_k_point(task):
    """worker 入口：装配并对角化一个 k 的哈密顿量，返回 ``(evals, evecs)``。

    ``task = (ik, potential_g)``：``ik`` 是 k 的下标，``potential_g`` 是**当步**的 ``V(G)``
    （每步由父进程装配一次后传入；长度 ``npt``，pickle 开销远小于 ``H``）。
    """
    ik, potential_g = task
    state = _K_WORKER_STATE
    hamiltonian = _calc_hamiltonian(
        state["k_bases"][ik], state["kb_matrices"][ik], potential_g, state["grid_shape"]
    )
    return state["diagonalize"](hamiltonian)


def _solve_k_point_local(basis, kb_matrix, potential_g, grid_shape, diagonalize_kernel):
    """本进程解一个 k 的哈密顿量（与 worker 侧 :func:`_solve_k_point` 同一数值路径）。"""
    return diagonalize_kernel(_calc_hamiltonian(basis, kb_matrix, potential_g, grid_shape))


def _make_k_pool(processes, k_bases, kb_matrices, grid_shape, diagonalize_kernel):
    """建 k 并行的进程池（Linux fork；无 fork 的平台退回 spawn，需 pickle 上述状态）。"""
    if "fork" in multiprocessing.get_all_start_methods():
        context = multiprocessing.get_context("fork")
    else:  # macOS / Windows：spawn，状态按 initializer 参数 pickle 一次
        context = multiprocessing.get_context("spawn")
    return context.Pool(
        processes=processes,
        initializer=_init_k_worker,
        initargs=(
            {
                "k_bases": k_bases,
                "kb_matrices": kb_matrices,
                "grid_shape": grid_shape,
                "diagonalize": diagonalize_kernel,
            },
        ),
    )


def _close_k_pool(pool):
    """回收进程池（``None`` 时是空操作）。"""
    if pool is not None:
        pool.close()
        pool.join()


# ---------------------------------------------------------------------------------------
# setup 步骤（循环外一次；校验集中在此边界，产物一律返回值）
# ---------------------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------------------
# 每迭代步骤（输入是显式入参，产物是返回值；不含 I/O / 校验 / 打印）
# ---------------------------------------------------------------------------------------


def _calc_hartree_potential(rho_grid, g2, grid_shape, calc_vhartree):
    """``ρ_val(G)`` 与 Hartree 势 ``v_H(G)``（只用价密度：芯电荷的库仑效应在局域势里）。"""
    rho_g = fft_grid_to_g(rho_grid, grid_shape)
    return rho_g, calc_vhartree(rho_g, g2)


def _calc_xc_grids(rho_grid, rho_core_grid, calc_exc_vxc):
    """XC 的三个实空间量：``ρ_total = ρ_val + ρ_core``（NLCC）、``ε_xc(r)``、``v_xc(r)``。"""
    rho_total_grid = rho_grid + rho_core_grid
    exc_grid, vxc_grid = calc_exc_vxc(rho_total_grid)
    return rho_total_grid, exc_grid, vxc_grid


def _assemble_potential(vh_g, vxc_grid, vloc_g, grid_shape):
    """总势 ``V(G) = v_H + v_xc + v_loc``（与 k 无关：每步建一次，各 k 只按自己的 G 差矢索引）。"""
    return vh_g + fft_grid_to_g(vxc_grid, grid_shape) + vloc_g


def _solve_eigenvalues(k_bases, kb_matrices, potential_g, grid_shape, diagonalize_kernel, k_pool):
    """本征求解步骤（每迭代一次，策略注入点）：返回 ``(evals_all, evecs_all)``，k 顺序不变。

    默认策略 = **稠密**：逐 k 装配 ``H``（:func:`_calc_hamiltonian`）再全谱对角化（注入的
    ``diagonalize_kernel``）。变体只差"在哪算"——``k_pool is None`` 在本进程串行（默认，
    与引入 k 并行前逐位相同），否则把 ``(ik, potential_g)`` 分发给 worker（``map`` 保序，故
    k 求和顺序与串行一致）。wave-4/06 的矩阵自由策略以同一 ``(evals_all, evecs_all)`` 契约
    新增实现、由本函数分派，驱动与返回契约不变。
    """
    if k_pool is None:
        solutions = [
            _solve_k_point_local(basis, kb_matrix, potential_g, grid_shape, diagonalize_kernel)
            for basis, kb_matrix in zip(k_bases, kb_matrices)
        ]
    else:
        solutions = k_pool.map(
            _solve_k_point, [(ik, potential_g) for ik in range(len(k_bases))]
        )
    return [solution[0] for solution in solutions], [solution[1] for solution in solutions]


def _calc_occupation(
    evals_all,
    number_of_electrons,
    number_of_occupied,
    smearing_sigma,
    smearing_method,
    kweights,
    calc_occ_fermi_entropy,
):
    """占据数 / 每 k 带数 / Fermi 能 / 熵：``σ > 0`` 走分数占据，``σ = 0`` 走固定整数占据。"""
    if smearing_sigma > 0.0:
        return _calc_occupation_smearing(
            evals_all,
            number_of_electrons,
            smearing_sigma,
            smearing_method,
            kweights,
            calc_occ_fermi_entropy,
        )
    occupations = [np.full(number_of_occupied, 2.0) for _ in evals_all]
    return occupations, [number_of_occupied] * len(evals_all), None, 0.0


def _calc_occupation_smearing(
    evals_all,
    number_of_electrons,
    smearing_sigma,
    smearing_method,
    kweights,
    calc_occ_fermi_entropy,
):
    """``σ > 0``：由**全部**本征值定分数占据与全局唯一 Fermi 能（谱不截断，电荷守恒无近似）。

    占据在远离 μ 处下溢为精确 0，于是密度只需前缀里占据非零的带，不需要人为的能带截断阈值。
    ``calc_occ_fermi_entropy`` 只认 ``(nspin, nk, nbands)`` 规整张量（ADR-0025 决策 1），故先
    把各 k 不同 ``ng`` 的谱 pad 成统一 ``nbands`` 并带上有效带掩码；单 k 也走同一条路径
    （``nk = 1``、``w = 1`` 时代数恒等），与引入 k 点前逐位相同。返回的占据按各 k 的 ``ng``
    切回一维（单 k 一维、多 k 每 k 一个数组的契约由驱动侧保持）。
    """
    spectrum, valid_bands = _pad_spectra(evals_all)
    occupation_all, fermi_energy, entropy = calc_occ_fermi_entropy(
        spectrum,
        number_of_electrons,
        smearing_sigma,
        method=smearing_method,
        kweights=kweights,
        valid_bands=valid_bands,
    )
    occupations = [
        occupation_all[0, ik, : values.size] for ik, values in enumerate(evals_all)
    ]
    number_of_bands = [int(np.count_nonzero(values)) for values in occupations]
    return occupations, number_of_bands, fermi_energy, entropy


def _occupied_bands(evecs_all, occupations, number_of_bands, ik):
    """第 ``ik`` 个 k 的占据带系数 ``(nband, ng)`` 与占据数。

    密度与三项能量的 k-求和共用这一取用口径（只对占据非零的前缀带求和），避免四处各写一遍。
    """
    nband = number_of_bands[ik]
    return evecs_all[ik][:, :nband].T, occupations[ik][:nband]


def _calc_rho_from_bands(
    k_bases, evecs_all, occupations, number_of_bands, kweights, volume, npt, grid_shape, calc_rho
):
    """``ρ(r) = Σ_k w_k Σ_n f_nk|ψ_nk(r)|²``（k 求和，权重与求和顺序即契约）。

    ψ 的 k 相位在 ``|·|²`` 中消去，故每 k 只需把 ``u_nk = Σ_G c e^{iG·r}``（周期部分）放回
    FFT 网格再取模方。
    """
    rho_grid = np.zeros(npt)
    for ik, basis in enumerate(k_bases):
        wfc_sphere, occupied = _occupied_bands(evecs_all, occupations, number_of_bands, ik)
        wfc_g = np.zeros((wfc_sphere.shape[0], npt), dtype=np.complex128)
        wfc_g[:, basis["sphere_index"]] = wfc_sphere
        rho_grid += kweights[ik] * calc_rho(wfc_g, occupied, volume, grid_shape)
    return rho_grid


def _calc_kinetic_energy(k_bases, evecs_all, occupations, number_of_bands, kweights):
    """``T_s = Σ_k w_k Σ_n f_nk⟨ψ_nk|T|ψ_nk⟩``（球内逐 G 对角，``kinetic = |G+k|²/2``）。"""
    kinetic_energy = 0.0
    for ik, basis in enumerate(k_bases):
        wfc_sphere, occupied = _occupied_bands(evecs_all, occupations, number_of_bands, ik)
        kinetic_energy += kweights[ik] * float(
            occupied @ (np.abs(wfc_sphere) ** 2 @ basis["kinetic"])
        )
    return float(kinetic_energy)


def _calc_nonlocal_energy(kb_matrices, evecs_all, occupations, number_of_bands, kweights):
    """``E_nl = Σ_k w_k Σ_n f_nk ⟨ψ_nk|H_KB,k|ψ_nk⟩``（KB 三明治按 einsum 收缩，不物化 ng×ng 中间量）。"""
    nonlocal_energy = 0.0
    for ik, kb_matrix in enumerate(kb_matrices):
        wfc_sphere, occupied = _occupied_bands(evecs_all, occupations, number_of_bands, ik)
        nonlocal_energy += kweights[ik] * float(
            np.real(
                np.einsum(
                    "i,ij,jk,ik->",
                    occupied,
                    wfc_sphere.conj(),
                    kb_matrix,
                    wfc_sphere,
                )
            )
        )
    return float(nonlocal_energy)


def _calc_band_energy(evals_all, occupations, number_of_bands, kweights):
    """``E_band = Σ_k w_k Σ_n f_nk ε_nk``（含 ``V_loc(G=0)·N_e``，仅供交叉核对）。"""
    band_energy = 0.0
    for ik, values in enumerate(evals_all):
        nband = number_of_bands[ik]
        band_energy += kweights[ik] * float(occupations[ik][:nband] @ values[:nband])
    return float(band_energy)


def _symmetrize_density(rho_grid, symmetry_ops, integer_triples, grid_shape):
    """把 k-求和后的密度投回空间群对称子空间（ADR-0018，G 空间做，两次 FFT）。

    偶数 MP 网格不闭合于 fcc 点群（wave-2/15/17），k-求和出的密度带一个静态破缺 → 理想位残力
    6e-2 eV/Å；这一步（含非简并平移相位，见 abk.scf.symmetry）把它修掉。对称化对**带限**密度
    精确（wfc 之积带限于 ``|G| ≤ 2G_max``，正是此情形），且是投影算子：自洽不动点上的密度已经
    对称，故不影响收敛判据的定义。
    """
    return np.real(
        fft_g_to_grid(
            calc_symmetrized_rho_g(
                fft_grid_to_g(rho_grid, grid_shape),
                symmetry_ops,
                integer_triples,
                grid_shape,
            ),
            grid_shape,
        )
    )


def _calc_energy_terms(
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
):
    """能量各项 + 内部能 ``E_total`` + Mermin 自由能 ``F = E − σ·S``（独立积分，不用本征值和代替）。

    ``E_xc`` 是 ρ_total 的泛函；``∫ρv_xc`` 仍取 ρ_val（``δE_xc/δρ_val = v_xc(ρ_total)``），这样
    恒等式 ``E = Σf·ε − E_H − ∫ρ_val·v_xc + E_xc`` 在自洽处依然成立。``E_total`` 的加和顺序
    （kinetic + vloc + hartree + xc + nonlocal + ewald）是数值契约，勿重排。
    """
    vloc_energy = float(volume * np.real(np.vdot(rho_g, vloc_g)))
    hartree_energy = float(0.5 * volume * np.real(np.vdot(rho_g, vh_g)))
    xc_energy = float(cell_volume_per_point * np.sum(rho_total_grid * exc_grid))
    rho_vxc_integral = float(cell_volume_per_point * np.sum(rho_grid * vxc_grid))
    total_energy = (
        kinetic_energy
        + vloc_energy
        + hartree_energy
        + xc_energy
        + nonlocal_energy
        + ewald_energy
    )
    free_energy = total_energy - smearing_sigma * entropy
    energy_terms = {
        "kinetic": kinetic_energy,
        "vloc": vloc_energy,
        "hartree": hartree_energy,
        "xc": xc_energy,
        "nonlocal": nonlocal_energy,
        "ewald": ewald_energy,
        "band": band_energy,
        "rho_vxc": rho_vxc_integral,
    }
    return energy_terms, total_energy, free_energy


def _calc_drho(difference, cell_volume_per_point, number_of_electrons):
    """密度残差 ``‖Δρ‖ / N_e``（体积归一化，``drho_history`` 的收敛判据量）。"""
    return float(np.sqrt(cell_volume_per_point * np.sum(difference**2)) / number_of_electrons)


def _check_convergence(drho, free_energy, previous_free_energy, tol_drho, tol_energy):
    """收敛判据：密度残差 < ``tol_drho`` **且** ``|ΔF| < tol_energy``（首步无历史能量，不判收敛）。

    能量变化按 Mermin 自由能（``σ = 0`` 时 ``F ≡ E``）；返回收敛位，不翻任何跨迭代旗标。
    """
    if previous_free_energy is None:
        return False
    return drho < tol_drho and abs(free_energy - previous_free_energy) < tol_energy


def _mix_density(rho_out, rho_in, difference, history, mix_method, mix_alpha, history_size, mix):
    """混合一步：返回下一步的 ρ_in 与**更新后的历史**（历史以返回值传递，不就地改跨迭代状态）。"""
    mixed = mix(rho_out, rho_in, history, method=mix_method, alpha=mix_alpha)
    history = history + [(rho_out, difference)]
    if len(history) > history_size:
        history = history[1:]
    return np.real(mixed), history


# ---------------------------------------------------------------------------------------
# 收敛后的力与结果装配
# ---------------------------------------------------------------------------------------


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
):
    """收敛态的 Hellmann-Feynman 显式位置导数（见 :mod:`abk.scf.forces`）。

    力的输入是**单原子**径向变换（结构因子置 1）：晶体量 = 单原子量 × ``S(G)``，相位的
    ``−iG`` 导数留在 ``forces.py`` 里。这里用同一批 kernel 生成，保证与 ``V_loc(G)`` /
    ``ρ_core(G)`` 只差一个 ``S(G)``。
    """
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
        # 保持不变。
        vxc_final_grid = vxc_grid
    # 每 k 只把**占据非零的前缀带**交给力（σ = 0 时是固定的 N_e/2 个带）。
    wfc_bands = [evecs_all[ik][:, : number_of_bands[ik]].T for ik in range(len(k_bases))]
    band_occupations = [
        occupations[ik][: number_of_bands[ik]] for ik in range(len(k_bases))
    ]
    return calc_forces(
        config["cell"],
        positions,
        volume,
        pws["g_cart"],
        grid_shape,
        rho_new_grid,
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


def _symmetrize_forces(forces, config, positions, symmetry_ops):
    """把力投到空间群的不变子空间（ir-k 路径**必须**：k 求和对矢量量不协变）。

    k 求和是协变的（``F(R^{-T}k) = M_R F(k)``），"代表点 × 轨道大小"的加权和不等于全网格的
    轨道和；不投影会在理想位留下 3.5 eV/Å 的假力。公式与实测见
    :func:`abk.scf.symmetry.calc_symmetrized_forces`。
    """
    return calc_symmetrized_forces(forces, config["cell"], positions, symmetry_ops)


def _assemble_result(
    total_energy,
    free_energy,
    entropy,
    fermi_energy,
    energy_terms,
    forces,
    evals_all,
    occupations,
    kpoints,
    drho_history,
    energy_history,
    converged,
    charge,
    rho_grid,
    number_of_electrons,
    pws,
    config,
    single_k,
):
    """装配返回 dict（键 / 形状 / 类型契约一字不变：单 k 的 evals/occupation 一维，多 k per-k list）。"""
    return {
        "energy": total_energy,
        "free_energy": free_energy,
        "entropy": entropy,
        "fermi_energy": fermi_energy,
        "energy_terms": energy_terms,
        "forces": forces,
        # 单 k（Γ）保持一维数组（既有契约逐位不变）；多 k 时每 k 一个数组（各 k 的 ng 可不同）。
        "evals": evals_all[0] if single_k else evals_all,
        "occupation": occupations[0] if single_k else occupations,
        "kpoints": kpoints,
        "drho_history": drho_history,
        "energy_history": energy_history,
        "n_iterations": len(drho_history),
        "converged": converged,
        "charge": charge,
        "rho_grid": rho_grid,
        "n_electrons": float(number_of_electrons),
        "pws": pws,
        "config": config,
    }


# ---------------------------------------------------------------------------------------
# I/O 边界（verbose；数值步骤与驱动不写日志）
# ---------------------------------------------------------------------------------------


def _print_iteration(iteration, drho, total_energy, free_energy, entropy):
    """verbose 的每步一行。"""
    print(
        f"iter {iteration:3d}  drho {drho:.3e}  energy {total_energy:.10f} Ha"
        f"  free {free_energy:.10f} Ha  S {entropy:.3e}"
    )


def _print_nlcc_disabled():
    """verbose 下 PP_NLCC 存在却被 ``use_nlcc=False`` 关掉的提示。"""
    print("note: PP_NLCC present but disabled by use_nlcc=False")


# ---------------------------------------------------------------------------------------
# 驱动（薄编排：持有循环代际局部值、管理 k 池生命周期、按序调用步骤函数）
# ---------------------------------------------------------------------------------------


def run_scf(
    data,
    *,
    max_iter=100,
    tol_drho=1e-8,
    tol_energy=1e-8,
    mix_method="pulay",
    mix_alpha=0.4,
    history_size=8,
    use_nlcc=True,
    smearing_sigma=0.0,
    smearing_method="fermi-dirac",
    use_symmetry=False,
    symprec=1e-5,
    n_workers=1,
    verbose=False,
    calc_vhartree=calc_vhartree,
    calc_exc_vxc=calc_exc_vxc_lda_pz,
    calc_kb=calc_kb_operator,
    calc_rho=calc_rho_from_wfc,
    calc_ewald=calc_ewald_energy,
    calc_occ_fermi_entropy=calc_occ_fermi_entropy,
    mix=mix_rho,
    diagonalize_kernel=diagonalize,
    calc_forces=calc_forces,
):
    """跑一次 LDA SCF（全 MP k 网格，``kmesh=[1,1,1]`` 即 Γ-only），返回能量与收敛信息
    （全部 Hartree / Bohr）。

    Args
        data: 原始输入 dict（Angstrom 输入，契约见 :mod:`abk.scf.input`）；内部按 RULES §5
            在边界换算到 Bohr。``kmesh`` 是完整 MP 网格尺寸（无对称性约化）。
        max_iter: 最大 SCF 迭代数。
        tol_drho: 密度残差收敛阈值（``drho`` 定义见下）。
        tol_energy: 总能量变化收敛阈值（Hartree）。
        mix_method / mix_alpha / history_size: 密度混合方法与历史上限。
        use_nlcc: 赝势带 ``PP_NLCC`` 时是否把芯密度叠加进 XC 的输入密度（``ρ_total``）。赝势无
            NLCC 段（``core_correction=F`` / ONCV 样本）时该项无效，``ρ_total = ρ_val``。
            无论开关，ρ_c 都**不进** Hartree、也不进混合与收敛判据。
        smearing_sigma: 温度展宽 ``σ = k_B T``（Hartree）。``0``（默认）= 关：固定整数占据
            （闭壳层每带 2 电子，每个 k 的每个占据带 2 电子），行为与 wave-2/09 逐位一致；
            ``> 0`` = 开：占据变为分数（:func:`calc_occ_fermi_entropy`，Fermi 能跨全部 k 统一），
            能量组装改按 Mermin 自由能 `F = E − σ·S`（ADR-0008 的收敛方案）。wave-2/10 实测
            ``0.02 Ha`` 让 Si Γ-only 自洽收敛。
        smearing_method: ``"fermi-dirac"`` 或 ``"gaussian"``（公式见 :mod:`abk.scf.occupation`）。
        use_symmetry: 是否走**对称约化**路径（ADR-0018，修订 ADR-0008 的"不做对称约化"）。
            ``False``（默认）= 完整 MP 网格、无密度对称化，与 wave-2/03~17 的基线逐位相同；
            ``True`` = 用 :func:`abk.scf.symmetry.calc_ir_kpoints` 折叠出 ir-k + 权重（k 数大降，
            金刚石 3×3×3 是 27 → 4），并在每步把密度投回空间群对称子空间
            （:func:`abk.scf.symmetry.calc_symmetrized_rho_g`），收敛后把力投到空间群的
            **不变子空间**（:func:`abk.scf.symmetry.calc_symmetrized_forces`）。
            **两件事分工不同**：密度对称化让自洽解与能量/局域类力项变对称（偶数网格的
            2×2×2 残力来源里，局域/NLCC/Ewald 三项都靠这一步），但**非局域力的 k 求和不协变**
            （``F(R^{-T}k) = M_R F(k)``，"代表点 × 轨道大小"丢掉了轨道内的群平均，理想位会出
            3.5 eV/Å 的假力），那一步只能靠力投影修掉——投影后理想位严格为 0。代价是每步多
            两次 FFT。
        symprec: 只用于 ``use_symmetry=True``：spglib 的空间群探测容差，**单位同内部长度**
            （Bohr；1e-5 Bohr 比 spglib 默认的 1e-5 Å 更严，理想结构远在容差内）。
        n_workers: k 并行的 worker 数（wave-2/19）。``1``（默认）= 当前进程串行跑 k 循环，
            行为与引入并行前**逐位相同**；``> 1`` = 用 ``multiprocessing`` 把每个 k 的
            "装配 H + 对角化"分发到子进程，实际 worker 数取 ``min(n_workers, nk, cpu_count)``。
            仅 per-k 的 H 装配与对角化并行，其余（势矩阵每步一次、密度 k-求和、占据/全局 μ、
            混合、收敛判据）仍在父进程串行——那是必须按 k 顺序累加的全局量。Linux 用 fork，
            子进程 COW 继承 k 球 / KB 矩阵 / 几何，不 pickle 大数组；无 fork 的平台退回 spawn。
            并行与串行给出**逐位相同**的结果（同一个 :func:`_calc_hamiltonian` + 确定性的
            ``eigh``，k 求和顺序也不变），故它只是提速开关，不是数值方案切换。
        verbose: 每步打印 ``iter`` / ``drho`` / ``energy`` / ``free_energy``。
        calc_vhartree / calc_exc_vxc / calc_kb / calc_rho / calc_ewald /
            calc_occ_fermi_entropy / mix / diagonalize_kernel / calc_forces: **ML 注入点**与测试
            替换点（callable，契约见各 kernel docstring）。``calc_kb`` 与 ``calc_rho`` 现在**逐 k
            调用**（``calc_kb`` 收到该 k 的 ``G+k``，``calc_rho`` 收到该 k 的波函数），k 权重与
            k 求和留在驱动里，注入点的签名不变。``calc_occ_fermi_entropy`` 每步调用一次，收到
            **规整张量**（ADR-0025）：本征值 ``(1, nk, nbands)``（各 k 不同 ``ng`` 已 pad 到最大
            ``ng``，无效位填 ``nan``）、``kweights``、以及标出真实本征值的 ``valid_bands`` 掩码；
            返回的占据与谱同形、未乘 k 权重（驱动按 ``ng`` 切回每 k 一维数组再乘 ``w_k``）。
            ``calc_forces`` 在收敛
            后调用一次（契约见 :func:`abk.scf.forces.calc_forces`：19 个独立数组参数，返回
            (natom, 3) Hartree / Bohr）。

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
        - ``evals``：全部本征值（Hartree，球内全部平面波）。``nk == 1``（Γ）时是 (ng,)
          数组；多 k 时是**每 k 一个数组**的 list（各 k 的 ``ng`` 可不同）。
          ``occupation``：占据数——无展宽时只有占据带前缀（``[2, 2, ...]``），展宽时为**全部**
          本征值上的分数占据；``nk == 1`` 时是 (ng,) 数组，多 k 时是每 k 一个数组
          （``Σ_k w_k Σ_n occupation_nk = n_electrons``）。
        - ``kpoints``：k 点枚举结果。``use_symmetry=False``（默认）时是
          :func:`enumerate_kpoints` 的输出（``kmesh`` / ``nk`` / ``k_fractional`` / ``k_cart`` /
          ``weights``）；``use_symmetry=True`` 时是 :func:`abk.scf.symmetry.calc_ir_kpoints` 的输出
          （``nk`` 是 **ir-k 数**，另有 ``nk_full`` / ``orbit_sizes`` / ``mapping`` /
          ``n_ops_used``，权重 ``Σ w = 1``）。``nk == 1`` 时 ``evals`` / ``occupation`` 仍是一维
          数组（Γ-only 契约不变）。
        - ``forces``：(natom, 3) Hartree / Bohr，``F_a = −∂E/∂R_a``（Hellmann-Feynman 四项之和，
          见 :mod:`abk.scf.forces`）。只在自洽处有意义：``converged = False`` 时它只是最后一轮
          的显式位置导数（缺隐式项相消）。σ > 0 时它对应 Mermin 自由能 ``F`` 的导数（AIMD 用的力）。
          ``use_symmetry=True`` 时它已投到空间群的不变子空间（``calc_symmetrized_forces``）：
          这是 ir-k 路径的**必需组成部分**（否则非局域力的 k 求和口径不协变），投影后满足
          ``M_g^T F_{g(a)} = F_a``，理想位严格为 0。
        - ``rho_grid``：(npt,) 收敛的**价**密度网格（Bohr⁻³，``use_symmetry=True`` 时已对称化），
          ``Σ_r ρ·Ω/npt = n_electrons``。``E_H``/``E_xc`` 由它的 G 空间表示给出，故对照两条路径
          的"密度是否同一个"直接比它即可（wave-2/18 的 ir-vs-full-grid 验收）。
        - ``drho_history`` / ``energy_history``：逐迭代残差与内部能 ``E``。
        - ``n_iterations`` / ``converged`` / ``charge``（∫ρdr，应等于价电子数）。
        - ``pws``：**Γ 球**与 FFT 网格的枚举结果（网格与 k 无关；各 k 的球见 ``kpoints`` 与
          内部 ``enumerate_planewaves_at_k``）；``config``：归一化后的输入。

    Raises
        ValueError: 输入不自洽（赝势缺 PP_LOCAL/PP_DIJ、元素与原子符号不符、开壳层电子数、
            ``kmesh`` 非法、某个 k 的平面波数少于占据带数）。
        NotImplementedError: 非模守恒 PP、多物种、非 LDA 泛函。
    """
    # ---- setup（校验在这一边界；产物全部是局部值）---------------------------------------
    config = prepare_input(data)
    # k 并行 worker 数先校验（非法值立即报错，不静默回退）；实际并发数在 k 点数确定后取 min。
    n_workers = _check_n_workers(n_workers)
    pseudopotential = read_upf(config["pp_path"])
    header = pseudopotential["header"]
    _validate_pseudopotential(pseudopotential, config)
    # NLCC 接入 XC（控制开关见 use_nlcc）；赝势无 NLCC 段时 ρ_total ≡ ρ_val（ONCV 分支）。
    has_nlcc = pseudopotential["nlcc"] is not None

    positions = config["atom_positions"]
    z_valence = float(header["z_valence"])
    pws, structure_factor, vloc_g, g_norm = _setup_geometry(config, pseudopotential, calc_vloc)
    grid_shape = tuple(pws["grid_shape"])
    npt = pws["npt"]
    volume = pws["volume"]
    cell_volume_per_point = volume / float(np.prod(grid_shape))
    mesh = pseudopotential["mesh"]
    kpoints, symmetry_ops = _setup_kpoints(config, pws, use_symmetry, symprec)
    weights = kpoints["weights"]
    k_bases = _setup_k_bases(pws, config, kpoints)
    kb_matrices = _setup_kb_matrices(k_bases, pseudopotential, positions, mesh, volume, calc_kb)
    ewald_energy, atom_charges = _setup_ewald(config, positions, z_valence, calc_ewald)
    number_of_electrons = header["z_valence"] * len(config["symbols"])
    number_of_occupied = _check_occupied_bands(number_of_electrons, k_bases, kpoints)
    rho_grid = _setup_initial_rho(
        structure_factor, mesh, pseudopotential, volume, grid_shape, g_norm
    )
    rho_core_grid = _setup_core_density(
        use_nlcc, has_nlcc, g_norm, structure_factor, mesh, pseudopotential, volume, grid_shape, npt
    )

    # ---- 循环代际量（全部是驱动局部值，经显式入参/返回值在步骤间传递）---------------------
    drho_history = []
    energy_history = []
    history = []
    converged = False
    previous_energy = None
    single_k = kpoints["nk"] == 1

    # k 并行（wave-2/19）：per-k 的 H 装配 + 对角化是 embarrassingly parallel，用进程池分发；
    # worker 数 ≤ min(n_workers, nk, cpu_count)。``n_workers=1``（默认）不建池（串行基线逐位不变）。
    k_workers = min(n_workers, int(kpoints["nk"]), multiprocessing.cpu_count())
    k_pool = (
        _make_k_pool(k_workers, k_bases, kb_matrices, grid_shape, diagonalize_kernel)
        if k_workers > 1
        else None
    )

    try:
        for iteration in range(1, max_iter + 1):
            rho_g, vh_g = _calc_hartree_potential(rho_grid, pws["g2"], grid_shape, calc_vhartree)
            rho_total_grid, exc_grid, vxc_grid = _calc_xc_grids(
                rho_grid, rho_core_grid, calc_exc_vxc
            )
            potential_g = _assemble_potential(vh_g, vxc_grid, vloc_g, grid_shape)

            evals_all, evecs_all = _solve_eigenvalues(
                k_bases, kb_matrices, potential_g, grid_shape, diagonalize_kernel, k_pool
            )
            occupations, number_of_bands, fermi_energy, entropy = _calc_occupation(
                evals_all,
                number_of_electrons,
                number_of_occupied,
                smearing_sigma,
                smearing_method,
                weights,
                calc_occ_fermi_entropy,
            )

            rho_new_grid = _calc_rho_from_bands(
                k_bases, evecs_all, occupations, number_of_bands, weights, volume, npt,
                grid_shape, calc_rho,
            )
            kinetic_energy = _calc_kinetic_energy(
                k_bases, evecs_all, occupations, number_of_bands, weights
            )
            nonlocal_energy = _calc_nonlocal_energy(
                kb_matrices, evecs_all, occupations, number_of_bands, weights
            )
            band_energy = _calc_band_energy(evals_all, occupations, number_of_bands, weights)
            if symmetry_ops is not None:
                rho_new_grid = _symmetrize_density(
                    rho_new_grid, symmetry_ops, pws["integer_triples"], grid_shape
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
            difference = rho_new_grid - rho_grid
            drho = _calc_drho(difference, cell_volume_per_point, number_of_electrons)
            drho_history.append(drho)
            energy_history.append(total_energy)
            if verbose:
                _print_iteration(iteration, drho, total_energy, free_energy, entropy)

            converged = _check_convergence(drho, free_energy, previous_energy, tol_drho, tol_energy)
            previous_energy = free_energy
            if converged:
                break
            rho_grid, history = _mix_density(
                rho_new_grid, rho_grid, difference, history, mix_method, mix_alpha,
                history_size, mix,
            )
    finally:
        _close_k_pool(k_pool)

    if has_nlcc and not use_nlcc and verbose:
        _print_nlcc_disabled()

    # ---- 力（wave-2/15）：收敛态的 Hellmann-Feynman 显式位置导数（见 abk.scf.forces）----------
    forces = _calc_hellmann_feynman_forces(
        config, positions, volume, pws, grid_shape, rho_new_grid, vxc_grid,
        pseudopotential, mesh, z_valence, g_norm, use_nlcc, has_nlcc, evecs_all,
        occupations, number_of_bands, k_bases, kpoints, atom_charges, calc_forces,
    )
    if symmetry_ops is not None:
        forces = _symmetrize_forces(forces, config, positions, symmetry_ops)

    charge = float(cell_volume_per_point * np.sum(rho_grid))
    return _assemble_result(
        total_energy, free_energy, entropy, fermi_energy, energy_terms, forces, evals_all,
        occupations, kpoints, drho_history, energy_history, converged, charge, rho_grid,
        number_of_electrons, pws, config, single_k,
    )
