"""本征求解步骤（**唯一分派点**）：``(evals_all, evecs_all)`` 契约，策略在此分派。

两种策略的返回契约**逐项相同**：``evals_all[ik]`` 是升序一维本征值（Hartree），``evecs_all[ik]``
是 ``(ng, nband)`` 的**列矢**矩阵（与 ``diagonalize`` 的输出约定一致，下游
:func:`._occupation._occupied_bands` 取 ``[:, :nband].T``）。差别只在**长度**：矩阵自由策略只给
最低 ``nband`` 个本征对（ADR-0023/0025），稠密策略给全 ``ng`` 个（golden）。

- :attr:`EigensolverStrategy.MATRIX_FREE`（**生产默认**，ADR-0017 翻转）：逐 k
  ``hpsi`` + Rayleigh-Ritz + block Davidson（:mod:`._matrixfree`），**永不物化 ng×ng**。
- :attr:`EigensolverStrategy.DENSE`（**降级 golden**，ADR-0023）：装配 ``ng×ng`` ``H``
  （:func:`._dense._calc_hamiltonian`）后全谱对角化（注入的 ``diagonalize_kernel``）；小 ng 测试
  对照与未来原子基（NAO）路线用，**永不是 PW 生产路径**。

**自旋**（ADR-0032 决策2/5）：``potential_g`` 可以是 ``(npt,)``（nspin=1）或 ``(npt,nspin)``
（共线自旋，通道末轴）。自旋时**外层按通道循环**、每通道各自独立求解（per-(k,spin) 独立
对角化：``apply_h`` 每通道各捕获自己的势，``davidson``/``rayleigh_ritz``/``hpsi`` kernel
一字不改），返回值多一层自旋轴——``evals_all[ispin][ik]`` / ``evecs_all[ispin][ik]``，与占据
契约 ``(nspin, nk, nbands)`` 对齐。``nspin=1``（含 ``(npt,1)`` 堆叠）**不包**自旋层，返回
契约与既有逐位相同。

策略是**枚举值参数**（ADR-0027 禁则 5：禁字符串字面量分派，拼错不得静默落默认），未知值立即
``ValueError``。变体只差"用哪套求解器"（禁则 2：参数化而非复制驱动主循环）。
"""

from __future__ import annotations

from enum import Enum

from ..davidson import DEFAULT_ENERGY_TOLERANCE
from ._dense import _solve_k_point_local
from ._matrixfree import _solve_matrixfree_all
from ._potential import _check_spin_grid


class EigensolverStrategy(Enum):
    """本征求解策略（值是标签，分派只比较枚举成员本身）。"""

    DENSE = "dense"
    MATRIX_FREE = "matrix_free"


def _check_eigensolver(eigensolver):
    """校验策略参数是 :class:`EigensolverStrategy` 成员（禁则 5：字符串拼错不得静默落默认）。"""
    if not isinstance(eigensolver, EigensolverStrategy):
        raise ValueError(
            f"eigensolver must be an EigensolverStrategy member "
            f"(DENSE / MATRIX_FREE), got {eigensolver!r}"
        )
    return eigensolver


def _split_spin_channels(potential_g):
    """把势按自旋通道切开：``(npt,)`` → ``[V]``；``(npt,nspin)`` → ``nspin`` 个通道视图。

    通道末轴是唯一规范索引序（ADR-0032 决策2）。返回的是**视图**：每个通道求解器各自捕获
    自己那一列（闭包单势契约，ADR-0009），不复制整份势。
    """
    values, nspin = _check_spin_grid(potential_g, "potential_g")
    if nspin == 1:
        return [values if values.ndim == 1 else values[:, 0]]
    return [values[:, ispin] for ispin in range(nspin)]


def _split_previous_evecs(evecs_previous, nspin):
    """上一代本征矢按通道切开（``nspin=1`` 时原样返回：暖启动行序/契约逐位不变）。

    首代 ``None`` 广播成每通道一个 ``None``；自旋时 ``evecs_previous`` 是上一代 ``evecs_all``
    （每通道一个逐 k 列表），不是单层逐 k 列表；层数不符立即 ``ValueError``（不静默把第 0 个
    k 当第 1 个通道）。
    """
    if evecs_previous is None:
        return [None] * nspin
    if nspin == 1:
        return [evecs_previous]
    if len(evecs_previous) != nspin or not all(
        isinstance(entry, (list, tuple)) for entry in evecs_previous
    ):
        raise ValueError(
            f"evecs_previous for nspin={nspin} must be a per-channel list of {nspin} "
            f"per-k lists (evecs_all from the previous iteration), got {type(evecs_previous)}"
        )
    return list(evecs_previous)


def _solve_eigenvalues(
    k_bases,
    kb_data,
    potential_g,
    grid_shape,
    diagonalize_kernel,
    k_pool,
    eigensolver,
    nband,
    evecs_previous,
    volume,
    davidson_kernel,
    energy_tolerance=DEFAULT_ENERGY_TOLERANCE,
):
    """本征求解步骤（每迭代一次）：返回 ``(evals_all, evecs_all, diagnostics)``，k 顺序不变。

    自旋时（``potential_g`` 为 ``(npt,nspin)``）返回多一层自旋轴：``evals_all[ispin][ik]`` /
    ``evecs_all[ispin][ik]`` / ``diagnostics[ispin][ik]``（各通道独立求解，见模块文档）；
    ``potential_g`` 为 ``(npt,)`` 时返回契约与既有逐位相同（不包自旋层）。``diagnostics`` 是
    矩阵自由路径的逐 k 本征诊断（逐带收敛位/残差范数/迭代数/NOT_CONVERGED 标志，ADR-0083 D7）；
    稠密策略无迭代判据，该项为 ``None``。

    Args
        k_bases: 各 k 的平面波球（``enumerate_planewaves_at_k`` 的输出）。
        kb_data: KB 静态数据，逐 k 一项；内容随策略变——稠密是 ``ng×ng`` 算符
            （``calc_kb_operator``），矩阵自由是 ``(P, C)`` 分解（``calc_kb_factorization``）。
        potential_g: 当步总势 ``V(G)``（展平 FFT 网格，各 k 共用）：``(npt,)`` 单通道或
            ``(npt,nspin)`` 自旋堆叠（通道末轴）。
        grid_shape: ``enumerate_planewaves(...)["grid_shape"]``。
        diagonalize_kernel: 稠密策略的 ``(ng×ng) → (evals, evecs)`` 注入点。
        k_pool: k 进程池（稠密策略专用；矩阵自由策略本卡串行，故传 ``None``）。
        eigensolver: :class:`EigensolverStrategy` 成员（分派依据）。
        nband: 每 k 请求的能带数（矩阵自由策略用；稠密策略给全谱，忽略此项）。
        evecs_previous: 上一代 ``evecs_all``（暖启动，矩阵自由策略用；``None`` = 首代）。
            自旋时按通道嵌套（``[ispin][ik]``），与返回值同形。
        volume: 晶胞体积（Bohr³；矩阵自由 KB 的 ``1/Ω``）。
        davidson_kernel: 矩阵自由策略的 ``davidson`` 注入点。
        energy_tolerance: 矩阵自由策略的 Davidson ``|Δε|`` 门（Hartree，ADR-0083 D11：参考驱动
            每步由 :func:`adm.scf.schedule.get_davidson_conv_thr` 调度；缺省 = kernel 缺省）。
    """
    channels = _split_spin_channels(potential_g)
    previous = _split_previous_evecs(evecs_previous, len(channels))
    solutions = [
        _solve_eigenvalues_channel(
            k_bases,
            kb_data,
            channels[ispin],
            grid_shape,
            diagonalize_kernel,
            k_pool,
            eigensolver,
            nband,
            previous[ispin],
            volume,
            davidson_kernel,
            energy_tolerance,
        )
        for ispin in range(len(channels))
    ]
    if len(channels) == 1:
        return solutions[0]
    return (
        [solution[0] for solution in solutions],
        [solution[1] for solution in solutions],
        [solution[2] for solution in solutions],
    )


def _solve_eigenvalues_channel(
    k_bases,
    kb_data,
    potential_g,
    grid_shape,
    diagonalize_kernel,
    k_pool,
    eigensolver,
    nband,
    evecs_previous,
    volume,
    davidson_kernel,
    energy_tolerance=DEFAULT_ENERGY_TOLERANCE,
):
    """单通道本征求解（``potential_g`` 是 ``(npt,)`` 的一份势）：按策略分派。"""
    if eigensolver is EigensolverStrategy.MATRIX_FREE:
        return _solve_matrixfree_all(
            k_bases,
            kb_data,
            potential_g,
            grid_shape,
            volume,
            nband,
            evecs_previous,
            davidson_kernel,
            energy_tolerance,
        )
    evals_all, evecs_all = _solve_dense_all(
        k_bases, kb_data, potential_g, grid_shape, diagonalize_kernel, k_pool
    )
    return evals_all, evecs_all, None


def _solve_dense_all(k_bases, kb_matrices, potential_g, grid_shape, diagonalize_kernel, k_pool):
    """稠密策略：逐 k 装配 ``H`` 再全谱对角化，返回 ``(evals_all, evecs_all)``（各 ``ng``）。

    ``k_pool is None`` 在本进程串行（与引入 k 并行前逐位相同）；否则把 ``(ik, potential_g)``
    分发给 worker，并由池按 ``ik`` 还原顺序，故 k 求和顺序与串行一致。并行上下文（k 球 / KB
    矩阵 / 对角化 kernel）由池显式持有，本函数只送当步的势。
    """
    if k_pool is None:
        solutions = [
            _solve_k_point_local(basis, kb_matrix, potential_g, grid_shape, diagonalize_kernel)
            for basis, kb_matrix in zip(k_bases, kb_matrices)
        ]
    else:
        solutions = k_pool.map_k_points(potential_g, len(k_bases))
    return [solution[0] for solution in solutions], [solution[1] for solution in solutions]
