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

策略是**枚举值参数**（ADR-0027 禁则 5：禁字符串字面量分派，拼错不得静默落默认），未知值立即
``ValueError``。变体只差"用哪套求解器"（禁则 2：参数化而非复制驱动主循环）。
"""

from __future__ import annotations

from enum import Enum

from ._dense import _solve_k_point_local
from ._kparallel import _solve_k_point
from ._matrixfree import _solve_matrixfree_all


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
):
    """本征求解步骤（每迭代一次）：返回 ``(evals_all, evecs_all)``，k 顺序不变。

    Args
        k_bases: 各 k 的平面波球（``enumerate_planewaves_at_k`` 的输出）。
        kb_data: KB 静态数据，逐 k 一项；内容随策略变——稠密是 ``ng×ng`` 算符
            （``calc_kb_operator``），矩阵自由是 ``(P, C)`` 分解（``calc_kb_factorization``）。
        potential_g: 当步总势 ``V(G)``（展平 FFT 网格，各 k 共用）。
        grid_shape: ``enumerate_planewaves(...)["grid_shape"]``。
        diagonalize_kernel: 稠密策略的 ``(ng×ng) → (evals, evecs)`` 注入点。
        k_pool: k 进程池（稠密策略专用；矩阵自由策略本卡串行，故传 ``None``）。
        eigensolver: :class:`EigensolverStrategy` 成员（分派依据）。
        nband: 每 k 请求的能带数（矩阵自由策略用；稠密策略给全谱，忽略此项）。
        evecs_previous: 上一代 ``evecs_all``（暖启动，矩阵自由策略用；``None`` = 首代）。
        volume: 晶胞体积（Bohr³；矩阵自由 KB 的 ``1/Ω``）。
        davidson_kernel: 矩阵自由策略的 ``davidson`` 注入点。
    """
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
        )
    return _solve_dense_all(k_bases, kb_data, potential_g, grid_shape, diagonalize_kernel, k_pool)


def _solve_dense_all(k_bases, kb_matrices, potential_g, grid_shape, diagonalize_kernel, k_pool):
    """稠密策略：逐 k 装配 ``H`` 再全谱对角化，返回 ``(evals_all, evecs_all)``（各 ``ng``）。

    ``k_pool is None`` 在本进程串行（与引入 k 并行前逐位相同）；否则把 ``(ik, potential_g)``
    分发给 worker（``map`` 保序，故 k 求和顺序与串行一致）。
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
