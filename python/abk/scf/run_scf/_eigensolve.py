"""本征求解步骤（**唯一分派点**）：``(evals_all, evecs_all)`` 契约，策略在此分派。

默认策略 = 稠密（:func:`._dense._calc_hamiltonian` + 注入的 ``diagonalize_kernel``）；变体只差
"在哪算"（本进程串行 / k 进程池）。wave-4/06 的矩阵自由策略以同一 ``(evals_all, evecs_all)``
契约新增实现、由本函数分派，驱动与返回契约不变（ADR-0027 禁则 2：变体参数化非副本）。
"""

from __future__ import annotations

from ._dense import _solve_k_point_local
from ._kparallel import _solve_k_point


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
