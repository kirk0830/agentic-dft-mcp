"""稠密哈密顿量的原语（本包不重写；矩阵自由策略在 wave-4/06 另立同契约实现）。

``_calc_potential_matrix`` / ``_calc_hamiltonian`` 是 dense 路径的全部装配前处理；串行驱动与
k 并行 worker（:mod:`._kparallel`）调**同一个** :func:`_calc_hamiltonian`，故并行结果与串行
逐位相同（``eigh`` 对同一输入确定性输出）。``_solve_k_point_local`` 是"本进程解一个 k"的薄壳，
与 worker 侧 :func:`._kparallel._solve_k_point` 同一数值路径。
"""

from __future__ import annotations

import numpy as np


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


def _solve_k_point_local(basis, kb_matrix, potential_g, grid_shape, diagonalize_kernel):
    """本进程解一个 k 的哈密顿量（与 worker 侧 :func:`_solve_k_point` 同一数值路径）。"""
    return diagonalize_kernel(_calc_hamiltonian(basis, kb_matrix, potential_g, grid_shape))
