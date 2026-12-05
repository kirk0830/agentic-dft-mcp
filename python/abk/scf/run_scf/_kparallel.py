"""k 并行的进程池与 worker 入口（wave-2/19；本包保留其行为逐位不变，重构归 wave-4/07）。

``_K_WORKER_STATE`` 是 **fork-COW 的 worker 上下文收据**：由 ``Pool(initializer=...)`` 的
initargs **显式传入**每个子进程，不是进程级配置全局（ADR-0027 禁则 3/6：并行域作显式上下文）。
worker 入口 :func:`_solve_k_point` 是模块级函数，multiprocessing 按引用 pickle，故 fork（COW
继承静态状态）与 spawn（initializer 参数 pickle 一次）都能用。
"""

from __future__ import annotations

import multiprocessing

import numpy as np

from ._dense import _calc_hamiltonian


def _check_n_workers(n_workers):
    """校验 ``n_workers``（正整数），非法值尽早报错，不静默回退。"""
    if isinstance(n_workers, bool) or not isinstance(n_workers, (int, np.integer)):
        raise ValueError(f"n_workers must be a positive integer, got {n_workers!r}")
    if int(n_workers) < 1:
        raise ValueError(f"n_workers must be >= 1, got {n_workers!r}")
    return int(n_workers)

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
