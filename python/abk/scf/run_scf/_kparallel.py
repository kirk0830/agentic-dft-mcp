"""k 并行的 worker 组与求解入口（wave-2/19；wave-4/07b-2 改显式并行上下文）。

并行上下文（k 球、KB 矩阵、网格形状、对角化 callable）由 :class:`_KWorkerPool` **显式持有**，
建池时随 ``Process(args=...)`` 交给每个 worker 一次：有 fork 的平台按 COW 继承（不 pickle），
spawn 平台在 ``start()`` 时 pickle 一次。故大数组**只传一次**，每步每 task 只经队列送当步的
``(ik, potential_g)``（长度 ``npt``）。模块内不写任何可变全局——两个不同上下文的池可并存、
交错调用而互不串扰（ADR-0027 禁则 3：并行上下文由调用方持有并传入）。
"""

from __future__ import annotations

import multiprocessing
import queue
import traceback

import numpy as np

from ._dense import _calc_hamiltonian

#: 取结果时的单次等待上限（秒）：只用于在队列暂时为空时轮询 worker 存活，不限制单 k 耗时。
_RESULT_POLL_SECONDS = 1.0
#: ``close()`` 等 worker 自行退出的上限（秒）；超时视为僵死，``terminate`` 回收。
_WORKER_JOIN_TIMEOUT_SECONDS = 30.0


def _check_n_workers(n_workers):
    """校验 ``n_workers``（正整数），非法值尽早报错，不静默回退。"""
    if isinstance(n_workers, bool) or not isinstance(n_workers, (int, np.integer)):
        raise ValueError(f"n_workers must be a positive integer, got {n_workers!r}")
    if int(n_workers) < 1:
        raise ValueError(f"n_workers must be >= 1, got {n_workers!r}")
    return int(n_workers)


def _limit_worker_blas_threads():
    """把本进程的 OpenBLAS 线程数设为 1（best effort，失败静默）。

    k 并行的并行度已经在**进程**层，每个 worker 再开 ``cpu_count`` 个 BLAS 线程只会过度订阅；
    更糟的是 fork 后继承的 BLAS 线程池在子进程里会退化（实测 numpy 2.5 / OpenBLAS 0.3.34：
    283² 的 ``eigh`` 从 ~4 ms 变 ~1.5 s）。非 OpenBLAS 后端 / 加载失败时静默跳过，不影响正确性。
    """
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


def _solve_k_point(state, task):
    """worker 求解入口：装配并对角化一个 k 的哈密顿量，返回 ``(evals, evecs)``。

    ``state`` 是并行上下文（键 ``k_bases`` / ``kb_matrices`` / ``grid_shape`` / ``diagonalize``，
    由调用方显式传入，不经模块全局）；``task = (ik, potential_g)``：``ik`` 是 k 的下标，
    ``potential_g`` 是**当步**的 ``V(G)``（每步由父进程装配一次后传入；长度 ``npt``，pickle
    开销远小于 ``H``）。
    """
    ik, potential_g = task
    hamiltonian = _calc_hamiltonian(
        state["k_bases"][ik], state["kb_matrices"][ik], potential_g, state["grid_shape"]
    )
    return state["diagonalize"](hamiltonian)


def _k_worker_main(state, task_queue, result_queue):
    """worker 进程主体：先钉 BLAS 线程（每 worker 一次），再循环取 task、回结果。

    回传消息是 ``("ok", ik, (evals, evecs))`` 或 ``("error", ik, traceback 文本)``；各 k 独立
    求解，故父进程按 ``ik`` 还原顺序与 ``map`` 保序的结果逐位相同。出错时回传后退出（不静默
    僵尸），剩余 k 由同池其它 worker 继续消化。
    """
    _limit_worker_blas_threads()
    while True:
        task = task_queue.get()
        if task is None:
            return
        ik = task[0]
        try:
            message = ("ok", ik, _solve_k_point(state, task))
        except BaseException:  # noqa: BLE001 —— 错误回传给父进程，不静默吞掉
            message = ("error", ik, traceback.format_exc())
        result_queue.put(message)
        if message[0] != "ok":
            return


class _KWorkerPool:
    """k 并行 worker 组（RAII 资源句柄）：**持**并行上下文 state，own ``processes`` 个子进程。

    生命周期：:func:`_make_k_pool` 构造（启动 worker）→ :meth:`map_k_points`（每迭代一次）→
    :func:`_close_k_pool`（送哨兵、join，僵死则 ``terminate``）。``close`` 之后
    :meth:`map_k_points` 一律 ``RuntimeError``。两实例互不共享任何状态，可并存/交错调用。
    """

    def __init__(self, processes, state):
        if "fork" in multiprocessing.get_all_start_methods():
            context = multiprocessing.get_context("fork")
        else:  # macOS / Windows：spawn，state 按 Process 参数 pickle 一次
            context = multiprocessing.get_context("spawn")
        self._task_queue = context.Queue()
        self._result_queue = context.Queue()
        self._workers = [
            context.Process(
                target=_k_worker_main,
                args=(state, self._task_queue, self._result_queue),
                daemon=True,
            )
            for _ in range(processes)
        ]
        for worker in self._workers:
            worker.start()
        self._closed = False

    def map_k_points(self, potential_g, n_k):
        """分发当步 ``potential_g`` 给 ``n_k`` 个 k，返回按 ``ik`` 升序的 ``(evals, evecs)`` 列表。

        每 task 只送 ``(ik, potential_g)``。先把全部结果收完再报错（避免 worker 在写结果处
        被反压卡住），故错误路径也保持队列干净。
        """
        if self._closed:
            raise RuntimeError("k worker pool is closed")
        for ik in range(n_k):
            self._task_queue.put((ik, potential_g))
        solutions = [None] * n_k
        failure = None
        for _ in range(n_k):
            status, ik, payload = self._receive()
            if status == "ok":
                solutions[ik] = payload
            elif failure is None:
                failure = (ik, payload)
        if failure is not None:
            raise RuntimeError(f"k worker failed at ik={failure[0]}:\n{failure[1]}")
        return solutions

    def _receive(self):
        """取一条 worker 结果；队列暂时空时轮询存活，全部 worker 已退出仍无结果则报错。"""
        while True:
            try:
                return self._result_queue.get(timeout=_RESULT_POLL_SECONDS)
            except queue.Empty:
                if not any(worker.is_alive() for worker in self._workers):
                    raise RuntimeError("k worker pool: all workers exited without a result")

    def close(self):
        """回收全部 worker（幂等）：送哨兵 → join，超时说明僵死则 ``terminate``。"""
        if self._closed:
            return
        self._closed = True
        for _ in self._workers:
            try:
                self._task_queue.put(None)
            except (ValueError, OSError):
                break
        for worker in self._workers:
            worker.join(timeout=_WORKER_JOIN_TIMEOUT_SECONDS)
            if worker.is_alive():
                worker.terminate()
                worker.join()
        for channel in (self._task_queue, self._result_queue):
            channel.cancel_join_thread()
            channel.close()


def _make_k_pool(processes, k_bases, kb_matrices, grid_shape, diagonalize_kernel):
    """建 k 并行池：并行上下文在建池时**显式**交给每个 worker（fork COW / spawn pickle 一次）。"""
    state = {
        "k_bases": k_bases,
        "kb_matrices": kb_matrices,
        "grid_shape": grid_shape,
        "diagonalize": diagonalize_kernel,
    }
    return _KWorkerPool(processes, state)


def _close_k_pool(pool):
    """回收 k 池（``None`` 时是空操作）。"""
    if pool is not None:
        pool.close()
