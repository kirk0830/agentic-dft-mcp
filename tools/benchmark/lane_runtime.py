"""两轨（threads / MPI）的 Session 构造与收尾 + 每调用 FFT 核微基准（16a-7-T6/T4）。

从 :mod:`tools.benchmark.timing` **机械拆出**（ADR-0028 500 代码行门），零逻辑改动：本模块只管
"按 lane 怎么建/收 session"与"该 lane 下一次 FFT 原语多贵"；相位计时包装、单跑、正确性判据、
多步复用仍在 ``timing``。``timing`` 反向重导出这里的三个名字，故 ``timing.session_options`` /
``timing.measure_fft_kernel`` 的调用方（matrix / mpi_measure / 测试）无需改动。

两轨口径差异（诚实标注，不互比）：MPI 轨每次视图访问都是一次锁步 RPC + ``FETCH_FIELD`` 归并，
threads 轨是零拷贝视图；故 MPI 的"每次原语多贵"包含 socket 往返与数据面搬运，threads 不包含。
"""

from __future__ import annotations

import time
from typing import Any, Callable

import numpy as np


def session_options(
    n_threads: int, ranks: int | None = None, env: dict[str, str] | None = None
) -> dict:
    """两轨的 ``Session(...)`` 构造参数：``ranks`` 缺省 = threads 轨（原样），给了 = MPI 轨。

    threads 轨的 FFTW 线程是构造参数 ``n_threads``（进程级 planner，T6 口径不变）；MPI 轨的
    per-rank 配额（BLAS/FFTW 线程）只能经 ``env`` 注入 server 子进程（ADR-0041 D6/D8），facade
    不接受 ``n_threads`` 转发（M3b 冻结面），故每 rank 的 FFTW planner 线程固定 1。
    """
    if ranks is None:
        return {"backend": "threads", "n_threads": int(n_threads)}
    return {"backend": "mpi", "n_ranks": int(ranks), "env": dict(env or {})}


def close_session(session: Any) -> None:
    """``clean`` + MPI 轨的进程收尾；threads 轨无 ``close``，行为与直接 ``clean()`` 相同。

    facade 只公开 ``clean()``（M3b 冻结面），而一个 (负载, 配置) 子进程里要建多次 session
    （warm-up + reps + 门），MPI 的 ``mpirun`` 子进程若不显式停机就会累积到进程退出（atexit 才兜底）。
    故 harness 直接调到实现层的 ``close``（backend 无关探测，不碰生产）。
    """
    impl = getattr(session, "_impl", session)
    try:
        if not impl.closed:
            impl.clean()
    finally:
        close = getattr(impl, "close", None)
        if close is not None:
            close()


def measure_fft_kernel(
    config: dict,
    n_threads: int,
    *,
    ranks: int | None = None,
    env: dict[str, str] | None = None,
) -> dict:
    """FFT 核微基准：同网格上 C++ 驻留 FFTW vs numpy pocketfft（同线程配置子进程内测）。

    ``ranks`` 给了走 MPI 轨，此时**口径不同**（结果里 ``lane`` / ``rpc_included`` 标注）：每次
    ``session.g_to_grid`` / ``grid_to_g`` 都是一次锁步 RPC + 输出场 ``FETCH_FIELD`` 归并，故毫秒数
    含 socket 往返与 gather/scatter 数据面；且 ``rho_complex[:] = 1.0`` 只写本地快照，server 驻留
    缓冲仍是它自己的内容（本例全零）——两轨的毫秒数**不互比**，各自只说明"该 backend 下每调用多贵"。
    """
    from adm.scf.kpoints import enumerate_kpoints
    from adm.scf.planewave import (
        enumerate_planewaves,
        fft_g_to_grid,
        fft_grid_to_g,
    )
    from adm.session import Session

    pws = enumerate_planewaves(config["cell"], config["cutoff_hartree"])
    kpoints = enumerate_kpoints(config["kmesh"], pws["reciprocal"])
    session = Session(**session_options(n_threads, ranks, env))
    try:
        session.setup(
            np.asarray(config["cell"], dtype=np.float64).ravel(),
            float(config["cutoff_hartree"]),
            np.asarray(kpoints["k_cart"], dtype=np.float64),
        )
        session.allocate_rho()
        session.allocate_potential()
        session.push_rho_complex(np.ones_like(np.asarray(session.rho_complex())))
        session.push_rho_g(np.ones_like(np.asarray(session.rho_g())))
        rho_complex = session.rho_complex()
        rho_g = session.rho_g()
        npt = int(np.asarray(rho_complex).size)
        grid_shape = (int(session.ngrid_x), int(session.ngrid_y), int(session.ngrid_z))
        numpy_grid = np.ones(npt, dtype=np.complex128)
        reps = max(5, min(20, 400000 // max(npt, 1)))

        def _bench(function: Callable[[], Any]) -> float:
            function()
            start = time.perf_counter()
            for _ in range(reps):
                function()
            return (time.perf_counter() - start) / reps * 1e3

        result = {
            "npt": npt,
            "grid_shape": list(grid_shape),
            "threads": int(n_threads),
            "reps": int(reps),
            "resident_g_to_grid_ms": _bench(lambda: session.g_to_grid(rho_g, rho_complex)),
            "resident_grid_to_g_ms": _bench(lambda: session.grid_to_g(rho_complex, rho_g)),
            "numpy_ifftn_ms": _bench(lambda: fft_g_to_grid(numpy_grid, grid_shape)),
            "numpy_fftn_ms": _bench(lambda: fft_grid_to_g(numpy_grid, grid_shape)),
        }
        if ranks is not None:
            # MPI 轨加测 None 哨兵（驻留默认缓冲，只发/收必要的那一份）：与显式操作数的差就是
            # 输入场下发/本地拷贝的代价，用来把"纯 FFT + 输出 gather"从"传输入"里分出来。
            result["resident_g_to_grid_none_ms"] = _bench(lambda: session.g_to_grid(None, None))
            result["resident_grid_to_g_none_ms"] = _bench(lambda: session.grid_to_g(None, None))
            result["lane"] = "mpi"
            result["ranks"] = int(ranks)
            result["rpc_included"] = True
    finally:
        close_session(session)
    result["kernel_speedup_R_to_G"] = (
        result["numpy_fftn_ms"] / result["resident_grid_to_g_ms"]
        if result["resident_grid_to_g_ms"]
        else None
    )
    result["kernel_speedup_G_to_R"] = (
        result["numpy_ifftn_ms"] / result["resident_g_to_grid_ms"]
        if result["resident_g_to_grid_ms"]
        else None
    )
    return result
