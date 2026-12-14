"""MPI 计算服务器线程配额策略（唯一实现；ADR-0041 D5/D8，机制 G 反重复实现）。

默认配额口径：``P（ranks） × blas（每 rank BLAS 线程） × fft（每 rank FFTW planner 线程） ≤ budget``。
- ``budget``：环境变量 ``ADM_THREAD_BUDGET``（正整数）优先；未设置或空白时退回
  ``os.cpu_count()``（本机为 12；``cpu_count()`` 返回 ``None`` 时按 1 处理）。
  ``ADM_THREAD_BUDGET`` 非正整数显式抛 ``ValueError``（fail-fast，不静默改变配额）。
- ``OPENBLAS_NUM_THREADS`` / ``OMP_NUM_THREADS`` / ``MKL_NUM_THREADS`` 三键由
  :func:`default_rank_env` 统一设置；调用方显式给出的 env 覆盖默认值
  （:func:`merge_rank_env`），但若显式线程数令 ``P × blas × fft > budget``：
  默认发 ``RuntimeWarning``；环境变量 ``ADM_THREAD_STRICT=1`` 时升级为 ``ValueError``。
- :func:`set_current_process_blas_threads` 是进程内 OpenBLAS 线程数 ctypes setter 的**唯一实现**
  （k 并行 worker 经 ``adm.scf.run_scf._kparallel._limit_worker_blas_threads`` 薄包装调用）。
- :func:`resolve_process_blas_threads` 按 OpenBLAS env 优先级解析当前进程实际线程数；
  :func:`assert_no_oversubscription` 是并行线程超订 fail-fast 校验的**唯一实现**
  （runner 与 ``tests/python/conftest.py`` guard 共用同一口径）。
"""

from __future__ import annotations

import operator
import os
import warnings
from collections.abc import Mapping

#: 线程配额相关的三个 BLAS/OMP 环境变量（三键同值）。
THREAD_ENV_KEYS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
#: OpenBLAS 实际读取线程数的环境变量优先级（OPENBLAS > GOTO > OMP > 默认 cpu_count）。
BLAS_THREAD_ENV_PRIORITY = ("OPENBLAS_NUM_THREADS", "GOTO_NUM_THREADS", "OMP_NUM_THREADS")
#: CPU 预算环境变量（正整数；缺省用 ``os.cpu_count()``）。
BUDGET_ENV = "ADM_THREAD_BUDGET"
#: 严格模式开关（``"1"`` 时超预算由 warning 升级为 ``ValueError``）。
STRICT_ENV = "ADM_THREAD_STRICT"
#: OpenBLAS 线程 setter 符号名（按序探测；覆盖经典 / 64 位 / scipy 发行版）。
_BLAS_THREAD_SETTERS = (
    "openblas_set_num_threads",
    "openblas_set_num_threads64_",
    "scipy_openblas_set_num_threads",
)


def _require_positive_int(name: str, value: object) -> int:
    """校验正整数（排除 ``bool``），非法抛 ``ValueError``。"""
    if isinstance(value, bool):
        raise ValueError(f"{name} 必须是正整数（收到 {value!r}）")
    try:
        integer = operator.index(value)
    except TypeError as error:
        raise ValueError(f"{name} 必须是正整数（收到 {value!r}）") from error
    if integer < 1:
        raise ValueError(f"{name} 必须是正整数（收到 {value!r}）")
    return int(integer)


def resolve_cpu_budget() -> int:
    """解析 CPU 预算：``ADM_THREAD_BUDGET``（正整数）优先，否则 ``os.cpu_count()``。

    缺省/空白（含仅空白字符串）→ ``max(1, os.cpu_count() or 1)``；
    显式给出但非正整数（``0`` / 负数 / 非数字）→ 抛 ``ValueError``。
    """
    raw = os.environ.get(BUDGET_ENV)
    if raw is None or not raw.strip():
        return max(1, int(os.cpu_count() or 1))
    try:
        budget = int(raw.strip())
    except ValueError as error:
        raise ValueError(f"{BUDGET_ENV} 必须是正整数（收到 {raw!r}）") from error
    if budget < 1:
        raise ValueError(f"{BUDGET_ENV} 必须是正整数（收到 {raw!r}）")
    return budget


class ThreadOversubscriptionError(ValueError):
    """并行线程超订 fail-fast 异常（``workers × threads_per_worker > budget``）。"""


def _default_thread_count() -> int:
    """本机默认线程数：``max(1, os.cpu_count() or 1)``。"""
    return max(1, int(os.cpu_count() or 1))


def resolve_process_blas_threads(env: Mapping[str, str] | None = None) -> int:
    """解析当前进程实际会使用的 OpenBLAS 线程数（只读 env，不加载 numpy/OpenBLAS）。

    优先级：``OPENBLAS_NUM_THREADS`` > ``GOTO_NUM_THREADS`` > ``OMP_NUM_THREADS`` >
    ``max(1, os.cpu_count() or 1)``。按优先级取第一个**已设置**的 env 键：
    其值为正整数时直接采用；未设置、``0``/负数或非数字（含空白）时回落默认
    ``max(1, os.cpu_count() or 1)``。``env`` 缺省读 ``os.environ``。
    """
    source = os.environ if env is None else env
    default = _default_thread_count()
    for key in BLAS_THREAD_ENV_PRIORITY:
        if key not in source:
            continue
        try:
            value = int(str(source[key]).strip())
        except ValueError:
            return default
        if value < 1:
            return default
        return value
    return default


def assert_no_oversubscription(
    workers: int,
    threads_per_worker: int | None = None,
    budget: int | None = None,
    *,
    context: str = "",
) -> tuple[int, int, int]:
    """校验并行线程配额 ``workers × threads_per_worker ≤ budget``（fail-fast 唯一实现）。

    - ``workers`` 必须为正整数（非法抛 ``ValueError``）；
    - ``threads_per_worker`` 缺省用 :func:`resolve_process_blas_threads`，显式给出须为正整数；
    - ``budget`` 缺省用 :func:`resolve_cpu_budget`，显式给出须为正整数；
    - 超限抛 :class:`ThreadOversubscriptionError`（消息含 workers / threads_per_worker /
      总线程 / budget / 当前相关 env var / 修复建议）；通过返回
      ``(workers, threads_per_worker, budget)``。
    """
    workers_value = _require_positive_int("workers", workers)
    threads_value = (
        resolve_process_blas_threads()
        if threads_per_worker is None
        else _require_positive_int("threads_per_worker", threads_per_worker)
    )
    budget_value = (
        resolve_cpu_budget() if budget is None else _require_positive_int("budget", budget)
    )
    total = workers_value * threads_value
    if total <= budget_value:
        return workers_value, threads_value, budget_value
    env_snapshot = ", ".join(
        f"{key}={os.environ.get(key)!r}"
        for key in (*BLAS_THREAD_ENV_PRIORITY, "MKL_NUM_THREADS", BUDGET_ENV)
    )
    where = f"（{context}）" if context else ""
    raise ThreadOversubscriptionError(
        f"线程超订（oversubscription）{where}：workers={workers_value} × "
        f"threads_per_worker={threads_value} = total={total} > budget={budget_value}；"
        f"当前 env：{env_snapshot}；修复建议：为并行 worker 注入线程配额"
        f"（如 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 或设 "
        f"ADM_TEST_WORKER_THREADS=1），降低 workers（如 pytest -n 或 ADM_TEST_JOBS_*），"
        f"或提高 {BUDGET_ENV}"
    )


def rank_blas_threads(ranks: int, n_threads: int = 1, budget: int | None = None) -> int:
    """每 rank 的 BLAS 线程配额：``max(1, budget // (ranks * n_threads))``。

    ``ranks`` 与 ``n_threads`` 必须 ≥ 1（非法抛 ``ValueError``）；``budget`` 缺省时经
    :func:`resolve_cpu_budget` 解析（``ADM_THREAD_BUDGET`` 或 ``os.cpu_count()``），
    显式给出时也必须是正整数。除法向下取整，下限 1（``ranks * n_threads > budget`` 时仍给 1）。
    """
    ranks_value = _require_positive_int("ranks", ranks)
    fft_threads = _require_positive_int("n_threads", n_threads)
    budget_value = (
        resolve_cpu_budget() if budget is None else _require_positive_int("budget", budget)
    )
    return max(1, budget_value // (ranks_value * fft_threads))


def default_rank_env(
    ranks: int, n_threads: int = 1, budget: int | None = None
) -> dict[str, str]:
    """默认 per-rank 线程 env：三键（OPENBLAS/OMP/MKL）同值 = :func:`rank_blas_threads`。"""
    threads = str(rank_blas_threads(ranks, n_threads, budget))
    return {key: threads for key in THREAD_ENV_KEYS}


def merge_rank_env(
    caller_env: Mapping[str, str] | None,
    ranks: int,
    n_threads: int = 1,
    budget: int | None = None,
) -> dict[str, str]:
    """合并默认线程配额与调用方 env（返回新 dict，不原地改 ``caller_env``）。

    规则：
    - 默认配额（:func:`default_rank_env`）打底，``caller_env`` 的显式键覆盖（含其它自定义键）；
    - 非整数显式线程值按原字符串保留、不参与配额计算、不崩溃；
    - 若 ``caller_env`` 显式设置线程数且 ``ranks × blas × n_threads > budget``：
      默认 ``warnings.warn(..., RuntimeWarning)``（消息含 P / blas / fft / budget 数值）；
      若环境变量 ``ADM_THREAD_STRICT=1`` 则抛 ``ValueError``。
    """
    ranks_value = _require_positive_int("ranks", ranks)
    fft_threads = _require_positive_int("n_threads", n_threads)
    budget_value = (
        resolve_cpu_budget() if budget is None else _require_positive_int("budget", budget)
    )
    caller = {} if caller_env is None else dict(caller_env)
    merged = default_rank_env(ranks_value, fft_threads, budget_value)
    for key, value in caller.items():
        merged[str(key)] = str(value)

    violation: tuple[int, str, int] | None = None
    for key in THREAD_ENV_KEYS:
        if key not in caller:
            continue
        try:
            explicit_threads = int(str(caller[key]).strip())
        except ValueError:
            continue  # 非整数显式值：原样保留（已在 merged 中），不做配额判定
        product = ranks_value * explicit_threads * fft_threads
        if product > budget_value and (violation is None or product > violation[0]):
            violation = (product, key, explicit_threads)

    if violation is not None:
        product, key, explicit_threads = violation
        message = (
            f"MPI 线程配额超预算：P={ranks_value} × blas={explicit_threads} "
            f"× fft={fft_threads} = {product} > budget={budget_value} "
            f"（caller 显式设置 {key}={caller[key]!r}；可设 {STRICT_ENV}=1 升级为错误）"
        )
        if os.environ.get(STRICT_ENV) == "1":
            raise ValueError(message)
        warnings.warn(message, RuntimeWarning, stacklevel=2)
    return merged


def set_current_process_blas_threads(n: int) -> bool:
    """把**当前进程**的 OpenBLAS 线程数设为 ``n``（best effort；唯一 ctypes 实现）。

    按 ``libopenblas.so.0`` / ``libopenblas.so`` / ``ctypes.util.find_library("openblas")``
    顺序尝试加载；命中任一 setter 符号（``openblas_set_num_threads`` /
    ``openblas_set_num_threads64_`` / ``scipy_openblas_set_num_threads``）即设置并返回 ``True``。
    库缺失、符号缺失或调用失败时返回 ``False``（不抛错，不影响正确性）。
    ``n`` 须为正整数（非法抛 ``ValueError``）。
    """
    threads = _require_positive_int("n", n)
    import ctypes
    import ctypes.util

    candidates = ["libopenblas.so.0", "libopenblas.so"]
    found = ctypes.util.find_library("openblas")
    if found and found not in candidates:
        candidates.append(found)
    for candidate in candidates:
        try:
            library = ctypes.CDLL(candidate)
        except OSError:
            continue
        for name in _BLAS_THREAD_SETTERS:
            if not hasattr(library, name):
                continue
            try:
                getattr(library, name)(threads)
            except (OSError, ctypes.ArgumentError):
                continue
            return True
    return False
