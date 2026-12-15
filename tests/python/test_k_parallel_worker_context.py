"""k 并行 worker 显式上下文自测（任务卡 wave-4/07b-2；决策依据 ADR-0027 禁则 3）。

被测：
- ``python/adm/scf/run_scf/_kparallel.py`` 的 :func:`_solve_k_point`（**显式**收并行上下文 state，
  不再读模块全局）与 :class:`_KWorkerPool`（``_make_k_pool`` / ``map_k_points`` / ``_close_k_pool``）；
- 可重入性：两个不同 state 的池并存、交错调用互不串扰；``close`` 后拒绝再用。

期望值来源（不是实现自证）：
- 同进程内 ``_solve_k_point`` 与既有串行薄壳 ``_solve_k_point_local`` 走同一 ``_calc_hamiltonian``
  + 同一 ``diagonalize``（两者都在本进程、同一 BLAS 线程数），故结果**逐位相同**；
- worker 侧把 BLAS 线程钉到 1（既有生产行为），故"池 vs 本进程串行"只到 1e-12 量级——若上下文
  串扰，差异是 O(1) 量级，远超该容差；
- 同一 state 的两轮/两个池结果逐位相同（``eigh`` 对同一输入确定）。

运行（abk-py 环境）：
    micromamba run -n abk-py python -m pytest tests/python/test_k_parallel_worker_context.py
"""

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))

from adm.scf import diagonalize  # noqa: E402  (须在 sys.path 修正后导入)
from adm.scf.run_scf import _kparallel  # noqa: E402
from adm.scf.run_scf._dense import _solve_k_point_local  # noqa: E402
from adm.scf.run_scf._kparallel import (  # noqa: E402
    _close_k_pool,
    _make_k_pool,
    _solve_k_point,
)

#: 合成上下文的最小网格：``|G+k|²`` 与势矩阵只要求三元组在网格内可取模。
GRID_SHAPE = (4, 4, 4)
#: 每个 k 的球内三元组（含非零分量，使 ``V(G_i − G_j)`` 取到不同网格点而非全同一个值）。
SPHERE_TRIPLES = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]])
#: 每 k 的能带数 = 平面波数（稠密策略给全谱）。
NG = len(SPHERE_TRIPLES)


def potential_grid(seed=7):
    """当步势 ``V(G)``（展平 FFT 网格，长度 ``prod(GRID_SHAPE)``），固定种子保证可复现。"""
    return np.random.default_rng(seed).random(int(np.prod(GRID_SHAPE)))


def worker_state(k_shift=0.0, kb_scale=0.0):
    """造一个可 pickle 的并行上下文：3 个 k、``ng=3``、网格 ``4³``。

    ``k_shift`` / ``kb_scale`` 用来区分两个上下文——若池之间串扰，本征值会直接换成本另一份
    （差异 O(1)），不会被浮点容差吞掉。
    """
    kinetic = np.array([0.0, 1.0, 2.0]) + float(k_shift)
    k_bases = [
        {"kinetic": kinetic + 0.0, "sphere_triples": SPHERE_TRIPLES},
        {"kinetic": kinetic + 0.75, "sphere_triples": SPHERE_TRIPLES},
        {"kinetic": kinetic + 1.50, "sphere_triples": SPHERE_TRIPLES},
    ]
    kb_matrices = [
        np.diag([float(kb_scale), 0.0, 0.0]),
        np.diag([0.0, float(kb_scale) * 0.5, 0.0]),
        np.zeros((NG, NG)),
    ]
    return {
        "k_bases": k_bases,
        "kb_matrices": kb_matrices,
        "grid_shape": GRID_SHAPE,
        "diagonalize": diagonalize,
    }


def serial_solutions(state, potential_g):
    """本进程串行参照：逐 k 调既有薄壳 ``_solve_k_point_local``（不经进程池）。"""
    return [
        _solve_k_point_local(basis, kb_matrix, potential_g, state["grid_shape"], state["diagonalize"])
        for basis, kb_matrix in zip(state["k_bases"], state["kb_matrices"])
    ]


def pool_from_state(state, processes=2):
    """由上下文 dict 建池（生产侧 :func:`_make_k_pool` 的同一入口）。"""
    return _make_k_pool(
        processes,
        state["k_bases"],
        state["kb_matrices"],
        state["grid_shape"],
        state["diagonalize"],
    )


def test_kparallel_module_has_no_mutable_worker_state():
    """ADR-0027 禁则 3：模块内不得留可变全局（旧 ``_K_WORKER_STATE`` dict 已删）。"""
    assert not hasattr(_kparallel, "_K_WORKER_STATE")
    mutable = [
        name
        for name, value in vars(_kparallel).items()
        if not name.startswith("__") and isinstance(value, (dict, list, set))
    ]
    assert mutable == []


def test_worker_blas_limit_delegates_to_thread_policy(monkeypatch):
    """线程设置唯一实现在 ``adm.thread_policy``；本模块薄包装以 1 调用它。"""
    calls: list[int] = []
    monkeypatch.setattr(
        _kparallel,
        "set_current_process_blas_threads",
        lambda n: calls.append(n) or True,
    )
    _kparallel._limit_worker_blas_threads()
    assert calls == [1]


def test_solve_k_point_takes_state_explicitly():
    """worker 求解可脱离进程池直接调：显式传 state，结果与本进程串行薄壳逐位相同。"""
    state = worker_state(k_shift=0.5, kb_scale=0.25)
    potential = potential_grid()
    references = serial_solutions(state, potential)
    for ik in range(len(state["k_bases"])):
        evals, evecs = _solve_k_point(state, (ik, potential))
        ref_evals, ref_evecs = references[ik]
        assert np.array_equal(evals, ref_evals)
        assert np.array_equal(evecs, ref_evecs)


def test_map_k_points_preserves_k_order_and_matches_serial():
    """池按 ``ik`` 升序返回（替代 ``Pool.map`` 保序语义），数值与串行一致到 worker BLAS 档位。"""
    state = worker_state()
    potential = potential_grid()
    pool = pool_from_state(state)
    try:
        solutions = pool.map_k_points(potential, len(state["k_bases"]))
    finally:
        _close_k_pool(pool)
    assert len(solutions) == len(state["k_bases"])
    for (evals, evecs), (ref_evals, ref_evecs) in zip(solutions, serial_solutions(state, potential)):
        assert np.allclose(evals, ref_evals, rtol=0.0, atol=1e-12)
        assert np.allclose(evecs, ref_evecs, rtol=0.0, atol=1e-12)


def test_two_pools_with_distinct_state_do_not_interfere():
    """两个不同上下文的池并存 + 交错调用：各自结果稳定，互不串扰（可重入硬门）。"""
    state_a = worker_state()
    state_b = worker_state(k_shift=3.0, kb_scale=1.5)
    potential = potential_grid()
    pool_a = pool_from_state(state_a)
    pool_b = pool_from_state(state_b)
    try:
        first_a = pool_a.map_k_points(potential, len(state_a["k_bases"]))
        first_b = pool_b.map_k_points(potential, len(state_b["k_bases"]))
        # 第二轮把调用次序倒过来：串扰会在这里露出（上下文若被对方覆盖即换谱）。
        second_b = pool_b.map_k_points(potential, len(state_b["k_bases"]))
        second_a = pool_a.map_k_points(potential, len(state_a["k_bases"]))
    finally:
        _close_k_pool(pool_a)
        _close_k_pool(pool_b)

    # 前提：两个上下文确实可区分（否则"不串扰"无从谈起）。
    assert not np.allclose(first_a[0][0], first_b[0][0], rtol=0.0, atol=1e-6)

    for label, state in (("a", state_a), ("b", state_b)):
        references = serial_solutions(state, potential)
        rounds = (first_a, second_a) if label == "a" else (first_b, second_b)
        for solutions in rounds:
            for (evals, _), (ref_evals, _) in zip(solutions, references):
                assert np.allclose(evals, ref_evals, rtol=0.0, atol=1e-12)

    # 同一池的两轮结果逐位相同（worker 内 BLAS 档位固定，确定）。
    for self_round, other_round in ((first_a, second_a), (first_b, second_b)):
        for (evals, evecs), (ref_evals, ref_evecs) in zip(self_round, other_round):
            assert np.array_equal(evals, ref_evals)
            assert np.array_equal(evecs, ref_evecs)


def test_closed_pool_rejects_map_and_close_is_idempotent():
    """``close`` 之后拒绝再分发（不静默排空队列 / 不写已关闭通道），重复 ``close`` 是空操作。"""
    pool = pool_from_state(worker_state(), processes=1)
    _close_k_pool(pool)
    with pytest.raises(RuntimeError):
        pool.map_k_points(potential_grid(), 1)
    _close_k_pool(pool)  # 幂等：不得抛
