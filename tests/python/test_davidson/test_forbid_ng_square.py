"""禁 ng×ng / 工作区探针：``_RecordingNumpy`` 记录分配/收缩形状，审计子空间路径不物化稠密矩阵。

原 ``tests/python/test_davidson.py`` 的"禁 ng×ng / 工作区"段（ADR-0028 §3 包化拆分，纯搬移：
断言 / 容差 / 探针逻辑一字未改）。共享夹具与小工具见包级 :mod:`conftest`。

运行（abk-py 环境）：
    micromamba run -n abk-py python -m pytest tests/python/test_davidson/test_forbid_ng_square.py
"""

import numpy as np

from .conftest import (
    ENERGY_TOLERANCE,
    MAX_ITERATIONS,
    NBANDS,
    _closure,
    _orthonormal_subspace,
    davidson_module,
    rayleigh_ritz_module,
)

# --------------------------------------------------------------------------- 禁 ng×ng / 工作区


class _RecordingNumpy:
    """代理 ``numpy``：记录本模块分配的 buffer 形状与收缩操作的操作数形状。

    覆盖 ``zeros/empty/ones/full/asarray/stack``（分配）与 ``outer/einsum/matmul/dot/tensordot``
    （收缩）。局限：``ndarray.__matmul__``（``@``）在 C 层执行、不可拦截，故与"抓
    ``diagonalize`` 入参形状"的断言互补（与分析源码一起构成禁 ng×ng 的证据）。
    """

    def __init__(self, module):
        self._module = module
        self.shapes = []
        self.contractions = []

    def __getattr__(self, name):
        return getattr(self._module, name)

    def _record(self, shape):
        self.shapes.append((int(shape),) if np.isscalar(shape) else tuple(shape))

    def zeros(self, shape, *args, **kwargs):
        self._record(shape)
        return self._module.zeros(shape, *args, **kwargs)

    def empty(self, shape, *args, **kwargs):
        self._record(shape)
        return self._module.empty(shape, *args, **kwargs)

    def ones(self, shape, *args, **kwargs):
        self._record(shape)
        return self._module.ones(shape, *args, **kwargs)

    def full(self, shape, *args, **kwargs):
        self._record(shape)
        return self._module.full(shape, *args, **kwargs)

    def asarray(self, values, *args, **kwargs):
        self._record(np.shape(values))
        return self._module.asarray(values, *args, **kwargs)

    def stack(self, arrays, *args, **kwargs):
        result = self._module.stack(arrays, *args, **kwargs)
        self._record(np.shape(result))
        return result

    def _contraction(self, operands, compute):
        self.contractions.append(tuple(operands))
        result = compute()
        self._record(np.shape(result))
        return result

    def outer(self, left, right, *args, **kwargs):
        return self._contraction(
            (np.shape(left), np.shape(right)),
            lambda: self._module.outer(left, right, *args, **kwargs),
        )

    def einsum(self, subscripts, *operands, **kwargs):
        return self._contraction(
            (subscripts,) + tuple(np.shape(item) for item in operands),
            lambda: self._module.einsum(subscripts, *operands, **kwargs),
        )

    def matmul(self, left, right, *args, **kwargs):
        return self._contraction(
            (np.shape(left), np.shape(right)),
            lambda: self._module.matmul(left, right, *args, **kwargs),
        )

    def dot(self, left, right, *args, **kwargs):
        return self._contraction(
            (np.shape(left), np.shape(right)),
            lambda: self._module.dot(left, right, *args, **kwargs),
        )

    def tensordot(self, left, right, *args, **kwargs):
        return self._contraction(
            (np.shape(left), np.shape(right)),
            lambda: self._module.tensordot(left, right, *args, **kwargs),
        )


def test_never_materializes_ng_square(monkeypatch, si_case):
    """禁 ng×ng：最大单块 = ``nbase_x·ng``，``hcc``/``scc`` ≤ ``nbase_x²``，且无 ``(ng, ng)``。"""
    case = si_case["cases"][0]
    dense_h = case["dense_h"]
    ng = case["basis"]["ng"]
    nbase_x = 2 * NBANDS
    probe = _RecordingNumpy(np)
    subspace_sizes = []
    real_diagonalize = rayleigh_ritz_module.diagonalize

    def spy_diagonalize(hcc, scc=None):
        subspace_sizes.append(tuple(np.shape(hcc)))
        return real_diagonalize(hcc, scc)

    monkeypatch.setattr(davidson_module, "np", probe)
    monkeypatch.setattr(rayleigh_ritz_module, "diagonalize", spy_diagonalize)
    evals, psi, hpsi, niter, _converged, _residual = davidson_module.davidson(
        _closure(dense_h),
        _orthonormal_subspace(ng, NBANDS, 20250732),
        NBANDS,
        case["basis"]["kinetic"],
        energy_tolerance=ENERGY_TOLERANCE,
        max_iterations=MAX_ITERATIONS,
    )
    monkeypatch.undo()

    assert niter > 1
    shapes = [shape for shape in probe.shapes if shape]
    assert (ng, ng) not in shapes
    assert (ng, ng, 3) not in shapes
    for contraction in probe.contractions:
        assert (ng, ng) not in contraction
    sizes = [int(np.prod(shape)) for shape in shapes]
    assert max(sizes) <= nbase_x * ng
    assert nbase_x * ng < ng * ng  # 子空间块严格小于稠密块
    # 子空间矩阵（RR 组装的 hcc/scc）只有 nstart² ≤ nbase_x²
    assert subspace_sizes
    for shape in subspace_sizes:
        assert shape[0] == shape[1]
        assert shape[0] <= nbase_x
    assert psi.shape == hpsi.shape == (NBANDS, ng)


def test_workspace_is_allocated_once(monkeypatch, si_case):
    """工作区预分配跨迭代复用：``nbase_x·ng`` 级 buffer 整个调用只分配 2 次（与 niter 无关）。

    ADR-0019/0023 决策 6：热路径零每次大 malloc。``psi``/``hpsi`` 各一份，残差缓冲只有
    ``nband·ng``（< ``nbase_x·ng``）；若实现每轮 new 一个子空间块，计数会随 niter 增长。
    """
    case = si_case["cases"][0]
    ng = case["basis"]["ng"]
    nbase_x = 2 * NBANDS
    probe = _RecordingNumpy(np)
    monkeypatch.setattr(davidson_module, "np", probe)
    _, _, _, niter, _, _ = davidson_module.davidson(
        _closure(case["dense_h"]),
        _orthonormal_subspace(ng, NBANDS, 20250733),
        NBANDS,
        case["basis"]["kinetic"],
        energy_tolerance=ENERGY_TOLERANCE,
        max_iterations=MAX_ITERATIONS,
    )
    monkeypatch.undo()
    sizes = [int(np.prod(shape)) for shape in probe.shapes if shape]
    large = [size for size in sizes if size >= nbase_x * ng]
    assert niter > 2
    assert large == [nbase_x * ng, nbase_x * ng]
    assert max(sizes) == nbase_x * ng


