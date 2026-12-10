"""禁 ng×ng 探针：``_RecordingNumpy`` 记录分配/收缩形状，审计子空间路径不物化稠密矩阵。

原 ``tests/python/test_rayleigh_ritz.py`` 的"禁 ng×ng"段（ADR-0028 §3 包化拆分，纯搬移：
断言 / 容差 / 探针逻辑一字未改）。共享夹具与小工具见包级 :mod:`conftest`。

运行（abk-py 环境）：
    micromamba run -n abk-py python -m pytest tests/python/test_rayleigh_ritz/test_forbid_ng_square.py
"""

import numpy as np

from adm.scf.linear_algebra import diagonalize

from .conftest import _apply_dense, _orthonormal_subspace, rr

# --------------------------------------------------------------------------- 禁 ng×ng


class _RecordingNumpy:
    """代理 ``numpy``：记录本模块分配的 buffer 形状与收缩操作的操作数形状。

    覆盖 ``zeros/empty/ones/full/asarray/stack``（分配）与 ``outer/einsum/matmul/dot/tensordot``
    （收缩）。局限：``ndarray.__matmul__``（``@``）在 C 层执行、不可拦截，故本探针与
    "抓 ``diagonalize`` 入参形状"的断言互补。
    """

    def __init__(self, module):
        self._module = module
        self.shapes = []
        self.contractions = []

    def __getattr__(self, name):
        return getattr(self._module, name)

    def _record(self, shape):
        self.shapes.append(tuple(shape))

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


def test_never_materializes_ng_square(any_case, monkeypatch):
    """禁 ng×ng：全部分配 ``O(nstart·ng)``，``hcc``/``scc`` 只有 ``nstart²``（ADR-0023 决策 1）。"""
    real_diagonalize = diagonalize
    for case in any_case["cases"]:
        dense_h = case["dense_h"]
        ng = case["basis"]["ng"]
        nstart, nband = 6, 4
        subspace = _orthonormal_subspace(ng, nstart, 20250714)
        applied = _apply_dense(dense_h, subspace)
        probe = _RecordingNumpy(np)
        recorded = {}

        def spy(hcc, scc=None, _recorded=recorded):
            _recorded["hcc"] = np.shape(hcc)
            _recorded["scc"] = np.shape(scc)
            return real_diagonalize(hcc, scc)

        monkeypatch.setattr(rr, "np", probe)
        monkeypatch.setattr(rr, "diagonalize", spy)
        evals, psi_rotated, _, vcc = rr.rayleigh_ritz(subspace, applied, nband)
        monkeypatch.undo()

        assert evals.shape == (nband,) and vcc.shape == (nstart, nband)
        assert recorded["hcc"] == (nstart, nstart)
        assert recorded["scc"] == (nstart, nstart)
        shapes = [shape for shape in probe.shapes if shape]
        assert (ng, ng) not in shapes
        assert (ng, ng, 3) not in shapes
        for contraction in probe.contractions:
            assert (ng, ng) not in contraction
        # 最大单块 = 子空间输入/旋转结果 O(nstart·ng)，远小于 ng²
        assert max(int(np.prod(shape)) for shape in shapes) <= nstart * ng
        assert nstart * ng < ng * ng
