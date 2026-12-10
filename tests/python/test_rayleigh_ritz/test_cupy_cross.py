"""numpy ↔ cupy 交叉：同输入两端逐元素比较，并验 GPU 侧守卫与禁 ng×ng 探针。

原 ``tests/python/test_rayleigh_ritz.py`` 的"cupy 交叉"段（ADR-0028 §3 包化拆分，纯搬移：
断言 / 容差 / 参数化 / skip 条件一字未改；abk-py 无 cupy 时照旧 skip）。共享夹具与小工具见
包级 :mod:`conftest`。

运行（abk-py 环境）：
    micromamba run -n abk-py python -m pytest tests/python/test_rayleigh_ritz/test_cupy_cross.py
"""

import numpy as np
import pytest

from .conftest import (
    NBANDS,
    TOL_CUPY,
    _align_phase,
    _apply_dense,
    _orthonormal_subspace,
    _relative_error,
    _spd_overlap,
    rr,
)

# --------------------------------------------------------------------------- cupy 交叉


def _cupy_backend():
    """cupy 版被测对象；无 cupy / 设备不可用时 skip（abk-py 环境没有 cupy）。"""
    cupy = pytest.importorskip("cupy")
    from adm.scf import planewave_gpu, rayleigh_ritz_gpu

    if not planewave_gpu.gpu_available():
        pytest.skip("cupy 设备/cuFFT 不可用（无 GPU、驱动或版本不匹配）")
    return cupy, rayleigh_ritz_gpu


@pytest.mark.parametrize("nstart,nband", [(NBANDS, NBANDS), (12, 5), (6, 3)])
def test_matches_cupy_backend(si_case, nstart, nband):
    """同输入（同一份 ``psi``/``hpsi``）下 numpy RR == cupy RR（~1e-10，含 ``nstart > nband``）。

    本征值相位无关，严格逐元素比较；``psi_rotated``/``hpsi_rotated`` 的**逐带相位**是规范自由度
    （cuSOLVER 与 LAPACK 的本征矢相位约定可以不同），故先按带对齐相位再逐元素比较。
    """
    cupy, rayleigh_ritz_gpu = _cupy_backend()
    case = si_case["cases"][1]
    ng = case["basis"]["ng"]
    subspace = _orthonormal_subspace(ng, nstart, 20250715)
    applied = _apply_dense(case["dense_h"], subspace)
    ours = rr.rayleigh_ritz(subspace, applied, nband)
    theirs = rayleigh_ritz_gpu.rayleigh_ritz(
        cupy.asarray(subspace), cupy.asarray(applied), nband
    )
    assert _relative_error(cupy.asnumpy(theirs[0]), ours[0]) < TOL_CUPY
    theirs_psi_rotated = _align_phase(ours[1], cupy.asnumpy(theirs[1]))
    assert _relative_error(theirs_psi_rotated, ours[1]) < TOL_CUPY
    theirs_hpsi_rotated = _align_phase(ours[2], cupy.asnumpy(theirs[2]))
    assert _relative_error(theirs_hpsi_rotated, ours[2]) < TOL_CUPY
    # vcc 的列相位两端可以不同：按列对齐后比较（谱与旋转后子空间才是契约量）
    for column in range(nband):
        overlap = np.vdot(ours[3][:, column], cupy.asnumpy(theirs[3])[:, column])
        assert abs(abs(overlap) - 1.0) < 1e-8


def test_matches_cupy_backend_generalized(si_case):
    """广义 ``spsi`` 非平凡时的 numpy ↔ cupy 交叉（``scc ≠ I`` 两端同契约）。"""
    cupy, rayleigh_ritz_gpu = _cupy_backend()
    case = si_case["cases"][0]
    ng = case["basis"]["ng"]
    nstart, nband = 9, 4
    subspace = _orthonormal_subspace(ng, nstart, 20250716)
    applied = _apply_dense(case["dense_h"], subspace)
    overlap_applied = subspace @ _spd_overlap(ng, 20250717).T
    ours = rr.rayleigh_ritz(subspace, applied, nband, overlap_applied)
    theirs = rayleigh_ritz_gpu.rayleigh_ritz(
        cupy.asarray(subspace), cupy.asarray(applied), nband, cupy.asarray(overlap_applied)
    )
    assert _relative_error(cupy.asnumpy(theirs[0]), ours[0]) < TOL_CUPY
    # 逐带相位是规范自由度：对齐后再比 ``psi_rotated``（广义谱与 evals 保持严格比较）
    theirs_psi_rotated = _align_phase(ours[1], cupy.asnumpy(theirs[1]))
    assert _relative_error(theirs_psi_rotated, ours[1]) < TOL_CUPY


def test_cupy_rejects_bad_arguments(si_case):
    """cupy 版守卫与 numpy 版同契约（``nband > nstart`` 报 ValueError）。"""
    cupy, rayleigh_ritz_gpu = _cupy_backend()
    ng = si_case["cases"][0]["basis"]["ng"]
    subspace = cupy.asarray(_orthonormal_subspace(ng, 4, 20250718))
    with pytest.raises(ValueError):
        rayleigh_ritz_gpu.rayleigh_ritz(subspace, subspace, 5)


def test_gpu_never_materializes_ng_square(si_case, monkeypatch):
    """GPU 侧禁 ng×ng：设备上最大单块是 ``O(nstart·ng)``（输入搬运/旋转结果），不是 ``ng²``。

    ``@``（``ndarray.__matmul__``）仍在 C 层不可拦截，故与 numpy 侧探针一样靠"记录分配形状 +
    审查源码"互补；被审视的那 4 行（``hcc``/``scc`` 组装与旋转）两端逐字相同。
    """
    cupy, rayleigh_ritz_gpu = _cupy_backend()
    case = si_case["cases"][1]
    ng = case["basis"]["ng"]
    nstart, nband = 6, 4
    subspace = _orthonormal_subspace(ng, nstart, 20250719)
    applied = _apply_dense(case["dense_h"], subspace)
    shapes = []
    real_asarray = cupy.asarray
    real_zeros = cupy.zeros

    def spy_asarray(values, *args, **kwargs):
        result = real_asarray(values, *args, **kwargs)
        shapes.append(tuple(result.shape))
        return result

    def spy_zeros(shape, *args, **kwargs):
        shapes.append(tuple(shape))
        return real_zeros(shape, *args, **kwargs)

    monkeypatch.setattr(cupy, "asarray", spy_asarray)
    monkeypatch.setattr(cupy, "zeros", spy_zeros)
    evals, psi_rotated, hpsi_rotated, vcc = rayleigh_ritz_gpu.rayleigh_ritz(
        subspace, applied, nband
    )
    monkeypatch.undo()

    assert (ng, ng) not in shapes
    assert max(int(np.prod(shape)) for shape in shapes) <= nstart * ng
    for item in (evals, psi_rotated, hpsi_rotated, vcc):
        assert isinstance(item, cupy.ndarray)  # 数据常驻设备（不隐式落盘）
    assert psi_rotated.shape == hpsi_rotated.shape == (nband, ng)
