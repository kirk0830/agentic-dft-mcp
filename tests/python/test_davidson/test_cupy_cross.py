"""numpy ↔ cupy 交叉：同输入两端逐元素比较，并验 GPU 侧守卫与禁 ng×ng 探针。

原 ``tests/python/test_davidson.py`` 的"cupy 交叉"段（ADR-0028 §3 包化拆分，纯搬移：
断言 / 容差 / 参数化 / skip 条件一字未改；abk-py 无 cupy 时照旧 skip）。共享夹具与小工具见
包级 :mod:`conftest`。

运行（abk-py 环境）：
    micromamba run -n abk-py python -m pytest tests/python/test_davidson/test_cupy_cross.py
"""

import importlib

import numpy as np
import pytest

from adm.scf import hamiltonian as hn

from .conftest import (
    ENERGY_TOLERANCE,
    MAX_ITERATIONS,
    NBANDS,
    TOL_CUPY,
    TOL_RESIDUAL,
    _orthonormal_subspace,
    _relative_error,
    davidson_module,
)

# --------------------------------------------------------------------------- cupy 交叉


def _gpu_backend():
    """cupy 版被测对象；无 cupy / 设备不可用时 skip（abk-py 环境没有 cupy）。"""
    cupy = pytest.importorskip("cupy")
    from adm.scf import planewave_gpu

    if not planewave_gpu.gpu_available():
        pytest.skip("cupy 设备/cuFFT 不可用（无 GPU、驱动或版本不匹配）")
    return (
        cupy,
        importlib.import_module("adm.scf.davidson_gpu"),
        importlib.import_module("adm.scf.hamiltonian_gpu"),
    )


def test_matches_cupy_backend(si_case):
    """同输入（同一份矩阵自由 ``hpsi``、猜测、``kinetic``、阈值）下 numpy == cupy（~1e-8）。"""
    cupy, davidson_gpu, hamiltonian_gpu = _gpu_backend()
    case = si_case["cases"][1]
    basis = case["basis"]
    ng = basis["ng"]
    potential = cupy.asarray(si_case["potential_g"])
    projectors = cupy.asarray(case["projectors"])
    coupling = cupy.asarray(case["coupling"])
    psi_init = _orthonormal_subspace(ng, NBANDS, 20250734)
    kwargs = {"energy_tolerance": ENERGY_TOLERANCE, "max_iterations": MAX_ITERATIONS}
    ours = davidson_module.davidson(
        lambda vectors: hn.hpsi(
            vectors,
            basis,
            si_case["potential_g"],
            case["projectors"],
            case["coupling"],
            si_case["grid_shape"],
            si_case["volume"],
        ),
        psi_init,
        NBANDS,
        basis["kinetic"],
        **kwargs,
    )
    theirs = davidson_gpu.davidson(
        lambda vectors: hamiltonian_gpu.hpsi(
            vectors,
            basis,
            potential,
            projectors,
            [coupling],
            [0, int(projectors.shape[1])],
            si_case["grid_shape"],
            si_case["volume"],
        ),
        cupy.asarray(psi_init),
        NBANDS,
        cupy.asarray(basis["kinetic"]),
        **kwargs,
    )
    evals_gpu, psi_gpu, hpsi_gpu, niter_gpu, converged_gpu, residual_gpu = theirs
    assert isinstance(evals_gpu, cupy.ndarray) and isinstance(psi_gpu, cupy.ndarray)
    assert isinstance(residual_gpu, cupy.ndarray)
    assert psi_gpu.shape == hpsi_gpu.shape == (NBANDS, ng)
    assert bool(cupy.all(converged_gpu))
    assert _relative_error(cupy.asnumpy(evals_gpu), ours[0]) < TOL_CUPY
    assert np.allclose(cupy.asnumpy(residual_gpu), ours[5], rtol=0.0, atol=1e-10)
    assert 1 <= niter_gpu < MAX_ITERATIONS
    # 本征矢的相位两端可以不同：按带比 |⟨ψ|ψ⟩| = 1（子空间/本征方程一致才是契约量）
    psi_host = cupy.asnumpy(psi_gpu)
    for band in range(NBANDS):
        assert abs(abs(np.vdot(ours[1][band], psi_host[band])) - 1.0) < 1e-6
    residual = cupy.asnumpy(hpsi_gpu) - cupy.asnumpy(evals_gpu)[:, None] * psi_host
    assert np.max(np.abs(residual)) < TOL_RESIDUAL


def test_cupy_rejects_bad_arguments(si_case):
    """cupy 版守卫与 numpy 版同契约。"""
    cupy, davidson_gpu, _ = _gpu_backend()
    case = si_case["cases"][0]
    basis = case["basis"]
    ng = basis["ng"]
    psi_init = cupy.asarray(_orthonormal_subspace(ng, NBANDS, 20250735))
    kinetic = cupy.asarray(basis["kinetic"])
    closure = lambda vectors: vectors  # 守卫在首次 apply_h 之前就会触发
    with pytest.raises(ValueError):
        davidson_gpu.davidson(closure, psi_init, 0, kinetic)
    with pytest.raises(ValueError):
        davidson_gpu.davidson(closure, psi_init[:-1], NBANDS, kinetic)
    with pytest.raises(ValueError):
        davidson_gpu.davidson(closure, psi_init, NBANDS, kinetic, expansion_factor=1)
    with pytest.raises(ValueError):
        davidson_gpu.davidson(closure, psi_init, NBANDS, kinetic, max_subspace=2 * NBANDS)
    with pytest.raises(ValueError):
        davidson_gpu.davidson(closure, psi_init, NBANDS, kinetic, residual_tolerance=0.0)
    # 零算符：残差恒零 ⇒ 首轮判收敛（ADR-0083 D13：首轮只接受残差 ~0，不再撞秩亏护栏）
    evals, _psi, _hpsi, niter, converged, residual = davidson_gpu.davidson(
        lambda vectors: cupy.zeros_like(vectors),
        psi_init,
        NBANDS,
        kinetic,
        max_iterations=5,
    )
    assert int(niter) == 1
    assert bool(cupy.all(converged))
    assert bool(cupy.all(cupy.abs(evals) == 0.0))
    assert float(cupy.max(residual)) < 1e-6


def test_gpu_never_materializes_ng_square(si_case, monkeypatch):
    """GPU 侧禁 ng×ng：设备上最大单块是 ``nbase_x·ng``（子空间工作区），不是 ``ng²``。"""
    cupy, davidson_gpu, _ = _gpu_backend()
    case = si_case["cases"][0]
    ng = case["basis"]["ng"]
    nbase_x = 2 * NBANDS
    shapes = []
    real_asarray = cupy.asarray
    real_zeros = cupy.zeros

    def spy_asarray(values, *args, **kwargs):
        result = real_asarray(values, *args, **kwargs)
        shapes.append(tuple(result.shape))
        return result

    def spy_zeros(shape, *args, **kwargs):
        shapes.append((int(shape),) if np.isscalar(shape) else tuple(shape))
        return real_zeros(shape, *args, **kwargs)

    # 设备侧的输入与稠密算符先建好：探针只应看到 davidson 自己的分配。
    dense_operator = real_asarray(np.ascontiguousarray(case["dense_h"].T))
    psi_init = real_asarray(_orthonormal_subspace(ng, NBANDS, 20250736))
    kinetic = real_asarray(case["basis"]["kinetic"])

    monkeypatch.setattr(cupy, "asarray", spy_asarray)
    monkeypatch.setattr(cupy, "zeros", spy_zeros)
    evals, psi, hpsi, niter, converged, _residual = davidson_gpu.davidson(
        lambda vectors: vectors @ dense_operator,  # 设备上的稠密算符（只为不依赖第二套 GPU hpsi）
        psi_init,
        NBANDS,
        kinetic,
        energy_tolerance=ENERGY_TOLERANCE,
        max_iterations=MAX_ITERATIONS,
    )
    monkeypatch.undo()
    assert bool(cupy.all(converged))
    assert niter > 1
    assert (ng, ng) not in shapes
    assert max(int(np.prod(shape)) for shape in shapes) <= nbase_x * ng
    for item in (evals, psi, hpsi):
        assert isinstance(item, cupy.ndarray)  # 数据常驻设备（不隐式落盘）
