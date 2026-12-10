"""Rayleigh-Ritz 子空间对角化原语（GPU/cupy 后端；任务卡 wave-4/02）。

本模块是 :mod:`adm.scf.rayleigh_ritz` 的 **cupy 同契约对应物**（契约以 numpy 版为权威，两者对同
输入在浮点舍入内一致，见 ``tests/python/test_rayleigh_ritz.py`` 的交叉用例）：同样的三步
——子空间投影 ``hcc = psi† Hψ`` / ``scc = psi† Sψ``（GEMM 收缩 **ng**，结果只有 nstart×nstart）
→ 广义本征取最低 ``nband`` → ``vccᵀ`` 旋转 ``psi``/``hpsi``（``hpsi_rotated`` 缓存供 Davidson
残差复用）。子空间维极小（nstart ~ ndim·nband），故宿主↔设备只搬这次对角化的结果也无意义：
本模块**全程留在设备上**（ADR-0014 零拷贝 / ADR-0017 "吃满设备必须常驻"），输入是 cupy 数组时
不产生拷贝；numpy 数组会被 :func:`cupy.asarray` 搬到设备一次。

广义本征：numpy 版复用 :func:`adm.scf.linear_algebra.diagonalize`（``numpy.linalg.eigh`` +
inverse-half 重叠化简）。设备侧首选用 ``cupy.linalg.eigh`` **镜像同一 inverse-half 逻辑**
（私有的 :func:`_diagonalize`）：

    scc = V·diag(s)·V†  →  scc^{-1/2} = V·diag(s^{-1/2})·V†
    (scc^{-1/2}·hcc·scc^{-1/2})·c' = ε·c'   →   c = scc^{-1/2}·c'

``cupy.linalg.eigh`` 走 cuSOLVER：本仓库的 GPU 环境（WSL + CUDA toolkit，pinned 到 cuFFT/cuBLAS）
**可能没有 cuSOLVER**。这时不退化、也不另写算法：把 ``nstart × nstart`` 的小本征问题交回
已验收的 numpy 原语 :func:`adm.scf.linear_algebra.diagonalize`（``asnumpy`` 进 → 算 → 回设备）。
理由：① **不复制** inverse-half 公式（两份一旦分叉就是 bug）；② 两端对小本征问题得到**同一**
解，numpy/cupy 契约的一致性反而更强；③ 传输量 ``O(nstart²)``（KB 级）相对每轮 ``hpsi`` 的
``O(nstart·npt)`` FFT 工作可忽略。两条路径数学等价，都由 ``tests/python/test_rayleigh_ritz.py``
的交叉用例把关。

内存：``hcc``/``scc``/本征矢都是 ``nstart × nstart``，旋转结果是 ``O(nband·ng)``，
**永不物化 ``ng × ng``**（ADR-0023 决策 1；8 GB 显存预算下也安全）。

**不做**：Davidson 迭代/残差/预条件/收敛（wave-4/03）、``run_scf`` 的 GPU 集成（wave-4/04）、
``hpsi`` 本身（wave-2/21 / wave-4/01）、USPP/NAO 的 ``S ≠ I`` 算符实现（``spsi`` 只是接口位）。
"""

from __future__ import annotations

# host 侧已验收的广义本征原语：cuSOLVER 缺失时的回退（**不复制**它的 inverse-half 公式）。
from .linear_algebra import diagonalize as diagonalize_numpy

__all__ = ["rayleigh_ritz"]

#: cuSOLVER 探测缓存（``None`` = 尚未探测；探测结果进程内不变，见 :func:`_cusolver_available`）。
_CUSOLVER_AVAILABLE = None


def _import_cupy():
    """延迟导入 cupy：本模块必须在没有 cupy 的环境里也能被导入（abk-py 无 cupy）。"""
    try:
        import cupy
    except ImportError as error:  # pragma: no cover - 仅无 cupy 的环境走到
        raise ImportError(
            "adm.scf.rayleigh_ritz_gpu 需要 cupy（GPU 加速为 opt-in）："
            "pip install cupy-cuda12x -i https://pypi.tuna.tsinghua.edu.cn/simple"
        ) from error
    return cupy


def _as_subspace(cupy, values, what):
    """规整成设备上 ``(nstart, ng)`` 复二维批（numpy 进时只搬一次）。"""
    batch = cupy.asarray(values, dtype=cupy.complex128)
    if batch.ndim != 2:
        raise ValueError(f"{what} must be (nstart, ng), got {batch.shape}")
    return batch


def _cusolver_available():
    """``cupy.linalg.eigh`` 依赖 cuSOLVER；镜像环境里可能只装了 cuFFT/cuBLAS（实测缺失即此情形）。

    惰性探测 + 缓存：失败时 dlopen 每次都会重试，而 RR 在 Davidson 循环里每轮都调，
    故只探测一次（探测结果进程内不变）。
    """
    global _CUSOLVER_AVAILABLE
    if _CUSOLVER_AVAILABLE is None:
        try:
            import cupyx.cusolver  # noqa: F401  （设备侧 dense eigh 的真正依赖）
        except ImportError:
            _CUSOLVER_AVAILABLE = False
        else:
            _CUSOLVER_AVAILABLE = True
    return _CUSOLVER_AVAILABLE


def _diagonalize(cupy, hcc, scc):
    """广义厄米本征 ``hcc·c = ε·scc·c``（设备侧镜像 inverse-half；无 cuSOLVER 时回落 host 原语）。

    与 numpy 版同返回约定：``(evals (n,) 升序, evecs (n,n) 列矢)`` 且 ``evecs† scc evecs = I``。
    ``scc`` 必须厄米正定（RR 从子空间投影得到，NCPP 下 ≈ I）。
    """
    if not _cusolver_available():
        # nstart×nstart 的小问题回 host 已验收原语：不复制公式，且两端得到同一解（仅 KB 级传输）。
        evals, evecs = diagonalize_numpy(cupy.asnumpy(hcc), cupy.asnumpy(scc))
        return cupy.asarray(evals), cupy.asarray(evecs)
    values, vectors = cupy.linalg.eigh(scc)
    if bool(cupy.any(values <= 0.0)):
        raise ValueError("overlap matrix is not positive definite")
    inverse_half = (vectors / cupy.sqrt(values)) @ vectors.conj().T
    evals, standard_vectors = cupy.linalg.eigh(inverse_half @ hcc @ inverse_half)
    return evals, inverse_half @ standard_vectors


def rayleigh_ritz(psi, hpsi, nband, spsi=None):
    """一次 Rayleigh-Ritz 子空间对角化（GPU 版，契约同 :func:`adm.scf.rayleigh_ritz`）。

    Args
        psi: (nstart, ng) 子空间矢量（cupy，或会被搬到设备的 numpy）。
        hpsi: (nstart, ng) 同一子空间的 ``Hψ``（调用方经 ``hamiltonian_gpu.hpsi`` 算好）。
        nband: 目标能带数，``1 ≤ nband ≤ nstart``。
        spsi: (nstart, ng) 可选 ``Sψ``；``None``（默认）= NCPP 的 ``S = I``。

    Returns
        ``(evals (nband,), psi_rotated (nband,ng), hpsi_rotated (nband,ng), vcc (nstart,nband))``
        ——全是 cupy 数组（数据常驻，不落盘）。

    Raises
        ValueError: 形状不匹配或 ``nband`` 越界。
    """
    cupy = _import_cupy()
    subspace = _as_subspace(cupy, psi, "psi")
    nstart, ng = subspace.shape
    applied = _as_subspace(cupy, hpsi, "hpsi")
    if applied.shape != subspace.shape:
        raise ValueError(f"hpsi shape {applied.shape} != psi shape {subspace.shape}")
    if int(nband) != nband or not 1 <= int(nband) <= nstart:
        raise ValueError(f"nband {nband} must satisfy 1 <= nband <= nstart {nstart}")
    nband = int(nband)
    if spsi is None:
        overlap_applied = subspace  # NCPP S=I ⇒ Sψ=ψ（不复制）
    else:
        overlap_applied = _as_subspace(cupy, spsi, "spsi")
        if overlap_applied.shape != subspace.shape:
            raise ValueError(
                f"spsi shape {overlap_applied.shape} != psi shape {subspace.shape}"
            )

    hcc = subspace.conj() @ applied.T  # GEMM 收缩维 = ng
    hcc = 0.5 * (hcc + hcc.conj().T)  # 厄米对称化
    scc = subspace.conj() @ overlap_applied.T
    scc = 0.5 * (scc + scc.conj().T)

    evals_all, evecs_all = _diagonalize(cupy, hcc, scc)
    evals = evals_all[:nband]
    vcc = evecs_all[:, :nband]
    psi_rotated = vcc.T @ subspace  # transpose 非 conj
    hpsi_rotated = vcc.T @ applied
    return evals, psi_rotated, hpsi_rotated, vcc
