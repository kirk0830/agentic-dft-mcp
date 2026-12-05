"""Rayleigh-Ritz 子空间对角化原语（numpy/CPU 后端；任务卡 wave-4/02，ADR-0023 决策 4/7）。

给定子空间矢量 ``psi`` (nstart, ng) 与**调用方算好的** ``hpsi`` (nstart, ng) = Hψ（本模块不调
:func:`abk.scf.hamiltonian.hpsi`：Rayleigh-Ritz 是纯子空间代数，``Hψ`` 由 Davidson / SCF 驱动给），
三步完成一次子空间对角化：

1. **子空间投影**（GEMM 收缩维 = **ng**，不是 padding/ld）：

   ``hcc[i,j] = ⟨φ_i|H|φ_j⟩ = Σ_G psi[i,G]* · hpsi[j,G]``，即 ``hcc = psi.conj() @ hpsi.T``；
   ``scc[i,j] = ⟨φ_i|S|φ_j⟩ = Σ_G psi[i,G]* · spsi[j,G] = (psi.conj() @ spsi.T)``，其中
   ``spsi`` = Sψ。**NCPP 下 S = I ⇒ spsi ≡ psi**（默认 ``spsi=None``，不复制），故
   ``scc = psi.conj() @ psi.T``。两者随后做**厄米对称化** ``0.5·(x + x†)``：GEMM 的舍入使
   ``hcc``/``scc`` 只在机器精度内厄米，而广义本征原语要求严格厄米输入（且 ``eigh`` 只读一个
   三角，非对称部分会被静默丢弃一半——那等于"结果取决于半个矩阵"，不可接受）。

2. **广义本征**（复用 :func:`abk.scf.linear_algebra.diagonalize`，**不重写本征算法**）：

   ``hcc·c = ε·scc·c`` → ``(evals_all (nstart,), evecs_all (nstart,nstart) 列矢)``，升序、满足
   ``evecs_all† scc evecs_all = I``（ADR-0023 决策 4：不正交子空间 + 广义本征，保留 ``scc``）。
   **取最低 nband**：``evals = evals_all[:nband]``、``vcc = evecs_all[:, :nband]``（``nband ≤ nstart``;
   ``nstart > nband`` 即 Davidson 的扩增子空间，``nstart == nband`` 即一次子空间对角化/重启）。

3. **旋转**（``ψ ← vccᵀ·ψ``，**transpose 非 conj**）：

   ``psi_rotated[k] = Σ_i vcc[i,k]·psi[i]`` ⇒ ``vcc.T @ psi``。用共轭转置会得到
   ``Σ_i vcc[i,k]*·psi[i]``：那既不是本征矢展开，也破坏 ``⟨φ_k|S|φ_l⟩ = δ_kl``
   （正确性由 ``(psi_rotated.conj() @ psi_rotated.T) = vcc† scc vcc = I`` 钉住）。
   ``hpsi_rotated = vcc.T @ hpsi`` 是**同一旋转下的 ``Hψ``**（ADR-0023 决策 4 的缓存：Davidson
   残差 ``(H−εS)ψ_Ritz`` 由它直接得到，**免额外一次 hpsi**）。

输出 ``(evals (nband,), psi_rotated (nband,ng), hpsi_rotated (nband,ng), vcc (nstart,nband))``；
``evals`` 单位 **Hartree**（RULES §5），即 Rayleigh 商 ``diag(psi_rotated.conj() @ hpsi_rotated.T)``。

内存（ADR-0019）：子空间量只有 ``nstart × nstart``——``hcc``/``scc``/``evecs_all`` 与
``O(nstart·ng)`` 的旋转结果，**永不物化 ``ng × ng``**（ADR-0023 决策 1：PW 生产禁 ``nG×nG``）。
``hpsi_rotated`` 不额外算，只是旋转乘积，故整个原语不碰 ``ng × ng`` 也不碰 FFT。

**不做**：Davidson 迭代/残差/预条件/收敛判据（wave-4/03）、``run_scf`` 集成（wave-4/04）、
C++ 下沉（wave-3/11）、``hpsi`` 本身（wave-4/01）、USPP/NAO 的 ``S ≠ I`` 算符实现（``spsi``
参数是接口位，本仓库当前 NCPP 默认 ``S = I``）。GPU 镜像见
:mod:`abk.scf.rayleigh_ritz_gpu`（同契约，cupy 设备上常驻）。
"""

from __future__ import annotations

import numpy as np

# 广义本征原语只应有一份实现（ADR-0023：RR 复用 diagonalize，不重写本征算法）。
from .linear_algebra import diagonalize

__all__ = ["rayleigh_ritz"]


def _as_subspace(values, what):
    """规整成 ``(nstart, ng)`` 复二维批；一维（单矢量）不接受——子空间至少 1 行但形状须显式。"""
    batch = np.asarray(values, dtype=np.complex128)
    if batch.ndim != 2:
        raise ValueError(f"{what} must be (nstart, ng), got {batch.shape}")
    return batch


def rayleigh_ritz(psi, hpsi, nband, spsi=None):
    """一次 Rayleigh-Ritz 子空间对角化（组装 ``hcc``/``scc`` → 广义本征 → 旋转）。

    Args
        psi: (nstart, ng) 子空间矢量，行 = 矢量、末维 = 球内平面波（G 内层，同 ``hpsi`` 布局）。
        hpsi: (nstart, ng) 同一子空间上的 ``Hψ``（**调用方**经
            :func:`abk.scf.hamiltonian.hpsi` 算好；本原语不调 ``hpsi``）。
        nband: 目标能带数，``1 ≤ nband ≤ nstart``（``nband > nstart`` 是无解的扩增请求，报错）。
        spsi: (nstart, ng) 可选的 ``Sψ``；``None``（默认）表示 NCPP 的 ``S = I``，即
            ``spsi ≡ psi``（USPP/NAO 的 ``S ≠ I`` 走此参数，接口位已留）。

    Returns
        ``(evals, psi_rotated, hpsi_rotated, vcc)``：

        - ``evals``: (nband,) float64，升序本征值（Hartree）；
        - ``psi_rotated``: (nband, ng) complex128，旋转后子空间（NCPP 下正交归一：``psi_rotated†
          psi_rotated = I``）；
        - ``hpsi_rotated``: (nband, ng) complex128，同一旋转下的 ``Hψ``（Davidson 残差缓存，
          免额外 ``hpsi`` 调用）；
        - ``vcc``: (nstart, nband) complex128，子空间本征矢（旋转矩阵，``vcc† scc vcc = I``）。

    Raises
        ValueError: ``psi``/``hpsi``/``spsi`` 形状不匹配，或 ``nband`` 不在 ``1..nstart``。
    """
    subspace = _as_subspace(psi, "psi")
    nstart, ng = subspace.shape
    applied = _as_subspace(hpsi, "hpsi")
    if applied.shape != subspace.shape:
        raise ValueError(f"hpsi shape {applied.shape} != psi shape {subspace.shape}")
    # nband 守卫放在 GEMM 之前：非法请求不烧一次 ng 长度收缩。
    if int(nband) != nband or not 1 <= int(nband) <= nstart:
        raise ValueError(f"nband {nband} must satisfy 1 <= nband <= nstart {nstart}")
    nband = int(nband)
    if spsi is None:
        overlap_applied = subspace  # NCPP S=I ⇒ Sψ=ψ（不复制）
    else:
        overlap_applied = _as_subspace(spsi, "spsi")
        if overlap_applied.shape != subspace.shape:
            raise ValueError(
                f"spsi shape {overlap_applied.shape} != psi shape {subspace.shape}"
            )

    # GEMM 收缩维是 ng（球内平面波数），两个结果都只有 nstart×nstart。
    hcc = subspace.conj() @ applied.T
    hcc = 0.5 * (hcc + hcc.conj().T)  # 厄米对称化：eigh 只读一个三角
    scc = subspace.conj() @ overlap_applied.T
    scc = 0.5 * (scc + scc.conj().T)

    evals_all, evecs_all = diagonalize(hcc, scc)  # 广义本征（不重写算法）
    evals = evals_all[:nband]
    vcc = evecs_all[:, :nband]
    # 旋转用 vcc 的**普通转置**（transpose 非 conj）：psi_rotated[k] = Σ_i vcc[i,k]·psi[i]。
    psi_rotated = vcc.T @ subspace
    hpsi_rotated = vcc.T @ applied
    return evals, psi_rotated, hpsi_rotated, vcc
