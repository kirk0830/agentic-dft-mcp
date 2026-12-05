"""block Davidson 迭代本征求解器（numpy/CPU 主路径；任务卡 wave-4/03，ADR-0023 决策 4/6）。

矩阵自由的周期性 DFT 本征求解循环：**只经算符作用** ``apply_h``（``Hψ``，由调用方闭包给出，
通常捕获 ``hamiltonian.hpsi`` 的 ``basis``/``potential_g``/``P``/``C``/``grid_shape``/``volume``）
推进子空间，**每轮复用** :func:`abk.scf.rayleigh_ritz.rayleigh_ritz` 做子空间对角化，**永不物化
``ng × ng``** 稠密哈密顿量（ADR-0023 决策 1）。

变体（用户裁决 ADR-0023 决策 4，**不可切换**）：新子空间矢量只做 **Euclidean 归一化**、**不做
S-正交**，**保留 ``scc``**，每轮 RR 解**广义本征** ``hcc·c = ε·scc·c``。理由：``S-正交 + 标准本征``
会让本征矢相位在"正交化子空间基"与"广义本征"之间切换，Wannier/BD 下游不可接受；NCPP 下
``scc ≈ I`` 仍走广义路径，USPP 的 ``S ≠ I`` 不改架构。因此本模块**不提供** Gram-Schmidt /
S-正交化路径（``apply_s`` 只把 ``Sψ`` 喂给 RR 与残差，基本身始终不正交）。

迭代（子空间 ``psi`` 从 ``nband`` 行增长到上限 ``nbase_x = expansion_factor·nband``，ndim=2）：

1. 起始：``hpsi = apply_h(psi_init)``（``nband`` 行），``nstart = nband``；
2. **RR**：``rayleigh_ritz(psi[:nstart], hpsi[:nstart], nband, spsi[:nstart])`` → 当前最佳估计
   ``evals``/``psi_Ritz``/``hpsi_Ritz``；完整子空间保留供扩增；
3. **逐带收敛**（``|Δε| < energy_tolerance``，**无残差范数判据**）：首轮无 prev ⇒ 全部未收敛；
   ``unconverged_count == 0`` 或达 ``max_iterations`` 即停；
4. **残差**：``r = hpsi_Ritz − ε·spsi_Ritz``（``S = I`` 时 ``spsi_Ritz ≡ psi_Ritz``），**由缓存的
   Ritz 旋转结果得到，免额外 apply_h**（ADR-0023 决策 4：残差绝不重调 ``apply_h``）；
5. **Teter 对角预条件**（Hartree 适配，见 :func:`teter_preconditioner`）：``r ← r / P(x)``，
   ``x = kinetic = |G+k|²/2``（``basis["kinetic"]``，**Hartree**，非隔壁 Ry 的 ``|G+k|²``）；
6. **Euclidean 归一扩增**（不正交）：``new = r / ‖r‖``；``‖r‖ < 1e-12`` ⇒ **秩亏 ValueError**
   （决策 6 护栏：不静默给错误物理）。追加进子空间，上限 ``nbase_x``；
7. **只对新矢量调 apply_h**（未收敛带子集，省算力，``scf-algorithms.md``）：
   ``hpsi[new] = apply_h(new)``；
8. **重启**（``nstart + unconverged_count > nbase_x``）：塌缩回 ``nband`` 行
   ``psi ← psi_Ritz``、``hpsi ← hpsi_Ritz``（缓存，**免额外 apply_h**），``nstart ← nband``
   （等价于 ``hcc ← diag(evals)``、``vcc ← I``；``hcc``/``scc`` 每轮由 RR 重新组装，见下）；
9. 回到 2。

**增量 notconv 扩增（非固定加倍）**：每轮只补 ``unconverged_count`` 个新方向（ADR-0023 决策 4
否决"固定每轮加倍"）。**hcc/scc 的唯一组装点是 RR**（决策 7：``subspace/Rayleigh-Ritz`` 语境归
davidson 调用层、组装逻辑只有一份）——本模块不另维护一份增量 ``hcc``/``scc``，否则两份组装一旦
分叉就是静默错谱；每轮 ``nstart²·ng`` 的 GEMM 相对每轮 ``apply_h`` 的 FFT/KB 工作可忽略。

工作区（ADR-0019 / ADR-0023 决策 6）：``psi``/``hpsi``（``nbase_x, ng``）与残差缓冲
``(nband, ng)`` **一次预分配、跨迭代复用**，热路径零大 ``malloc``（``psi`` 行数只增不减，
重启靠原地覆盖前 ``nband`` 行）；``apply_s`` 提供时另加一份 ``spsi``（USPP 接口位，本卡 NCPP
``apply_s=None`` 不分配）。子空间矩阵只有 ``nstart² ≤ nbase_x²``（由 RR 组装），
**永不出现 ``ng × ng``**。

**不做**：``run_scf`` 集成 / 占据 / ethr 自适应（wave-4/04）、``hpsi`` 与 RR 本身（wave-4/01/02）、
C++ 下沉（wave-3/11）、USPP 的 ``S ≠ I`` 算符实装（``apply_s`` 只是接口位）。GPU 镜像见
:mod:`abk.scf.davidson_gpu`（同契约，cupy 设备上常驻）。
"""

from __future__ import annotations

import numpy as np

# 子空间对角化只有一份实现（ADR-0023 决策 4/7：每轮复用 RR，不重写本征/hcc 组装）。
from .rayleigh_ritz import rayleigh_ritz

__all__ = ["davidson", "teter_preconditioner"]

#: 逐带收敛阈值（Hartree，``|Δε| < energy_tolerance``）；1e-10 对能量已远超化学精度。
DEFAULT_ENERGY_TOLERANCE = 1e-10
#: 迭代上限（防止不收敛时静默转圈；正常小体系 ~10-30 轮）。
DEFAULT_MAX_ITERATIONS = 100
#: 子空间上限倍数 ``nbase_x = expansion_factor·nband``（ADR-0023 决策 4：ndim=2）。
DEFAULT_EXPANSION_FACTOR = 2
#: 扩增方向 Euclidean 范数下限：低于它说明残差已经线性相关于子空间（秩亏，决策 6 护栏）。
RANK_DEFICIENT_NORM = 1e-12


def teter_preconditioner(kinetic):
    """经典 Teter 对角预条件因子 ``P(x) = 1 + x + sqrt(1 + (x − 1)²)``。

    ``x = kinetic``，即 **Hartree** 动能 ``|G+k|²/2``（``basis["kinetic"]``，RULES §5）。本仓库
    **不吸收**隔壁 Ry 约定（那里 ``x = |G+k|²``，漏 1/2）——两种取值给出的 ``P`` 在小 ``x`` 处
    差 ~2 倍，收敛速率与叠代轨迹都会变，故由 ``tests/python/test_davidson.py`` 的解析钉把关。
    变体裁决（接口先行）：采**经典 Teter 无平移**形式。``dav_subspace`` 型 ``x + V(0) − ε`` 需要
    ``V(0)`` 与逐带 ``ε`` 参与，把势的零分量塞进预条件器会把"收敛加速"和"算符物理"耦合在一起
    （且对 G=0 项的定义敏感），本卡不做；预条件**只影响收敛速率**（RR 变分最优，本征值正确性
    与预条件无关），故这一取舍不进入正确性判据。

    Args
        kinetic: (ng,) 球内 ``|G+k|²/2``（Hartree）。

    Returns
        (ng,) float64 预条件因子 ``P ≥ 1 + sqrt(1 + (x−1)²) > 0``（可安全做除数）。
    """
    kinetic_hartree = np.asarray(kinetic, dtype=np.float64)
    if kinetic_hartree.ndim != 1:
        raise ValueError(f"kinetic must be (ng,), got {kinetic_hartree.shape}")
    return 1.0 + kinetic_hartree + np.sqrt(1.0 + (kinetic_hartree - 1.0) ** 2)


def _apply(operator, vectors, what):
    """调一次算符作用并核对形状（后端无关：闭包返回同形 ``(batch, ng)``）。"""
    applied = np.asarray(operator(vectors), dtype=np.complex128)
    if applied.shape != vectors.shape:
        raise ValueError(f"{what} returned {applied.shape} for input {vectors.shape}")
    return applied


def davidson(
    apply_h,
    psi_init,
    nband,
    kinetic,
    *,
    energy_tolerance=DEFAULT_ENERGY_TOLERANCE,
    max_iterations=DEFAULT_MAX_ITERATIONS,
    expansion_factor=DEFAULT_EXPANSION_FACTOR,
    apply_s=None,
    max_subspace=None,
):
    """block Davidson：对 ``apply_h`` 给出的哈密顿量求最低 ``nband`` 个本征对（Hartree）。

    Args
        apply_h: ``apply_h(psi_batch) -> hpsi_batch``，``(batch, ng) → (batch, ng)`` 的**调用方
            闭包**（ADR-0009：free function 组合、后端无关、ML 注入友好）。典型实现捕获
            ``basis``/``potential_g``/``P``/``C``/``grid_shape``/``volume`` 后调
            :func:`abk.scf.hamiltonian.hpsi`。本函数只对**新方向**与**初始猜测**调它。
        psi_init: (nband, ng) 起始猜测（测试用随机正交归一，生产用上一 SCF / 原子猜测）；
            **不要求**是 ``H`` 的本征矢，也不要求与本模块内部基正交。
        nband: 目标能带数（最低 ``nband`` 个），``1 ≤ nband ≤ ng``。
        kinetic: (ng,) ``basis["kinetic"]`` = ``|G+k|²/2``（**Hartree**），只用于 Teter 预条件。
        energy_tolerance: 逐带收敛阈值（Hartree），``|Δε| < energy_tolerance`` 即该带收敛。
        max_iterations: 迭代上限；达到即返回当前最佳估计（``converged`` 如实反映最后一轮）。
        expansion_factor: 子空间上限倍数（``nbase_x = expansion_factor·nband``），**须 ≥ 2**
            （ndim=2，ADR-0023 决策 4：重启后仍要留出追加 ``nband`` 个新方向的空间）。
        apply_s: 可选 ``apply_s(psi_batch) -> spsi_batch``（``Sψ``）；``None``（默认）表示 NCPP 的
            ``S = I``。提供时 RR 走广义本征、残差用 ``(H − εS)ψ_Ritz``，且额外保留一份 ``spsi``
            工作区。USPP 的 ``S ≠ I`` 算符实装不在本卡范围（接口位）。
        max_subspace: 可选护栏，传**全平面波空间维** ``nG_total``（ADR-0023 决策 6：
            子空间不得超出全 PW 空间）；``nbase_x >= max_subspace`` 报 ``ValueError``。
            ``None`` 表示调用方不检查。

    Returns
        ``(evals, psi, hpsi, niter, converged)``：

        - ``evals``: (nband,) float64，升序本征值（Hartree）；
        - ``psi``: (nband, ng) complex128，最后一轮 RR 的 Ritz 矢量（NCPP 下两两正交归一）；
        - ``hpsi``: (nband, ng) complex128，同一旋转下的 ``Hψ``（缓存，下游残差/力直接用）；
        - ``niter``: 实际迭代轮数（1 ≤ niter ≤ max_iterations）；
        - ``converged``: (nband,) bool，逐带 ``|Δε| < energy_tolerance``。

    Raises
        ValueError: ``psi_init``/``kinetic`` 形状不符、``nband`` 越界（``> ng`` 或行数不符）、
            参数非法（``expansion_factor < 2``、``max_iterations < 1``、``energy_tolerance ≤ 0``）、
            ``nbase_x >= max_subspace``（子空间超全 PW 空间）、或扩增方向 Euclidean 范数
            ``< 1e-12``（残差线性相关 = 秩亏，ADR-0023 决策 6：不静默给错误物理）。
    """
    startup = np.asarray(psi_init, dtype=np.complex128)
    if startup.ndim != 2:
        raise ValueError(f"psi_init must be (nband, ng), got {startup.shape}")
    if int(nband) != nband or int(nband) < 1:
        raise ValueError(f"nband {nband} must be a positive integer")
    nband = int(nband)
    if startup.shape[0] != nband:
        raise ValueError(f"psi_init has {startup.shape[0]} rows but nband is {nband}")
    ng = int(startup.shape[1])
    if ng < nband:
        raise ValueError(f"ng {ng} < nband {nband}: the plane-wave sphere cannot hold {nband} bands")
    weights = np.asarray(kinetic, dtype=np.float64)
    if weights.shape != (ng,):
        raise ValueError(f"kinetic shape {weights.shape} != ng {ng}")
    if int(max_iterations) != max_iterations or int(max_iterations) < 1:
        raise ValueError(f"max_iterations {max_iterations} must be a positive integer")
    max_iterations = int(max_iterations)
    if not float(energy_tolerance) > 0.0:
        raise ValueError(f"energy_tolerance {energy_tolerance} must be positive")
    if int(expansion_factor) != expansion_factor or int(expansion_factor) < 2:
        raise ValueError(
            f"expansion_factor {expansion_factor} must be an integer >= 2 "
            "(ndim=2: the restart must still leave room for nband new directions)"
        )
    expansion_factor = int(expansion_factor)
    preconditioner = teter_preconditioner(weights)
    nbase_x = expansion_factor * nband
    if max_subspace is not None and nbase_x >= int(max_subspace):
        raise ValueError(
            f"nbase_x {nbase_x} >= max_subspace {max_subspace}: "
            "the Davidson subspace would exceed the full plane-wave space"
        )

    # 工作区（ADR-0019/0023 决策 6）：一次预分配、跨迭代复用，行数只增不减（上限 nbase_x）。
    psi = np.zeros((nbase_x, ng), dtype=np.complex128)
    hpsi = np.zeros((nbase_x, ng), dtype=np.complex128)
    correction = np.zeros((nband, ng), dtype=np.complex128)  # 残差 + 预条件后的新方向
    spsi = None
    spsi_Ritz = None
    if apply_s is not None:
        spsi = np.zeros((nbase_x, ng), dtype=np.complex128)
        spsi_Ritz = np.zeros((nband, ng), dtype=np.complex128)

    psi[:nband] = startup
    hpsi[:nband] = _apply(apply_h, psi[:nband], "apply_h")
    if spsi is not None:
        spsi[:nband] = _apply(apply_s, psi[:nband], "apply_s")

    nstart = nband
    evals_prev = None
    evals = np.zeros(nband, dtype=np.float64)
    converged = np.zeros(nband, dtype=bool)
    psi_Ritz = None
    hpsi_Ritz = None
    niter = 0

    for iteration in range(1, max_iterations + 1):
        # 每轮子空间对角化：hcc/scc 的唯一组装点（不重写 RR，不维护第二份增量矩阵）。
        evals, psi_Ritz, hpsi_Ritz, vcc = rayleigh_ritz(
            psi[:nstart], hpsi[:nstart], nband, None if spsi is None else spsi[:nstart]
        )
        niter = iteration
        # 逐带收敛：首轮无 prev ⇒ 全未收敛（无残差范数判据，ADR-0023 决策 4）。
        if evals_prev is None:
            unconverged = np.ones(nband, dtype=bool)
        else:
            unconverged = np.abs(evals - evals_prev) >= float(energy_tolerance)
        converged = ~unconverged
        evals_prev = evals
        unconverged_count = int(np.count_nonzero(unconverged))
        if unconverged_count == 0 or iteration == max_iterations:
            break

        # 残差 (H − εS)ψ_Ritz 来自**缓存的 Ritz 旋转结果**：不重调 apply_h/apply_s。
        if spsi is not None:
            spsi_Ritz[...] = vcc.T @ spsi[:nstart]  # 同一旋转下的 Sψ（S=I 时就是 psi_Ritz）
        active = np.flatnonzero(unconverged)
        block = correction[:unconverged_count]
        block[...] = hpsi_Ritz[active]
        block -= evals[active, None] * (psi_Ritz[active] if spsi_Ritz is None else spsi_Ritz[active])
        block /= preconditioner[None, :]  # Teter 对角预条件（x = kinetic，Hartree）
        norms = np.sqrt(np.sum(np.abs(block) ** 2, axis=1))
        if float(norms.min()) < RANK_DEFICIENT_NORM:
            raise ValueError(
                f"Davidson augmentation direction has norm {float(norms.min()):.3e} "
                f"< {RANK_DEFICIENT_NORM} at iteration {iteration}: the residual is linearly "
                "dependent on the subspace (rank deficiency), refusing to continue"
            )
        block /= norms[:, None]  # 只 Euclidean 归一：不做 S-正交、不对已有矢量正交化

        # 重启：子空间放不下这一轮的新方向时塌缩回 nband 行（缓存复用，免额外 apply_h）。
        if nstart + unconverged_count > nbase_x:
            psi[:nband] = psi_Ritz
            hpsi[:nband] = hpsi_Ritz
            if spsi is not None:
                spsi[:nband] = spsi_Ritz
            nstart = nband

        appended = slice(nstart, nstart + unconverged_count)
        psi[appended] = block
        # 只对新方向调算符（未收敛带子集，省算力）。
        hpsi[appended] = _apply(apply_h, psi[appended], "apply_h")
        if spsi is not None:
            spsi[appended] = _apply(apply_s, psi[appended], "apply_s")
        nstart += unconverged_count

    return evals, psi_Ritz, hpsi_Ritz, niter, converged
