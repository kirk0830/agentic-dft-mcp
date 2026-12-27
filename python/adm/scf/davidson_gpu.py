"""block Davidson 迭代本征求解器（GPU/cupy 后端；任务卡 wave-4/03）。

本模块是 :mod:`adm.scf.davidson` 的 **cupy 同契约对应物**（契约以 numpy 版为权威，两者对同输入
在浮点舍入内一致，见 ``tests/python/test_davidson.py`` 的交叉用例）：同一条迭代
（``apply_h`` 起始 → 每轮 :func:`adm.scf.rayleigh_ritz_gpu.rayleigh_ritz` → 缓存 Ritz 残差 →
逐带残差双门 ``‖r‖ < residual_tolerance`` 且 ``|Δε| < energy_tolerance``（**首轮只接受残差 ~0**，
``‖r‖ < FIRST_ROUND_EXACT_NORM``）→ Teter 预条件 →
**Euclidean 归一**扩增 → 只对新方向 ``apply_h`` → 超 ``nbase_x`` 重启），**不正交 + 广义本征**
变体不变（ADR-0023 决策 4：新方向不 S-正交、保留 ``scc``；残差判据见 ADR-0083 D1/D13）。

设备常驻（ADR-0014/0017）：子空间 ``psi``/``hpsi``/残差缓冲都在设备上，跨迭代**原地复用**
（``nbase_x = 2·nband`` 行上限，行数只增不减，重启靠覆盖前 ``nband`` 行）。每轮唯一可能的
host↔device 传输是 RR 的小本征问题：本机没有 cuSOLVER，故 :mod:`adm.scf.rayleigh_ritz_gpu`
把 ``nstart × nstart`` 的广义本征交回 host 原语（``O(nstart²)``，KB 级）。本模块对
``norms.min()`` 做一次标量同步（秩亏护栏需要判定，标量开销可忽略）。

**不做**：``run`` 的 GPU 集成（wave-4/04）、``hpsi``/RR 本身（wave-4/01-02）、USPP 的
``S ≠ I`` 算符实装（``apply_s`` 只是接口位）、稠密 ``ng × ng``（ADR-0023 决策 1 全线禁止）。
"""

from __future__ import annotations

# host 侧已验收的 Teter 公式与本模块的默认参数只应有一份来源（不复制公式/常量）。
from .davidson import (
    DEFAULT_ENERGY_TOLERANCE,
    DEFAULT_EXPANSION_FACTOR,
    DEFAULT_MAX_ITERATIONS,
    DEFAULT_RESIDUAL_TOLERANCE,
    FIRST_ROUND_EXACT_NORM,
    RANK_DEFICIENT_NORM,
)
from .rayleigh_ritz_gpu import rayleigh_ritz

__all__ = ["davidson"]


def _import_cupy():
    """延迟导入 cupy：本模块必须在没有 cupy 的环境里也能被导入（abk-py 无 cupy）。"""
    try:
        import cupy
    except ImportError as error:  # pragma: no cover - 仅无 cupy 的环境走到
        raise ImportError(
            "adm.scf.davidson_gpu 需要 cupy（GPU 加速为 opt-in）："
            "pip install cupy-cuda12x -i https://pypi.tuna.tsinghua.edu.cn/simple"
        ) from error
    return cupy


def _apply(cupy, operator, vectors, what):
    """调一次算符作用并核对形状（闭包返回同形 ``(batch, ng)`` 设备数组）。"""
    applied = cupy.asarray(operator(vectors), dtype=cupy.complex128)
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
    residual_tolerance=DEFAULT_RESIDUAL_TOLERANCE,
    max_iterations=DEFAULT_MAX_ITERATIONS,
    expansion_factor=DEFAULT_EXPANSION_FACTOR,
    apply_s=None,
    max_subspace=None,
    hpsi_init=None,
):
    """block Davidson（GPU 版，契约同 :func:`adm.scf.davidson.davidson`）。

    Args
        apply_h: ``apply_h(psi_batch) -> hpsi_batch`` 的调用方闭包（通常捕获
            ``hamiltonian_gpu.hpsi`` 的 ``basis``/``potential_g``/``P``/``C``/``grid_shape``/
            ``volume``）；输入是设备数组，返回值须可 ``cupy.asarray`` 到设备。
        psi_init: (nband, ng) 起始猜测（cupy 或会被搬到设备一次的 numpy）。
        nband: 目标能带数，``1 ≤ nband ≤ ng``。
        kinetic: (ng,) ``basis["kinetic"]`` = ``|G+k|²/2``（**Hartree**，非 Ry），只用于 Teter 预条件。
        energy_tolerance: 逐带能量变化阈值（Hartree，自第二轮起）。
        residual_tolerance: 逐带真残差范数阈值（Hartree，自第二轮起；首轮只接受残差 ~0，见
            :data:`adm.scf.davidson.FIRST_ROUND_EXACT_NORM`；ADR-0083 D1/D10/D13）。
        max_iterations: 迭代上限。
        expansion_factor: 子空间上限倍数（``nbase_x = expansion_factor·nband``），须 ≥ 2。
        apply_s: 可选 ``Sψ`` 闭包；``None`` = NCPP 的 ``S = I``。
        max_subspace: 可选护栏（全平面波空间维 ``nG_total``，ADR-0023 决策 6）。
        hpsi_init: **可选**（缺省 ``None`` ＝本函数首轮自己调 ``apply_h(psi_init)``，既现行为）；
            给出时须是 ``(nband, ng)`` 的 ``H·psi_init``（同一 ``apply_h`` 的同一核结果，设备数组），
            首轮直接消费 ⇒ 省一次重复 ``Hψ``（值逐位同：拿到的是同一次算符作用的同一份结果）。
            调用方须保证它确为当前 ``psi_init`` 的 ``apply_h`` 结果（旧值＝静默错值）。

    Returns
        ``(evals, psi, hpsi, niter, converged, residual_norms)``，其余数组**都是 cupy 设备数组**
        （数据常驻，不隐式落盘）；``niter`` 是 int，``converged`` 是设备上的 bool 数组，
        ``residual_norms`` 是设备上的 float64 逐带真残差范数（末轮）。

    Raises
        ValueError: 形状/参数非法（含 ``residual_tolerance ≤ 0``）、``nbase_x >= max_subspace``，
        或扩增方向 Euclidean 范数 ``< 1e-12``（秩亏护栏，决策 6；仅真正扩增时触发）。
    """
    cupy = _import_cupy()
    startup = cupy.asarray(psi_init, dtype=cupy.complex128)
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
    weights = cupy.asarray(kinetic, dtype=cupy.float64)
    if weights.shape != (ng,):
        raise ValueError(f"kinetic shape {weights.shape} != ng {ng}")
    if int(max_iterations) != max_iterations or int(max_iterations) < 1:
        raise ValueError(f"max_iterations {max_iterations} must be a positive integer")
    max_iterations = int(max_iterations)
    if not float(energy_tolerance) > 0.0:
        raise ValueError(f"energy_tolerance {energy_tolerance} must be positive")
    if not float(residual_tolerance) > 0.0:
        raise ValueError(f"residual_tolerance {residual_tolerance} must be positive")
    if int(expansion_factor) != expansion_factor or int(expansion_factor) < 2:
        raise ValueError(
            f"expansion_factor {expansion_factor} must be an integer >= 2 "
            "(ndim=2: the restart must still leave room for nband new directions)"
        )
    expansion_factor = int(expansion_factor)
    # 经典 Teter P(x) = 1 + x + sqrt(1 + (x−1)²)，x = kinetic（Hartree）。公式本体只保留在
    # numpy 版的 teter_preconditioner 里（这里直接内联同一表达式，避免每次调用跨界搬 (ng,)）。
    preconditioner = 1.0 + weights + cupy.sqrt(1.0 + (weights - 1.0) ** 2)
    nbase_x = expansion_factor * nband
    if max_subspace is not None and nbase_x >= int(max_subspace):
        raise ValueError(
            f"nbase_x {nbase_x} >= max_subspace {max_subspace}: "
            "the Davidson subspace would exceed the full plane-wave space"
        )

    # 工作区（ADR-0019/0023 决策 6）：设备上一次预分配、跨迭代复用。
    psi = cupy.zeros((nbase_x, ng), dtype=cupy.complex128)
    hpsi = cupy.zeros((nbase_x, ng), dtype=cupy.complex128)
    correction = cupy.zeros((nband, ng), dtype=cupy.complex128)
    spsi = None
    spsi_Ritz = None
    if apply_s is not None:
        spsi = cupy.zeros((nbase_x, ng), dtype=cupy.complex128)
        spsi_Ritz = cupy.zeros((nband, ng), dtype=cupy.complex128)

    psi[:nband] = startup
    if hpsi_init is None:
        hpsi[:nband] = _apply(cupy, apply_h, psi[:nband], "apply_h")
    else:
        initial = cupy.asarray(hpsi_init, dtype=cupy.complex128)
        if initial.shape != (nband, ng):
            raise ValueError(
                f"hpsi_init shape {initial.shape} != ({nband}, {ng}) (H·psi_init)"
            )
        hpsi[:nband] = initial
    if spsi is not None:
        spsi[:nband] = _apply(cupy, apply_s, psi[:nband], "apply_s")

    nstart = nband
    evals_prev = None
    evals = cupy.zeros(nband, dtype=cupy.float64)
    converged = cupy.zeros(nband, dtype=bool)
    residual_norms = cupy.zeros(nband, dtype=cupy.float64)
    psi_Ritz = None
    hpsi_Ritz = None
    niter = 0

    for iteration in range(1, max_iterations + 1):
        evals, psi_Ritz, hpsi_Ritz, vcc = rayleigh_ritz(
            psi[:nstart], hpsi[:nstart], nband, None if spsi is None else spsi[:nstart]
        )
        niter = iteration
        # 残差 (H − εS)ψ_Ritz 来自缓存的 Ritz 旋转结果：不重调 apply_h/apply_s。
        if spsi is not None:
            spsi_Ritz[...] = vcc.T @ spsi[:nstart]
        overlap_Ritz = psi_Ritz if spsi_Ritz is None else spsi_Ritz
        # 复用 correction 缓冲逐带真残差 → 范数（零额外算符作用，ADR-0083 D1；一次小同步
        # 合并进下面的 count_nonzero）。
        correction[...] = hpsi_Ritz - evals[:, None] * overlap_Ritz
        residual_norms = cupy.sqrt(cupy.sum(cupy.abs(correction) ** 2, axis=1))
        # 逐带双门（ADR-0083 D1/D13）：首轮只接受残差 ~0（精确本征基）判收敛（不是 < tolR——tolR 是
        # 抓粗差安全网、非精度门；warm-start 猜首轮不收敛，|Δε| 门自第二轮驱动精度）。
        if evals_prev is None:
            unconverged = ~(residual_norms < FIRST_ROUND_EXACT_NORM)
        else:
            residual_ok = residual_norms < float(residual_tolerance)
            unconverged = ~(
                residual_ok & (cupy.abs(evals - evals_prev) < float(energy_tolerance))
            )
        converged = ~unconverged
        evals_prev = evals
        unconverged_count = int(cupy.count_nonzero(unconverged))
        if unconverged_count == 0 or iteration == max_iterations:
            break

        active = cupy.flatnonzero(unconverged)
        block = correction[:unconverged_count]
        block[...] = correction[active]
        block /= preconditioner[None, :]
        norms = cupy.sqrt(cupy.sum(cupy.abs(block) ** 2, axis=1))
        smallest = float(cupy.min(norms))
        if smallest < RANK_DEFICIENT_NORM:
            raise ValueError(
                f"Davidson augmentation direction has norm {smallest:.3e} "
                f"< {RANK_DEFICIENT_NORM} at iteration {iteration}: the residual is linearly "
                "dependent on the subspace (rank deficiency), refusing to continue"
            )
        block /= norms[:, None]

        if nstart + unconverged_count > nbase_x:
            psi[:nband] = psi_Ritz
            hpsi[:nband] = hpsi_Ritz
            if spsi is not None:
                spsi[:nband] = spsi_Ritz
            nstart = nband

        appended = slice(nstart, nstart + unconverged_count)
        psi[appended] = block
        hpsi[appended] = _apply(cupy, apply_h, psi[appended], "apply_h")
        if spsi is not None:
            spsi[appended] = _apply(cupy, apply_s, psi[appended], "apply_s")
        nstart += unconverged_count

    return evals, psi_Ritz, hpsi_Ritz, niter, converged, residual_norms
