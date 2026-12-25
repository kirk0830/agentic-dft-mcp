"""矩阵自由本征策略（PW **生产路径**，ADR-0023）：``hpsi`` + Rayleigh-Ritz + block Davidson。

每个 k 只经**算符作用**推进（``apply_h`` 捕获 ``basis``/``potential_g``/``P``/``C``/``grid_shape``/
``volume`` 后调 :func:`adm.scf.hamiltonian.hpsi`），**永不物化 ng×ng**（H/势/KB 都不）：

- :func:`_calc_apply_h`：``Hψ`` 闭包（``(nband, ng) → (nband, ng)``），交给 Davidson；
- :func:`_solve_k_point_matrixfree`：一个 k 的迭代求解，返回 ``(evals (nband,), psi (nband, ng))``；
- :func:`_solve_matrixfree_all`：逐 k 组装成稠密约定 ``(evals_all, evecs_all=psiᵀ)``。

**首代初始猜测**（:func:`_calc_initial_guess`）取 ``|G+k|²/2`` 最低的 ``nband`` 个平面波单位矢：
天然正交归一、确定性（无随机数，SCF 轨迹可复现），且是自由电子式起点（Davidson 自行收敛到真实本征态）。

**暖启动**（``psi_init`` = 上一 SCF 代本征矢）把 Davidson 的起点放到已接近不变子空间处，迭代数下降数个
量级、物理收敛到同一本征态。SCF 收敛处上一代本征矢可能已是**不变子空间**，此时 Davidson 的扩增方向
残差会低于它自己的秩亏护栏（1e-12）——那是"已收敛"而不是错误，故先用一次 Rayleigh-Ritz 判定残差
（:data:`WARM_START_RESIDUAL_NORM`），低于阈值就直接用 RR 结果返回（那次 ``Hψ`` 本也省不掉）。

工作区只有 ``(nband, ng)`` 级数组与 Davidson 的 ``(2·nband, ng)`` 子空间，8 GB 显存/内存预算下
``nband`` 自动策略（ADR-0025 决策 4）是内存占用的旋钮。**不做** k 并行协调（wave-4/07）、GPU
（:mod:`adm.scf.davidson_gpu`）、工作区跨迭代复用。

自旋（ADR-0032 决策5）：本模块只吃**一份** ``(npt,)`` 势——per-(k,spin) 独立对角化的自旋外层
循环在 :func:`adm.scf.driver._eigensolve._solve_eigenvalues` 里逐通道调用本模块，故每个
``apply_h`` 闭包只捕获自己通道的势，``davidson``/``rayleigh_ritz``/``hpsi`` kernel 一字不改
（跨通道阻塞批处理是后续性能卡）。
"""

from __future__ import annotations

import numpy as np

from ..davidson import DEFAULT_ENERGY_TOLERANCE, DEFAULT_RESIDUAL_TOLERANCE, davidson
from ..davidson import RANK_DEFICIENT_NORM, teter_preconditioner
from ..hamiltonian import hpsi
from ..rayleigh_ritz import rayleigh_ritz

#: 暖启动绕过 Davidson 的判据 = 该余量 × :data:`adm.scf.davidson.RANK_DEFICIENT_NORM`
#: （即"预条件后逐带最小残差 < 1e-11 就不再进 Davidson"）。
#:
#: 理由：SCF 收敛处的上一代本征矢**已经是**（近似）不变子空间，Davidson 首轮把全部带标为未收敛，
#: 其秩亏护栏看的是"预条件后扩增方向范数的**最小值**"——一带残差塌到机器噪声就整体 raise，而那
#: 恰恰是"已收敛"而非错误。故这里先用一次 RR 判定，若预条件后的最小残差已在护栏量级内，就把那次
#: RR 的结果当答案（``ε`` 误差 ~ ``r²/gap``，比 ``r`` 小几个量级）。
#:
#: 判据**复用 kernel 自己的预条件器与护栏常量**（不复制公式、不自造魔数）；余量取 10 是因为
#: Davidson 的护栏比较的是归一化后的方向，这里的估计留一个量级的缓冲。也正因为按预条件后口径判定，
#: 判据对大 ``ecut``（``P`` 可达数百）自动收紧，不会靠猜 ``P`` 的规模。
WARM_START_GUARD_MARGIN = 10.0


def _calc_initial_guess(basis, nband):
    """首代初始猜测 ``(nband, ng)``：``|G+k|²/2`` 最低的 ``nband`` 个平面波（正交归一、确定性）。"""
    order = np.argsort(basis["kinetic"], kind="stable")[:nband]
    guess = np.zeros((nband, basis["ng"]), dtype=np.complex128)
    guess[np.arange(nband), order] = 1.0
    return guess


def _calc_apply_h(basis, potential_g, kb_projectors, kb_coupling, grid_shape, volume):
    """``apply_h`` 闭包：``Hψ`` 三项经 :func:`adm.scf.hamiltonian.hpsi` 作用（禁 ng×ng）。

    Davidson/RR 的接口就是"单参数算符"（ADR-0009：闭包即注入契约），故这里返回闭包而不是
    为每个算子写一个类。捕获的都是循环内**当步**的局部量（``potential_g`` 随迭代变），
    故闭包寿命限于本次求解调用。
    """

    def apply_h(coefficients):
        return hpsi(coefficients, basis, potential_g, kb_projectors, kb_coupling, grid_shape, volume)

    return apply_h


def _calc_rayleigh_ritz_once(apply_h, psi_init, nband, kinetic):
    """对给定子空间做一次 RR：返回 ``(evals, psi_ritz, guarded_residual_norm, residual_norms)``。

    ``guarded_residual_norm`` 是**预条件后**残差 ``‖(H − ε·S)ψ_Ritz‖ / P`` 的**逐带最小值**
    （``S = I``，NCPP）——与 Davidson 秩亏护栏的比较口径一致（见 :data:`WARM_START_GUARD_MARGIN`）。
    ``residual_norms`` 是同一次 RR 的**真残差** ``‖Hψ_Ritz − εψ_Ritz‖`` 逐带范数（与 Davidson
    残差门同口径，ADR-0083 D1/D5；零额外算符作用）。
    """
    applied = apply_h(psi_init)
    evals, psi_ritz, hpsi_ritz, _ = rayleigh_ritz(psi_init, applied, nband)
    raw_residual = hpsi_ritz - evals[:, None] * psi_ritz
    residual = raw_residual / teter_preconditioner(kinetic)[None, :]
    residual_norms = np.sqrt(np.sum(np.abs(raw_residual) ** 2, axis=1))
    return evals, psi_ritz, float(np.sqrt(np.sum(np.abs(residual) ** 2, axis=1)).min()), residual_norms


def _eigen_info(converged, residual_norms, niter):
    """本征诊断记录（D7 最小）：逐带收敛位 + 残差范数 + 迭代数 + NOT_CONVERGED 标志。"""
    converged_array = np.asarray(converged, dtype=bool)
    residual_array = np.asarray(residual_norms, dtype=np.float64)
    unconverged_bands = int(np.count_nonzero(~converged_array))
    return {
        "status": "ok" if unconverged_bands == 0 else "not_converged",
        "not_converged": unconverged_bands != 0,
        "converged": converged_array,
        "residual_norms": residual_array,
        "unconverged_bands": unconverged_bands,
        "residual_max": float(residual_array.max()) if residual_array.size else 0.0,
        "niter": int(niter),
    }


def _summarize_eigen(diagnostics):
    """把逐 (通道×k) 的本征诊断折叠成一份结果诊断（ADR-0083 D7 结果对象的 NOT_CONVERGED 标志）。

    矩阵自由路径 ``diagnostics`` 是 per-k 或 ``[ispin][ik]`` 的诊断 dict 树（:mod:`._matrixfree`
    的 ``_eigen_info``）；稠密策略 ``None``（全谱无迭代判据）。返回 ``None`` 或
    ``{status, not_converged, unconverged_bands, residual_max, niter_max}``；**仅记录、不改变
    SCF 续/停策略**（本征未收敛 ≠ 终止 SCF）。
    """
    if diagnostics is None:
        return None
    flat = []

    def collect(node):
        if node is None:
            return
        if isinstance(node, dict):
            flat.append(node)
            return
        for item in node:
            collect(item)

    collect(diagnostics)
    if not flat:
        return None
    not_converged = any(bool(info["not_converged"]) for info in flat)
    return {
        "status": "not_converged" if not_converged else "ok",
        "not_converged": not_converged,
        "unconverged_bands": sum(int(info["unconverged_bands"]) for info in flat),
        "residual_max": max(float(info["residual_max"]) for info in flat),
        "niter_max": max(int(info["niter"]) for info in flat),
    }


def _solve_k_point_matrixfree(
    basis,
    kb_data,
    potential_g,
    grid_shape,
    volume,
    nband,
    psi_init,
    davidson_kernel,
    energy_tolerance=DEFAULT_ENERGY_TOLERANCE,
):
    """一个 k 的矩阵自由迭代求解 → ``(evals (nband,), psi (nband, ng), info)``（Hartree）。

    暖启动已是不变子空间（预条件后逐带最小残差 < ``WARM_START_GUARD_MARGIN ·
    RANK_DEFICIENT_NORM``）时，那次 RR 的结果就是答案；否则交给
    :func:`adm.scf.davidson.davidson`（``max_subspace=ng`` 是它自己的子空间护栏）。
    ``energy_tolerance`` 透传为 Davidson 的 ``|Δε|`` 门（ADR-0083 D11：参考驱动每步由
    :func:`adm.scf.schedule.get_davidson_conv_thr` 调度，缺省 = kernel 缺省）。
    ``info`` 是逐带收敛/残差诊断 dict（见 :func:`_eigen_info`）；**默认不因未收敛硬停**
    （ADR-0083 D7：本征未收敛 ≠ 终止 SCF，结果对象如实带标志与诊断）。
    """
    kb_projectors, kb_coupling = kb_data
    apply_h = _calc_apply_h(basis, potential_g, kb_projectors, kb_coupling, grid_shape, volume)
    evals, psi, guarded_residual_norm, ritz_residual_norms = _calc_rayleigh_ritz_once(
        apply_h, psi_init, nband, basis["kinetic"]
    )
    if guarded_residual_norm < WARM_START_GUARD_MARGIN * RANK_DEFICIENT_NORM:
        converged = np.asarray(ritz_residual_norms) < DEFAULT_RESIDUAL_TOLERANCE
        return evals, psi, _eigen_info(converged, ritz_residual_norms, 0)
    evals, psi, _, niter, converged, residual_norms = davidson_kernel(
        apply_h,
        psi_init,
        nband,
        basis["kinetic"],
        energy_tolerance=energy_tolerance,
        max_subspace=basis["ng"],
    )
    return evals, psi, _eigen_info(converged, residual_norms, niter)


def _solve_matrixfree_all(
    k_bases,
    kb_data,
    potential_g,
    grid_shape,
    volume,
    nband,
    evecs_previous,
    davidson_kernel,
    energy_tolerance=DEFAULT_ENERGY_TOLERANCE,
):
    """逐 k 矩阵自由求解，返回 ``(evals_all, evecs_all, diagnostics)``。

    ``evecs_all[ik] = psiᵀ``；``diagnostics[ik]`` 是该 k 的本征诊断 dict（:func:`_eigen_info`）。

    ``potential_g`` 是**单份** ``(npt,)`` 势（自旋时调用方每通道各调一次本函数，见模块文档）。
    ``evecs_previous`` 是上一代的 ``evecs_all``（``(ng, nband)`` 列矢约定）；矩阵转置取回
    ``(nband, ng)`` 的行布局**不做共轭**（不是伴随），与 :mod:`adm.scf.rayleigh_ritz` 的
    ``ψ ← vccᵀ·ψ`` 同一约定。``energy_tolerance`` 逐 k 透传（本代 SCF 的 Davidson ``|Δε|`` 门）。
    """
    evals_all = []
    evecs_all = []
    diagnostics = []
    for ik, basis in enumerate(k_bases):
        psi_init = (
            _calc_initial_guess(basis, nband)
            if evecs_previous is None
            else evecs_previous[ik].T
        )
        evals, psi, info = _solve_k_point_matrixfree(
            basis,
            kb_data[ik],
            potential_g,
            grid_shape,
            volume,
            nband,
            psi_init,
            davidson_kernel,
            energy_tolerance,
        )
        evals_all.append(evals)
        evecs_all.append(psi.T)
        diagnostics.append(info)
    return evals_all, evecs_all, diagnostics
