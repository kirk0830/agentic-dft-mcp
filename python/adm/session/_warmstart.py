"""暖启动判定编排（ADR-0039:139：psi_init 选择与 RR 旁路护栏留 Python 编排，C++ 不 fusion）。

判据与 :func:`adm.scf.driver._matrixfree._calc_rayleigh_ritz_once` **同口径**：先做一次
Rayleigh-Ritz，再算**预条件后**逐带残差范数的最小值；它低于
``WARM_START_GUARD_MARGIN · RANK_DEFICIENT_NORM``（即 ``WARM_START_RESIDUAL_NORM``）就说明上一代
波函数已是不变子空间，那次 RR 的结果就是答案（省一轮 Davidson）；否则交给
:meth:`adm.session.Session.eigensolve`。阈值与预条件器一律从 kernel **import**（ADR-0019：不复制
公式、不自造魔数），故 ``ecut`` 变化时判据自动随之收紧。

旋转只在 ``(nband, nband)`` / ``(nband, ng)`` 小矩阵上做（禁 ng×ng 稠密 H）。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from adm import _core
from adm.scf.davidson import (
    DEFAULT_ENERGY_TOLERANCE,
    DEFAULT_EXPANSION_FACTOR,
    DEFAULT_MAX_ITERATIONS,
    DEFAULT_RESIDUAL_TOLERANCE,
    RANK_DEFICIENT_NORM,
    teter_preconditioner,
)
from adm.scf.driver._matrixfree import WARM_START_GUARD_MARGIN, _calc_initial_guess

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from ._facade import Session

#: RR 旁路的判据阈值 = 余量 × kernel 秩亏护栏（与 ``_matrixfree`` 同一乘积，非新魔数）。
WARM_START_RESIDUAL_NORM = WARM_START_GUARD_MARGIN * RANK_DEFICIENT_NORM

#: 判据护栏的物理含义：预条件后逐带残差最小值在此量级以下 ⇒ 已是不变子空间。
_EMPTY_WARM_START_MESSAGE = (
    "wfc(ik) 全为零：暖启动需要上一代本征矢，首代请先 init_wfc(session, ik, nband)"
)


def init_wfc(session: Session, ik: int, nband: int) -> None:
    """首代起点写进 ``wfc(ik)``：``|G+k|²/2`` 最低的 ``nband`` 个平面波单位矢（确定性）。

    物理：把 ``ψ`` 初始化为最低动能的平面波单位矢（每个带在 ``(nband, ng_w(ik))`` complex128 的
    front 缓冲里占一行，该行在动能最小分量处为 1、其余 0，即倒空间系数，``Σ_G|ψ_G|²=1``）。纯
    播种，不含数值优化；``kinetic(ik)`` 的排序决定选中哪几个平面波。

    公式唯一实现在 :func:`adm.scf.driver._matrixfree._calc_initial_guess`（只读 import 复用，
    ADR-0019），这里只把它的输出搬进驻留 front（``push_wfc``）；首代之后 warm start 一律取上一代
    front，故本原语**只在首次/density 重启后调用**。前置：``allocate_eigensolve`` + ``allocate_kb``
    （``kinetic(ik)`` 已由 ``init_gplusk_ekin_kb`` 填好）。
    """
    guess = _calc_initial_guess(
        {"kinetic": session.kinetic(ik), "ng": int(session.map_wave(ik).ngmax)}, int(nband)
    )
    session.push_wfc(ik, guess)


def _calc_guarded_residual(
    session: Session, ik: int, nband: int
) -> tuple[object, NDArray[np.float64], float, NDArray[np.float64]]:
    """一次 RR 并返回 ``(status, evals, 预条件后逐带残差最小值)``（暖启动判据量）。

    ``hpsi`` 的 ``psi``/``result`` 都传 ``None`` ⇒ 直接消费驻留 ``wfc(ik)`` 并写驻留
    ``hpsi_apply(ik)``（三轨同一 None 哨兵语义，M2c HPSI），**不**把 host 快照再传回设备
    （ADR-0080 A2：删 guard 的 ψ D2H→H2D 往返）；``applied`` 在 ``hpsi`` 之后取（无存活旧副本
    ⇒ 不触发别名刷新式二次 D2H）。旋转 ``psi_rot = vccᵀψ`` / ``hpsi_rot = vccᵀHψ`` 只用
    ``nband×ng`` 与 ``nband²`` 收缩。残差取 ``‖(H − ε)·ψ_Ritz‖ / P`` 的逐带最小值——与
    Davidson 秩亏护栏的比较口径一致（见 :data:`WARM_START_RESIDUAL_NORM`）。

    本函数返回时 ``hpsi_apply(ik)`` 就是当前 ``wfc(ik)`` front 的 ``Hψ``，且其后（``rayleigh_ritz``
    只写 ``wfc_back``/``hpsi_rotated``）无人写 ``wfc``/``hpsi_apply`` ⇒ ``solve_warm`` 借此对
    ``eigensolve`` 显式传 ``hpsi_ready=True``（复用前提见 :meth:`adm.session.Session.eigensolve`）。
    """
    coefficients = session.wfc(ik)
    if not np.any(coefficients):
        raise ValueError(_EMPTY_WARM_START_MESSAGE)
    session.hpsi(ik, None, None)
    applied = session.hpsi_apply(ik)
    status, evals, _evals_all, evecs_all = session.rayleigh_ritz(ik, int(nband))
    psi_rotated = evecs_all.T @ coefficients
    hpsi_rotated = evecs_all.T @ applied
    preconditioner = teter_preconditioner(np.asarray(session.kinetic(ik)))
    raw_residual = hpsi_rotated - evals[:, None] * psi_rotated  # 真残差 (H−εS)ψ_Ritz（S=I）
    residual = raw_residual / preconditioner[None, :]
    raw_norms = np.sqrt(np.sum(np.abs(raw_residual) ** 2, axis=1))
    return status, evals, float(np.sqrt(np.sum(np.abs(residual) ** 2, axis=1)).min()), raw_norms


def solve_warm(
    session: Session,
    ik: int,
    *,
    nband: int,
    energy_tolerance: float = DEFAULT_ENERGY_TOLERANCE,
    residual_tolerance: float = DEFAULT_RESIDUAL_TOLERANCE,
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
    expansion_factor: int = DEFAULT_EXPANSION_FACTOR,
    max_subspace: int | None = None,
    fetch_evals: bool = True,
) -> tuple[
    NDArray[np.float64] | None,
    object,
    bool,
    NDArray[np.bool_],
    NDArray[np.float64],
    int,
]:
    """一个 k 的暖启动求解：RR 旁路或 Davidson，返回扩展的 6 元诊断元组。

    返回 ``(evals, status, used_rr_bypass, converged, residual_norms, niter)``：

    - ``evals``：``ε_nk``（Hartree，升序 float64 **副本**；``fetch_evals=False`` 时为 ``None``）；
    - ``status``：**实际跑过的那个求解器**的状态枚举（RR 旁路 = ``RayleighRitzStatus``；
      Davidson = ``DavidsonStatus``，可以是 ``OK`` 或 ``NOT_CONVERGED``）；
    - ``used_rr_bypass``：是否走「上一代波函数已是不变子空间」的 RR 旁路；
    - ``converged``：``(nband,)`` bool（Davidson 逐带双门；RR 旁路按真残差门判定）；
    - ``residual_norms``：``(nband,)`` float64 末轮逐带真残差范数（诊断）；RR 旁路取自同一次 RR；
    - ``niter``：Davidson 迭代轮数（RR 旁路 = 0）。

    ``status`` 消费口径：``OK`` / ``NOT_CONVERGED`` 的输出都是有效末轮结果（``NOT_CONVERGED``
    由 ``converged`` 逐带标志与 ``residual_norms`` 诊断体现，不是失败）；其余非 OK 才表示内核
    失败、``evals`` 是驻留残留值（不是占位零）。故调用方**不得静默丢弃** ``converged``/``niter``/
    残差范数（ADR-0083 D7）。两个分支都换了 wfc 指针或重写了驻留缓冲，故本函数只返回 ``evals``
    的**副本**；调用方此后的 ``wfc(ik)`` 视图须重取。``max_subspace=None`` ⇒ 取该 k 球容量
    ``ng_w(ik)``（``map_wave(ik).ngmax``）。

    ``fetch_evals``（可选参，缺省 ``True`` ＝本函数既有行为）：``True`` ⇒ 逐 k 取一次 ``evals(ik)``
    副本放进返回值第 0 位；``False`` ⇒ **不做这次 k 尾 device→host 取数**，第 0 位返回 ``None``，
    evals 留在驻留 ``evals(ik)`` 槽，由调用方在 join 点一次批量取全 k
    （:func:`adm.session._evals_batch.read_evals_batch`，值逐位同各 k 副本）。参考 SCF 走 ``False``
    ＋ join 批量（省每 k 一个同步钉）；MCP tool 与本函数其它调用方不传 ⇒ 逐字同现行为。
    """
    nband = int(nband)
    ng = int(session.map_wave(ik).ngmax)
    status, evals_ritz, guarded_residual, ritz_residual_norms = _calc_guarded_residual(
        session, ik, nband
    )
    if status == _core.binding.RayleighRitzStatus.OK and guarded_residual < WARM_START_RESIDUAL_NORM:
        session.accept_wfc(ik)  # back(ik) 已是 psi_rot：accept 后与 evals 视图一并重取
        session.push_evals(ik, evals_ritz)
        converged = np.asarray(ritz_residual_norms) < float(residual_tolerance)
        return (
            (np.array(session.evals(ik)) if fetch_evals else None),
            status,
            True,
            np.asarray(converged, dtype=bool),
            np.asarray(ritz_residual_norms, dtype=np.float64),
            0,
        )
    status, converged, niter, residual_norms = session.eigensolve(
        ik,
        nband,
        float(energy_tolerance),
        int(max_iterations),
        int(expansion_factor),
        ng if max_subspace is None else int(max_subspace),
        hpsi_ready=True,
        residual_tolerance=float(residual_tolerance),
    )
    return (
        (np.array(session.evals(ik)) if fetch_evals else None),
        status,
        False,
        np.asarray(converged, dtype=bool),
        np.asarray(residual_norms, dtype=np.float64),
        int(niter),
    )
