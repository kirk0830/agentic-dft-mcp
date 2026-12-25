"""Davidson 收敛阈的自适应调度原语（schedule；ADR-0083 D8 增补，QE ``ethr`` 律映射）。

:func:`get_davidson_conv_thr` 是**无状态纯函数**：调用方（agent 或参考 SCF 环）持
``ethr_prev`` 跨轮累积，每代把密度残差的能量型自洽误差 ``dr2_energy`` 喂进来，得下一轮本征
求解的 ``energy_tolerance``（``|Δε|`` 门）。主律（全标量 **Hartree**）::

    ethr_next = max(floor, min(base, coefficient · dr2_energy / max(1, n_electrons)))

- ``dr2_energy`` 是 :func:`adm.session.calc_density_residual_energy` 的 Hartree 能量型误差且
  **未**除以电子数——除法在本律内做（QE 同口径：阈值的物理含义是「每电子能量误差的安全裕度」）。
- ``floor`` 缺省 ``5e-14`` Ha ＝ QE 的 ``1e-13`` Ry 下限（1 Ry ＝ 0.5 Ha；QE 注释：阈太紧迭代
  对角化会失稳）。
- **只收紧不放宽**：``MIN`` 单调收紧，仅被 ``floor`` 截断；``base`` ＝ ``ethr_prev``，显式给
  ``anchor`` 时从 ``anchor`` 起算（把 QE「每离子步第 2 代复位锚值」显式化，复位与否由调用方定）。
- 电子数护栏 ``max(1, n_electrons)``：``n_electrons = 0`` 与 1 同（不除零、不放大）。
- 出参只有 ``ethr``（喂本征求解的 ``energy_tolerance``）；残差第二门 ``residual_tolerance`` 是
  静态可达档，**不**联动调度。

**不做**：oracle（``run`` / ``reference_scf``）的 schedule 接线（留后续卡）、状态持有（
``ethr_prev`` 是调用方的循环局部值）、把 ``residual_tolerance`` 一并调度。
"""

from __future__ import annotations

import math

__all__ = [
    "DEFAULT_SCHEDULE_COEFFICIENT",
    "DEFAULT_SCHEDULE_FLOOR",
    "SCF_SCHEDULE_FLOOR",
    "get_davidson_conv_thr",
]

#: 阈值收紧密度系数（QE 普通情形同值；轨道分辨 DFT+U 分支 0.05 由调用方显式传）。
DEFAULT_SCHEDULE_COEFFICIENT = 0.1
#: 阈值下限（Hartree）：QE ``1e-13`` Ry → ``5e-14`` Ha（太紧会让迭代对角化失稳）。
DEFAULT_SCHEDULE_FLOOR = 5e-14
#: SCF oracle 环（``run`` / ``reference_scf``）调度下限（Hartree）：比 QE 原式下限高一档。
#: 冻结的非正交 Davidson 变体（ADR-0023 决策 4）秩亏护栏在预条件残差范数 ``1e-12``
#: （:data:`adm.scf.davidson.RANK_DEFICIENT_NORM`）处对"真正扩增"raise；``|Δε|`` 门压到
#: ``<= 3e-13`` 时"残差门已过、仅 |Δε| 未过"的带继续扩增并撞护栏（ζ=0 小展宽 / 多物种应力
#: FD 腿实测 5e-14 / 1e-13 / 3e-13 皆 ``ValueError``）。下限也不能过松：``1e-11`` 使 GPU 轨
#: nspin2 多物种 ``tol_drho=1e-9`` 密度噪声地板超门（实测 100 代不收敛）。取 ``5e-12`` 同时
#: 避开两者（DB-C3 实测：GPU 套件 389 / 应力 FD 慢门 / matrixfree 稠密对照全绿；仍自缺省
#: 锚值 1e-10 单调收紧，远严于 SCF 收敛门 1e-8）。
SCF_SCHEDULE_FLOOR = 5e-12


def _finite(name: str, value: float) -> float:
    """转 float 并拒绝非有限值（NaN/Inf 不静默进阈值链）。"""
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} 必须是有限数，收到 {value!r}")
    return number


def _positive(name: str, value: float) -> float:
    """正标量入参（阈值、系数、下限）。"""
    number = _finite(name, value)
    if not number > 0.0:
        raise ValueError(f"{name} 必须为正，收到 {value!r}")
    return number


def _non_negative(name: str, value: float) -> float:
    """非负标量入参（能量型残差、电子数）。"""
    number = _finite(name, value)
    if number < 0.0:
        raise ValueError(f"{name} 不能为负，收到 {value!r}")
    return number


def get_davidson_conv_thr(
    ethr_prev: float,
    dr2_energy: float,
    n_electrons: float,
    *,
    coefficient: float = DEFAULT_SCHEDULE_COEFFICIENT,
    floor: float = DEFAULT_SCHEDULE_FLOOR,
    anchor: float | None = None,
) -> float:
    """Davidson 收敛阈自适应调度（QE ``ethr`` 律，**无状态纯函数**，全标量 **Hartree**）。

    主律 ``ethr_next = max(floor, min(base, coefficient·dr2_energy/max(1, n_electrons)))``：
    只收紧不放宽（``MIN``），仅被下限 ``floor`` 截断。``dr2_energy`` 是密度残差的**能量型**
    自洽误差（Hartree，**未** ÷ 电子数，:func:`adm.session.calc_density_residual_energy` 的
    输出），除法在本律内做；``base`` ＝ ``ethr_prev``，显式给 ``anchor`` 时从它起算（复位锚值，
    由调用方决定何时复位）。出参喂本征求解的 ``energy_tolerance``（``|Δε|`` 门）；残差第二门
    ``residual_tolerance`` 是静态可达档，**不**联动调度。

    Args
        ethr_prev: 上一轮收敛阈（Hartree，正；调用方持有，跨轮传递）。
        dr2_energy: 密度残差能量型自洽误差（Hartree，未 ÷ 电子数）。
        n_electrons: 价电子数；律内 ``max(1, n_electrons)`` 除零护栏（0 与 1 同）。
        coefficient: 安全裕度系数（缺省 0.1 ＝ QE 普通情形；轨道分辨分支 0.05 可显式传）。
        floor: 收敛阈下限（Hartree，正；缺省 5e-14 ＝ 1e-13 Ry）。
        anchor: 复位锚值（Hartree，正）；给定时 ``MIN`` 项从它起算而非 ``ethr_prev``。

    Returns
        下一轮 ``ethr_next``（Python float，Hartree）：
        ``max(floor, min(base, coefficient·dr2_energy/max(1, n_electrons)))``，
        ``base`` ＝ ``anchor``（给定）或 ``ethr_prev``（缺省）。

    Raises
        ValueError: 入参非有限，或 ``coefficient``/``floor``/``ethr_prev``/``anchor`` 非正、
            ``dr2_energy``/``n_electrons`` 为负（物理上不可能的值不静默吸收）。
    """
    previous = _positive("ethr_prev", ethr_prev)
    residual = _non_negative("dr2_energy", dr2_energy)
    electrons = _non_negative("n_electrons", n_electrons)
    margin = _positive("coefficient", coefficient)
    lower = _positive("floor", floor)
    base = previous if anchor is None else _positive("anchor", anchor)
    return float(max(lower, min(base, margin * residual / max(1.0, electrons))))
