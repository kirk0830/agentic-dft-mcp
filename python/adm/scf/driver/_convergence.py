"""收敛判据量与密度混合：密度残差 ``drho``、收敛判定、下一步的 ``ρ_in`` 与更新后的历史。

判据位与历史都以**返回值**传递，不翻任何跨迭代旗标（ADR-0027 禁则 1：循环代际量是驱动局部值）。
"""

from __future__ import annotations

import numpy as np


def _calc_drho(difference, cell_volume_per_point, number_of_electrons):
    """密度残差 ``‖Δρ‖ / N_e``（体积归一化，``drho_history`` 的收敛判据量）。"""
    return float(np.sqrt(cell_volume_per_point * np.sum(difference**2)) / number_of_electrons)


def _calc_drho_channels(
    difference, difference_magnetization, cell_volume_per_point, number_of_electrons
):
    """逐通道残差 ``(drho_rho, drho_m)``：单通道时磁矩位为 ``None``（ADR-0054 D2）。"""
    drho_rho = _calc_drho(difference, cell_volume_per_point, number_of_electrons)
    if difference_magnetization is None:
        return drho_rho, None
    return drho_rho, _calc_drho(
        difference_magnetization, cell_volume_per_point, number_of_electrons
    )


def _calc_spin_drho(
    difference, difference_magnetization, cell_volume_per_point, number_of_electrons
):
    """自旋收敛残差：总密度残差与**磁矩残差**取较大者（``None`` = 单通道，逐位退回一条）。

    磁矩 ``m = ρ_up − ρ_down`` 是自旋 SCF 的第二个自由度（ADR-0032 决策3），它与总密度用同一
    体积/电子数归一。只判总密度会让「总电荷已定、磁矩仍在漂移」的迭代被判绿，故取较大者；
    ζ=0（``m ≡ 0``）时磁矩残差恰为 0，``max`` 逐位退回总密度残差（nspin=1 与 06a 的 ζ=0 流
    因此收敛轨迹不变）。
    """
    drho_rho, drho_moment = _calc_drho_channels(
        difference, difference_magnetization, cell_volume_per_point, number_of_electrons
    )
    return drho_rho if drho_moment is None else max(drho_rho, drho_moment)


def _residual_log10(drho, floor):
    """``log10(max(drho, floor))``：0 残差（ζ=0 磁矩路）取下限，避免 ``-inf``。"""
    return float(np.log10(max(float(drho), floor)))


def _fitted_slope(window):
    """滑动窗口 ``log10(drho)`` 对步序的最小二乘斜率（单位：量级/步）；不足 2 点返回 ``None``。"""
    if len(window) < 2:
        return None
    steps = np.arange(len(window), dtype=np.float64)
    values = np.asarray(window, dtype=np.float64)
    centered = steps - steps.mean()
    denominator = float(np.sum(centered**2))
    if denominator <= 0.0:
        return None
    return float(np.sum(centered * (values - values.mean())) / denominator)


def _update_slope_window(window, drho, window_size, floor):
    """把本步残差并入滑动窗口（最多保留 ``window_size`` 个 log10 值）。"""
    updated = list(window) + [_residual_log10(drho, floor)]
    if len(updated) > window_size:
        updated = updated[len(updated) - window_size :]
    return updated


def _evaluate_channel(
    drho,
    window,
    stall_count,
    *,
    tol_drho,
    osc_slope_thr,
    osc_window,
    stall_slope_thr,
    stall_steps,
    floor,
):
    """更新一个通道的斜率窗口与停滞计数（ADR-0054 D1/D2）。

    返回 ``(window, stall_count, oscillation_slope, stall_slope)``：``oscillation_slope`` 仅在
    窗口满、残差仍高于收敛门且斜率 > ``osc_slope_thr`` 时非 ``None``（触发 DIIS 历史重启）；
    ``stall_slope`` 仅在斜率 > ``stall_slope_thr`` 连续 ``stall_steps`` 次时非 ``None``（早停）。
    """
    updated = _update_slope_window(window, drho, osc_window, floor)
    slope = _fitted_slope(updated) if len(updated) >= osc_window else None
    oscillation_slope = (
        slope if slope is not None and drho > tol_drho and slope > osc_slope_thr else None
    )
    stalled = stall_count + 1 if slope is not None and slope > stall_slope_thr else 0
    stall_slope = slope if stalled >= stall_steps else None
    return updated, stalled, oscillation_slope, stall_slope


def _early_stop_on_divergence(
    iteration, drho_rho, drho_moment, initial_rho, initial_m, factor, tol_drho
):
    """发散早停：任一通道残差 > ``factor × 该通道首步残差``（ADR-0054 D2）返回诊断 dict，
    否则 ``None``。

    **零起点通道不参与 ratio**（ADR-0082 D13）：通道首步残差 ``≤ tol_drho`` 说明它从
    **已收敛量级**起步——最典型的是 ζ=0 磁矩通道（``initial_magnetization`` 全零 ⇒ ``m ≡ 0``
    起步，首步残差只剩舍入噪声，实测 ~1e-13）——这样的通道「比首步放大 N 倍」没有物理含义：
    SCF 从非自洽起点放松时该通道先被噪声抬升再收敛，用它的 ratio 判发散就是假触发。
    真发散（自洽解不存在/混合失稳）的通道起点是 O(1e-2) 的非自洽密度残差，远高于收敛门，
    仍被本判据捉住；且振荡/停滞斜率早停两路不依赖本 ratio。
    """
    if factor <= 0.0:
        return None
    channels = [("rho", drho_rho, initial_rho)]
    if drho_moment is not None:
        channels.append(("m", drho_moment, initial_m))
    for channel, drho, initial in channels:
        if initial <= tol_drho:
            continue  # 零起点通道：无有意义的 ratio 基准（见 docstring）
        if drho > factor * initial:
            return {
                "reason": "divergence",
                "channel": channel,
                "iteration": iteration,
                "drho": float(drho),
                "reference_drho": float(initial),
                "factor": float(factor),
            }
    return None


def _check_watch_options(
    osc_detect, osc_slope_thr, osc_window, stall_detect, stall_slope_thr, stall_steps,
    divergence_factor,
):
    """校验振荡/停滞早停参数（非法值立即报错，不静默落默认）。"""
    if (osc_detect or stall_detect) and int(osc_window) < 2:
        raise ValueError(f"osc_window must be >= 2, got {osc_window!r}")
    if osc_detect and not np.isfinite(osc_slope_thr):
        raise ValueError(f"osc_slope_thr must be finite, got {osc_slope_thr!r}")
    if stall_detect and int(stall_steps) < 1:
        raise ValueError(f"stall_steps must be >= 1, got {stall_steps!r}")
    if not np.isfinite(stall_slope_thr):
        raise ValueError(f"stall_slope_thr must be finite, got {stall_slope_thr!r}")
    if not np.isfinite(divergence_factor) or divergence_factor < 0.0:
        raise ValueError(f"divergence_factor must be >= 0 and finite, got {divergence_factor!r}")


def _check_convergence(drho, free_energy, previous_free_energy, tol_drho, tol_energy):
    """收敛判据：密度残差 < ``tol_drho`` **且** ``|ΔF| < tol_energy``（首步无历史能量，不判收敛）。

    能量变化按 Mermin 自由能（``σ = 0`` 时 ``F ≡ E``）；返回收敛位，不翻任何跨迭代旗标。
    """
    if previous_free_energy is None:
        return False
    return drho < tol_drho and abs(free_energy - previous_free_energy) < tol_energy


def _calc_step_residuals(difference, difference_spin, cell_volume_per_point, number_of_electrons):
    """一步收敛残差 ``(drho, drho_rho, drho_moment)``：总/磁矩取较大者（ADR-0032 决策3）。

    ``drho_rho`` / ``drho_moment`` 逐通道给诊断与振荡/停滞判据用；``drho`` 是收敛判据量
    （磁矩通道存在时取两者较大者，否则退回总密度残差）。纯计算，不持任何跨迭代状态。
    """
    drho_rho, drho_moment = _calc_drho_channels(
        difference, difference_spin, cell_volume_per_point, number_of_electrons
    )
    drho = drho_rho if drho_moment is None else max(drho_rho, drho_moment)
    return drho, drho_rho, drho_moment


def _record_residual_history(
    drho,
    drho_rho,
    drho_moment,
    total_energy,
    drho_history,
    energy_history,
    diagnostics,
    drho_rho_initial,
    drho_m_initial,
):
    """残差/能量/诊断记账（**返回值传递**，不改调用方容器；ADR-0027 禁则 1/3）。

    返回更新后的 ``(drho_history, energy_history, diagnostics, drho_rho_initial,
    drho_m_initial)``：逐代追加 ``drho`` / 能量 / 逐通道残差历史；首代残差记作早停 ratio 基准。
    """
    drho_history = [*drho_history, drho]
    energy_history = [*energy_history, total_energy]
    updated = {
        **diagnostics,
        "drho_rho_history": [*diagnostics["drho_rho_history"], drho_rho],
    }
    if drho_moment is not None:
        updated["drho_m_history"] = [*diagnostics["drho_m_history"], drho_moment]
    if drho_rho_initial is None:
        drho_rho_initial = drho_rho
        drho_m_initial = drho_moment
    return drho_history, energy_history, updated, drho_rho_initial, drho_m_initial


def _watch_step(
    iteration,
    drho_rho,
    drho_moment,
    drho_rho_initial,
    drho_m_initial,
    *,
    tol_drho,
    divergence_factor,
    osc_detect,
    osc_slope_thr,
    osc_window,
    stall_detect,
    stall_slope_thr,
    stall_steps,
    floor,
    rho_slope_window,
    rho_stall_count,
    moment_slope_window,
    moment_stall_count,
):
    """一步的振荡/停滞/发散早停编排（ADR-0054 D1/D2 + ADR-0082 D13）：纯计算、返回值传递。

    返回 ``(rho_window, rho_count, moment_window, moment_count, rho_restart_slope,
    moment_restart_slope, early_stop)``：

    - ``rho_restart_slope`` / ``moment_restart_slope`` 非 ``None`` ⇒ 该通道判振荡（窗口/计数已在
      本函数内复位，调用方清空该通道 DIIS 历史并记 restart 诊断）；
    - ``early_stop`` 非 ``None`` ⇒ 发散/停滞早停诊断 dict（调用方置诊断并终止循环）；早停后**不**
      再评估后续通道（rho 停滞直接返回，不评估 m，与原内联编排一致）；
    - ``osc_detect`` 与 ``stall_detect`` 都为假时原样返回（含发散早停也不触发，与既有门控一致）。
    """
    windows_unchanged = (
        rho_slope_window,
        rho_stall_count,
        moment_slope_window,
        moment_stall_count,
    )
    if not (osc_detect or stall_detect):
        return (*windows_unchanged, None, None, None)
    early_stop = _early_stop_on_divergence(
        iteration,
        drho_rho,
        drho_moment,
        drho_rho_initial,
        drho_m_initial,
        divergence_factor,
        tol_drho,
    )
    if early_stop is not None:
        return (*windows_unchanged, None, None, early_stop)
    rho_restart = None
    moment_restart = None
    rho_slope_window, rho_stall_count, osc_slope, stall_slope = _evaluate_channel(
        drho_rho,
        rho_slope_window,
        rho_stall_count,
        tol_drho=tol_drho,
        osc_slope_thr=osc_slope_thr,
        osc_window=osc_window,
        stall_slope_thr=stall_slope_thr,
        stall_steps=stall_steps,
        floor=floor,
    )
    if osc_slope is not None and osc_detect:
        rho_restart = osc_slope
        rho_slope_window = []
        rho_stall_count = 0
    if stall_slope is not None and stall_detect:
        early_stop = {
            "reason": "stall",
            "channel": "rho",
            "iteration": iteration,
            "slope": stall_slope,
        }
        return (
            rho_slope_window,
            rho_stall_count,
            moment_slope_window,
            moment_stall_count,
            rho_restart,
            None,
            early_stop,
        )
    if drho_moment is not None:
        moment_slope_window, moment_stall_count, osc_slope, stall_slope = _evaluate_channel(
            drho_moment,
            moment_slope_window,
            moment_stall_count,
            tol_drho=tol_drho,
            osc_slope_thr=osc_slope_thr,
            osc_window=osc_window,
            stall_slope_thr=stall_slope_thr,
            stall_steps=stall_steps,
            floor=floor,
        )
        if osc_slope is not None and osc_detect:
            moment_restart = osc_slope
            moment_slope_window = []
            moment_stall_count = 0
        if stall_slope is not None and stall_detect:
            early_stop = {
                "reason": "stall",
                "channel": "m",
                "iteration": iteration,
                "slope": stall_slope,
            }
            return (
                rho_slope_window,
                rho_stall_count,
                moment_slope_window,
                moment_stall_count,
                rho_restart,
                moment_restart,
                early_stop,
            )
    return (
        rho_slope_window,
        rho_stall_count,
        moment_slope_window,
        moment_stall_count,
        rho_restart,
        moment_restart,
        None,
    )


def _mix_density(rho_out, rho_in, difference, history, mix_method, mix_alpha, history_size, mix):
    """混合一步：返回下一步的 ρ_in 与**更新后的历史**（历史以返回值传递，不就地改跨迭代状态）。"""
    mixed = mix(rho_out, rho_in, history, method=mix_method, alpha=mix_alpha)
    history = history + [(rho_out, difference)]
    if len(history) > history_size:
        history = history[1:]
    return np.real(mixed), history
