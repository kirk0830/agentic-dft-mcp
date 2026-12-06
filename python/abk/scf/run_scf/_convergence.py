"""收敛判据量与密度混合：密度残差 ``drho``、收敛判定、下一步的 ``ρ_in`` 与更新后的历史。

判据位与历史都以**返回值**传递，不翻任何跨迭代旗标（ADR-0027 禁则 1：循环代际量是驱动局部值）。
"""

from __future__ import annotations

import numpy as np


def _calc_drho(difference, cell_volume_per_point, number_of_electrons):
    """密度残差 ``‖Δρ‖ / N_e``（体积归一化，``drho_history`` 的收敛判据量）。"""
    return float(np.sqrt(cell_volume_per_point * np.sum(difference**2)) / number_of_electrons)


def _calc_spin_drho(
    difference, difference_magnetization, cell_volume_per_point, number_of_electrons
):
    """自旋收敛残差：总密度残差与**磁矩残差**取较大者（``None`` = 单通道，逐位退回一条）。

    磁矩 ``m = ρ_up − ρ_down`` 是自旋 SCF 的第二个自由度（ADR-0032 决策3），它与总密度用同一
    体积/电子数归一。只判总密度会让「总电荷已定、磁矩仍在漂移」的迭代被判绿，故取较大者；
    ζ=0（``m ≡ 0``）时磁矩残差恰为 0，``max`` 逐位退回总密度残差（nspin=1 与 06a 的 ζ=0 流
    因此收敛轨迹不变）。
    """
    drho = _calc_drho(difference, cell_volume_per_point, number_of_electrons)
    if difference_magnetization is None:
        return drho
    drho_moment = _calc_drho(
        difference_magnetization, cell_volume_per_point, number_of_electrons
    )
    return max(drho, drho_moment)


def _check_convergence(drho, free_energy, previous_free_energy, tol_drho, tol_energy):
    """收敛判据：密度残差 < ``tol_drho`` **且** ``|ΔF| < tol_energy``（首步无历史能量，不判收敛）。

    能量变化按 Mermin 自由能（``σ = 0`` 时 ``F ≡ E``）；返回收敛位，不翻任何跨迭代旗标。
    """
    if previous_free_energy is None:
        return False
    return drho < tol_drho and abs(free_energy - previous_free_energy) < tol_energy


def _mix_density(rho_out, rho_in, difference, history, mix_method, mix_alpha, history_size, mix):
    """混合一步：返回下一步的 ρ_in 与**更新后的历史**（历史以返回值传递，不就地改跨迭代状态）。"""
    mixed = mix(rho_out, rho_in, history, method=mix_method, alpha=mix_alpha)
    history = history + [(rho_out, difference)]
    if len(history) > history_size:
        history = history[1:]
    return np.real(mixed), history
