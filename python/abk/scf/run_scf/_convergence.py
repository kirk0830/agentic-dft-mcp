"""收敛判据量与密度混合：密度残差 ``drho``、收敛判定、下一步的 ``ρ_in`` 与更新后的历史。

判据位与历史都以**返回值**传递，不翻任何跨迭代旗标（ADR-0027 禁则 1：循环代际量是驱动局部值）。
"""

from __future__ import annotations

import numpy as np


def _calc_drho(difference, cell_volume_per_point, number_of_electrons):
    """密度残差 ``‖Δρ‖ / N_e``（体积归一化，``drho_history`` 的收敛判据量）。"""
    return float(np.sqrt(cell_volume_per_point * np.sum(difference**2)) / number_of_electrons)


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
