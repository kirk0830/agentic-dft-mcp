"""返回 dict 装配（键 / 形状 / 类型契约：单 k 的 ``evals``/``occupation`` 一维，多 k per-k list）。

自旋加法扩展（ADR-0032 决策6，BL-spin-06a）：``rho_grid`` **始终是总价密度** ``(npt,)``（向后
兼容，ase/stress 透传不感知）；``rho_spin`` 是通道末轴的 ``(npt, nspin)`` 价密度（``nspin=1``
为 ``None``）、``total_moment`` 是总磁矩 ``∫(ρ_up − ρ_down)dr``（单位 μ_B；``nspin=1`` 为 0）。

``evals`` / ``occupation`` 的 k 轴展平随 ``nspin`` 加一层自旋轴（与 :mod:`._eigensolve` 的
``[ispin][ik]`` 返回同形）：``nspin=1`` 单 k 是一维数组、多 k 是每 k 一个数组（既有契约逐位不变）；
``nspin=2`` 单 k 是**逐通道一维数组的列表**、多 k 是 ``[ispin][ik]`` 的双层列表。
"""

from __future__ import annotations


def _drop_single_k(values, single_k, nspin):
    """单 k 时去掉 k 轴：``nspin=1`` 返回一维数组、``nspin=2`` 返回逐通道一维数组的列表。"""
    if not single_k:
        return values
    if nspin == 1:
        return values[0]
    return [channel[0] for channel in values]


def _assemble_result(
    total_energy,
    free_energy,
    entropy,
    fermi_energy,
    energy_terms,
    forces,
    evals_all,
    occupations,
    kpoints,
    drho_history,
    energy_history,
    converged,
    charge,
    rho_grid,
    number_of_electrons,
    pws,
    config,
    nspin,
    single_k,
    rho_spin,
    total_moment,
    convergence_diagnostics=None,
):
    """装配返回 dict（单 k 的 evals/occupation 一维，多 k per-k list；自旋键为加法扩展）。"""
    return {
        "energy": total_energy,
        "free_energy": free_energy,
        "entropy": entropy,
        "fermi_energy": fermi_energy,
        "energy_terms": energy_terms,
        "forces": forces,
        # 单 k（Γ）保持一维数组（既有契约逐位不变）；多 k 时每 k 一个数组（各 k 的 ng 可不同）。
        "evals": _drop_single_k(evals_all, single_k, nspin),
        "occupation": _drop_single_k(occupations, single_k, nspin),
        "kpoints": kpoints,
        "drho_history": drho_history,
        "energy_history": energy_history,
        "convergence_diagnostics": convergence_diagnostics,
        "n_iterations": len(drho_history),
        "converged": converged,
        "charge": charge,
        "rho_grid": rho_grid,
        "rho_spin": rho_spin,
        "total_moment": total_moment,
        "n_electrons": float(number_of_electrons),
        "pws": pws,
        "config": config,
    }
