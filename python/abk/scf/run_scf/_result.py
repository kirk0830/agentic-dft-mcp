"""返回 dict 装配（键 / 形状 / 类型契约一字不变：单 k 的 ``evals``/``occupation`` 一维，多 k per-k list）。"""

from __future__ import annotations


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
    single_k,
):
    """装配返回 dict（键 / 形状 / 类型契约一字不变：单 k 的 evals/occupation 一维，多 k per-k list）。"""
    return {
        "energy": total_energy,
        "free_energy": free_energy,
        "entropy": entropy,
        "fermi_energy": fermi_energy,
        "energy_terms": energy_terms,
        "forces": forces,
        # 单 k（Γ）保持一维数组（既有契约逐位不变）；多 k 时每 k 一个数组（各 k 的 ng 可不同）。
        "evals": evals_all[0] if single_k else evals_all,
        "occupation": occupations[0] if single_k else occupations,
        "kpoints": kpoints,
        "drho_history": drho_history,
        "energy_history": energy_history,
        "n_iterations": len(drho_history),
        "converged": converged,
        "charge": charge,
        "rho_grid": rho_grid,
        "n_electrons": float(number_of_electrons),
        "pws": pws,
        "config": config,
    }
