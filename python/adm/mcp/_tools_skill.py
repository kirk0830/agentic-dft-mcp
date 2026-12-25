"""MCP tool 族：skill 与验证（3 个）——"一键跑"与"差分对拍"。

定位（ADR-0042 D6 + F-ORCH）：这三个 tool 是 agent 的**捷径与证据来源**，不是产品主路径。

- :func:`run_to_convergence` 包装 :func:`adm.session.reference_scf`（冻结的参考环，与
  ``run`` 逐位同源）；agent 想自己控每轮粒度时就不调它，改逐原语编排——两条路产出可比。
- :func:`validate_forces_fd` / :func:`validate_stress_fd` 是全 SCF 能量差分的**对拍证据**：它们回
  harness 自己的 ``to_metadata()``（验证记录的既定形状，与驻留场 metadata 不同族，agent 看
  ``quantity`` 即可分辨）。

**薄包装**：本层只做 ``prepare_input`` 归一化（Å 输入契约）与参数透传，没有物理公式。
"""

from __future__ import annotations

from typing import Any

import numpy as np

from adm.scf.davidson import (
    DEFAULT_ENERGY_TOLERANCE,
    DEFAULT_EXPANSION_FACTOR,
    DEFAULT_MAX_ITERATIONS,
    DEFAULT_RESIDUAL_TOLERANCE,
)
from adm.scf.input import prepare_input
from adm.scf.driver._setup import DEFAULT_NBAND_SMEARING_FACTOR
from adm.session import reference_scf
from adm.validation import validate_forces_fd as force_harness
from adm.validation import validate_stress_fd as stress_harness

from ._wiring import materialise, session_of, tool_meta, wired

__all__ = ["run_to_convergence", "validate_forces_fd", "validate_stress_fd"]


def _materialise_stress_state(session: object, session_id: str, result: dict) -> dict | None:
    """把收敛态的自旋 / GGA 应力取数面（``result["stress_fields"]``）落成句柄图。

    供 ``calc_stress`` 的 ``stress_state`` 入参：``rho_grid``（nspin=1）或 ``rho_spin_grid``
    （nspin=2）、``vxc_spin``、全网格 ``grid_g_cart``、逐通道逐 k 的 ``wfc`` 与 ``occupations``
    ——全部是**同一收敛态**的只读快照（数组经 :func:`materialise` 进会话槽，只回句柄）。
    ``nspin=1`` 的 LDA 不附此键（``stress_fields`` 为 ``None``，既有返回契约不变）。

    ``wfc``：``stress_fields`` 有逐通道容器时直接用（nspin=2，与 ``_channel_k_terms`` 同源）；
    单通道 GGA 没有该容器，取驻留 ``wfc(ik)`` 的只读视图（SCF 最后一轮已写满各 k）。
    """
    fields = result.get("stress_fields")
    if fields is None:
        return None
    nspin = int(fields["nspin"])
    handles: dict = {
        "nspin": nspin,
        "xc": str(fields["xc"]),
        "grid_shape": [int(value) for value in fields["grid_shape"]],
        "rho_grid": None,
        "rho_spin_grid": None,
        "vxc_spin": None,
        "grid_g_cart": materialise(
            session_id, "stress_grid_g", np.asarray(fields["grid_g_cart"])
        ),
    }
    rho_spin = fields.get("rho_spin_grid")
    if rho_spin is None:
        handles["rho_grid"] = materialise(
            session_id, "stress_rho_total", np.asarray(fields["rho_grid"])
        )
    else:
        handles["rho_spin_grid"] = materialise(
            session_id, "stress_rho_spin", np.asarray(rho_spin)
        )
    potential = fields.get("vxc_spin")
    if potential is not None:
        handles["vxc_spin"] = materialise(
            session_id, "stress_vxc_spin", np.asarray(potential)
        )
    channels = fields.get("wfc")
    if channels is None:
        channels = [[np.asarray(session.wfc(ik)) for ik in range(int(session.nk))]]
    handles["wfc"] = [
        [
            materialise(session_id, f"stress_wfc_{ispin}_{ik}", np.asarray(coefficients))
            for ik, coefficients in enumerate(channel)
        ]
        for ispin, channel in enumerate(channels)
    ]
    occupations = result["occupation"]
    if nspin == 2:
        # 多 k：``[ispin][ik]``；单 k（``kmesh`` 全 1）：``[occ_up, occ_down]``（k 轴已被折掉）。
        if isinstance(occupations[0], (list, tuple)):
            channels_occupation = [list(channel) for channel in occupations]
        else:
            channels_occupation = [[values] for values in occupations]
    else:
        # 单 k（``kmesh`` 全 1）的 ``occupation`` 是一维数组（``run`` 契约），先包成 per-k 列表。
        per_k = occupations if isinstance(occupations, (list, tuple)) else [occupations]
        channels_occupation = [list(per_k)]
    handles["occupations"] = [
        [
            materialise(session_id, f"stress_occ_{ispin}_{ik}", np.asarray(values))
            for ik, values in enumerate(channel)
        ]
        for ispin, channel in enumerate(channels_occupation)
    ]
    return handles


@wired
def run_to_convergence(
    session_id: str,
    config: dict | None = None,
    max_iter: int = 100,
    tol_drho: float = 1e-8,
    tol_energy: float = 1e-8,
    mix_method: str = "pulay",
    mix_alpha: float = 0.4,
    history_size: int = 8,
    use_nlcc: bool = True,
    smearing_sigma: float = 0.0,
    smearing_method: str = "fermi-dirac",
    nband: int | None = None,
    energy_tolerance: float = DEFAULT_ENERGY_TOLERANCE,
    residual_tolerance: float = DEFAULT_RESIDUAL_TOLERANCE,
    max_eigen_iterations: int = DEFAULT_MAX_ITERATIONS,
    expansion_factor: int = DEFAULT_EXPANSION_FACTOR,
    nband_smearing_factor: float = DEFAULT_NBAND_SMEARING_FACTOR,
) -> dict:
    """见 ``adm.session.reference_scf``。"""
    session = session_of(session_id)
    prepared = prepare_input(dict(config or {}))
    result = reference_scf(
        session,
        prepared,
        max_iter=int(max_iter),
        tol_drho=float(tol_drho),
        tol_energy=float(tol_energy),
        mix_method=str(mix_method),
        mix_alpha=float(mix_alpha),
        history_size=int(history_size),
        use_nlcc=bool(use_nlcc),
        smearing_sigma=float(smearing_sigma),
        smearing_method=str(smearing_method),
        energy_tolerance=float(energy_tolerance),
        residual_tolerance=float(residual_tolerance),
        max_eigen_iterations=int(max_eigen_iterations),
        expansion_factor=int(expansion_factor),
        nband=nband,
        nband_smearing_factor=float(nband_smearing_factor),
    )
    stress_state = _materialise_stress_state(session, session_id, result)
    record = tool_meta(
        "run_to_convergence",
        reference_scf,
        session,
        session_id,
        quantity="scf_result",
        symbol="E",
        units="Hartree",
        values={
            "energy": float(result["energy"]),
            "free_energy": float(result["free_energy"]),
            "entropy": float(result["entropy"]),
            "fermi_energy": None
            if result["fermi_energy"] is None
            else float(result["fermi_energy"]),
            "energy_terms": result["energy_terms"],
            "n_iterations": int(result["n_iterations"]),
            "converged": bool(result["converged"]),
            "forces": np.asarray(result["forces"], dtype=np.float64),
            "charge": float(result["charge"]),
            "n_electrons": float(result["n_electrons"]),
            "drho_history": [float(value) for value in result["drho_history"]],
            "energy_history": [float(value) for value in result["energy_history"]],
            "stress_state": stress_state,
        },
        diagnostics={
            "nspin": int(result["config"].get("nspin", 1)),
            "xc": str(result["config"].get("xc", "lda_pz")),
            "eigen": (result.get("convergence_diagnostics") or {}).get("eigen"),
            "residual_tolerance": float(residual_tolerance),
        },
        actions=("calc_stress", "validate_forces_fd", "session_status"),
    )
    record["handles"] = {
        **record.get("handles", {}),
        "rho_in": materialise(session_id, "rho_in", np.asarray(result["rho_grid"])),
    }
    return record


@wired
def validate_forces_fd(
    config: dict | None = None,
    step_angstrom: float = 1e-4,
    tolerance_hartree_per_bohr: float | None = None,
    scf_kwargs: dict | None = None,
    components: Any = None,
) -> dict:
    """见 ``adm.validation.validate_forces_fd``。"""
    result = force_harness(
        dict(config or {}),
        step_angstrom=float(step_angstrom),
        tolerance_hartree_per_bohr=tolerance_hartree_per_bohr,
        scf_kwargs=None if scf_kwargs is None else dict(scf_kwargs),
        components=None if components is None else [tuple(item) for item in components],
    )
    record = result.to_metadata()
    record["provenance"] = {"tool": "validate_forces_fd", "inputs": []}
    return record


@wired
def validate_stress_fd(
    config: dict | None = None,
    step_strain: float = 1e-3,
    tolerance_hartree_per_bohr3: float | None = None,
    scf_kwargs: dict | None = None,
    components: Any = None,
) -> dict:
    """见 ``adm.validation.validate_stress_fd``。"""
    result = stress_harness(
        dict(config or {}),
        step_strain=float(step_strain),
        tolerance_hartree_per_bohr3=tolerance_hartree_per_bohr3,
        scf_kwargs=None if scf_kwargs is None else dict(scf_kwargs),
        components=None if components is None else [int(item) for item in components],
    )
    record = result.to_metadata()
    record["provenance"] = {"tool": "validate_stress_fd", "inputs": []}
    return record
