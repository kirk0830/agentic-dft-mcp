"""自旋 / GGA 解析腿的驻留 Session state 组装（wave-26/G1）。

**做什么**：把 :func:`adm.session.reference_scf` 的收敛态（含 18f-B 的 ``stress_fields`` 取数面）
与 Session 驻留视图组装成 :func:`adm.scf.stress_analytic.calc_stress_analytic` 的 ``state``。
自旋/GGA 不再走无会话的 ``run`` oracle + ``enumerate_planewaves`` 重枚举球——18f-B 已把
``reference_scf`` 的物理范围扩到 ``nspin ∈ {1, 2}`` × ``xc ∈ {lda_pz, pbe}``，故与
``nspin=1``/LDA 分支同源。

**G 球/ρ(G) 口径**：``g_cart`` / ``rho_g`` 由 :func:`align_g_rows` 统一覆写为**驻留密度行批次**
（与生产 :func:`adm.session._stress.calc_stress` 核实际求和的那一批行同批次，消费同一 helper）；
本模块不重枚举 G 球，也不另写对齐逻辑。
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from adm.io import read_upf
from adm.scf.stress_multispecies import flat_species_tables, species_tables_list
from adm.session._stress import stress_g_cart_rows


def align_g_rows(state: dict[str, Any], session: Any) -> None:
    """覆写 ``state`` 的 ``g_cart`` / ``rho_g`` 为驻留密度行同批（生产 calc_stress 同口径）。"""
    state["g_cart"] = np.asarray(stress_g_cart_rows(session), dtype=np.float64)
    state["rho_g"] = np.asarray(session.rho_g(), dtype=np.complex128)


def reference_options(options: Mapping[str, Any]) -> dict[str, Any]:
    """``validate_stress_fd`` 的 SCF 关键字 → 透传 ``reference_scf``（去 ``use_symmetry``）。

    ``reference_scf`` 无对称约化路径（全 MP 网格 k 序）；``use_symmetry`` 必须显式 ``False``
    ——缺键按 ``run`` 的真实默认（wave-26 S1 起 True）同样拒绝，与 ``reference_scf_with_wfc``
    的守卫口径一致。
    """
    # 守卫读 ``run`` 的真实默认（wave-26 S1 翻转后默认 True）：未显式关（缺键或 True）同样拒绝。
    if bool(options.get("use_symmetry", True)):
        raise ValueError(
            "validate_stress_fd 只支持 use_symmetry=False（需显式传 False）："
            "参考环与 FD 腿均按全 MP 网格 k 序"
        )
    return {
        key: value for key, value in options.items() if key != "use_symmetry"
    }


def _occupation_channels(occupation: Any, nspin: int) -> list[list[np.ndarray]]:
    """``reference["occupation"]`` → ``[ispin][ik]`` 嵌套（单 k 一维 / 多 k 逐 k 两种形状）。"""
    if nspin == 2:
        if isinstance(occupation[0], (list, tuple)):
            return [[np.asarray(values, dtype=np.float64) for values in channel]
                    for channel in occupation]
        return [[np.asarray(values, dtype=np.float64)] for values in occupation]
    per_k = occupation if isinstance(occupation, (list, tuple)) else [occupation]
    return [[np.asarray(values, dtype=np.float64) for values in per_k]]


def _k_states(
    session: Any,
    reference: Mapping[str, Any],
    fields: Mapping[str, Any],
    weights: np.ndarray,
    nspin: int,
) -> list[dict[str, Any]]:
    """逐 k ``k_states``：逐通道本征矢（截到占据带数）拼接 + 驻留 ``g_shifted(ik)``。"""
    channels_wfc = fields.get("wfc")
    if channels_wfc is None:
        channels_wfc = [[session.wfc(ik) for ik in range(weights.size)]]
    channels_occupation = _occupation_channels(reference["occupation"], nspin)
    states = []
    for ik in range(weights.size):
        occupations = [
            np.asarray(channel[ik], dtype=np.float64).reshape(-1)
            for channel in channels_occupation
        ]
        coefficients = [
            np.asarray(channel[ik], dtype=np.complex128)[: occupations[ispin].size]
            for ispin, channel in enumerate(channels_wfc)
        ]
        states.append({
            "coefficients": np.concatenate(coefficients, axis=0),
            "occupation": np.concatenate(occupations),
            "g_shifted": np.asarray(session.g_shifted(ik), dtype=np.float64),
            "k_weight": float(weights[ik]),
        })
    return states


def spin_gga_stress_state(
    session: Any, reference: Mapping[str, Any], *, use_nlcc: bool = False
) -> dict[str, Any]:
    """``reference_scf``（自旋/GGA）+ Session 驻留视图 → ``calc_stress_analytic`` 的 ``state``。

    返回的 state **不含** ``g_cart`` / ``rho_g``：由 :func:`align_g_rows` 填驻留密度行批次。
    ``use_nlcc`` 只支持 ``False``（与 harness 两侧统一关闭 NLCC 的口径一致）。
    """
    if use_nlcc:
        raise NotImplementedError(
            "spin_gga_stress_state 只支持 use_nlcc=False：reference_scf 不返回芯密度网格"
        )
    config = reference["config"]
    fields = reference["stress_fields"]
    if fields is None:
        raise ValueError("spin_gga_stress_state 需要 reference_scf 的 stress_fields（自旋/GGA）")
    cutoff = float(config["cutoff_hartree"])
    cell = np.asarray(config["cell"], dtype=np.float64)
    positions = np.asarray(config["atom_positions"], dtype=np.float64).reshape(-1, 3)
    species_index = np.asarray(config["species_index"], dtype=np.int64)
    pseudopotentials = [read_upf(path) for path in config["pp_paths"]]
    tables = species_tables_list(pseudopotentials, use_nlcc=False)
    charges = np.array([tables[index]["valence_charge"] for index in species_index])
    volume = float(fields["volume"])
    rho_grid = np.asarray(fields["rho_grid"], dtype=np.float64)
    rho_spin_grid = fields.get("rho_spin_grid")
    potential = np.asarray(fields["vxc_spin"], dtype=np.float64)
    potential = potential.reshape(-1, 1) if potential.ndim == 1 else potential
    density = rho_grid[:, None] if rho_spin_grid is None else np.asarray(
        rho_spin_grid, dtype=np.float64
    )
    weights = np.asarray(reference["kpoints"]["weights"], dtype=np.float64).reshape(-1)
    nspin = int(fields["nspin"])
    state = {
        "cell": cell,
        "positions": positions,
        "charges": charges,
        "cutoff": cutoff,
        "volume": volume,
        "rho_grid": rho_grid,
        "k_states": _k_states(session, reference, fields, weights, nspin),
        "xc": str(fields["xc"]),
        "grid_g_cart": np.asarray(fields["grid_g_cart"], dtype=np.float64),
        "grid_shape": tuple(int(value) for value in fields["grid_shape"]),
        "xc_energy": float(reference["energy_terms"]["xc"]),
        "rho_vxc_integral": volume / density.shape[0] * float(np.sum(potential * density)),
    }
    if rho_spin_grid is not None:
        state["rho_spin_grid"] = density
    if len(tables) == 1:
        state.update(flat_species_tables(pseudopotentials[0], use_nlcc=False))
    else:
        state["species"] = tables
        state["species_index"] = species_index
    return state
