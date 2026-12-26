"""MCP tool 族：非热点数值原语（14 个，``adm.session`` 的 Python numpy 实现）。

这些原语是 agent 逐轮编排的"胶水"：占据数、k 求和密度、能量装配、残差/收敛/混合、初猜与
staging 填表。**薄包装**：公式在 ``adm.session._reduce`` / ``_staging`` / ``_warmstart`` 里，本层
只做数组解析与 metadata 打包。

两处**跨调用状态**（原语本身是纯函数，状态属于编排）：

- 混合历史（``mix_rho`` 的 ``history``）：按 session 存在服务端；调 :func:`reset_mix_history` 或
  传 ``restart=True`` 清空。历史元素是数组**引用**（与原语同一记账），故 agent 不必也不能回传历史。
- caller-owned 大数组（ρ(r)、wfc 初猜…）：存会话槽回 ``buf://session/<id>/<name>`` 句柄，见
  :class:`adm.mcp._values.ValueBook`。
"""

from __future__ import annotations

from typing import Any

import numpy as np

from adm.scf.davidson import (
    DEFAULT_ENERGY_TOLERANCE,
    DEFAULT_MAX_ITERATIONS,
    DEFAULT_RESIDUAL_TOLERANCE,
)
from adm.session import (
    accumulate_rho as reduce_accumulate_rho,
    calc_drho as reduce_calc_drho,
    calc_energy as reduce_calc_energy,
    calc_occupation as reduce_calc_occupation,
    calc_vh_vloc_vxc as staging_calc_vh_vloc_vxc,
    init_gplusk_ekin_kb as staging_init_gplusk,
    init_kbproj_vloc_core_tables as staging_init_kbproj,
    init_pwproj_tables as staging_init_pwproj,
    init_rho_from_atomic as staging_init_rho,
    init_wfc as warm_init_wfc,
    mix_rho as reduce_mix_rho,
    set_positions_charges as staging_set_positions,
    solve_warm as warm_solve_warm,
    check_rho_e_conv as reduce_check_conv,
)

from ._metadata import INLINE_ELEMENT_LIMIT, hint_entries
from ._values import prep_book, resolve_array, resolve_channels, resolve_kweights, spin_energy_kwargs
from ._wiring import (
    global_meta,
    status_block,
    materialise,
    occupations_of,
    resolve_artifact,
    session_of,
    tool_meta,
    wired,
)

__all__ = [
    "calc_occupation",
    "accumulate_rho",
    "calc_energy",
    "calc_drho",
    "check_rho_e_conv",
    "mix_rho",
    "reset_mix_history",
    "init_wfc",
    "solve_warm",
    "init_rho_from_atomic",
    "init_kbproj_vloc_core_tables",
    "init_pwproj_tables",
    "init_gplusk_ekin_kb",
    "calc_vh_vloc_vxc",
    "set_positions_charges",
]

#: session_id → Pulay/线性混合历史（元素是 ``(ρ_out, ρ_out − ρ_in)`` 的数组引用）。
_HISTORY: dict[str, list] = {}

#: 价密度循环变量的**两个**会话槽名。同名覆盖是 :class:`adm.mcp._values.ValueBook` 的特性，但
#: ``calc_drho`` / ``mix_rho`` 要 ``ρ_in`` 与 ``ρ_out`` **同时在场**，故两者必须分名：
#: ``accumulate_rho`` 产出 ``rho_out``，``mix_rho`` 产出下一代的 ``rho_in``（覆盖上一代输入，
#: 与 ``run`` 的循环变量同名同义）。``init_rho_from_atomic`` 的初始猜测就是第 1 代的 ``rho_in``。
RHO_IN = "rho_in"
RHO_OUT = "rho_out"
#: NLCC 芯密度的会话槽名：``init_rho_from_atomic`` 的就地出参（caller-owned 缓冲）→ 句柄，供
#: 每代 ``calc_vh_vloc_vxc`` / ``calc_energy`` 复用。芯只进 XC 输入，不进混合与收敛判据。
RHO_CORE = "rho_core_grid"


def reset_mix_history(session_id: str | None = None) -> None:
    """清混合历史（``None`` = 清全部；会话收尾/换构型时调，避免上一几何的历史污染 Pulay）。"""
    if session_id is None:
        _HISTORY.clear()
    else:
        _HISTORY.pop(str(session_id), None)


def _pack(sequence: Any) -> list | None:
    """逐 k 小数组 → 内联列表；总量超阈值回 ``None``（此时只有句柄可用）。"""
    items = [np.asarray(values).reshape(-1) for values in sequence]
    total = sum(int(values.size) for values in items)
    if total > INLINE_ELEMENT_LIMIT:
        return None
    return [[float(value) for value in values] for values in items]


def _species_bag(reference: Any) -> list[dict]:
    """物种袋入参：单个 read_upf 句柄 / dict，或它们的列表（多物种）。"""
    if isinstance(reference, (list, tuple)):
        return [resolve_artifact(item) for item in reference]
    return [resolve_artifact(reference)]


@wired
def calc_occupation(
    session_id: str,
    kweights: Any = None,
    n_electrons: float = 0.0,
    sigma: float = 0.0,
    evals_by_k: Any = None,
    method: str = "fermi-dirac",
) -> dict:
    """见 ``adm.session.calc_occupation``。"""
    session = session_of(session_id)
    weights = resolve_kweights(kweights, session_id)
    spectra = None if evals_by_k is None else [
        np.asarray(values, dtype=np.float64).reshape(-1)
        for values in (
            prep_book().get(str(evals_by_k)) if isinstance(evals_by_k, str) else evals_by_k
        )
    ]
    occupation, counts, fermi, entropy = reduce_calc_occupation(
        session,
        weights,
        float(n_electrons),
        float(sigma),
        spectra,
        str(method),
    )
    reference = prep_book().put("occupation", occupation)
    handles = {**_handles_of(session, session_id), "occupation": reference}
    return tool_meta(
        "calc_occupation",
        reduce_calc_occupation,
        session,
        session_id,
        quantity="occupations",
        symbol="f_nk",
        units="",
        values={
            "occupations": _pack(occupation),
            "number_of_bands": [int(value) for value in counts],
            "fermi_energy": None if fermi is None else float(fermi),
            "entropy": float(entropy),
        },
        handles=handles,
        actions=("accumulate_rho", "calc_energy", "check_rho_e_conv"),
    )


def _handles_of(session: object, session_id: str) -> dict:
    """当前可取驻留场句柄表（``tool_meta`` 的缺省口径，显式给 ``handles`` 时补这一份）。"""
    from ._data import resident_handles

    return resident_handles(session, str(session_id))


@wired
def accumulate_rho(
    session_id: str, occupations_by_k: Any = None, kweights: Any = None, rho_grid: Any = None
) -> dict:
    """见 ``adm.session.accumulate_rho``。"""
    session = session_of(session_id)
    weights = resolve_kweights(kweights, session_id)
    accumulator = resolve_array(rho_grid, session_id)
    values = reduce_accumulate_rho(
        session,
        occupations_of(occupations_by_k),
        weights,
        None if accumulator is None else np.asarray(accumulator, dtype=np.float64),
    )
    reference = materialise(session_id, RHO_OUT, values)
    record = tool_meta(
        "accumulate_rho",
        reduce_accumulate_rho,
        session,
        session_id,
        quantity="rho_val_grid",
        symbol="ρ(r)",
        units="Bohr^-3",
        values=None,
        handles={**_handles_of(session, session_id), RHO_OUT: reference},
        actions=("calc_drho", "calc_density_residual_energy", "calc_energy", "calc_vh_vloc_vxc", "inspect_field"),
    )
    record["diagnostics"].update({"elements": int(np.asarray(values).size)})
    return record


@wired
def calc_energy(
    session_id: str,
    occupations_by_k: Any = None,
    kweights: Any = None,
    ewald_energy: float = 0.0,
    entropy: float = 0.0,
    smearing_sigma: float = 0.0,
    rho_val_grid: Any = None,
    rho_total_grid: Any = None,
    rho_core_grid: Any = None,
    exc_grid: Any = None,
    number_of_bands: Any = None,
    strategy: str = "canonical", kb_strategy: str = "box_uniform",
    wfc_by_channel: Any = None, evals_by_channel: Any = None, nspin: int = 1, vxc_grid: Any = None,
) -> dict:
    """见 ``adm.session.calc_energy``（``strategy``/``kb_strategy`` 透传；``"box"`` Γ-only、``use_nlcc=False``、nspin=1 全门 / nspin=2 基本门）。

    ``strategy="box"`` 的 ``nspin=2`` 基本门：``occupations_by_k`` / ``wfc_by_channel`` /
    ``evals_by_channel`` 为 ``[ispin][ik]`` 嵌套（句柄或内联数组），``rho_val_grid`` /
    ``rho_total_grid`` / ``vxc_grid`` 为 ``(npt, 2)``、``exc_grid`` 为 ``(npt,)``。
    """
    session = session_of(session_id)
    weights = resolve_kweights(kweights, session_id)
    counts = None if number_of_bands is None else [int(value) for value in number_of_bands]
    val, core, total = (resolve_array(arg, session_id) for arg in (rho_val_grid, rho_core_grid, rho_total_grid))
    # NLCC 的 XC 输入口径（``ρ_total = ρ_val + ρ_core``，芯**只**进 XC）：agent 手里是两份句柄，
    # 相加这一步没有单独的原语，故在边界按原语既定口径合成（无公式，只有「XC 输入 = 价 + 芯」）。
    if total is None and core is not None and val is not None:
        total = np.asarray(val, dtype=np.float64) + np.asarray(core, dtype=np.float64)
    terms = reduce_calc_energy(
        session,
        occupations_of(occupations_by_k) if int(nspin) == 1 else resolve_channels(occupations_by_k, session_id),
        weights,
        float(ewald_energy),
        float(entropy),
        float(smearing_sigma),
        rho_val_grid=val,
        rho_total_grid=total,
        exc_grid=resolve_array(exc_grid, session_id),
        number_of_bands=counts, strategy=strategy, kb_strategy=kb_strategy,
        **spin_energy_kwargs(session_id, wfc_by_channel=wfc_by_channel, evals_by_channel=evals_by_channel, nspin=nspin, vxc_grid=vxc_grid),
    )
    record = tool_meta(
        "calc_energy",
        reduce_calc_energy,
        session,
        session_id,
        quantity="energy_terms",
        symbol="E",
        units="Hartree",
        values=terms,
        actions=("calc_drho", "check_rho_e_conv", "forces"),
    )
    record["diagnostics"].update({"nlcc_core": core is not None})
    return record


@wired
def calc_drho(
    session_id: str, rho_new: Any = None, rho_old: Any = None, number_of_electrons: float = 0.0
) -> dict:
    """见 ``adm.session.calc_drho``。"""
    session = session_of(session_id)
    value = reduce_calc_drho(
        session,
        np.asarray(resolve_array(rho_new, session_id), dtype=np.float64),
        np.asarray(resolve_array(rho_old, session_id), dtype=np.float64),
        float(number_of_electrons),
    )
    return tool_meta(
        "calc_drho",
        reduce_calc_drho,
        session,
        session_id,
        quantity="density_residual",
        symbol="Δρ",
        units="",
        values={"drho": float(value)},
        actions=("check_rho_e_conv", "calc_density_residual_energy", "mix_rho"),
    )


@wired
def check_rho_e_conv(
    drho: float,
    free_energy: float,
    previous_free_energy: float | None,
    tol_drho: float,
    tol_energy: float,
) -> dict:
    """见 ``adm.session.check_rho_e_conv``。"""
    converged = reduce_check_conv(drho, free_energy, previous_free_energy, tol_drho, tol_energy)
    return global_meta(
        "check_rho_e_conv",
        reduce_check_conv,
        quantity="convergence_flag",
        units="",
        values={
            "converged": bool(converged),
            "drho": float(drho),
            "free_energy": float(free_energy),
            "previous_free_energy": previous_free_energy,
            "tol_drho": float(tol_drho),
            "tol_energy": float(tol_energy),
        },
        actions=("mix_rho", "forces", "calc_stress"),
    )


@wired
def mix_rho(
    session_id: str,
    rho_out: Any = None,
    rho_in: Any = None,
    method: str = "pulay",
    alpha: float = 0.4,
    history_size: int = 8,
    restart: bool = False,
) -> dict:
    """见 ``adm.session.mix_rho``。"""
    session = session_of(session_id)
    if restart:
        reset_mix_history(session_id)
    history = _HISTORY.setdefault(str(session_id), [])
    mixed, history = reduce_mix_rho(
        np.asarray(resolve_array(rho_out, session_id), dtype=np.float64),
        np.asarray(resolve_array(rho_in, session_id), dtype=np.float64),
        history,
        str(method),
        float(alpha),
        int(history_size),
    )
    _HISTORY[str(session_id)] = history
    reference = materialise(session_id, RHO_IN, mixed)
    record = tool_meta(
        "mix_rho",
        reduce_mix_rho,
        session,
        session_id,
        quantity="rho_val_grid",
        symbol="ρ(r)",
        units="Bohr^-3",
        values=None,
        handles={**_handles_of(session, session_id), RHO_IN: reference},
        actions=("calc_vh_vloc_vxc", "push_field", "calc_drho"),
    )
    record["diagnostics"].update(
        {"history_length": len(history), "method": str(method), "alpha": float(alpha)}
    )
    return record


@wired
def init_wfc(session_id: str, ik: int = 0, nband: int | None = None) -> dict:
    """见 ``adm.session.init_wfc``。"""
    session = session_of(session_id)
    band = int(session.nband) if not nband else int(nband)
    warm_init_wfc(session, int(ik), band)
    record = tool_meta(
        "init_wfc",
        warm_init_wfc,
        session,
        session_id,
        quantity="wfc",
        symbol="ψ",
        units="",
        values={"ik": int(ik), "nband": band},
        actions=("solve_warm", "eigensolve", "inspect_field"),
    )
    record["affordances"] = hint_entries(("solve_warm", "eigensolve", "inspect_field"))
    return record


@wired
def solve_warm(
    session_id: str,
    ik: int = 0,
    nband: int | None = None,
    energy_tolerance: float = DEFAULT_ENERGY_TOLERANCE,
    residual_tolerance: float = DEFAULT_RESIDUAL_TOLERANCE,
    max_eigen_iterations: int = DEFAULT_MAX_ITERATIONS,
) -> dict:
    """见 ``adm.session.solve_warm``（三个容差旋钮与 ``eigensolve`` 同源缺省，ADR-0083 D12）。"""
    session = session_of(session_id)
    band = int(session.nband) if not nband else int(nband)
    evals, status, used_rr, converged, residual_norms, niter = warm_solve_warm(
        session,
        int(ik),
        nband=band,
        energy_tolerance=float(energy_tolerance),
        residual_tolerance=float(residual_tolerance),
        max_iterations=int(max_eigen_iterations),
        expansion_factor=int(session.expansion_factor),
    )
    record = tool_meta(
        "solve_warm",
        warm_solve_warm,
        session,
        session_id,
        quantity="evals",
        symbol="ε_nk",
        units="Hartree",
        values={"evals": np.asarray(evals, dtype=np.float64), "used_rr_bypass": bool(used_rr)},
        actions=("calc_occupation", "inspect_field"),
    )
    record["diagnostics"].update(
        status_block(
            status,
            ik=int(ik),
            nband=band,
            niter=int(niter),
            converged_bands=int(np.count_nonzero(converged)),
            converged_per_band=[bool(value) for value in np.asarray(converged).reshape(-1)],
            residual_norms=[float(value) for value in np.asarray(residual_norms).reshape(-1)],
        )
    )
    return record


@wired
def init_rho_from_atomic(
    session_id: str,
    pseudopotential: Any = None,
    species_index: Any = None,
    positions: Any = None,
    rho_core_grid: Any = None,
) -> dict:
    """见 ``adm.session.init_rho_from_atomic``。"""
    session = session_of(session_id)
    species = _species_bag(pseudopotential)
    core = resolve_array(rho_core_grid, session_id)
    # NLCC 芯密度是原语的**就地出参**（caller-owned 缓冲）：本层替调用方备好全网格缓冲，
    # 原语跑完再把它存进会话槽回句柄（否则 agent 拿不到芯密度，XC 输入就缺了芯那部分）。
    if core is None and any(item["nlcc"] is not None for item in species):
        core = np.zeros(mesh_points(session))
    staging_init_rho(
        session,
        species,
        np.asarray(resolve_array(species_index, session_id), dtype=np.int32).reshape(-1),
        np.asarray(resolve_array(positions, session_id), dtype=np.float64).reshape(-1, 3),
        core,
    )
    record = tool_meta(
        "init_rho_from_atomic",
        staging_init_rho,
        session,
        session_id,
        quantity="rho_val_grid",
        symbol="ρ(r)",
        units="Bohr^-3",
        values=None,
        actions=("calc_vh_vloc_vxc", "inspect_field", "calc_drho"),
    )
    record["handles"] = {
        **_handles_of(session, session_id),
        RHO_IN: materialise(session_id, RHO_IN, _resident_rho(session)),
    }
    if core is not None:
        record["handles"][RHO_CORE] = materialise(
            session_id, RHO_CORE, np.asarray(core, dtype=np.float64)
        )
        record["diagnostics"].update({"nlcc_core_handle": RHO_CORE})
    record["affordances"] = hint_entries(
        ("calc_vh_vloc_vxc", "inspect_field", "calc_drho")
    )
    return record


def mesh_points(session: object) -> int:
    """全 FFT 网格点数 ``npt``（caller-owned 全网格数组的长度；三轨同一口径，不是本地 slab 长度）。"""
    return int(session.ngrid_x) * int(session.ngrid_y) * int(session.ngrid_z)


def _resident_rho(session: object) -> np.ndarray:
    """驻留 ``rho_grid()`` → C-order 全网格（布局桥；初猜密度也要能被后续原语当入参用）。"""
    from ._wiring import resident_rho

    return resident_rho(session)


@wired
def init_kbproj_vloc_core_tables(session_id: str, pseudopotential: Any = None) -> dict:
    """见 ``adm.session.init_kbproj_vloc_core_tables``。"""
    session = session_of(session_id)
    staging_init_kbproj(session, _species_bag(pseudopotential))
    return tool_meta(
        "init_kbproj_vloc_core_tables",
        staging_init_kbproj,
        session,
        session_id,
        quantity="kb_proj_tables",
        units="",
        values={"nspecies": len(_species_bag(pseudopotential))},
        actions=("forces", "calc_vh_vloc_vxc", "inspect_field"),
    )


@wired
def init_pwproj_tables(
    session_id: str, pseudopotential: Any = None, resample_q_max: float | None = None
) -> dict:
    """见 ``adm.session.init_pwproj_tables``（staging 备料；P 不在 Python 算、不 push）。"""
    session = session_of(session_id)
    species = _species_bag(pseudopotential)
    staging_init_pwproj(session, species, resample_q_max=resample_q_max)
    return tool_meta(
        "init_pwproj_tables",
        staging_init_pwproj,
        session,
        session_id,
        quantity="pwproj_staging",
        units="",
        values={"nspecies": len(species), "ncol": int(session.pwproj_column_total)},
        diagnostics={"resample_q_max": resample_q_max},
        actions=("pwproj", "inspect_field"),
    )


@wired
def init_gplusk_ekin_kb(
    session_id: str,
    pseudopotential: Any = None,
    species_index: Any = None,
    positions: Any = None,
    k_cart: Any = None,
) -> dict:
    """见 ``adm.session.init_gplusk_ekin_kb``。"""
    session = session_of(session_id)
    staging_init_gplusk(
        session,
        _species_bag(pseudopotential),
        np.asarray(resolve_array(species_index, session_id), dtype=np.int32).reshape(-1),
        np.asarray(resolve_array(positions, session_id), dtype=np.float64).reshape(-1, 3),
        np.asarray(resolve_array(k_cart, session_id), dtype=np.float64).reshape(-1, 3),
    )
    return tool_meta(
        "init_gplusk_ekin_kb",
        staging_init_gplusk,
        session,
        session_id,
        quantity="kb_staging",
        units="",
        values={"nk": int(session.nk), "kb_rank": int(session.kb_rank)},
        actions=("init_wfc", "eigensolve", "inspect_field"),
    )


@wired
def calc_vh_vloc_vxc(
    session_id: str,
    rho_val_grid: Any = None,
    pseudopotential: Any = None,
    species_index: Any = None,
    positions: Any = None,
    rho_core_grid: Any = None,
) -> dict:
    """见 ``adm.session.calc_vh_vloc_vxc``。"""
    session = session_of(session_id)
    density = np.asarray(resolve_array(rho_val_grid, session_id), dtype=np.float64)
    if density.ndim != 2 or density.shape[1] not in (1, 2):
        density = density.reshape(-1)
    staging_calc_vh_vloc_vxc(
        session,
        density,
        _species_bag(pseudopotential),
        np.asarray(resolve_array(species_index, session_id), dtype=np.int32).reshape(-1),
        np.asarray(resolve_array(positions, session_id), dtype=np.float64).reshape(-1, 3),
        resolve_array(rho_core_grid, session_id),
    )
    return tool_meta(
        "calc_vh_vloc_vxc",
        staging_calc_vh_vloc_vxc,
        session,
        session_id,
        quantity="potential_components",
        units="Hartree",
        values=None,
        actions=("potential_grid", "calc_energy", "inspect_field"),
    )


@wired
def set_positions_charges(session_id: str, positions: Any = None, charges: Any = None) -> dict:
    """见 ``adm.session.set_positions_charges``。"""
    session = session_of(session_id)
    staging_set_positions(
        session,
        np.asarray(resolve_array(positions, session_id), dtype=np.float64).reshape(-1, 3),
        np.asarray(resolve_array(charges, session_id), dtype=np.float64).reshape(-1),
    )
    return tool_meta(
        "set_positions_charges",
        staging_set_positions,
        session,
        session_id,
        quantity="ionic_positions",
        units="Bohr",
        values=None,
        actions=("init_kbproj_vloc_core_tables", "init_gplusk_ekin_kb", "inspect_field"),
    )
