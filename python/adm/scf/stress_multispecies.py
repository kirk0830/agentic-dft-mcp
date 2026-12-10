"""解析应力的**多物种**驱动层：逐物种调分项核 + 累加（nspin=1 / LDA / NCPP）。

本模块只做**驱动层的物种循环**，数值分项核一行不改、继续留在
:mod:`adm.scf.stress_analytic`（与 ``run_scf/_setup.py`` 的 ``_vloc_from_species`` /
``_kb_factorization_from_species`` 同一模式：kernel 零改，物种循环在驱动层，ADR-0033 决策3）。
单独成模块的理由是文件体量门（ADR-0028 §1）：``stress_analytic.py`` 已接近 500 代码行。

**为什么逐物种调核再相加是对的**：三项都对逐物种势**线性**——

- ④ 局域：``E_loc = 4πΣ_G Re[ρ*(G)·Σ_κ S_κ(G)·F_κ(|G|²)]``（``S_κ`` = 该物种原子子集的
  单位权重结构因子，``F_κ`` = 该物种的径向表 + 自己 ``α_Z,κ``）⇒ 逐物种调
  :func:`adm.scf.stress_analytic.calc_stress_local_analytic` 求和，通量项与对角项都线性。
  **G=0 对角陷阱**（BL-stress-multispecies 调研风险 2）：每次调用返回该项自己的
  ``−δ·E_loc,κ/Ω``（含该物种 ``α_Z,κ`` 有限分量），求和后对角恰是 ``−δ·Σ_κ E_loc,κ/Ω``。
  把**总** ``E_loc`` 传进单物种核会让对角被放大 ``nspecies`` 倍，是错值。
- ⑦ NLCC：``E_cc = 4πΣ_G Re[V_xc*(G)·Σ_κ S_κ(G)·R_κ(|G|)]``；**无芯密度的物种跳过**
  （贡献 0，不报错）——H 这类不含 ``PP_NLCC`` 的赝势与 Si 混用是正常工况。
- ⑤ KB：``E_nl = (1/Ω)Σ_κ Σ_n f_nk·becp_κ†·C_κ·becp_κ``。每个物种只喂**自己**的原子位置
  子集与自己的 ``β/dij/mesh``（kernel 内部的原子编号因此是该物种的局部编号），
  ``becp`` 的列序 = 该物种投影子列序，与 ``C_κ`` 一致；等效于 ``run_scf`` 的物种-major
  块对角 ``(P, C)``（``_setup.py:_kb_factorization_from_species``）。

其余四项（动能 / Hartree / XC / Ewald）只依赖**总密度**或**逐原子电荷**，天然多物种安全，
留在原模块不动。

状态契约（``calc_stress_analytic`` 的 ``state``，多物种分支，纯 numpy 入参）::

    state["species"] = [物种表, ...]        # 袋序即 state["species_index"] 的取值域
    state["species_index"] = (natom,) int   # 边界派生（adm.scf.input），禁手写
    state["positions"] = (natom, 3) float   # 全原子笛卡尔坐标（Bohr）
    物种表 = {
        "symbol": str,                       # 只用于报错/文档，不参与数值
        "grid_radius": (nmesh,), "grid_weights": (nmesh,),   # UPF mesh r / rab
        "local_radial": (nmesh,), "valence_charge": float,   # PP_LOCAL（r·V_loc）/ Z_κ
        "beta_radial": (nproj, nmesh), "angular_momenta": (nproj,),
        "projector_coupling": (nproj, nproj),                # PP_BETA / PP_DIJ
        "core_radial": (nmesh,) 或 None,                      # PP_NLCC（None ⇒ 该项贡献 0）
    }

``g_cart`` / ``rho_g`` / ``k_states`` / ``volume`` / ``cutoff`` / ``vxc_g`` 与单物种 state
同键同义（见 :func:`adm.scf.stress_analytic.calc_stress_analytic` 的 docstring）。
扁平的单物种键（``local_radial`` / ``beta_radial`` / ``core_radial`` …）**不得**与 ``species``
同时出现（两种表示混写会双计，故显式拒绝）。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from .potential import calc_structure_factor
from .stress_analytic import (
    _CoreRadial,
    _local_radial,
    _vxc_in_g,
    calc_stress_local_analytic,
    calc_stress_nlcc_analytic,
    calc_stress_nlcc_core_energy,
    calc_stress_nonlocal_analytic,
)

#: 本模块负责的三项（键名与 :data:`adm.scf.stress_analytic.TERM_NAMES` 一致）。
SPECIES_TERMS = ("local", "nonlocal_kb", "nlcc")

#: 逐物种表里"局域径向"与"KB 投影子"两组键（每组齐备才算该物种可算该项）。
LOCAL_TABLE_KEYS = ("grid_radius", "grid_weights", "local_radial", "valence_charge")
KB_TABLE_KEYS = ("beta_radial", "angular_momenta", "projector_coupling")


# --------------------------------------------------------------------------- UPF → 逐物种表
def species_tables(pseudopotential: Mapping[str, Any], *, use_nlcc: bool) -> dict:
    """单个 UPF 数据袋 → 逐物种表（局域径向 + KB 投影子 [+ NLCC 芯密度]）。

    ``use_nlcc=False`` 时 ``core_radial`` 恒为 ``None``（与参考 SCF 的 XC 输入密度口径一致：
    不算芯密度就没有芯密度应力项）；``use_nlcc=True`` 时**无 PP_NLCC 的物种也是 None**
    （无芯可算，不是错误）。
    """
    nonlocal_data = pseudopotential["nonlocal"]
    return {
        "symbol": str(pseudopotential["header"]["element"]),
        "grid_radius": np.asarray(pseudopotential["mesh"]["r"], dtype=np.float64),
        "grid_weights": np.asarray(pseudopotential["mesh"]["rab"], dtype=np.float64),
        "local_radial": np.asarray(pseudopotential["local"], dtype=np.float64),
        "valence_charge": float(pseudopotential["header"]["z_valence"]),
        "beta_radial": np.stack(
            [np.asarray(beta["radial"], dtype=np.float64) for beta in nonlocal_data["beta"]]
        ),
        "angular_momenta": np.array(
            [int(beta["angular_momentum"]) for beta in nonlocal_data["beta"]], dtype=np.int64
        ),
        "projector_coupling": np.asarray(nonlocal_data["dij"], dtype=np.float64),
        "core_radial": (
            np.asarray(pseudopotential["nlcc"], dtype=np.float64)
            if use_nlcc and pseudopotential["nlcc"] is not None
            else None
        ),
    }


def species_tables_list(
    pseudopotentials: Sequence[Mapping[str, Any]], *, use_nlcc: bool
) -> list[dict]:
    """``pp_paths`` 序的 UPF 袋列表 → 逐物种表列表（袋序 = ``species_index`` 取值域）。"""
    return [species_tables(entry, use_nlcc=use_nlcc) for entry in pseudopotentials]


def flat_species_tables(pseudopotential: Mapping[str, Any], *, use_nlcc: bool) -> dict:
    """单物种的**扁平** state 表（``stress_state_from_reference`` 既有 10 个键，逐键同义）。

    ``core_radial`` 只在真给出芯密度时出现——多物种状态用 ``core_radial is None`` 表达"无芯"，
    扁平状态沿用既有契约"键缺失即不算该项"，两种表示因此不会互相混淆。
    """
    tables = species_tables(pseudopotential, use_nlcc=use_nlcc)
    flat = {key: tables[key] for key in LOCAL_TABLE_KEYS + KB_TABLE_KEYS}
    if tables["core_radial"] is not None:
        flat["core_radial"] = tables["core_radial"]
    return flat


# ------------------------------------------------------------------------------- 逐物种因子
def species_structure_factors(g_cart, positions, species_index, nspecies: int) -> list:
    """逐物种结构因子 ``S_κ(G) = Σ_{a∈κ} e^{-iG·R_a}``（**单位权重**、``G = 0`` 处恰为 ``natom_κ``）。

    与 ``run_scf/_setup.py:_species_structure_factors`` 同一构造（mask 加权重载，ADR-0033 决策3/
    4）：单物种时 mask 全 1，``calc_structure_factor`` 的加权分支逐位等于无权分支（乘 1.0 精确）
    ⇒ ``nspecies == 1`` 退化无损。
    """
    index = np.asarray(species_index)
    points = np.asarray(positions, dtype=np.float64)
    return [
        calc_structure_factor(g_cart, points, weights=(index == kappa).astype(np.float64))
        for kappa in range(int(nspecies))
    ]


def _core_radial(bag: Mapping[str, Any]) -> _CoreRadial:
    """逐物种 NLCC 径向表（``r²ρ_c`` 与 ``r³ρ_c``，已含 ``rab``；ρ_c 是**体**密度）。"""
    radius = np.asarray(bag["grid_radius"], dtype=np.float64)
    weights = np.asarray(bag["grid_weights"], dtype=np.float64)
    density = np.asarray(bag["core_radial"], dtype=np.float64)
    return _CoreRadial(
        radius=radius,
        integrand_zero=radius * radius * density * weights,
        integrand_one=radius**3 * density * weights,
    )


def _kb_data(bag: Mapping[str, Any], positions: np.ndarray) -> tuple:
    """逐物种 ``calc_stress_nonlocal_analytic`` 的 ``kb_data``（原子子集 + 自己 ``β/dij/mesh``）。"""
    momenta = [int(value) for value in bag["angular_momenta"]]
    beta_radial = np.asarray(bag["beta_radial"], dtype=np.float64)
    return (
        [{"radial": beta_radial[index], "angular_momentum": momenta[index]}
         for index in range(len(momenta))],
        np.asarray(bag["projector_coupling"], dtype=np.float64),
        np.asarray(positions, dtype=np.float64),
        np.asarray(bag["grid_radius"], dtype=np.float64),
        np.asarray(bag["grid_weights"], dtype=np.float64),
        momenta,
    )


# --------------------------------------------------------------------------------- 三项求和
def _sum_local(g_cart, rho_g, factors, bags, volume) -> np.ndarray:
    """④ 逐物种局域项相加（对角 ``−δ·Σ_κ E_loc,κ/Ω`` 由求和自然涌现，见模块文档）。"""
    matrix = np.zeros((3, 3))
    for factor, bag in zip(factors, bags):
        matrix += calc_stress_local_analytic(g_cart, rho_g, factor, _local_radial(bag), volume)
    return matrix


def _sum_nonlocal(k_states, positions, index, bags, volume) -> np.ndarray:
    """⑤ 逐物种 KB 项相加（每物种只喂自己原子的位置子集 ⇒ becp 列序与 ``C_κ`` 一致）。"""
    matrix = np.zeros((3, 3))
    for kappa, bag in enumerate(bags):
        subset = np.asarray(positions)[np.asarray(index) == kappa]
        matrix += calc_stress_nonlocal_analytic(k_states, _kb_data(bag, subset), volume)
    return matrix


def _sum_nlcc(state, g_cart, factors, bags, volume, cutoff) -> np.ndarray:
    """⑦ 逐物种 NLCC 项相加；**无芯密度物种跳过**（贡献 0，不报错）。"""
    vxc_g = state.get("vxc_g")
    if vxc_g is None:
        vxc_g = _vxc_in_g(state, g_cart, cutoff)
    vxc_g = np.asarray(vxc_g, dtype=np.complex128)
    matrix = np.zeros((3, 3))
    for factor, bag in zip(factors, bags):
        if bag.get("core_radial") is None:
            continue
        core = _core_radial(bag)
        energy = calc_stress_nlcc_core_energy(g_cart, vxc_g, factor, core)
        matrix += calc_stress_nlcc_analytic(g_cart, vxc_g, factor, core, energy, volume)
    return matrix


# ----------------------------------------------------------------------------------- 总装入口
def _species_layout(state: Mapping[str, Any]) -> tuple[list, np.ndarray, np.ndarray]:
    """``state`` → ``(bags, species_index, positions)``，并校验两种表示没有混写。"""
    bags = state["species"]
    if isinstance(bags, Mapping) or not isinstance(bags, Sequence) or len(bags) == 0:
        raise ValueError(
            "multi-species stress state needs 'species' as a non-empty sequence of "
            "per-species tables (got "
            f"{type(bags).__name__})"
        )
    flat = [
        key for key in LOCAL_TABLE_KEYS + KB_TABLE_KEYS + ("core_radial",) if key in state
    ]
    if flat:
        raise ValueError(
            f"multi-species stress state must not also carry the flat single-species keys {flat}: "
            "move them into state['species'][kappa] (kernel inputs are per species)"
        )
    positions = np.asarray(state["positions"], dtype=np.float64)
    if positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError(f"positions must be (natom, 3), got {positions.shape}")
    if "species_index" not in state:
        raise ValueError("multi-species stress state needs 'species_index' (natom,)")
    index = np.asarray(state["species_index"], dtype=np.int64).ravel()
    if index.shape != (positions.shape[0],):
        raise ValueError(
            f"species_index shape {index.shape} does not match natom {positions.shape[0]}"
        )
    if np.any(index < 0) or np.any(index >= len(bags)):
        raise ValueError(
            f"species_index values must lie in [0, {len(bags)}), got "
            f"[{int(index.min())}, {int(index.max())}]"
        )
    empty = [kappa for kappa in range(len(bags)) if not np.any(index == kappa)]
    if empty:
        raise ValueError(
            f"species {empty} of the bag list have no atoms: 'species' must be the "
            "first-appearance order of atoms.symbols (adm.scf.input), one entry per present species"
        )
    return list(bags), index, positions


def calc_stress_species_terms(
    state: Mapping[str, Any], g_cart, rho_g, k_states, volume: float, cutoff: float
) -> dict:
    """局域 ④ / KB 非局域 ⑤ / NLCC ⑦ 三项的多物种组装（逐物种调核 + ``(3, 3)`` 累加）。

    ``voigt`` 是线性投影（选矩阵元），故"逐物种 ``(3, 3)`` 累加"与"逐物种 Voigt-6 累加"同值，
    这里取前者以便与 :class:`adm.scf.stress_analytic.StressAnalytic` 的容器口径一致。

    Args
        state: 见模块文档的"状态契约"（``species`` + ``species_index`` + ``positions`` …）。
        g_cart: ``(ng, 3)`` 参考 G 球；``rho_g``: ``(ng,)`` 价密度谱；``k_states``: 逐 k 输入；
        volume: 晶胞体积（Bohr³）；cutoff: 动能截断（Hartree，只用于缺 ``vxc_g`` 时现算）。

    Returns
        ``{"local": (3,3), "nonlocal_kb": (3,3), "nlcc": (3,3)}``：输入缺失的项为零矩阵
        （与单物种分支"键缺失即留零"同一契约）。

    Raises
        ValueError: ``species`` 与扁平单物种键混写、``species_index`` 形状/取值不合、
            某物种无原子、或局域项缺密度、KB 表只给了一部分物种。
    """
    bags, index, positions = _species_layout(state)
    terms = {name: np.zeros((3, 3)) for name in SPECIES_TERMS}
    local_ready = [all(key in bag for key in LOCAL_TABLE_KEYS) for bag in bags]
    kb_ready = [all(key in bag for key in KB_TABLE_KEYS) for bag in bags]
    if any(local_ready) and not all(local_ready):
        raise ValueError(
            "local radial tables are per species: every entry of state['species'] needs "
            f"{list(LOCAL_TABLE_KEYS)} (missing in species "
            f"{[kappa for kappa, ready in enumerate(local_ready) if not ready]})"
        )
    if any(kb_ready) and not all(kb_ready):
        raise ValueError(
            "KB projector tables are per species: every entry of state['species'] needs "
            f"{list(KB_TABLE_KEYS)} (missing in species "
            f"{[kappa for kappa, ready in enumerate(kb_ready) if not ready]})"
        )
    has_core = [bag.get("core_radial") is not None for bag in bags]
    need_factors = (all(local_ready) and rho_g is not None) or any(has_core)
    if need_factors and g_cart is None:
        raise ValueError("multi-species stress state needs 'g_cart' (or 'cell' + 'cutoff')")
    factors = (
        species_structure_factors(g_cart, positions, index, len(bags)) if need_factors else None
    )
    if all(local_ready):
        if rho_g is None:
            raise ValueError(
                "local pseudopotential stress needs the valence density spectrum 'rho_g' "
                "(or 'rho_grid')"
            )
        terms["local"] = _sum_local(g_cart, rho_g, factors, bags, volume)
    if all(kb_ready):
        terms["nonlocal_kb"] = _sum_nonlocal(k_states, positions, index, bags, volume)
    if any(has_core):
        terms["nlcc"] = _sum_nlcc(state, g_cart, factors, bags, volume, cutoff)
    return terms
