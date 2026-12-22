"""CPU box 应力装配（ADR-0077 D5 步骤2；C21，part1-only 纯场注入胶水）。

**一句话**：``calc_stress(..., strategy="box")`` 的 act 接线——镜像 :mod:`adm.session._stress`
的七项编排，只把**局域 vloc / NLCC** 两项的通量场换成盒 gather 场（``rho_box_g`` /
``vxc_box_g``，经共享 :mod:`adm.session._box_field` 从驻留实空间 slab 装配），喂既有零改应力核
（``stress.cpp:255/:384``）；动能 / Hartree / XC / KB 非局域 / Ewald / Pulay 全局项原样复用
``_stress._k_terms`` / ``_global_terms``。

**part1-only（D2 设计核证）**：应变依赖全在既有应力代数的显式 ``G_iG_j`` 耦合 + 对角
``−E/Ω`` + ρ 归一化（``stress.cpp:645`` 相位应变不变），box gather 只供 ρ(G)/v_xc(G) 近似场
（差 O(εq) 求积误差）。**不消费 C19 矩**（``gather_boxes_to_g`` 空矩；矩核保留为 agent 显式
方法开发/未来原语，ADR-0077 D3(a)/ADR-0056）。能量标量与 canonical 同源（``reference``
``energy_terms`` / ``_nlcc_energy``），**禁第二套能量**。

**阶段 A / v1 边界**：限 threads 轨 + Γ 点 + 正交胞 + ``nspin=1`` / ``lda_pz`` / 单物种；违规
显式报错并指路 ``strategy="canonical"``（分支闭合）。box 策略是加速枚举、非取代：缺省
canonical 逐位不变。

**数据面（ADR-0056）**：ρ/v_xc 读驻留 slab（threads 只读视图）；盒 gather 场是 act 期
caller-owned 瞬态（每应力调用 ≤2 个 O(ng) 场），无新驻留 owner/wire/FFT；盒 gather 消费既有
``session.gather_boxes_to_g``（C19 共享内部实现）。agent 显式缝保留（strategy 显式选 box +
既有盒数组读写）。
"""

from __future__ import annotations

import numpy as np

from adm.scf.stress_analytic import StressAnalytic

from ._box_cache import require_box_cache
from ._box_field import _density_g_vectors, _gather_field_g
from ._box_spectral import require_box_spectral
from ._boxes import require_boxes
from ._expression_box import _require_stage_a, _threads_context
from ._guard import require_pwproj_a_route
from ._stress import (
    _backend,
    _global_terms,
    _k_terms,
    _nlcc_energy,
    _require_status,
    spin_xc_term,
    voigt_to_matrix,
)

__all__ = ["stress_box_terms", "stress_terms_dispatch"]


def stress_terms_dispatch(
    session: object,
    strategy: str,
    occupations,
    kweights,
    energies: dict,
    angular_by_species,
    *,
    ewald: dict,
    use_nlcc: bool = False,
    stress_state=None,
) -> StressAnalytic:
    """非 canonical 策略入口（校验枚举并分派到 :func:`stress_box_terms`）。"""
    if strategy != "box":
        raise ValueError(
            f"calc_stress/stress_terms 的 strategy 须为 'canonical' 或 'box'（应力策略枚举），"
            f"收到 {strategy!r}"
        )
    return stress_box_terms(
        session,
        occupations,
        kweights,
        energies,
        angular_by_species,
        ewald=ewald,
        use_nlcc=use_nlcc,
        stress_state=stress_state,
    )


def _guards(
    session: object,
    angular_by_species,
    occupations,
    kweights,
    stress_state,
) -> tuple[object, dict]:
    """box 支守卫（threads-only + 阶段 A + 盒就绪 + nspin=1/lda_pz/单物种 v1）。"""
    owner = _backend(session)
    track = str(getattr(owner, "backend", ""))
    if track == "gpu":
        raise NotImplementedError(
            "GPU 轨 stress(strategy='box') declare-unsupported（C21 只建 CPU threads 盒应力；"
            "请用 strategy='canonical'）"
        )
    if track == "mpi":
        raise NotImplementedError(
            "MPI 轨 stress(strategy='box') 未接线（C21 threads 先行；请用 strategy='canonical'）"
        )
    if track != "threads":
        raise NotImplementedError(
            f"stress(strategy='box') 不支持的 backend {track!r}（只 threads；"
            "请用 strategy='canonical'）"
        )
    require_pwproj_a_route(session, "stress(strategy='box')")
    _require_stage_a(session, 0, "stress", "box", "strategy='canonical'")
    if len(angular_by_species) != 1:
        raise ValueError(
            f"stress(strategy='box') 限单物种 v1（收到 {len(angular_by_species)} 个物种）；"
            "多物种请用 strategy='canonical'"
        )
    if len(list(occupations)) != 1 or np.asarray(kweights).reshape(-1).size != 1:
        raise ValueError(
            "stress(strategy='box') 限 Γ 点单 k（occupations/kweights 各 1 项）；"
            "请用 strategy='canonical'"
        )
    if stress_state is not None:
        nspin = int(stress_state.get("nspin", 1))
        xc = str(stress_state.get("xc", "lda_pz"))
        if nspin != 1 or xc != "lda_pz":
            raise ValueError(
                f"stress(strategy='box') 限 nspin=1 / lda_pz（收到 nspin={nspin}, xc={xc!r}）；"
                "自旋/GGA 请用 strategy='canonical'"
            )
    require_boxes(session)
    descriptor = require_box_cache(session)
    require_box_spectral(session)
    return owner, descriptor


def stress_box_terms(
    session: object,
    occupations,
    kweights,
    energies: dict,
    angular_by_species,
    *,
    ewald: dict,
    use_nlcc: bool = False,
    stress_state=None,
) -> StressAnalytic:
    """box 策略七项应力总装（镜像 :func:`adm.session._stress.stress_terms`，局域/NLCC 用盒场）。

    全局项（动能/KB/Hartree/XC/Ewald）原样调用 ``_stress._k_terms`` / ``_global_terms``；
    局域项调 ``context.stress_local_box``（ρ_box(G) 替驻留 ρ(G)），NLCC 项调
    ``context.stress_nlcc_box``（vxc_box(G) 替驻留纯 v_xc(G)），能量标量与 canonical 同源。
    前置：threads 轨 + 阶段 A（Γ-only/正交胞）+ 单物种 + ``nspin=1``/``lda_pz`` + 盒几何/缓存/
    spectral 就绪（缺则显式报错指路 ``strategy='canonical'`` 或重建链）。
    """
    session = _backend(session)
    owner, descriptor = _guards(
        session, angular_by_species, occupations, kweights, stress_state
    )
    context = _threads_context(owner, "stress(strategy='box')")
    g_vectors, active_rows = _density_g_vectors(session)
    angular = [np.asarray(angular_by_species[0], dtype=np.int32)]
    kinetic, nonlocal_kb = _k_terms(session, occupations, kweights, angular)
    terms = _global_terms(session, energies, ewald)
    if stress_state is not None:
        terms["xc"] = spin_xc_term(session, energies, stress_state)
    rho_slab = np.asarray(session.rho_grid(), dtype=np.float64).reshape(-1)  # type: ignore[attr-defined]
    if rho_slab.size == 0:
        raise RuntimeError(
            "stress(strategy='box') 需要驻留 rho_grid（先 setup/allocate_rho 并填充）"
        )
    rho_box_g = _gather_field_g(
        session, owner, descriptor, rho_slab, g_vectors, active_rows, "stress(strategy='box')"
    )
    status, stress_6 = context.stress_local_box(float(energies["vloc"]), rho_box_g, 0)
    _require_status(status, "stress_local_box")
    terms["local"] = voigt_to_matrix(stress_6)
    terms["nlcc"] = np.zeros((3, 3))
    if use_nlcc:
        energy = (
            float(energies["nlcc"]) if "nlcc" in energies else float(_nlcc_energy(session))
        )
        if not bool(getattr(session, "potential_ready", False)):
            raise RuntimeError(
                "stress(strategy='box') 的 NLCC 项需要驻留 vxc_grid（先 allocate_potential + "
                "calc_vh_vloc_vxc/push_vxc_grid 填纯 v_xc(r)）"
            )
        vxc_slab = np.asarray(session.vxc_grid(), dtype=np.float64).reshape(-1)  # type: ignore[attr-defined]
        if vxc_slab.size == 0:
            raise RuntimeError(
                "stress(strategy='box') 的 NLCC 项需要非空驻留 vxc_grid（先 calc_vh_vloc_vxc）"
            )
        vxc_box_g = _gather_field_g(
            session, owner, descriptor, vxc_slab, g_vectors, active_rows, "stress(strategy='box')"
        )
        status, stress_6 = context.stress_nlcc_box(energy, vxc_box_g, 0)
        _require_status(status, "stress_nlcc_box")
        terms["nlcc"] = voigt_to_matrix(stress_6)
    return StressAnalytic(
        volume=float(session.volume),  # type: ignore[attr-defined]
        kinetic=kinetic,
        nonlocal_kb=nonlocal_kb,
        **terms,
    )
