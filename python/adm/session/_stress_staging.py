"""应力 E 组 staging 与后端/设备面取数 helper（自 :mod:`adm.session._stress` 抽出）。

本模块只承载**无公式的接线/备料**（后端实现取数、设备应力面鸭子判据、应力 staging 12 表填充），
数值与原 :mod:`adm.session._stress` 同名函数逐字相同；``_stress`` 重导出全部公开名，调用方
API 不变。
"""

from __future__ import annotations

import numpy as np

from adm.scf.potential import calc_structure_factor
from adm.scf.stress_analytic import _CoreRadial

__all__ = [
    "_backend",
    "_fill_ewald_staging",
    "_stress_device_face",
    "allocate_stress",
    "core_radial_tables",
    "init_stress_staging",
    "stress_g_cart_rows",
]


def _backend(session):
    """取后端实现：facade（``adm.session.Session``）的 T3c-4b 方法面归 16c-4c，本模块按 ``_impl`` 直达。"""
    return getattr(session, "_impl", session)


def _stress_device_face(session):
    """设备应力面能力判据（**能力鸭子判据**，沿 :func:`adm.session._staging._kb_resident_context`
    先例；不按 backend 名判轨）：后端实现暴露 ``_stress_device_face()`` ⇒ 返回该面（GPU：设备核
    自供 becp/能量标量 + device staging 填表 + 自旋/GGA 驻留场上传），否则 ``None``（threads/MPI：
    C++ 核消费 host 值）。

    面接口（``_gpu/stress_staging.GpuStressDevice``）：``g_cart_rows()`` / ``fill_g_cart()`` /
    ``fill_vxc_g(rho_core_grid, front)``（25e-2d；``front`` 传 run 级守卫状态槽）+
    ``push_spin_density`` / ``push_spin_potential`` / ``fill_spin_xc``（25e-2e）。能力分支的
    唯一分轨开关。
    """
    owner = _backend(session)
    face = getattr(owner, "_stress_device_face", None)
    return face() if callable(face) else None


def stress_g_cart_rows(session) -> np.ndarray:
    """密度**倒空间**布局逐行的 ``G``（``(ng_local_density, 3)``，Bohr⁻¹，行序即核的求和序）。

    GPU 轨（25e-2d 能力分支）取 setup 枚举元数据 ``GpuLayout.g_cart``（== ``triples @ reciprocal``
    的一次性 setup 结果，逐位同值；**零 host matmul**）；threads/MPI 轨照旧由 Miller 三元组 ×
    倒格矢算（逐位不变）。
    """
    session = _backend(session)
    face = _stress_device_face(session)
    if face is not None:
        return face.g_cart_rows()
    triples = np.asarray(session.map_density().g_miller_index, dtype=np.float64).reshape(-1, 3)
    reciprocal = np.asarray(session.reciprocal(), dtype=np.float64).reshape(3, 3)
    return triples @ reciprocal


def allocate_stress(session, alpha: float) -> None:
    """E 组预分配（``prepare_stress``）：α 必须与能量侧**同一值**（Bohr⁻²，参考胞选定后常数）。"""
    _backend(session).allocate_stress(float(alpha))


def core_radial_tables(radius, weights, core_radial) -> _CoreRadial:
    """NLCC 两条径向积分表（``r²ρ_c·rab`` 与 ``r³ρ_c·rab``；ρ_c 是 UPF 的**体**密度 Bohr⁻³）。

    与 :func:`calc_stress_nlcc_core_energy` 的被积函数同源（``j₀``/``j₁`` 各自一条测度），供
    三个 backend 共用同一份 staging → 表的构造口径（GPU 轨也一样）。
    """
    radius = np.asarray(radius, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    core = np.asarray(core_radial, dtype=np.float64)
    return _CoreRadial(
        radius=radius,
        integrand_zero=radius * radius * core * weights,
        integrand_one=radius**3 * core * weights,
    )


def _fill_ewald_staging(session, ewald: dict) -> tuple[int, int]:
    """Ewald 参考表 → 三张 G 表 + 三张 pair 表；返回本 rank 实际填充的 ``(g_count, pair_count)``。

    ``stress_ewald_*_capacity`` 为 ``None`` 表示该 backend 的表**可增长**（GPU 轨的 host staging
    没有 ``ewald_*_capacity`` 对应的计数原语）：跳过预分配上界检查，由 ``stress_ewald`` 原语在
    调用时按实际表长校验 ``g_count``/``pair_count``。
    """
    session = _backend(session)
    g_cart = np.asarray(ewald["g_cart"], dtype=np.float64).reshape(-1, 3)
    vectors = np.asarray(ewald["pair_vectors"], dtype=np.float64).reshape(-1, 3)
    distances = np.asarray(ewald["pair_distances"], dtype=np.float64).reshape(-1)
    products = np.asarray(ewald["pair_charge_products"], dtype=np.float64).reshape(-1)
    g_capacity = session.stress_ewald_g_capacity
    pair_capacity = session.stress_ewald_pair_capacity
    if g_capacity is not None and g_cart.shape[0] > int(g_capacity):
        raise ValueError(
            f"Ewald G 球 {g_cart.shape[0]} 行超出 allocate_stress 的容量 {int(g_capacity)}："
            "α 必须与 allocate_stress(alpha) 同一值"
        )
    if pair_capacity is not None and distances.size > int(pair_capacity):
        raise ValueError(
            f"Ewald pair {distances.size} 条超出 allocate_stress 的容量 {int(pair_capacity)}："
            "α 必须与 allocate_stress(alpha) 同一值"
        )
    session.push_stress_ewald_g_cart(g_cart)
    session.push_stress_ewald_g_squared(np.asarray(ewald["g_squared"], dtype=np.float64))
    session.push_stress_ewald_structure_factor(np.asarray(ewald["s_ion"], dtype=np.complex128))
    session.push_stress_pair_vectors(vectors)
    session.push_stress_pair_distances(distances)
    session.push_stress_pair_charge_products(products)
    return int(g_cart.shape[0]), int(distances.size)


def init_stress_staging(
    session,
    pseudopotential,
    positions,
    charges,
    ewald: dict,
    *,
    use_nlcc: bool = False,
    rho_core_grid=None,
    species_index=None,
) -> None:
    """填 stress staging 表（须先 ``allocate_stress``；内容全部来自既有数值，无新公式）。

    **单物种**（``pseudopotential`` 是 UPF 袋、``species_index=None``）填 12 张表：
    - ``G``/``|G|²``：驻留密度行序（核的求和序）；``S(G)``：单位权重结构因子（position 推出）。
    - ``V_loc(r)``：UPF ``local`` 原样（Hartree）；``ρ_c(r)``：UPF ``nlcc``（**体**密度，Bohr⁻³）。
    - ``v_xc(G)``：仅 ``use_nlcc=True`` 时填（纯 ``v_xc``，**不是** potential 组组装后的总 ``V(G)``）；
      芯密度由调用方给 caller-owned ``rho_core_grid``（C-order 实空间，与 ``init_rho_from_atomic``
      同源口径），因为驻留视图没有芯密度槽位。
    - Ewald 六表：``ewald`` = :func:`adm.scf.stress_analytic.ewald_reference` 的返回（与解析参考、
      FD harness 共用同一份；``α`` 已在 ``allocate_stress`` 时驻留）。

    **多物种**（``pseudopotential`` 是 UPF 袋列表 + 必给 ``species_index``）逐物种槽位：
    ``S_κ``（该物种原子子集的单位权重结构因子）/``V_loc,κ``/``ρ_c,κ``/``positions_κ``/``Z_κ`` 各写
    自己那一槽；``D_κ``（E 组 coupling）三轨零装填（应力核直接消费驻留逐物种耦合块
    ``kb_c_block(kappa)``；25e-2b GPU 扩展）。
    共用的 ``G``/``|G|²``/``v_xc(G)``/Ewald 六表与单物种同一填法。
    逐物种调核的循环在 :mod:`adm.session._stress_species`。
    """
    front = session  # 借用槽/守卫读 facade 状态；直调 impl 时回退（数值不变）
    if species_index is not None:
        from ._stress_species import init_species_staging

        init_species_staging(
            _backend(session),
            pseudopotential,
            species_index,
            positions,
            ewald,
            use_nlcc=use_nlcc,
            rho_core_grid=rho_core_grid,
            front=front,
        )
        return
    session = _backend(session)
    face = _stress_device_face(session)
    g_cart = stress_g_cart_rows(session)
    if face is None:
        session.push_stress_g_cart(g_cart)
    else:
        face.fill_g_cart()
    session.push_stress_g_squared(np.einsum("gi,gi->g", g_cart, g_cart))
    session.push_stress_structure_factor(
        calc_structure_factor(g_cart, np.asarray(positions, dtype=np.float64)), 0
    )
    session.push_stress_local_radial(np.asarray(pseudopotential["local"], dtype=np.float64), 0)
    session.push_stress_positions(0, np.asarray(positions, dtype=np.float64).reshape(-1, 3))
    session.push_stress_valence_charge(0, np.asarray(charges, dtype=np.float64).ravel()[0])
    _fill_ewald_staging(session, ewald)
    if use_nlcc:
        from ._nlcc_guard import _require_nlcc_stress_supported  # noqa: PLC0415（避开导入环）

        _require_nlcc_stress_supported(front, "init_stress_staging")
        if rho_core_grid is None:
            raise ValueError("use_nlcc=True 需要 caller-owned rho_core_grid（实空间 C-order 芯密度）")
        if pseudopotential.get("nlcc") is None:
            raise ValueError("赝势没有 PP_NLCC 段：不能开 NLCC 应力项")
        session.push_stress_core_radial(np.asarray(pseudopotential["nlcc"], dtype=np.float64), 0)
        if face is None:
            from ._box_borrow import get_or_gather  # noqa: PLC0415

            session.push_stress_vxc_g(
                get_or_gather(front, "vxc", rho_core_grid=rho_core_grid)
            )
        else:
            face.fill_vxc_g(rho_core_grid, front)
