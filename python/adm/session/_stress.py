"""应力七分项的**驻留绑定装配**（T3c-4b）：填 staging + 逐 k 调核 + 七项求和。

分工（ADR-0039 T3c/ADR-0042 D3-D5）：
- **C++ 只做热点核**：``context_stress_*`` 七个原语各自算一项的 6 分量（数值核 ``src/scf/stress*``
  零改，契约见 ``include/adm/scf/stress.h``），大 staging 驻留在 ``CpuCalculationContext``。
- **Python 做编排**：k 循环、k 权重、七项求和、Ewald 参考表构造、能量标量口径——本模块全包，
  并**镜像** :mod:`adm.scf.stress_analytic` 的结构（同一份 ``TERM_NAMES`` 与
  :class:`~adm.scf.stress_analytic.StressAnalytic` 容器，容器只做加和、无数值）。
- **禁 C++ 编排**（BL-stress-analytic-06）：核之间不互相调用、不持未变场、不做 k 循环。

staging 口径（谁填什么）：
- Python 填 12 张表：密度球内 ``G``/``|G|²``/单位 ``S(G)``、``V_loc(r)``、``ρ_c(r)``、纯
  ``v_xc(G)``、Ewald 的 ``G`` 球/``|G|²``/``S_Z(G)``/pair 矢量/距离/电荷积。
- 驻留视图直接读：``rho_g()``（ρ(G)）、``rho_grid()``/``vxc_grid()``（XC 项）、``wfc(ik)``/
  ``g_shifted(ik)``（逐 k 两项）、``kb_p(ik)``/``kb_c()``（becp）、``positions()``/
  ``charges()``/``beta_radial(0)``/``grid_radius(0)``/``grid_weights(0)``（与力共享）。

G 集合口径：密度球内 G 取**驻留密度行序**（``map_density`` 的 Miller 三元组 × 倒格矢），即
核实际求和的那一批行——与 ``stress_analytic`` 的“按截断重枚举球”不同源，对照时须喂同一批
``g_cart``（见 ``tests/python/test_session/test_stress_binding.py``）。

三 backend 共用本模块：threads/MPI 轨的 12 张表驻留在 C++（设备侧无消费者），GPU 轨的表**驻留
device**（该轨无 cupy 应力核，七个原语按逐物种槽位经显式 ``cupy.asnumpy`` 取 host 副本委托冻结的
numpy 解析核，见 ``_gpu/stress.py``；``residency_bytes`` 因此会计入这份增量）；
``stress_ewald_*_capacity`` 在 GPU 轨为 ``None``（表可增长）。

范围：``nspin=1`` / LDA（``lda_pz``）/ NCPP；**物种数任意**（多物种的 ④⑤⑦ 逐物种调核累加在
:mod:`adm.session._stress_species`，逐物种原语面 threads（18b）/ GPU（18c）两轨已同形，MPI 轨归
18d）。NLCC 项标实验性。

生产入口 :func:`calc_stress` 是 :func:`stress_terms` 的薄封装（三轨同一份 Python 编排）；
它**不上 facade、不注册 MCP tool**（tool 面归 16c-3，ADR-0042 D5）。
"""

from __future__ import annotations

import numpy as np

from adm.scf.planewave import fft_grid_to_g
from adm.scf.potential import calc_exc_vxc_lda_pz, calc_structure_factor
from adm.scf.stress_analytic import (
    STRAIN_COMPONENTS,
    StressAnalytic,
    _CoreRadial,
    calc_stress_nlcc_core_energy,
    ewald_reference,
)

from ._layout import density_g_rows, density_rows, mesh_point_count, scatter_rows

__all__ = [
    "allocate_stress",
    "calc_stress",
    "channel_major",
    "core_radial_tables",
    "ewald_reference",
    "init_stress_staging",
    "spin_xc_terms",
    "stress_g_cart_rows",
    "stress_terms",
    "voigt_to_matrix",
]


def channel_major(values, width: int, name: str) -> np.ndarray:
    """Per-channel 场的 C-order 打包 → 行主序 ``(width, npt)`` 连续块（C++ 借用序）。

    三个应力核只做**逐点**张量收缩（求和与网格点顺序无关），故这里只换打包方式、不重排网格点：
    ``(npt, 2) → (2, npt)``、``(npt, 3) → (3, npt)``、``(npt, 2, 3) → (6, npt)``（通道/分量顺序
    与 :mod:`adm.scf.stress_xc_spin` 的 Python 参考逐项一致，三轨共用本函数）。
    """
    array = np.ascontiguousarray(np.asarray(values, dtype=np.float64))
    if int(width) == 6:
        if array.ndim != 3 or array.shape[1:] != (2, 3):
            raise ValueError(f"{name} 的形状必须是 (npt, 2, 3)，实际 {array.shape}")
        return np.ascontiguousarray(np.transpose(array, (1, 2, 0)).reshape(6, array.shape[0]))
    if array.ndim != 2 or int(array.shape[1]) != int(width):
        raise ValueError(f"{name} 的形状必须是 (npt, {int(width)})，实际 {array.shape}")
    return np.ascontiguousarray(np.transpose(array, (1, 0)).reshape(int(width), array.shape[0]))


def spin_xc_terms(
    session,
    xc_energy: float,
    vxc_spin,
    rho_spin,
    flux_spin=None,
    gradient_spin=None,
) -> np.ndarray:
    """自旋 / GGA 的 XC 应力总装（18f）：per-channel 对角项 + 可选的通量项，返回 ``(3, 3)``。

    物理：``σ^xc = I·(E_xc_total − Σ_s∫v_xc^s ρ_s)/Ω``（:func:`Session.stress_xc_spin`）加
    ``σ^flux_ij = −(1/npt)Σ_r A_i·∂_jρ``（:func:`Session.stress_gga_flux`，nspin=1 的 GGA；
    自旋用 :func:`Session.stress_flux_spin`）。三个候选量都由调用方从**同一收敛态**的场算出
    （与 :func:`adm.scf.stress_xc_spin.calc_stress_xc_terms` 同一契约），本函数只做加法——
    禁 fusion、不再现公式。
    """
    session = _backend(session)
    status, stress_6 = session.stress_xc_spin(float(xc_energy), vxc_spin, rho_spin)
    _require_status(status, "stress_xc_spin")
    matrix = voigt_to_matrix(stress_6)
    if flux_spin is None or gradient_spin is None:
        return matrix
    if np.asarray(flux_spin).ndim == 2:  # (npt, 3)：nspin=1 的 GGA 通量（ζ=0 退化支）
        status, stress_6 = session.stress_gga_flux(flux_spin, gradient_spin)
        _require_status(status, "stress_gga_flux")
    else:  # (npt, nspin, 3)：自旋交叉通道通量
        status, stress_6 = session.stress_flux_spin(flux_spin, gradient_spin)
        _require_status(status, "stress_flux_spin")
    return matrix + voigt_to_matrix(stress_6)


def _backend(session):
    """取后端实现：facade（``adm.session.Session``）的 T3c-4b 方法面归 16c-4c，本模块按 ``_impl`` 直达。"""
    return getattr(session, "_impl", session)


def _require_status(status: object, what: str) -> None:
    """核返回状态 → Python 异常（``OK == 0``；不解释其他枚举值，交由调用方诊断）。"""
    if int(status) != 0:
        raise RuntimeError(f"{what} 内核返回非 OK 状态（{status}）")


def voigt_to_matrix(stress_6) -> np.ndarray:
    """Voigt 6 → 对称 ``(3, 3)``（:func:`adm.scf.stress_analytic.voigt` 的逆，无因子 2）。"""
    matrix = np.zeros((3, 3))
    for value, (row, column) in zip(np.asarray(stress_6, dtype=np.float64), STRAIN_COMPONENTS):
        matrix[row, column] = value
        matrix[column, row] = value
    return matrix


def stress_g_cart_rows(session) -> np.ndarray:
    """密度**倒空间**布局逐行的 ``G``（``(ng_local_density, 3)``，Bohr⁻¹，行序即核的求和序）。"""
    session = _backend(session)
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


def _vxc_in_g(session, rho_core_grid) -> np.ndarray:
    """纯 ``v_xc(G)``（密度行序）：``ρ_total = ρ_val + ρ_core`` 的 PZ 势一次 FFT（NLCC 自变量）。

    两条加数都必须是 **C-order 全网格**：``rho_grid()`` 是 density 布局行序，用
    :func:`~adm.session._layout.scatter_rows` 铺回 C-order（``gather_rows`` 的方向相反，
    只在行映射恰为对合时数值相同——非立方网格会错位）；``rho_core_grid`` 由调用方按 C-order 给。
    """
    session = _backend(session)
    real_rows = density_rows(session)
    total = scatter_rows(
        np.asarray(session.rho_grid()), real_rows, mesh_point_count(session)
    ) + np.asarray(rho_core_grid, dtype=np.float64)
    _, vxc_grid = calc_exc_vxc_lda_pz(total)
    shape = (int(session.ngrid_x), int(session.ngrid_y), int(session.ngrid_z))
    spectrum = np.asarray(fft_grid_to_g(vxc_grid, shape), dtype=np.complex128)
    return spectrum[density_g_rows(session)]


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
    ``S_κ``（该物种原子子集的单位权重结构因子）/``V_loc,κ``/``ρ_c,κ``/``positions_κ``/``Z_κ``/
    ``D_κ``（``kb_c()`` 的物种对角块）各写自己那一槽；共用的 ``G``/``|G|²``/``v_xc(G)``/Ewald
    六表与单物种同一填法。逐物种调核的循环在 :mod:`adm.session._stress_species`。
    """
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
        )
        return
    session = _backend(session)
    g_cart = stress_g_cart_rows(session)
    session.push_stress_g_cart(g_cart)
    session.push_stress_g_squared(np.einsum("gi,gi->g", g_cart, g_cart))
    session.push_stress_structure_factor(
        calc_structure_factor(g_cart, np.asarray(positions, dtype=np.float64)), 0
    )
    session.push_stress_local_radial(np.asarray(pseudopotential["local"], dtype=np.float64), 0)
    session.push_stress_positions(0, np.asarray(positions, dtype=np.float64).reshape(-1, 3))
    session.push_stress_valence_charge(0, np.asarray(charges, dtype=np.float64).ravel()[0])
    session.push_stress_kb_coupling(0, np.asarray(session.kb_c(), dtype=np.float64).reshape(-1))
    _fill_ewald_staging(session, ewald)
    if use_nlcc:
        if rho_core_grid is None:
            raise ValueError("use_nlcc=True 需要 caller-owned rho_core_grid（实空间 C-order 芯密度）")
        if pseudopotential.get("nlcc") is None:
            raise ValueError("赝势没有 PP_NLCC 段：不能开 NLCC 应力项")
        session.push_stress_core_radial(np.asarray(pseudopotential["nlcc"], dtype=np.float64), 0)
        session.push_stress_vxc_g(_vxc_in_g(session, rho_core_grid))


def _kb_overlap(session, ik: int, occupied: int) -> np.ndarray:
    """``becp = c†P``（``(nb_occ, kb_rank)``，**全局量**；threads 轨本 rank 即全局）。"""
    session = _backend(session)
    coefficients = np.asarray(session.wfc(ik), dtype=np.complex128)[:occupied]
    return coefficients @ np.conj(np.asarray(session.kb_p(ik), dtype=np.complex128))


def _k_terms(session, occupations, kweights, angular_by_species) -> tuple[np.ndarray, np.ndarray]:
    """逐 k 两项：``Σ_k w_k·(σ_kin(k) + σ_nl(k))``（k 权重只在 Python 乘，核内不含）。"""
    session = _backend(session)
    kinetic = np.zeros((3, 3))
    nonlocal_kb = np.zeros((3, 3))
    for ik, occupation in enumerate(occupations):
        occupied = np.asarray(occupation, dtype=np.float64)
        weight = float(kweights[ik])
        status, stress_6 = session.stress_kinetic(ik, occupied)
        _require_status(status, "stress_kinetic")
        kinetic += weight * voigt_to_matrix(stress_6)
        status, stress_6 = session.stress_nonlocal(
            ik, occupied, angular_by_species, _kb_overlap(session, ik, occupied.size)
        )
        _require_status(status, "stress_nonlocal")
        nonlocal_kb += weight * voigt_to_matrix(stress_6)
    return kinetic, nonlocal_kb


def _ewald_reciprocal_energy(ewald: dict) -> float:
    """``E_rec = (2π/Ω)Σ_{G≠0}|S_Z|²e^{−G²/4α}/G²``（stress.h:532 口径，Ewald 核的对角标量）。

    ``E_rec`` 是 Ewald 总能的**倒空间那一半**（总 ``E_ewald = ½(Σ_R+Σ_G−Σ_{G=0}−Σ_self)``，
    ``Σ_G = 2E_rec``），生产侧 :func:`adm.scf.ewald.calc_ewald_energy` 只回总能、不暴露分项，
    故这里按同一份 ``ewald`` 参考表（同一 G 球、同一 α）算出核要的那个标量。
    """
    squared = np.asarray(ewald["g_squared"], dtype=np.float64)
    alive = squared > 0.0
    alpha = float(ewald["alpha"])
    damping = np.exp(-0.25 * squared[alive] / alpha) / squared[alive]
    magnitude = np.abs(np.asarray(ewald["s_ion"], dtype=np.complex128)[alive]) ** 2
    return float(2.0 * np.pi / float(ewald["volume"]) * np.sum(magnitude * damping))


def _nlcc_energy(session) -> float:
    """``E_cc``（NLCC 项对角标量）：复用 :func:`calc_stress_nlcc_core_energy` 与驻留 staging。"""
    session = _backend(session)
    core = core_radial_tables(
        np.asarray(session.grid_radius(0), dtype=np.float64),
        np.asarray(session.grid_weights(0), dtype=np.float64),
        np.asarray(session.stress_core_radial(), dtype=np.float64),
    )
    return calc_stress_nlcc_core_energy(
        np.asarray(session.stress_g_cart(), dtype=np.float64),
        np.asarray(session.stress_vxc_g(), dtype=np.complex128),
        np.asarray(session.stress_structure_factor(), dtype=np.complex128),
        core,
    )


def _global_terms(session, energies: dict, ewald: dict) -> dict:
    """三项**共享**全局项（② Hartree / ③ XC / ⑥ Ewald）：单物种与多物种分支同一批调用。

    三项只依赖**总密度**或**逐原子电荷**，物种分解不适用也不需要（ADR-0033 决策3）；把调用
    收在一处是为了让两条分支的项数与顺序不可能漂移（多物种只在其上加 ④⑤⑦）。
    """
    session = _backend(session)
    terms = {}
    for name, key in (("hartree", "hartree"), ("xc", "xc")):
        status, stress_6 = getattr(session, f"stress_{name}")(float(energies[key]))
        _require_status(status, f"stress_{name}")
        terms[name] = voigt_to_matrix(stress_6)
    status, stress_6 = session.stress_ewald(
        _ewald_reciprocal_energy(ewald),
        float(ewald["total_charge"]),
        int(np.asarray(ewald["g_cart"]).reshape(-1, 3).shape[0]),
        int(np.asarray(ewald["pair_distances"]).reshape(-1).size),
    )
    _require_status(status, "stress_ewald")
    terms["ewald"] = voigt_to_matrix(stress_6)
    return terms


def calc_stress(
    session,
    occupations,
    kweights,
    energies: dict,
    angular_by_species,
    *,
    ewald: dict,
    use_nlcc: bool = False,
) -> np.ndarray:
    """七项解析应力的**生产入口**：返回 ``(3, 3)`` 总装（Hartree/Bohr³，拉伸正）。

    三轨同一份 Python 编排（F-SEAM）：k 循环、k 权重、七项求和都在本模块，后端只提供七个热点
    原语（threads = ``context_stress_*`` 绑定、MPI = 同七个 op 的 RPC、GPU = 冻结 numpy 解析核）。
    逐项诊断用 :func:`stress_terms`（返回 :class:`~adm.scf.stress_analytic.StressAnalytic`）。

    前置：``setup`` + 各 ``allocate_*`` + ``allocate_stress`` + :func:`init_stress_staging`
    （参数语义与 :func:`stress_terms` 逐项相同）。

    Raises
        RuntimeError: 未 ``allocate_stress``（staging 未预分配）或任一内核返回非 OK。
        ValueError: 物种数与 ``allocate_stress`` 的逐物种槽数不符。
    """
    implementation = _backend(session)
    if not bool(implementation.stress_ready):
        raise RuntimeError(
            "calc_stress 的应力 staging 尚未预分配：须先 allocate_stress(alpha)，"
            "再按 stress_terms 的前置填好 12 张 staging 表"
        )
    analytic = stress_terms(
        implementation,
        occupations,
        kweights,
        energies,
        angular_by_species,
        ewald=ewald,
        use_nlcc=use_nlcc,
    )
    return analytic.total


def stress_terms(
    session,
    occupations,
    kweights,
    energies: dict,
    angular_by_species,
    *,
    ewald: dict,
    use_nlcc: bool = False,
) -> StressAnalytic:
    """七项应力总装（Hartree/Bohr³，``σ = +(1/Ω)∂E/∂ε``，拉伸正）。

    Args
        session: 已 ``allocate_stress`` + :func:`init_stress_staging` 的 session（还须
            ``allocate_eigensolve``/``allocate_kb``/``allocate_forces`` 与三势组：XC 项读
            ``vxc_grid()``、Hartree/局域/NLCC 读 ``rho_g()``）。
        occupations: 逐 k 占据数 ``f_nk``（**未**乘 k 权重；带数 ≤ nband，取 evals 升序前缀）。
        kweights: 逐 k 权重（无量纲；与 ``reference["kpoints"]["weights"]`` 同源）。
        energies: 三个全局能量标量（Hartree）——``hartree``=E_H、``xc``=E_xc、``vloc``=E_loc
            （生产侧取 ``reference["energy_terms"]`` 的同名键，同一 ρ 场）；NLCC 的 ``nlcc``=E_cc
            可选，缺省由 :func:`_nlcc_energy` 从 staging 算。**多物种**纪律：``vloc`` 只有单物种
            分支消费——逐物种的 ``E_loc,κ`` 由 :mod:`adm.session._stress_species` 从 staging 重算
            （喂总 ``E_loc`` 会让 G=0 对角放大 ``nspecies`` 倍）。
        angular_by_species: ``list[int32]``，**逐物种**每投影子的角动量 ``l``（KB 列序约定）。
            单元素 = 单物种（既有路径逐位不变）；多元素 ⇒ ④⑤⑦ 逐物种调核累加。
        ewald: :func:`adm.scf.stress_analytic.ewald_reference` 的返回（与 staging 同源）。
        use_nlcc: 是否算 ⑦（实验性）；须 staging 已填 ``v_xc(G)``/``ρ_c,κ(r)``。

    Returns
        :class:`~adm.scf.stress_analytic.StressAnalytic`（七项 ``(3, 3)`` + ``total`` + ``voigt``）。

    Raises
        RuntimeError: 任一内核返回非 OK（形状/数值守卫）。
        ValueError: 物种数与 ``allocate_stress`` 的逐物种槽数不符（见
            :func:`adm.session._stress_species.species_stress_terms`）。
        NotImplementedError: 多物种但后端没有逐物种原语面（GPU/MPI 轨归后续卡）。
    """
    session = _backend(session)
    if len(angular_by_species) != 1:
        from ._stress_species import species_stress_terms

        return species_stress_terms(
            session,
            occupations,
            kweights,
            energies,
            angular_by_species,
            ewald=ewald,
            use_nlcc=use_nlcc,
        )
    volume = float(session.volume)
    angular = [np.asarray(angular_by_species[0], dtype=np.int32)]
    kinetic, nonlocal_kb = _k_terms(session, occupations, kweights, angular)
    terms = _global_terms(session, energies, ewald)
    status, stress_6 = session.stress_local(float(energies["vloc"]))
    _require_status(status, "stress_local")
    terms["local"] = voigt_to_matrix(stress_6)
    terms["nlcc"] = np.zeros((3, 3))
    if use_nlcc:
        energy = float(energies.get("nlcc", _nlcc_energy(session)))
        status, stress_6 = session.stress_nlcc(energy)
        _require_status(status, "stress_nlcc")
        terms["nlcc"] = voigt_to_matrix(stress_6)
    return StressAnalytic(volume=volume, kinetic=kinetic, nonlocal_kb=nonlocal_kb, **terms)

