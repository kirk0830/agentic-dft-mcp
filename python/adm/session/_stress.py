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
  ``g_shifted(ik)``（逐 k 两项）、``kb_p(ik)``/``kb_c_block(kappa)``（becp + 耦合块）、
  ``positions()``/``charges()``；径向网格/权重按轨取数（:func:`_radial_grids`）：三轨消费 pwproj
  F 组（``pwproj_grid_radius``/``pwproj_grid_weights``；25d-3b / 25e-1b / 25e-2b）；D 径向槽
  25e-3b 已删。

G 集合口径：密度球内 G 取**驻留密度行序**（``map_density`` 的 Miller 三元组 × 倒格矢），即
核实际求和的那一批行——与 ``stress_analytic`` 的“按截断重枚举球”不同源，对照时须喂同一批
``g_cart``（见 ``tests/python/test_session/test_stress_binding.py``）。

三 backend 共用本模块：threads/MPI 轨的 12 张表驻留在 C++（设备侧无消费者），GPU 轨的表**驻留
device**（该轨七个主场原语在 device 上消费 staging/驻留场，核在 :mod:`adm.scf.stress_gpu`，见
``_gpu/stress.py``；``residency_bytes`` 因此会计入这份增量）；
``stress_ewald_*_capacity`` 在 GPU 轨为 ``None``（表可增长）。

范围：``nspin ∈ {1, 2}`` × ``xc ∈ {lda_pz, pbe}`` / NCPP；**物种数任意**（多物种的 ④⑤⑦ 逐物种
调核累加在 :mod:`adm.session._stress_species`，逐物种原语面 threads（18b）/ GPU（18c）/
MPI（18d）三轨同形）。自旋 / GGA 的 ③ 走 :func:`spin_xc_term`（per-channel 对角 + GGA 通量，
三个逐点核在 18f 接线；25e-2e 起 GPU 能力分支把 per-channel 场上传到驻留槽后走 device 核，
路线 (a) host 产场 + staging 上传 + device 收缩），``nspin=2`` 的 ①⑤ 逐通道调核
（:func:`_channel_k_terms`）——取数面由调用方给（``stress_state``）。NLCC 项标实验性。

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

from ._layout import density_g_rows, density_rows, gather_rows

__all__ = [
    "allocate_stress",
    "calc_stress",
    "channel_major",
    "core_radial_tables",
    "ewald_reference",
    "init_stress_staging",
    "push_band_prefix",
    "spin_xc_terms",
    "stress_g_cart_rows",
    "stress_terms",
    "voigt_to_matrix",
]

#: 自旋 / GGA 应力取数面支持的 ``xc``（与 :data:`adm.scf.input.SUPPORTED_XC` 同集合）。
SUPPORTED_XC = ("lda_pz", "pbe")


# ------------------------------------------------------------------ vxc stale 守卫（26q，Python 层）
def _guard_state(session) -> dict | None:
    """facade 的 vxc 守卫状态槽（``_facade.Session._vxc_state``）；无槽对象（impl）返回 None。"""
    state = getattr(session, "_vxc_state", None)
    return state if isinstance(state, dict) else None


def _reset_vxc_guard(session) -> None:
    """setup/clean/close 重置守卫状态：密度代际归零、自旋模式与 vxc 记录清空。"""
    state = _guard_state(session)
    if state is not None:
        state.update({"generation": 0, "nspin": 1, "meta": None})


def _bump_density_generation(session, result=None):
    """密度变更操作（``push_rho_*`` / ``grid_to_g``）递增代际并回传操作结果（facade 单行接线）。"""
    state = _guard_state(session)
    if state is not None:
        state["generation"] = int(state["generation"]) + 1
    return result


def _note_spin_mode(session, nspin: int) -> None:
    """观测到自旋（``nspin=2``）编排：守卫据此在未算 vxc 时拒绝自旋力/应力。"""
    state = _guard_state(session)
    if state is not None and int(nspin) == 2:
        state["nspin"] = 2


def _record_vxc_meta(session, nspin: int, spin_index: int | None) -> None:
    """``calc_vh_vloc_vxc`` 写驻留 ``vxc_grid()`` 后记录通道/代际（不存势数组本体）。"""
    state = _guard_state(session)
    if state is None:
        return
    if int(nspin) == 2:
        state["nspin"] = 2
    state["meta"] = {
        "nspin": int(nspin),
        "spin_index": None if spin_index is None else int(spin_index),
        "generation": int(state["generation"]),
        "averaged": False,
    }


def _note_vxc_grid_write(session, result):
    """显式 ``push_vxc_grid``（调用方接管驻留槽）＝已均值化/已换代（只记效期，不存数组）。"""
    state = _guard_state(session)
    if state is None:
        return result
    meta = state["meta"]
    if meta is None:
        if int(state["nspin"]) != 2:
            return result
        meta = {"nspin": 2, "spin_index": None, "generation": 0, "averaged": True}
        state["meta"] = meta
    meta.update({"averaged": True, "generation": int(state["generation"])})
    return result


def _guard_vxc(session, what: str, *, spin_per_channel: bool = False) -> None:
    """力/应力入口的驻留 vxc 有效性守卫（Python 层；C++ 核与单通道槽设计不变）。

    ``nspin=1`` 与 ``spin_per_channel``（调用方自带 per-channel ``(npt,2)`` 场，
    如 :meth:`Session.stress_xc_spin` 路径）豁免；``nspin=2`` 的驻留单槽必须是两道**均值势**
    且与当前密度代际一致，否则 ``RuntimeError``。
    """
    state = _guard_state(session)
    if state is None or spin_per_channel:
        return
    meta = state["meta"]
    nspin = int(meta["nspin"]) if meta is not None else int(state["nspin"])
    if nspin != 2:
        return
    if meta is None:
        _raise_vxc_guard(what, "missing")
    if int(meta["generation"]) < int(state["generation"]):
        _raise_vxc_guard(what, "stale")
    if not bool(meta["averaged"]):
        _raise_vxc_guard(what, "channel")


def _raise_vxc_guard(what: str, kind: str) -> None:
    """守卫三类失败的统一报错（missing / stale / channel；文案含可执行修复指引）。"""
    messages = {
        "missing": f"{what}：自旋计算需先调 calc_vh_vloc_vxc 填驻留 vxc_grid()",
        "stale": f"{what}：驻留 vxc 势已过期（密度已换代），需重新调 calc_vh_vloc_vxc",
        "channel": (
            f"{what}：自旋力需两道均值势，请 push_vxc_grid((v↑+v↓)/2) 或改走 stress_xc_spin"
        ),
    }
    raise RuntimeError(messages[kind])


def _stress_spin_channels(stress_state) -> bool:
    """``stress_state`` 是否带 per-channel 自旋场（``nspin=2``，不消费驻留 vxc 单槽）。"""
    return stress_state is not None and int(stress_state.get("nspin", 1)) == 2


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
    禁 fusion、不再现公式。场入参可为 host numpy 或驻留 device 数组（GPU 能力分支传后者）。
    """
    session = _backend(session)
    status, stress_6 = session.stress_xc_spin(float(xc_energy), vxc_spin, rho_spin)
    _require_status(status, "stress_xc_spin")
    matrix = voigt_to_matrix(stress_6)
    if flux_spin is None or gradient_spin is None:
        return matrix
    if np.ndim(flux_spin) == 2:  # (npt, 3)：nspin=1 的 GGA 通量（ζ=0 退化支）
        status, stress_6 = session.stress_gga_flux(flux_spin, gradient_spin)
        _require_status(status, "stress_gga_flux")
    else:  # (npt, nspin, 3)：自旋交叉通道通量
        status, stress_6 = session.stress_flux_spin(flux_spin, gradient_spin)
        _require_status(status, "stress_flux_spin")
    return matrix + voigt_to_matrix(stress_6)


def _backend(session):
    """取后端实现：facade（``adm.session.Session``）的 T3c-4b 方法面归 16c-4c，本模块按 ``_impl`` 直达。"""
    return getattr(session, "_impl", session)


def _stress_device_face(session):
    """设备应力面能力判据（**能力鸭子判据**，沿 :func:`adm.session._staging._kb_resident_context`
    先例；不按 backend 名判轨）：后端实现暴露 ``_stress_device_face()`` ⇒ 返回该面（GPU：设备核
    自供 becp/能量标量 + device staging 填表 + 自旋/GGA 驻留场上传），否则 ``None``（threads/MPI：
    C++ 核消费 host 值）。

    面接口（``_gpu/stress_staging.GpuStressDevice``）：``g_cart_rows()`` / ``fill_g_cart()`` /
    ``fill_vxc_g(rho_core_grid)``（25e-2d）+ ``push_spin_density`` / ``push_spin_potential`` /
    ``fill_spin_xc``（25e-2e）。能力分支的唯一分轨开关。
    """
    owner = _backend(session)
    face = getattr(owner, "_stress_device_face", None)
    return face() if callable(face) else None


def _radial_grids(session, kappa: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """径向网格 ``r``（Bohr）与求积权重 ``rab``（Bohr²）按轨取数（25d-3b / 25e-1b）。

    三轨都从 pwproj F 组取（25e-3b D 组径向槽删除：唯一来源 pwproj）。
    """
    session = _backend(session)
    return (np.asarray(session.pwproj_grid_radius(int(kappa)), dtype=np.float64),
            np.asarray(session.pwproj_grid_weights(int(kappa)), dtype=np.float64))


# ------------------------------------------------------------------ 自旋 / GGA 的取数面（18f）
def _stress_state_grids(stress_state) -> tuple[int, str, np.ndarray, np.ndarray]:
    """``stress_state`` → ``(nspin, xc, rho_spin, vxc_spin)``（形状守卫；缺字段即报错，不猜）。

    ``stress_state`` 是 :func:`adm.session._reference.reference_scf` 的 ``stress_fields`` 形
    （``nspin`` / ``xc`` / ``rho_grid`` / ``rho_spin_grid`` / ``vxc_spin`` / ``wfc`` /
    ``grid_g_cart`` / ``grid_shape``）：``nspin=1`` 的密度在 ``rho_grid``（``(npt,)``），
    ``nspin=2`` 在 ``rho_spin_grid``（``(npt, 2)``，通道末轴）；``v_xc^σ`` 必须是**完整**势
    （GGA 含通量散度），nspin=1 时为 ``(npt, 1)``。
    """
    nspin = int(stress_state.get("nspin", 1))
    xc = str(stress_state.get("xc", "lda_pz"))
    if nspin not in (1, 2):
        raise ValueError(f"stress_state['nspin'] 只支持 1/2，收到 {nspin}")
    if xc not in SUPPORTED_XC:
        raise ValueError(f"stress_state['xc']={xc!r} 不支持；期望 {SUPPORTED_XC}")
    density = stress_state.get("rho_spin_grid")
    if density is None:
        density = stress_state.get("rho_grid")
    if density is None:
        raise ValueError("stress_state 需要 'rho_spin_grid'（nspin=2）或 'rho_grid'（nspin=1）")
    rho_spin = np.asarray(density, dtype=np.float64)
    if rho_spin.ndim == 1:
        rho_spin = rho_spin[:, None]
    if rho_spin.ndim != 2 or rho_spin.shape[1] != nspin:
        raise ValueError(
            f"stress_state 的价密度必须是 (npt, {nspin})，实际 {rho_spin.shape}"
        )
    potential = stress_state.get("vxc_spin")
    if potential is None:
        raise ValueError("自旋/GGA 应力需要 stress_state['vxc_spin']（完整 v_xc，含 GGA 通量散度）")
    vxc_spin = np.asarray(potential, dtype=np.float64)
    if vxc_spin.shape != rho_spin.shape:
        raise ValueError(
            f"vxc_spin {vxc_spin.shape} 与价密度 {rho_spin.shape} 形状不符"
        )
    return nspin, xc, rho_spin, vxc_spin


def _two_channel_view(rho_spin: np.ndarray, vxc_spin: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``nspin=1`` 的 ``(npt, 1)`` 场 → ζ=0 的两通道表示（三轨自旋核的入参形状是 ``(npt, 2)``）。

    ``ρ_up = ρ_down = ρ/2``、``v_up = v_down = v`` ⇒ ``Σ_s v_s ρ_s = v ρ``（对角项的积分逐位
    不变），与 ``tests/python/test_session/test_stress_binding_spin_gga.py`` 的 ζ=0 退化锚点同口径。
    """
    return 0.5 * np.repeat(rho_spin, 2, axis=1), np.repeat(vxc_spin, 2, axis=1)


def spin_xc_term(session, energies: dict, stress_state) -> np.ndarray:
    """③ 自旋 / GGA 的 XC 应力总装（per-channel 对角 + GGA 通量），返回 ``(3, 3)``。

    GGA 的通量场 ``A`` 由 :func:`adm.scf.stress_xc_spin.gga_flux_field` 从**同一** per-channel
    密度与全网格 ``G`` 重建——它复用 SCF 势核的同一批 helper（``vsigma`` 的语义不留歧义），
    属"非热点数值留 Python 原语"；三 backend 只提供逐点收缩的三个核
    （:func:`spin_xc_terms`，不 fusion、不再现公式）。``E_xc`` 取 ``energies["xc"]``——与参考
    SCF 的能量项逐位同源。

    GPU 能力分支（25e-2e 路线 (a)，复用 25e-2d 的 :func:`_stress_device_face` 钩子）：通量/梯度
    仍由上面的 host ``gga_flux_field`` 算好（**零 host 重算、无第二套公式**），随后经
    ``GpuStressDevice.fill_spin_xc`` 上传到驻留 device 槽，三原语消费**驻留槽 device 数组**
    做收缩（零拷贝）；threads/MPI 分支（face=None）逐位不变。
    """
    nspin, xc, rho_spin, vxc_spin = _stress_state_grids(stress_state)
    flux = gradient = None
    if xc == "pbe":
        from adm.scf.stress_xc_spin import gga_flux_field

        grid_g = stress_state.get("grid_g_cart")
        grid_shape = stress_state.get("grid_shape")
        if grid_g is None or grid_shape is None:
            raise ValueError(
                "GGA 应力需要 stress_state['grid_g_cart']（全网格 G，(npt, 3)）与 'grid_shape'："
                "通量场 A = 2·vsigma·∇ρ 是谱梯度量，球内 g_cart 不能代替"
            )
        gradient_field, flux_field = gga_flux_field(
            rho_spin,
            np.asarray(grid_g, dtype=np.float64),
            tuple(int(value) for value in np.asarray(grid_shape).ravel()),
        )
        if nspin == 1:  # 单通道：通量核收 (npt, 3)
            flux = flux_field[:, 0]
            gradient = gradient_field[:, 0]
        else:  # (npt, 2, 3)：交叉通道通量
            flux = flux_field
            gradient = gradient_field
    if nspin == 1:
        rho_spin, vxc_spin = _two_channel_view(rho_spin, vxc_spin)
    face = _stress_device_face(session)
    if face is not None:
        vxc_spin, rho_spin, flux, gradient = face.fill_spin_xc(
            vxc_spin, rho_spin, flux, gradient
        )
    return spin_xc_terms(session, float(energies["xc"]), vxc_spin, rho_spin, flux, gradient)


def _channel_occupations(occupations, nspin: int) -> list[list[np.ndarray]]:
    """占据数 → ``[ispin][ik]`` 嵌套（``nspin=1`` 的逐 k 列表包一层；形状不符即报错）。"""
    if int(nspin) == 1:
        return [[np.asarray(values, dtype=np.float64) for values in occupations]]
    channels = list(occupations)
    if len(channels) != int(nspin):
        raise ValueError(
            f"nspin=2 的占据数必须是 [ispin][ik] 嵌套（{int(nspin)} 个通道），收到 {len(channels)} 个"
        )
    return [[np.asarray(values, dtype=np.float64) for values in channel] for channel in channels]


def push_band_prefix(session, ik: int, coefficients) -> None:
    """把某通道的本征矢写进驻留 ``wfc(ik)`` 的**前缀**（其余行补零），三 backend 同形。

    自旋 SCF 收敛后 ``_calc_forces`` 会把 ``allocate_eigensolve`` 扩到 ``2·nband``（容纳两通道
    拼接的占据带），故驻留容量可能大于该通道自身带数；而 threads/GPU/MPI 三轨的 ``push_wfc``
    都要求与驻留槽**同形**。核只读 ``occupied.size`` 行、对占据线性，补零行不进任何求和 ⇒ 前缀
    写回与"整块写回"逐位同值。
    """
    coefficients = np.asarray(coefficients, dtype=np.complex128)
    capacity = int(session.nband)
    if coefficients.ndim != 2 or coefficients.shape[0] > capacity:
        raise ValueError(
            f"通道本征矢形状 {coefficients.shape} 放不进驻留 wfc 容量 {capacity} 行："
            "stress_state['wfc'] 必须与当前 session 的带数容量自洽"
        )
    rows = np.zeros((capacity, coefficients.shape[1]), dtype=np.complex128)
    rows[: coefficients.shape[0]] = coefficients
    session.push_wfc(int(ik), rows)


def _channel_k_terms(
    session, wfc_by_channel, channels, kweights, angular_by_species
) -> tuple[np.ndarray, np.ndarray]:
    """自旋逐通道的 ① 动能 + ⑤ KB 非局域项（每通道每 k 写回该通道本征矢后调同一对核）。

    核只消费 ``wfc(ik)`` 的 ``occupied.size`` 行、且对占据**线性**，故两通道**分别**调核再相加
    与"拼接占据带一次调核"逐位同值（力的拼接是为了单次 ``context_forces``，应力无此约束——
    也避免为读应力去扩容 ``wfc(ik)`` 的驻留容量）。写回走 :func:`push_band_prefix`（补零到驻留
    容量），因为收敛后驻留容量可能已是 ``2·nband``。
    """
    if wfc_by_channel is None:
        raise ValueError(
            "nspin=2 的应力需要 stress_state['wfc']（[ispin][ik] 逐通道本征矢）："
            "动能/KB 项从驻留 wfc 读球内系数，而驻留槽一次只放一个通道"
        )
    angular = [np.asarray(angular_by_species[0], dtype=np.int32)]
    kinetic = np.zeros((3, 3))
    nonlocal_kb = np.zeros((3, 3))
    for channel, occupations in zip(wfc_by_channel, channels):
        for ik, occupation in enumerate(occupations):
            occupied = np.asarray(occupation, dtype=np.float64)
            if occupied.size == 0:
                continue
            push_band_prefix(session, ik, channel[ik])
            weight = float(kweights[ik])
            status, stress_6 = session.stress_kinetic(int(ik), occupied)
            _require_status(status, "stress_kinetic")
            kinetic += weight * voigt_to_matrix(stress_6)
            status, stress_6 = session.stress_nonlocal(
                int(ik), occupied, angular, _kb_overlap(session, int(ik), occupied.size)
            )
            _require_status(status, "stress_nonlocal")
            nonlocal_kb += weight * voigt_to_matrix(stress_6)
    return kinetic, nonlocal_kb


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


def _vxc_in_g(session, rho_core_grid) -> np.ndarray:
    """纯 ``v_xc(G)``（密度行序）：``ρ_total = ρ_val + ρ_core`` 的 PZ 势一次 FFT（NLCC 自变量）。

    两条加数都必须是 **C-order 全网格**：``rho_grid()`` 是 density slab 布局行序，用
    :func:`~adm.session._layout.gather_rows` 读成 C-order（``scatter_rows`` 是 C-order→slab 写向，
    只在行映射恰为对合〔立方格〕时数值相同——非立方网格会错位）；``rho_core_grid`` 由调用方按
    C-order 给。
    """
    session = _backend(session)
    real_rows = density_rows(session)
    total = gather_rows(np.asarray(session.rho_grid()), real_rows) + np.asarray(
        rho_core_grid, dtype=np.float64
    )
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
    ``S_κ``（该物种原子子集的单位权重结构因子）/``V_loc,κ``/``ρ_c,κ``/``positions_κ``/``Z_κ`` 各写
    自己那一槽；``D_κ``（E 组 coupling）三轨零装填（应力核直接消费驻留逐物种耦合块
    ``kb_c_block(kappa)``；25e-2b GPU 扩展）。
    共用的 ``G``/``|G|²``/``v_xc(G)``/Ewald 六表与单物种同一填法。
    逐物种调核的循环在 :mod:`adm.session._stress_species`。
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
        if rho_core_grid is None:
            raise ValueError("use_nlcc=True 需要 caller-owned rho_core_grid（实空间 C-order 芯密度）")
        if pseudopotential.get("nlcc") is None:
            raise ValueError("赝势没有 PP_NLCC 段：不能开 NLCC 应力项")
        session.push_stress_core_radial(np.asarray(pseudopotential["nlcc"], dtype=np.float64), 0)
        if face is None:
            session.push_stress_vxc_g(_vxc_in_g(session, rho_core_grid))
        else:
            face.fill_vxc_g(rho_core_grid)


def _kb_overlap(session, ik: int, occupied: int):
    """``becp = c^T·conj(P)``（即 ``P†c`` 的 (band,projector) 形，⟨β_a|ψ_n⟩；``(nb_occ, kb_rank)``，**全局量**；threads 轨本 rank 即全局）。

    GPU 轨（25e-2d 能力分支）返回 ``None``：设备核已从驻留 ``wfc``/``kb_p`` 自供 becp
    （:meth:`GpuSession.stress_nonlocal`），驱动不再做 G 规模 host matmul/快照。
    threads/MPI 的 C++ 核不自算 becp，本段是它们唯一来源（逐位不变）。
    """
    session = _backend(session)
    if _stress_device_face(session) is not None:
        return None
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
    radius, weights = _radial_grids(session, 0)
    core = core_radial_tables(
        radius, weights, np.asarray(session.stress_core_radial(), dtype=np.float64),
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

    GPU 轨（25e-2d 能力分支）：能量标量传 ``None``（设备核内部重算 E_H / E_xc / E_rec），
    不再调用 G 规模 host ``_ewald_reciprocal_energy``；threads/MPI 逐位不变。
    """
    session = _backend(session)
    device = _stress_device_face(session) is not None
    terms = {}
    for name, key in (("hartree", "hartree"), ("xc", "xc")):
        energy = None if device else float(energies[key])
        status, stress_6 = getattr(session, f"stress_{name}")(energy)
        _require_status(status, f"stress_{name}")
        terms[name] = voigt_to_matrix(stress_6)
    status, stress_6 = session.stress_ewald(
        None if device else _ewald_reciprocal_energy(ewald),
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
    stress_state=None, strategy: str = "canonical",
) -> np.ndarray:
    """七项解析应力的**生产入口**：返回 ``(3, 3)`` 总装（Hartree/Bohr³，拉伸正）。

    三轨同一份 Python 编排（F-SEAM）：k 循环、k 权重、七项求和都在本模块，后端只提供七个热点
    原语（threads = ``context_stress_*`` 绑定、MPI = 同七个 op 的 RPC、GPU = device 核
    :mod:`adm.scf.stress_gpu`）。
    逐项诊断用 :func:`stress_terms`（返回 :class:`~adm.scf.stress_analytic.StressAnalytic`）。

    物理范围：``nspin ∈ {1, 2}`` × ``xc ∈ {lda_pz, pbe}`` × NCPP × 任意物种数。**自旋 / GGA**
    必须给 ``stress_state``（收敛态的 per-channel 取数面，见 :func:`stress_terms`）；缺省
    （``None``）即 ``nspin=1`` / LDA 既有路径，逐位不变。

    ``strategy``：``"canonical"``（缺省，全局倒空间整套解析应力，逐位不变）或 ``"box"``
    （ADR-0077 加速策略，C21 CPU box 应力：局域 vloc/NLCC 用盒 gather 近似 ρ(G)/v_xc(G) 场，
    其余全局项原样；限 threads 轨 + 正交胞 + Γ 点 + ``nspin=1``/``lda_pz``/单物种 v1，前置
    ``allocate_boxes`` + ``init_box_cache`` + ``init_box_spectral``）。box 策略是近似求积
    （容差门，非机器精度）；非 Γ/非正交胞/多物种/自旋/GGA/MPI/GPU 显式报错并指路 canonical。
    未知策略值抛 ``ValueError``。

    前置：``setup`` + 各 ``allocate_*`` + ``allocate_stress`` + :func:`init_stress_staging`
    （参数语义与 :func:`stress_terms` 逐项相同）。

    Raises
        RuntimeError: 未 ``allocate_stress``（staging 未预分配）或任一内核返回非 OK。
        ValueError: 物种数与 ``allocate_stress`` 的逐物种槽数不符，或 ``stress_state`` 缺字段，
            或 ``strategy`` 非法。
    """
    _guard_vxc(session, "calc_stress", spin_per_channel=_stress_spin_channels(stress_state))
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
        stress_state=stress_state,
        strategy=strategy,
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
    stress_state=None, strategy: str = "canonical",
) -> StressAnalytic:
    """七项应力总装（Hartree/Bohr³，``σ = +(1/Ω)∂E/∂ε``，拉伸正）。

    Args
        session: 已 ``allocate_stress`` + :func:`init_stress_staging` 的 session（还须
            ``allocate_eigensolve``/``allocate_kb``/``allocate_forces`` 与三势组：XC 项读
            ``vxc_grid()``、Hartree/局域/NLCC 读 ``rho_g()``）。
        occupations: 逐 k 占据数 ``f_nk``（**未**乘 k 权重；带数 ≤ nband，取 evals 升序前缀）。
            ``nspin=2`` 时是 ``[ispin][ik]`` 嵌套（:func:`adm.session.calc_occupation` 的自旋返回形）。
        kweights: 逐 k 权重（无量纲；与 ``reference["kpoints"]["weights"]`` 同源）。
        energies: 三个全局能量标量（Hartree）——``hartree``=E_H、``xc``=E_xc、``vloc``=E_loc
            （生产侧取 ``reference["energy_terms"]`` 的同名键，同一 ρ 场）；NLCC 的 ``nlcc``=E_cc
            可选，缺省由 :func:`_nlcc_energy` 从 staging 算。**多物种**纪律：``vloc`` 只有单物种
            分支消费——逐物种的 ``E_loc,κ`` 由 :mod:`adm.session._stress_species` 从 staging 重算
            （喂总 ``E_loc`` 会让 G=0 对角放大 ``nspecies`` 倍）。GPU 轨（25e-2d 能力分支）的能量
            标量改由设备核内部重算（``None`` 传入）：本 dict 的标量值在那里不消费（同 ρ 场同源）。
        angular_by_species: ``list[int32]``，**逐物种**每投影子的角动量 ``l``；行序须等于该轨
            通道序（threads 轨 = ``init_pwproj_tables`` 从 mapping 显式下行的 F 组通道表）。
            单元素 = 单物种（既有路径逐位不变）；多元素 ⇒ ④⑤⑦ 逐物种调核累加。
        ewald: :func:`adm.scf.stress_analytic.ewald_reference` 的返回（与 staging 同源）。
        use_nlcc: 是否算 ⑦（实验性）；须 staging 已填 ``v_xc(G)``/``ρ_c,κ(r)``。
        stress_state: **自旋 / GGA 的取数面**（``adm.session.reference_scf`` 的 ``stress_fields``
            形 dict）：``nspin`` / ``xc`` / ``rho_grid`` / ``rho_spin_grid`` / ``vxc_spin`` /
            ``wfc`` / ``grid_g_cart`` / ``grid_shape``。给出即走自旋/GGA 装配——③ 由
            :func:`spin_xc_term`（per-channel 对角 + GGA 通量）替换、``nspin=2`` 的 ①⑤ 逐通道
            调核；其余各项与单通道同一批原语。``None`` = 既有 LDA 单通道路径（逐位不变）。
        strategy: 应力策略枚举 ``"canonical"``（缺省，逐位不变）或 ``"box"``（C21 CPU box
            应力 part1-only 纯场注入；限 threads + 正交胞 + Γ + ``nspin=1``/``lda_pz``/单物种）。

    Returns
        :class:`~adm.scf.stress_analytic.StressAnalytic`（七项 ``(3, 3)`` + ``total`` + ``voigt``）。

    Raises
        RuntimeError: 任一内核返回非 OK（形状/数值守卫）。
        ValueError: 物种数与 ``allocate_stress`` 的逐物种槽数不符（见
            :func:`adm.session._stress_species.species_stress_terms`），或 ``stress_state`` 缺字段，
            或 ``strategy`` 非法。
        NotImplementedError: 多物种但后端没有逐物种原语面（GPU/MPI 轨归后续卡），或 box 策略
            在 GPU/MPI 轨（指路 canonical）。
    """
    _guard_vxc(session, "calc_stress", spin_per_channel=_stress_spin_channels(stress_state))
    session = _backend(session)
    if strategy != "canonical":
        from ._stress_box import stress_terms_dispatch  # noqa: PLC0415

        return stress_terms_dispatch(session, strategy, occupations, kweights, energies,
                                     angular_by_species, ewald=ewald, use_nlcc=use_nlcc,
                                     stress_state=stress_state)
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
            stress_state=stress_state,
        )
    volume = float(session.volume)
    angular = [np.asarray(angular_by_species[0], dtype=np.int32)]
    if stress_state is None or int(stress_state.get("nspin", 1)) == 1:
        kinetic, nonlocal_kb = _k_terms(session, occupations, kweights, angular)
    else:
        kinetic, nonlocal_kb = _channel_k_terms(
            session,
            stress_state.get("wfc"),
            _channel_occupations(occupations, 2),
            kweights,
            angular,
        )
    terms = _global_terms(session, energies, ewald)
    device = _stress_device_face(session) is not None
    if stress_state is not None:
        terms["xc"] = spin_xc_term(session, energies, stress_state)
    status, stress_6 = session.stress_local(None if device else float(energies["vloc"]))
    _require_status(status, "stress_local")
    terms["local"] = voigt_to_matrix(stress_6)
    terms["nlcc"] = np.zeros((3, 3))
    if use_nlcc:
        if device:
            energy = None
        elif "nlcc" in energies:
            energy = float(energies["nlcc"])
        else:
            energy = float(_nlcc_energy(session))
        status, stress_6 = session.stress_nlcc(energy)
        _require_status(status, "stress_nlcc")
        terms["nlcc"] = voigt_to_matrix(stress_6)
    return StressAnalytic(volume=volume, kinetic=kinetic, nonlocal_kb=nonlocal_kb, **terms)

