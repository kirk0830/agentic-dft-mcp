"""应力七分项的**多物种**驱动层（threads 轨）：逐物种槽位 staging + 逐物种调核累加。

分工（ADR-0033 决策3「物种循环在驱动层」、ADR-0042 D7）：

- **C++ 分项核零改**：``context_stress_local`` / ``context_stress_nlcc`` /
  ``context_stress_nonlocal`` 只消费**单物种**输入（各自带一个 ``kappa`` 槽位选择），
  本模块把它们的调用次数从 1 提到 ``nspecies``，并把结果按 ``(3, 3)`` 相加。
- **为什么逐物种调核再相加是对的**（与 :mod:`adm.scf.stress_multispecies` 同一论证）：
  三项对逐物种势**线性**——④ 局域 ``E_loc = 4πΣ_G Re[ρ*·Σ_κ S_κ·F_κ]``、⑦ NLCC
  ``E_cc = 4πΣ_G Re[V_xc*·Σ_κ S_κ·R_κ]``、⑤ KB ``E_nl = (1/Ω)Σ_κ Σ_n f_nk·becp_κ†C_κ becp_κ``。
  其余四项（动能/Hartree/XC/Ewald）只依赖**总密度**或**逐原子电荷**，天然多物种安全，
  仍由 :func:`adm.session._stress.stress_terms` 的单物种分支算一次。
- **G=0 对角陷阱**（BL-stress-multispecies 调研风险 2）：局域项的对角 ``−δ·E_loc/Ω`` 必须用
  **该物种自己的** ``E_loc,κ``（含 ``α_Z,κ`` 有限分量）。把总 ``E_loc`` 传进每个物种的核会让
  对角被放大 ``nspecies`` 倍 ⇒ :func:`_local_energies` 从驻留 staging 逐物种重算，**不**用
  ``energies["vloc"]``。
- **NLCC 无芯物种跳过**：无 ``PP_NLCC`` 段的物种其 ``stress_core_radial(kappa)`` 槽留全 0
  （staging 契约），驱动层按"全 0 表 = 无芯"跳过该项（贡献 0，不报错）。
- **KB 列序**：``kb_p(ik)`` 是**物种-major** 块对角；耦合块 ``D_κ``（25f-4 起 threads / 25e-1b
  、25e-2b 起 GPU 消费驻留块 ``kb_c_block(kappa)``；E 组 ``stress_kb_coupling(kappa)``
  三轨零装填零读取临时态）同序 ⇒ ``becp_κ = c†P[:, 块]`` 与该物种投影子列序一致。

范围：``nspin ∈ {1, 2}`` × ``xc ∈ {lda_pz, pbe}`` / NCPP / 任意物种数，**threads / GPU / MPI 三轨
同形**（逐物种原语面 ``stress_species_*`` + ``kappa`` 参数：threads 是 C++ 驻留能力，GPU 是 device
逐物种槽位，MPI 是同七个 op 的 RPC）。自旋 / GGA 的取数面由 ``stress_state`` 给（契约同
:func:`adm.session._stress.stress_terms`），③ 走 :func:`spin_xc_term`、``nspin=2`` 的 ①⑤ 走
逐通道变体。
本模块不新造公式：E_loc,κ / E_cc,κ 分别由 :func:`adm.scf.potential.calc_vloc` 与
:func:`adm.scf.stress_analytic.calc_stress_nlcc_core_energy` 从**驻留 staging** 算出（与参考
SCF / 解析参考同一个公开函数）。GPU 轨（25e-2d 能力分支）按 :func:`_stress_device_face`
鸭子判据改走 device 路径：becp 与 E_loc,κ / E_cc,κ 由设备核从驻留场内部重算（传 ``None``），
不再拉 G 规模 host 快照；threads/MPI 的 host 段是 C++ 核唯一来源（逐位不变）。
"""

from __future__ import annotations

import numpy as np

from adm.scf.potential import calc_structure_factor, calc_vloc
from adm.scf.stress_analytic import StressAnalytic, calc_stress_nlcc_core_energy

from ._stress import (
    _channel_occupations,
    _f_group_track,
    _fill_ewald_staging,
    _global_terms,
    _radial_grids,
    _require_status,
    _stress_device_face,
    _vxc_in_g,
    core_radial_tables,
    push_band_prefix,
    spin_xc_term,
    stress_g_cart_rows,
    voigt_to_matrix,
)

__all__ = ["init_species_staging", "species_stress_terms"]


# ------------------------------------------------------------------------------------- 守卫
def _require_species_face(session) -> int:
    """逐物种原语面是否存在（threads 轨有 ``stress_species_*``）；返回 ``nspecies``。"""
    if not hasattr(session, "stress_species_kb_rank"):
        raise NotImplementedError(
            "多物种解析应力的逐物种原语面只实现 threads 轨（stress_species_* + kappa 参数）；"
            "GPU/MPI 轨的多物种应力归 wave-7 后续卡"
        )
    return int(session.stress_nspecies)


def _require_species_count(session, nspecies: int) -> int:
    """物种数必须等于 ``allocate_stress(alpha)`` 定下的逐物种槽数（否则槽位会错位/越界）。"""
    slots = _require_species_face(session)
    if int(nspecies) != slots:
        raise ValueError(
            f"物种数 {int(nspecies)} 与 allocate_stress 的逐物种槽数 {slots} 不一致："
            "prepare_stress 的 nspecies 须等于 prepare_forces 的物种数（逐物种槽位同域）"
        )
    return slots


def _require_index(species_index, natom: int, nspecies: int) -> np.ndarray:
    """``species_index`` 形状/取值/物种分组 + 每个物种至少一个原子（与 18a 参考层同一契约）。

    物种分组（非降序）是本模块独有的一条：``_species_columns`` 用 ``rank_κ`` 的前缀和切
    ``kb_p(ik)`` 的列块，前提是原子按物种号聚簇（``adm.scf.input`` 的首次出现序）。
    """
    index = np.asarray(species_index, dtype=np.int64).ravel()
    if index.shape != (int(natom),):
        raise ValueError(
            f"species_index 形状 {index.shape} 与原子数 {int(natom)} 不符（须为 (natom,)）"
        )
    if index.size and (index.min() < 0 or index.max() >= int(nspecies)):
        raise ValueError(
            f"species_index 取值必须落在 [0, {int(nspecies)})，收到 "
            f"[{int(index.min())}, {int(index.max())}]"
        )
    empty = [kappa for kappa in range(int(nspecies)) if not np.any(index == kappa)]
    if empty:
        raise ValueError(
            f"物种 {empty} 没有原子：pseudopotentials 须按原子首次出现序给，每个物种至少一个原子"
        )
    if index.size > 1 and not np.all(np.diff(index) >= 0):
        raise ValueError(
            "species_index 必须按物种分组（非降序）：kb_p(ik) 的逐物种列块是物种-major 前缀和，"
            "交错排列会让列块与 D_κ 错配（逐物种分解静默算错）。物种号由 adm.scf.input 的"
            "首次出现序派生，禁手写"
        )
    return index


def _require_tables(session, kappa: int, pseudopotential) -> int:
    """校验该物种的 UPF 表与 staging 槽定尺一致；返回该物种的 KB 列秩 ``rank_κ``。

    threads / MPI / GPU（25e-2b）三轨都从 pwproj F 组取计数（``pwproj_grid_radius`` 视图长 /
    ``pwproj_angular_momenta`` 客户端缓存或属性长，对应 C++ ``pwproj_radial_size`` /
    ``pwproj_channel_count``；D 组径向零读）。
    """
    mesh = int(np.asarray(pseudopotential["mesh"]["r"]).size)
    projectors = len(pseudopotential["nonlocal"]["beta"])
    if _f_group_track(session):
        radial_slot = int(np.asarray(session.pwproj_grid_radius(int(kappa))).size)
        projector_slot = int(np.asarray(session.pwproj_angular_momenta(int(kappa))).size)
        source = "pwproj F 组（allocate_pwproj / init_pwproj_tables）"
    else:
        radial_slot = int(session.stress_species_radial_size(int(kappa)))
        projector_slot = int(session.stress_species_projector_count(int(kappa)))
        source = "staging 槽"
    if mesh != radial_slot:
        raise ValueError(
            f"物种 {kappa} 的径向网格 {mesh} 点与 {source} {radial_slot} 点不一致："
            "pseudopotentials 的物种序须与 prepare_forces 的 angular_by_species/radial_sizes 同序"
        )
    if projectors != projector_slot:
        raise ValueError(
            f"物种 {kappa} 的投影子数 {projectors} 与 {source} {projector_slot} 不一致："
            "物种序须与 prepare_forces 的 angular_by_species 同序"
        )
    return int(session.stress_species_kb_rank(int(kappa)))


def _require_rank(session, kappa: int, atoms: int, pseudopotential, rank: int) -> None:
    """``rank_κ`` 必须等于 ``atoms_κ · Σ_l channel_l·(2l+1)``（物种序错位的第一症状）。"""
    momenta = [int(beta["angular_momentum"]) for beta in pseudopotential["nonlocal"]["beta"]]
    width = int(sum(2 * moment + 1 for moment in momenta))
    if int(rank) != int(atoms) * width:
        raise ValueError(
            f"物种 {kappa} 的 KB 列秩 {int(rank)} != 原子数 {int(atoms)} × 每原子列数 {width}："
            "pseudopotentials 的物种序或原子集合与 prepare_forces/allocate_kb 不一致"
        )


# ------------------------------------------------------------------------------------- staging
def _fill_species_tables(
    session, pseudopotentials, index: np.ndarray, positions: np.ndarray, g_cart: np.ndarray
) -> None:
    """逐物种槽位：``S_κ``/``V_loc,κ``/``positions_κ``/``Z_κ``/``D_κ``（各写自己那一槽）。

    ``D_κ`` 槽 = E 组 coupling **零装填临时态**（25f-4 / 25e-1b / 25e-2b）：三轨都零装填
    （应力核直接消费驻留逐物种耦合块 ``kb_c_block(kappa)``）；槽定义删除归 25e-3。
    """
    f_group = _f_group_track(session)
    couplings = None if f_group else np.asarray(session.kb_c(), dtype=np.float64)
    offset = 0
    for kappa, pseudopotential in enumerate(pseudopotentials):
        subset = positions[index == kappa]
        rank = _require_tables(session, kappa, pseudopotential)
        _require_rank(session, kappa, subset.shape[0], pseudopotential, rank)
        session.push_stress_structure_factor(calc_structure_factor(g_cart, subset), kappa)
        session.push_stress_local_radial(
            np.asarray(pseudopotential["local"], dtype=np.float64), kappa
        )
        session.push_stress_positions(kappa, subset)
        session.push_stress_valence_charge(
            kappa, float(pseudopotential["header"]["z_valence"])
        )
        if couplings is not None:
            session.push_stress_kb_coupling(
                kappa, couplings[offset: offset + rank, offset: offset + rank].reshape(-1)
            )
        offset += rank
    if f_group:
        if offset != int(session.kb_rank):
            raise ValueError(
                f"逐物种 KB 列秩之和 {offset} != kb_rank {int(session.kb_rank)}："
                "allocate_kb 的 flat angular 与物种表不同源"
            )
    elif offset != couplings.shape[0]:
        raise ValueError(
            f"逐物种 KB 列秩之和 {offset} != kb_c() 的秩 {couplings.shape[0]}："
            "allocate_kb 的 flat angular 与物种表不同源"
        )


def _fill_core_staging(session, pseudopotentials, rho_core_grid) -> None:
    """逐物种 NLCC 芯密度槽 + 共用 ``v_xc(G)``；无芯物种的槽留全 0（驱动层据此跳过）。"""
    if rho_core_grid is None:
        raise ValueError("use_nlcc=True 需要 caller-owned rho_core_grid（实空间 C-order 芯密度）")
    if not any(pseudopotential["nlcc"] is not None for pseudopotential in pseudopotentials):
        raise ValueError("赝势都没有 PP_NLCC 段：不能开 NLCC 应力项")
    for kappa, pseudopotential in enumerate(pseudopotentials):
        if pseudopotential["nlcc"] is None:
            continue
        session.push_stress_core_radial(
            np.asarray(pseudopotential["nlcc"], dtype=np.float64), kappa
        )
    face = _stress_device_face(session)
    if face is None:
        session.push_stress_vxc_g(_vxc_in_g(session, rho_core_grid))
    else:
        # GPU 轨（25e-2d 能力分支）：v_xc(G) 在 device 上由驻留 rho_grid + 芯密度 cuFFT 得，
        # 不经 host `_vxc_in_g`（零 host 铺回/FFT）。
        face.fill_vxc_g(rho_core_grid)


def init_species_staging(
    session,
    pseudopotentials,
    species_index,
    positions,
    ewald: dict,
    *,
    use_nlcc: bool = False,
    rho_core_grid=None,
) -> None:
    """多物种 stress staging（须先 ``allocate_stress(alpha, nspecies)``；内容全来自既有数值）。

    Args
        session: 后端实现对象（threads / mpi / gpu 轨同形；facade 请走
            :func:`adm.session._stress.init_stress_staging` 的 ``species_index`` 分派）。
        pseudopotentials: UPF 袋列表，**序即** ``species_index`` 的取值域（原子首次出现序）。
        species_index: ``(natom,)`` 逐原子物种号（``adm.scf.input`` 边界派生，禁手写）。
        positions: ``(natom, 3)`` 全原子笛卡尔坐标（Bohr）。
        ewald: :func:`adm.scf.stress_analytic.ewald_reference` 的返回（六表与单物种同填法）。
        use_nlcc: 是否填 ⑦ 的两组表（``ρ_c,κ(r)`` 逐物种 + 共用 ``v_xc(G)``）。
        rho_core_grid: ``use_nlcc=True`` 必给：实空间 C-order 芯密度 ``(npt,)``（Bohr⁻³）。
    """
    points = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
    slots = _require_species_count(session, len(pseudopotentials))
    index = _require_index(species_index, points.shape[0], slots)
    face = _stress_device_face(session)
    g_cart = stress_g_cart_rows(session)
    if face is None:
        session.push_stress_g_cart(g_cart)
    else:
        face.fill_g_cart()
    session.push_stress_g_squared(np.einsum("gi,gi->g", g_cart, g_cart))
    _fill_ewald_staging(session, ewald)
    _fill_species_tables(session, pseudopotentials, index, points, g_cart)
    if use_nlcc:
        _fill_core_staging(session, pseudopotentials, rho_core_grid)


# -------------------------------------------------------------------------------- 三项求和
def _local_energies(session, g_cart: np.ndarray, rho_g: np.ndarray) -> list[float]:
    """逐物种 ``E_loc,κ = Ω·Re⟨ρ(G), Ṽ_loc,κ(G)·S_κ(G)⟩``（含 ``G = 0`` 的 ``α_Z,κ``）。

    与 ``run_scf`` 的 ``vloc`` 能量同一口径（同 :func:`adm.scf.potential.calc_vloc`、同一批驻留
    行），故 ``Σ_κ E_loc,κ`` 逐位回到 ``energies["vloc"]``——这是"逐物种分解没错位"的判据。

    threads/MPI 轨唯一来源（C++ 核消费 host 标量）；GPU 轨（25e-2d 能力分支）在
    :func:`_sum_local` 直接传 ``None`` 让设备核内部重算，本函数不被其调用。
    """
    volume = float(session.volume)
    energies = []
    for kappa in range(int(session.stress_nspecies)):
        radius, weights = _radial_grids(session, kappa)
        form = calc_vloc(
            g_cart,
            np.asarray(session.stress_structure_factor(kappa), dtype=np.complex128),
            radius,
            weights,
            np.asarray(session.stress_local_radial(kappa), dtype=np.float64),
            volume,
            float(np.asarray(session.stress_valence_charge(kappa), dtype=np.float64).ravel()[0]),
        )
        energies.append(float(volume * np.real(np.sum(np.conj(rho_g) * form))))
    return energies


def _sum_local(session, g_cart: np.ndarray | None, rho_g: np.ndarray | None) -> np.ndarray:
    """④ 逐物种局域项：每物种喂**自己的** ``E_loc,κ`` ⇒ 对角 ``−δ·Σ_κ E_loc,κ/Ω`` 自然涌现。

    GPU 轨（25e-2d 能力分支）：``energy=None`` ⇒ 设备核从驻留 ``rho_g``/``S_κ`` 内部重算
    ``E_loc,κ``（零 G 规模 host ``calc_vloc``/快照）；threads/MPI 仍走 :func:`_local_energies`。
    """
    matrix = np.zeros((3, 3))
    device = _stress_device_face(session) is not None
    energies = (
        [None] * int(session.stress_nspecies)
        if device
        else _local_energies(session, g_cart, rho_g)
    )
    for kappa, energy in enumerate(energies):
        status, stress_6 = session.stress_local(energy, kappa)
        _require_status(status, "stress_local")
        matrix += voigt_to_matrix(stress_6)
    return matrix


def _sum_nlcc(session, g_cart: np.ndarray | None) -> np.ndarray:
    """⑦ 逐物种 NLCC 项；**无芯密度物种（槽全 0）跳过**，贡献 0、不报错。

    GPU 轨（25e-2d 能力分支）：``energy=None`` ⇒ 设备核从驻留 ``vxc_g``/``S_κ`` 内部重算
    ``E_cc,κ``（零 G 规模 host ``calc_stress_nlcc_core_energy``/``stress_vxc_g`` 快照）。
    """
    matrix = np.zeros((3, 3))
    device = _stress_device_face(session) is not None
    if not device:
        vxc_g = np.asarray(session.stress_vxc_g(), dtype=np.complex128)
    for kappa in range(int(session.stress_nspecies)):
        core = np.asarray(session.stress_core_radial(kappa), dtype=np.float64)
        if not np.any(core):
            continue
        if device:
            energy = None
        else:
            radius, weights = _radial_grids(session, kappa)
            tables = core_radial_tables(radius, weights, core)
            energy = calc_stress_nlcc_core_energy(
                g_cart,
                vxc_g,
                np.asarray(session.stress_structure_factor(kappa), dtype=np.complex128),
                tables,
            )
        status, stress_6 = session.stress_nlcc(energy, kappa)
        _require_status(status, "stress_nlcc")
        matrix += voigt_to_matrix(stress_6)
    return matrix


def _species_columns(session, nspecies: int) -> list[slice]:
    """``kb_p(ik)`` 的逐物种列块（物种-major 块对角的前缀和 ⇒ 与 ``D_κ`` 块同序）。"""
    ranks = [int(session.stress_species_kb_rank(kappa)) for kappa in range(int(nspecies))]
    offsets = np.concatenate(([0], np.cumsum(ranks)))
    return [slice(int(offsets[kappa]), int(offsets[kappa + 1])) for kappa in range(int(nspecies))]


def _species_k_terms(session, occupations, kweights, angular_by_species) -> tuple[np.ndarray, np.ndarray]:
    """逐 k 两项：动能算**一次**，KB 非局域逐物种调核（``becp_κ`` 取该物种列块）。

    GPU 轨（25e-2d 能力分支）：``overlap=None``（设备核从驻留 ``wfc``/``kb_p`` 自供 becp）⇒
    不再拉 ``wfc``/``kb_p`` host 快照、零 G 规模 host matmul；threads/MPI 逐位不变。
    """
    kinetic = np.zeros((3, 3))
    nonlocal_kb = np.zeros((3, 3))
    device = _stress_device_face(session) is not None
    columns = None if device else _species_columns(session, len(angular_by_species))
    for ik, occupation in enumerate(occupations):
        occupied = np.asarray(occupation, dtype=np.float64)
        weight = float(kweights[ik])
        status, stress_6 = session.stress_kinetic(ik, occupied)
        _require_status(status, "stress_kinetic")
        kinetic += weight * voigt_to_matrix(stress_6)
        if not device:
            coefficients = np.asarray(session.wfc(ik), dtype=np.complex128)[: occupied.size]
            projectors = np.asarray(session.kb_p(ik), dtype=np.complex128)
        for kappa, angular in enumerate(angular_by_species):
            overlap = None if device else coefficients @ np.conj(projectors[:, columns[kappa]])
            status, stress_6 = session.stress_nonlocal(
                ik, occupied, [np.asarray(angular, dtype=np.int32)], overlap, kappa
            )
            _require_status(status, "stress_nonlocal")
            nonlocal_kb += weight * voigt_to_matrix(stress_6)
    return kinetic, nonlocal_kb


def _species_channel_k_terms(
    session, stress_state, occupations, kweights, angular_by_species
) -> tuple[np.ndarray, np.ndarray]:
    """自旋（``nspin=2``）时 ①⑤ 的逐通道变体：每通道每 k 写回该通道本征矢后逐物种调核。

    与 :func:`_species_k_terms` 的差别只有"本征矢从 ``stress_state['wfc']`` 逐通道写回驻留槽"
    （核只读 ``wfc(ik)`` 前 ``occupied.size`` 行且对占据线性，故两通道分别调核再相加 ≡ 拼接后
    一次调核）。能源项无自旋轴，⑥ 等全局项不分通道。
    """
    wfc_by_channel = stress_state.get("wfc")
    if wfc_by_channel is None:
        raise ValueError(
            "nspin=2 的应力需要 stress_state['wfc']（[ispin][ik] 逐通道本征矢）"
        )
    channels = _channel_occupations(occupations, 2)
    kinetic = np.zeros((3, 3))
    nonlocal_kb = np.zeros((3, 3))
    device = _stress_device_face(session) is not None
    columns = None if device else _species_columns(session, len(angular_by_species))
    for channel, occupations_of_channel in zip(wfc_by_channel, channels):
        for ik, occupation in enumerate(occupations_of_channel):
            occupied = np.asarray(occupation, dtype=np.float64)
            if occupied.size == 0:
                continue
            push_band_prefix(session, ik, channel[ik])
            weight = float(kweights[ik])
            status, stress_6 = session.stress_kinetic(int(ik), occupied)
            _require_status(status, "stress_kinetic")
            kinetic += weight * voigt_to_matrix(stress_6)
            if not device:
                coefficients = np.asarray(session.wfc(int(ik)), dtype=np.complex128)[
                    : occupied.size
                ]
                projectors = np.asarray(session.kb_p(int(ik)), dtype=np.complex128)
            for kappa, angular in enumerate(angular_by_species):
                overlap = None if device else coefficients @ np.conj(projectors[:, columns[kappa]])
                status, stress_6 = session.stress_nonlocal(
                    int(ik), occupied, [np.asarray(angular, dtype=np.int32)], overlap, kappa
                )
                _require_status(status, "stress_nonlocal")
                nonlocal_kb += weight * voigt_to_matrix(stress_6)
    return kinetic, nonlocal_kb


# ----------------------------------------------------------------------------------- 总装入口
def species_stress_terms(
    session,
    occupations,
    kweights,
    energies: dict,
    angular_by_species,
    *,
    ewald: dict,
    use_nlcc: bool = False,
    stress_state=None,
) -> StressAnalytic:
    """多物种七项总装（Hartree/Bohr³）：④⑤⑦ 逐物种累加，①②③⑥ 与单物种同一份调用。

    Args
        session: 后端实现对象（已 ``allocate_stress`` + :func:`init_species_staging`；三轨同形）。
        occupations: 逐 k 占据数 ``f_nk``（未乘 k 权重）；``nspin=2`` 时是 ``[ispin][ik]`` 嵌套。
        kweights: 逐 k 权重。
        energies: 全局能量标量（Hartree）；本分支只用 ``hartree``/``xc``——局域项的
            ``−δ·E_loc,κ/Ω`` 由 :func:`_local_energies` 逐物种从 staging 重算（G=0 陷阱）。
        angular_by_species: ``list[int32]``，**逐物种**投影子角动量（序 = 物种袋序）。
        ewald: :func:`adm.scf.stress_analytic.ewald_reference` 的返回。
        use_nlcc: 是否算 ⑦（无芯物种自动跳过）。
        stress_state: 自旋 / GGA 的取数面（契约同 :func:`adm.session._stress.stress_terms`）：
            给出即 ③ 走 :func:`spin_xc_term`、``nspin=2`` 的 ①⑤ 走逐通道变体。

    Raises
        NotImplementedError: 后端没有逐物种原语面（GPU/MPI 轨）。
        ValueError: 物种数与 ``allocate_stress`` 的逐物种槽数不符。
        RuntimeError: 任一内核返回非 OK。
    """
    _require_species_count(session, len(angular_by_species))
    volume = float(session.volume)
    device = _stress_device_face(session) is not None
    if device:
        g_cart = rho_g = None
    else:
        g_cart = np.asarray(session.stress_g_cart(), dtype=np.float64).reshape(-1, 3)
        rho_g = np.asarray(session.rho_g(), dtype=np.complex128)
    if stress_state is None:
        kinetic, nonlocal_kb = _species_k_terms(
            session, occupations, kweights, angular_by_species
        )
    else:
        kinetic, nonlocal_kb = _species_channel_k_terms(
            session, stress_state, occupations, kweights, angular_by_species
        )
    terms = _global_terms(session, energies, ewald)
    if stress_state is not None:
        terms["xc"] = spin_xc_term(session, energies, stress_state)
    terms["local"] = _sum_local(session, g_cart, rho_g)
    terms["nlcc"] = _sum_nlcc(session, g_cart) if use_nlcc else np.zeros((3, 3))
    return StressAnalytic(volume=volume, kinetic=kinetic, nonlocal_kb=nonlocal_kb, **terms)
