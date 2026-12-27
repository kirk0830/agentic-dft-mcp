"""非热点归约：k 求和密度、占据数、能量装配、残差/收敛/混合（ADR-0039 T5a）。

返回值一律是**小量或 caller-owned numpy**（标量 / dict / 调用方自备的累加缓冲），禁 ng×ng 生产
矩阵。能量/收敛/混合公式的唯一实现在 ``adm.scf.driver`` 的私函数里（无 public 等价），故本模块
**只读 import** 它们 + 零拷适配器：从驻留视图取 numpy 直接喂，不改 privates 一字，公式逐位同源
（F-SEAM：``driver``/``run`` 是冻结 oracle，**数值语义**一字不改（改名波次 R1 只改名字，
ADR-0024 增补），禁改不禁只读 import）〔部分豁免 by ADR-0083 D11，2026-12-25：本征收敛行为
故意变更（残差判据＋adaptive ethr），vs-HEAD 逐位不变量废〕。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from adm.scf import mixing as mixing_kernel
from adm.scf.occupation import calc_occ_fermi_entropy
from adm.scf.potential import calc_exc_vxc_lda_pz
from adm.scf.driver._convergence import _calc_drho, _check_convergence, _mix_density
from adm.scf.driver._eigensolve import EigensolverStrategy
from adm.scf.driver._energy import (
    _calc_band_energy,
    _calc_energy_terms,
    _calc_kinetic_energy,
    _calc_nonlocal_energy,
)
from adm.scf.driver._occupation import _calc_occupation
from adm.scf.residual_energy import (
    calc_density_residual_energy as _shared_density_residual_energy,
)

from ._kb_blocks import kb_c_block_layout
from ._layout import density_g_rows, density_rows, gather_rows, mesh_point_count, scatter_rows
from ._staging import _g_cart_grid
from ._stress import _note_spin_mode

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

    from ._facade import Session


def _nested(values) -> bool:
    """逐 k 容器是否带自旋轴（``[ispin][ik]``）：首元素是序列而非数组，即自旋嵌套。"""
    if not values:
        return False
    first = values[0]
    return isinstance(first, (list, tuple))


def _note_spin(session: Session, nspin: int) -> None:
    """观测到自旋（``nspin=2``）编排 → 通知 facade 的 vxc 守卫（impl 无状态槽则静默跳过）。"""
    _note_spin_mode(session, int(nspin))


def accumulate_rho(
    session: Session,
    occupations_by_k: Sequence[NDArray[np.float64]],
    kweights: NDArray[np.float64],
    rho_grid: NDArray[np.float64] | None = None,
    *,
    wfc_by_channel: Sequence[Sequence[NDArray[np.complex128]]] | None = None,
) -> NDArray[np.float64]:
    """``ρ(r) = Σ_k w_k Σ_n f_nk|ψ_nk(r)|²``，累加进 caller-owned 全网格（C-order）。

    物理量：**实空间**价密度 ρ(r)，单位 Bohr⁻³（``Σ_k w_k Σ_n f_nk = N_e`` 时
    ``Ω/npt·Σρ = N_e``）。返回 shape ``(npt,)`` float64 C-order 全网格（npt 见
    :class:`adm.session.Session` 的记号约定），**不写回**驻留视图——驻留 ``rho_grid()``
    是 C++ 布局行序且每 k 被覆盖写，故不能当累加器。

    ``occupations_by_k`` 逐个 k 给一维占据（已含自旋简并、**未**乘 ``w_k``，长度 ≤ ``nband``）；
    单 k 密度由 ``rho_from_wfc`` 求（**覆盖写**驻留 ``rho_grid()``），故每 k 取视图经布局桥
    ``gather_rows`` 到 C-order 再乘 ``w_k`` 累加。``rho_grid`` 缺省时新建零缓冲（调用方持有返回值），
    给定则就地累加。

    ``wfc`` 操作数传 ``None``：按 M2c RHO_FROM_WFC 的 None 哨兵口径由实现自己取驻留 ``wfc(ik)``
    前 ``occupation.size`` 行（threads 轨即原切片，逐位同源；MPI 轨零跨界）。

    **自旋**（``nspin=2``）：``occupations_by_k`` 是 ``[ispin][ik]`` 嵌套（:func:`calc_occupation`
    的自旋返回形），``wfc_by_channel[ispin][ik]`` 给各通道上一代本征矢；每通道逐 k 以 **borrowed
    操作数**调 ``rho_from_wfc(ik, wfc[:nb_occ], occupation)`` 求单 k 密度（**不** ``push_wfc``，
    驻留 ``wfc(ik)`` front 不被修改），返 ``(npt, nspin)`` 通道末轴密度（``nspin=1`` 的单通道路径
    逐位不变）。
    """
    real_rows = density_rows(session)
    npt = mesh_point_count(session)
    if _nested(occupations_by_k):
        if wfc_by_channel is None:
            raise ValueError(
                "accumulate_rho: 自旋占据（[ispin][ik]）需要 wfc_by_channel=[[wfc(ik)] per ispin]"
            )
        nspin = len(occupations_by_k)
        _note_spin(session, nspin)
        total_density = (
            np.zeros((npt, nspin)) if rho_grid is None else rho_grid
        )
        for ispin in range(nspin):
            channel_wfc = wfc_by_channel[ispin]
            for ik in range(int(session.nk)):
                coefficients = np.asarray(channel_wfc[ik], dtype=np.complex128)
                occupation = np.asarray(occupations_by_k[ispin][ik], dtype=np.float64)
                session.rho_from_wfc(
                    ik, np.ascontiguousarray(coefficients[: occupation.size]), occupation
                )
                contribution = gather_rows(np.asarray(session.rho_grid()), real_rows)
                total_density[:, ispin] += float(kweights[ik]) * contribution
        return total_density
    total_density = np.zeros(npt) if rho_grid is None else rho_grid
    for ik in range(int(session.nk)):
        occupation = np.asarray(occupations_by_k[ik], dtype=np.float64)
        session.rho_from_wfc(ik, None, occupation)
        contribution = gather_rows(np.asarray(session.rho_grid()), real_rows)
        total_density += float(kweights[ik]) * contribution
    return total_density


def calc_occupation(
    session: Session,
    kweights: NDArray[np.float64],
    n_electrons: float,
    sigma: float,
    evals_by_k: Sequence[NDArray[np.float64]] | None = None,
    method: str = "fermi-dirac",
    *,
    nspin: int = 1,
) -> tuple[list[NDArray[np.float64]], list[int], float | None, float]:
    """占据数 / 每 k 带数 / Fermi 能 / 电子熵，复用 ``driver._occupation._calc_occupation``。

    物理量：``f_nk``（无量纲，**已含自旋简并** ``degeneracy=2/nspin``，``nspin=1``）与 ``ε_nk``
    （Hartree）的 Fermi-Dirac/Gaussian 占据；``μ``（Hartree，跨全部 k **统一**求根：晶体只有一个
    电子库）；电子熵 ``S``（自然对数单位，无量纲；Mermin 自由能 ``F = E − σS``，``σ = k_BT``
    Hartree）。``σ = 0`` 固定整数占据（返 ``fermi_energy=None``、``entropy=0``），``σ > 0`` 走注入的
    :func:`adm.scf.occupation.calc_occ_fermi_entropy`（分数占据 + 唯一 μ）。

    返回 ``(occupation, number_of_bands, fermi_energy, entropy)``：``occupation`` 逐 k 一维、
    shape ``(nbands,)``、**未**乘 ``w_k``（容量为谱容量）；``number_of_bands`` 逐 k 占据带数
    （计算带能/能量项用）；故 ``Σ_k w_k Σ_n occ = n_electrons`` 是求根约束本身（精确到 brentq 容差，
    非折半近似）。``evals_by_k`` 缺省从驻留 ``evals(ik)`` 取（shape ``(nband,)``）；显式传入时可为
    caller-owned 小数组（长度可短于 ``nband``）。本函数**不写**任何驻留视图。

    ``nspin=2``：``evals_by_k`` 是 ``[ispin][ik]`` 嵌套（或 ``(nspin, nk, nbands)`` 规整张量），
    占据/带数同样按通道嵌套返回。共享费米能级由 ``_calc_occupation`` 在规整张量上一次求根。
    """
    _note_spin(session, int(nspin))
    if evals_by_k is None:
        if int(nspin) == 1:
            spectra = [session.evals(ik) for ik in range(int(session.nk))]
        else:
            spectra = [
                [session.evals(ik) for ik in range(int(session.nk))]
                for _ in range(int(nspin))
            ]
    else:
        spectra = list(evals_by_k)
    occupation, number_of_bands, fermi_energy, entropy = _calc_occupation(
        spectra,
        float(n_electrons),
        int(np.ceil(float(n_electrons) / 2.0)),
        float(sigma),
        method,
        kweights,
        calc_occ_fermi_entropy,
        int(nspin),
    )
    return occupation, number_of_bands, fermi_energy, float(entropy)


def _block_nonlocal_energy(
    session: Session,
    blocks: Sequence[NDArray[np.float64]],
    offsets: Sequence[int],
    projectors_by_k: Sequence[NDArray[np.complex128]],
    evecs_all: object,
    occupations_by_k: object,
    counts: object,
    kweights: NDArray[np.float64],
    nspin: int,
) -> float:
    """逐物种块的非局域能：``Σ_κ (1/Ω)·becp_κ† D_κ becp_κ``（复用冻结的 ``_calc_nonlocal_energy``）。

    每块喂 ``(P[:, begin:stop], D_κ)`` 的 MATRIX_FREE 对（25f-4 块契约），跨物种块（恒 0）不物化；
    becp_κ = P_κ†ψ 按块列切片取。数学上与全矩阵一次收缩等价（块内累加序相同，跨块相加序不同）。
    """
    total = 0.0
    for kappa, block in enumerate(blocks):
        begin, stop = int(offsets[kappa]), int(offsets[kappa + 1])
        kb_data = [
            (projector[:, begin:stop], block) for projector in projectors_by_k
        ]
        total += _calc_nonlocal_energy(
            kb_data,
            evecs_all,
            occupations_by_k,
            counts,
            kweights,
            float(session.volume),
            EigensolverStrategy.MATRIX_FREE,
            int(nspin),
        )
    return float(total)


def _band_energies(
    session: Session,
    occupations_by_k: Sequence[NDArray[np.float64]],
    number_of_bands: Sequence[int],
    kweights: NDArray[np.float64],
    *,
    nspin: int = 1,
    evals_by_channel: Sequence[Sequence[NDArray[np.float64]]] | None = None,
    wfc_by_channel: Sequence[Sequence[NDArray[np.complex128]]] | None = None,
) -> tuple[float, float, float]:
    """三项 k-求和能量（动能 / KB 非局域 / 带能），逐位复用 ``run`` 的取用口径。

    ``evecs_all[ik] = wfc(ik).T`` 是免费 F-连续视图（核里按 ``[:, :nband].T`` 取回 ``(nband, ng)``
    的球内系数）；``k_bases`` 只用到 ``kinetic``；KB 数据取驻留 ``kb_p(ik)`` 列块 + 逐物种耦合块
    ``kb_c_block(kappa)``（25f-4 块契约，禁全矩阵重建）。

    自旋（``nspin=2``）时容器按通道嵌套（``wfc_by_channel[ispin][ik]`` / ``evals_by_channel``），
    三项核按 ``Σ_σ`` 遍历通道（占据已含 ``degeneracy=1``）；缺省容器仍取单通道驻留视图。
    ``nspin=1`` 的 ``evals_by_channel`` 同样是 ``[通道][ik]`` 嵌套（单通道：``[evals_all]``）；
    ``None`` ⇒ 逐 k 取驻留 ``evals(ik)``（现行为）。
    """
    nk = int(session.nk)
    k_bases = [{"kinetic": session.kinetic(ik)} for ik in range(nk)]
    blocks, offsets = kb_c_block_layout(session)
    projectors_by_k = [session.kb_p(ik) for ik in range(nk)]
    if int(nspin) == 1:
        evecs_all = [session.wfc(ik).T for ik in range(nk)]
        if evals_by_channel is None:
            evals_all = [session.evals(ik) for ik in range(nk)]
        else:
            if len(evals_by_channel) != 1:
                raise ValueError(
                    "_band_energies: nspin=1 的 evals_by_channel 须是单通道嵌套 [evals_all]"
                )
            evals_all = [np.asarray(values) for values in evals_by_channel[0]]
        counts = [int(value) for value in number_of_bands]
        kinetic = _calc_kinetic_energy(k_bases, evecs_all, occupations_by_k, counts, kweights)
        nonlocal_energy = _block_nonlocal_energy(
            session,
            blocks,
            offsets,
            projectors_by_k,
            evecs_all,
            occupations_by_k,
            counts,
            kweights,
            1,
        )
        band = _calc_band_energy(evals_all, occupations_by_k, counts, kweights)
        return float(kinetic), float(nonlocal_energy), float(band)
    if wfc_by_channel is None or evals_by_channel is None:
        raise ValueError(
            "_band_energies: nspin=2 需要 wfc_by_channel / evals_by_channel（[ispin][ik] 嵌套）"
        )
    evecs_all = [
        [np.asarray(channel[ik]).T for ik in range(nk)] for channel in wfc_by_channel
    ]
    evals_all = [[np.asarray(values) for values in channel] for channel in evals_by_channel]
    counts = [[int(value) for value in channel] for channel in number_of_bands]
    kinetic = _calc_kinetic_energy(
        k_bases, evecs_all, occupations_by_k, counts, kweights, int(nspin)
    )
    nonlocal_energy = _block_nonlocal_energy(
        session,
        blocks,
        offsets,
        projectors_by_k,
        evecs_all,
        occupations_by_k,
        counts,
        kweights,
        int(nspin),
    )
    band = _calc_band_energy(evals_all, occupations_by_k, counts, kweights, int(nspin))
    return float(kinetic), float(nonlocal_energy), float(band)


def calc_energy(
    session: Session,
    occupations_by_k: Sequence[NDArray[np.float64]],
    kweights: NDArray[np.float64],
    ewald_energy: float,
    entropy: float = 0.0,
    smearing_sigma: float = 0.0,
    rho_val_grid: NDArray[np.float64] | None = None,
    rho_total_grid: NDArray[np.float64] | None = None,
    exc_grid: NDArray[np.float64] | None = None,
    number_of_bands: Sequence[int] | None = None,
    *,
    nspin: int = 1,
    vxc_grid: NDArray[np.float64] | None = None,
    evals_by_channel: Sequence[Sequence[NDArray[np.float64]]] | None = None,
    wfc_by_channel: Sequence[Sequence[NDArray[np.complex128]]] | None = None,
    strategy: str = "canonical",
    kb_strategy: str = "box_uniform",
) -> dict[str, float]:
    """能量装配：驻留势与密度零拷取出，调 ``driver._energy._calc_energy_terms``。

    物理量：总能量 ``E_total`` 与 Mermin 自由能 ``F = E − σS``，单位 Hartree。加和顺序
    （kinetic + vloc + hartree + xc + nonlocal + ewald）由该 privates 固定，勿重排；
    ``E_xc = ∫ρ_total·ε_xc`` 是 ``ρ_total`` 的泛函、``∫ρ_val·v_xc`` 取价密度（NLCC 芯只进 XC）。
    ``rho_g()`` 须与 ``rho_val_grid`` 对应（:func:`adm.session.calc_vh_vloc_vxc` 顺带把它填好）；
    ``rho_val_grid`` 缺省取驻留 ``rho_grid()``（gather 到 C-order），``rho_total_grid`` 缺省等于价密度
    （NLCC 关），``exc_grid`` 缺省由 ``calc_exc_vxc_lda_pz(ρ_total)`` 给出。

    前置：三势 staging 已由 :func:`adm.session.calc_vh_vloc_vxc` 填好（读 ``rho_g``/``vh_g``/
    ``vloc_g``/``vxc_grid`` 四个驻留视图），本征值/占据已由 ``calc_occupation`` 给出。
    ``ewald_energy`` 是**离子-离子**静电能（Hartree，caller 备料侧算一次，
    :func:`adm.scf.ewald.calc_ewald_energy`）；
    ``entropy``（无量纲）与 ``smearing_sigma``（Hartree）成对传入。

    返回 ``run`` 同名标量 dict：各能量分项（``kinetic``/``vloc``/``hartree``/``xc``/
    ``nonlocal``/``ewald``/``band``/``rho_vxc``）+ ``energy``（``E_total``）+ ``free_energy``（``F``）。
    全为 Python float，无驻留写入。

    自旋（``nspin=2``）：``rho_val_grid`` / ``rho_total_grid`` / ``vxc_grid`` 是 ``(npt, 2)``
    （通道末轴），``occupations_by_k`` / ``number_of_bands`` 与 ``evals_by_channel`` /
    ``wfc_by_channel`` 是 ``[ispin][ik]`` 嵌套；``vxc_grid`` 必须显式给（驻留 ``vxc_grid()`` 只有
    单通道槽）。``exc_grid`` 亦须显式给（缺省只是 LDA-PZ 的 ``nspin=1`` 口径）。

    ``evals_by_channel`` 在 ``nspin=1`` 下也可给（单通道嵌套 ``[evals_all]``，值与驻留 ``evals``
    逐位同）⇒ 带能直接消费调用方手上的谱副本、免逐 k 再取驻留 ``evals``；缺省 ``None`` ⇒ 现行为。

    ``strategy="box"``（ADR-0085 D3，当前限 ``nspin=1``、Γ-only、``use_nlcc=False``）：委托
    :func:`adm.session._box_energy.calc_energy_box`，键集合与 canonical 完全一致，其中
    ``vloc`` = ``E_sr_box + E_lr``（短程盒投影 + 长程局域倒空间），``nonlocal`` = ``E_kb_box``
    （盒 KB ``Q†DQ`` Rayleigh 能量），``energy`` 加和顺序不变。``kb_strategy`` 选
    ``"box_uniform"`` 或 ``"box_spherical"``；``strategy="canonical"``/``None`` 逐字走原路径。
    """
    from ._box_hpsi import validate_strategy  # noqa: PLC0415

    resolved_strategy = validate_strategy(strategy, kb_strategy, default_strategy="canonical")
    if resolved_strategy == "box":
        from ._box_energy import calc_energy_box  # noqa: PLC0415

        return calc_energy_box(
            session,
            occupations_by_k,
            kweights,
            ewald_energy,
            entropy=entropy,
            smearing_sigma=smearing_sigma,
            rho_val_grid=rho_val_grid,
            rho_total_grid=rho_total_grid,
            exc_grid=exc_grid,
            number_of_bands=number_of_bands,
            nspin=int(nspin),
            vxc_grid=vxc_grid,
            kb_strategy=kb_strategy,
            wfc_by_channel=wfc_by_channel,
            evals_by_channel=evals_by_channel,
        )
    _note_spin(session, int(nspin))
    npt = mesh_point_count(session)
    real_rows = density_rows(session)
    g_rows = density_g_rows(session)
    if rho_val_grid is None:
        rho_val = gather_rows(np.asarray(session.rho_grid()), real_rows)
    else:
        rho_val = np.asarray(rho_val_grid, dtype=np.float64)
    rho_total = rho_val if rho_total_grid is None else np.asarray(rho_total_grid, dtype=np.float64)
    if exc_grid is None:
        exc_grid = calc_exc_vxc_lda_pz(rho_total)[0]
    if number_of_bands is None:
        if _nested(occupations_by_k):
            counts = [
                [int(np.count_nonzero(values)) for values in channel]
                for channel in occupations_by_k
            ]
        else:
            counts = [int(np.count_nonzero(values)) for values in occupations_by_k]
    else:
        counts = (
            [[int(value) for value in channel] for channel in number_of_bands]
            if _nested(number_of_bands)
            else [int(value) for value in number_of_bands]
        )
    kinetic, nonlocal_energy, band = _band_energies(
        session,
        occupations_by_k,
        counts,
        kweights,
        nspin=int(nspin),
        evals_by_channel=evals_by_channel,
        wfc_by_channel=wfc_by_channel,
    )
    if vxc_grid is None:
        vxc = gather_rows(np.asarray(session.vxc_grid()), real_rows)
    else:
        vxc = np.asarray(vxc_grid, dtype=np.float64)
    terms, total, free = _calc_energy_terms(
        scatter_rows(np.asarray(session.rho_g()), g_rows, npt),
        scatter_rows(np.asarray(session.vh_g()), g_rows, npt),
        scatter_rows(np.asarray(session.vloc_g()), g_rows, npt),
        rho_val,
        rho_total,
        np.asarray(exc_grid, dtype=np.float64),
        vxc,
        float(session.volume),
        float(session.volume) / float(npt),
        kinetic,
        nonlocal_energy,
        band,
        float(ewald_energy),
        float(entropy),
        float(smearing_sigma),
    )
    return {**terms, "energy": float(total), "free_energy": float(free)}


def calc_drho(
    session: Session,
    rho_new: NDArray[np.float64],
    rho_old: NDArray[np.float64],
    number_of_electrons: float,
) -> float:
    """密度残差 ``‖Δρ‖/N_e``（体积归一化，收敛判据量；与 ``run`` 同一公式）。

    物理量：``drho``（**无量纲**，每电子的密度残差）。两个入参都是**实空间**价密度 ρ(r)
    （Bohr⁻³，shape ``(npt,)`` C-order 全网格，caller-owned）；``‖·‖₂`` 取网格积分意义下的范数
    （每点乘 ``Ω/npt``）。返回 Python float；与 ``check_rho_e_conv`` 的 ``tol_drho`` 同量纲。
    """
    difference = np.asarray(rho_new, dtype=np.float64) - np.asarray(rho_old, dtype=np.float64)
    cell_volume_per_point = float(session.volume) / float(mesh_point_count(session))
    return _calc_drho(difference, cell_volume_per_point, float(number_of_electrons))


def _total_grid_density(values, npt: int, name: str) -> NDArray[np.float64]:
    """dr2 的密度入参 → 总密度（C-order 全网格）：``(npt,)`` 原样、``(npt, nspin)`` 通道求和。"""
    density = np.asarray(values, dtype=np.float64)
    if density.ndim == 2 and density.shape[1] in (1, 2) and density.shape[0] == int(npt):
        return density[:, 0] if density.shape[1] == 1 else density.sum(axis=-1)
    if density.ndim == 1 and density.shape[0] == int(npt):
        return density
    raise ValueError(
        f"{name} 必须是 (npt,) 或 (npt, nspin∈{{1,2}}) 的 C-order 全网格（npt={int(npt)}），"
        f"收到形状 {density.shape}"
    )


def calc_density_residual_energy(
    session: Session,
    rho_out: NDArray[np.float64],
    rho_in: NDArray[np.float64],
) -> float:
    """密度残差能量 ``dr2 = E_H[Δρ] = ½·Ω·Re⟨Δρ(G), vh_Δρ(G)⟩``（Hartree，**未** ÷ 电子数）。

    物理：QE 式**能量型**自洽误差估计（与 ``conv_thr`` 同基准）——把 ``Δρ = ρ_out − ρ_in`` 的
    库仑（Hartree）能当密度残差量：``½·Ω·Σ_{G≠0}(4π/|G|²)|Δρ(G)|²``，单位 Hartree。``G = 0``
    分量天然排除（:func:`adm.scf.potential.calc_vhartree` 的 ``G=0 → 0`` 中和，对应 QE 的
    ``G ≠ 0`` 求和），故给 Δρ 加任意常数平移**不**改变 dr2。每电子误差估计由
    :func:`adm.scf.schedule.get_davidson_conv_thr` 律内的 ``÷ max(1, n_electrons)`` 做（本原语
    不除，保持「能量型未归一」口径）。

    路径（一次正 FFT，禁第二套 Hartree/FFT）：``Δρ``（C-order 实空间全网格）→ 正 FFT
    （host 轨 :func:`adm.scf.planewave.fft_grid_to_g`；GPU 轨 device 镜像
    :func:`adm.scf.planewave_gpu.fft_grid_to_g`）→ :func:`adm.scf.potential.calc_vhartree`
    （``G=0 → 0``）→ E_H 二次型 :func:`adm.scf.residual_energy.calc_hartree_energy` → 标量。
    host 轨公式核是共享纯函数 :func:`adm.scf.residual_energy.calc_density_residual_energy`
    （参考驱动 ``run`` 的 schedule 同消费它，机制 G：禁第二套 dr2）；GPU 轨在设备上算（只回标量）。
    **不**走 ``session.grid_to_g`` 的驻留槽：MPI 轨
    server 侧会写驻留 ``rho_g()``（后续 ``calc_energy`` / ``calc_stress`` 会读到 ``Δρ(G)``），
    threads 轨还会推密度代际；故 host 轨用同一 FFT 契约的 numpy 核、GPU 轨在设备上算（只回标量）。
    **不读也不写任何驻留场**（``rho_g()`` / ``rho_complex()`` 原样保留）。

    Args
        session: 已 ``setup`` 的会话（只读网格几何：``npt``/``grid_shape``/``volume``/G 网格）。
        rho_out: ``(npt,)`` 或 ``(npt, nspin∈{1,2})`` C-order 实空间价密度（Bohr⁻³，caller-owned；
            典型是 ``accumulate_rho`` 的 ``rho_out``）。
        rho_in: 同形上一代输入密度（典型是 ``init_rho_from_atomic`` / ``mix_rho`` 的 ``rho_in``）。

    Returns
        ``dr2``（Python float，Hartree，≥ 0）。零密度（``rho_out == rho_in``）恒 0；
        ``dr2(−Δρ) == dr2(Δρ)``（二次型）。

    自旋（``nspin = 2``）：只计**总密度**分量 ``E_H[Δρ_up + Δρ_down]``；QE 的磁化分量
    ``λ = 1`` 局域权项（无 ``1/G²``）**未**实现（登记为后续延伸）——返回值是总密度项。

    Raises
        ValueError: 密度形状不是 ``(npt,)`` / ``(npt, nspin∈{1,2})``。
    """
    npt = mesh_point_count(session)
    difference = _total_grid_density(rho_out, npt, "rho_out") - _total_grid_density(
        rho_in, npt, "rho_in"
    )
    track = str(getattr(getattr(session, "_impl", session), "backend", ""))
    if track == "gpu":
        from ._gpu.residual_act import calc_density_residual_energy_device  # noqa: PLC0415

        return calc_density_residual_energy_device(session, difference)
    grid_shape = (int(session.ngrid_x), int(session.ngrid_y), int(session.ngrid_z))
    g_cart = _g_cart_grid(session)
    g2 = np.einsum("ij,ij->i", g_cart, g_cart)
    return _shared_density_residual_energy(difference, grid_shape, g2, float(session.volume))


def check_rho_e_conv(
    drho: float,
    free_energy: float,
    previous_free_energy: float | None,
    tol_drho: float,
    tol_energy: float,
) -> bool:
    """双判据收敛检查，返回 Python bool（不写驻留、不改状态）。

    物理：``drho``（无量纲，:func:`calc_drho` 的输出）与 ``tol_drho`` 同量纲；``free_energy`` /
    ``previous_free_energy`` 是 **Hartree** 的自由能 ``F``（Mermin），``tol_energy`` 同量纲。
    判据 = ``drho < tol_drho`` **且** ``|F − F_prev| < tol_energy``（两个都过关才算收敛）。
    首步 ``previous_free_energy=None`` ⇒ 恒 False（没有上一代可比，不能判收敛）。
    """
    return bool(
        _check_convergence(drho, free_energy, previous_free_energy, tol_drho, tol_energy)
    )


def mix_rho(
    rho_out: NDArray[np.float64],
    rho_in: NDArray[np.float64],
    history: list,
    method: str = "pulay",
    alpha: float = 0.4,
    history_size: int = 8,
) -> tuple[NDArray[np.float64], list]:
    """混合一步：返回 ``(ρ_next, 更新后的历史)``，历史由返回值传递（caller-owned）。

    物理：``ρ_next(r)`` 是**实空间**价密度（Bohr⁻³，shape ``(npt,)`` C-order 全网格，无量纲权重
    ``alpha`` 是线性混合系数）。``method="pulay"`` 用 Krylov 历史（``rho_out−rho_in`` 残差最小化），
    历史奇异时核内降级为线性混合；``method="linear"`` 直接 ``ρ_in + α(ρ_out−ρ_in)``。
    **公式唯一实现**在 :func:`adm.scf.mixing.mix_rho`（本函数只是 session 级适配器：把
    ``(rho_out, rho_in, history, method, alpha, history_size)`` 记账扩展成 ``run`` 的
    ``_mix_density`` 口径，逐位同源、禁复制公式）。

    ``history`` 元素是 ``(rho_out, rho_out − rho_in)`` 的**引用**（与 ``run`` 同一记账），故调用
    方不得就地改写已入历史的数组——每步用新数组。返回的 ``ρ_next`` 是**新数组**（caller-owned），
    不写任何驻留视图：写回驻留 ``rho_grid()`` 是调用方显式动作（``push_rho_grid``）。
    """
    difference = np.asarray(rho_out, dtype=np.float64) - np.asarray(rho_in, dtype=np.float64)
    return _mix_density(
        rho_out, rho_in, difference, history, method, alpha, history_size, mixing_kernel.mix_rho
    )
