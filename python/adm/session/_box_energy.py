"""自洽盒总能量装配（ADR-0085 D3，W3-A：threads 与 GPU 纯 Python 实现，W3-C MPI 复用装配器）。

键集合与 canonical ``calc_energy`` 完全一致（10 键全为 Python ``float``）：
``kinetic``/``band``/``hartree``/``xc``/``rho_vxc``/``ewald`` 与 canonical 同源；
``vloc`` 槽 = ``E_sr_box + E_lr``（短程盒投影 Rayleigh 能量 + 长程局域倒空间能量），
``nonlocal`` 槽 = ``E_kb_box``（盒 KB 配对 ``Q†DQ`` 算符的占据加权 Rayleigh 能量，零 ``kb_p``）。

总能量按 canonical 固定顺序 ``kinetic + vloc + hartree + xc + nonlocal + ewald`` 直接求和
（直接能量泛函求和本身不含本征值 double-counting；``band``/``rho_vxc`` 仅作诊断键保留），
``free_energy = energy - smearing_sigma * entropy``。当前边界：``nspin=1``、Γ-only、``use_nlcc=False``，
前置契约与 canonical 相同（驻留 ``rho_g``/``vh_g``/``vxc_grid`` 已由 ``calc_vh_vloc_vxc`` 填为当前值）。
"""

from __future__ import annotations

import numpy as np

from adm.scf.driver._energy import _calc_band_energy, _calc_energy_terms, _calc_kinetic_energy
from adm.scf.potential import calc_exc_vxc_lda_pz

from ._box_hpsi import prepare_box_operator, validate_strategy
from ._layout import (
    density_g_rows,
    density_rows,
    gather_rows,
    mesh_point_count,
    scatter_rows,
    wave_rows,
)
from ._vloc_lr import _track

_NSPIN_NOT_IMPL = (
    "calc_energy box 版只支持 nspin∈{1, 2}（nspin=2 基本门见 ADR-0085 增补 A5）"
)


def _assemble_dict(parts: dict, ewald_energy: float, entropy: float, smearing_sigma: float) -> dict:
    """共享纯标量装配（threads/GPU/W3-C MPI 唯一出口）。

    ``parts`` 含 8 个键：``kinetic, e_sr_box, e_lr, e_kb_box, hartree, xc, band, rho_vxc``。
    合并规则固定 ``vloc = e_sr_box + e_lr``、``nonlocal = e_kb_box``，加和顺序严格不动。
    """
    vloc = float(parts["e_sr_box"]) + float(parts["e_lr"])
    nonlocal_energy = float(parts["e_kb_box"])
    kinetic = float(parts["kinetic"])
    hartree = float(parts["hartree"])
    xc = float(parts["xc"])
    band = float(parts["band"])
    rho_vxc = float(parts["rho_vxc"])
    ewald = float(ewald_energy)
    total = kinetic + vloc + hartree + xc + nonlocal_energy + ewald
    free = total - float(smearing_sigma) * float(entropy)
    return {
        "kinetic": kinetic,
        "vloc": float(vloc),
        "hartree": hartree,
        "xc": xc,
        "nonlocal": nonlocal_energy,
        "ewald": ewald,
        "band": band,
        "rho_vxc": rho_vxc,
        "energy": float(total),
        "free_energy": float(free),
    }


def _band_weights(occupations_by_k, kweights, counts) -> np.ndarray:
    """前 ``counts[0]`` 带的有效权重 ``kweight[0] * f_{n0}``（占据已含简并因子 2，不再乘 2）。"""
    occ = np.asarray(occupations_by_k[0], dtype=np.float64).reshape(-1)
    kw = float(np.asarray(kweights, dtype=np.float64).reshape(-1)[0])
    return occ[: int(counts[0])] * kw


def _counts_of(occupations_by_k, number_of_bands) -> list[int]:
    """``counts`` 口径与 ``_reduce.calc_energy`` 的 ``nspin=1`` 分支一致。"""
    if number_of_bands is None:
        return [int(np.count_nonzero(occupations_by_k[0]))]
    return [int(number_of_bands[0])]


def _calc_box_energy_threads(
    session,
    occupations_by_k,
    kweights,
    ewald_energy,
    entropy,
    smearing_sigma,
    rho_val_grid,
    rho_total_grid,
    exc_grid,
    vxc_grid,
    kb_strategy: str,
    counts: list[int],
) -> dict:
    """threads 轨：调 W1/W2 盒叶与 canonical ``_energy`` 核，无新增数值核、不读 ``kb_p``。"""
    from ._expression_box import (  # noqa: PLC0415
        _normalize_batch,
        kb_box_spherical,
        kb_box_uniform,
        vloc_sr_box,
    )

    grid_shape = (int(session.ngrid_x), int(session.ngrid_y), int(session.ngrid_z))
    npt = mesh_point_count(session)
    sphere_index = wave_rows(session, 0)
    psi_full = np.asarray(session.wfc(0))
    # 只对前 count 个有权重带算 Rayleigh（与 _calc_kinetic_energy 的 _occupied_bands 切片一致）；
    # 2D (count, ng_w) 行序与 kb_box_*/vloc_sr_box 输出逐行对应。
    psi = _normalize_batch(psi_full[: counts[0]])[0]
    h_sr = vloc_sr_box(session, 0, psi, grid_shape, npt, sphere_index)
    kb_leaf = kb_box_uniform if kb_strategy == "box_uniform" else kb_box_spherical
    h_kb = kb_leaf(session, 0, psi, grid_shape, npt, sphere_index)
    es_n = np.real(np.sum(psi.conj() * h_sr, axis=1))
    ek_n = np.real(np.sum(psi.conj() * h_kb, axis=1))
    weights = _band_weights(occupations_by_k, kweights, counts)
    e_sr_box = float(np.dot(weights, es_n))
    e_kb_box = float(np.dot(weights, ek_n))
    kinetic = _calc_kinetic_energy(
        [{"kinetic": session.kinetic(0)}],
        [psi_full.T],
        occupations_by_k,
        counts,
        kweights,
    )
    band = _calc_band_energy([session.evals(0)], occupations_by_k, counts, kweights)
    real_rows = density_rows(session)
    g_rows = density_g_rows(session)
    rho_val = (
        gather_rows(np.asarray(session.rho_grid()), real_rows)
        if rho_val_grid is None
        else np.asarray(rho_val_grid, dtype=np.float64)
    )
    rho_total = (
        rho_val if rho_total_grid is None else np.asarray(rho_total_grid, dtype=np.float64)
    )
    exc = (
        calc_exc_vxc_lda_pz(rho_total)[0]
        if exc_grid is None
        else np.asarray(exc_grid, dtype=np.float64)
    )
    vxc = (
        gather_rows(np.asarray(session.vxc_grid()), real_rows)
        if vxc_grid is None
        else np.asarray(vxc_grid, dtype=np.float64)
    )
    rho_g_full = scatter_rows(np.asarray(session.rho_g()), g_rows, npt)
    vloc_lr_full = scatter_rows(np.asarray(session.vloc_lr_g()), g_rows, npt)
    volume = float(session.volume)
    terms, _total, _free = _calc_energy_terms(
        rho_g_full,
        scatter_rows(np.asarray(session.vh_g()), g_rows, npt),
        vloc_lr_full,
        rho_val,
        rho_total,
        exc,
        vxc,
        volume,
        volume / float(npt),
        kinetic,
        e_kb_box,
        band,
        float(ewald_energy),
        float(entropy),
        float(smearing_sigma),
    )
    e_lr = float(terms["vloc"])
    # 同源核对：E_lr 即 volume * Re(vdot(rho_g_full, vloc_lr_full))（与 H_pot_box 的 V_lr 离散内积一致）。
    if e_lr != float(volume * np.real(np.vdot(rho_g_full, vloc_lr_full))):
        raise AssertionError("E_lr 内积口径与 _calc_energy_terms 不一致")
    parts = {
        "kinetic": kinetic,
        "e_sr_box": e_sr_box,
        "e_lr": e_lr,
        "e_kb_box": e_kb_box,
        "hartree": float(terms["hartree"]),
        "xc": float(terms["xc"]),
        "band": band,
        "rho_vxc": float(terms["rho_vxc"]),
    }
    return _assemble_dict(parts, ewald_energy, entropy, smearing_sigma)


def _calc_box_energy_gpu(
    session,
    occupations_by_k,
    kweights,
    ewald_energy,
    entropy,
    smearing_sigma,
    rho_val_grid,
    rho_total_grid,
    exc_grid,
    vxc_grid,
    kb_spherical: bool,
    counts: list[int],
) -> dict:
    """GPU 轨：全部能量在 device 上算成 8 个 float64 标量，仅一次 64 B D2H 回传（零大数组 D2H）。"""
    from adm.scf.potential_gpu import calc_lda_pz  # noqa: PLC0415

    from ._gpu.box_kb_act import _kb_box_device  # noqa: PLC0415
    from ._box_cache import require_box_cache  # noqa: PLC0415
    from ._boxes import require_boxes  # noqa: PLC0415
    from ._gpu.box_vloc_act import _vloc_sr_box_device  # noqa: PLC0415

    owner = getattr(session, "_impl", session)
    workspace = owner._open_workspace()
    cupy = workspace.cupy
    descriptor = require_box_cache(session)
    boxes = require_boxes(session)
    count = int(counts[0])
    psi_dev = workspace.array("wfc", 0)[:count]
    es_dev = _vloc_sr_box_device(owner, workspace, 0, psi_dev, descriptor, boxes)
    ek_dev = _kb_box_device(owner, workspace, 0, psi_dev, kb_spherical, descriptor, boxes)
    es_n = cupy.real(cupy.sum(psi_dev.conj() * es_dev, axis=1))
    ek_n = cupy.real(cupy.sum(psi_dev.conj() * ek_dev, axis=1))
    weights_d = cupy.asarray(_band_weights(occupations_by_k, kweights, counts))
    e_sr_d = cupy.dot(weights_d, es_n)
    e_kb_d = cupy.dot(weights_d, ek_n)
    occ_d = cupy.asarray(np.asarray(occupations_by_k[0], dtype=np.float64)[:count])
    kw = float(np.asarray(kweights, dtype=np.float64).reshape(-1)[0])
    t_band = (cupy.abs(psi_dev) ** 2) @ workspace.array("kinetic", 0)
    kinetic_d = kw * (occ_d @ t_band)
    band_d = kw * (occ_d @ workspace.array("evals", 0)[:count])
    rho_g_d = workspace.array("rho_g")
    volume = float(session.volume)
    npt = mesh_point_count(session)
    e_lr_d = volume * cupy.real(cupy.vdot(rho_g_d, workspace.array("vloc_lr_g")))
    e_h_d = 0.5 * volume * cupy.real(cupy.vdot(rho_g_d, workspace.array("vh_g")))
    rho_val_d = (
        workspace.array("rho_grid")
        if rho_val_grid is None
        else cupy.asarray(np.asarray(rho_val_grid, dtype=np.float64))
    )
    rho_total_d = (
        rho_val_d
        if rho_total_grid is None
        else cupy.asarray(np.asarray(rho_total_grid, dtype=np.float64))
    )
    vxc_d = (
        workspace.array("vxc_grid")
        if vxc_grid is None
        else cupy.asarray(np.asarray(vxc_grid, dtype=np.float64))
    )
    exc_d = (
        calc_lda_pz(rho_total_d)[0]
        if exc_grid is None
        else cupy.asarray(np.asarray(exc_grid, dtype=np.float64))
    )
    per_point = volume / float(npt)
    xc_d = per_point * cupy.sum(rho_total_d * exc_d)
    rho_vxc_d = per_point * cupy.sum(rho_val_d * vxc_d)
    packed = cupy.stack(
        [
            cupy.asarray(x, dtype=cupy.float64)
            for x in (kinetic_d, e_sr_d, e_lr_d, e_kb_d, e_h_d, xc_d, band_d, rho_vxc_d)
        ]
    )
    host = cupy.asnumpy(packed)  # 唯一一次 D2H：8 × float64 = 64 B
    names = ("kinetic", "e_sr_box", "e_lr", "e_kb_box", "hartree", "xc", "band", "rho_vxc")
    parts = {name: float(value) for name, value in zip(names, host)}
    return _assemble_dict(parts, ewald_energy, entropy, smearing_sigma)


def _calc_box_energy_mpi(
    owner,
    occupations_by_k,
    kweights,
    ewald_energy,
    entropy,
    smearing_sigma,
    rho_val_grid,
    rho_total_grid,
    exc_grid,
    vxc_grid,
    kb_spherical: bool,
    layout: dict,
    counts: list[int],
) -> dict:
    """MPI 轨：server 端一次 8×float64 标量归约 RPC（零大数组 RPC / 零快照拉取）。"""
    from adm.rpc import ops  # noqa: PLC0415

    if not callable(getattr(owner, "_open", None)):
        raise NotImplementedError("W3-C: calc_energy box MPI 轨需要 server _open RPC 通道")
    if any(item is not None for item in (rho_val_grid, rho_total_grid, exc_grid, vxc_grid)):
        raise ValueError("MPI strategy='box' 暂不支持外部网格覆盖参数（请缺省使用驻留势/密度口径）")
    nband = int(owner.nband)
    weights = _band_weights(occupations_by_k, kweights, counts)
    weights_f64 = np.zeros(nband, dtype=np.float64)
    weights_f64[: weights.size] = weights
    status, reply = owner._open(
        ops.OP_BOX_ENERGY,
        [
            0,
            int(kb_spherical),
            weights_f64,
            layout["flat_index"],
            layout["row_offsets"],
            layout["row_counts"],
            0,
            None,
        ],
    )
    if int(status) != 0 or len(reply) != len(ops.REPLY_SCHEMA[ops.OP_BOX_ENERGY]):
        raise RuntimeError(
            f"OP_BOX_ENERGY 回复异常：status=0x{int(status):04x}，字段数 {len(reply)}"
        )
    arr = np.asarray(reply[0], dtype=np.float64)
    if arr.shape != (8,):
        raise RuntimeError(f"OP_BOX_ENERGY 回复标量形状 {arr.shape} 与期望 (8,) 不符")
    names = ("kinetic", "e_sr_box", "e_lr", "e_kb_box", "hartree", "xc", "band", "rho_vxc")
    parts = {name: float(value) for name, value in zip(names, arr)}
    return _assemble_dict(parts, ewald_energy, entropy, smearing_sigma)


def calc_energy_box(
    session,
    occupations_by_k,
    kweights,
    ewald_energy: float,
    entropy: float = 0.0,
    smearing_sigma: float = 0.0,
    rho_val_grid=None,
    rho_total_grid=None,
    exc_grid=None,
    number_of_bands=None,
    *,
    nspin: int = 1,
    vxc_grid=None,
    kb_strategy: str = "box_uniform",
    wfc_by_channel=None,
    evals_by_channel=None,
) -> dict:
    """``strategy="box"`` 入口（由 ``_reduce.calc_energy`` 委托；W3-C 只替换 MPI 分支）。

    守卫顺序：``kb_strategy`` 校验 → ``nspin∈{1,2}`` → 轨识别 →
    ``prepare_box_operator`` 统一前置（Γ-only / ``use_nlcc=False`` → 球格点（spherical 档）→
    盒几何 → S2 盒缓存（含 positions 指纹）→ ``vloc_lr_g`` 代际指纹）。
    代际契约与 canonical 相同：驻留 ``rho_g``/``vh_g``/``vxc_grid`` 须为当前密度对应势场。

    自旋（``nspin=2``，ADR-0085 增补 A5 / A5.1）：``occupations_by_k`` 是 ``[ispin][ik]`` 嵌套
    （与 canonical ``_reduce.calc_energy`` 同形），``wfc_by_channel`` / ``evals_by_channel`` 是
    ``[ispin][ik]`` 嵌套（与 ``accumulate_rho`` 同契约，缺 ``wfc_by_channel`` 即 ``ValueError``）；
    ``rho_val_grid`` / ``rho_total_grid`` / ``vxc_grid`` 是 ``(npt, 2)``、``exc_grid`` 是
    ``(npt,)`` 且必须显式给出（驻留槽只有单通道口径）。两通道带按行拼接后**一次**走既有盒核，
    长程/LR 用总密度算一次。``nspin=1`` 路径与数值逐位不变（``wfc_by_channel`` /
    ``evals_by_channel`` 在 ``nspin=1`` 下不参与计算）。
    """
    validate_strategy("box", kb_strategy, default_strategy="box")
    if int(nspin) not in (1, 2):
        raise NotImplementedError(_NSPIN_NOT_IMPL)
    owner = getattr(session, "_impl", session)
    track = _track(owner)
    if track not in ("threads", "gpu", "mpi"):
        raise ValueError(f"calc_energy box 不支持的 backend track={track!r}")
    kb_spherical, layout = prepare_box_operator(session, 0, kb_strategy)
    if int(nspin) == 2:
        from ._box_spin import calc_box_energy_spin  # noqa: PLC0415（延迟：避开导入环）

        return calc_box_energy_spin(
            session, owner, track, occupations_by_k, kweights, ewald_energy, entropy,
            smearing_sigma, rho_val_grid, rho_total_grid, exc_grid, vxc_grid, kb_strategy,
            kb_spherical, layout, number_of_bands, wfc_by_channel, evals_by_channel,
        )
    counts = _counts_of(occupations_by_k, number_of_bands)
    if track == "mpi":
        return _calc_box_energy_mpi(
            owner, occupations_by_k, kweights, ewald_energy, entropy, smearing_sigma,
            rho_val_grid, rho_total_grid, exc_grid, vxc_grid, kb_spherical, layout, counts,
        )
    if track == "threads":
        return _calc_box_energy_threads(
            session, occupations_by_k, kweights, ewald_energy, entropy, smearing_sigma,
            rho_val_grid, rho_total_grid, exc_grid, vxc_grid, kb_strategy, counts,
        )
    return _calc_box_energy_gpu(
        session, occupations_by_k, kweights, ewald_energy, entropy, smearing_sigma,
        rho_val_grid, rho_total_grid, exc_grid, vxc_grid, kb_spherical, counts,
    )
