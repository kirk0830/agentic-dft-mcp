"""``nspin=2`` 自洽盒能量/力/应力的通道拼接装配（ADR-0085 增补 A5 / A5.1，W6-1）。

三件事（全部非热点 Python 编排，热点核复用既有 C++ / device 原语，零平行公式）：

1. **通道容器校验与行拼接**：``occupations_by_k`` / ``wfc_by_channel`` / ``evals_by_channel`` 在
   ``calc_energy`` 口径下是 ``[ispin][ik]`` 嵌套；本模块把两通道的有效带按通道序**行拼接**成
   ``n0+n1`` 行、把带权拼成同长一维向量——既有通用核对带权线性，故**一次**调用即精确完成两通道
   求和，天然只加一次长程 / Ewald（禁两次完整总装直接相加）。
2. **驻留 ``wfc(ik)`` 临时复用**：threads 的 C++ 盒核读驻留 ``wfc(ik)`` 前
   ``band_weights.size()`` 行；:func:`resident_rows` 把拼接带临时写入该槽并在 ``finally`` 逐位写回
   原内容（ADR-0085 A5.1「函数返回后驻留状态不得被改成另一自旋通道」）。MPI 轨走
   :func:`temp_wfc_operand` 显式输入操作数 + server 本地 RAII 恢复（零 client 快照往返）；
   GPU 轨改走显式 host 数组入 device 核，不碰驻留槽、无大数组 D2H。
3. **盒能量 ``nspin=2`` 装配**：键集合、加和顺序与 ``nspin=1`` 完全一致（:func:`_assemble_dict`
   共享）；``kinetic``/``band`` 复用 canonical ``driver._energy`` 核的 ``nspin=2`` 分支，
   ``E_sr_box``/``E_kb_box`` 走拼接后的盒叶，``E_lr``/``E_H`` 读驻留**总**电荷密度谱算一次，
   ``E_xc``/``∫ρ_val·v_xc`` 用调用方给的 ``(npt, nspin)`` 显式网格（与 canonical ``nspin=2``
   同源）。
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import TYPE_CHECKING

import numpy as np

from adm.scf.driver._energy import (
    _calc_band_energy,
    _calc_energy_terms,
    _calc_kinetic_energy,
)

from ._layout import density_g_rows, mesh_point_count, scatter_rows, wave_rows

if TYPE_CHECKING:
    from collections.abc import Iterator

    from numpy.typing import NDArray

_NSPIN_CHANNELS = 2


def spin_channels(occupations_by_k: object, nk: int) -> list[list[NDArray[np.float64]]]:
    """``[ispin][ik]`` 两通道占据校验 → 每通道逐 k 一维 float64（形状不符即 ``ValueError``）。"""
    if not isinstance(occupations_by_k, (list, tuple)) or len(occupations_by_k) != _NSPIN_CHANNELS:
        raise ValueError(
            "box nspin=2 的 occupations_by_k 须为 [ispin][ik] 两通道嵌套（ADR-0085 A5.1）；"
            f"收到 {type(occupations_by_k).__name__} 长 "
            f"{len(occupations_by_k) if isinstance(occupations_by_k, (list, tuple)) else '?'}"
        )
    channels: list[list[NDArray[np.float64]]] = []
    for ispin, channel in enumerate(occupations_by_k):
        if not isinstance(channel, (list, tuple)) or len(channel) != int(nk):
            raise ValueError(
                f"box nspin=2 第 {ispin} 通道须逐 k 给一维占据（长 {int(nk)}），"
                f"收到 {type(channel).__name__}"
            )
        values: list[NDArray[np.float64]] = []
        for entry in channel:
            array = np.asarray(entry, dtype=np.float64)
            if array.ndim != 1:
                raise ValueError(
                    f"box nspin=2 第 {ispin} 通道的占据须为一维数组，收到 shape {array.shape}"
                )
            values.append(array)
        channels.append(values)
    return channels


def spin_counts(occupations_by_k, number_of_bands, nk: int) -> list[list[int]]:
    """``number_of_bands``（``[ispin][ik]`` 嵌套或 ``None``）→ 计数口径同 canonical ``_reduce``。"""
    if number_of_bands is None:
        return [
            [int(np.count_nonzero(values)) for values in channel]
            for channel in occupations_by_k
        ]
    if not isinstance(number_of_bands, (list, tuple)) or len(number_of_bands) != _NSPIN_CHANNELS:
        raise ValueError("box nspin=2 的 number_of_bands 须为 [ispin][ik] 两通道嵌套（或 None）")
    counts: list[list[int]] = []
    for ispin, channel in enumerate(number_of_bands):
        if not isinstance(channel, (list, tuple)) or len(channel) != int(nk):
            raise ValueError(f"box nspin=2 第 {ispin} 通道的 number_of_bands 须逐 k 给（长 {int(nk)}）")
        counts.append([int(value) for value in channel])
    return counts


def _gamma_kweight(kweights) -> float:
    """Γ-only 的唯一 k 权重（盒策略守卫已限 ``nk == 1``；这里给出形状错误提示）。"""
    values = np.asarray(kweights, dtype=np.float64).reshape(-1)
    if values.size != 1:
        raise ValueError(f"box nspin=2 仅支持 Γ-only（kweights 长 1），收到长 {values.size}")
    return float(values[0])


def concat_occ(occupations_by_k, counts) -> NDArray[np.float64]:
    """两通道有效占据带拼接（长 ``Σ counts[σ][0]``，未乘 k 权重）。"""
    parts = [
        np.asarray(channel[0], dtype=np.float64).reshape(-1)[: int(channel_counts[0])]
        for channel, channel_counts in zip(occupations_by_k, counts)
    ]
    return np.concatenate(parts) if parts else np.zeros(0, dtype=np.float64)


def concat_weights(occupations_by_k, kweights, counts) -> NDArray[np.float64]:
    """两通道有效带权拼接 ``[f_eff,0..., f_eff,1...]``（占据已含简并因子，不再乘 2）。"""
    return concat_occ(occupations_by_k, counts) * _gamma_kweight(kweights)


def concat_rows(
    wfc_by_channel: object, counts, ik: int, width: int
) -> NDArray[np.complex128]:
    """两通道波函数有效带行拼接 ``(n0+n1, width)`` complex128（通道 0 在前，C 连续）。"""
    if not isinstance(wfc_by_channel, (list, tuple)) or len(wfc_by_channel) != _NSPIN_CHANNELS:
        raise ValueError("box nspin=2 的 wfc_by_channel 须为长度 2 的 [ispin][ik] 嵌套序列")
    blocks: list[NDArray[np.complex128]] = []
    for ispin, (channel, channel_counts) in enumerate(zip(wfc_by_channel, counts)):
        if not isinstance(channel, (list, tuple)) or int(ik) >= len(channel):
            raise ValueError(f"box nspin=2 第 {ispin} 通道的波函数须逐 k 给（缺第 {int(ik)} 个 k）")
        coeffs = np.asarray(channel[int(ik)], dtype=np.complex128)
        if coeffs.ndim != 2 or int(coeffs.shape[1]) != int(width):
            raise ValueError(
                f"box nspin=2 第 {ispin} 通道波函数须为 (nband, {int(width)})，收到 {coeffs.shape}"
            )
        count = int(channel_counts[int(ik)])
        if count > int(coeffs.shape[0]):
            raise ValueError(
                f"box nspin=2 第 {ispin} 通道占据带数 {count} 超过波函数行数 {int(coeffs.shape[0])}"
            )
        blocks.append(np.ascontiguousarray(coeffs[:count], dtype=np.complex128))
    if not blocks:
        return np.zeros((0, int(width)), dtype=np.complex128)
    return np.ascontiguousarray(np.concatenate(blocks, axis=0), dtype=np.complex128)


@contextmanager
def resident_rows(session: object, ik: int, rows: NDArray[np.complex128]) -> Iterator[None]:
    """把拼接带（行）临时写入驻留 ``wfc(ik)`` 前缀，``finally`` 逐位写回原内容。

    threads 与 MPI server 的盒核读驻留 ``wfc(ik)`` 前 ``band_weights.size()`` 行；两通道只增带数
    不增列空间（``D`` 块 / ``atom_of_column`` 不变）。写回走``push_wfc``同形整槽（前缀拼接、其余
    补零），故调用前后驻留 ``wfc(ik)`` 逐位相等（ADR-0085 A5.1 状态保护硬门）。
    """
    original = np.array(session.wfc(int(ik)), copy=True)  # type: ignore[attr-defined]
    bands = np.asarray(rows, dtype=np.complex128)
    if bands.ndim != 2 or int(bands.shape[1]) != int(original.shape[1]):
        raise ValueError(
            f"拼接带列数 {bands.shape[1] if bands.ndim == 2 else bands.shape} "
            f"!= 驻留 wfc(ik) 列数 {int(original.shape[1])}"
        )
    if int(bands.shape[0]) > int(original.shape[0]):
        raise ValueError(
            f"两通道占据带总数 {int(bands.shape[0])} 超过驻留 wfc 行容量 {int(original.shape[0])}："
            "nspin=2 需 allocate_eigensolve 容量 ≥ Σ 通道占据带数"
        )
    full = np.zeros(original.shape, dtype=np.complex128)
    full[: bands.shape[0]] = bands
    session.push_wfc(int(ik), full)  # type: ignore[attr-defined]
    try:
        yield
    finally:
        session.push_wfc(int(ik), original)  # type: ignore[attr-defined]


def flat_rows(wfc_by_channel: object, total: int, width: int) -> NDArray[np.complex128]:
    """平坦拼接占据口径的两通道波函数行拼接 ``(total, width)`` complex128。

    契约（ADR-0085 A5.1 box ``forces``）：``wfc_by_channel`` 是长度 2 的序列，第 ``ispin`` 项是
    该通道占据波函数行块 ``(n_occ_ispin, ng)``；两块行数之和必须等于拼接占据的非零带数
    ``total``（否则 ``ValueError``，不猜）。
    """
    if not isinstance(wfc_by_channel, (list, tuple)) or len(wfc_by_channel) != _NSPIN_CHANNELS:
        raise ValueError("forces/box 的 wfc_by_channel 须为长度 2 的序列（每项 (n_occ_ispin, ng)）")
    blocks: list[NDArray[np.complex128]] = []
    for ispin, item in enumerate(wfc_by_channel):
        coeffs = np.asarray(item, dtype=np.complex128)
        if coeffs.ndim != 2 or int(coeffs.shape[1]) != int(width):
            raise ValueError(
                f"forces/box 的 wfc_by_channel[{ispin}] 须为 (n_occ_ispin, {int(width)})，"
                f"收到 {coeffs.shape}"
            )
        blocks.append(np.ascontiguousarray(coeffs, dtype=np.complex128))
    rows = np.ascontiguousarray(np.concatenate(blocks, axis=0), dtype=np.complex128)
    if int(rows.shape[0]) != int(total):
        raise ValueError(
            f"wfc_by_channel 两通道行数之和 {int(rows.shape[0])} != 平坦拼接占据的非零带数 "
            f"{int(total)}（须逐通道占据带按序拼接、无空带）"
        )
    return rows


def spin_channel_terms(
    session: object,
    occupations_by_k,
    counts,
    kweights,
    wfc_by_channel,
    evals_by_channel,
) -> tuple[float, float]:
    """``nspin=2`` 的 ``(kinetic, band)`` 两项（复用 canonical ``driver._energy`` 的通道遍历核）。"""
    if wfc_by_channel is None or evals_by_channel is None:
        raise ValueError(
            "box nspin=2 的动能/带能需要 wfc_by_channel / evals_by_channel（[ispin][ik] 嵌套）"
        )
    nk = int(session.nk)  # type: ignore[attr-defined]
    k_bases = [{"kinetic": session.kinetic(ik)} for ik in range(nk)]  # type: ignore[attr-defined]
    evecs_all = [
        [np.asarray(channel[ik]).T for ik in range(nk)] for channel in wfc_by_channel
    ]
    if not isinstance(evals_by_channel, (list, tuple)) or len(evals_by_channel) != _NSPIN_CHANNELS:
        raise ValueError("box nspin=2 的 evals_by_channel 须为 [ispin][ik] 两通道嵌套")
    evals_all = [
        [np.asarray(values) for values in channel] for channel in evals_by_channel
    ]
    kinetic = _calc_kinetic_energy(
        k_bases, evecs_all, occupations_by_k, counts, kweights, _NSPIN_CHANNELS
    )
    band = _calc_band_energy(
        evals_all, occupations_by_k, counts, kweights, _NSPIN_CHANNELS
    )
    return float(kinetic), float(band)


def spin_grids(
    rho_val_grid, rho_total_grid, exc_grid, vxc_grid, npt: int
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """``nspin=2`` 盒能量的显式网格（缺一即 ``ValueError``；驻留槽只有单通道口径）。"""
    missing = [
        name
        for name, value in (
            ("rho_val_grid", rho_val_grid),
            ("exc_grid", exc_grid),
            ("vxc_grid", vxc_grid),
        )
        if value is None
    ]
    if missing:
        raise ValueError(
            f"box nspin=2 的 calc_energy 需显式 {missing}（(npt, 2)/(npt,)/(npt, 2)；驻留 "
            "rho_grid/vxc_grid 只有单通道槽，ADR-0085 A5.1）"
        )
    rho_val = np.asarray(rho_val_grid, dtype=np.float64)
    if rho_val.shape != (int(npt), _NSPIN_CHANNELS):
        raise ValueError(
            f"box nspin=2 的 rho_val_grid 须为 (npt, 2) = ({int(npt)}, 2)，收到 {rho_val.shape}"
        )
    rho_total = (
        rho_val
        if rho_total_grid is None
        else np.asarray(rho_total_grid, dtype=np.float64)
    )
    if rho_total.shape != rho_val.shape:
        raise ValueError(
            f"box nspin=2 的 rho_total_grid 须为 {rho_val.shape}，收到 {rho_total.shape}"
        )
    exc = np.asarray(exc_grid, dtype=np.float64)
    if exc.shape != (int(npt),):
        raise ValueError(f"box nspin=2 的 exc_grid 须为 ({int(npt)},)，收到 {exc.shape}")
    vxc = np.asarray(vxc_grid, dtype=np.float64)
    if vxc.shape != rho_val.shape:
        raise ValueError(
            f"box nspin=2 的 vxc_grid 须为 {rho_val.shape}，收到 {vxc.shape}"
        )
    return rho_val, rho_total, exc, vxc


def temp_wfc_operand(
    owner: object, rows: NDArray[np.complex128], capacity: int
) -> tuple[int, NDArray[np.complex128]]:
    """拼接带 → ``OP_BOX_*`` 尾部 ``(n_rows, temp_wfc_rows)`` 显式输入操作数。

    复用 MPI client :meth:`_wave_operand`（与 ``OP_BOX_HPSI`` 显式 ``psi`` 完全同一打包：
    P=1 二维原样、P>1 rank 序分段整块），使 server 各 rank 收到的局部行序与
    ``context.wfc(0)`` 的行/列序逐位一致；零 ``session.wfc`` 下载、零 ``push_wfc`` 写回。
    """
    bands = np.ascontiguousarray(np.asarray(rows, dtype=np.complex128))
    if bands.ndim != 2:
        raise ValueError(f"临时拼接带须为二维 (n_rows, ng)，收到 {bands.shape}")
    if int(bands.shape[0]) > int(capacity):
        raise ValueError(
            f"两通道占据带总数 {int(bands.shape[0])} 超过驻留 nband 容量 {int(capacity)}"
        )
    operand = np.ascontiguousarray(owner._wave_operand(0, bands))  # type: ignore[attr-defined]
    return int(bands.shape[0]), operand


def canonical_band_xc_terms(
    rho_val: NDArray[np.float64],
    rho_total: NDArray[np.float64],
    exc: NDArray[np.float64],
    vxc: NDArray[np.float64],
    volume: float,
    npt: int,
    band: float,
) -> tuple[float, float, float]:
    """复用 canonical ``_calc_energy_terms`` 取 ``(band, xc, rho_vxc)``（零平行公式）。"""
    zero_g = np.zeros(1, dtype=np.complex128)
    terms, _total, _free = _calc_energy_terms(
        zero_g, zero_g, zero_g, rho_val, rho_total, exc, vxc,
        float(volume), float(volume) / float(npt), 0.0, 0.0, float(band), 0.0, 0.0, 0.0,
    )
    return float(terms["band"]), float(terms["xc"]), float(terms["rho_vxc"])


def _energy_threads_spin(
    session: object,
    occupations,
    counts,
    kweights,
    ewald_energy: float,
    entropy: float,
    smearing_sigma: float,
    rho_val,
    rho_total,
    exc,
    vxc,
    kb_strategy: str,
    wfc_by_channel,
    evals_by_channel,
) -> dict:
    from ._box_energy import _assemble_dict  # noqa: PLC0415（避开模块级导入环）
    from ._expression_box import (  # noqa: PLC0415
        _normalize_batch,
        kb_box_spherical,
        kb_box_uniform,
        vloc_sr_box,
    )

    grid_shape = (int(session.ngrid_x), int(session.ngrid_y), int(session.ngrid_z))
    npt = mesh_point_count(session)
    sphere_index = wave_rows(session, 0)
    rows = concat_rows(wfc_by_channel, counts, 0, int(session.wave_count(0)))
    kinetic, band = spin_channel_terms(
        session, occupations, counts, kweights, wfc_by_channel, evals_by_channel
    )
    e_sr_box = 0.0
    e_kb_box = 0.0
    if int(rows.shape[0]) > 0:
        psi = _normalize_batch(rows)[0]
        weights = concat_weights(occupations, kweights, counts)
        h_sr = vloc_sr_box(session, 0, psi, grid_shape, npt, sphere_index)
        kb_leaf = kb_box_uniform if kb_strategy == "box_uniform" else kb_box_spherical
        h_kb = kb_leaf(session, 0, psi, grid_shape, npt, sphere_index)
        es_n = np.real(np.sum(psi.conj() * h_sr, axis=1))
        ek_n = np.real(np.sum(psi.conj() * h_kb, axis=1))
        e_sr_box = float(np.dot(weights, es_n))
        e_kb_box = float(np.dot(weights, ek_n))
    g_rows = density_g_rows(session)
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


def _energy_gpu_spin(
    session: object,
    owner: object,
    occupations,
    counts,
    kweights,
    ewald_energy: float,
    entropy: float,
    smearing_sigma: float,
    rho_val,
    rho_total,
    exc,
    vxc,
    kb_spherical: bool,
    wfc_by_channel,
    evals_by_channel,
) -> dict:
    from ._box_cache import require_box_cache  # noqa: PLC0415
    from ._box_energy import _assemble_dict  # noqa: PLC0415
    from ._boxes import require_boxes  # noqa: PLC0415
    from ._gpu.box_kb_act import _kb_box_device  # noqa: PLC0415
    from ._gpu.box_vloc_act import _vloc_sr_box_device  # noqa: PLC0415

    workspace = owner._open_workspace()  # type: ignore[attr-defined]
    cupy = workspace.cupy
    descriptor = require_box_cache(session)
    boxes = require_boxes(session)
    rows = concat_rows(wfc_by_channel, counts, 0, int(session.wave_count(0)))
    kinetic, band = spin_channel_terms(
        session, occupations, counts, kweights, wfc_by_channel, evals_by_channel
    )
    e_sr_d = cupy.zeros((), dtype=cupy.float64)
    e_kb_d = cupy.zeros((), dtype=cupy.float64)
    if int(rows.shape[0]) > 0:
        psi_dev = cupy.asarray(rows)
        es_dev = _vloc_sr_box_device(owner, workspace, 0, psi_dev, descriptor, boxes)
        ek_dev = _kb_box_device(owner, workspace, 0, psi_dev, kb_spherical, descriptor, boxes)
        es_n = cupy.real(cupy.sum(psi_dev.conj() * es_dev, axis=1))
        ek_n = cupy.real(cupy.sum(psi_dev.conj() * ek_dev, axis=1))
        weights_d = cupy.asarray(concat_weights(occupations, kweights, counts), dtype=cupy.float64)
        e_sr_d = cupy.dot(weights_d, es_n)
        e_kb_d = cupy.dot(weights_d, ek_n)
    rho_g_d = workspace.array("rho_g")
    volume = float(session.volume)
    npt = mesh_point_count(session)
    e_lr_d = volume * cupy.real(cupy.vdot(rho_g_d, workspace.array("vloc_lr_g")))
    e_h_d = 0.5 * volume * cupy.real(cupy.vdot(rho_g_d, workspace.array("vh_g")))
    band, xc_energy, rho_vxc = canonical_band_xc_terms(
        rho_val, rho_total, exc, vxc, volume, npt, band
    )
    packed = cupy.stack(
        [
            cupy.asarray(value, dtype=cupy.float64)
            for value in (kinetic, e_sr_d, e_lr_d, e_kb_d, e_h_d, xc_energy, band, rho_vxc)
        ]
    )
    host = cupy.asnumpy(packed)  # 唯一一次 D2H：8 × float64 = 64 B
    names = ("kinetic", "e_sr_box", "e_lr", "e_kb_box", "hartree", "xc", "band", "rho_vxc")
    parts = {name: float(value) for name, value in zip(names, host)}
    return _assemble_dict(parts, ewald_energy, entropy, smearing_sigma)


def _energy_mpi_spin(
    session: object,
    owner: object,
    occupations,
    counts,
    kweights,
    ewald_energy: float,
    entropy: float,
    smearing_sigma: float,
    rho_val,
    rho_total,
    exc,
    vxc,
    kb_spherical: bool,
    layout: dict,
    wfc_by_channel,
    evals_by_channel,
) -> dict:
    """MPI 轨：一次 ``OP_BOX_ENERGY`` 小标量 RPC + 客户端 canonical 补算 ``band``/``xc``/``rho_vxc``。

    显式拼接带由 ``temp_wfc_operand`` 走 ``OP_BOX_HPSI`` 同一打包随请求尾部下推，
    server 本地 RAII 临时替换 ``wfc(0)`` 前缀并逐位恢复（零 client ``wfc`` 读写往返）；
    其余三项（``band`` 需逐通道本征值、``xc``/``rho_vxc`` 需逐通道 ``(npt, 2)`` 网格）
    由客户端按 canonical ``_calc_energy_terms`` 补算，回复字节契约不变。
    """
    from adm.rpc import ops  # noqa: PLC0415

    from ._box_energy import _assemble_dict  # noqa: PLC0415

    if not callable(getattr(owner, "_open", None)):
        raise NotImplementedError("W3-C: calc_energy box MPI 轨需要 server _open RPC 通道")
    capacity = int(session.nband)  # type: ignore[attr-defined]
    rows = concat_rows(wfc_by_channel, counts, 0, int(session.wave_count(0)))
    weights = concat_weights(occupations, kweights, counts)
    if int(weights.size) > capacity:
        raise ValueError(
            f"两通道占据带总数 {int(weights.size)} 超过驻留 nband 容量 {capacity}"
        )
    weights_f64 = np.zeros(capacity, dtype=np.float64)
    weights_f64[: weights.size] = weights
    n_rows, operand = temp_wfc_operand(owner, rows, capacity)
    status, reply = owner._open(  # type: ignore[attr-defined]
        ops.OP_BOX_ENERGY,
        [
            0,
            int(kb_spherical),
            weights_f64,
            layout["flat_index"],
            layout["row_offsets"],
            layout["row_counts"],
            n_rows,
            operand,
        ],
    )
    if int(status) != 0 or len(reply) != len(ops.REPLY_SCHEMA[ops.OP_BOX_ENERGY]):
        raise RuntimeError(
            f"OP_BOX_ENERGY 回复异常：status=0x{int(status):04x}，字段数 {len(reply)}"
        )
    arr = np.asarray(reply[0], dtype=np.float64)
    if arr.shape != (8,):
        raise RuntimeError(f"OP_BOX_ENERGY 回复标量形状 {arr.shape} 与期望 (8,) 不符")
    _kinetic, band = spin_channel_terms(
        session, occupations, counts, kweights, wfc_by_channel, evals_by_channel
    )
    band, xc_energy, rho_vxc = canonical_band_xc_terms(
        rho_val, rho_total, exc, vxc, float(session.volume), mesh_point_count(session), band
    )
    parts = {
        "kinetic": float(arr[0]),
        "e_sr_box": float(arr[1]),
        "e_lr": float(arr[2]),
        "e_kb_box": float(arr[3]),
        "hartree": float(arr[4]),
        "xc": xc_energy,
        "band": band,
        "rho_vxc": rho_vxc,
    }
    return _assemble_dict(parts, ewald_energy, entropy, smearing_sigma)


def calc_box_energy_spin(
    session: object,
    owner: object,
    track: str,
    occupations_by_k,
    kweights,
    ewald_energy: float,
    entropy: float,
    smearing_sigma: float,
    rho_val_grid,
    rho_total_grid,
    exc_grid,
    vxc_grid,
    kb_strategy: str,
    kb_spherical: bool,
    layout: dict,
    number_of_bands,
    wfc_by_channel,
    evals_by_channel,
) -> dict:
    """``calc_energy(strategy='box', nspin=2)`` 三轨入口（ADR-0085 增补 A5/A5.1）。"""
    nk = int(session.nk)  # type: ignore[attr-defined]
    if nk != 1:
        raise ValueError(f"box nspin=2 仅支持 Γ-only（nk=1），收到 nk={nk}")
    if wfc_by_channel is None:
        raise ValueError(
            "calc_energy box nspin=2 需要 wfc_by_channel=[[wfc(ik)] per ispin]"
            "（[ispin][ik] 嵌套，与 accumulate_rho 同一契约；不猜单驻留 wfc）"
        )
    occupations = spin_channels(occupations_by_k, nk)
    counts = spin_counts(occupations, number_of_bands, nk)
    npt = mesh_point_count(session)
    rho_val, rho_total, exc, vxc = spin_grids(
        rho_val_grid, rho_total_grid, exc_grid, vxc_grid, npt
    )
    if track == "threads":
        return _energy_threads_spin(
            session, occupations, counts, kweights, ewald_energy, entropy, smearing_sigma,
            rho_val, rho_total, exc, vxc, kb_strategy, wfc_by_channel, evals_by_channel,
        )
    if track == "gpu":
        return _energy_gpu_spin(
            session, owner, occupations, counts, kweights, ewald_energy, entropy,
            smearing_sigma, rho_val, rho_total, exc, vxc, kb_spherical, wfc_by_channel,
            evals_by_channel,
        )
    return _energy_mpi_spin(
        session, owner, occupations, counts, kweights, ewald_energy, entropy, smearing_sigma,
        rho_val, rho_total, exc, vxc, kb_spherical, layout, wfc_by_channel, evals_by_channel,
    )


__all__ = [
    "calc_box_energy_spin",
    "canonical_band_xc_terms",
    "concat_occ",
    "concat_rows",
    "concat_weights",
    "flat_rows",
    "resident_rows",
    "spin_channel_terms",
    "spin_channels",
    "spin_counts",
    "spin_grids",
    "temp_wfc_operand",
]
