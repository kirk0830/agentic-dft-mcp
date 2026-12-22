"""GPU 轨 box 力 device 装配（wave-25/G8；ADR-0077 D7.2 part1-only；ADR-0078 D3/D8/D10/D11）。

**一句话**：``forces(strategy="box")`` 的 GPU 支——局域/NLCC form-factor 力复用
:func:`adm.scf.forces_gpu.calc_form_factor_force`（消费 G5 借用 ``rho_g``/``vxc_g`` 的 device view，
``rho`` 零拷贝零 FFT）；KB 非局域力用 G6c ψ 上球＋G7 球求积＋G2 ``box_beta_y_gradient`` 梯度表
device 切片组装盒 A/u，走新 cupy 二次型 :func:`adm.scf.forces_gpu.calc_nonlocal_force_box`
（镜像 C++ ``forces.cpp:252-334`` ``accumulate_nonlocal_force``）；Ewald 小表 numpy 豁免
（:func:`adm.scf.forces.calc_force_ewald`，与 canonical 同输入）。**叶子返 host** ``(natom, 3)``
（caller-owned）。

**part1-only（ADR-0077 D7.2）**：力位置依赖全在既有显式代数（相位 ``e^{−iG·R_a}``、KB 盒求积
``u = −∫∇(β·Y)ψ``）；box 只供近似场（borrow ρ/v_xc、盒求积 A/u），力学代数与 CPU box 力
（``forces.cpp:870-1082`` ``calc_forces_box``）同式；vs canonical 差异仅场来源＋KB 盒求积一项。

**零新求积/零第二套力核（机制 G）**：ψ 上球＝G6c ``_psi_points``；求积＝G7 ``integrate_boxes``
（band-chunk）；β·Y 球表/球权/∇β·Y 梯度表＝G2 device 槽零拷贝 view（**免 host 快照**——消
``_box_cache.box_beta_y_gradient`` 的 gpu ``_snapshot`` 路）；列选＝描述符预计算
``kb_flat_index``（权威，禁第二置换表）。新 cupy 核 ``calc_nonlocal_force_box`` 只做盒 A/u 的
C 二次型（与 canonical ``calc_nonlocal_force_at_k`` 的 ``(G+k)`` 倒空间梯度路代数不同）。

**通道布局对账缝（I53 唯一新守卫）**：盒 A/u 列序是 KB 列序（``kb_flat_index`` 按
``mapping.tuple_of`` 权威选行）；GPU 通道布局权威是 ``species_channel_layout``（hotops:401）
＋ ``mapping.type_column_offsets``。本模块核验 ``species_index`` ＝ mapping 物种聚簇序（hotops
同口径）、``angular_by_species`` ＝ 逐物种 l 表、各物种通道宽度
``Σ_l (2l+1)·natom_κ·nrdl`` ＝ 列块宽、列块总秩 ＝ ``kb_flat_index`` 长 ＝ ``kb_c_block`` 块
偏移末项 ＝ ``projection`` 行数；任一不符显式 ``ValueError``（禁错位读 P/A/u）。

**数据面（ADR-0056 / ADR-0078 D7/D8/D10）**：borrow ``rho`` 是驻留 ``rho_g`` device 零拷贝
view（零 FFT；对 canonical 每力一次 cuFFT 的 ``density_g`` 槽）；``vxc`` 由 G5 借用 device PZ
＋cuFFT 一次；β·Y 球表/梯度表/球权全程 device 直取；射影/梯度与力累加全 device；唯一 G 规模
D2H 零（Ewald 几何小表与叶子力 ``(natom, 3)`` 属既定小表豁免）；求积瞬态按带块（``BAND_CHUNK``，
峰值入 ``box_quadrature_peak_bytes``）；``projection``/``gradient`` 是 ``(rank, nband)``
小数组；禁 ``ng×ng``。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from adm.scf import forces_gpu
from adm.scf.forces import calc_force_ewald

from .._pwproj import session_mapping
from .box_kb_act import _psi_points
from .box_quadrature import (
    BAND_CHUNK,
    integrate_boxes,
    spherical_blocks,
    spherical_gradient_blocks,
)
from .pwproj import species_channel_layout

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

__all__ = ["forces_box", "kb_box_projection_gradient"]


def _channel_layouts(mapping: object, species_count: int) -> tuple[list, list[int]]:
    """逐物种 KB 通道布局＋列块偏移对账（盒 A/u 列序 ↔ GPU 通道布局权威）。"""
    offsets = [int(value) for value in mapping.type_column_offsets]
    if len(offsets) != species_count + 1 or offsets[0] != 0:
        raise ValueError(
            f"mapping.type_column_offsets {offsets} 与物种数 {species_count} 不自洽"
        )
    layouts = []
    cursor = 0
    for kappa in range(species_count):
        atoms, channels, levels = species_channel_layout(mapping, kappa)
        width = sum(
            (2 * int(level) + 1) * int(atoms) * int(nrdl) for level, nrdl in channels
        )
        if offsets[kappa] != cursor or offsets[kappa + 1] - offsets[kappa] != int(width):
            raise ValueError(
                f"物种 {kappa} 的 KB 通道布局秩 {width} 与 mapping 列块偏移 "
                f"[{offsets[kappa]}, {offsets[kappa + 1]}) 不一致（盒 A/u 列序对账失败）"
            )
        cursor += int(width)
        layouts.append(
            (int(atoms), [(int(level), int(count)) for level, count in channels], levels)
        )
    if cursor != offsets[-1] or cursor != int(mapping.rank):
        raise ValueError(
            f"通道布局总秩 {cursor} != mapping.rank {int(mapping.rank)} / "
            f"偏移末项 {offsets[-1]}"
        )
    return layouts, offsets


def _check_species(
    layouts: Sequence[object],
    species_index: object,
    angular_by_species: object,
    presence: object,
    workspace: object,
    offsets: Sequence[int],
) -> tuple[NDArray[np.int64], list[list[tuple[int, int]]], list[int]]:
    """物种分组/通道表/块偏移对账（hotops 同口径＋盒 A/u 列序缝）；返回分组/通道/原子数。"""
    nspecies = len(layouts)
    if int(workspace.nspecies) != nspecies:
        raise ValueError(
            f"通道布局物种数 {nspecies} != allocate_forces 的 {int(workspace.nspecies)}"
        )
    cluster = np.concatenate(
        [
            np.full(int(atoms), kappa, dtype=np.int64)
            for kappa, (atoms, _channels, _levels) in enumerate(layouts)
        ]
    )
    index = np.asarray(species_index, dtype=np.int64).reshape(-1)
    if index.size == 0 and nspecies == 1:
        index = cluster
    if not np.array_equal(index, cluster):
        raise ValueError(
            "species_index 与 mapping 物种聚簇序不一致（KB 盒 A/u 列序的前提；禁错位读 P）"
        )
    momenta = [np.asarray(item, dtype=np.int32).reshape(-1) for item in angular_by_species]
    if len(momenta) != nspecies:
        raise ValueError(
            f"angular_by_species 的物种数 {len(momenta)} != 通道布局物种数 {nspecies}"
        )
    for kappa, (_atoms, _channels, levels) in enumerate(layouts):
        if not np.array_equal(momenta[kappa], levels):
            raise ValueError(
                f"物种 {kappa} 的 angular_by_species {momenta[kappa].tolist()} != "
                f"mapping 通道 l 表 {levels.tolist()}"
            )
    flags = np.asarray(presence, dtype=np.uint8).reshape(-1)
    stored = np.asarray(workspace.presence, dtype=np.uint8)
    if flags.size != nspecies or not np.array_equal(flags, stored):
        raise ValueError(
            f"presence {flags.tolist()} 与 allocate_forces 记录的 {stored.tolist()} 不一致"
        )
    block_offsets = [int(value) for value in workspace.kb_c_block_offsets]
    if block_offsets != [int(value) for value in offsets]:
        raise ValueError(
            f"kb_c_block 块偏移 {block_offsets} != mapping 物种列偏移 {list(offsets)}"
            "（盒 A/u 列序对账）"
        )
    return (
        cluster,
        [list(channels) for _atoms, channels, _levels in layouts],
        [int(atoms) for atoms, _channels, _levels in layouts],
    )


def kb_box_projection_gradient(
    owner: object, descriptor: dict, occupation: object
) -> tuple[object, object]:
    """盒 KB 全局 A/u 的 device 版（CPU ``_forces_box._kb_box_projection_gradient`` 对应物）。

    ψ 上球＝G6c ``_psi_points``（G4 device 场＋G7 ``upload_points``）；β·Y 球表/球权＝G7
    ``spherical_blocks``、∇β·Y 梯度表＝:func:`spherical_gradient_blocks`（G2 槽 device view，
    **免 host 快照**）；两档 W1 多行求积＝G7 ``integrate_boxes``（A 档 β·Y；u 档梯度表并取负 =
    分部积分 ``u = −∫∇(β·Y)ψ``）；列选＝描述符预计算 ``kb_flat_index``（权威，禁第二置换表）。
    返回 device ``(rank, nband)`` / ``(rank, nband, 3)``（源行主序 = KB 列序）。
    """
    workspace = owner._open_workspace()
    cupy = workspace.cupy
    occupied = np.asarray(occupation, dtype=np.float64).reshape(-1)
    nband = int(occupied.size)
    flat_index = np.asarray(descriptor["kb_flat_index"], dtype=np.int64)
    rank = int(flat_index.size)
    if nband == 0 or rank == 0:
        return (
            cupy.zeros((rank, nband), dtype=cupy.complex128),
            cupy.zeros((rank, nband, 3), dtype=cupy.complex128),
        )
    coefficients = workspace.array("wfc", 0)
    if coefficients.ndim != 2 or int(coefficients.shape[0]) < nband:
        raise ValueError(
            f"驻留 wfc(0) 形状 {tuple(coefficients.shape)} 不足以提供占据带数 {nband}"
        )
    psi_points = _psi_points(owner, workspace, 0, coefficients[:nband], descriptor)
    f_blocks, weight_blocks = spherical_blocks(workspace, descriptor)
    grad_blocks = spherical_gradient_blocks(workspace, descriptor)
    flat_a = integrate_boxes(workspace, psi_points, f_blocks, weight_blocks, band_chunk=BAND_CHUNK)
    flat_g = integrate_boxes(
        workspace, psi_points, grad_blocks, weight_blocks, band_chunk=BAND_CHUNK
    )
    index = cupy.asarray(flat_index)
    columns = (index * 3)[:, None] + cupy.arange(3, dtype=cupy.int64)
    projection = cupy.ascontiguousarray(flat_a[:, index].T)
    gradient = -flat_g[:, columns.reshape(-1)].reshape(nband, rank, 3).transpose(1, 0, 2)
    return projection, cupy.ascontiguousarray(gradient)


def forces_box(
    session: object,
    owner: object,
    descriptor: dict,
    rho_g: object,
    vxc_g: object | None,
    species_index: NDArray[np.int32],
    angular_by_species: object,
    presence: NDArray[np.uint8],
    occupation: object,
    k_weight: float,
    alpha: float,
) -> tuple[object, NDArray[np.float64]]:
    """GPU box 力 device 装配（叶子返 host ``(natom, 3)``；status = ``ForcesStatus`` 枚举）。

    ``rho_g``/``vxc_g`` 是 G5 借用（``_box_borrow.get_or_gather``）的 device 场：``rho`` 零拷贝
    device view（零 FFT），``vxc`` 设备 PZ＋cuFFT 一次；有芯物种（``presence`` 非零）而 ``vxc_g``
    缺 ⇒ 返回 ``ForcesStatus.MISSING_VXC``（镜像 ``forces.cpp:967-969``，不静默算错）。局域/NLCC
    复用 ``forces_gpu.calc_form_factor_force``；KB 盒二次型走 ``calc_nonlocal_force_box``；Ewald 走
    与 canonical 同一 :func:`adm.scf.forces.calc_force_ewald`（``alpha<=0`` 自动哨兵同
    ``src/scf/ewald.cpp:526``）。
    """
    workspace = owner._open_workspace()
    cupy = workspace.cupy
    workspace.require("setup", "eigensolve", "kb", "forces")
    mapping = session_mapping(session)
    species_count = int(workspace.nspecies)
    layouts, offsets = _channel_layouts(mapping, species_count)
    rank = int(offsets[-1])
    flat_count = int(np.asarray(descriptor["kb_flat_index"], dtype=np.int64).size)
    if flat_count != rank:
        raise ValueError(
            f"盒 A/u 列数（kb_flat_index 长 {flat_count}）!= mapping KB 列块总秩 {rank}"
        )
    cluster, channels, atoms_by_species = _check_species(
        layouts, species_index, angular_by_species, presence, workspace, offsets
    )
    flags = np.asarray(workspace.presence, dtype=np.uint8)
    natom = int(workspace.natom)
    volume = float(owner._layout.volume)
    if bool(np.any(flags != 0)) and vxc_g is None:
        status = owner._status("ForcesStatus", "MISSING_VXC")
        return status, np.zeros((natom, 3), dtype=np.float64)
    positions = workspace.array("positions")
    g_cart = workspace.array("g_cart")
    force = np.zeros((natom, 3), dtype=np.float64)
    start = 0
    for kappa, (atoms, _species_channels, _levels) in enumerate(layouts):
        subset = positions[start : start + atoms]
        force[start : start + atoms] += forces_gpu.calc_form_factor_force(
            subset, g_cart, rho_g, workspace.array("vloc_form_factor", kappa), volume
        )
        if int(flags[kappa]) != 0:
            force[start : start + atoms] += forces_gpu.calc_form_factor_force(
                subset, g_cart, vxc_g, workspace.array("core_form_factor", kappa), volume
            )
        start += atoms
    projection, gradient = kb_box_projection_gradient(owner, descriptor, occupation)
    blocks = [
        workspace.array("kb_c_block", kappa).reshape(
            offsets[kappa + 1] - offsets[kappa], offsets[kappa + 1] - offsets[kappa]
        )
        for kappa in range(species_count)
    ]
    force += forces_gpu.calc_nonlocal_force_box(
        projection,
        gradient,
        blocks,
        offsets,
        channels,
        atoms_by_species,
        cluster,
        occupation,
        float(k_weight),
        volume,
    )
    splitting = float(alpha)
    force += calc_force_ewald(
        owner._layout.lattice,
        cupy.asnumpy(positions),
        cupy.asnumpy(workspace.array("charges")),
        float(workspace.cutoff_rho_hartree),
        alpha=None if not splitting > 0.0 else splitting,
    )
    return owner._status("ForcesStatus", "OK"), force
