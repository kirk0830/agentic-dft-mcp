"""GPU 轨 KB 小盒 act（``kb`` 的 ``box_uniform`` / ``box_spherical``）的 device 编排（wave-25/G6c）。

**一句话**：把 ``_expression_box`` 的两个 KB 小盒 act 在 GPU 轨接到 device 全链——ψ 系数上盒
（G4/G6a ``_psi_field_device`` → 盒点 gather / Hermite 上盒，或 G4 场 → G7 ``upload_points`` 上
球格点）→ G7 ``integrate_boxes`` 多行求积（f = G2 ``box_beta_y_*`` 实表 device 零拷贝视图、w =
G1/G2 格点权 device 视图、band-chunk）→ 描述符预计算 ``kb_flat_index`` gather 装配 becp（device）
→ ``hamiltonian_gpu.hpsi_kb(becp_input=…)`` 注入缝（``(1/Ω)·P·(C·becp)``，``kb_p`` /
``kb_c_block`` device 直取）→ **叶子返 host numpy**（G6a compose 合同，禁动 compose）。

**零新数值核（机制 G）**：上盒＝G4 Hermite stencil / G6a device 场；求积＝G7 ``integrate_boxes``
（混合档 f64×c128 实标量乘语义、共轭第一参数）；becp 行映射＝描述符 ``kb_flat_index``（setup 期
权威，禁第二置换表）；KB GEMV＝``hamiltonian_gpu.hpsi_kb`` 的 ``becp_input`` 缝（与 numpy
``hpsi_kb_blocks`` 同契约同算法，``1/Ω`` 只乘一次）。act 期零样条构造/零几何解码/零表重建
（消费 G2 表 + G4 stencil + G7 核，计数法钉死，禁计时）。

**数据面（ADR-0056 / ADR-0078 D4/D8/D10）**：act 内全 device；唯一 H2D 是 caller 的 batch 操作数
与小索引 ``kb_flat_index``（O(rank)），唯一 D2H 是叶子结果 ``(nband, ng)``。``kb_p``（ng×rank）、
``kb_c_block`` 与块列偏移**device 直取**（免 ``_gpu/accessors.py`` 的 host 快照）；becp
``(nband, rank)`` 是瞬态 device 小数组（不新增驻留槽）；求积瞬态按带块（G7 D8 ``BAND_CHUNK``）；
全程禁 ``ng×ng``。

**与 threads 轨的已定差异（I52②，N2 闭合）**：s=1 命中驻留 wfc 的 CPU 路走 ``ensure_psinkr``
惰性块（同标签零 iFFT）；GPU 轨 N2 起同样消费 device psinkr 惰性块（``_gpu/psinkr.py``，标签
``(ik, first_band, nbands, wfc_version)``，同 wfc_version 零 iFFT），仅 s≥2 / 非驻留 batch 仍走
G4 ``_psi_field_device``（每 act 一次 cuFFT ifft）。CPU 的 act 缓存（同 act 内 ψ 盒值共享）属
host 组合层优化，GPU 轨不建。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from adm.scf.hamiltonian_gpu import hpsi_kb

from .box_quadrature import (
    BAND_CHUNK,
    integrate_boxes,
    spherical_blocks,
    uniform_blocks,
    upload_points,
)
from .box_vloc_act import _psi_boxes_device, _psi_field_device
from .psinkr import ensure_psinkr_device, resident_offset_device

if TYPE_CHECKING:
    from numpy.typing import NDArray

__all__ = ["kb_box_spherical", "kb_box_uniform"]


def _check_width(workspace: object, ik: int, values: NDArray, strategy: str) -> None:
    """batch 列数须等于第 ``ik`` 个 k 的行数（device 槽 ``kb_p`` 行元数据，零快照）。"""
    rows = int(workspace.array("kb_p", int(ik)).shape[0])  # type: ignore[attr-defined]
    if int(values.shape[1]) != rows:
        raise ValueError(
            f"kb box_{strategy} act 的 batch 列数 {int(values.shape[1])} != 第 {int(ik)} 个 k "
            f"的行数 {rows}"
        )


def _psi_field_kb(owner: object, workspace: object, ik: int, batch_dev, descriptor: dict):
    """kb act s=1 命中路：batch == 驻留 ``wfc(ik)`` 连续行且 ``refine=1`` ⇒ device psinkr 惰性块
    （同 wfc_version 零 iFFT，G6c batch 口径）；其余（s≥2 / 非驻留 batch）沿用 G4 ``_psi_field_device``。
    """
    if int(descriptor["stencil_grid_refine"]) == 1 and int(batch_dev.shape[0]) > 0:
        shape = tuple(int(axis) for axis in descriptor["stencil_grid_shape"])
        grid = tuple(int(axis) for axis in workspace.layout.grid_shape)
        if shape == grid:
            offset = resident_offset_device(workspace, int(ik), batch_dev)
            if offset is not None:
                return ensure_psinkr_device(
                    owner, workspace, int(ik), offset, int(batch_dev.shape[0])
                )
    return _psi_field_device(owner, workspace, int(ik), batch_dev, descriptor)


def _psi_points(owner: object, workspace: object, ik: int, batch_dev, descriptor: dict):
    """ψ 系数（device）→ 球格点值（device）：实空间场（s=1 命中路 psinkr 惰性块 / 其余 G4 一/零填充
    cuFFT）＋ G7 ``upload_points``。

    不调 G7 host 叶子 ``upload_grid_to_spherical``（那会把整批球格点值落 host 再由求积上传回
    device）：改直调它的两个组成原语，保持 act 内全 device（叶子只在 becp/hpsi 结果处）。
    """
    field = _psi_field_kb(owner, workspace, int(ik), batch_dev, descriptor)
    shape = tuple(int(axis) for axis in descriptor["stencil_grid_shape"])
    return upload_points(workspace, field, shape)


def _becp(workspace: object, descriptor: dict, values_dev, f_blocks, weight_blocks):
    """becp 装配（device）：G7 多行求积（逐盒行相接）→ ``kb_flat_index`` 列选（O(rank) 小索引）。"""
    cupy = workspace.cupy  # type: ignore[attr-defined]
    flat = integrate_boxes(
        workspace, values_dev, f_blocks, weight_blocks, band_chunk=BAND_CHUNK
    )
    index = cupy.asarray(np.asarray(descriptor["kb_flat_index"], dtype=np.int64))
    return flat[:, index]


def _coupling_device(workspace: object) -> tuple[list, list[int]]:
    """逐物种耦合块 + 块列偏移 device 直取（同 ``GpuSession._operator`` 口径；禁 host 快照）。

    块是驻留扁平槽 ``rank_κ²`` 行主序（``hpsi_kb`` 自行 reshape/校验块形与偏移前缀和）。
    """
    return workspace.arrays("kb_c_block"), [  # type: ignore[attr-defined]
        int(value) for value in workspace.kb_c_block_offsets  # type: ignore[attr-defined]
    ]


def _apply_kb(owner: object, workspace: object, ik: int, batch_dev, becp_dev):
    """KB 矩阵自由 GEMV（``hamiltonian_gpu.hpsi_kb`` 注入缝）：``(1/Ω)·P·(C·becp)``。"""
    projectors = workspace.array("kb_p", int(ik))  # type: ignore[attr-defined]
    rank = int(becp_dev.shape[1])
    if projectors.ndim != 2 or int(projectors.shape[1]) != rank:
        raise ValueError(
            f"kb_p(ik={int(ik)}) 形状 {tuple(projectors.shape)} 与 mapping 的 KB 秩 {rank} 不符"
        )
    blocks, offsets = _coupling_device(workspace)
    volume = float(owner._layout.volume)  # type: ignore[attr-defined]
    return hpsi_kb(
        batch_dev, projectors, blocks, offsets, volume, becp_input=becp_dev
    )


def _host_result(cupy, result, single: bool) -> NDArray:
    """叶子返 host（G6a compose 合同）：唯一一次 device→host。"""
    host = np.asarray(cupy.asnumpy(result), dtype=np.complex128)
    return host[0] if single else host


def kb_box_uniform(session: object, ik: int, batch, sphere_index) -> np.ndarray:
    """GPU 轨 ``kb`` 的 ``box_uniform`` act（device 全链、叶子返 host）。

    ``require_boxes`` → ``require_box_cache``（指纹守卫沿 CPU）→ ψ 上盒（s=1 命中路 device
    psinkr 惰性块 / 其余 G6a ``_psi_field_device`` ＋ ``_psi_boxes_device``：节点对齐 gather /
    Hermite 上盒）→ G1 ``box_grid_weights`` 切片 ＋ G2 ``box_beta_y_uniform`` 表 view（G7
    ``uniform_blocks``）→ G7 ``integrate_boxes`` → ``kb_flat_index`` gather →
    ``hpsi_kb(becp_input=…)``。
    """
    del sphere_index  # GPU 恒等行序：球内行序由驻留 device 表决定，与 host 入参无关
    from .._box_cache import require_box_cache  # noqa: PLC0415（避开导入环）
    from .._boxes import require_boxes  # noqa: PLC0415
    from .._expression_box import _normalize_batch  # noqa: PLC0415

    owner = getattr(session, "_impl", session)
    boxes = require_boxes(session)
    descriptor = require_box_cache(session)
    workspace = owner._open_workspace()  # type: ignore[attr-defined]
    cupy = workspace.cupy
    values, single = _normalize_batch(batch)
    _check_width(workspace, int(ik), values, "uniform")
    batch_dev = cupy.asarray(values)
    field = _psi_field_kb(owner, workspace, int(ik), batch_dev, descriptor)
    psi_boxes = _psi_boxes_device(owner, workspace, field, descriptor, boxes)
    counts = [int(entry) for entry in boxes["grid_npt"]]
    f_blocks, weight_blocks = uniform_blocks(workspace, descriptor, counts)
    becp = _becp(workspace, descriptor, psi_boxes, f_blocks, weight_blocks)
    result = _apply_kb(owner, workspace, int(ik), batch_dev, becp)
    return _host_result(cupy, result, single)


def kb_box_spherical(session: object, ik: int, batch, sphere_index) -> np.ndarray:
    """GPU 轨 ``kb`` 的 ``box_spherical`` act（device 全链、叶子返 host）。

    ``require_boxes`` → ``require_box_cache`` → ``spherical_grid_descriptor``（球格点未 setup 显式
    指路 ``allocate_boxes``）→ ψ 上球格点（G4 device 场 ＋ G7 ``upload_points``：G2 球格点 stencil
    槽与 G4 同一 Hermite 核）→ G2 ``box_spherical_weights`` ＋ ``box_beta_y_spherical`` 物种行表
    view（G7 ``spherical_blocks``）→ G7 ``integrate_boxes`` → ``kb_flat_index`` gather →
    ``hpsi_kb(becp_input=…)``。
    """
    del sphere_index  # GPU 恒等行序：球内行序由驻留 device 表决定，与 host 入参无关
    from .._box_cache import require_box_cache  # noqa: PLC0415（避开导入环）
    from .._boxes import require_boxes, spherical_grid_descriptor  # noqa: PLC0415
    from .._expression_box import _normalize_batch  # noqa: PLC0415

    owner = getattr(session, "_impl", session)
    require_boxes(session)
    descriptor = require_box_cache(session)
    spherical_grid_descriptor(session)  # 球格点未 setup ⇒ 显式报错指路 allocate_boxes
    workspace = owner._open_workspace()  # type: ignore[attr-defined]
    cupy = workspace.cupy
    values, single = _normalize_batch(batch)
    _check_width(workspace, int(ik), values, "spherical")
    batch_dev = cupy.asarray(values)
    psi_points = _psi_points(owner, workspace, int(ik), batch_dev, descriptor)
    f_blocks, weight_blocks = spherical_blocks(workspace, descriptor)
    becp = _becp(workspace, descriptor, psi_points, f_blocks, weight_blocks)
    result = _apply_kb(owner, workspace, int(ik), batch_dev, becp)
    return _host_result(cupy, result, single)
