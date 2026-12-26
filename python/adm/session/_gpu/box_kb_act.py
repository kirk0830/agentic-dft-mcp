"""GPU 轨 KB 小盒 act（``kb`` 的 ``box_uniform`` / ``box_spherical``）的 device 编排（W1-B2）。

**一句话**：实现配对 ``Q†DQ`` 厄米 KB 盒算符——ψ 系数上盒/上球格点（G4/G6a ``_psi_field_device``
→ 盒点 gather / Hermite 上盒，或 G4 场 → G7 ``upload_points`` 上球格点）→ G7 ``integrate_boxes``
带权求积（f = G2 ``box_beta_y_*`` 实表 device 零拷贝视图、w = G1/G2 格点权 device 视图）→
``kb_flat_index`` gather 装配 bra ``A`` → ``hamiltonian_gpu.apply_kb_d_blocks_device`` 逐块施加
``D`` 得 ``dA`` → 精确伴随散射 ``T†`` ＋逐盒 ``B·w`` 得 ``box_field`` → 共享 device ``Wᵀ``
（``accumulate_boxes_from_grid`` + 单次前向 cuFFT + 取 stencil 行，乘 ``C_kb = n_grid/Ω``）
→ **叶子返 host numpy**（G6a compose 合同，禁动 compose）。

**零新数值核（机制 G）**：上盒＝G4 Hermite stencil / G6a device 场；求积＝G7 ``integrate_boxes``
（混合档 f64×c128 实标量乘语义）；D 块＝``apply_kb_d_blocks_device``（与 ``hpsi_kb`` 同一纯函数）；
``Wᵀ``＝``_gpu/box_vloc_act._w_adjoint_to_rows_device``（与 ``vloc_sr_box`` 同一尾链，uniform 用
``_upload_stencil_tables``、spherical 用 ``spherical_upload_*`` 球表）。禁 canonical KB GEMV
ket 回传，禁物化全 D 或 ``ng×ng``，act 期零样条构造/零几何解码/零表重建。

**数据面（ADR-0056 / ADR-0078 D4/D8/D10）**：act 内全 device；唯一 H2D 是 caller 的 batch 操作数
与小索引 ``kb_flat_index``（O(rank)），唯一 D2H 是叶子结果 ``(nband, ng)``；``kb_c_block`` 与块
列偏移 device 直取。``A``/``dA``/``flat_sum``/``box_field`` 为瞬态小数组（``(nband, rank)`` 与
``(nband, Σnpt_box)``，几 MB 级）；求积瞬态按带块（G7 D8 ``BAND_CHUNK``）。

**与 threads 轨的已定差异（I52②，N2 闭合）**：s=1 命中驻留 wfc 的 CPU 路走 ``ensure_psinkr``
惰性块（同标签零 iFFT）；GPU 轨 N2 起同样消费 device psinkr 惰性块（``_gpu/psinkr.py``，标签
``(ik, first_band, nbands, wfc_version)``，同 wfc_version 零 iFFT），仅 s≥2 / 非驻留 batch 仍走
G4 ``_psi_field_device``（每 act 一次 cuFFT ifft）。CPU 的 act 缓存（同 act 内 ψ 盒值共享）属
host 组合层优化，GPU 轨不建。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from adm.scf.hamiltonian_gpu import apply_kb_d_blocks_device

from .box_quadrature import (
    BAND_CHUNK,
    integrate_boxes,
    spherical_blocks,
    uniform_blocks,
    upload_points,
)
from .box_spectral_act import _gpu_stencil_rows, _upload_stencil_tables
from .box_vloc_act import _psi_boxes_device, _psi_field_device, _w_adjoint_to_rows_device
from .psinkr import ensure_psinkr_device, resident_offset_device

if TYPE_CHECKING:
    from numpy.typing import NDArray

__all__ = ["kb_box_spherical", "kb_box_uniform"]


def _check_width(rows: int, values: NDArray, strategy: str, ik: int) -> None:
    """batch 列数须等于第 ``ik`` 个 k 的球内行数（stencil 行表元数据，零 ``kb_p`` 访问）。"""
    if int(values.shape[1]) != int(rows):
        raise ValueError(
            f"kb box_{strategy} act 的 batch 列数 {int(values.shape[1])} != 第 {int(ik)} 个 k "
            f"的行数 {int(rows)}"
        )


def _batch_device(session: object, owner: object, workspace: object, ik: int, values: NDArray):
    """驻留 ``wfc(ik)`` 命中则零 H2D 切片，否则上传显式 batch（同 ``vloc_sr_box``）。"""
    from .._expression_box import _resident_wfc_offset  # noqa: PLC0415（避开导入环）

    cupy = workspace.cupy
    offset = _resident_wfc_offset(session, int(ik), values)
    if offset is not None:
        bands = int(values.shape[0])
        return workspace.array("wfc", int(ik))[offset : offset + bands]
    return cupy.asarray(np.ascontiguousarray(values, dtype=np.complex128))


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
    device）：改直调它的两个组成原语，保持 act 内全 device（叶子只在结果处）。
    """
    field = _psi_field_kb(owner, workspace, int(ik), batch_dev, descriptor)
    shape = tuple(int(axis) for axis in descriptor["stencil_grid_shape"])
    return upload_points(workspace, field, shape)


def _flat_and_a(workspace: object, descriptor: dict, values_dev, f_blocks, weight_blocks):
    """一次求积得 ``flat``，再按 ``kb_flat_index`` gather 得 bra ``A``（device；禁重复求积）。"""
    cupy = workspace.cupy  # type: ignore[attr-defined]
    flat = integrate_boxes(
        workspace, values_dev, f_blocks, weight_blocks, band_chunk=BAND_CHUNK
    )
    index = cupy.asarray(np.asarray(descriptor["kb_flat_index"], dtype=np.int64))
    return flat, flat[:, index]


def _becp(workspace: object, descriptor: dict, values_dev, f_blocks, weight_blocks):
    """becp 装配（device）：G7 多行求积（逐盒行相接）→ ``kb_flat_index`` 列选（O(rank) 小索引）。"""
    return _flat_and_a(workspace, descriptor, values_dev, f_blocks, weight_blocks)[1]


def _coupling_device(workspace: object) -> tuple[list, list[int]]:
    """逐物种耦合块 + 块列偏移 device 直取（同 ``GpuSession._operator`` 口径；禁 host 快照）。"""
    return workspace.arrays("kb_c_block"), [  # type: ignore[attr-defined]
        int(value) for value in workspace.kb_c_block_offsets  # type: ignore[attr-defined]
    ]


def _kb_box_q_dagger_d_q(
    owner: object,
    workspace: object,
    ik: int,
    descriptor: dict,
    psi_points,
    f_blocks,
    weight_blocks,
    upload_tables,
    *,
    spherical: bool,
):
    """配对 ``Q†DQ``（device 全链）：bra → 逐物种 D → 精确伴随散射 → 逐盒 T† → 共享 Wᵀ。"""
    cupy = workspace.cupy  # type: ignore[attr-defined]
    _flat, overlaps = _flat_and_a(
        workspace, descriptor, psi_points, f_blocks, weight_blocks
    )
    blocks, offsets = _coupling_device(workspace)
    d_a = apply_kb_d_blocks_device(
        cupy, overlaps, blocks, offsets, rank=int(overlaps.shape[1])
    )

    flat_index = np.asarray(descriptor["kb_flat_index"], dtype=np.int64)
    rows = [int(block.shape[0]) for block in f_blocks]
    total_flat_rows = sum(rows)
    if (
        int(flat_index.size) == total_flat_rows
        and int(np.unique(flat_index).size) == total_flat_rows
    ):
        # 置换（正常原子盒一一对应）：flat[r] = d_a[inv_perm[r]]，一次 device gather
        flat_sum = d_a[:, cupy.asarray(np.argsort(flat_index))]
    else:
        # 非置换回退：确定性逐列累加，保证一对多同样精确
        flat_sum = cupy.zeros((int(d_a.shape[0]), total_flat_rows), dtype=cupy.complex128)
        cupy.add.at(flat_sum, (slice(None), cupy.asarray(flat_index)), d_a)

    contribs = []
    row_off = 0
    for box, nrow in enumerate(rows):
        contribs.append(
            (flat_sum[:, row_off : row_off + nrow] @ f_blocks[box])
            * weight_blocks[box][None, :]
        )
        row_off += nrow
    box_field = cupy.concatenate(contribs, axis=1)

    shape = tuple(int(axis) for axis in descriptor["stencil_grid_shape"])
    weights, offsets_dev = upload_tables
    field_rows = _w_adjoint_to_rows_device(
        cupy,
        owner,
        box_field,
        shape,
        descriptor["stencil_grid_refine"],
        int(ik),
        weights,
        offsets_dev,
        spherical=spherical,
    )
    c_kb = float(np.prod(np.asarray(shape, dtype=np.int64))) / float(owner._layout.volume)
    return c_kb * field_rows


def _kb_box_device(
    owner: object,
    workspace: object,
    ik: int,
    psi_dev,
    kb_spherical: bool,
    descriptor: dict | None = None,
    boxes: dict | None = None,
):
    """device ``ψ (nband, ng_w)`` → device ``H_kb_box ψ (nband, ng_w)``（盒 Hψ 内环复用 ``Q†DQ`` 尾链）。

    与公开叶共享 ``_kb_box_q_dagger_d_q``（禁第二套 ``Q†DQ``），但直接对传入 ``psi_dev`` 走
    ``_psi_field_device``：不读驻留 ``wfc``、不触发 psinkr 惰性块副作用，内环零 D2H。
    """
    from .._box_cache import require_box_cache  # noqa: PLC0415（避开导入环）
    from .._boxes import require_boxes  # noqa: PLC0415

    cupy = workspace.cupy  # type: ignore[attr-defined]
    if descriptor is None:
        descriptor = require_box_cache(owner)
    if boxes is None:
        boxes = require_boxes(owner)
    batch_dev = cupy.asarray(psi_dev, dtype=cupy.complex128)
    if batch_dev.ndim == 1:
        batch_dev = batch_dev[None, :]
    field = _psi_field_device(owner, workspace, int(ik), batch_dev, descriptor)
    shape = tuple(int(axis) for axis in descriptor["stencil_grid_shape"])
    if kb_spherical:
        points = upload_points(workspace, field, shape)
        f_blocks, weight_blocks = spherical_blocks(workspace, descriptor)
        upload_tables = (
            workspace.array("spherical_upload_weights"),
            workspace.array("spherical_upload_offsets"),
        )
    else:
        points = _psi_boxes_device(owner, workspace, field, descriptor, boxes)
        counts = [int(entry) for entry in boxes["grid_npt"]]
        f_blocks, weight_blocks = uniform_blocks(workspace, descriptor, counts)
        upload_tables = _upload_stencil_tables(workspace)
    return _kb_box_q_dagger_d_q(
        owner,
        workspace,
        int(ik),
        descriptor,
        points,
        f_blocks,
        weight_blocks,
        upload_tables,
        spherical=bool(kb_spherical),
    )


def _host_result(cupy, result, single: bool) -> NDArray:
    """叶子返 host（G6a compose 合同）：唯一一次 device→host。"""
    host = np.asarray(cupy.asnumpy(result), dtype=np.complex128)
    return host[0] if single else host


def kb_box_uniform(session: object, ik: int, batch, sphere_index) -> np.ndarray:
    """GPU 轨 ``kb`` 的 ``box_uniform`` act：配对 ``Q†DQ`` 厄米盒算符（device 全链、叶子返 host）。"""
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
    shape = tuple(int(axis) for axis in descriptor["stencil_grid_shape"])
    rows = _gpu_stencil_rows(owner, int(ik), int(descriptor["stencil_grid_refine"]), shape)
    _check_width(int(rows.size), values, "uniform", int(ik))
    batch_dev = _batch_device(session, owner, workspace, int(ik), values)
    field = _psi_field_kb(owner, workspace, int(ik), batch_dev, descriptor)
    psi_boxes = _psi_boxes_device(owner, workspace, field, descriptor, boxes)
    counts = [int(entry) for entry in boxes["grid_npt"]]
    f_blocks, weight_blocks = uniform_blocks(workspace, descriptor, counts)
    result = _kb_box_q_dagger_d_q(
        owner,
        workspace,
        int(ik),
        descriptor,
        psi_boxes,
        f_blocks,
        weight_blocks,
        _upload_stencil_tables(workspace),
        spherical=False,
    )
    return _host_result(cupy, result, single)


def kb_box_spherical(session: object, ik: int, batch, sphere_index) -> np.ndarray:
    """GPU 轨 ``kb`` 的 ``box_spherical`` act：配对 ``Q†DQ`` 厄米盒算符（device 全链、叶子返 host）。"""
    del sphere_index  # GPU 恒等行序：球内行序由驻留 device 表决定，与 host 入参无关
    from .._box_cache import require_box_cache  # noqa: PLC0415（避开导入环）
    from .._boxes import require_boxes, spherical_grid_descriptor  # noqa: PLC0415
    from .._expression_box import _normalize_batch  # noqa: PLC0415

    owner = getattr(session, "_impl", session)
    spherical_grid_descriptor(session)  # 球格点未 setup ⇒ 显式报错指路 allocate_boxes
    require_boxes(session)
    descriptor = require_box_cache(session)
    workspace = owner._open_workspace()  # type: ignore[attr-defined]
    cupy = workspace.cupy
    values, single = _normalize_batch(batch)
    shape = tuple(int(axis) for axis in descriptor["stencil_grid_shape"])
    rows = _gpu_stencil_rows(owner, int(ik), int(descriptor["stencil_grid_refine"]), shape)
    _check_width(int(rows.size), values, "spherical", int(ik))
    batch_dev = _batch_device(session, owner, workspace, int(ik), values)
    psi_points = _psi_points(owner, workspace, int(ik), batch_dev, descriptor)
    f_blocks, weight_blocks = spherical_blocks(workspace, descriptor)
    result = _kb_box_q_dagger_d_q(
        owner,
        workspace,
        int(ik),
        descriptor,
        psi_points,
        f_blocks,
        weight_blocks,
        (
            workspace.array("spherical_upload_weights"),
            workspace.array("spherical_upload_offsets"),
        ),
        spherical=True,
    )
    return _host_result(cupy, result, single)
