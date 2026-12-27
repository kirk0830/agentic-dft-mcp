"""驻留场表 + 数据平面 plumbing（`FETCH_FIELD` 0x0301 / `PUSH_FIELD` 0x0302）。

**透明 plumbing，不是编排 affordance**（M3b 卡面）：本模块把「视图访问器」翻成
``FETCH_FIELD + 规范全序归并``、把 ``push_X`` 翻成 ``逆置换 + PUSH_FIELD``。调用侧
（``_staging`` / ``_reduce`` / ``_warmstart`` / ``_reference``）看到的仍是 threads 轨同形的
numpy 数组与写点，公式零改（F-SEAM）。

三段职责：
1. :data:`FIELDS` —— 40 项场表的客户端镜像（dtype / 归并口径 / wire 索引槽语义），与
   ``server/field_io.cpp`` 的 ``field_dtype`` / ``field_index_kind`` 逐项对应。
2. :func:`fetch_segments` / :func:`push_segments` —— 纯 wire 收发（逐 rank ragged 段）。
3. :func:`merge` / :func:`split` —— 五个归并口径：实空间 slab（拼接）、density 倒空间
   （``g_index_glb`` 升序；带尾随宽度时按行归并）、wave 球内（逐 k ``g_index_glb`` 升序，
   带主序或行主序）、replicated（P 份逐位相同的副本取第一份）、blocks（应力 Ewald 表：块序 =
   全局行序，本 rank 只填前缀）。

**dtype 与段长校验**：段 dtype 不符属协议不符；段长与客户端复算不符则**立即 ValueError**
（M3b 卡 R2 交叉校验的执行点：布局桥与 server 驻留段漂移绝不静默按错误行序归并）。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from adm.rpc import ops

from .transport import require_status_ok

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from numpy.typing import NDArray

    from .layout import Layout

#: 归并口径（与 :class:`adm.session._mpi.layout.Layout` 的三种归并一一对应；replicated 无置换）。
SLAB = "slab"
DENSITY = "density"
WAVE = "wave"
REPLICATED = "replicated"
#: 块分段（应力 Ewald 六表）：驻留缓冲按容量定价，本 rank 只填**前缀**（块序 = 全局行序），
#: 故段长可短于驻留容量（server 侧前缀 memcpy）；归并时按上次下发的全局行数截取各段前缀。
BLOCKS = "blocks"

#: wire 索引槽语义（``ik`` 槽：非 per-k 场 = -1，物种索引场 = 物种序号）。
NONE = "none"
KPOINT = "k"
SPECIES = "species"

#: wave 场的行主序口径：``bands`` = ``(nband, ng)`` 带主序；``rows`` = ``(ng, width)`` 行主序。
BANDS = "bands"
ROWS = "rows"


@dataclass(frozen=True)
class FieldSpec:
    """一项驻留场：field_id + dtype + 归并口径 + wire 索引槽语义。"""

    field_id: int
    kind: str
    dtype: object
    index_kind: str = NONE
    wave_order: str = ""


#: 场表（名 → 规格；wave-18/B1 加 mask_radial、wave-22/B1 加盒自有格点五场）。字段序/取值与
#: `adm.rpc.ops` 的 ``FIELD_*`` 常量逐项对应。
FIELDS: dict[str, FieldSpec] = {
    "evals": FieldSpec(ops.FIELD_EVALS, REPLICATED, np.float64, KPOINT),
    "kinetic": FieldSpec(ops.FIELD_KINETIC, WAVE, np.float64, KPOINT, ROWS),
    "g_shifted": FieldSpec(ops.FIELD_G_SHIFTED, WAVE, np.float64, KPOINT, ROWS),
    "kb_p": FieldSpec(ops.FIELD_KB_P, WAVE, np.complex128, KPOINT, ROWS),
    "rho_grid": FieldSpec(ops.FIELD_RHO_GRID, SLAB, np.float64),
    "rho_complex": FieldSpec(ops.FIELD_RHO_COMPLEX, SLAB, np.complex128),
    "rho_g": FieldSpec(ops.FIELD_RHO_G, DENSITY, np.complex128),
    "vh_g": FieldSpec(ops.FIELD_VH_G, DENSITY, np.complex128),
    "vloc_g": FieldSpec(ops.FIELD_VLOC_G, DENSITY, np.complex128),
    "vxc_grid": FieldSpec(ops.FIELD_VXC_GRID, SLAB, np.float64),
    "vxc_complex": FieldSpec(ops.FIELD_VXC_COMPLEX, SLAB, np.complex128),
    "vxc_g": FieldSpec(ops.FIELD_VXC_G, DENSITY, np.complex128),
    "potential_grid_field": FieldSpec(ops.FIELD_POTENTIAL_GRID_FIELD, SLAB, np.complex128),
    "wfc": FieldSpec(ops.FIELD_WFC, WAVE, np.complex128, KPOINT, BANDS),
    "wfc_back": FieldSpec(ops.FIELD_WFC_BACK, WAVE, np.complex128, KPOINT, BANDS),
    "hpsi_apply": FieldSpec(ops.FIELD_HPSI_APPLY, WAVE, np.complex128, KPOINT, BANDS),
    "hpsi_rotated": FieldSpec(ops.FIELD_HPSI_ROTATED, WAVE, np.complex128, KPOINT, BANDS),
    "positions": FieldSpec(ops.FIELD_POSITIONS, REPLICATED, np.float64),
    "charges": FieldSpec(ops.FIELD_CHARGES, REPLICATED, np.float64),
    "vloc_form_factor": FieldSpec(ops.FIELD_VLOC_FORM_FACTOR, DENSITY, np.complex128, SPECIES),
    "core_form_factor": FieldSpec(ops.FIELD_CORE_FORM_FACTOR, DENSITY, np.complex128, SPECIES),
    # ---- 25e-1b：pwproj F 组径向三场（f64，物种索引槽）+ 逐物种 Dij 块（25f-4 块存储载体）--
    "pwproj_radial": FieldSpec(ops.FIELD_PWPROJ_RADIAL, REPLICATED, np.float64, SPECIES),
    "pwproj_grid_radius": FieldSpec(ops.FIELD_PWPROJ_GRID_RADIUS, REPLICATED, np.float64, SPECIES),
    "pwproj_grid_weights": FieldSpec(
        ops.FIELD_PWPROJ_GRID_WEIGHTS, REPLICATED, np.float64, SPECIES
    ),
    "kb_c_block": FieldSpec(ops.FIELD_KB_C_BLOCK, REPLICATED, np.float64, SPECIES),
    # ---- wave-18/B1：Wang mask 径向表（f64，逐物种索引槽 kappa；各 rank 同值）------------
    "mask_radial": FieldSpec(ops.FIELD_MASK_RADIAL, REPLICATED, np.float64, SPECIES),
    # ---- wave-21/E4：球格点求积两表（f64，无索引槽；各 rank 同值 replicated）-------------
    "box_spherical_points": FieldSpec(ops.FIELD_BOX_SPHERICAL_POINTS, REPLICATED, np.float64),
    "box_spherical_weights": FieldSpec(ops.FIELD_BOX_SPHERICAL_WEIGHTS, REPLICATED, np.float64),
    # ---- wave-22/B1（ADR-0064 D2）：盒自有格点五场（f64；无索引槽；各 rank 同值 replicated）--
    # 〔wave-22/B5-del：旧全局子集几何四场（0x0031..0x0034）与旧盒通信计划两表（0x0037/0x0038，
    # 逐盒点 owner/offset）随其退役删去；计划新语义归 B6。〕
    "box_grid_origin": FieldSpec(ops.FIELD_BOX_GRID_ORIGIN, REPLICATED, np.float64),
    "box_grid_spacing": FieldSpec(ops.FIELD_BOX_GRID_SPACING, REPLICATED, np.float64),
    "box_grid_shape": FieldSpec(ops.FIELD_BOX_GRID_SHAPE, REPLICATED, np.float64),
    "box_grid_weights": FieldSpec(ops.FIELD_BOX_GRID_WEIGHTS, REPLICATED, np.float64),
    "box_grid_mask": FieldSpec(ops.FIELD_BOX_GRID_MASK, REPLICATED, np.float64),
    # ---- wave-22/B6a-1a（ADR-0064 D6.5）：盒→rank 划分计划两场（f64 精确整数语义；replicated）--
    "box_rank_ranges": FieldSpec(ops.FIELD_BOX_RANK_RANGES, REPLICATED, np.float64),
    "box_rank_route": FieldSpec(ops.FIELD_BOX_RANK_ROUTE, REPLICATED, np.float64),
    # ---- wave-22/B2a（ADR-0056 §11）：S1/S2 盒缓存表五场（f64；无索引槽；各 rank 同值 replicated）--
    "box_beta_y_uniform": FieldSpec(ops.FIELD_BOX_BETAY_UNIFORM, REPLICATED, np.float64),
    # ADR-0085 D4：uniform β·Y Cartesion 梯度表（与 box_beta_y_uniform 同批构建/同就绪位）。
    "box_beta_y_uniform_gradient": FieldSpec(
        ops.FIELD_BOX_UNIFORM_GRADIENT, REPLICATED, np.float64
    ),
    "box_beta_y_spherical": FieldSpec(ops.FIELD_BOX_BETAY_SPHERICAL, REPLICATED, np.float64),
    "box_short_values": FieldSpec(ops.FIELD_BOX_SHORT_VALUES, REPLICATED, np.float64),
    # ADR-0085 D4/D8：∇v_sr 盒点梯度表（(Σnb,3) 点主序）与固定盒点绝对坐标（(Σnb,3) 展平）。
    "box_short_gradient": FieldSpec(ops.FIELD_BOX_SHORT_GRADIENT, REPLICATED, np.float64),
    "box_points": FieldSpec(ops.FIELD_BOX_POINTS, REPLICATED, np.float64),
    "box_upload_weights": FieldSpec(ops.FIELD_BOX_UPLOAD_WEIGHTS, REPLICATED, np.float64),
    "box_upload_offsets": FieldSpec(ops.FIELD_BOX_UPLOAD_OFFSETS, REPLICATED, np.float64),
    # ---- wave-22/B5a-sph（ADR-0064 D6.5）：球格点 stencil S2 表两场（f64；无索引槽；replicated）--
    "spherical_upload_weights": FieldSpec(
        ops.FIELD_SPHERICAL_UPLOAD_WEIGHTS, REPLICATED, np.float64
    ),
    "spherical_upload_offsets": FieldSpec(
        ops.FIELD_SPHERICAL_UPLOAD_OFFSETS, REPLICATED, np.float64
    ),
    # ---- wave-22/B2b（ADR-0064 D6.4/D6.5）：vloc_lr_g（density G 行）+ psinkr（density slab）----
    "vloc_lr_g": FieldSpec(ops.FIELD_VLOC_LR_G, DENSITY, np.complex128),
    "psinkr": FieldSpec(ops.FIELD_PSINKR, SLAB, np.complex128),
    # ---- 应力 staging（T3c-4b 的 12 张表 + 18d 的 3 张逐物种结构表）--------------------
    "stress_g_cart": FieldSpec(ops.FIELD_STRESS_G_CART, DENSITY, np.float64),
    "stress_g_squared": FieldSpec(ops.FIELD_STRESS_G_SQUARED, DENSITY, np.float64),
    "stress_structure_factor": FieldSpec(
        ops.FIELD_STRESS_STRUCTURE_FACTOR, DENSITY, np.complex128, SPECIES
    ),
    "stress_vxc_g": FieldSpec(ops.FIELD_STRESS_VXC_G, DENSITY, np.complex128),
    "stress_ewald_g_cart": FieldSpec(ops.FIELD_STRESS_EWG_CART, BLOCKS, np.float64),
    "stress_ewald_g_squared": FieldSpec(ops.FIELD_STRESS_EWG_SQUARED, BLOCKS, np.float64),
    "stress_ewald_structure_factor": FieldSpec(
        ops.FIELD_STRESS_EWG_SFAC, BLOCKS, np.complex128
    ),
    "stress_pair_vectors": FieldSpec(ops.FIELD_STRESS_PAIR_VECTORS, BLOCKS, np.float64),
    "stress_pair_distances": FieldSpec(ops.FIELD_STRESS_PAIR_DISTANCES, BLOCKS, np.float64),
    "stress_pair_charge_products": FieldSpec(
        ops.FIELD_STRESS_PAIR_QPROD, BLOCKS, np.float64
    ),
    "stress_local_radial": FieldSpec(
        ops.FIELD_STRESS_LOCAL_RADIAL, REPLICATED, np.float64, SPECIES
    ),
    "stress_core_radial": FieldSpec(
        ops.FIELD_STRESS_CORE_RADIAL, REPLICATED, np.float64, SPECIES
    ),
    "stress_positions": FieldSpec(ops.FIELD_STRESS_POSITIONS, REPLICATED, np.float64, SPECIES),
    "stress_valence_charge": FieldSpec(
        ops.FIELD_STRESS_VALENCE_CHARGE, REPLICATED, np.float64, SPECIES
    ),
}


def wire_index(spec: FieldSpec, index: int | None) -> int:
    """访问器的 ``ik``/``kappa`` → wire 索引槽（非 per-k/per-species 场固定 -1）。"""
    if spec.index_kind == NONE:
        return -1
    if index is None:
        raise TypeError(f"该场需要 {spec.index_kind} 索引（收到 None）")
    return int(index)


def fetch_segments(
    call: Callable[[int, Sequence[object]], tuple[int, list[object], str]],
    name: str,
    index: int | None = None,
) -> list[NDArray[np.generic]]:
    """`FETCH_FIELD` → 逐 rank 本地段（1-D，dtype 已校验；段序 = rank 序）。"""
    spec = FIELDS[name]
    _status, fields = require_status_ok(
        ops.OP_FETCH_FIELD, call(ops.OP_FETCH_FIELD, [spec.field_id, wire_index(spec, index)])
    )
    items = fields[0]
    if type(items) is not list:
        raise ValueError(f"FETCH_FIELD({name}) 回复不是 ragged 段表")
    segments: list[NDArray[np.generic]] = []
    for rank, item in enumerate(items):
        segment = np.asarray(item)
        if segment.dtype != np.dtype(spec.dtype):
            raise ValueError(
                f"FETCH_FIELD({name}) 第 {rank} 段 dtype {segment.dtype} 与该场 "
                f"{np.dtype(spec.dtype)} 不符"
            )
        segments.append(segment.reshape(-1))
    return segments


def push_segments(
    call: Callable[[int, Sequence[object]], tuple[int, list[object], str]],
    name: str,
    index: int | None,
    segments: Sequence[NDArray[np.generic]],
) -> None:
    """`PUSH_FIELD` ← 逐 rank 本地段（项数须恰为 nrank；段长由 server 逐 rank allgather 校验）。"""
    spec = FIELDS[name]
    items = [np.ascontiguousarray(np.asarray(segment).reshape(-1), dtype=spec.dtype) for segment in segments]
    require_status_ok(
        ops.OP_PUSH_FIELD,
        call(ops.OP_PUSH_FIELD, [spec.field_id, wire_index(spec, index), items]),
    )


def merge(
    layout: Layout,
    name: str,
    index: int | None,
    segments: Sequence[NDArray[np.generic]],
    *,
    rows: int = 0,
    width: int = 0,
) -> NDArray[np.generic]:
    """逐 rank 段 → 串行口径数组（形状与 threads 轨访问器逐项相同）。"""
    spec = FIELDS[name]
    if spec.kind == SLAB:
        return layout.merge_slab(segments)
    if spec.kind == DENSITY:
        # 合法退化：``core_form_factor`` 在 presence=0 的物种上**逐 rank 全空**（threads 轨同为空
        # 数组，`_staging` 以 ``.size`` 判分支）⇒ 空场不走行序置换。
        if all(int(np.asarray(segment).size) == 0 for segment in segments):
            return np.zeros(0, dtype=spec.dtype)
        if int(width) > 1:
            return layout.merge_density_rows(segments, int(width))
        return layout.merge_density(segments)
    if spec.kind == BLOCKS:
        # 块分段场的**标量**表（``|G|²``/``S_Z``/pair 距离/电荷积）访问器不传 width ⇒ 按 1 归并；
        # 三元组表（``G``/pair 矢量）显式传 3。矩阵形状由 width 决定，缺省 0 不能 reshape。
        block_width = max(int(width), 1)
        merged = layout.merge_blocks(segments, int(rows), block_width)
        return merged.reshape(-1) if block_width == 1 else merged
    if spec.kind == REPLICATED:
        lengths = {int(np.asarray(segment).size) for segment in segments}
        if len(lengths) != 1:
            raise ValueError(
                f"replicated 场 {name} 的逐 rank 段长不一致（{sorted(lengths)}）："
                "server 侧应逐 rank 相同"
            )
        return np.asarray(segments[0]).copy()
    if spec.wave_order == BANDS:
        if int(rows) < 1:
            raise ValueError(f"wave 场 {name} 的带主序归并需要 rows ≥ 1（收到 {rows}）")
        return layout.merge_wave_bands(int(index or 0), segments, int(rows))
    if int(width) < 1:
        raise ValueError(f"wave 场 {name} 的行主序归并需要 width ≥ 1（收到 {width}）")
    merged = layout.merge_wave_rows(int(index or 0), segments, int(width))
    return merged.reshape(-1) if int(width) == 1 else merged


def split(
    layout: Layout,
    name: str,
    index: int | None,
    values: NDArray[np.generic],
    *,
    rows: int = 0,
    width: int = 0,
) -> list[NDArray[np.generic]]:
    """串行口径数组 → 逐 rank 段（:func:`merge` 的逆；replicated 场广播 P 份）。"""
    spec = FIELDS[name]
    array = np.asarray(values, dtype=spec.dtype)
    if spec.kind == SLAB:
        return layout.split_slab(array)
    if spec.kind == DENSITY:
        # 空场（presence=0 物种的 core_form_factor）逐 rank 全空，与 :func:`merge` 对称。
        if array.size == 0:
            return [np.zeros(0, dtype=spec.dtype) for _ in range(layout.nrank)]
        if int(width) > 1:
            return layout.split_density_rows(array, int(width))
        return layout.split_density(array)
    if spec.kind == BLOCKS:
        # 与 :func:`merge` 对称：标量表按宽度 1 切块（缺省 width=0 只表示"一维标量表"）。
        return layout.split_blocks(array, max(int(width), 1))
    if spec.kind == REPLICATED:
        flat = np.ascontiguousarray(array.reshape(-1))
        return [flat.copy() for _ in range(layout.nrank)]
    if spec.wave_order == BANDS:
        if int(rows) < 1:
            raise ValueError(f"wave 场 {name} 的带主序拆分需要 rows ≥ 1（收到 {rows}）")
        return layout.split_wave_bands(int(index or 0), array.reshape(int(rows), -1))
    if int(width) < 1:
        raise ValueError(f"wave 场 {name} 的行主序拆分需要 width ≥ 1（收到 {width}）")
    return layout.split_wave_rows(int(index or 0), array.reshape(-1, int(width)))
