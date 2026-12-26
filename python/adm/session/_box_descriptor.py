"""S2 盒缓存描述符装配（从 ``_box_cache.py`` 抽出以守文件代码行上限；RULES §75-80）。

**一句话**：把 ``init_box_cache`` 的 O(nspecies/nbox) 小元数据（行数/偏移/字节账/kb 行映射/精度
旋钮标注/描述符键表）一次性算成 plain dict；大表留在驻留侧。含 ADR-0085 D4 的**按盒堆叠**球表
布局（``beta_y_spherical_rows`` / ``beta_y_spherical_offsets`` 逐盒，与 uniform 同构）与固定锚
几何的字节账（``box_points_bytes`` / ``box_short_gradient_bytes``）。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

__all__ = [
    "SPHERICAL_LAGRANGE_AXIS_WIDTH",
    "SPHERICAL_WEIGHTS_PER_POINT",
    "SPHERICAL_BASES_PER_POINT",
    "_STENCIL_ENTRIES",
    "build_descriptor",
    "row_counts",
    "spherical_offsets",
]

#: stencil 每点项数（2×2×2 节点 × 8 Hermite 表；见 ``adm/pw/grid_interpolate.h``）。
_STENCIL_ENTRIES = 64

#: 球格点紧凑张量积驻留表（wave-39/W3I，ADR-0085 增补 A2）：每轴 8 节点 Lagrange，
#: 每点 24 个一维权 + 3 个基格点下标，512 项由内核现场展开（Python 侧唯一常量来源）。
SPHERICAL_LAGRANGE_AXIS_WIDTH = 8
SPHERICAL_WEIGHTS_PER_POINT = 24
SPHERICAL_BASES_PER_POINT = 3


def spherical_offsets(descriptor: object) -> NDArray[np.int64]:
    """球格点逐物种前缀和（物种级串联偏移，长 nspecies+1）；未 setup 球格点 ⇒ 空表。"""
    spherical = descriptor.get("spherical_grid")  # type: ignore[attr-defined]
    if not isinstance(spherical, dict):
        return np.zeros(0, dtype=np.int64)
    counts = np.asarray(spherical["npoint_by_species"], dtype=np.int64).reshape(-1)
    offsets = np.zeros(counts.size + 1, dtype=np.int64)
    offsets[1:] = np.cumsum(counts)
    return offsets


def row_counts(session: object, nspecies: int) -> list[int]:
    """逐物种 β·Y 行数 ``Σ_通道 (2·l + 1)``（通道序 = pwproj 表序，唯一权威）。"""
    rows: list[int] = []
    for kappa in range(int(nspecies)):
        moments = np.asarray(session.pwproj_angular_momenta(int(kappa)), dtype=np.int64).reshape(-1)
        rows.append(int(np.sum(2 * moments + 1)))
    return rows


def _species_row_bases(session: object) -> list[tuple[dict[tuple[int, int], int], int]]:
    """逐物种 S2 β·Y 表行基址 ``(l, ζ) → 行首``（通道序权威 = pwproj 表序：l 升序、ζ 升序）。"""
    bases: list[tuple[dict[tuple[int, int], int], int]] = []
    for kappa in range(int(getattr(session, "pwproj_nspecies"))):
        momenta = np.asarray(
            session.pwproj_angular_momenta(kappa), dtype=np.int64  # type: ignore[attr-defined]
        ).reshape(-1)
        radial = np.asarray(
            session.pwproj_radial_indices(kappa), dtype=np.int64  # type: ignore[attr-defined]
        ).reshape(-1)
        table: dict[tuple[int, int], int] = {}
        cursor = 0
        for channel in range(momenta.size):
            angular = int(momenta[channel])
            table[(angular, int(radial[channel]))] = cursor
            cursor += 2 * angular + 1
        bases.append((table, cursor))
    return bases


def _kb_flat_index(
    session: object, box_species: Sequence[int], box_rows: Sequence[int]
) -> NDArray[np.int64]:
    """KB 列 → S2 β·Y 行表展平下标（描述符预计算，wave-23/H47 H4；setup 一次）。

    按 ``AtomicRadialFlattenedMapping`` 的 KB 元组序（l → m → atom → ζ）**权威选行**（无第二套
    置换表；S2 表行序是 l → ζ → m，同 l 多 ζ/多原子时两者不同）。真实依赖 = mapping + 盒物种
    + 盒行数（setup 级），契约骑既有描述符代际（``s2_key`` + 指纹守卫链），**无新键**。
    原每 act 在 ``_kb_becp_columns`` 的两项校验改在这里（``init_box_cache`` 期）显式
    ``ValueError``。
    """
    from ._pwproj import session_mapping  # noqa: PLC0415（避开导入环）

    mapping = session_mapping(session)
    bases = _species_row_bases(session)
    nbox = len(box_rows)
    species_of_box = [int(entry) for entry in box_species]
    row_offsets = np.zeros(nbox + 1, dtype=np.int64)
    row_offsets[1:] = np.cumsum(np.asarray(box_rows, dtype=np.int64))
    rank = int(mapping.rank)
    flat_index = np.empty(rank, dtype=np.int64)
    for column in range(rank):
        ityp, atom, angular, radial, magnetic = mapping.tuple_of(column)
        if atom >= nbox or species_of_box[atom] != ityp:
            raise ValueError(f"KB 列 {column} 指向原子 {atom}（物种 {ityp}）与盒物种表不符")
        table_rows, total = bases[ityp]
        if total != box_rows[atom]:
            raise ValueError(f"物种 {ityp} 的 S2 β·Y 行数 {box_rows[atom]} != 通道表派生 {total}")
        flat_index[column] = (
            row_offsets[atom] + table_rows[(angular, radial)] + (magnetic + angular)
        )
    return flat_index


def build_descriptor(
    session: object,
    boxes: object,
    nspecies: int,
    box_species: NDArray[np.int32],
    s1_key: int,
    s2_key: int,
    geometry_key: int,
    spherical_offsets_array: NDArray[np.int64],
    spline_count: int,
    table_count: int,
    refine: int,
    node_aligned: bool,
    fields_map: dict[str, str],
) -> dict[str, object]:
    """缓存描述符（O(nspecies/nbox) 小表 + ``cache_bytes`` 标量；大数组留驻留侧）。

    wave-23/H47（H4）：另预计算 ``kb_flat_index``（KB 列 → S2 β·Y 行表展平下标；act 期
    ``_kb_becp_columns`` 直读，每带 O(rank) Python 循环归零）。行为变化：原每 act 的两项
    校验（KB 列原子/物种与盒物种表一致；盒 β·Y 行数 = 通道表派生行数）改在本函数（init 期）
    显式 ``ValueError``。键 = 描述符代际（既有 ``s2_key`` + 指纹守卫链），**无新键**。

    ADR-0085 D4：``beta_y_spherical_rows`` / ``beta_y_spherical_offsets`` 改为**按盒堆叠**逐盒
    切分（与 uniform 键同构：rows 逐盒行数、offsets 逐盒起始**元素**偏移、长度 nbox+1，末项
    = 球表总元素数）；单 species 单 box 时与原物种级值逐位相同。
    """
    rows = row_counts(session, nspecies)
    point_counts = [int(value) for value in boxes["grid_npt"]]  # type: ignore[index]
    nbox = len(point_counts)
    box_rows = [rows[int(box_species[index])] for index in range(nbox)]
    kb_flat_index = _kb_flat_index(session, [int(v) for v in box_species], box_rows)
    uniform_offsets = np.zeros(nbox + 1, dtype=np.int64)
    for index in range(nbox):
        uniform_offsets[index + 1] = uniform_offsets[index] + box_rows[index] * point_counts[index]
    spherical = boxes.get("spherical_grid")  # type: ignore[union-attr]
    counts: list[int] = []
    spherical_rows: list[int] = []
    sph_offsets = np.zeros(nbox + 1, dtype=np.int64)
    if isinstance(spherical, dict):
        counts = [int(v) for v in spherical["npoint_by_species"]]
        spherical_rows = [
            box_rows[index] if counts[int(box_species[index])] > 0 else 0 for index in range(nbox)
        ]
        for index in range(nbox):
            sph_offsets[index + 1] = (
                sph_offsets[index] + spherical_rows[index] * counts[int(box_species[index])]
            )
    total_points = int(boxes["grid_npoint"])  # type: ignore[union-attr]
    stencil_total = _STENCIL_ENTRIES * total_points
    uniform_total = int(uniform_offsets[-1])
    spherical_total = int(sph_offsets[-1])
    cache_bytes = 8 * (uniform_total + spherical_total + total_points + 2 * stencil_total)
    # wave-22/B5a-sph：球格点 stencil S2 表（逐盒取该盒物种的球格点点数；未 setup 球格点 ⇒ 0）。
    # wave-39/W3I 紧凑张量积驻留：`spherical_stencil_entry_count` = 每点 24 个一维 Lagrange 权
    # 的总条目数 24·S；`spherical_cache_bytes` = 8·(24·S + 3·S + 3·S)（权 f64 + 偏移 f64 +
    # int64 本地副本），字节单列不混入 B2a `cache_bytes`（保 B2a 口径不变）。
    spherical_stencil_counts = (
        [int(counts[int(box_species[index])]) for index in range(nbox)] if counts else []
    )
    spherical_stencil_offsets = np.zeros(nbox + 1, dtype=np.int64)
    for index, count in enumerate(spherical_stencil_counts):
        spherical_stencil_offsets[index + 1] = spherical_stencil_offsets[index] + count
    spherical_point_total = int(spherical_stencil_offsets[-1])
    spherical_stencil_entries = SPHERICAL_WEIGHTS_PER_POINT * spherical_point_total
    spherical_cache_bytes = 8 * (
        SPHERICAL_WEIGHTS_PER_POINT + 2 * SPHERICAL_BASES_PER_POINT
    ) * spherical_point_total
    mesh_shape = [int(axis) for axis in boxes["mesh_shape"]]  # type: ignore[index]
    stencil_grid_shape = [int(refine) * int(axis) for axis in mesh_shape]
    stencil_grid_npt = int(np.prod(np.asarray(stencil_grid_shape, dtype=np.int64)))
    coupling_cache_bytes = 8 * (total_points + stencil_total)
    # wave-22/B6a-3：加密网格（s≥2）分布式 FFT 槽的逻辑格点记账（s=1 时未建 ⇒ 0；s≥2 时
    # 点数/字节 = s³·全局网格点数，如实记录 8× 放大）。本 rank 驻留工作缓冲 + plan 句柄槽的
    # 精确字节数由驻留侧 `refined_fft_bytes`（threads 绑定额外暴露；MPI 侧为算法通信/工作缓冲
    # 观测项）给出，不进描述符（描述符须对 threads/mpi 同键可无抓取算出）。
    refined_fft_npt = int(stencil_grid_npt) if int(refine) > 1 else 0
    refined_fft_bytes = 16 * refined_fft_npt
    from ._boxes.geometry import BOX_REFINE_PRECISION_NOTE  # noqa: PLC0415（避开导入环）

    bytes_by_box = [
        8 * (box_rows[index] * point_counts[index] + point_counts[index]
             + 2 * _STENCIL_ENTRIES * point_counts[index])
        for index in range(nbox)
    ]
    return {
        "nspecies": int(nspecies),
        "nbox": int(nbox),
        "s1_key": int(s1_key),
        "s2_key": int(s2_key),
        "spline_build_count": int(spline_count),
        "table_build_count": int(table_count),
        "grid_declaration_fingerprint": str(boxes["grid_declaration_fingerprint"]),  # type: ignore[index]
        "box_geometry_fingerprint": int(geometry_key),
        "box_species": [int(value) for value in box_species],
        "kb_flat_index": kb_flat_index,
        "beta_y_uniform_rows": [int(value) for value in box_rows],
        "beta_y_uniform_offsets": [int(value) for value in uniform_offsets],
        "beta_y_spherical_rows": [int(value) for value in spherical_rows],
        "beta_y_spherical_offsets": [int(value) for value in sph_offsets],
        "spherical_offsets": [int(value) for value in spherical_offsets_array],
        "spherical_point_counts": counts,
        "vloc_sr_point_count": int(total_points),
        "stencil_entry_count": int(stencil_total),
        "cache_bytes": int(cache_bytes),
        # ADR-0085 D4/D8：固定锚几何 + ∇v_sr 表的驻留字节单列（不混入既有 ``cache_bytes`` 口径）。
        "box_points_bytes": 8 * 3 * total_points,
        "box_short_gradient_bytes": 8 * 3 * total_points,
        # ADR-0085 D4：uniform β·Y Cartesian 梯度表（3·Σ_b rows_b·npt_b 个 f64；独立字节键，
        # 不改动既有 ``cache_bytes`` 口径）。
        "beta_y_uniform_gradient_bytes": 8 * 3 * uniform_total,
        "cache_bytes_by_box": [int(value) for value in bytes_by_box],
        "coupling_cache_bytes": int(coupling_cache_bytes),
        "spherical_stencil_point_counts": [int(value) for value in spherical_stencil_counts],
        "spherical_stencil_point_offsets": [int(value) for value in spherical_stencil_offsets],
        "spherical_stencil_entry_count": int(spherical_stencil_entries),
        "spherical_lagrange_axis_width": int(SPHERICAL_LAGRANGE_AXIS_WIDTH),
        "spherical_lagrange_weights_per_point": int(SPHERICAL_WEIGHTS_PER_POINT),
        "spherical_lagrange_base_per_point": int(SPHERICAL_BASES_PER_POINT),
        "spherical_cache_bytes": int(spherical_cache_bytes),
        "stencil_grid_refine": int(refine),
        "box_refine_precision_knob": True,
        "box_refine_precision_note": BOX_REFINE_PRECISION_NOTE,
        "stencil_grid_shape": stencil_grid_shape,
        "stencil_grid_npt": int(stencil_grid_npt),
        "stencil_grid_node_aligned": bool(node_aligned),
        "refined_fft_refine": int(refine),
        "refined_fft_grid_shape": stencil_grid_shape,
        "refined_fft_grid_npt": int(refined_fft_npt),
        "refined_fft_bytes": int(refined_fft_bytes),
        "refined_fft_bytes_kind": "logical_footprint_not_resident_peak",
        "fields": dict(fields_map),
        "box_refine_by_species": list(boxes["box_refine_by_species"]),  # type: ignore[index]
    }
