"""GPU 轨 S1/S2 盒缓存表 cupy device 建表（ADR-0078 D3；``_box_cache.py`` CPU 合同的 GPU 对应物）。

**一句话**：setup 期在 device 上**一次**建 S1 盒径向样条（``box_spline.py``）与 S2 盒几何派生七表
（kb β·Y uniform/spherical、v_sr 盒表、上盒 stencil 64 权/偏移、球格点 stencil 64 权/偏移）＋
C20 ∇βY 梯度表，全部写入 :class:`~adm.session._gpu.workspace.GpuWorkspace` 的 device 槽
（``_gpu/fields.py`` 的 ``box_beta_spline`` / ``box_short_spline`` / 七表 / ``box_beta_y_gradient``；
槽分配/字节记账在 :mod:`adm.session._gpu.box_cache.slots`）；Python 只持描述符（``_box_cache.py``）。
**同代数同口径**：几何/位移/半径/球谐/stencil Hermite 基与 C++ ``adm/pw/box_cache.cpp`` +
``adm/pw/grid_interpolate.cpp`` 逐式同构（``cupy`` device 执行体视同下沉，非 host Python 插值）。

**失效分槽（无布尔 stale 旗标）**：
- S1 物种径向样条：``s1_key`` 相同（且就绪）跳过构建（positions 移动不失效）；
- S2 几何派生表（不含 ``box_beta_y_spherical``）：S1 重建或 ``s2_key`` 变（positions/几何）才重建；
- ``box_beta_y_spherical``＋gradient（H2 例外）：独立内容键（``spherical_table_key``；S1 ∪ 球格点
  偏移 ∪ 球格点内容版本）独立裁决，普通离子步不重建、agent 直改球格点两表必重建。

**分块与显存（ADR-0078 D9）**：盒点/球格点按 :data:`POINT_CHUNK` 分块计算（沿 SBT_CHUNK 先例），
不物化 O(nbox·npoints·通道) 之上的窗口；禁 ``ng×ng``。三对角求解的稠密矩阵是 O(nmesh²) 瞬时
scratch（nmesh ~ 10³，与 G 规模无关），字节数记入 descriptor ``box_cache_build_scratch_bytes``。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ..._box_descriptor import SPHERICAL_BASES_PER_POINT, SPHERICAL_WEIGHTS_PER_POINT
from ..box_spline import (
    build_beta_radial_spline,
    build_masked_projector_spline,
    calc_beta_y_gradient,
    calc_beta_y_table,
    calc_short_box_gradient_table,
    calc_short_box_table,
    calc_spline_coefficients,
)
from .slots import POINT_CHUNK, STENCIL_ENTRIES, allocate_box_splines, allocate_box_tables, box_cache_bytes
from .stencil import (
    _displacement_radii_unit,
    _invert_cell,
    _spherical_lagrange_tables,
    _stencil_tables,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    import cupy as cp
    from numpy.typing import NDArray

    from ..workspace import GpuWorkspace

__all__ = [
    "POINT_CHUNK",
    "SPHERICAL_BASES_PER_POINT",
    "SPHERICAL_WEIGHTS_PER_POINT",
    "STENCIL_ENTRIES",
    "ensure_local_radial",
    "prepare_box_cache",
    "prepare_box_cache_device",
    "spherical_table_key",
]


def _chunk_ranges(count: int) -> list[tuple[int, int]]:
    """按 :data:`POINT_CHUNK` 切分 ``[0, count)`` 的块范围表。"""
    return [(start, min(start + POINT_CHUNK, int(count)))
            for start in range(0, int(count), POINT_CHUNK)]


def _row_count(angular: Sequence[int]) -> int:
    """β·Y 行数 ``Σ_通道 (2·l + 1)``（同 C++ ``beta_y_row_count``）。"""
    return int(sum(2 * int(level) + 1 for level in angular))


def _fill_spherical_stencil(
    workspace: GpuWorkspace, cupy, *, box_species: Sequence[int], spherical_offsets: NDArray[np.int64],
    spherical_box_counts: Sequence[int], grid_shape: Sequence[int], inverse: cp.ndarray,
    anchor_centers: cp.ndarray,
) -> None:
    """球格点 stencil 表（绝对坐标 = **固定锚中心** + 该盒物种球格点偏移；D4 代际内不动）。

    wave-39/W3I（ADR-0085 增补 A2）：紧凑张量积表（每点 24 个一维 Lagrange 权 + 3 个基格点
    下标，``_spherical_lagrange_tables``；512 项由内核现场展开）；uniform 64 列 Hermite 表段不动。
    """
    points_dev = workspace.array("box_spherical_points")
    weights_out = workspace.array("spherical_upload_weights")
    offsets_out = workspace.array("spherical_upload_offsets")
    cursor = 0
    for box, species in enumerate(box_species):
        count = int(spherical_box_counts[box])
        if count == 0:
            continue
        first = int(spherical_offsets[int(species)])
        relative = points_dev[first:first + count]
        center = anchor_centers[box]
        weights_view = weights_out[cursor * SPHERICAL_WEIGHTS_PER_POINT:
                                   (cursor + count) * SPHERICAL_WEIGHTS_PER_POINT]
        offsets_view = offsets_out[cursor * SPHERICAL_BASES_PER_POINT:
                                   (cursor + count) * SPHERICAL_BASES_PER_POINT]
        weights_view = weights_view.reshape(count, SPHERICAL_WEIGHTS_PER_POINT)
        offsets_view = offsets_view.reshape(count, SPHERICAL_BASES_PER_POINT)
        for start, stop in _chunk_ranges(count):
            absolute = relative[start:stop] + center[None, :]
            chunk_weights, chunk_bases = _spherical_lagrange_tables(
                cupy, absolute, grid_shape, inverse
            )
            weights_view[start:stop] = chunk_weights
            offsets_view[start:stop] = chunk_bases.astype(cupy.float64)
        cursor += count


def _build_splines(
    workspace: GpuWorkspace, cupy, *, nspecies: int, rc: NDArray[np.float64],
    angular: Sequence[Sequence[int]], mask_nodes: Sequence[object], mask_values: Sequence[object],
    local_tables: Sequence[object], beta_support_radii: Sequence[object], eta: float,
) -> None:
    """S1 物种径向样条（掩模带限投影子 w_m'·m + 统一 C++ 构建器 v_sr；物种级一份，写 device 槽）。

    ``v_sr`` 节点/值由统一 C++ ``adm::build_short_radial_spline``（与 threads/MPI 盒 S1 完全
    同源、同参数）在 setup 一次构造，本函数只把小表下推 device 并建同一 NOT_A_KNOT 系数
    （机制 G：GPU 无第二套 ``v_sr`` 公式）。
    """
    from adm import _core  # noqa: PLC0415（adm._core 已在 GpuSession 构造期校验）

    beta_shapes = []
    short_shapes = []
    short_node_shapes = []
    short_results: list[tuple[NDArray[np.float64], NDArray[np.float64]]] = []
    for kappa in range(int(nspecies)):
        channels = len(angular[kappa])
        nmesh = int(workspace.pwproj_radial_sizes[kappa])
        mask_count = int(np.asarray(mask_nodes[kappa], dtype=np.float64).size)
        # 投影子样条节点 = {0} ∪ mask_nodes（区间数 = mask 节点数）；v_sr 节点 = 统一 sr 均匀网格。
        beta_shapes.append((channels, 4, mask_count))
        host_nodes = cupy.asnumpy(workspace.array("pwproj_grid_radius", kappa)).reshape(-1)
        result = _core.pw.build_short_radial_spline(
            host_nodes,
            np.ascontiguousarray(local_tables[kappa], dtype=np.float64).reshape(-1),
            np.ascontiguousarray(mask_nodes[kappa], dtype=np.float64).reshape(-1),
            np.ascontiguousarray(mask_values[kappa], dtype=np.float64).reshape(-1),
            "mask", 0.0, float(rc[kappa]), 20.0, 0.5, 0.0, 0.02,
        )
        sr_nodes = np.ascontiguousarray(result["nodes"], dtype=np.float64)
        sr_values = np.ascontiguousarray(result["values"], dtype=np.float64)
        short_results.append((sr_nodes, sr_values))
        short_node_shapes.append((sr_nodes.size,))
        short_shapes.append((1, 4, sr_nodes.size - 1))
    allocate_box_splines(workspace, beta_shapes, short_shapes, short_node_shapes)
    for kappa in range(int(nspecies)):
        channels = len(angular[kappa])
        nmesh = int(workspace.pwproj_radial_sizes[kappa])
        nodes = workspace.array("pwproj_grid_radius", kappa)
        radial = workspace.array("pwproj_radial", kappa).reshape(channels, nmesh)
        mask_node = cupy.asarray(mask_nodes[kappa], dtype=cupy.float64)
        mask_value = cupy.asarray(mask_values[kappa], dtype=cupy.float64)
        raw_beta = build_beta_radial_spline(cupy, nodes, radial)
        workspace.array("box_beta_spline", kappa)[...] = build_masked_projector_spline(
            cupy, raw_beta, nodes, radial, beta_support_radii[kappa], angular[kappa], mask_node,
            mask_value, float(rc[kappa]), float(eta),
        )
        sr_nodes, sr_values = short_results[kappa]
        workspace.array("box_short_nodes", kappa)[...] = cupy.asarray(sr_nodes)
        workspace.array("box_short_spline", kappa)[...] = calc_spline_coefficients(
            cupy, sr_nodes, cupy.asarray(sr_values)[None, :]
        )


def _build_box_tables(
    workspace: GpuWorkspace, cupy, *, box_species: Sequence[int], box_counts: Sequence[int],
    angular: Sequence[Sequence[int]], cutoff_by_species: NDArray[np.float64],
    grid_shape: Sequence[int], inverse: cp.ndarray, spherical_offsets: NDArray[np.int64],
    spherical_counts: Sequence[int], mask_nodes: Sequence[object], box_points_dev: cp.ndarray,
    anchor_centers: cp.ndarray,
) -> None:
    """S2 几何派生表（β·Y uniform、v_sr 盒表＋∇v_sr、上盒 stencil、球格点 stencil）写槽。

    ADR-0085 D4：位移 = **固定**盒点 ``box_points_dev`` − 实时原子位置（盒点代际内不动）；
    上盒 stencil 直接消费固定绝对盒点（禁 ``deltas + center`` 重组）；球格点 stencil 用固定
    锚中心 + 球偏移。
    """
    rows_by_species = [_row_count(item) for item in angular]
    box_rows = [rows_by_species[int(species)] for species in box_species]
    total_points = int(sum(box_counts))
    spherical_box_counts = (
        [int(spherical_counts[int(species)]) for species in box_species]
        if spherical_counts else []
    )
    spherical_point_total = int(sum(spherical_box_counts))
    allocate_box_tables(
        workspace,
        {
            "box_beta_y_uniform": (
                int(sum(rows * count for rows, count in zip(box_rows, box_counts))),
            ),
            # ADR-0085 D4：uniform β·Y Cartesian 梯度表（与 box_beta_y_uniform 同批/同切分）。
            "box_beta_y_uniform_gradient": (
                3 * int(sum(rows * count for rows, count in zip(box_rows, box_counts))),
            ),
            "box_short_values": (total_points,),
            "box_short_gradient": (total_points, 3),
            "box_upload_weights": (STENCIL_ENTRIES * total_points,),
            "box_upload_offsets": (STENCIL_ENTRIES * total_points,),
            "spherical_upload_weights": (SPHERICAL_WEIGHTS_PER_POINT * spherical_point_total,),
            "spherical_upload_offsets": (SPHERICAL_BASES_PER_POINT * spherical_point_total,),
        }
    )
    positions = workspace.array("positions")
    uniform_out = workspace.array("box_beta_y_uniform")
    uniform_gradient_out = workspace.array("box_beta_y_uniform_gradient")
    short_out = workspace.array("box_short_values")
    gradient_out = workspace.array("box_short_gradient")
    weights_view = workspace.array("box_upload_weights").reshape(total_points, STENCIL_ENTRIES)
    offsets_view = workspace.array("box_upload_offsets").reshape(total_points, STENCIL_ENTRIES)
    uniform_cursor = 0
    point_cursor = 0
    for box, species in enumerate(box_species):
        slot = int(species)
        rows = int(box_rows[box])
        count = int(box_counts[box])
        center = positions[box]
        nodes = workspace.array("box_short_nodes", slot)
        # 投影子样条节点 = {0} ∪ mask_nodes；v_sr 节点 = 统一 sr 均匀网格（box_short_nodes）。
        projector_nodes = cupy.asarray(
            np.concatenate(([0.0], np.asarray(mask_nodes[slot], dtype=np.float64)))
        )
        projector = workspace.array("box_beta_spline", slot)
        short = workspace.array("box_short_spline", slot)
        cutoff = float(cutoff_by_species[slot])
        levels = angular[slot]
        block = uniform_out[uniform_cursor:uniform_cursor + rows * count].reshape(rows, count)
        gradient_block = uniform_gradient_out[
            3 * uniform_cursor:3 * uniform_cursor + 3 * rows * count
        ].reshape(3 * rows, count)
        for start, stop in _chunk_ranges(count):
            absolute = box_points_dev[point_cursor + start:point_cursor + stop]
            radii, unit = _displacement_radii_unit(cupy, absolute - center[None, :])
            block[:, start:stop] = calc_beta_y_table(
                cupy, projector, projector_nodes, levels, cutoff, radii, unit
            )
            gradient_block[:, start:stop] = calc_beta_y_gradient(
                cupy, projector, projector_nodes, levels, cutoff, radii, unit
            )
            short_out[point_cursor + start:point_cursor + stop] = calc_short_box_table(
                cupy, short, nodes, cutoff, radii
            )
            gradient_out[point_cursor + start:point_cursor + stop] = calc_short_box_gradient_table(
                cupy, short, nodes, cutoff, radii, unit
            )
            chunk_weights, chunk_offsets = _stencil_tables(cupy, absolute, grid_shape, inverse)
            weights_view[point_cursor + start:point_cursor + stop] = chunk_weights
            offsets_view[point_cursor + start:point_cursor + stop] = chunk_offsets.astype(
                cupy.float64
            )
        uniform_cursor += rows * count
        point_cursor += count
    if int(sum(spherical_box_counts)) > 0:
        _fill_spherical_stencil(
            workspace, cupy, box_species=box_species, spherical_offsets=spherical_offsets,
            spherical_box_counts=spherical_box_counts, grid_shape=grid_shape,
            inverse=inverse, anchor_centers=anchor_centers,
        )


def _build_spherical_beta_tables(
    workspace: GpuWorkspace, cupy, *, angular: Sequence[Sequence[int]],
    spherical_offsets: NDArray[np.int64], spherical_counts: Sequence[int],
    cutoff_by_species: NDArray[np.float64], mask_nodes: Sequence[object],
    box_species: Sequence[int], anchor_centers: cp.ndarray, positions_dev: cp.ndarray,
) -> None:
    """投影子球格点表 + ∇(g·Y) 梯度表（**按盒堆叠**；D4：相对固定锚位移建表）。

    盒 b 相对位移 ``deltas_sph = 球格点偏移 − (positions_now[b] − anchor_centers[b])``
    （原子在锚位时逐位等于球格点偏移 ⇒ 初始表值与旧路逐位一致），表值随 positions 变。
    """
    rows_by_species = [_row_count(item) for item in angular]
    box_rows = [rows_by_species[int(species)] for species in box_species]
    box_counts = [
        int(spherical_counts[int(species)]) if spherical_counts else 0 for species in box_species
    ]
    total = int(sum(rows * count for rows, count in zip(box_rows, box_counts)))
    allocate_box_tables(
        workspace, {"box_beta_y_spherical": (total,), "box_beta_y_gradient": (3 * total,)}
    )
    spherical_out = workspace.array("box_beta_y_spherical")
    gradient_out = workspace.array("box_beta_y_gradient")
    points_dev = workspace.array("box_spherical_points") if total > 0 else None
    cursor = 0
    for box, species in enumerate(box_species):
        rows = int(box_rows[box])
        count = int(box_counts[box])
        if count == 0 or rows == 0:
            continue
        slot = int(species)
        first = int(spherical_offsets[slot])
        shift = positions_dev[box] - anchor_centers[box]
        relative = points_dev[first:first + count] - shift[None, :]
        projector_nodes = cupy.asarray(
            np.concatenate(([0.0], np.asarray(mask_nodes[slot], dtype=np.float64)))
        )
        projector = workspace.array("box_beta_spline", slot)
        levels = angular[slot]
        cutoff = float(cutoff_by_species[slot])
        block = spherical_out[cursor:cursor + rows * count].reshape(rows, count)
        gradient_block = gradient_out[
            3 * cursor:3 * cursor + 3 * rows * count
        ].reshape(3 * rows, count)
        for start, stop in _chunk_ranges(count):
            radii, unit = _displacement_radii_unit(cupy, relative[start:stop])
            block[:, start:stop] = calc_beta_y_table(
                cupy, projector, projector_nodes, levels, cutoff, radii, unit
            )
            gradient_block[:, start:stop] = calc_beta_y_gradient(
                cupy, projector, projector_nodes, levels, cutoff, radii, unit
            )
        cursor += rows * count


def _scratch_bytes(
    workspace: GpuWorkspace, nspecies: int, max_rows: int, mask_nodes: Sequence[object]
) -> int:
    """构建期瞬时 scratch 上界（字节）：稠密三对角求解 O(nmesh²) vs 分块窗口（D9 记账）。"""
    spline = 0
    for kappa in range(int(nspecies)):
        nmesh = int(workspace.pwproj_radial_sizes[kappa])
        spline = max(spline, 8 * max(nmesh - 2, 0) ** 2)
    chunk = 8 * POINT_CHUNK * (STENCIL_ENTRIES * 2 + max_rows * 4 + 16)
    # wave-38/RS-C1：掩模带限投影子建表瞬时 scratch（正向 j_l 矩阵 nrs×128·8B + 逆矩阵
    # (m+1)×128·8B + β/mask 采样；nrs ≤ 8·(nmesh + mask 点数)）。
    transform = 0
    for kappa in range(int(nspecies)):
        nmesh = int(workspace.pwproj_radial_sizes[kappa])
        mask_count = int(np.asarray(mask_nodes[kappa], dtype=np.float64).size)
        nodes = 8 * (nmesh + mask_count) * 128 * 8
        inverse = 8 * (mask_count + 1) * 128 * 8
        transform = max(transform, nodes + inverse)
    return int(max(spline, chunk, transform))


def ensure_local_radial(owner, species_bag: Sequence[object]) -> list[NDArray[np.float64]]:
    """GPU 轨 V_loc 表：唯一来源 = species_bag；stress staging 已备时同值短路写既有槽。

    未 ``allocate_stress`` 时不建第二张 V_loc r 表（GPU 的应力 staging 槽由 ``allocate_stress``
    定尺；S1 v_sr 构建直接从 species_bag 的 PP_LOCAL 取表并上行到 device 过程量）。
    """
    workspace = owner._open_workspace()  # type: ignore[attr-defined]
    cupy = workspace.cupy
    tables: list[NDArray[np.float64]] = []
    for kappa, bag in enumerate(species_bag):
        local = bag.get("local") if isinstance(bag, dict) else None
        if local is None:
            raise ValueError(f"species_bag[{kappa}] 缺 PP_LOCAL（local）表，无法构建 S1 v_sr")
        values = np.ascontiguousarray(np.asarray(local, dtype=np.float64).reshape(-1))
        size = int(workspace.pwproj_radial_sizes[int(kappa)])
        if size != values.size:
            raise ValueError(
                f"物种 {kappa} 的 PP_LOCAL 表长 {values.size} != pwproj 径向网格点数 "
                f"{size}（须先 init_pwproj_tables 建 A 路线表；禁第二张 V_loc r 表）"
            )
        if workspace.stress is not None:
            slot = workspace.stress.slot("local_radial", int(kappa))
            same = bool(
                cupy.asnumpy(cupy.array_equal(slot, cupy.asarray(values, dtype=cupy.float64)))
            )
            if not same:
                owner.push_stress_local_radial(values, int(kappa))  # type: ignore[attr-defined]
        tables.append(values)
    return tables


def spherical_table_key(
    owner, s1_key: int, spherical_offsets: NDArray[np.int64], positions_fingerprint: str
) -> int:
    """β·Y 球格点表独立内容键：``s1_key`` ∪ 球格点偏移 ∪ 球格点内容版本 ∪ **positions 指纹**。

    threads/mpi 轨由 C++ ``spherical_table_key`` 就地读驻留球点/权内容与相对固定锚位移算键；
    GPU 轨等价内容键取 ``sphere_version``（球点/权写点内容变化才 bump 的进程内版本）与当前
    positions 内容指纹（D4：原子离锚 ⇒ 球表数值须重建）⇒ 零 device→host 内容快照。
    """
    from ..._box_cache import _digest  # noqa: PLC0415（避开导入环）
    from ..._boxes.geometry import sphere_version_of  # noqa: PLC0415（避开导入环）

    version = sphere_version_of(owner)
    return _digest(
        [
            np.asarray([float(s1_key)], dtype=np.float64),
            np.ascontiguousarray(np.asarray(spherical_offsets, dtype=np.float64)),
            np.asarray([-1.0 if version is None else float(version)], dtype=np.float64),
            str(positions_fingerprint),
        ],
        b"adm-box-spherical-v2",
    )


def prepare_box_cache(
    session: object,
    owner: object,
    workspace: GpuWorkspace,
    *,
    descriptor: Mapping[str, object],
    nspecies: int,
    rc: NDArray[np.float64],
    box_species: NDArray[np.int32],
    mask_nodes: Sequence[object],
    mask_values: Sequence[object],
    local_tables: Sequence[object],
    beta_support_radii: NDArray[np.float64],
    eta: float,
    s1_key: int,
    s2_key: int,
    spherical_offsets: NDArray[np.int64],
    refine: int,
    mesh_shape: Sequence[int],
    box_points: NDArray[np.float64],
    box_anchor_centers: NDArray[np.float64],
    positions_fingerprint: str,
) -> tuple[int, int, dict[str, int]]:
    """GPU 轨 ``init_box_cache`` 的完整 device 入口：建表 + 计数/显存描述符入账。

    ADR-0085 D4/D8：``box_points``（(Σnb,3) 固定盒点，host 一次下推 device 驻留）、
    ``box_anchor_centers``（(nbox,3) 球固定锚中心）与 ``positions_fingerprint``（球表内容键
    的 positions 分量）由调用方显式给出。

    Returns
        ``(spline_build_count, table_build_count, accounting)``：``accounting`` = 描述符追加键
        （球表构建计数、device 槽字节、构建期 scratch、``vram_bytes`` / ``peak_vram_bytes``）。
    """
    spherical_key = spherical_table_key(
        owner, int(s1_key), spherical_offsets, positions_fingerprint
    )
    angular_by_species = workspace.pwproj_angular_by_species
    channel_counts = [len(item) for item in angular_by_species[: int(nspecies)]]
    support = np.asarray(beta_support_radii, dtype=np.float64).reshape(-1)
    if int(support.size) != int(sum(channel_counts)):
        raise ValueError(
            f"beta_support_radii 长({int(support.size)})须等于逐物种通道总数"
            f"({int(sum(channel_counts))})"
        )
    offsets = np.zeros(len(channel_counts) + 1, dtype=np.int64)
    offsets[1:] = np.cumsum(np.asarray(channel_counts, dtype=np.int64))
    support_by_species = [
        np.ascontiguousarray(support[int(offsets[kappa]):int(offsets[kappa + 1])])
        for kappa in range(len(channel_counts))
    ]
    counts = prepare_box_cache_device(
        workspace,
        nspecies=int(nspecies),
        rc=rc,
        box_species=[int(value) for value in box_species],
        box_shapes=[tuple(int(axis) for axis in row) for row in descriptor["grid_shape"]],
        box_counts=[int(value) for value in descriptor["grid_npt"]],
        box_points=np.ascontiguousarray(box_points, dtype=np.float64).reshape(-1, 3),
        box_anchor_centers=np.ascontiguousarray(box_anchor_centers, dtype=np.float64).reshape(-1, 3),
        angular_by_species=angular_by_species,
        mask_nodes=mask_nodes,
        mask_values=mask_values,
        local_tables=local_tables,
        beta_support_radii=support_by_species,
        eta=float(eta),
        s1_key=int(s1_key),
        s2_key=int(s2_key),
        spherical_key=int(spherical_key),
        spherical_offsets=spherical_offsets,
        refine=int(refine),
        grid_shape=mesh_shape,
        cell=np.asarray(session.lattice(), dtype=np.float64).reshape(3, 3),
    )
    accounting = {
        "spherical_table_build_count": int(counts[2]),
        "box_cache_bytes": int(box_cache_bytes(workspace)),
        "box_cache_build_scratch_bytes": int(counts[3]),
        "vram_bytes": int(workspace.vram_bytes()),
        "peak_vram_bytes": int(workspace.peak_vram_bytes()),
    }
    return int(counts[0]), int(counts[1]), accounting


def prepare_box_cache_device(
    workspace,
    *,
    nspecies: int,
    rc: np.ndarray,
    box_species: Sequence[int],
    box_shapes: Sequence[Sequence[int]],
    box_counts: Sequence[int],
    box_points: np.ndarray,
    box_anchor_centers: np.ndarray,
    angular_by_species: Sequence[Sequence[int]],
    mask_nodes: Sequence[object],
    mask_values: Sequence[object],
    local_tables: Sequence[object],
    beta_support_radii: Sequence[object],
    eta: float,
    s1_key: int,
    s2_key: int,
    spherical_key: int,
    spherical_offsets: np.ndarray,
    refine: int,
    grid_shape: Sequence[int],
    cell: np.ndarray,
) -> tuple[int, int, int, int]:
    """GPU 轨 ``init_box_cache`` 的 device 建表编排（S1 → S2；独立球表分支）。

    Returns
        ``(spline_build_count, table_build_count, spherical_build_count, scratch_bytes)``。
    """
    cupy = workspace.cupy
    angular = [[int(level) for level in item] for item in angular_by_species]
    offsets = np.asarray(spherical_offsets, dtype=np.int64).reshape(-1)
    counts = (
        [int(offsets[kappa + 1] - offsets[kappa]) for kappa in range(int(nspecies))]
        if offsets.size == int(nspecies) + 1 else []
    )
    rebuild_spline = not (
        workspace.box_spline_ready and int(workspace.box_species_key) == int(s1_key)
    )
    rebuild_table = rebuild_spline or not (
        workspace.box_table_ready and int(workspace.box_shape_key) == int(s2_key)
    )
    rebuild_spherical = rebuild_spline or not (
        workspace.box_spherical_ready and int(workspace.box_spherical_key) == int(spherical_key)
    )
    points_host = np.ascontiguousarray(box_points, dtype=np.float64).reshape(-1, 3)
    # 固定盒点 device 槽随 S2 同代：S2 重建或槽缺失时才重下推（同代多次 init 零搬运）。
    try:
        workspace.array("box_points")
        need_points = rebuild_table
    except RuntimeError:
        need_points = True
    if need_points:
        allocate_box_tables(workspace, {"box_points": (int(points_host.shape[0]), 3)})
        workspace.array("box_points")[...] = cupy.asarray(points_host)
    if rebuild_spline:
        _build_splines(
            workspace, cupy, nspecies=int(nspecies), rc=rc, angular=angular,
            mask_nodes=mask_nodes, mask_values=mask_values, local_tables=local_tables,
            beta_support_radii=beta_support_radii, eta=float(eta),
        )
        workspace.box_species_key = int(s1_key)
        workspace.box_spline_ready = True
        workspace.box_spline_build_count += 2 * int(nspecies)
    anchor_dev = cupy.asarray(
        np.ascontiguousarray(box_anchor_centers, dtype=np.float64).reshape(-1, 3)
    )
    if rebuild_table:
        inverse = _invert_cell(cupy, cell)
        refined_shape = tuple(int(refine) * int(axis) for axis in grid_shape)
        _build_box_tables(
            workspace, cupy, box_species=box_species, box_counts=box_counts,
            angular=angular, cutoff_by_species=rc,
            grid_shape=refined_shape, inverse=inverse, spherical_offsets=offsets,
            spherical_counts=counts, mask_nodes=mask_nodes,
            box_points_dev=workspace.array("box_points"), anchor_centers=anchor_dev,
        )
        workspace.box_shape_key = int(s2_key)
        workspace.box_table_ready = True
        workspace.box_table_build_count += 1
    if rebuild_spherical:
        _build_spherical_beta_tables(
            workspace, cupy, angular=angular,
            spherical_offsets=offsets, spherical_counts=counts,
            cutoff_by_species=rc, mask_nodes=mask_nodes, box_species=box_species,
            anchor_centers=anchor_dev, positions_dev=workspace.array("positions"),
        )
        workspace.box_spherical_key = int(spherical_key)
        workspace.box_spherical_ready = True
        workspace.box_spherical_build_count += 1
    workspace.box_cache_ready = bool(workspace.box_spline_ready and workspace.box_table_ready)
    max_rows = max((_row_count(item) for item in angular), default=0)
    workspace.box_cache_scratch_bytes = _scratch_bytes(
        workspace, int(nspecies), max_rows, mask_nodes
    )
    return (
        int(workspace.box_spline_build_count),
        int(workspace.box_table_build_count),
        int(workspace.box_spherical_build_count),
        int(workspace.box_cache_scratch_bytes),
    )
