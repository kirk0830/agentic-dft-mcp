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

from ..box_spline import (
    build_beta_radial_spline,
    build_short_radial_spline,
    calc_beta_y_gradient,
    calc_beta_y_table,
    calc_short_box_table,
)
from .slots import POINT_CHUNK, STENCIL_ENTRIES, allocate_box_splines, allocate_box_tables, box_cache_bytes

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    import cupy as cp
    from numpy.typing import NDArray

    from ..workspace import GpuWorkspace

__all__ = [
    "POINT_CHUNK",
    "STENCIL_ENTRIES",
    "ensure_local_radial",
    "prepare_box_cache",
    "prepare_box_cache_device",
    "spherical_table_key",
]

#: 单精度余量里的 ``double`` 机器 epsilon（``std::numeric_limits<double>::epsilon()``）。
_EPSILON = float(np.finfo(np.float64).eps)

def _chunk_ranges(count: int) -> list[tuple[int, int]]:
    """按 :data:`POINT_CHUNK` 切分 ``[0, count)`` 的块范围表。"""
    return [(start, min(start + POINT_CHUNK, int(count)))
            for start in range(0, int(count), POINT_CHUNK)]


def _row_count(angular: Sequence[int]) -> int:
    """β·Y 行数 ``Σ_通道 (2·l + 1)``（同 C++ ``beta_y_row_count``）。"""
    return int(sum(2 * int(level) + 1 for level in angular))


def _round_half_away(cupy, values: cp.ndarray) -> cp.ndarray:
    """``std::round`` 语义（半值远离零；cupy.round 是 half-to-even，须避）。"""
    return cupy.sign(values) * cupy.floor(cupy.abs(values) + 0.5)


def _round_fraction_to_node(
    cupy, fraction: cp.ndarray, grid_points: int
) -> cp.ndarray:
    """近节点分数确定性吸附（同 C++ ``round_fraction_to_node``；非有限原样传播）。"""
    extent = float(int(grid_points))
    scaled = fraction * extent
    nearest = _round_half_away(cupy, scaled)
    tolerance = 16.0 * _EPSILON * extent
    close = cupy.abs(scaled - nearest) <= tolerance
    snapped = nearest / extent
    wrapped = snapped - cupy.floor(snapped)
    snapped = cupy.where((snapped >= 1.0) | (snapped < 0.0), wrapped, snapped)
    return cupy.where(cupy.isfinite(fraction) & close, snapped, fraction)


def _hermite_axis(
    cupy, grid_points: int, fraction: cp.ndarray
) -> tuple[cp.ndarray, cp.ndarray, tuple, tuple]:
    """单轴 Hermite 基（同 C++ ``calc_hermite_basis``；均匀节点 k/n，k = 0..n）。

    Returns
        ``(node0, node1, weight0, weight1)``：相邻节点下标各 ``(npoints,)`` int64；
        权各 ``(value_coeff, derivative_coeff)`` 两张 ``(npoints,)``（区间外为端点线性外推支）。
    """
    extent = int(grid_points)
    nodes = cupy.arange(extent + 1, dtype=cupy.float64) / float(extent)
    snapped = _round_fraction_to_node(cupy, fraction, extent)
    below = snapped < nodes[0]
    above = snapped > nodes[extent]
    outside = below | above
    interval = cupy.clip(
        cupy.searchsorted(nodes, snapped, side="right") - 1, 0, extent - 1
    )
    second = interval + 1
    spacing = nodes[second] - nodes[interval]
    delta = (snapped - nodes[interval]) / spacing
    delta2 = delta * delta
    delta3 = delta2 * delta
    weight00 = 2.0 * delta3 - 3.0 * delta2 + 1.0
    weight10 = -2.0 * delta3 + 3.0 * delta2
    weight01 = (delta3 - 2.0 * delta2 + delta) * spacing
    weight11 = (delta3 - delta2) * spacing
    edge = cupy.where(below, 0, extent).astype(cupy.int64)
    weight00 = cupy.where(outside, 1.0, weight00)
    weight10 = cupy.where(outside, 0.0, weight10)
    weight01 = cupy.where(outside, snapped - nodes[edge], weight01)
    weight11 = cupy.where(outside, 0.0, weight11)
    node0 = cupy.where(outside, edge, interval).astype(cupy.int64)
    node1 = cupy.where(outside, edge, second).astype(cupy.int64)
    return node0, node1, (weight00, weight01), (weight10, weight11)


def _invert_cell(cupy, cell: cp.ndarray | np.ndarray) -> cp.ndarray:
    """晶格矢 3×3（行 = 晶格矢）的逆矩阵（同 C++ ``invert_cell`` 逐式同序；device 3×3）。"""
    matrix = cupy.asarray(cell, dtype=cupy.float64).reshape(3, 3)
    if not bool(cupy.asnumpy(cupy.all(cupy.isfinite(matrix)))):
        raise ValueError("stencil cell 含非有限分量（晶格矢须有限）")
    first_x, first_y, first_z = matrix[0, 0], matrix[0, 1], matrix[0, 2]
    second_x, second_y, second_z = matrix[1, 0], matrix[1, 1], matrix[1, 2]
    third_x, third_y, third_z = matrix[2, 0], matrix[2, 1], matrix[2, 2]
    determinant = (
        first_x * (second_y * third_z - second_z * third_y)
        - first_y * (second_x * third_z - second_z * third_x)
        + first_z * (second_x * third_y - second_y * third_x)
    )
    if float(cupy.asnumpy(determinant)) == 0.0:
        raise ValueError("stencil cell 奇异（det = 0），无法求逆")
    scale = 1.0 / determinant
    return cupy.stack(
        [
            scale * (second_y * third_z - second_z * third_y),
            scale * (first_z * third_y - first_y * third_z),
            scale * (first_y * second_z - first_z * second_y),
            scale * (second_z * third_x - second_x * third_z),
            scale * (first_x * third_z - first_z * third_x),
            scale * (first_z * second_x - first_x * second_z),
            scale * (second_x * third_y - second_y * third_x),
            scale * (first_y * third_x - first_x * third_y),
            scale * (first_x * second_y - first_y * second_x),
        ]
    ).reshape(3, 3)


def _stencil_tables(
    cupy, points: cp.ndarray, grid_shape: Sequence[int], inverse: cp.ndarray
) -> tuple[cp.ndarray, cp.ndarray]:
    """几何插值 stencil（同 C++ ``build_interpolation_stencil``；``points`` = 绝对坐标 (n,3)）。

    Returns
        ``(weights, offsets)``：各 ``(n, 64)``（weights f64、offsets int64；列序
        k = node_slot·8 + table_index，乘序 ``(wx·wy)·wz``；偏移 = pad+wrap 表 C-order）。
    """
    count = int(points.shape[0])
    weights = cupy.empty((count, STENCIL_ENTRIES), dtype=cupy.float64)
    offsets = cupy.empty((count, STENCIL_ENTRIES), dtype=cupy.int64)
    if count == 0:
        return weights, offsets
    cart_x = points[:, 0]
    cart_y = points[:, 1]
    cart_z = points[:, 2]
    fraction_x = cart_x * inverse[0, 0] + cart_y * inverse[1, 0] + cart_z * inverse[2, 0]
    fraction_y = cart_x * inverse[0, 1] + cart_y * inverse[1, 1] + cart_z * inverse[2, 1]
    fraction_z = cart_x * inverse[0, 2] + cart_y * inverse[1, 2] + cart_z * inverse[2, 2]
    fraction_x = fraction_x - cupy.floor(fraction_x)
    fraction_y = fraction_y - cupy.floor(fraction_y)
    fraction_z = fraction_z - cupy.floor(fraction_z)
    basis_x = _hermite_axis(cupy, int(grid_shape[0]), fraction_x)
    basis_y = _hermite_axis(cupy, int(grid_shape[1]), fraction_y)
    basis_z = _hermite_axis(cupy, int(grid_shape[2]), fraction_z)
    padded_y = int(grid_shape[1]) + 1
    padded_z = int(grid_shape[2]) + 1
    column = 0
    for slot_x in range(2):
        for slot_y in range(2):
            for slot_z in range(2):
                node_offset = (
                    (basis_x[slot_x] * padded_y + basis_y[slot_y]) * padded_z
                    + basis_z[slot_z]
                )
                weight_x = basis_x[2 + slot_x]
                weight_y = basis_y[2 + slot_y]
                weight_z = basis_z[2 + slot_z]
                for table_index in range(8):
                    deriv_x = table_index & 1
                    deriv_y = (table_index >> 1) & 1
                    deriv_z = (table_index >> 2) & 1
                    weights[:, column] = (
                        weight_x[deriv_x] * weight_y[deriv_y]
                    ) * weight_z[deriv_z]
                    offsets[:, column] = node_offset
                    column += 1
    return weights, offsets


def _displacement_radii_unit(
    cupy, deltas: cp.ndarray
) -> tuple[cp.ndarray, cp.ndarray]:
    """位移 → 半径与单位方向（同 C++ ``calc_displacement_radii_unit``；零向量给零方向）。"""
    delta_x = deltas[:, 0]
    delta_y = deltas[:, 1]
    delta_z = deltas[:, 2]
    radii = cupy.sqrt(delta_x * delta_x + delta_y * delta_y + delta_z * delta_z)
    positive = radii > 0.0
    safe = cupy.where(positive, radii, 1.0)
    unit = cupy.where(positive[:, None], deltas / safe[:, None], 0.0)
    return radii, unit


def _box_grid_deltas(
    cupy, origin: cp.ndarray, spacing: cp.ndarray, shape: Sequence[int], center: cp.ndarray,
    start: int, stop: int,
) -> cp.ndarray:
    """盒点位移 ``origin + (i,j,k)·spacing − center`` 的一个分块（C-order，z 最快）。"""
    index = cupy.arange(int(start), int(stop), dtype=cupy.int64)
    plane = int(shape[1]) * int(shape[2])
    counts = (index // plane, (index // int(shape[2])) % int(shape[1]), index % int(shape[2]))
    deltas = cupy.empty((int(stop) - int(start), 3), dtype=cupy.float64)
    for axis in range(3):
        deltas[:, axis] = (
            origin[axis] + counts[axis].astype(cupy.float64) * spacing[axis] - center[axis]
        )
    return deltas


def _fill_spherical_stencil(
    workspace: GpuWorkspace, cupy, *, box_species: Sequence[int], spherical_offsets: NDArray[np.int64],
    spherical_box_counts: Sequence[int], grid_shape: Sequence[int], inverse: cp.ndarray,
) -> None:
    """球格点 stencil 表（绝对坐标 = 原子中心 + 该盒物种球格点偏移；逐盒取其物种切片）。"""
    points_dev = workspace.array("box_spherical_points")
    positions = workspace.array("positions")
    weights_out = workspace.array("spherical_upload_weights")
    offsets_out = workspace.array("spherical_upload_offsets")
    cursor = 0
    for box, species in enumerate(box_species):
        count = int(spherical_box_counts[box])
        if count == 0:
            continue
        first = int(spherical_offsets[int(species)])
        relative = points_dev[first:first + count]
        center = positions[box]
        weights_view = weights_out[cursor * STENCIL_ENTRIES:(cursor + count) * STENCIL_ENTRIES]
        offsets_view = offsets_out[cursor * STENCIL_ENTRIES:(cursor + count) * STENCIL_ENTRIES]
        weights_view = weights_view.reshape(count, STENCIL_ENTRIES)
        offsets_view = offsets_view.reshape(count, STENCIL_ENTRIES)
        for start, stop in _chunk_ranges(count):
            absolute = relative[start:stop] + center[None, :]
            chunk_weights, chunk_offsets = _stencil_tables(cupy, absolute, grid_shape, inverse)
            weights_view[start:stop] = chunk_weights
            offsets_view[start:stop] = chunk_offsets.astype(cupy.float64)
        cursor += count


def _build_splines(
    workspace: GpuWorkspace, cupy, *, nspecies: int, rc: NDArray[np.float64],
    angular: Sequence[Sequence[int]], mask_nodes: Sequence[object], mask_values: Sequence[object],
    local_tables: Sequence[object],
) -> None:
    """S1 物种径向样条（β 族 + v_sr；物种级一份，写 device 槽）。"""
    beta_shapes = []
    short_shapes = []
    for kappa in range(int(nspecies)):
        channels = len(angular[kappa])
        nmesh = int(workspace.pwproj_radial_sizes[kappa])
        beta_shapes.append((channels, 4, nmesh - 1))
        short_shapes.append((1, 4, nmesh - 1))
    allocate_box_splines(workspace, beta_shapes, short_shapes)
    for kappa in range(int(nspecies)):
        channels = len(angular[kappa])
        nmesh = int(workspace.pwproj_radial_sizes[kappa])
        nodes = workspace.array("pwproj_grid_radius", kappa)
        radial = workspace.array("pwproj_radial", kappa).reshape(channels, nmesh)
        workspace.array("box_beta_spline", kappa)[...] = build_beta_radial_spline(
            cupy, nodes, radial
        )
        workspace.array("box_short_spline", kappa)[...] = build_short_radial_spline(
            cupy, nodes,
            cupy.asarray(local_tables[kappa], dtype=cupy.float64),
            cupy.asarray(mask_nodes[kappa], dtype=cupy.float64),
            cupy.asarray(mask_values[kappa], dtype=cupy.float64),
            float(rc[kappa]),
        )


def _build_box_tables(
    workspace: GpuWorkspace, cupy, *, box_species: Sequence[int], box_shapes: Sequence[Sequence[int]],
    box_points: Sequence[int], angular: Sequence[Sequence[int]], cutoff_by_species: NDArray[np.float64],
    grid_shape: Sequence[int], inverse: cp.ndarray, spherical_offsets: NDArray[np.int64],
    spherical_counts: Sequence[int],
) -> None:
    """S2 几何派生表（β·Y uniform、v_sr 盒表、上盒 stencil、球格点 stencil）写 device 槽。"""
    rows_by_species = [_row_count(item) for item in angular]
    box_rows = [rows_by_species[int(species)] for species in box_species]
    total_points = int(sum(box_points))
    spherical_box_counts = (
        [int(spherical_counts[int(species)]) for species in box_species]
        if spherical_counts else []
    )
    spherical_stencil_total = STENCIL_ENTRIES * int(sum(spherical_box_counts))
    allocate_box_tables(
        workspace,
        {
            "box_beta_y_uniform": (
                int(sum(rows * count for rows, count in zip(box_rows, box_points))),
            ),
            "box_short_values": (total_points,),
            "box_upload_weights": (STENCIL_ENTRIES * total_points,),
            "box_upload_offsets": (STENCIL_ENTRIES * total_points,),
            "spherical_upload_weights": (spherical_stencil_total,),
            "spherical_upload_offsets": (spherical_stencil_total,),
        }
    )
    origin = workspace.array("box_grid_origin")
    spacing = workspace.array("box_grid_spacing")
    positions = workspace.array("positions")
    uniform_out = workspace.array("box_beta_y_uniform")
    short_out = workspace.array("box_short_values")
    weights_view = workspace.array("box_upload_weights").reshape(total_points, STENCIL_ENTRIES)
    offsets_view = workspace.array("box_upload_offsets").reshape(total_points, STENCIL_ENTRIES)
    uniform_cursor = 0
    point_cursor = 0
    for box, species in enumerate(box_species):
        slot = int(species)
        rows = int(box_rows[box])
        count = int(box_points[box])
        shape = box_shapes[box]
        center = positions[box]
        nodes = workspace.array("pwproj_grid_radius", slot)
        beta = workspace.array("box_beta_spline", slot)
        short = workspace.array("box_short_spline", slot)
        cutoff = float(cutoff_by_species[slot])
        levels = angular[slot]
        block = uniform_out[uniform_cursor:uniform_cursor + rows * count].reshape(rows, count)
        for start, stop in _chunk_ranges(count):
            deltas = _box_grid_deltas(
                cupy, origin[box], spacing[box], shape, center, start, stop
            )
            radii, unit = _displacement_radii_unit(cupy, deltas)
            block[:, start:stop] = calc_beta_y_table(cupy, beta, nodes, levels, radii, unit)
            short_out[point_cursor + start:point_cursor + stop] = calc_short_box_table(
                cupy, short, nodes, cutoff, radii
            )
            absolute = deltas + center[None, :]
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
            inverse=inverse,
        )


def _build_spherical_beta_tables(
    workspace: GpuWorkspace, cupy, *, nspecies: int, angular: Sequence[Sequence[int]],
    spherical_offsets: NDArray[np.int64], spherical_counts: Sequence[int],
) -> None:
    """β·Y 球格点表 + ∇βY 梯度表（位置无关；物种升序相接，独立内容键裁决）。"""
    rows_by_species = [_row_count(item) for item in angular]
    total = int(sum(
        rows_by_species[kappa] * (int(spherical_counts[kappa]) if spherical_counts else 0)
        for kappa in range(int(nspecies))
    ))
    allocate_box_tables(
        workspace, {"box_beta_y_spherical": (total,), "box_beta_y_gradient": (3 * total,)}
    )
    spherical_out = workspace.array("box_beta_y_spherical")
    gradient_out = workspace.array("box_beta_y_gradient")
    points_dev = workspace.array("box_spherical_points") if total > 0 else None
    cursor = 0
    for kappa in range(int(nspecies)):
        rows = rows_by_species[kappa]
        count = int(spherical_counts[kappa]) if spherical_counts else 0
        if count == 0 or rows == 0:
            continue
        first = int(spherical_offsets[kappa])
        relative = points_dev[first:first + count]
        nodes = workspace.array("pwproj_grid_radius", kappa)
        beta = workspace.array("box_beta_spline", kappa)
        levels = angular[kappa]
        block = spherical_out[cursor:cursor + rows * count].reshape(rows, count)
        gradient_block = gradient_out[
            3 * cursor:3 * cursor + 3 * rows * count
        ].reshape(3 * rows, count)
        for start, stop in _chunk_ranges(count):
            radii, unit = _displacement_radii_unit(cupy, relative[start:stop])
            block[:, start:stop] = calc_beta_y_table(cupy, beta, nodes, levels, radii, unit)
            gradient_block[:, start:stop] = calc_beta_y_gradient(
                cupy, beta, nodes, levels, radii, unit
            )
        cursor += rows * count


def _scratch_bytes(workspace: GpuWorkspace, nspecies: int, max_rows: int) -> int:
    """构建期瞬时 scratch 上界（字节）：稠密三对角求解 O(nmesh²) vs 分块窗口（D9 记账）。"""
    spline = 0
    for kappa in range(int(nspecies)):
        nmesh = int(workspace.pwproj_radial_sizes[kappa])
        spline = max(spline, 8 * max(nmesh - 2, 0) ** 2)
    chunk = 8 * POINT_CHUNK * (STENCIL_ENTRIES * 2 + max_rows * 4 + 16)
    return int(max(spline, chunk))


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
    owner, s1_key: int, spherical_offsets: NDArray[np.int64]
) -> int:
    """β·Y 球格点表独立内容键（H2 例外）：``s1_key`` ∪ 球格点偏移 ∪ 球格点内容版本。

    threads/mpi 轨由 C++ ``spherical_table_key`` 就地读驻留球点/权内容算键；GPU 轨等价内容键取
    ``sphere_version``（球点/权写点内容变化才 bump 的进程内版本，同值写不 bump；setup/clean 作废
    与槽就绪位同位）⇒ 零 device→host 内容快照，普通离子步（球内容不变）键不变、跳过重建。
    """
    from ..._box_cache import _digest  # noqa: PLC0415（避开导入环）
    from ..._boxes.geometry import sphere_version_of  # noqa: PLC0415（避开导入环）

    version = sphere_version_of(owner)
    return _digest(
        [
            np.asarray([float(s1_key)], dtype=np.float64),
            np.ascontiguousarray(np.asarray(spherical_offsets, dtype=np.float64)),
            np.asarray([-1.0 if version is None else float(version)], dtype=np.float64),
        ],
        b"adm-box-spherical-v1",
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
    s1_key: int,
    s2_key: int,
    spherical_offsets: NDArray[np.int64],
    refine: int,
    mesh_shape: Sequence[int],
) -> tuple[int, int, dict[str, int]]:
    """GPU 轨 ``init_box_cache`` 的完整 device 入口：建表 + 计数/显存描述符入账。

    Returns
        ``(spline_build_count, table_build_count, accounting)``：``accounting`` = 描述符追加键
        （球表构建计数、device 槽字节、构建期 scratch、``vram_bytes`` / ``peak_vram_bytes``）。
    """
    spherical_key = spherical_table_key(owner, int(s1_key), spherical_offsets)
    counts = prepare_box_cache_device(
        workspace,
        nspecies=int(nspecies),
        rc=rc,
        box_species=[int(value) for value in box_species],
        box_shapes=[tuple(int(axis) for axis in row) for row in descriptor["grid_shape"]],
        box_points=[int(value) for value in descriptor["grid_npt"]],
        angular_by_species=workspace.pwproj_angular_by_species,
        mask_nodes=mask_nodes,
        mask_values=mask_values,
        local_tables=local_tables,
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
    box_points: Sequence[int],
    angular_by_species: Sequence[Sequence[int]],
    mask_nodes: Sequence[object],
    mask_values: Sequence[object],
    local_tables: Sequence[object],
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
    if rebuild_spline:
        _build_splines(
            workspace, cupy, nspecies=int(nspecies), rc=rc, angular=angular,
            mask_nodes=mask_nodes, mask_values=mask_values, local_tables=local_tables,
        )
        workspace.box_species_key = int(s1_key)
        workspace.box_spline_ready = True
        workspace.box_spline_build_count += 2 * int(nspecies)
    if rebuild_table:
        inverse = _invert_cell(cupy, cell)
        refined_shape = tuple(int(refine) * int(axis) for axis in grid_shape)
        _build_box_tables(
            workspace, cupy, box_species=box_species, box_shapes=box_shapes,
            box_points=box_points, angular=angular, cutoff_by_species=rc,
            grid_shape=refined_shape, inverse=inverse, spherical_offsets=offsets,
            spherical_counts=counts,
        )
        workspace.box_shape_key = int(s2_key)
        workspace.box_table_ready = True
        workspace.box_table_build_count += 1
    if rebuild_spherical:
        _build_spherical_beta_tables(
            workspace, cupy, nspecies=int(nspecies), angular=angular,
            spherical_offsets=offsets, spherical_counts=counts,
        )
        workspace.box_spherical_key = int(spherical_key)
        workspace.box_spherical_ready = True
        workspace.box_spherical_build_count += 1
    workspace.box_cache_ready = bool(workspace.box_spline_ready and workspace.box_table_ready)
    max_rows = max((_row_count(item) for item in angular), default=0)
    workspace.box_cache_scratch_bytes = _scratch_bytes(workspace, int(nspecies), max_rows)
    return (
        int(workspace.box_spline_build_count),
        int(workspace.box_table_build_count),
        int(workspace.box_spherical_build_count),
        int(workspace.box_cache_scratch_bytes),
    )
