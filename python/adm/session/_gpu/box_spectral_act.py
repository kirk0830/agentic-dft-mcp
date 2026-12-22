"""GPU 轨盒局域 NUFFT / 上盒 / 回积 act 操作（wave-25/G4；ADR-0078 D5/D3/D9/D11）。

**一句话**：消费 G3 device 窗/去卷积/索引/plan 表与 G2 device stencil 表，在 device 上执行
``spread_g_to_boxes`` / ``gather_boxes_to_g``（KB 窗 NUFFT type-2/type-1，同 ``src/pw/box_spectral.cpp``
代数）、``upload_wave_to_boxes`` 的 ``grid_gather`` / ``grid_refine`` / ``spline`` / ``box_nufft``
路线与 ``accumulate_boxes_to_grid``（真离散伴随）。FFT 一律复用 G3 ``cupy.fft`` 口径
（:func:`adm.session._gpu.box_fft.transform_padded_batch` 与 :mod:`adm.scf.planewave_gpu`），
禁第二套 FFT/稀疏乘；act 期零窗表/plan 重建；device 几何表直取（禁 device→host 冗余快照）。

**显存纪律（ADR-0078 D9）**：逐带/逐 g 分块，峰值 scratch = O(padded 盒规模 + ng·w³ 块
+ ng·active_rows)，禁 ``ng×ng``。``g_vectors`` 非有限语义同 C++（spread 该批输出 NaN、gather
对应列 NaN）。
"""

from __future__ import annotations

import numpy as np

from adm.scf.planewave_gpu import fft_g_to_grid

from .box_fft import transform_padded_batch
from .box_spectral import TABLE_POINTS
from .box_spectral_stencil import accumulate_boxes_from_grid, upload_boxes_from_grid

__all__ = [
    "accumulate_boxes_to_grid",
    "box_nufft_spread",
    "gather_boxes_to_g",
    "spread_g_to_boxes",
    "upload_wave_to_boxes",
]

_PI = 3.141592653589793238462643383279502884
_ENTRIES = 64
#: g 分块目标条目上界（chunk × 每 g stencil 项数；D9 显存上限）。
_BLOCK_ENTRIES = 2_000_000
#: 单块 g 数上界。
_G_CHUNK = 64


def _window_weight(cupy, offsets, half_width: float, table, step: float):
    """KB 窗表 cubic Lagrange 查值（同 C++ ``window_weight``；表外 ``|offset|>K`` 为 0）。"""
    valid = cupy.abs(offsets) <= half_width + 1e-9
    clamped = cupy.clip(offsets, -half_width, half_width)
    coordinate = (clamped + half_width) / step
    index = cupy.clip(cupy.floor(coordinate).astype(cupy.int64), 1, TABLE_POINTS - 2)
    fraction = coordinate - index.astype(cupy.float64)
    first = table[index - 1]
    second = table[index]
    third = table[index + 1]
    fourth = table[index + 2]
    weight_minus_one = -fraction * (fraction - 1.0) * (fraction - 2.0) / 6.0
    weight_zero = (fraction + 1.0) * (fraction - 1.0) * (fraction - 2.0) / 2.0
    weight_one = -(fraction + 1.0) * fraction * (fraction - 2.0) / 2.0
    weight_two = (fraction + 1.0) * fraction * (fraction - 1.0) / 6.0
    weight = (
        weight_minus_one * first
        + weight_zero * second
        + weight_one * third
        + weight_two * fourth
    )
    return cupy.where(valid, weight, 0.0)


def _side_stencil(cupy, x_mod, modulus: int, half_width: float, table, step: float, slots: int):
    """单轴 KB 窗 stencil：环绕下标 ``(ng, S)`` 与权 ``(ng, S)``（同 C++ ``fill_side_stencil``）。"""
    first = cupy.floor(x_mod - half_width - 1e-9).astype(cupy.int64)
    offsets = cupy.arange(slots, dtype=cupy.int64)[None, :]
    k = first[:, None] + offsets
    delta = k.astype(cupy.float64) - x_mod[:, None]
    weight = _window_weight(cupy, delta, half_width, table, step)
    wrapped = cupy.mod(k, int(modulus))
    return wrapped, weight


def _axis_stencils(cupy, g_dev, spacing, padded_shape, half_width, table, step, slots):
    """三轴 KB 窗 stencil 生成（每轴 ``(ng, S)`` 环绕下标/权）。"""
    scale = (
        cupy.asarray(padded_shape, dtype=cupy.float64)
        * spacing
        / (2.0 * _PI)
    )
    stencils = []
    for axis in range(3):
        modulus = int(padded_shape[axis])
        x_mod = cupy.mod(g_dev[:, axis] * scale[axis], float(modulus))
        stencils.append(
            _side_stencil(cupy, x_mod, modulus, half_width, table, step, slots)
        )
    return stencils


def _g_chunk_size(slots: int) -> int:
    """按每 g stencil 体积自适应 g 分块（限制 scratch 条目数；D9）。"""
    per_g = max(int(slots) ** 3, 1)
    return max(1, min(_G_CHUNK, _BLOCK_ENTRIES // per_g))


def _box_index_offsets(workspace) -> tuple[list[int], int]:
    """逐盒点数 + 盒点数前缀和（只读 G3 device 表的元数据长度，无内容快照）。"""
    deconvs = workspace._data["box_spectral_deconv"]  # type: ignore[attr-defined]
    counts = [int(item.size) for item in deconvs]
    offsets = [0]
    for count in counts:
        offsets.append(offsets[-1] + count)
    return counts, offsets[-1]


def _table_metadata(workspace):
    """G3 device 表 + 几何 device 槽引用（直取 device 槽，禁 host 快照）。"""
    data = workspace._data  # type: ignore[attr-defined]
    return {
        "cupy": workspace.cupy,
        "table": data["box_spectral_window_table"],
        "deconvs": data["box_spectral_deconv"],
        "indices": data["box_spectral_padded_index"],
        "origins": data["box_spectral_shifted_origin"],
        "spacings": workspace.array("box_grid_spacing"),
        "padded_shapes": [
            tuple(int(axis) for axis in row) for row in workspace.box_spectral_padded_shapes
        ],
        "width": int(workspace.box_spectral_kernel_width),
    }


def _validate_g(g_vectors, ng: int):
    array = np.ascontiguousarray(np.asarray(g_vectors, dtype=np.float64))
    if array.ndim != 2 or array.shape[1] != 3 or int(array.shape[0]) != int(ng):
        raise ValueError(f"g_vectors 必须是 ({int(ng)}, 3) 的 float64 数组（G+k，Bohr⁻¹）")
    return array


def _spread_device(workspace, coefficients, nbands: int, ng: int, g_device):
    """device 侧 type-2 NUFFT（``g_device`` 为 device ``(ng,3)``）。"""
    meta = _table_metadata(workspace)
    cupy = meta["cupy"]
    table = meta["table"]
    width = meta["width"]
    half_width = 0.5 * float(width) + 1.5
    step = 2.0 * half_width / float(TABLE_POINTS)
    slots = 2 * int(np.ceil(half_width)) + 4
    counts, total_points = _box_index_offsets(workspace)
    output = cupy.zeros((int(nbands), total_points), dtype=cupy.complex128)
    if int(nbands) == 0 or total_points == 0 or int(ng) == 0:
        return output
    bad = cupy.any(~cupy.isfinite(g_device), axis=1)
    if bool(cupy.asnumpy(cupy.any(bad))):
        return cupy.full((int(nbands), total_points), complex(np.nan, np.nan), dtype=cupy.complex128)
    coeff = cupy.asarray(np.ascontiguousarray(coefficients, dtype=np.complex128))
    chunk_size = _g_chunk_size(slots)
    cursor = 0
    for box, count in enumerate(counts):
        offset = cursor
        cursor += count
        padded_shape = meta["padded_shapes"][box]
        padded_points = int(np.prod(np.asarray(padded_shape, dtype=np.int64)))
        stencils = _axis_stencils(
            cupy, g_device, meta["spacings"][box], padded_shape, half_width, table, step, slots
        )
        angle = g_device @ meta["origins"][box]
        phase = cupy.cos(angle) + 1j * cupy.sin(angle)
        padded_y = int(padded_shape[1])
        padded_z = int(padded_shape[2])
        for band in range(int(nbands)):
            scaled = coeff[band] * phase
            grid_real = cupy.zeros(padded_points, dtype=cupy.float64)
            grid_imag = cupy.zeros(padded_points, dtype=cupy.float64)
            for start in range(0, int(ng), chunk_size):
                stop = min(start + chunk_size, int(ng))
                index_x, weight_x = stencils[0][0][start:stop], stencils[0][1][start:stop]
                index_y, weight_y = stencils[1][0][start:stop], stencils[1][1][start:stop]
                index_z, weight_z = stencils[2][0][start:stop], stencils[2][1][start:stop]
                if count == 0:
                    continue
                flat_index = (
                    (index_x[:, :, None, None] * padded_y
                     + index_y[:, None, :, None]) * padded_z
                    + index_z[:, None, None, :]
                )
                weight = (
                    weight_x[:, :, None, None]
                    * weight_y[:, None, :, None]
                    * weight_z[:, None, None, :]
                )
                scaled_chunk = scaled[start:stop][:, None, None, None]
                term = cupy.where(weight != 0.0, scaled_chunk * weight, 0.0).reshape(-1)
                cupy.add.at(grid_real, flat_index.reshape(-1), term.real)
                cupy.add.at(grid_imag, flat_index.reshape(-1), term.imag)
            grid = (grid_real + 1j * grid_imag).reshape(padded_shape)
            padded_values = transform_padded_batch(
                cupy, grid[None, :, :, :], forward=False
            )[0].reshape(-1)
            output[band, offset:offset + count] = (
                padded_values[meta["indices"][box]] * meta["deconvs"][box]
            )
    return output


def spread_g_to_boxes(workspace, coefficients, nbands: int, ng: int, g_vectors):
    """type-2 NUFFT（G 系数 ``(nbands, ng)`` → 盒点值 ``(nbands, Σnb)``）host 边界入口。"""
    bands = int(nbands)
    vectors = int(ng)
    if bands < 0 or vectors < 0:
        raise ValueError(f"spread_g_to_boxes: nbands/ng 须非负（收到 {bands}/{vectors}）")
    array = np.ascontiguousarray(np.asarray(coefficients, dtype=np.complex128))
    if array.ndim != 2 or array.shape != (bands, vectors):
        raise ValueError(
            f"spread_g_to_boxes: coefficients 形状须为 ({bands}, {vectors})，收到 {array.shape}"
        )
    array_g = _validate_g(g_vectors, vectors)
    cupy = workspace.cupy
    output = _spread_device(workspace, array, bands, vectors, cupy.asarray(array_g))
    return np.asarray(cupy.asnumpy(output), dtype=np.complex128)


def box_nufft_spread(workspace, values, ik: int):
    """``upload_wave_to_boxes(route="box_nufft")``：device ``g_shifted(ik)`` 直取（无 host 快照）。"""
    array = np.ascontiguousarray(np.asarray(values, dtype=np.complex128))
    if array.ndim != 2:
        raise ValueError(f"box_nufft: batch 须为二维 (nband, ng)，收到 shape={array.shape}")
    g_device = workspace.array("g_shifted", int(ik))
    ng = int(g_device.shape[0])
    if int(array.shape[1]) != ng:
        raise ValueError(
            f"box_nufft 路线 g_shifted(ik={int(ik)}) 行数 {ng} != ng={int(array.shape[1])}"
        )
    cupy = workspace.cupy
    output = _spread_device(workspace, array, int(array.shape[0]), ng, g_device)
    return np.asarray(cupy.asnumpy(output), dtype=np.complex128)


def _gather_device(workspace, values, nbands: int, ng: int, g_device):
    """device 侧 type-1 NUFFT（spread 的离散伴随；``g_device`` 为 device ``(ng,3)``）。"""
    meta = _table_metadata(workspace)
    cupy = meta["cupy"]
    table = meta["table"]
    width = meta["width"]
    half_width = 0.5 * float(width) + 1.5
    step = 2.0 * half_width / float(TABLE_POINTS)
    slots = 2 * int(np.ceil(half_width)) + 4
    counts, total_points = _box_index_offsets(workspace)
    output = cupy.zeros((int(nbands), int(ng)), dtype=cupy.complex128)
    if int(nbands) == 0 or total_points == 0 or int(ng) == 0:
        return output
    bad = cupy.any(~cupy.isfinite(g_device), axis=1)
    bad_any = bool(cupy.asnumpy(cupy.any(bad)))
    safe_g = cupy.where(bad[:, None], 0.0, g_device)
    array = cupy.asarray(np.ascontiguousarray(values, dtype=np.complex128))
    chunk_size = _g_chunk_size(slots)
    cursor = 0
    for box, count in enumerate(counts):
        offset = cursor
        cursor += count
        padded_shape = meta["padded_shapes"][box]
        padded_points = int(np.prod(np.asarray(padded_shape, dtype=np.int64)))
        stencils = _axis_stencils(
            cupy, safe_g, meta["spacings"][box], padded_shape, half_width, table, step, slots
        )
        angle = safe_g @ meta["origins"][box]
        conjugate_phase = cupy.cos(angle) - 1j * cupy.sin(angle)
        padded_y = int(padded_shape[1])
        padded_z = int(padded_shape[2])
        deconv = meta["deconvs"][box]
        index = meta["indices"][box]
        for band in range(int(nbands)):
            padded_values = cupy.zeros(padded_points, dtype=cupy.complex128)
            padded_values[index] = array[band, offset:offset + count] * deconv
            coeff = transform_padded_batch(
                cupy, padded_values.reshape((1,) + padded_shape), forward=True
            )[0].reshape(-1)
            sums = cupy.zeros(int(ng), dtype=cupy.complex128)
            for start in range(0, int(ng), chunk_size):
                stop = min(start + chunk_size, int(ng))
                index_x, weight_x = stencils[0][0][start:stop], stencils[0][1][start:stop]
                index_y, weight_y = stencils[1][0][start:stop], stencils[1][1][start:stop]
                index_z, weight_z = stencils[2][0][start:stop], stencils[2][1][start:stop]
                flat_index = (
                    (index_x[:, :, None, None] * padded_y
                     + index_y[:, None, :, None]) * padded_z
                    + index_z[:, None, None, :]
                )
                weight = (
                    weight_x[:, :, None, None]
                    * weight_y[:, None, :, None]
                    * weight_z[:, None, None, :]
                )
                gathered = coeff[flat_index.reshape(-1)].reshape(weight.shape)
                term = cupy.where(weight != 0.0, gathered * weight, 0.0)
                sums[start:stop] = cupy.sum(term.reshape(stop - start, -1), axis=1)
            contribution = (sums * float(padded_points)) * conjugate_phase
            output[band] += contribution
    if bad_any:
        output[:, bad] = complex(np.nan, np.nan)
    return output


def gather_boxes_to_g(workspace, values, nbands: int, ng: int, g_vectors):
    """type-1 NUFFT（盒值 ``(nbands, Σnb)`` → G 系数 ``(nbands, ng)``）host 边界入口。"""
    bands = int(nbands)
    vectors = int(ng)
    if bands < 0 or vectors < 0:
        raise ValueError(f"gather_boxes_to_g: nbands/ng 须非负（收到 {bands}/{vectors}）")
    counts, total_points = _box_index_offsets(workspace)
    array = np.ascontiguousarray(np.asarray(values, dtype=np.complex128))
    if array.ndim != 2 or array.shape != (bands, total_points):
        raise ValueError(
            f"gather_boxes_to_g: values 形状须为 ({bands}, {total_points})，收到 {array.shape}"
        )
    array_g = _validate_g(g_vectors, vectors)
    cupy = workspace.cupy
    output = _gather_device(workspace, array, bands, vectors, cupy.asarray(array_g))
    return np.asarray(cupy.asnumpy(output), dtype=np.complex128)


def _gpu_stencil_rows(owner, ik: int, refine: int, grid_shape):
    """compact 球内行 → stencil 网格 C-order 行（复用 GPU 恒等 ``sphere_index`` 桥/Miller 算术）。"""
    layout = owner._layout
    if int(refine) == 1:
        return np.asarray(layout.sphere_index(int(ik)), dtype=np.int64).reshape(-1)
    shape = np.asarray(grid_shape, dtype=np.int64)
    triples = np.asarray(
        layout.map_wave(int(ik)).g_miller_index, dtype=np.int64
    ).reshape(-1, 3)
    reduced = triples % shape
    return (reduced[:, 0] * shape[1] + reduced[:, 1]) * shape[2] + reduced[:, 2]


def _grid_field(owner, workspace, ik: int, values, refine: int, grid_shape):
    """ψ_G → stencil 网格实空间场（既有 GPU FFT 原语；s≥2 零填充精确三角插值）。"""
    cupy = workspace.cupy
    rows = _gpu_stencil_rows(owner, int(ik), int(refine), grid_shape)
    if int(rows.size) != int(values.shape[1]):
        raise ValueError(
            f"upload_wave_to_boxes：batch 列数 ng={int(values.shape[1])} 与第 {int(ik)} 个 k "
            f"的波函数行数 {int(rows.size)} 不符"
        )
    npt = int(np.prod(np.asarray(grid_shape, dtype=np.int64)))
    field_g = cupy.zeros((int(values.shape[0]), npt), dtype=cupy.complex128)
    if int(values.shape[0]) > 0:
        field_g[:, cupy.asarray(rows)] = cupy.asarray(
            np.ascontiguousarray(values, dtype=np.complex128)
        )
    return fft_g_to_grid(field_g, grid_shape)


def _node_index_map(cupy, workspace, counts, refine: int, mesh_shape, lattice):
    """盒点 → stencil 网格 C-order 展平行下标（device 几何槽直算；``_reference_index_map`` 同式）。"""
    origins = workspace.array("box_grid_origin")
    spacings = workspace.array("box_grid_spacing")
    step = np.diag(np.asarray(lattice, dtype=np.float64)) / np.asarray(
        mesh_shape, dtype=np.float64
    )
    chunks = []
    for box, shape in enumerate(counts):
        axes = []
        for axis in range(3):
            number = int(shape[axis])
            coordinates = origins[box, axis] + cupy.arange(
                number, dtype=cupy.float64
            ) * spacings[box, axis]
            scaled = cupy.rint(
                coordinates * float(refine) / float(step[axis])
            ).astype(cupy.int64)
            axes.append(cupy.mod(scaled, int(refine) * int(mesh_shape[axis])))
        grid_x, grid_y, grid_z = cupy.meshgrid(
            axes[0], axes[1], axes[2], indexing="ij"
        )
        flat = (
            (grid_x * (int(refine) * int(mesh_shape[1])) + grid_y)
            * (int(refine) * int(mesh_shape[2]))
            + grid_z
        )
        chunks.append(flat.reshape(-1))
    if not chunks:
        return cupy.zeros(0, dtype=cupy.int64)
    return cupy.concatenate(chunks)


def _upload_stencil_tables(workspace):
    """G2 device stencil 权/偏移表（偏移 f64 槽按整数语义转 int64；禁 host 快照）。"""
    cupy = workspace.cupy
    weights = workspace.array("box_upload_weights").reshape(-1, _ENTRIES)
    offsets = cupy.rint(workspace.array("box_upload_offsets").reshape(-1, _ENTRIES)).astype(
        cupy.int64
    )
    return weights, offsets


def upload_wave_to_boxes(session, owner, ik: int, values, route: str, descriptor: dict, boxes: dict):
    """GPU 轨上盒路线（``grid_gather`` / ``grid_refine`` / ``spline``；``box_nufft`` 另入口）。"""
    workspace = owner._open_workspace()
    cupy = workspace.cupy
    shape = tuple(int(axis) for axis in descriptor["stencil_grid_shape"])
    refine = int(descriptor["stencil_grid_refine"])
    field = _grid_field(owner, workspace, ik, values, refine, shape)
    if route in ("grid_gather", "grid_refine"):
        mesh_shape = tuple(int(axis) for axis in owner._layout.grid_shape)
        lattice = owner._layout.lattice
        index = _node_index_map(
            cupy, workspace, boxes["grid_shape"], refine, mesh_shape, lattice
        )
        return np.asarray(cupy.asnumpy(field[:, index]), dtype=np.complex128)
    weights, offsets = _upload_stencil_tables(workspace)
    result = upload_boxes_from_grid(cupy, field, shape, weights, offsets)
    return np.asarray(cupy.asnumpy(result), dtype=np.complex128)


def accumulate_boxes_to_grid(session, owner, box_values, nbands: int, grid_values, descriptor: dict):
    """GPU 轨回积伴随（``+=`` 语义写回 ``grid_values`` 并返回同一数组）。"""
    workspace = owner._open_workspace()
    cupy = workspace.cupy
    shape = tuple(int(axis) for axis in descriptor["stencil_grid_shape"])
    npt = int(np.prod(np.asarray(shape, dtype=np.int64)))
    box = np.ascontiguousarray(np.asarray(box_values, dtype=np.complex128))
    weights, offsets = _upload_stencil_tables(workspace)
    total_points = int(weights.shape[0])
    if box.ndim != 2 or box.shape != (int(nbands), total_points):
        raise ValueError(
            f"accumulate_boxes_to_grid: box_values 形状须为 ({int(nbands)}, {total_points})，"
            f"收到 {box.shape}"
        )
    grid = np.asarray(grid_values)
    if grid.shape != (int(nbands), npt):
        raise ValueError(
            f"accumulate_boxes_to_grid: grid_values 形状须为 ({int(nbands)}, {npt})，收到 {grid.shape}"
        )
    base = cupy.asarray(np.ascontiguousarray(grid, dtype=np.complex128))
    increment = accumulate_boxes_from_grid(
        cupy, cupy.asarray(box), shape, weights, offsets
    )
    np.copyto(grid, cupy.asnumpy(base + increment))
    return grid
