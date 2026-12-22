"""GPU 轨盒上盒 / 回积的 Hermite 3D 样条核（wave-25/G4；ADR-0078 D3/D9）。

**一句话**：``src/pw/box_spectral.cpp`` 的 ``upload_boxes_from_grid``（W = E∘D∘P）与
``accumulate_boxes_to_grid``（Wᵀ = Pᵀ∘Dᵀ∘Eᵀ）的 cupy device 对应物——消费 G2 device
stencil 表（``box_upload_weights`` / ``box_upload_offsets``，64 权/偏移）与均匀节点
NOT_A_KNOT 三次样条（``CubicSpline3D`` 同代数，``src/math/cubic_spline.cpp``），复用既有
``CubicSpline1D`` 的节点方程装配（:func:`_derivative_operator` 与 ``box_spline.py`` 同式）。

**显存纪律（ADR-0078 D9）**：逐带计算、逐 Hermite 表累加，峰值 scratch = O(npt + Σnb·nband)，
禁 ``ng×ng``；``padded`` 网格是输入实空间场的同规模临时量（与 C++ 工作缓冲同阶）。
"""

from __future__ import annotations

import numpy as np

__all__ = ["accumulate_boxes_from_grid", "upload_boxes_from_grid"]

#: stencil 每点项数（2×2×2 节点 × 8 Hermite 表；同 G2 ``STENCIL_ENTRIES``）。
_ENTRIES = 64


def _derivative_operator(cupy, node_count: int):
    """单轴 NOT_A_KNOT 节点导数线性算子 ``L``（``(N,N)`` f64；``d = L·v``）。

    节点 = 均匀 ``k/(N−1)``（k = 0..N−1，同 ``calc_uniform_nodes``）；未知量 = 内部第二导数
    ``m_1..m_{N−2}``，矩阵按 ``fill_line_matrix``（NOT_A_KNOT 首末行消元）装配，端点二阶导
    线性外推，再由 ``calc_line_derivatives`` 取节点一阶导。``Lᵀ`` = 该算子的精确离散伴随
    （``apply_derivative_adjoint`` 同代数）。
    """
    count = int(node_count)
    if count < 4:
        raise ValueError(f"三次样条节点数须 ≥ 4（NOT_A_KNOT 下限），收到 {count}")
    spacing = 1.0 / float(count - 1)
    unknown = count - 2
    matrix = cupy.zeros((unknown, unknown), dtype=cupy.float64)
    index = cupy.arange(unknown, dtype=cupy.int64)
    diagonal = cupy.full((unknown,), 4.0 * spacing, dtype=cupy.float64)
    diagonal[0] = 6.0 * spacing
    diagonal[-1] = 6.0 * spacing
    matrix[index, index] = diagonal
    if unknown >= 3:
        inner = index[1:unknown - 1]
        matrix[inner, inner - 1] = spacing
        matrix[inner, inner + 1] = spacing
    rhs = cupy.zeros((unknown, count), dtype=cupy.float64)
    rows = index
    rhs[rows, rows] = 6.0 / spacing
    rhs[rows, rows + 1] = -12.0 / spacing
    rhs[rows, rows + 2] = 6.0 / spacing
    moments = cupy.zeros((count, count), dtype=cupy.float64)
    moments[1:-1, :] = cupy.linalg.solve(matrix, rhs)
    moments[0, :] = 2.0 * moments[1, :] - moments[2, :]
    moments[-1, :] = 2.0 * moments[-2, :] - moments[-3, :]
    derivative = cupy.zeros((count, count), dtype=cupy.float64)
    slope = cupy.zeros((count - 1, count), dtype=cupy.float64)
    interval = cupy.arange(count - 1, dtype=cupy.int64)
    slope[interval, interval] = -1.0 / spacing
    slope[interval, interval + 1] = 1.0 / spacing
    derivative[:-1, :] = slope - (spacing / 6.0) * (2.0 * moments[:-1, :] + moments[1:, :])
    derivative[-1, :] = slope[-1, :] + (spacing / 6.0) * (
        moments[-2, :] + 2.0 * moments[-1, :]
    )
    return derivative


def _apply_axis(cupy, operator, data, axis: int, *, transpose: bool):
    """沿 ``axis`` 施加节点导数算子（``transpose=True`` 用 ``Lᵀ``；实/虚部分别运算）。"""
    matrix = operator if transpose else operator.T
    real = cupy.moveaxis(data.real, axis, -1)
    imag = cupy.moveaxis(data.imag, axis, -1)
    shape = real.shape
    real_part = (real.reshape(-1, shape[-1]) @ matrix).reshape(shape)
    imag_part = (imag.reshape(-1, shape[-1]) @ matrix).reshape(shape)
    return cupy.moveaxis(real_part + 1j * imag_part, -1, axis)


def _pad_wrap(cupy, grid):
    """全局 C-order 网格 → pad+wrap 表（每轴端点为节点 0 的副本；同 ``fill_padded_component``）。"""
    padded = cupy.concatenate([grid, grid[:1, :, :]], axis=0)
    padded = cupy.concatenate([padded, padded[:, :1, :]], axis=1)
    return cupy.concatenate([padded, padded[:, :, :1]], axis=2)


def _fold_padded(cupy, padded, grid_shape):
    """``Pᵀ``：pad+wrap 表端点折叠回全局 C-order 网格（``+=`` 语义的伴随）。"""
    size_x, size_y, size_z = (int(value) for value in grid_shape)
    reduced = padded[:, :, :size_z].copy()
    reduced[:, :, 0] += padded[:, :, size_z]
    folded = reduced[:, :size_y, :].copy()
    folded[:, 0, :] += reduced[:, size_y, :]
    result = folded[:size_x, :, :].copy()
    result[0, :, :] += folded[size_x, :, :]
    return result


def _stencil_columns(cupy, weights, offsets):
    """按 Hermite 表下标拆 64 项 stencil（列序 ``k = node_slot·8 + table_index``）。"""
    weights = cupy.asarray(weights, dtype=cupy.float64).reshape(-1, _ENTRIES)
    index = cupy.rint(cupy.asarray(offsets, dtype=cupy.float64)).astype(cupy.int64)
    index = index.reshape(-1, _ENTRIES)
    return [(index[:, table::8], weights[:, table::8]) for table in range(8)]


def _hermite_tables(cupy, grid, operators):
    """8 张 Hermite 表生成器（表 0 = pad+wrap 值；按依赖序逐张产出，避免 8 份常驻）。"""
    lx, ly, lz = operators
    table0 = _pad_wrap(cupy, grid)
    table1 = _apply_axis(cupy, lx, table0, 0, transpose=False)
    table2 = _apply_axis(cupy, ly, table0, 1, transpose=False)
    table3 = _apply_axis(cupy, ly, table1, 1, transpose=False)
    table4 = _apply_axis(cupy, lz, table0, 2, transpose=False)
    table5 = _apply_axis(cupy, lz, table1, 2, transpose=False)
    table6 = _apply_axis(cupy, lz, table2, 2, transpose=False)
    table7 = _apply_axis(cupy, lx, table6, 0, transpose=False)
    return (table0, table1, table2, table3, table4, table5, table6, table7)


def _adjoint_chain(cupy, operators, table: int, data):
    """Dᵀ：第 ``table`` 张 Hermite 表对值表 ``t0`` 的伴随贡献（同 C++ switch 方向序）。"""
    lx, ly, lz = operators

    def direction(axis: int, values):
        return _apply_axis(cupy, operators[axis], values, axis, transpose=True)

    if table == 0:
        return data
    if table == 1:
        return direction(0, data)
    if table == 2:
        return direction(1, data)
    if table == 3:
        return direction(0, direction(1, data))
    if table == 4:
        return direction(2, data)
    if table == 5:
        return direction(0, direction(2, data))
    if table == 6:
        return direction(1, direction(2, data))
    return direction(0, direction(2, direction(1, data)))


def upload_boxes_from_grid(cupy, grid_values, grid_shape, weights, offsets):
    """上盒稀疏乘（W = E∘D∘P）：网格场 ``(nband, prod(grid_shape))`` → 盒点值 ``(nband, Σnb)``。

    消费 device stencil 表（``weights/offsets`` 各 ``(Σnb·64,)``）与均匀节点 NOT_A_KNOT
    三次样条 8 张 Hermite 表（同 C++ ``CubicSpline3D::build``）；单位置权重按点 64 项升序
    口径（逐表累加）。返回 cupy complex128 数组（caller-owned 瞬态）。
    """
    shape = tuple(int(value) for value in grid_shape)
    grid = cupy.asarray(grid_values, dtype=cupy.complex128)
    if grid.ndim != 2 or int(grid.shape[1]) != int(np.prod(shape)):
        raise ValueError(
            f"upload_boxes_from_grid: grid_values 形状须为 (nband, prod({shape}))，收到 {grid.shape}"
        )
    bands = int(grid.shape[0])
    columns = _stencil_columns(cupy, weights, offsets)
    total_points = int(columns[0][0].shape[0])
    output = cupy.zeros((bands, total_points), dtype=cupy.complex128)
    if bands == 0 or total_points == 0:
        return output
    operators = tuple(_derivative_operator(cupy, int(size) + 1) for size in shape)
    for band in range(bands):
        row = grid[band].reshape(shape)
        tables = _hermite_tables(cupy, row, operators)
        for table in range(8):
            index, weight = columns[table]
            flat = tables[table].reshape(-1)
            contribution = cupy.sum(flat[index] * weight, axis=1)
            output[band] += contribution
    return output


def accumulate_boxes_from_grid(cupy, box_values, grid_shape, weights, offsets):
    """回积伴随（Wᵀ = Pᵀ∘Dᵀ∘Eᵀ）：盒点值 ``(nband, Σnb)`` → 网格增量 ``(nband, prod(grid_shape))``。

    与 :func:`upload_boxes_from_grid` 逐项对偶（Eᵀ stencil scatter → Dᵀ 节点导数算子转置 →
    Pᵀ pad+wrap 端点折叠）；返回**增量**（调用方做 ``+=`` 累加，与 C++ ``accumulate_boxes_from_grid``
    的累加语义一致）。
    """
    shape = tuple(int(value) for value in grid_shape)
    box = cupy.asarray(box_values, dtype=cupy.complex128)
    if box.ndim != 2:
        raise ValueError(
            f"accumulate_boxes_to_grid: box_values 须为二维 (nband, Σnb)，收到 {box.shape}"
        )
    bands = int(box.shape[0])
    columns = _stencil_columns(cupy, weights, offsets)
    total_points = int(columns[0][0].shape[0])
    if int(box.shape[1]) != total_points:
        raise ValueError(
            f"accumulate_boxes_to_grid: box_values 列数 {int(box.shape[1])} != Σnb {total_points}"
        )
    padded_shape = tuple(int(size) + 1 for size in shape)
    padded_points = int(np.prod(padded_shape))
    grid = cupy.zeros((bands, int(np.prod(shape))), dtype=cupy.complex128)
    if bands == 0 or total_points == 0:
        return grid
    operators = tuple(_derivative_operator(cupy, int(size) + 1) for size in shape)
    for band in range(bands):
        row = box[band]
        accumulated = cupy.zeros(shape, dtype=cupy.complex128)
        for table in range(8):
            index, weight = columns[table]
            contribution = weight * row[:, None]
            padded_real = cupy.zeros(padded_points, dtype=cupy.float64)
            padded_imag = cupy.zeros(padded_points, dtype=cupy.float64)
            flat_index = index.reshape(-1)
            cupy.add.at(padded_real, flat_index, contribution.real.reshape(-1))
            cupy.add.at(padded_imag, flat_index, contribution.imag.reshape(-1))
            padded = (padded_real + 1j * padded_imag).reshape(padded_shape)
            adjoint = _adjoint_chain(cupy, operators, table, padded)
            accumulated += _fold_padded(cupy, adjoint, shape)
        grid[band] = accumulated.reshape(-1)
    return grid
