"""GPU 轨 KB 盒求积＋球格点上盒的 device 核（wave-25/G7；ADR-0078 D3/D8/D9）。

**一句话**：把 KB 盒矩核的两块 CPU 代数接到 device 上——(1) ``integrate_boxes``
（``Σ conj(f_row)·g·w`` 逐盒批量多行求积，CPU 参考 ``src/pw/box_quadrature.cpp`` /
``adm.scf.quadrature.integrate_boxes``）的 cupy device 版，**band-chunk 替 rank**（D8：盒→rank
GPU 退休，按带分块控显存）；(2) ``upload_points``（球格点绝对坐标 64 权＋偏移的 U3 上盒稀疏乘，
threads 语义 ``CpuCalculationContext::upload_grid_to_spherical`` = ``adm::upload_points_from_grid``）
的 device 装配＝device ``_grid_field``（G4）＋G4 ``upload_boxes_from_grid``（同一 Hermite stencil
核）＋G2 ``spherical_upload_*`` device 槽。**零新数值核**：求积只有本模块一套 device 代数，
上盒完全复用 G4 stencil（禁第二套稀疏乘/求积/样条构造；机制 G）。

**数值口径**：``conj`` 在**第一参数**（f=bra）；归一化（1/Ω 等）属算符层、本模块不含。
f 支持 float64 / complex128 两档与 **f64×c128 混合档**：混合档按实标量乘语义实现
（``weighted.real @ f.T`` + ``i·weighted.imag @ f.T``），**不**先 ``(f+0i)`` 复乘——非有限 g
（±Inf/NaN）处与单档如实分歧（同 CPU 混合档边界，``quadrature.py:246-249``）。``(complex f,
real g)`` 未实例化（显式 ``TypeError``，同 CPU 合同）。

**显存纪律（ADR-0078 D8/D9）**：求积按**逐盒 × 带块**处理（:data:`BAND_CHUNK` = 8，沿
``RHO_BAND_CHUNK`` 先例），瞬态峰值 ``O(盒规模 × 带块 + 输出)``，禁 ``ng×ng``、禁全 rank/全带
一次性物化；峰值记账入 workspace（``box_quadrature_peak_bytes``）并经
:func:`box_quadrature_descriptor` 报出。f/g/w 直取 device 槽视图（零 device→host 快照）。

**owner/数据面（ADR-0056 §9）**：f 表（``box_beta_y_uniform`` / ``box_beta_y_spherical``）、
w（``box_grid_weights`` / ``box_spherical_weights``）与 G2 球格点 stencil 槽住 workspace device
槽，本模块只切片/借用；输出是 caller-owned 瞬态。``upload_grid_to_spherical`` 叶子按 G6a 合同
**返 host numpy**（与 threads ``_psi_spherical`` / MPI wire 同形）；``integrate_boxes`` 返回
device 数组（由 G6c 装配 becp 后叶子返 host）。caller 接线（``_expression_box`` kb act gpu 路由 /
``_kb_integrate`` gpu 支）归 G6c，本模块不做。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .box_spectral_act import _grid_field
from .box_spectral_stencil import upload_boxes_from_grid

if TYPE_CHECKING:
    from collections.abc import Sequence

__all__ = [
    "BAND_CHUNK",
    "box_quadrature_descriptor",
    "integrate_boxes",
    "spherical_blocks",
    "spherical_gradient_blocks",
    "uniform_blocks",
    "upload_grid_to_spherical",
    "upload_points",
]

#: 求积逐次物化的带块大小（D8 band-chunk 替 rank；先例 ``hotops.RHO_BAND_CHUNK``）。
BAND_CHUNK = 8


def _checked_inputs(cupy, values, f_blocks, weight_blocks):
    """输入校验与规整（f 单行升二维；行数由数据形状导出；无布尔旗标形参）。"""
    g = cupy.asarray(values)
    if g.ndim != 2:
        raise ValueError(f"integrate_boxes: values 须为二维 (nbands, Σnpt)，收到 {g.shape}")
    if g.dtype not in (cupy.float64, cupy.complex128):
        raise TypeError(f"integrate_boxes: values dtype 须为 float64/complex128，收到 {g.dtype}")
    blocks = [cupy.asarray(item) for item in f_blocks]
    weights = [cupy.asarray(item) for item in weight_blocks]
    if len(blocks) != len(weights):
        raise ValueError(
            f"integrate_boxes: f_blocks({len(blocks)}) 与 weight_blocks({len(weights)}) 盒数须同"
        )
    normalized: list = []
    row_counts: list[int] = []
    point_total = 0
    for index, (block, weight) in enumerate(zip(blocks, weights)):
        if weight.ndim != 1 or weight.dtype != cupy.float64:
            raise TypeError(
                f"integrate_boxes 第 {index} 盒：weights 须为一维 float64，收到 "
                f"{weight.shape}/{weight.dtype}"
            )
        if block.dtype not in (cupy.float64, cupy.complex128):
            raise TypeError(
                f"integrate_boxes 第 {index} 盒：f dtype 须为 float64/complex128，收到 {block.dtype}"
            )
        if block.dtype == cupy.complex128 and g.dtype == cupy.float64:
            raise TypeError(
                f"integrate_boxes 第 {index} 盒：(complex f, real g) 未实例化（同 CPU 合同）"
            )
        npt = int(weight.size)
        if block.ndim == 1:
            if int(block.size) != npt:
                raise ValueError(
                    f"integrate_boxes 第 {index} 盒：f 长 {int(block.size)} != 点数 {npt}"
                )
            block = block.reshape(1, npt)
        elif block.ndim != 2 or int(block.shape[1]) != npt:
            raise ValueError(
                f"integrate_boxes 第 {index} 盒：f 须为 (rows, 点数={npt})，收到 {block.shape}"
            )
        normalized.append(block)
        row_counts.append(int(block.shape[0]))
        point_total += npt
    if point_total != int(g.shape[1]):
        raise ValueError(
            f"integrate_boxes: 逐盒点数之和 {point_total} != values 列数 {int(g.shape[1])}"
        )
    return g, normalized, weights, row_counts


def _weighted_rows(cupy, values_block, weight, f_block):
    """单盒单带块求积 ``Σ_j conj(f_row[j])·(g[c,j]·w[j])``（device；返回结果与 scratch 字节）。

    f 实档（含 f64×c128 混合档）用**实标量乘**语义（g 的实/虚部分别乘实权，不把权提升成复数：
    复乘在 ``g=±Inf`` 处引入 ``Inf·0 = NaN`` 的伪虚部，与 CPU 混合档边界不符）；复 f 档用
    ``conj(f) = fr − i·fi`` 的实部分解（零 conj 副本）。
    """
    if values_block.dtype == cupy.float64:
        weighted = values_block * weight[None, :]
        return weighted @ f_block.T, int(weighted.nbytes), 8
    real_part = values_block.real * weight[None, :]
    imag_part = values_block.imag * weight[None, :]
    scratch = int(real_part.nbytes) + int(imag_part.nbytes)
    if f_block.dtype == cupy.float64:
        real = real_part @ f_block.T
        imag = imag_part @ f_block.T
        return real + 1j * imag, scratch, 32
    f_real = f_block.real.T
    f_imag = f_block.imag.T
    real = real_part @ f_real + imag_part @ f_imag
    imag = imag_part @ f_real - real_part @ f_imag
    return real + 1j * imag, scratch, 64


def integrate_boxes(
    workspace, values, f_blocks: Sequence[object], weight_blocks: Sequence[object],
    *, band_chunk: int = BAND_CHUNK,
):
    """GPU 轨批量多行求积 device 核（``Σ conj(f_row)·g·w``；band-chunk 替 rank，D8）。

    CPU 参考：:func:`adm.scf.quadrature.integrate_boxes` / W1 C++ 核
    （``src/pw/box_quadrature.cpp:37-53``）**同代数、共轭第一参数**；归一化因子不入本核。
    逐盒批量多行：``f_blocks[b]`` 形 ``(rows_b, npt_b)`` 或单行 ``(npt_b,)``；``values`` 形
    ``(nbands, Σnpt)``（g=ψ 盒值/球格点值）；``weight_blocks[b]`` 形 ``(npt_b,)``（ΔV 权重）。
    混合档 f64×c128 为实标量乘语义（非有限 g 边界与单档如实分歧，同 CPU 混合档）。

    按**逐盒 × 带块**（:data:`BAND_CHUNK`）分块物化 ``g·w`` 与乘积，瞬态
    ``O(盒规模 × 带块 + 输出)``，禁 ``ng×ng``/禁全带一次性；峰值写入
    ``workspace.box_quadrature_peak_bytes``（:func:`box_quadrature_descriptor` 可读）。

    Args:
        workspace: :class:`adm.session._gpu.workspace.GpuWorkspace`（取 cupy 与记账槽）。
        values: (nbands, Σnpt) float64 或 complex128（device 或可 ``cupy.asarray`` 的数组）。
        f_blocks: 逐盒 f（bra；float64/complex128；行数由形状导出，零点盒 ``(1, 0)``）。
        weight_blocks: 逐盒求积权重 (npt_b,) float64（可与 f_blocks 共享 device 表视图）。
        band_chunk: 带块大小（默认 :data:`BAND_CHUNK`；正整数）。

    Returns:
        cupy 数组 ``(nbands, Σ_b rows_b)``：第 b 盒的 ``rows_b`` 行按盒升序相接（等价 CPU 逐带
        ``np.concatenate(per_box)``）；dtype = float64（f、g 皆实）否则 complex128。
    """
    cupy = workspace.cupy
    g, blocks, weights, row_counts = _checked_inputs(cupy, values, f_blocks, weight_blocks)
    bands, total_points = int(g.shape[0]), int(g.shape[1])
    total_rows = int(sum(row_counts))
    real_inputs = g.dtype == cupy.float64 and all(
        block.dtype == cupy.float64 for block in blocks
    )
    output = cupy.zeros(
        (bands, total_rows), dtype=cupy.float64 if real_inputs else cupy.complex128
    )
    chunk = max(1, int(band_chunk))
    peak = int(output.nbytes)
    if bands > 0 and total_rows > 0 and total_points > 0:
        point_offsets = [0]
        for weight in weights:
            point_offsets.append(point_offsets[-1] + int(weight.size))
        row_offsets = [0]
        for count in row_counts:
            row_offsets.append(row_offsets[-1] + count)
        for box, block in enumerate(blocks):
            p0, p1 = point_offsets[box], point_offsets[box + 1]
            r0, r1 = row_offsets[box], row_offsets[box + 1]
            if p1 == p0 or r1 == r0:
                continue
            weight = weights[box]
            for start in range(0, bands, chunk):
                stop = min(start + chunk, bands)
                contribution, array_bytes, per_entry = _weighted_rows(
                    cupy, g[start:stop, p0:p1], weight, block
                )
                output[start:stop, r0:r1] = contribution
                scratch = (
                    int(output.nbytes)
                    + int(array_bytes)
                    + (stop - start) * (r1 - r0) * int(per_entry)
                )
                peak = max(peak, scratch)
    workspace.box_quadrature_peak_bytes = max(
        int(workspace.box_quadrature_peak_bytes), int(peak)
    )
    return output


def uniform_blocks(workspace, descriptor: dict, point_counts: Sequence[int]):
    """``box_uniform`` 的 f/w device 块视图（f=β·Y uniform 表行、w=``box_grid_weights``）。

    与 CPU ``_kb_uniform_blocks`` 同切片口径（盒升序；f 行主序 ``(rows_b, npt_b)``；零拷贝
    device 视图，**零 host 快照**）；权重走 B1 ``box_grid_weights`` 逐盒切片。
    """
    table = workspace.array("box_beta_y_uniform")
    weight_table = workspace.array("box_grid_weights")
    rows = [int(entry) for entry in descriptor["beta_y_uniform_rows"]]
    offsets = [int(entry) for entry in descriptor["beta_y_uniform_offsets"]]
    counts = [int(entry) for entry in point_counts]
    if len(rows) != len(counts):
        raise ValueError(f"uniform_blocks: 盒数 rows({len(rows)}) != point_counts({len(counts)})")
    point_offsets = [0]
    for count in counts:
        point_offsets.append(point_offsets[-1] + count)
    if int(weight_table.size) != point_offsets[-1]:
        raise ValueError(
            f"uniform_blocks: box_grid_weights 长 {int(weight_table.size)} != Σnpt "
            f"{point_offsets[-1]}"
        )
    f_blocks = [
        table[offsets[box] : offsets[box] + rows[box] * counts[box]].reshape(
            rows[box], counts[box]
        )
        for box in range(len(rows))
    ]
    weight_blocks = [
        weight_table[point_offsets[box] : point_offsets[box + 1]] for box in range(len(rows))
    ]
    return f_blocks, weight_blocks


def spherical_blocks(workspace, descriptor: dict):
    """``box_spherical`` 的 f/w device 块视图（f=β·Y 球表**物种行**、w=``box_spherical_weights``）。

    与 CPU ``_kb_spherical_blocks`` 同口径：逐盒取该盒物种的球格点切片（同物种各盒共指同一
    device 表视图，零拷贝、零 host 快照）；球格点未 setup ⇒ 显式 ``RuntimeError`` 指路
    ``allocate_boxes`` + ``init_box_cache``（同 threads 口径）。
    """
    counts = [int(entry) for entry in descriptor["spherical_point_counts"]]
    box_species = [int(entry) for entry in descriptor["box_species"]]
    if not counts and box_species:
        raise RuntimeError(
            "球格点缓存表（β·Y 球表）未构建：请先 allocate_boxes(…, spherical_radial_order, "
            "spherical_angular_order) + init_box_cache(species_bag)"
        )
    if not box_species:
        return [], []
    table = workspace.array("box_beta_y_spherical")
    weight_table = workspace.array("box_spherical_weights")
    rows = [int(entry) for entry in descriptor["beta_y_spherical_rows"]]
    table_offsets = [int(entry) for entry in descriptor["beta_y_spherical_offsets"]]
    weight_offsets = [int(entry) for entry in descriptor["spherical_offsets"]]
    f_blocks = []
    weight_blocks = []
    for kappa in box_species:
        nrows, npt = rows[kappa], counts[kappa]
        first = table_offsets[kappa]
        f_blocks.append(table[first : first + nrows * npt].reshape(nrows, npt))
        weight_blocks.append(weight_table[weight_offsets[kappa] : weight_offsets[kappa] + npt])
    return f_blocks, weight_blocks


def spherical_gradient_blocks(workspace, descriptor: dict):
    """``box_spherical`` 的 ∇β·Y 梯度表 device 块视图（f=``box_beta_y_gradient`` 物种行切片）。

    与 CPU ``_forces_box._kb_box_projection_gradient`` 的梯度块同口径（盒物种升序；物种块
    ``(3·rows_κ, npt_κ)``，行序 ``3·table_row + component``；C20 梯度表），也与
    :func:`spherical_blocks` 同切片口径（同物种各盒共指同一 device 表视图、零拷贝、**零 host
    快照**——消 ``_box_cache.box_beta_y_gradient`` 的 gpu 快照路）。表长须等于
    ``3·Σ_κ rows_κ·npt_κ``（缓存表不完整显式报错）。
    """
    counts = [int(entry) for entry in descriptor["spherical_point_counts"]]
    box_species = [int(entry) for entry in descriptor["box_species"]]
    if not counts and box_species:
        raise RuntimeError(
            "球格点缓存表（β·Y 球表）未构建：请先 allocate_boxes(…, spherical_radial_order, "
            "spherical_angular_order) + init_box_cache(species_bag)"
        )
    if not box_species:
        return []
    table = workspace.array("box_beta_y_gradient")
    rows = [int(entry) for entry in descriptor["beta_y_spherical_rows"]]
    offsets = [int(entry) for entry in descriptor["beta_y_spherical_offsets"]]
    total = sum(rows[kappa] * counts[kappa] for kappa in range(len(rows)))
    if int(table.size) != 3 * total:
        raise RuntimeError(
            f"β·Y 梯度表长 {int(table.size)} != 3·{total}（缓存表不完整）"
        )
    blocks = []
    for kappa in box_species:
        nrows, npt = rows[kappa], counts[kappa]
        first = 3 * offsets[kappa]
        blocks.append(table[first : first + 3 * nrows * npt].reshape(3 * nrows, npt))
    return blocks


def upload_points(workspace, grid_values, grid_shape):
    """球格点上盒 device 核（U3 稀疏乘；**复用 G4 ``upload_boxes_from_grid``，零新数值核**）。

    消费 G2 device 槽 ``spherical_upload_weights`` / ``spherical_upload_offsets``（球格点绝对坐标
    的 64 权＋pad+wrap 节点偏移）与 G4 Hermite stencil 同一实现（禁第二套稀疏乘/样条）；返回
    cupy complex128 数组 ``(nbands, S)``（S = Σ_b npoint_sph_{κ(b)}）。球格点未 setup（表长 0）/
    缓存未建由调用方守卫（:func:`upload_grid_to_spherical` 先过 ``require_box_cache``）。
    """
    cupy = workspace.cupy
    weights = workspace.array("spherical_upload_weights")
    offsets = workspace.array("spherical_upload_offsets")
    if int(weights.size) == 0 or int(offsets.size) != int(weights.size):
        raise ValueError(
            "upload_grid_to_spherical 须先 prepare_box_cache 且球格点已 setup"
            "（setup + allocate_boxes(…, spherical_radial_order, spherical_angular_order) + "
            "init_box_cache 之后）"
        )
    return upload_boxes_from_grid(cupy, grid_values, grid_shape, weights, offsets)


def upload_grid_to_spherical(session: object, owner: object, ik: int, values, descriptor: dict):
    """GPU 轨球格点上盒装配（threads ``_psi_spherical`` 的 device 对应；叶子返 host）。

    与 threads 同数据流：ψ 系数 → device ``_grid_field``（G4，cuFFT；s≥2 零填充精确三角插值）
    → :func:`upload_points`（G4 同一 stencil 稀疏乘＋G2 球格点 stencil device 槽）→ 叶子按
    G6a 合同返 host numpy ``(nband, Σ_b npoint_sph_{κ(b)})`` complex128。act 期零样条构造/零
    几何解码/零 stencil 重建（消费 G2 槽＋G4 stencil）；球粒点未 setup ⇒ ``ValueError`` 指路。
    """
    from .._box_cache import require_box_cache  # noqa: PLC0415（避开导入环）

    require_box_cache(session)
    workspace = owner._open_workspace()  # type: ignore[attr-defined]
    cupy = workspace.cupy
    shape = tuple(int(axis) for axis in descriptor["stencil_grid_shape"])
    refine = int(descriptor["stencil_grid_refine"])
    batch = np.ascontiguousarray(np.asarray(values, dtype=np.complex128))
    if batch.ndim != 2:
        raise ValueError(
            f"upload_grid_to_spherical: batch 须为二维 (nband, ng)，收到 {batch.shape}"
        )
    field = _grid_field(owner, workspace, int(ik), batch, refine, shape)
    uploaded = upload_points(workspace, field, shape)
    return np.asarray(cupy.asnumpy(uploaded), dtype=np.complex128)


def box_quadrature_descriptor(workspace) -> dict[str, object]:
    """求积 device 核的分块参数与瞬时显存峰值（D8 显存门见证；计数法，禁计时）。

    ``band_chunk`` = 默认带块参数 :data:`BAND_CHUNK`；``peak_transient_bytes`` = 求积瞬态峰值
    上界（输出 + 带块 ``g·w`` 与乘积累加中间量，解析记账，非计时/非全显存快照）；
    ``vram_bytes`` = workspace 当前驻留 device 字节（无新增槽）。
    """
    return {
        "band_chunk": int(BAND_CHUNK),
        "peak_transient_bytes": int(workspace.box_quadrature_peak_bytes),
        "vram_bytes": int(workspace.vram_bytes()),
    }
