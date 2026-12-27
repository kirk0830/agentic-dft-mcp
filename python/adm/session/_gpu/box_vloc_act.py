"""GPU 轨 vloc 原语层 device act（wave-25/G6a；ADR-0078 D3/D5/D9/D11）。

**一句话**：把 GPU 轨的 ``vloc_lr_g`` 建表与 ``vloc_sr`` / ``vloc_lr`` 两个「小盒驻留路线」叶子
act 接到 device 上——``vloc_lr_g`` 在 setup 链一次按 ``vloc_g − (1/Ω)Σ_κ S_κ(G)v̂_sr,κ(|G|)``
建表（直取驻留 device 槽，**零 FFT**）；``vloc_sr`` 盒 act 在 device 上完成「驻留 ψ 网格场 ×
``box_short_values`` device 槽 → G4 伴随累加 → cuFFT 取球内行」；``vloc_lr`` act 直读驻留
``vloc_lr_g`` device 槽（GPU 恒等行序 ⇒ 免 ``scatter_rows``，零 FFT）。

**同代数单一实现**：v̂_sr,κ(q) 的分段 8 点 Gauss–Legendre 求积与 C++ ``calc_short_radial_fourier``
（``src/pw/box_cache.cpp``）逐式同构；S_κ(G) 与 ``calc_structure_factor`` 同式（``Σ_a e^{−iG·τ_a}``，
无权重）；未新增 FFT/稀疏乘/几何解码——FFT 复用 :mod:`adm.scf.planewave_gpu`（cuFFT 口径），
上盒/回积复用 G4 :mod:`adm.session._gpu.box_spectral_stencil`，行索引复用 G4
``box_spectral_act._gpu_stencil_rows``（本模块只做 device 编排，不写第二套数值核）。

**关键合同（禁动 compose）**：act 内部全 device、**叶子返 host numpy**（与 MPI wire 同形；
``_combine_scaled`` / ``_combine_summed`` 是 numpy 运算，返 cupy 会连锁改 compose）。

**分块与显存纪律（ADR-0078 D9）**：vloc_lr_g 是 ``(ng,)`` 势场（禁 ``ng×ng``）；径向 sinc 表按
唯一 |G| 分块（块条目上界 :data:`_SINC_ENTRIES`）、结构因子相位按 G 行分块（:data:`_ROW_CHUNK`）；
vloc_sr act 瞬态 = O(nband·npt + Σnb·64)（与 C++ 工作缓冲同阶）。

**失效（D10 无布尔 stale 旗标）**：key 由 ``_vloc_lr._vloc_lr_key`` 复合（positions 版本/回退
指纹 ‖ s1_key ‖ vloc_g 写点记录摘要）；同 key ⇒ 跳过重建（``vloc_lr_build_count`` 不增），
key 变 ⇒ 重建。``setup``/``clean``/``allocate_potential`` 经 workspace ``vloc_lr_ready`` 作废。
"""

from __future__ import annotations

import numpy as np

from adm.scf.planewave_gpu import fft_g_to_grid, fft_grid_to_g

from .box_spline import calc_spline_coefficients, evaluate_spline
from .box_node_index import node_index_map
from .box_spectral_act import _gpu_stencil_rows, _upload_stencil_tables
from .box_spectral_stencil import (
    accumulate_boxes_from_grid,
    sparse_points_scatter_add,
    upload_boxes_from_grid,
)

__all__ = ["prepare_vloc_lr", "vloc_lr_reciprocal", "vloc_sr_box"]

_PI = 3.141592653589793238462643383279502884

#: 8 点 Gauss–Legendre 标准节点/权重（[-1, 1]；同 C++ ``src/pw/box_cache.cpp``）。
_GL_NODES = (
    -0.96028985649753623168,
    -0.79666647741362673959,
    -0.52553240991632898582,
    -0.18343464249564980494,
    0.18343464249564980494,
    0.52553240991632898582,
    0.79666647741362673959,
    0.96028985649753623168,
)
_GL_WEIGHTS = (
    0.10122853629037625915,
    0.22238103445337447054,
    0.31370664587788728734,
    0.36268378337836198297,
    0.36268378337836198297,
    0.31370664587788728734,
    0.22238103445337447054,
    0.10122853629037625915,
)
#: 径向 sinc 矩阵块条目上界（q × 求积点；D9 显存上限）。
_SINC_ENTRIES = 2_000_000
#: 结构因子相位矩阵行块（npt 行；每行 chunk × natom_κ complex）。
_ROW_CHUNK = 4096


def _short_quadrature(cupy, nodes, cutoff_radius: float):
    """v_sr 径向求积点/权（面板 = ``0`` ∪ 节点 ∩ ``(0, r_stop)`` ∪ ``r_stop``；同 C++ 面板表）。"""
    radius_limit = float(cutoff_radius)
    last = float(cupy.asnumpy(nodes[-1]))
    r_stop = radius_limit if radius_limit < last else last
    inner = nodes[(nodes > 0.0) & (nodes < r_stop)]
    edges = cupy.concatenate(
        [cupy.asarray([0.0]), inner, cupy.asarray([r_stop])]
    )
    lower, upper = edges[:-1], edges[1:]
    valid = upper > lower
    lower, upper = lower[valid], upper[valid]
    half = 0.5 * (upper - lower)
    middle = 0.5 * (upper + lower)
    mesh_nodes = cupy.asarray(_GL_NODES, dtype=cupy.float64)
    mesh_weights = cupy.asarray(_GL_WEIGHTS, dtype=cupy.float64)
    points = middle[:, None] + half[:, None] * mesh_nodes[None, :]
    weights = half[:, None] * mesh_weights[None, :]
    return points.reshape(-1), weights.reshape(-1)


def _radial_fourier(cupy, spline, nodes, cutoff_radius: float, momenta):
    """``v̂_sr,κ(q) = 4π∫ v_sr(r)·sinc(qr)·r²dr``（同 C++ ``calc_short_radial_fourier``）。

    ``spline`` = G2 ``box_short_spline`` device 槽（``(1,4,nmesh-1)``）；``momenta`` = 唯一 |G|
    设备表。按 q 分块（块条目 ≤ :data:`_SINC_ENTRIES`）避免物化 ``n_unique × 求积点`` 大矩阵。
    """
    points, weights = _short_quadrature(cupy, nodes, cutoff_radius)
    values = evaluate_spline(cupy, spline, nodes, points)[0]
    weighted = values * weights * points * points
    output = cupy.empty(int(momenta.size), dtype=cupy.float64)
    chunk = max(1, _SINC_ENTRIES // max(int(points.size), 1))
    for start in range(0, int(momenta.size), chunk):
        stop = min(start + chunk, int(momenta.size))
        argument = momenta[start:stop, None] * points[None, :]
        safe = cupy.where(argument == 0.0, 1.0, argument)
        quotient = cupy.where(argument == 0.0, 1.0, cupy.sin(argument) / safe)
        output[start:stop] = 4.0 * _PI * (quotient @ weighted)
    return output


def _unique_momenta(cupy, g_cart):
    """``|G|`` 排序去重 + 逆映射（同 C++ sort/unique/lower_bound 口径；O(npt) 内存）。"""
    norm = cupy.sqrt(cupy.sum(g_cart * g_cart, axis=1))
    order = cupy.argsort(norm)
    ordered = norm[order]
    first = cupy.ones(int(norm.size), dtype=cupy.bool_)
    if int(norm.size) > 1:
        first[1:] = ordered[1:] != ordered[:-1]
    unique = ordered[first]
    inverse_sorted = cupy.cumsum(first.astype(cupy.int64)) - 1
    inverse = cupy.empty_like(inverse_sorted)
    inverse[order] = inverse_sorted
    return unique, inverse


def _species_atom_groups(workspace) -> list[np.ndarray]:
    """逐物种原子下标表（``allocate_forces`` 物种号聚簇序；单物种退化全原子）。"""
    index = np.asarray(workspace.species_index, dtype=np.int64).reshape(-1)
    natom = int(workspace.natom)
    nspecies = int(workspace.nspecies)
    if index.size == natom:
        return [np.flatnonzero(index == kappa) for kappa in range(nspecies)]
    if nspecies == 1:
        return [np.arange(natom)]
    raise ValueError(
        f"vloc_lr_g 需要逐原子物种号表（natom = {natom}，nspecies = {nspecies}），"
        f"收到 {index.size} 项（allocate_forces 的物种序与原子分组不同源）"
    )


def calc_structure_factor_device(cupy, g_cart, positions):
    """``S(G) = Σ_a e^{−iG·τ_a}``（device；G 行分块，固定求和序）。

    与 :func:`adm.scf.potential.calc_structure_factor` 的单位权重式同构（无 per-species mask：
    调用方先按物种取 ``positions`` 子集/设备表）。G 行按 :data:`_ROW_CHUNK` 分块，避免物化
    ``npt × natom`` 相位矩阵；本函数是 GPU 轨结构因子的**单一实现**（vloc_lr_g 建表与
    ``calc_vh_vloc_vxc`` 的 device vloc 装配共用，禁第二套相位求和）。
    """
    total = int(g_cart.shape[0])
    structure = cupy.empty(total, dtype=cupy.complex128)
    for start in range(0, total, _ROW_CHUNK):
        stop = min(start + _ROW_CHUNK, total)
        phase = g_cart[start:stop] @ positions.T
        structure[start:stop] = cupy.exp(-1j * phase).sum(axis=1)
    return structure


def _species_correction(
    cupy, workspace, g_cart, inverse, unique, positions, cutoff_by_species, volume,
    *, short_nodes: object = None, short_splines: object = None,
) -> object:
    """``Σ_κ S_κ(G)·v̂_sr,κ(|G|)/Ω``（device；G 行分块，固定求和序）。

    ``short_nodes`` / ``short_splines`` 给出时消费本次统一构建器产出的 ``v_sr`` 小表
    （非盒 / erf / 自定义 mask 路径）；否则复用盒 S1 的 ``box_short_nodes`` /
    ``box_short_spline`` device 槽（与盒 SR 同源）。
    """
    total = int(g_cart.shape[0])
    correction = cupy.zeros(total, dtype=cupy.complex128)
    groups = _species_atom_groups(workspace)
    for kappa, atoms in enumerate(groups):
        if atoms.size == 0:
            continue
        nodes = (short_nodes[kappa] if short_nodes is not None
                 else workspace.array("box_short_nodes", kappa))
        spline = (short_splines[kappa] if short_splines is not None
                  else workspace.array("box_short_spline", kappa))
        vhat = _radial_fourier(
            cupy, spline, nodes, float(cutoff_by_species[kappa]), unique
        ) / float(volume)
        species_positions = positions[cupy.asarray(atoms, dtype=cupy.int64)]
        structure = calc_structure_factor_device(cupy, g_cart, species_positions)
        for start in range(0, total, _ROW_CHUNK):
            stop = min(start + _ROW_CHUNK, total)
            correction[start:stop] += structure[start:stop] * vhat[inverse[start:stop]]
    return correction


def prepare_vloc_lr(
    session: object,
    workspace,
    *,
    descriptor: dict | None,
    key: int,
    short_nodes: object = None,
    short_values: object = None,
    short_cutoffs: object = None,
) -> int:
    """GPU 轨 ``init_vloc_lr_g`` 的 device 建表入口（返回累计 ``vloc_lr_build_count``）。

    同 key（且就绪）⇒ 跳过重算（计数不变）；否则在 device 上直取 ``vloc_g`` / ``positions`` /
    ``g_cart`` 与统一 C++ 构建器产出的 ``v_sr`` 建 ``vloc_lr_g``（**零新 FFT**，零 device→host
    快照）。``short_nodes`` 为 ``None`` 时复用盒 S1 的 ``box_short_nodes`` /
    ``box_short_spline`` device 槽；否则把 ``short_nodes`` / ``short_values``（统一 C++ 构建器
    产物，KB 级 setup 一次下推）在 device 上建同代数 NOT_A_KNOT 样条，支持非盒 / ``erf`` /
    自定义 mask 参数。截断半径 = ``short_cutoffs`` 或盒 ``rc_by_species``。
    """
    del descriptor  # key 已复合 positions / s1_key / vloc_g 摘要（无需再读描述符字段）
    workspace.require("potential", "forces")
    if bool(workspace.vloc_lr_ready) and int(workspace.vloc_lr_key) == int(key):
        return int(workspace.vloc_lr_build_count)
    cupy = workspace.cupy
    if short_nodes is None:
        workspace.require("pwproj", "boxes")
        from .._boxes import require_boxes  # noqa: PLC0415（避开导入环）

        cutoff_by_species = np.asarray(
            require_boxes(session)["rc_by_species"], dtype=np.float64
        ).reshape(-1)
        cutoff_by_species = np.broadcast_to(
            cutoff_by_species, (int(workspace.nspecies),)
        ).copy()
        device_short_nodes = None
        device_short_splines = None
    else:
        cutoff_by_species = np.asarray(short_cutoffs, dtype=np.float64).reshape(-1)
        device_short_nodes = [
            cupy.asarray(np.ascontiguousarray(item, dtype=np.float64)) for item in short_nodes
        ]
        device_short_splines = [
            calc_spline_coefficients(
                cupy, node, cupy.asarray(np.ascontiguousarray(value, dtype=np.float64))[None, :]
            )
            for node, value in zip(device_short_nodes, short_values)
        ]
    g_cart = workspace.array("g_cart")
    vloc = workspace.array("vloc_g")
    total = int(vloc.size)
    if total == 0:
        workspace.vloc_lr_key = int(key)
        workspace.vloc_lr_ready = True
        workspace.vloc_lr_build_count += 1
        return int(workspace.vloc_lr_build_count)
    unique, inverse = _unique_momenta(cupy, g_cart)
    correction = _species_correction(
        cupy, workspace, g_cart, inverse, unique, workspace.array("positions"),
        cutoff_by_species, float(workspace.layout.volume),
        short_nodes=device_short_nodes, short_splines=device_short_splines,
    )
    workspace.array("vloc_lr_g")[...] = vloc - correction
    workspace.vloc_lr_key = int(key)
    workspace.vloc_lr_ready = True
    workspace.vloc_lr_build_count += 1
    return int(workspace.vloc_lr_build_count)


def _psi_field_device(owner, workspace, ik: int, batch_dev, descriptor: dict):
    """ψ 系数（device ``(nband, ng)``）→ stencil 网格实空间场（既有 cuFFT，G4 行索引）。"""
    cupy = workspace.cupy
    shape = tuple(int(axis) for axis in descriptor["stencil_grid_shape"])
    refine = int(descriptor["stencil_grid_refine"])
    rows = _gpu_stencil_rows(owner, int(ik), refine, shape)
    bands, width = int(batch_dev.shape[0]), int(batch_dev.shape[1])
    if int(rows.size) != width:
        raise ValueError(
            f"vloc_sr box act 的 batch 列数 {width} != 第 {int(ik)} 个 k 的行数 {int(rows.size)}"
        )
    points = int(np.prod(np.asarray(shape, dtype=np.int64)))
    field_g = cupy.zeros((bands, points), dtype=cupy.complex128)
    if bands > 0:
        field_g[:, cupy.asarray(rows)] = batch_dev
    return fft_g_to_grid(field_g, shape)


def _psi_boxes_device(owner, workspace, field, descriptor: dict, boxes: dict):
    """ψ 在盒自有格点上的 device 值（节点对齐 = 节点下标 gather；非节点 = Hermite 上盒）。"""
    cupy = workspace.cupy
    shape = tuple(int(axis) for axis in descriptor["stencil_grid_shape"])
    refine = int(descriptor["stencil_grid_refine"])
    if bool(descriptor["stencil_grid_node_aligned"]):
        mesh = tuple(int(axis) for axis in owner._layout.grid_shape)
        index = node_index_map(workspace, refine, mesh, owner._layout.lattice, descriptor)
        return field[:, index]
    weights, offsets = _upload_stencil_tables(workspace)
    return upload_boxes_from_grid(cupy, field, shape, weights, offsets)


def _w_adjoint_to_rows_device(
    cupy, owner, box_values, shape, refine, ik, weights, offsets, *, spherical: bool = False
):
    """共享 device ``Wᵀ`` 尾链：盒值 → 伴随累加 → 单次前向 cuFFT → 球内 stencil 行。

    返回未乘盒算符常数的 ``(nband, n_rows)`` device 数组；uniform 与 spherical 各自传入
    对应的 ``weights``/``offsets`` 表（``vloc_sr_box`` 与 ``kb_box`` 共用，机制 G 单一实现）。
    ``spherical=True``（wave-39/W3I，ADR-0085 增补 A2）时网格累加段走紧凑张量积现场展开 512 项
    scatter（``sparse_points_scatter_add``，与 ``upload_points`` 的 gather 精确互伴），尾部 FFT 到
    G 与球内行提取与 uniform 路径逐字相同；``spherical=False`` 走原 64 列 Hermite 伴随链不动。
    """
    if spherical:
        grid = sparse_points_scatter_add(cupy, box_values, shape, weights, offsets)
    else:
        grid = accumulate_boxes_from_grid(cupy, box_values, shape, weights, offsets)
    field_g = fft_grid_to_g(grid, shape)
    rows = _gpu_stencil_rows(owner, int(ik), int(refine), shape)
    return field_g[:, cupy.asarray(rows)]


def _vloc_sr_box_device(owner: object, workspace, ik: int, psi_dev, descriptor: dict, boxes: dict):
    """device ``ψ (nband, ng_w)`` → device ``H_sr_box ψ (nband, ng_w)``（盒 Hψ 内环同源复用，零 D2H）。"""
    cupy = workspace.cupy
    batch_dev = cupy.asarray(psi_dev, dtype=cupy.complex128)
    if batch_dev.ndim == 1:
        batch_dev = batch_dev[None, :]
    field = _psi_field_device(owner, workspace, int(ik), batch_dev, descriptor)
    psi_boxes = _psi_boxes_device(owner, workspace, field, descriptor, boxes)
    short = workspace.array("box_short_values")
    if int(short.size) != int(psi_boxes.shape[1]):
        raise ValueError(f"v_sr 盒表长 {int(short.size)} != 盒点数 {int(psi_boxes.shape[1])}")
    shape = tuple(int(axis) for axis in descriptor["stencil_grid_shape"])
    weights, offsets = _upload_stencil_tables(workspace)
    return _w_adjoint_to_rows_device(
        cupy,
        owner,
        psi_boxes * short[None, :],
        shape,
        descriptor["stencil_grid_refine"],
        int(ik),
        weights,
        offsets,
    )


def vloc_sr_box(session: object, ik: int, batch, sphere_index) -> np.ndarray:
    """GPU 轨 ``vloc_sr`` 的 ``box_uniform`` act（device 计算、叶子返 host）。

    直取驻留 device ``wfc(ik)`` 槽（batch 确为驻留行时零 H2D；否则上传显式 ψ）→ cuFFT 实空间场
    → 盒自有格点取值（节点对齐 gather / Hermite 上盒）→ × ``box_short_values`` device 槽 →
    G4 伴随累加 → 单次前向 cuFFT → 取球内行（``fftn/npt`` 归一）。绕开 host numpy 化路线
    （``_box_coupling.upload_wave_to_boxes`` / ``accumulate_boxes_to_grid`` 的 host 边界）。
    """
    from .._box_cache import require_box_cache  # noqa: PLC0415
    from .._boxes import require_boxes  # noqa: PLC0415
    from .._expression_box import _normalize_batch, _resident_wfc_offset  # noqa: PLC0415

    del sphere_index  # 行序由驻留 device 表（恒等 sphere_index）决定，与 host 入参无关
    owner = getattr(session, "_impl", session)
    boxes = require_boxes(session)
    descriptor = require_box_cache(session)
    workspace = owner._open_workspace()
    cupy = workspace.cupy
    values, single = _normalize_batch(batch)
    offset = _resident_wfc_offset(session, int(ik), values)
    if offset is not None:
        bands = int(values.shape[0])
        batch_dev = workspace.array("wfc", int(ik))[offset : offset + bands]
    else:
        batch_dev = cupy.asarray(np.ascontiguousarray(values, dtype=np.complex128))
    field_rows = _vloc_sr_box_device(owner, workspace, int(ik), batch_dev, descriptor, boxes)
    result = np.asarray(cupy.asnumpy(field_rows), dtype=np.complex128)
    return result[0] if single else result


def vloc_lr_reciprocal(session: object, npt: int) -> np.ndarray:
    """GPU 轨 ``vloc_lr`` 的 ``reciprocal`` act：直读驻留 ``vloc_lr_g`` device 槽（**零 FFT**）。

    GPU 恒等行序（``density_g_rows`` = arange(npt)）⇒ 免 ``scatter_rows``；表已含 1/Ω 归一化
    （建表在 :func:`prepare_vloc_lr`），势组单次往返由 compose 的 ``_combine_summed`` 做。
    """
    from .._vloc_lr import _read_vloc_lr_g  # noqa: PLC0415（消费守卫 + 直读 device 槽快照）

    table = np.asarray(_read_vloc_lr_g(session), dtype=np.complex128).reshape(-1)
    if int(table.size) != int(npt):
        raise ValueError(f"vloc_lr_g 表长 {table.size} != 全网格点数 {int(npt)}")
    return table
