"""小盒策略（``box_uniform`` / ``box_spherical``）与 ``vloc_sr`` / ``vloc_lr`` 的 act 骨架。

**为什么单独一个模块**：:mod:`adm.session._expression_kinds` 已贴 ADR-0028 的 500 代码行硬门，
新 kind/策略的**数值 act 实现**放这里（注册表只引用函数，不承载实现）。

**阶段 A 边界**（ADR-0062 K3；分支闭合，每支显式拒绝）：小盒路线限**正交胞 + Γ 点**
（``nk == 1`` 且 ``ik == 0``）。非 Γ 点或非正交胞 ⇒ ``ValueError`` 并指路非小盒路线
（``kb`` 的 ``strategy='reciprocal'`` / ``kind='vloc'`` 的倒空间 canonical）；GPU 轨由策略
``tracks`` 支持集在 add 边界显式拒绝（禁静默降级）。

**分轨路由（wave-21/W5，ADR-0063 D1/D2）**：四个叶子 act 在 **MPI 轨走 server 侧 RPC 核**
（一条 ``OP_BOX_*`` 请求，``_mpi_owner`` 判据 = 实现对象持 RPC ``_open``）：请求只带 batch
系数（ψ 规模合法小搬运，``_wave_operand`` 既有形态）与 ``species_index``（O(natom) int32），
回复 = 叶子结果（``(nband, ng_w)`` 或 ``(npt,)``）。

〔wave-22/B5-del（ADR-0064 D6.5，机制 G 两段式第一段）〕：旧每 act 全局 FFT + 盒掩码数值段已删。

〔wave-22/B5a（机制 G 第二段，threads 重建）〕：``kb`` 的 ``box_uniform`` threads 轨按新数据流
重建——``require_boxes``（B1 指纹守卫）→ ``require_box_cache``（B2a S1/S2 就绪 + 几何指纹）→
ψ 上盒（s=1 消费 ``ensure_psinkr`` 惰性驻留块 → B4 ``gather_boxes_from_grid`` /
``upload_boxes_from_grid``；s≥2 ``upload_wave_to_boxes(route="grid_refine"/"spline")``）→
W1 ``integrate_boxes`` 多行档（f = B2a S2 β·Y 表行、g = ψ 盒值、权重走 B1 ``box_grid_weights``
视图）→ becp（KB 列序经 ``AtomicRadialFlattenedMapping`` 元组权威选行——无第二套置换表）→
``hpsi_kb_blocks(becp_input=…)``（C·becp 与 P·x/Ω 一字不改）。

〔wave-22/B5a-sph（球格点 stencil S2 表落地）〕：``kb`` 的 ``box_spherical`` threads 轨同式重建——
ψ 上盒改走**球格点 stencil**（驻留 S2 表：球格点绝对坐标 ``center + r·dir`` 上的 64 权 + 节点
偏移，消费 B2a 同一 free function ``build_interpolation_stencil`` 与同一 B4 稀疏乘核，无第二套）；
s=1 消费 ``ensure_psinkr`` / 显式 ψ 与 s≥2 走 B4 ``_grid_field`` → 同一 ``upload_points_from_grid``；
W1 求积的 f = B2a ``box_beta_y_spherical`` 物种行表、权重走球格点两表（``box_spherical_weights``）。

〔wave-22/B5b（C3 返回耦合 + 势组 psinkr 按带共享）〕：``vloc_sr`` threads act 按新数据流重建——
``require_boxes`` → ``require_box_cache`` → ψ 上盒（s=1 驻留 wfc 消费 ``ensure_psinkr`` 惰性块 /
显式 ψ 与 s≥2 走 B4 ``upload_wave_to_boxes``）→ 逐点乘 B2a v_sr 盒表（``box_short_values``）→
B4 ``accumulate_boxes_to_grid``（真伴随累加进全局 C-order 网格）→ **单次前向 FFT**
（既有 ``fft_grid_to_g``）取球内行（``_stencil_rows`` 唯一 Miller→网格索引算术）；旧每 act 的
``vloc_g`` IFFT 已随 B5-del 删除、不复活。``vloc_lr`` threads act 返回驻留 ``vloc_lr_g``（B2b，
已含 ``1/Ω`` 归一化）的 C-order 全网格 ``V(G)``（势组既有单次往返消费它；act 零 FFT）。
``vloc_sr`` 仍在 local_box 组内自完成累加 + 单次前向 FFT（**不做跨组合并**）。

〔wave-25/G6c（GPU 轨 kb 小盒 act 全链 device）〕：``kb`` 的 ``box_uniform`` / ``box_spherical``
GPU 支委托 :mod:`adm.session._gpu.box_kb_act`（ψ 上盒 G4/G6a device 场、G7 ``integrate_boxes`` /
``upload_points``、``kb_flat_index`` gather 装配 becp、``hamiltonian_gpu.hpsi_kb(becp_input=…)``
注入缝；叶子返 host 与 MPI wire 同形，compose 合同不动）；旧 GPU 轨半开态显式拒支已删（机制 G
取代闭合，路线见 G6c 卡）。〔wave-26/N2（2026-12-23）：s=1 命中驻留 wfc 的 GPU 路消费 device
psinkr 惰性块（``_gpu/psinkr.py``；同 wfc_version 零 iFFT）；仅 s≥2 / 非驻留 batch 走每 act
一次 cuFFT ifft（沿 G6a ``vloc_sr`` 先例）。旧「s=1 命中路不走 ensure_psinkr（psinkr 仍
declare-unsupported）」已废。〕
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ._box_coupling import _box_slab_rows, _grid_field, _stencil_rows, upload_wave_to_boxes
from ._layout import (
    _act_cache_of,
    density_g_rows,
    density_rows,
    gather_rows,
    scatter_rows,
    wave_rows,
)
from ._psinkr import ensure_psinkr

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

__all__ = ["kb_box_spherical", "kb_box_uniform", "vloc_lr_reciprocal", "vloc_sr_box"]


def _mpi_owner(session: object) -> object | None:
    """MPI 轨实现对象（持 ``_open`` RPC 入口）；threads / gpu 轨返回 ``None``（本地参考路径）。"""
    owner = getattr(session, "_impl", session)
    return owner if callable(getattr(owner, "_open", None)) else None


def _gpu_track(session: object) -> bool:
    """``session`` 是否 GPU 轨（实现对象 ``backend == "gpu"``；threads / mpi 轨返回 ``False``）。"""
    return str(getattr(getattr(session, "_impl", session), "backend", "")) == "gpu"


def _box_rpc(
    owner: object, op: int, payload: Sequence[object], shape: tuple[int, ...]
) -> NDArray[np.complex128]:
    """小盒叶子 RPC：一条 ``OP_BOX_*`` 请求 → server 侧核的**叶子结果**（形状/dtype 显式校验）。"""
    from adm.rpc import ops  # noqa: PLC0415（延迟：仅 mpi 轨需要）

    _status, reply = owner._open(op, payload)  # type: ignore[attr-defined]
    if len(reply) != len(ops.REPLY_SCHEMA[op]):
        raise RuntimeError(
            f"小盒 act RPC 0x{op:04x} 回复字段数 {len(reply)} 与 schema "
            f"{len(ops.REPLY_SCHEMA[op])} 不符"
        )
    values = np.asarray(reply[0])
    if values.dtype != np.complex128:
        raise RuntimeError(f"小盒 act RPC 0x{op:04x} 回复 dtype {values.dtype} 须为 complex128")
    want = tuple(int(axis) for axis in shape)
    if values.shape != want:
        raise RuntimeError(f"小盒 act RPC 0x{op:04x} 回复形状 {values.shape} 与期望 {want} 不符")
    return values


def _rpc_operand(owner: object, ik: int, batch: object) -> NDArray[np.complex128]:
    """batch 系数 → 热点显式输入操作数的 wire 形态（``_wave_operand``；P=1 二维 / P>1 分段整块）。

    一维入参按单带升成 ``(1, ng)``；MPI 叶子结果统一 ``(nband, ng_w)`` 二维（与
    :func:`_batch_shape` 一致；表达式 act 的 batch 恒为 ``(nband, ng_w)``）。
    """
    values = np.asarray(batch)
    if values.ndim == 1:
        values = values[np.newaxis, :]
    contiguous = np.ascontiguousarray(values, dtype=np.complex128)
    return np.ascontiguousarray(owner._wave_operand(int(ik), contiguous))  # type: ignore[attr-defined]


def _batch_shape(owner: object, ik: int, batch: object, sphere_index: object) -> tuple[int, int]:
    """RPC 叶子结果的期望形状 ``(nband, ng_w(全局规范行序))``。"""
    del owner, ik
    values = np.asarray(batch)
    nband = 1 if values.ndim == 1 else int(values.shape[0])
    return nband, int(np.asarray(sphere_index).reshape(-1).size)


def _species_index(session: object) -> NDArray[np.int32]:
    """``allocate_forces`` 记录的物种聚簇序（O(natom) int32；随 kb box act 请求携带）。"""
    from ._pwproj import species_meta  # noqa: PLC0415（避开导入环）

    index, _natom, _nspecies = species_meta(session)
    return np.ascontiguousarray(np.asarray(index, dtype=np.int32).reshape(-1))


def _require_stage_a(session: object, ik: int, kind: str, strategy: str, fallback: str) -> None:
    """阶段 A 小盒边界：限 Γ 点 + 正交胞；其他显式拒绝并指路非小盒路线（分支闭合）。"""
    nk = int(getattr(session, "nk", 1))
    if nk != 1 or int(ik) != 0:
        raise ValueError(
            f"算符 kind={kind!r} strategy={strategy!r} 限 Γ 点（nk=1, ik=0；阶段 A 小盒边界）："
            f"收到 nk={nk}, ik={ik}；k≠0 请改用 {fallback}"
        )
    lattice = np.asarray(session.lattice(), dtype=np.float64).reshape(3, 3)  # type: ignore[attr-defined]
    lengths = np.diag(lattice)
    if not np.allclose(lattice, np.diag(lengths), rtol=0.0, atol=1e-10):
        raise ValueError(
            f"算符 kind={kind!r} strategy={strategy!r} 限正交胞（阶段 A 小盒边界）："
            f"session.lattice 须为对角阵；非正交胞请改用 {fallback}"
        )


def vloc_sr_box(
    session: object,
    ik: int,
    batch: NDArray[np.complex128],
    grid_shape: tuple[int, int, int],
    npt: int,
    sphere_index: NDArray[np.int32],
) -> NDArray[np.complex128]:
    """``vloc_sr`` 的 ``box_uniform`` act：C3 返回耦合（盒实空间乘 → 伴随累加 → 单次前向 FFT）。

    threads 轨（wave-22/B5b）：``require_boxes``（B1 指纹）→ ``require_box_cache``（S1/S2 就绪 +
    盒几何指纹）→ ψ 上盒（s=1 驻留 wfc 消费 ``ensure_psinkr`` 惰性块 / 显式 ψ 与 s≥2 走 B4
    ``upload_wave_to_boxes``）→ 逐点乘 B2a v_sr 盒表（``box_short_values``，r > rc 严格 0）→
    B4 ``accumulate_boxes_to_grid``（真离散伴随 Wᵀ 累加进全局 C-order 网格；s=1 节点对齐 =
    逐位精确 scatter-add）→ **单次前向 FFT**（既有 ``fft_grid_to_g``，禁第二套）取球内行
    （行下标 = ``_stencil_rows`` 唯一 Miller→网格索引算术）。**每 act 零几何解码/零重建、
    FFT 计数 = 1 次前向**（ψ 实空间来自 psinkr 共享块；旧每 act ``vloc_g`` IFFT 已删不复活）。

    MPI 轨（ADR-0063 D1/D2）：一条 ``OP_BOX_VLOC_SR`` RPC → server 侧核（数值段归 B6 重建），
    回复 ``(nband, ng_w)``。

    GPU 轨（wave-25/G6a）：委托 :mod:`adm.session._gpu.box_vloc_act` 的 device act（act 内部
    全 device：驻留 ``wfc(ik)`` device 槽 × ``box_short_values`` device 槽 → G4 伴随累加 →
    cuFFT 取球内行；叶子返 host 与 MPI wire 同形，compose 合同不动）。
    """
    from ._boxes import require_boxes  # noqa: PLC0415

    _require_stage_a(session, ik, "vloc_sr", "box_uniform", "kind='vloc'（倒空间 canonical）")
    owner = _mpi_owner(session)
    if owner is not None:
        from adm.rpc import ops  # noqa: PLC0415

        require_boxes(session)
        operand = _rpc_operand(owner, ik, batch)
        return _box_rpc(
            owner,
            ops.OP_BOX_VLOC_SR,
            [int(ik), operand],
            _batch_shape(owner, ik, batch, sphere_index),
        )
    if _gpu_track(session):
        from ._gpu.box_vloc_act import vloc_sr_box as gpu_vloc_sr  # noqa: PLC0415

        return gpu_vloc_sr(session, int(ik), batch, sphere_index)
    from adm.scf.planewave import fft_grid_to_g  # noqa: PLC0415

    from ._box_cache import require_box_cache  # noqa: PLC0415
    from ._box_coupling import accumulate_boxes_to_grid  # noqa: PLC0415

    require_boxes(session)
    descriptor = require_box_cache(session)
    values, single = _normalize_batch(batch)
    ng = int(wave_rows(session, int(ik)).reshape(-1).size)
    if int(values.shape[1]) != ng:
        raise ValueError(f"vloc_sr box act 的 batch 列数 {values.shape[1]} != 第 {ik} 个 k 的行数 {ng}")
    psi_boxes = _psi_boxes(session, getattr(session, "_impl", session), int(ik), values, descriptor)
    short = np.asarray(session.box_short_values(), dtype=np.float64).reshape(-1)  # type: ignore[attr-defined]
    if short.size != int(psi_boxes.shape[1]):
        raise ValueError(f"v_sr 盒表长 {short.size} != 盒点数 {psi_boxes.shape[1]}")
    box_values = np.ascontiguousarray(psi_boxes * short[np.newaxis, :], dtype=np.complex128)
    shape = tuple(int(axis) for axis in descriptor["stencil_grid_shape"])
    nband = int(values.shape[0])
    grid = np.zeros((nband, int(np.prod(np.asarray(shape, dtype=np.int64)))), dtype=np.complex128)
    accumulate_boxes_to_grid(session, box_values, nband, grid)
    field_g = np.asarray(fft_grid_to_g(grid, shape), dtype=np.complex128)
    result = field_g[:, _stencil_rows(session, int(ik), int(descriptor["stencil_grid_refine"]))]
    return result[0] if single else result


def vloc_lr_reciprocal(
    session: object,
    ik: int,
    batch: NDArray[np.complex128],
    grid_shape: tuple[int, int, int],
    npt: int,
    sphere_index: NDArray[np.int32],
) -> NDArray[np.complex128]:
    """``vloc_lr`` 的 ``reciprocal`` act：势组 G 空间系数 ``V_lr(G)``（单次 FFT 往返由组 combine 做）。

    threads 轨（wave-22/B5b）：返回 B2b 驻留 ``vloc_lr_g`` 表（**已含 1/Ω 归一化**，B2b 验收
    裁决 1；density 倒空间行序）的 C-order 全网格 ``V(G)``——经既有 ``scatter_rows`` 布局桥，
    **act 零 FFT**（势组 ``_combine_summed`` 与 ``vh``/``vxc`` 左结合求和后单次 ``hpsi_potential``
    往返）。消费守卫 ``vloc_lr_g()`` 含指纹校验（positions / s1_key / vloc_g 变 ⇒ 显式
    ``RuntimeError`` 指路 setup 链 ``allocate_boxes`` → ``init_box_cache`` → ``init_vloc_lr_g``）。

    MPI 轨（ADR-0063 D1/D2）：一条 ``OP_BOX_VLOC_LR`` RPC → server 侧核（数值段归 B6 重建），
    回复 ``(npt,)`` 复数组 ``V_lr(G)``。

    GPU 轨（wave-25/G6a）：委托 :mod:`adm.session._gpu.box_vloc_act` 直读驻留 ``vloc_lr_g``
    device 槽（GPU 恒等行序 ⇒ 免 ``scatter_rows``；act 零 FFT，已含 1/Ω）。
    """
    from ._boxes import require_boxes  # noqa: PLC0415

    _require_stage_a(session, ik, "vloc_lr", "reciprocal", "kind='vloc'（纯倒空间 vloc）")
    owner = _mpi_owner(session)
    if owner is not None:
        from adm.rpc import ops  # noqa: PLC0415

        require_boxes(session)
        return _box_rpc(owner, ops.OP_BOX_VLOC_LR, [int(ik)], (int(npt),))
    if _gpu_track(session):
        from ._gpu.box_vloc_act import vloc_lr_reciprocal as gpu_vloc_lr  # noqa: PLC0415

        return gpu_vloc_lr(session, int(npt))
    require_boxes(session)
    table = np.asarray(session.vloc_lr_g(), dtype=np.complex128).reshape(-1)  # type: ignore[attr-defined]
    rows = np.asarray(density_g_rows(session), dtype=np.int64).reshape(-1)
    if table.size != rows.size:
        raise ValueError(f"vloc_lr_g 表长 {table.size} != density 倒空间行数 {rows.size}")
    return np.asarray(scatter_rows(table, rows, int(npt)), dtype=np.complex128)


def _threads_context(owner: object, what: str) -> object:
    """threads 轨 ``CpuCalculationContext``（缺则显式报错，不静默降级）。"""
    context = getattr(owner, "_context", None)
    if context is None:
        raise RuntimeError(f"{what} 需要 threads 轨 CpuCalculationContext（未完成构造？）")
    return context


def _normalize_batch(batch: object) -> tuple[NDArray[np.complex128], bool]:
    """batch 规整成 ``(nband, ng)`` C 连续 complex128；一维按单带升维并记 squeeze。"""
    raw = np.asarray(batch)
    if raw.ndim not in (1, 2):
        raise ValueError(f"kb box act 的 batch 须为 (nband, ng) 或 (ng,)，收到 shape={raw.shape}")
    single = raw.ndim == 1
    values = np.ascontiguousarray(raw[np.newaxis, :] if single else raw, dtype=np.complex128)
    return values, single


def _point_placeholders(point_counts: Sequence[int]) -> list[NDArray[np.float64]]:
    """W1 ``points`` 占位表（W1 契约：核只按点数校验、**不读坐标** ⇒ act 期零几何解码）。

    同一零缓冲的逐行视图（C 连续 ``(npt, 3)`` float64）：避免每 act 从几何推导点坐标。
    """
    width = max((int(count) for count in point_counts), default=0)
    zeros = np.zeros((width, 3), dtype=np.float64)
    return [zeros[: int(count)] for count in point_counts]


def _resident_row_offset(
    view: NDArray[np.complex128], values: NDArray[np.complex128], count: int
) -> int | None:
    """O(1) 身份快判：``values`` 确认为 ``view``（驻留 ``wfc(ik)``）的连续行切片 ⇒ 起始行号。

    全前提（dtype/shape/strides 一致、C 连续、``data_ptr`` 落在 view 基缓冲区间且行偏移整除、
    行数不越界）满足才返回偏移；任一不满足返回 ``None`` ⇒ 调用方回退逐行内容扫描（ADR-0072
    D3 硬门）。只读数组元数据（标量），零新大数组、零搬运。
    """
    if values.ndim != 2 or view.ndim != 2 or values.dtype != view.dtype:
        return None
    itemsize = int(view.dtype.itemsize)
    ng = int(view.shape[1])
    row_bytes = ng * itemsize
    if row_bytes <= 0 or values.shape != (count, ng) or not values.flags.c_contiguous:
        return None
    if view.strides != (row_bytes, itemsize):
        return None
    row_stride = int(values.strides[0])
    if int(values.strides[1]) != itemsize:
        return None
    # 单行升维视图（``_normalize_batch`` 一维行 + newaxis）单位轴 stride=0 仍等价于驻留行。
    if count == 1:
        if row_stride not in (0, row_bytes):
            return None
    elif row_stride != row_bytes:
        return None
    base = int(view.__array_interface__["data"][0])
    pointer = int(values.__array_interface__["data"][0])
    if pointer < base or pointer >= base + int(view.nbytes):
        return None
    delta = pointer - base
    if delta % row_bytes != 0:
        return None
    start = delta // row_bytes
    return start if start + count <= int(view.shape[0]) else None


def _resident_wfc_offset(
    session: object, ik: int, values: NDArray[np.complex128]
) -> int | None:
    """batch 是否是驻留 ``wfc(ik)`` 的一段连续行（psinkr 块的内容来源；数据相等性单维分派）。

    psinkr 惰性块由 :func:`adm.session.ensure_psinkr` 从驻留 ``wfc(ik)[iband]`` 构建；显式
    ``hpsi(ik, psi)`` 传任意 ψ 时 batch 不等于驻留 wfc ⇒ 不能消费该块（否则静默陈旧），改走 B4
    :func:`adm.session.upload_wave_to_boxes` 上盒原语。返回起始带号（整批路径 = 0；势组 psinkr
    按带共享的单带 batch = 该带号），不匹配返回 ``None``。

    O(1) 身份快判（wave-23/C6c，ADR-0072 D3）：已确认驻留零拷连续行切片直接算偏移（免逐切片
    ``array_equal``）；非视图/未确认输入回退逐行内容扫描（永久保留，只损性能不损正确性）。
    """
    if not bool(getattr(session, "eigensolve_ready", False)):
        return None
    view = np.asarray(session.wfc(int(ik)))  # type: ignore[attr-defined]
    count = int(values.shape[0])
    if view.ndim != 2 or view.shape[1] != values.shape[1] or count > view.shape[0]:
        return None
    fast = _resident_row_offset(view, values, count)
    if fast is not None:
        return fast
    for start in range(int(view.shape[0]) - count + 1):
        if np.array_equal(values, view[start : start + count]):
            return start
    return None


def _psi_grid_from_psinkr(
    session: object, ik: int, nband: int, first_band: int = 0
) -> NDArray[np.complex128]:
    """s=1：``ensure_psinkr`` 惰性块（density slab）→ C-order 全局网格场 ``(nband, npt)``。"""
    grid_shape = (  # type: ignore[attr-defined]
        int(session.ngrid_x), int(session.ngrid_y), int(session.ngrid_z)
    )
    npt = grid_shape[0] * grid_shape[1] * grid_shape[2]
    grid = np.empty((nband, npt), dtype=np.complex128)
    slab_rows = density_rows(session).reshape(-1)  # type: ignore[arg-type]
    for band in range(nband):
        slab = np.asarray(
            ensure_psinkr(session, int(ik), int(first_band) + band), dtype=np.complex128
        ).reshape(-1)
        grid[band] = gather_rows(slab, slab_rows)
    return grid


def _psi_boxes_from_psinkr(
    session: object, owner: object, ik: int, values: NDArray[np.complex128], aligned: bool,
    first_band: int,
) -> NDArray[np.complex128]:
    """s=1：``ensure_psinkr`` 惰性块（density slab）→ 盒点取值（U1/U3 核）。

    U1（节点对齐）：预合成 slab 行下标后直接取盒点值（**零全网格拷贝**）；U3（非节点）
    保留原样：slab→C-order 全网格 → ``upload_boxes_from_grid`` 稀疏乘。
    """
    context = _threads_context(owner, "kb box act")
    nband = int(values.shape[0])
    if aligned:
        from ._box_cache import require_box_cache  # noqa: PLC0415

        descriptor = require_box_cache(session)
        slab_rows = _box_slab_rows(session, owner, descriptor)
        boxes = np.empty((nband, int(slab_rows.size)), dtype=np.complex128)
        for band in range(nband):
            slab = np.asarray(
                ensure_psinkr(session, int(ik), int(first_band) + band), dtype=np.complex128
            ).reshape(-1)
            boxes[band] = slab[slab_rows]
        return boxes
    grid = _psi_grid_from_psinkr(session, int(ik), nband, first_band)
    return np.asarray(context.upload_boxes_from_grid(grid, nband), dtype=np.complex128)


def _psi_boxes(
    session: object, owner: object, ik: int, values: NDArray[np.complex128], descriptor: dict
) -> NDArray[np.complex128]:
    """ψ 上盒到 B1 盒自有格点（范围由几何事实单维导出，无布尔旗标形参）。

    - ``s=1`` 且 batch == 驻留 ``wfc(ik)`` 的连续行：``ensure_psinkr`` 惰性块（同标签零 iFFT）→
      节点对齐 ``gather_boxes_from_grid`` / 非节点 ``upload_boxes_from_grid``（U3，按实计数）；
    - 其余 ``s=1``：B4 ``upload_wave_to_boxes`` 的 ``grid_gather``（节点对齐）/ ``spline``；
    - ``s≥2``：``grid_refine``（节点对齐，零填充精确）/ ``spline``（非节点，U3）。

    同一 act 内同 (ik, batch 对象) 的 ψ 盒点值只算一次：同带 kb box 与 vloc_sr 共享
    （act 缓存由 ``compose_hpsi`` 建立并随退出释放；act 外直接调用不缓存）。
    """
    cache = _act_cache_of(session)
    key = ("psi_boxes", int(ik), int(descriptor["s2_key"]), id(values))
    if cache is not None:
        entry = cache.get(key)
        if entry is not None and entry["values"] is values:
            return entry["boxes"]
    refine = int(descriptor["stencil_grid_refine"])
    aligned = bool(descriptor["stencil_grid_node_aligned"])
    offset = _resident_wfc_offset(session, ik, values) if refine == 1 else None
    if offset is not None:
        boxes = _psi_boxes_from_psinkr(session, owner, int(ik), values, aligned, offset)
    else:
        route = "grid_gather" if refine == 1 else "grid_refine"
        if not aligned:
            route = "spline"
        boxes = upload_wave_to_boxes(session, int(ik), values, route=route)
    if cache is not None:
        cache[key] = {"values": values, "boxes": boxes}
    return boxes


def _psi_spherical(
    session: object, owner: object, ik: int, values: NDArray[np.complex128], descriptor: dict
) -> NDArray[np.complex128]:
    """ψ 上球格点（绝对坐标 ``center + r·dir`` 的球格点值 ``(nband, Σ_b npoint_sph_κ)``）。

    - ``s=1`` 且 batch == 驻留 ``wfc(ik)`` 的连续行：``ensure_psinkr`` 惰性块 → 全局网格场
      （零 iFFT / 零几何解码；同标签零 iFFT 计量门）；
    - 其余 ``s=1`` / ``s≥2``：B4 ``_grid_field``（同一 ``fft_g_to_grid`` 原语；s≥2 = 零填充过采样
      网格，精确三角插值）→ 同一稀疏乘；
    再经**球格点 stencil 稀疏乘**（B4 U3 核 ``upload_points_from_grid``，消费驻留 S2 球格点
    stencil 表：``weights[p·64+k]·table[k%8][offsets[p·64+k]]``）。
    """
    refine = int(descriptor["stencil_grid_refine"])
    nband = int(values.shape[0])
    context = _threads_context(owner, "kb box_spherical act")
    offset = _resident_wfc_offset(session, int(ik), values) if refine == 1 else None
    if offset is not None:
        grid = _psi_grid_from_psinkr(session, int(ik), nband, offset)
    else:
        grid = _grid_field(session, int(ik), values, refine)
    uploaded = context.upload_grid_to_spherical(  # type: ignore[attr-defined]
        np.ascontiguousarray(grid, dtype=np.complex128), nband
    )
    return np.asarray(uploaded, dtype=np.complex128)


def _kb_integrate(
    session: object,
    psi_points: NDArray[np.complex128],
    point_counts: Sequence[int],
    f_blocks: Sequence[NDArray[np.float64]],
    weight_blocks: Sequence[NDArray[np.float64]],
) -> list[list[NDArray[np.complex128]]]:
    """W1 多行求积（逐带一次；f = S2 β·Y **实表活表行切片 view**、g = ψ 点值、权重 = 盒/球格点
    权重视图）。

    W1 核做 ``Σ conj(f)·g·w``（共轭第一参数）；f 是**实 f64 活表 view**（wave-23/H1 B 路线
    「实 f × 复 g」混合档：核直读实 f，conj(实 f) = 实 f 恒等，有限值域逐位同复档；不建
    complex 副本、直读驻留活表 ⇒ agent 改表即时生效）；``points`` 传零占位（W1 契约：核只按
    点数校验、不读坐标 ⇒ act 期零几何解码）。返回逐带逐盒行结果（该盒 ``(rows_b,)``）。
    """
    import adm  # noqa: PLC0415（_core 可选扩展延迟访问）
    from adm.scf.quadrature import integrate_boxes  # noqa: PLC0415

    nbox = len(point_counts)
    point_offsets = np.zeros(nbox + 1, dtype=np.int64)
    point_offsets[1:] = np.cumsum(np.asarray(point_counts, dtype=np.int64))
    nband = int(psi_points.shape[0])
    if psi_points.shape != (nband, int(point_offsets[-1])):
        raise ValueError(
            f"ψ 点值形状 {psi_points.shape} != (nband, Σnpt)={nband}×{int(point_offsets[-1])}"
        )
    quadrature = adm.pw.BoxQuadrature(session.comm)  # type: ignore[attr-defined]
    points = _point_placeholders(point_counts)
    per_band: list[list[NDArray[np.complex128]]] = []
    for band in range(nband):
        g_blocks = [
            psi_points[band, point_offsets[box] : point_offsets[box + 1]] for box in range(nbox)
        ]
        result = integrate_boxes(quadrature, points, weight_blocks, f_blocks, g_blocks)
        per_band.append([np.asarray(entry, dtype=np.complex128) for entry in result])
    return per_band


def _kb_becp_columns(
    session: object,
    ik: int,
    descriptor: dict,
    rows: Sequence[int],
    per_band: Sequence[Sequence[NDArray[np.complex128]]],
) -> tuple[NDArray[np.complex128], NDArray[np.complex128]]:
    """becp 装配 + 倒空间投影子 ``kb_p(ik)``：KB 列 → S2 β·Y 行表的行映射 ``kb_flat_index``
    已由 ``_build_descriptor``（setup 期，按 ``AtomicRadialFlattenedMapping`` 的 KB 元组序
    l → m → atom → ζ 权威选行；无第二套置换表、S2 表行序 l → ζ → m）**预计算**，本函数
    **直读**——每带只做 ``concatenate`` + ``gather``（真实工作，不外提）。键 = 描述符代际
    （既有 ``s2_key`` + 指纹守卫链；无新键），几何/声明改写由 ``require_box_cache`` 显式报错。

    **行为变化（wave-23/H47 H4）**：原每 act 在此做的两项校验改在 ``init_box_cache`` 期显式
    ``ValueError``——KB 列指向的原子须在盒数内且物种与盒物种表一致；该盒的 β·Y 行数须等于通道
    表派生行数（通道序权威 = pwproj 表序）。``rows`` 形参保留（两个调用点共用；行数已编入
    ``kb_flat_index``）。
    """
    del rows  # 行数已在 setup 校验并编入描述符 kb_flat_index（保留形参稳定两个调用点）
    flat_index = np.asarray(descriptor["kb_flat_index"], dtype=np.int64)
    rank = int(flat_index.size)
    projectors = np.asarray(session.kb_p(int(ik)), dtype=np.complex128)  # type: ignore[attr-defined]
    if projectors.ndim != 2 or int(projectors.shape[1]) != rank:
        raise ValueError(f"kb_p(ik={ik}) 形状 {projectors.shape} 与 mapping 的 KB 秩 {rank} 不符")
    nband = len(per_band)
    becp = np.empty((nband, rank), dtype=np.complex128)
    for band in range(nband):
        flat = np.concatenate(list(per_band[band]))
        becp[band, :] = flat[flat_index]
    return becp, projectors


def _kb_uniform_blocks(
    session: object,
    descriptor: dict,
    boxes: dict,
    weights: NDArray[np.float64],
) -> tuple[list[int], list[int], list[NDArray[np.float64]], list[NDArray[np.float64]]]:
    """``box_uniform`` 的 f/权重块：f = ``box_beta_y_uniform`` 逐盒 ``(rows_b, npt_b)`` 行表
    **活表行切片 view**（f64、零拷贝、**不折权重**；wave-23/H1 B 路线——原每带 ``complex128``
    全表副本已删，W1 混合档直读实 f）、权重 = B1 ``box_grid_weights`` 视图逐盒切片。
    """
    table = np.asarray(session.box_beta_y_uniform(), dtype=np.float64).reshape(-1)  # type: ignore[attr-defined]
    rows = [int(entry) for entry in descriptor["beta_y_uniform_rows"]]
    offsets = [int(entry) for entry in descriptor["beta_y_uniform_offsets"]]
    counts = [int(entry) for entry in boxes["grid_npt"]]
    nbox = len(rows)
    weight_table = np.asarray(weights, dtype=np.float64).reshape(-1)
    point_offsets = np.zeros(nbox + 1, dtype=np.int64)
    point_offsets[1:] = np.cumsum(np.asarray(counts, dtype=np.int64))
    f_blocks = [
        table[offsets[box] : offsets[box] + rows[box] * counts[box]].reshape(
            rows[box], counts[box]
        )
        for box in range(nbox)
    ]
    weight_blocks = [
        weight_table[point_offsets[box] : point_offsets[box + 1]] for box in range(nbox)
    ]
    return rows, counts, f_blocks, weight_blocks


def _kb_becp_uniform(
    session: object,
    ik: int,
    psi_boxes: NDArray[np.complex128],
    descriptor: dict,
    boxes: dict,
    weights: NDArray[np.float64],
) -> tuple[NDArray[np.complex128], NDArray[np.complex128]]:
    """``box_uniform``：W1 多行求积 → becp（KB 列序）+ 倒空间投影子 ``kb_p(ik)``（B2a 表口径）。"""
    rows, counts, f_blocks, weight_blocks = _kb_uniform_blocks(session, descriptor, boxes, weights)
    per_band = _kb_integrate(session, psi_boxes, counts, f_blocks, weight_blocks)
    return _kb_becp_columns(session, ik, descriptor, rows, per_band)


def _kb_spherical_blocks(
    session: object, descriptor: dict, weights: NDArray[np.float64]
) -> tuple[list[int], list[int], list[NDArray[np.float64]], list[NDArray[np.float64]]]:
    """``box_spherical`` 的 f/权重块：f = ``box_beta_y_spherical`` **物种级**行表**活表行切片 view**
    （f64、零拷贝；逐物种 view 建一次，同物种各盒**共指同一 view**——wave-23/H1 B 路线：原每带
    ``complex128`` 副本已删，且原「球表同物种按盒重复拷」的多重副本随之消灭）、权重 = 既有球格点
    两表之一（``box_spherical_weights`` 的物种切片）。
    """
    table = np.asarray(session.box_beta_y_spherical(), dtype=np.float64).reshape(-1)  # type: ignore[attr-defined]
    species_rows = [int(entry) for entry in descriptor["beta_y_spherical_rows"]]
    species_table_offsets = [int(entry) for entry in descriptor["beta_y_spherical_offsets"]]
    species_counts = [int(entry) for entry in descriptor["spherical_point_counts"]]
    species_weight_offsets = [int(entry) for entry in descriptor["spherical_offsets"]]
    box_species = [int(entry) for entry in descriptor["box_species"]]
    if not species_counts or not box_species:
        raise RuntimeError(
            "球格点缓存表（β·Y 球表）未构建：请先 allocate_boxes(…, spherical_radial_order, "
            "spherical_angular_order) + init_box_cache(species_bag)"
        )
    weight_table = np.asarray(weights, dtype=np.float64).reshape(-1)
    rows = [species_rows[kappa] for kappa in box_species]
    counts = [species_counts[kappa] for kappa in box_species]
    species_f_blocks = [
        table[
            species_table_offsets[kappa] : species_table_offsets[kappa]
            + species_rows[kappa] * species_counts[kappa]
        ].reshape(species_rows[kappa], species_counts[kappa])
        for kappa in range(len(species_rows))
    ]
    f_blocks = [species_f_blocks[kappa] for kappa in box_species]
    weight_blocks = [
        weight_table[
            species_weight_offsets[kappa] : species_weight_offsets[kappa]
            + species_counts[kappa]
        ]
        for kappa in box_species
    ]
    return rows, counts, f_blocks, weight_blocks


def _kb_becp_spherical(
    session: object,
    ik: int,
    psi_points: NDArray[np.complex128],
    descriptor: dict,
    weights: NDArray[np.float64],
) -> tuple[NDArray[np.complex128], NDArray[np.complex128]]:
    """``box_spherical``：W1 多行求积（球格点两表）→ becp（KB 列序权威选行）+ 投影子。"""
    rows, counts, f_blocks, weight_blocks = _kb_spherical_blocks(session, descriptor, weights)
    per_band = _kb_integrate(session, psi_points, counts, f_blocks, weight_blocks)
    return _kb_becp_columns(session, ik, descriptor, rows, per_band)


def kb_box_uniform(
    session: object,
    ik: int,
    batch: NDArray[np.complex128],
    grid_shape: tuple[int, int, int],
    npt: int,
    sphere_index: NDArray[np.int32],
) -> NDArray[np.complex128]:
    """``kb`` 的 ``box_uniform`` act：B2a S2 β·Y 表 + W1 多行求积 → becp → ``hpsi_kb_blocks``。

    threads 轨（wave-22/B5a 重建）：``require_boxes``（B1 指纹）→ ``require_box_cache``（S1/S2
    就绪 + 盒几何指纹）→ ψ 上盒（s=1 消费 ``ensure_psinkr`` 惰性块 + B4 盒点取值；s≥2 走 B4
    ``upload_wave_to_boxes``）→ W1 ``integrate_boxes`` 多行档（f = S2 表行、g = ψ 盒值、权重 =
    B1 ``box_grid_weights`` 视图）→ becp（KB 列序）→ ``hpsi_kb_blocks(becp_input=…)``
    （C·becp 与 P·x/Ω 一字不改）。act 期零样条构造/零几何解码/零重建（计量门）。

    MPI 轨（ADR-0063 D1/D2）：一条 ``OP_BOX_KB_UNIFORM`` RPC（请求带 batch 系数 + O(natom)
    ``species_index``）→ server 侧核（数值段归 B6 重建），回复叶子结果 ``(nband, ng_w)``。

    GPU 轨（wave-25/G6c）：委托 :mod:`adm.session._gpu.box_kb_act` 的 device act（ψ 上盒 G4/G6a
    device 场 → G7 ``integrate_boxes``（G2 表 device view、band-chunk）→ ``kb_flat_index`` gather
    装配 becp → ``hamiltonian_gpu.hpsi_kb(becp_input=…)``；``kb_p`` device 直取）；叶子返 host
    与 MPI wire 同形（compose 合同不动）。
    """
    _require_stage_a(session, ik, "kb", "box_uniform", "strategy='reciprocal'")
    owner = _mpi_owner(session)
    if owner is not None:
        from adm.rpc import ops  # noqa: PLC0415

        from ._boxes import require_boxes  # noqa: PLC0415

        require_boxes(session)
        operand = _rpc_operand(owner, ik, batch)
        return _box_rpc(
            owner,
            ops.OP_BOX_KB_UNIFORM,
            [int(ik), operand, _species_index(session)],
            _batch_shape(owner, ik, batch, sphere_index),
        )
    if _gpu_track(session):
        from ._gpu.box_kb_act import kb_box_uniform as gpu_kb_uniform  # noqa: PLC0415

        return gpu_kb_uniform(session, int(ik), batch, sphere_index)
    from adm.scf.hamiltonian import hpsi_kb_blocks  # noqa: PLC0415

    from ._box_cache import require_box_cache  # noqa: PLC0415
    from ._boxes import require_boxes  # noqa: PLC0415
    from ._kb_blocks import kb_c_block_layout  # noqa: PLC0415

    boxes = require_boxes(session)
    descriptor = require_box_cache(session)
    values, single = _normalize_batch(batch)
    ng = int(wave_rows(session, int(ik)).reshape(-1).size)
    if int(values.shape[1]) != ng:
        raise ValueError(f"kb box_uniform act 的 batch 列数 {values.shape[1]} != 第 {ik} 个 k 的行数 {ng}")
    psi_boxes = _psi_boxes(session, getattr(session, "_impl", session), int(ik), values, descriptor)
    weights = session.box_grid_weights()  # type: ignore[attr-defined]
    becp, projectors = _kb_becp_uniform(session, int(ik), psi_boxes, descriptor, boxes, weights)
    blocks, offsets = kb_c_block_layout(session)
    result = np.asarray(
        hpsi_kb_blocks(
            values,
            projectors,
            blocks,
            offsets,
            float(session.volume),  # type: ignore[attr-defined]
            becp_input=becp,
        ),
        dtype=np.complex128,
    )
    return result[0] if single else result


def kb_box_spherical(
    session: object,
    ik: int,
    batch: NDArray[np.complex128],
    grid_shape: tuple[int, int, int],
    npt: int,
    sphere_index: NDArray[np.int32],
) -> NDArray[np.complex128]:
    """``kb`` 的 ``box_spherical`` act：球格点 stencil 上盒 + B2a β·Y 球表 + W1 多行求积 → becp
    → ``hpsi_kb_blocks``。

    threads 轨（wave-22/B5a-sph 重建）：``require_boxes``（B1 指纹）→ ``require_box_cache``（S1/S2
    就绪 + 盒几何指纹）→ ``spherical_grid_descriptor``（球格点未 setup 指路 ``allocate_boxes``）→
    ψ 上球格点（s=1 消费 ``ensure_psinkr`` 惰性块 + B4 球格点 stencil 稀疏乘；显式 ψ / s≥2 走 B4
    ``_grid_field`` + 同一稀疏乘）→ W1 ``integrate_boxes`` 多行档（f = S2 β·Y 球表行、g = 球格点
    ψ、权重 = 球格点权重视图）→ becp（KB 列序）→ ``hpsi_kb_blocks(becp_input=…)``（C·becp 与
    P·x/Ω 一字不改）。act 期零样条构造/零几何解码/零 stencil 重建（计量门）。

    MPI 轨（ADR-0063 D1/D2）：一条 ``OP_BOX_KB_SPHERICAL`` RPC（batch 系数 + ``species_index``）
    → server 侧核（数值段归 B6 重建），回复叶子结果 ``(nband, ng_w)``。

    GPU 轨（wave-25/G6c）：委托 :mod:`adm.session._gpu.box_kb_act` 的 device act（G4 device 场 →
    G7 ``upload_points`` 上球格点 → G7 ``integrate_boxes``（G2 球表 device view、band-chunk）→
    ``kb_flat_index`` gather 装配 becp → ``hamiltonian_gpu.hpsi_kb(becp_input=…)``；``kb_p``
    device 直取）；叶子返 host 与 MPI wire 同形（compose 合同不动）。
    """
    _require_stage_a(session, ik, "kb", "box_spherical", "strategy='reciprocal'")
    owner = _mpi_owner(session)
    if owner is not None:
        from adm.rpc import ops  # noqa: PLC0415

        from ._boxes import require_boxes, spherical_grid_descriptor  # noqa: PLC0415

        require_boxes(session)
        spherical_grid_descriptor(session)  # 客户端边界：球格点未 setup 显式报错指路 allocate_boxes
        operand = _rpc_operand(owner, ik, batch)
        return _box_rpc(
            owner,
            ops.OP_BOX_KB_SPHERICAL,
            [int(ik), operand, _species_index(session)],
            _batch_shape(owner, ik, batch, sphere_index),
        )
    if _gpu_track(session):
        from ._gpu.box_kb_act import kb_box_spherical as gpu_kb_spherical  # noqa: PLC0415

        return gpu_kb_spherical(session, int(ik), batch, sphere_index)
    from adm.scf.hamiltonian import hpsi_kb_blocks  # noqa: PLC0415

    from ._box_cache import require_box_cache  # noqa: PLC0415
    from ._boxes import require_boxes, spherical_grid_descriptor  # noqa: PLC0415
    from ._kb_blocks import kb_c_block_layout  # noqa: PLC0415

    require_boxes(session)
    descriptor = require_box_cache(session)
    spherical_grid_descriptor(session)  # 球格点未 setup ⇒ 显式报错指路 allocate_boxes
    values, single = _normalize_batch(batch)
    ng = int(wave_rows(session, int(ik)).reshape(-1).size)
    if int(values.shape[1]) != ng:
        raise ValueError(f"kb box_spherical act 的 batch 列数 {values.shape[1]} != 第 {ik} 个 k 的行数 {ng}")
    psi_points = _psi_spherical(session, getattr(session, "_impl", session), int(ik), values, descriptor)
    weights = session.box_spherical_weights()  # type: ignore[attr-defined]
    becp, projectors = _kb_becp_spherical(session, int(ik), psi_points, descriptor, weights)
    blocks, offsets = kb_c_block_layout(session)
    result = np.asarray(
        hpsi_kb_blocks(
            values,
            projectors,
            blocks,
            offsets,
            float(session.volume),  # type: ignore[attr-defined]
            becp_input=becp,
        ),
        dtype=np.complex128,
    )
    return result[0] if single else result
