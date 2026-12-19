"""小盒策略（``box_uniform`` / ``box_spherical``）与 ``vloc_sr`` / ``vloc_lr`` 的 act 骨架（wave-21/E4）。

**为什么单独一个模块**：:mod:`adm.session._expression_kinds` 已贴 ADR-0028 的 500 代码行硬门，
新 kind/策略的**数值 act 实现**放这里（注册表只引用函数，不承载实现）。

**〔wave-22/B5-del（ADR-0064 D6.5，机制 G 两段式第一段）〕**：四个叶子 act 的**旧数据流数值段
已删**（每 act 全局 FFT + 盒掩码切片重组 / 委托旧 threads 轨小盒 KB 数值实现）；
按设计 §5.2 粒度**保留** RPC 骨架与守卫（阶段 A 边界 ``_require_stage_a``、``require_boxes`` /
``spherical_grid_descriptor`` 守卫、MPI 轨 ``OP_BOX_*`` 单调用形态与回复形状校验）。threads 轨
四个分支现显式 ``NotImplementedError`` 指路 B5-impl 重建（诚实删除态，禁静默假成功——B5-impl
建新数据流：setup 缓存表 + 上盒原语 + ``accumulate_boxes_to_grid``；server 侧数值段归 B6）。

**阶段 A 边界**（ADR-0062 K3；分支闭合，每支显式拒绝）：小盒路线限**正交胞 + Γ 点**
（``nk == 1`` 且 ``ik == 0``）。非 Γ 点或非正交胞 ⇒ ``ValueError`` 并指路非小盒路线
（``kb`` 的 ``strategy='reciprocal'`` / ``kind='vloc'`` 的倒空间 canonical）；GPU 轨由策略
``tracks`` 支持集在 add 边界显式拒绝（禁静默降级）。

**分轨路由（wave-21/W5，ADR-0063 D1/D2）**：四个叶子 act 在 **MPI 轨走 server 侧 RPC 核**
（一条 ``OP_BOX_*`` 请求，``_mpi_owner`` 判据 = 实现对象持 RPC ``_open``）：请求只带 batch
系数（ψ 规模合法小搬运，``_wave_operand`` 既有形态）与 ``species_index``（O(natom) int32），
回复 = 叶子结果（``(nband, ng_w)`` 或 ``(npt,)``）。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

__all__ = ["kb_box_spherical", "kb_box_uniform", "vloc_lr_reciprocal", "vloc_sr_box"]


def _mpi_owner(session: object) -> object | None:
    """MPI 轨实现对象（持 ``_open`` RPC 入口）；threads / gpu 轨返回 ``None``（本地参考路径）。"""
    owner = getattr(session, "_impl", session)
    return owner if callable(getattr(owner, "_open", None)) else None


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
    """``vloc_sr`` 的 ``box_uniform`` act：``V_sr(r)·ψ(r)`` 的盒实空间乘 → FFT → 球内。

    MPI 轨（ADR-0063 D1/D2）：一条 ``OP_BOX_VLOC_SR`` RPC → server 侧核（几何/vloc_g/通信计划
    驻留直读；act 期零几何 fetch），回复 ``(nband, ng_w)``。threads 轨数值段已按 B5-del 删除
    （旧「全局 FFT + 盒掩码切片重组」数据流），分支显式 ``NotImplementedError`` 指路 B5-impl。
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
    require_boxes(session)
    raise NotImplementedError("threads box act 数值段已删，B5-impl 待重建")


def vloc_lr_reciprocal(
    session: object,
    ik: int,
    batch: NDArray[np.complex128],
    grid_shape: tuple[int, int, int],
    npt: int,
    sphere_index: NDArray[np.int32],
) -> NDArray[np.complex128]:
    """``vloc_lr`` 的 ``reciprocal`` act：势组 G 空间系数 ``V_lr(G)``（单次 FFT 往返由组 combine 做）。

    MPI 轨（ADR-0063 D1/D2）：一条 ``OP_BOX_VLOC_LR`` RPC → server 侧核（消费驻留 ``vloc_g``/
    ``box_grid_mask``/通信计划；act 期零几何 fetch），回复 ``(npt,)`` 复数组 ``V_lr(G)``（与既有
    自定义 vloc 路径搬运同量级的结果数据）。返回 C-order 全网格 G 空间系数，交势组
    ``_combine_summed`` 与 ``vh``/``vxc`` 左结合求和后单次 ``hpsi_potential`` 往返（组语义）。
    threads 轨数值段已按 B5-del 删除，分支显式 ``NotImplementedError`` 指路 B5-impl（新的
    ``vloc_lr_g`` 驻留表路径）。
    """
    from ._boxes import require_boxes  # noqa: PLC0415

    _require_stage_a(session, ik, "vloc_lr", "reciprocal", "kind='vloc'（纯倒空间 vloc）")
    owner = _mpi_owner(session)
    if owner is not None:
        from adm.rpc import ops  # noqa: PLC0415

        require_boxes(session)
        return _box_rpc(owner, ops.OP_BOX_VLOC_LR, [int(ik)], (int(npt),))
    require_boxes(session)
    raise NotImplementedError("threads box act 数值段已删，B5-impl 待重建")


def kb_box_uniform(
    session: object,
    ik: int,
    batch: NDArray[np.complex128],
    grid_shape: tuple[int, int, int],
    npt: int,
    sphere_index: NDArray[np.int32],
) -> NDArray[np.complex128]:
    """``kb`` 的 ``box_uniform`` act（threads 轨旧小盒 KB 数值实现随 B5-del 删除）。

    MPI 轨（ADR-0063 D1/D2）：一条 ``OP_BOX_KB_UNIFORM`` RPC（请求带 batch 系数 + O(natom)
    ``species_index``）→ server 侧核，回复叶子结果 ``(nband, ng_w)``。threads 轨数值段已删，
    分支显式 ``NotImplementedError`` 指路 B5-impl。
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
    from ._boxes import require_boxes  # noqa: PLC0415

    require_boxes(session)
    raise NotImplementedError("threads box act 数值段已删，B5-impl 待重建")


def kb_box_spherical(
    session: object,
    ik: int,
    batch: NDArray[np.complex128],
    grid_shape: tuple[int, int, int],
    npt: int,
    sphere_index: NDArray[np.int32],
) -> NDArray[np.complex128]:
    """``kb`` 的 ``box_spherical`` act（threads 轨旧小盒 KB 数值实现随 B5-del 删除）。

    MPI 轨（ADR-0063 D1/D2）：一条 ``OP_BOX_KB_SPHERICAL`` RPC（batch 系数 + ``species_index``）
    → server 侧核（球格点两表/计划驻留直读；未 setup 客户端先显式报错），回复 ``(nband, ng_w)``。
    threads 轨数值段已删，分支显式 ``NotImplementedError`` 指路 B5-impl。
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
    from ._boxes import require_boxes, spherical_grid_descriptor  # noqa: PLC0415

    require_boxes(session)
    spherical_grid_descriptor(session)  # 客户端边界：球格点未 setup 显式报错指路 allocate_boxes
    raise NotImplementedError("threads box act 数值段已删，B5-impl 待重建")
