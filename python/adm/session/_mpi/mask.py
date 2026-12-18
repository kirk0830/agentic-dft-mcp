"""mask 径向表的 MPI 下行（wave-18/B1，ADR-0058 D1 Layer 1）。

Wang mask 径向表（`build_mask` 的产物）在 setup 期一次性下行到计算服务器并**驻留**，供
后续阶段 C 的 C++ 小盒核消费。协议面**无独立 push op**：

- 生命周期步 ``OP_PREPARE_MASK_RADIAL``（0x0130）：按物种分配驻留槽位（``mask_sizes`` 逐物种
  定尺，与 ``OP_PREPARE_PWPROJ`` 同构）；
- 内容下行走通用数据平面 ``OP_PUSH_FIELD`` + ``FIELD_MASK_RADIAL``（0x0030，物种索引槽
  ``kappa``；各 rank 同值 ⇒ replicated 分段）。

与 threads 轨的关系：threads 轨的 mask 表留在 Python（阶段 A 串行参考），本模块只服务 MPI
轨（``MpiSession``）；``session`` 实参可传 facade ``adm.session.Session`` 或 ``MpiSession``。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from adm.rpc import ops

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

#: 该场的 dtype（与 ``_mpi.fields.FIELDS["mask_radial"]`` 的 ``FieldSpec`` 逐项一致：
#: ``FieldSpec(ops.FIELD_MASK_RADIAL, REPLICATED, np.float64, SPECIES)``——物种索引槽 ``kappa``）。
_MASK_DTYPE = np.float64


def _impl_of(session: object) -> object:
    """取 ``MpiSession`` 实现对象（facade ``Session`` 持 ``_impl``）；threads/GPU 轨明确拒绝。"""
    impl = getattr(session, "_impl", session)
    if not hasattr(impl, "_open"):
        raise NotImplementedError(
            "mask 径向表下行只服务 MPI 轨（threads 轨 mask 表留 Python；GPU 轨未接）"
        )
    return impl


def prepare_mask_radial(session: object, n_species: int, mask_sizes: Sequence[int]) -> None:
    """分配 mask 径向表驻留槽位（``OP_PREPARE_MASK_RADIAL``，逐物种定尺）。

    Args:
        session: MPI 轨会话（``Session(backend="mpi")`` 或 ``MpiSession``）。
        n_species: 物种槽位数（须与 ``mask_sizes`` 等长且 ≥ 1）。
        mask_sizes: 逐物种 mask 径向表长度（元素数，≥ 1）。

    前置（server 守卫）：``setup`` 之后（槽位定尺不依赖其它备料）。失败以
    ``RpcStatusError`` 抛（可恢复：连接与驻留态存活）。
    """
    impl = _impl_of(session)
    sizes = [int(size) for size in mask_sizes]
    if int(n_species) < 1:
        raise ValueError(f"prepare_mask_radial: n_species 至少为 1（收到 {n_species}）")
    if len(sizes) != int(n_species):
        raise ValueError(
            f"prepare_mask_radial: mask_sizes 长度 {len(sizes)} != n_species {int(n_species)}"
        )
    if any(size < 1 for size in sizes):
        raise ValueError(f"prepare_mask_radial: 每个物种的 mask 表长度须 ≥ 1（收到 {sizes}）")
    mesh = [np.array([size], dtype=np.int32) for size in sizes]
    impl._open(ops.OP_PREPARE_MASK_RADIAL, [int(n_species), mesh])  # type: ignore[attr-defined]


def push_mask_radial(
    session: object, kappa: int, mask_table: NDArray[np.float64]
) -> NDArray[np.float64]:
    """下行物种 ``kappa`` 的 mask 径向表（``OP_PUSH_FIELD`` + ``FIELD_MASK_RADIAL``）。

    Args:
        session: MPI 轨会话。
        kappa: 物种序号（``0 ≤ kappa < prepare_mask_radial`` 的 ``n_species``）。
        mask_table: ``(mask_sizes[kappa],)`` float64（一维原地展平；长度不符由 server 校验并
            以可恢复 ``0x0101`` 拒绝）。

    Returns:
        本次下发的 float64 数组（与其它 ``push_X`` 写点同口径）。
    """
    impl = _impl_of(session)
    values = np.ascontiguousarray(np.asarray(mask_table, dtype=_MASK_DTYPE).reshape(-1))
    return np.asarray(
        impl._write("mask_radial", int(kappa), values), dtype=np.float64  # type: ignore[attr-defined]
    )


def radial(session: object, kappa: int = 0) -> NDArray[np.float64]:
    """读回物种 ``kappa`` 的 mask 径向表驻留快照（``FETCH_FIELD`` + replicated 归并）。"""
    impl = _impl_of(session)
    return np.asarray(impl.mask_radial(int(kappa)), dtype=np.float64)  # type: ignore[attr-defined]
