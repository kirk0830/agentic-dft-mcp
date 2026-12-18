"""原子小盒 ↔ 实空间 slab 的 MPI 通信计划与 RPC 包装（wave-18/B1，ADR-0058 阶段 B）。

**分层（ADR-0056）**：本模块只做**纯 Python 计划构建**（无通信）；实际 slab ↔ 小盒数据交换
由 C++ free function（``adm/parallel/box_exchange.h``，内部只用 ``comm_ops.h`` 的 ``alltoallv``
+ T005 密度划分）经两个 RPC op（``OP_EXCHANGE_SLAB_TO_BOX`` 0x0230 /
``OP_EXCHANGE_BOX_TO_SLAB`` 0x0231）完成——
**禁在 Python 侧做 Alltoallv**。

**布局约定**（与 density 实空间 slab 同口径）：

- 串行（density）实空间缓冲：z 外层、平面内 **x 最快**（``flat = z·nx·ny + iy·nx + ix``）；
  rank 序拼接的 z-slab（rank r 持 z 层 ``[plane_start[r], +nplane[r])``）即全局串行缓冲；
  本 rank slab 长 = ``nplane_local · ns_total``（density 划分的 ``ns_total = nx·ny``）。
- 小盒点是**全局 C-order 展平下标**（`AtomBox.grid_indices`，z 最快）：
  ``(ix·ny + iy)·nz + iz``；记 ``iz = idx % nz``、``rest = idx // nz = ix·ny + iy``
  ⇒ ``iy = rest % ny``、``ix = rest // ny`` ⇒ 平面内密度偏移 ``iy·nx + ix``。
  （因此 ``mesh_shape`` 是计划构建的**必需入参**：T005 划分只带 ``nz`` 与 ``ns_total = nx·ny``，
  无法反解 ``nx/ny``；见 :func:`build_box_communication_plan` 的 Args。）
- 小盒点拼接序（全局点序）= box 升序 → 盒内 ``grid_indices`` 序；``box_offsets`` 给出每盒起止。

**交换语义**（见 C++ header 的同名注释）：正向每个 rank 取回**全部盒**的拼接值；反向**累加
语义**（``+=``），每点在反向只由唯一一个 rank 负责回送（责任 rank = 全局点序 ``p % n_ranks``），
重叠盒共享同一 slab 偏移自然累加。

**计划构造**（rank 视角）：全局两张表（``point_owner`` / ``point_offset``）与 ``box_offsets``
是 rank 无关的；``send_counts`` / ``recv_counts`` 与位移是本 rank 的**正向**（slab→box）计数：
``recv_counts[s]`` = source rank ``s`` 持有的小盒点数（全局量），``send_counts[t]`` = 本 rank
持有的小盒点数（每个 target 都要全部盒 ⇒ 逐 target 相同）。两方向的位移都是前缀和。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from adm.rpc import ops

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from numpy.typing import NDArray


@dataclass(frozen=True, eq=False)
class BoxCommunicationPlan:
    """slab ↔ 小盒通信计划（纯数据；ADR-0058 D4 阶段 B）。

    Attributes:
        box_to_sources: ``box_index -> 有序 source rank 表``（持有该盒所需 slab 数据的 rank）。
        send_counts: ``(n_ranks,)`` int64，**正向**（slab→box）本 rank 发给各 rank 的点数。
        send_displacements: ``(n_ranks,)`` int64，正向发送位移（前缀和）。
        recv_counts: ``(n_ranks,)`` int64，正向本 rank 从各 source rank 接收的点数。
        recv_displacements: ``(n_ranks,)`` int64，正向接收位移（前缀和）。
        point_owner: ``(npoint,)`` int32，每点的 slab owner rank（rank 无关全局表）。
        point_offset: ``(npoint,)`` int64，每点在 owner slab 内的局部偏移（rank 无关全局表）。
        box_offsets: ``(nbox + 1,)`` int64，每盒在拼接小盒缓冲中的起止偏移。
        rank: 构建本视角的 rank；``n_ranks``: 池内 rank 数。
    """

    box_to_sources: dict[int, list[int]]
    send_counts: NDArray[np.int64]
    send_displacements: NDArray[np.int64]
    recv_counts: NDArray[np.int64]
    recv_displacements: NDArray[np.int64]
    point_owner: NDArray[np.int32]
    point_offset: NDArray[np.int64]
    box_offsets: NDArray[np.int64]
    rank: int
    n_ranks: int


def _prefix(values: NDArray[np.int64]) -> NDArray[np.int64]:
    """排他前缀和（位移表）：``[0, c0, c0+c1, …]``，与计数同长。"""
    counts = np.asarray(values, dtype=np.int64).reshape(-1)
    starts = np.zeros(counts.size, dtype=np.int64)
    if counts.size > 1:
        starts[1:] = np.cumsum(counts)[:-1]
    return starts


def _density_tables(
    slab_partition: object, mesh_shape: tuple[int, int, int]
) -> tuple[int, NDArray[np.int64], NDArray[np.int64]]:
    """``(npt_plane, nplane_per_rank, plane_start)``：T005 密度划分表 + 网格形状交叉校验。"""
    nx, ny, nz = (int(axis) for axis in mesh_shape)
    npt_plane = nx * ny
    if int(slab_partition.ns_total) != npt_plane:
        raise ValueError(
            f"slab_partition.ns_total {int(slab_partition.ns_total)} 与网格平面点数 nx·ny {npt_plane} "
            "不符（须给密度（fullmesh）划分）"
        )
    nplane = np.asarray(slab_partition.nplane_per_rank, dtype=np.int64).reshape(-1)
    plane_start = np.asarray(slab_partition.plane_start, dtype=np.int64).reshape(-1)
    if nplane.size != int(slab_partition.nrank) or plane_start.size != nplane.size:
        raise ValueError(
            f"nplane_per_rank/plane_start 项数 {nplane.size}/{plane_start.size} 与划分的 "
            f"nrank {int(slab_partition.nrank)} 不符"
        )
    if int(nplane.sum()) != nz:
        raise ValueError(f"划分的 z 层总数 {int(nplane.sum())} 与网格 nz {nz} 不符")
    return npt_plane, nplane, plane_start


def _owner_and_offset(
    grid_indices: NDArray[np.integer],
    nplane: NDArray[np.int64],
    plane_start: NDArray[np.int64],
    mesh_shape: tuple[int, int, int],
) -> tuple[NDArray[np.int32], NDArray[np.int64]]:
    """小盒点（全局 C-order 下标）→ ``(slab owner rank, owner slab 内局部偏移)``。"""
    nx, ny, nz = (int(axis) for axis in mesh_shape)
    flat = np.asarray(grid_indices, dtype=np.int64).reshape(-1)
    iz = flat % nz
    rest = flat // nz  # ix·ny + iy
    inplane = (rest % ny) * nx + rest // ny
    owner = np.searchsorted(plane_start, iz, side="right") - 1
    local_plane = iz - plane_start[owner]
    if np.any(owner < 0) or np.any(local_plane >= nplane[owner]):
        raise ValueError("小盒点落出 slab 划分（plane_start/nplane 与网格不自洽）")
    return owner.astype(np.int32), (local_plane * (nx * ny) + inplane).astype(np.int64)


def build_box_communication_plan(
    boxes: Sequence[object],
    slab_partition: object,
    rank: int,
    n_ranks: int,
    mesh_shape: tuple[int, int, int],
) -> BoxCommunicationPlan:
    """构建 slab ↔ 小盒通信计划（纯数据，**不做通信**；每个 rank 独立调用同一算式）。

    Args:
        boxes: ``AtomBox`` 列表（``adm.scf.atom_box``；用 ``grid_indices`` 与顺序）。
        slab_partition: T005 密度划分（``adm.parallel.FftGridRankPartition``；用
            ``nplane_per_rank`` / ``plane_start`` / ``ns_total`` / ``nrank``）。
        rank: 本视角 rank（0 ≤ rank < n_ranks）。
        n_ranks: 池内 rank 数（须等于 ``slab_partition.nrank``）。
        mesh_shape: 全局网格形状 ``(nx, ny, nz)``。**必需**：小盒点是 C-order 展平下标
            （z 最快），而密度 slab 平面内 x 最快；两套线性化互换需 ``nx``/``ny``（T005 划分只带
            ``nz`` 与 ``ns_total = nx·ny``，无法反解）。

    Returns:
        :class:`BoxCommunicationPlan`（全局表 + 本 rank 视角的正向计数/位移）。

    Raises:
        ValueError: 网格形状/划分不自洽、``rank``/``n_ranks`` 非法或小盒点落出 slab 划分。
    """
    nranks = int(n_ranks)
    slot = int(rank)
    if nranks < 1 or not 0 <= slot < nranks:
        raise ValueError(f"rank/n_ranks 非法：rank={rank}，n_ranks={n_ranks}")
    if int(slab_partition.nrank) != nranks:
        raise ValueError(
            f"n_ranks {nranks} 与 slab_partition.nrank {int(slab_partition.nrank)} 不符"
        )
    shape = tuple(int(axis) for axis in mesh_shape)
    _npt_plane, nplane, plane_start = _density_tables(slab_partition, shape)  # type: ignore[arg-type]
    sizes = [int(np.asarray(box.grid_indices).size) for box in boxes]  # type: ignore[attr-defined]
    box_offsets = np.concatenate([np.zeros(1, dtype=np.int64), np.cumsum(sizes)]).astype(np.int64)
    npoint = int(box_offsets[-1])
    point_owner = np.empty(npoint, dtype=np.int32)
    point_offset = np.empty(npoint, dtype=np.int64)
    box_to_sources: dict[int, list[int]] = {}
    for index, box in enumerate(boxes):
        owners, offsets = _owner_and_offset(
            box.grid_indices, nplane, plane_start, shape  # type: ignore[attr-defined]
        )
        start = int(box_offsets[index])
        stop = int(box_offsets[index + 1])
        point_owner[start:stop] = owners
        point_offset[start:stop] = offsets
        box_to_sources[index] = sorted({int(value) for value in owners})
    owned = np.bincount(point_owner, minlength=nranks).astype(np.int64)
    recv_counts = owned
    send_counts = np.full(nranks, int(owned[slot]), dtype=np.int64)
    return BoxCommunicationPlan(
        box_to_sources=box_to_sources,
        send_counts=send_counts,
        send_displacements=_prefix(send_counts),
        recv_counts=recv_counts,
        recv_displacements=_prefix(recv_counts),
        point_owner=point_owner,
        point_offset=point_offset,
        box_offsets=box_offsets,
        rank=slot,
        n_ranks=nranks,
    )


def _mpi_impl(session: object) -> object:
    """取 ``MpiSession`` 实现对象；threads 轨没有 RPC 面 ⇒ 明确拒绝。"""
    impl = getattr(session, "_impl", session)
    if not hasattr(impl, "_open"):
        raise NotImplementedError(
            "slab ↔ 小盒交换只服务 MPI 轨（threads 轨走阶段 A 串行参考；禁在 Python 侧做 Alltoallv）"
        )
    return impl


def _plan_tables(plan: BoxCommunicationPlan, nbox: int) -> tuple[object, object, object]:
    """计划三张全局表（连续 dtype 定死：box_offsets/point_offset int64，point_owner int32）。"""
    box_offsets = np.ascontiguousarray(plan.box_offsets, dtype=np.int64).reshape(-1)
    if box_offsets.size != nbox + 1:
        raise ValueError(
            f"plan.box_offsets 长度 {box_offsets.size} 与盒子数 {nbox} 不符（须 nbox + 1）"
        )
    point_owner = np.ascontiguousarray(plan.point_owner, dtype=np.int32).reshape(-1)
    point_offset = np.ascontiguousarray(plan.point_offset, dtype=np.int64).reshape(-1)
    if point_owner.size != int(box_offsets[-1]) or point_offset.size != point_owner.size:
        raise ValueError(
            f"计划点数不自洽：box_offsets[-1]={int(box_offsets[-1])}、"
            f"point_owner {point_owner.size}、point_offset {point_offset.size}"
        )
    return box_offsets, point_owner, point_offset


def exchange_slab_to_box(
    session: object,
    plan: BoxCommunicationPlan,
    wfn_slab: NDArray[np.complex128],
    boxes: Sequence[object],
) -> dict[int, NDArray[np.complex128]]:
    """从 slab owner 取数据到小盒（正向，经 C++ RPC ``OP_EXCHANGE_SLAB_TO_BOX``）。

    Args:
        session: MPI 轨会话（``Session(backend="mpi")`` 或 ``MpiSession``）。
        plan: :func:`build_box_communication_plan` 的产物（全局表随请求下行）。
        wfn_slab: ``(npt,)`` complex128 全局实空间场（**density 布局**：z 外层、平面内 x 最快；
            ``FETCH_FIELD`` 的 slab 归并口径）。逐 rank 分段由服务端 ``scatterv`` 完成。
        boxes: 小盒列表（长度须等于 ``box_offsets`` 的盒数；用于形状校验）。

    Returns:
        ``{box_index: (npts,) complex128}``：**全部盒**在各自格点上的值（每个 rank 都得到全盒）。
    """
    impl = _mpi_impl(session)
    box_offsets, point_owner, point_offset = _plan_tables(plan, len(boxes))
    slab = np.ascontiguousarray(np.asarray(wfn_slab, dtype=np.complex128).reshape(-1))
    _status, reply = impl._open(  # type: ignore[attr-defined]
        ops.OP_EXCHANGE_SLAB_TO_BOX, [box_offsets, point_owner, point_offset, slab]
    )
    items = reply[0]
    if len(items) != len(boxes):
        raise ValueError(
            f"OP_EXCHANGE_SLAB_TO_BOX 回复逐盒项数 {len(items)} 与盒子数 {len(boxes)} 不符"
        )
    result: dict[int, NDArray[np.complex128]] = {}
    for index, item in enumerate(items):
        values = np.asarray(item, dtype=np.complex128).reshape(-1)
        want = int(box_offsets[index + 1] - box_offsets[index])
        if values.size != want:
            raise ValueError(
                f"OP_EXCHANGE_SLAB_TO_BOX 回复第 {index} 盒长度 {values.size} 与计划 {want} 不符"
            )
        result[index] = values
    return result


def exchange_box_to_slab(
    session: object,
    plan: BoxCommunicationPlan,
    box_fields: Mapping[int, NDArray[np.complex128]],
    boxes: Sequence[object],
    slab_shape: tuple[int, int, int],
) -> NDArray[np.complex128]:
    """从小盒写回 slab owner（反向，**累加语义** ``+=``，经 C++ RPC ``OP_EXCHANGE_BOX_TO_SLAB``）。

    Args:
        session: MPI 轨会话。
        plan: :func:`build_box_communication_plan` 的产物。
        box_fields: ``{box_index: (npts,) complex128}``，逐盒场值（须覆盖全部盒）。
        boxes: 小盒列表（长度须等于 ``box_offsets`` 的盒数）。
        slab_shape: 全局网格形状 ``(nx, ny, nz)``（校验回复全局 slab 元素数 = nx·ny·nz）。

    Returns:
        ``(npt,)`` complex128：**全局 slab**（density 布局 = rank 序 z-slab 拼接；每盒贡献按
        其格点累加，重叠盒的共享格点相加）。
    """
    impl = _mpi_impl(session)
    expected = len(boxes)
    box_offsets, point_owner, point_offset = _plan_tables(plan, expected)
    keys = {int(key) for key in box_fields}
    if keys != set(range(expected)):
        raise ValueError(
            f"box_fields 的盒号集合 {sorted(keys)} 须恰为 0..{expected - 1}（缺/多盒均拒绝）"
        )
    items: list[NDArray[np.complex128]] = []
    for index in range(expected):
        values = np.ascontiguousarray(
            np.asarray(box_fields[index], dtype=np.complex128).reshape(-1)
        )
        want = int(box_offsets[index + 1] - box_offsets[index])
        if values.size != want:
            raise ValueError(
                f"box_fields[{index}] 长度 {values.size} 与计划 {want} 不符"
            )
        items.append(values)
    _status, reply = impl._open(  # type: ignore[attr-defined]
        ops.OP_EXCHANGE_BOX_TO_SLAB, [box_offsets, point_owner, point_offset, items]
    )
    slab = np.asarray(reply[0], dtype=np.complex128).reshape(-1)
    total = int(np.prod([int(axis) for axis in slab_shape]))
    if slab.size != total:
        raise ValueError(f"OP_EXCHANGE_BOX_TO_SLAB 回复 slab 长度 {slab.size} 与网格点数 {total} 不符")
    return slab
