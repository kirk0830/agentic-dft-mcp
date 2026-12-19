"""盒→rank 划分计划驻留面（wave-22/B6a-1a，ADR-0064 D6.5）：Python 单一实现构建器 + 描述符守卫。

**一句话**：``init_box_rank_plan`` 在 setup 链里**一次**构建盒→rank 划分（``owned_range`` 语义：
各 rank 连续区间、无重叠无遗漏）与盒→rank 路由表，并下推驻留槽（threads
``CpuCalculationContext.prepare_box_rank_plan`` / mpi ``OP_PREPARE_BOX_RANK``）；C++ 只消费
（禁第二套计划推导/几何解码），Python 只留**描述符**（nbox / nrank / ranges / route / 指纹 /
构建计数）。positions 或格点声明指纹变更 ⇒ 消费入口显式 ``RuntimeError`` 指路重新 setup；
同值不重建；clean / 重 setup / 重 ``allocate_boxes`` 作废（沿 B1/B2a 就绪位模式）。

**数据面（ADR-0056 §9）**：

- 目的与分类：默认路径 + setup 一次性下推既定例外（§3.1）；发起者 = setup 链
  （``allocate_boxes`` 之后）。agent 经 ``inspect_field`` 读两场（合法显式数据访问）。
- 数据与所有权：两场均为 O(nrank + nbox) 小表，唯一 owner = 驻留侧（threads Buffer / mpi
  server 槽）；f64 精确保存整数语义（< 2^53）。
- 搬运合同：setup 一次 host→驻留；act / 缓存读零计划搬运，禁 act 期重建或第二套推导。
- 访问与寿命：threads 零拷驻留视图 / mpi FETCH 归并快照；指纹不符显式报错；
  clean/重 setup/重备几何由就绪位（C++ ``box_rank_ready`` / wire ``READY_BOX_RANK``）作废。
- 复用与取代：消费 B1 盒几何槽（``require_boxes`` 的 positions/格点声明指纹）与既有
  ``owned_range`` 连续均衡切段语义（C++ ``box_quadrature.cpp`` 同式）；旧盒通信计划字段/
  就绪位已随 B5-del 退役，本卡另立新 id 不复用（墓碑注见 ``ops.h``/``ops.py``）。

**类型审问结论（ADR-0010）**：不新建数据/容器/资源类型本体——描述符为 plain dict；``BoxRankOps``
是无状态 1:1 委托 mixin；C++ 侧复用既有 ``Buffer``/``CpuCalculationContext``。
"""

from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray

__all__ = [
    "BoxRankOps",
    "box_rank_descriptor",
    "build_box_partition",
    "init_box_rank_plan",
    "require_box_rank_plan",
]

#: 会话实现对象上的描述符槽名（Python 小元数据；两表在驻留侧）。
_DESCRIPTOR_ATTR = "_box_rank_descriptor"


def _owner(session: object) -> object:
    """取 backend 实现对象（facade → ``_impl``；实现对象原样返回）。"""
    return getattr(session, "_impl", session)


def _track(owner: object) -> str:
    return str(getattr(owner, "backend", ""))


def _unsupported_gpu() -> NotImplementedError:
    return NotImplementedError(
        "GPU 轨盒→rank 划分计划 declare-unsupported（ADR-0062 K3 / ADR-0060 D11：CuPy 后置）："
        "init_box_rank_plan 与 box_rank_* 访问器只服务 threads / mpi 轨"
    )


def build_box_partition(nbox: int, nrank: int) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """唯一 Python 划分构建器：盒→rank ``owned_range`` 划分 + 盒→rank 路由表。

    语义与既有 C++ ``owned_range``（``src/pw/box_quadrature.cpp``）逐式相同：连续均衡切段，
    rank ``0..rem-1`` 各多一个盒，``nbox < nrank`` 时后面的 rank 为空区间。
    返回 ``(owned_ranges (nrank, 2) int64 [begin, stop), route (nbox,) int64)``；
    契约：区间首尾相接覆盖 ``[0, nbox)``（无重叠无遗漏），route[b] = 含 b 的 rank。
    """
    if (
        isinstance(nbox, bool)
        or not isinstance(nbox, (int, np.integer))
        or int(nbox) < 1
    ):
        raise ValueError(f"nbox 须为正整数，收到 {nbox!r}")
    if (
        isinstance(nrank, bool)
        or not isinstance(nrank, (int, np.integer))
        or int(nrank) < 1
    ):
        raise ValueError(f"nrank 须为正整数，收到 {nrank!r}")
    box_count = int(nbox)
    rank_count = int(nrank)
    base = box_count // rank_count
    remainder = box_count % rank_count
    ranges = np.zeros((rank_count, 2), dtype=np.int64)
    route = np.zeros(box_count, dtype=np.int64)
    for rank in range(rank_count):
        begin = rank * base + min(rank, remainder)
        stop = begin + base + (1 if rank < remainder else 0)
        ranges[rank, 0] = begin
        ranges[rank, 1] = stop
        route[begin:stop] = rank
    return ranges, route


def _nrank(owner: object) -> int:
    """当前轨的 rank 数（threads = 单进程 P=1；mpi = 连接协商的 ``n_ranks``）。"""
    track = _track(owner)
    if track == "threads":
        return 1
    if track == "mpi":
        ranks = int(getattr(owner, "n_ranks", 1))
        if ranks < 1:
            raise RuntimeError(f"mpi 轨 n_ranks 非法（{ranks}）")
        return ranks
    raise NotImplementedError(f"盒→rank 划分计划不支持的 backend {track!r}（只 threads / mpi）")


def _box_rank_ready(owner: object) -> bool:
    """计划槽就绪探测（threads = C++ context 就绪位；mpi = wire ``READY_BOX_RANK``）。"""
    track = _track(owner)
    if track == "threads":
        context = getattr(owner, "_context", None)
        return bool(getattr(context, "box_rank_ready", False)) if context is not None else False
    if track == "mpi":
        from adm.rpc import ops  # noqa: PLC0415（延迟：仅 mpi 轨需要）

        metadata = getattr(owner, "_metadata", None)
        return bool(metadata().ready_mask & ops.READY_BOX_RANK) if callable(metadata) else False
    return False


def _key_of(fingerprint: str) -> int:
    """sha256 十六进制指纹 → 63 位 key（与 B2a/B2b 指纹 key 同口径；跨轨逐位一致）。"""
    digest = hashlib.sha256(str(fingerprint).encode("ascii")).digest()
    return int.from_bytes(digest[:8], "little") & ((1 << 63) - 1)


def _descriptor_of(
    boxes: object,
    nrank: int,
    ranges: NDArray[np.int64],
    route: NDArray[np.int64],
    positions_key: int,
    declaration_key: int,
    build_count: int,
) -> dict[str, object]:
    return {
        "nbox": int(boxes["nbox"]),  # type: ignore[index]
        "nrank": int(nrank),
        "owned_ranges": [[int(row[0]), int(row[1])] for row in ranges],
        "route": [int(value) for value in route],
        "positions_fingerprint": str(boxes["positions_fingerprint"]),  # type: ignore[index]
        "grid_declaration_fingerprint": str(
            boxes["grid_declaration_fingerprint"]  # type: ignore[index]
        ),
        "positions_key": int(positions_key),
        "declaration_key": int(declaration_key),
        "build_count": int(build_count),
        "fields": {"ranges": "box_rank_ranges", "route": "box_rank_route"},
    }


def init_box_rank_plan(session: object) -> None:
    """setup 期一次构建并驻留盒→rank 划分计划（threads / mpi；gpu 显式拒绝）。

    前置：``setup`` + ``allocate_boxes``（盒几何槽就绪且指纹有效）。同值（指纹 key + nbox +
    nrank 相同且槽就绪）不重建（不重复下推、build_count 不变）；positions / 格点声明指纹变更
    须重新 ``allocate_boxes`` 后重调本函数。
    """
    from ._boxes import require_boxes  # noqa: PLC0415

    owner = _owner(session)
    track = _track(owner)
    if track == "gpu":
        raise _unsupported_gpu()
    if track not in ("threads", "mpi"):
        raise NotImplementedError(f"init_box_rank_plan 不支持的 backend {track!r}（只 threads / mpi）")
    boxes = require_boxes(session)
    nbox = int(boxes["nbox"])
    nrank = _nrank(owner)
    positions_key = _key_of(str(boxes["positions_fingerprint"]))
    declaration_key = _key_of(str(boxes["grid_declaration_fingerprint"]))
    existing = getattr(owner, _DESCRIPTOR_ATTR, None)
    if (
        _box_rank_ready(owner)
        and isinstance(existing, dict)
        and int(existing.get("nbox", -1)) == nbox
        and int(existing.get("nrank", -1)) == nrank
        and int(existing.get("positions_key", -1)) == positions_key
        and int(existing.get("declaration_key", -1)) == declaration_key
    ):
        return
    ranges, route = build_box_partition(nbox, nrank)
    if track == "threads":
        context = getattr(owner, "_context", None)
        if context is None:
            raise RuntimeError("threads 轨会话缺 CpuCalculationContext（未完成构造？）")
        count = int(
            context.prepare_box_rank_plan(
                int(nrank),
                ranges.reshape(-1),
                route,
                int(positions_key),
                int(declaration_key),
            )
        )
    else:
        from adm.rpc import ops  # noqa: PLC0415

        _status, reply = owner._open(  # type: ignore[attr-defined]
            ops.OP_PREPARE_BOX_RANK,
            [
                int(nrank),
                int(nbox),
                int(positions_key),
                int(declaration_key),
                np.ascontiguousarray(ranges, dtype=np.int64).reshape(-1),
                np.ascontiguousarray(route, dtype=np.int64),
            ],
        )
        owner._invalidate()  # type: ignore[attr-defined]  # READY_BOX_RANK 位刷新
        count = int(reply[0])
    descriptor = _descriptor_of(
        boxes, nrank, ranges, route, positions_key, declaration_key, count
    )
    setattr(owner, _DESCRIPTOR_ATTR, descriptor)


def require_box_rank_plan(session: object) -> dict[str, object]:
    """盒→rank 划分计划消费守卫（无布尔 stale 旗标）。

    顺序：B1 ``require_boxes``（positions / 格点声明指纹不符 ⇒ 指路重新 setup/``allocate_boxes``）
    → 就绪位（缺 ⇒ 指路 ``init_box_rank_plan``）→ 描述符指纹与当前盒几何比对（不符 ⇒ 指路重新
    setup/重建；禁静默重建/陈旧计划消费）。
    """
    from ._boxes import require_boxes  # noqa: PLC0415

    owner = _owner(session)
    if _track(owner) == "gpu":
        raise _unsupported_gpu()
    boxes = require_boxes(session)
    stored = getattr(owner, _DESCRIPTOR_ATTR, None)
    if not _box_rank_ready(owner) or not isinstance(stored, dict):
        raise RuntimeError(
            "盒→rank 划分计划未构建：先调 init_box_rank_plan()（setup + allocate_boxes 之后）"
        )
    if (
        stored.get("positions_fingerprint") != boxes["positions_fingerprint"]
        or stored.get("grid_declaration_fingerprint") != boxes["grid_declaration_fingerprint"]
    ):
        raise RuntimeError(
            "盒→rank 划分计划的 positions/格点声明指纹与当前盒几何不符：请重新 setup 后调 "
            "allocate_boxes(...) + init_box_rank_plan()（禁静默重建/陈旧计划消费）"
        )
    if int(stored.get("nbox", -1)) != int(boxes["nbox"]) or int(stored.get("nrank", 0)) != _nrank(
        owner
    ):
        raise RuntimeError(
            "盒→rank 划分计划与当前盒数/rank 数不符：请重新 setup 后调 allocate_boxes(...) + "
            "init_box_rank_plan()（禁静默消费过期计划）"
        )
    return stored


def box_rank_descriptor(session: object) -> dict[str, object]:
    """盒→rank 划分计划描述符副本（nbox/nrank/ranges/route/指纹/构建计数）。"""
    stored = require_box_rank_plan(session)
    copied = dict(stored)
    copied["owned_ranges"] = [list(row) for row in stored["owned_ranges"]]  # type: ignore[arg-type]
    copied["route"] = list(stored["route"])  # type: ignore[arg-type]
    copied["fields"] = dict(stored["fields"])  # type: ignore[arg-type]
    return copied


def _read_rank_field(session: object, field: str) -> NDArray[np.float64]:
    """读一张计划驻留表（threads 零拷视图 / mpi FETCH 归并快照；消费守卫含指纹校验）。"""
    require_box_rank_plan(session)
    owner = _owner(session)
    if _track(owner) == "threads":
        view = getattr(owner._context, field)()  # type: ignore[attr-defined]
        return np.asarray(view, dtype=np.float64).reshape(-1)
    return np.asarray(owner._read(field), dtype=np.float64).reshape(-1)  # type: ignore[attr-defined]


class BoxRankOps:
    """盒→rank 划分计划驻留面的 1:1 委托 mixin（公开入口是 ``Session`` facade；无状态、无 RAII）。"""

    @property
    def box_rank_ready(self) -> bool:
        """盒→rank 划分计划就绪位（``init_box_rank_plan`` 完成且未失效）。"""
        return _box_rank_ready(_owner(self))

    def init_box_rank_plan(self) -> None:
        """setup 期一次构建并驻留盒→rank 划分计划（详见 :func:`init_box_rank_plan`）。"""
        init_box_rank_plan(self)

    def box_rank_descriptor(self) -> dict[str, object]:
        """盒→rank 划分计划描述符（nbox/nrank/ranges/route/指纹/构建计数；缺计划报错）。"""
        return box_rank_descriptor(self)

    def box_rank_ranges(self) -> NDArray[np.float64]:
        """owned 区间表 ``(nrank, 2)``（f64 精确保存整数语义；每 rank ``[begin, stop)``）。"""
        stored = require_box_rank_plan(self)
        flat = _read_rank_field(self, "box_rank_ranges")
        return flat.reshape(int(stored["nrank"]), 2)

    def box_rank_route(self) -> NDArray[np.float64]:
        """盒→rank 路由表 ``(nbox,)``（f64 精确保存整数语义；每盒 owner rank）。"""
        stored = require_box_rank_plan(self)
        return _read_rank_field(self, "box_rank_route").reshape(int(stored["nbox"]))
