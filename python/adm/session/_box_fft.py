"""盒局域 FFT 核驻留面（wave-22/B3，ADR-0064 D6.3/D6.5）：setup prepare 一次 + 描述符守卫。

**一句话**：``init_box_fft`` 在 setup 链里**一次**让驻留侧按 B1 盒自有格点四表构建每盒 FFT
plan 缓存（calls ``CpuCalculationContext.prepare_box_fft`` / MPI ``OP_PREPARE_BOX_FFT``），
Python 只留**描述符**（nbox / shapes / plan_bytes / 构建计数 / 指纹）。几何声明或盒几何表改写
⇒ 消费入口显式 ``RuntimeError`` 指路重建（禁布尔 stale、禁静默重建）。

**数据面（ADR-0056 §9）**：默认热点计算的 setup 一次性下推既定例外（§3.1）；plan 缓存是**不透明
C++ 对象**（唯一 owner = 驻留侧 context），**不进 Field 数据面**；Python 描述符只留标量元数据
（nbox / shapes / plan_bytes / plan_build_count）。act 期零几何 fetch、零 plan 重建（计量硬门）；
threads 轨 act 原语委托驻留 context 就地计算；MPI 轨盒划分 / act 归 B6 server 编排层接线。

**类型审问结论（ADR-0010）**：不新建数据/容器/资源类型本体——描述符为 plain dict；
``BoxFftOps`` 是无状态 1:1 委托 mixin（与 ``BoxOps``/``BoxCacheOps`` 同形态）；C++ 侧
``BoxFft`` RAII 句柄本体在 ``include/adm/pw/box_fft.h``（审问随卡）。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray

__all__ = [
    "BoxFftOps",
    "box_fft_descriptor",
    "init_box_fft",
    "require_box_fft",
]

#: 会话实现对象上的描述符槽名（Python 小元数据；plan 缓存在驻留侧）。
_DESCRIPTOR_ATTR = "_box_fft_descriptor"


def _owner(session: object) -> object:
    """取 backend 实现对象（facade → ``_impl``；实现对象原样返回）。"""
    return getattr(session, "_impl", session)


def _track(owner: object) -> str:
    return str(getattr(owner, "backend", ""))


def _unsupported_gpu() -> NotImplementedError:
    return NotImplementedError(
        "GPU 轨盒局域 FFT declare-unsupported（ADR-0062 K3 / ADR-0060 D11：CuPy 后置）："
        "init_box_fft 与 box_fft_* 访问器只服务 threads / mpi 轨"
    )


def _fft_ready(owner: object) -> bool:
    """盒局域 FFT plan 缓存就绪探测（threads = C++ context 就绪位；mpi = wire READY 位）。"""
    track = _track(owner)
    if track == "threads":
        context = getattr(owner, "_context", None)
        return bool(getattr(context, "box_fft_ready", False)) if context is not None else False
    if track == "mpi":
        from adm.rpc import ops  # noqa: PLC0415（延迟：仅 mpi 轨需要）

        metadata = getattr(owner, "_metadata", None)
        return bool(metadata().ready_mask & ops.READY_BOX_FFT) if callable(metadata) else False
    return False


def _geometry_fingerprint(session: object) -> int:
    """盒几何表指纹（origin/spacing/shape；与 B2a ``box_geometry_fingerprint`` 同口径）。"""
    from ._box_cache import _geometry_key  # noqa: PLC0415（延迟：避开导入环）

    return int(_geometry_key(session))


def _shapes_of(boxes: object) -> list[list[int]]:
    rows = boxes.get("grid_shape")  # type: ignore[attr-defined]
    return [[int(value) for value in row] for row in rows]


def init_box_fft(session: object) -> None:
    """setup 期一次构建并驻留盒局域 FFT plan 缓存（threads / mpi；gpu 显式拒绝）。

    前置：``setup`` + ``allocate_boxes``（盒自有格点四表已驻留）。几何（格点声明指纹或
    ``box_grid_origin/spacing/shape`` 内容）改变后须重新 ``allocate_boxes`` + 重调本函数；
    key 相同且就绪时驻留侧跳过重建（``plan_build_count`` 不变）。
    """
    from ._boxes import require_boxes  # noqa: PLC0415

    owner = _owner(session)
    track = _track(owner)
    if track == "gpu":
        raise _unsupported_gpu()
    if track not in ("threads", "mpi"):
        raise NotImplementedError(f"init_box_fft 不支持的 backend {track!r}（只 threads / mpi）")
    boxes = require_boxes(session)
    geometry_key = _geometry_fingerprint(session)
    if track == "threads":
        context = getattr(owner, "_context", None)
        if context is None:
            raise RuntimeError("threads 轨会话缺 CpuCalculationContext（未完成构造？）")
        count, plan_bytes = context.prepare_box_fft(int(geometry_key))
    else:
        from adm.rpc import ops  # noqa: PLC0415

        _status, reply = owner._open(  # type: ignore[attr-defined]
            ops.OP_PREPARE_BOX_FFT, [int(geometry_key)]
        )
        owner._invalidate()  # type: ignore[attr-defined]  # READY_BOX_FFT 位刷新
        count, plan_bytes = int(reply[0]), int(reply[1])
    descriptor = {
        "nbox": int(boxes["nbox"]),
        "geometry_fingerprint": int(geometry_key),
        "grid_declaration_fingerprint": str(boxes["grid_declaration_fingerprint"]),
        "plan_build_count": int(count),
        "plan_bytes": int(plan_bytes),
        "shapes": _shapes_of(boxes),
    }
    setattr(owner, _DESCRIPTOR_ATTR, descriptor)


def require_box_fft(session: object) -> dict[str, object]:
    """盒局域 FFT 消费守卫（描述符与 act 原语共用；无布尔 stale 旗标）。

    顺序：B1 ``require_boxes``（positions / 格点声明指纹不符 ⇒ 指路 ``allocate_boxes``）→
    就绪位（缺 ⇒ 指路 ``init_box_fft``）→ 描述符格点声明指纹与盒几何表指纹比对（agent 改写
    几何后不符 ⇒ 指路重建；同值写回不误报）。
    """
    from ._boxes import require_boxes  # noqa: PLC0415

    owner = _owner(session)
    if _track(owner) == "gpu":
        raise _unsupported_gpu()
    boxes = require_boxes(session)
    stored = getattr(owner, _DESCRIPTOR_ATTR, None)
    if not _fft_ready(owner) or not isinstance(stored, dict):
        raise RuntimeError(
            "盒局域 FFT plan 缓存未构建：先调 init_box_fft()（setup + allocate_boxes 之后）"
        )
    if stored.get("grid_declaration_fingerprint") != boxes["grid_declaration_fingerprint"]:
        raise RuntimeError(
            "盒局域 FFT 的格点声明指纹与当前盒几何不符（positions/rc/eta/refine/margin/网格已变）："
            "请重新调 allocate_boxes(...) + init_box_fft()（禁静默重建/陈旧 plan 消费）"
        )
    if int(stored.get("geometry_fingerprint", 0)) != _geometry_fingerprint(session):
        raise RuntimeError(
            "盒几何表（box_grid_origin/spacing/shape）被改写且与盒局域 FFT plan 不符：请重新调 "
            "allocate_boxes(...) + init_box_fft()（禁静默消费过期 plan）"
        )
    return stored


def box_fft_descriptor(session: object) -> dict[str, object]:
    """盒局域 FFT 描述符副本（nbox / shapes / plan_bytes / 构建计数 / 指纹）。"""
    stored = require_box_fft(session)
    copied = dict(stored)
    copied["shapes"] = [list(row) for row in stored["shapes"]]  # type: ignore[arg-type]
    return copied


def _threads_context(session: object, what: str) -> object:
    """threads 轨驻留 context（MPI act 归 B6，gpu 已由 require 拒绝）。"""
    owner = _owner(session)
    track = _track(owner)
    if track == "gpu":
        raise _unsupported_gpu()
    if track != "threads":
        raise NotImplementedError(
            f"{what}：MPI 轨盒 FFT/NUFFT act 归 B6 server 编排层接线（本卡只建本地核与 "
            "prepare 驻留）；threads 轨请用本方法"
        )
    context = getattr(owner, "_context", None)
    if context is None:
        raise RuntimeError("threads 轨会话缺 CpuCalculationContext（未完成构造？）")
    return context


class BoxFftOps:
    """盒局域 FFT 驻留面的 1:1 委托 mixin（公开入口是 ``Session`` facade；无状态、无 RAII）。"""

    @property
    def box_fft_ready(self) -> bool:
        """盒局域 FFT plan 缓存就绪位（``init_box_fft`` 完成且几何未失效）。"""
        return _fft_ready(_owner(self))

    def init_box_fft(self) -> None:
        """setup 期一次构建并驻留盒局域 FFT plan 缓存（详见 :func:`init_box_fft`）。"""
        init_box_fft(self)

    def box_fft_descriptor(self) -> dict[str, object]:
        """盒局域 FFT 描述符（nbox / shapes / plan_bytes / 构建计数 / 指纹；缺 plan 报错）。"""
        return box_fft_descriptor(self)

    def box_fft_to_g(self, values: object, nbands: int) -> NDArray[np.complex128]:
        """threads 轨盒 FFT（正）：values (nbands, Σnb) → complex128 (nbands, Σnb)。

        消费驻留 plan 缓存（重复 act 零重建）；MPI 轨 act 归 B6。
        """
        require_box_fft(self)
        context = _threads_context(self, "box_fft_to_g")
        return np.asarray(context.box_fft_to_g(values, int(nbands)))  # type: ignore[attr-defined]

    def box_fft_g_to_boxes(self, coeff: object, nbands: int) -> NDArray[np.complex128]:
        """threads 轨盒 FFT（逆）：coeff (nbands, Σnb) → complex128 (nbands, Σnb)。"""
        require_box_fft(self)
        context = _threads_context(self, "box_fft_g_to_boxes")
        return np.asarray(context.box_fft_to_boxes(coeff, int(nbands)))  # type: ignore[attr-defined]
