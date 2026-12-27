"""盒局域 KB 窗 NUFFT 核驻留面（wave-22/B3，ADR-0064 D6.5 / 设计问 2.2 U5 / 问 2.3）。

**一句话**：``init_box_spectral`` 在 setup 链里**一次**让驻留侧按 B1 盒自有格点四表 + 声明的
``kernel_width`` 构建 KB 窗值表、每盒去卷积/索引表与 padded 盒 FFT plan 缓存（calls
``CpuCalculationContext.prepare_box_spectral`` / MPI ``OP_PREPARE_BOX_SPECTRAL``），Python 只留
**描述符**（nbox / kernel_width / padded shapes / window_bytes / plan_bytes / 构建计数 / 指纹）。
几何声明、盒几何表或 kernel_width 改变 ⇒ 消费入口显式 ``RuntimeError`` 指路重建（禁静默重建）。

**数据面（ADR-0056 §9）**：默认热点计算的 setup 一次性下推既定例外（§3.1）；窗值表/去卷积表/
plan 缓存是**不透明 C++ 对象**（唯一 owner = 驻留侧 context），**不进 Field 数据面**；Python 描述符
只留标量元数据（nbox / kernel_width / padded shapes / window_bytes / plan_bytes / 计数）。
act 期零几何 fetch、零窗表/plan 重建（计量硬门）；threads 轨 act 原语委托驻留 context 就地计算；
MPI 轨盒划分 / act 归 B6 server 编排层接线（非公度格点声明接口后置，本模块不暴露非公度旋钮）。

**类型审问结论（ADR-0010）**：不新建数据/容器/资源类型本体——描述符为 plain dict；
``BoxSpectralOps`` 是无状态 1:1 委托 mixin；C++ 侧 ``BoxSpectral`` RAII 句柄本体在
``include/adm/pw/box_spectral.h``（审问随卡）。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ._box_fft import _owner, _threads_context, _track

if TYPE_CHECKING:
    from numpy.typing import NDArray

__all__ = [
    "BoxSpectralOps",
    "box_spectral_descriptor",
    "init_box_spectral",
    "require_box_spectral",
]

#: 会话实现对象上的描述符槽名（Python 小元数据；窗表/plan 在驻留侧）。
_DESCRIPTOR_ATTR = "_box_spectral_descriptor"


def _spectral_ready(owner: object) -> bool:
    """NUFFT 句柄就绪探测（threads = C++ context 就绪位；mpi = wire READY_BOX_SPECTRAL）。"""
    track = _track(owner)
    if track == "threads":
        context = getattr(owner, "_context", None)
        return bool(getattr(context, "box_spectral_ready", False)) if context is not None else False
    if track == "mpi":
        from adm.rpc import ops  # noqa: PLC0415（延迟：仅 mpi 轨需要）

        metadata = getattr(owner, "_metadata", None)
        return bool(metadata().ready_mask & ops.READY_BOX_SPECTRAL) if callable(metadata) else False
    if track == "gpu":
        workspace = getattr(owner, "_workspace", None)
        return bool(workspace is not None and getattr(workspace, "box_spectral_ready", False))
    return False


def _geometry_fingerprint(session: object) -> int:
    """盒几何表指纹（与 B2a ``box_geometry_fingerprint`` 同口径）。"""
    from ._box_cache import _geometry_key  # noqa: PLC0415

    return int(_geometry_key(session))


def _spectral_key(geometry_key: int, kernel_width: int) -> int:
    """NUFFT 失效 key = sha256(geometry_key ‖ kernel_width) 截 63 位（跨轨确定）。"""
    from ._box_cache import _digest  # noqa: PLC0415

    return _digest(
        [
            np.asarray([geometry_key], dtype=np.uint64).tobytes(),
            np.asarray([kernel_width], dtype=np.uint64).tobytes(),
        ],
        b"adm-box-spectral-v1",
    )


def _validate_kernel_width(kernel_width: object) -> int:
    if isinstance(kernel_width, (bool, np.bool_)):
        raise ValueError("kernel_width 须为正整数（布尔不是窗宽）")
    if isinstance(kernel_width, float) and not float(kernel_width).is_integer():
        raise ValueError(f"kernel_width 须为正整数，收到 {kernel_width!r}")
    try:
        width = int(kernel_width)
    except (TypeError, ValueError) as error:
        raise ValueError(f"kernel_width 须为正整数，收到 {kernel_width!r}") from error
    if width < 1:
        raise ValueError(f"kernel_width 须 ≥ 1（收到 {width}）")
    return width


def _padded_rows(padded: object, nbox: int) -> list[list[int]]:
    array = np.asarray(padded, dtype=np.int64)
    if array.size != nbox * 3:
        raise ValueError(
            f"padded_shapes 元素数 {array.size} 与 nbox·3={nbox * 3} 不符（协议/服务端漂移）"
        )
    return [[int(value) for value in row] for row in array.reshape(nbox, 3)]


def init_box_spectral(session: object, kernel_width: int) -> None:
    """setup 期一次构建并驻留盒局域 NUFFT 句柄（threads / mpi / gpu）。

    前置：``setup`` + ``allocate_boxes``。``kernel_width`` 为声明的 KB 窗宽 w（正整数；每轴
    padded = max(2·n_a, 2w) ≥ 2w）。同 key（几何 + w）且就绪 ⇒ 驻留侧跳过重建
    （``window_build_count`` 不变）。GPU 轨（G3）在 device 上建 KB 窗表/去卷积表/padded 索引
    表（与 C++ ``src/pw/box_spectral.cpp`` 同式），并按 padded 尺寸预热 ``cupy.fft`` plan 缓存。
    """
    from ._boxes import require_boxes  # noqa: PLC0415

    owner = _owner(session)
    track = _track(owner)
    if track not in ("threads", "mpi", "gpu"):
        raise NotImplementedError(
            f"init_box_spectral 不支持的 backend {track!r}（只 threads / mpi / gpu）"
        )
    boxes = require_boxes(session)
    width = _validate_kernel_width(kernel_width)
    geometry_key = _geometry_fingerprint(session)
    key = _spectral_key(geometry_key, width)
    accounting: dict[str, int] = {}
    if track == "gpu":
        from ._gpu.box_spectral import prepare_box_spectral  # noqa: PLC0415

        workspace = owner._open_workspace()  # type: ignore[attr-defined]
        count, window_bytes, plan_bytes, padded = prepare_box_spectral(
            session, workspace, kernel_width=width, key=int(key)
        )
        accounting = {
            "vram_bytes": int(workspace.vram_bytes()),
            "peak_vram_bytes": int(workspace.peak_vram_bytes()),
        }
    elif track == "threads":
        context = getattr(owner, "_context", None)
        if context is None:
            raise RuntimeError("threads 轨会话缺 CpuCalculationContext（未完成构造？）")
        count, window_bytes, plan_bytes, padded = context.prepare_box_spectral(width, int(key))
    else:
        from adm.rpc import ops  # noqa: PLC0415

        _status, reply = owner._open(  # type: ignore[attr-defined]
            ops.OP_PREPARE_BOX_SPECTRAL, [width, int(key)]
        )
        owner._invalidate()  # type: ignore[attr-defined]  # READY_BOX_SPECTRAL 位刷新
        count, window_bytes, plan_bytes = int(reply[0]), int(reply[1]), int(reply[2])
        padded = reply[3]
    nbox = int(boxes["nbox"])
    descriptor = {
        "nbox": nbox,
        "kernel_width": int(width),
        "geometry_fingerprint": int(geometry_key),
        "grid_declaration_fingerprint": str(boxes["grid_declaration_fingerprint"]),
        "window_build_count": int(count),
        "window_bytes": int(window_bytes),
        "plan_bytes": int(plan_bytes),
        "padded_shapes": _padded_rows(padded, nbox),
    }
    descriptor.update(accounting)
    setattr(owner, _DESCRIPTOR_ATTR, descriptor)


def require_box_spectral(session: object) -> dict[str, object]:
    """盒局域 NUFFT 消费守卫（描述符与 act 原语共用；无布尔 stale 旗标）。"""
    from ._boxes import require_boxes  # noqa: PLC0415

    owner = _owner(session)
    boxes = require_boxes(session)
    stored = getattr(owner, _DESCRIPTOR_ATTR, None)
    if not _spectral_ready(owner) or not isinstance(stored, dict):
        raise RuntimeError(
            "盒局域 NUFFT 句柄未构建：先调 init_box_spectral(kernel_width)"
            "（setup + allocate_boxes 之后）"
        )
    if stored.get("grid_declaration_fingerprint") != boxes["grid_declaration_fingerprint"]:
        raise RuntimeError(
            "盒局域 NUFFT 的格点声明指纹与当前盒几何不符（positions/rc/eta/refine/margin/网格已变）："
            "请重新调 allocate_boxes(...) + init_box_spectral(kernel_width)（禁静默重建）"
        )
    if int(stored.get("geometry_fingerprint", 0)) != _geometry_fingerprint(session):
        raise RuntimeError(
            "盒几何表（box_grid_origin/spacing/shape）被改写且与盒局域 NUFFT 句柄不符：请重新调 "
            "allocate_boxes(...) + init_box_spectral(kernel_width)（禁静默消费过期窗表）"
        )
    return stored


def box_spectral_descriptor(session: object) -> dict[str, object]:
    """盒局域 NUFFT 描述符副本（nbox / kernel_width / padded shapes / bytes / 计数 / 指纹）。"""
    stored = require_box_spectral(session)
    copied = dict(stored)
    copied["padded_shapes"] = [list(row) for row in stored["padded_shapes"]]  # type: ignore[arg-type]
    return copied


class BoxSpectralOps:
    """盒局域 NUFFT 驻留面的 1:1 委托 mixin（公开入口是 ``Session`` facade；无状态、无 RAII）。"""

    @property
    def box_spectral_ready(self) -> bool:
        """盒局域 NUFFT 句柄就绪位（``init_box_spectral`` 完成且几何未失效）。"""
        return _spectral_ready(_owner(self))

    def init_box_spectral(self, kernel_width: int) -> None:
        """setup 期一次构建并驻留盒局域 NUFFT 句柄（详见 :func:`init_box_spectral`）。"""
        init_box_spectral(self, kernel_width)

    def box_spectral_descriptor(self) -> dict[str, object]:
        """盒局域 NUFFT 描述符（缺句柄报错；含 padded shapes / bytes / 计数）。"""
        return box_spectral_descriptor(self)

    def spread_g_to_boxes(
        self,
        coefficients: object,
        nbands: int,
        ng: int,
        g_vectors: object,
    ) -> NDArray[np.complex128]:
        """type-2 NUFFT：G 系数 (nbands, ng) → 盒点值 (nbands, Σnb)（threads / gpu）。

        消费 B3 驻留 KB 窗/去卷积表与 padded 盒 FFT plan（setup ``init_box_spectral`` 一次；
        act 期零重建）；``upload_wave_to_boxes(route="box_nufft")`` 的上盒路线（U5）。GPU 轨
        （wave-25/G4）在 device 上消费 G3 表并以 ``cupy.fft`` 执行，scope 阶段 A。
        """
        require_box_spectral(self)
        owner = _owner(self)
        if _track(owner) == "gpu":
            from ._gpu.box_spectral_act import spread_g_to_boxes  # noqa: PLC0415

            workspace = owner._open_workspace()  # type: ignore[attr-defined]
            return spread_g_to_boxes(workspace, coefficients, int(nbands), int(ng), g_vectors)
        context = _threads_context(self, "spread_g_to_boxes")
        return np.asarray(
            context.box_spectral_spread(coefficients, int(nbands), int(ng), g_vectors)  # type: ignore[attr-defined]
        )

    def gather_boxes_to_g(
        self,
        values: object,
        nbands: int,
        ng: int,
        g_vectors: object,
    ) -> NDArray[np.complex128]:
        """type-1 NUFFT（spread 离散伴随，C2 返回耦合备选）：盒点值 → G 系数（threads / gpu）。

        **C2 备选**（低占有率/非公度返回耦合；设计问 4.2）：成本 κ ≈ 1.55·n_box × 全局 FFT
        量级（w=8；**静态推导，未实测**）——**不是必胜路线**（禁写「盒 FFT 必胜」）；生产缺省
        返回耦合是 C3（``accumulate_boxes_to_grid`` + 一次全局 FFT）。容差由 ``kernel_width``
        声明（B3 实测档：w=8 ≤1e-8、w=12 ≤1e-12）。GPU 轨（wave-25/G4）在 device 上消费 G3
        表并以 ``cupy.fft`` 执行，scope 阶段 A。
        """
        require_box_spectral(self)
        owner = _owner(self)
        if _track(owner) == "gpu":
            from ._gpu.box_spectral_act import gather_boxes_to_g  # noqa: PLC0415

            workspace = owner._open_workspace()  # type: ignore[attr-defined]
            return gather_boxes_to_g(workspace, values, int(nbands), int(ng), g_vectors)
        context = _threads_context(self, "gather_boxes_to_g")
        return np.asarray(
            context.box_spectral_gather(values, int(nbands), int(ng), g_vectors)  # type: ignore[attr-defined]
        )
