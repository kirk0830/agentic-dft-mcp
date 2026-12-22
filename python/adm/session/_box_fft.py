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
        "GPU 轨盒局域 FFT/NUFFT 的 threads 路径不应到达：box_fft_to_g / box_fft_g_to_boxes 与 "
        "spread_g_to_boxes / gather_boxes_to_g 已由 BoxFftOps / BoxSpectralOps 的 GPU 支分派"
        "（本函数仅 threads 轨核调用；MPI 轨 act 归 B6）"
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
    if track == "gpu":
        workspace = getattr(owner, "_workspace", None)
        return bool(workspace is not None and getattr(workspace, "box_fft_ready", False))
    return False


def _shape_fingerprint(session: object) -> int:
    """盒格点**尺寸**指纹（``box_grid_shape`` 内容；BoxFft plan 的真实输入，与 origin/spacing 无关）。

    wave-23/C2（F3c）：``src/pw/box_fft.cpp`` 的 ``build_box_plan(size_x,size_y,size_z,workers)``
    只读尺寸；``BoxFft::prepare`` 只存 offsets/shapes；act 侧
    ``check_box_against_detail``/``check_batch_grids`` 只比 offsets+shape ⇒ plan 键 = 尺寸指纹
    （offsets = prod(shape) 前缀和，由 ``box_grid_parse.h`` 校验一致）。纯位置平移（origin 变、
    shape 不变）不再重建每盒 FFTW plan。BoxSpectral **不**走此键（其真实输入含 origin/spacing，
    见 ``_box_spectral.py`` 的完整几何键）。
    """
    from ._box_cache import _digest  # noqa: PLC0415（延迟：避开导入环）

    shapes = np.ascontiguousarray(np.asarray(session.box_grid_shape(), dtype=np.float64)).reshape(
        -1
    )
    return _digest([shapes], b"adm-box-fft-shape-v1")


def _shapes_of(boxes: object) -> list[list[int]]:
    rows = boxes.get("grid_shape")  # type: ignore[attr-defined]
    return [[int(value) for value in row] for row in rows]


def _live_shapes(session: object) -> list[list[int]]:
    """GPU 轨从驻留 device 几何表取当前盒格点尺寸（禁读陈旧描述符；非正整数显式拒绝）。"""
    raw = np.asarray(session.box_grid_shape(), dtype=np.float64).reshape(-1, 3)
    rounded = np.rint(raw)
    if not np.all(np.isfinite(raw)) or not np.all(raw == rounded) or np.any(rounded < 1):
        raise ValueError("box_fft: 盒格点 shape 须为正整数（禁静默改尺寸）")
    return [[int(value) for value in row] for row in rounded]


def init_box_fft(session: object) -> None:
    """setup 期一次构建并驻留盒局域 FFT plan 缓存（threads / mpi / gpu）。

    前置：``setup`` + ``allocate_boxes``（盒自有格点五表已驻留）。键 = **盒格点尺寸指纹**
    （plan 的真实输入；origin/spacing 不进键，wave-23/C2 F3c）：同键且驻留 shape/offsets 未变时
    驻留侧跳过重建（``plan_build_count`` 不变）——纯位置平移不再重建每盒 FFTW plan。
    格点声明指纹变更（positions/rc/eta/refine/margin/网格）后仍须重新 ``allocate_boxes`` +
    重调本函数（描述符格点声明指纹刷新；plan 键不变则仍不重建）。GPU 轨（G3）用 ``cupy.fft``
    内部 plan 缓存（沿 ``scf/planewave_gpu`` 先例；plan 工作缓冲 device 驻留、不进 Field 面）。
    """
    from ._boxes import require_boxes  # noqa: PLC0415

    owner = _owner(session)
    track = _track(owner)
    if track not in ("threads", "mpi", "gpu"):
        raise NotImplementedError(
            f"init_box_fft 不支持的 backend {track!r}（只 threads / mpi / gpu）"
        )
    boxes = require_boxes(session)
    shape_key = _shape_fingerprint(session)
    accounting: dict[str, int] = {}
    shapes = _shapes_of(boxes)
    if track == "gpu":
        from ._gpu.box_fft import prepare_box_fft  # noqa: PLC0415

        shapes = _live_shapes(session)
        workspace = owner._open_workspace()  # type: ignore[attr-defined]
        count, plan_bytes = prepare_box_fft(
            workspace, shapes=shapes, key=int(shape_key)
        )
        accounting = {
            "vram_bytes": int(workspace.vram_bytes()),
            "peak_vram_bytes": int(workspace.peak_vram_bytes()),
        }
    elif track == "threads":
        context = getattr(owner, "_context", None)
        if context is None:
            raise RuntimeError("threads 轨会话缺 CpuCalculationContext（未完成构造？）")
        count, plan_bytes = context.prepare_box_fft(int(shape_key))
    else:
        from adm.rpc import ops  # noqa: PLC0415

        _status, reply = owner._open(  # type: ignore[attr-defined]
            ops.OP_PREPARE_BOX_FFT, [int(shape_key)]
        )
        owner._invalidate()  # type: ignore[attr-defined]  # READY_BOX_FFT 位刷新
        count, plan_bytes = int(reply[0]), int(reply[1])
    descriptor = {
        "nbox": int(boxes["nbox"]),
        "shape_fingerprint": int(shape_key),
        "grid_declaration_fingerprint": str(boxes["grid_declaration_fingerprint"]),
        "plan_build_count": int(count),
        "plan_bytes": int(plan_bytes),
        "shapes": shapes,
    }
    descriptor.update(accounting)
    setattr(owner, _DESCRIPTOR_ATTR, descriptor)


def require_box_fft(session: object) -> dict[str, object]:
    """盒局域 FFT 消费守卫（描述符与 act 原语共用；无布尔 stale 旗标）。

    顺序：B1 ``require_boxes``（positions / 格点声明指纹不符 ⇒ 指路 ``allocate_boxes``）→
    就绪位（缺或驻留 shape/offsets 已变 ⇒ 指路 ``init_box_fft``）→ 描述符格点声明指纹与
    盒格点尺寸指纹比对（agent 改写 shape/offsets 后不符 ⇒ 指路重建；同值写回不误报；
    只改 origin/spacing **不**失效——plan 不依赖它们）。
    """
    from ._boxes import require_boxes  # noqa: PLC0415

    owner = _owner(session)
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
    if int(stored.get("shape_fingerprint", 0)) != _shape_fingerprint(session):
        raise RuntimeError(
            "盒格点尺寸（box_grid_shape/offsets）被改写且与盒局域 FFT plan 不符：请重新调 "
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
        """盒局域 FFT（正）：values (nbands, Σnb) → complex128 (nbands, Σnb)（threads / gpu）。

        消费驻留 plan 缓存（重复 act 零重建）；GPU 轨（wave-25/G4b）委托
        ``_gpu.box_fft.box_fft_to_g``（复用 G3 cuFFT plan 缓存，逐盒 fftn/nb）；MPI 轨 act 归 B6。
        """
        require_box_fft(self)
        owner = _owner(self)
        if _track(owner) == "gpu":
            from ._gpu.box_fft import box_fft_to_g  # noqa: PLC0415

            workspace = owner._open_workspace()  # type: ignore[attr-defined]
            return box_fft_to_g(workspace, values, int(nbands))
        context = _threads_context(self, "box_fft_to_g")
        return np.asarray(context.box_fft_to_g(values, int(nbands)))  # type: ignore[attr-defined]

    def box_fft_g_to_boxes(self, coeff: object, nbands: int) -> NDArray[np.complex128]:
        """盒局域 FFT（逆）：coeff (nbands, Σnb) → complex128 (nbands, Σnb)（threads / gpu）。

        与 ``box_fft_to_g`` 互逆；GPU 轨委托 ``_gpu.box_fft.box_fft_g_to_boxes``（逐盒 nb·ifftn）。
        """
        require_box_fft(self)
        owner = _owner(self)
        if _track(owner) == "gpu":
            from ._gpu.box_fft import box_fft_g_to_boxes  # noqa: PLC0415

            workspace = owner._open_workspace()  # type: ignore[attr-defined]
            return box_fft_g_to_boxes(workspace, coeff, int(nbands))
        context = _threads_context(self, "box_fft_g_to_boxes")
        return np.asarray(context.box_fft_to_boxes(coeff, int(nbands)))  # type: ignore[attr-defined]
