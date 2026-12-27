"""GPU 轨 psinkr device 惰性块（N2；ADR-0064 D6.4 / ADR-0056 §3.2 / ADR-0078 D3/D10）。

**一句话**：CPU ``_psinkr.py`` 的 GPU 对应物——会话驻留的**惰性**实空间 ψ 块（owner = GPU
workspace，S3 类 act 场非永久驻留），标签 ``(ik, first_band, nbands, wfc_version)``；
``ensure_psinkr`` 首次消费建，数值 = ``fft_g_to_grid(scatter(wfc(ik)[iband]))``（**不除
√volume**，物理 ψ(r) = 块 / √Ω），**复用**既有 :mod:`adm.scf.planewave_gpu` cuFFT 与
:func:`adm.session._gpu.box_spectral_act._gpu_stencil_rows` 行索引（禁第二套 FFT/scatter）。
同标签重复 ensure **零 iFFT**（``psinkr_ifft_count`` 不变）；``wfc_version`` 自动脏事件
（GPU 写点 ``push_wfc`` / ``accept_wfc`` / eigensolve-OK ⇒ 递增）、显式 ``invalidate_psinkr``
作废、``setup``/``clean``/``allocate_eigensolve`` 重置；禁静默陈旧。

**批块（G6c batch 口径）**：块槽 = workspace ``_data["psinkr"]``，形状 ``(nbands, npt)``
complex128（单带 = ``(1, npt)``；计入 ``vram_bytes``、禁 ng×ng），单次 ``fft_g_to_grid``
建充分批 ⇒ 一次 cuFFT iFFT（``ifft_count`` +1）。命中条件 = 同 ``ik`` 同 ``wfc_version`` 且
请求带区间被缓存带区间覆盖（单带 ensure 落在已缓存批内亦零 iFFT 直取）。G6c KB 盒 act s=1
命中路（``_gpu/box_kb_act.py``）直取 device 槽（禁 device→host 冗余快照）。

**数据面（ADR-0056 §3.2/§9）**：``ensure_psinkr`` / ``psinkr`` 返回 host numpy 快照（与 GPU
轨其他视图访问器同口径；显式访问，非默认路径）；``push_psinkr`` 显式写回 device 槽；
``invalidate_psinkr`` 显式作废；``psinkr_descriptor`` 交出小元数据（ik/iband/wfc_version/
grid_shape/bytes/ifft_count）。**布局**沿 GPU 恒等 C-order 展平（``[ix][iy][iz]``，z 最快；
与 ``fft_g_to_grid`` 共格），非 CPU threads 的 x-最快 density slab。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from adm.scf.planewave_gpu import fft_g_to_grid

from .._psinkr import bump_wfc_version, wfc_version_of
from .box_spectral_act import _gpu_stencil_rows

if TYPE_CHECKING:
    from numpy.typing import NDArray

__all__ = [
    "PsinkrOps",
    "ensure_psinkr",
    "ensure_psinkr_device",
    "invalidate_psinkr",
    "psinkr_descriptor",
    "psinkr_valid",
    "push_psinkr",
    "read_psinkr",
    "require_psinkr",
    "resident_offset_device",
    "reset_psinkr",
]

#: workspace 上的 psinkr 状态属性（惰性；``reset_psinkr`` 归零）。
_READY = "psinkr_ready"
_IK = "psinkr_ik"
_FIRST = "psinkr_first_band"
_BANDS = "psinkr_nbands"
_VERSION = "psinkr_wfc_version"
_IFFT = "psinkr_ifft_count"


def _owner(session: object) -> object:
    """取 backend 实现对象（facade → ``_impl``；实现对象原样返回）。"""
    return getattr(session, "_impl", session)


def _slot(workspace: object):
    """当前 psinkr device 块槽（``_data["psinkr"]``；未建返回 None）。"""
    return workspace._data.get("psinkr")  # type: ignore[attr-defined]


def _tag(workspace: object) -> tuple[bool, int, int, int, int, int]:
    """``(ready, ik, first_band, nbands, wfc_version, ifft_count)``（未初始化取缺省）。"""
    return (
        bool(getattr(workspace, _READY, False)),
        int(getattr(workspace, _IK, -1)),
        int(getattr(workspace, _FIRST, 0)),
        int(getattr(workspace, _BANDS, 0)),
        int(getattr(workspace, _VERSION, -1)),
        int(getattr(workspace, _IFFT, 0)),
    )


def reset_psinkr(workspace: object) -> None:
    """作废 psinkr device 惰性块（槽丢弃 + 标签/就绪位/计数清零；setup/clean/eigensolve）。"""
    workspace._data.pop("psinkr", None)  # type: ignore[attr-defined]
    setattr(workspace, _READY, False)
    setattr(workspace, _IK, -1)
    setattr(workspace, _FIRST, 0)
    setattr(workspace, _BANDS, 0)
    setattr(workspace, _VERSION, -1)
    setattr(workspace, _IFFT, 0)


def _clear_block(workspace: object) -> None:
    """显式作废块（槽丢弃 + 标签/就绪位清零；累计 ``ifft_count`` 保留）。"""
    workspace._data.pop("psinkr", None)  # type: ignore[attr-defined]
    setattr(workspace, _READY, False)
    setattr(workspace, _IK, -1)
    setattr(workspace, _FIRST, 0)
    setattr(workspace, _BANDS, 0)
    setattr(workspace, _VERSION, -1)


def psinkr_valid(owner: object) -> bool:
    """psinkr 块**有效**（已 ensure、槽在、标签的 wfc_version 与当前一致）。"""
    workspace = getattr(owner, "_workspace", None)
    if workspace is None:
        return False
    ready, ik, _, _, version, _ = _tag(workspace)
    if not ready or _slot(workspace) is None:
        return False
    return version == int(wfc_version_of(owner, ik))


def _block_state(owner: object) -> tuple[int, int, int, int, int]:
    """当前槽的 ``(ik, first_band, nbands, wfc_version, ifft_count)``（未 ensure 即报错）。"""
    workspace = getattr(owner, "_workspace", None)
    ready, ik, first, count, version, ifft = (
        (False, -1, 0, 0, -1, 0) if workspace is None else _tag(workspace)
    )
    if workspace is None or _slot(workspace) is None or not ready:
        raise RuntimeError(
            "psinkr 惰性块未 ensure：先调 ensure_psinkr(session, ik, iband)"
            "（当前 (n,k) 的实空间 ψ 由首个消费方触发 iFFT）"
        )
    return ik, first, count, version, ifft


def resident_offset_device(workspace: object, ik: int, batch_dev: object) -> int | None:
    """batch 是否是驻留 ``wfc(ik)`` 的一段连续行（**device 内容比对**，零整批 host 快照）。

    指针落在驻留槽区间时 O(1) 先算候选起始行，再以 ``cupy.array_equal`` 确认内容；否则回退
    逐行候选扫描。返回起始带号（整批路径 = 0；势组/力按带切片 = 该带号），不匹配返回
    ``None``（调用方回旧路，禁静默陈旧）。
    """
    if not workspace.ready("eigensolve"):  # type: ignore[attr-defined]
        return None
    cupy = workspace.cupy  # type: ignore[attr-defined]
    if not isinstance(batch_dev, cupy.ndarray) or batch_dev.ndim != 2:
        return None
    coefficients = workspace.array("wfc", int(ik))  # type: ignore[attr-defined]
    count, width = int(batch_dev.shape[0]), int(batch_dev.shape[1])
    if count < 1 or width != int(coefficients.shape[1]) or count > int(coefficients.shape[0]):
        return None
    row_bytes = width * int(coefficients.dtype.itemsize)
    base = int(coefficients.data.ptr)
    pointer = int(batch_dev.data.ptr)
    candidate = None
    if row_bytes > 0 and pointer >= base and (pointer - base) % row_bytes == 0:
        start = (pointer - base) // row_bytes
        if start + count <= int(coefficients.shape[0]):
            candidate = int(start)
    if candidate is not None and bool(
        cupy.array_equal(coefficients[candidate : candidate + count], batch_dev).item()
    ):
        return candidate
    for start in range(int(coefficients.shape[0]) - count + 1):
        if bool(cupy.array_equal(coefficients[start : start + count], batch_dev).item()):
            return int(start)
    return None


def ensure_psinkr_device(
    owner: object, workspace: object, ik: int, first_band: int, nbands: int
):
    """返回 ``(nbands, npt)`` device 实空间场（wfc 行 ``[first_band, first_band+nbands)``）。

    同 ``ik`` / 同 ``wfc_version`` 且缓存块覆盖请求带区间 ⇒ **零 iFFT** 直返槽视图；否则
    scatter 驻留 wfc 行 → ``fft_g_to_grid``（一次 cuFFT iFFT，``psinkr_ifft_count`` +1）→ 写
    device 槽并更新标签（旧块整体替换，无陈旧混合）。
    """
    workspace.require("setup", "eigensolve")  # type: ignore[attr-defined]
    cupy = workspace.cupy  # type: ignore[attr-defined]
    key = int(ik)
    start = int(first_band)
    count = int(nbands)
    if count < 1:
        raise ValueError(f"ensure_psinkr 的带数须 ≥1（收到 {count}）")
    slot = _slot(workspace)
    ready, cached_ik, cached_first, cached_bands, cached_version, ifft = _tag(workspace)
    version = int(wfc_version_of(owner, key))
    if (
        slot is not None
        and ready
        and cached_ik == key
        and cached_version == version
        and cached_first <= start
        and start + count <= cached_first + cached_bands
    ):
        delta = start - cached_first
        return slot[delta : delta + count]
    coefficients = workspace.array("wfc", key)  # type: ignore[attr-defined]
    if start < 0 or start + count > int(coefficients.shape[0]):
        raise ValueError(
            f"ensure_psinkr 的带区间 [{start}, {start + count}) 越界"
            f"（wfc({key}) 带数 {int(coefficients.shape[0])}）"
        )
    shape = tuple(int(axis) for axis in owner._layout.grid_shape)  # type: ignore[attr-defined]
    rows = _gpu_stencil_rows(owner, key, 1, shape)
    if int(rows.size) != int(coefficients.shape[1]):
        raise ValueError(
            f"ensure_psinkr 的 wfc({key}) 列数 {int(coefficients.shape[1])} != 行数 {int(rows.size)}"
        )
    points = int(np.prod(np.asarray(shape, dtype=np.int64)))
    field_g = cupy.zeros((count, points), dtype=cupy.complex128)
    field_g[:, cupy.asarray(rows)] = coefficients[start : start + count]
    block = fft_g_to_grid(field_g, shape)
    workspace._data["psinkr"] = block  # type: ignore[attr-defined]
    setattr(workspace, _READY, True)
    setattr(workspace, _IK, key)
    setattr(workspace, _FIRST, start)
    setattr(workspace, _BANDS, count)
    setattr(workspace, _VERSION, version)
    setattr(workspace, _IFFT, ifft + 1)
    return block


def ensure_psinkr(session: object, ik: int, iband: int) -> NDArray[np.complex128]:
    """确保当前 ``(ik, iband)`` 的 device psinkr 块最新（惰性 iFFT；同标签零 iFFT）。

    Returns host numpy 快照（``npt`` 个 ``complex128``，GPU 恒等 C-order 展平；数值 =
    Σ_G ψ_G e^{iG·r}，**不除 √volume**）。标签相同且覆盖该带 ⇒ 零 iFFT（``ifft_count`` 不变）；
    否则重算（换带/换 k / wfc_version 变 / 显式 invalidate 后）。
    """
    owner = _owner(session)
    workspace = owner._open_workspace()  # type: ignore[attr-defined]
    if not bool(getattr(owner, "eigensolve_ready", False)):
        raise RuntimeError(
            "ensure_psinkr 需要 eigensolve 组（wfc 驻留）：先 setup + allocate_eigensolve"
        )
    point = int(ik)
    band = int(iband)
    if not 0 <= point < int(owner.nk):  # type: ignore[attr-defined]
        raise ValueError(
            f"ensure_psinkr 的 ik={point} 越界（nk={int(owner.nk)}）"  # type: ignore[attr-defined]
        )
    if not 0 <= band < int(owner.nband):  # type: ignore[attr-defined]
        raise ValueError(
            f"ensure_psinkr 的 iband={band} 越界（nband={int(owner.nband)}）"  # type: ignore[attr-defined]
        )
    block = ensure_psinkr_device(owner, workspace, point, band, 1)
    return np.asarray(workspace.cupy.asnumpy(block[0]), dtype=np.complex128).reshape(-1)  # type: ignore[attr-defined]


def require_psinkr(session: object) -> dict[str, int]:
    """psinkr 消费守卫（写回/描述符共用；标签失配 ⇒ 显式 ``RuntimeError`` 指路 ``ensure_psinkr``）。"""
    owner = _owner(session)
    owner._open_workspace()  # type: ignore[attr-defined]
    if not bool(getattr(owner, "eigensolve_ready", False)):
        raise RuntimeError("psinkr 需要 eigensolve 组：先 setup + allocate_eigensolve")
    ik, first, count, version, ifft = _block_state(owner)
    if version != int(wfc_version_of(owner, ik)):
        raise RuntimeError(
            "psinkr 块的 wfc_version 与当前 wfc 不符（wfc 已变 / 换指针）：重新调 "
            "ensure_psinkr(session, ik, iband)（禁静默陈旧；GPU 写点 push_wfc / accept_wfc "
            "或显式 invalidate_psinkr 后须重建）"
        )
    return {
        "ik": ik,
        "iband": first,
        "nbands": count,
        "wfc_version": version,
        "ifft_count": ifft,
    }


def read_psinkr(session: object) -> NDArray[np.complex128]:
    """读当前 psinkr 块（host numpy 快照；标签失配 ⇒ 用已记录标签**重算**非错误）。"""
    owner = _owner(session)
    workspace = owner._open_workspace()  # type: ignore[attr-defined]
    if not bool(getattr(owner, "eigensolve_ready", False)):
        raise RuntimeError("psinkr 需要 eigensolve 组：先 setup + allocate_eigensolve")
    ik, first, count, version, _ = _block_state(owner)
    if version != int(wfc_version_of(owner, ik)):
        block = ensure_psinkr_device(owner, workspace, ik, first, count)
    else:
        block = _slot(workspace)
    return np.asarray(workspace.cupy.asnumpy(block), dtype=np.complex128).reshape(-1)  # type: ignore[attr-defined]


def push_psinkr(session: object, values: object) -> NDArray[np.complex128]:
    """写回当前 psinkr 块（agent 显式数据访问；标签不变，长度须等于槽长 ``nbands·npt``）。"""
    require_psinkr(session)
    owner = _owner(session)
    workspace = owner._open_workspace()  # type: ignore[attr-defined]
    slot = _slot(workspace)
    _, _, count, _, _ = _block_state(owner)
    array = np.asarray(values, dtype=np.complex128).reshape(-1)
    if array.size != int(slot.size):
        raise ValueError(
            f"push_psinkr 长度 {array.size} != psinkr 槽长 {int(slot.size)}"
            f"（{int(count)} 带 × npt {int(workspace.layout.npt)}）"  # type: ignore[attr-defined]
        )
    block = array.reshape(int(count), int(workspace.layout.npt))  # type: ignore[attr-defined]
    slot[...] = workspace.cupy.asarray(block)  # type: ignore[attr-defined]
    return array


def invalidate_psinkr(session: object, ik: int | None = None) -> None:
    """显式作废 psinkr 块（version 递增 + device 槽/标签丢弃；下次 ensure 必重 iFFT）。

    契约：就地改驻留 wfc 视图后无法自动探测 ⇒ 必须调本函数（或重新 ``push_wfc``）；``ik``
    缺省 = 全部 k 的 ``wfc_version`` 递增。
    """
    owner = _owner(session)
    workspace = owner._open_workspace()  # type: ignore[attr-defined]
    if ik is None:
        for key in range(int(owner.nk)):  # type: ignore[attr-defined]
            bump_wfc_version(owner, int(key))
    else:
        bump_wfc_version(owner, int(ik))
    _clear_block(workspace)


def psinkr_descriptor(session: object) -> dict[str, object]:
    """psinkr 块描述符（小元数据；不触发 recompute）：标签 + 网格 + 字节 + iFFT 计数。"""
    owner = _owner(session)
    layout = getattr(owner, "_layout", None)
    shape = [0, 0, 0] if layout is None else [int(axis) for axis in layout.grid_shape]
    npt = 0 if layout is None else int(np.prod(np.asarray(shape, dtype=np.int64)))
    workspace = getattr(owner, "_workspace", None)
    slot = None if workspace is None else _slot(workspace)
    ready, ik, first, count, version, ifft = (
        (False, -1, 0, 0, -1, 0) if workspace is None else _tag(workspace)
    )
    ik_out = None if slot is None else ik
    current = None if ik_out is None else int(wfc_version_of(owner, ik_out))
    return {
        "ready": psinkr_valid(owner),
        "ik": ik_out,
        "iband": None if slot is None else first,
        "nbands": None if slot is None else count,
        "wfc_version": None if slot is None else version,
        "wfc_version_current": current,
        "grid_shape": shape,
        "npt": int(npt),
        "bytes": 0 if slot is None else int(slot.nbytes),
        "ifft_count": int(ifft),
        "layout": "GPU 轨 C-order 展平网格（[ix][iy][iz]，z 最快；与 fft_g_to_grid 共格）",
        "normalization": "fft_g_to_grid 口径（Σ_G ψ_G e^{iG·r}；物理 ψ(r) = 块 / √volume）",
    }


class PsinkrOps:
    """GPU 轨 psinkr 惰性块面的 1:1 委托 mixin（与 CPU ``_psinkr.PsinkrOps`` 同签名）。"""

    @property
    def psinkr_ready(self) -> bool:
        """psinkr 块**有效**（已 ensure 且标签 ``wfc_version`` 与当前 wfc 一致）。"""
        return psinkr_valid(_owner(self))

    def ensure_psinkr(self, ik: int, iband: int) -> NDArray[np.complex128]:
        """见 :func:`adm.session.ensure_psinkr`（惰性触发某 (n,k) 的 device 实空间 ψ iFFT）。"""
        return ensure_psinkr(self, ik, iband)

    def psinkr_descriptor(self) -> dict[str, object]:
        """psinkr 块描述符（标签 / 网格 / 字节 / iFFT 计数；不触发重算）。"""
        return psinkr_descriptor(self)

    def invalidate_psinkr(self, ik: int | None = None) -> None:
        """见 :func:`adm.session.invalidate_psinkr`（显式作废；就地改驻留 wfc 后必调）。"""
        return invalidate_psinkr(self, ik)

    def psinkr(self) -> NDArray[np.complex128]:
        """当前 psinkr 块（GPU 恒等 C-order 展平 host 快照；标签失配 ⇒ 重算非错误）。"""
        return read_psinkr(self)

    def push_psinkr(self, values: object) -> NDArray[np.complex128]:
        """写回当前 psinkr 块（agent 显式数据访问；写 device 槽，返回规范化输入数组）。"""
        return push_psinkr(self, values)
