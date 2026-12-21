"""psinkr —— 会话驻留**惰性**块：当前 ``(ik, iband)`` 的实空间 ψ（wave-22/B2b，ADR-0064 D6.4）。

**一句话**：``psinkr`` 是**会话级驻留块**（owner = session/驻留侧；threads ``CpuCalculationContext``
槽 / MPI server 同 context；GPU declare-unsupported），**不是算符管理的内存**（用户架构纠正：
算符禁自管其生命周期）。块内容 = 当前 ``(ik, iband)`` 的实空间波函数，从驻留 ``wfc(ik)[iband]``
**惰性 iFFT**（首个消费方 ``ensure_psinkr`` 触发），逐 ``(n,k,version)`` 刷新——它是 S3 类
**唯一随 SCF 变化**的驻留对象（ADR-0056 §11 第 3 条），刷新语义与固定基础设施（S1/S2）严格
区分。

**规模与布局**：缺省 **ρ-padded 网格**约定（density 实空间 slab 布局 ``[iz][iy][ix]``，x 最快，
与 ``potential_grid_field`` / ``rho_grid`` 共格——势组 ``V·ψ`` 乘积共享正确性优先）；数值 =
``fft_g_to_grid(scatter(wfc_row))``（**不除 √volume**；物理 ψ(r) = 块 / √Ω）。用户提示的 ψ 带限
稀疏格点（ψ G 球半径 ≈ ρ 的一半）**本卡不实装**（需与势组乘积格上采样设计，登记后续卡）。

**惰性 + 标签**：块标签 ``(ik, iband, wfc_version)``；同标签重复 ``ensure_psinkr`` **零 iFFT**
（计量硬门 = ``ifft_count`` 不变）。``wfc_version`` 在以下**自动脏事件**递增（Python 会话态；
与驻留侧标签比对）：

- ``init_wfc``（播种，经 ``push_wfc``）／``push_wfc``（显式写回 wfc）／``accept_wfc``（front/back
  奇偶换指针）／``eigensolve`` OK（内部 accept）⇒ 该 ``ik`` 的 ``wfc_version`` +1；
- ``allocate_eigensolve``／``setup``／``clean`` ⇒ 版本表清空 + 驻留侧槽作废；
- **threads 零拷视图就地修改 wfc 无法自动探测** ⇒ 契约：就地改 ``wfc(ik)`` 视图后**必须**显式
  ``invalidate_psinkr(session)``（沿 ADR-0056 §3.2 快照写回语义；禁静默陈旧）。

**iFFT 消费既有原语（禁第二套 FFT/scatter）**：threads 轨 = 既有 ``scatter_rows``（``ng→npt``）+
``adm.scf.planewave.fft_g_to_grid``（numpy 参考路径）+ 既有布局桥 ``gather_rows``（C-order →
density slab）；MPI 轨 = server 驻留侧就地 ``fft_g_to_grid``（既有 wave 划分 FFT 内核算子，
``OP_PSINKR``，零 host 大数组往返）。逐 ``(n,k)``：换带/换 k ⇒ 从 ``wfc(ik)[iband]`` 重取重算
（单块当前带，**非**全带缓存）。

**数据面合同（ADR-0056 §9）**：agent 显式读 = threads 零拷贝视图 / MPI ``FETCH_FIELD`` 归并快照
（``psinkr`` 场，0x0044）+ 显式写回 ``push_psinkr`` + 显式 ``invalidate_psinkr``；描述符
（``psinkr_descriptor``）暴露 ``(ik, iband, wfc_version, grid_shape, bytes)`` 小元数据。
**唯一 owner = 驻留侧**；算符禁自管生命周期。本卡无 act 消费方（B5 接）。

**类型审问（ADR-0010）**：不新建数据/容器/资源类型本体——描述符为 plain dict；``PsinkrOps``
是无状态 1:1 委托 mixin（与 ``BoxOps`` 同形态）；C++ 侧复用 ``Buffer<complex<double>>`` 与既有
``CpuCalculationContext``，零新类。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from adm.scf.planewave import fft_g_to_grid

from ._layout import density_rows, gather_rows, scatter_rows, wave_rows

if TYPE_CHECKING:
    from numpy.typing import NDArray

__all__ = [
    "PsinkrOps",
    "bump_wfc_version",
    "ensure_psinkr",
    "invalidate_psinkr",
    "psinkr_descriptor",
    "record_eigensolve_status",
    "record_wfc_reset",
]

#: 会话实现对象上的小块状态槽名（Python 小元数据；大数组在驻留侧）。
_STATE_ATTR = "_psinkr_state"
#: 逐 k 的 wfc 版本号表（自动脏事件递增；与驻留侧块标签比对）。
_VERSIONS_ATTR = "_wfc_versions"


def _owner(session: object) -> object:
    """取 backend 实现对象（facade → ``_impl``；实现对象原样返回）。"""
    return getattr(session, "_impl", session)


def _track(owner: object) -> str:
    return str(getattr(owner, "backend", ""))


def _unsupported_gpu() -> NotImplementedError:
    return NotImplementedError(
        "GPU 轨 psinkr 惰性块 declare-unsupported（ADR-0062 K3 / ADR-0060 D11：CuPy 后置）："
        "ensure_psinkr / psinkr 访问器只服务 threads / mpi 轨"
    )


def _versions(owner: object) -> dict:
    versions = getattr(owner, _VERSIONS_ATTR, None)
    if not isinstance(versions, dict):
        versions = {}
        setattr(owner, _VERSIONS_ATTR, versions)
    return versions


def wfc_version_of(owner: object, ik: int) -> int:
    """第 ``ik`` 个 k 的 wfc 版本号（0 = 本 eigensolve 组的初值；自动脏事件递增）。"""
    return int(_versions(owner).get(int(ik), 0))


def bump_wfc_version(owner: object, ik: int) -> None:
    """wfc(ik) front 变更事件（push / accept / eigensolve-OK）⇒ 该 k 的 ``wfc_version`` 递增。

    纯小元数据（O(1)）；驻留侧块的标签比对在下次 ``ensure_psinkr`` 做（失配 ⇒ 重 iFFT，非错误）。
    """
    versions = _versions(owner)
    key = int(ik)
    versions[key] = int(versions.get(key, 0)) + 1


def record_wfc_reset(owner: object) -> None:
    """eigensolve 组重备料 / setup / clean：清版本表 + 清已记录块状态（驻留侧同批作废）。"""
    setattr(owner, _VERSIONS_ATTR, {})
    setattr(owner, _STATE_ATTR, None)


def record_eigensolve_status(owner: object, ik: int, status: object) -> None:
    """``eigensolve`` 状态回执：OK（内部已 ``accept_wfc`` 换 front 指针）⇒ 该 k 版本递增。"""
    if str(getattr(status, "name", "")) == "OK":
        bump_wfc_version(owner, ik)


def _state(owner: object) -> dict | None:
    state = getattr(owner, _STATE_ATTR, None)
    return state if isinstance(state, dict) else None


def _store_state(owner: object, ik: int, iband: int, version: int, count: int) -> None:
    setattr(
        owner,
        _STATE_ATTR,
        {
            "ik": int(ik),
            "iband": int(iband),
            "wfc_version": int(version),
            "ifft_count": int(count),
        },
    )


def _psinkr_ready(owner: object) -> bool:
    """块就绪探测（threads = C++ context 就绪位；mpi = wire ``READY_PSINKR``）。"""
    track = _track(owner)
    if track == "threads":
        context = getattr(owner, "_context", None)
        return bool(getattr(context, "psinkr_ready", False)) if context is not None else False
    if track == "mpi":
        from adm.rpc import ops  # noqa: PLC0415（延迟：仅 mpi 轨需要）

        metadata = getattr(owner, "_metadata", None)
        return bool(metadata().ready_mask & ops.READY_PSINKR) if callable(metadata) else False
    return False


def _psinkr_valid(owner: object) -> bool:
    """块**有效**（已 ensure 且驻留就绪且标签的 wfc_version 与当前一致；跨轨同口径）。"""
    state = _state(owner)
    if state is None or not _psinkr_ready(owner):
        return False
    return int(state.get("wfc_version", -1)) == wfc_version_of(owner, int(state["ik"]))


def _ifft_count(owner: object) -> int:
    track = _track(owner)
    if track == "threads":
        context = getattr(owner, "_context", None)
        return int(getattr(context, "psinkr_refresh_count", 0)) if context is not None else 0
    state = _state(owner)
    return int(state.get("ifft_count", 0)) if state is not None else 0


def _compute_threads_psinkr(session: object, owner: object, ik: int, iband: int) -> NDArray:
    """threads 参考路径：既有 ``scatter_rows`` + ``fft_g_to_grid``（numpy）+ 布局桥 → slab 布局。

    与直接 ``scatter + fft_g_to_grid`` 逐位（禁第二套 FFT/scatter；纯置换无算术）。
    """
    shape = (int(owner.ngrid_x), int(owner.ngrid_y), int(owner.ngrid_z))  # type: ignore[attr-defined]
    npt = shape[0] * shape[1] * shape[2]
    row = np.asarray(owner.wfc(ik)[iband], dtype=np.complex128).reshape(-1)  # type: ignore[attr-defined]
    rows = np.asarray(wave_rows(session, ik), dtype=np.int64).reshape(-1)
    field_g = scatter_rows(row, rows, npt)
    field_r = np.asarray(fft_g_to_grid(field_g, shape), dtype=np.complex128)
    return np.ascontiguousarray(
        gather_rows(field_r, np.asarray(density_rows(session), dtype=np.int64).reshape(-1)),
        dtype=np.complex128,
    )


def ensure_psinkr(session: object, ik: int, iband: int) -> NDArray[np.complex128]:
    """首个消费方触发：确保当前 ``(ik, iband)`` 的 psinkr 块最新（惰性 iFFT；同标签零 iFFT）。

    Returns 该块的实空间 ψ（density slab 布局一维 ``complex128``，长 ``npt``；threads = 零拷贝
    驻留视图 / mpi = ``FETCH_FIELD`` 归并快照）。数值 = ``fft_g_to_grid(scatter(wfc[iband]))``
    （**不除 √volume**）。标签 ``(ik, iband, wfc_version)`` 相同且就绪 ⇒ **零 iFFT**（计数不变）；
    否则重算（换带/换 k / wfc_version 变 / 显式 invalidate / accept_wfc 后）。

    Raises
        NotImplementedError: GPU 轨（declare-unsupported）或未知 backend。
        RuntimeError: 缺 eigensolve 组（未 ``allocate_eigensolve``）或 threads 会话缺 context。
        ValueError: ``ik`` / ``iband`` 越界。
    """
    owner = _owner(session)
    track = _track(owner)
    if track == "gpu":
        raise _unsupported_gpu()
    if track not in ("threads", "mpi"):
        raise NotImplementedError(f"ensure_psinkr 不支持的 backend {track!r}（只 threads / mpi）")
    point = int(ik)
    band = int(iband)
    if not bool(getattr(owner, "eigensolve_ready", False)):
        raise RuntimeError(
            "ensure_psinkr 需要 eigensolve 组（wfc 驻留）：先 setup + allocate_eigensolve"
        )
    if not 0 <= point < int(owner.nk):  # type: ignore[attr-defined]
        raise ValueError(f"ensure_psinkr 的 ik={point} 越界（nk={int(owner.nk)}）")
    if not 0 <= band < int(owner.nband):  # type: ignore[attr-defined]
        raise ValueError(f"ensure_psinkr 的 iband={band} 越界（nband={int(owner.nband)}）")
    version = wfc_version_of(owner, point)
    state = _state(owner)
    tagged = (
        state is not None
        and int(state.get("ik", -1)) == point
        and int(state.get("iband", -1)) == band
        and int(state.get("wfc_version", -1)) == version
    )
    if track == "threads":
        context = getattr(owner, "_context", None)
        if context is None:
            raise RuntimeError("threads 轨会话缺 CpuCalculationContext（未完成构造？）")
        if not (tagged and _psinkr_ready(owner)):
            slab = _compute_threads_psinkr(session, owner, point, band)
            count = int(context.commit_psinkr(point, band, version, slab))
            _store_state(owner, point, band, version, count)
        return np.asarray(context.psinkr(), dtype=np.complex128).reshape(-1)
    if not (tagged and _psinkr_ready(owner)):
        from adm.rpc import ops  # noqa: PLC0415（延迟：仅 mpi 轨需要）

        _status, reply = owner._open(  # type: ignore[attr-defined]
            ops.OP_PSINKR, [point, band, version]
        )
        count = int(reply[0])
        _store_state(owner, point, band, version, count)
        owner._metadata_cache = None  # type: ignore[attr-defined]  # READY_PSINKR 位刷新
    return np.asarray(owner._read("psinkr"), dtype=np.complex128).reshape(-1)  # type: ignore[attr-defined]


def psinkr_descriptor(session: object) -> dict[str, object]:
    """psinkr 块描述符（小块元数据；不触发 recompute）：标签 + 网格 + 字节 + iFFT 计数。"""
    owner = _owner(session)
    if _track(owner) == "gpu":
        raise _unsupported_gpu()
    state = _state(owner) or {}
    shape = [
        int(getattr(owner, "ngrid_x", 0) or 0),
        int(getattr(owner, "ngrid_y", 0) or 0),
        int(getattr(owner, "ngrid_z", 0) or 0),
    ]
    npt = shape[0] * shape[1] * shape[2]
    ik = state.get("ik")
    iband = state.get("iband")
    version = state.get("wfc_version")
    current = None if ik is None else wfc_version_of(owner, int(ik))
    return {
        "ready": _psinkr_valid(owner),
        "ik": None if ik is None else int(ik),
        "iband": None if iband is None else int(iband),
        "wfc_version": None if version is None else int(version),
        "wfc_version_current": None if current is None else int(current),
        "grid_shape": shape,
        "npt": int(npt),
        "bytes": int(npt) * 16,
        "ifft_count": _ifft_count(owner),
        "layout": "density 实空间 slab 布局（[iz][iy][ix]，x 最快；与 potential_grid_field 共格）",
        "normalization": "fft_g_to_grid 口径（Σ_G ψ_G e^{iG·r}；物理 ψ(r) = 块 / √volume）",
    }


def require_psinkr(session: object) -> dict[str, object]:
    """psinkr 消费守卫（写回/描述符共用；标签失配 ⇒ 显式 ``RuntimeError`` 指路 ``ensure_psinkr``）。

    读入口 ``psinkr``（数据面）对标签失配走**重算**（非错误，见 :func:`read_psinkr`）；本守卫
    供写回等不能静默触发重算的入口。
    """
    owner = _owner(session)
    track = _track(owner)
    if track == "gpu":
        raise _unsupported_gpu()
    if not bool(getattr(owner, "eigensolve_ready", False)):
        raise RuntimeError("psinkr 需要 eigensolve 组：先 setup + allocate_eigensolve")
    state = _state(owner)
    if state is None or not _psinkr_ready(owner):
        raise RuntimeError(
            "psinkr 惰性块未 ensure：先调 ensure_psinkr(session, ik, iband)"
            "（当前 (n,k) 的实空间 ψ 由首个消费方触发 iFFT）"
        )
    current = wfc_version_of(owner, int(state["ik"]))
    if int(state.get("wfc_version", -1)) != current:
        raise RuntimeError(
            "psinkr 块的 wfc_version 与当前 wfc 不符（wfc 已变 / 换指针）：重新调 "
            "ensure_psinkr(session, ik, iband)（禁静默陈旧；threads 零拷视图就地改 wfc 后须先 "
            "invalidate_psinkr）"
        )
    return state


def read_psinkr(session: object) -> NDArray[np.complex128]:
    """读当前 psinkr 块（数据面读入口：threads 零拷贝视图 / mpi ``FETCH_FIELD`` 快照）。

    标签失配（wfc_version 变）⇒ 用已记录的 ``(ik, iband)`` **重算**（非错误；禁静默陈旧）；
    从未 ensure ⇒ 显式 ``RuntimeError`` 指路 ``ensure_psinkr``。
    """
    owner = _owner(session)
    track = _track(owner)
    if track == "gpu":
        raise _unsupported_gpu()
    if not bool(getattr(owner, "eigensolve_ready", False)):
        raise RuntimeError("psinkr 需要 eigensolve 组：先 setup + allocate_eigensolve")
    state = _state(owner)
    if state is None:
        raise RuntimeError(
            "psinkr 惰性块未 ensure：先调 ensure_psinkr(session, ik, iband)"
        )
    current = wfc_version_of(owner, int(state["ik"]))
    if not _psinkr_ready(owner) or int(state.get("wfc_version", -1)) != current:
        # 标签失配（wfc 变 / 换指针 / 驻留侧作废）⇒ 用已记录的 (ik, iband) 重算（非错误）
        return ensure_psinkr(session, int(state["ik"]), int(state["iband"]))
    if track == "threads":
        context = getattr(owner, "_context", None)
        if context is None:
            raise RuntimeError("threads 轨会话缺 CpuCalculationContext（未完成构造？）")
        return np.asarray(context.psinkr(), dtype=np.complex128).reshape(-1)
    return np.asarray(owner._read("psinkr"), dtype=np.complex128).reshape(-1)  # type: ignore[attr-defined]


def push_psinkr(session: object, values: object) -> NDArray[np.complex128]:
    """写回当前 psinkr 块（agent 显式数据访问：threads 内部写句柄零拷贝写、返回只读视图 / mpi ``PUSH_FIELD``）。

    块标签不变（下次同标签 ``ensure_psinkr`` 不重算，写回内容保留）；长度须等于 ``npt`` 且按
    density slab 布局（先 ``ensure_psinkr`` 取基线时的同一布局）。
    """
    require_psinkr(session)
    owner = _owner(session)
    array = np.asarray(values, dtype=np.complex128).reshape(-1)
    if _track(owner) == "threads":
        context = getattr(owner, "_context", None)
        if context is None:
            raise RuntimeError("threads 轨会话缺 CpuCalculationContext（未完成构造？）")
        # 内部写句柄：pybind writeable=True（ADR-0072 D5：对外访问器恒只读，写经 push）。
        view = np.asarray(
            context.psinkr(writeable=True), dtype=np.complex128
        ).reshape(-1)
        if array.size != view.size:
            raise ValueError(f"push_psinkr 长度 {array.size} != psinkr 槽长 {view.size}（npt）")
        view[...] = array
        view.setflags(write=False)
        return view
    owner._write("psinkr", None, array)  # type: ignore[attr-defined]
    return array


def invalidate_psinkr(session: object, ik: int | None = None) -> None:
    """显式作废 psinkr 块（tag + 就绪位清零；下次 ensure 必重 iFFT）。

    契约：threads 零拷贝视图**就地修改** ``wfc(ik)`` 后无法自动探测 ⇒ 必须调本函数（或重新
    ``push_wfc``）；不调用则 ``ensure_psinkr`` 按旧标签返回旧块（**静默陈旧**，禁止）。``ik``
    缺省 = 全部 k 的 ``wfc_version`` 递增。
    """
    owner = _owner(session)
    track = _track(owner)
    if track == "gpu":
        raise _unsupported_gpu()
    if track not in ("threads", "mpi"):
        raise NotImplementedError(
            f"invalidate_psinkr 不支持的 backend {track!r}（只 threads / mpi）"
        )
    versions = _versions(owner)
    if ik is None:
        for key in range(int(getattr(owner, "nk", 0) or 0)):
            versions[int(key)] = int(versions.get(int(key), 0)) + 1
    else:
        key = int(ik)
        versions[key] = int(versions.get(key, 0)) + 1
    if track == "threads":
        context = getattr(owner, "_context", None)
        if context is None:
            raise RuntimeError("threads 轨会话缺 CpuCalculationContext（未完成构造？）")
        context.invalidate_psinkr()
    else:
        # MPI：版本递增使下次 ensure 的标签必失配（服务端重算）；清 READY_PSINKR 位缓存。
        owner._metadata_cache = None  # type: ignore[attr-defined]
    setattr(owner, _STATE_ATTR, None)


class PsinkrOps:
    """psinkr 惰性驻留块面的 1:1 委托 mixin（公开入口是 ``Session`` facade；**无状态**）。

    只把 ``ensure_psinkr`` / 描述符 / ``invalidate_psinkr`` / 读（``psinkr``）/ 写回
    （``push_psinkr``）转发到本模块；无实例状态、无内存、无 RAII。
    """

    @property
    def psinkr_ready(self) -> bool:
        """psinkr 块**有效**（已 ensure 且驻留就绪且标签 ``wfc_version`` 与当前一致）。"""
        return _psinkr_valid(_owner(self))

    def ensure_psinkr(self, ik: int, iband: int) -> NDArray[np.complex128]:
        """见 :func:`adm.session.ensure_psinkr`（惰性触发某 (n,k) 的实空间 ψ iFFT）。"""
        return ensure_psinkr(self, ik, iband)

    def psinkr_descriptor(self) -> dict[str, object]:
        """psinkr 块描述符（标签 / 网格 / 字节 / iFFT 计数；不触发重算）。"""
        return psinkr_descriptor(self)

    def invalidate_psinkr(self, ik: int | None = None) -> None:
        """见 :func:`adm.session.invalidate_psinkr`（显式作废；就地改 wfc 视图后必调）。"""
        invalidate_psinkr(self, ik)

    def psinkr(self) -> NDArray[np.complex128]:
        """当前 psinkr 块（density slab 布局一维 ``complex128``；标签失配 ⇒ 重算非错误）。"""
        return read_psinkr(self)

    def push_psinkr(self, values: object) -> NDArray[np.complex128]:
        """写回当前 psinkr 块（agent 显式数据访问；threads 零拷贝视图 / mpi ``PUSH_FIELD``）。"""
        return push_psinkr(self, values)
