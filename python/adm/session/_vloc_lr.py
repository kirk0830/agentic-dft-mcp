"""vloc_lr_g —— 长程局域势 G 空间表 setup 一次驻留（wave-22/B2b，ADR-0064 D6.5 / 设计问 5.1）。

**一句话**：``init_vloc_lr_g`` 在 setup 链里**一次**让驻留侧构建长程局域势 G 表并驻留新槽
``vloc_lr_g``（ng_density ``complex128``，沿 ``vloc_g`` 槽模式）：

    V_lr(G) = vloc_g(G) − Σ_a e^{−iG·τ_a}·v̂_sr,κ(a)(|G|)/Ω
            = vloc_g(G) − (1/Ω)·Σ_κ S_κ(G)·v̂_sr,κ(|G|)

其中 ``S_κ(G) = Σ_{a∈κ} e^{−iG·τ_a}`` 消费**既有结构因子机器**（C++ ``calc_structure_factor``，
与 ``_staging.py::_vloc_from_tables`` 同式；禁第二套相位求和），``v̂_sr,κ(q) = 4π∫ v_sr,κ(r)·
sinc(qr)·r²dr`` 由 B2a S1 v_sr 样条在 C++ setup 求积（``calc_short_radial_fourier``；禁第二套
径向 FT / 禁每 act 求积）；**``1/Ω`` = G 空间系数归一化**（与 ``vloc_g`` 的 ``(4π/Ω)`` 口径
一致；范围分离恒等式 ``V_sr(G)+V_lr(G)=vloc_g(G)`` 由它闭合——卡面公式省略了该归一化因子，
实现以物理口径与恒等式门为准，见自测记录披露项）。**整个 V_lr(G) 是几何量**（positions /
赝势 / 声明决定）⇒ setup 一次、指纹失效；act = 纯 G 空间逐点乘（本卡**不接 act 消费方**，
B5 接）。

**驻留侧就地构建（ADR-0056 §9 / §11）**：MPI 只下行 ``key``（u64 指纹，``OP_PREPARE_VLOC_LR``）；
大表在驻留侧按本 rank 的 density G 行就地算（无 host 大数组下行/往返）。逐行 pointwise、固定求和
序 ⇒ 结果与 rank 数**逐位无关**。threads 轨同一 C++ 代码（同进程 context）。

**失效（D10 无布尔 stale 旗标；ADR-0072 D1/D2 写点事件化）**：判据分量 = ``positions_version``
（写点计数器；槽 ``None`` 时回退既有内容哈希，D3）‖ ``s1_key`` ‖ ``vloc_g`` 写点记录摘要（两轨
统一读 C5 ``record_vloc_g_write``，无写点 ⇒ 全零表摘要先例）。任一变化 ⇒ 消费入口
（``require_vloc_lr_g`` / ``vloc_lr_g`` 读 / 写回）显式 ``RuntimeError`` 指路 setup 链
（``allocate_boxes`` → ``init_box_cache`` → ``init_vloc_lr_g``）；同值写回不误报；
``init_vloc_lr_g`` 同 key **跳过重算**（计量硬门 = ``build_count`` 不变；u64 key 由版本/存串复合
经微哈希截 63 位，跨轨同一函数复合）。setup / clean / ``prepare_potential`` / ``prepare_forces`` /
``prepare_boxes`` / ``prepare_pwproj`` / S1 重建由驻留侧就绪位作废。

**数据面（既有 ``inspect_field`` / ``push_field``；不新造数据面）**：新场 ``vloc_lr_g``
（0x0043，DENSITY 归并口径）；threads 零拷贝驻留视图 / MPI FETCH 归并快照 / GPU 显式快照
（device 槽在 ``potential`` 组）；``push_vloc_lr_g`` = 显式写回（agent 方法开发）。描述符
（``vloc_lr_g_descriptor``）只有标量/小元数据。

**GPU 轨（wave-25/G6a；ADR-0078 D3/D9）**：``init_vloc_lr_g`` 的 gpu 支在 device 上按同一
公式建表（``_gpu/box_vloc_act.py:prepare_vloc_lr``：v̂_sr,κ 径向 sinc FT 的分段 8 点
Gauss–Legendre 求积 + S_κ 结构因子 + 减法全 cupy device，cupy 建表视同下沉）；``vloc_g``
写点事件经 ``record_vloc_g_write`` 进指纹（``_gpu/accessors.py:push_vloc_g``），失效判据
分量与 threads/mpi 同一 ``_vloc_lr_key``。act 零 FFT 直读驻留 device 槽。

**类型审问（ADR-0010）**：不新建数据/容器/资源类型本体——描述符为 plain dict；``VlocLrOps``
是无状态 1:1 委托 mixin；C++ 侧复用既有 ``Buffer<complex<double>>`` / ``CpuCalculationContext``。
"""

from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING

import numpy as np

from ._box_cache import require_box_cache
from ._boxes.geometry import _current_positions, positions_fingerprint, positions_version_of
from ._potential_group import note_potential_write

if TYPE_CHECKING:
    from numpy.typing import NDArray

__all__ = [
    "VlocLrOps",
    "init_vloc_lr_g",
    "record_vloc_g_write",
    "require_vloc_lr_g",
    "vloc_lr_g_descriptor",
]

#: 会话实现对象上的描述符槽名（Python 小元数据；大表在驻留侧）。
_DESCRIPTOR_ATTR = "_vloc_lr_descriptor"
#: MPI 轨最近一次成功写回的 ``vloc_g`` 内容指纹（threads 轨直接读零拷贝视图，不用本槽）。
_VLOC_G_FP_ATTR = "_vloc_g_fingerprint"


def _owner(session: object) -> object:
    """取 backend 实现对象（facade → ``_impl``；实现对象原样返回）。"""
    return getattr(session, "_impl", session)


def _track(owner: object) -> str:
    return str(getattr(owner, "backend", ""))


def complex_fingerprint(values: object) -> str:
    """复数驻留表内容指纹：sha256(shape 字符串 + complex128 C 连续字节)（跨轨确定）。"""
    data = np.ascontiguousarray(np.asarray(values, dtype=np.complex128))
    digest = hashlib.sha256()
    digest.update(str(data.shape).encode("ascii"))
    digest.update(data.tobytes())
    return digest.hexdigest()


def record_vloc_g_write(owner: object, values: object) -> None:
    """``push_vloc_g`` 写点成功后记内容指纹（threads/mpi 两轨统一；消费守卫零现算/零 fetch 依据）。"""
    setattr(owner, _VLOC_G_FP_ATTR, complex_fingerprint(values))


#: 失效判据分量（消费守卫逐分量比对；纯标量/串，无每 act 哈希）。
_KEY_FIELDS = ("positions_version", "positions_fingerprint", "s1_key", "vloc_g_fingerprint")


def _vloc_g_fingerprint(session: object, owner: object) -> str:
    """``vloc_g`` 写点记录摘要（threads/mpi 统一读 C5 ``record_vloc_g_write``；无写点 ⇒ 全零表摘要）。"""
    recorded = getattr(owner, _VLOC_G_FP_ATTR, None)
    if recorded is not None:
        return str(recorded)
    shape = [
        int(getattr(owner, "ngrid_x", 0) or 0),
        int(getattr(owner, "ngrid_y", 0) or 0),
        int(getattr(owner, "ngrid_z", 0) or 0),
    ]
    return complex_fingerprint(np.zeros(shape[0] * shape[1] * shape[2], dtype=np.complex128))


def _vloc_lr_parts(session: object, boxes: dict, owner: object) -> dict[str, object]:
    """当前失效判据分量（纯标量/串比对，无哈希）：positions 版本 ‖ s1_key ‖ vloc_g 记录摘要。

    回退（ADR-0072 D3）：owner 无 ``positions_version`` 槽或槽为 ``None``（未接线/已作废/旧描述符
    代）⇒ positions 分量走既有内容哈希 ``positions_fingerprint(_current_positions(owner))``。
    """
    version = positions_version_of(owner)
    if version is None:
        position_part: object = positions_fingerprint(_current_positions(owner))
    else:
        position_part = f"version:{int(version)}"
    return {
        "positions_version": version,
        "positions_fingerprint": position_part,
        "s1_key": int(boxes["s1_key"]),
        "vloc_g_fingerprint": _vloc_g_fingerprint(session, owner),
    }


def _vloc_lr_key(session: object, boxes: dict, owner: object) -> tuple[int, dict[str, object]]:
    """失效 key = sha256(positions 版本/回退指纹 ‖ s1_key ‖ vloc_g 记录摘要) 截 63 位（codec u64 约束）。"""
    parts = _vloc_lr_parts(session, boxes, owner)
    digest = hashlib.sha256()
    digest.update(b"adm-vloc-lr-v2")
    digest.update(str(parts["positions_fingerprint"]).encode("ascii"))
    digest.update(np.int64(int(parts["s1_key"])).tobytes())
    digest.update(str(parts["vloc_g_fingerprint"]).encode("ascii"))
    key = int.from_bytes(digest.digest()[:8], "little") & ((1 << 63) - 1)
    return key, parts


def _vloc_lr_ready(owner: object) -> bool:
    """驻留槽就绪位（threads = C++ context；mpi = wire ``READY_VLOC_LR``；gpu = workspace 位）。"""
    track = _track(owner)
    if track == "threads":
        context = getattr(owner, "_context", None)
        return bool(getattr(context, "vloc_lr_ready", False)) if context is not None else False
    if track == "mpi":
        from adm.rpc import ops  # noqa: PLC0415（延迟：仅 mpi 轨需要）

        metadata = getattr(owner, "_metadata", None)
        return bool(metadata().ready_mask & ops.READY_VLOC_LR) if callable(metadata) else False
    if track == "gpu":
        workspace = getattr(owner, "_workspace", None)
        return bool(
            workspace is not None
            and workspace.ready("potential")
            and getattr(workspace, "vloc_lr_ready", False)
        )
    return False


def _grid_meta(owner: object) -> tuple[list[int], int, int]:
    shape = [
        int(getattr(owner, "ngrid_x", 0) or 0),
        int(getattr(owner, "ngrid_y", 0) or 0),
        int(getattr(owner, "ngrid_z", 0) or 0),
    ]
    npt = shape[0] * shape[1] * shape[2]
    return shape, int(npt), int(npt) * 16


def init_vloc_lr_g(session: object) -> dict[str, object]:
    """setup 链一次构建并驻留长程局域势 G 表 ``vloc_lr_g``（threads / mpi / gpu）。

    顺序契约：``setup`` → ``allocate_eigensolve`` / ``allocate_kb`` → ``allocate_forces`` →
    ``set_positions_charges`` → ``init_pwproj_tables`` → ``allocate_boxes`` →
    ``init_box_cache``（S1 v_sr 样条就绪）→ ``allocate_potential`` + ``vloc_g`` push
    （``calc_vh_vloc_vxc`` 或 ``push_vloc_g``）→ **``init_vloc_lr_g``**。

    key 不变（positions / s1_key / vloc_g 内容都没变）⇒ 驻留侧**跳过重算**（不增 ``build_count``）。
    GPU 轨（G6a）在 device 上建表（``_gpu/box_vloc_act.py``；直取驻留 device 槽，零新 FFT），
    描述符另记 ``vram_bytes`` / ``peak_vram_bytes``（显存入账）。
    返回本次描述符（同 :func:`vloc_lr_g_descriptor`）。
    """
    owner = _owner(session)
    track = _track(owner)
    if track not in ("threads", "mpi", "gpu"):
        raise NotImplementedError(
            f"init_vloc_lr_g 不支持的 backend {track!r}（只 threads / mpi / gpu）"
        )
    boxes = require_box_cache(session)  # B1 指纹 + 盒缓存就绪/指纹守卫
    if not bool(getattr(owner, "potential_ready", False)):
        raise RuntimeError(
            "init_vloc_lr_g 需要 potential 组（vloc_g 槽）：先 allocate_potential 并 push vloc_g"
            "（calc_vh_vloc_vxc 或 push_vloc_g）"
        )
    if not bool(getattr(owner, "forces_ready", False)):
        raise RuntimeError(
            "init_vloc_lr_g 需要 forces 组（positions 槽）：先 allocate_forces + set_positions_charges"
        )
    key, parts = _vloc_lr_key(session, boxes, owner)
    accounting: dict[str, int] = {}
    if track == "gpu":
        from ._gpu.box_vloc_act import prepare_vloc_lr  # noqa: PLC0415

        workspace = owner._open_workspace()  # type: ignore[attr-defined]
        build_count = int(prepare_vloc_lr(session, workspace, descriptor=boxes, key=int(key)))
        accounting = {
            "vram_bytes": int(workspace.vram_bytes()),
            "peak_vram_bytes": int(workspace.peak_vram_bytes()),
        }
    elif track == "threads":
        context = getattr(owner, "_context", None)
        if context is None:
            raise RuntimeError("threads 轨会话缺 CpuCalculationContext（未完成构造？）")
        build_count = int(context.prepare_vloc_lr(int(key)))
    else:
        from adm.rpc import ops  # noqa: PLC0415（延迟：仅 mpi 轨需要）

        _status, reply = owner._open(ops.OP_PREPARE_VLOC_LR, [int(key)])  # type: ignore[attr-defined]
        build_count = int(reply[0])
        owner._metadata_cache = None  # type: ignore[attr-defined]  # READY_VLOC_LR 位刷新
    shape, npt, nbytes = _grid_meta(owner)
    descriptor: dict[str, object] = {
        "key": int(key),
        "s1_key": int(parts["s1_key"]),
        "positions_version": parts["positions_version"],
        "positions_fingerprint": parts["positions_fingerprint"],
        "vloc_g_fingerprint": parts["vloc_g_fingerprint"],
        "build_count": int(build_count),
        "grid_shape": shape,
        "npt": npt,
        "bytes": nbytes,
        "layout": "density 倒空间行序（含 padding 全网格，FFT 频率序）",
    }
    descriptor.update(accounting)
    setattr(owner, _DESCRIPTOR_ATTR, descriptor)
    return dict(descriptor)


def require_vloc_lr_g(session: object) -> dict[str, object]:
    """vloc_lr_g 消费守卫（描述符 / 读写访问器共用；无布尔 stale 旗标）。

    顺序：盒缓存守卫（B1 positions/声明指纹 → 盒缓存就绪/指纹）→ 驻留槽就绪位（缺 ⇒ 指路
    ``init_vloc_lr_g``）→ 当前判据分量比对（positions 版本/回退指纹 / s1_key / vloc_g 记录摘要
    任一变 ⇒ ``RuntimeError`` 指路 setup 链；纯标量/串比对，无每 act 哈希）。
    """
    owner = _owner(session)
    boxes = require_box_cache(session)
    descriptor = getattr(owner, _DESCRIPTOR_ATTR, None)
    if not _vloc_lr_ready(owner) or not isinstance(descriptor, dict):
        raise RuntimeError(
            "vloc_lr_g 未构建：先按 setup 链调 allocate_boxes + init_box_cache + "
            "allocate_potential/vloc_g push + init_vloc_lr_g(session)"
        )
    if not bool(getattr(owner, "potential_ready", False)) or not bool(
        getattr(owner, "forces_ready", False)
    ):
        raise RuntimeError(
            "vloc_lr_g 需要 potential（vloc_g）与 forces（positions）组：请重跑 setup 链"
        )
    current = _vloc_lr_parts(session, boxes, owner)
    if any(descriptor.get(field) != current[field] for field in _KEY_FIELDS):
        raise RuntimeError(
            "vloc_lr_g 的失效指纹与当前声明不符（positions / s1_key（赝势/rc/eta）/ vloc_g "
            "任一变化）：请按 setup 链重跑 allocate_boxes + init_box_cache + init_vloc_lr_g(session)"
            "（禁静默陈旧/布尔 stale）"
        )
    return descriptor


def vloc_lr_g_descriptor(session: object) -> dict[str, object]:
    """vloc_lr_g 描述符副本（key / 判据分量 / 构建计数 / 网格 / 字节；守卫含分量校验）。"""
    descriptor = require_vloc_lr_g(session)
    copied = dict(descriptor)
    copied["grid_shape"] = list(descriptor["grid_shape"])  # type: ignore[arg-type]
    return copied


def _read_vloc_lr_g(session: object) -> NDArray[np.complex128]:
    """读 vloc_lr_g（threads 零拷贝视图 / mpi 归并快照 / gpu 显式快照；消费守卫含指纹校验）。"""
    require_vloc_lr_g(session)
    owner = _owner(session)
    if _track(owner) == "threads":
        return np.asarray(owner._context.vloc_lr_g(), dtype=np.complex128).reshape(-1)  # type: ignore[attr-defined]
    if _track(owner) == "gpu":
        return np.asarray(owner._snapshot("vloc_lr_g"), dtype=np.complex128).reshape(-1)  # type: ignore[attr-defined]
    return np.asarray(owner._read("vloc_lr_g"), dtype=np.complex128).reshape(-1)  # type: ignore[attr-defined]


def _write_vloc_lr_g(session: object, values: object) -> NDArray[np.complex128]:
    """写 vloc_lr_g（agent 显式数据访问；threads 内部写句柄零拷贝写、返回只读视图 / mpi
    ``PUSH_FIELD`` / gpu device 槽写）。"""
    require_vloc_lr_g(session)
    owner = _owner(session)
    array = np.asarray(values, dtype=np.complex128).reshape(-1)
    if _track(owner) == "threads":
        # 内部写句柄：pybind writeable=True（ADR-0072 D5：对外访问器恒只读，写经 push）。
        view = np.asarray(  # type: ignore[attr-defined]
            owner._context.vloc_lr_g(writeable=True), dtype=np.complex128
        ).reshape(-1)
        if array.size != view.size:
            raise ValueError(
                f"push_vloc_lr_g 长度 {array.size} != vloc_lr_g 槽长 {view.size}（ng_density）"
            )
        view[...] = array
        view.setflags(write=False)
        note_potential_write(owner, "vloc_lr_write", array)  # C7/ADR-0074 D5：活表直写写事件（保留干预缝）
        return view
    if _track(owner) == "gpu":
        owner._store("vloc_lr_g", None, array)  # type: ignore[attr-defined]
        note_potential_write(owner, "vloc_lr_write", array)  # 同上（gpu 轨）
        return array
    owner._write("vloc_lr_g", None, array)  # type: ignore[attr-defined]
    note_potential_write(owner, "vloc_lr_write", array)  # 同上（mpi 轨）
    return array


class VlocLrOps:
    """vloc_lr_g 驻留面的 1:1 委托 mixin（公开入口是 ``Session`` facade；**无状态**）。"""

    @property
    def vloc_lr_g_ready(self) -> bool:
        """vloc_lr_g 槽就绪位（``init_vloc_lr_g`` 之后且未失效）。"""
        return _vloc_lr_ready(_owner(self))

    def init_vloc_lr_g(self) -> dict[str, object]:
        """setup 链一次构建并驻留 ``vloc_lr_g``（见 :func:`adm.session._vloc_lr.init_vloc_lr_g`）。"""
        return init_vloc_lr_g(self)

    def vloc_lr_g_descriptor(self) -> dict[str, object]:
        """vloc_lr_g 描述符（指纹 / 构建计数 / 网格 / 字节；缺表或失效报错）。"""
        return vloc_lr_g_descriptor(self)

    @property
    def vloc_lr_g_build_count(self) -> int:
        """vloc_lr_g 累计构建计数（同 key 不重算计量硬门）。"""
        return int(require_vloc_lr_g(self)["build_count"])

    def vloc_lr_g(self) -> NDArray[np.complex128]:
        """长程局域势 G 表（density 倒空间行序一维 ``complex128``；threads 零拷贝视图）。"""
        return _read_vloc_lr_g(self)

    def push_vloc_lr_g(self, values: object) -> NDArray[np.complex128]:
        """写 ``vloc_lr_g``（agent 显式数据访问；返回值 = 本次写入的只读视图/数组）。"""
        return _write_vloc_lr_g(self, values)
