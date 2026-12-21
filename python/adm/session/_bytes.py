"""会话驻留字节账与字段读取辅助（数据平面原语 ``adm.mcp._data`` 的下沉底座）。

**为什么单独成文件**：字节账按 backend 口径算（threads 逐场实测 ``nbytes`` / gpu device 真值 /
mpi registry 形状估算），是 ``adm.session`` 的会话诊断口径；把它放进 ``adm.mcp._data`` 会让
facade 反向 import ``adm.mcp``（26r 修复 3：下沉后 ``session`` 只依赖 ``adm.mcp._fields``/
``adm.mcp._registry`` 两个纯数据/句柄叶子模块，不成环）。

本模块只提供**读侧辅助**（组就绪探测 / 索引槽枚举 / 公开 reader 取数）与字节账函数，不做
任何数值、不写 SCF 循环、不负责 metadata/工具层。``adm.mcp._data`` 保留同名薄转发以维持既有
导入面（``read_field`` / ``reader_of`` / ``group_ready`` / ``resident_bytes``）。

``resident_bytes`` 口径（**byte**；不是物理量，是内存/显存预算诊断）：

- threads = registry 驱动逐已就绪组的已暴露场累加 ``nbytes``（含逐 k / 逐物种槽；视图零拷贝，
  测量近乎免费；clean 后 0）；
- gpu = device 侧既有真值（``GpuSession.residency_bytes``）；
- mpi = registry 形状规则估算（layout 尺寸场精确；逐物种 ragged 径向表尺寸只在 server 侧，
  本层不为诊断发起数据平面取数 ⇒ **下界**）。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from adm.mcp._fields import (
    GPU,
    KPOINT,
    MPI,
    NBAND,
    NBAND_NGW,
    NATOM,
    NATOM3,
    NGW,
    NGW3,
    NGW_KBRANK,
    NPT,
    NPT3,
    NPT_SPECIES,
    SPECIES,
    THREADS,
    UNIT,
    FieldSpec,
    Sizing,
    element_count,
    exposed_fields,
    itemsize_of,
    reachable,
)
from adm.mcp._registry import NO_READER, RegistryError

if TYPE_CHECKING:
    from numpy.typing import NDArray

#: 组 → 就绪位属性名（facade 的 6 个就绪位；``setup`` 组即 ``setup_done``）。
READY_ATTR: dict[str, str] = {
    "setup": "setup_done",
    "eigensolve": "eigensolve_ready",
    "kb": "kb_ready",
    "rho": "rho_ready",
    "potential": "potential_ready",
    "forces": "forces_ready",
    "stress": "stress_ready",
    "pwproj": "pwproj_ready",
    "boxes": "boxes_ready",
}


def impl_of(session: object) -> object:
    """facade → 其 backend 实现对象（``_facade.py`` 是逐方法 1:1 委托的薄壳）。

    已传实现对象时原样返回。只用于取 backend 专属 affordance（GPU 的 device 真值字节数），
    不参与任何数值路径。
    """
    return getattr(session, "_impl", session)


def group_ready(session: object, group: str) -> bool:
    """该 allocate 组是否已就绪（未 setup / 已 clean / 该轨无此组时一律 False）。"""
    try:
        return bool(getattr(session, READY_ATTR[group], False))
    except NotImplementedError:
        # 无该组的轨：就绪位探测视为未就绪，不抛异常。
        return False


def field_indices(session: object, spec: FieldSpec) -> tuple[int | None, ...]:
    """该场在本 session 上要遍历的索引槽（无索引 ⇒ ``(None,)``）。"""
    if spec.index == KPOINT:
        return tuple(range(int(session.nk)))
    if spec.index == SPECIES:
        return tuple(range(int(session.forces_nspecies)))
    return (None,)


def reader_of(session: object, spec: FieldSpec) -> object:
    """该场公开 reader（不可调用报 ``NO_READER``）。"""
    reader = getattr(session, spec.name, None)
    if not callable(reader):
        raise RegistryError(NO_READER, f"{spec.name!r} 没有公开访问器，不经数据平面取数：{spec.hint}")
    return reader


def read_field(session: object, spec: FieldSpec, index: int | None) -> NDArray[np.generic]:
    """按索引槽取该场当前值（不复制：三轨差异——threads 视图 / mpi 快照 / gpu 副本）。

    只读口径（ADR-0072 D5）：threads 返回的是驻留零拷贝 alias ⇒ 只读（就地写抛 ``ValueError``，
    写经 ``push_<field>``）；mpi/gpu 返回的是 caller-owned 快照副本 ⇒ 仍可写（其修改不回流后端，
    须显式写回）。无公开访问器的场（``potential_g``：三轨都只在内部槽）报 ``NO_READER``，
    不静默返回 None。
    """
    reader = reader_of(session, spec)
    return np.asarray(reader(index) if index is not None else reader())


def resident_bytes(session: object) -> int:
    """驻留缓冲字节账（**byte**；不是物理量，是内存/显存预算诊断）。

    口径按 backend：threads = registry 驱动逐场实测 ``nbytes``（含逐 k/逐物种槽；clean 后 0）；
    gpu = device 侧既有真值（``GpuSession.residency_bytes``）；mpi = registry 形状规则估算
    （layout 尺寸场精确；逐物种 ragged 径向表尺寸只在 server 侧、本层不取数 ⇒ **下界**）。
    """
    backend = str(getattr(session, "backend", ""))
    if backend == GPU:
        return int(impl_of(session).residency_bytes())
    if backend == MPI:
        return estimate_bytes(session)
    if backend == THREADS:
        return measure_bytes(session)
    raise ValueError(f"未知 backend {backend!r}：byte 账只覆盖 threads/mpi/gpu")


def measure_bytes(session: object) -> int:
    """threads 轨：逐已就绪组的已暴露场累加 ``nbytes``（视图零拷贝，测量近乎免费）。"""
    if bool(getattr(session, "closed", False)):
        return 0
    total = 0
    for spec in exposed_fields():
        if not reachable(spec, THREADS) or not group_ready(session, spec.group):
            continue
        for index in field_indices(session, spec):
            try:
                total += int(read_field(session, spec, index).nbytes)
            except RuntimeError:
                # 组就绪但该场还有二级备料门（wave-22/B2a：boxes 组的 S1/S2 盒缓存表须
                # init_box_cache）⇒ 未备料按 0 字节计（不把 status 诊断拖成错误 metadata）。
                continue
    return total


def estimate_bytes(session: object) -> int:
    """mpi 轨：按 registry 形状规则 + 客户端已知标量估算（不做数据平面取数）。"""
    if not group_ready(session, "setup"):
        return 0
    sizing = _sizing_of(session)
    total = 0
    for spec in exposed_fields():
        if not reachable(spec, MPI) or not group_ready(session, spec.group):
            continue
        elements = sum(element_count(spec, sizing, index) for index in field_indices(session, spec))
        total += int(elements) * itemsize_of(spec)
    return total


def _sizing_of(session: object) -> Sizing:
    """从公开标量拼估算上下文（逐 k 球容量取既有布局的标量球长；不做 RPC 取数）。"""
    return Sizing(
        npt=int(session.ngrid_x) * int(session.ngrid_y) * int(session.ngrid_z),
        nband=int(session.nband),
        kb_rank=int(session.kb_rank),
        natom=int(session.forces_natom),
        nspecies=int(session.forces_nspecies),
        ng_w=tuple(int(session.wave_count(ik)) for ik in range(int(session.nk))),
    )


def _estimated_shape(
    spec: FieldSpec, sizing: Sizing, index: int | None
) -> tuple[int, ...] | None:
    """按 shape 规则给本索引槽的精确形状；逐物种槽可为空/ragged ⇒ 本地不可知回 ``None``。"""
    shape = spec.shape
    if spec.index == SPECIES and shape != UNIT:
        return None
    if shape == NPT:
        return (int(sizing.npt),)
    if shape == NPT3:
        return (int(sizing.npt), 3)
    if shape == NPT_SPECIES:
        return (int(sizing.npt),)
    if shape == NBAND:
        return (int(sizing.nband),)
    if shape == NATOM:
        return (int(sizing.natom),)
    if shape == NATOM3:
        return (int(sizing.natom), 3)
    if shape == UNIT:
        return (1,)
    ngw = int(sizing.ng_w[int(index or 0)]) if sizing.ng_w else 0
    if shape == NGW:
        return (ngw,)
    if shape == NGW3:
        return (ngw, 3)
    if shape == NGW_KBRANK:
        return (ngw, int(sizing.kb_rank))
    if shape == NBAND_NGW:
        return (int(sizing.nband), ngw)
    return None
