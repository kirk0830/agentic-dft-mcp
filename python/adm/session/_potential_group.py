"""势组（potential group）编辑/盒势表示的**会话级寿命槽** + 三写事件版本（wave-23/C7，ADR-0074）。

**一句话**：编辑/盒路线势组（``_combine_summed``）的势表示 ``total_g`` 与实空间
``V(r)=FFT⁻¹[total_g]`` 的不变周期是**势版本**（势输入不变则跨 act 不变），不是 act。本模块
把它从 C1 act 作用域缓存迁出为 **Python impl 会话级槽**（ADR-0074 D3，非 C++：编辑路 V(r) 是
numpy C-order 全网格，与驻留 density-slab 布局不同基），键 = ``(kinds, strategies,
potential_version)``（**去 ik 单份**，势操作数真不消费 ik，I23/B15 逐位核验）。

**三写事件（ADR-0074 D5，ADR-0072 D2）**：``vh``（``push_vh_g``）、``vxc``（``push_vxc_grid``，
住 impl 独立于 facade ``_vxc_state`` 代际戳）、``vloc_lr_write``（``push_vloc_lr_g`` 活表直写，
保留 agent 干预缝）。写点先与上次内容摘要比对，**内容变化才 bump**（同值重入不 bump）；
版本计数器住 owner impl 小 dict（沿 C6 ``_box_versions`` 先例）。作废点：``setup`` / ``clean``
重置三版本与槽（与盒就绪位同位防 ABA）；``allocate_potential`` 重置 ``vh``/``vxc`` 版本
（``vh_g``/``vxc_grid`` 槽重建零初始化）并作废槽。

**键的势版本分量**（纯标量/串，零每 act 全表哈希）：三写版本 + ``vloc_g`` 写点记录摘要（C5）
+ ``positions_version``（C6a）；含盒依赖势操作数时再消费 ``require_box_cache`` 守卫（声明/几何/
球格点版本）与 C6a vloc_lr 判据分量（``_vloc_lr_parts``）+ 写版本。命中路径**仍重放**叶子 act
的守卫（盒守卫 / vloc_lr 判据 / 阶段 A 边界），不因复用而跳过陈旧检查。

**失效与预算（ADR-0074 D4/D6）**：键 mismatch ⇒ **删旧 entry 再重建**（版本切换即删，不保留
历史，roadmap §5「一个当前合法版本」）；预算上限 = 一个当前合法版本 entry
（``2*16*npt`` B，B15 实测峰值），超限拒绝缓存/降级回退每 act 构建（不无限外延）；构建瞬时段
（scatter 缓冲 / FFT 临时）构建后释放，不计入 retained/peak。禁缓存变化量（trial ψ/ρ/Hψ）。

**组装戳（C14/T2，沿用 ADR-0074 版本语义，非第二套失效机制）**：``potential_grid()`` 成功后在
impl 记组装时势版本戳（:func:`note_potential_grid`）；编辑路势组槽 miss 且默认项序匹配时，
``potential_grid_fresh`` 为真则借驻留 ``V(r)``（gather 桥）免第二份 NumPy IFFT，戳缺失/陈旧
（含未组装、任一写点/组装后势变化）⇒ 回落原 NumPy 路。戳随重置函数同位作废。

**owner 与数据面（ADR-0056）**：槽 owner = Python impl（``ThreadsSession`` / ``MpiSession``）；
GPU 轨不改（``_gpu/*`` 未动，H8 不入 GPU scope）——非 threads/mpi 轨不建槽（回退每 act 构建，
数值不变）。只读/写回/干预缝与只读出口（C5）不变。
"""

from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING

import numpy as np

from ._box_cache import require_box_cache
from ._boxes.geometry import (
    box_geometry_version_of,
    declaration_version_of,
    positions_version_of,
    sphere_version_of,
)
from ._expression_box import _require_stage_a
from ._layout import density_rows, gather_rows

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

__all__ = [
    "borrow_resident_potential_grid",
    "note_potential_grid",
    "note_potential_write",
    "potential_grid_fresh",
    "potential_group_budget_bytes",
    "potential_group_descriptor",
    "potential_group_key",
    "potential_group_lookup",
    "potential_group_store",
    "potential_version_of",
    "reset_potential_slot",
    "reset_potential_state",
    "reset_potential_versions",
]

#: 会话级势组槽（owner = impl，dict；``None`` = 已作废/未接线；``reset`` 置 ``None``）。
_SLOT_ATTR = "_potential_group_slot"
#: 三写事件版本计数器小 dict（字段：``vh`` / ``vxc`` / ``vloc_lr_write``）。
_VERSIONS_ATTR = "_potential_versions"
#: 三写事件最近一次内容摘要（内容比对后才 bump；小串，不存数组）。
_FINGERPRINTS_ATTR = "_potential_write_fps"
#: 驻留 V(r) 组装戳（``potential_grid()`` 成功后的势版本 token；借路新鲜度门，C14）。
_GRID_STAMP_ATTR = "_potential_grid_stamp"
#: 势组写点版本字段全集（顺序即文档/测试口径）。
VERSION_FIELDS: tuple[str, ...] = ("vh", "vxc", "vloc_lr_write")
#: 单 entry 每格点字节：``total_g`` + ``V(r)`` 各 complex128 = 2×16 B。
_ENTRY_BYTES_PER_POINT = 2 * 16

#: 盒依赖势操作数数量（节流判定用：``requires`` 含 ``"boxes"`` 的注册表事实）。
_BOX_GROUP = "boxes"
#: 默认表达式的势组项序与策略（= ``_expression.DEFAULT_ITEMS`` 的 potential 组成员；借路命中口径，
#: C14/T1 裁决：按默认势组项序 ``("vloc","vh","vxc")`` 语义匹配，非驻留求和序）。
_DEFAULT_POTENTIAL_ITEMS: tuple[tuple[str, str], ...] = (
    ("vloc", "reciprocal"),
    ("vh", "reciprocal"),
    ("vxc", "reciprocal"),
)


def _owner(session: object) -> object:
    """取 backend 实现对象（facade → ``_impl``；实现对象原样返回）。"""
    return getattr(session, "_impl", session)


def _track(owner: object) -> str:
    return str(getattr(owner, "backend", ""))


def _slot_enabled(owner: object) -> bool:
    """会话级槽只服务 threads / mpi 轨（GPU 未接线 BUMP 写点 ⇒ 不建槽，回退每 act 构建）。"""
    return _track(owner) in ("threads", "mpi")


def _point_count(owner: object) -> int:
    return (
        int(getattr(owner, "ngrid_x", 0) or 0)
        * int(getattr(owner, "ngrid_y", 0) or 0)
        * int(getattr(owner, "ngrid_z", 0) or 0)
    )


# ---- 三写事件版本计数器（owner 小 dict，沿 C6 ``_box_versions`` 先例） ---------------------


def potential_version_of(owner: object, field: str) -> int | None:
    """当前势写点版本号（``None`` = 槽未接线/未写点/已作废）。"""
    versions = getattr(owner, _VERSIONS_ATTR, None)
    if not isinstance(versions, dict):
        return None
    value = versions.get(str(field))
    return None if value is None else int(value)


def _content_digest(values: object) -> str:
    """内容摘要：sha256(shape 串 + dtype 串 + C 连续字节)（跨轨确定；小串不进 live 峰）。"""
    data = np.ascontiguousarray(np.asarray(values))
    digest = hashlib.sha256()
    digest.update(str(data.shape).encode("ascii"))
    digest.update(str(data.dtype).encode("ascii"))
    digest.update(data.tobytes())
    return digest.hexdigest()


def note_potential_write(owner: object, field: str, values: object) -> None:
    """势写点成功后的写事件：与上次内容摘要比对，**内容变化才 bump**（同值重入不 bump）。"""
    key = str(field)
    if key not in VERSION_FIELDS:
        raise ValueError(f"未知势写点字段 {key!r}：只支持 {', '.join(VERSION_FIELDS)}")
    fingerprint = _content_digest(values)
    fingerprints = getattr(owner, _FINGERPRINTS_ATTR, None)
    if not isinstance(fingerprints, dict):
        fingerprints = {}
        setattr(owner, _FINGERPRINTS_ATTR, fingerprints)
    if fingerprints.get(key) == fingerprint:
        return
    versions = getattr(owner, _VERSIONS_ATTR, None)
    if not isinstance(versions, dict):
        versions = {}
        setattr(owner, _VERSIONS_ATTR, versions)
    versions[key] = int(versions.get(key, 0)) + 1
    fingerprints[key] = fingerprint


def reset_potential_versions(
    owner: object, fields: Sequence[str] | None = None
) -> None:
    """``setup`` / ``clean``（全三版本）或 ``allocate_potential``（``vh``/``vxc``）：版本作废。

    作废同时清内容摘要（槽重建零初始化 ⇒ 下一次写点视为首次写点 bump）；`fields=None` 时为
    全三字段。与槽作废（:func:`reset_potential_slot`）同批调用防 ABA。
    """
    targets = VERSION_FIELDS if fields is None else tuple(str(field) for field in fields)
    versions = getattr(owner, _VERSIONS_ATTR, None)
    if isinstance(versions, dict):
        for field in targets:
            versions.pop(field, None)
    fingerprints = getattr(owner, _FINGERPRINTS_ATTR, None)
    if isinstance(fingerprints, dict):
        for field in targets:
            fingerprints.pop(field, None)
    setattr(owner, _GRID_STAMP_ATTR, None)  # 势版本变化 ⇒ 驻留 V(r) 组装戳作废


def reset_potential_slot(owner: object) -> None:
    """作废会话级势组槽（``setup`` / ``clean`` / ``allocate_potential``；entry+计数全清）。"""
    setattr(owner, _SLOT_ATTR, None)
    setattr(owner, _GRID_STAMP_ATTR, None)


def reset_potential_state(owner: object) -> None:
    """``setup`` / ``clean`` 同位作废：三写版本 + 会话槽（与盒就绪位/reset_box_versions 同位）。"""
    reset_potential_versions(owner)
    reset_potential_slot(owner)


# ---- 键与守卫（纯标量/串复合；零每 act 全表哈希） -----------------------------------------


def _vloc_g_token(owner: object) -> str:
    """``vloc_g`` 写点记录摘要（C5；无写点 ⇒ 常量串，**不**每 act 现算全表哈希/分配）。"""
    from ._vloc_lr import _VLOC_G_FP_ATTR  # noqa: PLC0415（避开导入环）

    recorded = getattr(owner, _VLOC_G_FP_ATTR, None)
    return "unwritten" if recorded is None else str(recorded)


def _boxes_required(kinds: Sequence[str], strategies: Sequence[str]) -> bool:
    """势组是否含盒依赖操作数（registry 事实：策略 ``requires`` 含 ``"boxes"``）。"""
    from ._expression_kinds import kind_requires  # noqa: PLC0415（避开导入环）

    return any(
        _BOX_GROUP in kind_requires(str(kind), str(strategy))
        for kind, strategy in zip(kinds, strategies)
    )


def _replay_leaf_guards(session: object, ik: int) -> dict[str, object]:
    """命中/构建前重放盒依赖势操作数的叶子守卫（等价于 ``vloc_lr_reciprocal`` 前置）。

    顺序与叶子 act 一致：阶段 A 边界（Γ 点 + 正交胞）→ 盒缓存守卫
    （``require_box_cache``：声明/几何/球格点版本 + 位置）→ vloc_lr 判据守卫
    （``require_vloc_lr_g``：就绪位 + C6a 判据分量）。今天 ``requires`` 含 ``"boxes"`` 的势组
    kind 唯一 = ``vloc_lr``（注册表事实；新增盒依赖势 kind 须在此补其叶子前置）。
    """
    from ._vloc_lr import require_vloc_lr_g  # noqa: PLC0415（避开导入环）

    _require_stage_a(session, ik, "vloc_lr", "reciprocal", "kind='vloc'（纯倒空间 vloc）")
    boxes = require_box_cache(session)
    require_vloc_lr_g(session, box_consumption=True)
    return boxes


def _potential_version_token(owner: object) -> tuple[object, ...]:
    """当前势版本分量（三写版本 + ``vloc_g`` 写点摘要 + ``positions_version``；纯标量/串）。"""
    return (
        potential_version_of(owner, "vh"),
        potential_version_of(owner, "vxc"),
        _vloc_g_token(owner),
        positions_version_of(owner),
    )


def note_potential_grid(session: object) -> None:
    """驻留势组 assembly 写点：记组装时势版本戳（借路新鲜度门；沿用 ADR-0074 版本语义）。"""
    owner = _owner(session)
    setattr(owner, _GRID_STAMP_ATTR, _potential_version_token(owner))


def potential_grid_fresh(session: object) -> bool:
    """驻留 V(r) 借路门：threads/mpi 轨且有戳且戳 == 当前势版本（戳缺失/陈旧 ⇒ ``False``）。"""
    owner = _owner(session)
    if not _slot_enabled(owner):
        return False
    stamp = getattr(owner, _GRID_STAMP_ATTR, None)
    return stamp is not None and tuple(stamp) == _potential_version_token(owner)


def borrow_resident_potential_grid(
    session: object, kinds: Sequence[str], strategies: Sequence[str]
) -> NDArray[np.complex128] | None:
    """默认势组表达式且驻留 ``V(r)`` 新鲜时借驻留组装 ``V(r)``（gather 桥 slab→C-order，
    ADR-0076 D1）；否则 ``None``（回落原 NumPy IFFT 路）。"""
    members = tuple((str(kind), str(strategy)) for kind, strategy in zip(kinds, strategies))
    if members != _DEFAULT_POTENTIAL_ITEMS or not potential_grid_fresh(session):
        return None
    return np.asarray(
        gather_rows(
            np.asarray(session.potential_grid_field(), dtype=np.complex128),  # type: ignore[attr-defined]
            density_rows(session),  # type: ignore[arg-type]
        ),
        dtype=np.complex128,
    )


def potential_group_key(
    session: object, ik: int, kinds: Sequence[str], strategies: Sequence[str]
) -> tuple[object, ...]:
    """势组键 = ``(kinds, strategies, potential_version)``（**去 ik 单份**，跨 k 逐位一致）。

    ``potential_version`` 分量：三写版本 + ``vloc_g`` 记录摘要 + ``positions_version``；盒依赖
    操作数时另含重放守卫 + C6a vloc_lr 判据分量 + 声明/几何/球格点三计数器。全为标量/串
    （零每 act 全表哈希）；``ik`` 只用于阶段 A 边界守卫，**不入键**（ik 收敛单份）。
    """
    owner = _owner(session)
    kind_tuple = tuple(str(kind) for kind in kinds)
    strategy_tuple = tuple(str(strategy) for strategy in strategies)
    tokens: list[object] = list(_potential_version_token(owner))
    if _boxes_required(kind_tuple, strategy_tuple):
        from ._vloc_lr import _vloc_lr_parts  # noqa: PLC0415（避开导入环）

        boxes = _replay_leaf_guards(session, int(ik))
        parts = _vloc_lr_parts(session, boxes, owner)
        tokens.extend(
            [
                str(parts["positions_fingerprint"]),
                int(parts["s1_key"]),
                str(parts["vloc_g_fingerprint"]),
                potential_version_of(owner, "vloc_lr_write"),
                declaration_version_of(owner),
                box_geometry_version_of(owner),
                sphere_version_of(owner),
            ]
        )
    return (kind_tuple, strategy_tuple, tuple(tokens))


# ---- 会话槽：查找 / 存储 / 预算 / 计数 ----------------------------------------------------


def potential_group_budget_bytes(owner: object) -> int:
    """预算上限 = 一个当前合法版本 entry（``2*16*npt`` B；ADR-0074 D6 用户裁决，B15 峰值）。"""
    return _ENTRY_BYTES_PER_POINT * _point_count(owner)


def _state(owner: object) -> dict[str, object]:
    """槽状态 dict（惰性建）：``entry`` + 命中/未中/拒绝计数 + 峰值保留字节。"""
    state = getattr(owner, _SLOT_ATTR, None)
    if not isinstance(state, dict):
        state = {
            "entry": None,
            "hits": 0,
            "misses": 0,
            "refused": 0,
            "peak_retained_bytes": 0,
        }
        setattr(owner, _SLOT_ATTR, state)
    return state


def potential_group_lookup(session: object, key: tuple[object, ...]) -> dict[str, object] | None:
    """按槽同键命中复用；键 mismatch ⇒ **删旧 entry**（版本切换即删，不保留历史）并返回 ``None``。

    非 threads/mpi 轨（GPU/未知）不建槽（返回 ``None`` ⇒ 调用方每 act 构建，数值不变）。
    """
    owner = _owner(session)
    if not _slot_enabled(owner):
        return None
    state = _state(owner)
    entry = state.get("entry")
    if isinstance(entry, dict) and int(entry["bytes"]) > potential_group_budget_bytes(owner):
        state["entry"] = None  # 预算下调后不再保留超限 entry
        entry = None
    if isinstance(entry, dict) and entry["key"] == key:
        state["hits"] = int(state["hits"]) + 1
        return entry
    state["misses"] = int(state["misses"]) + 1
    state["entry"] = None
    return None


def potential_group_store(
    session: object,
    key: tuple[object, ...],
    total_g: NDArray[np.complex128],
    potential_grid: NDArray[np.complex128],
    npt: int,
) -> None:
    """存入当前版本 entry（单份）；超预算则拒绝缓存/降级（不无限外延）；峰值按计数法记账。"""
    owner = _owner(session)
    if not _slot_enabled(owner):
        return
    state = _state(owner)
    entry_bytes = _ENTRY_BYTES_PER_POINT * int(npt)
    if entry_bytes > potential_group_budget_bytes(owner):
        state["refused"] = int(state["refused"]) + 1
        state["entry"] = None
        return
    state["entry"] = {
        "key": key,
        "total_g": total_g,
        "potential_grid": potential_grid,
        "bytes": entry_bytes,
    }
    state["peak_retained_bytes"] = max(int(state["peak_retained_bytes"]), entry_bytes)


def potential_group_descriptor(session: object) -> dict[str, object]:
    """势组会话槽描述符（键表仅元数据/计数/字节；**不**触发构建或守卫）。

    保留字节（``retained_bytes``）与峰值（``peak_retained_bytes``）分列、均为逻辑公式
    ``2*16*npt``；构建瞬时段（scatter 缓冲 / FFT 临时）构建后释放，不计入两列。
    """
    owner = _owner(session)
    raw = getattr(owner, _SLOT_ATTR, None)
    state = raw if isinstance(raw, dict) else {}
    entry = state.get("entry")
    npt = _point_count(owner)
    entry_bytes = _ENTRY_BYTES_PER_POINT * npt
    retained = int(entry["bytes"]) if isinstance(entry, dict) else 0
    return {
        "owner": "python_impl_session_slot",
        "enabled": bool(_slot_enabled(owner)),
        "entries": 1 if isinstance(entry, dict) else 0,
        "hits": int(state.get("hits", 0)),
        "misses": int(state.get("misses", 0)),
        "refused": int(state.get("refused", 0)),
        "entry_bytes": int(entry_bytes),
        "retained_bytes": int(retained),
        "peak_retained_bytes": int(state.get("peak_retained_bytes", 0)),
        "budget_bytes": int(potential_group_budget_bytes(owner)),
        "npt": int(npt),
        "bytes_formula": "2 * 16 * npt（total_g + potential_grid，均 (npt,) complex128）",
        "transient_note": "构建瞬时段（scatter 缓冲/FFT 临时）构建后释放，不计入 retained/peak",
    }
