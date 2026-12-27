"""GPU 轨 ``kb_p`` 静态 host 快照缓存（ADR-0080 A1，type-register T016-a）。

``kb_p``（SCF 迭代不变的几何派生投影子）的 host 快照原先每代经 ``_snapshot("kb_p", ik)`` 重传；
这里把快照缓存在 :class:`~adm.session._gpu.workspace.GpuWorkspace` 的**显式驻留槽**
``kb_p_host_slots``（逐 k ``(版本键, 只读 numpy 快照)``），版本键 ``kb_p_host_version`` 在
setup/rebind/clean/``allocate_kb``/``kb_p`` 设备写入处递增作废（旧槽不再命中）——沿 ADR-0056 §11
「SCF 不变基础设施」，**非**全局/线程局部隐藏缓存（状态全在 workspace，``clean`` 一并清空）。

落点沿 :mod:`adm.session._gpu.box_cache` 先例：free function 操作 workspace 槽位状态，workspace
只持字段（ADR-0028 尺寸门）；host 快照是只读 numpy，不进 device 字节账。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .workspace import GpuWorkspace


def invalidate_kb_p_host(workspace: GpuWorkspace) -> None:
    """作废 ``kb_p`` host 快照缓存（版本键 +1；旧槽不再命中）。"""
    workspace.kb_p_host_version += 1


def kb_p_host_slot(workspace: GpuWorkspace, index: int) -> Any | None:
    """取版本键仍有效的第 ``index`` 个 kb_p host 快照；无有效槽即 ``None``。"""
    slots = workspace.kb_p_host_slots
    key = int(index)
    if not 0 <= key < len(slots):
        return None
    version, stored = slots[key]
    return stored if version == int(workspace.kb_p_host_version) else None


def store_kb_p_host(workspace: GpuWorkspace, index: int, values: Any) -> None:
    """登记第 ``index`` 个 kb_p host 快照（记当前版本键；槽按需增长）。"""
    key = int(index)
    if key < 0:
        raise IndexError(f"kb_p host 快照槽下标须非负（收到 {key}）")
    slots = workspace.kb_p_host_slots
    while len(slots) <= key:
        slots.append((-1, None))
    slots[key] = (int(workspace.kb_p_host_version), values)
