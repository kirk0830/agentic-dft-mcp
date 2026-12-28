"""hartree_multipole —— 周期 Hartree 多极 Ewald 驻留表的显式数据面（ADR-0089 增补 B1 §5）。

**一句话**：驻留表存于 Python 后端对象 ``_owner(session)`` 的属性 ``_hartree_multipole_store``
（一个 dict；纯 Python 驻留容器，无新 class/dataclass）；本模块只提供**小元数据描述符**与
**显式读回 / 显式写回**自由函数，加一个无状态委托 mixin :class:`HartreeMultipoleOps`
（模式同 :mod:`adm.session._vloc_lr` 的 ``VlocLrOps``）。

- 读回白名单（返回 ``.copy()``，改副本不影响驻留）：``"f_channels"``、``"vsr_coeffs"``、
  ``"vsr_r_v"``、``"free_vsr_coeffs"``、``"free_vsr_r_v"``、``"free_vsr_table"``、``"vg_lr"``、
  ``"g_lr"``、``"vg_base"``、``"g_base"``、``"sr_centers"``、``"free_sr_centers"``。
- 写回白名单（**只开放直接消费量**，禁半同步）：``"vsr_coeffs"``、``"vg_lr"``、``"vg_base"``；
  校验形状与驻留完全一致 + 有限值后写入、``generation += 1``、``externally_modified = True``，
  之后 ``eval_hartree_multipole_on_points`` 立即消费新值；非 ``force=True`` 的 ``init`` 抛
  ``RuntimeError`` 防静默覆盖。
- 未初始化或已关闭：抛可恢复 ``RuntimeError``（不崩进程）。
"""

from __future__ import annotations

import copy

import numpy as np
from numpy.typing import NDArray

#: 后端对象上的驻留 store 属性名（唯一写点）。
_STORE_ATTR = "_hartree_multipole_store"
#: 读回白名单（显式数据访问；返回副本）。
_READ_FIELDS = (
    "f_channels",
    "vsr_coeffs",
    "vsr_r_v",
    "free_vsr_coeffs",
    "free_vsr_r_v",
    "free_vsr_table",
    "vg_lr",
    "g_lr",
    "vg_base",
    "g_base",
    "sr_centers",
    "free_sr_centers",
)
#: 写回白名单（只开放 eval 直接消费量：改后逐位生效，无隐式重算）。
_WRITE_FIELDS = ("vsr_coeffs", "vg_lr", "vg_base")


def _owner(session: object) -> object:
    """取 backend 实现对象（facade → ``_impl``；实现对象原样返回）。"""
    return getattr(session, "_impl", session)


def peek_hartree_multipole(session: object) -> dict | None:
    """驻留 store 只读预览（未 init 返回 ``None``；已关闭抛 ``RuntimeError``）。"""
    owner = _owner(session)
    if bool(getattr(owner, "_closed", False)):
        raise RuntimeError("session 已关闭：hartree_multipole 驻留表不可用")
    store = getattr(owner, _STORE_ATTR, None)
    return store if isinstance(store, dict) else None


def require_hartree_multipole(session: object) -> dict:
    """hartree_multipole 消费守卫：未 init 抛可恢复 ``RuntimeError``（不崩进程）。"""
    store = peek_hartree_multipole(session)
    if store is None:
        raise RuntimeError(
            "hartree_multipole 未初始化：先调 init_hartree_multipole(session, positions=..., "
            "lattice=..., free_mesh_r=..., free_rhoatom=..., fragment_radii=..., ...)"
        )
    return store


def store_hartree_multipole_state(session: object, state: dict, key: str) -> dict[str, object]:
    """写入驻留 store（``build_count`` 递增、``generation`` 保留、清 ``externally_modified``）。

    ``state`` 形状 ``{"arrays": {字段名: ndarray}, "descriptor": {...}}``；返回新 descriptor。
    """
    owner = _owner(session)
    if bool(getattr(owner, "_closed", False)):
        raise RuntimeError("session 已关闭：不能写入 hartree_multipole 驻留表")
    existing = getattr(owner, _STORE_ATTR, None)
    build_count = 1
    generation = 0
    if isinstance(existing, dict):
        old = existing["descriptor"]
        build_count = int(old["build_count"]) + 1
        generation = int(old.get("generation", 0))
    descriptor = dict(state["descriptor"])
    descriptor.update(
        {
            "key": str(key),
            "build_count": build_count,
            "generation": generation,
            "externally_modified": False,
        }
    )
    store = {
        "descriptor": descriptor,
        "arrays": dict(state["arrays"]),
        "externally_modified": False,
    }
    setattr(owner, _STORE_ATTR, store)
    return copy.deepcopy(descriptor)


def hartree_multipole_descriptor(session: object) -> dict[str, object]:
    """hartree_multipole 描述符副本（小元数据；大数组不内联，仅给形状）。"""
    store = require_hartree_multipole(session)
    return copy.deepcopy(dict(store["descriptor"]))


def hartree_multipole_build_count(session: object) -> int:
    """累计构建计数（同 key 不重算；改参数/位置/密度指纹或 ``force=True`` 递增）。"""
    store = require_hartree_multipole(session)
    return int(store["descriptor"]["build_count"])


def inspect_hartree_multipole(session: object, field: str) -> NDArray:
    """显式读回驻留数组（白名单字段；返回 ``.copy()``，改副本不影响驻留，写须走 push）。"""
    store = require_hartree_multipole(session)
    if not isinstance(field, str) or field not in _READ_FIELDS:
        raise ValueError(
            f"inspect_hartree_multipole 不支持字段 {field!r}（可选：{list(_READ_FIELDS)}）"
        )
    return np.array(store["arrays"][field], copy=True)


def push_hartree_multipole(session: object, field: str, values: object) -> dict[str, object]:
    """显式写回驻留直接消费量（白名单 ``vsr_coeffs`` / ``vg_lr`` / ``vg_base``）。

    校验形状与当前驻留完全一致且全有限；写入后 ``generation += 1``、``externally_modified = True``，
    返回更新后的 descriptor。之后 ``eval_hartree_multipole_on_points`` 立即消费新值。
    """
    store = require_hartree_multipole(session)
    if not isinstance(field, str) or field not in _WRITE_FIELDS:
        raise ValueError(
            f"push_hartree_multipole 不支持字段 {field!r}（可写：{list(_WRITE_FIELDS)}）"
        )
    current = store["arrays"][field]
    array = np.ascontiguousarray(np.asarray(values, dtype=current.dtype))
    if array.shape != current.shape:
        raise ValueError(
            f"push_hartree_multipole({field!r}) 形状 {array.shape} != 驻留形状 {current.shape}"
        )
    if not np.all(np.isfinite(array)):
        raise ValueError(f"push_hartree_multipole({field!r}) 值含 NaN/Inf")
    store["arrays"][field] = array
    descriptor = store["descriptor"]
    descriptor["generation"] = int(descriptor.get("generation", 0)) + 1
    descriptor["externally_modified"] = True
    store["externally_modified"] = True
    return hartree_multipole_descriptor(session)


class HartreeMultipoleOps:
    """hartree_multipole 驻留面的 1:1 委托 mixin（公开入口是 ``Session`` facade；**无状态**）。"""

    def init_hartree_multipole(self, **kwargs: object) -> dict[str, object]:
        """构建并驻留多极 Ewald 表（见 :func:`adm.ao.hartree_multipole.init_hartree_multipole`）。"""
        from adm.ao.hartree_multipole import init_hartree_multipole  # noqa: PLC0415

        return init_hartree_multipole(self, **kwargs)

    def eval_hartree_multipole_on_points(
        self, points: object, *, chunk_size: int = 1024
    ) -> dict[str, object]:
        """消费驻留表在任意点集上求 ``V_H``（见 ``adm.ao.hartree_multipole``）。"""
        from adm.ao.hartree_multipole import eval_hartree_multipole_on_points  # noqa: PLC0415

        return eval_hartree_multipole_on_points(self, points, chunk_size=chunk_size)

    def hartree_multipole_descriptor(self) -> dict[str, object]:
        """hartree_multipole 描述符（指纹 / 形参摘要 / 构建计数 / 生成计数）。"""
        return hartree_multipole_descriptor(self)

    @property
    def hartree_multipole_build_count(self) -> int:
        """累计构建计数（同 key 不重算计量硬门）。"""
        return hartree_multipole_build_count(self)

    def inspect_hartree_multipole(self, field: str) -> NDArray:
        """显式读回驻留字段（返回副本；白名单见模块 docstring）。"""
        return inspect_hartree_multipole(self, field)

    def push_hartree_multipole(self, field: str, values: object) -> dict[str, object]:
        """显式写回驻留直接消费量（``vsr_coeffs`` / ``vg_lr`` / ``vg_base``）。"""
        return push_hartree_multipole(self, field, values)
