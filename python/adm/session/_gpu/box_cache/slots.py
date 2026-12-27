"""GPU 轨盒缓存（S1/S2/球表）device 槽分配、同值短路与字节记账（ADR-0078 D9）。

本模块只管 :class:`~adm.session._gpu.workspace.GpuWorkspace` 上的槽位（``_gpu/fields.py`` 的
``BOX_SPLINE_FIELDS`` / ``BOX_CACHE_TABLE_FIELDS`` / ``BOX_SPHERICAL_FIELDS``）；建表代数在
:mod:`adm.session._gpu.box_cache.build`（cupy device 执行体）。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .. import fields

if TYPE_CHECKING:
    from collections.abc import Mapping

    from ..workspace import GpuWorkspace

__all__ = [
    "POINT_CHUNK",
    "STENCIL_ENTRIES",
    "allocate_box_splines",
    "allocate_box_tables",
    "box_cache_bytes",
    "box_spherical_slot_matches",
    "clear_box_spherical",
    "set_box_spherical",
    "spherical_box_bytes",
]

#: 每点 stencil 项数（2×2×2 节点 × 8 Hermite 表；同 ``_box_cache._STENCIL_ENTRIES``）。
STENCIL_ENTRIES = 64
#: 盒点/球格点分块行数（沿 ``pwproj_gpu.SBT_CHUNK`` 先例；禁物化整盒×通道路阵窗口）。
POINT_CHUNK = 2048


def spherical_box_bytes(workspace: GpuWorkspace) -> int:
    """球格点两表 device 字节数（未 setup 球格点 / 已清槽为 0）。"""
    total = 0
    for name in fields.BOX_SPHERICAL_FIELDS:
        stored = workspace._data.get(name)  # type: ignore[attr-defined]
        if stored is not None:
            total += int(stored.nbytes)
    return total


def set_box_spherical(workspace: GpuWorkspace, points: object, weights: object) -> None:
    """球格点两表 device 槽（setup 一次下推：同形 zero-fill 复用后整片覆盖写）。"""
    workspace.require("boxes")
    cupy = workspace.cupy
    payload_points = np.ascontiguousarray(points, dtype=np.float64).reshape(-1, 3)
    payload_weights = np.ascontiguousarray(weights, dtype=np.float64).reshape(-1)
    workspace._field("box_spherical_points", tuple(payload_points.shape), cupy.float64)
    workspace._data["box_spherical_points"][...] = cupy.asarray(payload_points)
    workspace._field("box_spherical_weights", tuple(payload_weights.shape), cupy.float64)
    workspace._data["box_spherical_weights"][...] = cupy.asarray(payload_weights)


def clear_box_spherical(workspace: GpuWorkspace) -> None:
    """无球格点声明：作废旧球格点两槽与就绪位（防陈旧内容被消费）。"""
    for name in fields.BOX_SPHERICAL_FIELDS:
        workspace._data.pop(name, None)
    workspace.box_spherical_ready = False


def box_spherical_slot_matches(
    workspace: GpuWorkspace, points: object, weights: object
) -> bool:
    """球格点两表 device 槽是否逐位等于给定 host 表（同值短路判据；未分配 ⇒ False）。"""
    stored_points = workspace._data.get("box_spherical_points")
    stored_weights = workspace._data.get("box_spherical_weights")
    if stored_points is None or stored_weights is None:
        return False
    cupy = workspace.cupy
    incoming_points = cupy.asarray(
        np.ascontiguousarray(points, dtype=np.float64).reshape(-1, 3)
    )
    incoming_weights = cupy.asarray(
        np.ascontiguousarray(weights, dtype=np.float64).reshape(-1)
    )
    points_same = bool(cupy.asnumpy(cupy.array_equal(stored_points, incoming_points)))
    weights_same = bool(cupy.asnumpy(cupy.array_equal(stored_weights, incoming_weights)))
    return points_same and weights_same


def allocate_box_splines(
    workspace: GpuWorkspace, beta_shapes: list, short_shapes: list, short_node_shapes: list
) -> None:
    """S1 盒径向样条 device 槽（逐物种 ``(channels, 4, nmesh-1)``，同形复用 + 清零）。"""
    workspace.require("boxes")
    workspace._per_index(
        "box_beta_spline", [tuple(int(v) for v in shape) for shape in beta_shapes],
        workspace.cupy.float64,
    )
    workspace._per_index(
        "box_short_spline", [tuple(int(v) for v in shape) for shape in short_shapes],
        workspace.cupy.float64,
    )
    workspace._per_index(
        "box_short_nodes", [tuple(int(v) for v in shape) for shape in short_node_shapes],
        workspace.cupy.float64,
    )
    workspace.box_spline_ready = True


def allocate_box_tables(workspace: GpuWorkspace, shapes: Mapping[str, tuple]) -> None:
    """S2 盒缓存表 / ∇βY 梯度表 device 槽（只动给定名：S2 重建不碾平独立球表槽）。"""
    workspace.require("boxes")
    for name, shape in shapes.items():
        if name not in fields.BOX_CACHE_TABLE_FIELDS:
            raise KeyError(
                f"未登记的盒缓存表 {name!r}：见 _gpu/fields.py BOX_CACHE_TABLE_FIELDS"
            )
        workspace._field(name, tuple(int(size) for size in shape), workspace.cupy.float64)


def box_cache_bytes(workspace: GpuWorkspace) -> int:
    """盒缓存全部 device 槽字节（S1 样条 + S2 七表 + gradient；descriptor 字节入账）。"""
    total = 0
    for name in fields.BOX_CACHE_FIELDS:
        stored = workspace._data.get(name)
        if stored is None:
            continue
        items = stored if isinstance(stored, list) else [stored]
        total += sum(int(item.nbytes) for item in items)
    return total
