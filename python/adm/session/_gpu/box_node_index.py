"""GPU 轨盒点 → stencil 网格节点索引（非正交通用，host 一次构建 + device 驻留缓存）。

与 C++ ``prepare_box_cache`` 的 ``box_grid_index`` 同式（分数坐标 ``frac = box_points · cell⁻¹``、
``scaled = frac · refined_shape``、``rint`` + ``mod`` + C-order 展平）：GPU 纯 device session 不持
CPU context，故在 host 侧从驻留 ``box_points`` 一次构建后下推 device，按盒缓存/几何代际失效
（仅代际首次构建一次性 D2H 读回，公开 ``box_points()`` 在 GPU 轨内部亦经快照读回，
故不额外往返；act 期缓存命中零 D2H/H2D）。**非第二套 act 公式**；C++ 驻留表已在
threads/MPI 直接消费，act 期零重算零 H2D。
"""

from __future__ import annotations

import numpy as np

_CACHE_KEY = "_box_node_index_map"
#: 指纹单独挂 workspace 属性（``_data`` 只放 device 数组，供 ``vram_bytes``/``boxes_bytes`` 记账）。
_KEY_ATTR = "_box_node_index_key"


def node_index_map(
    workspace, refine: int, mesh_shape, cell, descriptor: dict | None = None,
    *, points_host=None,
):
    """返回驻留 device int64 盒点节点下标（与 C++ ``box_grid_index`` 逐式一致）。

    缓存键 = 盒缓存代际（``workspace.box_shape_key`` 与 ``box_points`` device 对象身份）
    ‖ 盒几何指纹 / ``s2_key`` / 球点数（来自 descriptor）‖ 目标 ``refined_shape`` ‖ 晶格矩阵。
    同代重复调用只取缓存 device 数组，零 host 往返、零 H2D；几何代际更新即自动失效重建。
    """
    cupy = workspace.cupy
    mesh = tuple(int(axis) for axis in mesh_shape)
    refined = tuple(int(refine) * int(axis) for axis in mesh)
    points_dev = workspace.array("box_points")
    meta = descriptor or {}
    key = (
        int(getattr(workspace, "box_shape_key", 0)),
        id(points_dev),
        int(points_dev.size),
        int(meta.get("box_geometry_fingerprint", 0)),
        int(meta.get("s2_key", 0)),
        int(meta.get("vloc_sr_point_count", 0)),
        refined,
        np.asarray(cell, dtype=np.float64).reshape(3, 3).tobytes(),
    )
    cached = workspace._data.get(_CACHE_KEY)  # type: ignore[attr-defined]
    if cached is not None and getattr(workspace, _KEY_ATTR, None) == key:
        return cached
    # setup 期 init_box_cache 直接传宿主 box_points（零 D2H）；act 期仅缓存命中零往返。
    points = (
        np.asarray(points_host, dtype=np.float64)
        if points_host is not None
        else np.asarray(cupy.asnumpy(points_dev), dtype=np.float64)
    ).reshape(-1, 3)
    inverse_cell = np.linalg.inv(np.asarray(cell, dtype=np.float64).reshape(3, 3))
    frac = points @ inverse_cell
    scaled = frac * np.asarray(refined, dtype=np.float64)
    nearest = np.rint(scaled)
    tolerance = 1e-12 * np.maximum(1.0, np.abs(scaled))
    if not np.all(np.isfinite(scaled)) or np.any(np.abs(scaled - nearest) > tolerance):
        raise RuntimeError("GPU 盒点非节点对齐：无法构造节点索引映射（须检查盒几何/分辨率）")
    wrapped = np.mod(nearest.astype(np.int64), np.asarray(refined, dtype=np.int64))
    flat = (
        (wrapped[:, 0] * refined[1] + wrapped[:, 1]) * refined[2] + wrapped[:, 2]
    ).astype(np.int64)
    index = cupy.asarray(np.ascontiguousarray(flat, dtype=np.int64))
    workspace._data[_CACHE_KEY] = index  # type: ignore[attr-defined]
    setattr(workspace, _KEY_ATTR, key)
    return index
