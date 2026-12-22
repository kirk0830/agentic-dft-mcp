"""盒格距公度性/stencil 节点对齐辅助（``_box_cache`` 的 sibling 拆分；RULES §75-80）。

仅从 ``_box_cache`` 抽出以保持单文件代码行 ≤ 500（ADR-0028 §1）；语义逐字不变。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

__all__ = ["_refine_from_box_spacing", "_stencil_node_aligned", "_stencil_refine"]


def _refine_from_box_spacing(
    spacing_rows: NDArray[np.float64], mesh_spacing: NDArray[np.float64]
) -> int:
    """由盒格距表 (nbox, 3) 与全局网格格距 (3,) 导出公度整数 s（全盒同一整数）。

    与 C++ ``prepare_box_cache`` 同一整数算术口径（|ratio − round(ratio)| ≤ 1e-9·max(1, ratio)）。
    非公度 / 混合 s 显式 ``ValueError``（禁静默取整）。耦合原语（_box_coupling）也消费本函数。
    """
    rows = np.asarray(spacing_rows, dtype=np.float64).reshape(-1, 3)
    steps = np.asarray(mesh_spacing, dtype=np.float64).reshape(-1)
    if rows.shape[0] < 1:
        raise ValueError("盒格距表为空（至少需要 1 个盒）")
    refine: int | None = None
    for box in range(rows.shape[0]):
        for axis in range(3):
            step = float(rows[box, axis])
            if not np.isfinite(step) or step <= 0.0:
                raise ValueError(f"盒 {box} 的格距须为有限正数（Bohr），收到 {step!r}")
            ratio = float(steps[axis]) / step
            nearest = int(np.floor(ratio + 0.5))
            if nearest < 1 or abs(nearest - ratio) > 1e-9 * max(1.0, ratio):
                raise ValueError(
                    f"盒 {box} 的格距与全局网格不公度（非公度接口未实装；须整数 s = dx/h，"
                    f"ratio={ratio!r}）"
                )
            if refine is None:
                refine = nearest
            elif refine != nearest:
                raise ValueError(
                    f"各盒公度加密倍数 s 须一致（混合 s 的单一 stencil 索引空间不可表示；"
                    f"收到 s={refine} 与 {nearest}）"
                )
    assert refine is not None
    return int(refine)


def _stencil_refine(geometry: Sequence[NDArray[np.float64]], spacing: NDArray[np.float64]) -> int:
    """由几何三表（origin/spacing/shape）导出公度整数 s（见 :func:`_refine_from_box_spacing`）。"""
    return _refine_from_box_spacing(np.asarray(geometry[1], dtype=np.float64).reshape(-1, 3), spacing)


def _stencil_node_aligned(
    geometry: Sequence[NDArray[np.float64]], refine: int, spacing: NDArray[np.float64]
) -> bool:
    """盒点是否落在 stencil 网格节点上（与 C++ prepare_box_cache 同一容差口径，B1 origin snap）。"""
    origin_rows = np.asarray(geometry[0], dtype=np.float64).reshape(-1, 3)
    spacing_rows = np.asarray(geometry[1], dtype=np.float64).reshape(-1, 3)
    shape_rows = np.asarray(geometry[2], dtype=np.float64).reshape(-1, 3)
    steps = np.asarray(spacing, dtype=np.float64).reshape(-1)
    for box in range(origin_rows.shape[0]):
        counts = np.rint(shape_rows[box]).astype(np.int64)
        for axis in range(3):
            coordinates = (
                origin_rows[box, axis]
                + np.arange(int(counts[axis]), dtype=np.float64) * spacing_rows[box, axis]
            )
            scaled = coordinates * float(refine) / steps[axis]
            deviation = np.abs(scaled - np.rint(scaled))
            tolerance = 1e-12 * np.maximum(1.0, np.abs(scaled))
            if np.any(deviation > tolerance):
                return False
    return True


