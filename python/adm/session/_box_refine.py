"""盒格距公度性/stencil 节点对齐辅助（``_box_cache`` 的 sibling 拆分；RULES §75-80）。

仅从 ``_box_cache`` 抽出以保持单文件代码行 ≤ 500（ADR-0028 §1）。

〔ADR-0085 D4/D8：公度加密整数 ``s`` 改由声明 ``box_refine_by_species`` 显式给出（旧「由盒格距
比全局格距倒推 s」的角算术退役删去）；节点对齐判定改用**分数坐标** ``f = x @ inv_cell``
（任意非正交晶胞，与 C++ ``prepare_box_cache`` 同一 ``1e-12`` 相对容差口径），不再逐轴对角
除法（非正交下无效）。〕
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

__all__ = ["_stencil_node_aligned"]


def _stencil_node_aligned(
    box_points: NDArray[np.float64], cell: object, refined_shape: Sequence[int]
) -> bool:
    """固定盒点是否全部落在 ``refine × 全局网格`` 的节点上（分数坐标整数判定）。

    与 C++ ``prepare_box_cache`` 同一算术：``frac_j = Σ_k point_k·inv_cell[k, j]``、
    ``scaled_j = frac_j·refined_shape[j]``、``|scaled − round(scaled)| ≤ 1e-12·max(1, |scaled|)``。
    """
    points = np.asarray(box_points, dtype=np.float64).reshape(-1, 3)
    if points.shape[0] == 0:
        return True
    inverse = np.linalg.inv(np.asarray(cell, dtype=np.float64).reshape(3, 3))
    fractional = points @ inverse
    scaled = fractional * np.asarray(refined_shape, dtype=np.float64).reshape(1, 3)
    deviation = np.abs(scaled - np.rint(scaled))
    tolerance = 1e-12 * np.maximum(1.0, np.abs(scaled))
    return bool(not np.any(deviation > tolerance))
