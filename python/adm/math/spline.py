"""三次样条基础设施的 Python 面（ADR-0058 D2）：1D 标量/向量值 + 3D 张量积。

C++ 核在 ``include/adm/math/cubic_spline.h`` + ``src/math/cubic_spline.cpp``，pybind11 绑定
是 ``adm._core.spline``。本层只做入参整形（dtype / 连续性 / 形状）与出参分配，**不做任何数值
计算**（ADR-0058 D2：求值全在 C++）。

边界条件 ``boundary``：
  - ``"natural"``（默认）：两端节点二阶导为 0；等于 ``scipy.interpolate.CubicSpline`` 的
    ``bc_type="natural"``。
  - ``"not_a_knot"``：三阶导在第二 / 倒数第二节点连续；等于 scipy ``CubicSpline`` 的默认
    边界条件与 ``RegularGridInterpolator(method="cubic")``。
  两种边界条件的插值函数差 O(h²)、**不是舍入级**：与 scipy 默认口径对照时须显式传
  ``"not_a_knot"``。

外推：自变量越出节点区间时用端点一阶导线性外推（3D 逐轴同理）。不抛异常——要求严格
定义域的调用方自行校验。
"""

from __future__ import annotations

import types
from collections.abc import Sequence

import numpy as np

from adm import _BUILD_HINT, _core

__all__ = ["CubicSpline1D", "CubicSpline3D"]


def _core_spline() -> types.ModuleType:
    """取 pybind11 子模块 ``adm._core.spline``；扩展未构建时给可执行的修复提示。"""
    if _core is None:
        raise ImportError(f"adm.math.spline 需要 C++ 扩展 adm._core。构建方式：{_BUILD_HINT}")
    return _core.spline


def _as_grid(values: np.ndarray, name: str) -> np.ndarray:
    """入参整形为一维 float64 C 连续数组（只转格式，不做数值运算）。"""
    array = np.ascontiguousarray(values, dtype=np.float64)
    if array.ndim != 1:
        raise ValueError(f"{name} must be a 1-D array, got shape {array.shape}")
    return array


class CubicSpline1D:
    """1D 三次样条（C² 分段三次多项式）；标量值或多通道向量值共用同一节点网格。

    参数：
        x: (n,) 严格递增节点（n ≥ 2；``boundary="not_a_knot"`` 要求 n ≥ 4）。
        y: (n,) 函数值。
        boundary: ``"natural"``（默认）或 ``"not_a_knot"``。

    区间外按端点一阶导线性外推。
    """

    def __init__(self, x: np.ndarray, y: np.ndarray, boundary: str = "natural") -> None:
        self._impl = _core_spline().CubicSpline1D(_as_grid(x, "x"), _as_grid(y, "y"), boundary)

    @staticmethod
    def vector_valued(
        x: np.ndarray, y_channels: Sequence[np.ndarray], boundary: str = "natural"
    ) -> "CubicSpline1D":
        """向量值构造：``y_channels[i]`` 是第 i 通道（各与 ``x`` 同长），多通道共用同一网格。"""
        channels = [_as_grid(channel, "y_channels") for channel in y_channels]
        instance = CubicSpline1D.__new__(CubicSpline1D)
        instance._impl = _core_spline().CubicSpline1D.vector_valued(
            _as_grid(x, "x"), channels, boundary
        )
        return instance

    def evaluate(self, x_new: np.ndarray) -> np.ndarray:
        """在 ``x_new``（1-D）处批量求值，返回同长 float64 数组；多通道对象抛 ValueError。"""
        return self._impl.evaluate(_as_grid(x_new, "x_new"))

    def evaluate_vector_batch(self, x_new: np.ndarray) -> list[np.ndarray]:
        """逐通道批量求值，返回与通道数等长的 float64 数组列表（各与 ``x_new`` 同长）。"""
        return self._impl.evaluate_vector_batch(_as_grid(x_new, "x_new"))


class CubicSpline3D:
    """3D 张量积三次样条：三轴各自 1D 样条（同一边界条件）的张量积。

    参数：
        x / y / z: 三轴节点（各自严格递增；节点数下限同 :class:`CubicSpline1D`）。
        values: (nx, ny, nz) C-order 数组（z 最快），或已展平的一维 nx·ny·nz 数组。
        boundary: ``"natural"``（默认）或 ``"not_a_knot"``。

    区间外逐轴按端点一阶导线性外推。
    """

    def __init__(
        self,
        x: np.ndarray,
        y: np.ndarray,
        z: np.ndarray,
        values: np.ndarray,
        boundary: str = "natural",
    ) -> None:
        nodes_x = _as_grid(x, "x")
        nodes_y = _as_grid(y, "y")
        nodes_z = _as_grid(z, "z")
        table = np.ascontiguousarray(values, dtype=np.float64)
        expected = (nodes_x.size, nodes_y.size, nodes_z.size)
        flat = (expected[0] * expected[1] * expected[2],)
        if table.shape not in (expected, flat):
            raise ValueError(
                f"values shape {table.shape} must be (nx, ny, nz)={expected} (C-order) "
                f"or flat {flat}"
            )
        self._impl = _core_spline().CubicSpline3D(
            nodes_x, nodes_y, nodes_z, table.reshape(-1), boundary
        )

    def evaluate(
        self, x_new: np.ndarray, y_new: np.ndarray, z_new: np.ndarray
    ) -> np.ndarray:
        """在一组点上批量求值（三个坐标数组须同长），返回同长 float64 数组。"""
        return self._impl.evaluate(
            _as_grid(x_new, "x_new"), _as_grid(y_new, "y_new"), _as_grid(z_new, "z_new")
        )
