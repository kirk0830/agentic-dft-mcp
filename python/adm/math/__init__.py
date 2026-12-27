"""adm.math —— 通用数学基础设施包（本文件只重导出）。

当前成员：:mod:`adm.math.spline`（三次样条：1D 标量/向量值与 3D 张量积，ADR-0058 D2）。
"""

from .spline import CubicSpline1D, CubicSpline3D

__all__ = ["CubicSpline1D", "CubicSpline3D"]
