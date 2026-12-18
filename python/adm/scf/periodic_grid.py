"""周期均匀 3D 网格批量插值原语（W2 C++ 核的 Python free-function 接线）。

W2 核（``adm.pw.PeriodicGridInterpolator`` + ``adm.pw.interpolate_points``）是**构建/求值分离**的：
构造期一次性建 CubicSpline3D 系数表（``pad+wrap`` 值周期 + NOT_A_KNOT，O(N) setup 拷贝），
求值期由 free function 反复调用。本模块保留这条分离，只把绑定翻成 Python 原语面：

- :func:`build_interpolator` —— setup 期建句柄一次（拥有自己的样条系数表；调用方持有并复用）。
- :func:`interpolate_grid` —— 求值：把任意目标点集插值到网格场值。

**契约（消费 W2 绑定，不重写任何数学）**：

- 网格约定：``values`` 为 (nx, ny, nz) C 连续数组（z 最快），节点分数坐标 ``k/n_i``；
  ``cell`` 为 (3, 3) float64 C 连续、行 = 晶格矢（Bohr；``frac = r·cell⁻¹`` 规约 [0, 1)）。
- **复数场全链路**：``values`` 为 float64 ⇒ 实场（输出 float64）；complex128 ⇒ 复场（实/虚部分别
  建表与求值，输出 complex128）。dtype 随句柄标量档（数据存在性单维分派，无布尔旗标）。
- **周期边界**只作用在函数值上（pad+wrap 复制端点）；**缝处导数不连续**（需要导数连续的调用方
  不得用本核）。
- **归一化**：本原语不带 1/Ω 等因子（属算符层）；不做任何隐式缩放。
- 环境自适应（单入口）：本地核（无 MPI 通信）；主机线程按 OMP_NUM_THREADS（thread_policy 配额
  出口）；每点独立纯函数 ⇒ 结果与线程数无关（逐位）。
- 目标点 ``points``：调用方持有的 (n, 3) float64 C 连续数组（Bohr），只读借用；输出由绑定层
  代分配新数组（(n,) float64 或 complex128）。

**数据面合同（ADR-0056 §9，本卡自包含）**：

- 目的分类：默认热点计算（复杂数学下沉 C++）。
- 数据与所有权：``values`` / ``cell`` 只在**构造期**一次性下推（W2 句柄自己拥有系数表，构造后
  改原数组不影响句柄）；目标点由调用方借用（span，不拷贝）；输出新数组归调用方。句柄不持
  ``points``。
- 搬运合同：无 host↔device、无 MPI；构造后每次求值只读本进程表 + 写调用方缓冲；**禁每调用重建
  句柄**——setup 期 :func:`build_interpolator` 一次、求值期反复调 :func:`interpolate_grid`
  （E3 驻留槽接线前的过渡约定：调用方负责持有句柄）。
- 访问与寿命：span 只在本调用期间有效（核不缓存）；句柄拥有的表随句柄生命周期存活，**不承诺跨
  clean/重 setup 存活**；换网格或换 values 须重建句柄；句柄不是共享指针（GPU/MPI 不承诺宿主
  live alias，本卡无 GPU）。

**500 行门预案（ADR-0028 §1）**：本模块远低于 500 代码行；若后续扩展（分布网格集成分片等）
超限，拆成 ``adm/scf/periodic_grid/`` 包并由纯重导出 ``__init__.py`` 保持公开 API 不变。
"""

from __future__ import annotations

import numpy as np

__all__ = ["build_interpolator", "interpolate_grid"]


def build_interpolator(values: np.ndarray, cell: np.ndarray) -> object:
    """构造周期网格插值句柄（setup 期一次；句柄拥有样条系数表，求值期复用）。

    Args:
        values: (nx, ny, nz) 节点值数组，C 连续 float64（实场，1 张表）或 complex128
            （复场，实/虚部各 1 张表）；不做隐式转换（dtype/形状/连续性不符由绑定层显式拒绝）。
        cell: (3, 3) float64 C 连续、行 = 晶格矢（Bohr）；奇异胞（det = 0）或含非有限分量拒绝。

    Returns:
        ``adm.pw.PeriodicGridInterpolator`` 句柄（不透明对象，交给 :func:`interpolate_grid` 消费；
        构造后改动传入的 ``values`` 数组不影响句柄）。

    Raises:
        TypeError / ValueError: shapes/dtype/连续性/每轴点数 < 3 / cell 奇异等，由绑定层显式拒绝。
    """
    import adm  # noqa: PLC0415（_core 是可选扩展：延迟到调用期访问）

    return adm.pw.PeriodicGridInterpolator(values, cell)


def interpolate_grid(interpolator: object, points: np.ndarray) -> np.ndarray:
    """批量插值：把周期均匀 3D 网格场插值到目标点集（求值期原语，可反复调用）。

    Args:
        interpolator: :func:`build_interpolator` 返回的句柄（持有样条系数表；求值不重建表）。
        points: (n, 3) float64 C 连续目标点笛卡尔坐标（Bohr，只读借用；分数坐标按
            ``frac = r·cell⁻¹`` 规约 [0, 1)）。

    Returns:
        (n,) 新分配数组：实场 float64 / 复场 complex128（dtype 随句柄标量档）；每点独立纯函数，
        结果与线程数无关。区间外（分数坐标已规约）按值周期取值；缝处导数不连续。

    Raises:
        TypeError / ValueError: 句柄类型不符、points 形状/dtype/连续性不符等，由绑定层显式拒绝。
    """
    import adm  # noqa: PLC0415（_core 是可选扩展：延迟到调用期访问）

    return adm.pw.interpolate_points(interpolator, points)
