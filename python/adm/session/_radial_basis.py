"""G-B 通用径向/基函数值表与 ``∇_r`` 梯度表（ADR-0085 A3.3 G-B；算符中立薄封装）。

输入是**纯数据**：径向节点 ``r_grid`` 与 ``f(r)`` 值（内部建既有 ``CubicSpline1D`` 样条）、
可选角动量通道表 ``channel_angular``、截断半径 ``cutoff_radius``、点集自变量（``offsets``
位移向量或显式 ``radii``/``unit``）。输出值表 ``(nrows, npoint)`` 与梯度表
``(3·nrows, npoint)``（行 = ``3·table_row + component``；``table_row`` 序 = 通道序 →
``m = −l..+l``；纯径向档 ``nrows = 1``）。

**位置导数契约**：本工具只给 ``∇_r``（对自变量求导）。原子中心位置导数按精确链式法则
``∂/∂R_a f(r_p − R_a) = −∇_r f`` 由消费方取负号（**梯度核不偷乘 −1**）。

**三轨**：threads/MPI = 既有 C++ ``calc_short_box_table`` / ``calc_short_gradient_table`` /
``calc_beta_y_table`` / ``calc_beta_y_gradient``；GPU = 既有 device 建表核
``box_spline.calc_short_box_table`` / ``calc_beta_y_*``（device 样条仅 NOT_A_KNOT）。
"""

from __future__ import annotations

from typing import Any

import numpy as np

__all__ = ["radial_basis_table"]

_QUANTITIES = ("values", "gradient")
_BOUNDARIES = ("not_a_knot", "natural")


def _owner(session: object) -> object:
    return getattr(session, "_impl", session)


def _track(owner: object) -> str:
    return str(getattr(owner, "backend", ""))


def _check_choice(value: object, name: str, allowed: tuple[str, ...]) -> str:
    if value not in allowed:
        raise ValueError(f"{name} 须为 {allowed} 之一，收到 {value!r}")
    return str(value)


def _point_arguments(
    radii: np.ndarray | None, unit: np.ndarray | None, offsets: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray]:
    """点集自变量：``offsets`` 位移向量独档，或显式 ``radii``＋``unit`` 两件套（闭分支）。"""
    has_offsets = offsets is not None
    has_explicit = radii is not None or unit is not None
    if has_offsets and has_explicit:
        raise ValueError("offsets 与 (radii, unit) 二选一（不得同时给）")
    if not has_offsets and not has_explicit:
        raise ValueError("须给 offsets (npoint,3) 或 (radii, unit) 点集自变量")
    if has_offsets:
        deltas = np.ascontiguousarray(offsets, dtype=np.float64)
        if deltas.ndim != 2 or deltas.shape[1] != 3:
            raise ValueError(f"offsets 须为 (npoint, 3) float64，收到 {deltas.shape}")
        if not np.all(np.isfinite(deltas)):
            raise ValueError("offsets 含非有限分量")
        from adm.binding import displacement_radii_unit  # noqa: PLC0415

        point_radii, point_unit = displacement_radii_unit(deltas)
        return (
            np.ascontiguousarray(point_radii, dtype=np.float64),
            np.ascontiguousarray(point_unit, dtype=np.float64),
        )
    if radii is None or unit is None:
        raise ValueError("显式自变量须同时给 radii (npoint,) 与 unit (npoint,3)")
    point_radii = np.ascontiguousarray(radii, dtype=np.float64).reshape(-1)
    point_unit = np.ascontiguousarray(unit, dtype=np.float64)
    if point_unit.ndim != 2 or point_unit.shape != (point_radii.size, 3):
        raise ValueError(
            f"unit 须为 ({point_radii.size}, 3) float64，收到 {point_unit.shape}"
        )
    if not (np.all(np.isfinite(point_radii)) and np.all(np.isfinite(point_unit))):
        raise ValueError("radii/unit 含非有限分量")
    return point_radii, point_unit


def radial_basis_table(
    session: object,
    radial_nodes: np.ndarray,
    radial_values: np.ndarray,
    channel_angular: list[int] | None = None,
    cutoff_radius: float = 1.0,
    quantity: str = "values",
    radii: np.ndarray | None = None,
    unit: np.ndarray | None = None,
    offsets: np.ndarray | None = None,
    boundary: str = "not_a_knot",
) -> np.ndarray:
    """在点集上求径向/基函数值表或 ``∇_r`` 梯度表（见模块 docstring）。

    ``radial_nodes`` = ``(nnodes,)`` 严格递增（≥ 4 节点）；``radial_values`` = ``(nnodes,)``
    （同一径向函数服务全部通道）或 ``(nchannel, nnodes)``（逐通道径向函数，行数须 =
    ``len(channel_angular)``）；``channel_angular`` 缺省/空 ⇒ 纯径向标量档（``nrows = 1``）；
    ``radii > cutoff_radius`` 严格 0（与既有 C++ 核同截断口径）；``quantity ∈
    {"values","gradient"}``；``boundary ∈ {"not_a_knot","natural"}`（GPU 轨 device 样条只支持
    ``"not_a_knot"``，其余显式 ``ValueError``）。
    """
    mode = _check_choice(quantity, "quantity", _QUANTITIES)
    kind = _check_choice(boundary, "boundary", _BOUNDARIES)
    owner = _owner(session)
    track = _track(owner)
    nodes = np.ascontiguousarray(radial_nodes, dtype=np.float64).reshape(-1)
    if nodes.size < 4 or not np.all(np.isfinite(nodes)) or np.any(np.diff(nodes) <= 0.0):
        raise ValueError("radial_nodes 须为 ≥ 4 个有限且严格递增的节点（Bohr）")
    angular = [int(level) for level in (channel_angular or [])]
    if any(level < 0 for level in angular):
        raise ValueError("channel_angular 不得含负数 l")
    values = np.ascontiguousarray(radial_values, dtype=np.float64)
    if values.ndim == 1:
        if int(values.size) != int(nodes.size):
            raise ValueError(f"radial_values 长 {values.size} != radial_nodes 长 {nodes.size}")
        channel_count = 1 if not angular else len(angular)
        table_values = np.tile(values[None, :], (channel_count, 1))
    elif values.ndim == 2:
        if int(values.shape[1]) != int(nodes.size):
            raise ValueError("radial_values 列数须等于 radial_nodes 长")
        channel_count = int(values.shape[0])
        table_values = values
    else:
        raise ValueError(f"radial_values 须为一维或二维数组，收到 {values.shape}")
    if not np.all(np.isfinite(table_values)):
        raise ValueError("radial_values 含非有限分量")
    if angular and channel_count != len(angular):
        raise ValueError("radial_values 行数须等于 len(channel_angular)")
    if not angular and channel_count != 1:
        raise ValueError("纯径向档（channel_angular 空）radial_values 须为单通道")
    cutoff = float(cutoff_radius)
    if not np.isfinite(cutoff) or cutoff <= 0.0:
        raise ValueError("cutoff_radius 须为有限正数（Bohr）")
    point_radii, point_unit = _point_arguments(radii, unit, offsets)
    point_count = int(point_radii.size)
    rows = 1 if not angular else int(sum(2 * level + 1 for level in angular))
    row_total = rows if mode == "values" else 3 * rows

    if track == "mpi":
        from adm.rpc import ops  # noqa: PLC0415

        status, reply = owner._open(  # type: ignore[attr-defined]
            ops.OP_RADIAL_BASIS_TABLE,
            [
                0 if mode == "values" else 1,
                channel_count,
                int(nodes.size),
                nodes,
                table_values.reshape(-1),
                np.asarray(angular, dtype=np.int64),
                cutoff,
                point_radii,
                point_unit.reshape(-1),
            ],
        )
        if int(status) != 0 or len(reply) != 1:
            raise RuntimeError(f"OP_RADIAL_BASIS_TABLE 回复异常：status=0x{int(status):04x}")
        return np.asarray(reply[0], dtype=np.float64).reshape(row_total, point_count)
    if track == "gpu":
        if kind != "not_a_knot":
            raise ValueError(
                "GPU 轨 device 样条只支持 boundary='not_a_knot'（natural 请用 threads/MPI 轨）"
            )
        from ._gpu.box_spline import (  # noqa: PLC0415
            calc_beta_y_gradient,
            calc_beta_y_table,
            calc_short_box_gradient_table,
            calc_short_box_table,
            calc_spline_coefficients,
        )

        workspace = owner._open_workspace()  # type: ignore[attr-defined]
        cupy = workspace.cupy
        nodes_dev = cupy.asarray(nodes, dtype=cupy.float64)
        coefficient = calc_spline_coefficients(cupy, nodes_dev, table_values)
        radii_dev = cupy.asarray(point_radii, dtype=cupy.float64)
        unit_dev = cupy.asarray(point_unit, dtype=cupy.float64)
        if not angular:
            if mode == "values":
                output = calc_short_box_table(cupy, coefficient, nodes_dev, cutoff, radii_dev)
                result = output.reshape(1, point_count)
            else:
                output = calc_short_box_gradient_table(
                    cupy, coefficient, nodes_dev, cutoff, radii_dev, unit_dev
                )
                result = output.T
        elif mode == "values":
            result = calc_beta_y_table(
                cupy, coefficient, nodes_dev, angular, cutoff, radii_dev, unit_dev
            )
        else:
            result = calc_beta_y_gradient(
                cupy, coefficient, nodes_dev, angular, cutoff, radii_dev, unit_dev
            )
        return np.asarray(cupy.asnumpy(result), dtype=np.float64).reshape(row_total, point_count)

    from adm.binding import radial_basis_gradient, radial_basis_values  # noqa: PLC0415
    from adm.math import CubicSpline1D  # noqa: PLC0415

    if not angular:
        spline = CubicSpline1D(nodes, table_values[0], kind)
    else:
        spline = CubicSpline1D.vector_valued(
            nodes, [table_values[row] for row in range(channel_count)], kind
        )
    implementation: Any = getattr(spline, "_impl", spline)
    kernel = radial_basis_values if mode == "values" else radial_basis_gradient
    output = kernel(
        implementation, angular, cutoff, point_radii, point_unit.reshape(-1)
    )
    return np.asarray(output, dtype=np.float64).reshape(row_total, point_count)
