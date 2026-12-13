"""径向采样 → q 无关固定细求积格点重采样（ADR-0052 A1/A2，Python 插值前端）。

把任意径向采样 ``(x, y)``（或等间距 ``(y, dx)``）经三次样条（not-a-knot）重建后，
重采样到**与 q 无关**的复合 Gauss-Legendre 格点，产出 ``(mesh_r, mesh_rab, values)``
小表，可直接喂 :func:`adm.scf.gf_projection.calc_gf_projection`。

``q_max`` 是格点尺寸的**唯一**依据：调用方从 setup 标量元数据算
``q_max = sqrt(2·ecut) + max|k|``（ecut 为 Hartree → Bohr⁻¹），**该依据须随结果表声明**。
本模块没有任何 q 依赖逻辑，也不对 ``|G|`` 表插值（ADR-0052 A2 弃选）。

子区间宽 ``h ≤ π/(margin·q_max)``；子区间边界必含 ``support_end`` 与全部 ``breakpoints``
（截断 / kink 对齐，A2.2）。右端 ``support_end ≤ x_max``（缺省 ``x_max``），拒绝外推。
``mesh_rab`` 是几何权重（GL 权重 × 子区间半宽），与 q 无关。
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.interpolate import CubicSpline


def calc_radial_resample(
    samples_x: np.ndarray,
    samples_y: np.ndarray,
    q_max: float,
    support_end: float | None = None,
    nodes_per_interval: int = 8,
    margin: float = 2.0,
    breakpoints: Sequence[float] = (),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """样条重建 + 复合 GL 重采样，产出 ``(mesh_r, mesh_rab, values)``。

    Args
        samples_x: (n,) 严格递增采样横坐标（Bohr）。
        samples_y: (n,) 采样函数值（一般是 ``r·f(r)`` 或 ``f(r)``，约定见适配器）。
        q_max: 标量 >0（Bohr⁻¹），仅定格点尺寸；依据 ``sqrt(2·ecut)+max|k|`` 须随表声明。
        support_end: 积分右端（Bohr），缺省 ``samples_x[-1]``；``> x_max`` 拒绝（禁外推）。
        nodes_per_interval: 每子区间的 GL 节点数（默认 8）。
        margin: 格点裕度，``h ≤ π/(margin·q_max)``（默认 2）。
        breakpoints: 必须落在子区间边界上的点（rc/kink，区间外的自动忽略）。

    Returns
        ``mesh_r`` (n_node,)、``mesh_rab`` (n_node,)（几何权重）、
        ``values`` (n_node,)（样条在节点的值）；``n_node = n_interval·nodes_per_interval``。

    Raises
        ValueError: 采样非法、``q_max``/``margin`` 非正、``support_end`` 越界或节点数非正。
    """
    grid_x, grid_y = _validated_samples(samples_x, samples_y)
    limit, h_max = _grid_limits(grid_x, q_max, support_end, margin)
    count = int(nodes_per_interval)
    if count < 1:
        raise ValueError(f"nodes_per_interval must be >=1, got {count}")
    edges = _calc_subinterval_edges(grid_x[0], limit, h_max, breakpoints)
    # not-a-knot 三次样条对三次多项式精确；等间距 dx 只是 samples_x 的特例。
    spline = CubicSpline(grid_x, grid_y, bc_type="not-a-knot")
    abscissae, weights = leggauss(count)
    half_widths = np.diff(edges) * 0.5
    midpoints = (edges[:-1] + edges[1:]) * 0.5
    mesh_r = (midpoints[:, None] + half_widths[:, None] * abscissae).ravel()
    mesh_rab = (half_widths[:, None] * weights).ravel()
    return mesh_r, mesh_rab, spline(mesh_r)


def calc_radial_resample_uniform(
    samples_y: np.ndarray,
    dx: float,
    q_max: float,
    x0: float = 0.0,
    support_end: float | None = None,
    nodes_per_interval: int = 8,
    margin: float = 2.0,
    breakpoints: Sequence[float] = (),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """等间距便捷入口：派生 ``x = x0 + dx·arange(n)`` 后委托核心函数。

    ``dx > 0`` 校验在此处完成，其余契约与 :func:`calc_radial_resample` 一致。
    """
    step = float(dx)
    if not np.isfinite(step) or step <= 0.0:
        raise ValueError(f"dx must be finite and >0, got {dx}")
    values = np.asarray(samples_y, dtype=np.float64)
    if values.ndim != 1:
        raise ValueError(f"samples_y must be 1-D, got shape {values.shape}")
    grid_x = float(x0) + step * np.arange(values.size, dtype=np.float64)
    return calc_radial_resample(
        grid_x,
        values,
        q_max,
        support_end=support_end,
        nodes_per_interval=nodes_per_interval,
        margin=margin,
        breakpoints=breakpoints,
    )


def calc_gf_from_f(
    samples_x: np.ndarray,
    samples_y: np.ndarray,
    q_max: float,
    support_end: float | None = None,
    nodes_per_interval: int = 8,
    margin: float = 2.0,
    breakpoints: Sequence[float] = (),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """一般 ``f(r)`` 采样（非 r× 约定）→ ⟨G|f⟩ 投影用三元组。

    返回 ``(radial, mesh_r, mesh_rab)``，其中 ``radial = mesh_r·values`` 补上 r× 约定，
    与 :func:`adm.scf.gf_projection.calc_gf_projection` 的输入契约一致。
    """
    mesh_r, mesh_rab, values = calc_radial_resample(
        samples_x,
        samples_y,
        q_max,
        support_end=support_end,
        nodes_per_interval=nodes_per_interval,
        margin=margin,
        breakpoints=breakpoints,
    )
    return mesh_r * values, mesh_r, mesh_rab


def calc_gf_from_upf(
    beta: dict,
    mesh: dict,
    q_max: float,
    nodes_per_interval: int = 8,
    margin: float = 2.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """UPF beta opt-in 适配器：输入 ``r·β(r)`` 原样直接样条，禁除以 r。

    ``beta['radial']`` 保持 UPF 的 r× 约定（ADR-0052 D2），``beta['cutoff_radius']``
    定 ``support_end``（缺失则取网格末端）；``mesh['rab']`` 仅作长度一致性校验，
    新权重由复合 GL 生成。返回 ``(radial, mesh_r, mesh_rab)`` 可直接喂投影核。
    UPF 默认 rab 路径不走本入口（A 路线，golden 零漂移）。
    """
    samples_x = np.asarray(mesh["r"], dtype=np.float64)
    mesh_rab_in = np.asarray(mesh["rab"], dtype=np.float64)
    if mesh_rab_in.shape != samples_x.shape:
        raise ValueError(
            f"mesh.rab shape {mesh_rab_in.shape} != mesh.r shape {samples_x.shape}"
        )
    samples_y = np.asarray(beta["radial"], dtype=np.float64)
    cutoff = beta.get("cutoff_radius")
    support_end = None if cutoff is None else float(cutoff)
    mesh_r, mesh_rab, values = calc_radial_resample(
        samples_x,
        samples_y,
        q_max,
        support_end=support_end,
        nodes_per_interval=nodes_per_interval,
        margin=margin,
    )
    return values, mesh_r, mesh_rab


def _validated_samples(
    samples_x: np.ndarray, samples_y: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """校验采样为一维、等长、有限且 x 严格递增。"""
    grid_x = np.asarray(samples_x, dtype=np.float64)
    grid_y = np.asarray(samples_y, dtype=np.float64)
    if grid_x.ndim != 1 or grid_y.shape != grid_x.shape or grid_x.size < 2:
        raise ValueError(
            f"samples_x/samples_y must be equal 1-D arrays of size >=2, "
            f"got {grid_x.shape}/{grid_y.shape}"
        )
    if not np.all(np.isfinite(grid_x)) or not np.all(np.isfinite(grid_y)):
        raise ValueError("samples must be finite")
    if not np.all(np.diff(grid_x) > 0.0):
        raise ValueError("samples_x must be strictly increasing")
    return grid_x, grid_y


def _grid_limits(
    grid_x: np.ndarray, q_max: float, support_end: float | None, margin: float
) -> tuple[float, float]:
    """定积分右端与子区间宽上限，集中所有标量契约校验。"""
    q_value = float(q_max)
    safety = float(margin)
    if not np.isfinite(q_value) or q_value <= 0.0:
        raise ValueError(f"q_max must be finite and >0, got {q_max}")
    if not np.isfinite(safety) or safety <= 0.0:
        raise ValueError(f"margin must be finite and >0, got {margin}")
    x_min, x_max = float(grid_x[0]), float(grid_x[-1])
    limit = x_max if support_end is None else float(support_end)
    if not (x_min < limit <= x_max):
        raise ValueError(f"support_end must be in ({x_min}, {x_max}], got {limit}")
    return limit, np.pi / (safety * q_value)


def _calc_subinterval_edges(
    x_min: float, support_end: float, h_max: float, breakpoints: Sequence[float]
) -> np.ndarray:
    """构造子区间边界：含两端与区间内全部 breakpoints，段内等分且宽 ≤ h_max。

    对齐是构造性的（support_end/breakpoints 直接作段端点），不是事后截断。
    """
    anchors = {x_min, support_end}
    anchors.update(float(point) for point in breakpoints if x_min < point < support_end)
    ordered = sorted(anchors)
    edges = [x_min]
    for start, stop in zip(ordered[:-1], ordered[1:]):
        count = max(1, int(np.ceil((stop - start) / h_max)))
        edges.extend(np.linspace(start, stop, count + 1)[1:].tolist())
    return np.asarray(edges, dtype=np.float64)
