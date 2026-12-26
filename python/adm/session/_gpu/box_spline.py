"""GPU 轨 S1 盒径向样条：C++ ``CubicSpline1D`` 的 cupy device 对应物（ADR-0078 D3）。

**同口径单一实现**：节点第二导数表示的 NOT_A_KNOT 三次样条——三对角系统按
``src/math/cubic_spline.cpp`` 的装配（首末行 not-a-knot 消元项 + 端点二阶导线性端项）
在 device 上解（``cupy.linalg.solve``，含部分主元；与 LAPACK ``dgttrf``/``dgttrs`` 同代数），
系数布局 = 区间局部坐标多项式 ``(constant, linear, quadratic, cubic)``（channel-major
``(channels, 4, intervals)``）。求值/导数含端点一阶导线性外推，逐式同构
``CubicSpline1D::evaluate_channel`` / ``evaluate_channel_derivative``。

**S1 构建**（``build_beta_radial_spline`` / ``build_masked_projector_spline`` /
``build_short_radial_spline``，同 C++ ``adm/pw/box_cache.cpp``）：β 族（``r·β`` 通道表 → β；
``r[0] = 0`` 首点按 l'Hôpital ``β(0) = f'(0)`` 取同节点 f 表样条的端点斜率）、Wang 带限
投影子（wave-38/RS-C1，ADR-0084 D1：``w_m = β/m`` → 径向球 Bessel FT → 带限 ``|q|<2η/r_c``
→ 逆 FT → ``g = w_m'·m``，同 C++ ``build_masked_projector_spline`` 逐式同序）与 v_sr
（``V_loc·m``，``m(r > rc)`` 严格 0）。

**S2 求值**（``calc_beta_y_table`` / ``calc_beta_y_gradient`` / ``calc_short_box_table``）：
球谐复用 :func:`adm.scf.pwproj_gpu.calc_real_spherical_harmonic`（ADR-0052 D2 唯一
convention），∇(g·Y) 走实心球谐递推（与 C++ ``solid_harmonic_gradients`` 同式同序）；
``r > rc`` 严格归零（投影子紧支撑截断）。

**内存纪律**（ADR-0078 D9）：样条系数是 O(Σ_κ channels·nmesh) 小表；三对角求解的稠密矩阵是
O(nmesh²) **瞬时** scratch（nmesh ~ 10³，构建后即释放，记账见 ``box_cache_scratch_bytes``），
与 G 规模无关（非 ``ng×ng``）。球谐/梯度表按点分块（调用方给 chunk 半径/方向）。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from adm.scf.pwproj_gpu import calc_real_spherical_harmonic, calc_spherical_bessel
from adm.scf.spherical_harmonic import _real_harmonic_norm

if TYPE_CHECKING:
    from collections.abc import Sequence

    import cupy as cp

__all__ = [
    "build_beta_radial_spline",
    "build_masked_projector_spline",
    "build_short_radial_spline",
    "calc_beta_y_gradient",
    "calc_beta_y_table",
    "calc_short_box_gradient_table",
    "calc_short_box_table",
    "calc_spline_coefficients",
    "evaluate_spline",
    "evaluate_spline_derivative",
]

#: 每通道系数行数（constant / linear / quadratic / cubic）。
_COEFFICIENT_ROWS = 4

#: 8 点 Gauss–Legendre 节点/权重（与 C++ ``box_cache.cpp`` 的 ``GAUSS_LEGENDRE_NODES/WEIGHTS``
#: 同十进制字面量 ⇒ C++/cupy 面板采样点逐位同值）。
_GL_NODES8 = (
    -0.96028985649753623168, -0.79666647741362673959, -0.52553240991632898582,
    -0.18343464249564980494, 0.18343464249564980494, 0.52553240991632898582,
    0.79666647741362673959, 0.96028985649753623168,
)
_GL_WEIGHTS8 = (
    0.10122853629037625915, 0.22238103445337447054, 0.31370664587788728734, 0.36268378337836198297,
    0.36268378337836198297, 0.31370664587788728734, 0.22238103445337447054, 0.10122853629037625915,
)
#: 带限逆变换 q 网格的复合 GL8 面板数（同 C++ ``Q_PANEL_COUNT``）。
_Q_PANEL_COUNT = 16


def calc_spline_coefficients(
    cupy, nodes: cp.ndarray | np.ndarray, values: cp.ndarray | np.ndarray
) -> cp.ndarray:
    """NOT_A_KNOT 三次样条系数（同 C++ ``CubicSpline1D::build``；``values`` = ``(channels, n)``）。

    Args
        cupy: cupy 模块句柄（由 ``workspace.cupy`` 传入，禁二次 import）。
        nodes: ``(n,)`` 节点（Bohr，严格递增，n ≥ 4）。
        values: ``(channels, n)`` 节点函数值（device float64）。

    Returns
        ``(channels, 4, n-1)`` device 系数（局部坐标 ``t = x − nodes[i]`` 的
        ``((cubic·t + quadratic)·t + linear)·t + constant``）。

    Raises
        ValueError: 节点数 < 4 / 非严格递增 / 形状不符。
    """
    node = cupy.asarray(nodes, dtype=cupy.float64).reshape(-1)
    table = cupy.asarray(values, dtype=cupy.float64)
    count = int(node.size)
    if count < 4:
        raise ValueError(f"三次样条节点数须 ≥ 4（NOT_A_KNOT 下限），收到 {count}")
    if table.ndim != 2 or int(table.shape[1]) != count:
        raise ValueError(f"样条值表形状须为 (channels, {count})，收到 {tuple(table.shape)}")
    if not bool(cupy.asnumpy(cupy.all(node[1:] > node[:-1]))):
        raise ValueError("三次样条节点须严格递增")
    spacing = node[1:] - node[:-1]
    unknown = count - 2
    diagonal = 2.0 * (spacing[:-1] + spacing[1:])
    lower = spacing[:-1].copy()
    upper = spacing[1:].copy()
    first_spacing = spacing[0]
    second_spacing = spacing[1]
    diagonal[0] = 2.0 * (first_spacing + second_spacing) + (
        first_spacing * (first_spacing + second_spacing) / second_spacing
    )
    upper[0] = second_spacing - first_spacing * first_spacing / second_spacing
    last_spacing = spacing[-1]
    before_spacing = spacing[-2]
    diagonal[unknown - 1] = 2.0 * (before_spacing + last_spacing) + (
        last_spacing * (before_spacing + last_spacing) / before_spacing
    )
    lower[unknown - 1] = before_spacing - last_spacing * last_spacing / before_spacing
    matrix = cupy.zeros((unknown, unknown), dtype=cupy.float64)
    index = cupy.arange(unknown)
    matrix[index, index] = diagonal
    matrix[index[1:], index[:-1]] = lower[1:]
    matrix[index[:-1], index[1:]] = upper[:-1]
    right = 6.0 * (
        (table[:, 2:] - table[:, 1:-1]) / spacing[1:]
        - (table[:, 1:-1] - table[:, :-2]) / spacing[:-1]
    )
    moments = cupy.zeros((int(table.shape[0]), count), dtype=cupy.float64)
    moments[:, 1:-1] = cupy.linalg.solve(matrix, right.T).T
    moments[:, 0] = ((first_spacing + second_spacing) * moments[:, 1]
                     - first_spacing * moments[:, 2]) / second_spacing
    moments[:, -1] = ((before_spacing + last_spacing) * moments[:, -2]
                      - last_spacing * moments[:, -3]) / before_spacing
    constant = table[:, :-1]
    linear = (table[:, 1:] - table[:, :-1]) / spacing - spacing * (
        2.0 * moments[:, :-1] + moments[:, 1:]
    ) / 6.0
    quadratic = 0.5 * moments[:, :-1]
    cubic = (moments[:, 1:] - moments[:, :-1]) / (6.0 * spacing)
    return cupy.stack([constant, linear, quadratic, cubic], axis=1)


def evaluate_spline(
    cupy, coefficients: cp.ndarray, nodes: cp.ndarray, points: cp.ndarray | np.ndarray
) -> cp.ndarray:
    """批量样条求值（含区间外端点一阶导线性外推；同 C++ ``evaluate_channel``）。

    Args
        cupy: cupy 模块句柄。
        coefficients: ``(channels, 4, n-1)`` device 系数（:func:`calc_spline_coefficients` 产物）。
        nodes: ``(n,)`` 节点（device）。
        points: ``(npoints,)`` 自变量（device）。

    Returns
        ``(channels, npoints)`` device float64。
    """
    node = cupy.asarray(nodes, dtype=cupy.float64).reshape(-1)
    coeff = cupy.asarray(coefficients, dtype=cupy.float64)
    query = cupy.asarray(points, dtype=cupy.float64).reshape(-1)
    intervals = int(node.size) - 1
    interval = cupy.clip(
        cupy.searchsorted(node, query, side="right") - 1, 0, intervals - 1
    )
    delta = query - node[interval]
    values = coeff[:, 0, interval] + delta * (
        coeff[:, 1, interval]
        + delta * (coeff[:, 2, interval] + delta * coeff[:, 3, interval])
    )
    below = coeff[:, 0, 0][:, None] + coeff[:, 1, 0][:, None] * (query - node[0])
    tail = coeff[:, :, intervals - 1]
    spacing = node[-1] - node[-2]
    last_value = tail[:, 0:1] + spacing * (
        tail[:, 1:2] + spacing * (tail[:, 2:3] + spacing * tail[:, 3:4])
    )
    last_slope = tail[:, 1:2] + spacing * (2.0 * tail[:, 2:3] + 3.0 * spacing * tail[:, 3:4])
    above = last_value + last_slope * (query - node[-1])
    values = cupy.where((query < node[0])[None, :], below, values)
    return cupy.where((query > node[-1])[None, :], above, values)


def evaluate_spline_derivative(
    cupy, coefficients: cp.ndarray, nodes: cp.ndarray, points: cp.ndarray | np.ndarray
) -> cp.ndarray:
    """批量样条一阶导（区间外为端点斜率；同 C++ ``evaluate_channel_derivative``）。"""
    node = cupy.asarray(nodes, dtype=cupy.float64).reshape(-1)
    coeff = cupy.asarray(coefficients, dtype=cupy.float64)
    query = cupy.asarray(points, dtype=cupy.float64).reshape(-1)
    intervals = int(node.size) - 1
    interval = cupy.clip(
        cupy.searchsorted(node, query, side="right") - 1, 0, intervals - 1
    )
    delta = query - node[interval]
    values = coeff[:, 1, interval] + delta * (
        2.0 * coeff[:, 2, interval] + 3.0 * delta * coeff[:, 3, interval]
    )
    tail = coeff[:, :, intervals - 1]
    spacing = node[-1] - node[-2]
    last_slope = tail[:, 1:2] + spacing * (2.0 * tail[:, 2:3] + 3.0 * spacing * tail[:, 3:4])
    first = cupy.broadcast_to(coeff[:, 1, 0][:, None], values.shape)
    above = cupy.broadcast_to(last_slope, values.shape)
    values = cupy.where((query < node[0])[None, :], first, values)
    return cupy.where((query > node[-1])[None, :], above, values)


def build_beta_radial_spline(
    cupy, nodes: cp.ndarray, radial_channels: cp.ndarray
) -> cp.ndarray:
    """S1 β 径向样条（同 C++ ``build_beta_radial_spline``）。

    Args
        cupy: cupy 模块句柄。
        nodes: ``(n,)`` 径向网格（device）。
        radial_channels: ``(channels, n)`` ``r·β(r)`` 原样通道表（device）。

    Returns
        ``(channels, 4, n-1)`` device 系数。
    """
    node = cupy.asarray(nodes, dtype=cupy.float64).reshape(-1)
    radial = cupy.asarray(radial_channels, dtype=cupy.float64)
    first_node = float(cupy.asnumpy(node[0]))
    if first_node != 0.0:
        return calc_spline_coefficients(cupy, node, radial / node[None, :])
    raw = calc_spline_coefficients(cupy, node, radial)
    slope_first = raw[:, 1, 0]
    # 首点 l'Hôpital β(0) = lim f/r = f'(0)：同 C++ `table[0] − table_spline.evaluate(−1.0)`
    # （同节点 f 表样条的端点线性外推；同式同序保逐位）。
    zero_radius = radial[:, 0] - (
        radial[:, 0] + slope_first * (-1.0 - node[0])
    )
    values = cupy.concatenate(
        [zero_radius[:, None], radial[:, 1:] / node[1:][None, :]], axis=1
    )
    return calc_spline_coefficients(cupy, node, values)


def _gl_panels(cupy, lower: cp.ndarray, upper: cp.ndarray) -> tuple[cp.ndarray, cp.ndarray]:
    """复合 8 点 GL：逐面板 ``(lower, upper)`` → 采样半径/权重（同 C++ ``box_cache.cpp`` 同序）。"""
    half = 0.5 * (upper - lower)
    middle = 0.5 * (upper + lower)
    nodes = cupy.asarray(_GL_NODES8, dtype=cupy.float64)
    weights = cupy.asarray(_GL_WEIGHTS8, dtype=cupy.float64)
    radius = (middle[:, None] + half[:, None] * nodes[None, :]).reshape(-1)
    weight = (half[:, None] * weights[None, :]).reshape(-1)
    return radius, weight


def build_masked_projector_spline(
    cupy,
    coefficients: cp.ndarray,
    nodes: cp.ndarray,
    beta_radial: cp.ndarray,
    beta_support_radii: cp.ndarray | np.ndarray,
    angular: Sequence[int],
    mask_nodes: cp.ndarray,
    mask_values: cp.ndarray,
    cutoff_radius: float,
    eta: float,
) -> cp.ndarray:
    """S1 掩模带限投影子径向样条（同 C++ ``build_masked_projector_spline``）。

    对每通道（l,ζ）：``w_m(r)=β(r)/m(r)``（r ≤ r_0；r_0 = 显式传入的 UPF ``PP_BETA``
    原生 ``cutoff_radius``，须 ``cutoff_radius > r_0``）→ 径向球 Bessel FT → 带限
    ``|q| < q_max = 2η/r_c`` → 逆 FT（含 ``2/π``）→ ``g(r)=w_m'(r)·m(r)``；输出节点
    ``{0} ∪ mask_nodes``。

    Args
        cupy: cupy 模块句柄。
        coefficients: ``(channels, 4, n-1)`` β 径向样条系数（同 C++ S1 β 样条）。
        nodes: ``(n,)`` β 径向网格（device）。
        beta_radial: ``(channels, n)`` UPF β 原样 ``r·β`` 通道表（device）。
        beta_support_radii: ``(channels,)`` 逐通道支撑半径 r_0（Bohr；UPF ``cutoff_radius``）。
        angular: 逐通道 l（长度 = channels）。
        mask_nodes: ``(m,)`` Wang mask 径向网格（device；末项 = r_c）。
        mask_values: ``(m,)`` mask 值表（device）。
        cutoff_radius: r_c（Bohr）。
        eta: mask 参数 η = q_c·r_c（无量纲）。

    Returns
        ``(channels, 4, m)`` device 系数（节点 ``{0} ∪ mask_nodes``，区间数 = m）。

    Raises
        ValueError: 尺寸不符 / 通道全零 / r_0 非法 / ``r_c ≤ r_0`` / 被积区间 mask ≤ 0。
    """
    node = cupy.asarray(nodes, dtype=cupy.float64).reshape(-1)
    radial_table = cupy.asarray(beta_radial, dtype=cupy.float64)
    support_table = cupy.asarray(beta_support_radii, dtype=cupy.float64).reshape(-1)
    mask_node = cupy.asarray(mask_nodes, dtype=cupy.float64).reshape(-1)
    mask_value = cupy.asarray(mask_values, dtype=cupy.float64).reshape(-1)
    beta_coeff = cupy.asarray(coefficients, dtype=cupy.float64)
    channels = int(radial_table.shape[0])
    if len(angular) != channels or int(beta_coeff.shape[0]) != channels:
        raise ValueError(
            f"通道角动量/样条/β 表通道数不符：{len(angular)}/{int(beta_coeff.shape[0])}/{channels}"
        )
    if int(support_table.size) != channels:
        raise ValueError(
            f"逐通道支撑半径表长({int(support_table.size)})须等于通道数({channels})"
        )
    if int(mask_value.size) != int(mask_node.size):
        raise ValueError(
            f"mask 表长({int(mask_value.size)})须等于 mask 节点数({int(mask_node.size)})"
        )
    if not float(cutoff_radius) > 0.0 or not np.isfinite(float(cutoff_radius)):
        raise ValueError(f"cutoff_radius 须为有限正数（Bohr），收到 {cutoff_radius!r}")
    if not float(eta) > 0.0 or not np.isfinite(float(eta)):
        raise ValueError(f"eta 须为有限正数，收到 {eta!r}")
    if not float(cupy.asnumpy(mask_node[0])) > 0.0:
        raise ValueError("mask 节点须全为正（r > 0）")
    mask_coeff = calc_spline_coefficients(cupy, mask_node, mask_value[None, :])
    output_nodes = cupy.concatenate(
        [cupy.zeros(1, dtype=cupy.float64), mask_node]
    )
    # q 网格：16 面板复合 GL8 于 [0, q_max]（同 C++ 同式同序）。
    q_max = 2.0 * float(eta) / float(cutoff_radius)
    panel = cupy.arange(_Q_PANEL_COUNT + 1, dtype=cupy.float64)
    panel_width = q_max / float(_Q_PANEL_COUNT)
    q_radius, q_weight = _gl_panels(
        cupy, panel_width * panel[:-1], panel_width * panel[1:]
    )
    mask_zero = evaluate_spline(
        cupy, mask_coeff, mask_node, cupy.zeros(1, dtype=cupy.float64)
    )[0]
    if not float(cupy.asnumpy(mask_zero[0])) > 0.0:
        raise ValueError("mask 在 r = 0 的外推值须为正")
    mask_output = cupy.concatenate([mask_zero, mask_value])
    channel_values: list[cp.ndarray] = []
    for channel in range(channels):
        angular_momentum = int(angular[channel])
        if not bool(cupy.asnumpy(cupy.any(radial_table[channel] != 0.0))):
            raise ValueError(f"β 通道 {channel} 径向表全零")
        support_radius = float(cupy.asnumpy(support_table[channel]))
        if not support_radius > 0.0 or not np.isfinite(support_radius):
            raise ValueError(
                f"β 通道 {channel} 支撑半径 r_0 须为有限正数，收到 {support_radius!r}"
            )
        if not float(cutoff_radius) > support_radius:
            raise ValueError(
                f"r_c({float(cutoff_radius)}) 须大于 β 支撑 r_0({support_radius})（通道 {channel}）"
            )
        edges = cupy.sort(
            cupy.concatenate(
                [
                    cupy.zeros(1, dtype=cupy.float64),
                    node[(node > 0.0) & (node < support_radius)],
                    mask_node[(mask_node > 0.0) & (mask_node < support_radius)],
                    cupy.asarray([support_radius], dtype=cupy.float64),
                ]
            )
        )
        keep = cupy.concatenate(
            [cupy.ones(1, dtype=cupy.bool_), edges[1:] > edges[:-1]]
        )
        edges = edges[keep]
        sample_radius, sample_weight = _gl_panels(cupy, edges[:-1], edges[1:])
        beta_samples = evaluate_spline(cupy, beta_coeff, node, sample_radius)[channel]
        mask_sample = evaluate_spline(cupy, mask_coeff, mask_node, sample_radius)[0]
        if not bool(cupy.asnumpy(cupy.all(mask_sample > 0.0))):
            raise ValueError(f"被积区间内 mask 须为正（通道 {channel}）")
        wm = beta_samples / mask_sample
        weighted = ((wm * sample_radius) * sample_radius) * sample_weight
        bessel_forward = calc_spherical_bessel(
            angular_momentum, sample_radius[:, None] * q_radius[None, :]
        )
        wm_fourier = bessel_forward.T @ weighted
        q_measure = ((wm_fourier * q_radius) * q_radius) * q_weight
        bessel_inverse = calc_spherical_bessel(
            angular_momentum, output_nodes[:, None] * q_radius[None, :]
        )
        wprime = (2.0 / np.pi) * (bessel_inverse @ q_measure)
        channel_values.append(wprime * mask_output)
    stacked = cupy.stack(channel_values, axis=0)
    return calc_spline_coefficients(cupy, output_nodes, stacked)


def build_short_radial_spline(
    cupy,
    nodes: cp.ndarray,
    local_values: cp.ndarray | np.ndarray,
    mask_nodes: cp.ndarray,
    mask_values: cp.ndarray,
    cutoff_radius: float,
) -> cp.ndarray:
    """S1 v_sr 径向样条（``V_loc·m``；同 C++ ``build_short_radial_spline``）。"""
    node = cupy.asarray(nodes, dtype=cupy.float64).reshape(-1)
    local = cupy.asarray(local_values, dtype=cupy.float64).reshape(-1)
    mask_node = cupy.asarray(mask_nodes, dtype=cupy.float64).reshape(-1)
    mask_value = cupy.asarray(mask_values, dtype=cupy.float64).reshape(-1)
    if int(local.size) != int(node.size):
        raise ValueError(
            f"V_loc 表长({int(local.size)})须等于节点数({int(node.size)})"
        )
    if int(mask_value.size) != int(mask_node.size):
        raise ValueError(
            f"mask 表长({int(mask_value.size)})须等于 mask 节点数({int(mask_node.size)})"
        )
    if not float(cutoff_radius) > 0.0 or not np.isfinite(float(cutoff_radius)):
        raise ValueError(f"cutoff_radius 须为有限正数（Bohr），收到 {cutoff_radius!r}")
    mask_coeff = calc_spline_coefficients(cupy, mask_node, mask_value[None, :])
    mask_at_nodes = evaluate_spline(cupy, mask_coeff, mask_node, node)[0]
    # m(r > rc) 严格 0（与 C++ 截断口径一致）⇒ v_sr 节点值同为 0。
    mask_at_nodes = cupy.where(node <= float(cutoff_radius), mask_at_nodes, 0.0)
    return calc_spline_coefficients(cupy, node, (local * mask_at_nodes)[None, :])


def calc_beta_y_table(
    cupy,
    coefficients: cp.ndarray,
    nodes: cp.ndarray,
    angular: Sequence[int],
    cutoff_radius: float,
    radii: cp.ndarray,
    unit: cp.ndarray,
) -> cp.ndarray:
    """kb 投影子表 ``g(r)·Y_lm(r̂)``（同 C++ ``calc_beta_y_table``；``r > rc`` 严格 0）。

    行序 = 通道序 → m = −l..+l 升序；输入系数 = S1 掩模带限投影子样条（``g = w_m'·m``）。
    """
    if not float(cutoff_radius) > 0.0 or not np.isfinite(float(cutoff_radius)):
        raise ValueError(f"cutoff_radius 须为有限正数（Bohr），收到 {cutoff_radius!r}")
    radial = evaluate_spline(cupy, coefficients, nodes, radii)
    radius = cupy.asarray(radii, dtype=cupy.float64).reshape(-1)
    inside = radius <= float(cutoff_radius)
    unit_vectors = cupy.asarray(unit, dtype=cupy.float64).reshape(-1, 3)
    rows = []
    for channel, level in enumerate(angular):
        angular_momentum = int(level)
        for magnetic in range(-angular_momentum, angular_momentum + 1):
            harmonic = calc_real_spherical_harmonic(angular_momentum, magnetic, unit_vectors)
            rows.append(cupy.where(inside, radial[channel] * harmonic, 0.0))
    if not rows:
        return cupy.zeros((0, int(radial.shape[1])), dtype=cupy.float64)
    return cupy.stack(rows, axis=0)


def calc_short_box_table(
    cupy,
    coefficients: cp.ndarray,
    nodes: cp.ndarray,
    cutoff_radius: float,
    radii: cp.ndarray,
) -> cp.ndarray:
    """v_sr 盒表（同 C++ ``calc_short_box_table``；``r > rc`` 或非有限半径严格 0）。"""
    values = evaluate_spline(cupy, coefficients, nodes, radii)[0]
    radius = cupy.asarray(radii, dtype=cupy.float64).reshape(-1)
    return cupy.where(radius <= float(cutoff_radius), values, 0.0)


def calc_short_box_gradient_table(
    cupy,
    coefficients: cp.ndarray,
    nodes: cp.ndarray,
    cutoff_radius: float,
    radii: cp.ndarray,
    unit: cp.ndarray,
) -> cp.ndarray:
    """v_sr 盒点空间梯度表（同 C++ ``calc_short_box_gradient_table``；(npoints, 3) 点主序）。

    ``∇_r v_sr(r_p) = (dv_sr/dr)(r_p)·unit_p``（径向导数取 S1 v_sr 样条解析一阶导
    ``evaluate_spline_derivative``，禁有限差分）；``r > rc`` 或非有限半径严格 0（与
    ``calc_short_box_table`` 同一截断条件）；零半径点 ``unit`` 为零向量 ⇒ 梯度严格 0。
    """
    derivative = evaluate_spline_derivative(cupy, coefficients, nodes, radii)[0]
    radius = cupy.asarray(radii, dtype=cupy.float64).reshape(-1)
    direction = cupy.asarray(unit, dtype=cupy.float64).reshape(-1, 3)
    gradient = derivative[:, None] * direction
    return cupy.where((radius <= float(cutoff_radius))[:, None], gradient, 0.0)


def _solid_harmonic_gradients(
    cupy, unit: cp.ndarray, maximum_angular: int
) -> tuple[cp.ndarray, cp.ndarray]:
    """归一化前实心球谐 Q 与其 Cartesian 梯度（同 C++ ``solid_harmonic_gradients``）。

    Returns
        ``(solid, gradient)``：``(stride, stride, npoints)`` 与 ``(3, stride, stride, npoints)``
        complex128（布局 ``[order, angular]``；``order`` = |m|、``angular`` = l）。
    """
    stride = int(maximum_angular) + 1
    point_count = int(unit.shape[0])
    solid = cupy.zeros((stride, stride, point_count), dtype=cupy.complex128)
    gradient = cupy.zeros((3, stride, stride, point_count), dtype=cupy.complex128)
    direction_x = unit[:, 0]
    direction_y = unit[:, 1]
    direction_z = unit[:, 2]
    complex_w = direction_x + 1j * direction_y
    complex_derivatives = (
        cupy.ones(point_count, dtype=cupy.complex128),
        cupy.full(point_count, 1j, dtype=cupy.complex128),
        cupy.zeros(point_count, dtype=cupy.complex128),
    )
    radius_squared = direction_x * direction_x + direction_y * direction_y + (
        direction_z * direction_z
    )
    solid[0, 0] = 1.0
    for order in range(1, stride):
        factor = 2.0 * order - 1.0
        previous = solid[order - 1, order - 1]
        solid[order, order] = factor * complex_w * previous
        for component in range(3):
            gradient[component, order, order] = factor * (
                complex_derivatives[component] * previous
                + complex_w * gradient[component, order - 1, order - 1]
            )
    for order in range(stride):
        if order + 1 < stride:
            factor = 2.0 * order + 1.0
            previous = solid[order, order]
            solid[order, order + 1] = factor * direction_z * previous
            for component in range(3):
                z_component = 1.0 if component == 2 else 0.0
                gradient[component, order, order + 1] = factor * (
                    z_component * previous + direction_z * gradient[component, order, order]
                )
        for angular in range(order + 2, stride):
            previous_one = solid[order, angular - 1]
            previous_two = solid[order, angular - 2]
            denominator = float(angular - order)
            first = 2.0 * angular - 1.0
            second = float(angular + order) - 1.0
            solid[order, angular] = (
                first * direction_z * previous_one - second * radius_squared * previous_two
            ) / denominator
            for component in range(3):
                z_component = 1.0 if component == 2 else 0.0
                first_term = first * (
                    z_component * previous_one
                    + direction_z * gradient[component, order, angular - 1]
                )
                second_term = second * (
                    2.0 * unit[:, component] * previous_two
                    + radius_squared * gradient[component, order, angular - 2]
                )
                gradient[component, order, angular] = (first_term - second_term) / denominator
    return solid, gradient


def calc_beta_y_gradient(
    cupy,
    coefficients: cp.ndarray,
    nodes: cp.ndarray,
    angular: Sequence[int],
    cutoff_radius: float,
    radii: cp.ndarray,
    unit: cp.ndarray,
) -> cp.ndarray:
    """投影子表 ``g(r)·Y_lm(r̂)`` 的 Cartesian 梯度表（同 C++ ``calc_beta_y_gradient``）。

    行序 = ``3·table_row + component``（component 0/1/2 = x/y/z；table_row 序同
    :func:`calc_beta_y_table`）；零半径点与 ``r > rc``（或非有限）点梯度置 0。
    """
    if not float(cutoff_radius) > 0.0 or not np.isfinite(float(cutoff_radius)):
        raise ValueError(f"cutoff_radius 须为有限正数（Bohr），收到 {cutoff_radius!r}")
    beta = evaluate_spline(cupy, coefficients, nodes, radii)
    beta_prime = evaluate_spline_derivative(cupy, coefficients, nodes, radii)
    unit_vectors = cupy.asarray(unit, dtype=cupy.float64).reshape(-1, 3)
    radius = cupy.asarray(radii, dtype=cupy.float64).reshape(-1)
    maximum = max(int(level) for level in angular) if angular else 0
    solid, gradient = _solid_harmonic_gradients(cupy, unit_vectors, maximum)
    positive = (radius > 0.0) & (radius <= float(cutoff_radius))
    safe_radius = cupy.where(positive, radius, 1.0)
    rows = []
    for channel, level in enumerate(angular):
        angular_momentum = int(level)
        radial_beta = beta[channel] / safe_radius
        radial_derivative = beta_prime[channel] - float(angular_momentum) * radial_beta
        for magnetic in range(-angular_momentum, angular_momentum + 1):
            order = abs(magnetic)
            norm = _real_harmonic_norm(angular_momentum, magnetic, order)
            harmonic = solid[order, angular_momentum]
            value = cupy.real(harmonic) if magnetic >= 0 else cupy.imag(harmonic)
            for component in range(3):
                term = gradient[component, order, angular_momentum]
                harmonic_gradient = cupy.real(term) if magnetic >= 0 else cupy.imag(term)
                gradient_value = (
                    radial_derivative * norm * value * unit_vectors[:, component]
                    + radial_beta * norm * harmonic_gradient
                )
                rows.append(cupy.where(positive, gradient_value, 0.0))
    if not rows:
        return cupy.zeros((0, int(radius.size)), dtype=cupy.float64)
    return cupy.stack(rows, axis=0)
