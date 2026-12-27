"""wave-38/RS-C1 共享测试夹具（**不是**测试模块）：盒缓存表的独立 numpy 参考实现。

``reference_beta_y`` = Wang 带限投影子 ``g(r)·Y_lm(r̂)``（``g = w_m'·m``）表参考；
``reference_vsr`` = ``v_sr = V_loc·m`` 参考。与生产实现（C++ / cupy）独立：用
``adm.math.CubicSpline1D`` + ``adm.scf.bessel.calc_spherical_bessel`` + numpy 直接构造。
被 ``test_box_cache.py`` 等共享；口径参数从 session 的盒描述符（rc/eta）读取。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from adm.math.spline import CubicSpline1D
from adm.scf.bessel import calc_spherical_bessel
from adm.scf.spherical_harmonic import calc_real_spherical_harmonic
from adm.session._boxes.geometry import mask_radial_table

if TYPE_CHECKING:
    from adm.session import Session


_GL8_NODES, _GL8_WEIGHTS = np.polynomial.legendre.leggauss(8)


def _gl_panels(lower: np.ndarray, upper: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """复合 GL8 面板采样（独立 numpy 实现，同 C++ 面板公式）。"""
    half = 0.5 * (upper - lower)
    middle = 0.5 * (upper + lower)
    radius = (middle[:, None] + half[:, None] * _GL8_NODES[None, :]).reshape(-1)
    weight = (half[:, None] * _GL8_WEIGHTS[None, :]).reshape(-1)
    return radius, weight


def _masked_projector_spline(
    session: Session, beta_support_radii: np.ndarray
) -> tuple[CubicSpline1D, np.ndarray, float]:
    """独立 numpy 参考：Wang 带限投影子 g = w_m'·m（wave-38/RS-C1；同 C++ 构造）。

    返回 ``(g_spline, output_nodes, rc)``；节点 = ``{0} ∪ mask_nodes``。
    ``beta_support_radii`` = 逐通道支撑半径 r_0（UPF PP_BETA 原生 ``cutoff_radius``；显式传入，
    禁由网格非零扫描推导）。
    """
    boxes = session.boxes_descriptor()
    rc = float(boxes["rc_by_species"][0])
    eta = float(boxes["eta"])
    nodes = np.asarray(session.pwproj_grid_radius(0), dtype=np.float64)
    radial = np.asarray(session.pwproj_radial(0), dtype=np.float64)
    momenta = np.asarray(session.pwproj_angular_momenta(0), dtype=np.int64).reshape(-1)
    support_radii = np.asarray(beta_support_radii, dtype=np.float64).reshape(-1)
    if int(support_radii.size) != int(momenta.size):
        raise ValueError(
            f"beta_support_radii 长({int(support_radii.size)})须等于通道数({int(momenta.size)})"
        )
    tables = radial.reshape(momenta.size, nodes.size)
    channels: list[np.ndarray] = []
    for channel in range(momenta.size):
        table = np.asarray(tables[channel], dtype=np.float64)
        if float(nodes[0]) == 0.0:
            first = float(
                table[0]
                - CubicSpline1D(nodes, table, boundary="not_a_knot").evaluate(
                    np.array([-1.0], dtype=np.float64)
                )[0]
            )
            values = np.concatenate(([first], table[1:] / nodes[1:]))
        else:
            values = table / nodes
        channels.append(np.ascontiguousarray(values, dtype=np.float64))
    beta_spline = CubicSpline1D.vector_valued(nodes, channels, boundary="not_a_knot")
    mask_nodes, mask_values = mask_radial_table(eta, rc)
    mask_spline = CubicSpline1D(mask_nodes, mask_values, boundary="not_a_knot")
    output_nodes = np.concatenate(([0.0], mask_nodes))
    mask_output = mask_spline.evaluate(output_nodes)
    mask_output[1:] = mask_values
    q_max = 2.0 * eta / rc
    q_edges = np.linspace(0.0, q_max, 17)
    q_radius, q_weight = _gl_panels(q_edges[:-1], q_edges[1:])
    g_channels: list[np.ndarray] = []
    for channel, angular in enumerate(momenta):
        support = float(support_radii[channel])
        edges = np.unique(
            np.sort(
                np.concatenate(
                    ([0.0, support], nodes[(nodes > 0.0) & (nodes < support)],
                     mask_nodes[(mask_nodes > 0.0) & (mask_nodes < support)])
                )
            )
        )
        sample_radius, sample_weight = _gl_panels(edges[:-1], edges[1:])
        beta_sample = np.asarray(beta_spline.evaluate_vector_batch(sample_radius)[channel])
        mask_sample = mask_spline.evaluate(sample_radius)
        wm = beta_sample / mask_sample
        weighted = wm * sample_radius * sample_radius * sample_weight
        wm_fourier = calc_spherical_bessel(
            int(angular), np.outer(sample_radius, q_radius)
        ).T @ weighted
        q_measure = wm_fourier * q_radius * q_radius * q_weight
        wprime = (2.0 / np.pi) * (
            calc_spherical_bessel(int(angular), np.outer(output_nodes, q_radius)) @ q_measure
        )
        g_channels.append(wprime * mask_output)
    spline = CubicSpline1D.vector_valued(
        output_nodes, [np.ascontiguousarray(item) for item in g_channels],
        boundary="not_a_knot",
    )
    return spline, output_nodes, rc


def reference_beta_y(
    session: Session, radii: np.ndarray, unit: np.ndarray, beta_support_radii: np.ndarray
) -> np.ndarray:
    """Python 独立参考：带限投影子 ``g(r)·Y_lm(r̂)``（行序 l→ζ→m；r > rc 严格 0）。"""
    momenta = np.asarray(session.pwproj_angular_momenta(0), dtype=np.int64).reshape(-1)
    spline, _nodes, rc = _masked_projector_spline(session, beta_support_radii)
    g = np.asarray(spline.evaluate_vector_batch(radii), dtype=np.float64)
    inside = np.asarray(radii, dtype=np.float64) <= rc
    rows: list[np.ndarray] = []
    for channel, angular in enumerate(momenta):
        for magnetic in range(-int(angular), int(angular) + 1):
            rows.append(
                np.where(
                    inside,
                    g[channel] * calc_real_spherical_harmonic(int(angular), magnetic, unit),
                    0.0,
                )
            )
    return np.stack(rows, axis=0)


def reference_vsr(upf: dict, session: Session, radii: np.ndarray) -> np.ndarray:
    """v_sr = V_loc·m 直积（S1 定义式）：节点直积后再过 NOT_A_KNOT 样条，r > rc 严格 0。"""
    boxes = session.boxes_descriptor()
    rc = float(boxes["rc_by_species"][0])
    eta = float(boxes["eta"])
    nodes = np.array(session.pwproj_grid_radius(0), dtype=np.float64, copy=True)
    local = np.asarray(upf["local"], dtype=np.float64)
    mesh, table = mask_radial_table(eta, rc)
    mask_spline = CubicSpline1D(mesh, table, boundary="not_a_knot")
    mask_at_nodes = np.where(nodes <= rc, mask_spline.evaluate(nodes), 0.0)
    vsr_spline = CubicSpline1D(nodes, local * mask_at_nodes, boundary="not_a_knot")
    return np.where(radii <= rc, vsr_spline.evaluate(radii), 0.0)


