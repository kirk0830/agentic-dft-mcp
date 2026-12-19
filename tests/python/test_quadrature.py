"""wave-21/W3：setup 期格点构造 + W1 盒求积原语（``adm.scf.quadrature``）单测。

独立参照口径（A1 报告 Q1-Q3/Q9）：

- Fejér-1 权重：用 Vandermonde 矩方程独立解插值权重对照；并测多项式精确到 order−1 阶
  （order 阶**不**精确——声明口径诚实）。
- Treutler-M4 简化变体：节点单调、内端 r→0、外端逼近 R；含 r² 的 3D 积分与解析值对照
  （∫r²e^{−r}dr 解析；1D 权重和 vs R 的系统偏差按文档 atol=1e-5 断言）。
- Lebedev：Σw=4π、单位向量、(1/2π/3) 矩；scipy (3, m) 布局转置（m, 3）由形状与矩验证。
- 球面合成：r² 在组合层乘（体积、∫r²dV、∫x²dV 解析值）。
- 均匀盒格点：消费既有 AtomBox（build_atom_boxes），只做坐标解码；权重 = ΔV。
- integrate_boxes：复场手算小例（共轭第一参数）、实场、以及格点构造 + 核端到端积分。
"""

from __future__ import annotations

import numpy as np
import pytest

import adm
from adm.scf.atom_box import build_atom_boxes
from adm.scf.quadrature import (
    _fejer_rule,
    build_box_grids,
    build_lebedev_grid,
    build_radial_grid,
    build_spherical_grid,
    integrate_boxes,
)


def _lagrange_weights(nodes: np.ndarray) -> np.ndarray:
    """独立参照：由 ∫₋₁¹ x^k dx 矩方程解 Lagrange 基插值权重（Vandermonde 方程）。"""
    order = int(nodes.size)
    moments = np.array(
        [2.0 / (k + 1) if k % 2 == 0 else 0.0 for k in range(order)], dtype=np.float64
    )
    matrix = np.vander(nodes, N=order, increasing=True).T
    return np.linalg.solve(matrix, moments)


def test_fejer_weights_match_independent_vandermonde_reference():
    nodes, weights = _fejer_rule(12)
    reference = _lagrange_weights(nodes)
    assert np.max(np.abs(weights - reference)) < 1e-10
    # Gauss-Chebyshev 第一类零点：内部节点、cos((2i-1)π/2n) 升/降序均可（这里为降序）。
    expected = np.cos((2 * np.arange(1, 13) - 1) * np.pi / 24.0)
    assert np.allclose(nodes, expected, rtol=0.0, atol=1e-15)
    assert np.all(np.abs(nodes) < 1.0)


def test_fejer_rule_is_exact_to_order_minus_one_not_order():
    """Fejér-1 对次数 ≤ order−1 精确；order 阶不精确（禁 over-claim n 阶）。"""
    order = 12
    nodes, weights = _fejer_rule(order)
    for degree in range(order):
        exact = 2.0 / (degree + 1) if degree % 2 == 0 else 0.0
        assert abs(float(np.sum(weights * nodes**degree)) - exact) < 1e-12
    higher_exact = 2.0 / (order + 1)
    assert abs(float(np.sum(weights * nodes**order)) - higher_exact) > 1e-6


def test_radial_grid_treutler_mapping_nodes_and_weights():
    order, outer_radius = 50, 3.0
    radii, weights = build_radial_grid(order, outer_radius)
    assert radii.shape == (order,) and weights.shape == (order,)
    assert radii.dtype == np.float64 and weights.dtype == np.float64
    assert radii.flags.c_contiguous and weights.flags.c_contiguous
    assert np.all(np.diff(radii) > 0.0)  # 升序
    assert radii[0] > 0.0 and radii[-1] < outer_radius
    assert np.all(weights > 0.0)
    # 1D 权重和 vs R：α<1 在 x=−1 处 dr/dx 可积发散 ⇒ ~5e-7 系统偏差（文档明示；atol=1e-5）。
    assert abs(float(weights.sum()) - outer_radius) < 1e-5
    # 含 r² 的积分不受影响：∫₀^R r² e^{−r} dr 解析值 2 − (R²+2R+2)e^{−R}。
    exact = 2.0 - (outer_radius**2 + 2.0 * outer_radius + 2.0) * np.exp(-outer_radius)
    numeric = float(np.sum(radii**2 * np.exp(-radii) * weights))
    assert abs(numeric - exact) < 1e-12
    # 径向权重**不含 r²**：Σ w_r ≈ R 而不是 R³/3（量级判据，防把 r² 乘回径向权重）。
    assert abs(float(weights.sum()) - outer_radius**3 / 3.0) > 1.0


def test_radial_grid_rejects_bad_arguments():
    with pytest.raises(ValueError):
        build_radial_grid(0, 3.0)
    with pytest.raises(ValueError):
        build_radial_grid(10, 0.0)
    with pytest.raises(ValueError):
        build_radial_grid(10, float("nan"))
    with pytest.raises(ValueError):
        build_radial_grid(10, float("inf"))


def test_lebedev_grid_weights_sum_and_moments():
    order = 17
    points, weights = build_lebedev_grid(order)
    assert points.ndim == 2 and points.shape[1] == 3
    assert points.shape[0] == weights.shape[0] == 110  # scipy order 17 → 110 点
    assert points.dtype == np.float64 and weights.dtype == np.float64
    assert points.flags.c_contiguous and weights.flags.c_contiguous
    assert abs(float(weights.sum()) - 4.0 * np.pi) < 1e-12
    assert np.allclose(np.linalg.norm(points, axis=1), 1.0, rtol=0.0, atol=1e-14)
    # 球面矩（独立解析）：∫x²dΩ = 4π/3，∫x²y²dΩ = 4π/15。
    assert abs(float(np.sum(weights * points[:, 0] ** 2)) - 4.0 * np.pi / 3.0) < 1e-12
    assert abs(float(np.sum(weights * points[:, 0] ** 2 * points[:, 1] ** 2)) - 4.0 * np.pi / 15.0) < 1e-12
    # scipy (3, m) 布局转置正确：z 轴两极方向存在（矩阵转置错位会破坏球面矩与单位范数）。
    assert np.any(np.abs(points[:, 2]) > 0.99)


def test_lebedev_grid_rejects_bad_order():
    with pytest.raises(ValueError):
        build_lebedev_grid(0)
    with pytest.raises(NotImplementedError):
        build_lebedev_grid(50)  # scipy 不支持的 order 显式拒绝，不静默取邻近档


def test_spherical_grid_volume_and_moments_with_r_squared_in_composition():
    radial_order, angular_order, outer_radius = 80, 17, 4.0
    points, weights = build_spherical_grid(radial_order, angular_order, outer_radius)
    assert points.shape[1] == 3
    assert points.shape[0] == weights.shape[0] == radial_order * 110
    assert points.flags.c_contiguous and weights.flags.c_contiguous
    volume = 4.0 * np.pi * outer_radius**3 / 3.0
    assert abs(float(weights.sum()) - volume) / volume < 1e-12
    # ∫ r² dV = 4πR⁵/5；∫ x² dV = 4πR⁵/15。
    radius_sq = np.einsum("ij,ij->i", points, points)
    r2_exact = 4.0 * np.pi * outer_radius**5 / 5.0
    assert abs(float(np.sum(radius_sq * weights)) - r2_exact) / r2_exact < 1e-12
    x2_exact = 4.0 * np.pi * outer_radius**5 / 15.0
    assert abs(float(np.sum(points[:, 0] ** 2 * weights)) - x2_exact) / x2_exact < 1e-12


def test_box_grids_consume_atom_box_and_decode_coordinates():
    positions = np.array([[2.0, 2.0, 2.0], [0.5, 0.5, 0.5]], dtype=np.float64)
    mesh_shape = (8, 8, 8)
    mesh_spacing = (0.5, 0.5, 0.5)
    boxes = build_atom_boxes(
        positions,
        np.array([1.2], dtype=np.float64),
        np.array([0, 0]),
        mesh_shape,
        mesh_spacing,
        (4.0, 4.0, 4.0),
    )
    points_by_box, weights_by_box = build_box_grids(boxes, mesh_shape, mesh_spacing)
    assert len(points_by_box) == len(weights_by_box) == len(boxes) == 2
    nx, ny, nz = mesh_shape
    for box, points, weights in zip(boxes, points_by_box, weights_by_box, strict=True):
        assert points.shape == (box.grid_indices.size, 3)
        assert weights.shape == (box.grid_indices.size,)
        assert points.flags.c_contiguous and weights.flags.c_contiguous
        assert np.allclose(weights, 0.125, rtol=0.0, atol=0.0)  # ΔV = dx·dy·dz
        # 坐标解码与全局 C-order 展平下标互逆（z 最快）。
        indices = np.asarray(box.grid_indices, dtype=np.int64)
        index_x = indices // (ny * nz)
        index_y = (indices // nz) % ny
        index_z = indices % nz
        assert np.allclose(points[:, 0], index_x * mesh_spacing[0], rtol=0.0, atol=0.0)
        assert np.allclose(points[:, 1], index_y * mesh_spacing[1], rtol=0.0, atol=0.0)
        assert np.allclose(points[:, 2], index_z * mesh_spacing[2], rtol=0.0, atol=0.0)
    assert build_box_grids([], mesh_shape, mesh_spacing) == ([], [])


def test_box_grids_reject_bad_inputs():
    with pytest.raises(ValueError):
        build_box_grids([], (0, 4, 4), (1.0, 1.0, 1.0))
    with pytest.raises(ValueError):
        build_box_grids([], (4, 4, 4), (1.0, -1.0, 1.0))
    with pytest.raises(TypeError):
        build_box_grids(["not-a-box"], (4, 4, 4), (1.0, 1.0, 1.0))  # type: ignore[list-item]


def _quadrature_handle():
    """W1 句柄：setup 期构造一次（句柄只持通讯域引用）。"""
    return adm.pw.BoxQuadrature(adm.parallel.CommunicationDomain())


def test_integrate_boxes_complex_hand_computed_conjugate_first():
    quadrature = _quadrature_handle()
    points = [np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float64)]
    weights = [np.array([2.0, 3.0], dtype=np.float64)]
    f_values = [np.array([1.0 + 2.0j, 3.0 - 1.0j], dtype=np.complex128)]
    g_values = [np.array([2.0 - 1.0j, 1.0 + 2.0j], dtype=np.complex128)]
    # 手算：conj(1+2i)(2−i)·2 + conj(3−i)(1+2i)·3 = −10i + (3+21i) = 3+11i。
    result = integrate_boxes(quadrature, points, weights, f_values, g_values)
    assert result.shape == (1,) and result.dtype == np.complex128
    assert result[0] == 3.0 + 11.0j
    swapped = integrate_boxes(quadrature, points, weights, g_values, f_values)
    assert swapped[0] == 3.0 - 11.0j  # ⟨g|f⟩ = conj(⟨f|g⟩)

    # 归一化因子（1/Ω 等）不在本原语：权重加倍 ⇒ 结果精确加倍；无隐式缩放。
    doubled_weights = [2.0 * weights[0]]
    assert abs(integrate_boxes(quadrature, points, doubled_weights, f_values, g_values)[0] - 2.0 * result[0]) < 1e-13
    plain = integrate_boxes(
        quadrature,
        [np.zeros((1, 3), dtype=np.float64)],
        [np.ones(1, dtype=np.float64)],
        [np.ones(1, dtype=np.float64)],
        [np.ones(1, dtype=np.float64)],
    )
    assert plain[0] == 1.0


def test_integrate_boxes_real_path_and_empty_batch():
    quadrature = _quadrature_handle()
    points = [np.array([[0.0, 0.0, 0.0], [1.0, 2.0, 3.0]], dtype=np.float64)]
    weights = [np.array([0.5, 1.5], dtype=np.float64)]
    f_values = [np.array([2.0, -1.0], dtype=np.float64)]
    g_values = [np.array([3.0, 4.0], dtype=np.float64)]
    result = integrate_boxes(quadrature, points, weights, f_values, g_values)
    assert result.dtype == np.float64
    assert result[0] == -3.0  # 2·3·0.5 + (−1)·4·1.5
    empty = integrate_boxes(quadrature, [], [], [], [])
    assert empty.shape == (0,)



def test_integrate_boxes_multi_row_batch_matches_per_row_bitwise():
    """wave-22/B4：W1 多行 f（(rows, npt)）批量档 vs 逐行单行调用逐位；行数由数据形状导出。"""
    quadrature = adm.pw.BoxQuadrature(adm.parallel.CommunicationDomain())
    rng = np.random.default_rng(20261219)
    weights = [
        np.ascontiguousarray(rng.uniform(0.1, 1.0, size=4)),
        np.ascontiguousarray(rng.uniform(0.1, 1.0, size=5)),
        np.ascontiguousarray(rng.uniform(0.1, 1.0, size=3)),
    ]
    points = [np.ascontiguousarray(rng.uniform(0.0, 2.0, size=(w.size, 3))) for w in weights]
    g_values = [
        np.ascontiguousarray(rng.normal(size=w.size) + 1j * rng.normal(size=w.size))
        for w in weights
    ]
    row_counts = (3, 2, 1)
    f_values = [
        np.ascontiguousarray(
            rng.normal(size=(rows, w.size)) + 1j * rng.normal(size=(rows, w.size))
        )
        for rows, w in zip(row_counts, weights, strict=True)
    ]
    results = integrate_boxes(quadrature, points, weights, f_values, g_values)
    assert isinstance(results, list) and len(results) == len(weights)
    for box in range(len(weights)):
        expected = np.stack(
            [
                integrate_boxes(
                    quadrature,
                    [points[box]],
                    [weights[box]],
                    [np.ascontiguousarray(f_values[box][row])],
                    [g_values[box]],
                )[0]
                for row in range(row_counts[box])
            ]
        )
        assert results[box].shape == (row_counts[box],)
        assert results[box].tobytes() == expected.tobytes()
    # 既有单行档逐位不变：返回 (nbox,) 数组。
    single = integrate_boxes(
        quadrature, points, weights, [np.ascontiguousarray(f[0]) for f in f_values], g_values
    )
    assert single.shape == (len(weights),) and single.dtype == np.complex128
    for box in range(len(weights)):
        assert single[box].tobytes() == results[box][0].tobytes()


def test_integrate_boxes_multi_row_handles_empty_box_and_rejects_ragged():
    """多行档空盒给 1 个 0 结果；f 长不是 npt 整数倍 / 行数不符显式错误。"""
    quadrature = adm.pw.BoxQuadrature(adm.parallel.CommunicationDomain())
    rng = np.random.default_rng(20261220)
    points = [
        np.ascontiguousarray(rng.uniform(0.0, 1.0, size=(4, 3))),
        np.zeros((0, 3), dtype=np.float64),
    ]
    weights = [np.ascontiguousarray(rng.uniform(0.5, 1.0, size=4)), np.zeros(0)]
    g_values = [
        np.ascontiguousarray(rng.normal(size=4) + 1j * rng.normal(size=4)),
        np.zeros(0, dtype=np.complex128),
    ]
    f_values = [
        np.ascontiguousarray(rng.normal(size=(2, 4)) + 1j * rng.normal(size=(2, 4))),
        np.zeros(0, dtype=np.complex128),
    ]
    results = integrate_boxes(quadrature, points, weights, f_values, g_values)
    assert isinstance(results, list)
    assert results[0].shape == (2,)
    assert results[1].shape == (1,) and results[1][0] == 0.0
    bad_f = [np.ascontiguousarray(rng.normal(size=(2, 4))), np.zeros(0, dtype=np.complex128)]
    with pytest.raises((ValueError, TypeError)):
        integrate_boxes(quadrature, points, weights, bad_f, g_values)
    ragged_f = [
        np.ascontiguousarray(rng.normal(size=3) + 1j * rng.normal(size=3)),
        np.zeros(0, dtype=np.complex128),
    ]
    with pytest.raises(ValueError):
        integrate_boxes(quadrature, points, weights, ragged_f, g_values)

def test_integrate_boxes_consumes_built_grids_end_to_end():
    """格点构造 + W1 核端到端：球面网格 ∫1 dV = 4πR³/3（复数场链路）。"""
    quadrature = _quadrature_handle()
    outer_radius = 3.0
    points, weights = build_spherical_grid(80, 17, outer_radius)
    ones = np.ones(points.shape[0], dtype=np.complex128)
    result = integrate_boxes(quadrature, [points], [weights], [ones], [ones])
    volume = 4.0 * np.pi * outer_radius**3 / 3.0
    assert result.dtype == np.complex128
    assert abs(result[0] - volume) < 1e-10 * volume

    # 均匀盒网格：逐盒 ∫1 dV = npts·ΔV。
    boxes = build_atom_boxes(
        np.array([[2.0, 2.0, 2.0]]),
        np.array([1.2]),
        np.array([0]),
        (8, 8, 8),
        (0.5, 0.5, 0.5),
        (4.0, 4.0, 4.0),
    )
    box_points, box_weights = build_box_grids(boxes, (8, 8, 8), (0.5, 0.5, 0.5))
    box_ones = [np.ones(item.shape[0], dtype=np.float64) for item in box_weights]
    box_result = integrate_boxes(quadrature, box_points, box_weights, box_ones, box_ones)
    assert box_result.shape == (1,) and box_result.dtype == np.float64
    assert abs(box_result[0] - boxes[0].grid_indices.size * 0.125) < 1e-12
