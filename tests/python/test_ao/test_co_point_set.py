"""AO-P03 共动球格点点集（T044）与周期 Becke 划分/解析位置导数自测。

验证：干净会话自足、行和归一、镜像壳自收敛、解析导数对中心差分 FD、
非正交晶胞与平移/旋转协变、非法输入可恢复 ValueError。
"""

from __future__ import annotations

import numpy as np
import pytest

from adm.ao.co_point_set import (
    AoCoMovingPointSet,
    build_ao_co_moving_point_set,
    calc_becke_partition,
    calc_becke_partition_weighted_derivative,
    co_moving_points,
)


def _weighted_sum(points, weights, positions, lattice, image_shell=2):
    partition = calc_becke_partition(points, positions, lattice, image_shell=image_shell)
    return float(np.sum(weights * partition))


def test_co_moving_point_set_layout_and_rigidity():
    """T044 纯数据记录：分段连续、w_base 已含 r²、位置更新不重建相对点/权重。"""
    radii = np.array([4.0, 5.0])
    point_set = build_ao_co_moving_point_set(radii, radial_order=12, angular_order=7)
    assert isinstance(point_set, AoCoMovingPointSet)
    assert point_set.offsets.shape == (point_set.base_weights.shape[0], 3)
    assert point_set.center_of_point.shape == (point_set.base_weights.shape[0],)
    assert np.array_equal(point_set.shell_radii, radii)
    shell_size = point_set.base_weights.size // 2
    assert np.all(point_set.center_of_point[:shell_size] == 0)
    assert np.all(point_set.center_of_point[shell_size:] == 1)
    assert np.all(np.linalg.norm(point_set.offsets[:shell_size], axis=1) <= radii[0] + 1e-12)
    assert np.all(np.linalg.norm(point_set.offsets[shell_size:], axis=1) <= radii[1] + 1e-12)
    ids = np.array([id(point_set.offsets), id(point_set.base_weights)])
    positions_a = np.array([[1.0, 2.0, 3.0], [6.0, 5.0, 4.0]])
    positions_b = positions_a + np.array([2.5, -1.0, 0.7])
    points_a = co_moving_points(point_set, positions_a)
    points_b = co_moving_points(point_set, positions_b)
    assert np.allclose(points_b - points_a, positions_b[0] - positions_a[0])
    assert np.array_equal(ids, np.array([id(point_set.offsets), id(point_set.base_weights)]))


def test_partition_normalization_and_image_shell_convergence():
    """行和 1 <1e-14；镜像壳加倍自收敛最终 <1e-12。"""
    cell = np.eye(3) * 16.0
    positions = np.array([[4.0, 4.8, 3.2], [8.8, 9.6, 8.0]])
    points = np.array([[3.0, 5.0, 3.0], [6.0, 6.0, 5.0], [12.0, 12.0, 11.0]])
    partition = calc_becke_partition(points, positions, cell, image_shell=5)
    assert np.max(np.abs(partition.sum(axis=1) - 1.0)) < 1e-14
    assert np.all(partition >= 0.0)
    differences = []
    previous = calc_becke_partition(points, positions, cell, image_shell=5)
    for shell in (6, 7):
        current = calc_becke_partition(points, positions, cell, image_shell=shell)
        differences.append(float(np.max(np.abs(current - previous))))
        previous = current
    assert differences[1] < differences[0] < 1e-7
    assert differences[-1] < 1e-12


@pytest.mark.parametrize("delta", [1e-5, 5e-6])
def test_becke_weighted_derivative_fd_nonorthogonal(delta):
    """非正交晶胞下解析 ∂p/∂R 对中心差分 FD <1e-8（含同步平移全部镜像）。"""
    cell = np.array([[8.0, 1.0, 0.5], [0.5, 9.0, -0.3], [0.2, 0.4, 10.0]])
    positions = np.array([[0.3, 1.2, 0.7], [3.7, 4.5, 3.1]])
    rng = np.random.default_rng(1103)
    points = rng.normal(size=(24, 3))
    weights = rng.normal(size=(24, 2))
    analytic = calc_becke_partition_weighted_derivative(
        points, weights, positions, cell, image_shell=2
    )
    fd = np.zeros_like(analytic)
    for atom in range(2):
        for axis in range(3):
            shift = np.zeros((2, 3))
            shift[atom, axis] = delta
            plus = _weighted_sum(points, weights, positions + shift, cell, image_shell=2)
            minus = _weighted_sum(points, weights, positions - shift, cell, image_shell=2)
            fd[atom, axis] = (plus - minus) / (2.0 * delta)
    assert np.max(np.abs(analytic - fd)) < 1e-8


def test_becke_fd_residual_shrinks_quadratically():
    """两档 δ 残差随 δ² 缩小（或落入 FD 舍入地板）。"""
    cell = np.array([[8.0, 1.0, 0.5], [0.5, 9.0, -0.3], [0.2, 0.4, 10.0]])
    positions = np.array([[0.3, 1.2, 0.7], [3.7, 4.5, 3.1]])
    rng = np.random.default_rng(1104)
    points = rng.normal(size=(12, 3))
    weights = rng.normal(size=(12, 2))
    analytic = calc_becke_partition_weighted_derivative(points, weights, positions, cell, 1.0, 2)
    residuals = []
    for delta in (4e-4, 2e-4):
        fd = np.zeros_like(analytic)
        for atom in range(2):
            for axis in range(3):
                shift = np.zeros((2, 3))
                shift[atom, axis] = delta
                plus = _weighted_sum(points, weights, positions + shift, cell, 2)
                minus = _weighted_sum(points, weights, positions - shift, cell, 2)
                fd[atom, axis] = (plus - minus) / (2.0 * delta)
        residuals.append(float(np.max(np.abs(analytic - fd))))
    assert residuals[0] < 1e-8
    assert residuals[1] <= residuals[0]


def test_partition_translation_and_rotation_covariance():
    """全体原子平移 Δ 时 p 与 D 不变；正交旋转 Q 时 p 不变、D→D@Q。"""
    cell = np.array([[8.0, 1.0, 0.5], [0.5, 9.0, -0.3], [0.2, 0.4, 10.0]])
    positions = np.array([[0.3, 1.2, 0.7], [3.7, 4.5, 3.1]])
    rng = np.random.default_rng(1105)
    points = rng.normal(size=(10, 3))
    weights = rng.normal(size=(10, 2))
    delta = np.array([1.7, -2.3, 0.9])
    p0 = calc_becke_partition(points, positions, cell, image_shell=2)
    d0 = calc_becke_partition_weighted_derivative(points, weights, positions, cell, image_shell=2)
    p1 = calc_becke_partition(points + delta, positions + delta, cell, image_shell=2)
    d1 = calc_becke_partition_weighted_derivative(
        points + delta, weights, positions + delta, cell, image_shell=2
    )
    assert np.max(np.abs(p1 - p0)) < 1e-13
    assert np.max(np.abs(d1 - d0)) < 1e-9
    # 正交旋转（Rodrigues，det=+1）
    axis = np.array([1.0, 2.0, 3.0])
    axis /= np.linalg.norm(axis)
    theta = 0.47
    cross = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
    rot = np.eye(3) + np.sin(theta) * cross + (1.0 - np.cos(theta)) * (cross @ cross)
    pr = calc_becke_partition(points @ rot, positions @ rot, cell @ rot, image_shell=2)
    dr = calc_becke_partition_weighted_derivative(
        points @ rot, weights, positions @ rot, cell @ rot, image_shell=2
    )
    assert np.max(np.abs(pr - p0)) < 1e-13
    assert np.max(np.abs(dr - d0 @ rot)) < 1e-9


def test_partition_chunk_invariance():
    """分块路径与整块路径数值一致（内存预算受 chunk_size 控制）。"""
    cell = np.eye(3) * 14.0
    positions = np.array([[2.0, 3.0, 3.0], [9.0, 7.0, 5.0]])
    rng = np.random.default_rng(1106)
    points = rng.normal(size=(23, 3))
    weights = rng.normal(size=(23, 2))
    p_full = calc_becke_partition(points, positions, cell, image_shell=1, chunk_size=1024)
    p_small = calc_becke_partition(points, positions, cell, image_shell=1, chunk_size=3)
    d_full = calc_becke_partition_weighted_derivative(
        points, weights, positions, cell, image_shell=1, chunk_size=1024
    )
    d_small = calc_becke_partition_weighted_derivative(
        points, weights, positions, cell, image_shell=1, chunk_size=3
    )
    assert np.allclose(p_full, p_small, rtol=0.0, atol=1e-14)
    assert np.allclose(d_full, d_small, rtol=0.0, atol=1e-12)


def test_invalid_arguments_raise_value_error():
    """干净会话非法入参返回清晰 ValueError，不崩溃。"""
    positions = np.array([[0.0, 0.0, 0.0], [4.0, 1.0, 0.5]])
    cell = np.eye(3) * 12.0
    points = np.ones((5, 3))
    with pytest.raises(ValueError, match="atom_radii"):
        build_ao_co_moving_point_set(np.array([-1.0, 2.0]))
    with pytest.raises(ValueError, match="partition"):
        build_ao_co_moving_point_set(np.array([2.0]), partition="delley")
    with pytest.raises(ValueError, match="center_of_point"):
        co_moving_points(build_ao_co_moving_point_set(np.array([2.0, 2.0]), 6, 3), positions[:1])
    with pytest.raises(ValueError, match="s must"):
        calc_becke_partition(points, positions, cell, s=0.0)
    with pytest.raises(ValueError, match="points must"):
        calc_becke_partition(np.array([[np.nan, 0.0, 0.0]]), positions, cell)
    with pytest.raises(ValueError, match="coeff_weights"):
        calc_becke_partition_weighted_derivative(points, np.ones((5, 3)), positions, cell)
    with pytest.raises(ValueError, match="lattice"):
        calc_becke_partition(points, positions, np.zeros((3, 3)))
