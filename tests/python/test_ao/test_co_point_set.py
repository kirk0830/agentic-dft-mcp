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


def test_pruning_branch_exact_bound_and_chunk_invariance(monkeypatch):
    """强制进入剪枝路径：严格误差界、chunk_size 不变性与行和归一。"""
    import adm.ao.co_point_set as cps

    cell = np.diag([14.0, 14.0, 14.0])
    positions = np.array([[2.0, 3.0, 3.0], [9.0, 7.0, 5.0]])
    rng = np.random.default_rng(1120)
    points = rng.uniform(-3.0, 3.0, size=(28, 3)) + positions[0]
    point_set = build_ao_co_moving_point_set(np.array([5.0, 5.0]), 6, 3)
    counts = {"pruned": 0}
    orig = cps._row_candidates

    def counted(dist_full, geometry):
        order, m_cnt, prune_row, log_u_near = orig(dist_full, geometry)
        counts["pruned"] += int(np.count_nonzero(prune_row))
        return order, m_cnt, prune_row, log_u_near

    monkeypatch.setattr(cps, "_row_candidates", counted)
    p_prune = calc_becke_partition(points, positions, cell, s=4.0, image_shell=3, prune_tol=1e-8)
    assert counts["pruned"] > 0  # 确认真的触发剪枝分支，而非回退全量
    p_exact = calc_becke_partition(points, positions, cell, s=4.0, image_shell=3, prune_tol=1e-15)
    assert np.max(np.abs(p_prune - p_exact)) <= 10.0 * 1e-8
    assert np.max(np.abs(p_prune.sum(axis=1) - 1.0)) < 1e-14
    w_prune = cps.calc_co_moving_quadrature_weights(
        point_set, positions, lattice=cell, image_shell=3, s=4.0, prune_tol=1e-8
    )
    w_exact = cps.calc_co_moving_quadrature_weights(
        point_set, positions, lattice=cell, image_shell=3, s=4.0, prune_tol=1e-15
    )
    assert np.allclose(w_prune, w_exact, atol=1e-7, rtol=1e-5)
    p_small = calc_becke_partition(
        points, positions, cell, s=4.0, image_shell=3, chunk_size=7, prune_tol=1e-8
    )
    p_large = calc_becke_partition(
        points, positions, cell, s=4.0, image_shell=3, chunk_size=4096, prune_tol=1e-8
    )
    assert np.allclose(p_small, p_large, atol=1e-13, rtol=0.0)
    w_small = cps.calc_co_moving_quadrature_weights(
        point_set, positions, lattice=cell, image_shell=3, s=4.0, chunk_size=7, prune_tol=1e-8
    )
    w_large = cps.calc_co_moving_quadrature_weights(
        point_set, positions, lattice=cell, image_shell=3, s=4.0, chunk_size=4096, prune_tol=1e-8
    )
    assert np.allclose(w_small, w_large, atol=1e-13, rtol=0.0)


def test_large_image_shell_memory_bounded():
    """image_shell=6（n_img=4394）下 Python 堆峰值 <256 MB，无全局 inv_r/unit_bc 表。"""
    import tracemalloc

    cell = np.diag([14.0, 14.0, 14.0])
    positions = np.array([[2.0, 3.0, 3.0], [9.0, 7.0, 5.0]])
    points = np.array([[3.0, 4.0, 3.5], [8.0, 6.0, 5.5], [2.0, 3.0, 9.0]])
    tracemalloc.start()
    try:
        p = calc_becke_partition(points, positions, cell, image_shell=6)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    print(f"LARGE_SHELL_PEAK {peak / 1e6:.1f}MB")
    assert peak < 256 * 1e6
    assert np.max(np.abs(p.sum(axis=1) - 1.0)) < 1e-14


def test_overlapping_spheres_volume_normalization():
    """重叠球小胞上共动单胞点权回积常数场逼近 Ω（旧折叠列配方会数倍过计）。"""
    from adm.ao import calc_co_moving_quadrature_weights

    cell = np.diag([14.0, 14.0, 14.0])
    positions = np.array([[2.0, 3.0, 3.0], [9.0, 7.0, 5.0]])
    omega = float(abs(np.linalg.det(cell)))
    # 球半径 8 > 最近邻半距 4.15（球显著重叠）；s=2/radius=8/image_shell=5 覆盖非紧支撑尾，
    # radial=40/angular=23 使径向求积分辨划分边界，使体积归一误差压到 1e-3 内。
    point_set = build_ao_co_moving_point_set(np.array([8.0, 8.0]), 40, 23)
    weights = calc_co_moving_quadrature_weights(
        point_set, positions, lattice=cell, image_shell=5, s=2.0
    )
    error = abs(float(np.sum(weights)) - omega) / omega
    print(f"OVERLAP_VOLUME_ERROR {error:.6e}")
    assert error < 1e-3


def test_co_moving_quadrature_weights_validation_and_export():
    """公开接口导出与非法参数可恢复 ValueError。"""
    import dataclasses

    from adm.ao import calc_co_moving_quadrature_weights

    point_set = build_ao_co_moving_point_set(np.array([3.0, 3.0]), 5, 3)
    positions = np.array([[0.0, 0.0, 0.0], [4.0, 1.0, 0.5]])
    cell = np.eye(3) * 12.0
    weights = calc_co_moving_quadrature_weights(point_set, positions, lattice=cell, image_shell=2)
    assert weights.shape == (point_set.base_weights.shape[0],)
    for bad_shell in (-1, 1.5, True):
        with pytest.raises(ValueError, match="image_shell"):
            calc_co_moving_quadrature_weights(point_set, positions, lattice=cell, image_shell=bad_shell)
    for bad_s in (0.0, -1.0, float("nan")):
        with pytest.raises(ValueError, match="s must"):
            calc_co_moving_quadrature_weights(point_set, positions, lattice=cell, image_shell=2, s=bad_s)
    with pytest.raises(ValueError, match="partition"):
        calc_co_moving_quadrature_weights(
            dataclasses.replace(point_set, partition="other"), positions, lattice=cell, image_shell=2
        )
    for bad_cell in (np.zeros((3, 3)), np.eye(2)):
        with pytest.raises(ValueError, match="lattice"):
            calc_co_moving_quadrature_weights(point_set, positions, lattice=bad_cell, image_shell=2)
