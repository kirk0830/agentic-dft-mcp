"""AO 球格点缓存生命周期与球阶规则单测（wave-23/A2 阶段 1/4 门）。

判据（计数法，禁计时断言，沿 A1b）：
- 同几何重复取 ⇒ 球表构建次数 = 1（复用同一对象）；几何改一位 / 改晶胞 / 改截断 / 改阶数 ⇒
  必须重建（build_count 递增、返回新表对象、不得复用旧表）。
- 球阶规则由 (lmax, G_max, rcut) 实测钉死，最小满足 Lebedev 精确度要求的档。
"""

from __future__ import annotations

import numpy as np
import pytest

from adm.ao.angular import LEBEDEV_ORDERS
from adm.ao.potential import SphericalGridCache, calc_sphere_orders
from adm.scf.quadrature import build_spherical_grid


def _geometry():
    positions = np.array([[0.0, 0.0, 0.0], [1.2, 0.0, 0.0]], dtype=np.float64)
    lattice = np.ascontiguousarray(np.diag([10.0, 10.0, 10.0]))
    cutoffs = np.array([5.0, 5.0], dtype=np.float64)
    return positions, lattice, cutoffs


def test_sphere_grid_cache_builds_once_and_invalidates_on_change():
    positions, lattice, cutoffs = _geometry()
    cache = SphericalGridCache()
    first = cache.get(positions, lattice, cutoffs, 40, 19)
    assert cache.build_count == 1 and set(first) == {5.0}
    again = cache.get(positions.copy(), lattice.copy(), cutoffs.copy(), 40, 19)
    assert cache.build_count == 1 and again is first
    points, weights = build_spherical_grid(40, 19, 5.0)
    assert np.array_equal(first[5.0].points, points)
    assert np.array_equal(first[5.0].weights, weights)
    assert first[5.0].radius == 5.0
    assert (first[5.0].radial_order, first[5.0].angular_order) == (40, 19)
    old_key = cache.key
    positions[0, 0] += 0.1  # 失效注入：就地改一位坐标
    rebuilt = cache.get(positions, lattice, cutoffs, 40, 19)
    assert cache.build_count == 2
    assert cache.key != old_key and rebuilt is not first
    changed = lattice.copy()
    changed[0, 0] = 8.0
    cache.get(positions, changed, cutoffs, 40, 19)
    assert cache.build_count == 3
    changed_cutoffs = cutoffs.copy()
    changed_cutoffs[0] = 4.0
    cache.get(positions, lattice, changed_cutoffs, 40, 19)
    assert cache.build_count == 4
    cache.get(positions, lattice, cutoffs, 50, 19)
    assert cache.build_count == 5
    cache.get(positions, lattice, cutoffs, 50, 23)
    assert cache.build_count == 6
    other = SphericalGridCache()
    other.get(positions, lattice, cutoffs, 40, 19)
    assert other.build_count == 1 and other is not cache
    assert other.get(positions, lattice, cutoffs, 40, 19) is not first


def test_sphere_grid_cache_rejects_bad_inputs():
    positions, lattice, cutoffs = _geometry()
    cache = SphericalGridCache()
    with pytest.raises(ValueError):
        cache.get(positions, lattice, cutoffs[:1], 40, 19)
    with pytest.raises(ValueError):
        cache.get(positions, lattice, np.array([0.0, 5.0]), 40, 19)
    with pytest.raises(ValueError):
        cache.get(np.full((2, 3), np.nan), lattice, cutoffs, 40, 19)
    with pytest.raises(ValueError):
        cache.get(positions, lattice, cutoffs, 0, 19)
    with pytest.raises(ValueError):
        cache.get(positions, lattice, cutoffs, 40.5, 19)
    with pytest.raises(ValueError):
        cache.get(positions, lattice, cutoffs, True, 19)


def test_sphere_orders_rule_is_pinned_and_monotonic():
    assert calc_sphere_orders(1, 0.9, 6.0) == (40, 25)
    assert calc_sphere_orders(0, 0.9, 6.0) == (40, 23)
    first = calc_sphere_orders(1, 1.5, 6.0)
    second = calc_sphere_orders(1, 3.0, 6.0)
    assert second[1] >= first[1] and second[0] >= first[0]
    assert second[1] in LEBEDEV_ORDERS
    required = 2 * 1 + int(np.ceil(3.0 * 6.0)) + 16
    assert second[1] == min(order for order in LEBEDEV_ORDERS if order >= required)
    with pytest.raises(ValueError):
        calc_sphere_orders(100, 10.0, 10.0)
    with pytest.raises(ValueError):
        calc_sphere_orders(1, -1.0, 6.0)
    with pytest.raises(ValueError):
        calc_sphere_orders(1, 0.9, 0.0)
    with pytest.raises(ValueError):
        calc_sphere_orders(True, 0.9, 6.0)
