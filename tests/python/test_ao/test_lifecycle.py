"""AO setup 生命周期单测（wave-23/A1b）：近邻表几何键控缓存 + Gaunt 表 ``lmax`` 键控缓存。

判据全部为**计数法**（禁计时断言）：
- 同几何重复取用/重复求解 ⇒ 近邻表构建次数 1、Gaunt 表构建次数 1；
- 失效注入（改一位坐标 / 改晶胞一位 / 改截断半径）⇒ 必须重建且不复用旧表；
- 缓存由调用方显式持有，非跨体系/跨会话全局单例。
"""

from __future__ import annotations

import numpy as np
import pytest

from adm.ao import AoSetupCache, GauntTableCache, NeighborTableCache, run_minimal_loop

from .conftest import gaussian_basis

POSITIONS = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.2]])
CUTOFFS = np.full(2, 7.0)


def _pairs_equal(first: tuple, second: tuple) -> bool:
    return all(np.array_equal(left, right) for left, right in zip(first, second))


def test_neighbor_cache_reuses_same_geometry():
    cache = NeighborTableCache()
    first = cache.get(POSITIONS, None, CUTOFFS)
    second = cache.get(POSITIONS.copy(), None, CUTOFFS.copy())
    assert cache.build_count == 1
    assert cache.key is not None
    assert _pairs_equal(first, second)


def test_neighbor_cache_rebuilds_on_coordinate_change():
    cache = NeighborTableCache()
    positions = POSITIONS.copy()
    first = cache.get(positions, None, CUTOFFS)
    positions[1, 2] = 20.0  # 就地改一位坐标：键必须按调用时快照检测到变化
    second = cache.get(positions, None, CUTOFFS)
    assert cache.build_count == 2
    assert not _pairs_equal(first, second)


def test_neighbor_cache_rebuilds_on_lattice_change():
    cache = NeighborTableCache()
    lattice = np.diag([5.0, 5.0, 5.0])
    one_atom = np.array([[0.0, 0.0, 0.0]])
    cutoffs = np.array([7.0])
    first = cache.get(one_atom, lattice, cutoffs)
    changed = lattice.copy()
    changed[0, 0] = 2.0  # 改晶胞一位：镜像范围与近邻对必须重算
    second = cache.get(one_atom, changed, cutoffs)
    assert cache.build_count == 2
    assert not _pairs_equal(first, second)


def test_neighbor_cache_rebuilds_on_cutoff_change():
    cache = NeighborTableCache()
    first = cache.get(POSITIONS, None, CUTOFFS)
    second = cache.get(POSITIONS, None, np.full(2, 0.5))
    assert cache.build_count == 2
    assert not _pairs_equal(first, second)


def test_neighbor_cache_instances_do_not_share_entries():
    first_cache = NeighborTableCache()
    second_cache = NeighborTableCache()
    first_cache.get(POSITIONS, None, CUTOFFS)
    assert second_cache.build_count == 0
    second_cache.get(POSITIONS, None, CUTOFFS)
    assert second_cache.build_count == 1


def test_gaunt_cache_reuses_same_lmax_and_rebuilds_on_change():
    cache = GauntTableCache()
    first = cache.get(1)
    second = cache.get(1)
    assert cache.build_count == 1
    assert second is first
    other = cache.get(2)
    assert cache.build_count == 2
    assert other is not first


@pytest.fixture(scope="module")
def small_basis(tmp_path_factory):
    path = tmp_path_factory.mktemp("ao_lifecycle") / "gaussian_s.npz"
    return gaussian_basis(path, [0], rcut=4.0)


def test_driver_reuses_setup_tables_for_repeated_solve(small_basis):
    cache = AoSetupCache()
    atom_basis = np.zeros(2, dtype=np.int64)
    first = run_minimal_loop(
        [small_basis], atom_basis, POSITIONS, n_bands=2, method="dense", cache=cache
    )
    second = run_minimal_loop(
        [small_basis], atom_basis, POSITIONS.copy(), n_bands=2, method="dense", cache=cache
    )
    assert cache.neighbors.build_count == 1
    assert cache.gaunt.build_count == 1
    assert np.array_equal(first.eigenvalues, second.eigenvalues)


def test_driver_rebuilds_neighbor_table_on_geometry_change(small_basis):
    cache = AoSetupCache()
    atom_basis = np.zeros(2, dtype=np.int64)
    run_minimal_loop(
        [small_basis], atom_basis, POSITIONS, n_bands=2, method="dense", cache=cache
    )
    assert cache.neighbors.build_count == 1
    assert cache.gaunt.build_count == 1
    moved = POSITIONS.copy()
    moved[1, 2] = 0.6
    run_minimal_loop(
        [small_basis], atom_basis, moved, n_bands=2, method="dense", cache=cache
    )
    assert cache.neighbors.build_count == 2
    assert cache.gaunt.build_count == 1  # lmax 未变，Gaunt 表仍复用
