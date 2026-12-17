"""26n 布局缓存门：facade 单一 owner 的填充/失效/只读/数值等价（ADR-0056 setup 一次性例外）。

``Session.setup`` 成功后一次性算齐 ``density_rows``/``density_g_rows``/``wave_rows[ik]``/``g_cart``，
消费方（``_layout``/``_staging`` 的布局桥）命中即返回同一只读对象；``setup``/``clean``/``close``
失效；未 setup（或缓存非 dict——MPI impl 的 ``Layout``）走原计算路径。数值与独立 oracle
（``si_fixtures`` 直算 + ``enumerate_planewaves`` 的 C-order ``g_cart``）逐位相等。
"""

from __future__ import annotations

import types

import numpy as np
import pytest

import si_fixtures
from si_fixtures import SI_CELL_BOHR, SI_CUTOFF_HARTREE, SI_K_CART, make_session

from adm.session import Session, density_g_rows, density_rows, wave_rows
from adm.session._layout import mesh_point_count
from adm.session._staging import _g_cart_grid

#: 缓存结构键（26n 设计契约：npt / 两种行标 / 逐 k 球行标 / g_cart）。
CACHE_KEYS = {"npt", "density_rows", "density_g_rows", "wave_rows", "g_cart"}


def test_setup_populates_cache_with_all_geometry_tables() -> None:
    session = make_session()
    try:
        cache = session._layout_cache
        assert isinstance(cache, dict)
        assert set(cache) == CACHE_KEYS
        assert cache["npt"] == mesh_point_count(session)
        assert cache["density_rows"].shape == (cache["npt"],)
        assert cache["density_g_rows"].shape == (cache["npt"],)
        assert cache["g_cart"].shape == (cache["npt"], 3)
        assert cache["density_rows"].dtype == np.int32
        assert cache["density_g_rows"].dtype == np.int64
        assert cache["g_cart"].dtype == np.float64
        assert set(cache["wave_rows"]) == set(range(int(session.nk)))
        for ik, rows in cache["wave_rows"].items():
            assert rows.shape == (int(session.map_wave(ik).ngmax),)
            assert rows.dtype == np.int32
    finally:
        session.clean()


def test_multik_setup_caches_every_k_sphere() -> None:
    basis = si_fixtures.enumerate_planewaves(SI_CELL_BOHR, SI_CUTOFF_HARTREE)
    two_k = np.array([[0.0, 0.0, 0.0], 0.25 * np.asarray(basis["reciprocal"])[0]])
    session = make_session(two_k)
    try:
        cache = session._layout_cache
        assert cache is not None and set(cache["wave_rows"]) == {0, 1}
        for ik in (0, 1):
            assert np.array_equal(cache["wave_rows"][ik], si_fixtures.wave_rows(session, ik))
    finally:
        session.clean()


def test_cache_arrays_are_readonly() -> None:
    session = make_session()
    try:
        cache = session._layout_cache
        arrays = [
            cache["density_rows"],
            cache["density_g_rows"],
            cache["g_cart"],
            *cache["wave_rows"].values(),
        ]
        for array in arrays:
            assert array.flags.writeable is False
        with pytest.raises(ValueError):
            cache["g_cart"][0, 0] = 1.0
    finally:
        session.clean()


def test_cache_matches_fresh_oracle_bitwise(si_basis) -> None:
    session = make_session()
    try:
        cache = session._layout_cache
        assert np.array_equal(cache["density_rows"], si_fixtures.density_rows(session))
        assert np.array_equal(cache["density_g_rows"], si_fixtures.density_g_rows(session))
        assert np.array_equal(cache["g_cart"], np.asarray(si_basis["g_cart"]))
        for ik in range(int(session.nk)):
            assert np.array_equal(cache["wave_rows"][ik], si_fixtures.wave_rows(session, ik))
    finally:
        session.clean()


def test_repeated_calls_return_identical_cached_objects() -> None:
    session = make_session()
    try:
        cache = session._layout_cache
        assert density_rows(session) is cache["density_rows"]
        assert density_rows(session) is density_rows(session)
        assert density_g_rows(session) is cache["density_g_rows"]
        assert _g_cart_grid(session) is cache["g_cart"]
        for ik in range(int(session.nk)):
            assert wave_rows(session, ik) is cache["wave_rows"][ik]
    finally:
        session.clean()


def test_cache_miss_falls_back_to_original_computation() -> None:
    session = make_session()
    try:
        cached = session._layout_cache
        density_snapshot = cached["density_rows"].copy()
        density_g_snapshot = cached["density_g_rows"].copy()
        g_cart_snapshot = cached["g_cart"].copy()
        wave_snapshot = {ik: rows.copy() for ik, rows in cached["wave_rows"].items()}
        session._layout_cache = None
        assert np.array_equal(density_rows(session), density_snapshot)
        assert np.array_equal(density_g_rows(session), density_g_snapshot)
        assert np.array_equal(_g_cart_grid(session), g_cart_snapshot)
        for ik, rows in wave_snapshot.items():
            assert np.array_equal(wave_rows(session, ik), rows)
        assert session._layout_cache is None, "cache 只由 setup 填，消费方不得重建"
    finally:
        session.clean()


def test_clean_clears_cache() -> None:
    session = make_session()
    session.clean()
    assert session._layout_cache is None
    with pytest.raises(RuntimeError):
        density_rows(session)


def test_clean_then_setup_refills_cache() -> None:
    session = make_session()
    density_snapshot = session._layout_cache["density_rows"].copy()
    session.clean()
    session.setup(SI_CELL_BOHR.ravel(), SI_CUTOFF_HARTREE, SI_K_CART)
    try:
        refilled = session._layout_cache
        assert isinstance(refilled, dict) and set(refilled) == CACHE_KEYS
        assert np.array_equal(refilled["density_rows"], density_snapshot)
    finally:
        session.clean()


def test_reentrant_setup_replaces_stale_cache() -> None:
    session = make_session()
    try:
        first = session._layout_cache
        first_copy = first["density_rows"].copy()
        session.setup(SI_CELL_BOHR.ravel(), SI_CUTOFF_HARTREE, SI_K_CART)
        second = session._layout_cache
        assert second is not first
        assert second["density_rows"] is not first["density_rows"]
        assert np.array_equal(second["density_rows"], first_copy)
    finally:
        session.clean()


def test_close_clears_cache() -> None:
    session = make_session()
    session.close()
    assert session._layout_cache is None


def test_cache_is_none_before_setup_and_bridge_raises() -> None:
    session = Session()
    try:
        assert session._layout_cache is None
        with pytest.raises(RuntimeError):
            density_rows(session)
    finally:
        session.close()


class _NonDictCacheSession:
    """假 session：``_layout_cache`` 非 dict（MPI impl 的 ``Layout`` 同形）⇒ 不算命中。"""

    def __init__(self) -> None:
        self._layout_cache = object()
        self.ngrid_x, self.ngrid_y, self.ngrid_z = 2, 2, 2

    def map_density(self) -> object:
        triples = np.array(
            [[0, 0, 0], [0, 0, 1], [0, 1, 0], [0, 1, 1],
             [1, 0, 0], [1, 0, 1], [1, 1, 0], [1, 1, 1]],
            dtype=np.int32,
        )
        return types.SimpleNamespace(g_miller_index=triples.reshape(-1))


def test_non_dict_cache_attribute_is_a_miss() -> None:
    session = _NonDictCacheSession()
    rows = density_g_rows(session)
    assert np.array_equal(rows, np.arange(8, dtype=np.int64))
    assert rows.dtype == np.int64


class _DriftImpl:
    """最小 impl：``_populate_layout_cache`` 的布局桥输入；可令某一行标重复（非排列）。"""

    def __init__(self, drift_key: str) -> None:
        self.ngrid_x = self.ngrid_y = self.ngrid_z = 2
        self._drift_key = drift_key

    def map_density(self) -> object:
        triples = np.array(
            [[0, 0, 0], [0, 0, 1], [0, 1, 0], [0, 1, 1],
             [1, 0, 0], [1, 0, 1], [1, 1, 0], [1, 1, 1]],
            dtype=np.int32,
        )
        grid = np.arange(8, dtype=np.int32)
        if self._drift_key == "density_rows":
            grid = grid.copy()
            grid[1] = grid[0]
        if self._drift_key == "density_g_rows":
            triples = triples.copy()
            triples[1] = triples[0]
        return types.SimpleNamespace(g_index_grid=grid, g_miller_index=triples.reshape(-1))

    def map_wave(self, ik: int) -> object:
        return types.SimpleNamespace(g_index_glb=np.arange(8, dtype=np.int32))

    def reciprocal(self) -> np.ndarray:
        return np.eye(3)


@pytest.mark.parametrize("drift_key", ["density_rows", "density_g_rows"])
def test_non_permutation_layout_rows_raise(drift_key: str) -> None:
    session = Session.__new__(Session)
    session._impl = _DriftImpl(drift_key)
    session._layout_cache = None
    with pytest.raises(RuntimeError, match="排列"):
        session._populate_layout_cache(np.zeros((1, 3)))
