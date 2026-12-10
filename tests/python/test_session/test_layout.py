"""G3 布局桥门：驻留视图行序 ↔ numpy C-order 展平网格（ADR-0039 T5a）。

钉住两条**不同**的 FFTW 线性化：density 实空间用 ``map_density().g_index_grid``，density 倒空间
必须由 Miller 三元组重算 ``(mx·ny + my)·nz + mz``（错用 ``g_index_grid`` 当 G 空间会让倒空间场
逐点错位）；波函数球内行序与 :func:`adm.scf.planewave.enumerate_planewaves_at_k` 的
``sphere_index`` 同索引空间。``scatter_rows``/``gather_rows`` 互为逆（roundtrip 逐位）。
"""

from __future__ import annotations

import numpy as np

from adm.scf import enumerate_planewaves
from adm.session import (
    density_g_rows,
    density_rows,
    gather_rows,
    scatter_rows,
    wave_rows,
)
from adm.session._layout import mesh_point_count
from si_fixtures import SI_CELL_BOHR, SI_CUTOFF_HARTREE, make_session

GRID_TOL = 0.0


def test_mesh_point_count_matches_grid(si_basis) -> None:
    session = make_session()
    try:
        session.allocate_rho()
        assert mesh_point_count(session) == int(np.prod(si_basis["grid_shape"]))
        assert mesh_point_count(session) == int(session.ngrid_x * session.ngrid_y
                                              * session.ngrid_z)
    finally:
        session.clean()


def test_both_row_tables_are_permutations(si_basis) -> None:
    session = make_session()
    try:
        session.allocate_rho()
        npt = mesh_point_count(session)
        for rows in (density_rows(session), density_g_rows(session)):
            assert rows.shape == (npt,)
            assert np.array_equal(np.sort(rows), np.arange(npt))
    finally:
        session.clean()


def test_g_space_linearization_differs_from_real_space(si_basis) -> None:
    """实空间行序 ≠ 倒空间行序：G 空间桥不得复用 ``g_index_grid``（transpose 关系）。"""
    session = make_session()
    try:
        session.allocate_rho()
        real_rows = density_rows(session)
        g_rows = density_g_rows(session)
        assert not np.array_equal(real_rows, g_rows)
        assert np.any(g_rows != real_rows)
    finally:
        session.clean()


def test_g_rows_reproduce_planewave_index_space(si_basis) -> None:
    """``scatter`` 后逐点 ``G`` 必须与 ``enumerate_planewaves`` 的 C-order ``g_cart`` 逐位相同。"""
    session = make_session()
    try:
        session.allocate_rho()
        triples = np.asarray(session.map_density().g_miller_index, dtype=np.float64).reshape(-1, 3)
        reciprocal = np.asarray(session.reciprocal(), dtype=np.float64).reshape(3, 3)
        scattered = scatter_rows(triples @ reciprocal, density_g_rows(session),
                                 mesh_point_count(session))
        assert np.array_equal(scattered, np.asarray(si_basis["g_cart"]))
    finally:
        session.clean()


def test_scatter_gather_roundtrip_is_bitwise(si_basis) -> None:
    session = make_session()
    try:
        session.allocate_rho()
        npt = mesh_point_count(session)
        rows = density_g_rows(session)
        vector = np.arange(npt, dtype=np.float64) * 1e-3 - 3.25
        assert np.array_equal(gather_rows(scatter_rows(vector, rows, npt), rows), vector)

        matrix = np.arange(npt * 3, dtype=np.float64).reshape(npt, 3)
        full = scatter_rows(matrix, rows, npt)
        assert full.shape == (npt, 3)
        assert np.array_equal(gather_rows(full, rows), matrix)

        complex_values = (vector + 1j * vector**2).astype(np.complex128)
        assert np.array_equal(
            gather_rows(scatter_rows(complex_values, rows, npt), rows), complex_values
        )
    finally:
        session.clean()


def test_scatter_places_values_only_on_listed_rows(si_basis) -> None:
    session = make_session()
    try:
        session.allocate_rho()
        npt = mesh_point_count(session)
        rows = wave_rows(session, 0)
        values = np.ones(rows.size, dtype=np.complex128)
        full = scatter_rows(values, rows, npt)
        assert int(np.count_nonzero(full)) == int(rows.size)
        assert np.all(full[rows] == 1.0)
    finally:
        session.clean()


def test_wave_rows_match_gamma_sphere(si_basis) -> None:
    """Γ 球的 ``wave_rows`` 就是 ``enumerate_planewaves(...)['sphere_index']``（同一索引空间）。"""
    session = make_session()
    try:
        session.allocate_eigensolve(4, 2)
        rows = wave_rows(session, 0)
        assert np.array_equal(rows, np.asarray(si_basis["sphere_index"]))
        triples = np.asarray(session.map_wave(0).g_miller_index, dtype=np.float64).reshape(-1, 3)
        reciprocal = np.asarray(session.reciprocal(), dtype=np.float64).reshape(3, 3)
        assert np.array_equal(
            triples @ reciprocal, np.asarray(si_basis["g_cart"])[rows]
        )
    finally:
        session.clean()


def test_gamma_basis_matches_planewave_enumeration(si_basis) -> None:
    """Session 的 setup 截断与 ``enumerate_planewaves`` 同球：球内 G 与 kinetic 逐位一致。"""
    reference = enumerate_planewaves(SI_CELL_BOHR, SI_CUTOFF_HARTREE)
    assert reference["ng"] == int(np.asarray(si_basis["sphere_index"]).size)
    session = make_session()
    try:
        session.allocate_eigensolve(4, 2)
        assert int(session.map_wave(0).ngmax) == int(reference["ng"])
    finally:
        session.clean()
