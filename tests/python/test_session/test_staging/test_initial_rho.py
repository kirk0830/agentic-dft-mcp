"""G1 初始猜测门：逐物种原子赝密度 +（可选）NLCC 芯密度（ADR-0039 T5a）。

核对 ``init_rho_from_atomic`` 写出的价密度/NLCC 芯密度与 ``adm.scf`` 逐物种叠加 oracle 一致，且价电子数
按各物种 z_valence 累加（species[0] 套全原子会给出错误电子数）。
"""

from __future__ import annotations

import numpy as np

from adm.io import read_upf
from adm.session import Session, density_rows, init_rho_from_atomic, gather_rows
from adm.session._layout import mesh_point_count
from si_fixtures import (
    SI_CELL_BOHR,
    SI_CUTOFF_HARTREE,
    SI_POSITIONS_BOHR,
    SI_SPECIES_INDEX,
)
from test_scf.conftest import H_PP_PATH, PP_PATH

from .conftest import DENSITY_TOL, _initial_rho_reference


def test_initial_rho_matches_atomic_superposition(si_pseudopotential, si_basis) -> None:
    session = Session()
    session.setup(SI_CELL_BOHR.ravel(), SI_CUTOFF_HARTREE, np.zeros((1, 3)))
    session.allocate_rho()
    try:
        core_buffer = np.zeros(mesh_point_count(session), dtype=np.float64)
        init_rho_from_atomic(
            session, [si_pseudopotential], SI_SPECIES_INDEX, SI_POSITIONS_BOHR, core_buffer
        )
        rho_expected, core_expected = _initial_rho_reference(
            si_basis, [si_pseudopotential], SI_SPECIES_INDEX, SI_POSITIONS_BOHR, session.volume
        )
        rho_got = gather_rows(np.asarray(session.rho_grid()), density_rows(session))
        assert np.allclose(rho_got, rho_expected, rtol=0.0, atol=DENSITY_TOL)
        assert np.allclose(core_buffer, core_expected, rtol=0.0, atol=DENSITY_TOL)
        electrons = float(np.sum(rho_got) * session.volume / mesh_point_count(session))
        assert np.isclose(
            electrons, 2.0 * float(si_pseudopotential["header"]["z_valence"]), atol=1e-10
        )
    finally:
        session.clean()


def test_initial_rho_uses_each_species_density() -> None:
    """H + Si 两种赝密度混合：价电子数 1 + 4 = 5（species[0] 适用所有原子会给出 2 或 8）。"""
    hydrogen = read_upf(H_PP_PATH)
    silicon = read_upf(PP_PATH)
    session = Session()
    session.setup(SI_CELL_BOHR.ravel(), SI_CUTOFF_HARTREE, np.zeros((1, 3)))
    session.allocate_rho()
    try:
        species_index = np.array([0, 1], dtype=np.int32)
        init_rho_from_atomic(session, [hydrogen, silicon], species_index, SI_POSITIONS_BOHR)
        rho_got = gather_rows(np.asarray(session.rho_grid()), density_rows(session))
        electrons = float(np.sum(rho_got) * session.volume / mesh_point_count(session))
        assert np.isclose(electrons, 5.0, atol=1e-10)

        hydrogen_only = np.zeros(mesh_point_count(session), dtype=np.float64)
        init_rho_from_atomic(session, [hydrogen], species_index, SI_POSITIONS_BOHR, hydrogen_only)
        wrong = gather_rows(np.asarray(session.rho_grid()), density_rows(session))
        assert np.max(np.abs(wrong - rho_got)) > 1e-3
    finally:
        session.clean()
