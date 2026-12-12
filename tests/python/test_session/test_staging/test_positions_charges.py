"""位置/电荷直写门：D-staging 的几何量与逐原子价电荷（ADR-0039 T5a）。

核到位与 ``fill_forces_staging`` 的逐物种 Z_κ 取值（G5 多物种口径）；``set_positions_charges``
是直接写驻留视图、不与物种表耦合的独立原语。
"""

from __future__ import annotations

import numpy as np

from adm.session import set_positions_charges
from si_fixtures import (
    SI_ANGULAR,
    SI_CUTOFF_RHO,
    SI_EXPANSION,
    SI_NBAND,
    SI_POSITIONS_BOHR,
    SI_SPECIES_INDEX,
    make_session,
)

from .conftest import _presence


def test_positions_and_charges_from_species(si_staged) -> None:
    session = si_staged["session"]
    assert np.array_equal(np.asarray(session.positions()), SI_POSITIONS_BOHR)
    assert np.allclose(
        np.asarray(session.charges()),
        np.full(2, float(si_staged["pseudopotential"]["header"]["z_valence"])),
        rtol=0.0,
        atol=0.0,
    )


def test_positions_charges_primitive_is_direct_write(si_pseudopotential) -> None:
    session = make_session()
    try:
        # prepare_forces 的驻留前置（release 构建保留 assert 后为硬契约）：力组按 nband/波函数
        # 与本 rank 的 g_shifted 尺寸定容，故须先 allocate_eigensolve + allocate_kb。
        session.allocate_eigensolve(SI_NBAND, SI_EXPANSION)
        session.allocate_kb(SI_ANGULAR, 2)
        session.allocate_forces(
            2,
            [SI_ANGULAR],
            [int(si_pseudopotential["mesh"]["r"].size)],
            _presence(si_pseudopotential),
            SI_SPECIES_INDEX,
            SI_CUTOFF_RHO,
        )
        charges = np.array([3.5, 4.5])
        set_positions_charges(session, SI_POSITIONS_BOHR, charges)
        assert np.array_equal(np.asarray(session.positions()), SI_POSITIONS_BOHR)
        assert np.array_equal(np.asarray(session.charges()), charges)
    finally:
        session.clean()
