"""C4：MPI 轨（facade 单层）密度覆盖写接入既有代际 —— 自旋力 stale 守卫注入。

接线在 facade（``_facade.py``）单层，threads/MPI/GPU 三轨共用；本文件用既有 MPI 轨
fixture（真 client↔server 进程，P=1）同型验证 ``rho_from_wfc`` / ``g_to_grid`` 的失效注入，
不重造物理。``nspin=1`` 豁免与 per-channel ``stress_state`` 豁免由 threads 侧既有守卫测试覆盖。
"""

from __future__ import annotations

import numpy as np
import pytest

from mpi_scf_cases import (
    SI_ANGULAR,
    SI_EXPANSION,
    SI_NBAND,
    SI_SPECIES_INDEX,
    mpi_session,
    si_setup_args,
)

from adm.session._stress import _guard_vxc, _note_spin_mode, _record_vxc_meta


def _prepare_spin_session(session) -> None:
    cell, cutoff, k_cart = si_setup_args()
    session.setup(np.asarray(cell).ravel(), cutoff, k_cart)
    session.allocate_eigensolve(SI_NBAND, SI_EXPANSION)
    session.allocate_rho()
    session.allocate_potential()
    _note_spin_mode(session, 2)


def _call_forces(session) -> None:
    session.forces(
        SI_SPECIES_INDEX,
        [SI_ANGULAR],
        np.zeros(1, dtype=np.uint8),
        [np.zeros(1, dtype=np.float64)],
        np.array([1.0], dtype=np.float64),
        0.8,
    )


def _seed_borrowed_wfc(session) -> None:
    ng = int(session.wave_count(0))
    wfc = np.zeros((1, ng), dtype=np.complex128)
    wfc[0, 0] = 1.0 + 0.0j
    session.rho_from_wfc(0, wfc, np.array([1.0], dtype=np.float64))


def test_mpi_rho_from_wfc_stales_spin_forces() -> None:
    with mpi_session(1) as session:
        _prepare_spin_session(session)
        _record_vxc_meta(session, 2, 0)
        generation = session._vxc_state["generation"]
        _seed_borrowed_wfc(session)
        assert session._vxc_state["generation"] == generation + 1
        with pytest.raises(RuntimeError, match="vxc 势已过期"):
            _call_forces(session)


def test_mpi_g_to_grid_stales_spin_forces() -> None:
    with mpi_session(1) as session:
        _prepare_spin_session(session)
        _record_vxc_meta(session, 2, 0)
        generation = session._vxc_state["generation"]
        session.g_to_grid(None, None)
        assert session._vxc_state["generation"] == generation + 1
        with pytest.raises(RuntimeError, match="vxc 势已过期"):
            _call_forces(session)


def test_mpi_without_density_write_guard_passes() -> None:
    with mpi_session(1) as session:
        _prepare_spin_session(session)
        _record_vxc_meta(session, 2, 0)
        session.push_vxc_grid(np.zeros(int(session.ngrid_x) * int(session.ngrid_y) * int(session.ngrid_z)))
        _guard_vxc(session, "forces")
