"""G5 生命周期门：双 session 独立、clean → setup → 重 prepare 的 F7 重建链、accept 旧视图语义。"""

from __future__ import annotations

import numpy as np
import pytest

from si_fixtures import (
    EIGEN_TOL,
    SI_ANGULAR,
    SI_CELL_BOHR,
    SI_CUTOFF_HARTREE,
    SI_EXPANSION,
    SI_K_CART,
    SI_NBAND,
    SI_OCCUPATION,
    density_from_wfc,
    init_gplusk_ekin_kb,
    make_session,
    potential_staging,
    write_initial_guess,
)
from adm import _core

#: 两套会话的本征值对照相对项（house norm ``atol + HOUSE_RTOL·|reference|``，卡 B ``assert_close``
#: 同形；复用卡 B ``GOLDEN_RTOL = 1e-10`` 同值，禁重复校准；与 rank 无关，不接 MPI 分档）。
#: A1.7② 实测定档：本机 abk-py 两套独立会话实测 ``max|Δeval| = 0.0`` @ scale 2.99e-1 ⇒
#: 选定 1e-10（界 ``1e-12/1e-10 + 1e-10·2.99e-1``），裕度 ≫3×；原绝对底保留作小量地板。
HOUSE_RTOL = 1e-10


def _allocate_all(session: object, nband: int = SI_NBAND) -> None:
    session.allocate_eigensolve(nband, SI_EXPANSION)
    session.allocate_kb(SI_ANGULAR, 2)
    session.allocate_rho()
    session.allocate_potential()


def _first_generation(session, basis, pseudopotential, k_cart=SI_K_CART):
    """填 cache/初猜/势 → 一次 eigensolve，返回 (status, evals)。"""
    init_gplusk_ekin_kb(session, basis, pseudopotential, k_cart)
    write_initial_guess(session, 0)
    rho_guess = density_from_wfc(session, 0)
    session.rho_from_wfc(0, session.wfc(0), SI_OCCUPATION)
    potential_staging(session, basis, rho_guess, pseudopotential)
    status, _converged, _niter, _residual = session.eigensolve(
        0, session.nband, EIGEN_TOL, 100, SI_EXPANSION, session.map_wave(0).ngmax
    )
    return status, np.asarray(session.evals(0)).copy()


def test_dual_sessions_are_independent(si_pseudopotential, si_basis) -> None:
    reciprocal = np.asarray(si_basis["reciprocal"], dtype=np.float64)
    two_k = np.array([[0.0, 0.0, 0.0], 0.25 * reciprocal[0]], dtype=np.float64)
    first = make_session(two_k)
    second = make_session()
    _allocate_all(first)
    _allocate_all(second)
    assert first.nk == 2
    assert second.nk == 1
    assert not np.shares_memory(first.kinetic(0), second.kinetic(0))

    status_second, evals_second = _first_generation(second, si_basis, si_pseudopotential)
    first.clean()
    assert first.closed and not second.closed
    assert status_second == _core.binding.DavidsonStatus.OK

    session_third = make_session()
    _allocate_all(session_third)
    status_third, evals_third = _first_generation(session_third, si_basis, si_pseudopotential)
    assert status_third == _core.binding.DavidsonStatus.OK
    assert np.allclose(evals_third, evals_second, rtol=HOUSE_RTOL, atol=1e-12)


def test_clean_then_setup_rebuilds_f7_chain(si_pseudopotential, si_basis) -> None:
    session = make_session()
    _allocate_all(session)
    status_first, evals_first = _first_generation(session, si_basis, si_pseudopotential)
    assert status_first == _core.binding.DavidsonStatus.OK

    session.clean()
    assert session.closed
    with pytest.raises(RuntimeError):
        session.eigensolve(0, SI_NBAND, EIGEN_TOL, 10, SI_EXPANSION, si_basis["ng"])

    session.setup(SI_CELL_BOHR.ravel(), SI_CUTOFF_HARTREE, SI_K_CART)
    assert not session.closed
    with pytest.raises(RuntimeError):
        session.eigensolve(0, SI_NBAND, EIGEN_TOL, 10, SI_EXPANSION, si_basis["ng"])

    _allocate_all(session)
    status_second, evals_second = _first_generation(session, si_basis, si_pseudopotential)
    assert status_second == _core.binding.DavidsonStatus.OK
    assert np.allclose(evals_second, evals_first, rtol=HOUSE_RTOL, atol=1e-10)


def test_accept_wfc_swaps_pointer_and_keeps_old_views() -> None:
    session = make_session()
    _allocate_all(session)
    session.potential_grid()
    session._impl._context.kb_p(0, writeable=True)[:] = 0.0
    session._impl._context.push_kb_c_block(0, np.zeros(session.kb_rank * session.kb_rank))
    write_initial_guess(session, 0)

    front = session.wfc(0)
    back = session.wfc_back(0)
    front_snapshot = np.array(front, copy=True)
    marker = 3.0 + 1.0j
    session._impl._context.wfc_back(0, writeable=True)[:] = marker
    session.accept_wfc(0)

    assert np.shares_memory(session.wfc(0), back)
    assert np.shares_memory(session.wfc_back(0), front)
    assert np.all(session.wfc(0) == marker)
    assert np.array_equal(front, front_snapshot)
