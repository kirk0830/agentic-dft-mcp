"""G1 暴露面 + G4 守卫：Session 构造/标量/对象/映射可达，以及 Release 下的 Python 异常契约。

守卫门的意义：C++ 核内的 assert 在 build-py（Release/NDEBUG）全部失效，绑定层必须自己把
契约翻成 TypeError/ValueError/RuntimeError（不崩、不静默拷贝）。本模块把这条承诺钉成测试。
"""

from __future__ import annotations

import numpy as np
import pytest

from si_fixtures import (
    SI_ANGULAR,
    SI_CUTOFF_HARTREE,
    SI_CUTOFF_RHO,
    SI_EXPANSION,
    SI_NBAND,
    SI_CELL_BOHR,
    make_session,
)
from adm.session import Session


def test_backend_defaults_are_threads() -> None:
    session = Session()
    assert session.backend == "threads"
    assert session.n_threads == 1
    assert session.closed is False
    assert session.setup_done is False
    session.clean()
    assert session.closed is True


def test_backend_rejects_unknown_and_bad_thread_count() -> None:
    # 用真未知 backend 名探针（"mpi" 已于 M3b 接通，不再被拒）。
    with pytest.raises(NotImplementedError):
        Session(backend="bogus")
    with pytest.raises(ValueError):
        Session(n_threads=0)


def test_scalars_match_python_reference(si_basis, si_pseudopotential) -> None:
    session = make_session()
    grid_shape = tuple(int(value) for value in si_basis["grid_shape"])
    assert (session.ngrid_x, session.ngrid_y, session.ngrid_z) == grid_shape
    assert session.volume == pytest.approx(float(si_basis["volume"]), rel=1e-12)
    assert session.nk == 1
    assert session.nplane_local == grid_shape[2]
    assert session.ng_local_density == int(si_basis["npt"])
    assert session.setup_done is True
    assert session.eigensolve_ready is False

    session.allocate_eigensolve(SI_NBAND, SI_EXPANSION)
    session.allocate_kb(SI_ANGULAR, 2)
    session.allocate_rho()
    session.allocate_potential()
    session.allocate_forces(
        2,
        [np.array([0, 1], dtype=np.int32)],
        [int(si_pseudopotential["mesh"]["r"].size)],
        np.array([1 if si_pseudopotential["nlcc"] is not None else 0], dtype=np.uint8),
        np.zeros(2, dtype=np.int32),
        SI_CUTOFF_RHO,
    )
    assert session.nband == SI_NBAND
    assert session.expansion_factor == SI_EXPANSION
    # Si 每原子 1(s) + 3(p) = 4 列投影子，2 原子 ⇒ rank 8。
    assert session.kb_rank == 8
    assert session.eigensolve_ready and session.kb_ready
    assert session.rho_ready and session.potential_ready and session.forces_ready
    assert session.forces_natom == 2
    assert session.forces_nspecies == 1
    assert session.forces_cutoff_rho_hartree == pytest.approx(SI_CUTOFF_RHO)


def test_maps_and_objects_are_reachable(si_resident) -> None:
    session = si_resident["session"]
    basis = si_resident["basis"]
    map_wave = session.map_wave(0)
    assert np.array_equal(np.asarray(map_wave.g_miller_index).reshape(-1, 3), basis["sphere_triples"])
    assert np.array_equal(np.asarray(map_wave.g_index_glb), basis["sphere_index"])
    assert int(map_wave.ngmax) == int(basis["ng"])
    assert int(map_wave.nk) == 1

    map_density = session.map_density()
    rows = np.asarray(map_density.g_index_grid)
    assert np.array_equal(np.sort(rows), np.arange(rows.size))
    assert session.partition_wave is session.partition_wave
    assert session.partition_density.nplane_local == session.nplane_local
    assert session.comm.rank == 0
    assert session.comm.size == 1
    assert session.reciprocal().shape == (9,)
    assert session.lattice().shape == (9,)
    assert np.array_equal(session.reciprocal().reshape(3, 3), basis["reciprocal"])
    assert session.stick_columns_wave().size % 2 == 0
    assert session.stick_columns_density().size % 2 == 0


def test_guards_before_setup() -> None:
    session = Session()
    with pytest.raises(RuntimeError):
        session.map_wave(0)
    with pytest.raises(RuntimeError):
        session.allocate_rho()
    with pytest.raises(RuntimeError):
        session.wfc(0)
    with pytest.raises(RuntimeError):
        session.reciprocal()


def test_guards_on_setup_arguments() -> None:
    session = Session()
    with pytest.raises(ValueError):
        session.setup(np.zeros(8), SI_CUTOFF_HARTREE, np.zeros((1, 3)))
    with pytest.raises(ValueError):
        session.setup(SI_CELL_BOHR.ravel(), 0.0, np.zeros((1, 3)))
    with pytest.raises(ValueError):
        session.setup(SI_CELL_BOHR.ravel(), SI_CUTOFF_HARTREE, np.zeros(3))
    with pytest.raises(ValueError):
        session.setup(SI_CELL_BOHR.ravel(), SI_CUTOFF_HARTREE, np.zeros((0, 3)))


def test_guards_on_allocate_arguments() -> None:
    session = make_session()
    with pytest.raises(ValueError):
        session.allocate_eigensolve(0, SI_EXPANSION)
    with pytest.raises(ValueError):
        session.allocate_eigensolve(SI_NBAND, 1)
    with pytest.raises(TypeError):
        session.allocate_kb(np.array([0, 1], dtype=np.int64), 2)
    with pytest.raises(TypeError):
        session.allocate_kb([0, 1], 2)
    session.allocate_kb(SI_ANGULAR, 2)
    session.allocate_rho()
    session.allocate_potential()
    with pytest.raises(ValueError):
        session.allocate_forces(
            2,
            [SI_ANGULAR],
            [4],
            np.array([0, 1], dtype=np.uint8),
            np.zeros(2, dtype=np.int32),
            SI_CUTOFF_RHO,
        )


def test_guards_on_not_ready_primitives() -> None:
    session = make_session()
    with pytest.raises(RuntimeError):
        session.eigensolve(0, SI_NBAND, 1e-8, 10, SI_EXPANSION, 283)
    with pytest.raises(RuntimeError):
        session.hpsi(
            0,
            np.zeros((SI_NBAND, 1), dtype=np.complex128),
            np.zeros((SI_NBAND, 1), dtype=np.complex128),
        )
    with pytest.raises(RuntimeError):
        session.rayleigh_ritz(0, SI_NBAND)
    with pytest.raises(RuntimeError):
        session.rho_from_wfc(0, np.zeros((SI_NBAND, 1), dtype=np.complex128), np.full(SI_NBAND, 2.0))
    with pytest.raises(RuntimeError):
        session.potential_grid()
    with pytest.raises(RuntimeError):
        session.forces(
            np.zeros(2, dtype=np.int32),
            [SI_ANGULAR],
            np.array([0], dtype=np.uint8),
            [np.full(SI_NBAND, 2.0)],
            np.array([1.0]),
            0.3,
        )


def test_presence_zero_yields_empty_core_table(si_basis) -> None:
    session = make_session()
    session.allocate_eigensolve(SI_NBAND, SI_EXPANSION)
    session.allocate_kb(SI_ANGULAR, 2)
    session.allocate_rho()
    session.allocate_potential()
    session.allocate_forces(
        2,
        [SI_ANGULAR],
        [4],
        np.array([0], dtype=np.uint8),
        np.zeros(2, dtype=np.int32),
        SI_CUTOFF_RHO,
    )
    assert session.core_form_factor(0).size == 0
    assert session.vloc_form_factor(0).size == int(si_basis["npt"])


def test_guards_on_index_bounds(si_resident) -> None:
    session = si_resident["session"]
    with pytest.raises(ValueError):
        session.map_wave(1)
    with pytest.raises(ValueError):
        session.kinetic(1)
    with pytest.raises(ValueError):
        session.wfc(1)
    with pytest.raises(ValueError):
        session.evals(1)


def test_guards_on_eigensolve_arguments(si_resident) -> None:
    session = si_resident["session"]
    ng = int(si_resident["basis"]["ng"])
    with pytest.raises(ValueError):
        session.eigensolve(1, SI_NBAND, 1e-8, 10, SI_EXPANSION, ng)
    with pytest.raises(ValueError):
        session.eigensolve(0, SI_NBAND + 1, 1e-8, 10, SI_EXPANSION, ng)
    with pytest.raises(ValueError):
        session.eigensolve(0, SI_NBAND, 1e-8, 10, SI_EXPANSION + 1, ng)
    with pytest.raises(ValueError):
        session.eigensolve(0, SI_NBAND, -1.0, 10, SI_EXPANSION, ng)


def test_guards_on_hpsi_arguments(si_resident) -> None:
    session = si_resident["session"]
    shape = np.asarray(session.wfc(0)).shape
    psi = np.zeros(shape, dtype=np.complex128)
    with pytest.raises(TypeError):
        session.hpsi(0, psi.real, np.zeros(shape, dtype=np.complex128))
    with pytest.raises(ValueError):
        session.hpsi(0, psi[:, :5], np.zeros((shape[0], 5), dtype=np.complex128))
    with pytest.raises(ValueError):
        session.hpsi(0, np.asfortranarray(psi), np.zeros(shape, dtype=np.complex128))
    with pytest.raises(ValueError):
        session.hpsi(0, psi, psi)


def test_guards_on_kernel_arguments(si_resident) -> None:
    session = si_resident["session"]
    with pytest.raises(ValueError):
        session.rayleigh_ritz(0, SI_NBAND + 1)
    with pytest.raises(TypeError):
        session.rho_from_wfc(0, session.wfc(0)[:2], np.array([2, 2], dtype=np.int32))
    with pytest.raises(ValueError):
        session.rho_from_wfc(0, session.wfc(0)[:2], np.full(SI_NBAND + 1, 2.0))
    with pytest.raises(ValueError):
        session.grid_to_g(np.zeros(5, dtype=np.complex128), np.zeros(5, dtype=np.complex128))


def test_clean_closes_the_facade() -> None:
    session = make_session()
    session.allocate_eigensolve(SI_NBAND, SI_EXPANSION)
    session.clean()
    assert session.closed is True
    with pytest.raises(RuntimeError):
        session.allocate_rho()
    with pytest.raises(RuntimeError):
        session.map_wave(0)
    with pytest.raises(RuntimeError):
        session.wfc(0)
    with pytest.raises(RuntimeError):
        session.hpsi(
            0,
            np.zeros((SI_NBAND, 1), dtype=np.complex128),
            np.zeros((SI_NBAND, 1), dtype=np.complex128),
        )
