from __future__ import annotations

import contextlib
from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING
from unittest.mock import patch

import numpy as np
import pytest
from gpu_cases import (
    ORACLE_TOL,
    SI_EXPANSION,
    Session,
    gpu_only,
    gpu_session,
    si_setup_args,
)
from si_fixtures import (
    PP_PATH,
    SI_ANGULAR,
    SI_CUTOFF_RHO,
    SI_POSITIONS_BOHR,
    SI_SPECIES_INDEX,
    density_rows,
    read_upf,
    scatter_rows,
)

from adm.scf.density import calc_rho_from_wfc
from adm.scf.hamiltonian_gpu import hpsi as hpsi_cupy
from adm.session import (
    calc_vh_vloc_vxc,
    init_gplusk_ekin_kb,
    init_kbproj_vloc_core_tables,
    init_rho_from_atomic,
)
from adm.session._gpu import session as gpu_session_module
from adm.session._gpu.hotops import RHO_BAND_CHUNK
from adm.session._gpu.layout import GpuLayout
from adm.session._gpu.workspace import GpuWorkspace

if TYPE_CHECKING:
    import cupy
    from numpy.typing import NDArray

pytestmark = gpu_only

MULTIK_MESH = (2, 2, 2)
BANDS = 10


def _workspace(session: Session) -> GpuWorkspace:
    return session._impl._open_workspace()


def _slot(workspace: GpuWorkspace, ik: int) -> cupy.ndarray:
    return workspace.array("sphere_index", ik)


def _slot_values(workspace: GpuWorkspace, ik: int) -> NDArray[np.int32]:
    return np.asarray(workspace.cupy.asnumpy(_slot(workspace, ik)))


def _assert_slots_match_layout(workspace: GpuWorkspace, expected_nk: int) -> None:
    layout = workspace.layout
    slots = workspace.arrays("sphere_index")
    assert len(slots) == int(expected_nk) == layout.nk
    ptrs: list[int] = []
    for ik, slot in enumerate(slots):
        assert np.dtype(slot.dtype) == np.dtype(np.int32)
        assert tuple(slot.shape) == (layout.ng(ik),)
        np.testing.assert_array_equal(_slot_values(workspace, ik), layout.sphere_index(ik))
        ptrs.append(int(slot.data.mem.ptr))
    assert len(set(ptrs)) == len(ptrs)


def _atom_count() -> int:
    return int(SI_POSITIONS_BOHR.shape[0])


def _allocate_groups(session: Session, radial_size: int = 16) -> None:
    natom = _atom_count()
    session.allocate_eigensolve(BANDS, SI_EXPANSION)
    session.allocate_kb(SI_ANGULAR, natom)
    session.allocate_rho()
    session.allocate_potential()
    session.allocate_forces(
        natom,
        [SI_ANGULAR],
        [int(radial_size)],
        np.zeros(1, dtype=np.uint8),
        SI_SPECIES_INDEX,
        SI_CUTOFF_RHO,
    )
    session.allocate_pwproj(
        natom,
        [SI_ANGULAR],
        [np.zeros(SI_ANGULAR.size, dtype=np.int32)],
        [int(radial_size)],
    )
    session.allocate_stress(0.3)


def _stage_physical(session: Session, upf: dict, k_cart: NDArray[np.float64]) -> None:
    natom = _atom_count()
    mesh = int(np.asarray(upf["mesh"]["r"]).size)
    presence = np.array([1 if upf["nlcc"] is not None else 0], dtype=np.uint8)
    session.allocate_eigensolve(BANDS, SI_EXPANSION)
    session.allocate_kb(SI_ANGULAR, natom)
    session.allocate_rho()
    session.allocate_potential()
    session.allocate_forces(
        natom,
        [SI_ANGULAR],
        [mesh],
        presence,
        SI_SPECIES_INDEX,
        SI_CUTOFF_RHO,
    )
    init_kbproj_vloc_core_tables(session, [upf])
    init_gplusk_ekin_kb(session, [upf], SI_SPECIES_INDEX, SI_POSITIONS_BOHR, k_cart)
    init_rho_from_atomic(session, [upf], SI_SPECIES_INDEX, SI_POSITIONS_BOHR)
    npt = int(session.ngrid_x) * int(session.ngrid_y) * int(session.ngrid_z)
    rho_full = scatter_rows(np.asarray(session.rho_grid()), density_rows(session), npt)
    calc_vh_vloc_vxc(session, rho_full, [upf], SI_SPECIES_INDEX, SI_POSITIONS_BOHR)
    session.potential_grid()


def _write_wfc(workspace: GpuWorkspace, ik: int, values: NDArray[np.complex128]) -> None:
    workspace.array("wfc", ik)[...] = workspace.cupy.asarray(values)


def _random_coefficients(workspace: GpuWorkspace, ik: int, seed: int) -> NDArray[np.complex128]:
    ng = int(workspace.layout.ng(ik))
    rng = np.random.default_rng(seed + ik)
    values = rng.normal(size=(BANDS, ng)) + 1j * rng.normal(size=(BANDS, ng))
    norms = np.linalg.norm(values, axis=1)
    return values / norms[:, None]


@contextlib.contextmanager
def _observing_sphere_sets(
    records: list[tuple[cupy.ndarray, NDArray[np.int32], np.dtype, int, int]],
) -> Iterator[None]:
    import cupy

    original_set = cupy.ndarray.set

    def wrapper(
        target: cupy.ndarray,
        source: NDArray[np.int32],
        stream: cupy.cuda.Stream | None = None,
    ) -> None:
        original_set(target, source, stream)
        records.append(
            (
                target,
                source,
                np.dtype(target.dtype),
                int(source.nbytes),
                int(target.nbytes),
            )
        )

    with patch.object(cupy.ndarray, "set", wrapper):
        yield


def _assert_sphere_sets(
    records: list[tuple[cupy.ndarray, NDArray[np.int32], np.dtype, int, int]],
    workspace: GpuWorkspace,
) -> None:
    layout = workspace.layout
    slots = workspace.arrays("sphere_index")
    assert len(records) == int(layout.nk) == len(slots)
    for ik, record in enumerate(records):
        target, source, dtype, source_bytes, target_bytes = record
        assert target is slots[ik]
        assert source is layout.sphere_index(ik)
        assert dtype == np.dtype(np.int32) == np.dtype(source.dtype)
        assert source_bytes == int(source.nbytes) == 4 * int(layout.ng(ik))
        assert target_bytes == int(target.nbytes) == source_bytes


def _assert_no_sphere_sets(
    records: list[tuple[cupy.ndarray, NDArray[np.int32], np.dtype, int, int]],
    workspace: GpuWorkspace,
) -> None:
    slots = workspace.arrays("sphere_index")
    for record in records:
        assert all(record[0] is not slot for slot in slots)


def test_setup_multik_slots_match_layout_and_budget() -> None:
    with gpu_session() as session:
        cell, cutoff, k_cart = si_setup_args(MULTIK_MESH)
        records: list[tuple[cupy.ndarray, NDArray[np.int32], np.dtype, int, int]] = []
        with _observing_sphere_sets(records):
            session.setup(cell, cutoff, k_cart)
        workspace = _workspace(session)
        layout = workspace.layout
        _assert_sphere_sets(records, workspace)
        ng_values = layout.ng_per_k()
        assert len(set(ng_values)) > 1, f"本门要求逐 k 球长不等：{ng_values}"
        assert any(float(np.linalg.norm(k)) > 0.0 for k in np.asarray(k_cart))
        _assert_slots_match_layout(workspace, int(session.nk))
        expected = 56 * int(layout.npt) + 4 * sum(ng_values)
        assert int(workspace.vram_bytes()) == expected


def test_lifecycle_reuse_same_length_new_content_reshape_and_trim() -> None:
    with gpu_session() as session:
        cell, cutoff, gamma_k = si_setup_args()
        session.setup(cell, cutoff, gamma_k)
        workspace = _workspace(session)
        first_ptr = int(_slot(workspace, 0).data.mem.ptr)
        first_vram = int(workspace.vram_bytes())
        _slot(workspace, 0).fill(-1)
        records: list[tuple[cupy.ndarray, NDArray[np.int32], np.dtype, int, int]] = []
        with _observing_sphere_sets(records):
            session.setup(cell, cutoff, gamma_k)
        workspace = _workspace(session)
        assert int(_slot(workspace, 0).data.mem.ptr) == first_ptr
        assert int(workspace.vram_bytes()) == first_vram
        _assert_sphere_sets(records, workspace)
        _assert_slots_match_layout(workspace, int(session.nk))

        _, _, pair_k = si_setup_args((2, 1, 1))
        session.setup(cell, cutoff, pair_k)
        workspace = _workspace(session)
        ng_pair = workspace.layout.ng_per_k()
        assert len(ng_pair) == 2 and ng_pair[0] == ng_pair[1]
        old_values = [_slot_values(workspace, ik) for ik in range(2)]
        old_ptrs = [int(_slot(workspace, ik).data.mem.ptr) for ik in range(2)]
        assert not np.array_equal(old_values[0], old_values[1])
        swapped = np.asarray(pair_k[::-1], dtype=np.float64).copy()
        records.clear()
        with _observing_sphere_sets(records):
            session.setup(cell, cutoff, swapped)
        workspace = _workspace(session)
        assert [int(_slot(workspace, ik).data.mem.ptr) for ik in range(2)] == old_ptrs
        _assert_sphere_sets(records, workspace)
        _assert_slots_match_layout(workspace, int(session.nk))
        assert np.array_equal(_slot_values(workspace, 0), old_values[1])
        assert not np.array_equal(_slot_values(workspace, 0), old_values[0])

        session.setup(cell, cutoff, gamma_k)
        workspace = _workspace(session)
        assert len(workspace.arrays("sphere_index")) == 1
        _assert_slots_match_layout(workspace, int(session.nk))
        gamma_expected = 56 * int(workspace.layout.npt) + 4 * int(workspace.layout.ng(0))
        assert int(workspace.vram_bytes()) == gamma_expected
        old_npt = int(workspace.layout.npt)

        _, _, half_k = si_setup_args(MULTIK_MESH)
        session.setup(cell, float(cutoff) * 0.5, half_k)
        workspace = _workspace(session)
        assert int(workspace.layout.npt) != old_npt
        new_code = 56 * int(workspace.layout.npt) + 4 * sum(workspace.layout.ng_per_k())
        assert int(workspace.vram_bytes()) == new_code
        _assert_slots_match_layout(workspace, int(session.nk))


def test_followup_allocations_do_not_touch_sphere_slots() -> None:
    with gpu_session() as session:
        cell, cutoff, k_cart = si_setup_args(MULTIK_MESH)
        session.setup(cell, cutoff, k_cart)
        workspace = _workspace(session)
        pointers = [int(slot.data.mem.ptr) for slot in workspace.arrays("sphere_index")]
        values = [_slot_values(workspace, ik) for ik in range(int(session.nk))]
        _allocate_groups(session, radial_size=16)
        workspace = _workspace(session)
        assert [int(slot.data.mem.ptr) for slot in workspace.arrays("sphere_index")] == pointers
        for ik, expected in enumerate(values):
            np.testing.assert_array_equal(_slot_values(workspace, ik), expected)
        residency = int(workspace.vram_bytes())
        _allocate_groups(session, radial_size=16)
        workspace = _workspace(session)
        assert [int(slot.data.mem.ptr) for slot in workspace.arrays("sphere_index")] == pointers
        assert int(workspace.vram_bytes()) == residency


def test_guards_release_and_clean() -> None:
    cell, cutoff, k_cart = si_setup_args((2, 1, 1))
    layout = GpuLayout(cell, cutoff, k_cart)
    workspace = GpuWorkspace(layout)
    with pytest.raises(RuntimeError, match="setup|allocate"):
        workspace.array("sphere_index", 0)
    workspace.allocate_setup()
    with pytest.raises(TypeError, match="索引"):
        workspace.array("sphere_index")
    with pytest.raises(IndexError, match="越界"):
        workspace.array("sphere_index", 2)
    with pytest.raises(IndexError, match="越界"):
        workspace.array("sphere_index", -1)
    workspace.rebind(GpuLayout(cell, cutoff, k_cart))
    with pytest.raises(RuntimeError, match="setup|allocate"):
        workspace.array("sphere_index", 0)
    workspace.allocate_setup()
    _assert_slots_match_layout(workspace, 2)
    workspace.release()
    assert int(workspace.vram_bytes()) == 0
    with pytest.raises(RuntimeError, match="setup|allocate"):
        workspace.array("sphere_index", 0)

    with gpu_session() as session:
        session.setup(cell, cutoff, k_cart)
        work = _workspace(session)
        _slot(work, 0).fill(-1)
        session.clean()
        assert int(session._impl.residency_bytes()) == 0
        with pytest.raises(RuntimeError, match="setup|clean"):
            session.hpsi(0)
        with pytest.raises(RuntimeError, match="setup|clean"):
            session.rho_from_wfc(0, occupation=np.ones(1))
        session.setup(cell, cutoff, k_cart)
        _assert_slots_match_layout(_workspace(session), int(session.nk))


def test_upload_failure_not_ready_then_resetup_recovers() -> None:
    import cupy

    with gpu_session() as session:
        cell, cutoff, k_cart = si_setup_args((2, 1, 1))
        original_set = cupy.ndarray.set
        state: dict[str, int] = {"calls": 0}

        def failing_set(
            target: cupy.ndarray,
            values: NDArray[np.int32],
            stream: cupy.cuda.Stream | None = None,
        ) -> None:
            state["calls"] += 1
            if state["calls"] == 2:
                raise RuntimeError("simulated sphere_index upload failure")
            original_set(target, values, stream)

        with patch.object(cupy.ndarray, "set", failing_set):
            with pytest.raises(RuntimeError, match="simulated sphere_index upload failure"):
                session.setup(cell, cutoff, k_cart)
        assert session.setup_done is False
        with pytest.raises(RuntimeError, match="setup|clean"):
            session.hpsi(0)

        session.setup(cell, cutoff, k_cart)
        workspace = _workspace(session)
        assert session.setup_done is True
        _assert_slots_match_layout(workspace, int(session.nk))
        pointers = [int(slot.data.mem.ptr) for slot in workspace.arrays("sphere_index")]
        _slot(workspace, 0).fill(-1)

        def failing_first(
            target: cupy.ndarray,
            values: NDArray[np.int32],
            stream: cupy.cuda.Stream | None = None,
        ) -> None:
            raise RuntimeError("simulated re-setup upload failure")

        with patch.object(cupy.ndarray, "set", failing_first):
            with pytest.raises(RuntimeError, match="simulated re-setup upload failure"):
                session.setup(cell, cutoff, k_cart)
        assert session.setup_done is False
        with pytest.raises(RuntimeError, match="setup|allocate|未就绪"):
            session.hpsi(0)

        session.setup(cell, cutoff, k_cart)
        workspace = _workspace(session)
        assert session.setup_done is True
        assert [int(slot.data.mem.ptr) for slot in workspace.arrays("sphere_index")] == pointers
        _assert_slots_match_layout(workspace, int(session.nk))


def test_private_slot_not_exposed_by_mcp_handles_or_schema() -> None:
    from adm.mcp import default_registry, inspect_field
    from adm.mcp._data import resident_handles
    from adm.mcp._fields import FIELDS as mcp_fields

    assert "sphere_index" not in mcp_fields
    with gpu_session() as session:
        cell, cutoff, k_cart = si_setup_args()
        session.setup(cell, cutoff, k_cart)
        table = default_registry()
        session_id = table.adopt(session)
        try:
            handles = resident_handles(session, session_id)
            assert "sphere_index" not in handles
            record = inspect_field(session_id, "sphere_index")
            assert record["error"]["code"] == "unknown_field"
            assert record["handles"] == {}
        finally:
            table.close(session_id)


@contextlib.contextmanager
def _blocking_host_source() -> Iterator[None]:
    with patch.object(
        GpuLayout,
        "sphere_index",
        side_effect=AssertionError("默认热路径不得读取 host sphere_index"),
    ):
        yield


def _recording_hpsi_cupy(
    observed: list[cupy.ndarray],
) -> Callable[
    [
        cupy.ndarray, dict[str, cupy.ndarray], cupy.ndarray, cupy.ndarray,
        list[cupy.ndarray], tuple[int, ...], tuple[int, ...], float,
    ],
    cupy.ndarray,
]:
    real_hpsi = gpu_session_module.hpsi_cupy

    def wrapper(
        coefficients: cupy.ndarray,
        basis: dict[str, cupy.ndarray],
        potential_g: cupy.ndarray,
        kb_projectors: cupy.ndarray,
        kb_coupling_blocks: list[cupy.ndarray],
        kb_coupling_offsets: tuple[int, ...],
        grid_shape: tuple[int, ...],
        volume: float,
    ) -> cupy.ndarray:
        observed.append(basis["sphere_index"])
        return real_hpsi(
            coefficients,
            basis,
            potential_g,
            kb_projectors,
            kb_coupling_blocks,
            kb_coupling_offsets,
            grid_shape,
            volume,
        )

    return wrapper


def test_default_consumers_share_device_slot_with_blocked_host_source() -> None:
    from adm import _core

    upf = read_upf(PP_PATH)
    with gpu_session() as session:
        cell, cutoff, k_cart = si_setup_args(MULTIK_MESH)
        session.setup(cell, cutoff, k_cart)
        workspace = _workspace(session)
        layout = workspace.layout
        set_records: list[tuple[cupy.ndarray, NDArray[np.int32], np.dtype, int, int]] = []
        with _observing_sphere_sets(set_records):
            _stage_physical(session, upf, k_cart)
        workspace = _workspace(session)
        _assert_no_sphere_sets(set_records, workspace)
        ng_values = layout.ng_per_k()
        assert len(set(ng_values)) > 1 and any(
            float(np.linalg.norm(k)) > 0.0 for k in np.asarray(k_cart)
        )
        potential = workspace.cupy.asnumpy(workspace.array("potential_g"))
        assert potential.shape == (int(layout.npt),) and bool(np.any(potential != 0.0))
        first_k = 0
        second_k = next(ik for ik, ng in enumerate(ng_values) if ng != ng_values[first_k])
        host_spheres = {
            ik: workspace.layout.sphere_index(ik).copy() for ik in (first_k, second_k)
        }
        observed: list[cupy.ndarray] = []
        for ik in (first_k, second_k):
            coefficients = _random_coefficients(workspace, ik, seed=20261217)
            assert bool(np.any(coefficients != 0.0))
            _write_wfc(workspace, ik, coefficients)
            slot = _slot(workspace, ik)
            observed.clear()
            residency = int(workspace.vram_bytes())
            with (
                _blocking_host_source(),
                patch.object(
                    gpu_session_module, "hpsi_cupy", _recording_hpsi_cupy(observed)
                ),
                _observing_sphere_sets(set_records),
            ):
                session.hpsi(ik)
                standalone = np.asarray(session.hpsi_apply(ik))
                session.hpsi(ik)
                repeated = np.asarray(session.hpsi_apply(ik))
            _assert_no_sphere_sets(set_records, workspace)
            assert observed and all(item is slot for item in observed)
            assert int(workspace.vram_bytes()) == residency
            assert np.array_equal(standalone, repeated)
            expected = workspace.cupy.asnumpy(
                hpsi_cupy(
                    workspace.array("wfc", ik),
                    {
                        "kinetic": workspace.array("kinetic", ik),
                        "sphere_index": host_spheres[ik],
                    },
                    workspace.array("potential_g"),
                    workspace.array("kb_p", ik),
                    workspace.arrays("kb_c_block"),
                    workspace.kb_c_block_offsets,
                    layout.grid_shape,
                    float(layout.volume),
                )
            )
            np.testing.assert_array_equal(standalone, expected)

            applied_before = np.asarray(session.hpsi_apply(ik))
            explicit_result = np.zeros_like(applied_before)
            with _blocking_host_source(), _observing_sphere_sets(set_records):
                session.hpsi(ik, psi=coefficients, result=explicit_result)
            _assert_no_sphere_sets(set_records, workspace)
            np.testing.assert_array_equal(explicit_result, standalone)
            np.testing.assert_array_equal(np.asarray(session.hpsi_apply(ik)), applied_before)

            slot = _slot(workspace, ik)
            observed.clear()
            with (
                _blocking_host_source(),
                patch.object(
                    gpu_session_module, "hpsi_cupy", _recording_hpsi_cupy(observed)
                ),
                _observing_sphere_sets(set_records),
            ):
                status, converged, iterations, residual_norms = session.eigensolve(
                    ik, BANDS, 1e-4, 100, SI_EXPANSION, int(layout.ng(ik))
                )
            _assert_no_sphere_sets(set_records, workspace)
            assert status == _core.binding.DavidsonStatus.OK
            assert bool(np.all(converged)) and int(iterations) >= 1
            assert len(observed) > 1, "真实 Davidson 须多轮 apply 共享同一索引槽"
            assert all(item is slot for item in observed)

        density_k = second_k
        coefficients = _random_coefficients(workspace, density_k, seed=20261218)
        _write_wfc(workspace, density_k, coefficients)
        occupation = np.linspace(0.25, 1.5, BANDS, dtype=np.float64)
        assert BANDS > RHO_BAND_CHUNK
        slot = _slot(workspace, density_k)
        recorded_arrays: list[cupy.ndarray] = []
        real_array = GpuWorkspace.array

        def recording_array(
            self: GpuWorkspace, name: str, index: int | None = None
        ) -> cupy.ndarray:
            result = real_array(self, name, index)
            if name == "sphere_index":
                recorded_arrays.append(result)
            return result

        with (
            _blocking_host_source(),
            patch.object(GpuWorkspace, "array", recording_array),
            _observing_sphere_sets(set_records),
        ):
            session.rho_from_wfc(density_k, occupation=occupation)
        _assert_no_sphere_sets(set_records, workspace)
        actual = np.asarray(session.rho_grid())
        assert recorded_arrays and all(item is slot for item in recorded_arrays)
        ng = int(layout.ng(density_k))
        grid_wfc = np.zeros((BANDS, int(layout.npt)), dtype=np.complex128)
        grid_wfc[:, host_spheres[density_k]] = coefficients.reshape(BANDS, ng)
        expected_density = calc_rho_from_wfc(
            grid_wfc, occupation, float(layout.volume), layout.grid_shape
        )
        np.testing.assert_allclose(actual, expected_density, rtol=0.0, atol=ORACLE_TOL)

        with _blocking_host_source(), _observing_sphere_sets(set_records):
            session.rho_from_wfc(
                density_k, wfc_borrowed=coefficients.copy(), occupation=occupation
            )
        _assert_no_sphere_sets(set_records, workspace)
        np.testing.assert_array_equal(np.asarray(session.rho_grid()), actual)
