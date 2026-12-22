"""wave-23/C15（ADR-0076）：非立方布局桥方向合同——受影响消费者回归（独立 NumPy 硬门）。

覆盖 I35 消费图其余入口与实施重核发现的清单外消费者：``_staging``（:608/:630/:718）、
``_reduce.calc_energy``（:314/:344）、``_expression_kinds._vxc_apply``、``_stress._vxc_in_g``、
``_expression_box._psi_grid_from_psinkr``、``_box_coupling._box_slab_rows``（U1）、
``_reference``/``_reference_spin`` 写向、``stress_analytic.stress_state_from_reference``。
非立方正交格 diag(8,10,14)→9×13×17（npt 1989）对独立 NumPy 参考 max_abs/rel ≤ 1e-12；
立方 9³ 对合下与修正前方向逐位（不回归判据）。oracle 为合法非热点例外，调用期释放。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np  # noqa: I001

REPO_ROOT = Path(__file__).resolve().parents[2]
for _extra in (REPO_ROOT / "python", REPO_ROOT / "tests" / "python"):
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

import pytest  # noqa: E402

pytest.importorskip("adm._core", reason="需要 C++ 扩展 adm._core（cmake --build build-py）")

from adm import _core  # noqa: E402
from adm.io import read_upf  # noqa: E402
from adm.scf import (  # noqa: E402
    calc_exc_vxc_lda_pz,
    calc_rho_from_atomic,
    calc_structure_factor,
    enumerate_planewaves,
    fft_g_to_grid,
    fft_grid_to_g,
)
from adm.scf.hamiltonian import hpsi_potential_from_grid, hpsi_potential_grid  # noqa: E402
from adm.scf.stress_analytic import stress_state_from_reference  # noqa: E402
from adm.session import (  # noqa: E402
    Session,
    calc_energy,
    calc_vh_vloc_vxc,
    gather_rows,
    init_rho_from_atomic,
    scatter_rows,
    upload_wave_to_boxes,
    wave_rows,
)
from adm.session import _reference, _reference_spin  # noqa: E402
from adm.session._box_coupling import _box_slab_rows  # noqa: E402
from adm.session._expression_box import _psi_grid_from_psinkr  # noqa: E402
from adm.session._expression_compose import compose_hpsi  # noqa: E402
from adm.session._stress import _vxc_in_g  # noqa: E402
from noncubic_bridge_cases import (  # noqa: E402
    CELLS,
    CUTOFF,
    POSITIONS,
    SI_UPF,
    angular,
    assert_ref,
    is_involution,
    positive_field,
    prepare_cell,
    push_density,
    reference_index_map,
    resident_rows_grid,
    seed_wfc,
)


@pytest.fixture(scope="module")
def si_upf() -> dict:
    return read_upf(SI_UPF)


def _atomic_density_reference(
    session: Session, upf: dict, g_rows: np.ndarray, npt: int, shape: tuple[int, int, int]
) -> np.ndarray:
    """独立参考：UPF 原子赝密度 ρ_atom(G) → iFFT 的 C-order 实空间密度。"""
    triples = np.asarray(session.map_density().g_miller_index, dtype=np.float64).reshape(-1, 3)
    reciprocal = np.asarray(session.reciprocal(), dtype=np.float64).reshape(3, 3)
    g_cart = np.asarray(scatter_rows(triples @ reciprocal, g_rows, npt), dtype=np.float64)
    rho_g = calc_rho_from_atomic(
        np.linalg.norm(g_cart, axis=1),
        calc_structure_factor(g_cart, POSITIONS),
        np.asarray(upf["mesh"]["r"], dtype=np.float64),
        np.asarray(upf["mesh"]["rab"], dtype=np.float64),
        np.asarray(upf["rhoatom"], dtype=np.float64),
        float(session.volume),
    )
    return np.real(np.asarray(fft_g_to_grid(rho_g, shape), dtype=np.complex128))


@pytest.mark.parametrize("cell", CELLS)
def test_staging_vxc_and_energy_direction(si_upf: dict, cell: np.ndarray) -> None:
    """_staging 写向（:608/:630/:718）、calc_energy 读向（:314/:344）与独立参考。"""
    session = Session()
    try:
        prepare_cell(session, si_upf, cell)
        rows, g_rows, npt, shape = resident_rows_grid(session)
        assert npt <= 32768
        involution = is_involution(rows, npt)
        rho_val = positive_field(npt)
        species = np.zeros(1, dtype=np.int32)
        rho_total, exc_grid, vxc_c = calc_vh_vloc_vxc(
            session, rho_val, [si_upf], species, POSITIONS
        )
        assert rho_total.shape == (npt,) and exc_grid.shape == (npt,)
        vxc_ref = np.asarray(calc_exc_vxc_lda_pz(rho_val)[1], dtype=np.float64)
        assert_ref(np.asarray(vxc_c, dtype=np.float64), vxc_ref, "vxc return")
        # 驻留 rho_complex（写向 :608）经 gather 读回即 C-order 总密度（纯置换逐位）。
        rho_complex = np.asarray(session.rho_complex(), dtype=np.complex128)
        assert np.array_equal(np.real(gather_rows(rho_complex, rows)), rho_val)
        assert np.all(np.imag(rho_complex) == 0.0)
        # rho_g（C++ FFT）对独立 NumPy fft_grid_to_g（density G 行桥 scatter→C-order）。
        rho_g_c = np.asarray(
            scatter_rows(np.asarray(session.rho_g()), g_rows, npt), dtype=np.complex128
        )
        assert_ref(rho_g_c, np.asarray(fft_grid_to_g(rho_val, shape)), "rho_g")
        # 驻留 vxc_grid（写向 :630）：gather 读回逐位等于 C-order vxc；旧向仅立方逐位同值。
        resident_slab = np.asarray(session.vxc_grid(), dtype=np.float64)
        resident_vxc = np.asarray(gather_rows(resident_slab, rows), dtype=np.float64)
        assert resident_vxc.tobytes() == np.asarray(vxc_c, dtype=np.float64).tobytes()
        if involution:
            legacy_vxc = np.asarray(scatter_rows(resident_slab, rows, npt), dtype=np.float64)
            assert resident_vxc.tobytes() == legacy_vxc.tobytes()
        # init_rho_from_atomic 写向（:718）：resident gather 读回对独立 NumPy 参考。
        init_rho_from_atomic(session, [si_upf], species, POSITIONS)
        atomic = np.asarray(gather_rows(np.asarray(session.rho_grid()), rows), dtype=np.float64)
        assert_ref(atomic, _atomic_density_reference(session, si_upf, g_rows, npt, shape),
                   "init_rho_from_atomic")
        # calc_energy 缺省读驻留 rho_grid/vxc_grid 与显式 C-order 入参逐位一致 + 独立能量项。
        push_density(session, rho_val, rows, npt)
        occupations = [np.array([1.0, 0.5], dtype=np.float64)]
        kweights = np.array([1.0], dtype=np.float64)
        default = calc_energy(session, occupations, kweights, 0.0)
        explicit = calc_energy(
            session,
            occupations,
            kweights,
            0.0,
            rho_val_grid=rho_val,
            rho_total_grid=rho_val,
            exc_grid=np.asarray(calc_exc_vxc_lda_pz(rho_val)[0], dtype=np.float64),
            vxc_grid=np.asarray(vxc_c, dtype=np.float64),
        )
        assert default == explicit
        rho_vxc_ref = (float(session.volume) / float(npt)) * float(
            np.sum(rho_val * np.asarray(vxc_c, dtype=np.float64))
        )
        assert_ref(np.array([default["rho_vxc"]]), np.array([rho_vxc_ref]), "energy rho_vxc")
    finally:
        session.close()


@pytest.mark.parametrize("cell", CELLS)
def test_vxc_expression_apply_direction(si_upf: dict, cell: np.ndarray) -> None:
    """_vxc_apply（_expression_kinds.py:301）：驻留 vxc_grid gather 读向对独立参考。"""
    session = Session()
    try:
        prepare_cell(session, si_upf, cell)
        rows, _, npt, shape = resident_rows_grid(session)
        assert npt <= 32768
        rho_val = positive_field(npt)
        species = np.zeros(1, dtype=np.int32)
        _, _, vxc_c = calc_vh_vloc_vxc(session, rho_val, [si_upf], species, POSITIONS)
        ng = int(session.wave_count(0))
        generator = np.random.default_rng(20261225)
        batch = (
            generator.normal(size=(2, ng)) + 1j * generator.normal(size=(2, ng))
        ).astype(np.complex128)
        batch /= np.linalg.norm(batch, axis=1, keepdims=True)
        actual = np.asarray(compose_hpsi(session, 0, batch, ["vxc"]), dtype=np.complex128)
        vxc_g = np.asarray(fft_grid_to_g(np.asarray(vxc_c, dtype=np.float64), shape))
        potential_grid = hpsi_potential_grid(vxc_g, shape)
        reference = np.asarray(
            hpsi_potential_from_grid(
                batch,
                potential_grid,
                np.asarray(wave_rows(session, 0), dtype=np.int64),
                shape,
            ),
            dtype=np.complex128,
        )
        assert_ref(actual, reference, "vxc expression apply")
        if is_involution(rows, npt):
            legacy_values = np.asarray(
                scatter_rows(np.asarray(session.vxc_grid()), rows, npt), dtype=np.float64
            )
            assert legacy_values.tobytes() == np.asarray(vxc_c, dtype=np.float64).tobytes()
    finally:
        session.close()


@pytest.mark.parametrize("cell", CELLS)
def test_stress_vxc_in_g_direction(si_upf: dict, cell: np.ndarray) -> None:
    """_stress._vxc_in_g（_stress.py:510）：rho_grid gather 读向对独立参考。"""
    session = Session()
    try:
        prepare_cell(session, si_upf, cell)
        rows, g_rows, npt, shape = resident_rows_grid(session)
        assert npt <= 32768
        rho_val = positive_field(npt)
        push_density(session, rho_val, rows, npt)
        core = 0.1 + 0.05 * np.roll(positive_field(npt), 3)
        actual = np.asarray(_vxc_in_g(session, core), dtype=np.complex128)
        vxc_ref = np.asarray(calc_exc_vxc_lda_pz(rho_val + core)[1], dtype=np.float64)
        spectrum = np.asarray(fft_grid_to_g(vxc_ref, shape), dtype=np.complex128)
        reference = spectrum[g_rows]
        assert actual.shape == reference.shape
        assert_ref(actual, reference, "_stress._vxc_in_g")
        if is_involution(rows, npt):
            legacy_total = scatter_rows(np.asarray(session.rho_grid()), rows, npt) + core
            legacy = np.asarray(
                fft_grid_to_g(np.asarray(calc_exc_vxc_lda_pz(legacy_total)[1]), shape),
                dtype=np.complex128,
            )[g_rows]
            assert actual.tobytes() == legacy.tobytes()
    finally:
        session.close()


@pytest.mark.parametrize("cell", CELLS)
def test_box_psi_grid_and_slab_rows_direction(si_upf: dict, cell: np.ndarray) -> None:
    """_expression_box.py:345（psinkr→C-order）与 _box_coupling.py:232（U1）：独立参考。"""
    session = Session()
    try:
        prepare_cell(session, si_upf, cell)
        rows, _, npt, shape = resident_rows_grid(session)
        assert npt <= 32768
        ng = int(session.wave_count(0))
        coefficients = seed_wfc(session, ng, 20261226)
        wave_idx = np.asarray(wave_rows(session, 0), dtype=np.int64)
        reference_grid = np.stack(
            [
                np.asarray(
                    fft_g_to_grid(scatter_rows(coefficients[band], wave_idx, npt), shape),
                    dtype=np.complex128,
                ).reshape(-1)
                for band in range(coefficients.shape[0])
            ]
        )
        actual_grid = np.asarray(_psi_grid_from_psinkr(session, 0, 2), dtype=np.complex128)
        assert actual_grid.shape == reference_grid.shape
        assert_ref(actual_grid, reference_grid, "_psi_grid_from_psinkr")

        descriptor = session.box_cache_descriptor()
        assert descriptor["stencil_grid_node_aligned"] is True
        assert int(descriptor["stencil_grid_refine"]) == 1
        index_map = reference_index_map(session)
        slab_rows = np.asarray(
            _box_slab_rows(session, session._impl, descriptor), dtype=np.int64
        )
        wave0 = np.asarray(session.ensure_psinkr(0, 0), dtype=np.complex128)
        assert slab_rows.tobytes() == rows[index_map].tobytes()
        assert actual_grid[0].tobytes() == gather_rows(wave0, rows).tobytes()
        if is_involution(rows, npt):
            assert slab_rows.tobytes() == np.argsort(rows)[index_map].tobytes()
            assert gather_rows(wave0, rows).tobytes() == scatter_rows(wave0, rows, npt).tobytes()
        batch = np.ascontiguousarray(np.asarray(session.wfc(0))[:2], dtype=np.complex128)
        boxes = np.asarray(
            upload_wave_to_boxes(session, 0, batch, route="grid_gather"), dtype=np.complex128
        )
        reference_boxes = reference_grid[:, index_map]
        assert boxes.shape == reference_boxes.shape
        assert_ref(boxes, reference_boxes, "upload_wave_to_boxes U1")
    finally:
        session.close()


@pytest.mark.parametrize("cell", CELLS)
def test_reference_write_directions_and_stress_state(si_upf: dict, cell: np.ndarray) -> None:
    """_reference 写向（:368/:377）与 stress_state_from_reference（stress_analytic.py:759）。"""
    session = Session()
    try:
        prepare_cell(session, si_upf, cell)
        rows, _, npt, _shape = resident_rows_grid(session)
        assert npt <= 32768
        involution = is_involution(rows, npt)
        species = np.zeros(1, dtype=np.int32)
        momenta = [angular(si_upf)]
        present = np.array([1 if si_upf["nlcc"] is not None else 0], dtype=np.uint8)
        ng = int(session.wave_count(0))
        coefficients = seed_wfc(session, ng, 20261227)
        rho_val = positive_field(npt)
        rho_spin = np.stack([rho_val, 0.5 * rho_val], axis=-1)
        vxc_spin = np.stack([positive_field(npt, 0.2), positive_field(npt, 0.1)], axis=-1)
        _ok = _core.binding.ForcesStatus.OK

        def _fake_forces(*args: object, **kwargs: object) -> tuple[object, np.ndarray]:
            return _ok, np.zeros((1, 3))

        original_forces = session.forces
        original_push_bands = _reference._push_concatenated_bands
        original_alpha = _reference._alpha
        session.forces = _fake_forces  # type: ignore[method-assign]
        _reference._push_concatenated_bands = lambda *a, **k: None  # type: ignore[assignment]
        _reference._alpha = lambda _session: 1.0  # type: ignore[assignment]
        try:
            staged = {
                "nspin": 1,
                "species_index": species,
                "angular_by_species": momenta,
                "presence": present,
                "kweights": np.array([1.0], dtype=np.float64),
            }
            generation = {
                "rho_new": rho_val,
                "occupations": [np.array([1.0, 0.5])],
                "number_of_bands": [2],
            }
            _reference._calc_forces(session, staged, generation)
            resident = np.asarray(session.rho_grid(), dtype=np.float64)
            assert np.asarray(gather_rows(resident, rows)).tobytes() == rho_val.tobytes()
            assert resident.tobytes() == scatter_rows(rho_val, rows, npt).tobytes()
            if involution:
                assert resident.tobytes() == gather_rows(rho_val, rows).tobytes()
            generation_spin = {
                "rho_new": rho_spin,
                "vxc_spin": vxc_spin,
                "occupations": [[np.array([1.0, 0.5])], [np.array([1.0, 0.0])]],
                "number_of_bands": [[2], [1]],
                "wfc": [[coefficients], [coefficients]],
            }
            _reference._calc_forces(session, dict(staged, nspin=2), generation_spin)
            total = rho_spin.sum(axis=-1)
            assert np.asarray(gather_rows(np.asarray(session.rho_grid()), rows)).tobytes() == (
                total.tobytes()
            )
            mean_vxc = np.asarray(vxc_spin.mean(axis=-1), dtype=np.float64)
            vxc_resident = np.asarray(session.vxc_grid(), dtype=np.float64)
            assert np.asarray(gather_rows(vxc_resident, rows)).tobytes() == mean_vxc.tobytes()
            if involution:
                assert vxc_resident.tobytes() == gather_rows(mean_vxc, rows).tobytes()
        finally:
            session.forces = original_forces  # type: ignore[method-assign]
            _reference._push_concatenated_bands = original_push_bands  # type: ignore[assignment]
            _reference._alpha = original_alpha  # type: ignore[assignment]

        # stress_state_from_reference：驻留 rho_grid 经 gather 读成 C-order（:759）。
        push_density(session, rho_val, rows, npt)
        calc_vh_vloc_vxc(session, rho_val, [si_upf], species, POSITIONS)
        reference = {
            "config": {"pp_paths": [str(SI_UPF)], "cutoff_hartree": CUTOFF},
            "occupation": [[1.0, 0.5]],
            "kpoints": {"weights": [1.0]},
        }
        state = stress_state_from_reference(session, reference, use_nlcc=False)
        assert np.asarray(state["rho_grid"], dtype=np.float64).tobytes() == rho_val.tobytes()
        pws = enumerate_planewaves(np.asarray(cell, dtype=np.float64).reshape(3, 3), CUTOFF)
        rho_g_c = np.asarray(fft_grid_to_g(rho_val, tuple(pws["grid_shape"])), dtype=np.complex128)
        assert_ref(state["rho_g"], rho_g_c[np.asarray(pws["sphere_index"])], "stress state rho_g")
        if involution:
            legacy_grid = np.zeros(npt, dtype=np.float64)
            legacy_grid[rows] = np.asarray(session.rho_grid())
            assert legacy_grid.tobytes() == rho_val.tobytes()
    finally:
        session.close()


@pytest.mark.parametrize("cell", CELLS)
def test_reference_spin_channels_write_direction(si_upf: dict, cell: np.ndarray) -> None:
    """_reference_spin.py:107（逐通道 vxc_grid 写向 scatter）：C-order 读回逐位 + 立方逐位。"""
    session = Session()
    try:
        prepare_cell(session, si_upf, cell)
        rows, _, npt, _shape = resident_rows_grid(session)
        assert npt <= 32768
        involution = is_involution(rows, npt)
        species = np.zeros(1, dtype=np.int32)
        ng = int(session.wave_count(0))
        coefficients = seed_wfc(session, ng, 20261228)
        rho_spin = np.stack([positive_field(npt), 0.5 * positive_field(npt)], axis=-1)
        staged = {
            "nspin": 2,
            "species": [si_upf],
            "species_index": species,
            "positions": POSITIONS,
            "rho_core_grid": None,
            "xc": "lda_pz",
            "nband": 2,
            "energy_tolerance": 1e-10,
            "max_eigen_iterations": 1,
            "expansion_factor": 2,
            "wfc_seed": [[coefficients], [coefficients]],
        }
        original_solve = _reference_spin.solve_warm
        _reference_spin.solve_warm = lambda *a, **k: (np.zeros(2),)  # type: ignore[assignment]
        try:
            _evals, _wfc, _total, _exc, vxc_spin = _reference_spin._solve_channels(
                session, staged, rho_spin, None
            )
        finally:
            _reference_spin.solve_warm = original_solve  # type: ignore[assignment]
        last_channel = np.asarray(vxc_spin[:, 1], dtype=np.float64)
        resident = np.asarray(session.vxc_grid(), dtype=np.float64)
        assert resident.tobytes() == scatter_rows(last_channel, rows, npt).tobytes()
        assert np.asarray(gather_rows(resident, rows)).tobytes() == last_channel.tobytes()
        if involution:
            assert resident.tobytes() == gather_rows(last_channel, rows).tobytes()
    finally:
        session.close()
