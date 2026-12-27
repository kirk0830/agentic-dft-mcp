"""W6-3a（ADR-0085 A3.3 G-C/G-D）MPI 轨 r1/r2 与 threads / 独立 numpy 参考对拍。"""

from __future__ import annotations

import contextlib
import os
import shutil
import subprocess
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("msgpack", reason="MPI 轨需要 msgpack codec")
try:
    import adm._core  # noqa: F401
except ImportError:
    pytest.skip("需要 C++ 扩展 adm._core", allow_module_level=True)

from adm.session import (  # noqa: E402
    Session,
    field_form_factor_force,
    quadratic_form_contract,
    quadratic_form_value,
    set_positions_charges,
)
from generic_contraction_cases import (  # noqa: E402
    make_gc_case,
    make_gd_case,
    reference_gc_contract,
    reference_gc_value,
    reference_gd_force_energy,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SERVER_BIN = Path(
    os.environ.get("ADM_SERVER_BIN", str(REPO_ROOT / "build-server" / "server" / "adm_compute_server"))
)
SERIAL_BIN = Path(
    os.environ.get(
        "ADM_SERVER_BIN_SERIAL", str(REPO_ROOT / "build-server-off" / "server" / "adm_compute_server")
    )
)
LATTICE = np.diag([8.0, 9.0, 10.0])
CUTOFF = 4.0
K_CART = np.zeros((1, 3), dtype=np.float64)


@contextlib.contextmanager
def _mpi_session(ranks: int) -> Iterator[Session]:
    binary = SERVER_BIN if ranks > 1 or not SERIAL_BIN.exists() else SERIAL_BIN
    if not binary.exists():
        raise RuntimeError(f"缺 server 二进制 {binary}")
    if ranks > 1:
        listing = subprocess.run(["ldd", str(binary)], capture_output=True, text=True, check=False)
        if "not found" in listing.stdout or shutil.which("mpirun") is None:
            raise RuntimeError("MPI server 动态库或 mpirun 不可用")
    session = Session(backend="mpi", n_ranks=ranks, server_binary=str(binary))
    try:
        yield session
    finally:
        impl = session._impl
        try:
            if not impl.closed:
                impl.clean()
        finally:
            close = getattr(impl, "close", None)
            if close is not None:
                close()


def _prepare(session: Session, positions: np.ndarray) -> None:
    session.setup(LATTICE.ravel(), CUTOFF, K_CART)
    session.allocate_eigensolve(1, 2)
    session.allocate_kb(np.array([0], dtype=np.int32), positions.shape[0])
    session.allocate_forces(
        natom=positions.shape[0],
        angular_by_species=[np.array([0], dtype=np.int32)],
        radial_sizes=[1],
        presence=np.array([0], dtype=np.uint8),
        species_index=np.zeros(positions.shape[0], dtype=np.int32),
        cutoff_rho_hartree=10.0,
    )
    set_positions_charges(session, positions, np.ones(positions.shape[0], dtype=np.float64))


@pytest.mark.parametrize("ranks", [1, 2])
@pytest.mark.parametrize("ncomp", [1, 3, 6])
def test_mpi_quadratic_matches_reference_and_threads(ranks: int, ncomp: int) -> None:
    """replicated 全量输入：各 rank 本地结果相同、不额外 allreduce，无 rank 倍重复计数。"""
    case = make_gc_case(ncomp)
    cpu = Session(backend="threads")
    try:
        cpu_energy = quadratic_form_value(
            cpu, case["projection"], case["block_data"], case["block_offsets"],
            case["band_weights"], case["normalization"],
        )
        cpu_force = quadratic_form_contract(
            cpu, case["projection"], case["projection_gradient"], case["block_data"],
            case["block_offsets"], case["atom_of_column"], case["band_weights"],
            case["normalization"], case["natom"], ncomp,
        )
    finally:
        cpu.close()
    with _mpi_session(ranks) as session:
        _prepare(session, make_gd_case()["positions"])
        energy = quadratic_form_value(
            session, case["projection"], case["block_data"], case["block_offsets"],
            case["band_weights"], case["normalization"],
        )
        force = quadratic_form_contract(
            session, case["projection"], case["projection_gradient"], case["block_data"],
            case["block_offsets"], case["atom_of_column"], case["band_weights"],
            case["normalization"], case["natom"], ncomp,
        )
    ref_energy = reference_gc_value(case)
    ref_force = reference_gc_contract(case)
    assert abs(energy - ref_energy) <= 1e-12 * max(1.0, abs(ref_energy))
    assert np.max(np.abs(force - ref_force)) <= 1e-12 * max(1.0, np.max(np.abs(ref_force)))
    assert abs(energy - cpu_energy) <= 1e-12
    assert np.max(np.abs(force - cpu_force)) <= 1e-12


@pytest.mark.parametrize("ranks", [1, 2])
def test_mpi_form_factor_matches_reference_and_threads(ranks: int) -> None:
    """本地 G 块 explicit_input_operand 拼接：P=2 与独立 numpy 参考 ≤1e-12。"""
    from adm.session._staging import _g_cart_grid  # noqa: PLC0415

    case = make_gd_case()
    rng = np.random.default_rng(20261229)
    with _mpi_session(ranks) as session:
        _prepare(session, case["positions"])
        layout = session._impl._layout()
        g_full_flat = _g_cart_grid(session)
        assert g_full_flat.shape == (layout.npt, 3)
        field_g = np.ascontiguousarray(
            rng.normal(size=layout.npt) + 1j * rng.normal(size=layout.npt), dtype=np.complex128
        )
        terms = [
            {
                "atom_indices": np.array([0, 2], dtype=np.int64),
                "form_factor": np.ascontiguousarray(
                    rng.normal(size=layout.npt) + 1j * rng.normal(size=layout.npt),
                    dtype=np.complex128,
                ),
            },
            {
                "atom_indices": np.array([1], dtype=np.int64),
                "form_factor": np.ascontiguousarray(
                    rng.normal(size=layout.npt) + 1j * rng.normal(size=layout.npt),
                    dtype=np.complex128,
                ),
            },
        ]
        mpi_force, mpi_energy = field_form_factor_force(
            session, field_g, terms, case["natom"], case["volume"],
            normalization=case["normalization"],
        )
    cpu = Session(backend="threads")
    try:
        cpu_force, cpu_energy = field_form_factor_force(
            cpu, field_g, terms, case["natom"], case["volume"], g_cart=g_full_flat,
            normalization=case["normalization"], positions=case["positions"],
        )
    finally:
        cpu.close()
    ref_force, ref_energy = reference_gd_force_energy(
        case["positions"], g_full_flat, field_g, terms, case["volume"], case["normalization"]
    )
    assert abs(mpi_energy - ref_energy) <= 1e-12 * max(1.0, abs(ref_energy))
    assert np.max(np.abs(mpi_force - ref_force)) <= 1e-12 * max(1.0, np.max(np.abs(ref_force)))
    assert abs(mpi_energy - cpu_energy) <= 1e-12 * max(1.0, abs(cpu_energy))
    assert np.max(np.abs(mpi_force - cpu_force)) <= 1e-12 * max(1.0, np.max(np.abs(cpu_force)))


def _prepare_bare(session: Session) -> None:
    """只做 setup：不 prepare_forces、不置驻留 positions，覆盖 G-D 未就绪分支。"""
    session.setup(LATTICE.ravel(), CUTOFF, K_CART)
    session.allocate_eigensolve(1, 2)


def _gd_inputs(session: Session) -> tuple[np.ndarray, list[dict], np.ndarray]:
    from adm.session._staging import _g_cart_grid  # noqa: PLC0415

    layout = session._impl._layout()
    g_full_flat = _g_cart_grid(session)
    assert g_full_flat.shape == (layout.npt, 3)
    rng = np.random.default_rng(20261229)
    field_g = np.ascontiguousarray(
        rng.normal(size=layout.npt) + 1j * rng.normal(size=layout.npt), dtype=np.complex128
    )
    terms = [
        {
            "atom_indices": np.array([0, 2], dtype=np.int64),
            "form_factor": np.ascontiguousarray(
                rng.normal(size=layout.npt) + 1j * rng.normal(size=layout.npt),
                dtype=np.complex128,
            ),
        },
        {
            "atom_indices": np.array([1], dtype=np.int64),
            "form_factor": np.ascontiguousarray(
                rng.normal(size=layout.npt) + 1j * rng.normal(size=layout.npt),
                dtype=np.complex128,
            ),
        },
    ]
    return field_g, terms, g_full_flat


@pytest.mark.parametrize("ranks", [1, 2])
@pytest.mark.parametrize("mode", ["explicit_positions", "subset_positions"])
def test_mpi_gd_explicit_positions_without_resident_prepare(ranks: int, mode: str) -> None:
    """显式 positions 或 per-term subset_positions 均无需驻留 positions，且对拍独立参考 ≤1e-12。"""
    case = make_gd_case()
    with _mpi_session(ranks) as session:
        _prepare_bare(session)
        field_g, terms, g_full_flat = _gd_inputs(session)
        if mode == "explicit_positions":
            force, energy = field_form_factor_force(
                session, field_g, terms, case["natom"], case["volume"],
                normalization=case["normalization"], positions=case["positions"],
            )
        else:
            indexed = [
                {**term, "subset_positions": case["positions"][term["atom_indices"]]}
                for term in terms
            ]
            force, energy = field_form_factor_force(
                session, field_g, indexed, case["natom"], case["volume"],
                normalization=case["normalization"],
            )
    ref_force, ref_energy = reference_gd_force_energy(
        case["positions"], g_full_flat, field_g, terms, case["volume"], case["normalization"]
    )
    assert abs(energy - ref_energy) <= 1e-12 * max(1.0, abs(ref_energy))
    assert np.max(np.abs(force - ref_force)) <= 1e-12 * max(1.0, np.max(np.abs(ref_force)))


@pytest.mark.parametrize("ranks", [1, 2])
def test_mpi_gd_missing_positions_returns_error_without_crash(ranks: int) -> None:
    """无驻留 positions 且无显式位置时干净报错，server 不崩溃且后续 RPC 仍可用。"""
    case = make_gd_case()
    with _mpi_session(ranks) as session:
        _prepare_bare(session)
        field_g, terms, g_full_flat = _gd_inputs(session)
        with pytest.raises(RuntimeError, match="驻留 positions 未就绪"):
            field_form_factor_force(
                session, field_g, terms, case["natom"], case["volume"],
                normalization=case["normalization"],
            )
        force, energy = field_form_factor_force(
            session, field_g, terms, case["natom"], case["volume"],
            normalization=case["normalization"], positions=case["positions"],
        )
    ref_force, ref_energy = reference_gd_force_energy(
        case["positions"], g_full_flat, field_g, terms, case["volume"], case["normalization"]
    )
    assert abs(energy - ref_energy) <= 1e-12 * max(1.0, abs(ref_energy))
    assert np.max(np.abs(force - ref_force)) <= 1e-12 * max(1.0, np.max(np.abs(ref_force)))
