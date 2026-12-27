"""W6-3b（ADR-0085 A3.3 G-A / G-B）MPI 轨 r1/r2 硬门：跨轨对拍、互伴、通信上界与内置缓存零污染。

外层普通 pytest 串行运行（内部自 spawn server / mpirun）；已列入 runner 串行组。
断言：``W``/``Wᵀ`` 与 threads 逐元素 ≤1e-12；``<Wψ, φ>_points == <ψ, W†φ>_G`` ≤1e-12；
域统计槽 2（全网格集合通信字节）恒 0、槽 5/6（窄 halo 平面交换字节）有与点批规模相关的精确上界；
G-B 表与 threads ≤1e-12；G-A 任意点集操作前后内置盒 ``hpsi(strategy='box')`` 逐位不变。
"""

from __future__ import annotations

import contextlib
import os
import shutil
import subprocess
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
pytest.importorskip("msgpack", reason="MPI 轨需要 msgpack codec")
try:
    import adm._core  # noqa: F401
except ImportError:  # pragma: no cover
    pytest.skip("需要 C++ 扩展 adm._core", allow_module_level=True)

from adm.io import read_upf  # noqa: E402
from adm.session import (  # noqa: E402
    Session,
    build_point_stencil,
    init_box_cache,
    init_gplusk_ekin_kb,
    init_vloc_lr_g,
    radial_basis_table,
    set_positions_charges,
    stencil_gather_points,
    stencil_scatter_points,
    wave_rows,
)
from adm.session._staging import calc_vh_vloc_vxc  # noqa: E402
from point_stencil_cases import (  # noqa: E402
    CELL,
    CUTOFF,
    K_CART,
    RADIAL_CUTOFF,
    mixed_points,
    radial_nodes,
    radial_value,
)

SERVER_BIN = Path(
    os.environ.get("ADM_SERVER_BIN", str(REPO_ROOT / "build-server" / "server" / "adm_compute_server"))
)
SERIAL_BIN = Path(
    os.environ.get(
        "ADM_SERVER_BIN_SERIAL", str(REPO_ROOT / "build-server-off" / "server" / "adm_compute_server")
    )
)
UPF_PATH = REPO_ROOT / "tests" / "data" / "Si.pz-n-nc.UPF"
LATTICE = 8.0
BOX_CUTOFF = 1.0
RC = 2.5
ETA = 15.0
SPHERICAL_RADIAL = 6
SPHERICAL_ANGULAR = 7
BOX_POSITIONS = np.array([[4.0, 4.0, 4.0]], dtype=np.float64)
COMPLEX_BYTES = 16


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


def _stats(session: Session, reset: bool = False) -> list[int]:
    from adm.rpc import ops  # noqa: PLC0415

    status, reply = session._impl._open(ops.OP_BOX_DOMAIN_STATS, [int(reset)])
    assert status == 0
    return [int(value) for value in np.asarray(reply[0], dtype=np.int64).reshape(-1)]


def _prepare_box(session: Session, upf: dict) -> None:
    angular = np.array(
        [int(beta["angular_momentum"]) for beta in upf["nonlocal"]["beta"]], dtype=np.int32
    )
    nmesh = int(np.asarray(upf["mesh"]["r"]).size)
    species_index = np.zeros(1, dtype=np.int32)
    session.setup((np.eye(3) * LATTICE).ravel(), BOX_CUTOFF, np.zeros((1, 3)))
    session.allocate_eigensolve(2, 2)
    session.allocate_kb(angular, 1)
    session.allocate_potential()
    session.allocate_rho()
    session.allocate_forces(
        1, [angular], [nmesh], np.array([0], dtype=np.uint8), np.zeros(1, dtype=np.int32), 4.0
    )
    set_positions_charges(session, BOX_POSITIONS, np.array([4.0]))
    init_gplusk_ekin_kb(session, [upf], species_index, BOX_POSITIONS, np.zeros((1, 3)))
    session.allocate_boxes(
        np.array([RC]),
        eta=ETA,
        spherical_radial_order=SPHERICAL_RADIAL,
        spherical_angular_order=SPHERICAL_ANGULAR,
    )
    session.init_box_rank_plan()
    init_box_cache(session, [upf])
    npt = int(session.ngrid_x * session.ngrid_y * session.ngrid_z)
    rho = np.full(npt, 2.0 / float(session.volume))
    calc_vh_vloc_vxc(session, rho, [upf], species_index, BOX_POSITIONS)
    session.potential_grid()
    init_vloc_lr_g(session, "mask")


def _random_wave(session: Session, seed: int, nband: int = 2) -> np.ndarray:
    generator = np.random.default_rng(seed)
    ng = int(wave_rows(session, 0).size)
    values = generator.normal(size=(nband, ng)) + 1j * generator.normal(size=(nband, ng))
    return values / np.linalg.norm(values, axis=1, keepdims=True)


@pytest.mark.parametrize("ranks", [1, 2])
def test_mpi_stencil_matches_threads_and_adjoint(ranks: int) -> None:
    cpu = Session(backend="threads")
    cpu.setup(CELL.ravel(), CUTOFF, K_CART)
    shape = (int(cpu.ngrid_x), int(cpu.ngrid_y), int(cpu.ngrid_z))
    points, _ = mixed_points(shape, seed=8888)
    cpu_descriptor = build_point_stencil(cpu, points)
    psi = _random_wave(cpu, 51)
    phi = np.random.default_rng(52).normal(size=(psi.shape[0], points.shape[0])) + 1j * (
        np.random.default_rng(53).normal(size=(psi.shape[0], points.shape[0]))
    )
    cpu_values = stencil_gather_points(cpu, cpu_descriptor["token"], psi, input_space="g")
    cpu_adjoint = stencil_scatter_points(cpu, cpu_descriptor["token"], phi, output_space="g")
    cpu.close()

    with _mpi_session(ranks) as session:
        session.setup(CELL.ravel(), CUTOFF, K_CART)
        descriptor = build_point_stencil(session, points)
        assert int(descriptor["server_token"]) >= 1
        _stats(session, reset=True)
        values = stencil_gather_points(session, descriptor["token"], psi, input_space="g")
        adjoint = stencil_scatter_points(session, descriptor["token"], phi, output_space="g")
        stats = _stats(session)
        npt = int(np.prod(np.asarray(shape)))
        plane_complex = int(npt // shape[2])
        bound = int(psi.shape[0]) * points.shape[0] * 8 * plane_complex * COMPLEX_BYTES
        assert stats[2] == 0, "G-A 不得发生全网格集合通信"
        assert stats[5] + stats[6] <= bound, (
            f"窄 halo 平面交换字节 {stats[5] + stats[6]} 超出与点批规模相关的上界 {bound}"
        )
    left = np.vdot(values, phi)
    right = np.vdot(psi, adjoint)
    assert abs(left - right) <= 1e-12 * max(1.0, abs(left))
    assert np.max(np.abs(values - cpu_values)) <= 1e-12
    assert np.max(np.abs(adjoint - cpu_adjoint)) <= 1e-12 * max(1.0, np.max(np.abs(cpu_adjoint)))


@pytest.mark.parametrize("ranks", [1, 2])
def test_mpi_radial_basis_matches_threads(ranks: int) -> None:
    nodes = radial_nodes()
    values = radial_value(nodes)
    radii = np.linspace(0.4, 3.3, 13)
    direction = np.random.default_rng(61).normal(size=(radii.size, 3))
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    cpu = Session(backend="threads")
    cpu.setup(CELL.ravel(), CUTOFF, K_CART)
    cpu_tables = [
        radial_basis_table(
            cpu,
            nodes,
            values,
            channel_angular=[0, 1],
            cutoff_radius=RADIAL_CUTOFF,
            quantity=quantity,
            radii=radii,
            unit=direction,
        )
        for quantity in ("values", "gradient")
    ]
    cpu.close()
    with _mpi_session(ranks) as session:
        session.setup(CELL.ravel(), CUTOFF, K_CART)
        tables = [
            radial_basis_table(
                session,
                nodes,
                values,
                channel_angular=[0, 1],
                cutoff_radius=RADIAL_CUTOFF,
                quantity=quantity,
                radii=radii,
                unit=direction,
            )
            for quantity in ("values", "gradient")
        ]
    for produced, reference in zip(tables, cpu_tables):
        scale = max(1.0, float(np.max(np.abs(reference))))
        assert np.max(np.abs(produced - reference)) <= 1e-12 * scale


@pytest.mark.parametrize("ranks", [1, 2])
def test_mpi_generic_stencil_keeps_builtin_box_cache_bitwise(ranks: int) -> None:
    upf = read_upf(UPF_PATH)
    with _mpi_session(ranks) as session:
        _prepare_box(session, upf)
        psi = _random_wave(session, 71)
        before = np.empty_like(psi)
        session.hpsi(0, psi, before, strategy="box", kb_strategy="box_spherical")
        shape = (int(session.ngrid_x), int(session.ngrid_y), int(session.ngrid_z))
        points, _ = mixed_points(shape, seed=4242)
        descriptor = build_point_stencil(session, points)
        values = stencil_gather_points(session, descriptor["token"], psi, input_space="g")
        adjoint = stencil_scatter_points(session, descriptor["token"], values, output_space="g")
        # G-B 表工具同样不得触碰内置盒/球格点驻留槽
        nodes = radial_nodes()
        basis = radial_basis_table(
            session,
            nodes,
            radial_value(nodes),
            channel_angular=[0, 1],
            cutoff_radius=RADIAL_CUTOFF,
            quantity="gradient",
            offsets=points,
        )
        assert basis.shape == (12, points.shape[0])
        after = np.empty_like(psi)
        session.hpsi(0, psi, after, strategy="box", kb_strategy="box_spherical")
        assert adjoint.shape == psi.shape
        assert int(np.count_nonzero(values)) > 0
        assert np.array_equal(before, after), "G-A 通用点集操作污染了内置盒/球格点驻留缓存"
