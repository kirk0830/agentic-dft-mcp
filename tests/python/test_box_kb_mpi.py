"""wave-22/B6a-2：server 侧 kb 两 handler（``box_uniform`` / ``box_spherical``）真 MPI 数值门。

覆盖卡面硬门 1/3 的 MPI 侧：

1. **跨轨数值**：server P=1/2/4 结果 vs threads 串行参考 ≤1e-12（实测 ~6e-16，FFTW vs
   pocketfft 差异）；server P=1/2/4 互等**逐位**（``np.array_equal``）。
2. **多物种 KB 列解码**：2 物种异参（H.LDA.UPF + Si.pz-n-nc.UPF：通道数/l 列表不同，KB 列
   序 l→m→atom→ζ 与盒行序 l→ζ→m 不同）server 数值对照 threads。
3. **s≥2 加密网格（wave-22/B6a-3）**：``box_refine_by_species=[2]`` 走驻留加密网格分布式
   FFT 槽（同一 ``fft_g_to_grid`` 核的第二套 plan/划分/映射）；server P=1/2/4 vs threads s=2
   ≤1e-12，P 间逐位相等（s=1 回归由既有用例覆盖）。

零几何 fetch 计量在 ``test_box_strategies_mpi.py``（P=1/2/4 表达式 act 路径）覆盖。
本模块 spawn 子进程（mpirun/server），已列在 ``tools/run_python_tests.sh`` 串行分组。
"""

from __future__ import annotations

import contextlib
import os
import shutil
import subprocess
from collections.abc import Iterator, Sequence
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
pytest.importorskip("msgpack", reason="MPI 轨需要 msgpack codec（abk-py/mpi 轨）")
try:
    import adm._core  # noqa: F401
except ImportError:  # pragma: no cover - 纯 Python 环境路径
    pytest.skip("需要 C++ 扩展 adm._core", allow_module_level=True)

from adm.io import read_upf  # noqa: E402
from adm.session import Session, init_gplusk_ekin_kb, set_positions_charges  # noqa: E402
from adm.session._reference import _angular_by_species, _flat_angular  # noqa: E402
from adm.session._staging import _species_mapping  # noqa: E402

LATTICE = 8.0
CUTOFF = 1.0
RC = 2.5
SPHERICAL_RADIAL = 12
SPHERICAL_ANGULAR = 17
POSITIONS = np.array([[3.5, 3.9, 4.0], [4.6, 4.4, 4.5]])
UPF_PATH = REPO_ROOT / "tests" / "data" / "Si.pz-n-nc.UPF"
MULTI_BAGS = (
    REPO_ROOT / "tests" / "data" / "H.LDA.UPF",
    REPO_ROOT / "tests" / "data" / "Si.pz-n-nc.UPF",
)
#: 实测 ~6e-16（FFTW vs numpy pocketfft）；门按卡面 ≤1e-12 钉死。
CROSS_REL_TOL = 1e-12
SERVER_BIN = Path(
    os.environ.get("ADM_SERVER_BIN", str(REPO_ROOT / "build-server" / "server" / "adm_compute_server"))
)
SERIAL_BIN = Path(
    os.environ.get(
        "ADM_SERVER_BIN_SERIAL", str(REPO_ROOT / "build-server-off" / "server" / "adm_compute_server")
    )
)


def _server_problem(ranks: int) -> str | None:
    binary = SERVER_BIN if ranks > 1 else (SERIAL_BIN if SERIAL_BIN.exists() else SERVER_BIN)
    if not binary.exists():
        return f"缺 server 二进制 {binary}"
    listing = subprocess.run(["ldd", str(binary)], capture_output=True, text=True, check=False)
    if "not found" in listing.stdout:
        return "server 动态库不可解析（须运行在依赖环境/runner 下）"
    if ranks > 1 and shutil.which("mpirun") is None:
        return "ranks>1 需要 PATH 上的 mpirun"
    return None


def _server_binary(ranks: int) -> str:
    if ranks > 1 or not SERIAL_BIN.exists():
        return str(SERVER_BIN)
    return str(SERIAL_BIN)


@contextlib.contextmanager
def _mpi_session(ranks: int) -> Iterator[Session]:
    problem = _server_problem(ranks)
    if problem is not None:
        pytest.skip(problem)
    session = Session(backend="mpi", n_ranks=ranks, server_binary=_server_binary(ranks))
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


@contextlib.contextmanager
def _threads_session() -> Iterator[Session]:
    session = Session(backend="threads")
    try:
        yield session
    finally:
        session.close()


def _setup(
    session: Session,
    bags: Sequence[dict],
    positions: np.ndarray,
    species_index: np.ndarray,
    rc_by_species: np.ndarray,
    box_refine: np.ndarray | None = None,
) -> None:
    """setup 链到盒→rank 计划 + S1/S2 盒缓存（kb 两 handler 的就绪前提）。"""
    angular = _angular_by_species(bags)
    session.setup((np.eye(3) * LATTICE).ravel(), CUTOFF, np.zeros((1, 3)))
    session.allocate_eigensolve(2, 2)
    session.allocate_kb(_flat_angular(_species_mapping(bags, species_index)), 1)
    session.allocate_forces(
        positions.shape[0],
        angular,
        [int(np.asarray(bag["mesh"]["r"]).size) for bag in bags],
        np.array([bag["nlcc"] is not None for bag in bags], dtype=np.uint8),
        species_index,
        4.0,
    )
    init_gplusk_ekin_kb(session, list(bags), species_index, positions, np.zeros((1, 3)))
    charges = np.array(
        [float(bags[int(kappa)]["header"]["z_valence"]) for kappa in species_index]
    )
    set_positions_charges(session, positions, charges)
    session.allocate_boxes(
        rc_by_species,
        eta=15.0,
        spherical_radial_order=SPHERICAL_RADIAL,
        spherical_angular_order=SPHERICAL_ANGULAR,
        box_refine_by_species=box_refine,
    )
    session.init_box_rank_plan()
    session.init_box_cache(list(bags))


def _only_kb_box(session: Session, strategy: str) -> None:
    session.edit_operator_expression("reset")
    for name in ("kinetic", "vloc", "vh", "vxc"):
        session.edit_operator_expression("remove", name=name)
    session.edit_operator_expression("add", name="kb_box", kind="kb", strategy=strategy)
    session.edit_operator_expression("remove", name="kb")


def _act(session: Session, psi: np.ndarray) -> np.ndarray:
    out = np.zeros_like(psi)
    session.hpsi(0, psi, out)
    return out


def _psi(rows: int) -> np.ndarray:
    generator = np.random.default_rng(7)
    values = generator.normal(size=(2, rows)) + 1j * generator.normal(size=(2, rows))
    return values / np.linalg.norm(values, axis=1, keepdims=True)


def _single_setup(session: Session, upf: dict, refine: int | None = None) -> None:
    box_refine = None if refine is None else np.array([refine], dtype=np.int64)
    _setup(
        session,
        [upf],
        POSITIONS[:1],
        np.zeros(1, dtype=np.int32),
        np.array([RC]),
        box_refine=box_refine,
    )


def _threads_result(
    upf_or_bags: object, psi: np.ndarray, strategy: str, refine: int | None = None
) -> np.ndarray:
    with _threads_session() as session:
        if isinstance(upf_or_bags, list):
            _setup(
                session,
                upf_or_bags,
                POSITIONS,
                np.array([0, 1], dtype=np.int32),
                np.array([RC, RC]),
                box_refine=None if refine is None else np.full(2, refine, dtype=np.int64),
            )
        else:
            _single_setup(session, upf_or_bags, refine)  # type: ignore[arg-type]
        _only_kb_box(session, strategy)
        return _act(session, psi)


@pytest.mark.parametrize("strategy", ["box_uniform", "box_spherical"])
@pytest.mark.parametrize("ranks", [1, 2, 4])
def test_mpi_kb_box_matches_threads_and_ranks_bitwise(ranks: int, strategy: str) -> None:
    """server P=1/2/4 vs threads ≤1e-12；P 间逐位相等；零 fetch（RPC 计数另行覆盖）。"""
    upf = read_upf(UPF_PATH)
    rows = 27
    psi = _psi(rows)
    reference = _threads_result(upf, psi, strategy)
    with _mpi_session(ranks) as session:
        _single_setup(session, upf)
        assert int(session.wave_count(0)) == rows
        _only_kb_box(session, strategy)
        outcome = _act(session, psi)
    diff = float(np.linalg.norm(outcome - reference)) / float(np.linalg.norm(reference))
    assert diff <= CROSS_REL_TOL, (strategy, ranks, diff)
    assert float(np.max(np.abs(outcome - reference))) <= CROSS_REL_TOL
    if ranks != 1:
        with _mpi_session(1) as serial_session:
            _single_setup(serial_session, upf)
            _only_kb_box(serial_session, strategy)
            serial = _act(serial_session, psi)
        assert np.array_equal(outcome, serial), (strategy, ranks)


@pytest.mark.parametrize("strategy", ["box_uniform", "box_spherical"])
@pytest.mark.parametrize("ranks", [1, 2])
def test_mpi_kb_box_multispecies_matches_threads(ranks: int, strategy: str) -> None:
    """2 物种异参（H l=[0,0,1] + Si l=[0,1]）KB 列解码/盒求积数值对照 threads。"""
    bags = [read_upf(path) for path in MULTI_BAGS]
    psi = _psi(27)
    reference = _threads_result(bags, psi, strategy)
    with _mpi_session(ranks) as session:
        _setup(
            session,
            bags,
            POSITIONS,
            np.array([0, 1], dtype=np.int32),
            np.array([RC, RC]),
        )
        assert int(session.kb_rank) == 9
        _only_kb_box(session, strategy)
        outcome = _act(session, psi)
    diff = float(np.linalg.norm(outcome - reference)) / float(np.linalg.norm(reference))
    assert diff <= CROSS_REL_TOL, (strategy, ranks, diff)
    assert float(np.max(np.abs(outcome - reference))) <= CROSS_REL_TOL


@pytest.mark.parametrize("strategy", ["box_uniform", "box_spherical"])
@pytest.mark.parametrize("ranks", [1, 2, 4])
def test_mpi_kb_box_refine_s2_matches_threads_and_ranks_bitwise(
    ranks: int, strategy: str
) -> None:
    """s=2 加密网格：server P=1/2/4 vs threads s=2（U2 零填充）≤1e-12；P 间逐位相等。"""
    upf = read_upf(UPF_PATH)
    table_rows = 27
    psi = _psi(table_rows)
    reference = _threads_result(upf, psi, strategy, refine=2)
    with _mpi_session(ranks) as session:
        _single_setup(session, upf, refine=2)
        assert int(session.wave_count(0)) == table_rows
        descriptor = session.box_cache_descriptor()
        assert descriptor["refined_fft_refine"] == 2
        assert descriptor["refined_fft_grid_npt"] == descriptor["stencil_grid_npt"]
        assert descriptor["refined_fft_bytes"] == 16 * descriptor["stencil_grid_npt"]
        _only_kb_box(session, strategy)
        outcome = _act(session, psi)
    diff = float(np.linalg.norm(outcome - reference)) / float(np.linalg.norm(reference))
    assert diff <= CROSS_REL_TOL, (strategy, ranks, diff)
    assert float(np.max(np.abs(outcome - reference))) <= CROSS_REL_TOL
    if ranks != 1:
        with _mpi_session(1) as serial_session:
            _single_setup(serial_session, upf, refine=2)
            _only_kb_box(serial_session, strategy)
            serial = _act(serial_session, psi)
        assert np.array_equal(outcome, serial), (strategy, ranks)


@pytest.mark.parametrize("strategy", ["box_uniform", "box_spherical"])
@pytest.mark.parametrize("ranks", [1, 2])
@pytest.mark.parametrize("case", ["single_s1", "multi_s1", "single_s2", "multi_s2"])
def test_mpi_kb_box_same_ranks_repeat_bitwise(ranks: int, strategy: str, case: str) -> None:
    """同 P 同配置重复逐位可复现（同会话两 act + 独立会话重建；单/多物种 × s=1/2）。"""
    single = case.startswith("single")
    if single:
        bags = [read_upf(UPF_PATH)]
        positions = POSITIONS[:1]
        species_index = np.zeros(1, dtype=np.int32)
        rc_by_species = np.array([RC])
        refine: int | None = 2 if case.endswith("s2") else None
        box_refine = None if refine is None else np.full(1, refine, dtype=np.int64)
    else:
        bags = [read_upf(path) for path in MULTI_BAGS]
        positions = POSITIONS
        species_index = np.array([0, 1], dtype=np.int32)
        rc_by_species = np.array([RC, RC])
        refine = 2 if case.endswith("s2") else None
        box_refine = None if refine is None else np.full(2, refine, dtype=np.int64)
    psi = _psi(27)

    def run() -> np.ndarray:
        with _mpi_session(ranks) as session:
            _setup(
                session,
                bags,
                positions,
                species_index,
                rc_by_species,
                box_refine=box_refine,
            )
            _only_kb_box(session, strategy)
            first = _act(session, psi)
            second = _act(session, psi)
            assert np.array_equal(first, second), (strategy, ranks, case, "同会话重复")
            return first

    assert np.array_equal(run(), run()), (strategy, ranks, case)
