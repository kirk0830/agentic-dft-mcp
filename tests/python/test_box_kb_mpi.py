"""wave-39/W1-B3：MPI server 轨配对 ``Q†DQ`` 厄米 KB 盒算符数值门。

覆盖卡面硬门 1/2：
1. ``box_uniform`` / ``box_spherical`` × ranks ∈ {1, 2}：Hermiticity ≤1e-12（G 行内积），
   输出形状/有限/非零；
2. threads↔MPI 跨轨对拍（同 UPF、同盒参数）：相对差 ≤1e-10；
3. s=2 加密网格同样对拍（走驻留 refined FFT 槽）。

本模块外层普通 pytest 串行运行，内部 ``_mpi_session`` 自己 spawn server/mpirun；
已列在 ``tools/run_python_tests.sh`` 串行分组。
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
pytest.importorskip("msgpack", reason="MPI 轨需要 msgpack codec（abk-py/mpi 轨）")
try:
    import adm._core  # noqa: F401
except ImportError:  # pragma: no cover - 纯 Python 环境路径
    pytest.skip("需要 C++ 扩展 adm._core", allow_module_level=True)

from adm.io import read_upf  # noqa: E402
from adm.session import Session, init_gplusk_ekin_kb, set_positions_charges  # noqa: E402

LATTICE = 8.0
CUTOFF = 1.0
RC = 2.5
SPHERICAL_RADIAL = 6
SPHERICAL_ANGULAR = 7
POSITIONS = np.array([[4.0, 4.0, 4.0]], dtype=np.float64)
UPF_PATH = REPO_ROOT / "tests" / "data" / "Si.pz-n-nc.UPF"
SERVER_BIN = Path(
    os.environ.get("ADM_SERVER_BIN", str(REPO_ROOT / "build-server" / "server" / "adm_compute_server"))
)
SERIAL_BIN = Path(
    os.environ.get(
        "ADM_SERVER_BIN_SERIAL", str(REPO_ROOT / "build-server-off" / "server" / "adm_compute_server")
    )
)
HERM_TOL = 1e-12
CROSS_TRACK_TOL = 1e-10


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


def _setup(session: Session, upf: dict, refine: int | None = None) -> None:
    """setup 链到盒→rank 计划 + S1/S2 盒缓存（kb 两 handler 的就绪前提）。"""
    angular = np.array([0, 1], dtype=np.int32)
    mesh_size = int(np.asarray(upf["mesh"]["r"]).size)
    declarations: dict[str, object] = {}
    if refine is not None:
        declarations["box_refine_by_species"] = np.full(1, int(refine), dtype=np.int64)
    session.setup((np.eye(3) * LATTICE).ravel(), CUTOFF, np.zeros((1, 3)))
    session.allocate_eigensolve(2, 2)
    session.allocate_kb(angular, 1)
    session.allocate_forces(
        1, [angular], [mesh_size], np.array([0], dtype=np.uint8), np.zeros(1, dtype=np.int32), 4.0
    )
    init_gplusk_ekin_kb(session, [upf], np.zeros(1, dtype=np.int32), POSITIONS, np.zeros((1, 3)))
    set_positions_charges(session, POSITIONS, np.array([4.0]))
    session.allocate_boxes(
        np.array([RC]),
        eta=15.0,
        spherical_radial_order=SPHERICAL_RADIAL,
        spherical_angular_order=SPHERICAL_ANGULAR,
        **declarations,
    )
    session.init_box_rank_plan()
    session.init_box_cache([upf])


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


def _wave(rng_seed: int, rows: int) -> np.ndarray:
    generator = np.random.default_rng(rng_seed)
    values = generator.normal(size=(2, rows)) + 1j * generator.normal(size=(2, rows))
    return values / np.linalg.norm(values, axis=1, keepdims=True)


def _hermiticity(phi: np.ndarray, psi: np.ndarray, out_phi: np.ndarray, out_psi: np.ndarray) -> float:
    inner = np.vdot(phi, out_psi)
    return float(abs(inner - np.vdot(psi, out_phi).conjugate()) / max(1.0, abs(inner)))


def _threads_result(upf: dict, psi: np.ndarray, strategy: str, refine: int | None) -> np.ndarray:
    with _threads_session() as session:
        _setup(session, upf, refine)
        _only_kb_box(session, strategy)
        return _act(session, psi)


@pytest.mark.parametrize("strategy", ["box_uniform", "box_spherical"])
@pytest.mark.parametrize("ranks", [1, 2])
@pytest.mark.parametrize("refine", [1, 2])
def test_mpi_kb_box_q_dagger_d_q_hermiticity_and_threads(ranks: int, strategy: str, refine: int) -> None:
    """MPI Q†DQ 结果与 Hermiticity（≤1e-12），threads↔MPI 跨轨相对差 ≤1e-10。"""
    upf = read_upf(UPF_PATH)
    with _mpi_session(ranks) as session:
        _setup(session, upf, refine)
        rows = int(session.wave_count(0))
        seed = 20261226 + ranks * 10 + refine * 100 + (0 if strategy == "box_uniform" else 1)
        phi = _wave(seed, rows)
        psi = _wave(seed + 1, rows)
        _only_kb_box(session, strategy)
        out_phi = _act(session, phi)
        out_psi = _act(session, psi)
        assert out_psi.shape == psi.shape and np.all(np.isfinite(out_psi))
        assert float(np.linalg.norm(out_psi)) > 0.0
        herm = _hermiticity(phi, psi, out_phi, out_psi)
        assert herm <= HERM_TOL, f"MPI Hermiticity {herm} > {HERM_TOL}"
        reference = _threads_result(upf, psi, strategy, refine)
        assert reference.shape == out_psi.shape
        rel = float(np.linalg.norm(out_psi - reference) / np.linalg.norm(reference))
        assert rel <= CROSS_TRACK_TOL, f"threads↔MPI 相对差 {rel} > {CROSS_TRACK_TOL}（{strategy}, P={ranks}, s={refine}）"
