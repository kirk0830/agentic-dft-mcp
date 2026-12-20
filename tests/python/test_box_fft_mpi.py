"""wave-22/B3：盒局域 FFT / NUFFT 真 MPI 轨 + OMP 逐位一致 + wire 契约（spawn 串行分组）。

覆盖：
1. 真 mpirun -n 1/2/4 跑 ``build-mpi/tests/box_fft_test`` / ``box_spectral_test``：每 rank
   用例通过；摘要行逐 rank 互等且与串行构建（build-mpiOFF）逐位一致（本地核各 rank 独立调用）。
2. OMP_NUM_THREADS=1/2/4 跑串行 C++ 测试二进制 + Python 绑定子进程：摘要逐位一致。
3. MPI session 三轨同形：``init_box_fft`` / ``init_box_spectral`` 经
   ``OP_PREPARE_BOX_FFT`` 0x0135 / ``OP_PREPARE_BOX_SPECTRAL`` 0x0136 驻留侧构建；描述符与
   串行参考逐标量一致（shapes / padded shapes / 计数 / kernel_width）；ready 位；同值重
   prepare/重复 act 不重建 + RPC 计量；几何改写守卫显式 RuntimeError；clean 作废；MPI 轨
   act 原语显式指路 B6（本卡只建本地核与 prepare 驻留）。
4. wire 契约：op 号 0x0135/0x0136、READY 位 1<<14/1<<15、schema、VERSION 仍 3。

本模块 spawn 子进程（mpirun / Python OMP 子进程），已列在 ``tools/run_python_tests.sh`` 的
串行分组。
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
pytest.importorskip("msgpack", reason="MPI 骨架需要 msgpack codec（abk-py/mpi 轨）")
try:
    import adm._core  # noqa: F401
except ImportError:  # pragma: no cover - 纯 Python 环境路径
    pytest.skip("需要 C++ 扩展 adm._core", allow_module_level=True)

from adm.rpc import ops  # noqa: E402
from adm.session import (  # noqa: E402
    Session,
    init_box_fft,
    init_box_spectral,
    set_positions_charges,
)
from adm.session._box_fft import require_box_fft  # noqa: E402
from adm.session._box_spectral import require_box_spectral  # noqa: E402

LATTICE = 8.0
CUTOFF = 1.0
RC = 2.5
POSITIONS = np.array([[3.5, 3.9, 4.0], [4.6, 4.4, 4.5]])

DEPS_ROOT = os.environ.get("ADM_DEPS_ROOT") or str(
    Path.home() / "data" / "micromamba" / "envs" / "adm-deps"
)
MPI_FFT_BIN = Path(
    os.environ.get("ADM_BOX_FFT_MPI_BIN", str(REPO_ROOT / "build-mpi" / "tests" / "box_fft_test"))
)
MPI_SPECTRAL_BIN = Path(
    os.environ.get(
        "ADM_BOX_SPECTRAL_MPI_BIN", str(REPO_ROOT / "build-mpi" / "tests" / "box_spectral_test")
    )
)
SERIAL_FFT_BIN = Path(
    os.environ.get(
        "ADM_BOX_FFT_SERIAL_BIN", str(REPO_ROOT / "build-mpiOFF" / "tests" / "box_fft_test")
    )
)
SERIAL_SPECTRAL_BIN = Path(
    os.environ.get(
        "ADM_BOX_SPECTRAL_SERIAL_BIN",
        str(REPO_ROOT / "build-mpiOFF" / "tests" / "box_spectral_test"),
    )
)
SERVER_BIN = Path(
    os.environ.get(
        "ADM_SERVER_BIN", str(REPO_ROOT / "build-server" / "server" / "adm_compute_server")
    )
)
SERIAL_BIN = Path(
    os.environ.get(
        "ADM_SERVER_BIN_SERIAL",
        str(REPO_ROOT / "build-server-off" / "server" / "adm_compute_server"),
    )
)


def _mpi_launcher() -> str | None:
    candidate = Path(DEPS_ROOT) / "bin" / "mpirun"
    if candidate.exists():
        return str(candidate)
    return shutil.which("mpirun") or shutil.which("mpiexec")


def _mpi_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ)
    lib_dir = Path(DEPS_ROOT) / "lib"
    if lib_dir.is_dir():
        current = env.get("LD_LIBRARY_PATH", "")
        if str(lib_dir) not in current.split(os.pathsep):
            env["LD_LIBRARY_PATH"] = f"{lib_dir}{os.pathsep}{current}" if current else str(lib_dir)
        env.setdefault("OPAL_PREFIX", DEPS_ROOT)
    bin_dir = Path(DEPS_ROOT) / "bin"
    if bin_dir.is_dir():
        env["PATH"] = f"{bin_dir}{os.pathsep}{env.get('PATH', '')}"
    env.setdefault("OMPI_MCA_mca_base_component_show_load_errors", "0")
    if extra:
        env.update(extra)
    return env


def _python_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ)
    python_path = str(REPO_ROOT / "python")
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{python_path}{os.pathsep}{existing}" if existing else python_path
    if extra:
        env.update(extra)
    return env


def _parse_digests(output: str, pattern: re.Pattern[str], groups: tuple[str, ...]) -> list[dict]:
    rows = []
    for match in pattern.finditer(output):
        rows.append({"rank": int(match.group(1)), **{g: match.group(i + 2) for i, g in enumerate(groups)}})
    return rows


FFT_DIGEST = re.compile(r"^BOX_FFT_DIGEST rank=(\d+) digest=([0-9a-f]{16})$", re.M)
SPECTRAL_DIGEST = re.compile(
    r"^BOX_SPECTRAL_DIGEST rank=(\d+) spread=([0-9a-f]{16}) gather=([0-9a-f]{16})$", re.M
)


def _run_serial(binary: Path, omp_threads: int) -> str:
    completed = subprocess.run(
        [str(binary)],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
        cwd=REPO_ROOT,
        env=_mpi_env({"OMP_NUM_THREADS": str(omp_threads)}),
    )
    output = completed.stdout + completed.stderr
    assert completed.returncode == 0 and "[  FAILED  ]" not in output, output
    return output


def _run_mpi(launcher: str, binary: Path, ranks: int, omp_threads: int = 1) -> str:
    completed = subprocess.run(
        [launcher, "-n", str(ranks), str(binary)],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
        cwd=REPO_ROOT,
        env=_mpi_env({"OMP_NUM_THREADS": str(omp_threads)}),
    )
    output = completed.stdout + completed.stderr
    assert completed.returncode == 0 and "[  FAILED  ]" not in output, output
    return output


@pytest.mark.skipif(
    _mpi_launcher() is None
    or not (MPI_FFT_BIN.exists() and MPI_SPECTRAL_BIN.exists() and SERIAL_FFT_BIN.exists()),
    reason="缺 MPI 启动器或 build-mpi/build-mpiOFF 的 box_fft_test/box_spectral_test",
)
@pytest.mark.parametrize("ranks", [1, 2, 4])
def test_mpi_box_fft_and_spectral_digests_match_serial_bitwise(ranks: int) -> None:
    """真 mpirun -n 1/2/4：每 rank 本地调用摘要互等且与串行参考逐位一致。"""
    launcher = _mpi_launcher()
    assert launcher is not None
    serial_fft = _parse_digests(_run_serial(SERIAL_FFT_BIN, 1), FFT_DIGEST, ("digest",))
    assert len(serial_fft) == 1
    mpi_fft = _parse_digests(_run_mpi(launcher, MPI_FFT_BIN, ranks), FFT_DIGEST, ("digest",))
    assert len(mpi_fft) == ranks
    assert {row["digest"] for row in mpi_fft} == {serial_fft[0]["digest"]}
    assert sorted(row["rank"] for row in mpi_fft) == list(range(ranks))

    if SERIAL_SPECTRAL_BIN.exists():
        serial_spec = _parse_digests(
            _run_serial(SERIAL_SPECTRAL_BIN, 1), SPECTRAL_DIGEST, ("spread", "gather")
        )
        assert len(serial_spec) == 1
        mpi_spec = _parse_digests(
            _run_mpi(launcher, MPI_SPECTRAL_BIN, ranks), SPECTRAL_DIGEST, ("spread", "gather")
        )
        assert len(mpi_spec) == ranks
        assert {(row["spread"], row["gather"]) for row in mpi_spec} == {
            (serial_spec[0]["spread"], serial_spec[0]["gather"])
        }


@pytest.mark.skipif(
    not (SERIAL_FFT_BIN.exists() and SERIAL_SPECTRAL_BIN.exists()),
    reason="缺 build-mpiOFF 的 box_fft_test/box_spectral_test",
)
def test_cpp_omp_thread_counts_bitwise_invariant() -> None:
    """OMP_NUM_THREADS=1/2/4 跑 C++ 测试二进制：摘要逐位一致。"""
    fft_digests = set()
    spectral_digests = set()
    for threads in (1, 2, 4):
        fft_rows = _parse_digests(_run_serial(SERIAL_FFT_BIN, threads), FFT_DIGEST, ("digest",))
        spectral_rows = _parse_digests(
            _run_serial(SERIAL_SPECTRAL_BIN, threads), SPECTRAL_DIGEST, ("spread", "gather")
        )
        assert len(fft_rows) == 1 and len(spectral_rows) == 1
        fft_digests.add(fft_rows[0]["digest"])
        spectral_digests.add((spectral_rows[0]["spread"], spectral_rows[0]["gather"]))
    assert len(fft_digests) == 1
    assert len(spectral_digests) == 1


_OMP_BINDING_SCRIPT = r"""
import json
import numpy as np
import adm

shapes = [(5, 6, 7), (6, 4, 5)]
origin, spacing, shape, offsets = [], [], [], [0]
for box, dims in enumerate(shapes):
    origin += [0.11 + 0.07 * box, -0.23 + 0.03 * box, 0.37 - 0.05 * box]
    spacing += [0.35, 0.33, 0.41]
    shape += list(dims)
    offsets.append(offsets[-1] + int(np.prod(dims)))
origin = np.asarray(origin, np.float64)
spacing = np.asarray(spacing, np.float64)
shape = np.asarray(shape, np.float64)
offsets = np.asarray(offsets, np.int64)
total = int(offsets[-1])
rng = np.random.default_rng(123)
values = rng.normal(size=(2, total)) + 1j * rng.normal(size=(2, total))

comm = adm.parallel.CommunicationDomain()
fft = adm.pw.BoxFft(comm)
fft.prepare(origin, spacing, shape, offsets)
coeff = adm.pw.fft_boxes_to_g(fft, origin, spacing, shape, offsets, values, 2)
restored = adm.pw.fft_g_to_boxes(fft, origin, spacing, shape, offsets, coeff, 2)

ng = 24
g_vectors = rng.uniform(-1, 1, size=(ng, 3)) * (0.9 * np.pi / 0.33)
c = rng.normal(size=(2, ng)) + 1j * rng.normal(size=(2, ng))
spectral = adm.pw.BoxSpectral(comm)
spectral.prepare(origin, spacing, shape, offsets, 8)
spread = adm.pw.spread_g_to_boxes(spectral, origin, spacing, shape, offsets, c, 2, ng, g_vectors)
gathered = adm.pw.gather_boxes_to_g(
    spectral, origin, spacing, shape, offsets, spread, 2, ng, g_vectors
)
print(json.dumps({
    "fft": coeff.tobytes().hex() + restored.tobytes().hex(),
    "spectral": spread.tobytes().hex() + gathered.tobytes().hex(),
}))
"""


def test_python_binding_omp_thread_counts_bitwise_invariant() -> None:
    """OMP_NUM_THREADS=1/2/4 跑绑定子进程：BoxFft / BoxSpectral 结果逐位一致。"""
    digests = {}
    for threads in (1, 2, 4):
        completed = subprocess.run(
            [sys.executable, "-c", _OMP_BINDING_SCRIPT],
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
            cwd=REPO_ROOT,
            env=_python_env(
                {
                    "OMP_NUM_THREADS": str(threads),
                    "OPENBLAS_NUM_THREADS": str(threads),
                    "MKL_NUM_THREADS": str(threads),
                }
            ),
        )
        assert completed.returncode == 0, completed.stdout + completed.stderr
        digests[threads] = json.loads(completed.stdout.strip().splitlines()[-1])
    assert digests[1] == digests[2] == digests[4]


# --------------------------------------------------------------------------- MPI session 三轨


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


def _prepare_boxes(session: Session) -> None:
    session.setup((np.eye(3) * LATTICE).ravel(), CUTOFF, np.zeros((1, 3)))
    session.allocate_eigensolve(2, 2)
    session.allocate_kb(np.array([0], dtype=np.int32), 2)
    angular = np.array([0], dtype=np.int32)
    session.allocate_forces(
        2,
        [angular],
        [4],
        np.array([0], dtype=np.uint8),
        np.array([0, 0], dtype=np.int32),
        4.0,
    )
    set_positions_charges(session, POSITIONS.copy(), np.array([4.0, 4.0]))
    session.allocate_boxes(np.array([RC]), eta=15.0)


def _rpc_counts(session: Session) -> dict[str, int]:
    return {str(item["op"]): int(item["calls"]) for item in session._impl.rpc_view()["by_op"]}


def _threads_reference() -> dict[str, object]:
    """串行 threads 参考（描述符标量；不做 bytes 跨轨比较，worker 副本随 env 变）。"""
    session = Session()
    try:
        _prepare_boxes(session)
        init_box_fft(session)
        init_box_spectral(session, 8)
        boxes = session.boxes_descriptor()
        fft_descriptor = session.box_fft_descriptor()
        spectral_descriptor = session.box_spectral_descriptor()
        return {
            "nbox": int(boxes["nbox"]),
            "shapes": [list(row) for row in boxes["grid_shape"]],
            "fft_build_count": int(fft_descriptor["plan_build_count"]),
            "spectral_build_count": int(spectral_descriptor["window_build_count"]),
            "kernel_width": int(spectral_descriptor["kernel_width"]),
            "padded_shapes": [list(row) for row in spectral_descriptor["padded_shapes"]],
        }
    finally:
        session.close()


@pytest.mark.parametrize("ranks", [1, 2, 4])
def test_mpi_box_fft_spectral_prepare_descriptors_and_metering(ranks: int) -> None:
    reference = _threads_reference()
    with _mpi_session(ranks) as session:
        _prepare_boxes(session)
        with pytest.raises(RuntimeError, match="init_box_fft"):
            session.box_fft_descriptor()
        init_box_fft(session)
        assert session.box_fft_ready is True
        assert session._impl._metadata().box_fft_ready is True
        fft_descriptor = session.box_fft_descriptor()
        assert fft_descriptor["nbox"] == reference["nbox"] == 2
        assert fft_descriptor["shapes"] == reference["shapes"]
        assert fft_descriptor["plan_build_count"] == reference["fft_build_count"] == 2
        assert fft_descriptor["plan_bytes"] > 0
        baseline = _rpc_counts(session)
        assert baseline.get("prepare_box_fft", 0) == 1
        for _ in range(3):
            require_box_fft(session)
            session.box_fft_descriptor()
        after = _rpc_counts(session)
        assert after.get("prepare_box_fft", 0) == 1
        # 同值重 prepare：RPC 往返不构成重建，驻留计数器不变（禁重建硬门）。
        for _ in range(3):
            init_box_fft(session)
        assert session.box_fft_descriptor()["plan_build_count"] == 2

        with pytest.raises(RuntimeError, match="init_box_spectral"):
            session.box_spectral_descriptor()
        init_box_spectral(session, 8)
        assert session.box_spectral_ready is True
        assert session._impl._metadata().box_spectral_ready is True
        spectral_descriptor = session.box_spectral_descriptor()
        assert spectral_descriptor["nbox"] == 2
        assert spectral_descriptor["kernel_width"] == reference["kernel_width"] == 8
        assert spectral_descriptor["window_build_count"] == reference["spectral_build_count"] == 1
        assert spectral_descriptor["padded_shapes"] == reference["padded_shapes"]
        assert spectral_descriptor["window_bytes"] > 0
        assert spectral_descriptor["plan_bytes"] > 0
        baseline_spec = _rpc_counts(session)
        assert baseline_spec.get("prepare_box_spectral", 0) == 1
        for _ in range(3):
            require_box_spectral(session)
            session.box_spectral_descriptor()
        after_spec = _rpc_counts(session)
        assert after_spec.get("prepare_box_spectral", 0) == 1
        for _ in range(3):
            init_box_spectral(session, 8)
        assert session.box_spectral_descriptor()["window_build_count"] == 1
        # 宽度变更 ⇒ 重建。
        init_box_spectral(session, 12)
        assert session.box_spectral_descriptor()["window_build_count"] == 2
        padded = np.asarray(session.box_spectral_descriptor()["padded_shapes"], dtype=np.int64)
        shapes = np.asarray(reference["shapes"], dtype=np.int64)
        assert np.array_equal(padded, np.maximum(2 * shapes, 24))
        # MPI 轨 act 原语显式指路 B6（本地核与 prepare 驻留已建）。
        probe = np.zeros((1, 1), np.complex128)
        with pytest.raises(NotImplementedError, match="B6"):
            session.box_fft_to_g(probe, 1)
        with pytest.raises(NotImplementedError, match="B6"):
            session.box_fft_g_to_boxes(probe, 1)
        with pytest.raises(NotImplementedError, match="B6"):
            session.spread_g_to_boxes(np.zeros((1, 1), np.complex128), 1, 1, np.zeros((1, 3)))
        with pytest.raises(NotImplementedError, match="B6"):
            session.gather_boxes_to_g(probe, 1, 1, np.zeros((1, 3)))


@pytest.mark.parametrize("ranks", [1, 2, 4])
def test_mpi_box_fft_spectral_guards_geometry_mutation_and_clean(ranks: int) -> None:
    with _mpi_session(ranks) as session:
        _prepare_boxes(session)
        init_box_fft(session)
        init_box_spectral(session, 8)
        original = np.asarray(session.box_grid_origin(), dtype=np.float64)
        # wave-23/C2（F3c）：BoxFft plan 键 = 盒格点**尺寸**（origin 不入键）⇒ 纯平移不失效、
        # 不重建；BoxSpectral 的真实输入含 origin（shifted_origin 参与 act 相位）⇒ 显式拒绝。
        session.push_box_grid_origin(original + 0.1)
        require_box_fft(session)
        init_box_fft(session)
        assert session.box_fft_descriptor()["plan_build_count"] == 2  # 未重建（键同）
        with pytest.raises(RuntimeError, match="init_box_spectral"):
            session.box_spectral_descriptor()
        init_box_spectral(session, 8)
        assert session.box_spectral_descriptor()["window_build_count"] == 2
        # 同值写回不重建。
        session.push_box_grid_origin(np.asarray(session.box_grid_origin()))
        require_box_fft(session)
        require_box_spectral(session)
        init_box_fft(session)
        init_box_spectral(session, 8)
        assert session.box_fft_descriptor()["plan_build_count"] == 2
        assert session.box_spectral_descriptor()["window_build_count"] == 2
        session.clean()
        assert session.box_fft_ready is False
        assert session.box_spectral_ready is False
        with pytest.raises(RuntimeError, match="allocate_boxes"):
            session.box_fft_descriptor()
        with pytest.raises(RuntimeError, match="allocate_boxes"):
            session.box_spectral_descriptor()


def test_mpi_box_fft_spectral_wire_constants_and_schemas() -> None:
    """wave-22/B3 wire 契约：op/ready 纯追加 + schema + 不 bump VERSION。"""
    assert ops.OP_PREPARE_BOX_FFT == 0x0135
    assert ops.OP_PREPARE_BOX_SPECTRAL == 0x0136
    assert ops.READY_BOX_FFT == 1 << 14
    assert ops.READY_BOX_SPECTRAL == 1 << 15
    assert ops.VERSION == 3
    assert ops.REQUEST_SCHEMA[ops.OP_PREPARE_BOX_FFT] == (ops.U64,)
    assert ops.REPLY_SCHEMA[ops.OP_PREPARE_BOX_FFT] == (ops.U64, ops.U64)
    assert ops.REQUEST_SCHEMA[ops.OP_PREPARE_BOX_SPECTRAL] == (ops.U32, ops.U64)
    assert ops.REPLY_SCHEMA[ops.OP_PREPARE_BOX_SPECTRAL] == (
        ops.U64,
        ops.U64,
        ops.U64,
        ops.ARRAY,
    )
