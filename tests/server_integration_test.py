"""Stage M compute server 集成测试（M2b 卡：SPMD service loop / socket / 控制+生命周期 op）。

覆盖控制面与生命周期面端到端：HELLO 握手、PING/PONG token、INIT/SETUP/PREPARE_*/CLEAN、
SHUTDOWN 干净退出 0、kill-client → EOF → ABORT 全 rank 非零退出（无 worker 死锁）、
malformed 帧 → ERROR + ABORT、语义失败（二次 INIT / 未 setup 就 prepare）可恢复。

热点原语组（九个 op + None 哨兵 + 语义校验镜像 + FETCH_METADATA）在姊妹模块
`tests/server_hot_dispatch_test.py`（ADR-0028 代码行硬门要求拆分）；本模块的常量与 harness
（`spawn` / `connect` / `call` / 生命周期助手 / `server_serial` fixture）被其复用。

client 侧只用 `adm.rpc`（帧 + op + msgpack 编解码），与 M3 真实 transport 同源；本卡不建
transport（M3 才建），故这里自己写最小 socket 客户端（仅测试内，非生产代码）。

server 二进制取 `ADM_SERVER_BIN`（默认 `build-server/server/adm_compute_server`）：
`cmake -S . -B build-server -DADM_HAS_MPI=ON -DADM_BUILD_SERVER=ON && cmake --build build-server`
（serial 版用 `-DADM_HAS_MPI=OFF`）。mpirun 用例在找不到 mpirun 时 skip。
"""

from __future__ import annotations

import os
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import threading
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from typing import IO

import numpy as np
import pytest

PYTHON_DIR = Path(__file__).resolve().parents[1] / "python"
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))

from adm import rpc, thread_policy  # noqa: E402

SERVER_BIN = Path(os.environ.get("ADM_SERVER_BIN", "build-server/server/adm_compute_server"))
MPIRUN = shutil.which("mpirun") or shutil.which("mpiexec")
READY_TIMEOUT = 60.0
REPLY_TIMEOUT = 60.0
EXIT_TIMEOUT = 120.0

#: 语义失败状态码（server/dispatch_control.h：1=BAD_REQUEST / 2=CONFLICT）。
STATUS_CONFLICT = 2
STATUS_BAD_REQUEST = 1
#: 热点/数据平面的可恢复语义拒绝带（server/dispatch_hot.h、server/field_io.h）。
HOT_STATUS_NOT_READY = 0x0100
HOT_STATUS_BAD_REQUEST = 0x0101

#: 小立方胞 + 小 cutoff：ngrid_z ≥ 4 ⇒ mpirun -n 4 每 rank 至少一层 z-slab（setup 断言）。
LATTICE = np.array([8.0, 0.0, 0.0, 0.0, 8.0, 0.0, 0.0, 0.0, 8.0], dtype=np.float64)
CUTOFF = 1.0
K_CART = np.array([0.31, -0.47, 0.23], dtype=np.float64)
NBAND = 2
EXPANSION = 2
ANGULAR = np.array([0, 0, 1], dtype=np.int32)
NATOM = 2

pytestmark = pytest.mark.skipif(
    not SERVER_BIN.exists(), reason=f"server 二进制缺失：{SERVER_BIN}（见模块 docstring 的构建命令）"
)


def uses_mpi(binary: Path) -> bool:
    """serial server（ADM_HAS_MPI=OFF）不读 mpirun 的 rank 数（borrowed world 退化为单 rank）
    ⇒ 对 serial 二进制跑 `mpirun -n P` 只是重复起 P 个独立 server，mpirun 用例对其无意义。"""
    try:
        listing = subprocess.run(["ldd", str(binary)], capture_output=True, text=True, check=False)
    except OSError:
        return True
    return "mpi" in listing.stdout


SERVER_MPI = uses_mpi(SERVER_BIN)
MPI_CASE_SKIP = pytest.mark.skipif(
    MPIRUN is None or not SERVER_MPI,
    reason="需要 mpirun 且 server 链 MPI（serial 构建的 P=1 分支只跑 serial 用例）",
)


# ---- server 进程管理（本卡只在测试 harness 内做；terminate/kill 升级属 M3） ------------------


def spawn(
    directory: str, ranks: int, binary: Path | None = None
) -> tuple[subprocess.Popen, str, dict[str, list[str]]]:
    """拉起 server 并等 READY 行（listen 成功后才打印）；返回 (进程, socket 路径, 日志)。"""
    socket_path = os.path.join(directory, "s.sock")
    command = [str(binary or SERVER_BIN), "--socket-path", socket_path]
    if ranks > 1:
        command = [str(MPIRUN), "-n", str(ranks), *command]
    environment = dict(os.environ)
    environment.setdefault("OMPI_MCA_mca_base_component_show_load_errors", "0")
    if ranks > 1 and not any(key in environment for key in thread_policy.BLAS_THREAD_ENV_PRIORITY):
        budget = thread_policy.resolve_cpu_budget()
        for key, value in thread_policy.default_rank_env(ranks, budget=budget).items():
            environment.setdefault(key, value)
        if not environment.get(thread_policy.BUDGET_ENV, "").strip():
            environment[thread_policy.BUDGET_ENV] = str(budget)
    process = subprocess.Popen(
        command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=environment
    )
    log: dict[str, list[str]] = {"out": [], "err": []}
    ready = threading.Event()

    def drain_stream(stream: IO[str], sink: list[str]) -> None:
        for line in stream:
            sink.append(line)
            if line.startswith("READY "):
                ready.set()

    assert process.stdout is not None and process.stderr is not None
    threading.Thread(target=drain_stream, args=(process.stdout, log["out"]), daemon=True).start()
    threading.Thread(target=drain_stream, args=(process.stderr, log["err"]), daemon=True).start()
    if not ready.wait(READY_TIMEOUT):
        terminate(process)
        raise AssertionError(f"server 未在 {READY_TIMEOUT}s 内打印 READY\n{''.join(log['err'])}")
    assert os.path.exists(socket_path), "READY 已打印但 socket 文件不存在"
    return process, socket_path, log


def terminate(process: subprocess.Popen) -> None:
    if process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=20)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=20)


def wait_exit(process: subprocess.Popen, log: dict[str, list[str]]) -> int:
    """等 server 退出并返回码（超时即失败，附 stderr 尾巴——死锁会在这里暴露）。"""
    try:
        return process.wait(timeout=EXIT_TIMEOUT)
    except subprocess.TimeoutExpired:
        terminate(process)
        raise AssertionError(f"server 未在 {EXIT_TIMEOUT}s 内退出（疑似集合死锁）\n{''.join(log['err'])}")


@pytest.fixture()
def server_serial() -> tuple[subprocess.Popen, str, dict[str, list[str]]]:
    """serial（MPI OFF 或 mpirun -n 1）server；WSL2 sun_path ≤ 108 ⇒ 路径放短临时目录。"""
    directory = tempfile.mkdtemp(prefix="adm", dir="/tmp")
    process, socket_path, log = spawn(directory, ranks=1)
    try:
        yield process, socket_path, log
    finally:
        terminate(process)
        shutil.rmtree(directory, ignore_errors=True)


# ---- 最小 client（`adm.rpc` 编解码 + 裸 socket 锁步） ---------------------------------------


def connect(socket_path: str) -> socket.socket:
    client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    client.settimeout(REPLY_TIMEOUT)
    client.connect(socket_path)  # READY 在 listen 之后打印 ⇒ 晚到也只在 backlog 排队
    return client


def read_exact(client: socket.socket, count: int) -> bytes:
    chunks = bytearray()
    while len(chunks) < count:
        chunk = client.recv(count - len(chunks))
        if not chunk:
            raise ConnectionError(f"server 提前关闭（已收 {len(chunks)} / {count} 字节）")
        chunks.extend(chunk)
    return bytes(chunks)


def read_reply(client: socket.socket) -> tuple[int, memoryview]:
    prefix = read_exact(client, rpc.ops.FRAME_LENGTH_BYTES)
    length = rpc.read_frame_length(prefix)
    return rpc.read_frame_head(prefix + read_exact(client, length))


def call(client: socket.socket, op: int, fields: list[object]) -> tuple[int, memoryview]:
    client.sendall(rpc.write_frame(op, rpc.encode_payload(op, fields)))
    return read_reply(client)


def hello(client: socket.socket, expect_nrank: int) -> str:
    reply_op, payload = call(
        client,
        rpc.ops.OP_HELLO,
        [rpc.ops.MAGIC, rpc.ops.VERSION, rpc.ops.ENDIAN_MARKER],
    )
    assert reply_op == rpc.ops.OP_HELLO_ACK, reply_op
    fields = rpc.decode_payload(rpc.ops.OP_HELLO_ACK, payload)
    rpc.check_hello_ack(fields)
    _version, nrank, flags, server_version = fields
    assert nrank == expect_nrank, (nrank, expect_nrank)
    assert flags & rpc.ops.SERVER_FLAG_ENDIAN_MARKER
    assert server_version
    return server_version


def ping(client: socket.socket, token: int) -> None:
    reply_op, payload = call(client, rpc.ops.OP_PING, [token])
    assert reply_op == rpc.ops.OP_PONG
    assert rpc.decode_payload(rpc.ops.OP_PONG, payload) == [token]


def expect_lifecycle(
    client: socket.socket, op: int, fields: list[object], status: int = 0
) -> str:
    reply_op, payload = call(client, op, fields)
    assert reply_op == rpc.ops.reply_op(op), (reply_op, op)
    got_status, _values, message = rpc.decode_reply(op, payload)
    assert got_status == status, f"op 0x{op:04x} 期望 status={status}，实得 {got_status}：{message}"
    return message


#: 25e-1a pwproj 通道元数据：与 ``ANGULAR=[0,0,1]`` 同序的 ζ（同 l 内 0,1,...）与径向网格点数。
PWPROJ_ZETA = np.array([0, 1, 0], dtype=np.int32)
PWPROJ_RADIAL_SIZE = 64


def prepare_forces_fields() -> list[object]:
    """ragged angular / radial_sizes（每物种 1 元素 int32 = nmesh）/ presence / species_index。"""
    return [
        NATOM,
        [ANGULAR],
        [np.array([64], dtype=np.int32)],
        np.array([0], dtype=np.uint8),
        np.array([0, 0], dtype=np.int32),
        1.0,
    ]


def prepare_pwproj_fields() -> list[object]:
    """PREPARE_PWPROJ 的 payload：natom + 逐物种 (l, ζ) ragged + radial_sizes ragged（int32）。"""
    return [
        NATOM,
        [ANGULAR],
        [PWPROJ_ZETA],
        [np.array([PWPROJ_RADIAL_SIZE], dtype=np.int32)],
    ]


def run_lifecycle(client: socket.socket) -> None:
    """完整生命周期：INIT → SETUP → PREPARE_* → CLEAN（全 status=0）。"""
    expect_lifecycle(client, rpc.ops.OP_INIT, [1])
    expect_lifecycle(client, rpc.ops.OP_SETUP, [LATTICE, CUTOFF, K_CART])
    expect_lifecycle(client, rpc.ops.OP_PREPARE_EIGENSOLVE, [NBAND, EXPANSION])
    expect_lifecycle(client, rpc.ops.OP_PREPARE_KB, [ANGULAR, NATOM])
    expect_lifecycle(client, rpc.ops.OP_PREPARE_RHO, [])
    expect_lifecycle(client, rpc.ops.OP_PREPARE_POTENTIAL, [])
    expect_lifecycle(client, rpc.ops.OP_PREPARE_FORCES, prepare_forces_fields())
    expect_lifecycle(client, rpc.ops.OP_CLEAN, [])


def shutdown(client: socket.socket) -> None:
    reply_op, payload = call(client, rpc.ops.OP_SHUTDOWN, [])
    assert reply_op == rpc.ops.OP_SHUTDOWN, reply_op  # 确认帧 = 同 op 空 payload
    assert rpc.decode_payload(rpc.ops.OP_SHUTDOWN, payload) == []


# ---- 门 1：serial 控制面 + 生命周期端到端 ---------------------------------------------------


def test_serial_lifecycle(server_serial) -> None:
    process, socket_path, log = server_serial
    with closing(connect(socket_path)) as client:
        assert hello(client, expect_nrank=1)
        ping(client, token=0xDEADBEEFCAFE)
        run_lifecycle(client)
        ping(client, token=7)  # CLEAN 之后会话仍可用（context 完好）
        shutdown(client)
    assert wait_exit(process, log) == 0, "SHUTDOWN 后应干净退出 0"


def test_second_init_recover(server_serial) -> None:
    """INIT 二次 → status≠0（v1 拒绝），连接与 context 继续可用。"""
    process, socket_path, log = server_serial
    with closing(connect(socket_path)) as client:
        hello(client, expect_nrank=1)
        expect_lifecycle(client, rpc.ops.OP_INIT, [1])
        message = expect_lifecycle(client, rpc.ops.OP_INIT, [1], status=STATUS_CONFLICT)
        assert message
        ping(client, token=1)
        shutdown(client)
    assert wait_exit(process, log) == 0


def test_prepare_kb_species_rank_mismatch_rejected(server_serial) -> None:
    """MS-C1（三轨一致）：forces 已备料且物种列偏移总秩 != kb rank ⇒ PREPARE_KB 可恢复拒绝。

    server dispatch 把 C++ ``std::invalid_argument`` 转 ``BAD_REQUEST``（不静默退化单块、不
    让异常逃出 dispatch 杀死 server）；连接与 context 仍存活。
    """
    process, socket_path, log = server_serial
    with closing(connect(socket_path)) as client:
        hello(client, expect_nrank=1)
        expect_lifecycle(client, rpc.ops.OP_INIT, [1])
        expect_lifecycle(client, rpc.ops.OP_SETUP, [LATTICE, CUTOFF, K_CART])
        expect_lifecycle(client, rpc.ops.OP_PREPARE_EIGENSOLVE, [NBAND, EXPANSION])
        expect_lifecycle(client, rpc.ops.OP_PREPARE_KB, [ANGULAR, NATOM])
        expect_lifecycle(client, rpc.ops.OP_PREPARE_FORCES, prepare_forces_fields())
        message = expect_lifecycle(
            client,
            rpc.ops.OP_PREPARE_KB,
            [np.array([0], dtype=np.int32), 1],
            status=STATUS_BAD_REQUEST,
        )
        assert "不一致" in message, message
        ping(client, token=3)  # 语义拒绝可恢复：连接与 server 存活
        expect_lifecycle(client, rpc.ops.OP_PREPARE_KB, [ANGULAR, NATOM])
        shutdown(client)
    assert wait_exit(process, log) == 0, "SHUTDOWN 后应干净退出 0"


def test_prepare_before_setup(server_serial) -> None:
    """未 SETUP 就 PREPARE_* → status≠0（不触发 context 的 debug 断言）。"""
    process, socket_path, log = server_serial
    with closing(connect(socket_path)) as client:
        hello(client, expect_nrank=1)
        expect_lifecycle(client, rpc.ops.OP_INIT, [1])
        expect_lifecycle(client, rpc.ops.OP_PREPARE_RHO, [], status=STATUS_CONFLICT)
        expect_lifecycle(client, rpc.ops.OP_PREPARE_EIGENSOLVE, [NBAND, EXPANSION],
                          status=STATUS_CONFLICT)
        expect_lifecycle(client, rpc.ops.OP_SETUP, [LATTICE, CUTOFF, K_CART])
        expect_lifecycle(client, rpc.ops.OP_PREPARE_RHO, [])
        shutdown(client)
    assert wait_exit(process, log) == 0


def test_data_plane_gate(server_serial) -> None:
    """数据平面（FETCH_FIELD/PUSH_FIELD）由 M2d 实现：驻留未备料 → 可恢复 0x0100。

    完整逐位往返 / 26 field_id 覆盖 / 数值端到端在姊妹模块 `tests/server_field_io_test.py`；
    这里只验 socket 矩阵下数据平面不再是 M2b 的 UNSUPPORTED 占位，且语义拒绝可恢复
    （不静默、不断连，context 与连接继续可用）。
    """
    process, socket_path, log = server_serial
    with closing(connect(socket_path)) as client:
        hello(client, expect_nrank=1)
        expect_lifecycle(
            client, rpc.ops.OP_FETCH_FIELD, [rpc.ops.FIELD_RHO_G, -1],
            status=HOT_STATUS_NOT_READY,
        )
        expect_lifecycle(
            client,
            rpc.ops.OP_PUSH_FIELD,
            [rpc.ops.FIELD_RHO_G, -1, [np.zeros(0, dtype=np.complex128)]],
            status=HOT_STATUS_NOT_READY,
        )
        ping(client, token=43)
        shutdown(client)
    assert wait_exit(process, log) == 0


# ---- 门 2：EOF（kill-client）→ ERROR + ABORT → 全 rank 非零退出，无死锁 ------------------------


def test_client_close_aborts(server_serial) -> None:
    process, socket_path, log = server_serial
    client = connect(socket_path)
    hello(client, expect_nrank=1)
    client.close()  # 客户端粗死 ⇒ server 收到 EOF
    assert wait_exit(process, log) != 0, "EOF 应走 ABORT 路径（非零退出）"


def test_malformed_length_aborts(server_serial) -> None:
    """帧 length < 4（op 宽度）：rank0 帧级校验失败 → ERROR 帧 + ABORT。"""
    process, socket_path, log = server_serial
    with closing(connect(socket_path)) as client:
        hello(client, expect_nrank=1)
        client.sendall(struct.pack("<Q", 3))
        reply_op, payload = read_reply(client)
        assert reply_op == rpc.ops.OP_ERROR
        status, message = rpc.decode_error(payload)
        assert status != 0 and message
    assert wait_exit(process, log) != 0


def test_unknown_op_aborts(server_serial) -> None:
    """未登记 op：全 rank 同 decode 失败 → ERROR + ABORT（fail-fast）。"""
    process, socket_path, log = server_serial
    with closing(connect(socket_path)) as client:
        hello(client, expect_nrank=1)
        client.sendall(rpc.write_frame(0x9999, b"\x90"))  # 空 msgpack array
        reply_op, payload = read_reply(client)
        assert reply_op == rpc.ops.OP_ERROR
        status, _message = rpc.decode_error(payload)
        assert status != 0
    assert wait_exit(process, log) != 0


# ---- 门 3：mpirun -n 2/4 控制面/生命周期 + ABORT 无 worker 死锁 -----------------------------


@MPI_CASE_SKIP
@pytest.mark.parametrize("ranks", [2, 4])
def test_mpi_lifecycle(ranks: int) -> None:
    directory = tempfile.mkdtemp(prefix="adm", dir="/tmp")
    process, socket_path, log = spawn(directory, ranks=ranks)
    try:
        with closing(connect(socket_path)) as client:
            hello(client, expect_nrank=ranks)
            ping(client, token=11)
            run_lifecycle(client)
            shutdown(client)
        assert wait_exit(process, log) == 0, "P>1 的 SHUTDOWN 也应全 rank 干净退出 0"
    finally:
        terminate(process)
        shutil.rmtree(directory, ignore_errors=True)


@MPI_CASE_SKIP
@pytest.mark.parametrize("ranks", [2, 4])
def test_mpi_client_aborts(ranks: int) -> None:
    """实测 mpirun peer-death：kill-client → EOF → ABORT 广播 → 全 rank 退出（worker 不卡 bcast）。"""
    directory = tempfile.mkdtemp(prefix="adm", dir="/tmp")
    process, socket_path, log = spawn(directory, ranks=ranks)
    try:
        client = connect(socket_path)
        hello(client, expect_nrank=ranks)
        client.close()
        assert wait_exit(process, log) != 0, "EOF 后 mpirun 应非零退出（ABORT 兜底成功）"
    finally:
        terminate(process)
        shutil.rmtree(directory, ignore_errors=True)


@MPI_CASE_SKIP
def test_mpi_op_aborts() -> None:
    """全 rank 同 decode 失败的 ABORT 路径（P=2）：worker 不得卡在下一个广播。"""
    directory = tempfile.mkdtemp(prefix="adm", dir="/tmp")
    process, socket_path, log = spawn(directory, ranks=2)
    try:
        with closing(connect(socket_path)) as client:
            hello(client, expect_nrank=2)
            client.sendall(rpc.write_frame(0x9999, b"\x90"))
            reply_op, payload = read_reply(client)
            assert reply_op == rpc.ops.OP_ERROR
            status, _message = rpc.decode_error(payload)
            assert status != 0
        assert wait_exit(process, log) != 0
    finally:
        terminate(process)
        shutil.rmtree(directory, ignore_errors=True)


# ---- 共享 spawn 线程配额回归（拦截真 spawn 的 Popen 捕获环境，不启动 server） ----------------


def capture_spawn_environment(monkeypatch, tmp_path: Path, ranks: int) -> dict[str, str]:
    captured: dict[str, str] = {}

    def fake_popen(command, **kwargs):
        socket_path = command[-1]
        Path(socket_path).touch()
        process = SimpleNamespace(
            env=dict(kwargs["env"]),
            stdout=[f"READY {socket_path}\n"],
            stderr=[],
            poll=lambda: 0,
        )
        captured.update(process.env)
        return process

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    spawn(str(tmp_path), ranks)
    return captured


def clear_thread_environment(monkeypatch) -> None:
    for key in {
        *thread_policy.THREAD_ENV_KEYS,
        *thread_policy.BLAS_THREAD_ENV_PRIORITY,
        thread_policy.BUDGET_ENV,
    }:
        monkeypatch.delenv(key, raising=False)


@pytest.mark.parametrize("ranks", [2, 4])
@pytest.mark.parametrize("budget_text", [None, "", "   "])
def test_spawn_default_quota(monkeypatch, tmp_path: Path, ranks: int, budget_text) -> None:
    clear_thread_environment(monkeypatch)
    if budget_text is not None:
        monkeypatch.setenv(thread_policy.BUDGET_ENV, budget_text)
    monkeypatch.setattr(thread_policy.os, "cpu_count", lambda: 12)
    before = dict(os.environ)
    env = capture_spawn_environment(monkeypatch, tmp_path, ranks)
    assert {key: env[key] for key in thread_policy.THREAD_ENV_KEYS} == {
        key: str(12 // ranks) for key in thread_policy.THREAD_ENV_KEYS
    }
    assert env[thread_policy.BUDGET_ENV] == "12"
    assert dict(os.environ) == before


def test_spawn_preserves_extra(monkeypatch, tmp_path: Path) -> None:
    clear_thread_environment(monkeypatch)
    mkl = next(key for key in thread_policy.THREAD_ENV_KEYS if key.startswith("MKL"))
    monkeypatch.setenv(mkl, "5")
    monkeypatch.setenv(thread_policy.BUDGET_ENV, "12")
    before = dict(os.environ)
    env = capture_spawn_environment(monkeypatch, tmp_path, 4)
    assert env[mkl] == "5"
    assert env[thread_policy.BUDGET_ENV] == "12"
    assert {key: env[key] for key in thread_policy.THREAD_ENV_KEYS if key != mkl} == {
        key: "3" for key in thread_policy.THREAD_ENV_KEYS if key != mkl
    }
    assert dict(os.environ) == before


@pytest.mark.parametrize("key", thread_policy.BLAS_THREAD_ENV_PRIORITY)
def test_spawn_explicit_threads(monkeypatch, tmp_path: Path, key: str) -> None:
    clear_thread_environment(monkeypatch)
    monkeypatch.setenv(key, "12")
    before = dict(os.environ)
    env = capture_spawn_environment(monkeypatch, tmp_path, 4)
    assert env[key] == "12"
    assert not any(
        other in env and other != key
        for other in {
            *thread_policy.THREAD_ENV_KEYS,
            *thread_policy.BLAS_THREAD_ENV_PRIORITY,
            thread_policy.BUDGET_ENV,
        }
    )
    assert dict(os.environ) == before


def test_spawn_single_rank(monkeypatch, tmp_path: Path) -> None:
    clear_thread_environment(monkeypatch)
    before = dict(os.environ)
    env = capture_spawn_environment(monkeypatch, tmp_path, 1)
    assert not any(
        key in env
        for key in {
            *thread_policy.THREAD_ENV_KEYS,
            *thread_policy.BLAS_THREAD_ENV_PRIORITY,
            thread_policy.BUDGET_ENV,
        }
    )
    assert dict(os.environ) == before
