"""M3a process 门：mpirun 子进程生命周期（READY / SHUTDOWN 升级 / 判死 / zombie / 退出码）。

矩阵覆盖：serial 与 `mpirun -n2/4` 的 SHUTDOWN 退出 0；kill-server → `ServerDeadError` + stderr
尾巴；kill-client → server 侧 ABORT 非零退出；per-RPC timeout 判死；退出码 0/1/2 映射；孤儿
rank 回收（mpirun 被杀后 rank 会 orphan，须由会话收尾杀掉）。另含「客户端零 mpi4py」静态门。
"""

from __future__ import annotations

import ast
import os
import signal
import struct
import subprocess
import sys
import time
from pathlib import Path

import pytest

from adm import rpc
from adm.rpc import ops
from adm.session._mpi import (
    EXIT_PROTOCOL,
    EXIT_USAGE,
    ServerDeadError,
    ServerProcess,
    ServerStartupError,
    ServerUsageError,
    exit_code_meaning,
    exit_error,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
PACKAGE_DIR = REPO_ROOT / "python" / "adm" / "session" / "_mpi"
SERVER_BIN = Path(os.environ.get("ADM_SERVER_BIN", "build-server/server/adm_compute_server"))
SERIAL_BIN = Path(
    os.environ.get("ADM_SERVER_BIN_SERIAL", "build-server-off/server/adm_compute_server")
)


def _pid_alive(pid: int) -> bool:
    return Path(f"/proc/{pid}").exists()


def _environ_of(pid: int) -> bytes:
    return Path(f"/proc/{pid}/environ").read_bytes()


# ---- 干净停机：SHUTDOWN → 退出码 0（serial + mpirun -n2/4） ---------------------------------


def test_serial_lifecycle_exit_zero(server_factory) -> None:
    process = server_factory(ranks=1)
    process.ping(1)
    assert process.shutdown() == 0
    assert process.returncode == 0
    process.close()  # 幂等收尾
    process.close()


@pytest.mark.parametrize("ranks", [2, 4])
def test_mpi_lifecycle_exit_zero(server_factory, ranks: int) -> None:
    process = server_factory(ranks=ranks)
    process.ping(2)
    assert process.shutdown() == 0, "SHUTDOWN 后全 rank 应干净退出 0"


# ---- kill-client → server ABORT（非零退出），无死锁无 zombie --------------------------------


@pytest.mark.parametrize("ranks", [1, 2])
def test_client_kill_triggers_abort(server_factory, ranks: int) -> None:
    process = server_factory(ranks=ranks)
    pids = process.child_pids()
    process.transport.close()  # 客户端粗死：不发 SHUTDOWN
    code = process.wait(120)
    assert code != 0, "EOF 应走 ABORT 路径（非零退出）"
    assert process.returncode == code
    for pid in pids:
        assert not _pid_alive(pid), f"pid {pid} 未被回收（zombie/孤儿）"
    process.close()


# ---- kill-server → 判死 RuntimeError + stderr 尾巴 ------------------------------------------


def test_server_kill_judged_dead(server_factory) -> None:
    process = server_factory(ranks=1)
    pid = process.pid
    assert pid is not None
    os.kill(pid, signal.SIGKILL)
    with pytest.raises(ServerDeadError) as caught:
        process.ping(3)
    assert caught.value.exit_code is not None
    assert "退出码" in str(caught.value)
    assert process.returncode is not None
    assert not _pid_alive(pid), "判死后必须已回收进程（无 zombie）"
    process.close()


def test_rank_kill_dead_error_keeps_stderr_tail(server_factory) -> None:
    """杀 rank（真 server）而非 mpirun：判死消息带 stderr 尾巴（mpirun 会写现场）。"""
    process = server_factory(ranks=2)
    rank_pids = [pid for pid in process.child_pids() if pid != process.pid]
    assert len(rank_pids) >= 2, f"rank 进程数异常：{process.child_pids()}"
    for pid in rank_pids:
        os.kill(pid, signal.SIGKILL)
    with pytest.raises(ServerDeadError) as caught:
        process.ping(4)
    assert caught.value.stderr_tail == process.stderr_tail
    if caught.value.stderr_tail:
        assert "server stderr tail" in str(caught.value)
    assert process.returncode is not None
    process.close()


def test_stderr_tail_rendered_in_message() -> None:
    error = ServerDeadError("server 异常退出", EXIT_PROTOCOL, "boom-line")
    message = str(error)
    assert "server stderr tail" in message and "boom-line" in message
    assert "退出码 1" in message


def test_orphan_ranks_reaped_when_mpirun_dies(server_factory) -> None:
    """mpirun 被 SIGKILL 后 rank 仍在服务（Open MPI 独立 session）⇒ close 必须回收它们。"""
    process = server_factory(ranks=2)
    assert process.pid is not None
    os.killpg(os.getpgid(process.pid), signal.SIGKILL)
    time.sleep(0.5)
    survivors = [pid for pid in process.child_pids() if _pid_alive(pid)]
    assert survivors, "该用例假定 rank 会 orphan（若 Open MPI 行为变了，本门需重定）"
    process.close()
    for pid in survivors:
        assert not _pid_alive(pid), f"孤儿 rank {pid} 未回收"


# ---- per-RPC timeout 判死 ------------------------------------------------------------------


def test_rpc_timeout_judged_dead(server_factory) -> None:
    """server 卡在读一个只发了帧头的半帧上 ⇒ 客户端必然读超时 ⇒ 判死 + 回收。"""
    process = server_factory(ranks=1, rpc_timeout=0.3)
    process.transport.send_raw(struct.pack("<QI", 1 << 20, ops.OP_PING))
    started = time.monotonic()
    with pytest.raises(ServerDeadError) as caught:
        process.ping(9)
    assert time.monotonic() - started < 30
    assert "超时" in caught.value.reason
    assert process.returncode is not None
    process.close()


# ---- 退出码映射 0/1/2 ----------------------------------------------------------------------


def test_exit_code_mapping_unit() -> None:
    assert exit_error(0) is None
    protocol = exit_error(EXIT_PROTOCOL, "tail")
    assert isinstance(protocol, ServerDeadError) and not isinstance(protocol, ServerUsageError)
    assert protocol.exit_code == EXIT_PROTOCOL and protocol.stderr_tail == "tail"
    assert isinstance(exit_error(EXIT_USAGE), ServerUsageError)
    assert isinstance(exit_error(-9), ServerDeadError)
    assert "信号 9" in exit_code_meaning(-9)
    assert "SHUTDOWN" in exit_code_meaning(0)


def test_protocol_abort_exits_with_code_one(server_factory) -> None:
    """畸形帧 ⇒ server 回 ERROR 帧后 ABORT，全 rank 退出码 1（`EXIT_PROTOCOL`）。"""
    process = server_factory(ranks=1)
    process.transport.send_raw(rpc.write_frame(ops.OP_PING, b"\x90"))  # 空 msgpack array
    reply_op, payload = process.transport.recv_frame()
    assert reply_op == ops.OP_ERROR
    status, message = rpc.decode_error(payload)
    assert status != 0 and message
    assert process.wait(120) == EXIT_PROTOCOL
    process.close()


@pytest.mark.skipif(not (SERIAL_BIN.exists() or SERVER_BIN.exists()), reason="缺 server 二进制")
def test_usage_exit_code_two_live() -> None:
    binary = SERIAL_BIN if SERIAL_BIN.exists() else SERVER_BIN
    result = subprocess.run([str(binary)], capture_output=True, text=True, check=False)
    assert result.returncode == EXIT_USAGE, result.stderr
    error = exit_error(result.returncode, result.stderr)
    assert isinstance(error, ServerUsageError)


@pytest.mark.skipif(not (SERIAL_BIN.exists() or SERVER_BIN.exists()), reason="缺 server 二进制")
def test_server_startup_rejects_thread_oversubscription(tmp_path: Path) -> None:
    """server 启动期自检：P×OpenBLAS 线程 > ADM_THREAD_BUDGET ⇒ 退出 2（不进入 READY）。"""
    binary = SERIAL_BIN if SERIAL_BIN.exists() else SERVER_BIN
    environment = dict(os.environ)
    environment["ADM_THREAD_BUDGET"] = "1"
    environment["OPENBLAS_NUM_THREADS"] = "2"
    result = subprocess.run(
        [str(binary), "--socket-path", str(tmp_path / "thread-guard.sock")],
        capture_output=True,
        text=True,
        env=environment,
        check=False,
    )
    assert result.returncode == EXIT_USAGE, result.stderr
    assert "线程超订" in result.stderr, result.stderr
    assert "ADM_THREAD_BUDGET" in result.stderr, result.stderr


@pytest.mark.skipif(not (SERIAL_BIN.exists() or SERVER_BIN.exists()), reason="缺 server 二进制")
@pytest.mark.parametrize("value", ["0", "-2", "abc"])
def test_server_startup_rejects_invalid_thread_budget(value: str, tmp_path: Path) -> None:
    """显式非法 ADM_THREAD_BUDGET（非正整数）⇒ 退出 2 + 清晰错误。"""
    binary = SERIAL_BIN if SERIAL_BIN.exists() else SERVER_BIN
    environment = dict(os.environ)
    environment["ADM_THREAD_BUDGET"] = value
    result = subprocess.run(
        [str(binary), "--socket-path", str(tmp_path / "thread-budget-invalid.sock")],
        capture_output=True,
        text=True,
        env=environment,
        check=False,
    )
    assert result.returncode == EXIT_USAGE, result.stderr
    assert "ADM_THREAD_BUDGET" in result.stderr, result.stderr


# ---- 启动期错误与路径守卫 ------------------------------------------------------------------


def test_missing_binary_startup_error() -> None:
    process = ServerProcess(server_binary="build-server/does-not-exist/adm_compute_server")
    with pytest.raises(ServerStartupError):
        process.start()


def test_socket_path_too_long_rejected() -> None:
    process = ServerProcess(server_binary="build-server/server/adm_compute_server",
                            socket_directory="/tmp/" + "x" * 100)
    with pytest.raises(ServerStartupError):
        process.start()


# ---- env 注入各 rank + 客户端零 mpi4py ------------------------------------------------------


THREAD_ENV_KEYS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")


def test_environment_applies_default_rank_quota(monkeypatch: pytest.MonkeyPatch) -> None:
    """不启动进程：ranks=2 / n_threads=1 / budget=12 ⇒ 三键默认都是 6。"""
    monkeypatch.setenv("ADM_THREAD_BUDGET", "12")
    monkeypatch.delenv("ADM_THREAD_STRICT", raising=False)
    for key in THREAD_ENV_KEYS:
        monkeypatch.delenv(key, raising=False)
    environment = ServerProcess(ranks=2)._environment()
    assert {key: environment[key] for key in THREAD_ENV_KEYS} == {
        key: "6" for key in THREAD_ENV_KEYS
    }
    with_fft = ServerProcess(ranks=2, n_threads=2)._environment()
    assert {key: with_fft[key] for key in THREAD_ENV_KEYS} == {
        key: "3" for key in THREAD_ENV_KEYS
    }


def test_environment_caller_thread_env_overrides_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ADM_THREAD_BUDGET", "12")
    monkeypatch.delenv("ADM_THREAD_STRICT", raising=False)
    for key in THREAD_ENV_KEYS:
        monkeypatch.delenv(key, raising=False)
    process = ServerProcess(ranks=2, env={"OPENBLAS_NUM_THREADS": "4"})
    environment = process._environment()
    assert environment["OPENBLAS_NUM_THREADS"] == "4"
    assert environment["OMP_NUM_THREADS"] == "6"
    assert environment["MKL_NUM_THREADS"] == "6"


def test_environment_passes_resolved_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    """解析出的 ADM_THREAD_BUDGET 写入子进程 env；caller 显式给出则保留 caller 值。"""
    monkeypatch.setenv("ADM_THREAD_BUDGET", "12")
    monkeypatch.delenv("ADM_THREAD_STRICT", raising=False)
    for key in THREAD_ENV_KEYS:
        monkeypatch.delenv(key, raising=False)
    assert ServerProcess(ranks=1)._environment()["ADM_THREAD_BUDGET"] == "12"
    caller = ServerProcess(ranks=1, env={"ADM_THREAD_BUDGET": "7"})._environment()
    assert caller["ADM_THREAD_BUDGET"] == "7"


def test_env_injected_into_every_rank(server_factory, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ADM_THREAD_BUDGET", "12")
    monkeypatch.delenv("ADM_THREAD_STRICT", raising=False)
    process = server_factory(ranks=2, env={"ADM_M3A_TRANSPORT_PROBE": "m3a"})
    pids = process.child_pids()
    assert len(pids) >= 3, f"应有 mpirun + 2 rank：{pids}"
    for pid in pids:
        environ = _environ_of(pid)
        assert b"ADM_M3A_TRANSPORT_PROBE=m3a" in environ, pid
        assert b"OPENBLAS_NUM_THREADS=6" in environ, pid
    assert process.shutdown() == 0


def test_facade_mpi_forwards_n_threads(monkeypatch: pytest.MonkeyPatch) -> None:
    """facade 的 mpi 分支把 n_threads 转发给 MpiSession（monkeypatch，不起真 server/mpirun）。"""
    import adm.session._mpi.session as mpi_session_module
    from adm.session import Session

    captured: dict[str, object] = {}

    class _FakeMpiSession:
        def __init__(self, **kwargs: object) -> None:
            captured.update(kwargs)

        @property
        def backend(self) -> str:
            return "mpi"

    monkeypatch.setattr(mpi_session_module, "MpiSession", _FakeMpiSession)
    session = Session(
        backend="mpi",
        n_threads=3,
        n_ranks=2,
        rpc_timeout=5.5,
        server_binary="server-bin",
        env={"OPENBLAS_NUM_THREADS": "4"},
        meter_server=True,
    )
    assert session.backend == "mpi"
    assert captured["n_threads"] == 3
    assert captured["n_ranks"] == 2
    assert captured["rpc_timeout"] == 5.5
    assert captured["server_binary"] == "server-bin"
    assert captured["env"] == {"OPENBLAS_NUM_THREADS": "4"}
    assert captured["meter_server"] is True


def test_mpi_session_passes_n_threads_to_server_process(monkeypatch: pytest.MonkeyPatch) -> None:
    """MpiSession 构造 ServerProcess 时传 n_threads=self._n_threads（monkeypatch，不启动进程）。"""
    import adm.session._mpi.session as mpi_session_module

    captured: dict[str, object] = {}

    class _FakeServerProcess:
        def __init__(self, **kwargs: object) -> None:
            captured.update(kwargs)

        def start(self) -> None:
            return None

        def close(self) -> None:
            return None

    monkeypatch.setattr(mpi_session_module, "ServerProcess", _FakeServerProcess)
    monkeypatch.setattr(
        mpi_session_module.MpiSession, "_ok", lambda self, op, payload=(): None
    )
    session = mpi_session_module.MpiSession(n_ranks=2, n_threads=3)
    assert captured["ranks"] == 2
    assert captured["n_threads"] == 3
    assert session.n_ranks == 2


def _imported_modules(path: Path) -> set[str]:
    """文件里出现过的模块名（AST 级，注释/docstring 里提到 mpi4py 不算 import）。"""
    names: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module.split(".")[0])
    return names


def test_client_never_imports_mpi4py() -> None:
    for path in sorted(PACKAGE_DIR.glob("*.py")):
        assert "mpi4py" not in _imported_modules(path), path
    code = "import sys, adm.session._mpi; print('mpi4py' in sys.modules)"
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(REPO_ROOT / "python")
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, env=environment, check=False
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "False", result.stdout
