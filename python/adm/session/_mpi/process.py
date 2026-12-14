"""mpirun 子进程生命周期（ADR-0041 D6）：client-owned server、**纯 socket 零 MPI**。

一个会话 = `mpirun -n P` 拉起的一个 `adm_compute_server`（v1 1:1，无 daemon 池）：

1. **启动**：`subprocess` 拉起命令 → 读 stdout **首行 `READY <socket_path>`**（server 只在 rank0
   `listen()` 成功后才打印）→ 带重试建连（`Transport.connect`）→ HELLO 握手（`nrank == P`）。
2. **停机**：`shutdown()` 发 SHUTDOWN → 等 `waitpid`（超时 → `terminate` → 超时 → SIGKILL 整进程组）
   → 按退出码 0/1/2 判定；任何路径都 `wait()` 回收，**不留 zombie**。
3. **判死**：server 死（对端 EOF / 超时 / 非零退出）⇒ `ServerDeadError`，消息带退出码与 stderr 尾巴；
   客户端粗死（不调 shutdown 直接关 socket）⇒ server 侧 EOF → ABORT → 全 rank 非零退出（M2b 已建）。

退出码映射（`docs/env/08-server-build.md` §3.3 冻结）：0 = SHUTDOWN 干净退出；1 = 帧/协议/传输致命
错误（ERROR + ABORT 广播）；2 = 命令行用法错误（仅 rank0）。其它码（含被信号杀死）单独标注。
"""

from __future__ import annotations

import atexit
import os
import shutil
import signal
import subprocess
import tempfile
import threading
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import IO

from adm.rpc import ops
from adm.thread_policy import merge_rank_env, resolve_cpu_budget

from .transport import (
    DEFAULT_RPC_TIMEOUT,
    ProtocolAbortError,
    RpcTimeoutError,
    Transport,
)

#: 默认 server 二进制（可用 `ADM_SERVER_BIN` 覆盖；构建命令见 docs/env/08-server-build.md）。
DEFAULT_SERVER_BIN = os.environ.get("ADM_SERVER_BIN", "build-server/server/adm_compute_server")
#: `sun_path` 上限：Linux 为 108 字节含结尾 NUL ⇒ 可用 107 字节（WSL2 同）。
SOCKET_PATH_MAX_BYTES = 107

READY_TIMEOUT = 120.0
SHUTDOWN_TIMEOUT = 60.0
TERMINATE_TIMEOUT = 20.0
KILL_TIMEOUT = 20.0
#: `stderr` 尾巴保留的行数/字符数（判死消息里给现场，不刷屏）。
STDERR_TAIL_LINES = 40
STDERR_TAIL_CHARS = 4000

EXIT_OK = 0
EXIT_PROTOCOL = 1
EXIT_USAGE = 2

#: 活得久到进程退出还没被 `close()` 的实例，在解释器退出时兜底回收（防 zombie）。
_LIVE: set[ServerProcess] = set()


class ServerStartupError(RuntimeError):
    """server 未能在预算内给出 READY / 建连失败 / 二进制缺失。"""


class ServerDeadError(RuntimeError):
    """server 已死或不可继续通信；带退出码与 stderr 尾巴。"""

    def __init__(self, reason: str, exit_code: int | None = None, stderr_tail: str = "") -> None:
        detail = reason
        if exit_code is not None:
            detail += f"；退出码 {exit_code}（{exit_code_meaning(exit_code)}）"
        if stderr_tail:
            detail += f"\n--- server stderr tail ---\n{stderr_tail}"
        super().__init__(detail)
        self.reason = reason
        self.exit_code = exit_code
        self.stderr_tail = stderr_tail


class ServerUsageError(ServerDeadError):
    """退出码 2：命令行用法错误（server 侧参数问题，通常意味着传参/路径约定破）。"""


def exit_code_meaning(code: int) -> str:
    """退出码 → 冻结语义（`docs/env/08-server-build.md` §3.3）。"""
    if code == EXIT_OK:
        return "SHUTDOWN 干净退出（全 rank OUTCOME_STOP）"
    if code == EXIT_PROTOCOL:
        return "帧/协议/传输致命错误（ERROR + ABORT 广播）"
    if code == EXIT_USAGE:
        return "命令行用法错误（仅 rank0 报错）"
    if code < 0:
        return f"被信号 {-code} 终止"
    return "未登记退出码"


def exit_error(code: int | None, stderr_tail: str = "") -> ServerDeadError | None:
    """退出码 → 异常映射：0 ⇒ None（干净）；1 ⇒ `ServerDeadError`；2 ⇒ `ServerUsageError`。"""
    if code == EXIT_OK:
        return None
    if code == EXIT_USAGE:
        return ServerUsageError("server 命令行用法错误", code, stderr_tail)
    return ServerDeadError("server 异常退出", code, stderr_tail)


def _tail(lines: Sequence[str]) -> str:
    text = "".join(lines[-STDERR_TAIL_LINES:])
    return text[-STDERR_TAIL_CHARS:]


def _pid_alive(pid: int) -> bool:
    """pid 是否仍存活（`os.kill(pid, 0)` 探活；EPERM 视为存活）。"""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def default_socket_path(directory: str) -> str:
    """短随机 socket 路径（`sun_path ≤ 107` 字节；含随机 token 避免并发会话撞名）。"""
    token = os.urandom(4).hex()
    return os.path.join(directory, f"s{token}.sock")


class ServerProcess:
    """一个 mpirun（或 serial）server 子进程 + 它那条锁步连接的完整生命周期。

    线程配额：默认由 :func:`adm.thread_policy.merge_rank_env` 按
    ``P × blas × n_threads ≤ ADM_THREAD_BUDGET``（缺省 ``os.cpu_count()``）注入
    ``OPENBLAS_NUM_THREADS`` / ``OMP_NUM_THREADS`` / ``MKL_NUM_THREADS`` 三键（ADR-0041 D5/D8）；
    ``env`` 的显式线程键覆盖默认配额（超预算默认 ``RuntimeWarning``，``ADM_THREAD_STRICT=1`` 抛错）。
    """

    def __init__(
        self,
        ranks: int = 1,
        server_binary: str | os.PathLike[str] | None = None,
        mpirun: str | None = None,
        env: Mapping[str, str] | None = None,
        extra_args: Sequence[str] = (),
        ready_timeout: float = READY_TIMEOUT,
        connect_timeout: float = 60.0,
        rpc_timeout: float = DEFAULT_RPC_TIMEOUT,
        max_frame_bytes: int | None = None,
        socket_directory: str | None = None,
        n_threads: int = 1,
    ) -> None:
        if ranks < 1:
            raise ValueError(f"ranks 必须 ≥ 1（收到 {ranks}）")
        if int(n_threads) < 1:
            raise ValueError(f"n_threads 必须 ≥ 1（收到 {n_threads}）")
        self.ranks = ranks
        self.n_threads = int(n_threads)
        self.server_binary = Path(server_binary or DEFAULT_SERVER_BIN)
        self._mpirun = mpirun if mpirun is not None else mpirun_path()
        #: 经 subprocess 注入**各 rank**（P×blas×fft 配额等，ADR-0041 D6/D8；M4 配置矩阵用）。
        self.env = dict(env or {})
        self.extra_args = list(extra_args)
        self.ready_timeout = ready_timeout
        self.connect_timeout = connect_timeout
        self.rpc_timeout = rpc_timeout
        self.max_frame_bytes = max_frame_bytes
        self.socket_directory = socket_directory

        self._process: subprocess.Popen[str] | None = None
        self._transport: Transport | None = None
        self._socket_path = ""
        self._temp_directory: str | None = None
        self._stdout_lines: list[str] = []
        self._stderr_lines: list[str] = []
        self._ready = threading.Event()
        self._ready_path = ""
        self._readers: list[threading.Thread] = []
        self._dead_reason = ""
        self.server_version = ""

    # ---- 只读视图 ---------------------------------------------------------------
    @property
    def socket_path(self) -> str:
        """server 的 Unix socket 路径（READY 行里的那条）。"""
        return self._socket_path

    @property
    def transport(self) -> Transport:
        """已握手的锁步连接（`start()` 之后可用）。"""
        if self._transport is None or self._transport.closed:
            raise ServerDeadError(self._dead_reason or "会话未启动或连接已关闭", self.returncode,
                                  self.stderr_tail)
        return self._transport

    @property
    def returncode(self) -> int | None:
        """子进程退出码（仍在跑 ⇒ None）。"""
        return None if self._process is None else self._process.poll()

    @property
    def pid(self) -> int | None:
        """子进程 pid（mpirun 自身；rank 进程见 `child_pids()`）。"""
        return None if self._process is None else self._process.pid

    @property
    def alive(self) -> bool:
        """子进程是否仍在跑。"""
        return self.returncode is None

    @property
    def stderr_tail(self) -> str:
        """stderr 尾巴（判死消息带的现场）。"""
        return _tail(self._stderr_lines)

    @property
    def stdout_lines(self) -> list[str]:
        """到目前为只读累计的 stdout 行（含 READY 行）。"""
        return list(self._stdout_lines)

    # ---- 启动 -------------------------------------------------------------------
    def start(self) -> Transport:
        """拉起 server → 等 READY → 建连 → HELLO 握手；返回可用连接。"""
        if self._process is not None:
            raise RuntimeError("ServerProcess 只允许 start() 一次（v1 1 session : 1 server）")
        if not self.server_binary.exists():
            raise ServerStartupError(
                f"server 二进制缺失：{self.server_binary}（构建命令见 docs/env/08-server-build.md）"
            )
        if self.ranks > 1 and self._mpirun is None:
            raise ServerStartupError(f"ranks={self.ranks} 需要 mpirun，但 PATH 上找不到")
        self._socket_path = self._make_socket_path()
        self._launch()
        try:
            self._await_ready()
            self._transport = Transport.connect(
                self._socket_path,
                timeout=self.connect_timeout,
                rpc_timeout=self.rpc_timeout,
                max_frame_bytes=(
                    ops.DEFAULT_MAX_FRAME_BYTES if self.max_frame_bytes is None
                    else self.max_frame_bytes
                ),
            )
            self.server_version = self._transport.hello(expect_nrank=self.ranks)
        except BaseException:
            self._kill_and_reap()
            raise
        _LIVE.add(self)
        return self._transport

    def _make_socket_path(self) -> str:
        directory = self.socket_directory or tempfile.mkdtemp(prefix="adm-mpi-")
        if self.socket_directory is None:
            self._temp_directory = directory
        path = default_socket_path(directory)
        if len(os.fsencode(path)) > SOCKET_PATH_MAX_BYTES:
            raise ServerStartupError(
                f"socket 路径 {len(os.fsencode(path))} 字节超过上限 {SOCKET_PATH_MAX_BYTES}：{path}"
            )
        return path

    def _command(self) -> list[str]:
        server = [str(self.server_binary), "--socket-path", self._socket_path, *self.extra_args]
        if self.ranks > 1:
            assert self._mpirun is not None  # start() 已校验
            return [self._mpirun, "-n", str(self.ranks), *server]
        return server

    def _environment(self) -> dict[str, str]:
        environment = dict(os.environ)
        # OpenMPI 在伪根安装下会刷组件加载告警，与服务器无关（docs/env/08 §3.2）。
        environment.setdefault("OMPI_MCA_mca_base_component_show_load_errors", "0")
        # 线程配额唯一注入点：默认 P×blas×fft ≤ ADM_THREAD_BUDGET 打底，self.env 显式键覆盖。
        environment.update(merge_rank_env(self.env, self.ranks, self.n_threads))
        # 把解析出的预算透传给子进程，保证 client/server 预算同源；caller 显式给出则保留。
        environment.setdefault("ADM_THREAD_BUDGET", str(resolve_cpu_budget()))
        return environment

    def _launch(self) -> None:
        self._process = subprocess.Popen(
            self._command(),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=self._environment(),
            # 独立进程组：终止升级可整组 SIGKILL，不留 mpirun 孤儿子进程。
            start_new_session=True,
        )
        assert self._process.stdout is not None and self._process.stderr is not None
        for stream, sink in ((self._process.stdout, self._stdout_lines),
                             (self._process.stderr, self._stderr_lines)):
            reader = threading.Thread(target=self._drain, args=(stream, sink), daemon=True)
            reader.start()
            self._readers.append(reader)

    def _drain(self, stream: IO[str], sink: list[str]) -> None:
        for line in stream:
            sink.append(line)
            if line.startswith("READY "):
                self._ready_path = line.split(maxsplit=1)[1].strip()
                self._ready.set()

    def _await_ready(self) -> None:
        if self._ready.wait(self.ready_timeout):
            if self._ready_path != self._socket_path:
                raise ServerStartupError(
                    f"READY 行路径 {self._ready_path!r} 与请求的 {self._socket_path!r} 不符"
                )
            return
        code = self.returncode
        self._kill_and_reap()
        if code is not None:
            raise ServerStartupError(
                f"server 在打印 READY 前退出（退出码 {code}：{exit_code_meaning(code)}）"
                f"\n--- server stderr tail ---\n{self.stderr_tail}"
            )
        raise ServerStartupError(
            f"server 未在 {self.ready_timeout}s 内打印 READY"
            f"\n--- server stderr tail ---\n{self.stderr_tail}"
        )

    # ---- RPC（判死语义在此收敛） ---------------------------------------------------
    def call(self, op: int, fields: Sequence[object] = ()) -> tuple[int, list[object], str]:
        """锁步请求；传输层故障/超时一律升级为 `ServerDeadError`（并回收进程）。"""
        return self._guard(lambda transport: transport.call(op, fields), "RPC 失败")

    def control(self, op: int, fields: Sequence[object], expect_op: int) -> list[object]:
        """控制帧请求（PING 等）；故障同样升级为 `ServerDeadError`。"""
        return self._guard(lambda transport: transport.control(op, fields, expect_op), "控制帧失败")

    def ping(self, token: int) -> None:
        """PING/PONG 探活（token 原样回带校验）。"""
        self._guard(lambda transport: transport.ping(token), "PING 失败")

    def _guard(self, action, what: str):
        transport = self.transport
        try:
            return action(transport)
        except (RpcTimeoutError, ProtocolAbortError, ConnectionError) as error:
            raise self._die(f"{what}：{error}") from error

    def _die(self, reason: str) -> ServerDeadError:
        """判死：记录原因、回收进程（kill 升级），返回带 stderr 尾巴的异常。"""
        self._dead_reason = reason
        self._kill_and_reap()
        return ServerDeadError(reason, self.returncode, self.stderr_tail)

    # ---- 停机 -------------------------------------------------------------------
    def shutdown(self) -> int:
        """SHUTDOWN → waitpid（超时则 terminate → kill 升级）；返回退出码（应为 0）。"""
        if self._process is None:
            raise ServerDeadError("会话未启动")
        try:
            self.transport.shutdown()
        except Exception:
            self._kill_and_reap()  # SHUTDOWN 发不出去 ⇒ 只能升级收尾，别把进程留在后台
            raise
        self._close_transport()
        code = self._wait_exit(SHUTDOWN_TIMEOUT)
        error = exit_error(code, self.stderr_tail)
        if error is not None:
            raise error
        _LIVE.discard(self)
        return code

    def wait(self, timeout: float = SHUTDOWN_TIMEOUT) -> int:
        """等子进程退出并回收（超时即 kill 升级后抛 `ServerDeadError`）。"""
        if self._process is None:
            raise ServerDeadError("会话未启动")
        return self._wait_exit(timeout)

    def close(self) -> None:
        """幂等收尾：能优雅就 SHUTDOWN，否则 terminate → SIGKILL；总是回收进程与临时目录。"""
        if self._process is None:
            self._cleanup_directory()
            return
        if self._transport is not None and not self._transport.closed and self.alive:
            try:
                self._transport.shutdown()
            except Exception:  # 收尾路径：任何异常都不能掩盖后续 kill 升级
                pass
        self._close_transport()
        self._kill_and_reap()
        self._cleanup_directory()
        _LIVE.discard(self)

    def __enter__(self) -> ServerProcess:
        self.start()
        return self

    def __exit__(self, *_exc_info: object) -> None:
        self.close()

    # ---- 回收原语 ---------------------------------------------------------------
    def _close_transport(self) -> None:
        if self._transport is not None:
            self._transport.close()

    def child_pids(self) -> list[int]:
        """本会话相关进程的 pid（mpirun **及**各 rank）。

        Open MPI 把 rank 放在独立 session 里，**mpirun 被 SIGKILL 后 rank 会 orphan 继续服务**。
        因此收尾/判死不能只杀 mpirun 的进程组：本方法按**本会话唯一的 socket 路径**扫 `/proc/*/cmdline`
        定位残留进程（唯一 token ⇒ 只命中本会话自己拉起的进程，不是宽泛 process 名匹配）。
        """
        if self._process is None:
            return []
        pids = [self._process.pid]
        if not self._socket_path:
            return pids
        needle = os.fsencode(self._socket_path)
        for entry in os.listdir("/proc"):
            if not entry.isdigit():
                continue
            pid = int(entry)
            if pid in pids or pid == os.getpid():
                continue
            try:
                with open(f"/proc/{pid}/cmdline", "rb") as handle:
                    if needle in handle.read():
                        pids.append(pid)
            except OSError:
                continue
        return pids

    def _wait_exit(self, timeout: float) -> int:
        assert self._process is not None
        try:
            return self._process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            self._signal(signal.SIGTERM)
            try:
                return self._process.wait(timeout=TERMINATE_TIMEOUT)
            except subprocess.TimeoutExpired:
                self._signal(signal.SIGKILL)
                return self._process.wait(timeout=KILL_TIMEOUT)

    def _kill_and_reap(self) -> None:
        """确保 mpirun + 各 rank 全死且被 `wait()` 回收——不留 zombie/孤儿。"""
        self._close_transport()
        if self._process is None:
            return
        if self._process.poll() is None:
            self._signal(signal.SIGTERM)
            try:
                self._process.wait(timeout=TERMINATE_TIMEOUT)
            except subprocess.TimeoutExpired:
                self._signal(signal.SIGKILL)
                try:
                    self._process.wait(timeout=KILL_TIMEOUT)
                except subprocess.TimeoutExpired:
                    pass  # 极端情况：交给 atexit 兜底，不掩盖原始异常
        else:
            self._process.wait(timeout=KILL_TIMEOUT)
        self._kill_orphan_ranks()

    def _kill_orphan_ranks(self) -> None:
        """杀掉 mpirun 死后仍活着的 rank（先 TERM 后 KILL；只命中本会话 socket 路径的进程）。"""
        main_pid = None if self._process is None else self._process.pid
        for signum in (signal.SIGTERM, signal.SIGKILL):
            survivors = [
                pid for pid in self.child_pids() if pid != main_pid and _pid_alive(pid)
            ]
            if not survivors:
                return
            for pid in survivors:
                try:
                    os.kill(pid, signum)
                except (ProcessLookupError, PermissionError):
                    continue
            deadline = time.monotonic() + TERMINATE_TIMEOUT
            while time.monotonic() < deadline:
                if not any(_pid_alive(pid) for pid in survivors):
                    return
                time.sleep(0.05)

    def _signal(self, signum: int) -> None:
        """向**整进程组**发信号（`start_new_session=True` 起，mpirun 与各 rank 同组）。"""
        if self._process is None or self._process.poll() is not None:
            return
        try:
            os.killpg(os.getpgid(self._process.pid), signum)
        except (ProcessLookupError, PermissionError, OSError):
            try:
                self._process.send_signal(signum)
            except OSError:
                pass

    def _cleanup_directory(self) -> None:
        if self._temp_directory is None:
            return
        shutil.rmtree(self._temp_directory, ignore_errors=True)
        self._temp_directory = None


def _reap_all() -> None:
    """解释器退出兜底：回收仍在跑的本进程拉起的 server（不杀别人的进程）。"""
    for process in list(_LIVE):
        try:
            process.close()
        except Exception:
            pass
    _LIVE.clear()


atexit.register(_reap_all)


def mpirun_path() -> str | None:
    """PATH 上的 mpirun/mpiexec（启动命令与测试 skip 判据共用）。"""
    return shutil.which("mpirun") or shutil.which("mpiexec")
