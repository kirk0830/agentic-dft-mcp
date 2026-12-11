"""unix socket 退路：one-shot listener + 小头部（token/shape/dtype/方向）+ raw bytes。

监听目录 owner-only（``$XDG_RUNTIME_DIR/adm`` 或 ``~/.cache/adm``，0700），端点文件 0600，
一次性 token（``secrets.compare_digest`` 校验；**两个方向都验**：export 先收 client 的
hello 头部验 token 再发数据，import 隐式由首帧头部验 token）。**禁触 MPI RPC wire**
（``adm.rpc`` 的 codec 帧是另一条协议，本文件不 import 它）。
"""

from __future__ import annotations

import json
import os
import secrets
import socket
import threading
from typing import TYPE_CHECKING

import numpy as np

from ._common import (
    BAD_KIND,
    BAD_TOKEN,
    HEADER_LIMIT,
    IO_ERROR,
    KIND_SOCKET,
    MISMATCH,
    NAME_PREFIX,
    NOT_FOUND,
    PAYLOAD_CAP,
    SOCKET_TIMEOUT,
    UNAVAILABLE,
    TransportError,
    capability_note,
    describe,
    socket_dir,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from numpy.typing import NDArray

LOCK = threading.RLock()


def endpoint_path() -> str:
    """新建一条 one-shot 端点路径（owner-only 目录 + ``adm-<pid>-<random>.sock``）。"""
    directory = socket_dir()
    if directory is None:
        raise TransportError(UNAVAILABLE, f"unix socket 监听目录不可用：{capability_note()}")
    return os.path.join(directory, f"{NAME_PREFIX}{os.getpid()}-{secrets.token_hex(8)}.sock")


def send_header(connection: socket.socket, header: dict) -> None:
    """发一行 JSON 头部（``\\n`` 结尾）；payload 紧随其后。"""
    connection.sendall(json.dumps(header, separators=(",", ":")).encode("utf-8") + b"\n")


def recv_header(connection: socket.socket) -> tuple[dict, bytes]:
    """收头部行；返回 ``(header, 已经多读到的 payload 前缀)``。"""
    buffer = bytearray()
    while True:
        index = buffer.find(b"\n")
        if index >= 0:
            try:
                header = json.loads(bytes(buffer[:index]).decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as error:
                raise TransportError(IO_ERROR, f"transport 头部不是合法 JSON：{error}") from error
            if not isinstance(header, dict):
                raise TransportError(IO_ERROR, "transport 头部必须是 JSON 对象")
            return header, bytes(buffer[index + 1 :])
        chunk = connection.recv(4096)
        if not chunk:
            raise TransportError(IO_ERROR, "对端在发完头部前关闭了连接")
        buffer.extend(chunk)
        if len(buffer) > HEADER_LIMIT:
            raise TransportError(IO_ERROR, f"transport 头部超过 {HEADER_LIMIT} 字节上限")


def recv_payload(connection: socket.socket, nbytes: int, initial: bytes = b"") -> bytes:
    """收足 ``nbytes`` 原始字节（多收/少收都算协议违约，不静默截断）。"""
    buffer = bytearray(initial)
    while len(buffer) < nbytes:
        chunk = connection.recv(min(1 << 20, nbytes - len(buffer)))
        if not chunk:
            raise TransportError(
                IO_ERROR, f"payload 只收到 {len(buffer)}/{nbytes} 字节对端就关闭了连接"
            )
        buffer.extend(chunk)
    if len(buffer) > nbytes:
        raise TransportError(MISMATCH, f"payload 超出头部声明的 {nbytes} 字节（{len(buffer)}）")
    return bytes(buffer)


def check_token(header: dict, token: str) -> None:
    """一次性 token 校验（``compare_digest``；不符即拒绝，不给数据）。"""
    if not secrets.compare_digest(str(header.get("token", "")), str(token)):
        raise TransportError(BAD_TOKEN, "一次性 token 不匹配：拒绝本次传输（重调 tool 取新 token）")


def check_header(header: dict, expected: dict) -> None:
    """import 方向的头部校验：方向与 dtype 必须与 tool 回传的描述符一致。"""
    if str(header.get("direction", "")) != "import":
        raise TransportError(BAD_KIND, f"头部方向 {header.get('direction')!r} 不是 import")
    try:
        declared = np.dtype(str(header.get("dtype", "")))
    except (TypeError, ValueError) as error:
        raise TransportError(
            MISMATCH, f"头部 dtype {header.get('dtype')!r} 不是合法 numpy dtype：{error}"
        ) from error
    wanted = np.dtype(expected["dtype"])
    if declared != wanted:
        raise TransportError(
            MISMATCH, f"载荷 dtype {declared.name} 与目标场 {wanted.name} 不符（不静默转换）"
        )
    nbytes = int(header.get("nbytes", -1))
    if nbytes < 0 or nbytes > PAYLOAD_CAP:
        raise TransportError(
            MISMATCH, f"载荷 {nbytes} 字节超出 allowed 范围（0..{PAYLOAD_CAP}，内存护栏）"
        )


def connect(connection: socket.socket, endpoint: str) -> None:
    """连 one-shot 端点；失败给出"作业可能已超时/已关闭"的指路。"""
    try:
        connection.connect(endpoint)
    except (FileNotFoundError, ConnectionRefusedError, socket.timeout, OSError) as error:
        raise TransportError(
            NOT_FOUND,
            f"连不上 transport 端点 {endpoint!r}（{type(error).__name__}: {error}）："
            "socket 作业可能已超时/已关闭，重调 tool 取新 endpoint+token",
        ) from error


class SocketJob:
    """一条 one-shot unix socket 作业：监听端点 + 后台线程 + 一次性 token。"""

    def __init__(
        self,
        *,
        endpoint: str,
        token: str,
        direction: str,
        header: dict,
        payload: bytes | None,
        receiver: Callable[[NDArray[np.generic]], None] | None,
        session_id: str,
        timeout: float,
    ) -> None:
        self.endpoint = endpoint
        self.token = token
        self.direction = direction
        self.session_id = str(session_id)
        self.done = threading.Event()
        self.error: TransportError | None = None
        self.received: NDArray[np.generic] | None = None
        self._header = header
        self._payload = payload
        self._receiver = receiver
        self._timeout = float(timeout)
        self._listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._listener.bind(endpoint)
        try:
            os.chmod(endpoint, 0o600)
        except OSError:
            pass
        self._listener.listen(1)
        self._listener.settimeout(self._timeout)
        self._thread = threading.Thread(
            target=self._serve, name=f"adm-transport-{direction}", daemon=True
        )
        self._thread.start()

    def _serve(self) -> None:
        """后台：accept 一次 → 发/收帧 → 关端点（失败记进 ``error``，不抛到主线程）。"""
        try:
            connection, _peer = self._listener.accept()
            with connection:
                connection.settimeout(self._timeout)
                if self.direction == "export":
                    hello, _tail = recv_header(connection)
                    check_token(hello, self.token)
                    send_header(connection, self._header)
                    connection.sendall(self._payload or b"")
                else:
                    header, tail = recv_header(connection)
                    check_token(header, self.token)
                    check_header(header, self._header)
                    payload = recv_payload(connection, int(header["nbytes"]), tail)
                    view = np.frombuffer(payload, dtype=np.dtype(header["dtype"])).reshape(
                        tuple(int(value) for value in header["shape"])
                    )
                    if self._receiver is not None:
                        self._receiver(np.array(view))
                    self.received = np.array(view)
        except TransportError as error:
            self.error = error
        except (OSError, ValueError, TypeError, KeyError) as error:
            self.error = TransportError(IO_ERROR, f"{type(error).__name__}: {error}")
        finally:
            self._close()

    def _close(self) -> None:
        """关监听端点并 unlink socket 文件（幂等；``cancel`` 与正常结束都走这里）。"""
        try:
            self._listener.close()
        except OSError:
            pass
        try:
            os.unlink(self.endpoint)
        except OSError:
            pass
        self.done.set()

    def cancel(self) -> None:
        """关闭监听端点（未 accept 的作业立即失效；线程在 ``accept`` 处退出并清理）。"""
        try:
            self._listener.close()
        except OSError:
            pass


#: 活着的 socket 作业：token → SocketJob（一次性；完成的留最近若干条供查状态）。
JOBS: dict[str, SocketJob] = {}


def register_job(job: SocketJob) -> None:
    """登记作业（token → job）；顺手裁掉老完成的条目（只留最近 32 条供查状态）。"""
    with LOCK:
        JOBS[job.token] = job
        finished = [token for token, item in JOBS.items() if item.done]
        for token in finished[:-32]:
            JOBS.pop(token, None)


def export_socket(
    array: NDArray[np.generic], *, session_id: str, field: str, requested: str | None
) -> dict:
    """socket export：后台线程等 agent 亮 token 后把 header+raw bytes 发出。"""
    values = np.ascontiguousarray(array)
    nbytes = int(values.nbytes)
    if nbytes == 0:
        raise TransportError(MISMATCH, f"{field!r} 当前为空数组（0 字节），没有可 export 的数据")
    endpoint = endpoint_path()
    token = secrets.token_hex(16)
    header = {
        "token": token,
        "direction": "export",
        "shape": [int(value) for value in values.shape],
        "dtype": np.dtype(values.dtype).name,
        "nbytes": nbytes,
    }
    job = SocketJob(
        endpoint=endpoint,
        token=token,
        direction="export",
        header=header,
        payload=values.tobytes(),
        receiver=None,
        session_id=session_id,
        timeout=SOCKET_TIMEOUT,
    )
    register_job(job)
    return describe(
        KIND_SOCKET,
        requested,
        direction="export",
        shape=values.shape,
        dtype=values.dtype,
        nbytes=nbytes,
        endpoint=endpoint,
        token=token,
    )


def import_socket(
    *,
    dtype: object,
    receiver: Callable[[NDArray[np.generic]], None],
    session_id: str,
    field: str,
) -> dict:
    """socket import：tool 回 endpoint+token；agent 连上来发送后，``receiver`` 收到数组。

    shape/nbytes 在描述符里是 ``None``——它们由 agent 的连接头部给出（服务端按 dtype 与
    载荷上限校验，最终形状由目标场的写入口把关）。
    """
    endpoint = endpoint_path()
    token = secrets.token_hex(16)
    header = {"token": token, "direction": "import", "dtype": np.dtype(dtype).name}
    job = SocketJob(
        endpoint=endpoint,
        token=token,
        direction="import",
        header=header,
        payload=None,
        receiver=receiver,
        session_id=session_id,
        timeout=SOCKET_TIMEOUT,
    )
    register_job(job)
    return describe(
        KIND_SOCKET,
        KIND_SOCKET,
        direction="import",
        shape=None,
        dtype=dtype,
        nbytes=None,
        endpoint=endpoint,
        token=token,
    )


def recv_export(endpoint: object, token: object, *, timeout: float = SOCKET_TIMEOUT) -> NDArray:
    """client 侧：连 socket 端点收一次 export（先亮 token，再收头部 + raw bytes）。"""
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
        connection.settimeout(float(timeout))
        connect(connection, str(endpoint))
        send_header(connection, {"token": str(token), "direction": "export"})
        header, tail = recv_header(connection)
        check_token(header, str(token))
        if str(header.get("direction", "")) != "export":
            raise TransportError(BAD_KIND, f"头部方向 {header.get('direction')!r} 不是 export")
        payload = recv_payload(connection, int(header["nbytes"]), tail)
    view = np.frombuffer(payload, dtype=np.dtype(header["dtype"]))
    return view.reshape(tuple(int(value) for value in header["shape"])).copy()


def send_import(
    endpoint: object, token: object, array: object, *, timeout: float = SOCKET_TIMEOUT
) -> dict:
    """client 侧：连 socket 端点把数组发一次（raw bytes；头部带 token/shape/dtype/方向）。"""
    values = np.ascontiguousarray(array)
    header = {
        "token": str(token),
        "direction": "import",
        "shape": [int(value) for value in values.shape],
        "dtype": np.dtype(values.dtype).name,
        "nbytes": int(values.nbytes),
    }
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
        connection.settimeout(float(timeout))
        connect(connection, str(endpoint))
        send_header(connection, header)
        connection.sendall(values.tobytes())
    return header


def job_status(token: object) -> dict:
    """socket 作业状态（测试/诊断用；未知 token 即 :class:`TransportError`）。"""
    job = JOBS.get(str(token))
    if job is None:
        raise TransportError(NOT_FOUND, f"未登记的 socket 作业 token {token!r}")
    received = job.received
    return {
        "token": job.token,
        "direction": job.direction,
        "done": bool(job.done.is_set()),
        "error": (
            None if job.error is None else {"code": job.error.code, "message": job.error.message}
        ),
        "received_shape": None if received is None else [int(value) for value in received.shape],
        "received_bytes": 0 if received is None else int(received.nbytes),
    }


def wait_job(token: object, timeout: float = SOCKET_TIMEOUT) -> bool:
    """等一条 socket 作业结束（回 ``done``；超时回 False，不抛）。"""
    job = JOBS.get(str(token))
    if job is None:
        raise TransportError(NOT_FOUND, f"未登记的 socket 作业 token {token!r}")
    return bool(job.done.wait(float(timeout)))


def pending_jobs() -> tuple[str, ...]:
    """尚未结束的 socket 作业 token（诊断/收尾用）。"""
    with LOCK:
        return tuple(token for token, job in JOBS.items() if not job.done.is_set())


def cancel_session(session_id: str) -> list[str]:
    """取消该会话在途的 socket 作业，回 token 清单（幂等；供 :mod:`._lifecycle` 组合）。"""
    cancelled: list[str] = []
    with LOCK:
        for token, job in list(JOBS.items()):
            if job.session_id == session_id and not job.done.is_set():
                job.cancel()
                cancelled.append(token)
    return cancelled
