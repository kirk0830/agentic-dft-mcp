"""锁步 RPC 传输（ADR-0041 D1/D6）：Unix domain socket、**纯 socket 零 MPI**。

本模块只依赖标准库 + `adm.rpc`（无 `_core` / numpy / mpi4py），可被 16c MCP server 直接复用。

客户端只持一条 `AF_UNIX`/`SOCK_STREAM` 连接，一次一问一答（v1 无 pipelining ⇒ 无 request-id）：
`write_frame` → 读 8 字节 length 前缀 → 按 length 读帧体 → `read_frame_head` → 校验回复 op → `decode_reply`。
编解码全部复用 `adm.rpc`（M1 冻结面：帧 `[u64 len][u32 op]`、op 表、msgpack payload）。

错误分级（卡 §「接口契约」+ M1 §B2 + M2b/M2c/M2d 冻结面）：

- **可恢复语义拒绝**：回复 `status != 0`（热点/数据面 `0x0100` 就绪门 / `0x0101` 参数域；生命周期
  `1`/`2`/`3`）⇒ `require_status_ok` 抛 `RpcStatusError`，**连接与 server 驻留态仍然存活**。
- **核状态透传**：热点 op 的 status 落 serial `_core` 枚举值域 `0..7`（F9；7 = NOT_CONVERGED）
  是**结果**（如 Davidson 未收敛），不是错误——`require_status_ok` 放行，由调用方按原语面语义消费；
  核结果态可携带结果字段（`[status, 字段…]`），错误/拒绝才是 `[status, message]`。
- **协议 ABORT 判死**：收到 `OP_ERROR` 帧 ⇒ `ProtocolAbortError`（server 随后非零退出），与上面的
  可恢复拒绝分界；EOF / 半帧 / 超时 ⇒ `ConnectionError` / `RpcTimeoutError`（锁步流已不可续）。
"""

from __future__ import annotations

import socket
import time
from collections.abc import Sequence

from adm import rpc
from adm.rpc import ops

#: 核状态枚举上限（`DavidsonStatus` 值域 0..7〔7 = NOT_CONVERGED，ADR-0083 D3〕，其余 0..6；
#: ADR-0041 F9「serial `_core` 枚举映射」）：热点 op 的 status 在此区间是**结果**，不是错误。
KERNEL_STATUS_MAX = 7
#: 服务端语义拒绝带起点（M2c 冻结：0x0100 就绪门 / 0x0101 参数域），与核枚举值域不相交。
SEMANTIC_STATUS_BAND = 0x0100
#: 热点 op 区间（0x02xx）——只有这些 op 的 status 允许是核枚举值。
HOT_OP_FIRST = 0x0200
HOT_OP_LAST = 0x02FF

#: 建连总预算与重试间隔（READY 行在 `listen()` 之后打印，晚到只需排队，故间隔可短）。
CONNECT_TIMEOUT = 60.0
CONNECT_RETRY_DELAY = 0.02
#: 单次 RPC 的默认宽裕超时（长算例：大网格 eigensolve 可能数十秒）。
DEFAULT_RPC_TIMEOUT = 600.0


class RpcTimeoutError(RuntimeError):
    """单次 RPC 在超时预算内未收到完整回复（锁步流已失步 ⇒ 该连接不可继续使用）。"""


class RpcStatusError(RuntimeError):
    """可恢复的语义拒绝：status != 0 的回复，**连接与 server 驻留态继续存活**。

    `status` 取服务端冻结值域（热/数据面 `0x0100`/`0x0101`，生命周期 `1`/`2`/`3`）；
    `recoverable` 恒为 True，与 `ProtocolAbortError`（判死）分界。
    """

    def __init__(self, op: int, status: int, message: str = "") -> None:
        super().__init__(f"op 0x{op:04x} 被拒：status=0x{status:04x}{'：' if message else ''}{message}")
        self.op = op
        self.status = status
        self.message = message

    @property
    def recoverable(self) -> bool:
        """语义拒绝可恢复（连接存活）；恒 True。"""
        return True


class ProtocolAbortError(RuntimeError):
    """server 以 `OP_ERROR` 帧终止会话（帧/协议/传输致命错误）⇒ 判死，进程随后非零退出。"""

    def __init__(self, status: int, message: str = "") -> None:
        super().__init__(f"server 协议 ABORT：status=0x{status:04x}：{message}")
        self.status = status
        self.message = message

    @property
    def recoverable(self) -> bool:
        """协议 ABORT 不可恢复；恒 False。"""
        return False


def is_hot_op(op: int) -> bool:
    """该 op 是否属热点原语组（0x02xx，其 status 承载核枚举值）。"""
    return HOT_OP_FIRST <= op <= HOT_OP_LAST


def require_status_ok(op: int, reply: tuple[int, list[object], str]) -> tuple[int, list[object]]:
    """回复 status 判定：核状态透传放行；其余非零 ⇒ `RpcStatusError`（可恢复）。

    返回 `(status, fields)` 供调用方消费（热点 op 的 status 即核状态枚举值）。
    """
    status, fields, message = reply
    if status == 0:
        return status, fields
    if is_hot_op(op) and status <= KERNEL_STATUS_MAX:
        return status, fields
    raise RpcStatusError(op, status, message)


class Transport:
    """单连接锁步 RPC 传输（连接所有权在此；进程生命周期归 `process.ServerProcess`）。"""

    def __init__(
        self,
        sock: socket.socket,
        socket_path: str = "",
        max_frame_bytes: int = ops.DEFAULT_MAX_FRAME_BYTES,
        rpc_timeout: float = DEFAULT_RPC_TIMEOUT,
    ) -> None:
        self._sock = sock
        self.socket_path = socket_path
        self.max_frame_bytes = max_frame_bytes
        self.rpc_timeout = rpc_timeout
        self._sock.settimeout(rpc_timeout)
        self._closed = False

    # ---- 建连 -------------------------------------------------------------------
    @classmethod
    def connect(
        cls,
        socket_path: str,
        timeout: float = CONNECT_TIMEOUT,
        rpc_timeout: float = DEFAULT_RPC_TIMEOUT,
        max_frame_bytes: int = ops.DEFAULT_MAX_FRAME_BYTES,
    ) -> Transport:
        """带重试的建连（READY 已打印但 `accept` 尚未排空 backlog / 文件暂未可见时不致命）。"""
        deadline = time.monotonic() + timeout
        last: OSError | None = None
        while True:
            client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                client.settimeout(max(min(timeout, 5.0), 0.05))
                client.connect(socket_path)
            except (FileNotFoundError, ConnectionRefusedError, TimeoutError) as error:
                # listen 已成功（READY 已打印）但 socket 文件暂不可见/backlog 未排空：可重试。
                last = error
                client.close()
                if time.monotonic() >= deadline:
                    raise ConnectionError(
                        f"{timeout}s 内无法连上 server socket {socket_path!r}：{last}"
                    ) from last
                time.sleep(CONNECT_RETRY_DELAY)
                continue
            except OSError as error:
                # 路径过长/EINVAL 等：重试无意义，立即判失败。
                client.close()
                raise ConnectionError(f"连接 server socket {socket_path!r} 失败：{error}") from error
            return cls(client, socket_path, max_frame_bytes, rpc_timeout)

    def settimeout(self, rpc_timeout: float) -> None:
        """改单次 RPC 超时（`None` = 阻塞等待）。"""
        self.rpc_timeout = rpc_timeout
        self._sock.settimeout(rpc_timeout)

    # ---- 字节层 -----------------------------------------------------------------
    def read_exact(self, count: int) -> bytes:
        """读满 count 字节；EOF ⇒ `ConnectionError`，超时 ⇒ `RpcTimeoutError`。"""
        chunks = bytearray()
        while len(chunks) < count:
            try:
                chunk = self._sock.recv(count - len(chunks))
            except TimeoutError as error:
                raise RpcTimeoutError(
                    f"RPC 超时（{self.rpc_timeout}s）未收满 {count} 字节（已收 {len(chunks)}）"
                ) from error
            except OSError as error:
                raise ConnectionError(f"socket 读失败：{error}") from error
            if not chunk:
                raise ConnectionError(f"server 提前关闭连接（已收 {len(chunks)} / {count} 字节）")
            chunks.extend(chunk)
        return bytes(chunks)

    def send_frame(self, op: int, payload: bytes) -> None:
        frame = rpc.write_frame(op, payload, self.max_frame_bytes)
        try:
            self._sock.sendall(frame)
        except TimeoutError as error:
            raise RpcTimeoutError(f"RPC 发送超时（{self.rpc_timeout}s）") from error
        except OSError as error:
            raise ConnectionError(f"socket 写失败：{error}") from error

    def send_raw(self, data: bytes) -> None:
        """直接写原始字节：只给**协议测试**用（造半帧 / 畸形帧 / 故意让 server 阻塞）。

        生产路径一律走 `send_frame`（它负责帧编码与 cap 校验）。
        """
        try:
            self._sock.sendall(data)
        except TimeoutError as error:
            raise RpcTimeoutError(f"RPC 发送超时（{self.rpc_timeout}s）") from error
        except OSError as error:
            raise ConnectionError(f"socket 写失败：{error}") from error

    def recv_frame(self) -> tuple[int, memoryview]:
        """读一整帧：8 字节 length 前缀 → 帧体 → `read_frame_head`（半帧封成 `ConnectionError`）。"""
        prefix = self.read_exact(ops.FRAME_LENGTH_BYTES)
        try:
            length = rpc.read_frame_length(prefix, self.max_frame_bytes)
        except rpc.FrameError as error:
            raise ConnectionError(f"帧长度非法，流不可恢复：{error}") from error
        body = self.read_exact(length)
        try:
            return rpc.read_frame_head(prefix + body, self.max_frame_bytes)
        except rpc.FrameError as error:
            raise ConnectionError(f"帧结构非法，流不可恢复：{error}") from error

    # ---- 请求/回复 ---------------------------------------------------------------
    def request(self, op: int, fields: Sequence[object] = ()) -> tuple[int, memoryview]:
        """发送一座请求帧并读回一座回复帧（`OP_ERROR` ⇒ `ProtocolAbortError`）。"""
        self.send_frame(op, rpc.encode_payload(op, list(fields)))
        reply_op, payload = self.recv_frame()
        if reply_op == ops.OP_ERROR:
            status, message = rpc.decode_error(payload)
            raise ProtocolAbortError(status, message)
        return reply_op, payload

    def call(self, op: int, fields: Sequence[object] = ()) -> tuple[int, list[object], str]:
        """生命周期/热点/数据 op：校验 `reply_op == op | REPLY_BIT` 后解码回复信封。

        返回 `(status, fields, message)`（`status != 0` 时 fields 为空、message 非空）。
        """
        reply_op, payload = self.request(op, fields)
        expected = ops.reply_op(op)
        if reply_op != expected:
            raise rpc.ProtocolError(f"回复 op 不符：期望 0x{expected:08x}，收到 0x{reply_op:08x}")
        return rpc.decode_reply(op, payload)

    def control(self, op: int, fields: Sequence[object], expect_op: int) -> list[object]:
        """控制帧（HELLO/PING/SHUTDOWN）：回复 op 固定、payload 走 `decode_payload`。"""
        reply_op, payload = self.request(op, fields)
        if reply_op != expect_op:
            raise rpc.ProtocolError(f"控制帧回复 op 不符：期望 0x{expect_op:04x}，收到 0x{reply_op:08x}")
        return rpc.decode_payload(expect_op, payload)

    # ---- 控制面快捷方法 -----------------------------------------------------------
    def hello(self, expect_nrank: int) -> str:
        """HELLO 握手：`check_hello_ack` + `nrank == expect_nrank` 校验，返回 server 版本串。"""
        fields = self.control(
            ops.OP_HELLO, [ops.MAGIC, ops.VERSION, ops.ENDIAN_MARKER], ops.OP_HELLO_ACK
        )
        rpc.check_hello_ack(fields)
        version, nrank, flags, server_version = fields
        if nrank != expect_nrank:
            raise rpc.ProtocolError(f"HELLO_ACK nrank={nrank} 与期望 {expect_nrank} 不符")
        if not int(flags) & ops.SERVER_FLAG_ENDIAN_MARKER:
            raise rpc.ProtocolError(f"HELLO_ACK server_flags=0x{int(flags):04x} 缺 endian 已校验位")
        return str(server_version)

    def ping(self, token: int) -> None:
        """PING/PONG 探活：校验 token 原样回带。"""
        fields = self.control(ops.OP_PING, [token], ops.OP_PONG)
        if fields != [token]:
            raise rpc.ProtocolError(f"PONG token 不符：期望 {token}，收到 {fields}")

    def shutdown(self) -> None:
        """SHUTDOWN 请求：收到同 op 空 payload 确认帧后，server 全 rank 干净退出 0。"""
        fields = self.control(ops.OP_SHUTDOWN, [], ops.OP_SHUTDOWN)
        if fields:
            raise rpc.ProtocolError(f"SHUTDOWN 确认帧应无字段，收到 {fields}")

    # ---- 关闭 -------------------------------------------------------------------
    @property
    def closed(self) -> bool:
        """连接是否已关闭。"""
        return self._closed

    def close(self) -> None:
        """关闭连接（幂等；不涉及进程回收）。"""
        if self._closed:
            return
        self._closed = True
        try:
            self._sock.close()
        except OSError:
            pass

    def __enter__(self) -> Transport:
        return self

    def __exit__(self, *_exc_info: object) -> None:
        self.close()
