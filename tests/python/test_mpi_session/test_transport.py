"""M3a transport 门：READY 握手 / PING token / 回复 op 校验 / 状态带分级 / SHUTDOWN 退出 0。

真实 server 用例走 `conftest`（serial 与 `mpirun -n2/4`）；错误分类（ERROR 帧 / 回复 op 不符 /
半帧 EOF / 超时）另用进程内的 stub Unix socket 服务器确定性验证——transport 只认字节，不需要
真 server 就能钉这些分界。
"""

from __future__ import annotations

import os
import shutil
import socket
import tempfile
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager

import numpy as np
import pytest

from adm import rpc
from adm.rpc import ops
from adm.session._mpi import (
    KERNEL_STATUS_MAX,
    SEMANTIC_STATUS_BAND,
    ProtocolAbortError,
    RpcStatusError,
    RpcTimeoutError,
    Transport,
    is_hot_op,
    require_status_ok,
)

LATTICE = np.array([8.0, 0.0, 0.0, 0.0, 8.0, 0.0, 0.0, 0.0, 8.0])
K_CART = np.array([0.31, -0.47, 0.23])
ANGULAR = np.array([0, 0, 1], dtype=np.int32)


# ---- stub server：把 transport 的错误分类与真 server 解耦 -------------------------------


@contextmanager
def stub_transport(response: bytes, hold: float = 0.2) -> Iterator[Transport]:
    """拉起一个只回固定字节（或干脆不回）的 Unix socket stub，返回连上它的 Transport。"""
    directory = tempfile.mkdtemp(prefix="adm-stub-")
    path = os.path.join(directory, "s.sock")
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(path)
    server.listen(1)

    def serve() -> None:
        try:
            connection, _address = server.accept()
        except OSError:
            return
        with connection:
            connection.recv(4096)
            if response:
                connection.sendall(response)
            time.sleep(hold)

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    client = Transport.connect(path, timeout=5.0, rpc_timeout=0.3)
    try:
        yield client
    finally:
        client.close()
        thread.join(2.0)
        server.close()
        shutil.rmtree(directory, ignore_errors=True)


def error_frame(status: int = 7, message: str = "boom") -> bytes:
    return rpc.write_frame(ops.OP_ERROR, rpc.encode_error(status, message))


# ---- 错误分类（stub，确定性） -----------------------------------------------------------


def test_error_frame_is_protocol_abort() -> None:
    with stub_transport(error_frame()) as transport:
        with pytest.raises(ProtocolAbortError) as caught:
            transport.request(ops.OP_FETCH_METADATA, [])
    assert caught.value.status == 7
    assert "boom" in caught.value.message
    assert caught.value.recoverable is False


def test_reply_op_mismatch_is_protocol_error() -> None:
    # PONG 帧当作 SHUTDOWN 的回复：reply op 校验必须抓住（锁步流的应答配对不成立）。
    pong = rpc.write_frame(ops.OP_PONG, rpc.encode_payload(ops.OP_PONG, [1]))
    with stub_transport(pong) as transport:
        with pytest.raises(rpc.ProtocolError):
            transport.call(ops.OP_SHUTDOWN, [])


def test_half_frame_eof_is_connection_error() -> None:
    # 声明 12 字节帧体但只给 4 字节（半帧）⇒ 流不可恢复，包成 ConnectionError。
    with stub_transport(b"\x0c\x00\x00\x00\x00\x00\x00\x00\x92\x94\x81\x90") as transport:
        with pytest.raises(ConnectionError):
            transport.call(ops.OP_FETCH_METADATA, [])


def test_no_reply_is_rpc_timeout() -> None:
    # stub 保持连接但不回字节，且活过客户端 rpc_timeout（0.3s）⇒ 只会是超时，不是 EOF。
    with stub_transport(b"", hold=1.0) as transport:
        with pytest.raises(RpcTimeoutError):
            transport.call(ops.OP_SHUTDOWN, [])


# ---- 状态带分级（纯函数） ---------------------------------------------------------------


def test_require_status_ok_bands() -> None:
    assert require_status_ok(ops.OP_INIT, (0, [], "")) == (0, [])
    # 热点 op 的 status 落核枚举值域（0..7；7 = DavidsonStatus.NOT_CONVERGED，ADR-0083 D3）
    # ＝结果（如 Davidson 未收敛），不是错误。
    assert require_status_ok(ops.OP_RAYLEIGH_RITZ, (3, ["x"], "")) == (3, ["x"])
    assert require_status_ok(ops.OP_EIGENSOLVE, (7, ["c", 1, "r"], "")) == (7, ["c", 1, "r"])
    assert KERNEL_STATUS_MAX == 7 and is_hot_op(ops.OP_RAYLEIGH_RITZ)
    # 热点 op 的语义拒绝带（0x0100 起）⇒ 可恢复异常。
    with pytest.raises(RpcStatusError) as hot:
        require_status_ok(ops.OP_FETCH_FIELD, (SEMANTIC_STATUS_BAND, [], "未备料"))
    assert hot.value.recoverable is True and hot.value.status == SEMANTIC_STATUS_BAND
    # 生命周期/数据面非零状态不是核枚举值，一律判为可恢复拒绝。
    with pytest.raises(RpcStatusError):
        require_status_ok(ops.OP_INIT, (2, [], "INIT 只能一次"))
    with pytest.raises(RpcStatusError):
        require_status_ok(ops.OP_PUSH_FIELD, (0x0101, [], "参数域不符"))


# ---- 真实 server：serial -----------------------------------------------------------------


def test_serial_ready_and_ping(serial_server) -> None:
    process = serial_server
    assert process.server_version
    assert os.path.exists(process.socket_path)
    assert len(os.fsencode(process.socket_path)) <= 107
    process.transport.ping(0xDEADBEEFCAFE)
    process.transport.ping(0)


def test_hello_nrank_mismatch_rejected(serial_server) -> None:
    process = serial_server
    with pytest.raises(rpc.ProtocolError):
        process.transport.hello(expect_nrank=2)
    process.ping(5)  # 客户端侧校验失败不影响连接


def test_reply_op_validation_on_live_server(serial_server) -> None:
    process = serial_server
    with pytest.raises(rpc.ProtocolError):
        process.transport.call(ops.OP_PING, [1])  # 控制帧不走回复位


def test_status_band_recoverable_on_live_server(serial_server) -> None:
    process = serial_server
    reply = process.transport.call(ops.OP_FETCH_FIELD, [ops.FIELD_RHO_G, -1])
    assert reply[0] == SEMANTIC_STATUS_BAND
    with pytest.raises(RpcStatusError):
        require_status_ok(ops.OP_FETCH_FIELD, reply)
    process.ping(11)  # 语义拒绝可恢复：连接与驻留态存活


def test_kernel_status_passthrough_on_live_server(serial_server) -> None:
    """热点 op 的 status 落核枚举 0..7 ⇒ `require_status_ok` 放行（不是错误）。"""
    process = serial_server
    transport = process.transport
    assert transport.call(ops.OP_INIT, [1])[0] == 0
    assert transport.call(ops.OP_SETUP, [LATTICE, 1.0, K_CART])[0] == 0
    assert transport.call(ops.OP_PREPARE_EIGENSOLVE, [2, 2])[0] == 0
    assert transport.call(ops.OP_PREPARE_KB, [ANGULAR, 2])[0] == 0
    reply = transport.call(ops.OP_RAYLEIGH_RITZ, [0, 2])
    assert 0 < reply[0] <= KERNEL_STATUS_MAX, reply
    assert require_status_ok(ops.OP_RAYLEIGH_RITZ, reply)[0] == reply[0]


def test_serial_shutdown_exits_zero(serial_server) -> None:
    process = serial_server
    assert process.shutdown() == 0
    assert process.returncode == 0


# ---- 真实 server：mpirun -n 2/4 ------------------------------------------------------------


@pytest.mark.parametrize("ranks", [2, 4])
def test_mpi_ready_handshake_and_shutdown(server_factory, ranks: int) -> None:
    process = server_factory(ranks=ranks)
    assert process.server_version
    process.transport.ping(11)  # HELLO 已校验 nrank == ranks
    assert process.shutdown() == 0


def test_mpi_status_band_recoverable(server_factory) -> None:
    process = server_factory(ranks=2)
    reply = process.transport.call(ops.OP_FETCH_FIELD, [ops.FIELD_RHO_G, -1])
    assert reply[0] == SEMANTIC_STATUS_BAND
    process.ping(43)
    assert process.shutdown() == 0
