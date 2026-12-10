"""adm.session._mpi —— Stage M 的 MPI 后端客户端（transport + 进程生命周期）。

本包是**纯 socket 零 MPI**（ADR-0041 F-RUNTIME）：客户端不 import mpi4py，只持一条 Unix domain
socket 锁步连接；server 侧由 `mpirun -n P adm_compute_server` 拉起并归本包管理进程。

- `transport.Transport` —— 锁步 RPC（帧编解码复用 `adm.rpc`）+ 状态带/ABORT 分级异常。
- `process.ServerProcess` —— mpirun 子进程生命周期（READY 握手 / SHUTDOWN 升级 / zombie 回收 /
  退出码 0/1/2 映射）。

原语面（MpiSession 同形 facade）与布局桥不在本包，归 M3b；threads seam 归 M3c。
"""

from __future__ import annotations

from . import process, transport
from .process import (
    DEFAULT_SERVER_BIN,
    EXIT_OK,
    EXIT_PROTOCOL,
    EXIT_USAGE,
    SOCKET_PATH_MAX_BYTES,
    ServerDeadError,
    ServerProcess,
    ServerStartupError,
    ServerUsageError,
    default_socket_path,
    exit_code_meaning,
    exit_error,
    mpirun_path,
)
from .transport import (
    KERNEL_STATUS_MAX,
    SEMANTIC_STATUS_BAND,
    ProtocolAbortError,
    RpcStatusError,
    RpcTimeoutError,
    Transport,
    is_hot_op,
    require_status_ok,
)

__all__ = [
    "DEFAULT_SERVER_BIN",
    "EXIT_OK",
    "EXIT_PROTOCOL",
    "EXIT_USAGE",
    "KERNEL_STATUS_MAX",
    "SEMANTIC_STATUS_BAND",
    "SOCKET_PATH_MAX_BYTES",
    "ProtocolAbortError",
    "RpcStatusError",
    "RpcTimeoutError",
    "ServerDeadError",
    "ServerProcess",
    "ServerStartupError",
    "ServerUsageError",
    "Transport",
    "default_socket_path",
    "exit_code_meaning",
    "exit_error",
    "is_hot_op",
    "mpirun_path",
    "process",
    "require_status_ok",
    "transport",
]
