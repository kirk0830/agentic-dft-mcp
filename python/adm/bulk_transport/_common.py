"""bulk transport 的公共面：常量、错误、能力探测、选路、段名与描述符。

本文件只依赖 numpy + 标准库（**禁** import ``adm.mcp`` / ``mcp``）：agent 在自己进程里
可直接用本包的全部助手（ADR-0046 D4，client 优先）。
"""

from __future__ import annotations

import os
import stat
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Sequence

#: shm 挂载点（tmpfs，纯 RAM）。段名与清扫都只在这个命名空间里活动。
SHM_ROOT = "/dev/shm"
#: 段/端点名前缀（namespace 隔离：本模块只碰 ``adm-`` 开头的条目）。
NAME_PREFIX = "adm-"
#: socket 监听目录名（``$XDG_RUNTIME_DIR/adm`` 或 ``~/.cache/adm``，0700）。
SOCKET_SUBDIR = "adm"
#: socket 一次性 token 的缺省等待上限（秒）。
SOCKET_TIMEOUT = 60.0
#: 头部行上限（token/shape/dtype/方向；正常 <200 字节）。
HEADER_LIMIT = 4096
#: socket import 的单次载荷上限（内存护栏；超过一律拒绝，不静默截断）。
PAYLOAD_CAP = 4 * 1024**3

#: 两种 transport kind（缺省语义见 :func:`choose_kind`）。
KIND_SHM = "shm"
KIND_SOCKET = "socket"
KINDS = (KIND_SHM, KIND_SOCKET)

#: 载荷键（ADR-0046 D3）：``push_field`` 只认这两个键进 bulk 通道，
#: 其余 dict 仍是既有内联载荷。``adm.mcp._values`` 复用同一对常量。
SHM_KEY = "shm"
SOCKET_KEY = "socket"

#: 错误 code（进 metadata ``error.code``，与 ``adm.mcp`` 的注册表错误同构）。
UNAVAILABLE = "transport_unavailable"
BAD_KIND = "transport_bad_kind"
BAD_NAME = "transport_bad_name"
BAD_TOKEN = "transport_bad_token"
NOT_FOUND = "transport_not_found"
MISMATCH = "transport_mismatch"
IO_ERROR = "transport_io_error"


class TransportError(RuntimeError):
    """bulk transport 失败：``code`` 机器可读，``message`` 带"下一步该怎么做"。"""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = str(code)
        self.message = str(message)


# --------------------------------------------------------------------------------------
# 能力探测与选路
# --------------------------------------------------------------------------------------


def capacity_bytes() -> int:
    """``/dev/shm`` 当前可用字节（statvfs）；不可读时 0（探测口径，不抛）。"""
    try:
        status = os.statvfs(SHM_ROOT)
    except OSError:
        return 0
    return int(status.f_bavail) * int(status.f_frsize)


def shm_available() -> bool:
    """``/dev/shm`` 是否存在且可读写（容器 64 MB 默认 / 加固运行时 / 无 tmpfs 时为 False）。"""
    try:
        return os.path.isdir(SHM_ROOT) and os.access(SHM_ROOT, os.R_OK | os.W_OK | os.X_OK)
    except OSError:
        return False


def socket_dir() -> str | None:
    """socket 监听目录（owner-only 0700）；建不出来/不是自己的目录即 ``None``。

    优先 ``$XDG_RUNTIME_DIR/adm``（per-user runtime 目录），退路 ``~/.cache/adm``。
    """
    candidates: list[str] = []
    runtime = os.environ.get("XDG_RUNTIME_DIR")
    if runtime:
        candidates.append(os.path.join(runtime, SOCKET_SUBDIR))
    candidates.append(os.path.join(os.path.expanduser("~"), ".cache", SOCKET_SUBDIR))
    for directory in candidates:
        try:
            os.makedirs(directory, mode=0o700, exist_ok=True)
            info = os.stat(directory)
        except OSError:
            continue
        if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid():
            continue
        if not os.access(directory, os.W_OK | os.X_OK):
            continue
        if info.st_mode & 0o077:
            try:
                os.chmod(directory, 0o700)
            except OSError:
                continue
        return directory
    return None


def socket_available() -> bool:
    """socket 退路是否可用（监听目录可建可写）。"""
    return socket_dir() is not None


def probe() -> dict:
    """能力表（进 ``session_status`` 的 ``diagnostics.transport``；探测失败只报 False，不抛）。"""
    shm_ok = shm_available()
    directory = socket_dir()
    return {
        "shm": {
            "available": shm_ok,
            "root": SHM_ROOT,
            "bytes": capacity_bytes() if shm_ok else 0,
            "name_format": f"{NAME_PREFIX}<pid>-<session>-<field>-<seq>",
        },
        "socket": {
            "available": directory is not None,
            "dir": directory or "",
            "header": "token/shape/dtype/direction + raw bytes",
        },
    }


def capability_note() -> str:
    """一句话能力摘要（错误消息里指路用）。"""
    shm_text = (
        "shm 可用（/dev/shm 可用 %d 字节）" % capacity_bytes()
        if shm_available()
        else "shm 不可用（/dev/shm 不存在或不可写）"
    )
    socket_text = (
        f"socket 可用（{socket_dir()}）"
        if socket_available()
        else "socket 不可用（XDG_RUNTIME_DIR 与 ~/.cache/adm 都建不出 0700 目录）"
    )
    return f"{shm_text}；{socket_text}"


def choose_kind(requested: str | None, nbytes: int) -> str:
    """按请求偏好 + 能力 + 尺寸预算选实际 kind（``shm`` 优先，超额/不可用退 socket）。

    ``requested`` 是**偏好**不是命令：请求 shm 但单场超过可用容量一半、或 shm 不可用时
    自动走 socket；两者都不可用/都放不下即显式 :class:`TransportError`（禁静默降级）。
    """
    if requested not in (None, KIND_SHM, KIND_SOCKET):
        raise TransportError(
            BAD_KIND,
            f"未知 transport {requested!r}：只支持 'shm' / 'socket'（缺省 None = 内联/句柄现行为）",
        )
    size = int(nbytes)
    if requested == KIND_SOCKET:
        if socket_available():
            return KIND_SOCKET
        if shm_available():
            return KIND_SHM
        raise TransportError(
            UNAVAILABLE,
            f"请求 socket 但 unix socket 与 shm 都不可用：{capability_note()}。"
            "先看 session_status 的 diagnostics.transport；没有 bulk 通道时只能用缺省 inspect_field"
            "（超 4096 元素只回句柄）",
        )
    if shm_available() and size <= capacity_bytes() // 2:
        return KIND_SHM
    if socket_available():
        return KIND_SOCKET
    if shm_available():
        raise TransportError(
            UNAVAILABLE,
            f"单场 {size} 字节超过 /dev/shm 可用容量（{capacity_bytes()} 字节）的一半，"
            f"而 unix socket 不可用：{capability_note()}。缩小场/释放 /dev/shm 后重试，"
            "或改用缺省 inspect_field（超阈值只回句柄）",
        )
    raise TransportError(
        UNAVAILABLE,
        f"shm 与 unix socket 都不可用，bulk transport 建不起来：{capability_note()}。"
        "退路是缺省 inspect_field（超 4096 元素只回句柄）+ 小数组内联；不要假设会自动降级",
    )


# --------------------------------------------------------------------------------------
# 段名与描述符
# --------------------------------------------------------------------------------------


def segment_name(session_id: str, field: str, seq: int = 0) -> str:
    """export 段名：``adm-<pid>-<sid>-<field>-<seq>``（pid = 建段进程，供启动清扫判活）。"""
    return f"{NAME_PREFIX}{os.getpid()}-{session_id}-{field}-{int(seq)}"


def valid_name(name: object) -> bool:
    """是不是本模块命名空间的合法段名/端点名（``adm-`` 前缀、不含路径分隔符）。"""
    text = str(name)
    return bool(text) and text.startswith(NAME_PREFIX) and "/" not in text and len(text) < 128


def owner_pid(name: object) -> int | None:
    """段名里的建段进程 pid（``adm-<pid>-...``）；不符合命名约定即 ``None``。"""
    text = str(name)
    if not text.startswith(NAME_PREFIX):
        return None
    parts = text.split("-")
    if len(parts) < 2:
        return None
    try:
        return int(parts[1])
    except ValueError:
        return None


def describe(
    kind: str,
    requested: str | None,
    *,
    direction: str,
    shape: Sequence[int] | None,
    dtype: object,
    nbytes: int | None,
    name: str | None = None,
    endpoint: str | None = None,
    token: str | None = None,
) -> dict:
    """transport 描述符（metadata 的 ``transport`` 键）：kind + 名字/端点 + shape/dtype/nbytes。"""
    record: dict = {
        "kind": kind,
        "requested": requested or kind,
        "direction": str(direction),
        "shape": None if shape is None else [int(value) for value in shape],
        "dtype": np.dtype(dtype).name,
        "nbytes": None if nbytes is None else int(nbytes),
    }
    if name is not None:
        record["name"] = str(name)
    if endpoint is not None:
        record["endpoint"] = str(endpoint)
    if token is not None:
        record["token"] = str(token)
    return record
