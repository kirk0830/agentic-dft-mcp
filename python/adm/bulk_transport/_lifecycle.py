"""bulk transport 生命周期：会话释放 + 启动清扫（残留治理，ADR-0046 D3）。

- **会话释放**：``clean`` / ``close`` 时 unlink 该会话的 export 段 + 取消在途 socket 作业。
- **启动清扫**：只碰 ``adm-`` 前缀 + 本 uid + 段名里的 pid 已死三条同时成立的残留；
  活着的进程（含本进程）的段一律不动。pid 复用会让极少量真残留被当成活的
  （保守方向：留待下次启动再清）。
"""

from __future__ import annotations

import os

from ._common import NAME_PREFIX, SHM_ROOT, owner_pid, socket_dir
from ._shm import release_entries
from ._socket import cancel_session


def release_session(session_id: str) -> dict:
    """会话 ``clean`` / ``close`` 时调用：unlink 它的 export 段 + 取消在途 socket 作业。"""
    text = str(session_id)
    return {"shm": release_entries(text), "socket": cancel_session(text)}


def pid_alive(pid: int) -> bool:
    """该 pid 是否仍存活（``kill(pid, 0)``；无权限说明进程在，按存活处理）。"""
    if pid == os.getpid():
        return True
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def sweep_dir(directory: str, *, suffix: str) -> list[str]:
    """删该目录里 ``adm-<dead-pid>-*`` 且属于本 uid 的残留（后缀过滤 socket 文件）。"""
    removed: list[str] = []
    try:
        names = os.listdir(directory)
    except OSError:
        return removed
    for name in names:
        if not name.startswith(NAME_PREFIX) or (suffix and not name.endswith(suffix)):
            continue
        pid = owner_pid(name)
        if pid is None or pid_alive(pid):
            continue
        path = os.path.join(directory, name)
        try:
            if os.stat(path).st_uid != os.getuid():
                continue
            os.unlink(path)
        except OSError:
            continue
        removed.append(name)
    return removed


def sweep_orphans() -> dict:
    """server 启动清扫：本命名空间里建段进程已死的残留（shm 段 + socket 文件）。"""
    return {
        "shm": sweep_dir(SHM_ROOT, suffix=""),
        "socket": sweep_dir(socket_dir() or "", suffix=".sock"),
    }
