"""bulk transport：agent ↔ server 的大数组**零盘**通道（ADR-0046 D3）。

数据平面今天的两条路都不适合大数组：JSON 内联有 4096 元素预算（保护 agent 上下文），
``buf://`` 句柄只在 server 进程内可解析。本包补**双向 bulk 通道**，绕过 JSON 而不放宽阈值：

- **shm 首选**：``/dev/shm``（tmpfs，纯 RAM 零盘损）上的 POSIX 共享内存 + numpy 零拷贝 view。
  段名 ``adm-<pid>-<sid>-<field>-<seq>``（pid = 建段进程），权限 owner-only（0600），
  崩溃残留由 server 启动清扫（按段名里的 pid 判活 + 同 uid 才删）。
- **unix socket 退路**：one-shot listener + raw bytes + 小头部（token/shape/dtype/方向），
  监听目录 owner-only（``$XDG_RUNTIME_DIR/adm`` 或 ``~/.cache/adm``，0700），一次性 token。
- **探测 + 选路**：:func:`probe` 给能力表（进 ``session_status`` 诊断）；
  :func:`choose_kind` 按尺寸预算选路（``nbytes > 可用容量//2`` → socket）；两者皆不可用
  一律 :class:`TransportError` 显式 ``code``——**禁静默降级**。

**两侧共用同一实现**：本包只依赖 numpy + 标准库（无 ``mcp`` / 无 server 依赖），
agent 在自己进程里直接 ``from adm.bulk_transport import attach_export, make_import`` 使用；
server 侧的 ``adm.mcp`` 数据平面也调这里。client 助手：

- :func:`attach_export` —— server export 的段 → 零拷贝 numpy view（用完 :func:`detach`）；
- :func:`make_import` / :func:`import_payload` —— agent 自建段写入（后者直接是 ``push_field``
  的 ``data`` 载荷：段名 + shape/dtype，2-D 场靠它免去形状推断）；
- :func:`recv_export` / :func:`send_import` —— socket 模式的收发。

**生命周期**：export 段每 ``(session, field)`` 一条（重复 export 原地覆盖，旧 view 须重取）；
session ``clean`` / ``close`` 时 :func:`release_session` unlink；import 段由 server 拷出后
**立即 unlink**；server 启动 :func:`sweep_orphans` 清崩溃残留。段创建用 ``track=False``：
清理归本包（启动清扫 + 会话释放），不交给 ``multiprocessing`` 的 resource tracker
（避免解释器退出时打扰 stdio 协议帧）。

分文件：``_common``（常量/错误/探测/选路/命名/描述符）、``_shm``（shm 出口与入口）、
``_socket``（unix socket 退路）、``_lifecycle``（会话释放 + 启动清扫）。本 ``__init__`` 只重导出。
"""

from ._common import (
    BAD_KIND,
    BAD_NAME,
    BAD_TOKEN,
    HEADER_LIMIT,
    IO_ERROR,
    KIND_SHM,
    KIND_SOCKET,
    KINDS,
    MISMATCH,
    NAME_PREFIX,
    NOT_FOUND,
    PAYLOAD_CAP,
    SHM_KEY,
    SHM_ROOT,
    SOCKET_KEY,
    SOCKET_SUBDIR,
    SOCKET_TIMEOUT,
    UNAVAILABLE,
    TransportError,
    capability_note,
    capacity_bytes,
    choose_kind,
    describe,
    owner_pid,
    probe,
    segment_name,
    shm_available,
    socket_available,
    socket_dir,
    valid_name,
)
from ._lifecycle import pid_alive, release_session, sweep_orphans
from ._shm import (
    attach_export,
    consume_import,
    detach,
    detach_all,
    export,
    export_shm,
    import_payload,
    make_import,
)
from ._socket import (
    export_socket,
    import_socket,
    job_status,
    pending_jobs,
    recv_export,
    send_import,
    wait_job,
)

__all__ = [
    "BAD_KIND",
    "BAD_NAME",
    "BAD_TOKEN",
    "HEADER_LIMIT",
    "IO_ERROR",
    "KINDS",
    "KIND_SHM",
    "KIND_SOCKET",
    "MISMATCH",
    "NAME_PREFIX",
    "NOT_FOUND",
    "PAYLOAD_CAP",
    "SHM_KEY",
    "SHM_ROOT",
    "SOCKET_KEY",
    "SOCKET_SUBDIR",
    "SOCKET_TIMEOUT",
    "TransportError",
    "UNAVAILABLE",
    "attach_export",
    "capability_note",
    "capacity_bytes",
    "choose_kind",
    "consume_import",
    "describe",
    "detach",
    "detach_all",
    "export",
    "export_shm",
    "export_socket",
    "import_payload",
    "import_socket",
    "job_status",
    "make_import",
    "owner_pid",
    "pending_jobs",
    "pid_alive",
    "probe",
    "recv_export",
    "release_session",
    "segment_name",
    "send_import",
    "shm_available",
    "socket_available",
    "socket_dir",
    "sweep_orphans",
    "valid_name",
    "wait_job",
]
