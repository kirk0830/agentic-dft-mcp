"""session registry + ``buf://`` 句柄解析（ADR-0042 D9 / schema §3）。

职责三条，全部是**句柄层**（不含数值、不含 SCF 步骤）：

1. :class:`SessionRegistry` —— ``session_id → Session`` 的强引用表。schema §3 规定它持于
   server 进程（一进程一表），故模块级提供一份缺省表（:func:`default_registry`）+ 同名自由函数
   包装；测试/嵌入式用法自建 :class:`SessionRegistry` 实例以免跨用例污染。
2. 句柄 —— ``buf://session/<session_id>/<field>`` 的构造函数 :func:`make_handle` 与解析函数
   :func:`parse_handle` / :func:`resolve_handle`。句柄是**数据平面**的零拷贝引用（大数组不过
   JSON），跨 session（句柄里的 id 不在本表）与未知场名一律解析失败。
3. 解析失败的类型化错误 :class:`RegistryError`（``code`` 进错误 metadata，供 agent 判定
   "重开会话 / 换字段 / 补索引"），数据平面把它翻成带 affordance 提示的错误 metadata。

**为什么 session_id 是短 id**：server 进程内它只是表键，agent 要在每轮 tool 调用里带着它走
（``buf://session/s3/rho_g``），故用 ``s<序号>`` 而非 uuid；关闭后序号不复用（避免旧句柄指到
新会话）。

**Session 是鸭子类型**（:class:`adm.session.Session` facade 或等价对象）：本层只依赖
``backend`` 属性与各场访问器/写入口，不做 ``isinstance`` 判断——三轨同形面正是这条依赖的保证。
"""

from __future__ import annotations

from ._fields import FIELDS, KPOINT, SPECIES, FieldSpec, reachable

#: 句柄 scheme。``buf`` = 驻留 buffer（数据平面引用，不是文件、不是 URL）。
HANDLE_PREFIX = "buf://session/"

#: 解析失败的 code（进错误 metadata；每个 code 对应一条 affordance 提示）。
UNKNOWN_SESSION = "unknown_session"
UNKNOWN_FIELD = "unknown_field"
INTERNAL_FIELD = "internal_field"
UNREACHABLE_FIELD = "unreachable_field"
MISSING_INDEX = "missing_index"
GROUP_NOT_READY = "group_not_ready"
NO_READER = "no_reader"
READ_ONLY_FIELD = "read_only_field"
SESSION_CLOSED = "session_closed"
BAD_HANDLE = "bad_handle"


class RegistryError(LookupError):
    """句柄/字段解析失败（``code`` 是机器可读分类，``message`` 是给人看的诊断）。"""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def make_handle(session_id: str, field: str) -> str:
    """``(session_id, field)`` → ``buf://session/<id>/<field>``（数据平面引用）。"""
    return f"{HANDLE_PREFIX}{session_id}/{field}"


def parse_handle(handle: str) -> tuple[str, str]:
    """``buf://session/<id>/<field>`` → ``(id, field)``；非本 scheme / 段数不符即 ``RegistryError``。"""
    text = str(handle)
    if not text.startswith(HANDLE_PREFIX):
        raise RegistryError(BAD_HANDLE, f"句柄须形如 buf://session/<id>/<field>，收到 {text!r}")
    parts = text[len(HANDLE_PREFIX):].split("/")
    if len(parts) != 2 or not parts[0] or not parts[1]:
        raise RegistryError(BAD_HANDLE, f"句柄须形如 buf://session/<id>/<field>，收到 {text!r}")
    return parts[0], parts[1]


class SessionRegistry:
    """``session_id → Session`` 强引用表（一进程一表；:meth:`close` 才释放）。

    序号单调递增且不复用：``close`` 之后旧 id 永远查不到（旧句柄报 ``unknown_session``，
    绝不悄悄指到后开的会话）。
    """

    def __init__(self) -> None:
        self._sessions: dict[str, object] = {}
        self._serial = 0

    def __len__(self) -> int:
        return len(self._sessions)

    def open(self, backend: str = "threads", **options: object) -> str:
        """按 ``backend`` 新建 session 并登记（构造参数直传 :class:`adm.session.Session`）。"""
        from adm.session import Session  # 惰性：本层被 facade 反向引用时必须无环

        return self.adopt(Session(backend=backend, **options))

    def adopt(self, session: object, session_id: str | None = None) -> str:
        """登记已构造好的 session（显式 id 只给嵌入方/测试用；缺省发短 id ``s<n>``）。"""
        if session_id is None:
            self._serial += 1
            session_id = f"s{self._serial}"
        elif session_id in self._sessions:
            raise RegistryError(UNKNOWN_SESSION, f"session id {session_id!r} 已存在（不复用）")
        self._sessions[str(session_id)] = session
        return str(session_id)

    def session_ids(self) -> tuple[str, ...]:
        """当前存活的 session id（登记序）。"""
        return tuple(self._sessions)

    def find(self, session_id: str) -> object | None:
        """按 id 取 session（不在表内回 ``None``，不抛——数据平面要自己拼错误 metadata）。"""
        return self._sessions.get(str(session_id))

    def get(self, session_id: str) -> object:
        """按 id 取 session；不在表内即 ``RegistryError``。"""
        session = self.find(session_id)
        if session is None:
            raise RegistryError(
                UNKNOWN_SESSION,
                f"session {session_id!r} 不在本 registry（存活：{list(self.session_ids())}）",
            )
        return session

    def close(self, session_id: str) -> None:
        """注销并释放（委托 session 的 ``close()``：threads/gpu 清驻留，mpi 连 server 一起收）。"""
        session = self.get(session_id)
        # bulk transport 的 export 段随会话消失（ADR-0046 D3：clean/close 时 unlink）。
        from adm import bulk_transport

        bulk_transport.release_session(str(session_id))
        del self._sessions[str(session_id)]
        close = getattr(session, "close", None)
        if callable(close):
            close()
        # 已关闭的 id 不再有 report 可查（计量环随会话消失，不泄漏到后续 id）。
        from ._performance import forget_meter

        forget_meter(str(session_id))

    def resolve(self, session_id: str, field: str) -> tuple[object, FieldSpec]:
        """``(id, field)`` → ``(session, spec)``；未知会话/未知场/内部场/轨不可达一律报错。"""
        session = self.get(session_id)
        return session, usable_spec(session, field)

    def resolve_handle(self, handle: str) -> tuple[object, FieldSpec]:
        """``buf://`` 句柄 → ``(session, spec)``（跨 session / 未知场同 :meth:`resolve`）。"""
        return self.resolve(*parse_handle(handle))


def usable_spec(session: object, field: str) -> FieldSpec:
    """该 session 的数据平面是否可用此场：内部场/未知场/轨不可达三种失败各带提示。"""
    spec = FIELDS.get(str(field))
    if spec is None:
        raise RegistryError(
            UNKNOWN_FIELD,
            f"未登记的驻留场 {field!r}（可用名见 adm.mcp.FIELDS；"
            f"共 {len(FIELDS)} 项，如 rho_g / wfc / evals / vh_g）",
        )
    if spec.internal:
        raise RegistryError(
            INTERNAL_FIELD,
            f"{field!r} 是内核内部 scratch（无公开访问器），不经数据平面暴露："
            "读它只会拿到上一次内核写入的中间量",
        )
    backend = str(getattr(session, "backend", ""))
    if not reachable(spec, backend):
        raise RegistryError(
            UNREACHABLE_FIELD,
            f"{field!r} 在 backend={backend!r} 上不驻留：{spec.hint}",
        )
    return spec


def require_index(spec: FieldSpec, kpoint: int | None, kappa: int | None) -> int | None:
    """索引槽校验：逐 k 场要 ``kpoint``、逐物种场要 ``kappa``（缺则报错，不静默取 0）。"""
    if spec.index == KPOINT:
        if kpoint is None:
            raise RegistryError(
                MISSING_INDEX, f"{spec.name!r} 是逐 k 场（shape {spec.shape}）：须给 kpoint"
            )
        return int(kpoint)
    if spec.index == SPECIES:
        if kappa is None:
            raise RegistryError(
                MISSING_INDEX, f"{spec.name!r} 是逐物种场（shape {spec.shape}）：须给 kappa（物种号）"
            )
        return int(kappa)
    return None


#: server 进程的缺省 registry（schema §3：一进程一表）。嵌入方/测试可自建实例替代。
_DEFAULT = SessionRegistry()


def default_registry() -> SessionRegistry:
    """本进程的缺省 session 表（MCP server 用；测试建议自建实例以免互相污染）。"""
    return _DEFAULT


def open_session(backend: str = "threads", **options: object) -> str:
    """新建 session 并返回其 id（构造参数直传 ``Session``）。"""
    return _DEFAULT.open(backend, **options)


def list_sessions() -> list[str]:
    """当前存活的 session id 列表（登记序；空表即空列表）。"""
    return list(_DEFAULT.session_ids())


def get_session(session_id: str) -> object:
    """按 id 取 session（不在表内即 ``RegistryError``）。"""
    return _DEFAULT.get(session_id)


def close_session(session_id: str) -> None:
    """注销并释放指定 session（幂等性由调用方判定：重复关闭报 ``unknown_session``）。"""
    _DEFAULT.close(session_id)
