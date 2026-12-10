"""session registry 生命周期 + ``buf://`` 句柄解析（16c-1 卡验收标准 1 的 registry/句柄部分）。

口径（schema §3）：一进程一表；session_id 是短 id 且**不复用**；跨 session（句柄里的 id 不在
本表）与未知场名一律报错 metadata（不是静默返回空数组）。
"""

from __future__ import annotations

import pytest

from adm.mcp import (
    RegistryError,
    SessionRegistry,
    close_session,
    default_registry,
    get_session,
    inspect_field,
    list_sessions,
    make_handle,
    open_session,
    parse_handle,
)
from adm.mcp._registry import BAD_HANDLE, UNKNOWN_SESSION


def test_open_issues_short_ids_in_order(registry: SessionRegistry) -> None:
    """短 id 形如 ``s<n>``（句柄里要带着走，故不用 uuid）；登记序稳定。"""
    first = registry.open()
    second = registry.open()
    assert (first, second) == ("s1", "s2")
    assert registry.session_ids() == ("s1", "s2")
    assert registry.get(first).backend == "threads"
    assert len(registry) == 2


def test_closed_ids_are_never_reused(registry: SessionRegistry) -> None:
    """关闭后旧 id 永远查不到（否则旧句柄会悄悄指到后开的会话）。"""
    first = registry.open()
    registry.close(first)
    second = registry.open()
    assert second != first
    assert registry.find(first) is None
    assert registry.session_ids() == (second,)


def test_close_releases_the_session(registry: SessionRegistry) -> None:
    """``close`` = 注销 + 释放（threads 轨即 clean；``closed`` 置真）。"""
    session_id = registry.open()
    session = registry.get(session_id)
    registry.close(session_id)
    assert session.closed is True


def test_unknown_session_raises_typed_error(registry: SessionRegistry) -> None:
    with pytest.raises(RegistryError) as raised:
        registry.get("s99")
    assert raised.value.code == UNKNOWN_SESSION


def test_adopt_rejects_duplicate_explicit_id(registry: SessionRegistry) -> None:
    session = registry.open()
    with pytest.raises(RegistryError):
        registry.adopt(registry.get(session), session)


def test_handle_round_trip() -> None:
    """句柄 = ``buf://session/<id>/<field>``（数据平面零拷贝引用，不是文件路径）。"""
    handle = make_handle("s3", "rho_g")
    assert handle == "buf://session/s3/rho_g"
    assert parse_handle(handle) == ("s3", "rho_g")


@pytest.mark.parametrize(
    "handle",
    [
        "rho_g",
        "buf://session/s1",
        "buf://session//rho_g",
        "file://session/s1/rho_g",
        "buf://session/s1/rho_g/extra",
    ],
)
def test_malformed_handles_are_rejected(handle: str) -> None:
    with pytest.raises(RegistryError) as raised:
        parse_handle(handle)
    assert raised.value.code == BAD_HANDLE


def test_handle_resolves_to_registered_session(registry: SessionRegistry, thread_session) -> None:
    """同一 registry 内：句柄 → (session, spec) 可解析，且 field 就是句柄里那个。"""
    session_id = registry.adopt(thread_session)
    session, spec = registry.resolve_handle(make_handle(session_id, "rho_g"))
    assert session is thread_session
    assert spec.name == "rho_g"


def test_handle_from_another_registry_is_illegal(registry: SessionRegistry, thread_session) -> None:
    """跨 session（句柄指向别的 registry 的 id）⇒ 错误 metadata，不是空数据。"""
    session_id = registry.adopt(thread_session)
    handle = make_handle(session_id, "rho_g")
    with pytest.raises(RegistryError):
        SessionRegistry().resolve_handle(handle)
    metadata = inspect_field(session_id, "rho_g", registry=SessionRegistry())
    assert metadata["error"]["code"] == UNKNOWN_SESSION
    assert metadata["data"] is None
    assert [item["action"] for item in metadata["affordances"]]


def test_default_registry_free_functions() -> None:
    """进程级表（server 用法）：自由函数包装同名行为，关闭后不可再取。"""
    session_id = open_session()
    try:
        assert session_id in list_sessions()
        assert get_session(session_id).backend == "threads"
        assert default_registry().find(session_id) is not None
    finally:
        close_session(session_id)
    assert session_id not in list_sessions()
