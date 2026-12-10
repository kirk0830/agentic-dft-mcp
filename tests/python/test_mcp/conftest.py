"""16c-1 metadata/句柄层单测的 fixture（共享 helper 在唯一命名的 ``mcp_cases``，见其 docstring）。

两个 fixture 刻意保持**函数作用域**：``registry.close`` 会真的释放 session，若复用模块级
session 就会让"关闭后不可用"的断言污染同模块的其它用例。
"""

from __future__ import annotations

import pytest

from mcp_cases import SessionRegistry, make_resident_session


@pytest.fixture()
def registry():
    """每用例一份独立 registry（进程级默认表只给 server 用，测试不碰它）。

    收尾走 ``close`` → 顺带覆盖"registry 注销即 session 释放"的生命周期契约。
    """
    table = SessionRegistry()
    yield table
    for session_id in table.session_ids():
        table.close(session_id)


@pytest.fixture()
def thread_session():
    """setup + 四个 allocate 组的 threads 轨 session（无 forces 组）。"""
    session = make_resident_session()
    yield session
    if not session.closed:
        session.close()


@pytest.fixture()
def session_id(registry, thread_session):
    """已登记进 ``registry`` 的 threads 轨 session id。"""
    return registry.adopt(thread_session)
