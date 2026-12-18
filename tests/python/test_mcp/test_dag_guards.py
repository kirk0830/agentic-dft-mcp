"""B2：执行 DAG 守卫（``wired`` 装饰器统一前置 session 存在性检查）。"""

from __future__ import annotations

from adm.mcp import _tools_data
from adm.mcp._tools_data import inspect_field, push_field
from adm.mcp._tools_session import session_status, setup

GHOST_SESSION = "s-ghost-wave-b-dag"


def test_unknown_session_rejected_at_tool_boundary() -> None:
    """未知 session_id 调任意 tool：返回 error.code = unknown_session + suggestion。"""
    records = {
        "inspect_field": inspect_field(GHOST_SESSION, "rho_grid"),
        "push_field": push_field(GHOST_SESSION, "rho_g", [1.0]),
        "session_status": session_status(GHOST_SESSION),
        "setup": setup(GHOST_SESSION),
    }
    for tool_name, record in records.items():
        assert record["error"]["code"] == "unknown_session", (tool_name, record.get("error"))
        assert record["error"]["message"]
        assert record["error"]["suggestion"]
        assert record["provenance"]["tool"] == tool_name
        assert record["data"] is None


def test_unknown_session_does_not_enter_tool_body(monkeypatch) -> None:
    """前置守卫在 tool 内部逻辑之前拦截（内部实现不会被调用）。"""

    def _boom(*args: object, **kwargs: object) -> object:
        raise AssertionError("tool body 不应被调用")

    monkeypatch.setattr(_tools_data, "data_inspect_field", _boom)
    record = _tools_data.inspect_field(GHOST_SESSION, "rho_grid")
    assert record["error"]["code"] == "unknown_session"
