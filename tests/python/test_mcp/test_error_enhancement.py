"""B4：Error response 增强（``suggestion`` 字段 + ``ERROR_SUGGESTIONS`` 映射）。"""

from __future__ import annotations

from adm.mcp._data import ERROR_SUGGESTIONS
from adm.mcp._wiring import tool_error


def test_error_metadata_carries_suggestion_for_known_code() -> None:
    """未知会话错误带 suggestion，内容来自 ERROR_SUGGESTIONS。"""
    record = tool_error("inspect_field", "unknown_session", "session 不在表内")
    assert record["error"]["code"] == "unknown_session"
    assert record["error"]["suggestion"] == ERROR_SUGGESTIONS["unknown_session"]
    assert "init_session" in record["error"]["suggestion"]


def test_error_suggestion_table_covers_common_codes() -> None:
    """映射表覆盖 6 类常见解析错误，值均为非空中文提示。"""
    expected = {
        "unknown_session",
        "group_not_ready",
        "bad_handle",
        "unknown_field",
        "missing_index",
        "read_only_field",
    }
    assert expected <= set(ERROR_SUGGESTIONS)
    assert all(str(text).strip() for text in ERROR_SUGGESTIONS.values())


def test_custom_suggestion_overrides_default() -> None:
    """显式传入的 suggestion 优先于映射表默认值。"""
    record = tool_error(
        "setup",
        "unknown_session",
        "session 不在表内",
        suggestion="先调 list_sessions 确认 id",
    )
    assert record["error"]["suggestion"] == "先调 list_sessions 确认 id"


def test_unknown_code_has_no_suggestion_key() -> None:
    """映射表没有的 code 不硬造 suggestion（错误段保持原形状）。"""
    record = tool_error("setup", "some_unmapped_code", "boom")
    assert record["error"]["code"] == "some_unmapped_code"
    assert "suggestion" not in record["error"]


def test_wired_unknown_session_error_includes_suggestion() -> None:
    """wired 前置守卫返回的 unknown_session 错误也带 suggestion。"""
    from adm.mcp._tools_data import inspect_field  # noqa: PLC0415

    record = inspect_field("s-ghost-wave-b-error", "rho_grid")
    assert record["error"]["code"] == "unknown_session"
    assert record["error"]["suggestion"] == ERROR_SUGGESTIONS["unknown_session"]
