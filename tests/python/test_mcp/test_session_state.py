"""Wave D / D4：fastmcp ``SessionProvider`` 会话状态（内存态，per-process）。"""

from __future__ import annotations

import asyncio
import json
import sys
import uuid
from pathlib import Path

import numpy as np  # noqa: I001,F401  (必须先于 adm；见 mcp_cases 模块 docstring)

REPO_ROOT = Path(__file__).resolve().parents[3]
for _extra in (REPO_ROOT / "python", REPO_ROOT / "tests" / "python"):
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

import pytest  # noqa: E402

pytest.importorskip("fastmcp", reason="MCP 端到端测试需要 fastmcp（pip extra: mcp）")

from adm.mcp.server import build_server  # noqa: E402
from fastmcp import Client  # noqa: E402


def _run(coroutine_factory):
    return asyncio.run(coroutine_factory())


def _text(called: object) -> str:
    return "".join(
        block.text
        for block in getattr(called, "content", ())
        if getattr(block, "type", "") == "text"
    )


def test_session_provider_registers_lifecycle_tools() -> None:
    """启用 session_state 后 ``tools/list`` 含 create_session / end_session / 偏好 tool。"""

    async def scenario() -> list[str]:
        async with Client(build_server(session_state=True)) as client:
            return [tool.name for tool in await client.list_tools()]

    names = _run(scenario)
    for name in ("create_session", "end_session", "save_preference", "load_preference"):
        assert name in names


def test_create_session_returns_uuid4() -> None:
    """``create_session()`` 返回 uuid4 字符串。"""

    async def scenario() -> str:
        async with Client(build_server(session_state=True)) as client:
            return _text(await client.call_tool("create_session", {}))

    session_id = _run(scenario)
    parsed = uuid.UUID(session_id)
    assert parsed.version == 4


def test_save_and_load_preference_roundtrip() -> None:
    """``save_preference`` → ``load_preference`` 往返一致。"""

    async def scenario() -> tuple[dict, dict]:
        async with Client(build_server(session_state=True)) as client:
            session_id = _text(await client.call_tool("create_session", {}))
            saved = json.loads(
                _text(
                    await client.call_tool(
                        "save_preference",
                        {"session_id": session_id, "key": "xc", "value": "gga"},
                    )
                )
            )
            loaded = json.loads(
                _text(
                    await client.call_tool(
                        "load_preference",
                        {"session_id": session_id, "key": "xc"},
                    )
                )
            )
            return saved, loaded

    saved, loaded = _run(scenario)
    assert saved == {"status": "saved", "key": "xc"}
    assert loaded == {"key": "xc", "value": "gga"}


def test_load_preference_default_when_key_absent() -> None:
    """未写入的 key 返回调用方给的 default。"""

    async def scenario() -> dict:
        async with Client(build_server(session_state=True)) as client:
            session_id = _text(await client.call_tool("create_session", {}))
            return json.loads(
                _text(
                    await client.call_tool(
                        "load_preference",
                        {"session_id": session_id, "key": "missing", "default": "pw"},
                    )
                )
            )

    assert _run(scenario) == {"key": "missing", "value": "pw"}


def test_load_preference_after_end_session_reports_error() -> None:
    """``end_session`` 后同一 session_id 不可用（返回 invalid_session error 段）。"""

    async def scenario() -> tuple[str, dict]:
        async with Client(build_server(session_state=True)) as client:
            session_id = _text(await client.call_tool("create_session", {}))
            ended = _text(await client.call_tool("end_session", {"session_id": session_id}))
            loaded = json.loads(
                _text(
                    await client.call_tool(
                        "load_preference", {"session_id": session_id, "key": "xc"}
                    )
                )
            )
            return ended, loaded

    ended, loaded = _run(scenario)
    assert ended == "session ended"
    assert loaded["error"]["code"] == "invalid_session"
