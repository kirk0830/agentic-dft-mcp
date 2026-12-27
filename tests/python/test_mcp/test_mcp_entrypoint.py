"""16c-5 发布门（一）：``pip install -e .`` 装出来的**入口**能起 server 且 tool 面一致。

这一层测的不是 ``adm.mcp.server`` 的 Python 对象（那在 ``test_mcp_server.py``），而是**打包本身**：

1. 分发元数据在位且版本 = ``0.1.3``（``importlib.metadata``，只读 site-packages 记录）；
2. 控制台脚本 ``agentic-dft-mcp`` 在位（入口点 ``adm.mcp.server:main``）；
3. 真起**子进程**走 stdio 握手：``server_info`` 名字/版本、``tools/list`` 默认 18 个（core 组
   + 无组始终可见 tool + 导航 tool）且 ``select_tool_group`` 解锁全部组后全部名字与顺序逐字等于
   :data:`adm.mcp.server.TOOL_NAMES` + 导航、一次真 ``tools/call`` 回自描述 metadata。

in-process 测试证明不了这两件事：入口脚本是否存在、子进程能否在没有 ``PYTHONPATH`` 的干净环境里
import 到包。故本模块必须真 spawn（代价：一次 python 启动 + 一次握手，无 SCF）。

未 ``pip install -e .`` 的环境（如 abk-py）显式 skip，绝不假装通过——安装步骤见仓库 ``README.md``
「快速开始」。
"""

from __future__ import annotations

import asyncio
import json
import sys
from importlib import metadata
from pathlib import Path

import numpy as np  # noqa: I001,F401  (必须先于 adm；见 mcp_cases 模块 docstring)

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))

import pytest  # noqa: E402

pytest.importorskip("mcp", reason="MCP 端到端测试需要 mcp SDK（子进程 stdio 客户端）")
pytest.importorskip("fastmcp", reason="子进程 server 需要 fastmcp（pip extra: mcp）")

from adm.mcp._visibility import GROUPS as TOOL_GROUPS  # noqa: E402
from adm.mcp.server import SERVER_NAME, TOOL_COUNT, TOOL_NAMES, _SPEC  # noqa: E402
from mcp.client.client import Client  # noqa: E402
from mcp.client.stdio import StdioServerParameters  # noqa: E402

#: 本卡发布版本（pyproject.toml ``[project].version`` 的同一数字）。
EXPECTED_VERSION = "0.1.3"

#: 默认暴露的 tool 数（ADR-0057：core 组 14 + 3 个无组始终可见 tool + 导航 tool）。
_CORE_TOOLS: tuple[str, ...] = tuple(name for name, entry in _SPEC.items() if entry[3] == "core")
_UNGROUPED_TOOLS: tuple[str, ...] = tuple(name for name, entry in _SPEC.items() if not entry[3])
DEFAULT_TOOL_COUNT = len(_CORE_TOOLS) + len(_UNGROUPED_TOOLS) + 1  # + select_tool_group


def _distribution() -> metadata.Distribution:
    """已安装的 ``adm`` 分发（未装则 skip，而不是断言失败）。"""
    try:
        return metadata.distribution("adm")
    except metadata.PackageNotFoundError:
        pytest.skip("adm 未 pip install -e .（安装步骤见 README.md 快速开始）")


def _entry_command() -> str:
    """``agentic-dft-mcp`` 控制台脚本路径（同解释器环境；缺脚本则 skip）。"""
    command = Path(sys.executable).with_name("agentic-dft-mcp")
    if not command.exists():
        pytest.skip(f"缺入口脚本 {command}：先 pip install -e .（见 README.md 快速开始）")
    return str(command)


def test_distribution_version_is_release_version() -> None:
    """分发元数据：名字 ``adm``、版本 ``0.1.3``、可运行依赖含 numpy（打包声明生效）。"""
    distribution = _distribution()
    assert distribution.metadata["Name"].lower().replace("_", "-") == "adm"
    assert distribution.version == EXPECTED_VERSION
    requires = " ".join(distribution.requires or []).lower()
    assert "numpy" in requires, requires
    # 入口点也在分发元数据里（不只是文件系统上的脚本）。
    scripts = {
        entry.name: entry.value
        for entry in distribution.entry_points
        if entry.group == "console_scripts"
    }
    assert scripts.get("agentic-dft-mcp") == "adm.mcp.server:main", scripts


def test_entry_script_handshake_and_tool_list() -> None:
    """子进程 stdio 握手：``server_info`` 对得上，``tools/list`` 与 :data:`TOOL_NAMES` 逐字相同。"""

    async def scenario() -> tuple[str, str, list[str], list[str], dict]:
        parameters = StdioServerParameters(command=_entry_command(), args=[])
        async with Client(parameters) as client:
            info = client.server_info
            name = str(getattr(info, "name", ""))
            version = str(getattr(info, "version", ""))
            listing = await client.list_tools()
            default_names = [tool.name for tool in listing.tools]
            called = await client.call_tool("list_sessions", {})
            text = "".join(
                block.text for block in getattr(called, "content", ())
                if getattr(block, "type", "") == "text"
            )
            await client.call_tool("select_tool_group", {"groups": list(TOOL_GROUPS)})
            unlocked = await client.list_tools()
            return (
                name,
                version,
                default_names,
                [tool.name for tool in unlocked.tools],
                json.loads(text),
            )

    name, version, default_names, unlocked_names, record = asyncio.run(scenario())
    assert name == SERVER_NAME == "adm-scf"
    assert version == EXPECTED_VERSION
    # 默认只暴露 core 组 14 个 + 3 个无组始终可见 tool + 导航 tool select_tool_group；
    # 解锁全部组后才是 TOOL_COUNT 个 _SPEC tool + 导航。
    assert len(default_names) == DEFAULT_TOOL_COUNT
    assert set(default_names) == set(_CORE_TOOLS) | set(_UNGROUPED_TOOLS) | {"select_tool_group"}
    assert len(unlocked_names) == TOOL_COUNT + 1
    assert tuple(unlocked_names) == TOOL_NAMES + ("select_tool_group",)
    # 一次真 agent 调用：返回值是自描述 metadata（不是裸标量），证明子进程里装了真东西。
    assert record["schema_version"] == "1"
    assert record["quantity"] == "sessions"
    assert record["data"] == {"sessions": []}


def test_entry_script_runs_outside_repository(tmp_path: Path) -> None:
    """干净 cwd（无 ``PYTHONPATH``、无仓库相对路径）也能起服务：包确实装进了环境。"""

    async def scenario() -> int:
        parameters = StdioServerParameters(command=_entry_command(), args=[], cwd=str(tmp_path))
        async with Client(parameters) as client:
            listing = await client.list_tools()
            return len(listing.tools)

    assert asyncio.run(scenario()) == DEFAULT_TOOL_COUNT


def test_entry_module_entrypoint_matches_console_script() -> None:
    """``python -m adm.mcp`` 与 ``agentic-dft-mcp`` 是同一函数（同一 transport 缺省 stdio）。"""
    from adm.mcp import __main__ as module_entry
    from adm.mcp import server

    assert module_entry.main is server.main
