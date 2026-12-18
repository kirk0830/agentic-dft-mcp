"""Server 组合：把多个 FastMCP server 挂载到一个主 server（ADR-0057 后续）。

用途：未来拆分 tool 到多个 server（如 prep-server / kernel-server / scf-server），
或用 ``mount`` 挂载第三方 server（如结构分析、可视化）。

当前实现 = :func:`adm.mcp.server.build_server`（无子 server）；挂载逻辑留空，
等真正需要拆分时再加。
"""

from __future__ import annotations

from typing import Any

__all__ = ["build_composed_server"]


def build_composed_server(
    name: str = "adm-composed",
    version: str = "0.1.0",
    *,
    search: bool | None = None,
    session_state: bool | None = None,
    search_max_results: int = 10,
) -> Any:
    """构建组合 server（主 server + 挂载子 server）。

    Args:
        name: 主 server 名（缺省 ``adm-composed``）。
        version: server 版本。
        search: 是否启用 BM25 tool 搜索（``None`` = 读 ``ADM_MCP_SEARCH``，默认关）。
        session_state: 是否注册 fastmcp ``SessionProvider``（``None`` = 读
            ``ADM_MCP_SESSION_STATE``，默认关）。
        search_max_results: 搜索返回条数上限（``search`` 开启时生效）。

    未来扩展：
    - 挂载 docs server（Resource 物理指南独立）
    - 挂载 validation server（性能报告/验证 tool 独立）
    - 挂载第三方 server（如 ASE / pymatgen 结构分析）
    """
    from .server import build_server

    main = build_server(
        name=name,
        version=version,
        search=search,
        session_state=session_state,
        search_max_results=search_max_results,
    )

    # 示例：挂载子 server（未来扩展）
    # docs_server = FastMCP(name="adm-docs")
    # @docs_server.resource("guide://scf")
    # async def scf_guide() -> str:
    #     return "..."
    # main.mount(docs_server, namespace="docs")
    # # docs 的 resource "guide://scf" 变成 "guide://docs/scf"

    return main
