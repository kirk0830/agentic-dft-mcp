"""ADR-0085 D10（W6-2）：GPU 轨直调 ``@wired`` MCP 工具函数的真跑门。

``abk-gpu`` 环境无 ``fastmcp``（仅 ``build_server`` 函数体内 import），但 ``_SPEC`` 里的
工具函数本身不依赖 fastmcp；本模块用直调 bridge 跑完整盒策略链，不经 Client 传输层，
也不 import ``mcp_server_cases``（后者顶层依赖 fastmcp）。

MCP-vs-session 对拍沿用 ``box_strategy_cases`` 的公开入口（``adm.mcp.get_session`` +
公开 ``adm.session`` 顶层函数），零 ``adm.session._*`` 私有导入、零 ``session._impl``。
"""

from __future__ import annotations

import asyncio

import numpy as np  # noqa: I001  (必须先于 adm)
import pytest

pytest.importorskip("cupy", reason="GPU 直调盒策略测试需要 cupy")

from adm.mcp import default_registry  # noqa: E402
from adm.mcp.server import _SPEC  # noqa: E402
from box_strategy_cases import (  # noqa: E402
    FCC_CELL, FCC_POSITIONS, box_e2e, gpu_skip_reason,
)


class DirectBridge:
    """不经 fastmcp Client 的 tool 调用适配：直接分发到 ``_SPEC`` 的 ``@wired`` 函数。"""

    async def call(self, name: str, **arguments: object) -> dict:
        return _SPEC[name][0](**arguments)


def _cleanup() -> None:
    table = default_registry()
    for session_id in table.session_ids():
        table.close(session_id)


@pytest.mark.parametrize("kb_strategy", ["box_uniform", "box_spherical"])
def test_gpu_direct_box_strategy(kb_strategy: str) -> None:
    """GPU 轨两档盒策略：MCP 工具直调全链 + 公开 session 对拍（≤1e-12）。"""
    reason = gpu_skip_reason()
    if reason is not None:
        pytest.skip(reason)
    try:
        result = asyncio.run(
            box_e2e(
                DirectBridge(),
                backend="gpu",
                session_args={},
                cell=FCC_CELL,
                positions=FCC_POSITIONS,
                kb_strategy=kb_strategy,
            )
        )
        ref = asyncio.run(
            box_e2e(
                DirectBridge(),
                backend="threads",
                session_args={},
                cell=FCC_CELL,
                positions=FCC_POSITIONS,
                kb_strategy=kb_strategy,
            )
        )
    finally:
        _cleanup()
    assert result["energy_err"] <= 1e-12
    assert result["force_err"] <= 1e-12
    assert result["stress_err"] <= 1e-12
    # 对称 fcc 两原子位点物理力近零（threads 同几何 force_max 约 6.6e-7 / 3.5e-5）；
    # 旧断言 force_max > 1e-4 只在 GPU 非对角节点索引 bug 产生伪力时才成立，
    # 现改为跨轨力幅对拍（禁伪力、且核对 GPU 与 threads 同一物理量级）。
    assert result["force_max"] > 0.0
    assert abs(result["force_max"] - ref["force_max"]) <= 1e-6
