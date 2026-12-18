"""备料 tool 的一般移位门（任务卡 wave-8/19c；ADR-0042 增补 A1 第 2 条）。

被测：MCP tool ``make_mp_kmesh`` 的 ``shift`` 入参三层透传（tool → ``adm.session.make_mp_kmesh``
→ ``adm.scf.kpoints.enumerate_kpoints``），以及非法 shift 的同构错误 metadata。

期望值锚点（**不是实现自证**）：解析手算网格 ``k_i = (2m + 1 − n_i + s_i)/(2n_i)``（本文件
独立重算，不调用被测实现）；原语层的独立锚定见 ``test_session/test_prep.py``。``mcp`` 缺失的环境
由模块级 ``importorskip`` 优雅跳过——**禁** hard import 失败。

运行（abk-gpu + MCP 环境）：
    ~/data/micromamba/envs/abk-gpu/bin/python -m pytest tests/python/test_mcp/test_mcp_server_prep.py
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import numpy as np  # noqa: I001  (必须先于 adm；与同目录其它模块同一理由)

REPO_ROOT = Path(__file__).resolve().parents[3]
for _extra in (
    REPO_ROOT / "python",
    REPO_ROOT / "tests" / "python",
    REPO_ROOT / "tests" / "python" / "test_session",
):
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

import pytest  # noqa: E402

pytest.importorskip("fastmcp", reason="MCP 端到端测试需要 fastmcp（pip extra: mcp）")

from adm.mcp.server import build_server  # noqa: E402
from adm.scf import enumerate_planewaves  # noqa: E402
from fastmcp import Client  # noqa: E402
from mcp_server_cases import Bridge, close_all_sessions, prepared_input  # noqa: E402


pytestmark = pytest.mark.usefixtures("enable_all_groups")


def _run(coroutine_factory):
    """跑一段 in-process MCP 场景（独立 event loop；server 生命周期随 client 走）。"""
    return asyncio.run(coroutine_factory())


def _analytic_grid(divisions, shift) -> np.ndarray:
    """解析网格 ``k_i = (2m + 1 − n_i + s_i)/(2n_i)``（独立重算，不走被测代码）。"""
    axes = [
        (2.0 * np.arange(int(count)) + 1.0 - float(count) + float(offset))
        / (2.0 * float(count))
        for count, offset in zip(divisions, shift)
    ]
    return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)


def test_make_mp_kmesh_tool_forwards_shift() -> None:
    """带 shift 的 tool 调用回传正确 k 点（metadata 格式同既有 prep 回传）。"""
    config = prepared_input()
    cell = np.asarray(config["cell"], dtype=np.float64)

    async def scenario() -> tuple[dict, list[str]]:
        async with Client(build_server()) as client:
            bridge = Bridge(client)
            listing = await bridge.listing()
            properties = next(
                list((tool.input_schema or {}).get("properties", {}))
                for tool in listing
                if tool.name == "make_mp_kmesh"
            )
            record = await bridge.call(
                "make_mp_kmesh",
                cell=cell.tolist(),
                divisions=[2, 2, 2],
                shift=[1.0, 0.0, 0.0],
            )
            return record, properties

    try:
        record, properties = _run(scenario)
    finally:
        close_all_sessions()

    assert "shift" in properties  # schema 面声明了该入参（透传链条第一层）
    assert record["provenance"]["tool"] == "make_mp_kmesh"
    assert record["diagnostics"]["shift"] == [1.0, 0.0, 0.0]
    assert record["diagnostics"]["nk"] == 8
    assert record["handles"]["artifact"].startswith("buf://prep/")

    reciprocal = enumerate_planewaves(cell, float(config["cutoff_hartree"]))["reciprocal"]
    expected = _analytic_grid((2, 2, 2), (1.0, 0.0, 0.0))
    assert np.array_equal(
        np.asarray(record["data"]["k_cart"], dtype=np.float64), expected @ reciprocal
    )
    assert np.array_equal(
        np.asarray(record["data"]["weights"], dtype=np.float64), np.full(8, 1.0 / 8.0)
    )


def test_make_mp_kmesh_tool_default_shift_matches_legacy_grid() -> None:
    """缺省（不传）与显式 ``(0,0,0)`` 都逐位等于旧标准 MP 网格。"""
    config = prepared_input()
    cell = np.asarray(config["cell"], dtype=np.float64)

    async def scenario() -> list[dict]:
        async with Client(build_server()) as client:
            bridge = Bridge(client)
            await bridge.listing()
            return [
                await bridge.call("make_mp_kmesh", cell=cell.tolist(), divisions=[3, 2, 1]),
                await bridge.call(
                    "make_mp_kmesh",
                    cell=cell.tolist(),
                    divisions=[3, 2, 1],
                    shift=[0.0, 0.0, 0.0],
                ),
            ]

    try:
        default, zero = _run(scenario)
    finally:
        close_all_sessions()

    reciprocal = enumerate_planewaves(cell, float(config["cutoff_hartree"]))["reciprocal"]
    expected = _analytic_grid((3, 2, 1), (0.0, 0.0, 0.0))
    for record in (default, zero):
        assert np.array_equal(
            np.asarray(record["data"]["k_cart"], dtype=np.float64), expected @ reciprocal
        )
        assert record["diagnostics"]["shift"] == [0.0, 0.0, 0.0]


def test_make_mp_kmesh_tool_reports_bad_shift_as_error_metadata() -> None:
    """非法 shift（长度非 3）经 ``wired`` 翻成同构错误 metadata（``error.code`` 可分支）。"""
    config = prepared_input()
    cell = np.asarray(config["cell"], dtype=np.float64)

    async def scenario() -> dict:
        async with Client(build_server()) as client:
            bridge = Bridge(client)
            await bridge.listing()
            return await bridge.call(
                "make_mp_kmesh",
                cell=cell.tolist(),
                divisions=[2, 2, 2],
                shift=[0.5, 0.0],
            )

    try:
        record = _run(scenario)
    finally:
        close_all_sessions()

    assert record["error"]["code"] == "primitive_error"
    assert "ValueError" in record["error"]["message"]
    assert record["data"] is None
    assert record["handles"] == {}
    for key in ("schema_version", "quantity", "units", "format", "affordances"):
        assert key in record, key
