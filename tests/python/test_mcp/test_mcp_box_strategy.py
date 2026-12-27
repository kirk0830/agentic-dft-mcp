"""ADR-0085 D10（W6-2）：自洽盒策略的纯 MCP 工具面端到端门。

全链只经 MCP 工具（``Bridge.call`` / ``_SPEC``）编排，零 ``adm.session._*`` 私有导入、
零 ``session._impl`` 调用。MCP-vs-session 对拍用公开 ``adm.mcp.get_session`` 取**同一会话**，
再以公开 ``adm.session`` 顶层函数与同名参数重算，隔离纯 MCP 薄封装的透传损耗。

``fastmcp`` Client 传输依赖只在具体用例里 ``importorskip``，缺该依赖时逐用例 skip。
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable

import numpy as np  # noqa: I001  (必须先于 adm)
import pytest

from adm.mcp.server import TOOL_COUNT, TOOL_NAMES, _SPEC, build_server, tool_description
from box_strategy_cases import (
    CUTOFF, FCC_CELL, FCC_POSITIONS, ORTHO_CELL, ORTHO_POSITIONS,
    box_e2e, gpu_skip_reason, mpi_skip_reason, mcp_setup, ok,
)
from test_mcp_server_expression_custom import ALPHA_CONTRACT


def _run_client_scenario(scenario: Callable[[object], Awaitable[dict]]) -> dict:
    """fastmcp in-process Client 传输用例：缺 fastmcp 时仅 skip 本用例。"""
    pytest.importorskip("fastmcp", reason="MCP 端到端测试需要 fastmcp（pip extra: mcp）")
    from fastmcp import Client  # noqa: PLC0415
    from mcp_server_cases import Bridge, close_all_sessions  # noqa: PLC0415

    async def runner() -> dict:
        async with Client(build_server()) as client:
            return await scenario(Bridge(client))

    try:
        return asyncio.run(runner())
    finally:
        close_all_sessions()


def test_box_setup_tools_registered(enable_all_groups: None) -> None:
    """两新工具在 tool 面、SPEC 组/可供性与 docstring 来源一致，TOOL_COUNT=85。"""
    assert TOOL_COUNT == 85 == len(TOOL_NAMES)
    for name, actions in (
        ("init_box_cache", ("calc_vh_vloc_vxc", "hpsi", "calc_energy")),
        ("init_vloc_lr_g", ("hpsi", "calc_energy", "forces", "calc_stress")),
    ):
        assert name in TOOL_NAMES
        fn, target, spec_actions, group = _SPEC[name]
        assert group == "scf" and spec_actions == actions
        assert fn.__name__ == name and target.__module__.startswith("adm.session")
        assert "可供性" in tool_description(name)
        assert build_server() is not None


def test_mcp_threads_box_e2e_nonorthogonal(enable_all_groups: None) -> None:
    """非正交 fcc 胞：box_uniform 全链 E2E + MCP-vs-session 对拍。"""

    async def scenario(bridge: object) -> dict:
        return await box_e2e(
            bridge,
            backend="threads",
            session_args={"n_threads": 1},
            cell=FCC_CELL,
            positions=FCC_POSITIONS,
            kb_strategy="box_uniform",
        )

    result = _run_client_scenario(scenario)
    assert result["energy_err"] <= 1e-12


def test_mcp_threads_box_spherical(enable_all_groups: None) -> None:
    """球格点档盒链 + hpsi/eigensolve/E/F/S 全链与对拍。"""

    async def scenario(bridge: object) -> dict:
        return await box_e2e(
            bridge,
            backend="threads",
            session_args={"n_threads": 1},
            cell=FCC_CELL,
            positions=FCC_POSITIONS,
            kb_strategy="box_spherical",
        )

    _run_client_scenario(scenario)


def test_mcp_orthogonal_cell_uniform(enable_all_groups: None) -> None:
    """正交胞 + box_uniform（不传球阶）链与对拍。"""

    async def scenario(bridge: object) -> dict:
        return await box_e2e(
            bridge,
            backend="threads",
            session_args={"n_threads": 1},
            cell=ORTHO_CELL,
            positions=ORTHO_POSITIONS,
            kb_strategy="box_uniform",
        )

    _run_client_scenario(scenario)


def test_mcp_box_strategy_boundary_errors(enable_all_groups: None) -> None:
    """非法策略、NLCC 与缺前置均返回同构 error metadata。"""

    async def scenario(bridge: object) -> dict:
        ctx = await mcp_setup(bridge, with_cache=False, with_vloc_lr=False)
        sid = ctx["session_id"]
        missing = await bridge.call("init_vloc_lr_g", session_id=sid, method="mask")
        ok(
            await bridge.call("init_box_cache", session_id=sid, pseudopotential=ctx["upf_ref"]),
            "init_box_cache",
        )
        ok(await bridge.call("init_vloc_lr_g", session_id=sid, method="mask"), "init_vloc_lr_g")
        bad = {
            "hpsi_bogus": await bridge.call("hpsi", session_id=sid, strategy="bogus"),
            "hpsi_kb_bogus": await bridge.call(
                "hpsi", session_id=sid, strategy="box", kb_strategy="bogus"
            ),
            "energy_bogus": await bridge.call("calc_energy", session_id=sid, strategy="bogus"),
            "forces_bogus": await bridge.call("forces", session_id=sid, strategy="bogus"),
            "stress_bogus": await bridge.call("calc_stress", session_id=sid, strategy="bogus"),
            "eigensolve_bogus": await bridge.call(
                "eigensolve", session_id=sid, strategy="bogus"
            ),
            "stress_nlcc": await bridge.call(
                "calc_stress",
                session_id=sid,
                positions=ctx["positions"].tolist(),
                charges=ctx["charges"],
                cutoff_rho_hartree=4.0 * CUTOFF,
                use_nlcc=True,
                strategy="box",
            ),
        }
        return {"missing": missing, "bad": bad}

    result = _run_client_scenario(scenario)
    assert "error" in result["missing"]
    assert "init_box_cache" in str(result["missing"]["error"])
    for name, record in result["bad"].items():
        assert "error" in record, f"{name} 未返回同构 error：{record}"


def test_mcp_box_strategy_exclusive_with_custom_expression(enable_all_groups: None) -> None:
    """``strategy="box"`` 与自定义表达式互斥 → 同构 error metadata（不逃逸异常）。"""

    async def scenario(bridge: object) -> dict:
        ctx = await mcp_setup(bridge)
        sid = ctx["session_id"]
        edit_args = dict(
            session_id=sid, op="add", name="alpha_k", kind="custom", contract=ALPHA_CONTRACT
        )
        ok(_SPEC["edit_operator_expression"][0](**edit_args), "edit_operator_expression")
        return await bridge.call("hpsi", session_id=sid, strategy="box")

    record = _run_client_scenario(scenario)
    assert "error" in record, record


def test_mpi_box_strategy_parity(enable_all_groups: None) -> None:
    """MPI 轨纯 MCP 盒链与直接 session 同代对拍（缺 MPI 环境显式 skip）。"""
    reason = mpi_skip_reason()
    if reason is not None:
        pytest.skip(reason)

    async def scenario(bridge: object) -> dict:
        return await box_e2e(
            bridge,
            backend="mpi",
            session_args={"n_ranks": 1, "rpc_timeout": 120.0},
            cell=FCC_CELL,
            positions=FCC_POSITIONS,
            kb_strategy="box_uniform",
        )

    _run_client_scenario(scenario)


def test_gpu_box_strategy_parity(enable_all_groups: None) -> None:
    """GPU 轨纯 MCP 盒链与直接 session 同代对拍（缺 GPU 环境显式 skip）。"""
    reason = gpu_skip_reason()
    if reason is not None:
        pytest.skip(reason)

    async def scenario(bridge: object) -> dict:
        return await box_e2e(
            bridge,
            backend="gpu",
            session_args={},
            cell=FCC_CELL,
            positions=FCC_POSITIONS,
            kb_strategy="box_uniform",
        )

    _run_client_scenario(scenario)
