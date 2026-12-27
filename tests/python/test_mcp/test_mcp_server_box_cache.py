"""wave-22/B2a：S1/S2 盒缓存表五场经 MCP ``inspect_field`` / ``push_field`` 显式数据访问。

数据面合同（ADR-0056 §9）：新场**不**新造数据面——登记进 ``adm.mcp.FIELDS`` 后走既有
``inspect_field`` / ``push_field``；大数组只回句柄（``buf://session/<id>/<field>``）。
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import numpy as np  # noqa: I001  (必须先于 adm)

REPO_ROOT = Path(__file__).resolve().parents[3]
for _extra in (
    REPO_ROOT / "python",
    REPO_ROOT / "tests" / "python",
    REPO_ROOT / "tests" / "python" / "test_mcp",
):
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

import pytest  # noqa: E402

pytest.importorskip("fastmcp", reason="MCP 端到端测试需要 fastmcp（pip extra: mcp）")

from adm.io import read_upf  # noqa: E402
from adm.mcp import default_registry  # noqa: E402
from adm.mcp.server import build_server  # noqa: E402
from adm.session import (  # noqa: E402
    init_box_cache,
    init_pwproj_tables,
    set_positions_charges,
)
from fastmcp import Client  # noqa: E402
from mcp_server_cases import Bridge, close_all_sessions  # noqa: E402

pytestmark = pytest.mark.usefixtures("enable_all_groups")

LATTICE = 8.0
CUTOFF = 1.0
RC = 2.5
SI_PP = REPO_ROOT / "tests" / "data" / "Si.pz-n-nc.UPF"


def _run(coroutine_factory):
    return asyncio.run(coroutine_factory())


async def _open_pwproj_session(bridge: Bridge) -> tuple[object, str, dict]:
    """经 MCP ``init_session`` 开会话，再用 session 原语备料（含 pwproj 三表 + 盒几何）。"""
    opened = await bridge.call("init_session", backend="threads", n_threads=1)
    session_id = str(opened["context"]["session_id"])
    session = default_registry().get(session_id)
    upf = read_upf(SI_PP)
    angular = np.array(
        [int(item["angular_momentum"]) for item in upf["nonlocal"]["beta"]], dtype=np.int32
    )
    nmesh = int(np.asarray(upf["mesh"]["r"]).size)
    session.setup((np.eye(3) * LATTICE).ravel(), CUTOFF, np.zeros((1, 3)))
    session.allocate_eigensolve(2, 2)
    session.allocate_kb(angular, 1)
    session.allocate_forces(
        1, [angular], [nmesh], np.array([0], dtype=np.uint8), np.zeros(1, dtype=np.int32), 4.0
    )
    set_positions_charges(session, np.array([[4.0, 4.0, 4.0]]), np.array([4.0]))
    init_pwproj_tables(session, [upf])
    session.allocate_boxes(
        np.array([RC]), eta=15.0, spherical_radial_order=6, spherical_angular_order=7
    )
    return session, session_id, upf


def test_box_cache_fields_inspect_and_push_via_mcp() -> None:
    """S2 场登记（含 B5a-sph 球格点 stencil 两场）+ inspect_field 句柄 + push_field 写回。"""

    async def scenario() -> dict:
        async with Client(build_server()) as client:
            bridge = Bridge(client)
            session, session_id, upf = await _open_pwproj_session(bridge)
            before = await bridge.call("inspect_field", session_id=session_id, field="box_short_values")
            init_box_cache(session, [upf])
            inspected = await bridge.call(
                "inspect_field", session_id=session_id, field="box_beta_y_uniform"
            )
            spherical = await bridge.call(
                "inspect_field", session_id=session_id, field="spherical_upload_weights"
            )
            zeros = np.zeros(int(session.box_short_values().size), dtype=np.float64)
            pushed = await bridge.call(
                "push_field", session_id=session_id, field="box_short_values", data=zeros.tolist()
            )
            after = await bridge.call("inspect_field", session_id=session_id, field="box_short_values")
            return {
                "before": before,
                "inspected": inspected,
                "spherical": spherical,
                "pushed": pushed,
                "after": after,
                "session": session,
                "session_id": session_id,
            }

    record = _run(scenario)
    session = record["session"]
    session_id = record["session_id"]
    try:
        # 未 init_box_cache：显式报错（不静默返回空数据）。
        assert "error" in record["before"]
        assert "init_box_cache" in record["before"]["error"]["message"]
        inspected = record["inspected"]
        assert "error" not in inspected
        assert inspected["handles"]["box_beta_y_uniform"] == (
            f"buf://session/{session_id}/box_beta_y_uniform"
        )
        spherical = record["spherical"]
        assert "error" not in spherical
        assert spherical["handles"]["spherical_upload_weights"] == (
            f"buf://session/{session_id}/spherical_upload_weights"
        )
        pushed = record["pushed"]
        assert "error" not in pushed
        assert not np.any(session.box_short_values())
        assert "error" not in record["after"]
    finally:
        close_all_sessions()
