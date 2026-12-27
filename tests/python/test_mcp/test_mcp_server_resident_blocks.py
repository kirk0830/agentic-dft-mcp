"""wave-22/B2b：psinkr / vloc_lr_g 两新场经 MCP ``inspect_field`` / ``push_field`` 显式数据访问。

数据面合同（ADR-0056 §9）：新场**不**新造数据面——登记进 ``adm.mcp.FIELDS`` 后走既有
``inspect_field`` / ``push_field``；未 ensure / 未构建时显式报错指路（不静默返回空数据）。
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
    density_g_rows,
    gather_rows,
    init_box_cache,
    init_pwproj_tables,
    init_vloc_lr_g,
    init_wfc,
    set_positions_charges,
)
from adm.session._staging import _g_cart_grid  # noqa: E402
from adm.scf.potential import calc_structure_factor, calc_vloc  # noqa: E402
from fastmcp import Client  # noqa: E402
from mcp_server_cases import Bridge, close_all_sessions  # noqa: E402

pytestmark = pytest.mark.usefixtures("enable_all_groups")

LATTICE = 8.0
CUTOFF = 1.0
RC = 2.5
SI_PP = REPO_ROOT / "tests" / "data" / "Si.pz-n-nc.UPF"


def _run(coroutine_factory):
    return asyncio.run(coroutine_factory())


async def _open_prepared_session(bridge: Bridge) -> tuple[object, str]:
    """经 MCP ``init_session`` 开会话，再用 session 原语备料（含盒缓存 + vloc_g push）。"""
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
    session.allocate_rho()
    session.allocate_potential()
    session.allocate_forces(
        1, [angular], [nmesh], np.array([0], dtype=np.uint8), np.zeros(1, dtype=np.int32), 4.0
    )
    set_positions_charges(session, np.array([[4.0, 4.0, 4.0]]), np.array([4.0]))
    init_pwproj_tables(session, [upf])
    session.allocate_boxes(np.array([RC]), eta=15.0)
    init_box_cache(session, [upf])
    g_cart = np.asarray(_g_cart_grid(session))
    factor = calc_structure_factor(g_cart, np.array([[4.0, 4.0, 4.0]]))
    mesh = upf["mesh"]
    vloc_c = calc_vloc(
        g_cart, factor, mesh["r"], mesh["rab"], upf["local"], float(session.volume), 4.0
    )
    session.push_vloc_g(gather_rows(vloc_c, np.asarray(density_g_rows(session))))
    return session, session_id


def test_psinkr_and_vloc_lr_g_fields_via_mcp() -> None:
    """两新场登记 + inspect 句柄/内联 + push 写回 + 未备料显式报错指路。"""

    async def scenario() -> dict:
        async with Client(build_server()) as client:
            bridge = Bridge(client)
            session, session_id = await _open_prepared_session(bridge)
            psinkr_before = await bridge.call(
                "inspect_field", session_id=session_id, field="psinkr"
            )
            vloc_before = await bridge.call(
                "inspect_field", session_id=session_id, field="vloc_lr_g"
            )
            init_wfc(session, 0, 2)
            session.ensure_psinkr(0, 0)
            psinkr_after = await bridge.call(
                "inspect_field", session_id=session_id, field="psinkr"
            )
            npt = int(session.ngrid_x) * int(session.ngrid_y) * int(session.ngrid_z)
            zeros = np.zeros(npt, dtype=np.complex128)
            pushed = await bridge.call(
                "push_field",
                session_id=session_id,
                field="psinkr",
                data={"real": zeros.real.tolist(), "imag": zeros.imag.tolist()},
            )
            psinkr_pushed = await bridge.call(
                "inspect_field", session_id=session_id, field="psinkr"
            )
            init_vloc_lr_g(session, "mask")
            vloc_after = await bridge.call(
                "inspect_field", session_id=session_id, field="vloc_lr_g"
            )
            vloc_pushed = await bridge.call(
                "push_field",
                session_id=session_id,
                field="vloc_lr_g",
                data={"real": zeros.real.tolist(), "imag": zeros.imag.tolist()},
            )
            return {
                "session": session,
                "session_id": session_id,
                "psinkr_before": psinkr_before,
                "vloc_before": vloc_before,
                "psinkr_after": psinkr_after,
                "pushed": pushed,
                "psinkr_pushed": psinkr_pushed,
                "vloc_after": vloc_after,
                "vloc_pushed": vloc_pushed,
            }

    record = _run(scenario)
    session = record["session"]
    session_id = record["session_id"]
    try:
        # 未 ensure / 未构建：显式错误 metadata（指路原语），不静默返回空数据
        assert "error" in record["psinkr_before"]
        assert "ensure_psinkr" in record["psinkr_before"]["error"]["message"]
        assert "error" in record["vloc_before"]
        assert "init_vloc_lr_g" in record["vloc_before"]["error"]["message"]
        # 备料后：句柄 + 形状/dtype；小网格（9³=729 ≤ 4096）内联 data
        psinkr_after = record["psinkr_after"]
        assert "error" not in psinkr_after
        assert psinkr_after["handles"]["psinkr"] == f"buf://session/{session_id}/psinkr"
        assert psinkr_after["format"]["shape"] == [729]
        assert psinkr_after["format"]["dtype"] == "complex128"
        assert psinkr_after["data"] is not None
        assert "error" not in record["pushed"]
        assert not np.any(session.psinkr())
        assert "error" not in record["psinkr_pushed"]
        vloc_after = record["vloc_after"]
        assert "error" not in vloc_after
        assert vloc_after["handles"]["vloc_lr_g"] == f"buf://session/{session_id}/vloc_lr_g"
        assert vloc_after["format"]["shape"] == [729]
        assert "error" not in record["vloc_pushed"]
        assert not np.any(session.vloc_lr_g())
    finally:
        close_all_sessions()
