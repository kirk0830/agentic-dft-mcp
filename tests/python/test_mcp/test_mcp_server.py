"""16c-3 端到端门（一）：MCP server 的 tool 面清单、schema、数据平面与错误 metadata。

三块内容（任务卡 ``docs/tasks/wave-5/16c-3-mcp-server-wiring.md`` 验收标准 1）：

1. **tool 面清单**：``tools/list`` 逐名等于 :data:`adm.mcp.server.TOOL_NAMES`（73 = 14 core +
   1 算符表达式 + 3 admmod 持久化 + 7 备料 + 21 热点核 + 15 非热点 + 2 数据平面 + 6 validation + 3 始终可见），description 非空、
   带物理要素与可供性（ADR-0042 D5：描述取自原语 docstring，禁另写一份），且带会话的 tool 首参是
   ``session_id``。
2. **数据平面回环**：``inspect_field`` → ``push_field`` 同名回写（小数组内联往返不丢值）。
3. **错误同构**：未知会话 / 未知场 / 只读场的失败也是五要素 metadata（``error.code`` + 可供性），
   agent 不必为查错写另一条分支。

agent 逐轮编排的数值门（对 reference_scf 1e-8）在 ``test_mcp_server_scf.py``；共用 helper 见
``mcp_server_cases.py``（唯一命名，避免 sibling 裸名碰撞）。``mcp`` 缺失的环境（如 abk-py）由
模块级 ``importorskip`` 优雅跳过——**禁** hard import 失败。

导入顺序：``numpy`` 先于 ``adm``（见 ``mcp_cases`` docstring）。
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import numpy as np  # noqa: I001  (必须先于 adm；见模块 docstring)

REPO_ROOT = Path(__file__).resolve().parents[3]
for _extra in (
    REPO_ROOT / "python",
    REPO_ROOT / "tests" / "python",
    REPO_ROOT / "tests" / "python" / "test_session",
    REPO_ROOT / "tests" / "python" / "test_gpu_session",
):
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

import pytest  # noqa: E402

pytest.importorskip("fastmcp", reason="MCP 端到端测试需要 fastmcp（pip extra: mcp）")

from adm.mcp.server import TOOL_COUNT, TOOL_NAMES, build_server  # noqa: E402
from fastmcp import Client  # noqa: E402
from mcp_server_cases import Bridge, close_all_sessions, prepared_input  # noqa: E402


pytestmark = pytest.mark.usefixtures("enable_all_groups")


def _run(coroutine_factory):
    """跑一段 in-process MCP 场景（每个场景一条独立 event loop，server 生命周期随 client 走）。"""
    return asyncio.run(coroutine_factory())


# --------------------------------------------------------------------------------------
# 1. tool 面清单 / schema / description
# --------------------------------------------------------------------------------------


def test_tools_list_matches_tool_names() -> None:
    """``tools/list`` 的全部名字 + 导航 tool 与顺序逐字等于 :data:`TOOL_NAMES`（注册序即清单序）。"""

    async def scenario() -> list[object]:
        async with Client(build_server()) as client:
            return await Bridge(client).listing()

    tools = _run(scenario)
    # pytestmark 的 enable_all_groups fixture 让 server 看全量 tool 面：73 个 _SPEC tool +
    # 始终可见的 select_tool_group。
    assert len(tools) == TOOL_COUNT + 1 == 74
    assert tuple(tool.name for tool in tools) == TOOL_NAMES + ("select_tool_group",)
    # run 是冻结 oracle、fill_forces_staging 是内部组合：都不在 tool 面上（ADR-0042 D2 折叠裁决）。
    names = {tool.name for tool in tools}
    assert "run" not in names
    assert "fill_forces_staging" not in names
    # 对称性四 tool 在面上（wave-8/19d + SI-1 + SI-2）：备料探测 + ir-k 折叠 + 统一密度对称化/力投影。
    assert {"calc_symmetry_ops", "calc_ir_kpoints", "symmetrize_rho_g", "symmetrize_forces"} <= names


def test_tool_descriptions_carry_physics_and_affordances() -> None:
    """description = 原语 docstring + 可供性（非空、含物理量/单位；抽查三类 tool）。"""

    async def scenario() -> dict[str, str]:
        async with Client(build_server()) as client:
            bridge = Bridge(client)
            await bridge.listing()
            return {name: bridge.describe(name) for name in TOOL_NAMES}

    descriptions = _run(scenario)
    # 元信息 tool（反馈/导航）不产出物理数据，不带可供性摘要。
    no_affordances = {"submit_feedback", "select_stage", "list_tools_paged"}
    for name, text in descriptions.items():
        assert text.strip(), f"{name} 没有 description"
        if name not in no_affordances:
            assert "可供性" in text, f"{name} 缺可供性摘要"
    # 物理要素抽查：能量类带 Hartree、力类带 Hartree/Bohr、数据平面写"大数组只回句柄"。
    assert "Hartree" in descriptions["calc_energy"]
    assert "Hartree" in descriptions["solve_warm"]
    assert "Hartree" in descriptions["run_to_convergence"]
    assert "Hartree/Bohr" in descriptions["forces"]
    assert "句柄" in descriptions["inspect_field"]
    assert "Bohr" in descriptions["setup"]


def test_tools_list_schemas_expose_session_id_first() -> None:
    """带会话的 tool 在 input schema 里以 ``session_id`` 为首参（备料/纯函数/开会话的除外）。"""

    async def scenario() -> dict[str, list[str]]:
        async with Client(build_server()) as client:
            listing = await client.list_tools()
            return {
                tool.name: list((tool.input_schema or {}).get("properties", {}))
                for tool in listing
            }

    schemas = _run(scenario)
    sessionless = {
        # 开/列会话的 tool 自己不给 session_id（它不作用于某个已有会话）。
        "init_session",
        "list_sessions",
        # 备料在 setup 之前跑（无会话），验证类吃完整输入（自己起 session）。
        "read_upf",
        "make_mp_kmesh",
        "generate_gbas_k",
        "estimate_nbands",
        "calc_vnn",
        "calc_symmetry_ops",
        "calc_ir_kpoints",
        "check_rho_e_conv",
        # admmod 枚举：不作用于某个已有会话（save/load 要 session_id，list 不要）。
        "list_mods",
        "validate_forces_fd",
        "validate_stress_fd",
        # 导航 tool 只收 groups（始终可见，不作用于会话）。
        "select_tool_group",
        "select_stage",
        "list_tools_paged",
        # 反馈 tool 不作用于会话（始终可见，收 category/description/context）。
        "submit_feedback",
    }
    for name, properties in schemas.items():
        if name in sessionless:
            assert "session_id" not in properties, f"{name} 不该收 session_id"
        else:
            assert "session_id" in properties, f"{name} 缺 session_id"
            assert properties[0] == "session_id", f"{name} 的 session_id 不是首参"


# --------------------------------------------------------------------------------------
# 2. 数据平面回环 + 3. 错误 metadata（共用一份轻量会话：setup + eigensolve + potential）
# --------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def light_session(enable_all_groups: None) -> dict:
    """只做 setup + 两组分配 + 一次 eigensolve 的会话（不跑 SCF：本模块不测数值）。"""
    config = prepared_input()
    result = _run(lambda: _open_light(config))
    yield result
    close_all_sessions()


async def _open_light(config: dict) -> dict:
    """起一个会话并填上一个真驻留场（``evals``），供 inspect/push 回环用。"""
    cell = np.asarray(config["cell"], dtype=np.float64)

    async with Client(build_server()) as client:
        bridge = Bridge(client)
        opened = await bridge.call("init_session", backend="threads", n_threads=1)
        session_id = str(opened["context"]["session_id"])
        await bridge.call(
            "setup",
            session_id=session_id,
            lattice=cell.ravel().tolist(),
            cutoff=float(config["cutoff_hartree"]),
            k_cart=[[0.0, 0.0, 0.0]],
        )
        await bridge.call("allocate_eigensolve", session_id=session_id, nband=2, expansion_factor=2)
        await bridge.call("allocate_potential", session_id=session_id)
        # 填一个真的驻留场：把 evals 写成可辨认的序列（push_field 也顺便被正向覆盖一次）。
        written = await bridge.call(
            "push_field",
            session_id=session_id,
            field="evals",
            data=[-0.5, 0.25],
            kpoint=0,
        )
        assert "error" not in written, written.get("error")
        return {"session_id": session_id, "written": written}


def test_inspect_and_push_field_round_trip(light_session: dict) -> None:
    """``inspect_field`` → ``push_field`` 同名回环：小数组内联往返不丢值。"""
    session_id = light_session["session_id"]

    async def scenario() -> tuple[dict, dict, dict]:
        async with Client(build_server()) as client:
            bridge = Bridge(client)
            read = await bridge.call("inspect_field", session_id=session_id, field="evals", kpoint=0)
            written = await bridge.call(
                "push_field", session_id=session_id, field="evals", data=read["data"], kpoint=0
            )
            reread = await bridge.call(
                "inspect_field", session_id=session_id, field="evals", kpoint=0
            )
            return read, written, reread

    read, written, reread = _run(scenario)
    assert read["quantity"] == "evals"
    assert read["units"] == "Hartree"
    assert read["handles"]["evals"].startswith("buf://session/")
    assert read["context"]["backend"] == "threads"
    assert np.allclose(np.asarray(read["data"], dtype=np.float64), [-0.5, 0.25], atol=0.0)
    assert written["provenance"]["tool"] == "push_field"
    assert np.allclose(
        np.asarray(reread["data"], dtype=np.float64),
        np.asarray(read["data"], dtype=np.float64),
        atol=0.0,
        rtol=0.0,
    )


def test_error_metadata_for_unknown_session_field_and_read_only(light_session: dict) -> None:
    """未知 session / 未知场 / 只读场的错误都是同构 metadata（``error.code`` + 可供性）。"""
    session_id = light_session["session_id"]

    async def scenario() -> dict[str, dict]:
        async with Client(build_server()) as client:
            bridge = Bridge(client)
            return {
                "unknown_session": await bridge.call(
                    "inspect_field", session_id="s-not-there", field="rho_grid"
                ),
                "unknown_field": await bridge.call(
                    "inspect_field", session_id=session_id, field="no_such_field"
                ),
                "read_only": await bridge.call(
                    "push_field", session_id=session_id, field="vxc_g", data=[0.0]
                ),
                "tool_boundary": await bridge.call(
                    "setup", session_id="s-not-there", lattice=[0.0] * 9, cutoff=8.0, k_cart=[]
                ),
            }

    cases = _run(scenario)
    expectations = {
        "unknown_session": ("unknown_session", "inspect_field"),
        "unknown_field": ("unknown_field", "inspect_field"),
        "read_only": ("read_only_field", "push_field"),
        "tool_boundary": ("unknown_session", "setup"),
    }
    for case, (code, tool) in expectations.items():
        record = cases[case]
        assert "error" in record, f"{case} 没有 error 段：{record}"
        assert record["error"]["code"] == code
        assert record["error"]["message"]
        assert record["affordances"], f"{case} 没有可供性提示"
        assert record["provenance"]["tool"] == tool
        assert record["data"] is None
