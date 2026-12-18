"""wave-11/22c-fix：``load_mod`` 的 ``mode`` 语义（replace 全量快照 / append 主题子集并进）门。

验收面（ADR-0048 D3 + schema §11；实现 ``python/adm/mcp/_tools_mod.py``）：

1. **append 不 wipe**：预置工作表达式（默认五 + 额外项）后 load 主题子集 mod ⇒ 默认项与额外项
   原样保留、mod 新项按序追加；mod 结构表驻留会话槽且不覆盖工作表达式自己的表。
2. **append 幂等**：同名（name+kind）项跳过，重复 load 项数不变（``items_added=0``）。
3. **replace 仍 reset**：缺省 mode 下当前表达式的额外项被 mod 项集整体替换。
4. **非法 mode** → 同构 error metadata（``primitive_error``），表达式不动。
5. **append 先校验后动状态**：契约违约/表指纹违约的坏包不动当前工作表达式。

skip 守卫同 ``test_mcp_server_mod.py``：``mcp`` SDK 或 ``adm._core`` 缺一即整模块 skip
（CI python-pure 不构建扩展）。
"""

from __future__ import annotations

import asyncio
import json
import shutil
import sys
from pathlib import Path

import numpy as np  # noqa: I001  (必须先于 adm；见 mcp_cases 模块 docstring)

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
pytest.importorskip(
    "adm._core", reason="session 原语需要 C++ 扩展 adm._core（CI python-pure 不构建，整模块跳过）"
)

from adm.mcp._registry import default_registry  # noqa: E402
from adm.mcp.server import build_server  # noqa: E402
from fastmcp import Client  # noqa: E402
from mcp_server_cases import (  # noqa: E402
    close_all_sessions,
    gpu_skip_reason,
    mpi_skip_reason,
    payload,
)


pytestmark = pytest.mark.usefixtures("enable_all_groups")

BACKENDS = ("threads", "gpu", "mpi")
SESSION_ARGS = {
    "threads": {"n_threads": 1},
    "gpu": {"n_threads": 1},
    "mpi": {"n_ranks": 1, "rpc_timeout": 120.0},
}
OUTPUT = {
    "shape": ["nband", "ng_w(ik)"],
    "dtype": "complex128",
    "units": "hartree",
    "layout": "band-major",
}
#: 主题子集 mod 的项；与工作表达式的额外项不重名。
TOPIC_ITEMS = ("topic_xc", "topic_diag")
WORK_ITEMS = ("work_extra", "work_diag")
DEFAULT_NAMES = ("kinetic", "vloc", "vh", "vxc", "kb")


def _skip_reason(backend: str) -> str | None:
    if backend == "gpu":
        return gpu_skip_reason()
    if backend == "mpi":
        return mpi_skip_reason()
    return None


async def _call(client: Client, tool: str, **arguments: object) -> dict:
    return payload(await client.call_tool(tool, arguments))


def _float_table() -> np.ndarray:
    return np.arange(6, dtype=np.float64) + 0.25


def _complex_table() -> np.ndarray:
    values = np.arange(4) + 1j * np.arange(4)
    return values.astype(np.complex128)


def _inline(table: np.ndarray) -> object:
    if np.iscomplexobj(table):
        return {"real": table.real.tolist(), "imag": table.imag.tolist()}
    return table.tolist()


async def _add_one(client: Client, session_id: str, name: str, table: np.ndarray | None) -> None:
    """加一个自定义项（``table`` 非空即结构项 ``g_diagonal``）。"""
    contract: dict = {"inputs": ["psi"], "output": dict(OUTPUT)}
    if table is not None:
        contract["structure"] = "g_diagonal"
        contract["table"] = _inline(table)
    record = await _call(
        client,
        "edit_operator_expression",
        session_id=session_id,
        op="add",
        name=name,
        kind="custom",
        contract=contract,
    )
    assert "error" not in record, record["error"]


async def _save_topic_mod(client: Client, root: Path) -> None:
    """threads 轨会话存一个「主题子集」mod（topic_xc + topic_diag 结构项），存完即关。"""
    opened = await _call(client, "init_session", backend="threads", n_threads=1)
    session_id = opened["context"]["session_id"]
    try:
        await _add_one(client, session_id, "topic_xc", None)
        await _add_one(client, session_id, "topic_diag", _float_table())
        saved = await _call(client, "save_mod", session_id=session_id, name="topic", root=str(root))
        assert "error" not in saved, saved["error"]
    finally:
        await _call(client, "close", session_id=session_id)


async def _save_good(client: Client, root: Path) -> None:
    """``good`` mod = 默认五项 + xc_corr + 两个结构项（违约测试的基线包）。"""
    opened = await _call(client, "init_session", backend="threads", n_threads=1)
    session_id = opened["context"]["session_id"]
    try:
        record = await _call(
            client,
            "edit_operator_expression",
            session_id=session_id,
            op="add",
            name="xc_corr",
            kind="custom",
            contract={
                "inputs": ["psi", "vxc_grid"],
                "output": dict(OUTPUT),
                "quantity": "custom_xc_correction",
                "symbol": "dX",
                "physical_description": "测试用 XC 修正项",
            },
        )
        assert "error" not in record, record["error"]
        for name, table in (("diag", _float_table()), ("diag_c", _complex_table())):
            await _add_one(client, session_id, name, table)
        saved = await _call(client, "save_mod", session_id=session_id, name="good", root=str(root))
        assert "error" not in saved, saved["error"]
    finally:
        await _call(client, "close", session_id=session_id)


def _mutated_copy(root: Path, name: str, mutate) -> None:
    shutil.copytree(root / "good", root / name)
    manifest_path = root / name / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    mutate(manifest)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")


def _break_contract(manifest: dict) -> None:
    for item in manifest["items"]:
        if item["name"] == "xc_corr":
            item["contract"]["inputs"] = ["not_an_operand"]


def _break_table(root: Path, name: str) -> None:
    shutil.copytree(root / "good", root / name)
    manifest = json.loads((root / name / "manifest.json").read_text(encoding="utf-8"))
    table = root / name / manifest["tables"][0]["file"]
    values = np.load(table)
    values[0] = values[0] + 1.0
    np.save(table, values)


@pytest.fixture(autouse=True)
def _release_sessions():
    yield
    close_all_sessions()


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.timeout(600)
def test_append_merges_work_expression_without_wipe(backend: str, tmp_path: Path) -> None:
    """三轨：append 保留默认项与额外项、只并新项；重复 load 幂等；表各归其位。"""
    reason = _skip_reason(backend)
    if reason is not None:
        pytest.skip(reason)
    root = tmp_path / "mods"

    async def scenario() -> dict:
        async with Client(build_server()) as client:
            await _save_topic_mod(client, root)
            opened = await _call(client, "init_session", backend=backend, **SESSION_ARGS[backend])
            assert "error" not in opened, opened["error"]
            session_id = opened["context"]["session_id"]
            try:
                await _add_one(client, session_id, "work_extra", None)
                await _add_one(client, session_id, "work_diag", _complex_table())
                before = await _call(client, "session_status", session_id=session_id)
                first = await _call(
                    client,
                    "load_mod",
                    session_id=session_id,
                    name="topic",
                    mode="append",
                    root=str(root),
                )
                second = await _call(
                    client,
                    "load_mod",
                    session_id=session_id,
                    name="topic",
                    mode="append",
                    root=str(root),
                )
                after = await _call(client, "session_status", session_id=session_id)
                tables = dict(getattr(default_registry().get(session_id)._impl._expression, "_tables"))
                return {
                    "before": before,
                    "first": first,
                    "second": second,
                    "after": after,
                    "tables": tables,
                }
            finally:
                await _call(client, "close", session_id=session_id)

    measured = asyncio.run(scenario())
    before = measured["before"]["expression"]["names"]
    after = measured["after"]["expression"]["names"]
    first, second = measured["first"], measured["second"]
    assert "error" not in first, first["error"]
    assert "error" not in second, second["error"]

    # 不 wipe：工作表达式前缀逐位保留，mod 新项按序追加在末尾。
    assert after[: len(before)] == before, f"{backend}: append 动了当前表达式前缀 {after}"
    assert after == before + list(TOPIC_ITEMS), after
    assert set(DEFAULT_NAMES).issubset(after)
    assert set(WORK_ITEMS).issubset(after)

    # 幂等：第一次只新加 mod 的主题项（默认五项同名同 kind 已跳过），第二次全部跳过。
    assert first["data"]["mode"] == "append"
    assert first["diagnostics"]["items_added"] == len(TOPIC_ITEMS)
    assert first["diagnostics"]["items_skipped"] == len(DEFAULT_NAMES)
    assert second["diagnostics"]["items_added"] == 0
    assert second["diagnostics"]["items_skipped"] == len(DEFAULT_NAMES) + len(TOPIC_ITEMS)
    assert second["data"]["expression"]["names"] == after

    # 表：mod 结构表驻留工作会话槽，工作表达式自己的表不被覆盖。
    np.testing.assert_array_equal(measured["tables"]["topic_diag"], _float_table())
    np.testing.assert_array_equal(measured["tables"]["work_diag"], _complex_table())


@pytest.mark.timeout(600)
def test_replace_still_wipes_work_expression(tmp_path: Path) -> None:
    """replace（缺省）仍是全量快照：工作表达式额外项被 mod 项集整体替换。"""
    root = tmp_path / "mods"
    async def scenario() -> dict:
        async with Client(build_server()) as client:
            await _save_topic_mod(client, root)
            opened = await _call(client, "init_session", backend="threads", n_threads=1)
            session_id = opened["context"]["session_id"]
            try:
                await _add_one(client, session_id, "work_extra", None)
                loaded = await _call(
                    client, "load_mod", session_id=session_id, name="topic", root=str(root)
                )
                after = await _call(client, "session_status", session_id=session_id)
                return {"loaded": loaded, "after": after}
            finally:
                await _call(client, "close", session_id=session_id)

    measured = asyncio.run(scenario())
    assert "error" not in measured["loaded"], measured["loaded"]["error"]
    assert measured["loaded"]["data"]["mode"] == "replace"
    # mod 存的是它自己的完整表达式（默认五项 + 主题两项）：replace 后的项集 = mod 项集。
    assert measured["after"]["expression"]["names"] == list(DEFAULT_NAMES) + list(TOPIC_ITEMS)
    assert "work_extra" not in measured["after"]["expression"]["names"]


@pytest.mark.timeout(600)
def test_unknown_mode_is_error_and_keeps_expression(tmp_path: Path) -> None:
    """非法 mode → 同构 error metadata（primitive_error），表达式不动。"""
    root = tmp_path / "mods"

    async def scenario() -> dict:
        async with Client(build_server()) as client:
            await _save_topic_mod(client, root)
            opened = await _call(client, "init_session", backend="threads", n_threads=1)
            session_id = opened["context"]["session_id"]
            try:
                before = await _call(client, "session_status", session_id=session_id)
                bad = await _call(
                    client,
                    "load_mod",
                    session_id=session_id,
                    name="topic",
                    mode="merge",
                    root=str(root),
                )
                after = await _call(client, "session_status", session_id=session_id)
                return {"bad": bad, "before": before, "after": after}
            finally:
                await _call(client, "close", session_id=session_id)

    measured = asyncio.run(scenario())
    assert measured["bad"]["error"]["code"] == "primitive_error"
    assert "mode" in measured["bad"]["error"]["message"]
    assert "append" in measured["bad"]["error"]["message"]
    assert measured["after"]["expression"]["names"] == measured["before"]["expression"]["names"]


@pytest.mark.timeout(600)
def test_append_validates_package_before_touching_expression(tmp_path: Path) -> None:
    """append 同样先全量校验：契约/表指纹违约的坏包不动当前工作表达式。"""
    root = tmp_path / "mods"

    async def build_good() -> None:
        async with Client(build_server()) as client:
            await _save_good(client, root)

    asyncio.run(build_good())
    _mutated_copy(root, "contract-bad", _break_contract)
    _break_table(root, "table-bad")

    async def scenario() -> dict:
        async with Client(build_server()) as client:
            opened = await _call(client, "init_session", backend="threads", n_threads=1)
            session_id = opened["context"]["session_id"]
            try:
                await _add_one(client, session_id, "work_extra", None)
                before = await _call(client, "session_status", session_id=session_id)
                results = {}
                for bad in ("contract-bad", "table-bad"):
                    results[bad] = await _call(
                        client,
                        "load_mod",
                        session_id=session_id,
                        name=bad,
                        mode="append",
                        root=str(root),
                    )
                after = await _call(client, "session_status", session_id=session_id)
                results["unchanged"] = {
                    "before": before["expression"]["names"],
                    "after": after["expression"]["names"],
                }
                return results
            finally:
                await _call(client, "close", session_id=session_id)

    measured = asyncio.run(scenario())
    assert measured["contract-bad"]["error"]["code"] == "contract_violation"
    assert measured["table-bad"]["error"]["code"] == "mod_format_error"
    assert measured["unchanged"]["after"] == measured["unchanged"]["before"]
