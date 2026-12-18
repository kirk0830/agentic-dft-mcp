"""wave-11/22c：admmod 三 tool（``save_mod`` / ``load_mod`` / ``list_mods``）的 MCP 端到端门。

验收面（任务卡 ``.qoder/docs/tasks/wave-11/22c-admmod-tools.md``）：

1. **save → 新会话 load round-trip（三轨）**：表达式声明（内置五项 + 两轮自定义项 +
   两个 ``g_diagonal`` 结构项，float64/complex128 各一）与结构表经 mod 包往返后逐项一致，
   表 npy 数值驻留新会话表达式槽；code 引用回给 client 且 ``executed=False``。
2. **list_mods**：枚举 name/version/provenance/项数/表数/code 数；损坏 manifest 按条目显式报错；
   mod 名越界（``../``）显式 ``mod_format_error``。
3. **契约/版本/表指纹违约**：``schema_version`` 不符、契约非法操作数、npy 被替换分别回
   ``mod_format_error`` / ``contract_violation`` / ``mod_format_error``，且**不改变**当前表达式。
4. **server 不执行代码**（ADR-0048 D4）：只复制文件 + 回引用，测试断言副本字节相同、无执行路径。

skip 守卫：本模块经 ``adm.session`` 需要 ``adm._core``（C++ 扩展）与 ``mcp`` SDK，两者缺一即整模块
skip（照 ``test_mcp_server_stress.py`` 的 importorskip 先例；CI python-pure 不构建扩展）。
"""

from __future__ import annotations

import asyncio
import hashlib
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
#: 逐 backend 的 ``init_session`` 入参（mpi 轨由 server 自己拉起计算子进程，client 零 MPI）。
SESSION_ARGS = {
    "threads": {"n_threads": 1},
    "gpu": {"n_threads": 1},
    "mpi": {"n_ranks": 1, "rpc_timeout": 120.0},
}

#: 自定义项 output 契约（与 Hψ 兼容：nband × ng_w(ik)、complex128）。
OUTPUT = {
    "shape": ["nband", "ng_w(ik)"],
    "dtype": "complex128",
    "units": "hartree",
    "layout": "band-major",
}

#: 表达式声明投影（跨会话比较用：去掉 ``order`` 会话序与 ``contract.table`` 会话槽句柄）。
DECLARATION_FIELDS = (
    "name",
    "kind",
    "quantity",
    "symbol",
    "physical_description",
    "units",
    "format",
    "operands",
    "act",
    "structure",
)


def _skip_reason(backend: str) -> str | None:
    if backend == "gpu":
        return gpu_skip_reason()
    if backend == "mpi":
        return mpi_skip_reason()
    return None


async def _call(client: Client, tool: str, **arguments: object) -> dict:
    """``tools/call`` 薄适配：``save_mod``/``load_mod``/``edit_operator_expression`` 有 ``name`` 入参，
    与 ``Bridge.call`` 的位置参数同名，故这里直连 ``client.call_tool``。"""
    return payload(await client.call_tool(tool, arguments))


def _declaration(item: dict) -> dict:
    """声明投影：内置项记录没有 ``structure`` 键（缺省 = 非结构项），统一成 ``""`` 再比。"""
    return {field: item.get(field, "") for field in DECLARATION_FIELDS}


def _float_table() -> np.ndarray:
    return np.arange(6, dtype=np.float64) + 0.25


def _complex_table() -> np.ndarray:
    values = np.arange(4) + 1j * np.arange(4)
    return values.astype(np.complex128)


def _inline(table: np.ndarray) -> object:
    """结构表 → MCP 帧内联载荷（复数用 ``{real, imag}``）。"""
    if np.iscomplexobj(table):
        return {"real": table.real.tolist(), "imag": table.imag.tolist()}
    return table.tolist()


async def _add_custom_items(client: Client, session_id: str) -> None:
    """在默认表达式上追加两轮自定义项 + 两个 g_diagonal 结构项（float64 / complex128）。"""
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
            "physical_description": "测试用 XC 修正项（两轮 client 环）",
        },
    )
    assert "error" not in record, record["error"]
    for name, table in (("diag", _float_table()), ("diag_c", _complex_table())):
        record = await _call(
            client,
            "edit_operator_expression",
            session_id=session_id,
            op="add",
            name=name,
            kind="custom",
            contract={
                "inputs": ["psi"],
                "structure": "g_diagonal",
                "output": dict(OUTPUT),
                "table": _inline(table),
            },
        )
        assert "error" not in record, record["error"]


def _sha256(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


@pytest.fixture(autouse=True)
def _release_sessions():
    """每用例收尾：关会话 + 清备料/会话槽表（句柄跨用例失效，防串味）。"""
    yield
    close_all_sessions()


# --------------------------------------------------------------------------------------
# 1. save → 新会话 load round-trip（三轨）
# --------------------------------------------------------------------------------------


async def _roundtrip(client: Client, backend: str, root: Path, code_file: Path) -> dict:
    first = await _call(client, "init_session", backend=backend, **SESSION_ARGS[backend])
    assert "error" not in first, first["error"]
    session_a = first["context"]["session_id"]
    await _add_custom_items(client, session_a)
    before = await _call(client, "session_status", session_id=session_a)
    saved = await _call(
        client,
        "save_mod",
        session_id=session_a,
        name="roundtrip",
        code_refs=[
            {
                "path": str(code_file),
                "contract": {"inputs": ["psi", "vxc_grid"], "output": dict(OUTPUT)},
                "provenance": "pytest-client",
            }
        ],
        provenance="pytest",
        root=str(root),
    )
    assert "error" not in saved, saved["error"]
    await _call(client, "close", session_id=session_a)

    second = await _call(client, "init_session", backend=backend, **SESSION_ARGS[backend])
    assert "error" not in second, second["error"]
    session_b = second["context"]["session_id"]
    loaded = await _call(client, "load_mod", session_id=session_b, name="roundtrip", root=str(root))
    assert "error" not in loaded, loaded["error"]
    after = await _call(client, "session_status", session_id=session_b)
    tables = dict(getattr(default_registry().get(session_b)._impl._expression, "_tables"))
    await _call(client, "close", session_id=session_b)
    return {"saved": saved, "loaded": loaded, "before": before, "after": after, "tables": tables}


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.timeout(600)
def test_save_load_roundtrip_restores_expression_and_tables(
    backend: str, tmp_path: Path
) -> None:
    """三轨：声明逐项往返一致；结构表 npy→表达式槽数值逐位一致；code 只回引用不执行。"""
    reason = _skip_reason(backend)
    if reason is not None:
        pytest.skip(reason)
    code_file = tmp_path / "client_xc.py"
    code_file.write_text("def apply(operands):\n    return operands['psi']\n", encoding="utf-8")
    root = tmp_path / "mods"

    async def scenario() -> dict:
        async with Client(build_server()) as client:
            return await _roundtrip(client, backend, root, code_file)

    measured = asyncio.run(scenario())
    saved, loaded = measured["saved"], measured["loaded"]

    # save 回的是 mod 包摘要（项 8 = 默认 5 + 自定义 1 + 结构 2；表 2；code 1）。
    assert saved["quantity"] == "mod_package"
    assert saved["data"]["name"] == "roundtrip"
    assert len(saved["data"]["items"]) == 8, saved["data"]["items"]
    assert len(saved["data"]["tables"]) == 2
    assert [entry["file"] for entry in saved["data"]["code"]] == ["code/client_xc.py"]
    assert (root / "roundtrip" / "manifest.json").is_file()
    assert (root / "roundtrip" / "code" / "client_xc.py").read_bytes() == code_file.read_bytes()

    # 声明投影逐项一致（order/table 句柄是会话态，不参与比较）。
    before = [_declaration(item) for item in measured["before"]["expression"]["items"]]
    after = [_declaration(item) for item in measured["after"]["expression"]["items"]]
    assert after == before, f"{backend}: load 后表达式声明与 save 前不一致"
    assert measured["after"]["expression"]["is_default"] is False

    # 表数值：npy 指纹 = 原表指纹，且已驻留加载会话的表达式槽（三轨同一路径）。
    expected = {"diag": _float_table(), "diag_c": _complex_table()}
    manifest = json.loads((root / "roundtrip" / "manifest.json").read_text(encoding="utf-8"))
    for ref in manifest["tables"]:
        assert ref["sha256"] == _sha256(expected[ref["name"]])
    assert set(measured["tables"]) == set(expected)
    for name, array in expected.items():
        np.testing.assert_array_equal(measured["tables"][name], array)

    # code 引用回给 client（不执行：executed=False；路径指向包内副本）。
    refs = loaded["data"]["code_refs"]
    assert len(refs) == 1 and refs[0]["executed"] is False
    assert refs[0]["file"] == "code/client_xc.py"
    assert refs[0]["provenance"] == "pytest-client"
    assert Path(refs[0]["path"]).read_bytes() == code_file.read_bytes()
    assert loaded["diagnostics"]["code_executed"] is False
    assert loaded["diagnostics"]["tables_restored"] == 2


@pytest.mark.timeout(600)
def test_save_without_code_refs_is_a_pure_structure_mod(tmp_path: Path) -> None:
    """无 code_refs 时只存声明+表（builtin/structure mod），不产生 code/ 文件。"""
    root = tmp_path / "mods"

    async def scenario() -> dict:
        async with Client(build_server()) as client:
            opened = await _call(client, "init_session", backend="threads", n_threads=1)
            session_id = opened["context"]["session_id"]
            try:
                await _add_custom_items(client, session_id)
                await _call(
                    client,
                    "edit_operator_expression",
                    session_id=session_id,
                    op="remove",
                    name="xc_corr",
                )
                saved = await _call(
                    client, "save_mod", session_id=session_id, name="structure-only", root=str(root)
                )
                listed = await _call(client, "list_mods", root=str(root))
                return {"saved": saved, "listed": listed}
            finally:
                await _call(client, "close", session_id=session_id)

    measured = asyncio.run(scenario())
    saved = measured["saved"]
    assert "error" not in saved, saved["error"]
    assert saved["data"]["code"] == []
    assert not (root / "structure-only" / "code").exists()
    entries = measured["listed"]["data"]["mods"]
    assert [(entry["name"], entry["tables"], entry["code"]) for entry in entries] == [
        ("structure-only", 2, 0)
    ]


# --------------------------------------------------------------------------------------
# 2. list_mods（枚举 / 损坏条目显式报错 / mod 名隔离）
# --------------------------------------------------------------------------------------


@pytest.mark.timeout(600)
def test_list_mods_enumerates_and_reports_broken_manifests(tmp_path: Path) -> None:
    """枚举 name/version/provenance/项数；损坏 manifest 只坏它自己那条（显式 error）。"""
    root = tmp_path / "mods"
    broken = root / "broken"
    broken.mkdir(parents=True)
    (broken / "manifest.json").write_text("{not json", encoding="utf-8")
    empty = root / "empty"
    empty.mkdir()
    (empty / "manifest.json").write_text(
        json.dumps({"schema_version": 99, "mod": {}}), encoding="utf-8"
    )

    async def scenario() -> dict:
        async with Client(build_server()) as client:
            opened = await _call(client, "init_session", backend="threads", n_threads=1)
            session_id = opened["context"]["session_id"]
            try:
                await _call(
                    client,
                    "save_mod",
                    session_id=session_id,
                    name="good",
                    version="1.2.3",
                    provenance="pytest",
                    root=str(root),
                )
            finally:
                await _call(client, "close", session_id=session_id)
            return await _call(client, "list_mods", root=str(root))

    record = asyncio.run(scenario())
    assert "error" not in record, record["error"]
    assert record["quantity"] == "mod_packages"
    entries = {entry["name"]: entry for entry in record["data"]["mods"]}
    assert entries["good"]["version"] == "1.2.3"
    assert entries["good"]["provenance"] == "pytest"
    assert entries["good"]["items"] == 5 and entries["good"]["tables"] == 0
    assert "error" in entries["broken"] and "manifest" in entries["broken"]["error"]
    assert "error" in entries["empty"] and "schema_version" in entries["empty"]["error"]
    assert record["data"]["count"] == len(record["data"]["mods"]) == 3


@pytest.mark.timeout(600)
def test_mod_name_escape_is_rejected(tmp_path: Path) -> None:
    """mod 名拒绝路径分隔符/``..``（用户 home 隔离，D6）：显式 ``mod_format_error``。"""

    async def scenario() -> dict:
        async with Client(build_server()) as client:
            opened = await _call(client, "init_session", backend="threads", n_threads=1)
            session_id = opened["context"]["session_id"]
            try:
                return await _call(
                    client, "save_mod", session_id=session_id, name="../evil", root=str(tmp_path)
                )
            finally:
                await _call(client, "close", session_id=session_id)

    record = asyncio.run(scenario())
    assert record["error"]["code"] == "mod_format_error"
    assert "../evil" in record["error"]["message"]
    assert not (tmp_path.parent / "evil").exists()


# --------------------------------------------------------------------------------------
# 3. 契约 / schema_version / 表指纹违约（同构 error、会话表达式不被改动）
# --------------------------------------------------------------------------------------


async def _save_good(client: Client, root: Path) -> None:
    opened = await _call(client, "init_session", backend="threads", n_threads=1)
    session_id = opened["context"]["session_id"]
    try:
        await _add_custom_items(client, session_id)
        record = await _call(client, "save_mod", session_id=session_id, name="good", root=str(root))
        assert "error" not in record, record["error"]
    finally:
        await _call(client, "close", session_id=session_id)


def _tampered_copy(root: Path, name: str, mutate) -> None:
    shutil.copytree(root / "good", root / name)
    manifest_path = root / name / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    mutate(manifest)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")


def _set_schema_version(manifest: dict) -> None:
    manifest["schema_version"] = 99


def _break_contract(manifest: dict) -> None:
    for item in manifest["items"]:
        if item["name"] == "xc_corr":
            item["contract"]["inputs"] = ["not_an_operand"]


def _break_table(root: Path, name: str) -> None:
    """替换 npy **内容**（保持 shape/dtype）：表指纹门（sha256）必须独立于数组形状抓到它。"""
    shutil.copytree(root / "good", root / name)
    manifest = json.loads((root / name / "manifest.json").read_text(encoding="utf-8"))
    table = root / name / manifest["tables"][0]["file"]
    values = np.load(table)
    values[0] = values[0] + 1.0
    np.save(table, values)


@pytest.mark.timeout(600)
def test_load_rejects_bad_manifest_contract_and_tables(tmp_path: Path) -> None:
    """三类违约各回同构 error code，且当前表达式保持不变（校验在动 session 之前）。"""
    root = tmp_path / "mods"

    async def build_good() -> None:
        async with Client(build_server()) as client:
            await _save_good(client, root)

    asyncio.run(build_good())
    _tampered_copy(root, "schema-bad", _set_schema_version)
    _tampered_copy(root, "contract-bad", _break_contract)
    _break_table(root, "table-bad")

    async def scenario() -> dict[str, dict]:
        async with Client(build_server()) as client:
            opened = await _call(client, "init_session", backend="threads", n_threads=1)
            session_id = opened["context"]["session_id"]
            try:
                await _add_custom_items(client, session_id)
                await _call(
                    client,
                    "edit_operator_expression",
                    session_id=session_id,
                    op="remove",
                    name="diag_c",
                )
                before = await _call(client, "session_status", session_id=session_id)
                results = {}
                for bad in ("schema-bad", "contract-bad", "table-bad"):
                    results[bad] = await _call(
                        client, "load_mod", session_id=session_id, name=bad, root=str(root)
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
    assert measured["schema-bad"]["error"]["code"] == "mod_format_error"
    assert "schema_version" in measured["schema-bad"]["error"]["message"]
    assert measured["contract-bad"]["error"]["code"] == "contract_violation"
    assert "not_an_operand" in measured["contract-bad"]["error"]["message"]
    assert measured["table-bad"]["error"]["code"] == "mod_format_error"
    assert "sha256" in measured["table-bad"]["error"]["message"]
    # 违约包一个都没动 session 表达式（names 前后一致，diag_c 仍被删）。
    assert measured["unchanged"]["after"] == measured["unchanged"]["before"]
    assert "diag_c" not in measured["unchanged"]["after"]

