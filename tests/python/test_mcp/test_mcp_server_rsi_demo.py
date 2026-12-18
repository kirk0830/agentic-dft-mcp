"""wave-11/22e：RSI 固化累积环闭合的**三轨集成 demo**（选项 a：可度量的算符改善 → 存成 mod → 新会话存活）。

本文件是一段可执行叙事（将来 sample-mod 素材），被测路径全走 ``tools/call``，测试扮演
agent / RSI 编排者——不绕过 tool 面、不 import 生产热路径替代编排。六步环：

1. **measure**（测量）：会话 A skill SCF 收敛（**默认表达式**铺驻留态；skill SCF 不消费编辑后的
   表达式，故不加修正项进 SCF）→ 给表达式加一个两轮自定义项 ``alpha_k``（α·动能对角，inputs =
   ``psi`` + ``kinetic``）→ 2-3 次两轮 act（phase 1 导出操作数、agent 自己算 α·T·ψ、phase 2 提交
   贡献）→ ``performance_report(reset=True)``：拿到基线数字（``custom_rounds`` 有记录 /
   ``transport`` 有账 / ``suggestions`` 含 ``declare_structure``），并清零会话计量。
2. **modify**（改造）：``remove`` 两轮项 → 同名 ``add`` 声明 ``structure="g_diagonal"``，表 =
   **phase 1 导出的 kinetic × α**（agent 算过的东西变驻留数据）。编辑不触发求值。
3. **validate**（验证）：单轮 act（结构快路径）与两轮 act **逐位相等**、对**独立 numpy 参考**
   ≤1e-12（不做 FD：FD harness 自建新会话、不吃 agent 表达式，验不了这个修正项）、
   ``DISTINCT_FLOOR`` 区分度（证明改善真进 act，不是空操作）。
4. **measure**（再测量）：reset 后单轮 act，``performance_report``：``custom_rounds`` **零新增** /
   ``structured.acts > 0`` / （threads/gpu）``transport`` 增量 **0** / 无 ``declare_structure`` 建议。
5. **persist**（固化）：``save_mod("...-fast")``，**无 code_refs**——结构项是数据不是代码，
   mod 包 = manifest 声明 + ``tables/*.npy``（表 sha256 进 manifest）。
6. **reload**（重放）：**新会话 B** SCF 铺驻留态 → ``load_mod(replace)`` → **连 client 代码重挂
   都不需要**（无 code_refs），单轮 act 逐位复现改善 + ``tables_restored`` sha256 逐位 +
   再测量性能特征存活（``custom_rounds`` 零新增、``structured.acts`` 增长）。

**mpi 诚实口径**：mpi 轨的结构项在 server 侧执行需新 wire op（本库零 C++ 改动），现状走 host
侧 ``_expression_act`` 的参考组合——``custom_rounds`` 零新增、``structured.acts`` 增长成立，但
**ψ / 操作数经 ``FETCH_FIELD`` 取回**（不经 ``_custom_act`` 的 bulk transport 记账）⇒ 本测试
**不对 mpi 断言“零字节 transport”**，只断言计量环信号。

**每 k 一表**：Si 夹具 Γ-only（``kmesh=[1,1,1]``，``nk=1``），故本 demo 只对 ``ik=0`` 断言、
一份表长 = ``ng_w(0)``；多 k 需每个 k 各声明一项（``g_diagonal`` 表一维）。

三轨 threads / gpu / mpi 真跑（P=1）；缺依赖显式 skip，绝不假绿。每 backend 一条昂贵腿
（A/B 两次小 Si SCF + 多次 act），结果跨四个断言用例共享（``_MEASURED`` 缓存）。
"""

from __future__ import annotations

import asyncio
import atexit
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np  # noqa: I001  (必须先于 adm；见 mcp_cases 模块 docstring)

REPO_ROOT = Path(__file__).resolve().parents[3]
for _extra in (
    REPO_ROOT / "python",
    REPO_ROOT / "tests" / "python",
    REPO_ROOT / "tests" / "python" / "test_session",
    REPO_ROOT / "tests" / "python" / "test_gpu_session",
    REPO_ROOT / "tests" / "python" / "test_mcp",
):
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

import pytest  # noqa: E402

pytest.importorskip("fastmcp", reason="MCP 端到端测试需要 fastmcp（pip extra: mcp）")
pytest.importorskip(
    "adm._core", reason="session 原语需要 C++ 扩展 adm._core（CI python-pure 不构建，整模块跳过）"
)

from adm import bulk_transport  # noqa: E402
from adm.mcp._registry import default_registry  # noqa: E402
from adm.mcp._values import resolve_array  # noqa: E402
from adm.mcp.server import build_server  # noqa: E402
from adm.scf import enumerate_planewaves  # noqa: E402
from adm.scf.hamiltonian import hpsi_kb_blocks, hpsi_kinetic, hpsi_potential  # noqa: E402
from adm.scf.planewave import fft_grid_to_g  # noqa: E402
from adm.session import density_g_rows, density_rows, scatter_rows, wave_rows  # noqa: E402
from adm.session._mod import table_fingerprint  # noqa: E402
from fastmcp import Client  # noqa: E402
from mcp_server_cases import (  # noqa: E402
    SCF_KWARGS,
    close_all_sessions,
    gpu_skip_reason,
    mpi_skip_reason,
    payload,
    prepared_input,
    wire,
)
from si_fixtures import si_input  # noqa: E402


pytestmark = pytest.mark.usefixtures("enable_all_groups")

BACKENDS = ("threads", "gpu", "mpi")
#: 逐 backend 的 ``init_session`` 入参（mpi 轨由 server 自己拉起计算子进程，client 零 MPI）。
SESSION_ARGS = {
    "threads": {"n_threads": 1},
    "gpu": {"n_threads": 1},
    "mpi": {"n_ranks": 1, "rpc_timeout": 120.0},
}

#: 贡献对独立 numpy 参考的相对容差 / 区分度下界（wave-9/20c、20d 同一口径）。
REFERENCE_TOL = 1e-12
DISTINCT_FLOOR = 1e-6
#: α·动能对的系数（两轮环与结构快路径用同一个 α，改善才是同一物理）。
ALPHA = 0.25
#: 两轮 act 次数（≥2 让 ``custom_rounds`` 有多条记录、transport 有多笔账）。
ACTS = 3

#: 自定义项 output 契约（与 Hψ 兼容：nband × ng_w(ik)、complex128）。
OUTPUT = {
    "shape": ["nband", "ng_w(ik)"],
    "dtype": "complex128",
    "units": "hartree",
    "layout": "band-major",
}
#: 两轮慢路径：agent 在 client 进程算 α·kinetic·ψ 贡献。
ALPHA_CONTRACT = {
    "inputs": ["psi", "kinetic"],
    "output": dict(OUTPUT),
    "physical_description": "α·动能对角修正（两轮 client 环，代码留在 agent 进程）",
}
#: 结构快路径：同一修正项改声明 structure，表 = α·kinetic（server 侧单轮 table(G)·ψ）。
STRUCTURE_DECLARATION = {
    "inputs": ["psi"],
    "output": dict(OUTPUT),
    "structure": "g_diagonal",
    "physical_description": "α·动能对角修正（声明为 g_diagonal 结构快路径：数据不是代码）",
}
#: mod 名（结构项 + 表，无 code_refs；用户级包写进本次测试的 tmp root）。
MOD_NAME = "alpha-fast"

#: 每个 backend 一份工作目录（mod 包落 tmp root），模块结束统一删。
_WORK = Path(tempfile.mkdtemp(prefix="adm-22e-rsi-demo-"))
atexit.register(shutil.rmtree, _WORK, ignore_errors=True)


def _skip_reason(backend: str) -> str | None:
    if backend == "gpu":
        return gpu_skip_reason()
    if backend == "mpi":
        return mpi_skip_reason()
    return None


def _relative(values: np.ndarray, reference: np.ndarray) -> float:
    scale = float(np.max(np.abs(reference)))
    assert scale > 0.0, "参考为零 ⇒ 对照没有区分度"
    return float(np.max(np.abs(np.asarray(values) - reference))) / scale


async def _tool(client: Client, tool: str, **arguments: object) -> dict:
    """``tools/call`` 薄适配（``name`` / ``contract`` 等入参名与 tool 名分开，直连 client）。"""
    return payload(await client.call_tool(tool, arguments))


def _applied(record: dict, session_id: str, ik: int = 0) -> np.ndarray:
    """``hpsi`` 回传 → 驻留 ``hpsi_apply(ik)``（拷贝：会话关闭后仍可用）。"""
    assert "error" not in record, record.get("error")
    values = resolve_array(record["handles"]["hpsi_apply"], session_id, from_resident=True, index=ik)
    return np.array(values, dtype=np.complex128, copy=True)


def _exported(descriptor: dict) -> np.ndarray:
    """agent 侧取 phase 1 导出操作数：attach 零拷贝 view → 拷贝自持 → detach（段归 server 管）。"""
    view = bulk_transport.attach_export(
        descriptor["name"], descriptor["shape"], descriptor["dtype"]
    )
    try:
        return np.array(view, copy=True)
    finally:
        bulk_transport.detach(descriptor["name"])


def _reference_hpsi(
    coefficients: np.ndarray,
    kinetic: np.ndarray,
    sphere_index: np.ndarray,
    potential_g: np.ndarray,
    kb_p: np.ndarray,
    kb_blocks: list[np.ndarray],
    kb_offsets: list[int],
    grid_shape: tuple[int, int, int],
    volume: float,
) -> np.ndarray:
    """``adm.scf.hamiltonian`` 参考核组内置五项（只读复用，禁改公式）。"""
    applied = np.asarray(hpsi_kinetic(coefficients, kinetic), dtype=np.complex128)
    applied = applied + hpsi_potential(coefficients, potential_g, sphere_index, grid_shape)
    return applied + hpsi_kb_blocks(coefficients, kb_p, kb_blocks, kb_offsets, volume)


def _resident_operands(session: object, npt: int, grid_shape: tuple[int, ...]) -> dict:
    """各轨既有读路径取驻留操作数（threads 视图 / gpu 快照 / mpi FETCH）→ 测试自持 numpy。"""
    rows_g = density_g_rows(session)
    rows_r = density_rows(session)
    vloc_g = scatter_rows(np.asarray(session.vloc_g(), np.complex128), rows_g, npt)
    vh_g = scatter_rows(np.asarray(session.vh_g(), np.complex128), rows_g, npt)
    vxc_g = np.asarray(
        fft_grid_to_g(
            scatter_rows(np.asarray(session.vxc_grid(), np.float64), rows_r, npt), grid_shape
        ),
        dtype=np.complex128,
    )
    return {
        "grid_shape": tuple(int(value) for value in grid_shape),
        "coefficients": np.array(session.wfc(0), dtype=np.complex128, copy=True),
        "kinetic": np.array(session.kinetic(0), dtype=np.float64, copy=True),
        "kb_p": np.array(session.kb_p(0), dtype=np.complex128, copy=True),
        "kb_blocks": [
            np.array(session.kb_c_block(kappa), dtype=np.float64, copy=True)
            for kappa in range(int(session.kb_c_block_count))
        ],
        "kb_offsets": [int(value) for value in session.kb_c_block_offsets()],
        "sphere": wave_rows(session, 0),
        "potential_all": vloc_g + vh_g + vxc_g,
        "volume": float(session.volume),
    }


async def _scf(client: Client, backend: str) -> tuple[str, dict]:
    """一轨开会话 + skill SCF 铺驻留态（默认表达式；返回 session id 与独立参考核）。"""
    opened = await _tool(client, "init_session", backend=backend, **SESSION_ARGS[backend])
    assert "error" not in opened, opened.get("error")
    session_id = str(opened["context"]["session_id"])
    report = await _tool(
        client, "run_scf_to_convergence", session_id=session_id, config=wire(si_input()),
        use_nlcc=False, **SCF_KWARGS,
    )
    assert "error" not in report, report.get("error")
    assert report["data"]["converged"] is True, f"{backend}: SCF 未收敛，本门前提不成立"
    config = prepared_input()
    pws = enumerate_planewaves(np.asarray(config["cell"], np.float64), float(config["cutoff_hartree"]))
    # Si 夹具 Γ-only（kmesh=[1,1,1]）⇒ 单 k；每 k 一表的 demo 只需 ik=0 一份。
    n_kpoints = int(np.prod(np.asarray(config["kmesh"], dtype=np.int64)))
    assert n_kpoints == 1, f"{backend}: Si 夹具不是 Γ-only（nk={n_kpoints}），每 k 一表需另设计"
    session = default_registry().get(session_id)
    operands = _resident_operands(session, int(pws["npt"]), tuple(int(v) for v in pws["grid_shape"]))
    oracle_builtin = _reference_hpsi(
        operands["coefficients"], operands["kinetic"], operands["sphere"],
        operands["potential_all"], operands["kb_p"], operands["kb_blocks"],
        operands["kb_offsets"],
        operands["grid_shape"], operands["volume"],
    )
    return session_id, {"operands": operands, "oracle_builtin": oracle_builtin}


async def _two_round(client: Client, session_id: str) -> tuple[np.ndarray, np.ndarray]:
    """一次两轮 act：phase 1 导出操作数 → agent 算 α·T·ψ → phase 2 shm 提交；回 (act 值, 对角表)。"""
    awaiting = await _tool(client, "hpsi", session_id=session_id, ik=0)
    assert "error" not in awaiting, awaiting.get("error")
    block = awaiting["diagnostics"]["custom_act"]
    assert block["status"] == "awaiting_custom_contribution", block["status"]
    operands = next(entry["operands"] for entry in block["items"] if entry["name"] == "alpha_k")
    kinetic = _exported(operands["kinetic"])
    psi = _exported(operands["psi"])
    table = np.asarray(ALPHA * kinetic, dtype=np.float64)  # agent 算过的对角值（下一步变 mod 数据）
    contribution = np.asarray(table * psi, dtype=np.complex128)
    applied_record = await _tool(
        client, "hpsi", session_id=session_id, ik=0,
        custom_contribution={"alpha_k": bulk_transport.import_payload(contribution)},
    )
    return _applied(applied_record, session_id), table


async def _measure(backend: str) -> dict:
    """一格一轨：A 测量/改造/验证/固化 → B 重放测量（RSI 六步，见模块 docstring）。"""
    root = _WORK / backend / "mods"

    async with Client(build_server()) as client:
        # ================= 会话 A：measure → modify → validate → measure → persist =================
        session_a, resident_a = await _scf(client, backend)
        try:
            added = await _tool(
                client, "edit_operator_expression", session_id=session_a, op="add",
                name="alpha_k", kind="custom", contract=ALPHA_CONTRACT,
            )
            assert "error" not in added, added["error"]
            applied_two_round = table_a = None
            for _ in range(ACTS):
                applied_two_round, table_a = await _two_round(client, session_a)
            # 基线测量（返回清零前数字），随后计量环从零开始。
            baseline = (await _tool(
                client, "performance_report", session_id=session_a, reset=True
            ))["data"]

            # ---- modify：两轮项 → 同名声明结构快路径（表 = α·kinetic，来自 phase 1 导出）----
            removed = await _tool(
                client, "edit_operator_expression", session_id=session_a, op="remove", name="alpha_k"
            )
            assert "error" not in removed, removed["error"]
            declared = dict(STRUCTURE_DECLARATION, table=table_a.tolist())
            modified = await _tool(
                client, "edit_operator_expression", session_id=session_a, op="add",
                name="alpha_k", kind="custom", contract=declared,
            )
            assert "error" not in modified, modified["error"]

            # ---- validate：单轮结构快路径 act（无 pending、无 client 贡献）----
            structured_record_a = await _tool(client, "hpsi", session_id=session_a, ik=0)
            applied_structured_a = _applied(structured_record_a, session_a)
            # ---- 再测量（reset 后单轮 act 的计量信号）----
            after_a = (await _tool(client, "performance_report", session_id=session_a))["data"]
            # ---- persist：无 code_refs（结构项是数据不是代码）----
            saved = await _tool(
                client, "save_mod", session_id=session_a, name=MOD_NAME, root=str(root),
                provenance="pytest-22e",
            )
        finally:
            await _tool(client, "close", session_id=session_a)

        # ================= 会话 B：reload → validate → measure（跨会话快路径存活）=================
        session_b, resident_b = await _scf(client, backend)
        try:
            added_b = await _tool(
                client, "edit_operator_expression", session_id=session_b, op="add",
                name="alpha_k", kind="custom", contract=ALPHA_CONTRACT,
            )
            assert "error" not in added_b, added_b["error"]
            applied_two_round_b, _table_b = await _two_round(client, session_b)
            baseline_b = (await _tool(
                client, "performance_report", session_id=session_b, reset=True
            ))["data"]

            loaded = await _tool(
                client, "load_mod", session_id=session_b, name=MOD_NAME, mode="replace",
                root=str(root),
            )
            # 新会话 load 后直接单轮 act：无 code_refs ⇒ 不需要 client 重挂（数据即快路径）。
            structured_record_b = await _tool(client, "hpsi", session_id=session_b, ik=0)
            applied_structured_b = _applied(structured_record_b, session_b)
            after_b = (await _tool(client, "performance_report", session_id=session_b))["data"]
            listing = (await _tool(client, "list_mods", root=str(root)))["data"]
        finally:
            await _tool(client, "close", session_id=session_b)

    return {
        "backend": backend,
        "applied_two_round": applied_two_round,
        "applied_structured_a": applied_structured_a,
        "applied_two_round_b": applied_two_round_b,
        "applied_structured_b": applied_structured_b,
        "table_a": table_a,
        "oracle_builtin_a": resident_a["oracle_builtin"],
        "oracle_builtin_b": resident_b["oracle_builtin"],
        "contribution_a": np.asarray(
            ALPHA * resident_a["operands"]["kinetic"] * resident_a["operands"]["coefficients"],
            dtype=np.complex128,
        ),
        "contribution_b": np.asarray(
            ALPHA * resident_b["operands"]["kinetic"] * resident_b["operands"]["coefficients"],
            dtype=np.complex128,
        ),
        "baseline": baseline,
        "baseline_b": baseline_b,
        "after_a": after_a,
        "after_b": after_b,
        "structured_record_a": structured_record_a,
        "structured_record_b": structured_record_b,
        "saved": saved,
        "loaded": loaded,
        "listing": listing,
    }


#: 每 backend 只跑一次昂贵腿（A/B 两次 SCF + 多次 act）；四个用例共享同一份测量。
_MEASURED: dict[str, dict] = {}


def _measured(backend: str) -> dict:
    cached = _MEASURED.get(backend)
    if cached is None:
        cached = asyncio.run(_measure(backend))
        _MEASURED[backend] = cached
    return cached


@pytest.fixture(autouse=True)
def _release_sessions():
    """每用例收尾：关会话 + 清备料/会话槽表（句柄与 shm 段跨用例失效，防串味）。"""
    yield
    close_all_sessions()


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.timeout(1800)
def test_measure_baseline_shows_slow_loop_and_suggestion(backend: str) -> None:
    """六步 ① measure：两轮环在场 = ``custom_rounds`` 有记录 / ``transport`` 有账 /
    ``suggestions`` 给出 ``declare_structure``（只断计量环，不断言 custom 项 ``hot_items.ms``）。"""
    reason = _skip_reason(backend)
    if reason is not None:
        pytest.skip(reason)
    measured = _measured(backend)
    baseline = measured["baseline"]

    rounds = baseline["custom_rounds"]
    assert len(rounds) == ACTS, f"{backend}: 两轮环记录数 {len(rounds)} ≠ {ACTS}"
    assert all(round_["item_names"] == ["alpha_k"] for round_ in rounds)
    assert all(float(round_["cycle_ms"]) > 0.0 for round_ in rounds)

    transport = baseline["transport"]
    assert transport["exports"] >= 2 * ACTS, f"{backend}: 操作数导出没记账 {transport}"
    assert transport["imports"] >= ACTS, f"{backend}: 贡献回收没记账 {transport}"
    assert transport["bytes_out"] > 0 and transport["bytes_in"] > 0

    suggestions = {entry["kind"]: entry for entry in baseline["suggestions"]}
    assert "declare_structure" in suggestions, (
        f"{backend}: 两轮自定义项在场却没有 declare_structure 建议（measure→suggest 链断了）"
    )
    evidence = suggestions["declare_structure"]["evidence"]
    assert evidence["item"] == "alpha_k"
    assert suggestions["declare_structure"]["action"] == "edit_operator_expression"

    hot = next(item for item in baseline["hot_items"] if item["name"] == "alpha_k")
    assert hot["kind"] == "custom" and hot["structured"] is False, (
        f"{backend}: 改造前 alpha_k 应是非结构自定义项：{hot}"
    )


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.timeout(1800)
def test_validate_fast_path_is_bitwise_and_matches_reference(backend: str) -> None:
    """六步 ③ validate：结构快路径单轮 act 与两轮 act **逐位相等**、对独立 numpy 参考 ≤1e-12、
    ``DISTINCT_FLOOR`` 区分度（改善真进 act）；act-vs-numpy 而非 FD（FD harness 不吃表达式）。"""
    reason = _skip_reason(backend)
    if reason is not None:
        pytest.skip(reason)
    measured = _measured(backend)
    oracle_custom = measured["oracle_builtin_a"] + measured["contribution_a"]

    record = measured["structured_record_a"]
    block = record["diagnostics"]["structured_act"]
    assert record["status"] == "structured_fast_path", record["status"]
    assert "custom_act" not in record["diagnostics"], (
        f"{backend}: 结构快路径仍进两轮协议（出现 custom_act）"
    )
    assert block["pending"] is None
    assert [item["name"] for item in block["items"]] == ["alpha_k"]
    assert block["items"][0]["structure"] == "g_diagonal"
    assert block["items"][0]["table"]["shape"] == [int(measured["table_a"].size)]
    assert block["items"][0]["table"]["dtype"] == "float64"

    structured = measured["applied_structured_a"]
    two_round = measured["applied_two_round"]
    assert np.array_equal(structured, two_round), (
        f"{backend}: 结构快路径与两轮 act 不逐位相等（改善改了物理？）"
    )
    dev = _relative(structured, oracle_custom)
    gain = _relative(structured, measured["oracle_builtin_a"])
    print(f"[{backend}] 结构快路径 dev={dev:.3e} | 贡献相对幅度={gain:.3e}")
    assert dev <= REFERENCE_TOL, (
        f"{backend}: 结构快路径对 numpy 独立参考的相对偏差 {dev:.3e} > {REFERENCE_TOL:.0e}"
    )
    assert gain > DISTINCT_FLOOR, f"{backend}: 贡献没进 act（相对幅度 {gain:.3e}）"


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.timeout(1800)
def test_remeasure_reports_fast_path_signal(backend: str) -> None:
    """六步 ④ measure：reset 后单轮 act 的计量信号 = ``custom_rounds`` 零新增 /
    ``structured.acts`` 增长 / 无 ``declare_structure``；threads/gpu 另断言 transport 增量 0。

    mpi 诚实口径：结构项走 host 侧参考组合，ψ 经 ``FETCH_FIELD`` 取回（不经 bulk transport
    记账）⇒ 本轨**不断言** transport 为零，只断计量环信号。"""
    reason = _skip_reason(backend)
    if reason is not None:
        pytest.skip(reason)
    measured = _measured(backend)
    assert len(measured["baseline_b"]["custom_rounds"]) == 1, (
        f"{backend}: 新会话两轮基线测量没记账"
    )
    assert any(
        entry["kind"] == "declare_structure" for entry in measured["baseline_b"]["suggestions"]
    ), f"{backend}: 新会话两轮基线没有 declare_structure 建议"
    for label, report in (("A", measured["after_a"]), ("B", measured["after_b"])):
        assert report["custom_rounds"] == [], (
            f"{backend}/{label}: 结构快路径 act 仍产生两轮环记录（改善没生效）"
        )
        structured = report["structured"]
        assert structured["acts"] == 1, f"{backend}/{label}: structured.acts={structured['acts']}"
        assert structured["bulk_transport_roundtrips"] == 0
        names = {item["name"]: item for item in structured["items"]}
        assert names["alpha_k"]["structured"] is True
        kinds = {entry["kind"] for entry in report["suggestions"]}
        assert "declare_structure" not in kinds, (
            f"{backend}/{label}: 改造后仍建议 declare_structure（建议没随计量消失）"
        )
        if backend != "mpi":
            assert report["transport"]["exports"] == 0, (
                f"{backend}/{label}: 结构快路径仍导出操作数 {report['transport']}"
            )
            assert report["transport"]["imports"] == 0
        # mpi 诚实口径：**不**断言“零字节 transport”——该轨结构项走 host 侧参考组合，
        # ψ 经 FETCH_FIELD 取回（不计入 bulk transport 账）；只认上面的计量环信号。


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.timeout(1800)
def test_persisted_fast_path_survives_fresh_session_without_reattach(backend: str) -> None:
    """六步 ⑤⑥ persist/reload：mod 无 code_refs ⇒ 新会话 load 后**不需 client 重挂**即单轮复现
    改善；表 sha256 逐位；``list_mods`` 摘要 tables:1；再测量数字存活（A/B 快路径逐位）。"""
    reason = _skip_reason(backend)
    if reason is not None:
        pytest.skip(reason)
    measured = _measured(backend)
    saved, loaded = measured["saved"], measured["loaded"]

    assert saved["data"]["code"] == [], f"{backend}: 结构快路径 mod 不应带 code 副本"
    assert len(saved["data"]["tables"]) == 1
    expected_sha = table_fingerprint(measured["table_a"])
    assert saved["data"]["tables"][0]["sha256"] == expected_sha, (
        f"{backend}: 存盘表 sha256 与 phase 1 导出的 α·kinetic 不逐位一致"
    )

    assert loaded["data"]["code_refs"] == [], f"{backend}: 快路径 mod 应无 code_refs（数据不是代码）"
    diagnostics = loaded["diagnostics"]
    assert diagnostics["code_refs"] == 0 and diagnostics["code_executed"] is False
    assert diagnostics["tables_restored"] == 1
    assert loaded["data"]["tables"][0]["sha256"] == expected_sha, (
        f"{backend}: 跨会话恢复的表 sha256 与存盘不逐位一致"
    )
    assert [item["name"] for item in loaded["data"]["expression"]["items"]] == (
        ["kinetic", "vloc", "vh", "vxc", "kb", "alpha_k"]
    )

    entry = next(item for item in measured["listing"]["mods"] if item["name"] == MOD_NAME)
    assert (entry["tables"], entry["code"], entry["items"]) == (1, 0, 6), entry
    assert entry["provenance"] == "pytest-22e"

    structured_b = measured["applied_structured_b"]
    record_b = measured["structured_record_b"]
    assert record_b["status"] == "structured_fast_path", record_b["status"]
    assert np.array_equal(structured_b, measured["applied_two_round_b"]), (
        f"{backend}: 新会话结构快路径与同会话两轮 act 不逐位相等"
    )
    assert np.array_equal(structured_b, measured["applied_structured_a"]), (
        f"{backend}: 跨会话快路径 act 与存盘会话不逐位相等（mod 没完整复现改善）"
    )
    oracle_custom_b = measured["oracle_builtin_b"] + measured["contribution_b"]
    dev_b = _relative(structured_b, oracle_custom_b)
    print(f"[{backend}] 重载后快路径 dev={dev_b:.3e}")
    assert dev_b <= REFERENCE_TOL, (
        f"{backend}: 新会话快路径对独立参考偏差 {dev_b:.3e} > {REFERENCE_TOL:.0e}"
    )
