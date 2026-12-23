"""wave-9/20d 收官实证：``g_diagonal`` 声明式快路径 vs 20c 两轮 client 环（三轨对照）。

**被测断言（卡内「路线畅通硬保证」的硬判据）**

同一 ``α·动能`` 型自定义项，两路各跑一遍，三轨（threads / gpu / mpi）逐轨对照：

1. **两轮 client 环**（20c）：``edit_operator_expression(op="add", kind="custom", contract=…)`` →
   ``hpsi`` phase 1（导出 psi/kinetic，``status="awaiting_custom_contribution"``）→ 测试进程按 agent
   代码算 ``α·kinetic·ψ`` → ``hpsi(custom_contribution=…)`` phase 2（``custom_contribution_applied``）。
2. **``g_diagonal`` 单轮快路径**：``contract`` 加 ``structure="g_diagonal"`` + ``table=α·kinetic``
   （数据声明，不是代码）→ 一次 ``hpsi`` 即完成（``status="structured_fast_path"``，无 awaiting、
   无操作数导出、无贡献回传）。

硬判据：两路结果 **≤1e-12** 一致；快路径对「仅内置」结果有 >1e-6 的相对区分度（贡献真进了 act）；
``performance_report`` 显示快路径 bulk transport 往返 **0**（两轮环 exports ≥ 2 + imports ≥ 1）、
单次 act 的耗时显著低于整轮环（phase 1 + agent 自算 + phase 2）；GPU 轨快路径的
``cost.device_ms`` 非零（device 上对角乘）。

MPI 轨诚实口径（卡内契约 7）：server 侧执行需新 wire op，本卡零 C++ 改动 ⇒ 该轨结构项由 client
侧参考组合执行（ψ 经既有 FETCH 路径取回，**不是** bulk transport），报告 ``structured.note`` 注明
「快路径待 wire 扩展」；实证以 threads/GPU 的数字为准。

冻结面：``tools/list`` 73 逐字（wave-11 admmod +3、wave-B feedback +1、wave-23/C17 性能时间维观测 +1、wave-23/C18 火焰图观测 +1；结构快路径只扩 ``edit_operator_expression`` 契约，不新增 tool）。

运行（abk-gpu + MCP SDK + GPU/MPI 环境）：

    python -m pytest tests/python/test_mcp/test_mcp_performance_structured.py -q
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from time import perf_counter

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

from adm import bulk_transport  # noqa: E402
from adm.mcp._registry import default_registry  # noqa: E402
from adm.mcp._values import resolve_array  # noqa: E402
from adm.mcp.server import build_server  # noqa: E402
from adm.scf import enumerate_planewaves  # noqa: E402
from adm.scf.hamiltonian import hpsi_kb_blocks, hpsi_kinetic, hpsi_potential  # noqa: E402
from adm.scf.planewave import fft_grid_to_g  # noqa: E402
from adm.session import density_g_rows, density_rows, scatter_rows, wave_rows  # noqa: E402
from fastmcp import Client  # noqa: E402
from mcp_server_cases import (  # noqa: E402
    SCF_KWARGS,
    Bridge,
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
SESSION_ARGS = {
    "threads": {"n_threads": 1},
    "gpu": {"n_threads": 1},
    "mpi": {"n_ranks": 1, "rpc_timeout": 120.0},
}
#: 两路结果必须一致到这一相对容差（同一物理，只差乘法结合序 / 累加序）。
REFERENCE_TOL = 1e-12
#: 贡献必须真进 act：含贡献结果对「仅内置」结果的相对差下界。
DISTINCT_FLOOR = 1e-6
#: 快路径整次 act 必须显著低于两轮整环（phase 1 + agent 自算 + phase 2）的倍数下界。
SPEEDUP_FLOOR = 1.5

#: 测试扮演 agent 的对角修正强度（``H += α·T``；table(G) = α·kinetic(G)）。
ALPHA = 0.25
#: ``output`` 声明（两路共用；与 ``Hψ`` 形状/dtype 契约同一口径）。
OUTPUT = {
    "shape": ["nband", "ng_w(ik)"],
    "dtype": "complex128",
    "units": "Hartree·系数",
    "layout": "C-order (nband, ng_w(ik))，行序同 hpsi 输出",
}
TWO_ROUND_CONTRACT = {
    "inputs": ["psi", "kinetic"],
    "output": dict(OUTPUT),
    "physical_description": "α·动能对角修正（agent 客户端自写算符，两轮环）",
}

#: 冻结 tool 面（73 逐字；wave-11 admmod 持久化 +3、25c-2 pwproj +2、wave-B feedback +1、
#: wave-21/W3 通用网格原语 +2、wave-21/W6 谱求和/球格点构造 +2、wave-23/C17 gantt_tool +1、
#: wave-23/C18 flamegraph_tool +1；快路径不新增 tool）。
FROZEN_TOOLS = (
    "init_session", "list_sessions", "session_status", "setup", "clean", "close",
    "allocate_eigensolve", "allocate_kb", "allocate_rho", "allocate_potential",
    "allocate_forces", "allocate_stress", "execute_sequence", "edit_operator_expression", "save_mod", "load_mod",
    "list_mods", "read_upf",
    "make_mp_kmesh", "generate_gbas_k", "estimate_nbands", "calc_vnn",
    "eigensolve", "hpsi", "rayleigh_ritz", "accept_wfc", "rho_from_wfc", "potential_grid",
    "grid_to_g", "g_to_grid", "forces", "calc_stress", "pwproj", "calc_occupation", "accumulate_rho",
    "calc_energy", "calc_drho", "check_rho_e_conv", "mix_rho", "init_wfc", "solve_warm",
    "init_rho_from_atomic", "init_kbproj_vloc_core_tables", "init_pwproj_tables", "init_gplusk_ekin_kb",
    "calc_vh_vloc_vxc", "set_positions_charges", "symmetrize_rho_g", "inspect_field",
    "push_field", "performance_report", "run_to_convergence", "validate_forces_fd",
    "validate_stress_fd", "submit_feedback", "select_stage", "list_tools_paged",
    "allocate_boxes", "integrate_boxes", "interpolate_grid", "spectral_sum",
    "build_spherical_grid",
    "upload_wave_to_boxes", "accumulate_boxes_to_grid", "box_fft_to_g",
    "box_fft_g_to_boxes", "spread_g_to_boxes", "gather_boxes_to_g",
    "gantt_tool",
    "flamegraph_tool",
    "calc_symmetry_ops",
    "calc_ir_kpoints",
    "symmetrize_forces",
)


@pytest.fixture(autouse=True)
def _release_sessions():
    """每用例收尾：关会话 + 清备料/会话槽表（句柄与 shm 段跨用例失效，防串味）。"""
    yield
    close_all_sessions()


def _skip_reason(backend: str) -> str | None:
    if backend == "gpu":
        return gpu_skip_reason()
    if backend == "mpi":
        return mpi_skip_reason()
    return None


def _relative(values: np.ndarray, reference: np.ndarray) -> float:
    """相对偏差 ``max|Δ| / max|reference|``（参考非零由构型保证）。"""
    scale = float(np.max(np.abs(reference)))
    assert scale > 0.0, "参考为零 ⇒ 对照没有区分度"
    return float(np.max(np.abs(np.asarray(values) - reference))) / scale


def _applied(record: dict, session_id: str, ik: int = 0) -> np.ndarray:
    """``hpsi`` tool 回传 → 驻留 ``hpsi_apply(ik)`` 的值（拷贝，会话关闭后仍可用）。"""
    assert "error" not in record, record.get("error")
    values = resolve_array(record["handles"]["hpsi_apply"], session_id, from_resident=True, index=ik)
    return np.array(values, dtype=np.complex128, copy=True)


def _exported(descriptor: dict) -> np.ndarray:
    """agent 侧取导出操作数：attach 零拷贝 view → 拷贝自持 → detach（段归 server 管）。"""
    view = bulk_transport.attach_export(
        descriptor["name"], descriptor["shape"], descriptor["dtype"]
    )
    try:
        return np.array(view, copy=True)
    finally:
        bulk_transport.detach(descriptor["name"])


async def _edit(client: Client, **arguments: object) -> dict:
    """``edit_operator_expression``（``name`` 与 ``Bridge.call`` 的位置参数同名，直连 client）。"""
    return payload(await client.call_tool("edit_operator_expression", arguments))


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
    """``adm.scf.hamiltonian`` 参考核对内置五项作 ``Hψ``（只读复用，禁改核）。"""
    applied = np.asarray(hpsi_kinetic(coefficients, kinetic), dtype=np.complex128)
    applied = applied + hpsi_potential(coefficients, potential_g, sphere_index, grid_shape)
    return applied + hpsi_kb_blocks(coefficients, kb_p, kb_blocks, kb_offsets, volume)


def _resident_operands(session: object, npt: int, grid_shape: tuple[int, ...]) -> dict:
    """各轨既有读路径取驻留操作数（threads 视图 / gpu 快照 / mpi FETCH），拷贝成测试自持 numpy。"""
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


async def _two_round(client: Client, bridge: Bridge, session_id: str) -> dict:
    """20c 两轮 client 环全链（metrics 供快路径对照）。"""
    await _edit(client, session_id=session_id, op="reset")
    added = await _edit(
        client, session_id=session_id, op="add", name="alpha_k", kind="custom",
        contract=TWO_ROUND_CONTRACT,
    )
    assert "error" not in added, added.get("error")
    phase1 = await bridge.call("hpsi", session_id=session_id, ik=0)
    item_operands = next(
        entry["operands"]
        for entry in phase1["diagnostics"]["custom_act"]["items"]
        if entry["name"] == "alpha_k"
    )
    begin = perf_counter()
    export_psi = _exported(item_operands["psi"])
    export_kinetic = _exported(item_operands["kinetic"])
    contribution = np.asarray(
        ALPHA * np.einsum("bg,g->bg", export_psi, export_kinetic), np.complex128
    )
    agent_ms = (perf_counter() - begin) * 1000.0
    # shm 载荷（大贡献的正式通道；imports/copies 记进 transport 账，与快路径的 0 形成对照）。
    phase2 = await bridge.call(
        "hpsi", session_id=session_id, ik=0,
        custom_contribution={"alpha_k": bulk_transport.import_payload(contribution)},
    )
    report = (await bridge.call("performance_report", session_id=session_id))["data"]
    return {
        "phase1": phase1,
        "phase2": phase2,
        "contribution": contribution,
        "agent_ms": agent_ms,
        "phase1_ms": float(phase1["cost"]["wall_ms"]),
        "phase2_ms": float(phase2["cost"]["wall_ms"]),
        "rounds": report["custom_rounds"],
        "transport": report["transport"],
        "acts": report["acts"],
    }


async def _measure(backend: str) -> dict:
    """一格一轨：SCF 铺好驻留量 → 两轮 client 环 → 清零计量（物理态不动）→ g_diagonal 单轮快路径。"""
    raw = si_input()
    config = prepared_input()
    pws = enumerate_planewaves(
        np.asarray(config["cell"], np.float64), float(config["cutoff_hartree"])
    )
    npt = int(pws["npt"])
    grid_shape = tuple(int(value) for value in pws["grid_shape"])

    async with Client(build_server()) as client:
        bridge = Bridge(client)
        names = tuple(tool.name for tool in await bridge.listing())
        opened = await bridge.call("init_session", backend=backend, **SESSION_ARGS[backend])
        assert "error" not in opened, opened.get("error")
        session_id = str(opened["context"]["session_id"])
        try:
            report = await bridge.call(
                "run_to_convergence",
                session_id=session_id,
                config=wire(raw),
                use_nlcc=False,
                **SCF_KWARGS,
            )
            assert "error" not in report, report.get("error")
            assert report["data"]["converged"] is True, (
                f"{backend}: SCF 未收敛（{report['data']['n_iterations']} 代）——本门前提不成立"
            )
            session = default_registry().get(session_id)
            operands = _resident_operands(session, npt, grid_shape)
            oracle_builtin = _reference_hpsi(
                operands["coefficients"],
                operands["kinetic"],
                operands["sphere"],
                operands["potential_all"],
                operands["kb_p"],
                operands["kb_blocks"],
                operands["kb_offsets"],
                grid_shape,
                operands["volume"],
            )
            # 两路共用的对角表 = α·kinetic(G)（``g_diagonal`` 贡献 = table(G)·ψ）。
            table = np.asarray(ALPHA * operands["kinetic"], dtype=np.float64)

            two_round = await _two_round(client, bridge, session_id)
            two_round_values = _applied(two_round["phase2"], session_id)

            # 清零只清计量（物理态不动）：随后快路径的 transport 账必须从 0 起算。
            await bridge.call("performance_report", session_id=session_id, reset=True)

            await _edit(client, session_id=session_id, op="reset")
            declared = await _edit(
                client, session_id=session_id, op="add", name="diag_k", kind="custom",
                contract={
                    "structure": "g_diagonal",
                    "table": table.tolist(),
                    "output": dict(OUTPUT),
                    "physical_description": "α·动能对角结构（server 侧单轮快路径）",
                },
            )
            assert "error" not in declared, declared.get("error")
            view = (await bridge.call("session_status", session_id=session_id))["expression"]
            fast = await bridge.call("hpsi", session_id=session_id, ik=0)
            fast_values = _applied(fast, session_id)
            fast_report = (await bridge.call("performance_report", session_id=session_id))["data"]
        finally:
            await bridge.call("close", session_id=session_id)

    return {
        "backend": backend,
        "names": names,
        "psi": operands["coefficients"],
        "table": table,
        "oracle_builtin": oracle_builtin,
        "two_round": two_round,
        "two_round_values": two_round_values,
        "fast": fast,
        "fast_values": fast_values,
        "fast_report": fast_report,
        "view": view,
    }


#: 每 backend 只跑一次昂贵腿（三测试共享；关闭会话后的 numpy 拷贝已脱离驻留）。
_MEASURED: dict[str, dict] = {}


def _measured(backend: str) -> dict:
    cached = _MEASURED.get(backend)
    if cached is None:
        cached = asyncio.run(_measure(backend))
        _MEASURED[backend] = cached
    return cached


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.timeout(1800)  # 一次 SCF + 两轮环 + 快路径 + 参考重算
def test_structured_fast_path_matches_two_round_loop(backend: str) -> None:
    """两路结果 ≤1e-12 一致；快路径对仅内置结果有区分度；状态机单轮（无 awaiting）。"""
    reason = _skip_reason(backend)
    if reason is not None:
        pytest.skip(reason)
    measured = _measured(backend)
    psi = measured["psi"]
    oracle_custom = measured["oracle_builtin"] + measured["two_round"]["contribution"]
    oracle_fast = measured["oracle_builtin"] + psi * measured["table"]
    two_round_dev = _relative(measured["two_round_values"], oracle_custom)
    fast_dev = _relative(measured["fast_values"], oracle_fast)
    cross_dev = _relative(measured["fast_values"], measured["two_round_values"])
    gain = _relative(measured["fast_values"], measured["oracle_builtin"])
    print(
        f"[{backend}] dev two_round={two_round_dev:.3e} fast={fast_dev:.3e} "
        f"cross={cross_dev:.3e} | 快路径相对幅度={gain:.3e}"
    )
    for label, deviation in (
        ("two-round-contribution", two_round_dev),
        ("structured-fast-path", fast_dev),
        ("fast-vs-two-round", cross_dev),
    ):
        assert deviation <= REFERENCE_TOL, (
            f"{backend}: {label} 相对偏差 {deviation:.3e} > {REFERENCE_TOL:.0e}"
            "（先查项序/表长度/乘法结合序；禁改参考核凑数）"
        )
    assert gain > DISTINCT_FLOOR, f"{backend}: 结构项贡献没进 act（相对幅度 {gain:.3e}）"
    assert measured["two_round"]["phase1"]["status"] == "awaiting_custom_contribution"
    assert measured["two_round"]["phase2"]["status"] == "custom_contribution_applied"
    assert measured["fast"]["status"] == "structured_fast_path", (
        f"{backend}: 结构项 act 不是单轮快路径（status={measured['fast'].get('status')!r}）"
    )
    assert "custom_act" not in measured["fast"]["diagnostics"], (
        f"{backend}: 结构项仍走两轮协议（出现 custom_act awaiting 面）"
    )
    block = measured["fast"]["diagnostics"]["structured_act"]
    assert block["status"] == "structured_fast_path"
    assert [entry["name"] for entry in block["items"]] == ["diag_k"]
    assert block["pending"] is None
    item = next(entry for entry in measured["view"]["items"] if entry["name"] == "diag_k")
    assert item["structure"] == "g_diagonal"
    assert item["contract"]["table"]["handle"].startswith("buf://")
    assert item["contract"]["table"]["shape"] == [int(measured["table"].size)]


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.timeout(1800)
def test_fast_path_is_transport_free_and_cheaper(backend: str) -> None:
    """报告：快路径 bulk transport 往返 0（两轮环 exports≥2/imports≥1）、单轮 act 耗时显著低。"""
    reason = _skip_reason(backend)
    if reason is not None:
        pytest.skip(reason)
    measured = _measured(backend)
    two_round = measured["two_round"]
    fast_report = measured["fast_report"]

    assert fast_report["structured"]["bulk_transport_roundtrips"] == 0
    assert fast_report["structured"]["acts"] == 1
    assert [row["name"] for row in fast_report["structured"]["items"]] == ["diag_k"]
    assert fast_report["transport"]["exports"] == 0, (
        f"{backend}: 快路径仍导出操作数（exports={fast_report['transport']['exports']}）"
    )
    assert fast_report["transport"]["imports"] == 0
    assert fast_report["transport"]["copies"] == 0
    assert fast_report["custom_rounds"] == [], (
        f"{backend}: 快路径写了两轮拆分记录（{fast_report['custom_rounds']}）"
    )
    assert fast_report["acts"]["structured_acts"] == 1

    assert two_round["transport"]["exports"] >= 2, (
        f"{backend}: 两轮环操作数导出不足（{two_round['transport']['exports']}）"
    )
    assert two_round["transport"]["imports"] >= 1
    assert two_round["transport"]["copies"] >= 3
    assert len(two_round["rounds"]) == 1
    round_record = two_round["rounds"][0]
    assert round_record["item_names"] == ["alpha_k"]
    assert round_record["phase1_export_ms"] >= 0.0
    assert round_record["phase2_resolve_ms"] >= 0.0
    assert round_record["agent_gap_ms"] >= 0.0
    assert round_record["cycle_ms"] == pytest.approx(
        round_record["phase1_export_ms"] + round_record["phase2_resolve_ms"]
    )

    fast_ms = float(measured["fast"]["cost"]["wall_ms"])
    two_round_ms = two_round["phase1_ms"] + two_round["agent_ms"] + two_round["phase2_ms"]
    ratio = two_round_ms / fast_ms if fast_ms > 0 else float("inf")
    print(
        f"[{backend}] 快路径单轮 act={fast_ms:.2f} ms vs 两轮整环={two_round_ms:.2f} ms "
        f"（phase1={two_round['phase1_ms']:.2f} + agent={two_round['agent_ms']:.2f} + "
        f"phase2={two_round['phase2_ms']:.2f}）| 加速比={ratio:.2f}×"
    )
    assert fast_ms < two_round_ms, (
        f"{backend}: 快路径不比两轮环快（{fast_ms:.2f} ms vs {two_round_ms:.2f} ms）"
    )
    assert ratio >= SPEEDUP_FLOOR, (
        f"{backend}: 加速比 {ratio:.2f}× < {SPEEDUP_FLOOR}×（单次 act + 无 transport 应显著低）"
    )

    if backend == "gpu":
        cost = measured["fast"]["cost"]
        assert cost["clock"] == "perf_counter+device_sync"
        assert cost["device_synchronized"] is True
        assert cost["device_ms"] is not None and float(cost["device_ms"]) > 0.0, (
            "GPU 轨快路径没有实测 device 时间（CUDA event 未生效）"
        )
        assert float(cost["device_ms"]) <= fast_ms + 1.0
    else:
        assert "device_ms" not in measured["fast"]["cost"]
    if backend == "mpi":
        note = fast_report["structured"]["note"]
        assert "wire" in note and "client 参考组合" in note, (
            "MPI 轨结构快路径现状必须诚实注明（wire 未扩展，走 client 参考组合）"
        )
        assert "rpc" in fast_report and fast_report["rpc"]["server_clock"]["opt_in"] is False


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.timeout(1800)
def test_frozen_tool_surface_is_72_on_every_track(backend: str) -> None:
    """``tools/list`` 逐字 73（三轨同形）：快路径只扩契约，不新增 tool 面（admmod/pwproj/feedback/网格原语/谱求和/球格点/allocate_boxes/盒原语/性能时间维观测已计入）。"""
    reason = _skip_reason(backend)
    if reason is not None:
        pytest.skip(reason)
    names = tuple(
        name for name in _measured(backend)["names"] if name != "select_tool_group"
    )
    assert names == FROZEN_TOOLS, (
        f"{backend}: tool 面变了（{len(names)} 个）——结构快路径不应新增 tool"
    )
