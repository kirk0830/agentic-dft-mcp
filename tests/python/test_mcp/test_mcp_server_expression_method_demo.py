"""wave-13/24b：RSI demo ②——自定义方法算符（scissor 开隙修正，可执行叙事集成测试）。

一段可执行叙事：agent 用两轮 client 环实现一个物理上有意义的方法级算符，独立参考验证，
进表达式 act。测试扮演 agent / RSI 编排者，被测路径全走 ``tools/call``（禁绕 tool 面、
禁 import 生产热路径替代编排）。五步：

1. **铺驻留态**：Si 金刚石 Γ-only skill SCF（``run_scf_to_convergence``，默认表达式铺驻留态；
   SCF 不消费编辑后的表达式，故 scissor 不进 SCF）。
2. **declare**：``edit_operator_expression(op="add", name="scissor", kind="custom", contract=...)``，
   ``inputs=["psi"]``（最小必要：只导出 ψ），Δ=0.1 Ha；贡献第 n 行 = Δ·ψ_n
   （n ≥ n_occ=2，Si 4 电子 2 条占据带）。契约 output shape/dtype/units/layout 照 20c 格式。
3. **act 两轮**：phase 1 ``hpsi`` → ``awaiting_custom_contribution`` → ``attach_export`` 导出 ψ →
   agent 自己算 Δ·ψ_n（仅导带行）→ phase 2 ``hpsi(custom_contribution={"scissor":
   import_payload(...)})``；重复 2 次（同一修正反复生效）。
4. **validate**：独立 numpy 参考（``adm.scf.hamiltonian`` 参考核 + scissor 贡献）≤1e-12；
   ``DISTINCT_FLOOR`` 区分度（改善真进 act，非空操作）；**逐带 Rayleigh 商位移**：
   导带行贡献恰为 Δ·ψ_n ⇒ act 输出上 ⟨ψ_n|H|ψ_n⟩/⟨ψ_n|ψ_n⟩ 比 phase 1 位移恰为 Δ，
   占据带不动；另加契约违约负例（错 dtype / 错 shape 被拒、pending 保留可重交）与
   可逆性收尾（``remove`` 后 act 回默认、scissor 效应消失）。
5. **诚实口径（硬约束）**：``solve_warm`` / ``eigensolve`` 的 C++ 内部 H 作用**不消费表达式**
   ⇒ **禁声称本征值移动**；scissor 的物理效应只在 act 层（``hpsi`` 输出 / Rayleigh 商）展示。

三轨 threads / gpu / mpi 参数化（skill SCF + 两轮 act 三轨全有先例）；缺依赖显式 skip，
绝不假绿。每 backend 一条昂贵腿（一次小 Si SCF + 多次 act），结果跨四个断言用例共享
（``_MEASURED`` 缓存），``@pytest.mark.timeout(1800)`` + autouse ``close_all_sessions()`` 收尾。
mpi 轨 ψ 经 ``FETCH_FIELD`` 取回（22e 先例），本 demo 不断言 transport 字节口径。

运行（abk-gpu 有 mcp SDK，threads 轨真跑；abk-py 无 SDK 则整模块显式 skip）：

    python -m pytest tests/python/test_mcp/test_mcp_server_expression_method_demo.py -q
"""

from __future__ import annotations

import asyncio
import sys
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
#: 逐 backend 的 ``init_session`` 入参（mpi 轨由 server 拉起计算子进程，client 零 MPI）。
SESSION_ARGS = {
    "threads": {"n_threads": 1},
    "gpu": {"n_threads": 1},
    "mpi": {"n_ranks": 1, "rpc_timeout": 120.0},
}
REFERENCE_TOL = 1e-12
DISTINCT_FLOOR = 1e-6
RAYLEIGH_TOL = 1e-8  # Ha：scissor 位移绝对容差（phase1/phase2 差即贡献，浮点余量充足）
REVERSIBILITY_TOL = 1e-6  # Ha：默认快路径 vs numpy 参考组合的浮点结合序差
DELTA = 0.1  # Ha：scissor 开隙量
N_OCC = 2  # Si 4 电子 ⇒ 2 条占据带；导带行 n ≥ 2
ACTS = 2  # 成功两轮 act 次数（≥2 让同一修正反复生效）
ITEM = "scissor"
AWAITING = "awaiting_custom_contribution"
APPLIED = "custom_contribution_applied"

#: 自定义项 output 契约（与 Hψ 同布局：nband × ng_w(ik)、complex128；照 20c 格式）。
OUTPUT = {
    "shape": ["nband", "ng_w(ik)"],
    "dtype": "complex128",
    "units": "Hartree·系数",
    "layout": "C-order (nband, ng_w(ik))，行序同 hpsi 输出",
}
#: scissor 开隙修正：``inputs=["psi"]``（只导出 ψ；代码留 agent 进程），贡献 Δ·ψ_n（导带行）。
SCISSOR_CONTRACT = {
    "inputs": ["psi"],
    "output": dict(OUTPUT),
    "physical_description": "scissor 开隙修正：导带 n≥2 贡献 Δ·ψ_n（Δ=0.1 Ha，agent 客户端自写）",
}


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


def _inline(array: object) -> dict:
    """内联载荷（``{"real", "imag"}``；负例用，契约边界先于大数组 transport）。"""
    values = np.asarray(array, dtype=np.complex128)
    return {"real": values.real.tolist(), "imag": values.imag.tolist()}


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
    """``adm.scf.hamiltonian`` 参考核组内置五项作 Hψ（只读复用，禁改公式）。"""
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


def _rayleigh(psi: np.ndarray, applied: np.ndarray) -> np.ndarray:
    """逐带 Rayleigh 商 ⟨ψ_n|Hψ_n⟩/⟨ψ_n|ψ_n⟩（商取实部，虚部另断言近零）。"""
    numerator = np.einsum("bg,bg->b", psi.conj(), applied)
    denominator = np.einsum("bg,bg->b", psi.conj(), psi)
    assert np.all(denominator > 0.0), "ψ 行零范数——Rayleigh 商无意义"
    quotient = numerator / denominator
    assert float(np.max(np.abs(quotient.imag))) <= RAYLEIGH_TOL, "Rayleigh 商虚部过大"
    return np.asarray(quotient.real, dtype=np.float64)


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
    n_kpoints = int(np.prod(np.asarray(config["kmesh"], dtype=np.int64)))
    assert n_kpoints == 1, f"{backend}: Si 夹具不是 Γ-only（nk={n_kpoints}），本 demo 只断 ik=0"
    session = default_registry().get(session_id)
    operands = _resident_operands(session, int(pws["npt"]), tuple(int(v) for v in pws["grid_shape"]))
    oracle_builtin = _reference_hpsi(
        operands["coefficients"], operands["kinetic"], operands["sphere"],
        operands["potential_all"], operands["kb_p"], operands["kb_blocks"],
        operands["kb_offsets"],
        operands["grid_shape"], operands["volume"],
    )
    return session_id, {"operands": operands, "oracle_builtin": oracle_builtin}


async def _two_round(
    client: Client, session_id: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict, dict]:
    """一次两轮 act：phase 1 导出 ψ → agent 算 Δ·ψ_n（导带）→ phase 2 shm 提交；回 (act, 贡献, 基底, ψ, 两态 metadata)。"""
    awaiting = await _tool(client, "hpsi", session_id=session_id, ik=0)
    assert "error" not in awaiting, awaiting.get("error")
    block = awaiting["diagnostics"]["custom_act"]
    assert block["status"] == AWAITING, block["status"]
    operands = next(entry["operands"] for entry in block["items"] if entry["name"] == ITEM)
    assert set(operands) == {"psi"}, f"scissor 只声明 inputs=['psi']，导出却是 {set(operands)}"
    psi = _exported(operands["psi"])
    assert psi.shape[0] > N_OCC, f"nband={psi.shape[0]} 不足以分出占据/导带（n_occ={N_OCC}）"
    phase1 = _applied(awaiting, session_id)
    contribution = np.zeros_like(psi, dtype=np.complex128)
    contribution[N_OCC:, :] = DELTA * psi[N_OCC:, :]
    applied_record = await _tool(
        client, "hpsi", session_id=session_id, ik=0,
        custom_contribution={ITEM: bulk_transport.import_payload(contribution)},
    )
    assert "error" not in applied_record, applied_record.get("error")
    applied_block = applied_record["diagnostics"]["custom_act"]
    assert applied_block["status"] == APPLIED, applied_block["status"]
    return _applied(applied_record, session_id), contribution, phase1, psi, awaiting, applied_record


async def _measure(backend: str) -> dict:
    """一格一轨：SCF → declare → 两轮 act ×ACTS → 违约负例 → 合法重交 → remove 回默认。"""
    async with Client(build_server()) as client:
        session_id, context = await _scf(client, backend)
        try:
            added = await _tool(
                client, "edit_operator_expression", session_id=session_id, op="add",
                name=ITEM, kind="custom", contract=SCISSOR_CONTRACT,
            )
            assert "error" not in added, added.get("error")
            for _ in range(ACTS):
                applied, contribution, phase1, psi, awaiting, applied_record = await _two_round(
                    client, session_id
                )

            # 契约违约负例：错 dtype / 错 shape 都应被拒，pending 保留可重交（20c 同构口径）。
            violations: dict[str, dict] = {}
            bad_cases = {
                "dtype": np.zeros(psi.shape, dtype=np.float64).tolist(),
                "shape": _inline(np.zeros((psi.shape[0] + 1, psi.shape[1]), np.complex128)),
            }
            for label, bad in bad_cases.items():
                await _tool(client, "hpsi", session_id=session_id, ik=0)  # phase 1 重来
                record = await _tool(
                    client, "hpsi", session_id=session_id, ik=0,
                    custom_contribution={ITEM: bad},
                )
                assert "error" in record, f"{backend}/{label}: 违约未被拒"
                pending = (await _tool(client, "session_status", session_id=session_id))[
                    "expression"
                ]["pending"]
                assert pending is not None, f"{backend}/{label}: 违约清了 pending（无法重交）"
                violations[label] = {"record": record, "pending_after": pending}

            resubmit_record = await _tool(
                client, "hpsi", session_id=session_id, ik=0,
                custom_contribution={ITEM: bulk_transport.import_payload(contribution)},
            )
            assert "error" not in resubmit_record, resubmit_record.get("error")
            resubmitted = _applied(resubmit_record, session_id)

            # 可逆性收尾：remove 后 act 回默认（表达式编辑可逆；scissor 效应只在 act 层）。
            removed = await _tool(
                client, "edit_operator_expression", session_id=session_id, op="remove", name=ITEM
            )
            assert "error" not in removed, removed.get("error")
            default_record = await _tool(client, "hpsi", session_id=session_id, ik=0)
            assert "custom_act" not in default_record["diagnostics"], "remove 后仍进两轮协议"
            default_values = _applied(default_record, session_id)
        finally:
            await _tool(client, "close", session_id=session_id)

    return {
        "backend": backend,
        "added": added,
        "awaiting": awaiting,
        "applied_record": applied_record,
        "applied": applied,
        "contribution": contribution,
        "phase1": phase1,
        "psi": psi,
        "oracle_builtin": context["oracle_builtin"],
        "violations": violations,
        "resubmitted": resubmitted,
        "removed": removed,
        "default_values": default_values,
    }


#: 每 backend 只跑一次昂贵腿（SCF + 多次 act）；四个用例共享同一份测量。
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
def test_scissor_act_matches_independent_reference(backend: str) -> None:
    """叙事 ③④：两轮 act 对独立 numpy 参考 ≤1e-12 + 区分度 + 状态/操作数契约 + 合法重交逐位。"""
    reason = _skip_reason(backend)
    if reason is not None:
        pytest.skip(reason)
    measured = _measured(backend)
    oracle_custom = measured["oracle_builtin"] + measured["contribution"]

    awaiting = measured["awaiting"]
    assert awaiting["status"] == AWAITING, awaiting["status"]
    block = awaiting["diagnostics"]["custom_act"]
    assert [entry["name"] for entry in block["items"]] == [ITEM]
    assert measured["applied_record"]["status"] == APPLIED
    dev = _relative(measured["applied"], oracle_custom)
    gain = _relative(measured["applied"], measured["oracle_builtin"])
    print(f"[{backend}] scissor act dev={dev:.3e} | 贡献相对幅度={gain:.3e}")
    assert dev <= REFERENCE_TOL, (
        f"{backend}: 两轮 act 对 numpy 独立参考偏差 {dev:.3e} > {REFERENCE_TOL:.0e}"
    )
    assert gain > DISTINCT_FLOOR, f"{backend}: scissor 贡献没进 act（相对幅度 {gain:.3e}）"
    assert np.array_equal(measured["resubmitted"], measured["applied"]), (
        f"{backend}: 违约后合法重交与首次 act 不逐位相等"
    )


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.timeout(1800)
def test_rayleigh_shift_is_delta_only_on_conduction_bands(backend: str) -> None:
    """叙事 ④：逐带 Rayleigh 商位移 = Δ（n≥2）/ 0（占据带）——效应只在 act 层，禁声称本征值移动。"""
    reason = _skip_reason(backend)
    if reason is not None:
        pytest.skip(reason)
    measured = _measured(backend)
    base = _rayleigh(measured["psi"], measured["phase1"])
    shifted = _rayleigh(measured["psi"], measured["applied"])
    shift = shifted - base
    occupied, conduction = shift[:N_OCC], shift[N_OCC:]
    print(
        f"[{backend}] Rayleigh 商位移(Ha)=" + ", ".join(f"{value:+.6e}" for value in shift)
        + f" | 导带期望 Δ={DELTA:+.3f}"
    )
    assert np.all(np.abs(occupied) <= RAYLEIGH_TOL), (
        f"{backend}: 占据带 Rayleigh 商不该动（位移 {occupied}）"
    )
    assert np.all(np.abs(conduction - DELTA) <= RAYLEIGH_TOL), (
        f"{backend}: 导带 Rayleigh 商位移 {conduction} ≠ Δ={DELTA}"
    )


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.timeout(1800)
def test_contract_violations_rejected_and_pending_retained(backend: str) -> None:
    """叙事 ④ 负例：错 dtype / 错 shape 回 ``contract_violation``、pending 保留、合法重交成功。"""
    reason = _skip_reason(backend)
    if reason is not None:
        pytest.skip(reason)
    violations = _measured(backend)["violations"]
    for label in ("dtype", "shape"):
        case = violations[label]
        record = case["record"]
        assert "error" in record, f"{backend}/{label}: 违约未被拒"
        assert record["error"]["code"] == "contract_violation", (
            f"{backend}/{label}: code={record['error']['code']!r}"
        )
        assert label in str(record["error"]["message"]), (
            f"{backend}/{label}: 报错未点名 {label}"
        )
        assert case["pending_after"] is not None, f"{backend}/{label}: pending 被清"


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.timeout(1800)
def test_remove_restores_default_act(backend: str) -> None:
    """叙事 ④ 可逆收尾：``remove`` 后单轮 act 回默认，scissor 效应（Rayleigh 位移）消失。"""
    reason = _skip_reason(backend)
    if reason is not None:
        pytest.skip(reason)
    measured = _measured(backend)
    base = _rayleigh(measured["psi"], measured["phase1"])
    restored = _rayleigh(measured["psi"], measured["default_values"])
    residual = restored - base
    gain_removed = _relative(measured["default_values"], measured["oracle_builtin"])
    print(
        f"[{backend}] remove 后残差(Ha)="
        + ", ".join(f"{value:+.3e}" for value in residual)
        + f" | 默认 vs 内置参考 {gain_removed:.3e}"
    )
    assert np.all(np.abs(residual) <= REVERSIBILITY_TOL), (
        f"{backend}: remove 后 Rayleigh 商仍有 scissor 残差 {residual}"
    )
    assert gain_removed <= REFERENCE_TOL, (
        f"{backend}: remove 后 act 仍偏离内置参考（相对 {gain_removed:.3e}）"
    )
