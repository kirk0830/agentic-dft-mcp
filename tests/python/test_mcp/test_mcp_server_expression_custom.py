"""wave-9/20c 发布门：自定义项（agent 自写算符）**两轮 client 执行环**的三轨实测。

**被测路径（全部走 ``tools/call``；测试扮演 agent，不在测试里绕过 tool 面）**

1. **契约注册**：``edit_operator_expression(op="add", kind="custom", contract=…)`` 把项名 + 契约
   （``inputs`` 场名 + ``output`` 的 shape/dtype/units/layout）登记进表达式，server **不接收任何
   代码**。
2. **phase 1**：``hpsi`` 无 ``custom_contribution`` ⇒ 内置项走 20b numpy 参考组合，各项声明的
   操作数经 20a bulk transport 导出（描述符在 ``diagnostics.custom_act.items[*].operands``），
   metadata ``status="awaiting_custom_contribution"`` + pending 视图 + 提交指引。
3. **agent 侧自算**：测试用 ``attach_export`` 取导出 view，按自己写的 numpy 代码算贡献
   ``α·kinetic·ψ``（demo 的 α·动能对角修正），与驻留值逐位一致。
4. **phase 2**：``hpsi(custom_contribution={项名: 句柄/内联/shm 载荷})`` ⇒ 契约校验后按表达式
   项序左结合累加；对独立 numpy 参考 ``≤1e-12``；两种载荷（shm / 内联）逐位一致。
5. **违约同构**：未声明项名 / 缺项 / 错 dtype / 错 shape 四类都回 ``contract_violation``，
   **pending 保留**，随后合法重交成功（可重交性）。
6. **pending 语义**：重复 phase 1 取代旧 pending（``superseded``）；编辑使 pending 失效
   （``pending_invalidated``）；reset 清 pending；无 pending 提交显式报错。
7. **冻结面**：``tools/list`` 73 逐字（wave-11 admmod +3、25c-2 pwproj +2、wave-B feedback +1、wave-23/C17 gantt_tool +1、wave-23/C18 flamegraph_tool +1；hpsi 只是入参扩展，不新增 tool）。

**三轨**：threads / gpu / mpi（P=1 真跑，禁假 skip）。缺依赖的轨显式 skip，绝不假装通过。

运行（abk-gpu + MCP SDK + GPU/MPI 环境）：

    python -m pytest tests/python/test_mcp/test_mcp_server_expression_custom.py -q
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
#: 逐 backend 的 ``init_session`` 入参（mpi 轨由 server 自己拉起计算子进程，client 零 MPI）。
SESSION_ARGS = {
    "threads": {"n_threads": 1},
    "gpu": {"n_threads": 1},
    "mpi": {"n_ranks": 1, "rpc_timeout": 120.0},
}

#: 自定义项贡献对独立参考的相对容差（同一物理、只差 FFT 后端与求和结合序）。
REFERENCE_TOL = 1e-12
#: 贡献必须真的进 act：含贡献结果对不含贡献结果的相对差下界（防"贡献被忽略"静默通过）。
DISTINCT_FLOOR = 1e-6

#: 测试扮演 agent 自写的算符：``H += α·T``（动能对角修正；numpy 代码留在测试进程）。
ALPHA = 0.25
ALPHA_CONTRACT = {
    "inputs": ["psi", "kinetic"],
    "output": {
        "shape": ["nband", "ng_w(ik)"],
        "dtype": "complex128",
        "units": "Hartree·系数",
        "layout": "C-order (nband, ng_w(ik))，行序同 hpsi 输出",
    },
    "physical_description": "α·动能对角修正（agent 客户端自写算符）",
}
#: 25e-3a：KB 逐物种块操作数契约（phase 1 导出 kb_c_block 块数组 + block_offsets 元数据）。
KB_BLOCK_CONTRACT = {
    "inputs": ["psi", "kb_p", "kb_c_block"],
    "output": {
        "shape": ["nband", "ng_w(ik)"],
        "dtype": "complex128",
        "units": "Hartree·系数",
        "layout": "C-order (nband, ng_w(ik))，行序同 hpsi 输出",
    },
    "physical_description": "KB 非局域算符（逐物种块 D_κ + 块列偏移分块施加的操作数探针）",
}
#: 第二项只为覆盖「缺项」违约类；贡献恒零，不改物理参考。
BETA_CONTRACT = {
    "inputs": ["psi"],
    "output": {
        "shape": ["nband", "ng_w(ik)"],
        "dtype": "complex128",
        "units": "Hartree·系数",
        "layout": "C-order (nband, ng_w(ik))，行序同 hpsi 输出",
    },
}

#: 冻结 tool 面（73，逐字；wave-21/W3 通用网格原语 +2、wave-21/W6 谱求和/球格点构造 +2、wave-23/C17 gantt_tool +1、wave-23/C18 flamegraph_tool +1；自定义项只扩 hpsi 入参，不新增 tool）。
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

#: 项级契约记录的物理五要素（与 metadata schema 同一组键）。
METADATA_FIVE = ("quantity", "symbol", "physical_description", "units", "format")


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


def _inline(array: object) -> dict:
    """内联载荷（``{"real", "imag"}``；小数组走 JSON，大数组用 :func:`bulk_transport.import_payload`）。"""
    values = np.asarray(array, dtype=np.complex128)
    return {"real": values.real.tolist(), "imag": values.imag.tolist()}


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
    """``edit_operator_expression`` 的 ``name`` 入参与 ``Bridge.call`` 的位置参数同名，直连 client。"""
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
        "rows_g": rows_g,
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


async def _measure(backend: str) -> dict:
    """一格一轨：skill SCF 铺好驻留量 → 两轮协议全链 + 违约/待定语义 + 元数据。"""
    raw = si_input()
    config = prepared_input()
    pws = enumerate_planewaves(np.asarray(config["cell"], np.float64), float(config["cutoff_hartree"]))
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
            coefficients, kinetic = operands["coefficients"], operands["kinetic"]
            oracle_builtin = _reference_hpsi(
                coefficients,
                kinetic,
                operands["sphere"],
                operands["potential_all"],
                operands["kb_p"],
                operands["kb_blocks"],
                operands["kb_offsets"],
                operands["grid_shape"],
                operands["volume"],
            )
            default_values = _applied(await bridge.call("hpsi", session_id=session_id, ik=0), session_id)

            # ---- 契约注册（server 只持名字 + 契约；代码留在本测试进程） ----
            await _edit(client, session_id=session_id, op="reset")
            alpha_edit = await _edit(
                client, session_id=session_id, op="add", name="alpha_k", kind="custom",
                contract=ALPHA_CONTRACT,
            )
            beta_edit = await _edit(
                client, session_id=session_id, op="add", name="beta_k", kind="custom",
                contract=BETA_CONTRACT,
            )
            assert "error" not in alpha_edit and "error" not in beta_edit

            # ---- phase 1：awaiting + 操作数导出 ----
            awaiting = await bridge.call("hpsi", session_id=session_id, ik=0)
            phase1_values = _applied(awaiting, session_id)
            block = awaiting["diagnostics"]["custom_act"]
            alpha_operands = next(
                entry["operands"] for entry in block["items"] if entry["name"] == "alpha_k"
            )
            export_psi = _exported(alpha_operands["psi"])
            export_kinetic = _exported(alpha_operands["kinetic"])
            contribution = np.asarray(
                ALPHA * np.einsum("bg,g->bg", export_psi, export_kinetic), np.complex128
            )
            beta_zero = np.zeros_like(contribution)
            pending = (await bridge.call("session_status", session_id=session_id))["expression"]["pending"]

            # ---- 重复 phase 1：取代旧 pending（superseded 注明） ----
            again = await bridge.call("hpsi", session_id=session_id, ik=0)
            superseded = again["diagnostics"]["custom_act"]["pending"]["superseded"]

            # ---- phase 2：shm 载荷 → 内联载荷 ----
            shm_payload = {
                "alpha_k": bulk_transport.import_payload(contribution),
                "beta_k": bulk_transport.import_payload(beta_zero),
            }
            applied_shm_record = await bridge.call(
                "hpsi", session_id=session_id, ik=0, custom_contribution=shm_payload
            )
            applied_shm = _applied(applied_shm_record, session_id)
            # pending 是**一次性**的：成功的 phase 2 消耗它，换载荷形态重交须再做一次 phase 1。
            await bridge.call("hpsi", session_id=session_id, ik=0)
            applied_inline_record = await bridge.call(
                "hpsi", session_id=session_id, ik=0,
                custom_contribution={"alpha_k": _inline(contribution), "beta_k": _inline(beta_zero)},
            )
            applied_inline = _applied(applied_inline_record, session_id)
            applied_block = applied_inline_record["diagnostics"]["custom_act"]

            # ---- 四类契约违约（pending 保留，随后合法重交） ----
            violations = {}
            bad_cases = {
                "undeclared": {"alpha_k": _inline(contribution), "beta_k": _inline(beta_zero),
                               "ghost": _inline(beta_zero)},
                "missing": {"alpha_k": _inline(contribution)},
                "dtype": {"alpha_k": np.zeros(coefficients.shape, np.float64).tolist(),
                          "beta_k": _inline(beta_zero)},
                "shape": {"alpha_k": _inline(np.zeros((coefficients.shape[0] + 1, coefficients.shape[1]), np.complex128)),
                          "beta_k": _inline(beta_zero)},
            }
            for label, bad in bad_cases.items():
                await bridge.call("hpsi", session_id=session_id, ik=0)  # phase 1 重来
                violations[label] = await bridge.call(
                    "hpsi", session_id=session_id, ik=0, custom_contribution=bad
                )
                violations[label]["pending_after"] = (
                    await bridge.call("session_status", session_id=session_id)
                )["expression"]["pending"]
            resubmitted = await bridge.call(
                "hpsi", session_id=session_id, ik=0,
                custom_contribution={"alpha_k": _inline(contribution), "beta_k": _inline(beta_zero)},
            )
            applied_resubmit = _applied(resubmitted, session_id)

            # ---- 编辑使 pending 失效 / reset 清 pending ----
            await bridge.call("hpsi", session_id=session_id, ik=0)  # phase 1（留下 pending）
            edit_invalidate = await _edit(client, session_id=session_id, op="remove", name="kb")
            late_edit = await bridge.call(
                "hpsi", session_id=session_id, ik=0,
                custom_contribution={"alpha_k": _inline(contribution), "beta_k": _inline(beta_zero)},
            )
            await bridge.call("hpsi", session_id=session_id, ik=0)  # remove 后的表达式再 phase 1
            reset_invalidate = await _edit(client, session_id=session_id, op="reset")
            late_reset = await bridge.call(
                "hpsi", session_id=session_id, ik=0,
                custom_contribution={"alpha_k": _inline(contribution), "beta_k": _inline(beta_zero)},
            )

            # ---- 25e-3a：kb_c_block 逐物种块操作数（phase 1 导出 + block_offsets 元数据） ----
            await _edit(client, session_id=session_id, op="reset")
            kb_edit = await _edit(
                client, session_id=session_id, op="add", name="kb_probe", kind="custom",
                contract=KB_BLOCK_CONTRACT,
            )
            kb_awaiting = await bridge.call("hpsi", session_id=session_id, ik=0)
            kb_entry = next(
                entry
                for entry in kb_awaiting["diagnostics"]["custom_act"]["items"]
                if entry["name"] == "kb_probe"
            )
            kb_block_descriptor = dict(kb_entry["operands"]["kb_c_block"])
            kb_block_state = {
                "edit_error": kb_edit.get("error"),
                "awaiting_error": kb_awaiting.get("error"),
                "descriptor": kb_block_descriptor,
                "exported": _exported(kb_block_descriptor),
                "operand_names": sorted(str(name) for name in kb_entry["operands"]),
                "blocks": [
                    np.array(session.kb_c_block(kappa), dtype=np.float64, copy=True)
                    for kappa in range(int(session.kb_c_block_count))
                ],
                "offsets": [int(value) for value in session.kb_c_block_offsets()],
                "kb_rank": int(session.kb_rank),
                "kb_p_dtype": str(dict(kb_entry["operands"]["kb_p"]).get("dtype")),
            }
        finally:
            await bridge.call("close", session_id=session_id)

    return {
        "backend": backend,
        "names": names,
        "default_values": default_values,
        "oracle_builtin": oracle_builtin,
        "phase1_values": phase1_values,
        "contribution": contribution,
        "export_psi_matches": np.array_equal(export_psi, coefficients),
        "export_kinetic_matches": np.array_equal(export_kinetic, kinetic),
        "awaiting": awaiting,
        "pending": pending,
        "superseded": superseded,
        "applied_shm": applied_shm,
        "applied_inline": applied_inline,
        "applied_block": applied_block,
        "violations": violations,
        "applied_resubmit": applied_resubmit,
        "edit_invalidate": edit_invalidate,
        "reset_invalidate": reset_invalidate,
        "late_edit": late_edit,
        "late_reset": late_reset,
        "kb_block_operand": kb_block_state,
    }


#: 每 backend 只跑一次昂贵腿（四测试共享；关闭会话后的 numpy 拷贝已脱离驻留）。
_MEASURED: dict[str, dict] = {}


def _measured(backend: str) -> dict:
    cached = _MEASURED.get(backend)
    if cached is None:
        cached = asyncio.run(_measure(backend))
        _MEASURED[backend] = cached
    return cached


def _custom_oracle(measured: dict) -> np.ndarray:
    """独立参考：内置参考组合 + agent 自写的 ``α·T·ψ``（项序上只有 alpha 非零）。"""
    return measured["oracle_builtin"] + measured["contribution"]


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.timeout(1800)  # 一次 SCF + 十余次 act + 参考重算
def test_two_round_act_matches_independent_reference(backend: str) -> None:
    """三轨：phase 1 基底对参考 ≤1e-12；phase 2（shm / 内联）对含贡献参考 ≤1e-12 且逐位一致。"""
    reason = _skip_reason(backend)
    if reason is not None:
        pytest.skip(reason)
    measured = _measured(backend)
    oracle_builtin = measured["oracle_builtin"]
    oracle_custom = _custom_oracle(measured)

    assert measured["export_psi_matches"] is True, f"{backend}: 导出的 psi 与驻留值不逐位相等"
    assert measured["export_kinetic_matches"] is True, (
        f"{backend}: 导出的 kinetic 与驻留值不逐位相等"
    )
    phase1_dev = _relative(measured["phase1_values"], oracle_builtin)
    shm_dev = _relative(measured["applied_shm"], oracle_custom)
    inline_dev = _relative(measured["applied_inline"], oracle_custom)
    resubmit_dev = _relative(measured["applied_resubmit"], oracle_custom)
    gain = _relative(measured["applied_inline"], oracle_builtin)
    print(
        f"[{backend}] dev phase1={phase1_dev:.3e} shm={shm_dev:.3e} inline={inline_dev:.3e} "
        f"resubmit={resubmit_dev:.3e} | 贡献相对幅度={gain:.3e}"
    )
    for label, deviation in (
        ("phase1-builtin", phase1_dev),
        ("shm-contribution", shm_dev),
        ("inline-contribution", inline_dev),
        ("resubmit-contribution", resubmit_dev),
    ):
        assert deviation <= REFERENCE_TOL, (
            f"{backend}: {label} 对 numpy 独立参考的相对偏差 {deviation:.3e} > {REFERENCE_TOL:.0e}"
            "（先查项序/操作数导出/左结合序；禁改参考核凑数）"
        )
    assert gain > DISTINCT_FLOOR, f"{backend}: 贡献没进 act（相对幅度 {gain:.3e}）"
    assert np.array_equal(measured["applied_shm"], measured["applied_inline"]), (
        f"{backend}: shm 载荷与内联载荷的 act 结果不逐位相等"
    )


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.timeout(1800)
def test_contract_violations_are_isomorphic_and_resubmittable(backend: str) -> None:
    """四类违约同构 ``contract_violation``；失败后 pending 仍在，合法重交结果不变。"""
    reason = _skip_reason(backend)
    if reason is not None:
        pytest.skip(reason)
    measured = _measured(backend)
    for label, record in measured["violations"].items():
        assert "error" in record, f"{backend}: {label} 违约没有回错误 metadata"
        assert record["error"]["code"] == "contract_violation", (
            f"{backend}: {label} 违约 code={record['error']['code']!r}（应为 contract_violation）"
        )
        assert record["pending_after"] is not None, (
            f"{backend}: {label} 违约把 pending 清了——agent 无法重交"
        )
    messages = {label: str(record["error"]["message"]) for label, record in measured["violations"].items()}
    assert "未声明项名" in messages["undeclared"]
    assert "缺项" in messages["missing"]
    assert "dtype" in messages["dtype"]
    assert "shape" in messages["shape"]
    assert _relative(measured["applied_resubmit"], _custom_oracle(measured)) <= REFERENCE_TOL


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.timeout(1800)
def test_pending_replace_edit_and_reset_semantics(backend: str) -> None:
    """重复 phase 1 取代旧 pending；编辑使 pending 失效；reset 清 pending；迟到提交显式报错。"""
    reason = _skip_reason(backend)
    if reason is not None:
        pytest.skip(reason)
    measured = _measured(backend)

    pending = measured["pending"]
    assert pending["status"] == "awaiting_custom_contribution"
    assert measured["awaiting"]["status"] == "awaiting_custom_contribution"
    assert measured["superseded"] is True, (
        f"{backend}: 重复 phase 1 没有取代旧 pending（superseded={measured['superseded']}）"
    )

    edit_invalidate = measured["edit_invalidate"]
    assert edit_invalidate["data"]["pending_invalidated"] is True
    assert edit_invalidate["data"]["pending"] is None
    assert measured["late_edit"]["error"]["code"] == "contract_violation"
    assert "phase 1" in str(measured["late_edit"]["error"]["message"])

    assert measured["reset_invalidate"]["data"]["pending"] is None
    assert measured["late_reset"]["error"]["code"] == "contract_violation"
    assert "kind='custom'" in str(measured["late_reset"]["error"]["message"])


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.timeout(1800)
def test_custom_metadata_and_frozen_tool_surface(backend: str) -> None:
    """``tools/list`` 仍 73 逐字；phase 1/2 的 metadata 五要素 + 描述符 + 指引齐全。"""
    reason = _skip_reason(backend)
    if reason is not None:
        pytest.skip(reason)
    measured = _measured(backend)

    names = tuple(name for name in measured["names"] if name != "select_tool_group")
    assert names == FROZEN_TOOLS, (
        f"{backend}: tool 面变了（{len(names)} 个）——"
        "自定义项只扩 hpsi 入参，不新增 tool"
    )

    awaiting = measured["awaiting"]
    for key in METADATA_FIVE:
        assert key in awaiting, f"{backend}: awaiting metadata 缺五要素键 {key!r}"
    block = awaiting["diagnostics"]["custom_act"]
    assert block["status"] == "awaiting_custom_contribution"
    assert [entry["name"] for entry in block["items"]] == ["alpha_k", "beta_k"]
    alpha = next(entry for entry in block["items"] if entry["name"] == "alpha_k")
    assert alpha["contract"]["inputs"] == ["psi", "kinetic"]
    assert alpha["format"]["dtype"] == "complex128"
    assert set(alpha["operands"]) == {"psi", "kinetic"}
    for operand, descriptor in alpha["operands"].items():
        assert descriptor["direction"] == "export" and descriptor["kind"] == "shm"
        assert descriptor["dtype"] in ("complex128", "float64"), operand
    assert "float_order" in block and "bulk transport" in block["operand_note"]
    assert block["pending"]["submission"]["tool"] == "hpsi"
    assert block["pending"]["submission"]["argument"] == "custom_contribution"
    actions = {entry["action"]: entry["rationale"] for entry in awaiting["affordances"]}
    assert "custom_contribution" in actions["hpsi"]

    applied = measured["applied_block"]
    assert applied["status"] == "custom_contribution_applied"
    assert applied["item_order"] == ["alpha_k", "beta_k"]
    assert [entry["name"] for entry in applied["contributions"]] == ["alpha_k", "beta_k"]
    assert all(entry["dtype"] == "complex128" for entry in applied["contributions"])
    assert applied["pending"] is None and "左结合" in applied["float_order"]


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.timeout(1800)
def test_kb_c_block_operand_is_exported_as_blocks(backend: str) -> None:
    """25e-3a：自定义项操作数 ``kb_c_block`` 导出逐物种块（扁平串接 + block_offsets），
    不再导出 ``kb_c`` 全矩阵。"""
    reason = _skip_reason(backend)
    if reason is not None:
        pytest.skip(reason)
    state = _measured(backend)["kb_block_operand"]
    assert state["edit_error"] is None and state["awaiting_error"] is None
    assert state["operand_names"] == ["kb_c_block", "kb_p", "psi"]
    assert "kb_c" not in state["operand_names"], "kb_c 全矩阵操作数已迁块（不再导出）"
    assert state["kb_p_dtype"] == "complex128"
    offsets = state["offsets"]
    descriptor = state["descriptor"]
    assert descriptor["dtype"] == "float64" and descriptor["direction"] == "export"
    assert [int(value) for value in descriptor["block_offsets"]] == offsets
    assert offsets[0] == 0 and offsets[-1] == state["kb_rank"]
    blocks = state["blocks"]
    exported = state["exported"]
    assert exported.shape == (sum(int(block.size) for block in blocks),)
    cursor = 0
    for kappa, block in enumerate(blocks):
        width = offsets[kappa + 1] - offsets[kappa]
        assert tuple(block.shape) == (width, width)
        segment = exported[cursor: cursor + width * width].reshape(width, width)
        np.testing.assert_array_equal(segment, block)
        cursor += width * width
    assert cursor == int(exported.size)
