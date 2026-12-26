"""wave-11/22d：admmod **client 代码重挂**的 MCP 端到端门（含自定义项的 mod 往返 + 两轮 act）。

被测路径（全部走 ``tools/call``；测试扮演 agent / RSI 作者，不在测试里绕过 tool 面）：

1. **persist**：会话只造表达式（默认五项 + 一个两轮自定义项 ``alpha_k``）→ ``save_mod`` 把声明
   + ``code_refs`` 存成 mod 包（代码**复制**进 ``<mod>/code/``，server 不执行）。
2. **reload**：新会话 ``load_mod`` 重建表达式（``replace`` / ``append`` 两 mode）→ 回
   ``data.code_refs``（``executed=False``）。
3. **client 重挂**：``load_code_refs``（``adm.session._mod_client``）在 client 进程加载
   ``code/*.py``、按契约校验、抽 ``contribute``。
4. **两轮 act**：``hpsi`` phase 1（``awaiting_custom_contribution`` + 操作数描述符）→
   ``compute_contributions`` → ``contribution_payload``（shm / inline）→ phase 2 提交 →
   对**测试自己的 numpy 参考**（内置参考组合 + ``α·T·ψ``）≤1e-12，且 shm 与 inline 逐位一致。
5. **代码不进 server**（ADR-0048 D4）：load 后（client 加载前）代码副本的 import 标记不存在，
   ``load_code_refs`` 后才出现；``tools/list`` 仍 73 逐字（零新 wire op / 零新 tool）。
6. **client 契约违约**：坏代码（输出 float64）→ 同构 ``contract_violation``，随后合法贡献仍可
   提交成功（pending 与表达式原样，session 未被污染）。

三轨：threads / gpu / mpi（P=1 真跑，禁假 skip；缺依赖显式 skip）。每 backend 只 SCF 一次
（结果跨四个用例共享），避免重复昂贵腿。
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

from adm.mcp._registry import default_registry  # noqa: E402
from adm.mcp._values import resolve_array  # noqa: E402
from adm.mcp.server import build_server  # noqa: E402
from adm.scf import enumerate_planewaves  # noqa: E402
from adm.scf.hamiltonian import hpsi_kb_blocks, hpsi_kinetic, hpsi_potential  # noqa: E402
from adm.scf.planewave import fft_grid_to_g  # noqa: E402
from adm.session import density_g_rows, density_rows, scatter_rows, wave_rows  # noqa: E402
from adm.session._mod_client import (  # noqa: E402
    compute_contributions,
    contribution_payload,
    load_code_refs,
)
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

#: 贡献对独立参考的相对容差 / 区分度下界（与 wave-9/20c 同一口径）。
REFERENCE_TOL = 1e-12
DISTINCT_FLOOR = 1e-6

#: 自定义项 output 契约（与 Hψ 兼容：nband × ng_w(ik)、complex128）。
OUTPUT = {
    "shape": ["nband", "ng_w(ik)"],
    "dtype": "complex128",
    "units": "hartree",
    "layout": "band-major",
}
#: 测试扮演 RSI 自写的项契约（两轮 client 环：psi + 动能对角）。
ALPHA_CONTRACT = {
    "inputs": ["psi", "kinetic"],
    "output": dict(OUTPUT),
    "physical_description": "α·动能对角修正（mod code 在 client 进程求值）",
}
ALPHA = 0.25
#: mod 代码加载时写的标记文件名（证明"加载只发生在 client 侧"）。
SENTINEL = "imported-by-client.flag"

#: 测试扮演 RSI 自写的 mod 代码（save 时复制进 mod/code/；client 重挂后才被 import）。
CLIENT_CODE = '''\
"""pytest 扮演 RSI 自写的 mod 代码：H += α·T（client 进程执行，server 从不持有/执行）。"""

from pathlib import Path

import numpy as np

TERM = "alpha_k"
ALPHA = {alpha}

# 加载即写标记：只有 client 侧 import 这份代码才会出现（server 只回引用）。
Path(__file__).with_name("{sentinel}").write_text("loaded", encoding="utf-8")


def contribute(operands):
    return np.asarray(ALPHA * operands["kinetic"] * operands["psi"], dtype=np.complex128)
'''
#: 违约演示：同项名但输出 float64（client 侧必须拒收，server 不会见到这份代码）。
BAD_CODE = '''\
"""pytest 扮演"写错了输出 dtype"的 mod 代码（违约演示，不会进 server）。"""

import numpy as np

TERM = "alpha_k"


def contribute(operands):
    return np.asarray(np.abs(operands["psi"]), dtype=np.float64)
'''

#: 冻结 tool 面（85，逐字；wave-21/W3 通用网格原语 +2、wave-21/W6 谱求和/球格点构造 +2、wave-23/C17 gantt_tool +1、wave-23/C18 flamegraph_tool +1、ADR-0083 D8/D9 阈值调度＋密度残差能量 +2；ADR-0085 W6-2 自洽盒 setup 工具 init_box_cache / init_vloc_lr_g +2，按 _SPEC 注册序追加在尾部）。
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
    "get_davidson_conv_thr",
    "calc_density_residual_energy",
    "init_box_cache",
    "init_vloc_lr_g",
    "quadratic_form_contract",
    "quadratic_form_value",
    "field_form_factor_force",
    "build_point_stencil",
    "point_stencil_tables",
    "stencil_gather_points",
    "stencil_scatter_points",
    "radial_basis_table",
)

#: 每个 backend 一份工作目录（mod 包 + 代码副本 + 标记），模块结束统一删。
_WORK = Path(tempfile.mkdtemp(prefix="adm-22d-mod-client-"))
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


def _applied(record: dict, session_id: str, ik: int = 0) -> np.ndarray:
    """``hpsi`` 回传 → 驻留 ``hpsi_apply(ik)``（拷贝：会话关闭后仍可用）。"""
    assert "error" not in record, record.get("error")
    values = resolve_array(record["handles"]["hpsi_apply"], session_id, from_resident=True, index=ik)
    return np.array(values, dtype=np.complex128, copy=True)


async def _call(client: Client, tool: str, **arguments: object) -> dict:
    """``tools/call`` 薄适配（``save_mod`` / ``load_mod`` / ``edit_operator_expression`` 有 ``name``）。"""
    return payload(await client.call_tool(tool, arguments))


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


@pytest.fixture(autouse=True)
def _release_sessions():
    """每用例收尾：关会话 + 清备料/会话槽表（句柄与 shm 段跨用例失效，防串味）。"""
    yield
    close_all_sessions()


async def _measure(backend: str) -> dict:
    """一格一轨：存 mod（persist）→ 新会话 load（reload）→ client 重挂 → 两轮 act 全链。"""
    workdir = _WORK / backend
    (workdir / "client").mkdir(parents=True, exist_ok=True)
    source = workdir / "client" / "alpha_k.py"
    source.write_text(CLIENT_CODE.format(alpha=ALPHA, sentinel=SENTINEL), encoding="utf-8")
    root = workdir / "mods"
    code_ref = {
        "path": str(source),
        "contract": {"inputs": ["psi", "kinetic"], "output": dict(OUTPUT)},
        "provenance": "pytest-22d",
    }
    config = prepared_input()
    pws = enumerate_planewaves(np.asarray(config["cell"], np.float64), float(config["cutoff_hartree"]))
    npt = int(pws["npt"])
    grid_shape = tuple(int(value) for value in pws["grid_shape"])

    async with Client(build_server()) as client:
        bridge = Bridge(client)
        names = tuple(tool.name for tool in await bridge.listing())

        # ---- session A：只造表达式 + 存两个 mod（无 SCF；save 只读声明/表） ----
        opened = await bridge.call("init_session", backend=backend, **SESSION_ARGS[backend])
        assert "error" not in opened, opened.get("error")
        session_a = str(opened["context"]["session_id"])
        try:
            added = await _call(
                client, "edit_operator_expression", session_id=session_a, op="add",
                name="alpha_k", kind="custom", contract=ALPHA_CONTRACT,
            )
            assert "error" not in added, added["error"]
            full = await _call(
                client, "save_mod", session_id=session_a, name="alpha-mod",
                code_refs=[code_ref], provenance="pytest-22d", root=str(root),
            )
            assert "error" not in full, full["error"]
            for builtin in ("vloc", "vh", "vxc", "kb"):
                removed = await _call(
                    client, "edit_operator_expression", session_id=session_a, op="remove",
                    name=builtin,
                )
                assert "error" not in removed, removed["error"]
            subset = await _call(
                client, "save_mod", session_id=session_a, name="alpha-subset",
                code_refs=[code_ref], provenance="pytest-22d", root=str(root),
            )
            assert "error" not in subset, subset["error"]
        finally:
            await bridge.call("close", session_id=session_a)
        full_marker = root / "alpha-mod" / "code" / SENTINEL
        subset_marker = root / "alpha-subset" / "code" / SENTINEL

        # ---- session B：SCF 收敛（驻留量齐备）→ load_mod(replace) → client 重挂 → 两轮 act ----
        opened = await bridge.call("init_session", backend=backend, **SESSION_ARGS[backend])
        assert "error" not in opened, opened.get("error")
        session_b = str(opened["context"]["session_id"])
        try:
            report = await bridge.call(
                "run_to_convergence", session_id=session_b, config=wire(si_input()),
                use_nlcc=False, **SCF_KWARGS,
            )
            assert "error" not in report, report.get("error")
            assert report["data"]["converged"] is True, f"{backend}: SCF 未收敛，本门前提不成立"

            loaded = await _call(
                client, "load_mod", session_id=session_b, name="alpha-mod", mode="replace",
                root=str(root),
            )
            assert "error" not in loaded, loaded["error"]
            executed_by_server = full_marker.exists()
            registry = load_code_refs(loaded["data"]["code_refs"])
            imported_by_client = full_marker.exists()
            loaded_names = [str(item["name"]) for item in loaded["data"]["expression"]["items"]]

            session = default_registry().get(session_b)
            operands = _resident_operands(session, npt, grid_shape)
            coefficients, kinetic = operands["coefficients"], operands["kinetic"]
            oracle_builtin = _reference_hpsi(
                coefficients, kinetic, operands["sphere"], operands["potential_all"],
                operands["kb_p"], operands["kb_blocks"], operands["kb_offsets"],
                operands["grid_shape"], operands["volume"],
            )
            expected = np.asarray(ALPHA * kinetic * coefficients, dtype=np.complex128)

            awaiting = await bridge.call("hpsi", session_id=session_b, ik=0)
            assert "error" not in awaiting, awaiting.get("error")
            contributions = compute_contributions(registry, awaiting)
            contribution_matches = np.array_equal(contributions["alpha_k"], expected)
            applied_shm = _applied(
                await bridge.call(
                    "hpsi", session_id=session_b, ik=0,
                    custom_contribution=contribution_payload(contributions, transport="shm"),
                ),
                session_b,
            )
            await bridge.call("hpsi", session_id=session_b, ik=0)  # pending 一次性：重取 phase 1
            applied_inline = _applied(
                await bridge.call(
                    "hpsi", session_id=session_b, ik=0,
                    custom_contribution=contribution_payload(contributions, transport="inline"),
                ),
                session_b,
            )

            # ---- append mode：reset 回默认表达式（驻留态不动）→ 追加主题子集 mod ----
            reset = await _call(
                client, "edit_operator_expression", session_id=session_b, op="reset"
            )
            assert "error" not in reset, reset["error"]
            appended = await _call(
                client, "load_mod", session_id=session_b, name="alpha-subset", mode="append",
                root=str(root),
            )
            assert "error" not in appended, appended["error"]
            subset_executed_by_server = subset_marker.exists()
            registry_append = load_code_refs(appended["data"]["code_refs"])
            again = await _call(
                client, "load_mod", session_id=session_b, name="alpha-subset", mode="append",
                root=str(root),
            )
            assert "error" not in again, again["error"]
            append_phase1 = await bridge.call("hpsi", session_id=session_b, ik=0)
            assert "error" not in append_phase1, append_phase1.get("error")
            applied_append = _applied(
                await bridge.call(
                    "hpsi", session_id=session_b, ik=0,
                    custom_contribution=contribution_payload(
                        compute_contributions(registry_append, append_phase1), transport="shm"
                    ),
                ),
                session_b,
            )

            # ---- client 契约违约：坏代码 dtype 违约；同 pending 交好贡献仍成功（session 未污染）----
            bad_source = workdir / "client" / "bad_alpha.py"
            bad_source.write_text(BAD_CODE, encoding="utf-8")
            bad_registry = load_code_refs([dict(code_ref, path=str(bad_source), contract={
                "inputs": ["psi", "kinetic"], "output": dict(OUTPUT)
            })])
            pending_record = await bridge.call("hpsi", session_id=session_b, ik=0)
            violations = {}
            for label, registry_to_use in (("bad_output", bad_registry), ("missing_code", {})):
                try:
                    compute_contributions(registry_to_use, pending_record)
                except Exception as error:  # noqa: BLE001  — 违约要原样捕获成数据再断言
                    violations[label] = {
                        "type": type(error).__name__,
                        "code": str(getattr(error, "code", "")),
                        "message": str(error),
                    }
            applied_after = _applied(
                await bridge.call(
                    "hpsi", session_id=session_b, ik=0,
                    custom_contribution=contribution_payload(
                        compute_contributions(registry_append, pending_record), transport="shm"
                    ),
                ),
                session_b,
            )
        finally:
            await bridge.call("close", session_id=session_b)

    return {
        "backend": backend,
        "names": names,
        "loaded": loaded,
        "loaded_names": loaded_names,
        "appended": appended,
        "appended_again": again,
        "executed_by_server": executed_by_server,
        "subset_executed_by_server": subset_executed_by_server,
        "imported_by_client": imported_by_client,
        "contribution_matches": contribution_matches,
        "oracle_builtin": oracle_builtin,
        "contribution": expected,
        "applied_shm": applied_shm,
        "applied_inline": applied_inline,
        "applied_append": applied_append,
        "applied_after": applied_after,
        "violations": violations,
    }


#: 每 backend 只跑一次昂贵腿（一次 SCF + 若干次 act）；四用例共享同一份测量。
_MEASURED: dict[str, dict] = {}


def _measured(backend: str) -> dict:
    cached = _MEASURED.get(backend)
    if cached is None:
        cached = asyncio.run(_measure(backend))
        _MEASURED[backend] = cached
    return cached


def _custom_oracle(measured: dict) -> np.ndarray:
    """独立参考：内置参考组合 + 测试自己算的 ``α·T·ψ``（不经被测 helper）。"""
    return measured["oracle_builtin"] + measured["contribution"]


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.timeout(1800)  # 一次 SCF + 十余次 act + 参考重算
def test_mod_code_reattach_roundtrip_matches_reference(backend: str) -> None:
    """三轨：load 后 client 重挂的代码算出贡献 → 两轮 act 对独立参考 ≤1e-12（shm/inline 逐位）。"""
    reason = _skip_reason(backend)
    if reason is not None:
        pytest.skip(reason)
    measured = _measured(backend)
    oracle_builtin = measured["oracle_builtin"]
    oracle_custom = _custom_oracle(measured)

    assert measured["loaded_names"] == ["kinetic", "vloc", "vh", "vxc", "kb", "alpha_k"]
    assert measured["contribution_matches"] is True, (
        f"{backend}: 重挂代码算的贡献与测试自己的 numpy 参考不逐位相等"
    )
    deviations = {
        "shm": _relative(measured["applied_shm"], oracle_custom),
        "inline": _relative(measured["applied_inline"], oracle_custom),
        "append": _relative(measured["applied_append"], oracle_custom),
        "after_violation": _relative(measured["applied_after"], oracle_custom),
    }
    gain = _relative(measured["applied_inline"], oracle_builtin)
    print(f"[{backend}] mod 重挂 dev = {deviations} | 贡献相对幅度={gain:.3e}")
    for label, deviation in deviations.items():
        assert deviation <= REFERENCE_TOL, (
            f"{backend}: {label} 对 numpy 独立参考的相对偏差 {deviation:.3e} > {REFERENCE_TOL:.0e}"
            "（先查操作数导出/项序/贡献累加序；禁改参考核凑数）"
        )
    assert gain > DISTINCT_FLOOR, f"{backend}: 贡献没进 act（相对幅度 {gain:.3e}）"
    assert np.array_equal(measured["applied_shm"], measured["applied_inline"]), (
        f"{backend}: shm 载荷与内联载荷的 act 结果不逐位相等"
    )


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.timeout(1800)
def test_append_mode_reattaches_into_working_expression(backend: str) -> None:
    """``mode='append'``：主题子集 mod 并进当前表达式（幂等），重挂代码照常算贡献。"""
    reason = _skip_reason(backend)
    if reason is not None:
        pytest.skip(reason)
    measured = _measured(backend)
    assert measured["appended"]["diagnostics"]["items_added"] == 1
    assert measured["appended"]["diagnostics"]["items_skipped"] == 1  # kinetic 已在默认表达式
    assert measured["appended_again"]["diagnostics"]["items_added"] == 0
    assert measured["appended_again"]["diagnostics"]["items_skipped"] == 2  # 重复 load 幂等
    assert [str(item["name"]) for item in measured["appended"]["data"]["expression"]["items"]] == (
        measured["loaded_names"]
    )
    assert _relative(measured["applied_append"], _custom_oracle(measured)) <= REFERENCE_TOL


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.timeout(1800)
def test_client_code_never_reaches_server(backend: str) -> None:
    """D4：load 只回引用（``executed=False``），代码副本的 import 标记只在 client 重挂后出现；
    ``tools/list`` 仍 73 逐字（零新 tool / 零新 wire op）。"""
    reason = _skip_reason(backend)
    if reason is not None:
        pytest.skip(reason)
    measured = _measured(backend)
    names = tuple(name for name in measured["names"] if name != "select_tool_group")
    assert names == FROZEN_TOOLS, (
        f"{backend}: tool 面变了（{len(names)} 个）——22d 是 client 侧模块，不进 server"
    )
    loaded = measured["loaded"]
    assert loaded["diagnostics"]["code_executed"] is False
    refs = loaded["data"]["code_refs"]
    assert len(refs) == 1 and refs[0]["executed"] is False
    assert refs[0]["file"] == "code/alpha_k.py" and refs[0]["provenance"] == "pytest-22d"
    assert measured["executed_by_server"] is False, (
        f"{backend}: load_mod 就 import 了 mod 代码（代码进了 server 进程？）——D4 违约"
    )
    assert measured["subset_executed_by_server"] is False
    assert measured["imported_by_client"] is True, (
        f"{backend}: client 侧 load_code_refs 没执行代码（标记未出现）——重挂没发生"
    )


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.timeout(1800)
def test_client_contract_violation_is_isomorphic_and_session_clean(backend: str) -> None:
    """坏代码输出 dtype 违约 = client 侧 ``contract_violation``；随后合法贡献仍可提交（≤1e-12）。"""
    reason = _skip_reason(backend)
    if reason is not None:
        pytest.skip(reason)
    measured = _measured(backend)
    violations = measured["violations"]
    assert violations["bad_output"]["type"] == "ContractViolation"
    assert violations["bad_output"]["code"] == "contract_violation"
    assert "dtype" in violations["bad_output"]["message"]
    assert violations["missing_code"]["code"] == "contract_violation"
    assert "没有加载到 client 代码" in violations["missing_code"]["message"]
    assert _relative(measured["applied_after"], _custom_oracle(measured)) <= REFERENCE_TOL, (
        "违约后同一 pending 的合法贡献没成功——client 侧违约污染了 session/pending"
    )
