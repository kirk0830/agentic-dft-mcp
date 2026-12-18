"""wave-9/20b 发布门：算符表达式经 MCP 的**三轨**实测（默认逐位 / 非默认 numpy 参考组合）。

**被测路径（全部走 ``tools/call``，不在测试里绕过 tool 面）**

1. ``hpsi`` 在**默认表达式** ``[K, Vloc, Vh, Vxc, KB]`` 下 = 整段委托既有 ``hpsi`` 原语
   （``potential_grid()`` 合并势 → G 空间左结合 ``(vh+vxc)+vloc`` 单次 IFFT → 薄 sum
   ``kinetic → potential → kb``）。本测试对 ``adm.scf.hamiltonian`` 的参考核独立重算对照，
   取相对容差 ``1e-12``（同一物理、只差 FFT 后端与求和结合序）。
2. ``edit_operator_expression``（``op=add/remove/reset``）只改**声明**：``hpsi`` 的下一次调用才
   按新表达式作用。三个非默认构型——**去 KB** / **去 Vxc** / **仅动能**——走 host 侧
   numpy 参考组合（复用 ``adm.scf.hamiltonian`` 的 ``hpsi_kinetic`` / ``hpsi_potential`` /
   ``hpsi_kb``，**禁改参考核**），逐构型对照自身参考 ``≤ 1e-12``。
3. ``reset`` 回默认 ⇒ 与编辑前的 ``hpsi`` 结果 ``np.array_equal``（逐位，不是容差）：这是
   "默认表达式 = fast-path 逐位" 在编辑往返上的直接证据（fast-path 本身是逐字委托，既有
   ``test_hpsi.py`` / golden 套件是它的逐位门）。
4. ``session_status`` 的 ``expression`` 视图：项名 / kind / 顺序 / 每项五要素契约 /
   ``is_default`` / ``act_path``（``fast-path`` vs ``reference-composition``）。
5. ``edit_operator_expression`` 的 MCP 回传是五要素 metadata，``custom`` kind 显式报错
   （自定义项属 wave-9/20c，不静默接受）。

**为什么逐构型都要有区分度断言**：若 ``hpsi`` 忽略表达式（编辑无效），三构型会同时等于默认
结果而不报错。故每个非默认构型都对默认结果要求 ``max|Δ| / max|默认| > 1e-6``——证明"编辑真的
改变了 act"，再对照物理参考。

**三轨**：threads（零拷贝 numpy 视图）/ gpu（cupy device 槽，取数 ``asnumpy`` 快照）/
mpi（RPC 归并快照；非默认 act 的操作数经既有 ``FETCH_FIELD`` 取、结果经 ``PUSH_FIELD`` 写回，
**零新 wire op**）。缺依赖/缺二进制的轨显式 skip，绝不假装通过。

运行（abk-gpu + MCP SDK + GPU/MPI 环境）：

    python -m pytest tests/python/test_mcp/test_mcp_server_expression.py -q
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

#: 非默认 act（numpy 参考组合）对独立重算参考的相对容差（同一物理 + 同一参考核）。
REFERENCE_TOL = 1e-12
#: 编辑必须真的改变 act：非默认构型对默认结果的相对差下界（防"编辑无效"静默通过）。
DISTINCT_FLOOR = 1e-6

#: 默认表达式项序（物理视图 ``[K, Vloc, Vh, Vxc, KB]``）与内置 kind（封闭五项）。
DEFAULT_ORDER = ["kinetic", "vloc", "vh", "vxc", "kb"]
KINETIC_ONLY = ["kinetic"]
NO_KB = ["kinetic", "vloc", "vh", "vxc"]
NO_VXC = ["kinetic", "vloc", "vh", "kb"]

#: 项级契约记录的物理五要素（与 metadata schema 同一组键）。
METADATA_FIVE = ("quantity", "symbol", "physical_description", "units", "format")


@pytest.fixture(autouse=True)
def _release_sessions():
    """每用例收尾：关会话 + 清备料/会话槽表（句柄跨用例失效，防串味）。"""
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
    handle = record["handles"]["hpsi_apply"]
    values = resolve_array(handle, session_id, from_resident=True, index=ik)
    return np.array(values, dtype=np.complex128, copy=True)


async def _edit(client: Client, **arguments: object) -> dict:
    """``edit_operator_expression`` 的 ``name`` 入参与 ``Bridge.call`` 的位置参数同名，直连 client。"""
    return payload(await client.call_tool("edit_operator_expression", arguments))


def _reference_hpsi(
    coefficients: np.ndarray,
    kinetic: np.ndarray,
    sphere_index: np.ndarray,
    potential_g: np.ndarray | None,
    kb_p: np.ndarray | None,
    kb_blocks: list[np.ndarray] | None,
    kb_offsets: list[int] | None,
    grid_shape: tuple[int, int, int],
    volume: float,
) -> np.ndarray:
    """``adm.scf.hamiltonian`` 参考核对当前项集合作 ``Hψ``（逐物种耦合块 D_κ；只读复用禁改核）。"""
    applied = np.asarray(hpsi_kinetic(coefficients, kinetic), dtype=np.complex128)
    if potential_g is not None:
        applied = applied + hpsi_potential(coefficients, potential_g, sphere_index, grid_shape)
    if kb_p is not None:
        applied = applied + hpsi_kb_blocks(coefficients, kb_p, kb_blocks, kb_offsets, volume)
    return applied


async def _measure(backend: str) -> dict:
    """一格一轨：skill SCF 铺好驻留操作数 → 默认/三非默认构型 ``hpsi`` + 参考重算 + 视图。"""
    raw = si_input()
    config = prepared_input()
    cell = np.asarray(config["cell"], dtype=np.float64)
    pws = enumerate_planewaves(cell, float(config["cutoff_hartree"]))
    grid_shape = tuple(int(value) for value in pws["grid_shape"])
    npt = int(pws["npt"])

    async with Client(build_server()) as client:
        bridge = Bridge(client)
        names = {tool.name for tool in await bridge.listing()}
        opened = await bridge.call("init_session", backend=backend, **SESSION_ARGS[backend])
        assert "error" not in opened, opened.get("error")
        session_id = str(opened["context"]["session_id"])
        try:
            report = await bridge.call(
                "run_scf_to_convergence",
                session_id=session_id,
                config=wire(raw),
                use_nlcc=False,
                **SCF_KWARGS,
            )
            assert "error" not in report, report.get("error")
            assert report["data"]["converged"] is True, (
                f"{backend}: SCF 未收敛（{report['data']['n_iterations']} 代）——本门前提不成立"
            )

            # ---- 驻留操作数（各轨既有读路径；拷贝成测试自持的 numpy） ----
            session = default_registry().get(session_id)
            rows_g = density_g_rows(session)
            rows_r = density_rows(session)
            sphere = wave_rows(session, 0)
            coefficients = np.array(session.wfc(0), dtype=np.complex128, copy=True)
            kinetic = np.array(session.kinetic(0), dtype=np.float64, copy=True)
            kb_p = np.array(session.kb_p(0), dtype=np.complex128, copy=True)
            kb_blocks = [
                np.array(session.kb_c_block(kappa), dtype=np.float64, copy=True)
                for kappa in range(int(session.kb_c_block_count))
            ]
            kb_offsets = [int(value) for value in session.kb_c_block_offsets()]
            volume = float(session.volume)
            vloc_g = scatter_rows(np.asarray(session.vloc_g(), np.complex128), rows_g, npt)
            vh_g = scatter_rows(np.asarray(session.vh_g(), np.complex128), rows_g, npt)
            vxc_g = np.asarray(
                fft_grid_to_g(
                    scatter_rows(np.asarray(session.vxc_grid(), np.float64), rows_r, npt),
                    grid_shape,
                ),
                dtype=np.complex128,
            )
            potential_all = vloc_g + vh_g + vxc_g
            potential_no_vxc = vloc_g + vh_g

            # ---- 1) 默认表达式 act（工具面）+ 独立参考 ----
            status_default = await bridge.call("session_status", session_id=session_id)
            default_values = _applied(await bridge.call("hpsi", session_id=session_id, ik=0), session_id)
            oracle_default = _reference_hpsi(
                coefficients, kinetic, sphere, potential_all, kb_p, kb_blocks, kb_offsets,
                grid_shape, volume
            )

            # ---- 2) 编辑：去 KB ----
            edit_record = await _edit(
                client, session_id=session_id, op="remove", name="kb"
            )
            status_edited = await bridge.call("session_status", session_id=session_id)
            nokb_values = _applied(await bridge.call("hpsi", session_id=session_id, ik=0), session_id)
            oracle_nokb = _reference_hpsi(
                coefficients, kinetic, sphere, potential_all, None, None, None, grid_shape, volume
            )

            # ---- 3) 编辑：去 Vxc（reset 后删 vxc，验证 reset 真的是全量恢复） ----
            await _edit(client, session_id=session_id, op="reset")
            await _edit(client, session_id=session_id, op="remove", name="vxc")
            novxc_values = _applied(await bridge.call("hpsi", session_id=session_id, ik=0), session_id)
            oracle_novxc = _reference_hpsi(
                coefficients,
                kinetic,
                sphere,
                potential_no_vxc,
                kb_p,
                kb_blocks,
                kb_offsets,
                grid_shape,
                volume,
            )

            # ---- 4) 编辑：仅动能（删到只剩一项） ----
            for name in ("vloc", "vh", "vxc", "kb"):
                await _edit(client, session_id=session_id, op="remove", name=name)
            kinetic_values = _applied(await bridge.call("hpsi", session_id=session_id, ik=0), session_id)
            oracle_kinetic = np.einsum("bg,g->bg", coefficients, kinetic)

            # ---- 5) reset ⇒ 逐位回默认 ----
            await _edit(client, session_id=session_id, op="reset")
            restored_values = _applied(await bridge.call("hpsi", session_id=session_id, ik=0), session_id)

            # ---- 6) custom kind 显式报错（wave-9/20c 的词汇，本卡不执行） ----
            custom_record = await _edit(
                client, session_id=session_id, op="add", name="agent_leaf", kind="custom"
            )
        finally:
            await bridge.call("close", session_id=session_id)

    return {
        "backend": backend,
        "names": names,
        "converged": bool(report["data"]["converged"]),
        "n_iterations": int(report["data"]["n_iterations"]),
        "grid_shape": grid_shape,
        "npt": npt,
        "status_default": status_default,
        "status_edited": status_edited,
        "edit_record": edit_record,
        "custom_record": custom_record,
        "default_values": default_values,
        "nokb_values": nokb_values,
        "novxc_values": novxc_values,
        "kinetic_values": kinetic_values,
        "restored_values": restored_values,
        "oracle_default": oracle_default,
        "oracle_nokb": oracle_nokb,
        "oracle_novxc": oracle_novxc,
        "oracle_kinetic": oracle_kinetic,
    }


#: 每 backend 只跑一次昂贵腿（两测试共享；关闭会话后的 numpy 拷贝已脱离驻留）。
_MEASURED: dict[str, dict] = {}


def _measured(backend: str) -> dict:
    cached = _MEASURED.get(backend)
    if cached is None:
        cached = asyncio.run(_measure(backend))
        _MEASURED[backend] = cached
    return cached


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.timeout(1800)  # pytest.ini 全局 600 s；本腿含一次 SCF + 5 次 act + 参考重算
def test_expression_act_matches_reference_on_all_tracks(backend: str) -> None:
    """三轨：默认 act 对参考 ``≤1e-12``；三非默认构型各对参考 ``≤1e-12``；reset 逐位回默认。"""
    reason = _skip_reason(backend)
    if reason is not None:
        pytest.skip(reason)
    measured = _measured(backend)

    default_values = measured["default_values"]
    assert np.max(np.abs(default_values)) > 0.0, f"{backend}: 默认 act 输出全零"
    baseline_scale = float(np.max(np.abs(default_values)))

    gates = {
        "default": (measured["oracle_default"], REFERENCE_TOL),
        "no_kb": (measured["oracle_nokb"], REFERENCE_TOL),
        "no_vxc": (measured["oracle_novxc"], REFERENCE_TOL),
        "kinetic_only": (measured["oracle_kinetic"], REFERENCE_TOL),
    }
    deviations = {
        "default": _relative(default_values, measured["oracle_default"]),
        "no_kb": _relative(measured["nokb_values"], measured["oracle_nokb"]),
        "no_vxc": _relative(measured["novxc_values"], measured["oracle_novxc"]),
        "kinetic_only": _relative(measured["kinetic_values"], measured["oracle_kinetic"]),
    }
    distances = {
        "no_kb": float(np.max(np.abs(measured["nokb_values"] - default_values))),
        "no_vxc": float(np.max(np.abs(measured["novxc_values"] - default_values))),
        "kinetic_only": float(np.max(np.abs(measured["kinetic_values"] - default_values))),
    }
    print(
        f"[{backend}] dev default={deviations['default']:.3e} "
        f"no_kb={deviations['no_kb']:.3e} no_vxc={deviations['no_vxc']:.3e} "
        f"kinetic={deviations['kinetic_only']:.3e} | "
        f"Δ(no_kb)={distances['no_kb']:.3e} Δ(no_vxc)={distances['no_vxc']:.3e} "
        f"Δ(kinetic)={distances['kinetic_only']:.3e} scale={baseline_scale:.3e}"
    )
    for label, (oracle, tolerance) in gates.items():
        assert deviations[label] <= tolerance, (
            f"{backend}: {label} 构型对 numpy 参考组合的相对偏差 "
            f"{deviations[label]:.3e} > {tolerance:.0e}"
            "（先查项序/左结合序/布局桥；禁改参考核凑数）"
        )
    for label, distance in distances.items():
        assert distance / baseline_scale > DISTINCT_FLOOR, (
            f"{backend}: {label} 构型与默认 act 的差 {distance:.3e} 太小"
            "——编辑可能没进 act（表达式被忽略）"
        )

    # reset 回默认 = 逐位回快路径（array_equal，不是容差比较）。
    assert np.array_equal(measured["restored_values"], default_values), (
        f"{backend}: reset 后 hpsi 与编辑前不逐位相等"
        f"（max|Δ| = {float(np.max(np.abs(measured['restored_values'] - default_values))):.3e}）"
    )


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.timeout(1800)  # 与数值腿共享一次 SCF 测量（缓存）
def test_expression_tool_contract_and_session_status_view(backend: str) -> None:
    """三轨：``tools/list`` 有编辑原语；回传五要素 metadata；``session_status`` 视图前后同构。"""
    reason = _skip_reason(backend)
    if reason is not None:
        pytest.skip(reason)
    measured = _measured(backend)

    # tool 面：编辑原语已注册（48 计数由 test_mcp_server.py 逐字钉死，这里只钉存在性）。
    assert "edit_operator_expression" in measured["names"], (
        f"{backend}: tools/list 缺 edit_operator_expression"
    )

    # 默认表达式的视图：项序 = 物理视图，act 路径 = fast-path。
    default_view = measured["status_default"]["expression"]
    assert default_view["is_default"] is True
    assert default_view["act_path"] == "fast-path"
    assert default_view["names"] == DEFAULT_ORDER
    assert default_view["kinds"] == DEFAULT_ORDER
    assert [item["order"] for item in default_view["items"]] == list(range(len(DEFAULT_ORDER)))
    for item in default_view["items"]:
        for key in METADATA_FIVE:
            assert key in item, f"{backend}: 项 {item['name']!r} 缺五要素键 {key!r}"
        assert item["units"] == "Hartree"
        assert item["strategy"] == "reciprocal"
        assert item["canonical"] == "reciprocal"
        # 策略词表随注册表（wave-21/E4：kb 多两条小盒策略；其余默认项仍单 reciprocal）。
        assert "reciprocal" in item["strategies"]
    assert "20c" in str(default_view["custom_kind_support"])

    # 编辑后的视图：去 KB ⇒ 非默认 + reference-composition 诊断。
    edited_view = measured["status_edited"]["expression"]
    assert edited_view["is_default"] is False
    assert edited_view["act_path"] == "reference-composition"
    assert edited_view["names"] == NO_KB
    assert edited_view["kinds"] == NO_KB
    assert "reference-composition" in str(edited_view["act_description"])
    assert measured["status_edited"]["context"]["backend"] == backend

    # 编辑 tool 的回传：五要素 metadata + 编辑后的表达式视图（数据都在小的 values 里）。
    edit_record = measured["edit_record"]
    assert "error" not in edit_record, edit_record.get("error")
    for key in METADATA_FIVE:
        assert key in edit_record, f"{backend}: 编辑 tool 回传缺五要素键 {key!r}"
    assert edit_record["quantity"] == "operator_expression"
    assert edit_record["context"]["backend"] == backend
    assert edit_record["data"]["is_default"] is False
    assert edit_record["data"]["names"] == NO_KB
    for item in edit_record["data"]["items"]:
        assert item["strategy"] == "reciprocal"
        assert item["canonical"] == "reciprocal"
        assert "reciprocal" in item["strategies"]
    actions = {entry["action"] for entry in edit_record["affordances"]}
    assert {"hpsi", "session_status"} <= actions

    # custom kind 缺契约：显式报错指路 wave-9/20c（不静默接受、不执行任何自定义代码）。
    # wave-9/20c 起 `custom` 是合法 kind，但必须带 contract 声明；缺契约 = contract_violation。
    custom_record = measured["custom_record"]
    assert custom_record["error"]["code"] == "contract_violation"
    assert "20c" in custom_record["error"]["message"]
    for key in METADATA_FIVE:
        assert key in custom_record, f"{backend}: 自定义 kind 错误 metadata 缺五要素键 {key!r}"
    assert custom_record["data"] is None
    assert custom_record["handles"] == {}
