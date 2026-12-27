"""ADR-0083 D8/D9/D12 MCP 门：阈值调度原语＋密度残差能量＋solve_warm 容差透传。

覆盖四块：

1. **注册一致性**：两新 tool 在 ``TOOL_NAMES``、归 ``scf`` 组（``STAGES["scf_loop"]`` 可达）、
   ``AFFORDANCES`` 有理由、``_NEXT`` 导航合法、description 带物理量/单位/可供性；
2. **get_davidson_conv_thr 纯标量 tool**：主律 / floor 截断 / anchor 复位 / nelec 护栏 / 错误 metadata；
3. **calc_density_residual_energy tool**：值对独立 QE 稠密求和、metadata 五要素、
   缺参错误、affordance 指 ``get_davidson_conv_thr``；
4. **agent 编排流探针＋solve_warm 透传**：``dr2 → get_davidson_conv_thr → eigensolve/solve_warm
   (energy_tolerance=ethr)`` 衔接（DB-C3 oracle 集成前置），以及三容差旋钮真透传到
   ``adm.session.solve_warm``。
"""

from __future__ import annotations

import asyncio
import inspect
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

from adm.mcp import _tools_numeric  # noqa: E402
from adm.mcp._metadata import AFFORDANCES  # noqa: E402
from adm.mcp._registry import default_registry  # noqa: E402
from adm.mcp._tools_kernel import _NEXT  # noqa: E402
from adm.mcp._values import resolve_array  # noqa: E402
from adm.mcp._visibility import GROUPS, STAGES  # noqa: E402
from adm.mcp.server import (  # noqa: E402
    SERVER_INSTRUCTIONS,
    TOOL_COUNT,
    TOOL_NAMES,
    _SPEC,
    build_server,
    tool_description,
)
from adm.scf import enumerate_planewaves, fft_grid_to_g  # noqa: E402
from adm.scf.davidson import (  # noqa: E402
    DEFAULT_ENERGY_TOLERANCE,
    DEFAULT_MAX_ITERATIONS,
    DEFAULT_RESIDUAL_TOLERANCE,
)
from fastmcp import Client  # noqa: E402
from adm.session import reference_scf  # noqa: E402
from mcp_server_cases import Bridge, close_all_sessions, prepared_input  # noqa: E402

pytestmark = pytest.mark.usefixtures("enable_all_groups")

#: 两新 tool（ADR-0083 D8/D9）：名字 → 期望归属组。
NEW_TOOLS = {
    "get_davidson_conv_thr": "scf",
    "calc_density_residual_energy": "scf",
}

#: ethr 律缺省档（与 ADR-0083 D8 一致）：0.1 · dr2 / max(1, nelec)，floor 5e-14 Ha。
FLOOR = 5e-14
COEFFICIENT = 0.1


def _run(coroutine_factory):
    return asyncio.run(coroutine_factory())


# ------------------------------------------------------------------ 1. 注册一致性（无 server）


def test_new_tools_registered_in_scf_group() -> None:
    """两新 tool 在 tool 面、归 ``scf`` 组、``scf_loop`` 阶段可达、TOOL_COUNT 动态派生。"""
    for name, group in NEW_TOOLS.items():
        assert name in TOOL_NAMES, name
        assert _SPEC[name][3] == group, name
        assert group in GROUPS and group in STAGES["scf_loop"]
        assert _NEXT[name], name
        assert all(action in AFFORDANCES and AFFORDANCES[action] for action in _NEXT[name])
        assert AFFORDANCES[name]
    assert TOOL_COUNT == len(TOOL_NAMES)


def test_new_tool_descriptions_carry_units_and_affordances() -> None:
    """description ＝ 原语 docstring ＋ 可供性摘要（带 Hartree 单位与物理量符号）。"""
    ethr_text = tool_description("get_davidson_conv_thr")
    assert "Hartree" in ethr_text and "ethr" in ethr_text and "可供性" in ethr_text
    dr2_text = tool_description("calc_density_residual_energy")
    assert "Hartree" in dr2_text and "dr2" in dr2_text and "可供性" in dr2_text


def test_oracle_affordance_documents_schedule() -> None:
    """oracle 作编排提示词（F-ORCH affordance）：server instructions 与 reference_scf 文档含调度。"""
    oracle_doc = inspect.getdoc(reference_scf) or ""
    for text in (SERVER_INSTRUCTIONS, oracle_doc):
        assert "get_davidson_conv_thr" in text
        assert "calc_density_residual_energy" in text
    # ``run_to_convergence`` skill 的 description 取 reference_scf docstring ⇒ 同含调度。
    described = tool_description("run_to_convergence")
    assert "get_davidson_conv_thr" in described
    assert "calc_density_residual_energy" in described


def test_get_davidson_conv_thr_tool_main_law_floor_anchor() -> None:
    """``get_davidson_conv_thr`` tool：主律 / floor 截断 / anchor 复位 / nelec = 0 护栏。"""

    async def scenario() -> dict[str, dict]:
        async with Client(build_server()) as client:
            bridge = Bridge(client)
            return {
                "main": await bridge.call(
                    "get_davidson_conv_thr",
                    ethr_prev=1e-3,
                    dr2_energy=1e-6,
                    n_electrons=8,
                ),
                "floor": await bridge.call(
                    "get_davidson_conv_thr",
                    ethr_prev=1e-9,
                    dr2_energy=1e-16,
                    n_electrons=8,
                ),
                "anchor": await bridge.call(
                    "get_davidson_conv_thr",
                    ethr_prev=1e-10,
                    dr2_energy=1e-3,
                    n_electrons=8,
                    anchor=5e-6,
                ),
                "zero_nelec": await bridge.call(
                    "get_davidson_conv_thr",
                    ethr_prev=1e-3,
                    dr2_energy=1e-6,
                    n_electrons=0,
                ),
            }

    records = _run(scenario)
    main = records["main"]
    assert "error" not in main, main.get("error")
    assert main["units"] == "Hartree" and main["symbol"] == "ethr"
    # 无会话纯标量 tool：无 context / handles 键（同 check_rho_e_conv）
    assert "context" not in main and "handles" not in main
    assert main["data"]["ethr_next"] == pytest.approx(COEFFICIENT * 1e-6 / 8.0, rel=1e-15, abs=0.0)
    assert main["diagnostics"]["clamped_to_floor"] is False
    assert main["diagnostics"]["anchor_used"] is False

    floor = records["floor"]
    assert floor["data"]["ethr_next"] == FLOOR
    assert floor["diagnostics"]["clamped_to_floor"] is True

    anchor = records["anchor"]
    assert anchor["data"]["ethr_next"] == 5e-6
    assert anchor["diagnostics"]["anchor_used"] is True

    zero = records["zero_nelec"]
    assert zero["data"]["ethr_next"] == pytest.approx(
        COEFFICIENT * 1e-6 / 1.0, rel=1e-15, abs=0.0
    )


def test_get_davidson_conv_thr_tool_error_metadata() -> None:
    """非法入参 → 同构错误 metadata（``error.code`` ＋ 可供性），不抛给 MCP 框架。"""

    async def scenario() -> dict:
        async with Client(build_server()) as client:
            bridge = Bridge(client)
            return await bridge.call(
                "get_davidson_conv_thr",
                ethr_prev=1e-3,
                dr2_energy=1e-6,
                n_electrons=8,
                coefficient=-0.1,
            )

    record = _run(scenario)
    assert record["error"]["code"] == "primitive_error"
    assert record["error"]["message"]
    assert record["provenance"]["tool"] == "get_davidson_conv_thr"
    assert record["affordances"]


# ------------------------------------------------------------------ 3/4. 会话面：dr2 + 编排流


async def _open_session(config: dict) -> dict:
    """按 agent 步骤开一个 threads 会话并跑到「一代密度 + rho_out/rho_in / 势 / wfc」就绪。"""
    server = build_server()
    async with Client(server) as client:
        bridge = Bridge(client)
        await bridge.listing()

        cell = np.asarray(config["cell"], dtype=np.float64)
        positions = np.asarray(config["atom_positions"], dtype=np.float64)
        species_index = np.asarray(config["species_index"], dtype=np.int32)
        cutoff = float(config["cutoff_hartree"])

        upf = await bridge.call("read_upf", path=str(config["pp_paths"][0]))
        upf_reference = str(upf["handles"]["artifact"])
        species = upf["diagnostics"]
        kmesh = await bridge.call(
            "make_mp_kmesh", cell=cell.tolist(), divisions=[int(v) for v in config["kmesh"]]
        )
        k_cart = kmesh["data"]["k_cart"]
        kweights = kmesh["data"]["weights"]
        charges = [float(species["z_valence"])] * int(positions.shape[0])
        n_electrons = float(sum(charges))
        plan = await bridge.call("estimate_nbands", number_of_electrons=n_electrons)
        nband = int(plan["data"]["nband"])
        angular = [int(v) for v in species["angular_momenta"]] * int(positions.shape[0])

        opened = await bridge.call("init_session", backend="threads", n_threads=1)
        session_id = str(opened["context"]["session_id"])
        await bridge.call("setup", session_id=session_id, lattice=cell.ravel().tolist(), cutoff=cutoff, k_cart=k_cart)
        await bridge.call("allocate_eigensolve", session_id=session_id, nband=nband, expansion_factor=2)
        await bridge.call("allocate_kb", session_id=session_id, angular_momenta=angular, natom=1)
        await bridge.call("allocate_rho", session_id=session_id)
        await bridge.call("allocate_potential", session_id=session_id)
        await bridge.call("set_positions_charges", session_id=session_id, positions=positions.tolist(), charges=charges)
        await bridge.call("init_kbproj_vloc_core_tables", session_id=session_id, pseudopotential=upf_reference)
        await bridge.call(
            "init_gplusk_ekin_kb",
            session_id=session_id,
            pseudopotential=upf_reference,
            species_index=species_index.tolist(),
            positions=positions.tolist(),
            k_cart=k_cart,
        )
        atomic = await bridge.call(
            "init_rho_from_atomic",
            session_id=session_id,
            pseudopotential=upf_reference,
            species_index=species_index.tolist(),
            positions=positions.tolist(),
        )
        rho_in = str(atomic["handles"]["rho_in"])
        core = atomic["handles"].get("rho_core_grid")
        rho_core = None if core is None else str(core)
        nk = max(1, len(k_cart))
        for ik in range(nk):
            await bridge.call("init_wfc", session_id=session_id, ik=ik, nband=nband)
        await bridge.call(
            "calc_vh_vloc_vxc",
            session_id=session_id,
            rho_val_grid=rho_in,
            pseudopotential=upf_reference,
            species_index=species_index.tolist(),
            positions=positions.tolist(),
            rho_core_grid=rho_core,
        )
        await bridge.call("potential_grid", session_id=session_id)
        evaluation = await bridge.call("solve_warm", session_id=session_id, ik=0, nband=nband)
        assert "error" not in evaluation, evaluation.get("error")
        occupations = await bridge.call(
            "calc_occupation",
            session_id=session_id,
            kweights=kweights,
            n_electrons=n_electrons,
            sigma=0.0,
            evals_by_k=[evaluation["data"]["evals"]],
            method="fermi-dirac",
        )
        accumulated = await bridge.call(
            "accumulate_rho",
            session_id=session_id,
            occupations_by_k=str(occupations["handles"]["occupation"]),
            kweights=kweights,
        )
        return {
            "session_id": session_id,
            "rho_in": rho_in,
            "rho_out": str(accumulated["handles"]["rho_out"]),
            "n_electrons": n_electrons,
            "nband": nband,
            "nk": nk,
            "config": config,
            "evals": [float(v) for v in evaluation["data"]["evals"]],
        }


@pytest.fixture(scope="module")
def schedule_session(enable_all_groups: None) -> dict:
    """一次 agent 式 setup + 一代密度（module 作用域：秒级，四条断言共用一份）。"""
    state = _run(lambda: _open_session(prepared_input()))
    yield state
    close_all_sessions()


def _dense_coulomb_sum(config: dict, difference: np.ndarray) -> float:
    """独立 QE 稠密参考：``½·Ω·Σ_{G≠0}(4π/|G|²)|Δρ(G)|²``（测试侧自己算，不调被测原语）。"""
    basis = enumerate_planewaves(
        np.asarray(config["cell"], dtype=np.float64), float(config["cutoff_hartree"])
    )
    rho_g = np.asarray(fft_grid_to_g(difference, tuple(basis["grid_shape"])), dtype=np.complex128)
    g2 = np.asarray(basis["g2"], dtype=np.float64)
    nonzero = g2 > 0.0
    return 0.5 * float(basis["volume"]) * 4.0 * np.pi * float(
        np.sum(np.abs(rho_g[nonzero]) ** 2 / g2[nonzero])
    )


def test_calc_density_residual_energy_tool_value_and_metadata(schedule_session: dict) -> None:
    """dr2 tool：值对独立 QE 稠密求和、五要素 metadata、affordance 指阈值调度。"""
    session_id = schedule_session["session_id"]

    async def scenario() -> dict:
        async with Client(build_server()) as client:
            bridge = Bridge(client)
            return await bridge.call(
                "calc_density_residual_energy",
                session_id=session_id,
                rho_out=schedule_session["rho_out"],
                rho_in=schedule_session["rho_in"],
            )

    record = _run(scenario)
    assert "error" not in record, record.get("error")
    assert record["units"] == "Hartree" and record["symbol"] == "dr2"
    assert record["diagnostics"]["nspin"] == 1
    assert record["diagnostics"]["magnetization_term_included"] is False
    assert record["context"]["session_id"] == session_id
    assert record["handles"]
    actions = [item["action"] for item in record["affordances"]]
    assert "get_davidson_conv_thr" in actions

    session = default_registry().get(session_id)
    rho_out = np.asarray(resolve_array(schedule_session["rho_out"], session_id), dtype=np.float64)
    rho_in = np.asarray(resolve_array(schedule_session["rho_in"], session_id), dtype=np.float64)
    assert int(rho_out.size) == int(session.ngrid_x) * int(session.ngrid_y) * int(session.ngrid_z)
    expected = _dense_coulomb_sum(schedule_session["config"], rho_out - rho_in)
    assert float(record["data"]["dr2"]) == pytest.approx(expected, rel=1e-12, abs=0.0)
    assert float(record["data"]["dr2"]) > 0.0


def test_calc_density_residual_energy_tool_missing_argument(schedule_session: dict) -> None:
    """缺 ``rho_out`` → 同构错误 metadata（``bad_argument``），不静默变 NaN。"""

    async def scenario() -> dict:
        async with Client(build_server()) as client:
            bridge = Bridge(client)
            return await bridge.call(
                "calc_density_residual_energy",
                session_id=schedule_session["session_id"],
                rho_in=schedule_session["rho_in"],
            )

    record = _run(scenario)
    assert record["error"]["code"] == "bad_argument"
    assert "rho_out" in record["error"]["message"]
    assert record["affordances"]


def test_agent_flow_dr2_then_threshold_then_eigensolve(schedule_session: dict) -> None:
    """agent 编排流探针：``dr2 → get_davidson_conv_thr → eigensolve/solve_warm(ethr)`` 衔接。

    ``ethr_prev`` 缺省取 QE 原子起算档 ``5e-3`` Ha（1e-2 Ry），第二轮喂回上一轮阈值验证只收紧。
    """
    session_id = schedule_session["session_id"]
    nband = int(schedule_session["nband"])

    async def scenario() -> dict:
        async with Client(build_server()) as client:
            bridge = Bridge(client)
            residual = await bridge.call(
                "calc_density_residual_energy",
                session_id=session_id,
                rho_out=schedule_session["rho_out"],
                rho_in=schedule_session["rho_in"],
            )
            dr2 = float(residual["data"]["dr2"])
            first = await bridge.call(
                "get_davidson_conv_thr",
                ethr_prev=5e-3,
                dr2_energy=dr2,
                n_electrons=float(schedule_session["n_electrons"]),
            )
            ethr = float(first["data"]["ethr_next"])
            solved = await bridge.call(
                "eigensolve",
                session_id=session_id,
                ik=0,
                nband=nband,
                energy_tolerance=ethr,
                residual_tolerance=1e-5,
                max_iterations=100,
                expansion_factor=2,
            )
            warm = await bridge.call(
                "solve_warm",
                session_id=session_id,
                ik=0,
                nband=nband,
                energy_tolerance=ethr,
                residual_tolerance=1e-5,
                max_eigen_iterations=100,
            )
            second = await bridge.call(
                "get_davidson_conv_thr",
                ethr_prev=ethr,
                dr2_energy=dr2 * 0.25,
                n_electrons=float(schedule_session["n_electrons"]),
            )
            return {"dr2": dr2, "first": first, "solved": solved, "warm": warm, "second": second}

    flow = _run(scenario)
    ethr = float(flow["first"]["data"]["ethr_next"])
    n_electrons = float(schedule_session["n_electrons"])
    assert ethr == pytest.approx(
        max(FLOOR, min(5e-3, COEFFICIENT * flow["dr2"] / max(1.0, n_electrons))), rel=1e-15, abs=0.0
    )
    solved = flow["solved"]
    assert "error" not in solved, solved.get("error")
    assert solved["diagnostics"]["status"] in ("ok", "not_converged")
    assert np.all(np.isfinite(np.asarray(solved["data"], dtype=np.float64)))
    assert solved["diagnostics"]["residual_tolerance"] == 1e-5

    warm = flow["warm"]
    assert "error" not in warm, warm.get("error")
    assert warm["diagnostics"]["status"] in ("ok", "not_converged")
    assert np.all(np.isfinite(np.asarray(warm["data"]["evals"], dtype=np.float64)))
    assert "residual_norms" in warm["diagnostics"]

    # 第二轮 dr2 更小 ⇒ 阈值单调不增（MIN 只收紧）
    assert float(flow["second"]["data"]["ethr_next"]) <= ethr


def _spy_solve_warm(captured: dict, original):
    """记录传进 ``adm.session.solve_warm`` 的实参后照常转调（不造第二套行为）。"""

    def spy(session, ik, **kwargs):
        captured.update({"ik": int(ik), **kwargs})
        return original(session, ik, **kwargs)

    return spy


def test_solve_warm_tool_passes_tolerance_knobs(schedule_session: dict, monkeypatch) -> None:
    """``solve_warm`` tool 把 ``energy_tolerance``/``residual_tolerance``/``max_eigen_iterations``
    真透传到 ``adm.session.solve_warm``（与 eigensolve 同一组旋钮，ADR-0083 D12）。"""
    session_id = schedule_session["session_id"]
    nband = int(schedule_session["nband"])
    captured: dict = {}
    original = _tools_numeric.warm_solve_warm
    monkeypatch.setattr(_tools_numeric, "warm_solve_warm", _spy_solve_warm(captured, original))
    record = _tools_numeric.solve_warm(
        session_id,
        ik=0,
        nband=nband,
        energy_tolerance=3e-7,
        residual_tolerance=2e-4,
        max_eigen_iterations=11,
    )
    assert "error" not in record, record.get("error")
    assert captured["energy_tolerance"] == 3e-7
    assert captured["residual_tolerance"] == 2e-4
    assert captured["max_iterations"] == 11
    assert captured["nband"] == nband

    defaults: dict = {}
    monkeypatch.setattr(_tools_numeric, "warm_solve_warm", _spy_solve_warm(defaults, original))
    _tools_numeric.solve_warm(session_id, ik=0, nband=nband)
    assert defaults["energy_tolerance"] == DEFAULT_ENERGY_TOLERANCE
    assert defaults["residual_tolerance"] == DEFAULT_RESIDUAL_TOLERANCE
    assert defaults["max_iterations"] == DEFAULT_MAX_ITERATIONS
