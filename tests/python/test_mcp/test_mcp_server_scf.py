"""16c-3 端到端门（二）：agent 式逐轮原语 SCF + skill 对照 + GPU/MPI 冒烟。

**agent 即引擎**（F-ORCH / ADR-0021）是本卡的核心断言：Si 金刚石 Γ-only 的 SCF 里每一步都是一次
``tools/call``（init → 备料 → setup → allocate_* → 三组 init → 逐轮 三势/potential_grid/solve_warm/
占据/ρ 累加/能量/Δρ/收敛/混合 → 写回驻留 → 力），不调 ``run_to_convergence``、也不在测试里拼
``adm.session`` 的 SCF 组合。收敛量对 :func:`adm.session.reference_scf`（冻结参考环）打 1e-8 容差：
能量 / 自由能 / 熵 / 力 / 逐 k 谱与占据，外加**逐代能量与 Δρ 轨迹**（证明是同一组合，不是另一条
数值路线）。

另外两条：
- **skill 是可选封装**：``run_to_convergence`` 在同一构型上复现同一收敛量；
- **GPU / MPI 轨**：GPU 走 skill 路径对照 threads 参考环能量；MPI 经 server 自己拉起的计算子进程
  真跑同一条 skill 全链（client 零 MPI），能量对 threads 参考环。缺依赖/缺二进制的环境显式 skip，
  绝不假装通过。

应力闭环（``calc_stress`` / ``validate_stress_fd``）在 ``test_mcp_server_stress.py``；入口/打包门在
``test_mcp_entrypoint.py``。

共用 helper（``Bridge`` / ``open_agent_scf`` / 库条件判定）在 ``mcp_server_cases.py``；``mcp`` 缺失的
环境（如 abk-py）由模块级 ``importorskip`` 优雅跳过——**禁** hard import 失败。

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

from adm.mcp.server import build_server  # noqa: E402
from adm.scf import get_davidson_conv_thr  # noqa: E402
from adm.scf.davidson import DEFAULT_ENERGY_TOLERANCE  # noqa: E402
from adm.scf.schedule import SCF_SCHEDULE_FLOOR  # noqa: E402
from adm.session import reference_scf  # noqa: E402
from fastmcp import Client  # noqa: E402
from mcp_server_cases import (  # noqa: E402
    SAME_COMPOSITION_TOL,
    SCF_KWARGS,
    TOL,
    Bridge,
    close_all_sessions,
    gpu_skip_reason,
    mpi_skip_reason,
    open_agent_scf,
    prepared_input,
    raw_input,
    threads_energy,
    wire,
)
from si_fixtures import SI_NBAND  # noqa: E402


pytestmark = pytest.mark.usefixtures("enable_all_groups")


@pytest.fixture(scope="module")
def agent_scf(enable_all_groups: None) -> dict:
    """一次 MCP 逐轮 SCF 的收敛量（module 作用域：SCF 是秒级，三条断言共用一份）。"""
    result = asyncio.run(open_agent_scf(prepared_input()))
    yield result
    close_all_sessions()


@pytest.fixture(scope="module")
def oracle() -> dict:
    """``adm.session.reference_scf`` 在同一构型上的收敛量（冻结参考环，非产品入口）。"""
    from adm.session import Session

    session = Session()
    try:
        return reference_scf(session, prepared_input(), **SCF_KWARGS)
    finally:
        session.clean()


# --------------------------------------------------------------------------------------
# 1. agent 式逐轮原语 SCF
# --------------------------------------------------------------------------------------


def test_agent_primitive_scf_converges(agent_scf: dict) -> None:
    """逐轮原语跑到收敛：带数/迭代数/力状态是"真收敛"，不是零占位。"""
    assert agent_scf["converged"] is True
    assert agent_scf["n_iterations"] > 1
    assert agent_scf["nband"] == SI_NBAND
    assert agent_scf["n_electrons"] == pytest.approx(8.0)
    assert agent_scf["forces_status"] == "ok", agent_scf["forces_status"]
    assert np.any(agent_scf["forces"] != 0.0)


def test_agent_primitive_scf_matches_reference(agent_scf: dict, oracle: dict) -> None:
    """能量/自由能/熵/力/逐 k 谱与占据对 ``reference_scf`` 打 1e-8 容差（同一物理）。"""
    assert oracle["converged"] is True
    assert agent_scf["energy"] == pytest.approx(oracle["energy"], abs=TOL)
    assert agent_scf["free_energy"] == pytest.approx(oracle["free_energy"], abs=TOL)
    assert agent_scf["entropy"] == pytest.approx(oracle["entropy"], abs=TOL)
    assert np.allclose(agent_scf["forces"], np.asarray(oracle["forces"]), atol=TOL, rtol=0.0)
    assert np.allclose(
        agent_scf["evals"], np.asarray(oracle["evals"]).reshape(-1), atol=TOL, rtol=0.0
    )
    assert np.allclose(
        agent_scf["occupation"],
        np.asarray(oracle["occupation"]).reshape(-1),
        atol=TOL,
        rtol=0.0,
    )


def test_agent_primitive_scf_matches_reference_composition(agent_scf: dict, oracle: dict) -> None:
    """逐代能量/Δρ 轨迹与参考环一致：MCP 编排是**同一组合**，不是另一条数值路线。"""
    reference_energy = [float(value) for value in oracle["energy_history"]]
    reference_drho = [float(value) for value in oracle["drho_history"]]
    assert len(agent_scf["energy_history"]) == len(reference_energy)
    assert np.allclose(agent_scf["energy_history"], reference_energy, atol=SAME_COMPOSITION_TOL)
    assert np.allclose(agent_scf["drho_history"], reference_drho, atol=SAME_COMPOSITION_TOL)


def test_agent_primitive_scf_schedule_matches_qe_law(agent_scf: dict) -> None:
    """agent 编排流的 ``eigensolve/solve_warm(ethr)`` 阈值轨迹逐代等于 QE ethr 律（ADR-0083 D11）。

    调度原语经产品 tool 调（``calc_density_residual_energy`` → ``get_davidson_conv_thr``），
    ``ethr_prev`` 是编排局部值；首轮锚值 = kernel 缺省 ``|Δε|`` 门，单调收紧到 floor。
    """
    ethrs = np.asarray(agent_scf["ethr_history"], dtype=np.float64)
    dr2s = np.asarray(agent_scf["dr2_history"], dtype=np.float64)
    assert ethrs.size == agent_scf["n_iterations"] == dr2s.size
    assert ethrs[0] == DEFAULT_ENERGY_TOLERANCE
    differences = np.diff(ethrs)
    assert np.all(differences <= 0.0) and np.any(differences < 0.0)
    assert ethrs[-1] == SCF_SCHEDULE_FLOOR
    for previous, following, dr2 in zip(ethrs[:-1], ethrs[1:], dr2s[:-1]):
        expected = get_davidson_conv_thr(
            float(previous), float(dr2), 8.0, floor=SCF_SCHEDULE_FLOOR
        )
        assert following == pytest.approx(expected, rel=1e-15, abs=0.0)


# --------------------------------------------------------------------------------------
# 2. skill 路径（可选封装）：同一构型复现同一收敛量
# --------------------------------------------------------------------------------------


def test_skill_run_matches_reference(oracle: dict) -> None:
    """``run_to_convergence`` 包 ``reference_scf``：同一构型同一收敛量（1e-8）。"""

    async def scenario() -> dict:
        async with Client(build_server()) as client:
            bridge = Bridge(client)
            opened = await bridge.call("init_session", backend="threads", n_threads=1)
            session_id = str(opened["context"]["session_id"])
            try:
                return await bridge.call(
                    "run_to_convergence", session_id=session_id, config=wire(raw_input())
                )
            finally:
                await bridge.call("close", session_id=session_id)

    skill = asyncio.run(scenario())
    assert skill["data"]["converged"] is True
    assert skill["data"]["n_iterations"] == oracle["n_iterations"]
    assert skill["data"]["energy"] == pytest.approx(oracle["energy"], abs=TOL)
    assert skill["data"]["free_energy"] == pytest.approx(oracle["free_energy"], abs=TOL)
    assert np.allclose(
        np.asarray(skill["data"]["forces"], dtype=np.float64),
        np.asarray(oracle["forces"]),
        atol=TOL,
        rtol=0.0,
    )
    # 参考环的 ρ 也回成会话槽句柄（skill 之后仍可继续编排，例如 calc_stress）。
    assert skill["handles"]["rho_in"].startswith("buf://session/")


# --------------------------------------------------------------------------------------
# 3. GPU / MPI 冒烟（缺依赖或缺失二进制时显式 skip）
# --------------------------------------------------------------------------------------


def test_gpu_smoke_skill_path() -> None:
    """GPU 轨冒烟：``init_session(backend="gpu")`` + skill 路径跑同一 Si 构型，能量对参考环。"""
    reason = gpu_skip_reason()
    if reason is not None:
        pytest.skip(reason)

    async def scenario() -> dict:
        async with Client(build_server()) as client:
            bridge = Bridge(client)
            opened = await bridge.call("init_session", backend="gpu", n_threads=1)
            assert "error" not in opened, opened.get("error")
            session_id = str(opened["context"]["session_id"])
            assert opened["context"]["backend"] == "gpu"
            try:
                return await bridge.call(
                    "run_to_convergence",
                    session_id=session_id,
                    config=wire(raw_input()),
                    **SCF_KWARGS,
                )
            finally:
                await bridge.call("close", session_id=session_id)

    skill = asyncio.run(scenario())
    assert skill["data"]["converged"] is True
    assert float(skill["data"]["energy"]) == pytest.approx(threads_energy(), abs=TOL)


def test_mpi_skill_path_matches_threads_reference() -> None:
    """MPI 轨经 MCP **真跑**：``init_session(backend="mpi")`` → 状态 → skill 全链 SCF → 能量对参考。

    client 零 MPI（F-RUNTIME）：mpi 轨的计算子进程由 server 自己拉起，本用例只发 ``tools/call``。
    冒烟断言分两段——**接线**（状态标量 ``n_ranks`` / ``ready_mask`` 前后变化）+ **数值**
    （同一 Si 构型的能量对 threads 参考环，``1e-8``）。逐项物理门（力/密度/布局）归
    ``tests/python/test_mpi_session/``，本卡不重复。
    """
    reason = mpi_skip_reason()
    if reason is not None:
        pytest.skip(reason)

    async def scenario() -> dict:
        async with Client(build_server()) as client:
            bridge = Bridge(client)
            opened = await bridge.call("init_session", backend="mpi", n_ranks=1, rpc_timeout=120.0)
            assert "error" not in opened, opened.get("error")
            session_id = str(opened["context"]["session_id"])
            try:
                before = await bridge.call("session_status", session_id=session_id)
                skill = await bridge.call(
                    "run_to_convergence",
                    session_id=session_id,
                    config=wire(raw_input()),
                    **SCF_KWARGS,
                )
                after = await bridge.call("session_status", session_id=session_id)
                return {"opened": opened, "before": before, "skill": skill, "after": after}
            finally:
                await bridge.call("close", session_id=session_id)

    smoked = asyncio.run(scenario())
    assert smoked["opened"]["context"]["backend"] == "mpi"
    assert smoked["opened"]["diagnostics"]["n_ranks"] == 1
    # 接线：setup 前一组 allocate 都没有 ⇒ ready_mask 是 0；跑完 skill 后驻留面被填满。
    assert smoked["before"]["ready_mask"] == 0
    assert smoked["after"]["diagnostics"]["n_ranks"] == 1
    assert smoked["after"]["ready_mask"] >= 1
    # 数值：MPI 轨的同一构型收敛量与 threads 参考环一致（参考环在 threads 上算过并缓存）。
    assert "error" not in smoked["skill"], smoked["skill"].get("error")
    assert smoked["skill"]["data"]["converged"] is True
    assert float(smoked["skill"]["data"]["energy"]) == pytest.approx(threads_energy(), abs=TOL)
