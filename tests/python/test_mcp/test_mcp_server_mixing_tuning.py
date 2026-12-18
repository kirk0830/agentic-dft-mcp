"""wave-13/24a：mixing 自 tuning 的**三轨可执行叙事 demo**（agent 逐轮编排 → 度量改善 → 选定复跑）。

本文件是一段可执行叙事，被测路径全走 ``tools/call``：测试扮演 agent / 优化编排者，用
``open_agent_scf`` 的逐轮原语环（F-ORCH：agent 即引擎，**不**用 run_scf monolith 替代编排）
对同一 Si 金刚石 Γ-only 构型试三档混合，用度量选档，再独立复跑验证。五步：

1. **measure**（测量）：三档混合各跑一次逐轮原语环至收敛——① linear α=0.1（慢基线）、
   ② linear α=0.7（激进线性）、③ pulay α=0.4 history=8（待选档）。编排者自持 drho 轨迹 +
   迭代计数（先例 ``open_agent_scf``），断言三档都真收敛、轨迹长度与迭代数自洽。
2. **compare**（对比）：用**不等式 + 能量一致性**，不断言精确迭代数（机器敏感）——
   ``n_iter(pulay) < n_iter(linear 0.1)``；固定第 5 步 ``drho(pulay) < drho(linear 0.1)``；
   三档收敛能量互差 ≤ ``SAME_COMPOSITION_TOL``（同一物理，混法只改收敛路径）。
3. **select**（选定）：以度量为准选 pulay α=0.4 h=8——相对慢基线 linear α=0.1 迭代数下降约
   3 倍、固定第 5 步残差低三个量级（1e-5 vs 2e-2），且在三轨上一致成立；linear α=0.7
   虽终点迭代数更少，但同一固定步残差仍高一个量级（1e-4 vs 1e-5），故以「早段残差下降
   + 对慢基线的大幅迭代缩减」为准选 pulay 作 tuning 结果（α=0.4 亦比 α=0.7 温和）。
4. **validate**（验证）：**独立复跑**选定配置，收敛能量对 ``reference_scf``（冻结 oracle）
   打 ``SAME_COMPOSITION_TOL``，证明「改善」没有改物理、选定可复现。
5. **诚实口径**：admmod v1 **只持久化算符**（策略脚本持久化排在 v2）⇒ 本 demo **止于会话内
   验证改善**，**不 persist 混合策略**：没有 ``save_mod``、没有把选中配置写成可加载策略包、
   也没有跨会话复用；改善幅度只在本次会话的度量中成立（禁假装 persist）。

**第 0 步 scoping 探针结果 / 三轨形态**（任务卡 §2，探针失败非矛盾停机——回退已预定）：

- threads：逐轮环（含 ``mix_rho``）真绿（18 轮收敛）。
- gpu 会话：``mix_rho`` 及其之前的逐轮原语均可调；一次 ``max_iter=1`` 的探测走到 ``mix_rho``
  之后，在**收尾** ``forces`` 处失败（``forces["data"] is None``），全收敛逐轮环同样止于
  ``forces``（GPU 端 ``Session.forces`` 未铺好驻留面）。⇒ 探针判为**不过**。
- mpi 会话：完整逐轮环（含 ``mix_rho`` + ``forces``）真绿（18 轮收敛）。
- 依卡 §2 **预定回退**：threads 腿走逐轮环（agent 即引擎）；gpu / mpi 腿走 **skill 路旋钮
  对比**（``run_scf_to_convergence`` 的 ``mix_method`` / ``mix_alpha`` / ``history_size``，
  回传 ``drho_history`` / ``n_iterations``）。docstring 在此诚实声明降档原因：GPU 逐轮环
  止于 ``forces``，skill 腿不冒充逐轮编排；MPI 逐轮虽可用，回退形态统一走 skill 对比。

三轨缺依赖显式 skip（``gpu_skip_reason`` / ``mpi_skip_reason``），绝不假绿。每 backend 一条
昂贵腿（三档 SCF + 选定档复跑），结果跨四个断言用例共享（``_MEASURED`` / ``_RERUN`` 缓存），
``@pytest.mark.timeout(1800)``。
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

from adm.mcp.server import build_server  # noqa: E402
from adm.session import Session, reference_scf  # noqa: E402
from fastmcp import Client  # noqa: E402
from mcp_server_cases import (  # noqa: E402
    SAME_COMPOSITION_TOL,
    Bridge,
    close_all_sessions,
    gpu_skip_reason,
    mpi_skip_reason,
    open_agent_scf,
    prepared_input,
    raw_input,
    wire,
)


pytestmark = pytest.mark.usefixtures("enable_all_groups")

BACKENDS = ("threads", "gpu", "mpi")

#: 三档混合配置：标签 → (method, alpha, history_size)。history_size 对 linear 无意义但同一口径传入。
MIX_CONFIGS = {
    "linear-a0.1": ("linear", 0.1, 8),
    "linear-a0.7": ("linear", 0.7, 8),
    "pulay-a0.4-h8": ("pulay", 0.4, 8),
}
SLOW = "linear-a0.1"
TUNED = "pulay-a0.4-h8"

#: 收紧收敛门：默认 tol=1e-8 下三档收敛能量差约 1e-7，达不到「同一物理」的 1e-8 口径；
#: 收到 1e-10（max_iter=400 给慢档足够步数）后三档互差 <1e-9，SAME_COMPOSITION_TOL 成立。
SCF_KWARGS = dict(max_iter=400, tol_drho=1e-10, tol_energy=1e-10)
#: 固定步数残差对比点（三档都远超 5 步； Pulay 在第 5 步残差已比慢基线低一个量级以上）。
FIXED_N = 5

#: 各轨 ``init_session`` 入参（gpu/mpi skill 腿；mpi 由 server 拉起计算子进程，client 零 MPI）。
SESSION_ARGS = {
    "threads": {"n_threads": 1},
    "gpu": {"n_threads": 1},
    "mpi": {"n_ranks": 1, "rpc_timeout": 120.0},
}


def _skip_reason(backend: str) -> str | None:
    if backend == "gpu":
        return gpu_skip_reason()
    if backend == "mpi":
        return mpi_skip_reason()
    return None


def _record(converged: bool, n_iterations: int, energy: float, free_energy: float,
            drho_history: list[float], energy_history: list[float]) -> dict:
    """两条腿共用的收敛量归一化口径（只留对比需要的量）。"""
    return {
        "converged": bool(converged),
        "n_iterations": int(n_iterations),
        "energy": float(energy),
        "free_energy": float(free_energy),
        "drho_history": [float(value) for value in drho_history],
        "energy_history": [float(value) for value in energy_history],
    }


def _measure_threads() -> dict:
    """threads 腿：agent 逐轮亲自编排三次（F-ORCH），每档一次 ``open_agent_scf``。"""
    results = {}
    for label, (method, alpha, history) in MIX_CONFIGS.items():
        result = asyncio.run(open_agent_scf(
            prepared_input(), scf_kwargs=SCF_KWARGS,
            mix_method=method, mix_alpha=alpha, mix_history_size=history,
        ))
        assert result["converged"] is True, f"threads/{label}: 逐轮环未收敛"
        results[label] = _record(
            result["converged"], result["n_iterations"], result["energy"], result["free_energy"],
            result["drho_history"], result["energy_history"],
        )
    close_all_sessions()
    return results


async def _skill_one(client: Client, backend: str, label: str) -> dict:
    """gpu/mpi 腿的一次 skill 旋钮 SCF（回退形态：read knobs → drho/n_iter/energy）。"""
    method, alpha, history = MIX_CONFIGS[label]
    bridge = Bridge(client)
    opened = await bridge.call("init_session", backend=backend, **SESSION_ARGS[backend])
    session_id = str(opened["context"]["session_id"])
    try:
        report = await bridge.call(
            "run_scf_to_convergence",
            session_id=session_id,
            config=wire(raw_input()),
            use_nlcc=True,
            **SCF_KWARGS,
            mix_method=method,
            mix_alpha=alpha,
            history_size=history,
        )
    finally:
        await bridge.call("close", session_id=session_id)
    assert "error" not in report, report.get("error")
    data = report["data"]
    assert data["converged"] is True, f"{backend}/{label}: skill SCF 未收敛"
    return _record(
        data["converged"], data["n_iterations"], data["energy"], data["free_energy"],
        data["drho_history"], data["energy_history"],
    )


async def _measure_skill(backend: str) -> dict:
    """gpu/mpi 腿：同一 Client 内三档 skill 旋钮 SCF（降档原因见模块 docstring）。"""
    async with Client(build_server()) as client:
        return {
            label: await _skill_one(client, backend, label) for label in MIX_CONFIGS
        }


_MEASURED: dict[str, dict] = {}


def _measured(backend: str) -> dict:
    cached = _MEASURED.get(backend)
    if cached is None:
        cached = _measure_threads() if backend == "threads" else asyncio.run(_measure_skill(backend))
        _MEASURED[backend] = cached
    return cached


_RERUN: dict[str, dict] = {}


def _rerun_tuned(backend: str) -> dict:
    """叙事 ④：选定档独立复跑（与测量时不同的 SCF 实例，验证可复现）。"""
    cached = _RERUN.get(backend)
    if cached is None:
        if backend == "threads":
            method, alpha, history = MIX_CONFIGS[TUNED]
            result = asyncio.run(open_agent_scf(
                prepared_input(), scf_kwargs=SCF_KWARGS,
                mix_method=method, mix_alpha=alpha, mix_history_size=history,
            ))
            cached = _record(
                result["converged"], result["n_iterations"], result["energy"], result["free_energy"],
                result["drho_history"], result["energy_history"],
            )
            close_all_sessions()
        else:
            async def once() -> dict:
                async with Client(build_server()) as client:
                    return await _skill_one(client, backend, TUNED)

            cached = asyncio.run(once())
        _RERUN[backend] = cached
    return cached


_ORACLE: dict[str, float] = {}


def _oracle_energy() -> float:
    """冻结 oracle：同一 tight 口径的 ``reference_scf``（非产品入口，仅对照）。"""
    if "energy" not in _ORACLE:
        session = Session()
        try:
            _ORACLE["energy"] = float(
                reference_scf(session, prepared_input(), **SCF_KWARGS)["energy"]
            )
        finally:
            session.clean()
    return _ORACLE["energy"]


@pytest.fixture(autouse=True)
def _release_sessions():
    """每用例收尾：关会话 + 清槽表（句柄/混合历史跨用例失效，防串味）。"""
    yield
    close_all_sessions()


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.timeout(1800)
def test_measure_three_mixing_configs_converge(backend: str) -> None:
    """叙事 ① measure：三档逐轮/旋钮环都真收敛，drho 轨迹长度与迭代数自洽；
    慢档线性 α=0.1 比激进线性 α=0.7 明显多迭代（证明 mixing 旋钮真接进环，非摆设）。"""
    reason = _skip_reason(backend)
    if reason is not None:
        pytest.skip(reason)
    measured = _measured(backend)
    for label, record in measured.items():
        assert record["converged"] is True, f"{backend}/{label}: 未收敛"
        assert record["n_iterations"] > 1, f"{backend}/{label}: 迭代数 {record['n_iterations']}"
        assert len(record["drho_history"]) == record["n_iterations"], (
            f"{backend}/{label}: drho 轨迹长度与迭代数不自洽"
        )
        assert np.isfinite(record["energy"]), f"{backend}/{label}: 能量非有限值"
    assert measured[SLOW]["n_iterations"] > measured["linear-a0.7"]["n_iterations"], (
        f"{backend}: 慢线性 α=0.1 未比 α=0.7 多迭代（mixing 旋钮没生效）"
    )


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.timeout(1800)
def test_compare_tuned_beats_slow_linear(backend: str) -> None:
    """叙事 ② compare：**不等式**——pulay 迭代数 < 慢线性基线；固定第 5 步 drho 更低。
    禁断言精确迭代数（机器敏感）。"""
    reason = _skip_reason(backend)
    if reason is not None:
        pytest.skip(reason)
    measured = _measured(backend)
    slow, tuned = measured[SLOW], measured[TUNED]
    n_slow, n_tuned = slow["n_iterations"], tuned["n_iterations"]
    d_slow = slow["drho_history"][FIXED_N - 1]
    d_tuned = tuned["drho_history"][FIXED_N - 1]
    d_aggressive = measured["linear-a0.7"]["drho_history"][FIXED_N - 1]
    print(
        f"[{backend}] n_iter: slow={n_slow} tuned={n_tuned} | "
        f"drho@{FIXED_N}: slow={d_slow:.3e} aggressive={d_aggressive:.3e} tuned={d_tuned:.3e}"
    )
    assert n_tuned < n_slow, (
        f"{backend}: pulay 迭代数 {n_tuned} 未小于慢基线 {n_slow}（收敛没改善）"
    )
    assert d_tuned < d_slow, (
        f"{backend}: 第 {FIXED_N} 步 pulay 残差 {d_tuned:.3e} 未小于慢基线 {d_slow:.3e}"
    )
    # 选定依据（叙事 ③）：早段残差也优于激进线性 α=0.7 ⇒ pulay 是 tuning 结果。
    assert d_tuned < d_aggressive, (
        f"{backend}: 第 {FIXED_N} 步 pulay 残差 {d_tuned:.3e} 未小于 α=0.7 的 {d_aggressive:.3e}"
    )


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.timeout(1800)
def test_compare_energies_are_same_physics(backend: str) -> None:
    """叙事 ② compare（能量一致性）：三档收敛能量互差 ≤ ``SAME_COMPOSITION_TOL``——
    混合只改收敛路径，不改最终物理。"""
    reason = _skip_reason(backend)
    if reason is not None:
        pytest.skip(reason)
    measured = _measured(backend)
    energies = [record["energy"] for record in measured.values()]
    spread = float(max(energies) - min(energies))
    print(f"[{backend}] 三档能量互差 = {spread:.3e}")
    assert spread <= SAME_COMPOSITION_TOL, (
        f"{backend}: 三档收敛能量互差 {spread:.3e} > {SAME_COMPOSITION_TOL:.0e}"
    )


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.timeout(1800)
def test_select_tuned_and_validate_fresh_run(backend: str) -> None:
    """叙事 ③④ select/validate：选定 pulay 档，独立复跑一次，能量对冻结 oracle 打
    ``SAME_COMPOSITION_TOL``；选定依据（相对慢基线的迭代/残差改善）在 compare 用例已断言。

    **诚实口径**（叙事 ⑤）：验证止于本次会话——admmod v1 只持久化算符，本 demo 不
    ``save_mod``、不 persist 混合策略、不跨会话复用（策略脚本 v2 才支持）。
    """
    reason = _skip_reason(backend)
    if reason is not None:
        pytest.skip(reason)
    measured = _measured(backend)
    rerun = _rerun_tuned(backend)
    oracle = _oracle_energy()
    print(
        f"[{backend}] 选定 {TUNED}: 测量 E={measured[TUNED]['energy']:.12f} | "
        f"复跑 E={rerun['energy']:.12f} | oracle={oracle:.12f}"
    )
    assert rerun["converged"] is True, f"{backend}: 选定档复跑未收敛"
    assert abs(rerun["energy"] - oracle) <= SAME_COMPOSITION_TOL, (
        f"{backend}: 选定档复跑能量对 oracle 偏差 "
        f"{abs(rerun['energy'] - oracle):.3e} > {SAME_COMPOSITION_TOL:.0e}"
    )
    assert abs(measured[TUNED]["energy"] - oracle) <= SAME_COMPOSITION_TOL, (
        f"{backend}: 测量时选定档能量已偏离 oracle"
    )
