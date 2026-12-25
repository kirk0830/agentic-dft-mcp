"""wave-13/24c：RSI demo ③——**FD 自我矫正**（可执行叙事集成测试）。

一段可执行叙事：**agent 编排力计算时带了错**（Γ-only 只一个 k 点，却把 kweights 传成
``[0.5]``；``Session.forces`` 的显式契约是 ``Σ_k w_k = 1``，正确值 ``[1.0]``）→ **用
``validate_forces_fd`` 抓住系统性偏移** → **诊断**（整列同向 ⇒ 缩放/漏项，而非单点噪声）→
**传对 kweights 复调 ``forces``** → **复验闭合**。被测路径全走 ``tools/call``：测试扮演 agent，
不 import 生产热路径替代编排；FD harness 也经 tool 调（它内部自建独立 SCF，不吃 agent 会话）。
docstring 承载叙事，是将来的 sample-mod 素材。五步：

1. **measure（带错）**：Si Γ-only（第二原子沿 x 平移 0.05 Å，让 KB 力项非零）一次紧 SCF
   → ``forces(session_id, ..., kweights=[0.5])``。占据加权 KB 力项被整体缩放约一半。
2. **check**：``validate_forces_fd(config, components=[[1, 0]])``（限 1 个分量控成本）→ 把 agent
   的力对 ``values.analytic_force`` / ``values.finite_difference_force`` 逐分量比较，得到
   **系统性偏移**（同列两原子反号、等幅，y/z 列近零）；harness 本身 ``passed=True`` 证明
   它的解析力与能量差分自洽，问题在 agent 的编排入参。
3. **diagnose**：harness 回传的 ``noise_floor``（~4.6e-9 Ha/Bohr）与 ``scf_convergence``
   （converged=True）排除收敛不足/步长噪声；affordance ``inspect_per_component_deviation``
   明文「系统性偏移对应漏项或符号错误，随机散布对应有限差分噪声」⇒ 定位到 k 权重缩放。
4. **correct**：同一会话传对 ``kweights=[1.0]`` 复调 ``forces``。
5. **validate**：correct 偏差落进定档带 + harness ``passed=True``；判别门断言 wrong 偏差
   ≥10× correct（实测 ~2e12×），证明闭环真抓到了错而不是碰巧吻合。

**第 0 步探针（本机实测，abk-gpu）**：
① 信号：理想平衡位 Si（``prepared_input()``）KB 力被点群对称抵消，错/对 kweights 差
   ~1e-11 Ha/Bohr，低于噪声底 ~7e-9 ⇒ 太弱。改为同一 Si Γ-only、第二原子平移 0.05 Å
   （与 ``test_fd_harness.diamond_config`` 同一位移），KB 项 ~2.8e-2，错 kweights 偏差
   **1.33e-2 Ha/Bohr ≫ 噪声 4.6e-9**，与调查预估 O(1e-2+) 吻合。**未扩场景类型**：仍是
   「kweights 带错」叙事，只是换到 KB 力非零的非平衡几何。
   另实测：agent SCF 用 ``use_nlcc=False`` 而 ``presence=[1]`` 会多算一份 NLCC 力项
   (~3.5e-3)，把判别度压到 4.5×；统一 ``use_nlcc=True``（**力** harness 的默认口径；注意
   应力 harness 才强制 False）后判别度 ~2e12×。
② 三轨：mpi 会话上 ``forces`` 两条腿（[1.0]/[0.5]）均 status=ok，与 threads 逐位一致
   ⇒ 三轨参数化；本机无 CuPy/CUDA 设备，gpu 腿显式 skip（``gpu_skip_reason()``），不假绿。

**容差定档（A1.7②，ADR-0083 后对齐 house forces 门）**：agent 与 harness 是两次独立 SCF
⇒ 禁逐位。力本身正确（``dev_correct`` 对 harness 解析力实测 **1.667e-14 Ha/Bohr**），
但与 harness FD 参考腿的偏差由 harness 自报 FD 噪声底主导（**~8.23e-9 Ha/Bohr**）；
旧 ``CORRECT_TOL=1e-8`` 仅 ≈1.2× 噪声底（D13 前实测 4.8e-9 vs 噪声 4.6e-9 = 1.04×，
已压在噪声档），故线程数/bindings 落点微变即固有不稳（12 线程实测 1.26e-8 > 1e-8）。
现定档 **``CORRECT_TOL=6e-8`` Ha/Bohr**：高于噪声底（≈7×）且对齐 house forces 门
（``THREADING_FORCES_ATOL``，与「两次独立 SCF 力差可达数倍收敛门」同口径）。
harness 默认 FD 容差（1e-1 eV/Å）未改：调用时不传 ``tolerance_hartree_per_bohr``。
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
    REPO_ROOT / "tests" / "python" / "test_scf",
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
from adm.scf.input import prepare_input  # noqa: E402
from adm.scf.stress_analytic import ewald_reference  # noqa: E402
from fastmcp import Client  # noqa: E402
from mcp_server_cases import (  # noqa: E402
    Bridge,
    close_all_sessions,
    gpu_skip_reason,
    mpi_skip_reason,
    payload,
    wire,
)
from test_scf.conftest import SI_LATTICE_ANGSTROM, diamond_cell, si_input  # noqa: E402


pytestmark = pytest.mark.usefixtures("enable_all_groups")

BACKENDS = ("threads", "gpu", "mpi")
SESSION_ARGS = {
    "threads": {"n_threads": 1},
    "gpu": {"n_threads": 1},
    "mpi": {"n_ranks": 1, "rpc_timeout": 120.0},
}
#: 紧 SCF（与 harness 默认同一收敛数字）：差分把能量残差放大 1/(2h)。
TIGHT = {"max_iter": 200, "tol_drho": 1e-11, "tol_energy": 1e-11}
#: 叙事里的错/对 kweights（Γ-only nk=1 ⇒ 正确 Σ_k w_k = 1）。
WRONG_KWEIGHTS = (0.5,)
CORRECT_KWEIGHTS = (1.0,)
#: 第二原子沿 x 的位移（Å）：与 test_fd_harness 同一口径，令 KB 力项 ~2.8e-2 而非对称零。
DISPLACEMENT_ANGSTROM = 0.05
#: 逐分量比较容差（Hartree/Bohr）：对齐 house forces 门 6e-8（≈7× harness FD 噪声底 ~8.23e-9；
#: 力本身 dev_correct=1.667e-14，偏差由 FD 噪声主导，见模块 docstring）。
CORRECT_TOL = 6e-8
#: 判别门：wrong 偏差须 ≥10× correct 偏差，且 ≥10× 定档带。
DISCRIMINATOR = 10.0


def _displaced_raw() -> dict:
    """Si Γ-only 原始输入（Å），第二原子沿 x 平移 0.05 Å（KB 力非零）。"""
    raw = si_input()
    cell = diamond_cell(float(SI_LATTICE_ANGSTROM))
    positions = np.asarray([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]], dtype=np.float64) @ cell
    positions[1, 0] += DISPLACEMENT_ANGSTROM
    raw["atoms"] = {
        "symbols": ["Si", "Si"],
        "positions": positions.tolist(),
        "fractional": False,
    }
    return raw


def _ewald_alpha(raw: dict, z_valence: float) -> float:
    """Ewald 分裂参数（Bohr⁻¹）：与能量侧 ``_select_alpha`` 同规则（GPU 轨校验此值）。"""
    prepared = prepare_input(dict(raw))
    cell = np.asarray(prepared["cell"], dtype=np.float64)
    positions = np.asarray(prepared["atom_positions"], dtype=np.float64)
    charges = [float(z_valence)] * int(positions.shape[0])
    volume = float(abs(np.linalg.det(cell)))
    return float(
        ewald_reference(
            cell, positions, charges, 4.0 * float(prepared["cutoff_hartree"]), volume
        )["alpha"]
    )


async def _tool(client: Client, tool: str, **arguments: object) -> dict:
    """``tools/call`` 薄适配（``payload`` 保证 tool 报错立即暴露，不静默吞）。"""
    return payload(await client.call_tool(tool, arguments))


def _skip_reason(backend: str) -> str | None:
    if backend == "gpu":
        return gpu_skip_reason()
    if backend == "mpi":
        return mpi_skip_reason()
    return None


def _max_deviation(agent: np.ndarray, reference: np.ndarray) -> float:
    """agent 力对 harness 参考力的最大逐分量绝对偏差（Hartree/Bohr）。"""
    assert agent.shape == reference.shape, (agent.shape, reference.shape)
    return float(np.abs(np.asarray(agent, np.float64) - reference).max())


async def _fd_harness_call() -> dict:
    """FD harness 经 tool 调（默认容差，禁改）；只查 (atom=1, axis=0) 控成本。

    显式 ``use_symmetry=False``：agent 这条腿走 Session 原语 ``forces``（全 MP 网格、无对称
    约化路径），harness 默认在 wave-26 S1 后走 ir-k + 力投影，两条腿不同口径会差 ~1.5e-5
    （投影 vs 未投影）；对齐成全网格后两次独立 SCF 差回到 ~1e-15。
    """
    async with Client(build_server()) as client:
        return await _tool(
            client,
            "validate_forces_fd",
            config=wire(_displaced_raw()),
            components=[[1, 0]],
            scf_kwargs={"use_symmetry": False},
        )


_FD: dict | None = None


def _fd_reference() -> dict:
    """harness 自建 SCF，backend 无关 ⇒ 全轨共享一份缓存。"""
    global _FD
    if _FD is None:
        _FD = asyncio.run(_fd_harness_call())
    return _FD


async def _measure_backend(backend: str, fd: dict) -> dict:
    """一格一轨：一次紧 SCF → 错 kweights 力 → harness 对拍 → 对 kweights 力 → 关会话。"""
    raw = _displaced_raw()
    async with Client(build_server()) as client:
        opened = await _tool(client, "init_session", backend=backend, **SESSION_ARGS[backend])
        assert "error" not in opened, opened.get("error")
        session_id = str(opened["context"]["session_id"])
        try:
            report = await _tool(
                client, "run_to_convergence", session_id=session_id,
                config=wire(raw), use_nlcc=True, **TIGHT,
            )
            assert "error" not in report, report.get("error")
            assert report["data"]["converged"] is True, f"{backend}: SCF 未收敛，本叙事前提不成立"

            upf = await _tool(client, "read_upf", path=str(raw["pp_path"]))
            assert "error" not in upf, upf.get("error")
            species = upf["diagnostics"]
            alpha = _ewald_alpha(raw, float(species["z_valence"]))
            common = dict(
                session_id=session_id,
                species_index=[0, 0],
                angular_by_species=[[int(v) for v in species["angular_momenta"]]],
                presence=[1],
                occupations_by_k=[2.0, 2.0, 2.0, 2.0],
                alpha=alpha,
            )
            wrong = await _tool(client, "forces", **common, kweights=list(WRONG_KWEIGHTS))
            correct = await _tool(client, "forces", **common, kweights=list(CORRECT_KWEIGHTS))
            assert "error" not in wrong, wrong.get("error")
            assert "error" not in correct, correct.get("error")
            assert wrong["diagnostics"].get("status") == "ok", wrong["diagnostics"]
            assert correct["diagnostics"].get("status") == "ok", correct["diagnostics"]
        finally:
            await _tool(client, "close", session_id=session_id)

    analytic = np.asarray(fd["values"]["analytic_force"]["data"], dtype=np.float64)
    wrong_force = np.asarray(wrong["data"]["forces"], dtype=np.float64)
    correct_force = np.asarray(correct["data"]["forces"], dtype=np.float64)
    return {
        "backend": backend,
        "wrong_force": wrong_force,
        "correct_force": correct_force,
        "analytic": analytic,
        "finite_difference": fd["values"]["finite_difference_force"]["data"],
        "noise_floor": fd["verification"]["noise_floor"]["force_hartree_per_bohr"],
        "dev_wrong": _max_deviation(wrong_force, analytic),
        "dev_correct": _max_deviation(correct_force, analytic),
        "shift": wrong_force - correct_force,
        "alpha": alpha,
    }


#: 每 backend 只跑一次昂贵腿（紧 SCF + 两次 forces）；四个用例共享（仿 22e）。
_MEASURED: dict[str, dict] = {}


def _measured(backend: str) -> dict:
    cached = _MEASURED.get(backend)
    if cached is None:
        cached = asyncio.run(_measure_backend(backend, _fd_reference()))
        _MEASURED[backend] = cached
    return cached


@pytest.fixture(autouse=True)
def _release_sessions():
    """每用例收尾关会话 + 清备料槽（句柄跨用例失效，防串味）。"""
    yield
    close_all_sessions()


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.timeout(1800)
def test_wrong_kweights_offset_dwarfs_noise_floor(backend: str) -> None:
    """步骤 ①②：错 kweights 的偏差 ≫ harness 噪声底；harness 自身 passed=True（错在 agent 入参）。"""
    reason = _skip_reason(backend)
    if reason is not None:
        pytest.skip(reason)
    measured = _measured(backend)
    fd = _fd_reference()
    verification = fd["verification"]

    assert verification["passed"] is True, "harness 自身解析-FD 不闭合 ⇒ 无法当参考"
    assert verification["scf_convergence"]["converged"] is True
    assert verification["noise_floor"]["force_hartree_per_bohr"] > 0.0
    assert verification["tolerance"]["ev_per_angstrom"] == pytest.approx(1e-1), "harness 默认容差被改"
    assert fd["system"]["kmesh"] == [1, 1, 1] and fd["system"]["natom"] == 2
    assert measured["noise_floor"] > 0.0
    ratio = measured["dev_wrong"] / measured["noise_floor"]
    print(f"[{backend}] wrong dev={measured['dev_wrong']:.3e} Ha/Bohr, "
          f"noise={measured['noise_floor']:.3e}, ratio={ratio:.1e}x")
    assert ratio >= 100.0, (
        f"{backend}: 错 kweights 偏差仅 {ratio:.1f}× 噪声底，抓不到系统性偏移"
    )


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.timeout(1800)
def test_offset_looks_like_a_scaling_error_not_point_noise(backend: str) -> None:
    """步骤 ③：错/对差只落在 x 列、两原子反号等幅 ⇒ 缩放/漏项，不是随机噪声（affordance 指引）。"""
    reason = _skip_reason(backend)
    if reason is not None:
        pytest.skip(reason)
    measured = _measured(backend)
    fd = _fd_reference()
    actions = [entry["action"] for entry in fd["affordances"]]
    assert "inspect_per_component_deviation" in actions
    assert "compare_with_noise_floor" in actions
    guide = next(
        entry["rationale"] for entry in fd["affordances"]
        if entry["action"] == "inspect_per_component_deviation"
    )
    assert "系统性偏移对应漏项" in guide and "随机散布对应有限差分噪声" in guide

    shift = measured["shift"]
    x_column = float(np.abs(shift[:, 0]).max())
    other_columns = float(np.abs(shift[:, 1:]).max())
    assert x_column > 1e-3, f"{backend}: kweights 错误没造成显著 x 列偏移（{x_column:.3e}）"
    assert other_columns < 1e-2 * x_column, (
        f"{backend}: 偏移散到 y/z 列（x={x_column:.3e}, y/z={other_columns:.3e}）⇒ 更像噪声"
    )
    assert shift[0, 0] * shift[1, 0] < 0.0, f"{backend}: 两原子 x 偏移应反号（质心不动）"
    assert abs(abs(shift[0, 0]) - abs(shift[1, 0])) < 0.05 * x_column
    print(f"[{backend}] x 列偏移={x_column:.3e}, y/z 列={other_columns:.3e}, alpha={measured['alpha']:.3f}")


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.timeout(1800)
def test_corrected_kweights_close_within_measured_band(backend: str) -> None:
    """步骤 ④⑤：传对 kweights 后对 harness 解析力偏差落进定档带（两次独立 SCF，禁逐位）。"""
    reason = _skip_reason(backend)
    if reason is not None:
        pytest.skip(reason)
    measured = _measured(backend)
    deviation = measured["dev_correct"]
    print(f"[{backend}] correct dev={deviation:.3e} Ha/Bohr <= {CORRECT_TOL:.1e}")
    assert deviation <= CORRECT_TOL, (
        f"{backend}: 对 kweights 偏差 {deviation:.3e} > {CORRECT_TOL:.1e}"
        f"（dev_correct 解析力偏差实测 1.667e-14，带偏差由 FD 噪声底 ~8.23e-9 主导）"
    )
    fd_value = measured["finite_difference"][1][0]
    assert fd_value is not None, "components 传错：(1,0) 未被 harness 检查"
    assert abs(float(measured["correct_force"][1, 0]) - float(fd_value)) <= CORRECT_TOL


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.timeout(1800)
def test_discriminator_wrong_deviation_dominates(backend: str) -> None:
    """判别门：wrong 偏差 ≥10× correct 偏差且 ≥10× 定档带（闭环真抓到了错）。"""
    reason = _skip_reason(backend)
    if reason is not None:
        pytest.skip(reason)
    measured = _measured(backend)
    wrong, correct = measured["dev_wrong"], measured["dev_correct"]
    ratio = wrong / max(correct, np.finfo(np.float64).tiny)
    band_ratio = wrong / CORRECT_TOL
    print(f"[{backend}] wrong/correct={ratio:.3e}x, wrong/band={band_ratio:.3e}x")
    assert ratio >= DISCRIMINATOR, f"{backend}: wrong/correct={ratio:.1f}x < {DISCRIMINATOR:.0f}x"
    assert band_ratio >= DISCRIMINATOR, f"{backend}: wrong/band={band_ratio:.1f}x < {DISCRIMINATOR:.0f}x"
