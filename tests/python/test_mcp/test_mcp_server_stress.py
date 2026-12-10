"""16c-5 发布门（二）：``calc_stress``/``validate_stress_fd`` 经 MCP 的应力闭环。

**门的三条腿**（全部走 ``tools/call``，不在测试里拼 ``abk.session`` 的应力组合）：

1. **agent 式逐轮 SCF**（``use_nlcc=False``，与 FD harness 同一物理口径）跑到紧收敛；
2. ``allocate_stress(alpha)`` → ``calc_stress``：七项解析应力经 MCP 回 ``(3, 3)`` + Voigt 6；
3. ``validate_stress_fd``（harness tool，内部 1 次参考 + 6 次扰动静 SCF）回的
   ``values.finite_difference_stress`` 与 ② 的解析值在 **1e-3 Hartree/Bohr³** 内闭合
   （ADR-0042 D7 容差裁决：硬截断 G 球重枚举的壳层跳变，erf 平滑留 follow-up）。

另外把 ② 与 harness 的**解析侧**（``values.analytic_stress``）钉在同一容差带（``1e-3``）：两条
Python 编排取数口径不同（生产入口读驻留密度行序的 G，harness 按截断重枚举球），故不必逐位相等；
但差一个量级就说明有一条取数错了。真正的判据仍是 ③ 的 FD 闭合。

**为什么要 ``use_nlcc=False``**：解析应力的 NLCC 项缺芯密度视图（``rho_core`` 是 caller-owned），
harness 两侧统一关它；MCP 侧的 SCF 必须同样关，否则两边不是同一个收敛态（这不是"少测一项"，
是同一物理口径）。NLCC 应力式在 golden 数据上另钉（见 ``tests/python/test_stress_analytic.py``）。

代价：1 次 MCP 逐轮 SCF + 7 次 harness 紧 SCF（均为秒级），故与 ``test_mcp_server_scf.py`` 分模块
（那份测 SCF 收敛量与三 backend 冒烟，这份只测应力闭环）。``mcp`` 缺失的环境整模块 skip。
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import numpy as np  # noqa: I001  (必须先于 abk；见 mcp_cases 模块 docstring)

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

pytest.importorskip("mcp", reason="MCP 端到端测试需要 mcp SDK（abk-gpu 已装；abk-py 无则跳过）")

from abk.mcp.server import build_server  # noqa: E402
from abk.scf.stress_analytic import ewald_reference  # noqa: E402
from mcp.client.client import Client  # noqa: E402
from mcp_server_cases import (  # noqa: E402
    Bridge,
    close_all_sessions,
    open_agent_scf,
    prepared_input,
    raw_input,
    wire,
)

#: 紧 SCF 口径（与 FD harness 的 ``DEFAULT_SCF_KWARGS`` 同一数字）：差分把能量残差放大 ``1/(2h)``。
TIGHT_SCF = {"max_iter": 200, "tol_drho": 1e-11, "tol_energy": 1e-11}
#: 解析 vs FD 的容差（Hartree/Bohr³；ADR-0042 D7 + harness 缺省）。
FD_TOL = 1e-3


@pytest.fixture(scope="module")
def stress_loop() -> dict:
    """MCP 逐轮紧 SCF（NLCC 关）→ ``allocate_stress`` + ``calc_stress`` → ``validate_stress_fd``。"""
    config = prepared_input()
    cell = np.asarray(config["cell"], dtype=np.float64)
    positions = np.asarray(config["atom_positions"], dtype=np.float64)
    cutoff = float(config["cutoff_hartree"])
    cutoff_rho = 4.0 * cutoff
    scf = asyncio.run(open_agent_scf(config, use_nlcc=False, scf_kwargs=TIGHT_SCF))
    assert scf["converged"] is True, "MCP 逐轮 SCF 未收敛：应力门的前提不成立"
    charges = np.asarray(scf["charges"], dtype=np.float64)
    volume = float(abs(np.linalg.det(cell)))
    # Ewald 分裂参数 α：与 ``calc_vnn`` 核内自动选取同一规则，且必须与能量侧同一个值（核的契约）。
    alpha = float(
        ewald_reference(cell, positions, charges, cutoff_rho, volume)["alpha"]
    )

    async def scenario() -> dict:
        async with Client(build_server()) as client:
            bridge = Bridge(client)
            allocated = await bridge.call(
                "allocate_stress", session_id=scf["session_id"], alpha=alpha
            )
            assert "error" not in allocated, allocated.get("error")
            stress = await bridge.call(
                "calc_stress",
                session_id=scf["session_id"],
                occupations=scf["occupation_reference"],
                kweights=scf["kweights"],
                energies=scf["energy_terms"],
                angular_by_species=scf["angular_by_species"],
                pseudopotential=scf["upf_reference"],
                positions=scf["positions"],
                charges=scf["charges"],
                cutoff_rho_hartree=cutoff_rho,
                use_nlcc=False,
            )
            finite_difference = await bridge.call(
                "validate_stress_fd",
                config=wire(raw_input()),
                step_strain=1e-3,
                scf_kwargs=dict(TIGHT_SCF),
                components=[0, 1, 2],
            )
            return {"allocated": allocated, "stress": stress, "fd": finite_difference}

    result = asyncio.run(scenario())
    try:
        yield {**scf, **result}
    finally:
        close_all_sessions()


def test_allocate_stress_reports_ready_with_the_energy_side_alpha(stress_loop: dict) -> None:
    """``allocate_stress`` 回 ``ready=True`` + 显式 α（核要求与能量侧同值，不许静默用 0）。"""
    allocated = stress_loop["allocated"]
    assert allocated["quantity"] == "stress_storage"
    assert allocated["data"]["ready"] is True
    assert float(allocated["data"]["alpha"]) > 0.0
    assert [entry["action"] for entry in allocated["affordances"]][0] == "calc_stress"


def test_calc_stress_returns_self_describing_matrix(stress_loop: dict) -> None:
    """``calc_stress`` 回的 metadata：单位/形状/后端/七项诊断齐全，对角分量非零。"""
    stress = stress_loop["stress"]
    assert stress["quantity"] == "stress"
    assert stress["units"] == "Hartree/Bohr^3"
    assert stress["context"]["backend"] == "threads"
    matrix = np.asarray(stress["data"]["stress"], dtype=np.float64)
    assert matrix.shape == (3, 3)
    assert np.allclose(matrix, matrix.T, atol=0.0), "应力张量必须对称（半格口径）"
    assert float(np.max(np.abs(matrix))) > 1e-4, "恒为零矩阵 ⇒ 本对照没有区分度"
    # Voigt 6 = [xx, yy, zz, yz, xz, xy]（schema §2 口径）。
    voigt = np.asarray(stress["data"]["voigt"], dtype=np.float64)
    assert np.allclose(
        voigt[:3], np.diag(matrix), atol=0.0
    ), "Voigt 前三项必须是对角分量"


def test_calc_stress_agrees_with_numpy_reference_within_shell_jump_band(
    stress_loop: dict,
) -> None:
    """MCP 解析应力 vs harness 解析侧：同一收敛态，**不同 G 球枚举来源**，差值在壳层跳变带内。

    两条 Python 编排取数口径不同（``abk/session/_stress.py`` 头部钉死）：生产入口读**驻留密度行序**
    的 G，harness 的 ``stress_state_from_reference`` 按截断**重枚举**球。故两者不必逐位相等——
    实测本次 Si Γ 构型差 ``1.1e-4`` Hartree/Bohr³，落在 ADR-0042 D7 的 ``1e-3`` 张力带内。
    真正的判据是下面两条分别对 FD 的闭合，本用例只防"两条参考实现整体不一致"（差一个量级即错）。
    """
    mine = np.asarray(stress_loop["stress"]["data"]["stress"], dtype=np.float64)
    reference = np.asarray(stress_loop["fd"]["values"]["analytic_stress"], dtype=np.float64)
    deviation = float(np.max(np.abs(mine - reference)))
    assert deviation < FD_TOL, (
        f"max|mcp - numpy reference| = {deviation:.3e} >= {FD_TOL:.1e}：两条参考实现不一致，"
        "先查 G 球来源（驻留密度行序 vs 重枚举）再谈应力公式"
    )


def test_calc_stress_closes_against_finite_difference(stress_loop: dict) -> None:
    """解析应力 vs 全 SCF 能量应变导数（harness 的 FD 侧）：对角三格 ``1e-3`` 闭合。

    实测本次构型 ``|σ_ii^{mcp} − σ_ii^{fd}| ≈ 4e-9``（远优于容差）：生产入口的驻留行序 G 与 FD 的
    重枚举球在本参数下几乎同集；容差保留 ``1e-3`` 是硬截断壳层跳变的**最坏情况**护栏。
    """
    mine = np.asarray(stress_loop["stress"]["data"]["stress"], dtype=np.float64)
    finite_difference = stress_loop["fd"]["values"]["finite_difference_stress"]
    deviations = []
    for index in range(3):
        fd_value = finite_difference[index][index]
        assert fd_value is not None, f"Voigt[{index}] 未被检查（components 传错）"
        deviation = abs(float(mine[index, index]) - float(fd_value))
        deviations.append(deviation)
        assert deviation < FD_TOL, (
            f"σ[{index}{index}]: |analytic - fd| = {deviation:.3e} >= {FD_TOL:.1e}"
        )
    # 非零残差：FD 每步重枚举 G 球，两侧同集只在收敛极限下成立（恒零 ⇒ 对照没区分度）。
    assert min(deviations) > 0.0


def test_validate_stress_fd_tool_reports_pass_and_affordances(stress_loop: dict) -> None:
    """harness tool 自身的判据：``passed=True``、容差 = 1e-3、SCF 次数 7（1 参考 + 3 分量 × 2）。"""
    record = stress_loop["fd"]
    assert record["schema_version"] == "abk.validation.stress-finite-difference/v1"
    assert record["quantity"] == "stress"
    assert record["provenance"]["tool"] == "validate_stress_fd"
    assert record["verification"]["passed"] is True
    assert record["verification"]["tolerance"]["hartree_per_bohr3"] == FD_TOL
    assert record["verification"]["scf_runs"] == 7
    assert record["system"]["nlcc_included"] is False
    assert record["values"]["max_abs_deviation"]["hartree_per_bohr3"] is not None
    assert record["affordances"][0]["action"] == "use_analytic_stress"
