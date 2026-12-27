"""16c-5 发布门（二）：``calc_stress``/``validate_stress_fd`` 经 MCP 的应力闭环。

**门的三条腿**（全部走 ``tools/call``，不在测试里拼 ``adm.session`` 的应力组合）：

1. **agent 式逐轮 SCF**（``use_nlcc=False``，与 FD harness 同一物理口径）跑到紧收敛；
2. ``allocate_stress(alpha)`` → ``calc_stress``：七项解析应力经 MCP 回 ``(3, 3)`` + Voigt 6；
3. ``validate_stress_fd``（harness tool，内部 1 次参考 + 6 次扰动静 SCF）回的
   ``values.finite_difference_stress`` 与 ② 的解析值在 **1e-3 Hartree/Bohr³** 内闭合
   （ADR-0042 D7 容差裁决：硬截断 G 球重枚举的壳层跳变）。

另外把 ② 与 harness 的**解析侧**（``values.analytic_stress``）钉在同一容差带（``1e-3``）：两条
Python 编排取数口径不同（生产入口读驻留密度行序的 G，harness 按截断重枚举球），故不必逐位相等；
但差一个量级就说明有一条取数错了。真正的判据仍是 ③ 的 FD 闭合。

〔wave-10/21b〕上述"不同 G 球来源"已被对齐：``nspin=1`` + LDA 的 harness 解析腿现覆写
``g_cart``/``rho_g`` 为**驻留密度行批次**（与生产 ``calc_stress`` 核同一批行），故解析-解析
对照应压到 ``1e-8`` 级（不再是 ``1e-4`` 壳层跳变带；旧 1.136e-4 为对齐前考古数字）。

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
from unittest.mock import patch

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

from adm.mcp.server import build_server  # noqa: E402
from adm.scf.stress_analytic import ewald_reference  # noqa: E402
from fastmcp import Client  # noqa: E402
from test_session.test_reference.conftest import assert_close  # noqa: E402  (卡 B 助手，禁另造)
from mcp_server_cases import (  # noqa: E402
    Bridge,
    close_all_sessions,
    gpu_skip_reason,
    open_agent_scf,
    prepared_input,
    raw_input,
    wire,
)


pytestmark = pytest.mark.usefixtures("enable_all_groups")

#: 紧 SCF 口径（与 FD harness 的 ``DEFAULT_SCF_KWARGS`` 同一数字）：差分把能量残差放大 ``1/(2h)``。
TIGHT_SCF = {
    "max_iter": 200, "tol_drho": 1e-11, "tol_energy": 1e-11,
    # validate_stress_fd 只支持显式 use_symmetry=False（S1 翻转后 driver 默认 True）。
    "use_symmetry": False,
}
#: 解析 vs FD 的容差（Hartree/Bohr³；ADR-0042 D7 + harness 缺省）。
FD_TOL = 1e-3
#: 解析-解析（生产 ``calc_stress`` vs harness 解析腿）判据 = ``ALIGNED_TOL + ALIGNED_RTOL·scale``
#: （house norm，卡 B ``assert_close`` 单一口子；G 球同批次后到 1e-8 级，旧 1.136e-4 为壳层跳变带）。
ALIGNED_TOL = 1e-8
#: 相对项复用卡 B ``SAME_STATE_RTOL[threads/gpu] = 1e-7`` 同值（应力 house norm 已定档，禁重复校准）。
#: A1.7② 实测定档：本机 abk-gpu + MCP 门实测 ``max|mcp - harness analytic| = 2.063e-10``、
#: ``max|matrix| = 1.600e-3`` ⇒ 选定界 ``1e-8 + 1e-7·1.6e-3 = 1.016e-8``，裕度 **49×**（≥3×）。
ALIGNED_RTOL = 1e-7


@pytest.fixture(scope="module")
def stress_loop(enable_all_groups: None) -> dict:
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
    """MCP 解析应力 vs harness 解析侧：同一收敛态、**同一批 G 球**（驻留密度行），差 ``≤1e-8``。

    wave-10/21b：harness 的 ``nspin=1``/LDA 解析腿现把 ``g_cart``/``rho_g`` 覆写为驻留密度行批次
    （与生产 ``calc_stress`` 核实际求和的那一批行同源），故解析-解析对照从"截断差"回到"实现差"。
    对齐前两者枚举的 G 集合不同（驻留全网格 vs 重枚举球），实测差 ``1.136e-4`` Hartree/Bohr³
    （旧 assert 口径 ``FD_TOL=1e-3``）——该数字仅留考古，不再是判据。
    真正的物理判据仍是下面两条分别对 FD 的闭合。
    """
    mine = np.asarray(stress_loop["stress"]["data"]["stress"], dtype=np.float64)
    reference = np.asarray(stress_loop["fd"]["values"]["analytic_stress"], dtype=np.float64)
    deviation = float(np.max(np.abs(mine - reference)))
    # 解析腿确已切到驻留密度行批次（诊断可区分两种口径）。
    assert stress_loop["fd"]["system"]["g_sphere_source"] == "resident_density_rows"
    assert_close(mine, reference, atol=ALIGNED_TOL, rtol=ALIGNED_RTOL,
                 label="mcp vs harness analytic")
    print(f"[21b] max|mcp - harness analytic| = {deviation:.3e} Ha/Bohr^3 "
          f"(g_sphere_source={stress_loop['fd']['system']['g_sphere_source']})")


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
    assert record["schema_version"] == "adm.validation.stress-finite-difference/v1"
    assert record["quantity"] == "stress"
    assert record["provenance"]["tool"] == "validate_stress_fd"
    assert record["verification"]["passed"] is True
    assert record["verification"]["tolerance"]["hartree_per_bohr3"] == FD_TOL
    assert record["verification"]["scf_runs"] == 7
    assert record["system"]["nlcc_included"] is False
    assert record["values"]["max_abs_deviation"]["hartree_per_bohr3"] is not None
    assert record["affordances"][0]["action"] == "use_analytic_stress"


@pytest.fixture(scope="module")
def gpu_stress_spy(enable_all_groups: None) -> dict:
    """GPU 轨 MCP 逐轮紧 SCF（NLCC 关）→ ``allocate_stress`` + 挂 spy 的 ``calc_stress``。"""
    reason = gpu_skip_reason()
    if reason is not None:
        pytest.skip(reason)
    import cupy

    config = prepared_input()
    cell = np.asarray(config["cell"], dtype=np.float64)
    positions = np.asarray(config["atom_positions"], dtype=np.float64)
    cutoff = float(config["cutoff_hartree"])
    cutoff_rho = 4.0 * cutoff
    scf = asyncio.run(
        open_agent_scf(config, use_nlcc=False, scf_kwargs=TIGHT_SCF, backend="gpu")
    )
    assert scf["converged"] is True, "MCP 逐轮 SCF 未收敛：应力门的前提不成立"
    charges = np.asarray(scf["charges"], dtype=np.float64)
    volume = float(abs(np.linalg.det(cell)))
    alpha = float(ewald_reference(cell, positions, charges, cutoff_rho, volume)["alpha"])

    async def scenario() -> dict:
        async with Client(build_server()) as client:
            bridge = Bridge(client)
            allocated = await bridge.call(
                "allocate_stress", session_id=scf["session_id"], alpha=alpha
            )
            assert "error" not in allocated, allocated.get("error")
            with patch.object(cupy, "asnumpy", wraps=cupy.asnumpy) as spy:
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
                sizes = [int(getattr(call.args[0], "size", 1)) for call in spy.call_args_list]
            return {"stress": stress, "sizes": sizes}

    result = asyncio.run(scenario())
    from adm.mcp import default_registry

    session = default_registry().get(scf["session_id"])
    npt = int(session.ngrid_x) * int(session.ngrid_y) * int(session.ngrid_z)
    try:
        yield {**scf, **result, "npt": npt}
    finally:
        close_all_sessions()


def test_gpu_calc_stress_entry_transfers_no_g_scale(gpu_stress_spy: dict) -> None:
    """25e-2d：GPU 生产路径经 MCP ``calc_stress`` 入口的回传全 < npt（含 staging 填表）。"""
    stress = gpu_stress_spy["stress"]
    assert "error" not in stress, stress.get("error")
    matrix = np.asarray(stress["data"]["stress"], dtype=np.float64)
    assert matrix.shape == (3, 3)
    assert float(np.max(np.abs(matrix))) > 1e-4, "恒为零矩阵 ⇒ 本对照没有区分度"
    assert stress["context"]["backend"] == "gpu"
    sizes = gpu_stress_spy["sizes"]
    npt = int(gpu_stress_spy["npt"])
    assert sizes, "spy 未捕获任何 asnumpy 调用 ⇒ 本测试没有区分度"
    assert max(sizes) < npt, f"检测到 G 规模回传：max asnumpy 元素数 {max(sizes)} ≥ npt {npt}"
    print(f"[25e-2d] GPU MCP calc_stress asnumpy max size = {max(sizes)} (< npt={npt})")
