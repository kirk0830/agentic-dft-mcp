"""SI-2 发布门（快门）：统一密度对称化 D4（A (ρ_total,m) 基 + 逐通道 character）＋力投影 D5。

**被测的事**

1. ``symmetrize_rho_g``（统一密度对称化，保名）：
   - nspin=1 标量路 ``(npt,)`` 与 ``calc_symmetrized_rho_g`` **逐位**一致（含驻留 ``rho_g`` 读写路径）；
   - nspin=2 A 基 ``(npt, 2) = (ρ_total, m)``：channel 0 total 逐位 == ``calc_symmetrized_rho_g``，
     channel 1 m 逐位 == ``calc_symmetrized_magnetization_g``（磁群下 (−1)^θ **不漏**）；
   - 灰群容器（``time_reversal`` 全 True）⇒ m 通道恒 0（逐位零）且 ``moment_max_abs_after == 0.0``；
   - 写回口径：total 写驻留 ``rho_g``（布局桥往返逐位）；m 回 caller-owned 槽 ``rho_m_sym`` 句柄；
   - metadata 明示 A 基 / 逐通道 character / 灰群 m→0 / 「ir-k 非逐位」；非 A 基通道数显式报错。
2. ``symmetrize_forces``（新，affordance＋手动）：
   - 理想位残留假力（~3.5 eV/Å 量级）投影后 ``< 1e-9 eV/Å``；幂等 / 总力守恒；
   - nspin=2 磁群 ops：公式不变（☆）仅 op 集换磁群，θ 不进 (★★) ⇒ 结果与核空间群 ops 逐位相同；
   - 无驻留 ``forces`` 槽：``write_back=True`` 存 caller-owned 槽 ``forces_sym``，False 不落槽；
   - ``tol = 10·symprec``（``symmetry_ops_of`` 保留 symprec）；错误路径显式报错。
3. affordance＋注册：``forces`` metadata/description 明示「力投影必需」；``symmetrize_forces`` 进
   server ``_SPEC``（scf 会话组，工具计数 73）＋inputSchema 五参。

**期望值来源（不是实现自证）**：全部数值口径锚在 ``adm.scf.symmetry`` 既有原语直调（total /
magnetization / forces）；逐位比较用 ``np.array_equal``。

运行（abk-py，需 spglib + fastmcp）：

    python -m pytest tests/python/test_mcp/test_mcp_server_symmetry_unified.py -q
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
pytest.importorskip("spglib", reason="对称化路径需要 spglib（可选依赖，缺包显式跳过）")

from adm.mcp import _tools_kernel, _values  # noqa: E402
from adm.mcp._metadata import AFFORDANCES  # noqa: E402
from adm.mcp._prep_cache import clear_prep_cache  # noqa: E402
from adm.mcp._registry import close_session, default_registry, open_session  # noqa: E402
from adm.mcp._tools_symmetry import calc_symmetry_ops as ops_tool  # noqa: E402
from adm.mcp._tools_symmetry import symmetrize_forces as forces_tool  # noqa: E402
from adm.mcp._tools_symmetry import symmetrize_rho_g as rho_tool  # noqa: E402
from adm.mcp._values import resolve_array  # noqa: E402
from adm.mcp._wiring import materialise, symmetry_ops_of  # noqa: E402
from adm.mcp.server import TOOL_COUNT, TOOL_NAMES, _SPEC, build_server  # noqa: E402
from adm.scf import enumerate_planewaves  # noqa: E402
from adm.scf.symmetry import (  # noqa: E402
    calc_symmetrized_forces as forces_primitive,
    calc_symmetrized_magnetization_g,
    calc_symmetrized_rho_g,
)
from adm.session import density_g_rows, density_g_triples, gather_rows, scatter_rows  # noqa: E402
from fastmcp import Client  # noqa: E402
from mcp_server_cases import close_all_sessions  # noqa: E402
from si_fixtures import (  # noqa: E402
    SI_CELL_BOHR,
    SI_CUTOFF_HARTREE,
    SI_K_CART,
    SI_POSITIONS_BOHR,
)

pytestmark = pytest.mark.usefixtures("enable_all_groups")

CELL = np.asarray(SI_CELL_BOHR, dtype=np.float64)
POSITIONS = np.asarray(SI_POSITIONS_BOHR, dtype=np.float64)
SYMBOLS = ["Si", "Si"]
#: 1 Ha/Bohr → eV/Å（与 test_symmetry.py 同一换算）。
HA_BOHR_TO_EV_ANGSTROM = 27.211386245988 / 0.529177210903
#: 磁群/灰群 ops 种子（AFM [0.5,-0.5] → 227.130 24 θ；FM [1,1] → 227.128 0 θ）。
AFM_SEED = [0.5, -0.5]
FM_SEED = [1.0, 1.0]
#: 理想位 ir-k 非局域力假力（wave-2/18 记录 ~3.5 eV/Å；投影后应归零）。
IDEAL_ARTIFACT_FORCES = np.array(
    [[-1.62500119, -1.62500119, -3.5057844], [1.62493664, 1.62493664, 3.50571746]]
)


@pytest.fixture(autouse=True)
def _release_sessions():
    """每用例起止清 prep 缓存与句柄表（防跨用例串味）。"""
    clear_prep_cache()
    _values.reset()
    yield
    close_all_sessions()
    _values.reset()
    clear_prep_cache()


def _open_diamond_session():
    """开一个已 setup/allocate 的 threads 会话（Si 金刚石；positions 已填）。"""
    session_id = open_session("threads", n_threads=1)
    session = default_registry().get(session_id)
    session.setup(CELL.ravel(), SI_CUTOFF_HARTREE, SI_K_CART)
    session.allocate_rho()
    session.allocate_eigensolve(4, 2)
    session.allocate_kb(np.array([0, 1], dtype=np.int32), 1)
    session.allocate_forces(
        2,
        [np.array([0, 1], dtype=np.int32)],
        [1],
        np.array([0], dtype=np.uint8),
        np.zeros(2, dtype=np.int32),
        4.0 * SI_CUTOFF_HARTREE,
    )
    session.push_positions(np.asarray(POSITIONS, dtype=np.float64))
    session.push_charges(np.full(2, 4.0))
    return session_id, session


def _ops_handle(**kwargs) -> str:
    """``calc_symmetry_ops`` MCP tool → prep 句柄（缺省非磁灰群；magnetization 给种子走磁群）。"""
    record = ops_tool(
        cell=CELL.tolist(),
        positions=POSITIONS.tolist(),
        symbols=SYMBOLS,
        **kwargs,
    )
    assert "error" not in record, record.get("error")
    return str(record["handles"]["artifact"])


def _narrow(ops_handle: str) -> dict:
    """句柄 → 原语入参（同 ``symmetry_ops_of`` 口径的缩窄 dict）。"""
    return symmetry_ops_of(ops_handle)


def _reference_state(seed: int = 20241224):
    """带限随机场（球掩模到物理支撑）+ 平面波机器（群平均幂等只在带限上精确）。"""
    pws = enumerate_planewaves(CELL, SI_CUTOFF_HARTREE)
    grid_shape = tuple(int(value) for value in pws["grid_shape"])
    npt = int(pws["npt"])
    support = np.asarray(pws["kinetic"], dtype=np.float64) <= 2.0 * SI_CUTOFF_HARTREE * (
        1.0 + 1e-12
    )
    count = int(support.sum())
    generator = np.random.default_rng(seed)
    total = np.zeros(npt, dtype=np.complex128)
    moment = np.zeros(npt, dtype=np.complex128)
    total[support] = generator.standard_normal(count) + 1j * generator.standard_normal(count)
    moment[support] = generator.standard_normal(count) + 1j * generator.standard_normal(count)
    return {
        "pws": pws,
        "grid_shape": grid_shape,
        "npt": npt,
        "support": support,
        "total": total,
        "moment": moment,
        "pair": np.stack([total, moment], axis=-1),
    }


# --------------------------------------------------------------------- D4 标量路逐位不变


def test_symmetrize_rho_g_scalar_path_bitwise_and_resident_round_trip() -> None:
    """nspin=1 标量 ``(npt,)``：逐位 == calc_symmetrized_rho_g；驻留读写路径逐位往返。"""
    state = _reference_state()
    session_id, session = _open_diamond_session()
    try:
        ops_handle = _ops_handle()
        ops = _narrow(ops_handle)
        triples = density_g_triples(session)
        assert np.array_equal(triples, np.asarray(state["pws"]["integer_triples"], dtype=np.int64))
        # (a) caller-owned C-order 标量输入
        record = rho_tool(
            session_id=session_id,
            symmetry_ops=ops_handle,
            rho_g=state["total"],
            write_back=False,
        )
        assert "error" not in record, record.get("error")
        slot = np.asarray(resolve_array(record["handles"]["rho_g_sym"], session_id))
        reference = calc_symmetrized_rho_g(
            state["total"], ops, triples, state["grid_shape"]
        )
        assert np.array_equal(slot, reference), "nspin=1 标量路径必须逐位不变"
        diagnostics = record["diagnostics"]
        assert diagnostics["characters"] == ["total"]
        assert diagnostics["channels"] == 1
        assert diagnostics["grey_group"] is True
        assert diagnostics["write_back"] == "disabled by caller"
        assert "rho_m_sym" not in record["handles"], "nspin=1 不应出现 m 通道句柄"
        fmt = record["format"]
        assert "(ρ_total, m)" in fmt["basis"] and "非" in fmt["basis"]
        assert "(−1)^θ" in fmt["characters"]
        assert "灰群" in fmt["grey_group_m_zero"]
        assert "非逐位" in fmt["trajectory_note"]
        # (b) 驻留 rho_g 读→写回（布局桥往返逐位）
        rows = np.asarray(density_g_rows(session), dtype=np.int64)
        resident_before = gather_rows(state["total"], rows)
        session.push_rho_g(resident_before)
        written = rho_tool(session_id=session_id, symmetry_ops=ops_handle, write_back=True)
        assert "error" not in written, written.get("error")
        assert str(written["diagnostics"]["source"]).startswith("resident rho_g")
        assert str(written["diagnostics"]["write_back"]).startswith("resident rho_g")
        assert int(written["diagnostics"]["written_elements"]) == state["npt"]
        slot_written = np.asarray(resolve_array(written["handles"]["rho_g_sym"], session_id))
        assert np.array_equal(slot_written, reference)
        assert np.array_equal(np.asarray(session.rho_g()), gather_rows(reference, rows))
    finally:
        close_session(session_id)


# --------------------------------------------------------------------- D4 A (ρ_total, m) 基


def test_symmetrize_rho_g_nspin2_total_m_basis_bitwise_and_write_back() -> None:
    """nspin=2 磁群 ops：total 逐位 == rho_g 原语、m 逐位 == magnetization_g 原语；写回口径分流。"""
    state = _reference_state()
    session_id, session = _open_diamond_session()
    try:
        ops_handle = _ops_handle(magnetization=AFM_SEED)
        ops = _narrow(ops_handle)
        assert int(np.asarray(ops["time_reversal"], dtype=bool).sum()) == 24
        triples = density_g_triples(session)
        record = rho_tool(
            session_id=session_id,
            symmetry_ops=ops_handle,
            rho_g=state["pair"],
            write_back=True,
        )
        assert "error" not in record, record.get("error")
        slot = np.asarray(resolve_array(record["handles"]["rho_g_sym"], session_id))
        moment_slot = np.asarray(resolve_array(record["handles"]["rho_m_sym"], session_id))
        assert slot.shape == (state["npt"], 2)
        reference_total = calc_symmetrized_rho_g(
            state["total"], ops, triples, state["grid_shape"]
        )
        reference_moment = calc_symmetrized_magnetization_g(
            state["moment"], ops, triples, state["grid_shape"]
        )
        assert np.array_equal(slot[:, 0], reference_total)
        assert np.array_equal(slot[:, 1], reference_moment), (
            "m 通道与 calc_symmetrized_magnetization_g 不逐位（逐通道 character 修复失效）"
        )
        assert np.array_equal(moment_slot, reference_moment)
        diagnostics = record["diagnostics"]
        assert diagnostics["characters"] == ["total", "magnetization"]
        assert diagnostics["channels"] == 2
        assert diagnostics["grey_group"] is False
        assert str(diagnostics["write_back"]).startswith("resident rho_g ← channel 0 (total)")
        assert "rho_m_sym" in str(diagnostics["write_back"])
        assert int(diagnostics["written_elements"]) == state["npt"]
        # total 写驻留 rho_g（布局桥逐位）；m 通道不进驻留
        rows = np.asarray(density_g_rows(session), dtype=np.int64)
        assert np.array_equal(np.asarray(session.rho_g()), gather_rows(reference_total, rows))
        # 幂等（带符号群平均是投影）：对已对称的 (total,m) 再对称化 max|Δ| ≈ 0
        again = rho_tool(
            session_id=session_id,
            symmetry_ops=ops_handle,
            rho_g=slot,
            write_back=False,
        )
        assert "error" not in again, again.get("error")
        scale = float(np.abs(slot).max())
        assert float(again["diagnostics"]["max_delta_rho_g"]) <= 1e-12 * scale
        # m 通道 G=0 在 AFM 磁群（24 θ=1 / 24 θ=0）下被压到 0（净磁矩为 0）。
        zero = int(np.flatnonzero(np.all(triples == 0, axis=1))[0])
        assert abs(slot[zero, 1]) <= 1e-12 * float(np.abs(slot[:, 1]).max())
        actions = [entry["action"] for entry in record["affordances"]]
        assert actions[0] == "calc_symmetry_ops"
        assert "nspin=2" in str(diagnostics["nspin2_seed_hint"])
    finally:
        close_session(session_id)


def test_symmetrize_rho_g_grey_group_m_zero() -> None:
    """非磁容器（灰群紧凑编码，Θ 全 True）：m 通道投影逐位零，total 通道逐位 == rho_g 原语。"""
    state = _reference_state(seed=7)
    session_id, session = _open_diamond_session()
    try:
        ops_handle = _ops_handle()
        ops = _narrow(ops_handle)
        triples = density_g_triples(session)
        record = rho_tool(
            session_id=session_id,
            symmetry_ops=ops_handle,
            rho_g=state["pair"],
            write_back=False,
        )
        assert "error" not in record, record.get("error")
        slot = np.asarray(resolve_array(record["handles"]["rho_g_sym"], session_id))
        assert np.all(slot[:, 1] == 0.0), "灰群 ⇒ m 通道不变子空间只有 0（m_sym ≡ 0）"
        reference_total = calc_symmetrized_rho_g(
            state["total"], ops, triples, state["grid_shape"]
        )
        assert np.array_equal(slot[:, 0], reference_total)
        diagnostics = record["diagnostics"]
        assert diagnostics["grey_group"] is True
        assert diagnostics["moment_max_abs_after"] == 0.0
        assert diagnostics["moment_after"] == 0.0
        assert np.array_equal(
            np.asarray(resolve_array(record["handles"]["rho_m_sym"], session_id)),
            np.zeros(state["npt"], dtype=np.complex128),
        )
        assert "灰群" in record["format"]["grey_group_m_zero"]
    finally:
        close_session(session_id)


def test_symmetrize_rho_g_rejects_non_A_basis_and_missing_time_reversal() -> None:
    """非 A 基通道数 / 缺 time_reversal 的磁化通道显式报错（不静默按全标量处理）。"""
    state = _reference_state(seed=9)
    session_id, session = _open_diamond_session()
    try:
        ops_handle = _ops_handle()
        wrong = rho_tool(
            session_id=session_id,
            symmetry_ops=ops_handle,
            rho_g=np.zeros((state["npt"], 3), dtype=np.complex128),
            write_back=False,
        )
        assert wrong["error"]["code"] == "bad_argument"
        assert "(ρ_total, m)" in wrong["error"]["message"]
        assert wrong["data"] is None
        # 手搓 ops 缺 time_reversal ⇒ m 通道无法取 (−1)^θ：显式报错（不补默认）
        artifact = _ops_handle()
        ops = _narrow(artifact)
        scalar_only = {"rotations": ops["rotations"], "translations": ops["translations"]}
        missing_theta = rho_tool(
            session_id=session_id,
            symmetry_ops=scalar_only,
            rho_g=state["pair"],
            write_back=False,
        )
        assert missing_theta["error"]["code"] == "primitive_error"
        assert "time_reversal" in missing_theta["error"]["message"]
        missing_ops = rho_tool(session_id=session_id, rho_g=state["pair"])
        assert missing_ops["error"]["code"] == "bad_argument"
        assert "symmetry_ops" in missing_ops["error"]["message"]
    finally:
        close_session(session_id)


# --------------------------------------------------------------------- D5 力投影 tool


def test_symmetrize_forces_projection_residual_and_handles() -> None:
    """理想位假力投影后 < 1e-9 eV/Å；幂等/总力守恒；write_back 分流与句柄往返逐位。"""
    session_id, session = _open_diamond_session()
    try:
        ops_handle = _ops_handle()
        ops = _narrow(ops_handle)
        lattice = np.asarray(session.lattice(), dtype=np.float64).reshape(3, 3)
        positions = np.asarray(session.positions(), dtype=np.float64)
        record = forces_tool(
            session_id=session_id,
            symmetry_ops=ops_handle,
            forces=IDEAL_ARTIFACT_FORCES.tolist(),
        )
        assert "error" not in record, record.get("error")
        projected = np.asarray(record["data"]["forces"], dtype=np.float64)
        assert projected.shape == (2, 3)
        assert np.abs(projected).max() * HA_BOHR_TO_EV_ANGSTROM < 1e-9, (
            "力投影后理想位残力必须 < 1e-9 eV/Å（ir-k 假力消除）"
        )
        reference = forces_primitive(IDEAL_ARTIFACT_FORCES, lattice, positions, ops)
        assert np.array_equal(projected, reference)
        assert np.abs(projected.sum(axis=0)).max() < 1e-14, "总力守恒"
        diagnostics = record["diagnostics"]
        assert diagnostics["n_operations"] == 48
        assert diagnostics["natom"] == 2
        assert diagnostics["symprec"] == pytest.approx(1e-5)
        assert diagnostics["tol"] == pytest.approx(1e-4)
        assert diagnostics["max_abs_out"] * HA_BOHR_TO_EV_ANGSTROM < 1e-9
        assert diagnostics["max_abs_delta"] == pytest.approx(
            float(np.abs(IDEAL_ARTIFACT_FORCES).max())
        )
        assert str(diagnostics["write_back"]).startswith("caller-owned 槽 forces_sym")
        handle = str(record["handles"]["forces_sym"])
        assert handle.startswith(f"buf://session/{session_id}/forces_sym")
        assert np.array_equal(
            np.asarray(resolve_array(handle, session_id), dtype=np.float64), projected
        )
        fmt = record["format"]
        assert "(★★)" in fmt["formula"] and "M_g^T" in fmt["formula"]
        assert "nspin=2" in fmt["spin"] and "θ 不进 (★★)" in fmt["spin"]
        assert "非逐位" in fmt["ir_k_trajectory_note"]
        actions = [entry["action"] for entry in record["affordances"]]
        assert actions == ["validate_forces_fd", "calc_stress", "inspect_field"]

        # 幂等 + write_back=False（不落槽、data 逐位同值）+ 会话槽句柄入参
        again = forces_tool(
            session_id=session_id, symmetry_ops=ops_handle, forces=projected.tolist(),
            write_back=False,
        )
        assert "error" not in again, again.get("error")
        assert np.allclose(
            np.asarray(again["data"]["forces"]), projected, rtol=0.0, atol=1e-14
        ), "力投影是投影算子（P²=P）：幂等只差舍入"
        assert "forces_sym" not in again["handles"]
        assert again["diagnostics"]["write_back"] == "disabled by caller"
        staged = materialise(session_id, "forces_in", IDEAL_ARTIFACT_FORCES)
        by_handle = forces_tool(
            session_id=session_id, symmetry_ops=ops_handle, forces=staged, write_back=False
        )
        assert np.array_equal(np.asarray(by_handle["data"]["forces"]), projected)
        assert by_handle["diagnostics"]["scf_step"] is None
        stepped = forces_tool(
            session_id=session_id, symmetry_ops=ops_handle, forces=staged, scf_step=3,
            write_back=False,
        )
        assert stepped["diagnostics"]["scf_step"] == 3
    finally:
        close_session(session_id)


def test_symmetrize_forces_magnetic_ops_formula_unchanged() -> None:
    """nspin=2 磁群 ops：公式逐字不变仅 op 集换磁群；θ 不进 (★★) ⇒ 与核空间群结果逐位相同。"""
    session_id, session = _open_diamond_session()
    try:
        nonmagnetic = _ops_handle()
        fm = _ops_handle(magnetization=FM_SEED)
        afm = _ops_handle(magnetization=AFM_SEED)
        plain = forces_tool(
            session_id=session_id, symmetry_ops=nonmagnetic,
            forces=IDEAL_ARTIFACT_FORCES.tolist(), write_back=False,
        )
        for handle, label in ((fm, "FM"), (afm, "AFM")):
            ops = _narrow(handle)
            assert np.array_equal(
                np.asarray(ops["rotations"]), np.asarray(_narrow(nonmagnetic)["rotations"])
            ), f"{label}: 磁群 op 空间部分应等于核空间群"
            record = forces_tool(
                session_id=session_id, symmetry_ops=handle,
                forces=IDEAL_ARTIFACT_FORCES.tolist(), write_back=False,
            )
            assert "error" not in record, record.get("error")
            assert np.array_equal(
                np.asarray(record["data"]["forces"]), np.asarray(plain["data"]["forces"])
            ), f"{label}: θ 不进 (★★) ⇒ 力投影结果应与核空间群 ops 逐位相同"
            assert record["diagnostics"]["n_operations"] == 48
    finally:
        close_session(session_id)


def test_symmetrize_forces_tol_follows_symprec() -> None:
    """``tol = 10·symprec``：symmetry_ops_of 保留 symprec；缺 symprec 时兜底 1e-5。"""
    session_id, session = _open_diamond_session()
    try:
        larger = _ops_handle(symprec=1e-3)
        record = forces_tool(
            session_id=session_id, symmetry_ops=larger,
            forces=IDEAL_ARTIFACT_FORCES.tolist(), write_back=False,
        )
        assert "error" not in record, record.get("error")
        assert record["diagnostics"]["symprec"] == pytest.approx(1e-3)
        assert record["diagnostics"]["tol"] == pytest.approx(1e-2)
        ops = _narrow(_ops_handle())
        inline = {"rotations": ops["rotations"], "translations": ops["translations"]}
        fallback = forces_tool(
            session_id=session_id, symmetry_ops=inline,
            forces=IDEAL_ARTIFACT_FORCES.tolist(), write_back=False,
        )
        assert "error" not in fallback, fallback.get("error")
        assert fallback["diagnostics"]["symprec"] == pytest.approx(1e-5)
        assert fallback["diagnostics"]["tol"] == pytest.approx(1e-4)
    finally:
        close_session(session_id)


def test_symmetrize_forces_error_paths() -> None:
    """缺 ops / 缺 forces / 形状不符 / 几何与 ops 不一致 ⇒ 显式错误 metadata。"""
    session_id, session = _open_diamond_session()
    try:
        ops_handle = _ops_handle()
        missing_ops = forces_tool(
            session_id=session_id, forces=IDEAL_ARTIFACT_FORCES.tolist()
        )
        assert missing_ops["error"]["code"] == "bad_argument"
        assert "symmetry_ops" in missing_ops["error"]["message"]
        missing_forces = forces_tool(session_id=session_id, symmetry_ops=ops_handle)
        assert missing_forces["error"]["code"] == "bad_argument"
        assert "forces" in missing_forces["error"]["message"]
        wrong_shape = forces_tool(
            session_id=session_id, symmetry_ops=ops_handle, forces=[[0.1, 0.2]]
        )
        assert wrong_shape["error"]["code"] == "primitive_error"
        assert "forces" in wrong_shape["error"]["message"]
        # 几何与 ops 不一致（原子跑了 0.3 Bohr，ops 仍来自理想位）⇒ primitive 报错不静默挑最近
        shifted = np.asarray(POSITIONS, dtype=np.float64).copy()
        shifted[1, 2] += 0.3
        session.push_positions(shifted)
        broken = forces_tool(
            session_id=session_id, symmetry_ops=ops_handle,
            forces=IDEAL_ARTIFACT_FORCES.tolist(),
        )
        assert broken["error"]["code"] == "primitive_error"
        assert "atom set" in broken["error"]["message"]
        # 驻留 rho_g 句柄当 forces 入参 ⇒ 明确拒绝（布局行序不是 caller-owned 数组）
        resident = forces_tool(
            session_id=session_id,
            symmetry_ops=ops_handle,
            forces=f"buf://session/{session_id}/rho_g",
        )
        assert resident["error"]["code"] == "bad_argument"
        assert "caller-owned" in resident["error"]["message"]
    finally:
        close_session(session_id)


# --------------------------------------------------------------------- affordance + 注册面


def test_symmetrize_forces_affordance_and_tool_surface() -> None:
    """``forces`` affordance 明示「力投影必需」；``symmetrize_forces`` 注册在 scf 组（计数 73）。"""
    assert "symmetrize_forces" in TOOL_NAMES
    assert TOOL_COUNT == 73
    assert _SPEC["symmetrize_forces"][3] == "scf"
    assert _SPEC["symmetrize_forces"][2] == (
        "validate_forces_fd",
        "calc_stress",
        "inspect_field",
    )
    assert _tools_kernel._NEXT["forces"][0] == "symmetrize_forces"
    assert "symmetrize_forces" in _SPEC["forces"][2]
    assert "力投影必需" in AFFORDANCES["symmetrize_forces"]
    assert "symmetrize_forces" in AFFORDANCES["forces"]
    assert "力投影必需" in AFFORDANCES["forces"]
    assert "nspin=2" in AFFORDANCES["symmetrize_rho_g"]

    async def scenario() -> tuple[dict, list[str]]:
        async with Client(build_server()) as client:
            listing = await client.list_tools()
            descriptions = {tool.name: tool.description or "" for tool in listing}
            schemas = {
                tool.name: list((tool.input_schema or {}).get("properties", {}))
                for tool in listing
            }
            return descriptions, schemas.get("symmetrize_forces", [])

    descriptions, schema = asyncio.run(scenario())
    assert "symmetrize_forces" in descriptions
    text = descriptions["symmetrize_forces"]
    assert "Hellmann-Feynman" in text and "力" in text and "可供性" in text
    assert "symmetrize_forces" in descriptions["forces"]
    assert "力投影必需" in descriptions["forces"]
    assert schema == ["session_id", "symmetry_ops", "forces", "scf_step", "write_back"]
