"""SI-3 D11-a/D11-b：产品面 ``symmetrize_rho_g`` / ``symmetrize_forces`` 三轨数值门。

**被测（ADR-0081 D11-a/b；原语三轨同形 ADR-0042 A1）**

对**同一非立方几何**（沿 z 拉伸 1.2 的四方 Si 金刚石 ⇒ padded FFT 网格 25×25×21，空间群
I4_1/amd 16 op；AFM 种子 [0.5,−0.5] ⇒ 磁群 141.558，16 op / 8 θ=1）与**同一输入**，在
``threads``（基准）、``mpi-{1,2,4}``（真 mpirun，server 侧计算子进程）、``gpu``（cupy 驻留）
三种 backend 会话上走同一串**产品面** tool（``adm.mcp._tools_symmetry`` 直接调用）：

1. 布局桥 ``density_g_triples``（驻留 ``rho_g`` 行序 → C-order）：逐位等于
   ``enumerate_planewaves`` 的 C-order ``integer_triples``（非立方网格 + rank 切分下禁假设行序）；
   驻留 ``rho_g`` 读→群平均→写回驻留的往返三轨一致。
2. ``symmetrize_rho_g`` nspin=1 标量路（character ``total``，signs=+1）。
3. ``symmetrize_rho_g`` nspin=2 A 基 ``(ρ_total, m)``：channel 0 total（+1）／channel 1 m
   （(−1)^θ）——逐通道 character 生效（m 通道须与「误按 total 对称化」不同）。
4. ``symmetrize_rho_g`` 灰群容器（非磁，Θ 全 True）：m 通道逐位全 0（``m_sym ≡ 0``）。
5. ``symmetrize_forces``（磁群 op 集）：理想位假力投影后残力 < 1e-9 eV/Å 三轨。

**期望值来源（不是实现自证）**：每个轨道对 **threads 轨同一产品面调用的输出**按 house norm
容差对照（``atol=ORACLE_TOL=1e-8``、``rtol=ORACLE_RTOL=1e-6``；**非逐位**）；布局桥的 C-order
权威是 ``enumerate_planewaves`` 的整数三元组（离散索引表，按逐位比较）。MPI/GPU 不可用时显式
skip（缺二进制 / 缺 mpirun / 缺 cupy），绝不假装通过。

运行（abk-py 覆盖 threads＋MPI；abk-gpu 覆盖 GPU 真轨）：

    python -m pytest tests/python/test_mcp/test_mcp_server_symmetry_three_track.py -q
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np  # noqa: I001  （必须先于 adm；见 mcp_cases 模块 docstring）

REPO_ROOT = Path(__file__).resolve().parents[3]
for _extra in (
    REPO_ROOT / "python",
    REPO_ROOT / "tests" / "python",
    REPO_ROOT / "tests" / "python" / "test_session",
    REPO_ROOT / "tests" / "python" / "test_gpu_session",
    REPO_ROOT / "tests" / "python" / "test_mpi_session",
    REPO_ROOT / "tests" / "python" / "test_mcp",
):
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

import pytest  # noqa: E402

pytest.importorskip("spglib", reason="对称性探测/群平均需要 spglib（可选依赖，缺包显式跳过）")

from symmetry_track_cases import (  # noqa: E402
    HA_BOHR_TO_EV_ANGSTROM,
    OTHER_TRACKS,
    TETRA_GRID_SHAPE,
    band_limited_fields,
    close_all_tracks,
    collect_numeric_gate,
    reset_books,
)
from test_session.test_reference.conftest import assert_close  # noqa: E402


def _assert_track_close(mine: object, oracle: object, *, label: str) -> None:
    """house norm 对照（``assert_close``）；复数拆实/虚两部分判（不把虚部静默丢掉）。"""
    left = np.asarray(mine)
    right = np.asarray(oracle)
    if np.iscomplexobj(left) or np.iscomplexobj(right):
        assert_close(np.real(left), np.real(right), label=f"{label} [real]")
        assert_close(np.imag(left), np.imag(right), label=f"{label} [imag]")
        return
    assert_close(left, right, label=label)


@pytest.fixture(autouse=True)
def _release_state():
    """每用例起止清 prep 缓存/槽表并收掉会话（防跨用例串味）。"""
    reset_books()
    yield
    close_all_tracks()
    reset_books()


@pytest.fixture(scope="module")
def threads_gate() -> dict:
    """threads 轨参照（同一非立方几何、同一产品面调用序列的输出）。

    非立方网格（25×25×21，至少两轴不等）是布局桥「禁假设行序」的判别条件。
    """
    state = band_limited_fields()
    assert tuple(state["grid_shape"]) == TETRA_GRID_SHAPE
    assert len(set(TETRA_GRID_SHAPE)) == 2, "非立方 padded FFT 网格是布局桥的判别条件"
    return collect_numeric_gate("threads")


@pytest.mark.parametrize("track", OTHER_TRACKS)
def test_layout_bridge_and_resident_round_trip(track: str, threads_gate: dict) -> None:
    """非立方网格/rank 切分下布局桥（行序→C-order）三轨正确；驻留 ``rho_g`` 读→写回往返。"""
    mine = collect_numeric_gate(track)
    authority = np.asarray(band_limited_fields()["pws"]["integer_triples"], dtype=np.int64)
    assert mine["grid_shape"] == threads_gate["grid_shape"] == TETRA_GRID_SHAPE
    assert np.unique(mine["rows"]).size == mine["npt"], "行序表须是全网格 C-order 的置换"
    assert np.array_equal(mine["triples"], authority), "布局桥三元组须等于 C-order 权威表"
    assert np.array_equal(mine["triples"], threads_gate["triples"]), "三轨布局桥三元组不一致"
    _assert_track_close(
        mine["resident"], threads_gate["scalar"], label="resident rho_g symmetrized"
    )
    _assert_track_close(
        mine["resident_back"], threads_gate["resident_back"], label="resident write-back"
    )
    _assert_track_close(
        mine["resident_back"], mine["resident_expected_back"], label="row-order round trip"
    )
    diagnostics = mine["resident_record"]["diagnostics"]
    assert str(diagnostics["source"]).startswith("resident rho_g")
    assert str(diagnostics["write_back"]).startswith("resident rho_g")
    assert int(diagnostics["written_elements"]) == mine["npt"]


@pytest.mark.parametrize("track", OTHER_TRACKS)
def test_symmetrize_rho_g_scalar_path_matches_threads(track: str, threads_gate: dict) -> None:
    """nspin=1 标量路 ``(npt,)``：三轨对 threads 容差一致；metadata 明示单通道 total。"""
    mine = collect_numeric_gate(track)
    _assert_track_close(mine["scalar"], threads_gate["scalar"], label=f"{track} scalar ρ_total")
    for measured in (threads_gate, mine):
        diagnostics = measured["scalar_record"]["diagnostics"]
        assert diagnostics["characters"] == ["total"]
        assert diagnostics["channels"] == 1
        assert diagnostics["grey_group"] is True
        assert float(diagnostics["max_delta_rho_g"]) > 0.0, (
            "输入已对称 ⇒ 群平均断言没有区分度（应使用随机带限密度）"
        )


@pytest.mark.parametrize("track", OTHER_TRACKS)
def test_symmetrize_rho_g_magnetic_total_m_pair_matches_threads(
    track: str, threads_gate: dict
) -> None:
    """nspin=2 A 基 ``(ρ_total, m)`` 磁群 ops：三轨容差一致＋逐通道 character 生效。"""
    mine = collect_numeric_gate(track)
    for label, measured in (("threads", threads_gate), (track, mine)):
        diagnostics = measured["magnetic_ops"]["diagnostics"]
        assert diagnostics["magnetic"] is True, label
        assert diagnostics["n_operations"] == 16, label
        assert diagnostics["n_time_reversal"] == 8, label
        assert diagnostics["bns_number"] == "141.558", label
        pair_diagnostics = measured["pair_record"]["diagnostics"]
        assert pair_diagnostics["characters"] == ["total", "magnetization"], label
        assert pair_diagnostics["channels"] == 2, label
        assert pair_diagnostics["grey_group"] is False, label
    _assert_track_close(
        mine["pair"][:, 0], threads_gate["pair"][:, 0], label=f"{track} ρ_total channel"
    )
    _assert_track_close(
        mine["pair"][:, 1], threads_gate["pair"][:, 1], label=f"{track} m channel"
    )
    assert float(np.abs(threads_gate["pair"][:, 1]).max()) > 1e-3, "m 通道须非零才有区分度"
    assert threads_gate["character_sign_gap"] > 1e-6, (
        "m 通道须与「误按 total 对称化 m」不同（(−1)^θ 须生效）"
    )
    _assert_track_close(
        mine["character_sign_gap"],
        threads_gate["character_sign_gap"],
        label="character sign gap",
    )


@pytest.mark.parametrize("track", OTHER_TRACKS)
def test_symmetrize_rho_g_grey_group_m_zero_matches_threads(track: str, threads_gate: dict) -> None:
    """灰群容器（Θ 全 True）：m 通道三轨逐位全 0（``m_sym ≡ 0``）；total 对 threads 一致。"""
    mine = collect_numeric_gate(track)
    for label, measured in (("threads", threads_gate), (track, mine)):
        assert np.all(measured["grey"][:, 1] == 0.0), f"{label}: 灰群 ⇒ m_sym ≡ 0"
        diagnostics = measured["grey_record"]["diagnostics"]
        assert diagnostics["grey_group"] is True, label
        assert diagnostics["moment_max_abs_after"] == 0.0, label
    _assert_track_close(mine["grey"][:, 0], threads_gate["grey"][:, 0], label=f"{track} grey total")


@pytest.mark.parametrize("track", OTHER_TRACKS)
def test_symmetrize_forces_projection_matches_threads(track: str, threads_gate: dict) -> None:
    """磁群 op 集力投影：三轨理想位残力 < 1e-9 eV/Å（投影前非零）；对 threads 容差一致。"""
    mine = collect_numeric_gate(track)
    for label, measured in (("threads", threads_gate), (track, mine)):
        residual = float(np.abs(measured["forces"]).max()) * HA_BOHR_TO_EV_ANGSTROM
        assert residual < 1e-9, f"{label}: 力投影后理想位残力 {residual:.3e} eV/Å 应 < 1e-9"
        assert measured["raw_force_eV"] > 1e-6, f"{label}: 投影前力须非零（否则断言无区分度）"
        diagnostics = measured["forces_record"]["diagnostics"]
        assert diagnostics["n_operations"] == 16, label
        assert diagnostics["tol"] == pytest.approx(1e-4), label
        assert np.array_equal(measured["forces_slot"], measured["forces"]), label
    _assert_track_close(mine["forces"], threads_gate["forces"], label=f"{track} projected forces")
