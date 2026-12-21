"""M3b 验收门：数据平面（push∘fetch 恒等 P1/2/4）与 fetch/push 的内部 plumbing 纪律。

对应卡面两条门：

- 「push∘fetch 恒等 **P2/4**」：18 个写点（M3c 冻结写契约面 + wave-8/19d 的
  ``push_rho_g`` + 25e-1b pwproj 径向三场）逐个推入确定性 ramp 再取回，要求**逐位相等**
  （cover 四种归并口径 + 逆置换）。
- 「fetch/push 非公开 affordance（grep 无暴露）；快照 stale-after-mutation 重取纪律」：公开面
  （facade / ``MpiSession`` / ``adm.session.__all__``）不得出现 fetch/pull 入口；``FETCH_FIELD`` /
  ``PUSH_FIELD`` 的引用只准落在 ``_mpi`` 数据平面 plumbing 与 ``rpc`` 编解码注册表；访问器每次
  调用都重新取数（无场数据缓存），客户端改写不回流，驻留场被原语写入后仍存活的快照就地刷新
  （复现 threads 视图的别名可见性）。
"""

from __future__ import annotations

import gc

import numpy as np
import pytest

from mpi_scf_cases import (
    ALL_RANKS,
    PP_PATH,
    assert_bitwise,
    PUSH_CASES,
    REPO_ROOT,
    SI_ANGULAR,
    SI_CUTOFF_RHO,
    SI_EXPANSION,
    SI_NBAND,
    SI_OCCUPATION,
    mpi_session,
    pattern_like,
    prepare_si_session,
    read_upf,
    si_setup_args,
)

from adm.session import Session
from adm.session._mpi.session import MpiSession


# ---- gate 3：push∘fetch 恒等 ---------------------------------------------------------------


@pytest.mark.parametrize("ranks", ALL_RANKS)
def test_push_fetch_identity_all_write_points(ranks: int) -> None:
    """18 个写点逐个 ramp 推入 → 取回逐位相等（P=1 归并退化为恒等，P>1 走逆置换再归并）。"""
    with mpi_session(ranks) as session:
        prepare_si_session(session)
        for name, (pusher, accessor) in PUSH_CASES.items():
            current = np.asarray(accessor(session))
            pattern = pattern_like(current, salt=len(name))
            returned = np.asarray(pusher(session, pattern))
            assert_bitwise(f"{name} 返回值", returned, pattern)
            assert_bitwise(f"{name} push∘fetch", accessor(session), pattern)


@pytest.mark.parametrize("ranks", ALL_RANKS)
def test_push_is_idempotent_and_fft_round_trip_closes(ranks: int) -> None:
    """同一 ramp 连推两次结果不变（写点无隐藏状态）；实空间↔倒空间往返闭合到原值。"""
    with mpi_session(ranks) as session:
        prepare_si_session(session)
        pattern = pattern_like(session.vh_g(), salt=7)
        session.push_vh_g(pattern)
        first = np.asarray(session.vh_g()).copy()
        session.push_vh_g(pattern)
        assert_bitwise("vh_g 二次推送", session.vh_g(), first)
        slab = pattern.reshape(-1).astype(np.complex128)
        session.push_rho_complex(slab)
        session.grid_to_g(None, None)
        session.g_to_grid(None, None)
        round_trip = np.asarray(session.rho_complex())
        assert round_trip.shape == slab.shape
        assert np.max(np.abs(round_trip - slab)) < 1e-12


# ---- gate 6：快照重取纪律 ------------------------------------------------------------------


def test_accessors_refetch_and_client_copy_does_not_leak() -> None:
    """每次访问都重新取（不同对象、值相同）；客户端改写快照不回流 server。"""
    with mpi_session(2) as session:
        prepare_si_session(session)
        first, second = session.rho_grid(), session.rho_grid()
        assert first is not second
        assert_bitwise("重复 fetch", second, first)
        baseline = np.asarray(first).copy()
        first[:] = 0.0
        assert_bitwise("客户端改写后重取", session.rho_grid(), baseline)


def test_client_snapshots_remain_writable_and_write_points_recorded() -> None:
    """C5：MPI 快照是 caller-owned 副本（可写保留）；vloc_g/positions 写点记录仍生效。"""
    from adm.session._vloc_lr import complex_fingerprint  # noqa: PLC0415

    with mpi_session(1) as session:
        prepare_si_session(session)
        snapshot = session.rho_grid()
        assert snapshot.flags.writeable is True
        baseline = np.asarray(snapshot).copy()
        snapshot[:] = 0.0
        assert_bitwise("快照改写不回流 server", session.rho_grid(), baseline)

        impl = getattr(session, "_impl", session)
        pattern = pattern_like(session.vloc_g(), salt=11)
        session.push_vloc_g(pattern)
        assert impl._vloc_g_fingerprint == complex_fingerprint(session.vloc_g())

        moved = pattern_like(session.positions(), salt=12)
        session.push_positions(moved)
        assert np.array_equal(
            impl._positions_snapshot, np.asarray(session.positions(), dtype=np.float64).reshape(-1)
        )
        assert impl._positions_snapshot.size == 3 * int(session.forces_natom)


def test_snapshot_refresh_after_primitive_write() -> None:
    """驻留场被原语写入后，仍存活的旧快照就地刷新（threads 视图别名可见性）。"""
    with mpi_session(2) as session:
        prepare_si_session(session)
        stale = session.rho_g()  # 活快照：后续每次原语写入都会被就地刷新
        npt = int(session.ng_local_density)
        session.push_rho_complex(np.zeros(npt, dtype=np.complex128))
        session.grid_to_g(None, None)
        zeros = np.asarray(session.rho_g()).copy()  # 留副本：活快照会被下一步改写
        assert_bitwise("全零 FFT", zeros, np.zeros(npt, dtype=np.complex128))
        assert_bitwise("零值后旧快照刷新", stale, zeros)
        pattern = pattern_like(zeros, salt=3)
        session.push_rho_complex(pattern)
        session.grid_to_g(None, None)
        fresh = np.asarray(session.rho_g()).copy()
        assert not np.array_equal(fresh, zeros)
        assert_bitwise("非零后旧快照刷新", stale, fresh)


def test_snapshot_refresh_after_hot_kernel() -> None:
    """``hpsi`` 写入 ``hpsi_apply`` 后旧快照跟着新驻留值走（先改 wfc 使新值确实不同）。"""
    with mpi_session(1) as session:
        prepare_si_session(session)
        stale = session.hpsi_apply(0)
        before = np.asarray(stale).copy()
        session.push_wfc(0, pattern_like(session.wfc(0), salt=5))
        session.hpsi(0)
        after = np.asarray(session.hpsi_apply(0))
        assert not np.array_equal(after, before)
        assert_bitwise("hpsi_apply 快照刷新", stale, after)


def test_scalar_accessors_follow_lifecycle() -> None:
    """标量访问器是 ``FETCH_METADATA`` 缓存：prepare 后取新就绪位，clean 后入口即拒。"""
    pseudopotential = read_upf(PP_PATH)
    mesh_size = int(np.asarray(pseudopotential["mesh"]["r"]).size)
    presence = np.array([1 if pseudopotential["nlcc"] is not None else 0], dtype=np.uint8)
    with mpi_session(1) as session:
        cell, cutoff, k_cart = si_setup_args()
        session.setup(np.asarray(cell).ravel(), cutoff, k_cart)
        assert session.setup_done is True and session.nband == 0 and session.kb_rank == 0
        session.allocate_eigensolve(4, 2)
        session.allocate_kb(SI_ANGULAR, 2)
        assert session.nband == 4 and session.eigensolve_ready is True
        # KB 列秩不在 15 字段里 ⇒ 客户端由 allocate_kb 入参导出（natom·Σ_l channel_l·(2l+1)）。
        assert session.kb_rank == 2 * (1 + 3) == int(session.kb_p(0).shape[1])
        session.allocate_forces(
            2, [SI_ANGULAR], [mesh_size], presence, np.zeros(2, dtype=np.int32), SI_CUTOFF_RHO
        )
        assert session.forces_natom == 2 and session.forces_nspecies == 1
        assert session.forces_cutoff_rho_hartree == pytest.approx(SI_CUTOFF_RHO)
        session.clean()
        assert session.closed is True
        with pytest.raises(RuntimeError, match="clean"):
            session.rho_grid()


# ---- gate 6：fetch/push 不是公开编排 affordance --------------------------------------------

#: 允许引用 ``FETCH_FIELD`` / ``PUSH_FIELD`` 的模块：``rpc`` 编解码注册表 + ``_mpi`` 数据平面
#: plumbing（``fields`` 收发、``metadata`` 标量快照、``session`` 内部读写原语）。放宽这份白名单
#: 等于把 fetch/push 升格为公开 affordance（ADR-0041 D7 明确禁止），须先回到卡面裁决。
_PLUMBING_FILES = {
    "adm/rpc/ops.py",
    "adm/session/_mpi/fields.py",
    "adm/session/_mpi/metadata.py",
    "adm/session/_mpi/session.py",
    # wave-18/B1：mask 径向表下行复用通用数据平面（OP_PUSH_FIELD + FIELD_MASK_RADIAL；
    # 无独立 push op）。`mask.py` 是 `_mpi` 内部 plumbing，不是公开编排 affordance。
    "adm/session/_mpi/mask.py",
}
_PLUMBING_TOKENS = (
    "OP_FETCH_FIELD",
    "OP_PUSH_FIELD",
    "fetch_segments",
    "push_segments",
    "fetch_metadata",
)


def test_fetch_push_not_public_affordance() -> None:
    """公开面（facade / MpiSession / adm.session.__all__）没有任何 fetch/pull 入口。"""
    public = {name for name in dir(Session) if not name.startswith("_")}
    mpi_public = {name for name in dir(MpiSession) if not name.startswith("_")}
    leaked = [name for name in public | mpi_public if "fetch" in name.lower() or "pull" in name.lower()]
    assert leaked == []
    import adm.session as session_package

    assert not [name for name in session_package.__all__ if "fetch" in name.lower()]


def test_fetch_push_sources_confined_to_plumbing() -> None:
    """源码级（grep）：这两个 op 与归并收发只出现在 ``_mpi`` plumbing + ``rpc`` 注册表里。"""
    offenders = []
    for path in sorted((REPO_ROOT / "python" / "adm").rglob("*.py")):
        relative = path.relative_to(REPO_ROOT / "python").as_posix()
        text = path.read_text(encoding="utf-8")
        if relative not in _PLUMBING_FILES and any(token in text for token in _PLUMBING_TOKENS):
            offenders.append(relative)
    assert offenders == []
    assert all((REPO_ROOT / "python" / item).is_file() for item in _PLUMBING_FILES)


# ---- 26b：MCP 大结果说明免 FETCH（真 MPI P=2；客户端 FETCH 计数≠rank 间通信）----------


def _fetch_field_calls(session: object) -> int:
    """客户端 ``FETCH_FIELD`` RPC 累计次数（仅客户端计数，不是 rank↔rank 通信量）。"""
    record = session._impl._rpc_meter["by_op"].get("fetch_field")
    return 0 if record is None else int(record["calls"])


def test_mpi_mcp_large_results_skip_explanation_fetch_but_keep_live_refresh() -> None:
    """真 MPI P=2：密度/总势 9261 点说明零 FETCH；活快照刷新保留；小 Hψ 1132 仍内联一次 FETCH。"""
    from adm.mcp import default_registry  # noqa: PLC0415
    from adm.mcp._tools_kernel import hpsi, potential_grid, rho_from_wfc  # noqa: PLC0415

    table = default_registry()
    session_id = None
    try:
        with mpi_session(2) as session:
            prepare_si_session(session)
            session.potential_grid()
            session_id = table.adopt(session)
            npt = int(session.ngrid_x) * int(session.ngrid_y) * int(session.ngrid_z)
            assert npt == 9261 and int(session.n_ranks) == 2
            baseline = _fetch_field_calls(session)
            rho = rho_from_wfc(session_id, ik=0, occupation=SI_OCCUPATION.tolist())
            assert "error" not in rho and rho["data"] is None
            assert rho["format"]["shape"] == [npt]
            assert _fetch_field_calls(session) - baseline == 0, "大密度说明不得 FETCH"
            before_potential = _fetch_field_calls(session)
            potential = potential_grid(session_id)
            assert "error" not in potential and potential["data"] is None
            assert potential["format"]["shape"] == [npt]
            assert _fetch_field_calls(session) - before_potential == 0, "总势说明不得 FETCH"
            alive = session.rho_grid()
            before_live = _fetch_field_calls(session)
            live = rho_from_wfc(session_id, ik=0, occupation=SI_OCCUPATION.tolist())
            assert "error" not in live
            assert _fetch_field_calls(session) - before_live == 1, "只允许活快照刷新一次 FETCH"
            fresh = np.asarray(session.rho_grid()).copy()
            assert np.array_equal(alive, fresh)
            del alive, fresh
            gc.collect()
            before_hpsi = _fetch_field_calls(session)
            small = hpsi(session_id, ik=0)
            assert "error" not in small and small["data"] is not None
            shape = [int(SI_NBAND), int(session.wave_count(0))]
            assert shape == [4, 283] and int(np.prod(shape)) == 1132
            assert small["format"]["shape"] == shape
            assert _fetch_field_calls(session) - before_hpsi == 1, "小 Hψ 内联需一次 FETCH"
            # 网格说明只取标量：重新 allocate 使布局缓存失效后，网格 tool 仍不触发布局。
            session.allocate_rho()
            session.allocate_potential()
            assert session._impl._layout_cache is None
            before_grid = _fetch_field_calls(session)
            rho_after = rho_from_wfc(session_id, ik=0, occupation=SI_OCCUPATION.tolist())
            assert "error" not in rho_after and rho_after["data"] is None
            assert _fetch_field_calls(session) - before_grid == 0
            assert session._impl._layout_cache is None, "网格说明不得触发布局重建"
            before_potential_after = _fetch_field_calls(session)
            potential_after = potential_grid(session_id)
            assert "error" not in potential_after and potential_after["data"] is None
            assert _fetch_field_calls(session) - before_potential_after == 0
            assert session._impl._layout_cache is None
    finally:
        if session_id is not None and table.find(session_id) is not None:
            table.close(session_id)


def test_mpi_large_wfc_hpsi_skip_explanation_fetch_and_layout_rebuilds() -> None:
    """真 MPI P=2：大 WFC/Hψ(16,283)=4528 说明零 FETCH/零 public map；布局冷建一次、重备料重建。"""
    from unittest.mock import patch  # noqa: PLC0415

    from adm.mcp import default_registry  # noqa: PLC0415
    from adm.mcp._tools_kernel import accept_wfc, hpsi  # noqa: PLC0415
    from adm.session._mpi.layout import Layout  # noqa: PLC0415

    table = default_registry()
    session_id = None
    try:
        with mpi_session(2) as session:
            prepare_si_session(session)
            session.potential_grid()
            session.allocate_eigensolve(16, SI_EXPANSION)
            assert session._impl._layout_cache is None
            session_id = table.adopt(session)
            baseline = _fetch_field_calls(session)
            with patch.object(Layout, "map_wave", wraps=Layout.map_wave) as public_map:
                record = hpsi(session_id, ik=0)
            assert public_map.call_count == 0, "说明路径不得构造 public map"
            assert "error" not in record and record["data"] is None
            ng = int(session.wave_count(0))
            assert 16 * ng == 4528 and 16 * ng > 4096
            assert record["format"]["shape"] == [16, ng]
            assert _fetch_field_calls(session) - baseline == 0, "大 Hψ 说明不得 FETCH"
            first_layout = session._impl._layout_cache
            assert first_layout is not None
            before_steady = _fetch_field_calls(session)
            with patch.object(Layout, "map_wave", wraps=Layout.map_wave) as public_map:
                steady = hpsi(session_id, ik=0)
            assert public_map.call_count == 0
            assert "error" not in steady and steady["data"] is None
            assert _fetch_field_calls(session) - before_steady == 0
            assert session._impl._layout_cache is first_layout
            before_accept = _fetch_field_calls(session)
            with patch.object(Layout, "map_wave", wraps=Layout.map_wave) as public_map:
                accepted = accept_wfc(session_id, ik=0)
            assert public_map.call_count == 0
            assert "error" not in accepted and accepted["data"] is None
            assert accepted["format"]["shape"] == [16, ng]
            assert _fetch_field_calls(session) - before_accept == 0, "大 WFC 说明不得 FETCH"
            session.allocate_eigensolve(16, SI_EXPANSION)
            assert session._impl._layout_cache is None
            before_reprep = _fetch_field_calls(session)
            with patch.object(Layout, "map_wave", wraps=Layout.map_wave) as public_map:
                rebuilt = hpsi(session_id, ik=0)
            assert public_map.call_count == 0
            assert "error" not in rebuilt and rebuilt["data"] is None
            assert _fetch_field_calls(session) - before_reprep == 0
            new_layout = session._impl._layout_cache
            assert new_layout is not None and new_layout is not first_layout
    finally:
        if session_id is not None and table.find(session_id) is not None:
            table.close(session_id)
