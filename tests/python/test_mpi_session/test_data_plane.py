"""M3b 验收门：数据平面（push∘fetch 恒等 P1/2/4）与 fetch/push 的内部 plumbing 纪律。

对应卡面两条门：

- 「push∘fetch 恒等 **P2/4**」：23 个 ``push_X`` 写点（M3c 冻结写契约面 + wave-8/19d 的
  ``push_rho_g`` + 25e-1b pwproj 径向三场）逐个推入确定性 ramp 再取回，要求**逐位相等**
  （cover 四种归并口径 + 逆置换）。
- 「fetch/push 非公开 affordance（grep 无暴露）；快照 stale-after-mutation 重取纪律」：公开面
  （facade / ``MpiSession`` / ``adm.session.__all__``）不得出现 fetch/pull 入口；``FETCH_FIELD`` /
  ``PUSH_FIELD`` 的引用只准落在 ``_mpi`` 数据平面 plumbing 与 ``rpc`` 编解码注册表；访问器每次
  调用都重新取数（无场数据缓存），客户端改写不回流，驻留场被原语写入后仍存活的快照就地刷新
  （复现 threads 视图的别名可见性）。
"""

from __future__ import annotations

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
    """23 个写点逐个 ramp 推入 → 取回逐位相等（P=1 归并退化为恒等，P>1 走逆置换再归并）。"""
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
