"""M3b 验收门：布局桥（计数交叉校验 + 规范全序归并 vs threads 视图逐位 + serial map 行序）。

对应卡面三条门：

- 「重算 per-rank 计数 == FETCH_METADATA rank_nplane/wave_ngmax（P2/4，失配 fail-fast）」；
- 「merge(fetch(X)) vs threads 视图 **P=1 逐位**」（slab 直拼 / density G 行序 / wave 球内行
  序三种口径 + replicated）；
- 「P=1 MPI vs threads 全链逐位」中**不含 Davidson 迭代**的那部分：staging 推送、``FETCH_FIELD``
  归并、``grid_to_g``/``g_to_grid``/``rho_from_wfc``/``hpsi`` 核（实测 maxabs == 0，见
  ``mpi_scf_cases`` 模块 docstring 关于 eigensolve 的唯一例外）。

只有 setup / prepare 的会话用于计数与行序门（不跑 SCF，秒级）；归并门另跑一遍生产 staging
（``fill_*`` + ``hpsi``），两轨的客户端输入逐位相同，故任何差异都只可能来自数据平面。
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from mpi_scf_cases import (
    FIELD_ACCESSORS,
    MPI_RANKS,
    SI_OCCUPATION,
    assert_bitwise,
    mpi_session,
    prepare_si_session,
    si_setup_args,
    threads_session,
)


# ---- gate 1：客户端复算计数 == FETCH_METADATA 的逐 rank 计数 ------------------------------


@pytest.mark.parametrize("ranks", MPI_RANKS)
def test_client_counts_crosscheck_metadata(ranks: int) -> None:
    """``Layout.check_counts`` 的正面：复算的 z-slab / 球长 / 本地行数与 server 报告逐项相同。"""
    with mpi_session(ranks) as session:
        cell, cutoff, k_cart = si_setup_args()
        session.setup(np.asarray(cell).ravel(), cutoff, k_cart)
        metadata = session._impl._metadata()
        layout = session._impl._layout()  # 内部已 check_counts；不抛即交叉校验通过
        assert metadata.rank_nplane.size == ranks
        assert metadata.wave_ngmax.size == ranks
        assert layout.nrank == ranks
        assert np.array_equal(metadata.rank_nplane, layout.nplane)
        assert np.array_equal(metadata.wave_ngmax, np.stack(layout.wave_counts).max(axis=0))
        assert int(metadata.nplane_local) == int(layout.nplane[0])
        assert int(metadata.ng_local_density) == int(layout.density_counts[0])
        # 全部 z 层与全部密度行都被划分完（不丢不重）。
        assert int(layout.nplane.sum()) == int(metadata.ngrid_z)
        assert int(layout.density_counts.sum()) == int(metadata.npt)
        # 公开标量访问器走「串行等价量」口径（ADR-0041 D7）。
        assert session.nplane_local == session.ngrid_z
        assert session.ng_local_density == int(metadata.npt)


@pytest.mark.parametrize("ranks", MPI_RANKS)
def test_metadata_count_mismatch_fails_fast(ranks: int) -> None:
    """毒化客户端元数据快照 ⇒ 下次布局访问必须 ValueError（绝不静默按错行序归并）。"""
    with mpi_session(ranks) as session:
        cell, cutoff, k_cart = si_setup_args()
        session.setup(np.asarray(cell).ravel(), cutoff, k_cart)
        original = session._impl._metadata()
        try:
            for field_name, message in (
                ("rank_nplane", "z-slab"),
                ("wave_ngmax", "球长"),
                ("nplane_local", "nplane_local"),
                ("ng_local_density", "ng_local_density"),
            ):
                poisoned = getattr(original, field_name) + 1
                session._impl._metadata_cache = replace(original, **{field_name: poisoned})
                session._impl._layout_cache = None
                with pytest.raises(ValueError, match=message):
                    session.rho_grid()
            # 逐 rank 表项数与连接协商的 rank 数不符（HELLO 之外的第二道防漂移）。
            with pytest.raises(ValueError, match="逐 rank 表项数"):
                replace(original, rank_nplane=original.rank_nplane[:1]).check_rank_count(ranks)
        finally:
            session._impl._invalidate()


def test_segment_length_mismatch_fails_fast() -> None:
    """归并层段长校验：段长与复算不符立即 ValueError（布局桥 / server 驻留段漂移的兜底）。"""
    with mpi_session(2) as session:
        cell, cutoff, k_cart = si_setup_args()
        session.setup(np.asarray(cell).ravel(), cutoff, k_cart)
        layout = session._impl._layout()
        wrong = [np.zeros(int(layout.slab_counts[0]) + 1), np.zeros(int(layout.slab_counts[1]))]
        with pytest.raises(ValueError, match="第 0 段长度"):
            layout.merge_slab(wrong)
        with pytest.raises(ValueError, match="npt"):
            layout.split_slab(np.zeros(int(layout.slab_counts.sum()) + 1))


# ---- gate 2：merge(fetch(X)) 与 threads 视图 P=1 逐位 -------------------------------------


def test_merge_matches_threads_views_bitwise() -> None:
    """同一份客户端 staging 下，四种归并口径的 fetch 快照与 threads 驻留视图逐位相同。"""
    with threads_session() as threads, mpi_session(1) as mpi:
        prepare_si_session(threads)
        prepare_si_session(mpi)
        for name, accessor in FIELD_ACCESSORS.items():
            assert_bitwise(name, np.asarray(accessor(mpi)), np.asarray(accessor(threads)))
        # 核级补充：同一 wfc 下 ``rho_from_wfc`` 的密度跨进程逐位相同（不含 Davidson 迭代）。
        coefficients = np.asarray(threads.wfc(0)).copy()
        mpi.push_wfc(0, coefficients)
        threads.rho_from_wfc(0, None, SI_OCCUPATION)
        mpi.rho_from_wfc(0, None, SI_OCCUPATION)
        assert_bitwise("rho_grid from wfc", mpi.rho_grid(), threads.rho_grid())


@pytest.mark.parametrize("kmesh", [(1, 1, 1), (2, 2, 2)])
def test_serial_map_row_order_matches_threads(kmesh: tuple[int, int, int]) -> None:
    """``map_wave``/``map_density`` 的串行口径行表与 threads 逐项相同（球枚举 + 棒主序×全 z）。"""
    with threads_session() as threads, mpi_session(1) as mpi:
        cell, cutoff, k_cart = si_setup_args(kmesh)
        for session in (threads, mpi):
            session.setup(np.asarray(cell).ravel(), cutoff, k_cart)
        assert int(mpi.nk) == int(threads.nk) == int(k_cart.shape[0])
        for ik in range(int(mpi.nk)):
            expected, actual = threads.map_wave(ik), mpi.map_wave(ik)
            assert int(actual.ngmax) == int(expected.ngmax)
            for attribute in ("g_index_glb", "g_miller_index", "g_index_fft", "g_index_grid"):
                assert_bitwise(f"map_wave({ik}).{attribute}", np.asarray(getattr(actual, attribute)),
                                np.asarray(getattr(expected, attribute)))
        density_expected, density_actual = threads.map_density(), mpi.map_density()
        assert int(density_actual.ngmax) == int(density_expected.ngmax) == int(mpi.ng_local_density)
        for attribute in ("g_index_glb", "g_miller_index", "g_index_fft", "g_index_grid"):
            assert_bitwise(f"map_density().{attribute}", np.asarray(getattr(density_actual, attribute)),
                            np.asarray(getattr(density_expected, attribute)))
        # 密度行序 = 棒主序 × 全 z ⇒ g_index_glb 就是 0..npt-1。
        assert_bitwise("map_density().g_index_glb", np.asarray(density_actual.g_index_glb),
                        np.arange(density_actual.g_index_glb.size, dtype=np.int32))
        assert_bitwise("stick_columns_wave", mpi.stick_columns_wave(), threads.stick_columns_wave())
        assert_bitwise("stick_columns_density", mpi.stick_columns_density(),
                        threads.stick_columns_density())
        assert_bitwise("reciprocal", mpi.reciprocal(), threads.reciprocal())
        assert_bitwise("lattice", mpi.lattice(), threads.lattice())


def test_p1_merge_is_identity_on_index_ramps() -> None:
    """P=1 时四种口径的 归并∘拆分 是恒等（索引 ramp 进、原样出；置换表退化为单位）。"""
    with mpi_session(1) as mpi:
        prepare_si_session(mpi)
        npt = int(mpi.ngrid_x) * int(mpi.ngrid_y) * int(mpi.ngrid_z)
        slab_ramp = np.arange(npt, dtype=np.float64)
        mpi.push_rho_grid(slab_ramp)
        assert_bitwise("rho_grid ramp", mpi.rho_grid(), slab_ramp)
        density_ramp = np.arange(npt, dtype=np.complex128)
        mpi.push_vh_g(density_ramp)
        assert_bitwise("vh_g ramp", mpi.vh_g(), density_ramp)
        ng = int(mpi.map_wave(0).ngmax)
        band_ramp = np.arange(int(mpi.nband) * ng, dtype=np.complex128).reshape(int(mpi.nband), ng)
        mpi.push_wfc(0, band_ramp)
        assert_bitwise("wfc ramp", mpi.wfc(0), band_ramp)
        row_ramp = np.arange(ng, dtype=np.float64)
        mpi.push_kinetic(0, row_ramp)
        assert_bitwise("kinetic ramp", mpi.kinetic(0), row_ramp)
