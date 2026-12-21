"""G2 零拷贝双向：视图别名 / strides / base 链 / Python 写 staging → C++ 消费 / C++ 写 → numpy 读。

零拷贝契约只有在"同一块 C++ 内存被两侧看见"时才有意义，故这里钉三类事实：
①两次取到的 ndarray 共享内存且 strides 精确（`(ng*16, 16)`，`.T` 免费 F 连续）；
②base 链保证 scope 不早于视图释放；③写 staging 后核的结果逐位可解释（不做任何隐式拷贝）。
"""

from __future__ import annotations

import gc
import weakref

import numpy as np

from si_fixtures import (
    SI_ANGULAR,
    SI_EXPANSION,
    SI_NBAND,
    SI_OCCUPATION,
    density_from_wfc,
    density_rows,
    gather_rows,
    make_session,
    scatter_rows,
)

#: 往返/派生量判据的相对项（house norm ``atol + HOUSE_RTOL·|reference|``，卡 B ``assert_close``
#: 同形；复用卡 B ``GOLDEN_RTOL = 1e-10`` 同值，禁重复校准；与 rank 无关，不接 MPI 分档）。
#: A1.7② 实测定档：本机 abk-py 实测 hpsi 对照 dev = 0.0 @ scale 9.75、密度往返 dev = 6.94e-17
#: @ scale 7.02e-2 ⇒ 选定 1e-10，裕度 ≫3×；原绝对底 1e-14 保留作小量地板。
HOUSE_RTOL = 1e-10


def test_repeated_views_alias_same_memory(si_resident) -> None:
    session = si_resident["session"]
    first = session.kinetic(0)
    second = session.kinetic(0)
    assert np.shares_memory(first, second)
    assert first.ctypes.data == second.ctypes.data
    evals = session.evals(0)
    assert evals.ctypes.data == session.evals(0).ctypes.data


def test_wfc_view_strides_and_transpose() -> None:
    session = make_session()
    session.allocate_eigensolve(SI_NBAND, SI_EXPANSION)
    session.allocate_kb(SI_ANGULAR, 2)
    wfc = session.wfc(0)
    bands, waves = wfc.shape
    assert bands == SI_NBAND
    assert wfc.strides == (waves * 16, 16)
    assert wfc.dtype == np.dtype(np.complex128)
    transposed = wfc.T
    assert transposed.flags["F_CONTIGUOUS"]
    assert transposed.shape == (waves, bands)
    assert transposed.strides == (16, waves * 16)


def test_view_dtypes_and_shapes(si_resident) -> None:
    session = si_resident["session"]
    slab = session.rho_grid()
    assert slab.dtype == np.dtype(np.float64)
    assert slab.size == session.nplane_local * session.ngrid_x * session.ngrid_y
    assert session.rho_complex().dtype == np.dtype(np.complex128)
    assert session.rho_g().dtype == np.dtype(np.complex128)
    assert session.evals(0).dtype == np.dtype(np.float64)
    shifted = session.g_shifted(0)
    assert shifted.shape == (session.kinetic(0).size, 3)
    assert session.kb_p(0).shape == (session.kinetic(0).size, session.kb_rank)
    assert session.kb_c_block(0).shape == (session.kb_rank, session.kb_rank)
    assert session.hpsi_apply(0).shape == session.wfc(0).shape
    assert session.wfc_back(0).shape == session.wfc(0).shape


def test_view_base_chain_survives_session_drop() -> None:
    session = make_session()
    view = session.rho_grid()
    owner = weakref.ref(view.base)
    assert owner() is not None
    del session
    gc.collect()
    assert owner() is not None
    assert view.shape == (view.size,)
    assert np.all(view == 0.0)


def test_python_staging_is_consumed_by_cpp_hpsi() -> None:
    session = make_session()
    session.allocate_eigensolve(SI_NBAND, SI_EXPANSION)
    session.allocate_kb(SI_ANGULAR, 2)
    waves = session.kinetic(0).size
    kinetic = 0.5 + 0.01 * np.arange(waves, dtype=np.float64)
    session.push_kinetic(0, kinetic)
    session.push_g_shifted(0, np.zeros((waves, 3), dtype=np.float64))
    session._impl._context.kb_p(0, writeable=True)[:] = 0.0
    session._impl._context.push_kb_c_block(0, np.zeros(session.kb_rank * session.kb_rank))
    # 本测试不 allocate_potential（无公开 push 写 V(r)）⇒ 经 context 内部写句柄把 V(r) 置零。
    session._impl._context.potential_grid_field(writeable=True)[:] = 0.0

    rng = np.random.default_rng(7)
    psi = rng.standard_normal((SI_NBAND, waves)) + 1j * rng.standard_normal((SI_NBAND, waves))
    result = np.zeros_like(psi)
    session.hpsi(0, psi, result)
    assert np.allclose(result, kinetic[None, :] * psi, rtol=HOUSE_RTOL, atol=1e-14)


def test_cpp_density_is_read_back_bitwise(si_resident) -> None:
    session = si_resident["session"]
    session.rho_from_wfc(0, session.wfc(0), SI_OCCUPATION)
    rows = density_rows(session)
    density_grid = gather_rows(session.rho_grid(), rows)
    reference = density_from_wfc(session, 0)
    assert np.allclose(density_grid, reference, rtol=HOUSE_RTOL, atol=1e-14)
    roundtrip = scatter_rows(session.rho_grid(), rows, session.ngrid_x * session.ngrid_y * session.ngrid_z)
    assert np.allclose(roundtrip, reference, rtol=HOUSE_RTOL, atol=1e-14)


def test_accept_wfc_rebinds_views_to_back_buffer() -> None:
    session = make_session()
    session.allocate_eigensolve(SI_NBAND, SI_EXPANSION)
    session.allocate_kb(SI_ANGULAR, 2)
    session.allocate_rho()
    session.allocate_potential()
    session.potential_grid()
    front_before = session.wfc(0)
    back_before = session.wfc_back(0)
    session._impl._context.wfc_back(0, writeable=True)[:] = 3.0 + 1.0j
    session.accept_wfc(0)
    front_after = session.wfc(0)
    assert np.shares_memory(front_after, back_before)
    assert not np.shares_memory(front_after, front_before)
    assert np.all(front_after == 3.0 + 1.0j)
