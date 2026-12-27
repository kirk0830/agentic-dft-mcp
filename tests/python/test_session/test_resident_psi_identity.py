"""wave-23/C6c：H10 驻留 ψ 身份快判（``_resident_wfc_offset`` O(1) 分支，非视图回退保留）。

覆盖卡 §3 硬门：

1. 身份注入四类：驻留连续行切片快判命中（offset==a，与旧扫描一致，``array_equal`` 调用 0 次）；
   非视图（副本 / borrowed / 非连续 / 升维拷贝）回退内容扫描、结果逐位一致；accept 换槽后新驻留
   视图身份正确；invalidate_psinkr 后 ensure_psinkr 按 version 契约重建、快判不误消费陈旧块。
2. 数值等价：快判开/关（``_resident_row_offset`` 置 None 模拟旧扫描路）对同序列 ψ 上盒 / 上球
   结果逐位相同；offset 返回值对所有输入与旧扫描一致。
3. trial≠resident：子空间工作切片快判 miss、回退正确（结果 None 或内容相等时的偏移与旧扫描一致）。
4. 计数法证据（禁计时断言）：快判命中 ``np.array_equal`` 调用 0 次，回退路径调用 >0 次。

导入顺序：``numpy`` 先于 ``adm``。
"""

from __future__ import annotations

import numpy as np

import pytest

import box_vloc_cases as bvc
from adm.io import read_upf
from adm.scf.planewave import fft_g_to_grid
from adm.session import Session, init_box_cache
from adm.session import _expression_box as eb
from adm.session._box_cache import require_box_cache
from adm.session._layout import density_rows, gather_rows, scatter_rows, wave_rows
from adm.session._psinkr import ensure_psinkr, invalidate_psinkr, psinkr_descriptor

pytest.importorskip("adm._core", reason="需要 C++ 扩展 adm._core（cmake --build build-py）")


def _reference_scan(session: object, ik: int, values: np.ndarray) -> int | None:
    """旧 ``_resident_wfc_offset`` 逐行内容扫描（测试侧独立重写，作一致性对照）。"""
    if not bool(getattr(session, "eigensolve_ready", False)):
        return None
    view = np.asarray(session.wfc(int(ik)))
    count = int(values.shape[0])
    if view.ndim != 2 or view.shape[1] != values.shape[1] or count > view.shape[0]:
        return None
    for start in range(int(view.shape[0]) - count + 1):
        if np.array_equal(values, view[start : start + count]):
            return start
    return None


def _counted_offset(session: object, ik: int, values: np.ndarray) -> tuple[int | None, int]:
    """调 ``_resident_wfc_offset`` 并计 ``np.array_equal`` 调用次数（计数法，非计时）。"""
    calls = 0
    original = eb.np.array_equal

    def hook(left: object, right: object) -> bool:
        nonlocal calls
        calls += 1
        return original(left, right)

    eb.np.array_equal = hook
    try:
        result = eb._resident_wfc_offset(session, int(ik), values)
    finally:
        eb.np.array_equal = original
    return result, calls


def _seed_wfc(session: Session, *, seed: int = 1, nband: int = 4) -> np.ndarray:
    ng = int(session.wave_count(0))
    rng = np.random.default_rng(seed)
    values = (rng.normal(size=(nband, ng)) + 1j * rng.normal(size=(nband, ng))).astype(
        np.complex128
    )
    session.push_wfc(0, values)
    return values


def _random_rows(ng: int, nband: int, *, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return (rng.normal(size=(nband, ng)) + 1j * rng.normal(size=(nband, ng))).astype(
        np.complex128
    )


def _assert_psinkr_close_to_numpy(actual: np.ndarray, expected: np.ndarray) -> None:
    """C++ psinkr vs 独立 NumPy oracle：max_abs <= 1e-12、rtol=0（ADR-0069 D2 容差门）。"""
    actual_array = np.asarray(actual, dtype=np.complex128)
    expected_array = np.asarray(expected, dtype=np.complex128)
    max_abs = float(np.max(np.abs(actual_array - expected_array)))
    scale = float(np.max(np.abs(expected_array)))
    rel = max_abs / scale if scale else max_abs
    assert max_abs <= 1e-12, f"psinkr C++ vs NumPy max_abs={max_abs:.3e} rel={rel:.3e}"


@pytest.fixture()
def light_session():
    """轻量 threads 会话（setup + eigensolve 组；wfc / psinkr 可读，不含盒组）。"""
    session = Session()
    session.setup((np.eye(3) * 8.0).ravel(), 2.0, np.zeros((1, 3)))
    session.allocate_eigensolve(4, 2)
    session.allocate_kb(np.array([0], dtype=np.int32), 1)
    try:
        yield session
    finally:
        session.clean()


@pytest.fixture(scope="module")
def box_case():
    """带盒缓存 + 球格点表的 threads 会话（真实上盒 / 上球路径）。"""
    upf = read_upf(bvc.PP_PATH)
    bag = bvc.synthetic_bag(upf)
    case = bvc.problem(bag, nband=2, kb=True, lr=True)
    session = case.session
    try:
        session.allocate_boxes(
            np.array([bvc.RC]), eta=bvc.ETA, spherical_radial_order=40,
            spherical_angular_order=59,
        )
        init_box_cache(session, [bag])
        yield case
    finally:
        session.clean()


def test_fast_identity_hits_resident_row_slices(light_session: Session) -> None:
    """① 驻留连续行切片 / 一维升维视图 ⇒ O(1) 快判命中，offset==a 且零 ``array_equal``。"""
    session = light_session
    _seed_wfc(session, seed=1)
    view = np.asarray(session.wfc(0))
    assert view.shape == (4, int(session.wave_count(0)))
    for start, stop in ((0, 1), (1, 2), (2, 3), (3, 4), (1, 3), (0, 4)):
        values = view[start:stop]
        result, calls = _counted_offset(session, 0, values)
        assert result == start
        assert result == _reference_scan(session, 0, values)
        assert calls == 0
    for band in range(4):
        values, single = eb._normalize_batch(view[band])
        assert single and values.shape == (1, view.shape[1])
        result, calls = _counted_offset(session, 0, values)
        assert result == band and calls == 0
        assert result == _reference_scan(session, 0, values)
    batch, single = eb._normalize_batch(view[1:3])
    assert not single
    assert batch.ctypes.data == view[1:3].ctypes.data  # ascontiguousarray 不拷贝 C 连续切片
    result, calls = _counted_offset(session, 0, batch)
    assert result == 1 and calls == 0
    held = view[0:1]
    session.clean()
    result, calls = _counted_offset(session, 0, held)  # 未就绪守卫：直接 None，不扫
    assert result is None and calls == 0


def test_non_view_operands_fall_back_to_content_scan(light_session: Session) -> None:
    """② 非视图操作数 ⇒ 回退逐行 ``array_equal``，结果与旧扫描一致。"""
    session = light_session
    psi = _seed_wfc(session, seed=2)
    view = np.asarray(session.wfc(0))
    ng = int(view.shape[1])
    start = 1
    resident = view[start : start + 1]
    copied = np.array(resident, copy=True)
    borrowed = psi[start : start + 1]
    lifted = np.array(view[start], copy=True)[np.newaxis, :]
    reversed_single = view[::-1][0:1]
    reversed_pair = view[::-1][0:2]
    trial = np.ascontiguousarray(0.5 * (view[0:2] + view[1:3]), dtype=np.complex128)
    expectations = [
        (copied, start, 2),
        (borrowed, start, 2),
        (lifted, start, 2),
        (reversed_single, 3, 4),
        (reversed_pair, None, 3),
        (trial, None, 3),
    ]
    for values, expected, calls_expected in expectations:
        assert eb._resident_row_offset(view, values, int(values.shape[0])) is None
        result, calls = _counted_offset(session, 0, values)
        assert result == expected
        assert result == _reference_scan(session, 0, values)
        assert calls == calls_expected and calls > 0
    # 非视图但内容等于驻留切片：回退扫描仍返回正确偏移（不改判定结果）。
    assert copied.shape == (1, ng) and borrowed.shape == (1, ng)
    # 升维视图（非拷贝，一维行 + [None, :]）命中快判（I22 C8 分类）。
    lifted_view = np.ascontiguousarray(view[start])[np.newaxis, :]
    result, calls = _counted_offset(session, 0, lifted_view)
    assert result == start and calls == 0


def test_accept_swap_identity_tracks_new_front(light_session: Session) -> None:
    """③ accept_wfc 换槽后：旧视图指 back ⇒ 快判 miss；新驻留 front 视图身份正确。"""
    session = light_session
    _seed_wfc(session, seed=3)
    old_view = np.asarray(session.wfc(0))
    old_slice = old_view[0:1]
    result, calls = _counted_offset(session, 0, old_slice)
    assert result == 0 and calls == 0
    session.accept_wfc(0)
    new_view = np.asarray(session.wfc(0))
    assert new_view.ctypes.data != old_view.ctypes.data
    result, calls = _counted_offset(session, 0, old_slice)
    assert result == _reference_scan(session, 0, old_slice)
    assert result is None and calls > 0
    result, calls = _counted_offset(session, 0, new_view[0:1])
    assert result == 0 and calls == 0
    psi_new = _seed_wfc(session, seed=4)
    assert np.array_equal(new_view[0], psi_new[0])
    result, calls = _counted_offset(session, 0, new_view[0:1])
    assert result == 0 and calls == 0
    assert result == _reference_scan(session, 0, new_view[0:1])


def test_invalidate_psinkr_rebuilds_without_serving_stale_block(light_session: Session) -> None:
    """④ invalidate_psinkr 后 ensure_psinkr 重建；快判仍只认几何偏移，不消费陈旧块。"""
    session = light_session
    _seed_wfc(session, seed=5)
    view = np.asarray(session.wfc(0))
    slice0 = view[0:1]
    slab0 = np.array(ensure_psinkr(session, 0, 0), copy=True)
    refresh0 = int(session._impl._context.psinkr_refresh_count)
    result, calls = _counted_offset(session, 0, slice0)
    assert result == 0 and calls == 0
    psi1 = _random_rows(int(view.shape[1]), 4, seed=6)
    # 测试夹具内部可写句柄直写 + 显式 invalidate（写点契约；非公开数据面）。
    session._impl._context.wfc(0, writeable=True)[:] = psi1
    invalidate_psinkr(session)
    assert psinkr_descriptor(session)["ready"] is False
    result, calls = _counted_offset(session, 0, slice0)
    assert result == 0 and calls == 0
    slab1 = np.array(ensure_psinkr(session, 0, 0), copy=True)
    refresh1 = int(session._impl._context.psinkr_refresh_count)
    assert refresh1 == refresh0 + 1
    assert not np.array_equal(slab0, slab1)
    shape = (int(session.ngrid_x), int(session.ngrid_y), int(session.ngrid_z))
    npt = shape[0] * shape[1] * shape[2]
    rows = np.asarray(wave_rows(session, 0), dtype=np.int64).reshape(-1)
    field_g = scatter_rows(psi1[0], rows, npt)
    expected = np.ascontiguousarray(
        gather_rows(
            fft_g_to_grid(field_g, shape),
            np.asarray(density_rows(session), dtype=np.int64).reshape(-1),
        ),
        dtype=np.complex128,
    )
    _assert_psinkr_close_to_numpy(slab1, expected)
    assert psinkr_descriptor(session)["ready"] is True
    psi2 = _random_rows(int(view.shape[1]), 4, seed=7)
    session.push_wfc(0, psi2)
    slab2 = np.array(ensure_psinkr(session, 0, 0), copy=True)
    assert int(session._impl._context.psinkr_refresh_count) == refresh1 + 1
    assert not np.array_equal(slab2, slab1)
    expected2 = np.ascontiguousarray(
        gather_rows(
            fft_g_to_grid(scatter_rows(psi2[0], rows, npt), shape),
            np.asarray(density_rows(session), dtype=np.int64).reshape(-1),
        ),
        dtype=np.complex128,
    )
    _assert_psinkr_close_to_numpy(slab2, expected2)


def test_box_and_spherical_psi_fastpath_matches_scan_bitwise(
    box_case, monkeypatch: pytest.MonkeyPatch
) -> None:
    """②/③ 快判开/关：ψ 上盒 / 上球 / 整 act 逐位一致；trial≠resident 回退。"""
    session = box_case.session
    owner = getattr(session, "_impl", session)
    descriptor = require_box_cache(session)
    psi = bvc.random_psi(int(box_case.rows.size), nband=2, seed=11)
    session.push_wfc(0, psi)
    view = np.asarray(session.wfc(0))
    for start, stop in ((0, 2), (0, 1), (1, 2)):
        values = view[start:stop]
        result, calls = _counted_offset(session, 0, values)
        assert result == start and calls == 0
        boxes_fast = eb._psi_boxes(session, owner, 0, values, descriptor)
        sphere_fast = eb._psi_spherical(session, owner, 0, values, descriptor)
        with monkeypatch.context() as patch:
            patch.setattr(eb, "_resident_row_offset", lambda *args, **kwargs: None)
            boxes_scan = eb._psi_boxes(session, owner, 0, values, descriptor)
            sphere_scan = eb._psi_spherical(session, owner, 0, values, descriptor)
        assert np.array_equal(boxes_fast, boxes_scan)
        assert np.array_equal(sphere_fast, sphere_scan)
    for strategy in ("box_uniform", "box_spherical"):
        bvc.keep_only(session, [("kb_box", "kb", strategy)])
        out_fast = np.zeros_like(psi)
        session.hpsi(0, None, out_fast)
        with monkeypatch.context() as patch:
            patch.setattr(eb, "_resident_row_offset", lambda *args, **kwargs: None)
            out_scan = np.zeros_like(psi)
            session.hpsi(0, None, out_scan)
        assert np.array_equal(out_fast, out_scan)
    trial = _random_rows(int(view.shape[1]), 2, seed=12)
    assert eb._resident_row_offset(view, trial, 2) is None
    result, calls = _counted_offset(session, 0, trial)
    assert result is None and calls == int(view.shape[0]) - 2 + 1
    assert result == _reference_scan(session, 0, trial)
