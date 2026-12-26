"""wave-23/C1：act 内缓存（势组不变量外提 / ψ 网格场复用 / 布局缓存 owner 下沉）。

覆盖三条发现（I5b F3 / I5b F7 / I5a F6）的硬门：
1. 势组带不变量（total_g、V(r)=FFT⁻¹(total_g)、vxc G 化）每 act 一次而非每带一次；
2. 同一 act 内同带 ψ 网格场 / ψ 盒点值一次（kb box 与 vloc_sr 共享）；s=1 节点对齐用预合成
   slab 索引直接取盒点值（零全网格 slab→C-order 拷贝），U3 非节点路径保留原样；
3. 布局桥缓存 owner 下沉到 impl，act 路径命中（只读旗标 + setup/clean 失效保留）；
4. 生命周期断言：act 结束（含异常路径）act 缓存槽已删、ψ 族缓存大数组弱引用已死；
   势组势表示（total_g/V(r)）已按 wave-23/C7（ADR-0074 D3）**迁出 act 缓存为会话域寿命槽**
   （同一当前合法版本 entry 跨 act 保留、版本切换/clean 才删；ψ 族留 act 域不动）；
5. 逐位回归：新 act 结果与「act 缓存关闭」路径 ``np.array_equal``；psinkr slab 索引路径与旧
   slab→C-order→gather 路径逐位相同；
6. 计数证据（计数法，禁计时）：全网格 FFT 次数与显式大缓冲分配次数/字节。

导入顺序：``numpy`` 先于 ``adm``。
"""

from __future__ import annotations

import contextlib
import gc
import sys
import weakref
from pathlib import Path

import numpy as np  # noqa: I001

REPO_ROOT = Path(__file__).resolve().parents[2]
for _extra in (REPO_ROOT / "python", REPO_ROOT / "tests" / "python"):
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

import pytest  # noqa: E402

pytest.importorskip("adm._core", reason="需要 C++ 扩展 adm._core（cmake --build build-py）")

from adm.io import read_upf  # noqa: E402
from adm.scf import planewave as planewave_mod  # noqa: E402
from adm.scf import hamiltonian as ham  # noqa: E402
from adm.session import (  # noqa: E402
    Session,
    density_g_rows,
    density_rows,
    init_box_cache,
    potential_group_descriptor,
    wave_rows,
)
from adm.session import _box_coupling as bc  # noqa: E402
from adm.session import _expression_box as eb  # noqa: E402
from adm.session import _expression_compose as ec  # noqa: E402
from adm.session import _expression_kinds as ek  # noqa: E402
from adm.session import _layout as layout_mod  # noqa: E402
from adm.session import _psinkr as ps  # noqa: E402
from adm.session._expression_compose import compose_hpsi  # noqa: E402
from box_vloc_cases import (  # noqa: E402
    ETA,
    PP_PATH,
    RC,
    keep_only,
    problem,
    random_psi,
)

BOX_ITEMS = [
    ("kb_box", "kb", "box_uniform"),
    ("sr", "vloc_sr", "box_uniform"),
    ("lr", "vloc_lr", "reciprocal"),
]


@pytest.fixture(scope="module")
def si_upf() -> dict:
    return read_upf(PP_PATH)


def _count_ffts(monkeypatch: pytest.MonkeyPatch) -> dict[str, int]:
    """计数钩子：全网格 FFT 原语调用次数（各模块的已绑定导入同步替换）。"""
    counts = {"g2r": 0, "r2g": 0}
    g2r = planewave_mod.fft_g_to_grid
    r2g = planewave_mod.fft_grid_to_g

    def g2r_hook(*args: object, **kwargs: object) -> object:
        counts["g2r"] += 1
        return g2r(*args, **kwargs)

    def r2g_hook(*args: object, **kwargs: object) -> object:
        counts["r2g"] += 1
        return r2g(*args, **kwargs)

    for module in (planewave_mod, ham, ek, eb, bc, ps):
        if hasattr(module, "fft_g_to_grid"):
            monkeypatch.setattr(module, "fft_g_to_grid", g2r_hook)
        if hasattr(module, "fft_grid_to_g"):
            monkeypatch.setattr(module, "fft_grid_to_g", r2g_hook)
    return counts


def test_potential_group_act_invariants_once_per_act(si_upf: dict, monkeypatch) -> None:
    """I5b F3：势组 total_g / V(r) / vxc G 化每 act 一次（nband=4 减掉 3 次重复全网格 FFT）。"""
    case = problem(si_upf, nband=4, kb=False, lr=True)
    try:
        session = case.session
        rng = np.random.default_rng(33)
        psi = random_psi(int(case.rows.size), nband=4, seed=3)
        session.push_vh_g(
            (rng.normal(size=case.npt) + 1j * rng.normal(size=case.npt)).astype(np.complex128)
        )
        session.push_vxc_grid(rng.normal(size=case.npt).astype(np.float64))
        keep_only(
            session,
            [
                ("lr", "vloc_lr", "reciprocal"),
                ("vh", "vh", "reciprocal"),
                ("vxc", "vxc", "reciprocal"),
            ],
        )
        counts = _count_ffts(monkeypatch)
        grid_calls = {"count": 0, "refs": []}
        field_calls = {"count": 0}
        orig_grid = ek.hpsi_potential_grid
        orig_from = ek.hpsi_potential_from_grid

        def grid_spy(potential_g: object, grid_shape: object) -> object:
            grid_calls["count"] += 1
            result = orig_grid(potential_g, grid_shape)
            grid_calls["refs"].append(weakref.ref(result))
            return result

        def from_spy(coefficients: object, potential_grid: object, sphere_index: object,
                     grid_shape: object, psi_grid: object = None) -> object:
            field_calls["count"] += 1
            return orig_from(coefficients, potential_grid, sphere_index, grid_shape, psi_grid=psi_grid)

        monkeypatch.setattr(ek, "hpsi_potential_grid", grid_spy)
        monkeypatch.setattr(ek, "hpsi_potential_from_grid", from_spy)
        out = np.zeros_like(psi)
        session.hpsi(0, psi, out)
        # V(r) 预计算一次、每带复用（4 带）；vxc G 化一次；总计 g2r=1(V)+4(full)=5，r2g=1(vxc)+4=5。
        assert grid_calls["count"] == 1
        assert field_calls["count"] == 4
        assert counts == {"g2r": 5, "r2g": 5}
        assert not hasattr(session._impl, layout_mod._ACT_CACHE_ATTR)
        # 生命周期断言（wave-23/C7，ADR-0074 D3）：势组势表示改**会话域**寿命——一个当前合法
        # 版本 entry 跨 act 保留（不再随 act 退出删除），版本切换/setup/clean 才删。
        gc.collect()
        descriptor = potential_group_descriptor(session)
        assert descriptor["entries"] == 1
        assert descriptor["retained_bytes"] == descriptor["entry_bytes"] == 2 * 16 * int(case.npt)
        # 4 带盒成员按带循环 ⇒ 本 act 内 _combine_summed 调用 4 次（1 miss + 3 hits，C1 带内共享）。
        assert (descriptor["hits"], descriptor["misses"]) == (3, 1)
        assert grid_calls["refs"] and grid_calls["refs"][0]() is not None
        # 同势第二 act：命中复用（跨 act），V(r) 不重建（hpsi_potential_grid 计数 0 ⇒ 4 次 hit）。
        grid_calls["count"] = 0
        session.hpsi(0, psi, out)
        assert grid_calls["count"] == 0
        descriptor = potential_group_descriptor(session)
        assert (descriptor["hits"], descriptor["misses"]) == (7, 1)
        assert descriptor["entries"] == 1
        assert descriptor["peak_retained_bytes"] == descriptor["entry_bytes"]
        # clean ⇒ 槽作废（entry 释放、弱引用可回收）。
        session.clean()
        gc.collect()
        assert grid_calls["refs"][0]() is None
    finally:
        case.session.clean()


def test_explicit_psi_shared_grid_and_fft_counts(si_upf: dict, monkeypatch) -> None:
    """I5b F7：显式 ψ 场景 kb box 与 vloc_sr 共享同带 ψ 网格场（上传+全网格 iFFT 各一次）。"""
    case = problem(si_upf, nband=2, kb=True, lr=True)
    try:
        session = case.session
        psi = random_psi(int(case.rows.size), nband=2, seed=2)
        keep_only(session, BOX_ITEMS)
        counts = _count_ffts(monkeypatch)
        upload_calls = {"count": 0}
        orig_upload = eb.upload_wave_to_boxes

        def upload_spy(session_arg: object, ik: int, values: object, route: str = "grid_gather") -> object:
            upload_calls["count"] += 1
            return orig_upload(session_arg, ik, values, route=route)

        monkeypatch.setattr(eb, "upload_wave_to_boxes", upload_spy)
        context = session._impl._context
        refresh_before = int(context.psinkr_refresh_count)
        out = np.zeros_like(psi)
        session.hpsi(0, psi, out)
        # 每带一次上盒；势组 V(r) 一次 + 每带共享盒侧 refine=1 ψ 场（免第二份 scatter+iFFT）；
        # C++ psinkr 刷新不动（显式非驻留 trial）。
        assert upload_calls["count"] == 2
        # Q†DQ 每带每 KB 叶多 1 次前向 FFT（Wᵀ 链），iFFT 不变。
        assert counts == {"g2r": 3, "r2g": 6}
        assert int(context.psinkr_refresh_count) == refresh_before
        assert not hasattr(session._impl, layout_mod._ACT_CACHE_ATTR)
        # 逐位回归：关闭 act 缓存（与改动前「每次重算」同路径）结果逐位相同。
        with monkeypatch.context() as patch:
            patch.setattr(ec, "_act_cache", lambda _session: contextlib.nullcontext())
            uncached = np.zeros_like(psi)
            session.hpsi(0, psi, uncached)
        assert np.array_equal(out, uncached)
    finally:
        case.session.clean()


def test_psinkr_precomposed_slab_rows_match_old_gather(si_upf: dict, monkeypatch) -> None:
    """I5b F7：s=1 节点对齐预合成 slab 索引路径与旧 slab→C-order→gather 路径逐位相同。"""
    case = problem(si_upf, nband=2, kb=True, lr=True)
    try:
        session = case.session
        psi = random_psi(int(case.rows.size), nband=2, seed=1)
        session.push_wfc(0, psi)
        keep_only(session, BOX_ITEMS)
        # 新路径不得再构造全网格 C-order ψ 场（旧路径的每带 O(npt) 拷贝已消）。
        def _forbidden_grid(*_args: object, **_kwargs: object) -> object:
            raise AssertionError("s=1 节点对齐 psinkr 路径不应构造 C-order 全网格")

        monkeypatch.setattr(eb, "_psi_grid_from_psinkr", _forbidden_grid)
        counts = _count_ffts(monkeypatch)
        context = session._impl._context
        refresh_before = int(context.psinkr_refresh_count)
        out = np.zeros_like(psi)
        session.hpsi(0, None, out)
        # 两次 psinkr iFFT 已下沉 C++（ADR-0069 D2）：Python 钩子只计 3 次，C++ refresh +2 ⇒ 原总 5。
        assert int(context.psinkr_refresh_count) == refresh_before + 2
        assert counts == {"g2r": 3, "r2g": 6}
        # 与旧 gather 路径逐位对照（直接调旧两步：C-order 网格 → C++ gather）。
        monkeypatch.undo()
        from adm.session._box_cache import require_box_cache  # noqa: PLC0415

        descriptor = require_box_cache(session)
        owner = session._impl
        context = owner._context
        first = 0
        old_boxes = np.empty((2, descriptor["vloc_sr_point_count"]), dtype=np.complex128)
        for band in range(2):
            grid = eb._psi_grid_from_psinkr(session, 0, 1, first + band)
            old_boxes[band] = np.asarray(context.gather_boxes_from_grid(grid, 1), dtype=np.complex128)[0]
        new_boxes = eb._psi_boxes_from_psinkr(
            session, owner, 0, psi[0:1], True, first
        )
        assert np.array_equal(new_boxes[0], old_boxes[0])
        # 逐位回归：关闭 act 缓存后的整 act 结果一致。
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(ec, "_act_cache", lambda _session: contextlib.nullcontext())
            uncached = np.zeros_like(psi)
            session.hpsi(0, None, uncached)
        assert np.array_equal(out, uncached)
    finally:
        case.session.clean()


def test_act_cache_lifecycle_released_on_success_and_error(si_upf: dict, monkeypatch) -> None:
    """生命周期断言：act 缓存槽退出即删（正常/异常路径），ψ 族缓存数组弱引用可回收；
    势组势表示（vloc_lr）改会话域保留（C7 迁出取代，不再随 act 退出删除）。"""
    case = problem(si_upf, nband=2, kb=True, lr=True)
    try:
        session = case.session
        psi = random_psi(int(case.rows.size), nband=2, seed=2)
        keep_only(session, [("sr", "vloc_sr", "box_uniform"), ("lr", "vloc_lr", "reciprocal")])
        refs: list[weakref.ref] = []
        orig_field = bc._grid_field

        def field_spy(*args: object, **kwargs: object) -> object:
            field = orig_field(*args, **kwargs)
            refs.append(weakref.ref(field))
            return field

        monkeypatch.setattr(bc, "_grid_field", field_spy)
        out = np.zeros_like(psi)
        session.hpsi(0, psi, out)
        assert not hasattr(session._impl, layout_mod._ACT_CACHE_ATTR)
        gc.collect()
        assert refs and all(ref() is None for ref in refs)
        assert potential_group_descriptor(session)["entries"] == 1  # 势组会话域保留（C7）
        # 异常路径：act 内抛错也必须清槽（不把半成品缓存留给下一 act）。
        orig_combine = ec.kind_combine
        monkeypatch.setattr(ec, "kind_combine", lambda _kind: (_ for _ in ()).throw(RuntimeError("boom")))
        with pytest.raises(RuntimeError, match="boom"):
            compose_hpsi(session, 0, psi, ["kinetic"], None, ["reciprocal"])
        assert not hasattr(session._impl, layout_mod._ACT_CACHE_ATTR)
        monkeypatch.setattr(ec, "kind_combine", orig_combine)
    finally:
        case.session.clean()


def test_layout_bridge_cache_owned_by_impl_and_act_hits(si_upf: dict) -> None:
    """I5a F6：布局缓存 owner 下沉 impl；act 路径持 impl 仍命中（不再每次落空重算）。"""
    case = problem(si_upf, nband=2, kb=True, lr=True)
    try:
        session = case.session
        impl = session._impl
        cache = getattr(impl, "_bridge_cache", None)
        assert isinstance(cache, dict)
        assert session._layout_cache is cache
        assert not cache["density_rows"].flags.writeable
        assert not cache["density_g_rows"].flags.writeable
        assert not cache["wave_rows"][0].flags.writeable
        assert layout_mod.density_rows(impl) is cache["density_rows"]
        assert layout_mod.density_g_rows(impl) is cache["density_g_rows"]
        assert layout_mod.wave_rows(impl, 0) is cache["wave_rows"][0]
        assert density_rows(impl) is cache["density_rows"]
        assert density_g_rows(impl) is cache["density_g_rows"]
        assert wave_rows(impl, 0) is cache["wave_rows"][0]
        psi = random_psi(int(case.rows.size), nband=2, seed=2)
        keep_only(session, BOX_ITEMS)
        # act 路径不得回落到 map_density 重算（缓存命中 ⇒ 缺缓存时 raise 不会被触发）。
        def _forbidden_map() -> object:
            raise AssertionError("布局缓存未命中：act 路径仍在重算行序")

        original_map = impl.map_density
        impl.map_density = _forbidden_map
        session.push_wfc(0, psi)
        try:
            out = np.zeros_like(psi)
            session.hpsi(0, None, out)
        finally:
            impl.map_density = original_map
        # 盒点 slab 索引缓存键控在 impl（随盒缓存代际；setup/clean 清槽）。
        slab_cache = getattr(impl, layout_mod._BOX_SLAB_CACHE_ATTR, None)
        assert isinstance(slab_cache, dict) and slab_cache["slab_rows"].dtype == np.int64
        session.clean()
        assert getattr(impl, "_bridge_cache", None) is None
        assert getattr(impl, layout_mod._BOX_SLAB_CACHE_ATTR, None) is None
    finally:
        case.session.clean()


def test_act_allocation_counts(si_upf: dict, monkeypatch) -> None:
    """计数证据（禁计时）：nband=4 势组 act 的大缓冲分配次数/字节（改动后基线）。"""
    case = problem(si_upf, nband=4, kb=False, lr=True)
    try:
        session = case.session
        psi = random_psi(int(case.rows.size), nband=4, seed=3)
        keep_only(
            session,
            [
                ("lr", "vloc_lr", "reciprocal"),
                ("vh", "vh", "reciprocal"),
                ("vxc", "vxc", "reciprocal"),
            ],
        )
        stats = {"zeros": [0, 0], "empty": [0, 0]}
        orig_zeros = np.zeros
        orig_empty = np.empty

        def zeros_hook(shape: object, dtype: object = float, **kwargs: object) -> np.ndarray:
            array = orig_zeros(shape, dtype, **kwargs)  # type: ignore[arg-type]
            stats["zeros"][0] += 1
            stats["zeros"][1] += int(array.nbytes)
            return array

        def empty_hook(shape: object, dtype: object = float, **kwargs: object) -> np.ndarray:
            array = orig_empty(shape, dtype, **kwargs)  # type: ignore[arg-type]
            stats["empty"][0] += 1
            stats["empty"][1] += int(array.nbytes)
            return array

        monkeypatch.setattr(np, "zeros", zeros_hook)
        monkeypatch.setattr(np, "empty", empty_hook)
        out = np.zeros_like(psi)  # 先建（不计入 act 窗口）
        stats["zeros"] = [0, 0]
        session.hpsi(0, psi, out)
        monkeypatch.undo()
        # 改动前（每带重算势组）：zeros 16 次 / 3,500,000 B；C10 后：7 次 / 1,625,000 B；
        # 方向合同修正（ADR-0076：_vxc_apply 读驻留 vxc_grid 改 gather_rows，省去 scatter_rows
        # 的 np.zeros(npt) 全网格副本）后：6 次 / 1,500,000 B（只降不升，empty 不变）。
        assert stats["zeros"] == [6, 1_500_000]
        assert stats["empty"] == [1, 47_296]
    finally:
        case.session.clean()


@pytest.mark.parametrize(
    "strategy,refine",
    [("box_uniform", None), ("box_uniform", 2), ("box_spherical", None), ("box_spherical", 2)],
)
def test_explicit_trial_potential_shares_box_refine_one_grid(
    si_upf: dict, monkeypatch, strategy: str, refine: int | None
) -> None:
    """盒先普通势后：仅 refine=1 共享盒侧 ψ 网格场；s=2 网格不同不共享；逐位/计数/寿命门。"""
    case = problem(si_upf, nband=2, kb=True, lr=False, refine=refine)
    try:
        session = case.session
        if strategy == "box_spherical":
            declarations = {} if refine is None else {"box_refine_by_species": np.array([refine])}
            session.allocate_boxes(
                np.array([RC]), eta=ETA, spherical_radial_order=6, spherical_angular_order=7,
                **declarations,
            )
            init_box_cache(session, [si_upf])
        psi = random_psi(int(case.rows.size), nband=2, seed=20261231 + int(refine or 0))
        keep_only(session, [("kb_box", "kb", strategy), ("vloc", "vloc", "reciprocal")])
        refs: list[weakref.ref] = []
        field_calls = {"count": 0}
        orig_field = bc._grid_field

        def field_spy(*args: object, **kwargs: object) -> object:
            field_calls["count"] += 1
            field = orig_field(*args, **kwargs)
            refs.append(weakref.ref(field))
            return field

        monkeypatch.setattr(bc, "_grid_field", field_spy)
        monkeypatch.setattr(eb, "_grid_field", field_spy)
        counts = _count_ffts(monkeypatch)
        context = session._impl._context
        refresh_before = int(context.psinkr_refresh_count)
        out = np.zeros_like(psi)
        session.hpsi(0, psi, out)
        expected_g2r = 3 if refine is None else 5
        assert counts == {"g2r": expected_g2r, "r2g": 4}
        assert field_calls["count"] == 2
        assert int(context.psinkr_refresh_count) == refresh_before
        assert not hasattr(session._impl, layout_mod._ACT_CACHE_ATTR)
        with monkeypatch.context() as patch:
            patch.setattr(ec, "_act_cache", lambda _session: contextlib.nullcontext())
            uncached = np.zeros_like(psi)
            session.hpsi(0, psi, uncached)
        assert np.array_equal(out, uncached)
        gc.collect()
        assert refs and all(ref() is None for ref in refs)
    finally:
        case.session.clean()


def test_explicit_trial_potential_before_box_shares_grid(
    si_upf: dict, monkeypatch
) -> None:
    """普通势在盒前：同 act 经唯一 _grid_field 共享 refine=1 ψ 场（3/2，逐位一致）。"""
    case = problem(si_upf, nband=2, kb=True, lr=False)
    try:
        session = case.session
        psi = random_psi(int(case.rows.size), nband=2, seed=20261233)
        keep_only(session, [("vloc", "vloc", "reciprocal"), ("kb_box", "kb", "box_uniform")])
        counts = _count_ffts(monkeypatch)
        out = np.zeros_like(psi)
        session.hpsi(0, psi, out)
        assert counts == {"g2r": 3, "r2g": 4}
        with monkeypatch.context() as patch:
            patch.setattr(ec, "_act_cache", lambda _session: contextlib.nullcontext())
            uncached = np.zeros_like(psi)
            session.hpsi(0, psi, uncached)
        assert np.array_equal(out, uncached)
    finally:
        case.session.clean()


def test_shared_grid_identity_not_value(monkeypatch) -> None:
    """无盒几何普通势单独表达式：同值不同对象按身份失配、同对象共享（逐位一致）。"""
    session = Session()
    try:
        session.setup((np.eye(3) * 10.0).ravel(), 6.0, np.zeros((1, 3)))
        session.allocate_potential()
        shape = (int(session.ngrid_x), int(session.ngrid_y), int(session.ngrid_z))
        npt = int(np.prod(shape))
        session.push_vloc_g(np.ones(npt, dtype=np.complex128))
        rows = layout_mod.wave_rows(session, 0)
        psi = random_psi(int(rows.size), nband=2, seed=20261234)
        copy = psi.copy()
        with layout_mod._act_cache(session):
            assert bc._grid_field(session, 0, psi, 1) is not None
            counts = _count_ffts(monkeypatch)
            copy_out = ek._combine_summed(
                session, 0, copy, ("vloc",), ("reciprocal",), shape, npt, rows
            )
            assert counts == {"g2r": 2, "r2g": 1}
            counts["g2r"] = 0
            counts["r2g"] = 0
            shared_out = ek._combine_summed(
                session, 0, psi, ("vloc",), ("reciprocal",), shape, npt, rows
            )
            assert counts == {"g2r": 0, "r2g": 1}
            assert np.array_equal(copy_out, shared_out)
    finally:
        session.clean()


def test_explicit_noncontiguous_trial_shares_contiguous_act_copy(
    si_upf: dict, monkeypatch
) -> None:
    """非连续 trial 经 compose 规整为连续批后仍共享同 act 盒场，数值逐位一致。"""
    case = problem(si_upf, nband=2, kb=True, lr=False)
    try:
        session = case.session
        psi = random_psi(int(case.rows.size), nband=2, seed=20261235)
        storage = np.zeros((4, int(case.rows.size)), dtype=np.complex128)
        storage[::2] = psi
        view = storage[::2]
        assert not view.flags.c_contiguous
        keep_only(session, [("kb_box", "kb", "box_uniform"), ("vloc", "vloc", "reciprocal")])
        counts = _count_ffts(monkeypatch)
        out = np.zeros_like(psi)
        session.hpsi(0, view, out)
        assert counts == {"g2r": 3, "r2g": 4}
        reference = np.zeros_like(psi)
        session.hpsi(0, psi, reference)
        assert np.array_equal(out, reference)
    finally:
        case.session.clean()


def test_explicit_trial_sharing_is_per_act_and_releases_fields(
    si_upf: dict, monkeypatch
) -> None:
    """新 trial 逐 act 重建场（不跨 act 复用）；盒场弱引用随 act 退出可回收。"""
    case = problem(si_upf, nband=2, kb=True, lr=False)
    try:
        session = case.session
        keep_only(session, [("kb_box", "kb", "box_uniform"), ("vloc", "vloc", "reciprocal")])
        refs: list[weakref.ref] = []
        orig_field = bc._grid_field

        def field_spy(*args: object, **kwargs: object) -> object:
            field = orig_field(*args, **kwargs)
            refs.append(weakref.ref(field))
            return field

        monkeypatch.setattr(bc, "_grid_field", field_spy)
        counts = _count_ffts(monkeypatch)
        for seed, expected_g2r in ((20261236, 3), (20261237, 2)):
            psi = random_psi(int(case.rows.size), nband=2, seed=seed)
            counts["g2r"] = 0
            counts["r2g"] = 0
            out = np.zeros_like(psi)
            session.hpsi(0, psi, out)
            assert counts == {"g2r": expected_g2r, "r2g": 4}
            gc.collect()
            assert refs and all(ref() is None for ref in refs)
            refs.clear()
        assert not hasattr(session._impl, layout_mod._ACT_CACHE_ATTR)
    finally:
        case.session.clean()


def test_nested_act_scope_restores_outer_and_releases_shared_field(
    si_upf: dict, monkeypatch
) -> None:
    """嵌套 act：内层共享场退出可回收，外层槽原样恢复且不泄漏内层键。"""
    case = problem(si_upf, nband=1, kb=True, lr=False)
    try:
        session = case.session
        keep_only(session, [("kb_box", "kb", "box_uniform"), ("vloc", "vloc", "reciprocal")])
        psi = random_psi(int(case.rows.size), nband=1, seed=20261238)
        refs: list[weakref.ref] = []
        orig_field = bc._grid_field

        def field_spy(*args: object, **kwargs: object) -> object:
            field = orig_field(*args, **kwargs)
            refs.append(weakref.ref(field))
            return field

        monkeypatch.setattr(bc, "_grid_field", field_spy)
        counts = _count_ffts(monkeypatch)
        with layout_mod._act_cache(session) as outer:
            out = np.zeros_like(psi)
            session.hpsi(0, psi, out)
            assert layout_mod._act_cache_of(session) is outer
            assert outer == {}
        assert counts == {"g2r": 2, "r2g": 2}
        assert not hasattr(session._impl, layout_mod._ACT_CACHE_ATTR)
        gc.collect()
        assert refs and all(ref() is None for ref in refs)
    finally:
        case.session.clean()


def test_potential_from_grid_optional_psi_grid_bitwise_and_validation(si_upf: dict) -> None:
    """直接 hamiltonian 入口：可选预计算 ψ 场逐位等价原入口/单带/非连续；非法边界显式拒绝。"""
    case = problem(si_upf, nband=2, kb=False, lr=False)
    try:
        session = case.session
        psi = random_psi(int(case.rows.size), nband=2, seed=20261239)
        potential_g = layout_mod.scatter_rows(
            np.asarray(session.vloc_g(), dtype=np.complex128),
            density_g_rows(session), case.npt,
        )
        potential_grid = ham.hpsi_potential_grid(potential_g, case.shape)
        full = np.zeros((2, case.npt), dtype=np.complex128)
        full[:, case.rows] = psi
        psi_grid = planewave_mod.fft_g_to_grid(full, case.shape)
        reference = ham.hpsi_potential(psi, potential_g, case.rows, case.shape)
        base = ham.hpsi_potential_from_grid(psi, potential_grid, case.rows, case.shape)
        shared = ham.hpsi_potential_from_grid(
            psi, potential_grid, case.rows, case.shape, psi_grid=psi_grid
        )
        assert np.array_equal(shared, base)
        assert np.array_equal(base, reference)
        single = ham.hpsi_potential_from_grid(
            psi[0], potential_grid, case.rows, case.shape, psi_grid=psi_grid[0]
        )
        assert np.array_equal(single, shared[0])
        strided = np.empty((2, 2 * case.npt), dtype=np.complex128)[:, ::2]
        strided[...] = psi_grid
        assert not strided.flags.c_contiguous
        assert np.array_equal(
            ham.hpsi_potential_from_grid(
                psi, potential_grid, case.rows, case.shape, psi_grid=strided
            ),
            base,
        )
        with pytest.raises(ValueError):
            ham.hpsi_potential_from_grid(
                psi, potential_grid, case.rows, case.shape, psi_grid=psi_grid[:, :-1]
            )
        with pytest.raises(TypeError):
            ham.hpsi_potential_from_grid(
                psi, potential_grid, case.rows, case.shape,
                psi_grid=psi_grid.astype(np.complex64),
            )
    finally:
        case.session.clean()
