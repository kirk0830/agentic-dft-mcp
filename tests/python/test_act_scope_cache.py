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
    PP_PATH,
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
                     grid_shape: object) -> object:
            field_calls["count"] += 1
            return orig_from(coefficients, potential_grid, sphere_index, grid_shape)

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
        out = np.zeros_like(psi)
        session.hpsi(0, psi, out)
        # 每带一次上盒（旧口径 kb+s r 各一次 = 2×nband）；势组 V(r) 一次 + 每带 full_grid iFFT。
        assert upload_calls["count"] == 2
        assert counts == {"g2r": 5, "r2g": 4}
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
        out = np.zeros_like(psi)
        session.hpsi(0, None, out)
        assert counts == {"g2r": 5, "r2g": 4}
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
        # 改动前（每带重算势组）：zeros 16 次 / 3,500,000 B；改动后：7 次 / 1,625,000 B。
        assert stats["zeros"] == [7, 1_625_000]
        assert stats["empty"] == [1, 47_296]
    finally:
        case.session.clean()
