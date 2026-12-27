"""wave-23/C7：H8 编辑/盒势表示跨 act 寿命槽（ADR-0074；自测注入门，计数法无计时断言）。

覆盖卡 §3 验收硬门：
1. 失效注入：同势多 act 命中复用（hits=acts−1 / 免重建 V(r)）；push_vh_g / push_vxc_grid /
   push_vloc_g 改值 ⇒ 键变重建；push_vloc_lr_g 干预 ⇒ 失效重建（干预缝保留）；push_positions /
   push_box_grid_origin / 球格点改 ⇒ 经守卫/版本失效并重建；setup / clean / allocate_potential
   ⇒ 槽作废；accept / rayleigh_ritz 不误触；同值重入不 bump 命中。
2. ik 单份逐位：nk=2 跨 k0/k1 的 total_g/V(r) 逐位一致（单份 hits/misses 与保留字节对照）。
3. 预算：单当前版本 entry（2×16×npt）；超限拒绝/降级回退每 act 构建；版本切换即删不保留历史；
   保留字节/峰值分列（计数法，非计时）。
4. 数值等价：命中复用与强制每 act 重建结果逐位一致；trial ψ 不入缓存（不同 ψ 输出不同）。
5. 机制 G：势组会话槽取代旧 act 缓存路径（`_act_scope_cache` 无势组键；ψ 族仍 act 域）。
6. 边界：默认快路径不触势组槽；写点版本计数器内容变才 bump / setup·clean·allocate 作废。
"""

from __future__ import annotations

import contextlib
import gc
import sys
import weakref
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
for _extra in (REPO_ROOT / "python", REPO_ROOT / "tests" / "python"):
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

pytest.importorskip("adm._core", reason="需要 C++ 扩展 adm._core（cmake --build build-py）")

from adm.io import read_upf  # noqa: E402
from adm.scf import enumerate_planewaves  # noqa: E402
from adm.session import (  # noqa: E402
    Session,
    init_box_cache,
    init_pwproj_tables,
    init_vloc_lr_g,
    potential_group_descriptor,
    set_positions_charges,
)
from adm.session import _expression_kinds as ek  # noqa: E402
from adm.session import _potential_group as pg  # noqa: E402
from adm.session._boxes.geometry import (  # noqa: E402
    box_geometry_version_of,
    positions_version_of,
    sphere_version_of,
)
from box_vloc_cases import CUTOFF, ETA, LENGTH, POSITIONS, RC, PP_PATH, keep_only, problem, random_psi  # noqa: E402

BOX_POT_ITEMS = [
    ("lr", "vloc_lr", "reciprocal"),
    ("vh", "vh", "reciprocal"),
    ("vxc", "vxc", "reciprocal"),
]
NONBOX_POT_ITEMS = [
    ("vloc", "vloc", "reciprocal"),
    ("vh", "vh", "reciprocal"),
    ("vxc", "vxc", "reciprocal"),
]


@pytest.fixture(scope="module")
def si_upf() -> dict:
    return read_upf(PP_PATH)


@contextlib.contextmanager
def _spy_builds(monkeypatch: pytest.MonkeyPatch):
    """计数钩子（计数法）：势组 V(r) 构建次数 / 势表示复用次数（逐调用记录）。"""
    calls = {"build": 0, "grids": [], "refs": []}
    orig_grid = ek.hpsi_potential_grid
    orig_from = ek.hpsi_potential_from_grid

    def grid_spy(potential_g: object, grid_shape: object) -> object:
        calls["build"] += 1
        result = orig_grid(potential_g, grid_shape)
        calls["refs"].append(weakref.ref(result))
        return result

    def from_spy(coefficients: object, potential_grid: object, sphere_index: object,
                 grid_shape: object, psi_grid: object = None) -> object:
        calls["grids"].append(np.array(potential_grid, copy=True))
        return orig_from(coefficients, potential_grid, sphere_index, grid_shape, psi_grid=psi_grid)

    monkeypatch.setattr(ek, "hpsi_potential_grid", grid_spy)
    monkeypatch.setattr(ek, "hpsi_potential_from_grid", from_spy)
    try:
        yield calls
    finally:
        monkeypatch.setattr(ek, "hpsi_potential_grid", orig_grid)
        monkeypatch.setattr(ek, "hpsi_potential_from_grid", orig_from)


def _act(session: Session, ik: int, psi: np.ndarray) -> np.ndarray:
    out = np.zeros_like(psi)
    session.hpsi(int(ik), psi, out)
    return out


def _nonbox_session(si_upf: dict, *, nband: int = 4):
    case = problem(si_upf, nband=nband, kb=False, lr=False)
    keep_only(case.session, NONBOX_POT_ITEMS)
    return case


def _box_session(si_upf: dict, *, nband: int = 2):
    """盒路线会话（lr/vh/vxc 势组 + 球格点两表已 setup，供球/几何守卫注入）。"""
    case = problem(si_upf, nband=nband, kb=False, lr=True)
    session = case.session
    session.allocate_boxes(
        np.array([RC]), eta=ETA, spherical_radial_order=6, spherical_angular_order=7
    )
    init_box_cache(session, [si_upf])
    init_vloc_lr_g(session, "mask")
    keep_only(session, BOX_POT_ITEMS)
    return case


def _psi(case, nband: int, seed: int) -> np.ndarray:
    return random_psi(int(case.rows.size), nband=nband, seed=seed)


def _counts(session: Session) -> tuple[int, int]:
    descriptor = potential_group_descriptor(session)
    return int(descriptor["hits"]), int(descriptor["misses"])


# ---- 1. 失效注入 --------------------------------------------------------------------------


def test_same_potential_multi_act_hits_avoid_rebuild(si_upf: dict, monkeypatch) -> None:
    """① 同势多 act（编辑路）：hits=acts−1、免重建 V(r)（hpsi_potential_grid 计数 1）；trial ψ 不入缓存。"""
    case = _nonbox_session(si_upf)
    try:
        session = case.session
        with _spy_builds(monkeypatch) as calls:
            outputs = []
            for seed in (1, 2, 3, 4):
                outputs.append(_act(session, 0, _psi(case, 4, seed)))
        assert _counts(session) == (3, 1)  # 4 act 同势 ⇒ hits=acts−1
        assert calls["build"] == 1  # V(r) 只建一次（命中复用免 3 次逆 FFT）
        assert len(calls["grids"]) == 4
        for grid in calls["grids"]:
            assert np.array_equal(grid, calls["grids"][0])  # 命中复用同一 V(r)
        assert not np.array_equal(outputs[0], outputs[1])  # trial ψ 不同 ⇒ 输出不同（未缓存变化量）
        descriptor = potential_group_descriptor(session)
        assert descriptor["entries"] == 1
        assert descriptor["retained_bytes"] == descriptor["entry_bytes"] == 2 * 16 * int(case.npt)
    finally:
        case.session.clean()


def test_potential_writes_change_key_and_rebuild(si_upf: dict, monkeypatch) -> None:
    """② push_vh_g / push_vxc_grid / push_vloc_g 改值 ⇒ 键变重建；同值重入 ⇒ 不 bump 命中。"""
    case = _nonbox_session(si_upf)
    try:
        session = case.session
        rng = np.random.default_rng(91)
        psi = _psi(case, 4, 1)
        vh_first = np.asarray(session.vh_g()) + 0.01 * rng.normal(size=case.npt)
        vxc_first = np.asarray(session.vxc_grid()) + 0.02 * rng.normal(size=case.npt)
        session.push_vh_g(vh_first)  # 首写事件（建立内容摘要基线）
        session.push_vxc_grid(vxc_first)
        with _spy_builds(monkeypatch) as calls:
            _act(session, 0, psi)
            assert calls["build"] == 1 and _counts(session) == (0, 1)

            # 同值重入（三势原样写回）⇒ 不 bump、下一 act 命中
            session.push_vh_g(vh_first.copy())
            session.push_vxc_grid(vxc_first.copy())
            session.push_vloc_g(np.asarray(session.vloc_g()).copy())
            _act(session, 0, psi)
            assert calls["build"] == 1 and _counts(session) == (1, 1)

            # 改值：vh / vxc / vloc_g 各自必 miss 重建
            session.push_vh_g(vh_first + 0.01 * rng.normal(size=case.npt))
            _act(session, 0, psi)
            assert calls["build"] == 2 and _counts(session) == (1, 2)
            session.push_vxc_grid(vxc_first + 0.02 * rng.normal(size=case.npt))
            _act(session, 0, psi)
            assert calls["build"] == 3 and _counts(session) == (1, 3)
            session.push_vloc_g(np.asarray(session.vloc_g()) * 1.01)
            _act(session, 0, psi)
            assert calls["build"] == 4 and _counts(session) == (1, 4)
        impl = session._impl
        assert pg.potential_version_of(impl, "vh") == 2  # 首写 1 + 改值 +1；同值重入不 bump
        assert pg.potential_version_of(impl, "vxc") == 2
    finally:
        case.session.clean()


def test_vloc_lr_push_intervention_invalidates_and_rebuilds(si_upf: dict, monkeypatch) -> None:
    """③ push_vloc_lr_g 干预 ⇒ 失效重建（干预缝保留）；改回原值亦为写事件（版本单调）。"""
    case = _box_session(si_upf)
    try:
        session = case.session
        psi = _psi(case, 2, 1)
        baseline = np.asarray(session.vloc_lr_g(), dtype=np.complex128).copy()
        session.push_vloc_lr_g(baseline.copy())  # 首写事件（建立内容摘要基线）
        with _spy_builds(monkeypatch) as calls:
            first = _act(session, 0, psi)
            assert calls["build"] == 1
            # 同值重入 ⇒ 不 bump、命中（2 带盒成员：首 act 1 miss+1 hit；次 act +2 hit）
            session.push_vloc_lr_g(baseline.copy())
            second = _act(session, 0, psi)
            assert np.array_equal(first, second)
            assert calls["build"] == 1
            assert _counts(session) == (3, 1)
            # 改值 ⇒ 写事件 bump ⇒ 重建
            table = baseline.copy()
            table[0] += 0.001 + 0.0005j
            session.push_vloc_lr_g(table)
            third = _act(session, 0, psi)
            assert not np.array_equal(first, third)
            assert calls["build"] == 2
            assert pg.potential_version_of(session._impl, "vloc_lr_write") == 2
    finally:
        case.session.clean()


def test_positions_and_box_tables_drift_through_guards(si_upf: dict, monkeypatch) -> None:
    """④ push_positions / 几何表 / 球表改 ⇒ 经版本/守卫失效（错误文本同前）并重建。"""
    case = _box_session(si_upf)
    try:
        session = case.session
        impl = session._impl
        psi = _psi(case, 2, 1)
        with _spy_builds(monkeypatch) as calls:
            _act(session, 0, psi)
            assert calls["build"] == 1
            positions_before = positions_version_of(impl)
            geometry_before = box_geometry_version_of(impl)

            moved = POSITIONS + np.array([[0.125, 0.0, 0.0]])
            session.push_positions(moved)
            assert positions_version_of(impl) == positions_before + 1
            with pytest.raises(RuntimeError, match="positions 指纹"):
                _act(session, 0, psi)
            session.allocate_boxes(
                np.array([RC]), eta=ETA, spherical_radial_order=6, spherical_angular_order=7
            )
            init_box_cache(session, [si_upf])
            init_vloc_lr_g(session, "mask")
            _act(session, 0, psi)
            assert calls["build"] == 2

            geometry_mid = box_geometry_version_of(impl)
            origin = np.asarray(session.box_grid_origin(), dtype=np.float64).copy()
            session.push_box_grid_origin(origin + 0.1)
            assert box_geometry_version_of(impl) == geometry_mid + 1
            assert box_geometry_version_of(impl) != geometry_before
            with pytest.raises(RuntimeError, match="盒几何表"):
                _act(session, 0, psi)
            init_box_cache(session, [si_upf])
            _act(session, 0, psi)
            assert calls["build"] == 3

            sphere_mid = sphere_version_of(impl)
            assert sphere_mid is not None
            points = np.asarray(session.box_spherical_points(), dtype=np.float64).copy()
            session.push_box_spherical_points(points + np.array([0.017, 0.0, 0.0]))
            assert sphere_version_of(impl) == sphere_mid + 1
            with pytest.raises(RuntimeError, match="球格点表"):
                _act(session, 0, psi)
            init_box_cache(session, [si_upf])
            _act(session, 0, psi)
            assert calls["build"] == 4
        descriptor = potential_group_descriptor(session)
        assert descriptor["entries"] == 1
        assert descriptor["peak_retained_bytes"] == descriptor["entry_bytes"]  # 版本切换即删
    finally:
        case.session.clean()


def test_setup_clean_allocate_invalidate_slot(si_upf: dict, monkeypatch) -> None:
    """⑤ setup/clean/allocate_potential ⇒ 槽作废；allocate_potential 重置 vh/vxc 版本。"""
    case = _nonbox_session(si_upf)
    try:
        session = case.session
        impl = session._impl
        psi = _psi(case, 4, 1)
        session.push_vh_g(np.asarray(session.vh_g()) + 0.5)
        session.push_vxc_grid(np.asarray(session.vxc_grid()) + 0.25)
        with _spy_builds(monkeypatch) as calls:
            _act(session, 0, psi)
            assert calls["build"] == 1 and potential_group_descriptor(session)["entries"] == 1
            vh_version = pg.potential_version_of(impl, "vh")
            vxc_version = pg.potential_version_of(impl, "vxc")

            session.allocate_potential()
            assert pg.potential_version_of(impl, "vh") is None
            assert pg.potential_version_of(impl, "vxc") is None
            assert potential_group_descriptor(session)["entries"] == 0
            assert (potential_group_descriptor(session)["hits"],
                    potential_group_descriptor(session)["misses"]) == (0, 0)
            assert vh_version == 1 and vxc_version == 1  # 槽重建零初始化 ⇒ 版本重置后首写再现 1
            session.push_vh_g(np.asarray(session.vh_g()) + 0.5)
            session.push_vxc_grid(np.asarray(session.vxc_grid()) + 0.25)
            assert pg.potential_version_of(impl, "vh") == 1
            assert pg.potential_version_of(impl, "vxc") == 1
            _act(session, 0, psi)
            assert calls["build"] == 2 and potential_group_descriptor(session)["entries"] == 1

            session.clean()
            descriptor = potential_group_descriptor(session)
            assert descriptor["entries"] == 0 and descriptor["retained_bytes"] == 0
            assert pg.potential_version_of(impl, "vh") is None
            assert pg.potential_version_of(impl, "vxc") is None
            session.setup((np.eye(3) * LENGTH).ravel(), CUTOFF, np.zeros((1, 3)))
            assert potential_group_descriptor(session)["entries"] == 0
            assert pg.potential_version_of(impl, "vh") is None
    finally:
        case.session.clean()


def test_accept_and_rayleigh_ritz_do_not_trip_slot(si_upf: dict, monkeypatch) -> None:
    """⑥ accept_wfc / rayleigh_ritz 不误触势槽、不 bump 势版本；下一 act 仍命中。"""
    case = _nonbox_session(si_upf)
    try:
        session = case.session
        impl = session._impl
        psi = _psi(case, 4, 1)
        session.push_wfc(0, psi)
        with _spy_builds(monkeypatch) as calls:
            _act(session, 0, psi)
            versions = (
                pg.potential_version_of(impl, "vh"),
                pg.potential_version_of(impl, "vxc"),
                pg.potential_version_of(impl, "vloc_lr_write"),
            )
            hits_before, misses_before = _counts(session)
            session.rayleigh_ritz(0, 4)
            session.accept_wfc(0)
            assert (
                pg.potential_version_of(impl, "vh"),
                pg.potential_version_of(impl, "vxc"),
                pg.potential_version_of(impl, "vloc_lr_write"),
            ) == versions
            assert _counts(session) == (hits_before, misses_before)
            _act(session, 0, psi)
            assert calls["build"] == 1 and _counts(session) == (hits_before + 1, misses_before)
    finally:
        case.session.clean()


# ---- 2. ik 单份逐位（nk=2 跨 k0/k1） ------------------------------------------------------


def _two_k_session(si_upf: dict, nband: int = 2):
    """nk=2 编辑路会话（同势跨 k；非盒表达式整批路径）。"""
    session = Session()
    lattice = np.eye(3) * LENGTH
    reciprocal = 2.0 * np.pi * np.linalg.inv(lattice)
    k_cart = np.array([[0.0, 0.0, 0.0], 0.25 * reciprocal[0]], dtype=np.float64)
    basis = enumerate_planewaves(lattice, CUTOFF)
    angular = [int(beta["angular_momentum"]) for beta in si_upf["nonlocal"]["beta"]]
    session.setup(lattice.ravel(), CUTOFF, k_cart)
    session.allocate_eigensolve(nband, 2)
    session.allocate_kb(np.asarray(angular, dtype=np.int32), 1)
    session.allocate_potential()
    session.allocate_rho()
    session.allocate_forces(
        1, [np.asarray(angular, dtype=np.int32)], [int(np.asarray(si_upf["mesh"]["r"]).size)],
        np.array([0], dtype=np.uint8), np.zeros(1, dtype=np.int32), 4.0 * CUTOFF,
    )
    session.push_positions(POSITIONS)
    set_positions_charges(session, POSITIONS, np.array([4.0]))
    init_pwproj_tables(session, [si_upf])
    session.allocate_boxes(np.array([RC]), eta=ETA)
    init_box_cache(session, [si_upf])
    rng = np.random.default_rng(123)
    npt = int(basis["npt"])
    session.push_vh_g((rng.normal(size=npt) + 1j * rng.normal(size=npt)).astype(np.complex128))
    session.push_vxc_grid(rng.normal(size=npt).astype(np.float64))
    session.push_vloc_g((rng.normal(size=npt) + 1j * rng.normal(size=npt)).astype(np.complex128))
    keep_only(session, NONBOX_POT_ITEMS)
    return session


def test_ik_single_copy_bitwise_k_independent(si_upf: dict, monkeypatch) -> None:
    """ik 收敛单份：nk=2 同势跨 k0/k1 的 total_g/V(r) 逐位一致；保留字节单份 vs ×nk 对照。"""
    session = _two_k_session(si_upf, nband=2)
    try:
        assert int(session.nk) == 2
        npt = int(session.ngrid_x) * int(session.ngrid_y) * int(session.ngrid_z)
        with _spy_builds(monkeypatch) as calls:
            for ik in (0, 1):
                rng = np.random.default_rng(400 + ik)
                ng = int(session.wave_count(ik))
                psi = (rng.normal(size=(2, ng)) + 1j * rng.normal(size=(2, ng))).astype(np.complex128)
                psi /= np.linalg.norm(psi, axis=1, keepdims=True)
                _act(session, ik, psi)
        assert calls["build"] == 1  # 跨 k 只建一次（去 ik 单份）
        assert len(calls["grids"]) == 2
        assert np.array_equal(calls["grids"][0], calls["grids"][1])  # k0/k1 的 V(r) 逐位一致
        descriptor = potential_group_descriptor(session)
        assert (descriptor["hits"], descriptor["misses"]) == (1, 1)
        assert descriptor["entries"] == 1
        assert descriptor["entry_bytes"] == 2 * 16 * npt
        assert descriptor["retained_bytes"] == descriptor["entry_bytes"]
        assert descriptor["peak_retained_bytes"] == descriptor["entry_bytes"]
        # 单份 vs ×nk 保留对照：单份 = 1 entry；保留 ik 会占 ×nk = 2×entry_bytes（本卡不保留）。
        assert descriptor["retained_bytes"] * 2 == 2 * descriptor["entry_bytes"]
    finally:
        session.clean()


# ---- 3. 预算（单当前版本 entry；超限拒绝/降级；版本切换即删；保留/峰值分列） ----------------


def test_budget_refuses_over_limit_and_degrades_to_per_act_build(
    si_upf: dict, monkeypatch
) -> None:
    """预算超限：拒绝缓存/降级回退每 act 构建（数值仍逐位等于正常路径）；计数法分列。"""
    normal = _nonbox_session(si_upf)
    degraded = _nonbox_session(si_upf)
    try:
        psi = [
            _psi(normal, 4, seed) for seed in (1, 2)
        ]
        with _spy_builds(monkeypatch) as calls:
            reference_outputs = [_act(normal.session, 0, item) for item in psi]
        assert calls["build"] == 1
        # 预算下调到 entry_bytes − 1 ⇒ 超限拒绝（单 entry 上限不满足）
        entry_bytes = potential_group_descriptor(normal.session)["entry_bytes"]
        monkeypatch.setattr(pg, "potential_group_budget_bytes", lambda _owner: int(entry_bytes) - 1)
        with _spy_builds(monkeypatch) as calls:
            degraded_outputs = [_act(degraded.session, 0, item) for item in psi]
        assert calls["build"] == 2  # 降级：每 act 重建
        descriptor = potential_group_descriptor(degraded.session)
        assert descriptor["entries"] == 0 and descriptor["retained_bytes"] == 0
        assert descriptor["peak_retained_bytes"] == 0
        assert descriptor["refused"] == 2
        assert (descriptor["hits"], descriptor["misses"]) == (0, 2)
        for first, second in zip(reference_outputs, degraded_outputs):
            assert np.array_equal(first, second)  # 降级数值逐位一致
    finally:
        normal.session.clean()
        degraded.session.clean()


def test_version_switch_deletes_old_entry_no_history(si_upf: dict, monkeypatch) -> None:
    """版本切换即删（保留峰值 = 单 entry；旧 V(r) 弱引用可回收，无历史版本保留）。"""
    case = _nonbox_session(si_upf)
    try:
        session = case.session
        psi = _psi(case, 4, 1)
        with _spy_builds(monkeypatch) as calls:
            _act(session, 0, psi)
            assert calls["build"] == 1
            old_ref = calls["refs"][0]
            session.push_vh_g(np.asarray(session.vh_g()) + 0.5)
            _act(session, 0, psi)
            assert calls["build"] == 2
            gc.collect()
            assert old_ref() is None  # 旧 entry 已删（不保留历史版本）
        descriptor = potential_group_descriptor(session)
        assert descriptor["entries"] == 1
        assert descriptor["entry_bytes"] == 2 * 16 * int(case.npt)
        assert descriptor["retained_bytes"] == descriptor["entry_bytes"]
        assert descriptor["peak_retained_bytes"] == descriptor["entry_bytes"]
        assert descriptor["budget_bytes"] == descriptor["entry_bytes"]
    finally:
        case.session.clean()


# ---- 4. 数值等价（命中复用 vs 每 act 重建逐位一致） ---------------------------------------


def test_hit_reuse_bitwise_equals_forced_per_act_rebuild(si_upf: dict, monkeypatch) -> None:
    """命中复用与强制每 act 重建结果逐位一致（同序列编辑路 + 盒路）。"""
    for builder, nband, expected in (
        (_nonbox_session, 4, (2, 1)),
        (_box_session, 2, (5, 1)),
    ):
        cached_case = builder(si_upf)
        forced_case = builder(si_upf)
        try:
            psis = [_psi(cached_case, nband, seed) for seed in (1, 2, 3)]
            cached = [_act(cached_case.session, 0, item) for item in psis]
            assert _counts(cached_case.session) == expected
            with monkeypatch.context() as patch:
                patch.setattr(ek, "potential_group_lookup", lambda _session, _key: None)
                forced = [_act(forced_case.session, 0, item) for item in psis]
            for first, second in zip(cached, forced):
                assert np.array_equal(first, second)
        finally:
            cached_case.session.clean()
            forced_case.session.clean()


# ---- 5/6. 机制 G（ψ 族留 act 域）+ 默认快路径边界 -------------------------------------------


def test_psi_family_stays_act_scoped_and_default_path_untouched(si_upf: dict, monkeypatch) -> None:
    """势组迁出后 act 缓存无势组键；ψ 族仍退出即删；默认快路径不触势组槽。"""
    case = problem(si_upf, nband=2, kb=True, lr=True)
    try:
        session = case.session
        keep_only(
            session,
            [
                ("kb_box", "kb", "box_uniform"),
                ("lr", "vloc_lr", "reciprocal"),
                ("vh", "vh", "reciprocal"),
            ],
        )
        psi = _psi(case, 2, 2)
        with _spy_builds(monkeypatch) as calls:
            _act(session, 0, psi)
        assert calls["build"] == 1
        descriptor = potential_group_descriptor(session)
        assert descriptor["entries"] == 1
        assert not hasattr(session._impl, "_act_scope_cache")  # act 槽退出即删（ψ 族仍 act 域）
        # 默认快路径：reset 回默认表达式后 act 不触势组槽（不读不写、不增 hits/misses）。
        session.edit_operator_expression("reset")
        before = _counts(session)
        with _spy_builds(monkeypatch) as calls:
            _act(session, 0, psi)
        assert calls["build"] == 0
        assert _counts(session) == before
        assert potential_group_descriptor(session)["entries"] == 1
    finally:
        case.session.clean()


def test_write_versions_track_content_and_reset_points(si_upf: dict) -> None:
    """写点版本：内容变才 bump；setup/clean 重置三版本；allocate_potential 仅重置 vh/vxc。"""
    case = _box_session(si_upf)
    try:
        session = case.session
        impl = session._impl
        session.push_vh_g(np.asarray(session.vh_g()).copy())  # 首写事件（基线摘要）
        session.push_vxc_grid(np.asarray(session.vxc_grid()).copy())
        session.push_vloc_lr_g(np.asarray(session.vloc_lr_g()).copy())
        base = (
            pg.potential_version_of(impl, "vh"),
            pg.potential_version_of(impl, "vxc"),
            pg.potential_version_of(impl, "vloc_lr_write"),
        )
        assert base == (1, 1, 1)
        session.push_vh_g(np.asarray(session.vh_g()).copy())
        session.push_vxc_grid(np.asarray(session.vxc_grid()).copy())
        session.push_vloc_lr_g(np.asarray(session.vloc_lr_g()).copy())
        assert (
            pg.potential_version_of(impl, "vh"),
            pg.potential_version_of(impl, "vxc"),
            pg.potential_version_of(impl, "vloc_lr_write"),
        ) == base  # 同值重入不 bump
        session.push_vh_g(np.asarray(session.vh_g()) + 0.3)
        session.push_vxc_grid(np.asarray(session.vxc_grid()) + 0.4)
        table = np.asarray(session.vloc_lr_g(), dtype=np.complex128).copy()
        table[1] += 0.01
        session.push_vloc_lr_g(table)
        after = (
            pg.potential_version_of(impl, "vh"),
            pg.potential_version_of(impl, "vxc"),
            pg.potential_version_of(impl, "vloc_lr_write"),
        )
        assert after == tuple(int(value) + 1 for value in base)
        session.allocate_potential()
        assert pg.potential_version_of(impl, "vh") is None
        assert pg.potential_version_of(impl, "vxc") is None
        assert pg.potential_version_of(impl, "vloc_lr_write") == after[2]  # 仅 vh/vxc 重置
        session.clean()
        assert (
            pg.potential_version_of(impl, "vh"),
            pg.potential_version_of(impl, "vxc"),
            pg.potential_version_of(impl, "vloc_lr_write"),
        ) == (None, None, None)
    finally:
        case.session.clean()
