"""wave-23/C6a+C6b：盒/loc 消费守卫事件化注入门（禁计时断言；哈希/分配用计数法）。

覆盖 C6a（vloc_lr）：
① 改 positions 一位 ⇒ ``require_vloc_lr_g`` 抛（RuntimeError 文本与事件化前一致）；
② 同值重入 ``push_positions`` ⇒ 放行且 vloc_lr 守卫路径 sha256 求值=0（B14 同款
   ``hashlib.sha256`` tool 层 wrap 计数，按调用模块分桶）；
③ ``push_vloc_g`` 改值 ⇒ ``require_vloc_lr_g`` 抛、init 后 ``build_count`` +1；
④ ``setup`` / ``clean`` / ``allocate_forces`` 作废链 ⇒ 版本槽 ``None``（D3 回退分支承接）/重建；
⑤ key 由存串/版本复合、63-bit 非负（codec u64 逐位兼容）；同值写不 bump。

覆盖 C6b（require_boxes declaration_version + require_box_cache box_geometry_version/sphere_version）：
⑥ 改 positions 一位 ⇒ require_boxes / require_box_cache / require_vloc_lr_g 全抛（文本逐字一致）；
⑦ 同值重入（positions/几何三表/球两表/活表）⇒ 不 bump、放行；declaration/geometry/sphere/vloc
   版本路径 sha256=0（positions 内容指纹保留 1×/require_boxes 调用）；
⑧ push_box_grid_origin 改值 ⇒ box_geometry_version +1 + require_box_cache 抛；同值/weights/mask 不 bump；
⑨ push_box_spherical_points/weights 改值 ⇒ sphere_version +1 + 球守卫抛（新维，闭盲区）；s2_key 不变；
⑩ setup/clean 作废三计数器（allocate_forces/allocate_potential 不作废）；D3 回退内容分支；
⑪ accept_wfc / rayleigh_ritz 不误触盒守卫；
⑫ nspin=2 ``_push_concatenated_bands`` 同值重推 ⇒ require_boxes 放行、盒几何不作废；
⑬ allocate_boxes 同值短路（C2）不 bump 版本。
"""

from __future__ import annotations

import hashlib
import sys

import numpy as np
import pytest

import resident_blocks_cases as cases
from adm.io import read_upf
from adm.session import (
    Session,
    init_box_cache,
    init_pwproj_tables,
    init_vloc_lr_g,
    set_positions_charges,
    vloc_lr_g_descriptor,
)
from adm.session import _box_cache as box_cache_module
from adm.session import _vloc_lr as vloc_lr_module
from adm.session._box_cache import require_box_cache
from adm.session._boxes import (
    _boxes_ready,
    box_geometry_version_of,
    bump_declaration_version,
    declaration_version_of,
    require_boxes,
    reset_box_versions,
    sphere_version_of,
)
from adm.session._boxes import residency as boxes_residency
from adm.session._boxes.geometry import positions_fingerprint, positions_version_of
from adm.session._reference_spin import _push_concatenated_bands
from adm.session._vloc_lr import _vloc_lr_key, _vloc_lr_parts, require_vloc_lr_g

pytest.importorskip("adm._core", reason="需要 C++ 扩展 adm._core（cmake --build build-py）")

_POSITIONS_ERROR = (
    "盒缓存表（S2）positions 指纹与当前 positions 代际不符（原子位置已变）：固定锚盒几何不变"
    "（box_points 仍有效），请重新调 init_box_cache(species_bag) 刷新 S2 数值（禁静默消费过期缓存）"
)
_DECLARATION_ERROR = (
    "盒几何槽的格点声明指纹与当前声明不符（rc / eta / refine / margin / 全局网格 / 晶格"
    "任一变化）：请重新调 allocate_boxes(rc_by_species, eta=15.0, "
    "box_refine_by_species=…, box_margin=…) 重建盒几何（禁静默重建/陈旧几何消费）"
)
_GEOMETRY_ERROR = (
    "盒几何表（box_grid_origin/spacing/shape）被改写且与盒缓存表不符：请重新调 "
    "allocate_boxes(...) + init_box_cache(species_bag)（禁静默消费过期缓存）"
)
_SPHERE_ERROR = (
    "球格点表（box_spherical_points/weights）被改写且与盒缓存表不符：请重新调 "
    "allocate_boxes(...) + init_box_cache(species_bag)（禁静默消费过期球格点缓存）"
)


def _prepare_chain(session: Session, upf: dict) -> None:
    """完整 setup 链（含球格点两表 + 盒缓存 S1/S2 + vloc_g push）。"""
    angular = cases.angular(upf)
    nmesh = int(np.asarray(upf["mesh"]["r"]).size)
    session.setup((np.eye(3) * cases.LATTICE).ravel(), cases.CUTOFF, np.zeros((1, 3)))
    session.allocate_eigensolve(2, 2)
    session.allocate_kb(angular, 1)
    session.allocate_rho()
    session.allocate_potential()
    session.allocate_forces(
        1, [angular], [nmesh], np.array([0], dtype=np.uint8), np.zeros(1, dtype=np.int32), 4.0
    )
    set_positions_charges(session, cases.POSITIONS.copy(), np.array([4.0]))
    init_pwproj_tables(session, [upf])
    session.allocate_boxes(
        np.array([cases.RC]),
        eta=cases.ETA,
        spherical_radial_order=6,
        spherical_angular_order=7,
    )
    init_box_cache(session, [upf])
    session.push_vloc_g(cases.vloc_g_c(session, [upf], cases.POSITIONS, np.zeros(1, dtype=np.int32)))


def _spherical_session(upf: dict) -> Session:
    session = Session()
    _prepare_chain(session, upf)
    return session


def _box_versions(impl: object) -> tuple[int | None, int | None, int | None]:
    """三新计数器现值元组（declaration / box_geometry / sphere）。"""
    return (declaration_version_of(impl), box_geometry_version_of(impl), sphere_version_of(impl))


def _allocate_forces(session, upf: dict) -> None:
    nmesh = int(np.asarray(upf["mesh"]["r"]).size)
    presence = np.array([1 if upf["nlcc"] is not None else 0], dtype=np.uint8)
    session.allocate_forces(
        1, [cases.angular(upf)], [nmesh], presence, np.zeros(1, dtype=np.int32), 4.0
    )


def _vloc_g_values(session) -> np.ndarray:
    """从当前 vloc_g 复制一份（确定性同源）。"""
    return np.asarray(session.vloc_g(), dtype=np.complex128).copy()


def test_positions_change_raises_guard_and_bumps_version() -> None:
    """注入①：改 positions 一位 ⇒ positions_version +1、key 变、require_vloc_lr_g 抛。"""
    upf = read_upf(cases.SI_UPF)
    session = cases.dense_session(upf)
    try:
        impl = session._impl
        init_vloc_lr_g(session, "mask")
        boxes = require_box_cache(session)
        before_key, before = _vloc_lr_key(session, boxes, impl)
        require_vloc_lr_g(session)  # 基线放行

        moved = np.asarray(session.positions(), dtype=np.float64).copy()
        moved[0, 0] += 0.125
        session.push_positions(moved)
        assert positions_version_of(impl) == int(before["positions_version"]) + 1
        after_key, after = _vloc_lr_key(session, boxes, impl)
        assert after["positions_version"] != before["positions_version"]
        assert after_key != before_key
        # 事件化前后同序列错误文本一致（盒几何守卫先拦，C6b 前仍报 positions 指纹）
        with pytest.raises(RuntimeError, match="positions 指纹"):
            require_vloc_lr_g(session)
    finally:
        session.close()


def test_same_value_positions_reentry_passes_with_zero_vloc_sha256(monkeypatch) -> None:
    """注入②：同值重入 push_positions ⇒ 不 bump、放行且 vloc_lr 守卫路径 sha256 求值=0。"""
    upf = read_upf(cases.SI_UPF)
    session = cases.dense_session(upf)
    try:
        impl = session._impl
        init_vloc_lr_g(session, "mask")
        before_version = positions_version_of(impl)
        assert before_version is not None

        same = np.asarray(session.positions(), dtype=np.float64).copy()
        session.push_positions(same)  # 同值重入：内容未变 ⇒ 不 bump
        assert positions_version_of(impl) == before_version

        counts = {"vloc_sha256": 0, "complex_fp": 0}
        real_sha = hashlib.sha256

        def counting_sha256(*args, **kwargs):
            frame = sys._getframe(1)
            filename = frame.f_code.co_filename.replace("\\", "/")
            if filename.endswith("adm/session/_vloc_lr.py"):
                counts["vloc_sha256"] += 1
            return real_sha(*args, **kwargs)

        real_cfp = vloc_lr_module.complex_fingerprint

        def counting_cfp(values):
            counts["complex_fp"] += 1
            return real_cfp(values)

        monkeypatch.setattr(hashlib, "sha256", counting_sha256)
        monkeypatch.setattr(vloc_lr_module, "complex_fingerprint", counting_cfp)

        require_vloc_lr_g(session)  # 放行
        assert counts["vloc_sha256"] == 0  # vloc_lr 守卫路径零 sha256（禁计时断言）
        assert counts["complex_fp"] == 0  # 不再每 act 现算 vloc_g 内容哈希
        assert init_vloc_lr_g(session, "mask")["build_count"] == 1  # 同 key 跳过重算
    finally:
        session.close()


def test_vloc_g_push_change_raises_and_rebuilds() -> None:
    """注入③：push_vloc_g 改值 ⇒ require_vloc_lr_g 抛、init 后 build_count+1；同值不重算。"""
    upf = read_upf(cases.SI_UPF)
    session = cases.dense_session(upf)
    try:
        first = init_vloc_lr_g(session, "mask")
        assert first["build_count"] == 1

        session.push_vloc_g(_vloc_g_values(session))  # 同值写：摘要不变 ⇒ 跳过重算
        assert init_vloc_lr_g(session, "mask")["build_count"] == 1
        require_vloc_lr_g(session)

        changed = _vloc_g_values(session)
        changed[0] += 1.0
        session.push_vloc_g(changed)
        with pytest.raises(RuntimeError, match="失效指纹"):
            require_vloc_lr_g(session)
        rebuilt = init_vloc_lr_g(session, "mask")
        assert rebuilt["build_count"] == 2
        assert rebuilt["vloc_g_fingerprint"] != first["vloc_g_fingerprint"]
        require_vloc_lr_g(session)
    finally:
        session.close()


def test_invalidation_chain_resets_version_slot_and_rebuilds() -> None:
    """注入④：allocate_forces/setup/clean 作废版本槽（None ⇒ D3 回退分支承接）并可重建。"""
    upf = read_upf(cases.SI_UPF)
    session = cases.dense_session(upf)
    try:
        impl = session._impl
        first = init_vloc_lr_g(session, "mask")
        assert first["build_count"] == 1
        assert positions_version_of(impl) is not None
        boxes = require_box_cache(session)  # 含 s1_key 的盒缓存描述符

        # allocate_forces：版本槽与快照同位作废 ⇒ 回退分支（内容哈希）承接
        _allocate_forces(session, upf)
        assert impl._positions_snapshot is None
        assert positions_version_of(impl) is None
        fallback = _vloc_lr_parts(session, boxes, impl)
        assert fallback["positions_version"] is None
        assert fallback["positions_fingerprint"] == positions_fingerprint(
            np.asarray(session.positions(), dtype=np.float64)
        )
        with pytest.raises(RuntimeError):
            require_vloc_lr_g(session)

        # 重新写点 positions（快照 None ⇒ 必 bump）并重建链 ⇒ 重算
        moved = cases.POSITIONS + 0.1
        session.push_positions(moved)
        assert positions_version_of(impl) == 1
        session.allocate_boxes(np.array([cases.RC]), eta=cases.ETA)
        init_box_cache(session, [upf])
        session.push_vloc_g(cases.vloc_g_c(session, [upf], moved, np.zeros(1, dtype=np.int32)))
        second = init_vloc_lr_g(session, "mask")
        assert second["build_count"] == 2
        require_vloc_lr_g(session)

        # clean / setup：版本槽作废
        session.clean()
        assert positions_version_of(impl) is None
        with pytest.raises(RuntimeError, match="allocate_boxes"):
            require_vloc_lr_g(session)
        cases.prepare(session, [upf], cases.POSITIONS, np.zeros(1, dtype=np.int32))
        assert positions_version_of(impl) == 1
        rebuilt_after_setup = init_vloc_lr_g(session, "mask")
        assert rebuilt_after_setup["positions_version"] == 1
        assert vloc_lr_g_descriptor(session)["positions_version"] == 1
    finally:
        session.close()


def test_vloc_lr_key_63bit_and_version_tracking() -> None:
    """key 复合兼容：63-bit 非负、同值写分量/key 不变、改值版本+1 且 key 变。"""
    upf = read_upf(cases.SI_UPF)
    session = cases.dense_session(upf)
    try:
        impl = session._impl
        descriptor = init_vloc_lr_g(session, "mask")
        boxes = require_box_cache(session)
        key_a, parts_a = _vloc_lr_key(session, boxes, impl)
        assert 0 <= key_a < (1 << 63)
        assert key_a == int(descriptor["key"])
        assert parts_a["positions_version"] == descriptor["positions_version"]

        same = np.asarray(session.positions(), dtype=np.float64).copy()
        session.push_positions(same)
        key_b, parts_b = _vloc_lr_key(session, boxes, impl)
        assert key_b == key_a and parts_b == parts_a

        moved = same.copy()
        moved[0, 0] += 0.2
        session.push_positions(moved)
        key_c, parts_c = _vloc_lr_key(session, boxes, impl)
        assert 0 <= key_c < (1 << 63)
        assert parts_c["positions_version"] == parts_a["positions_version"] + 1
        assert key_c != key_a
    finally:
        session.close()


# ---- wave-23/C6b：H5 require_boxes + require_box_cache 事件化 + 球表盲区闭合 ----


def test_positions_change_raises_three_box_guards_with_same_text() -> None:
    """注入⑥：改 positions 一位 ⇒ require_boxes 放行（D4 固定锚几何不变）；两 S2 守卫抛同文本。"""
    upf = read_upf(cases.SI_UPF)
    session = _spherical_session(upf)
    try:
        init_vloc_lr_g(session, "mask")
        require_boxes(session)
        require_box_cache(session)
        require_vloc_lr_g(session)
        moved = np.asarray(session.positions(), dtype=np.float64).copy()
        moved[0, 0] += 0.125
        session.push_positions(moved)
        assert require_boxes(session)["nbox"] == 1  # 固定锚几何不变 ⇒ 几何锚守卫放行
        for guard in (require_box_cache, require_vloc_lr_g):
            with pytest.raises(RuntimeError) as captured:
                guard(session)
            assert str(captured.value) == _POSITIONS_ERROR
    finally:
        session.close()


def test_same_value_reentry_passes_with_zero_version_path_sha256(monkeypatch) -> None:
    """注入⑦：同值重入不 bump、放行；declaration/geometry/sphere/vloc 版本路径零 sha256。"""
    upf = read_upf(cases.SI_UPF)
    session = _spherical_session(upf)
    try:
        impl = session._impl
        init_vloc_lr_g(session, "mask")
        versions = (*_box_versions(impl), positions_version_of(impl))
        assert all(value is not None for value in versions)
        session.push_positions(np.asarray(session.positions(), dtype=np.float64).copy())
        session.push_box_grid_origin(np.asarray(session.box_grid_origin(), dtype=np.float64).copy())
        session.push_box_grid_spacing(np.asarray(session.box_grid_spacing(), dtype=np.float64).copy())
        session.push_box_grid_shape(np.asarray(session.box_grid_shape(), dtype=np.float64).copy())
        session.push_box_spherical_points(
            np.asarray(session.box_spherical_points(), dtype=np.float64).copy()
        )
        session.push_box_spherical_weights(
            np.asarray(session.box_spherical_weights(), dtype=np.float64).copy()
        )
        session.push_box_grid_weights(np.asarray(session.box_grid_weights(), dtype=np.float64).copy())
        assert (
            declaration_version_of(impl),
            box_geometry_version_of(impl),
            sphere_version_of(impl),
            positions_version_of(impl),
        ) == versions

        counts = {"geometry.py": 0, "residency.py": 0, "_box_cache.py": 0, "_vloc_lr.py": 0}
        real_sha = hashlib.sha256

        def counting_sha256(*args, **kwargs):
            filename = sys._getframe(1).f_code.co_filename.replace("\\", "/")
            for bucket in counts:
                if filename.endswith(f"adm/session/{bucket}") or filename.endswith(
                    f"adm/session/_boxes/{bucket}"
                ):
                    counts[bucket] += 1
            return real_sha(*args, **kwargs)

        calls = {"declaration_fp": 0, "geometry_key": 0, "sphere_fallback": 0}
        real_decl = boxes_residency.grid_declaration_fingerprint
        real_geo = box_cache_module._geometry_key
        real_sph = boxes_residency._build_spherical

        def counting_decl(*args, **kwargs):
            calls["declaration_fp"] += 1
            return real_decl(*args, **kwargs)

        def counting_geo(sess):
            calls["geometry_key"] += 1
            return real_geo(sess)

        def counting_sph(*args, **kwargs):
            calls["sphere_fallback"] += 1
            return real_sph(*args, **kwargs)

        monkeypatch.setattr(hashlib, "sha256", counting_sha256)
        monkeypatch.setattr(boxes_residency, "grid_declaration_fingerprint", counting_decl)
        monkeypatch.setattr(box_cache_module, "_geometry_key", counting_geo)
        monkeypatch.setattr(boxes_residency, "_build_spherical", counting_sph)

        require_boxes(session)  # 几何锚守卫放行（positions_version O(1) 比对 ⇒ 零 sha256）
        require_box_cache(session)
        require_vloc_lr_g(session)  # 嵌套 require_box_cache → require_boxes
        assert counts == {"geometry.py": 0, "residency.py": 0, "_box_cache.py": 0, "_vloc_lr.py": 0}
        assert calls == {"declaration_fp": 0, "geometry_key": 0, "sphere_fallback": 0}
    finally:
        session.close()


def test_geometry_push_guard_semantics_and_live_tables() -> None:
    """注入⑧：push_box_grid_origin 改值 ⇒ 几何版本 +1 + require_box_cache 抛（文本逐字一致）；
    同值写回 / weights / mask 活表不 bump 不误报。"""
    upf = read_upf(cases.SI_UPF)
    session = _spherical_session(upf)
    try:
        impl = session._impl
        geometry_before = box_geometry_version_of(impl)
        declaration_before = declaration_version_of(impl)
        sphere_before = sphere_version_of(impl)
        require_box_cache(session)
        origin = np.asarray(session.box_grid_origin(), dtype=np.float64).copy()
        session.push_box_grid_origin(origin + 0.1)
        assert box_geometry_version_of(impl) == geometry_before + 1
        assert declaration_version_of(impl) == declaration_before
        assert sphere_version_of(impl) == sphere_before
        require_boxes(session)  # 声明 / positions 未变 ⇒ B1 守卫仍放行
        with pytest.raises(RuntimeError) as captured:
            require_box_cache(session)
        assert str(captured.value) == _GEOMETRY_ERROR
        init_box_cache(session, [upf])
        assert require_box_cache(session)["box_geometry_version"] == geometry_before + 1
        session.push_box_grid_origin(np.asarray(session.box_grid_origin(), dtype=np.float64).copy())
        assert box_geometry_version_of(impl) == geometry_before + 1
        require_box_cache(session)
        session.push_box_grid_weights(np.asarray(session.box_grid_weights(), dtype=np.float64) * 0.5)
        session.push_box_grid_mask(np.asarray(session.box_grid_mask(), dtype=np.float64) * 0.5)
        assert box_geometry_version_of(impl) == geometry_before + 1
        require_box_cache(session)
    finally:
        session.close()


def test_sphere_version_guard_closes_blind_spot_and_keeps_s2_key() -> None:
    """注入⑨（新维，闭 I11 1.1 盲区）：push 球点/权改值 ⇒ sphere_version +1 + 球守卫显式抛；
    重 init_box_cache 后可消费；sphere_version 不入 s2_key（H23/C1 键不变）。"""
    upf = read_upf(cases.SI_UPF)
    session = _spherical_session(upf)
    try:
        impl = session._impl
        init_vloc_lr_g(session, "mask")
        sphere_before = sphere_version_of(impl)
        geometry_before = box_geometry_version_of(impl)
        first = require_box_cache(session)
        points = np.asarray(session.box_spherical_points(), dtype=np.float64).copy()
        session.push_box_spherical_points(points + np.array([0.017, 0.0, 0.0]))
        assert sphere_version_of(impl) == sphere_before + 1
        assert box_geometry_version_of(impl) == geometry_before
        for guard in (require_box_cache, require_vloc_lr_g):
            with pytest.raises(RuntimeError) as captured:
                guard(session)
            assert str(captured.value) == _SPHERE_ERROR
        init_box_cache(session, [upf])
        descriptor = require_box_cache(session)
        assert descriptor["sphere_version"] == sphere_before + 1
        assert descriptor["s2_key"] == first["s2_key"]
        weights = np.asarray(session.box_spherical_weights(), dtype=np.float64).copy()
        session.push_box_spherical_weights(weights * (1.0 + 1e-12))
        assert sphere_version_of(impl) == sphere_before + 2
        with pytest.raises(RuntimeError) as captured:
            require_box_cache(session)
        assert str(captured.value) == _SPHERE_ERROR
        init_box_cache(session, [upf])
        require_box_cache(session)
        session.push_box_spherical_weights(
            np.asarray(session.box_spherical_weights(), dtype=np.float64).copy()
        )
        assert sphere_version_of(impl) == sphere_before + 2
        require_box_cache(session)
    finally:
        session.close()


def test_setup_clean_reset_and_allocate_keeps_box_versions(monkeypatch) -> None:
    """注入⑩：setup/clean 作废三计数器；allocate_forces/allocate_potential 不作废（§0.1）；
    版本槽 None ⇒ D3 内容回退分支。"""
    upf = read_upf(cases.SI_UPF)
    session = _spherical_session(upf)
    try:
        impl = session._impl
        versions = _box_versions(impl)
        assert all(value is not None for value in versions)
        session.allocate_potential()
        _allocate_forces(session, upf)
        set_positions_charges(session, cases.POSITIONS.copy(), np.array([4.0]))  # 同值重填
        assert _box_versions(impl) == versions
        assert _boxes_ready(impl) is True
        assert session.box_cache_ready is True
        require_boxes(session)
        require_box_cache(session)

        session.clean()
        assert _box_versions(impl) == (None, None, None)
        assert _boxes_ready(impl) is False
        with pytest.raises(RuntimeError, match="allocate_boxes"):
            require_boxes(session)

        session.setup((np.eye(3) * cases.LATTICE).ravel(), cases.CUTOFF, np.zeros((1, 3)))
        assert _box_versions(impl) == (None, None, None) and _boxes_ready(impl) is False
        _prepare_chain(session, upf)
        assert _box_versions(impl) == (1, 1, 1)
        require_boxes(session)
        require_box_cache(session)

        calls = {"declaration_fp": 0, "geometry_key": 0, "sphere_build": 0}
        real_decl = boxes_residency.grid_declaration_fingerprint
        real_geo = box_cache_module._geometry_key
        real_sph = boxes_residency._build_spherical

        def counting_decl(*args, **kwargs):
            calls["declaration_fp"] += 1
            return real_decl(*args, **kwargs)

        def counting_geo(sess):
            calls["geometry_key"] += 1
            return real_geo(sess)

        def counting_sph(*args, **kwargs):
            calls["sphere_build"] += 1
            return real_sph(*args, **kwargs)

        monkeypatch.setattr(boxes_residency, "grid_declaration_fingerprint", counting_decl)
        monkeypatch.setattr(box_cache_module, "_geometry_key", counting_geo)
        monkeypatch.setattr(boxes_residency, "_build_spherical", counting_sph)
        reset_box_versions(impl)  # 模拟旧描述符代/未接线：版本槽 None，就绪位仍在
        require_boxes(session)
        require_box_cache(session)
        assert calls["declaration_fp"] >= 1
        assert calls["geometry_key"] == 1
        assert calls["sphere_build"] == 1
    finally:
        session.close()


def test_accept_and_rayleigh_ritz_do_not_trip_box_guards() -> None:
    """注入⑪：accept_wfc / rayleigh_ritz 不误触盒守卫、不 bump 盒版本。"""
    upf = read_upf(cases.SI_UPF)
    session = _spherical_session(upf)
    try:
        impl = session._impl
        versions = _box_versions(impl)
        session.hpsi(0, None, None)
        session.rayleigh_ritz(0, 2)
        session.accept_wfc(0)
        assert _box_versions(impl) == versions
        assert _boxes_ready(impl) is True
        assert session.box_cache_ready is True
        require_boxes(session)
        require_box_cache(session)
    finally:
        session.close()


def test_nspin2_same_value_positions_reentry_keeps_box_geometry() -> None:
    """回归（§0.2）：_push_concatenated_bands 重调 allocate_forces + 同值重填 positions 后
    require_boxes / require_box_cache 放行，盒几何/球表/缓存就绪位不作废。"""
    upf = read_upf(cases.SI_UPF)
    session = _spherical_session(upf)
    try:
        impl = session._impl
        versions = _box_versions(impl)
        positions_version_before = positions_version_of(impl)
        table_count = session.box_table_build_count
        ng = int(session.map_wave(0).ngmax)
        staged = {
            "nband": 2,
            "expansion_factor": 2,
            "positions": cases.POSITIONS.copy(),
            "angular_by_species": [cases.angular(upf)],
            "species": [upf],
            "presence": np.array([0], dtype=np.uint8),
            "species_index": np.zeros(1, dtype=np.int32),
            "cutoff_hartree": cases.CUTOFF,
            "nspin": 2,
        }
        generation = {
            "wfc": [
                [np.zeros((2, ng), dtype=np.complex128)],
                [np.zeros((2, ng), dtype=np.complex128)],
            ],
            "number_of_bands": [[1], [1]],
        }
        _push_concatenated_bands(session, staged, generation)
        # allocate_forces 重置 positions_version None，同值重填又 bump 回旧值（版本值 ABA 面）⇒
        # require_boxes 靠保留的 positions 内容指纹放行（§0.2 裁决）。
        assert positions_version_of(impl) == positions_version_before
        assert _box_versions(impl) == versions
        assert _boxes_ready(impl) is True
        assert session.box_cache_ready is True
        require_boxes(session)
        require_box_cache(session)
        init_box_cache(session, [upf])
        assert session.box_table_build_count == table_count  # 盒几何不作废、S2 同键不重建
    finally:
        session.close()


def test_declaration_version_drift_raises_exact_text() -> None:
    """声明分量事件化：declaration_version 漂移（描述符记账落后）⇒ 两守卫抛同文本（逐字一致）。"""
    upf = read_upf(cases.SI_UPF)
    session = _spherical_session(upf)
    try:
        bump_declaration_version(session._impl)
        for guard in (require_boxes, require_box_cache):
            with pytest.raises(RuntimeError) as captured:
                guard(session)
            assert str(captured.value) == _DECLARATION_ERROR
    finally:
        session.close()


def test_allocate_boxes_same_value_short_circuit_does_not_bump(monkeypatch) -> None:
    """行为门（C2 同值短路）：allocate_boxes 同声明重入 ⇒ 不重建、三计数器不 bump。"""
    upf = read_upf(cases.SI_UPF)
    session = _spherical_session(upf)
    try:
        impl = session._impl
        versions = _box_versions(impl)
        builds = {"count": 0}
        real_build = boxes_residency._build_geometry

        def counting_build(*args, **kwargs):
            builds["count"] += 1
            return real_build(*args, **kwargs)

        monkeypatch.setattr(boxes_residency, "_build_geometry", counting_build)
        session.allocate_boxes(
            np.array([cases.RC]),
            eta=cases.ETA,
            spherical_radial_order=6,
            spherical_angular_order=7,
        )
        assert builds["count"] == 0
        assert _box_versions(impl) == versions
        require_boxes(session)
        require_box_cache(session)
    finally:
        session.close()
