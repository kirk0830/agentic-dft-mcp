"""wave-23/H23：球格点 setup-once（H2 C++ 球表内容键 + H3 Python memo/同值短路）。

覆盖（卡面验收硬门 1-6；**计数法，禁计时断言**）：

1. **计数**（离子步链：positions 变 / 球声明不变）：s1_spline **+0**、β·Y 球表 build **+0**、
   ``prepare_box_spherical`` 重推 **+0**、``build_spherical_grid`` 调用 **+0**（spy）；
   uniform S2 重建 **+1**（C3 不可省底，如实保留）。
2. **失效注入**：阶数改一位 / rc 改一位 / β 表 ×(1+1e-12) / 直改 ``box_spherical_points`` 一位
   ⇒ 球表**必重建**（含直改球点/权的内容键覆盖，I11 风险 1.1）。
3. **逐位**：短路开/关 × 三离子步链，全部驻留表（含球两表 + β·Y 球表）+ ``kb_box_spherical``
   becp/能量 ``np.array_equal``。
4. **生命周期不外延**：新 setup 后球表就绪位必 False；无新增驻留槽字节（描述符字节口径不变）。
5. **活表保留语义**：直改 β·Y 球表后普通离子步跨步保留（内容键不变）；直改球点/权两表改变
   内容键 ⇒ 下次 ``init_box_cache`` 按活内容重建球表；``allocate_boxes`` 同值短路发现被改即重推。

导入顺序：``numpy`` 先于 ``adm``。
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np  # noqa: I001

REPO_ROOT = Path(__file__).resolve().parents[2]
for _extra in (REPO_ROOT / "python", REPO_ROOT / "tests" / "python"):
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

import pytest  # noqa: E402

pytest.importorskip("adm._core", reason="需要 C++ 扩展 adm._core（cmake --build build-py）")

from adm.io import read_upf  # noqa: E402
from adm.session import (  # noqa: E402
    Session,
    init_box_cache,
    init_gplusk_ekin_kb,
    set_positions_charges,
)
from adm.session import _staging  # noqa: E402
from adm.session._boxes import geometry as boxes_geometry  # noqa: E402
from adm.session._boxes import residency as boxes_residency  # noqa: E402
from adm.session._expression_box import (  # noqa: E402
    _kb_becp_spherical,
    _psi_spherical,
)
from adm.session._layout import wave_rows  # noqa: E402

DATA = REPO_ROOT / "tests" / "data" / "Si.pz-n-nc.UPF"
LATTICE = 8.0
CUTOFF = 1.0
RC = 2.5
ETA = 15.0
POSITIONS = np.array([[4.0, 4.0, 4.0]])
SPHERICAL_ORDERS = (6, 7)


@pytest.fixture(scope="module")
def si_upf() -> dict:
    return read_upf(DATA)


def _angular(upf: dict) -> np.ndarray:
    return np.array(
        [int(beta["angular_momentum"]) for beta in upf["nonlocal"]["beta"]], dtype=np.int32
    )


def _chain_session(upf: dict) -> Session:
    """完整 setup 链（含球格点两表 + 盒缓存 S1/S2；到 init_box_cache）。"""
    angular = _angular(upf)
    nmesh = int(np.asarray(upf["mesh"]["r"]).size)
    session = Session()
    session.setup((np.eye(3) * LATTICE).ravel(), CUTOFF, np.zeros((1, 3)))
    session.allocate_eigensolve(2, 2)
    session.allocate_kb(angular, 1)
    session.allocate_potential()
    session.allocate_rho()
    session.allocate_forces(
        1, [angular], [nmesh], np.array([0], dtype=np.uint8), np.zeros(1, dtype=np.int32), 4.0
    )
    set_positions_charges(session, POSITIONS.copy(), np.array([4.0]))
    init_gplusk_ekin_kb(session, [upf], np.zeros(1, dtype=np.int32), POSITIONS, np.zeros((1, 3)))
    session.allocate_boxes(
        np.array([RC]),
        eta=ETA,
        spherical_radial_order=SPHERICAL_ORDERS[0],
        spherical_angular_order=SPHERICAL_ORDERS[1],
    )
    init_box_cache(session, [upf])
    return session


def _ion_step(session: Session, upf: dict, shift: float) -> None:
    """一个离子步的既有链：写位置 → KB/pwproj 备料 → 盒几何（含球）→ 盒缓存。"""
    positions = POSITIONS + shift
    set_positions_charges(session, positions, np.array([4.0]))
    init_gplusk_ekin_kb(session, [upf], np.zeros(1, dtype=np.int32), positions, np.zeros((1, 3)))
    session.allocate_boxes(
        np.array([RC]),
        eta=ETA,
        spherical_radial_order=SPHERICAL_ORDERS[0],
        spherical_angular_order=SPHERICAL_ORDERS[1],
    )
    init_box_cache(session, [upf])


def _counters(session: Session) -> dict[str, int]:
    """C++ 侧单调重建计数（计数法证据的唯一来源；禁计时；不要求缓存就绪）。"""
    context = session._impl._context
    return {
        "s1_spline": int(context.box_spline_build_count),
        "s2_table": int(context.box_table_build_count),
        "spherical_table": int(context.spherical_table_build_count),
    }


def _deltas(before: dict[str, int], after: dict[str, int]) -> dict[str, int]:
    return {key: after[key] - before[key] for key in before}


def _fixed_psi(session: Session, nband: int = 2) -> np.ndarray:
    rows = np.asarray(wave_rows(session, 0), dtype=np.int64).reshape(-1)
    generator = np.random.default_rng(20261220)
    values = generator.normal(size=(nband, rows.size)) + 1j * generator.normal(
        size=(nband, rows.size)
    )
    return values / np.linalg.norm(values, axis=1, keepdims=True)


def _kb_box_spherical_act(session: Session, psi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``kb_box_spherical`` 单一叶子 act：返回 (hpsi 输出, becp)。"""
    for name in ("vxc", "vh", "vloc", "kb"):
        session.edit_operator_expression("remove", name=name)
    session.edit_operator_expression("add", name="kb_box", kind="kb", strategy="box_spherical")
    try:
        out = np.zeros_like(psi)
        session.hpsi(0, psi, out)
    finally:
        session.edit_operator_expression("reset")
    descriptor = session.box_cache_descriptor()
    points = _psi_spherical(session, session._impl, 0, psi, descriptor)
    becp, _projectors = _kb_becp_spherical(
        session, 0, points, descriptor, session.box_spherical_weights()
    )
    return out, becp


def _resident_snapshot(session: Session) -> dict[str, bytes]:
    """全部驻留大表逐位快照（tobytes 精确比较）。"""
    return {
        "origin": np.asarray(session.box_grid_origin(), np.float64).tobytes(),
        "spacing": np.asarray(session.box_grid_spacing(), np.float64).tobytes(),
        "shape": np.asarray(session.box_grid_shape(), np.float64).tobytes(),
        "weights": np.asarray(session.box_grid_weights(), np.float64).tobytes(),
        "mask": np.asarray(session.box_grid_mask(), np.float64).tobytes(),
        "spherical_points": np.asarray(session.box_spherical_points(), np.float64).tobytes(),
        "spherical_weights": np.asarray(session.box_spherical_weights(), np.float64).tobytes(),
        "beta_y_uniform": np.asarray(session.box_beta_y_uniform(), np.float64).tobytes(),
        "beta_y_spherical": np.asarray(session.box_beta_y_spherical(), np.float64).tobytes(),
        "short_values": np.asarray(session.box_short_values(), np.float64).tobytes(),
        "upload_weights": np.asarray(session.box_upload_weights(), np.float64).tobytes(),
        "upload_offsets": np.asarray(session.box_upload_offsets(), np.float64).tobytes(),
        "spherical_upload_weights": np.asarray(
            session.spherical_upload_weights(), np.float64
        ).tobytes(),
        "spherical_upload_offsets": np.asarray(
            session.spherical_upload_offsets(), np.float64
        ).tobytes(),
        "pwproj_radial": np.asarray(session.pwproj_radial(0), np.float64).tobytes(),
        "pwproj_grid_radius": np.asarray(session.pwproj_grid_radius(0), np.float64).tobytes(),
        "pwproj_grid_weights": np.asarray(session.pwproj_grid_weights(0), np.float64).tobytes(),
        "kb_p0": np.asarray(session.kb_p(0), np.complex128).tobytes(),
    }


def _bytes_evidence(session: Session) -> dict[str, int]:
    """描述符口径的驻留字节记账（证明无新增驻留槽字节）。"""
    boxes = session.boxes_descriptor()
    cache = session.box_cache_descriptor()
    npoint = int(boxes["grid_npoint"])
    nbox = int(boxes["nbox"])
    return {
        "boxes_tables": 8 * (2 * npoint + 9 * nbox),
        "s1_s2_cache": int(cache["cache_bytes"]),
        "spherical_cache": int(cache["spherical_cache_bytes"]),
        "spherical_s1_s2_cache": int(cache["cache_bytes"]) + int(cache["spherical_cache_bytes"]),
    }


# --------------------------------------------------------------------------- 门 1：计数


def test_ion_step_chain_skips_spherical_and_keeps_uniform_s2(si_upf: dict, monkeypatch) -> None:
    """离子步链（positions 变 / 球声明不变）：球表/重推/重算 +0，uniform S2 +1。"""
    import adm.scf.quadrature as quadrature_mod  # noqa: PLC0415

    session = _chain_session(si_upf)
    try:
        context = session._impl._context
        spies = {"build_spherical_grid": 0, "prepare_box_spherical": 0}
        original_grid = quadrature_mod.build_spherical_grid

        def counting_grid(*args, **kwargs):
            spies["build_spherical_grid"] += 1
            return original_grid(*args, **kwargs)

        original_push = boxes_residency._push_spherical_threads

        def counting_push(*args, **kwargs):
            spies["prepare_box_spherical"] += 1
            return original_push(*args, **kwargs)

        monkeypatch.setattr(quadrature_mod, "build_spherical_grid", counting_grid)
        monkeypatch.setattr(boxes_residency, "_push_spherical_threads", counting_push)
        points_address = np.asarray(context.box_spherical_points()).ctypes.data
        before = _counters(session)
        _ion_step(session, si_upf, 0.25)
        delta = _deltas(before, _counters(session))
        print(f"H23_ION_STEP_DELTA {delta} SPIES {spies}")
        assert delta == {"s1_spline": 0, "s2_table": 1, "spherical_table": 0}
        assert spies == {"build_spherical_grid": 0, "prepare_box_spherical": 0}
        # 同值短路=不换槽：球点驻留缓冲地址不变（prepare_box_spherical 未被调用）。
        assert np.asarray(context.box_spherical_points()).ctypes.data == points_address
        assert context.spherical_table_ready is True
    finally:
        session.close()


# --------------------------------------------------------------------------- 门 2：失效注入


def test_spherical_table_key_injection_rebuilds(si_upf: dict) -> None:
    """阶数 / rc / β 表 / 直改球点 / 直改球权：任一改一位 ⇒ 球表必重建。"""
    session = _chain_session(si_upf)
    try:
        context = session._impl._context
        baseline = _counters(session)
        table_before = np.asarray(session.box_beta_y_spherical()).copy()
        rows = int(session.box_cache_descriptor()["beta_y_spherical_rows"][0])
        # (1) 直改 box_spherical_points 一位（内容键覆盖，I11 风险 1.1）⇒ 球表重建、uniform 不重建。
        points = np.asarray(session.box_spherical_points()).copy()
        edited = points.copy()
        edited[0, 0] += 0.017
        session.push_box_spherical_points(edited)
        init_box_cache(session, [si_upf])
        after_points = _deltas(baseline, _counters(session))
        assert after_points == {"s1_spline": 0, "s2_table": 0, "spherical_table": 1}
        rebuilt = np.asarray(session.box_beta_y_spherical()).reshape(rows, -1)
        before_rows = table_before.reshape(rebuilt.shape)
        assert not np.array_equal(rebuilt, before_rows)
        # 仅被改点的列变化（其余列逐位不变）。
        assert np.array_equal(rebuilt[:, 1:], before_rows[:, 1:])
        assert not np.array_equal(rebuilt[:, 0], before_rows[:, 0])
        session.push_box_spherical_points(points)
        init_box_cache(session, [si_upf])
        # (2) 直改 box_spherical_weights 一位 ⇒ 内容键变（权重入键）⇒ 球表重建（值同、计数增）。
        weights = np.asarray(session.box_spherical_weights()).copy()
        edited_weights = weights.copy()
        edited_weights[0] *= 1.0 + 1e-12
        session.push_box_spherical_weights(edited_weights)
        base_weights = _counters(session)
        init_box_cache(session, [si_upf])
        assert _deltas(base_weights, _counters(session))["spherical_table"] == 1
        session.push_box_spherical_weights(weights)
        init_box_cache(session, [si_upf])
        # (3) 阶数改一位（6→7 径向）：新内容 ⇒ 推 + 球表重建。
        base_order = _counters(session)
        session.allocate_boxes(
            np.array([RC]), eta=ETA, spherical_radial_order=7,
            spherical_angular_order=SPHERICAL_ORDERS[1],
        )
        init_box_cache(session, [si_upf])
        assert _deltas(base_order, _counters(session))["spherical_table"] == 1
        # (4) rc 改一位 ⇒ 球内容与 S1 键都变（s1_spline + 球表）。
        base_rc = _counters(session)
        session.allocate_boxes(
            np.array([RC + 0.1]), eta=ETA, spherical_radial_order=SPHERICAL_ORDERS[0],
            spherical_angular_order=SPHERICAL_ORDERS[1],
        )
        init_box_cache(session, [si_upf])
        rc_delta = _deltas(base_rc, _counters(session))
        assert rc_delta["spherical_table"] == 1 and rc_delta["s1_spline"] > 0
        # (5) β 径向值 ×(1+1e-12) ⇒ S1 变 ⇒ 球表重建且值按同比例缩放。
        session.allocate_boxes(
            np.array([RC]), eta=ETA, spherical_radial_order=SPHERICAL_ORDERS[0],
            spherical_angular_order=SPHERICAL_ORDERS[1],
        )
        init_box_cache(session, [si_upf])
        table_ref = np.asarray(session.box_beta_y_spherical()).copy()
        touched = copy.deepcopy(si_upf)
        radial0 = np.asarray(touched["nonlocal"]["beta"][0]["radial"], dtype=np.float64)
        touched["nonlocal"]["beta"][0]["radial"] = radial0 * (1.0 + 1e-12)
        init_gplusk_ekin_kb(
            session, [touched], np.zeros(1, dtype=np.int32), POSITIONS, np.zeros((1, 3))
        )
        base_beta = _counters(session)
        init_box_cache(session, [touched])
        assert _deltas(base_beta, _counters(session))["spherical_table"] == 1
        scaled = np.asarray(session.box_beta_y_spherical())
        assert not np.array_equal(scaled, table_ref)  # 球表按新 β 重建（非陈旧旧表）
        assert np.allclose(scaled, table_ref, rtol=1e-11, atol=1e-14)
        assert context.spherical_table_ready is True
    finally:
        session.close()


# --------------------------------------------------------------------------- 门 3：逐位


def test_bitwise_shortcut_on_vs_off_three_ion_steps(si_upf: dict, monkeypatch) -> None:
    """短路开/关两链 × 三离子步：全部驻留表 + becp/能量逐位相同。"""
    active = _chain_session(si_upf)
    disabled = _chain_session(si_upf)
    steps = (0.25, 0.6, 0.25)
    try:
        psi = _fixed_psi(active)
        snapshots: list[dict[str, bytes]] = []
        expectations: list[tuple[np.ndarray, np.ndarray]] = []
        for shift in steps:
            _ion_step(active, si_upf, shift)
            out, becp = _kb_box_spherical_act(active, psi)
            energy = np.array([np.sum(np.conj(psi) * out)], dtype=np.complex128)
            expectations.append((becp, energy))
            snapshots.append(_resident_snapshot(active))
        # 改动前口径：关掉 C2 同值短路 + H3 memo + H3 同值下推（同值也整链重建/重推）。
        monkeypatch.setattr(boxes_residency, "_declaration_matches", lambda *a, **k: False)
        monkeypatch.setattr(_staging, "_pwproj_slot_matches", lambda *a, **k: False)
        monkeypatch.setattr(
            boxes_geometry, "_spherical_grid_memo", boxes_geometry._spherical_grid_table
        )
        monkeypatch.setattr(boxes_residency, "_threads_spherical_slot_matches", lambda *a, **k: False)
        for index, shift in enumerate(steps):
            _ion_step(disabled, si_upf, shift)
            out, becp = _kb_box_spherical_act(disabled, psi)
            energy = np.array([np.sum(np.conj(psi) * out)], dtype=np.complex128)
            left = snapshots[index]
            right = _resident_snapshot(disabled)
            assert set(left) == set(right)
            for name in left:
                assert left[name] == right[name], f"{name} 在第 {index} 步不逐位相同"
            assert np.array_equal(becp, expectations[index][0])
            assert np.array_equal(energy, expectations[index][1])
    finally:
        active.close()
        disabled.close()


# --------------------------------------------------------------------------- 门 4：生命周期


def test_lifecycle_reset_on_new_setup_and_no_new_slot_bytes(si_upf: dict) -> None:
    """新 setup 后球表就绪位必 False（寿命=setup 代际×s1×球内容，不外延）；字节口径不变。"""
    session = _chain_session(si_upf)
    try:
        context = session._impl._context
        assert context.spherical_table_ready is True
        bytes_before = _bytes_evidence(session)
        print(f"H23_BYTES_EVIDENCE {bytes_before}")
        assert set(session.box_cache_descriptor()["fields"]) == {
            "beta_y_uniform",
            "beta_y_spherical",
            "short_values",
            "upload_weights",
            "upload_offsets",
            "spherical_upload_weights",
            "spherical_upload_offsets",
        }
        # 离子步（球内容不变）：字节记账不变（无新增驻留槽）。
        _ion_step(session, si_upf, 0.25)
        assert _bytes_evidence(session) == bytes_before
        build_before = int(context.spherical_table_build_count)
        # 新 setup ⇒ release_prepared 作废球表（就绪位 False，不跨 setup 驻留）。
        session.setup((np.eye(3) * LATTICE).ravel(), CUTOFF, np.zeros((1, 3)))
        assert context.spherical_table_ready is False
        assert context.box_spherical_ready is False
        assert session.box_cache_ready is False
        # 重 setup 后重建链：球表重新构建（计数 +1，证明旧表未被跨 setup 复用）。
        session.allocate_eigensolve(2, 2)
        session.allocate_kb(_angular(si_upf), 1)
        session.allocate_potential()
        session.allocate_rho()
        session.allocate_forces(
            1, [_angular(si_upf)], [int(np.asarray(si_upf["mesh"]["r"]).size)],
            np.array([0], dtype=np.uint8), np.zeros(1, dtype=np.int32), 4.0,
        )
        set_positions_charges(session, POSITIONS.copy(), np.array([4.0]))
        init_gplusk_ekin_kb(
            session, [si_upf], np.zeros(1, dtype=np.int32), POSITIONS, np.zeros((1, 3))
        )
        session.allocate_boxes(
            np.array([RC]), eta=ETA, spherical_radial_order=SPHERICAL_ORDERS[0],
            spherical_angular_order=SPHERICAL_ORDERS[1],
        )
        init_box_cache(session, [si_upf])
        assert context.spherical_table_ready is True
        assert int(context.spherical_table_build_count) == build_before + 1
        assert _bytes_evidence(session) == bytes_before
    finally:
        session.close()


# --------------------------------------------------------------------------- 门 6：活表语义


def test_live_table_semantics_preserved_and_content_keyed(si_upf: dict) -> None:
    """活表语义（行为变化）：β·Y 球表直改跨步保留；球点/权直改按内容键消费/重推。"""
    session = _chain_session(si_upf)
    try:
        context = session._impl._context
        # (a) 直改 β·Y 球表：内容键不变 ⇒ 普通离子步（positions 变）跳过重建 ⇒ 改写跨步保留。
        marked = np.full(np.asarray(session.box_beta_y_spherical()).shape, 0.25, dtype=np.float64)
        session.push_box_beta_y_spherical(marked)
        build_before = int(context.spherical_table_build_count)
        _ion_step(session, si_upf, 0.25)
        assert int(context.spherical_table_build_count) == build_before
        assert np.array_equal(np.asarray(session.box_beta_y_spherical()), marked)
        # (b) 直改球点一位：内容键变 ⇒ init_box_cache 按活内容重建球表（不复活旧值）。
        points = np.asarray(session.box_spherical_points()).copy()
        edited = points.copy()
        edited[0, 0] += 0.017
        session.push_box_spherical_points(edited)
        init_box_cache(session, [si_upf])
        assert int(context.spherical_table_build_count) == build_before + 1
        assert not np.array_equal(np.asarray(session.box_beta_y_spherical()), marked)
        # (c) allocate_boxes 同值短路发现驻留球点与声明几何不符 ⇒ 重推声明几何（改点必重推）。
        positions = POSITIONS + 0.5
        set_positions_charges(session, positions, np.array([4.0]))
        session.allocate_boxes(
            np.array([RC]), eta=ETA, spherical_radial_order=SPHERICAL_ORDERS[0],
            spherical_angular_order=SPHERICAL_ORDERS[1],
        )
        assert np.array_equal(np.asarray(session.box_spherical_points()), points)
        init_box_cache(session, [si_upf])
        assert int(context.spherical_table_build_count) == build_before + 2
    finally:
        session.close()
