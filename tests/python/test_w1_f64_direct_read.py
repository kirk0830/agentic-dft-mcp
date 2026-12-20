"""wave-23/H1（I14 卡 Y，B 路线）：β·Y f_blocks 每带 complex 拷贝消除——W1 多行档核直读 f64 活表 view。

覆盖卡面验收硬门（**计数法，禁计时断言**）：

1. **计数**：每带 complex 转换拷贝 → **0**（含球表同物种按盒重复倍数）；act 期 f64 活表 view
   直读（``f_blocks`` 与驻留活表 ``shares_memory``、球表同物种各盒**共指同一 view 对象**、
   逐带传同一组 view 对象）。正对照：改回旧式（先 ``ascontiguousarray(..., complex128)``）
   计数恰为每带 × 盒数（uniform 2 带 × 2 盒 = 4；spherical 同）。
2. **逐位**：mixed 档开/关（新路实 f × 复 g vs 旧式先 complex 化 f）全链 ``np.array_equal``
   （有限 g）；Inf/NaN g 边界分歧在 ``test_quadrature`` 钉死（如实记录，禁静默改语义）。
3. **H23 球表活语义回归**：直改 β·Y 球表即时生效（view 直读驻留活表，无影子副本）；
   跨步保留 + 球点/权内容键失效由既有 ``test_spherical_setup_once`` 覆盖。
4. **生命周期不外延**：无新增驻留槽字节（描述符字节记账不变）；act 缓存退出即删。
5. **零新键**：描述符键集 act 前后不变（无新增键/无新失效面）。

导入顺序：``numpy`` 先于 ``adm``。
"""

from __future__ import annotations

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
from adm.session._expression_box import (  # noqa: E402
    _kb_becp_spherical,
    _kb_becp_uniform,
    _kb_spherical_blocks,
    _kb_uniform_blocks,
    _psi_spherical,
    kb_box_spherical,
    kb_box_uniform,
)
from adm.session._boxes import require_boxes  # noqa: E402
from adm.session._layout import wave_rows  # noqa: E402

DATA = REPO_ROOT / "tests" / "data" / "Si.pz-n-nc.UPF"
LATTICE = 8.0
CUTOFF = 1.0
RC = 2.5
ETA = 15.0
SPHERICAL_ORDERS = (6, 7)
POSITIONS = np.array([[4.0, 4.0, 4.0], [5.6, 4.7, 4.2]])


@pytest.fixture(scope="module")
def si_upf() -> dict:
    return read_upf(DATA)


def _angular(upf: dict) -> np.ndarray:
    return np.array(
        [int(beta["angular_momentum"]) for beta in upf["nonlocal"]["beta"]], dtype=np.int32
    )


def _chain_session(upf: dict, natom: int = 2) -> Session:
    """完整 setup 链（2 原子同物种 ⇒ 球表同物种多盒；到 ``init_box_cache``）。"""
    angular = _angular(upf)
    nmesh = int(np.asarray(upf["mesh"]["r"]).size)
    positions = POSITIONS[:natom].copy()
    session = Session()
    session.setup((np.eye(3) * LATTICE).ravel(), CUTOFF, np.zeros((1, 3)))
    session.allocate_eigensolve(2, 2)
    session.allocate_kb(angular, natom)
    session.allocate_potential()
    session.allocate_rho()
    session.allocate_forces(
        natom, [angular], [nmesh], np.array([0], dtype=np.uint8),
        np.zeros(natom, dtype=np.int32), 4.0,
    )
    set_positions_charges(session, positions, np.full(natom, 4.0))
    init_gplusk_ekin_kb(
        session, [upf], np.zeros(natom, dtype=np.int32), positions, np.zeros((1, 3))
    )
    session.allocate_boxes(
        np.array([RC]), eta=ETA, spherical_radial_order=SPHERICAL_ORDERS[0],
        spherical_angular_order=SPHERICAL_ORDERS[1],
    )
    init_box_cache(session, [upf])
    return session


def _fixed_psi(session: Session, nband: int = 2) -> np.ndarray:
    rows = np.asarray(wave_rows(session, 0), dtype=np.int64).reshape(-1)
    generator = np.random.default_rng(20261220)
    values = generator.normal(size=(nband, rows.size)) + 1j * generator.normal(
        size=(nband, rows.size)
    )
    return values / np.linalg.norm(values, axis=1, keepdims=True)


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
    }


def _act(session: Session, psi: np.ndarray, strategy: str) -> np.ndarray:
    """单策略 kb box 叶子 act（``session.hpsi`` 全链，走 compose 带循环）。"""
    for name in ("vxc", "vh", "vloc", "kb"):
        session.edit_operator_expression("remove", name=name)
    session.edit_operator_expression("add", name="kb_box", kind="kb", strategy=strategy)
    try:
        out = np.zeros_like(psi)
        session.hpsi(0, psi, out)
        return out
    finally:
        session.edit_operator_expression("reset")


def _legacy_blocks(blocks_function) -> object:
    """旧式 f 块（被取代旧路）：每盒 ``ascontiguousarray(..., complex128)`` 全表拷贝。"""

    def wrapped(session: object, *args: object) -> object:
        rows, counts, f_blocks, weight_blocks = blocks_function(session, *args)
        legacy = [np.ascontiguousarray(block, dtype=np.complex128) for block in f_blocks]
        return rows, counts, legacy, weight_blocks

    return wrapped


def _complex_conversion_spy(monkeypatch) -> list[int]:
    """计数钩子：``np.ascontiguousarray`` 的 float64→complex128 转换（旧每带 complex 拷贝的唯一入口）。"""
    import adm.session._expression_box as expression_box  # noqa: PLC0415

    del expression_box  # 仅为确保模块已导入（spy 挂在 np 上对全链生效）
    original = np.ascontiguousarray
    conversions: list[int] = []

    def counting(array: object, dtype: object = None, **kwargs: object) -> np.ndarray:
        source = np.asarray(array)
        if dtype is not None and np.dtype(dtype) == np.complex128 and source.dtype == np.float64:
            conversions.append(int(source.size))
        return original(array, dtype, **kwargs)

    monkeypatch.setattr(np, "ascontiguousarray", counting)
    return conversions


# ------------------------------------------------------------------ 门 1：计数 + 活表 view


def test_kb_blocks_are_live_f64_views_and_zero_complex_copies(si_upf: dict, monkeypatch) -> None:
    """f_blocks = 活表行切片 f64 view（零拷贝；球表同物种共指同一 view）；act 期 complex 拷贝 → 0。"""
    session = _chain_session(si_upf)
    try:
        descriptor = session.box_cache_descriptor()
        boxes = require_boxes(session)
        weights = session.box_grid_weights()
        rows, counts, uniform_blocks, _weight_blocks = _kb_uniform_blocks(
            session, descriptor, boxes, weights
        )
        uniform_live = session.box_beta_y_uniform()
        for box, block in enumerate(uniform_blocks):
            assert block.dtype == np.float64
            assert block.shape == (rows[box], counts[box])
            assert np.shares_memory(block, uniform_live)  # 零拷贝 view（活表行切片）
            offset = int(descriptor["beta_y_uniform_offsets"][box])
            reference = uniform_live[offset : offset + rows[box] * counts[box]].reshape(
                rows[box], counts[box]
            )
            assert block.tobytes() == reference.tobytes()
        sph_rows, sph_counts, spherical_blocks, _sph_weights = _kb_spherical_blocks(
            session, descriptor, session.box_spherical_weights()
        )
        spherical_live = session.box_beta_y_spherical()
        assert sph_rows == [rows[0], rows[0]] and sph_counts == [156, 156]
        for block in spherical_blocks:
            assert block.dtype == np.float64
            assert np.shares_memory(block, spherical_live)
        # 球表同物种（两盒同为物种 0）：两盒**共指同一 view 对象**（按盒重复拷已消灭）。
        assert descriptor["box_species"] == [0, 0]
        assert spherical_blocks[0] is spherical_blocks[1]

        # 计数：act 期 float64→complex128 ascontiguousarray 转换 = 0（uniform + spherical）。
        conversions = _complex_conversion_spy(monkeypatch)
        import adm.scf.quadrature as quadrature_mod  # noqa: PLC0415

        original_integrate = quadrature_mod.integrate_boxes
        seen: list[list[np.ndarray]] = []

        def spy_integrate(quadrature: object, points: object, weight_blocks: object,
                          f_values: object, g_values: object) -> object:
            seen.append(list(f_values))  # type: ignore[arg-type]
            return original_integrate(quadrature, points, weight_blocks, f_values, g_values)

        monkeypatch.setattr(quadrature_mod, "integrate_boxes", spy_integrate)
        psi = _fixed_psi(session, nband=2)
        _act(session, psi, "box_uniform")
        assert conversions == []  # 每带 complex 转换拷贝 → 0（原 2 带 × 2 盒 = 4）
        assert len(seen) == 2  # compose 按带循环：2 带各一次 W1 调用
        for f_values in seen:
            assert [item.dtype for item in f_values] == [np.float64, np.float64]
            assert all(np.shares_memory(item, uniform_live) for item in f_values)
        # 逐带直读同一驻留活表（零拷贝：数据指针相同；view 对象按带新建）。
        assert seen[0][0].ctypes.data == seen[1][0].ctypes.data
        assert seen[0][1].ctypes.data == seen[1][1].ctypes.data

        seen.clear()
        _act(session, psi, "box_spherical")
        assert conversions == []  # 含球表按盒倍数 → 0（原 2 带 × 2 盒 = 4 次 complex 拷贝）
        assert len(seen) == 2
        for f_values in seen:
            assert [item.dtype for item in f_values] == [np.float64, np.float64]
            assert all(np.shares_memory(item, spherical_live) for item in f_values)
            assert f_values[0] is f_values[1]  # 同物种各盒共指同一物种表 view
        assert seen[0][0].ctypes.data == seen[1][0].ctypes.data

        # 正对照（计数钩子非空转）：改回旧式（先 complex 化 f）⇒ 每带 × 盒数 恰被数到。
        import adm.session._expression_box as expression_box  # noqa: PLC0415

        monkeypatch.setattr(
            expression_box, "_kb_uniform_blocks",
            _legacy_blocks(expression_box.__dict__["_kb_uniform_blocks"]),
        )
        monkeypatch.setattr(
            expression_box, "_kb_spherical_blocks",
            _legacy_blocks(expression_box.__dict__["_kb_spherical_blocks"]),
        )
        seen.clear()
        _act(session, psi, "box_uniform")
        _act(session, psi, "box_spherical")
        # 旧式 uniform：2 带 × 2 盒 = 4 次转换；球表同物种按盒重复 ×2 带 × 2 盒 = 4 次（多重倍数复现）。
        assert len(conversions) == 8
        assert sorted(set(conversions)) == sorted(
            {rows[0] * counts[0], sph_rows[0] * sph_counts[0]}
        )
    finally:
        session.close()


# ------------------------------------------------------------------ 门 2：逐位（开/关全链）


def test_mixed_on_off_full_chain_bitwise_equal(si_upf: dict, monkeypatch) -> None:
    """mixed 档开/关全链 ``np.array_equal``：新路（实 f view）vs 旧式（先 complex 化 f）。"""
    session = _chain_session(si_upf)
    try:
        psi = _fixed_psi(session, nband=2)
        descriptor = session.box_cache_descriptor()
        boxes = require_boxes(session)
        shape = tuple(int(axis) for axis in descriptor["stencil_grid_shape"])
        npt = int(np.prod(np.asarray(shape, dtype=np.int64)))
        rows_g = np.asarray(wave_rows(session, 0), dtype=np.int64).reshape(-1)

        new_hpsi_uniform = _act(session, psi, "box_uniform")
        new_hpsi_spherical = _act(session, psi, "box_spherical")
        # 直接叶子（单带 batch 形态）与 becp（W1 多行求积 → KB 列装配）一并对照。
        new_leaf_uniform = kb_box_uniform(session, 0, psi, shape, npt, rows_g)
        new_leaf_spherical = kb_box_spherical(session, 0, psi, shape, npt, rows_g)
        uniform_boxes = session.upload_wave_to_boxes(0, psi, route="grid_gather")
        new_becp_uniform, _p = _kb_becp_uniform(
            session, 0, uniform_boxes, descriptor, boxes, session.box_grid_weights()
        )
        spherical_points = _psi_spherical(session, session._impl, 0, psi, descriptor)
        new_becp_spherical, _p = _kb_becp_spherical(
            session, 0, spherical_points, descriptor, session.box_spherical_weights()
        )
        import adm.session._expression_box as expression_box  # noqa: PLC0415

        monkeypatch.setattr(
            expression_box, "_kb_uniform_blocks",
            _legacy_blocks(expression_box.__dict__["_kb_uniform_blocks"]),
        )
        monkeypatch.setattr(
            expression_box, "_kb_spherical_blocks",
            _legacy_blocks(expression_box.__dict__["_kb_spherical_blocks"]),
        )
        old_hpsi_uniform = _act(session, psi, "box_uniform")
        old_hpsi_spherical = _act(session, psi, "box_spherical")
        old_leaf_uniform = kb_box_uniform(session, 0, psi, shape, npt, rows_g)
        old_leaf_spherical = kb_box_spherical(session, 0, psi, shape, npt, rows_g)
        old_becp_uniform, _p = _kb_becp_uniform(
            session, 0, uniform_boxes, descriptor, boxes, session.box_grid_weights()
        )
        old_becp_spherical, _p = _kb_becp_spherical(
            session, 0, spherical_points, descriptor, session.box_spherical_weights()
        )
        assert np.array_equal(new_hpsi_uniform, old_hpsi_uniform)
        assert np.array_equal(new_hpsi_spherical, old_hpsi_spherical)
        assert np.array_equal(new_leaf_uniform, old_leaf_uniform)
        assert np.array_equal(new_leaf_spherical, old_leaf_spherical)
        assert np.array_equal(new_becp_uniform, old_becp_uniform)
        assert np.array_equal(new_becp_spherical, old_becp_spherical)
        assert np.abs(new_hpsi_uniform).max() > 0.0  # 非平凡（anti-vacuous）
    finally:
        session.close()


# ------------------------------------------------------------------ 门 3：H23 球表活语义回归


def test_spherical_live_table_write_takes_effect_without_shadow_copy(si_upf: dict) -> None:
    """直改 β·Y 球表 ⇒ 活表 view 直读即时生效（不建影子副本、不复活旧内容）。"""
    session = _chain_session(si_upf)
    try:
        descriptor = session.box_cache_descriptor()
        psi = _fixed_psi(session, nband=2)
        points = _psi_spherical(session, session._impl, 0, psi, descriptor)
        weights = session.box_spherical_weights()
        before = _kb_spherical_blocks(session, descriptor, weights)[2][0].copy()  # 快照（view 随活表变）
        before_becp, _p = _kb_becp_spherical(session, 0, points, descriptor, weights)
        marked = np.full(np.asarray(session.box_beta_y_spherical()).shape, 0.25, dtype=np.float64)
        session.push_box_beta_y_spherical(marked)
        rows, counts, f_blocks, _w = _kb_spherical_blocks(session, descriptor, weights)
        live = session.box_beta_y_spherical()
        assert np.shares_memory(f_blocks[0], live)  # view 直读驻留活表（无影子副本）
        assert f_blocks[0].tobytes() == (
            marked[
                int(descriptor["beta_y_spherical_offsets"][0]):
                int(descriptor["beta_y_spherical_offsets"][0]) + rows[0] * counts[0]
            ].reshape(rows[0], counts[0])
        ).tobytes()
        assert not np.array_equal(f_blocks[0], before)
        after_becp, _p = _kb_becp_spherical(session, 0, points, descriptor, weights)
        assert not np.array_equal(after_becp, before_becp)  # 污染前的旧内容未复活
    finally:
        session.close()


# ------------------------------------------------------------------ 门 4：生命周期不外延


def test_no_new_resident_bytes_and_act_cache_released(si_upf: dict) -> None:
    """无新增驻留槽字节（描述符字节记账不变）；act 缓存退出即删；描述符键集不变（零新键）。"""
    session = _chain_session(si_upf)
    try:
        psi = _fixed_psi(session, nband=2)
        bytes_before = _bytes_evidence(session)
        keys_before = set(session.box_cache_descriptor())
        impl = session._impl
        _act(session, psi, "box_uniform")
        _act(session, psi, "box_spherical")
        assert _bytes_evidence(session) == bytes_before
        assert not hasattr(impl, "_act_scope_cache")  # C1 act 缓存退出即删（不外延）
        assert set(session.box_cache_descriptor()) == keys_before  # 零新键/零新失效面
        # 活表仍是唯一驻留 owner（读回地址与视图同源，无第二份驻留副本）。
        assert np.shares_memory(
            session.box_beta_y_uniform(), session.box_beta_y_uniform()
        )
    finally:
        session.close()
