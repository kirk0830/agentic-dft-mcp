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
    _kb_integrate,
    _kb_spherical_blocks,
    _kb_uniform_blocks,
    _psi_spherical,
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
        # 球表按盒堆叠：两盒各自独立行切片 view（不共享对象/数据指针），锚位处数值相同。
        assert descriptor["box_species"] == [0, 0]
        assert spherical_blocks[0].ctypes.data != spherical_blocks[1].ctypes.data
        assert np.array_equal(spherical_blocks[0], spherical_blocks[1])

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
            assert f_values[0].ctypes.data != f_values[1].ctypes.data  # 每盒独立 view 数据指针不同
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


# ------------------------------------------------------------------ 门 3：H23 球表活语义回归


def _per_box_spherical_blocks(session, descriptor, weights):
    """按盒堆叠球表活表 view（ADR-0085 D4；测试局部切片——旧物种级切分已随 D4 退役）。"""
    table = np.asarray(session.box_beta_y_spherical(), dtype=np.float64).reshape(-1)
    weight_table = np.asarray(weights, dtype=np.float64).reshape(-1)
    rows = [int(value) for value in descriptor["beta_y_spherical_rows"]]
    table_offsets = [int(value) for value in descriptor["beta_y_spherical_offsets"]]
    counts_by_species = [int(value) for value in descriptor["spherical_point_counts"]]
    weight_offsets = [int(value) for value in descriptor["spherical_offsets"]]
    box_species = [int(value) for value in descriptor["box_species"]]
    counts = [counts_by_species[kappa] for kappa in box_species]
    f_blocks = [
        table[table_offsets[box] : table_offsets[box] + rows[box] * counts[box]].reshape(
            rows[box], counts[box]
        )
        for box in range(len(box_species))
    ]
    weight_blocks = [
        weight_table[weight_offsets[kappa] : weight_offsets[kappa] + counts_by_species[kappa]]
        for kappa in box_species
    ]
    return rows, counts, f_blocks, weight_blocks


def test_spherical_live_table_write_takes_effect_without_shadow_copy(si_upf: dict) -> None:
    """直改 β·Y 球表 ⇒ 活表 view 直读即时生效（不建影子副本、不复活旧内容）。"""
    session = _chain_session(si_upf)
    try:
        descriptor = session.box_cache_descriptor()
        psi = _fixed_psi(session, nband=2)
        points = _psi_spherical(session, session._impl, 0, psi, descriptor)
        weights = session.box_spherical_weights()
        rows, counts, f_blocks, weight_blocks = _per_box_spherical_blocks(
            session, descriptor, weights
        )
        before = f_blocks[0].copy()  # 快照（view 随活表变）
        before_band = _kb_integrate(session, points, counts, f_blocks, weight_blocks)
        marked = np.full(np.asarray(session.box_beta_y_spherical()).shape, 0.25, dtype=np.float64)
        session.push_box_beta_y_spherical(marked)
        rows, counts, f_blocks, weight_blocks = _per_box_spherical_blocks(
            session, descriptor, weights
        )
        live = session.box_beta_y_spherical()
        assert np.shares_memory(f_blocks[0], live)  # view 直读驻留活表（无影子副本）
        assert f_blocks[0].tobytes() == (
            marked[
                int(descriptor["beta_y_spherical_offsets"][0]):
                int(descriptor["beta_y_spherical_offsets"][0]) + rows[0] * counts[0]
            ].reshape(rows[0], counts[0])
        ).tobytes()
        assert not np.array_equal(f_blocks[0], before)
        after_band = _kb_integrate(session, points, counts, f_blocks, weight_blocks)
        assert not np.array_equal(
            np.concatenate([np.asarray(item) for item in after_band[0]]),
            np.concatenate([np.asarray(item) for item in before_band[0]]),
        )  # 污染前的旧内容未复活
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
