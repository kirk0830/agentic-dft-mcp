"""wave-21/E3：盒几何统一 owner ``allocate_boxes``（threads 轨驻留 + 指纹失效 + 守卫 + 数据面）。

覆盖：
1. 几何数组与既有 ``build_atom_boxes`` / ``build_mask`` / ``calc_mask_values`` 独立参考逐位一致
   （禁第二套盒几何/mask）。
2. 描述符（nbox / 每盒 npts / rc / positions 指纹 / 字段名）与既有 ``inspect_field`` /
   ``push_field`` 显式读写盒数组（不新造数据面）。
3. positions 变更 → 消费入口显式报错指路重建；``setup`` / ``clean`` 作废旧槽。
4. 缺槽守卫（``require_boxes`` + 表达式注册表 ``requires=("boxes",)`` 的 E2 守卫消费）。
5. GPU 轨 declare-unsupported 显式拒绝（stub 恒测 + 真 GPU 会话可用时再测）。
6. 分支闭合表与禁每 act 重建计量（构造器调用计数 + 零拷贝视图共享指针）。

**分支闭合表（D10）**：

| 分支点 | 分派维 | 支 | 行为 |
|---|---|---|---|
| allocate_boxes 轨 | backend 枚举 | threads / mpi / gpu / 其他 | 下推 / 下推 / NotImplementedError / NotImplementedError |
| rc_by_species | 数据合法性 | 空/非正/非有限/长度≠nspecies | ValueError（不建槽） |
| eta | 数据合法性 | ≤0 或非有限 | ValueError（build_mask 拒绝，不建槽） |
| positions 前置 | 就绪位数据存在性 | forces 未就绪 / 就绪 | RuntimeError 指路 allocate_forces / 继续 |
| 胞型 | 数据合法性 | 正交 / 非正交 | 继续 / ValueError 指路阶段 A 限制 |
| 几何槽消费 | 数据存在性 | 无槽 / 有槽 | RuntimeError 指路 allocate_boxes / 继续 |
| positions 指纹 | 哈希相等性 | 相符 / 不符 | 消费 / RuntimeError 要求重建 |
| 表达式 requires | 组名集合 | 不含 boxes / 含 boxes | 不检查 / require_boxes |
| box 数组写 | 形状 | 等长 / 不等长 | 写入 / ValueError（numpy 广播拒绝） |
| 盒格点声明 refine | 数据合法性 | 合法 (nspecies,) 整数 ≥1 / 长度不符 / 非一维 / <1 / 非整数 / 布尔 | 建槽 / ValueError（不建槽） |
| 盒格点声明 margin | 数据合法性 | None（缺省 ≥2·h）/ 负值 / 非有限 / 布尔 | 建槽 / ValueError（不建槽） |
| 格点声明指纹 | 哈希相等性 | 相符 / 不符（含 positions/rc/eta/refine/margin/mesh_shape 任一变化） | 消费 / RuntimeError 指路重建 |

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

from adm.mcp import SessionRegistry, inspect_field, push_field  # noqa: E402
from adm.scf.atom_box import (  # noqa: E402
    build_atom_boxes,
    build_mask,
    calc_mask_values,
)
from adm.session import Session, set_positions_charges  # noqa: E402
from adm.session import _boxes  # noqa: E402
from adm.session._boxes import allocate_boxes, require_boxes  # noqa: E402

LATTICE = 8.0
CUTOFF = 1.0
SHAPE = (9, 9, 9)
RC = 2.5


def _session() -> Session:
    session = Session()
    session.setup((np.eye(3) * LATTICE).ravel(), CUTOFF, np.zeros((1, 3)))
    session.allocate_eigensolve(2, 2)
    session.allocate_kb(np.array([0], dtype=np.int32), 1)
    session.allocate_forces(
        1,
        [np.array([0], dtype=np.int32)],
        [4],
        np.array([0], dtype=np.uint8),
        np.array([0], dtype=np.int32),
        4.0,
    )
    set_positions_charges(session, np.array([[4.0, 4.0, 4.0]]), np.array([4.0]))
    return session


def _ready_session() -> Session:
    session = _session()
    session.allocate_boxes(np.array([RC]), eta=15.0)
    return session


def _reference_geometry(positions: np.ndarray, radius: float, eta: float = 15.0):
    spacing = (LATTICE / SHAPE[0], LATTICE / SHAPE[1], LATTICE / SHAPE[2])
    lengths = (LATTICE, LATTICE, LATTICE)
    species = np.zeros(positions.shape[0], dtype=np.int64)
    boxes = build_atom_boxes(positions, np.array([radius]), species, SHAPE, spacing, lengths)
    mesh = radius * np.arange(1, 201, dtype=np.float64) / 200.0
    table = build_mask(eta, radius, mesh)
    masks = [calc_mask_values(table, mesh, [box], SHAPE, spacing, lengths)[0] for box in boxes]
    return boxes, masks


@pytest.fixture
def session() -> Session:
    created: list[Session] = []

    def factory() -> Session:
        item = _session()
        created.append(item)
        return item

    yield factory
    for item in created:
        item.close()


def test_allocate_boxes_matches_existing_geometry_and_mask_builders(session) -> None:
    """四张盒数组与独立调用 build_atom_boxes/build_mask/calc_mask_values 逐位一致。"""
    boxed = session()
    boxed.allocate_boxes(np.array([RC]), eta=15.0)
    assert boxed.boxes_ready is True
    positions = np.array([[4.0, 4.0, 4.0]])
    boxes, masks = _reference_geometry(positions, RC)
    descriptor = boxed.boxes_descriptor()
    assert descriptor["nbox"] == len(boxes) == 1
    assert descriptor["npt"] == [int(box.grid_indices.size) for box in boxes]
    assert descriptor["rc"] == [RC]
    assert descriptor["nimage"] == [len(box.periodic_images) for box in boxes]
    assert descriptor["fields"] == {
        "grid_indices": "box_grid_indices",
        "quadrature_weights": "box_quadrature_weights",
        "periodic_images": "box_periodic_images",
        "mask": "box_mask",
        "grid_origin": "box_grid_origin",
        "grid_spacing": "box_grid_spacing",
        "grid_shape": "box_grid_shape",
        "grid_weights": "box_grid_weights",
        "grid_mask": "box_grid_mask",
    }
    assert len(descriptor["positions_fingerprint"]) == 64
    assert descriptor["spherical_grid"] is None  # E4 接口位（球格点 setup 未实装）
    expected_grid = np.concatenate([box.grid_indices for box in boxes]).astype(np.float64)
    expected_weights = np.concatenate([box.quadrature_weights for box in boxes])
    expected_images = np.concatenate(
        [np.asarray(shift, dtype=np.float64) for box in boxes for shift in box.periodic_images]
    )
    assert boxed.box_grid_indices().tobytes() == expected_grid.tobytes()
    assert boxed.box_quadrature_weights().tobytes() == expected_weights.tobytes()
    assert boxed.box_periodic_images().tobytes() == expected_images.tobytes()
    assert boxed.box_mask().tobytes() == np.concatenate(masks).tobytes()


def test_inspect_and_push_box_arrays_via_existing_data_plane(session) -> None:
    """既有 inspect_field/push_field 显式读写盒数组（不新造数据面）；未单独调 allocate 时指路。"""
    boxed = session()
    registry = SessionRegistry()
    session_id = registry.adopt(boxed)
    before = inspect_field(session_id, "box_mask", registry=registry)
    assert before["error"]["code"] == "group_not_ready"
    assert any(item["action"] == "allocate_boxes" for item in before["affordances"])
    boxed.allocate_boxes(np.array([RC]), eta=15.0)
    metadata = inspect_field(session_id, "box_mask", registry=registry)
    assert "error" not in metadata
    values = np.asarray(metadata["data"], dtype=np.float64)
    assert np.allclose(values, boxed.box_mask())
    assert any(item["action"] == "push_field" for item in metadata["affordances"])
    updated = values * 0.25
    pushed = push_field(session_id, "box_mask", updated.tolist(), registry=registry)
    assert "error" not in pushed
    assert np.array_equal(boxed.box_mask(), updated)
    again = inspect_field(session_id, "box_mask", registry=registry)
    assert np.allclose(np.asarray(again["data"], dtype=np.float64), updated)


def test_positions_change_invalidates_geometry_slot(session) -> None:
    """set_positions_charges 后消费显式报错指路重建（禁静默重建/陈旧消费）。"""
    boxed = session()
    boxed.allocate_boxes(np.array([RC]), eta=15.0)
    old_fingerprint = boxed.boxes_descriptor()["positions_fingerprint"]
    set_positions_charges(boxed, np.array([[4.2, 4.0, 4.0]]), np.array([4.0]))
    for call in (boxed.box_mask, boxed.boxes_descriptor, lambda: require_boxes(boxed)):
        with pytest.raises(RuntimeError, match="allocate_boxes"):
            call()
    with pytest.raises(RuntimeError, match="positions 指纹"):
        boxed.box_mask()
    registry = SessionRegistry()
    session_id = registry.adopt(boxed)
    with pytest.raises(RuntimeError, match="allocate_boxes"):
        inspect_field(session_id, "box_mask", registry=registry)
    boxed.allocate_boxes(np.array([RC]), eta=15.0)
    assert boxed.boxes_descriptor()["positions_fingerprint"] != old_fingerprint
    assert boxed.box_mask().size > 0


def test_missing_slot_guard_and_expression_requires_consumption(session) -> None:
    """缺槽守卫（direct + E2 注册表 requires=("boxes",) 消费）都指路 allocate_boxes。"""
    plain = session()
    with pytest.raises(RuntimeError, match="allocate_boxes"):
        require_boxes(plain)
    assert plain.boxes_ready is False
    from adm.session import _expression_kinds

    probe = "boxes_guard_probe"
    _expression_kinds.register_kind(
        probe,
        {
            "quantity": "probe",
            "symbol": "P",
            "physical_description": "probe",
            "units": "dimensionless",
            "format": {},
            "group": "probe",
            "operands": [],
            "act": "probe",
            "combine": lambda *_args: None,
            "strategies": {
                "only": {
                    "act": lambda *_args: None,
                    "tracks": ("threads", "mpi", "gpu"),
                    "requires": ("boxes",),
                }
            },
            "canonical": "only",
        },
    )
    try:
        with pytest.raises(RuntimeError, match="allocate_boxes"):
            plain._impl._require_expression_ready((probe,), (), (None,))
        plain.allocate_boxes(np.array([RC]), eta=15.0)
        plain._impl._require_expression_ready((probe,), (), (None,))
    finally:
        _expression_kinds.KIND_REGISTRY.pop(probe, None)


def test_setup_and_clean_invalidate_boxes_slot(session) -> None:
    """重 setup / clean 作废旧槽（就绪位归零，须重 allocate_boxes）。"""
    boxed = session()
    boxed.allocate_boxes(np.array([RC]), eta=15.0)
    boxed.setup((np.eye(3) * LATTICE).ravel(), CUTOFF, np.zeros((1, 3)))
    assert boxed.boxes_ready is False
    with pytest.raises(RuntimeError, match="allocate_boxes"):
        require_boxes(boxed)
    boxed.allocate_eigensolve(2, 2)
    boxed.allocate_kb(np.array([0], dtype=np.int32), 1)
    boxed.allocate_forces(
        1,
        [np.array([0], dtype=np.int32)],
        [4],
        np.array([0], dtype=np.uint8),
        np.array([0], dtype=np.int32),
        4.0,
    )
    set_positions_charges(boxed, np.array([[4.0, 4.0, 4.0]]), np.array([4.0]))
    boxed.allocate_boxes(np.array([RC]), eta=15.0)
    assert boxed.boxes_ready is True
    boxed.clean()
    assert boxed.boxes_ready is False


def test_gpu_track_rejects_allocate_boxes_declare_unsupported() -> None:
    """GPU 轨 declare-unsupported 显式拒绝（stub 恒测；真 GPU 会话可用时再测）。"""

    class _GpuStub:
        backend = "gpu"

    with pytest.raises(NotImplementedError, match="declare-unsupported"):
        allocate_boxes(_GpuStub(), np.array([RC]))
    with pytest.raises(NotImplementedError, match="declare-unsupported"):
        require_boxes(_GpuStub())
    try:
        gpu_session = Session(backend="gpu")
    except Exception as error:  # 缺 cupy/设备：显式 skip，不冒充通过
        pytest.skip(f"GPU 轨不可用（{type(error).__name__}: {error}）")
    try:
        with pytest.raises(NotImplementedError, match="declare-unsupported"):
            gpu_session.allocate_boxes(np.array([RC]))
    finally:
        gpu_session.close()


def test_branch_closure_validation_rejections(session) -> None:
    """非法输入在最早边界显式拒绝且不建槽（分支闭合表逐支）。"""
    boxed = session()
    with pytest.raises(ValueError, match="rc_by_species"):
        boxed.allocate_boxes(np.array([RC, RC]), eta=15.0)
    with pytest.raises(ValueError, match="rc_by_species"):
        boxed.allocate_boxes(np.array([0.0]), eta=15.0)
    with pytest.raises(ValueError, match="rc_by_species"):
        boxed.allocate_boxes(np.array([np.nan]), eta=15.0)
    with pytest.raises(ValueError, match="eta"):
        boxed.allocate_boxes(np.array([RC]), eta=0.0)
    assert boxed.boxes_ready is False

    bare = Session()
    try:
        bare.setup((np.eye(3) * LATTICE).ravel(), CUTOFF, np.zeros((1, 3)))
        with pytest.raises(RuntimeError, match="allocate_forces"):
            bare.allocate_boxes(np.array([RC]), eta=15.0)
    finally:
        bare.close()

    triclinic = Session()
    try:
        lattice = np.array([[LATTICE, 0.5, 0.0], [0.0, LATTICE, 0.0], [0.0, 0.0, LATTICE]])
        triclinic.setup(lattice.ravel(), CUTOFF, np.zeros((1, 3)))
        triclinic.allocate_eigensolve(2, 2)
        triclinic.allocate_kb(np.array([0], dtype=np.int32), 1)
        triclinic.allocate_forces(
            1,
            [np.array([0], dtype=np.int32)],
            [4],
            np.array([0], dtype=np.uint8),
            np.array([0], dtype=np.int32),
            4.0,
        )
        set_positions_charges(triclinic, np.array([[4.0, 4.0, 4.0]]), np.array([4.0]))
        with pytest.raises(ValueError, match="正交胞"):
            triclinic.allocate_boxes(np.array([RC]), eta=15.0)
        assert triclinic.boxes_ready is False
    finally:
        triclinic.close()

    boxed.allocate_boxes(np.array([RC]), eta=15.0)
    with pytest.raises(ValueError):
        boxed.push_box_mask(np.zeros(3))


def test_no_per_act_rebuild_and_zero_copy_views(monkeypatch, session) -> None:
    """禁每 act 重建计量：构造器只调一次；线程视图共享驻留指针（零拷贝 span）。"""
    import adm.scf.atom_box as atom_box

    counts = {"boxes": 0, "mask": 0, "sample": 0}
    real_boxes = atom_box.build_atom_boxes
    real_mask = atom_box.build_mask
    real_sample = atom_box.calc_mask_values

    def count_boxes(*args, **kwargs):
        counts["boxes"] += 1
        return real_boxes(*args, **kwargs)

    def count_mask(*args, **kwargs):
        counts["mask"] += 1
        return real_mask(*args, **kwargs)

    def count_sample(*args, **kwargs):
        counts["sample"] += 1
        return real_sample(*args, **kwargs)

    monkeypatch.setattr(atom_box, "build_atom_boxes", count_boxes)
    monkeypatch.setattr(atom_box, "build_mask", count_mask)
    monkeypatch.setattr(atom_box, "calc_mask_values", count_sample)
    boxed = session()
    boxed.allocate_boxes(np.array([RC]), eta=15.0)
    assert counts == {"boxes": 1, "mask": 1, "sample": 1}
    first = boxed.box_mask()
    pointer = first.ctypes.data
    for _ in range(20):
        require_boxes(boxed)
        boxed.boxes_descriptor()
        assert boxed.box_grid_indices().ctypes.data == boxed.box_grid_indices().ctypes.data
        assert boxed.box_mask().ctypes.data == pointer
        assert boxed.box_quadrature_weights().size == first.size
        assert boxed.box_periodic_images().shape[1] == 3
    assert counts == {"boxes": 1, "mask": 1, "sample": 1}
    assert _boxes._boxes_ready(boxed._impl) is True
    original = first.copy()
    boxed.push_box_mask(original * 0.5)
    assert np.array_equal(first, original * 0.5)
    assert np.array_equal(boxed.box_mask(), original * 0.5)

