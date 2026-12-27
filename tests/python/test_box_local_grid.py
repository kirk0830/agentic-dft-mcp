"""wave-22/B1：盒自有格点（ADR-0064 D2/D6.3）——声明四元组 + 5-smooth 尺寸 + 声明指纹守卫。

覆盖：
1. ``calc_box_grid_shape`` 每轴向上取 5-smooth（2·3·5）数、每轴 ≥ 4、非法入参显式拒。
2. ``BoxLocalGrid`` 自有格点 s=1 与 s=2 的格点正确性（对**独立参考**：origin 吸附/原子居中、
   spacing = dx/s、shape 5-smooth、halfwidth ≥ rc+margin、权重 ΔV = hx·hy·hz、mask 自有格点
   采样且 r > rc 严格为 0）——legacy 四表行为不变（旧消费方未迁，见 ``test_boxes.py``）。
3. 格点声明指纹（positions‖rc‖eta‖refine‖margin‖mesh_shape）逐输入敏感 + 消费入口显式
   ``RuntimeError`` 指路重建（禁布尔 stale）。
4. 半声明/非法显式拒绝且不建槽；**非公度任意格距接口本卡禁实装**（无该入参）。
5. 新场经既有 ``inspect_field`` / ``push_field`` 显式读写（不新造数据面）。

**分支闭合表（D10，本卡新增支）**：

| 分支点 | 分派维 | 支 | 行为 |
|---|---|---|---|
| 盒格点声明 refine | 数据合法性 | (nspecies,) 整数 ≥1 / 长度不符 / 非一维 / <1 / 非整数 / 布尔 / 非有限 | 建槽 / ValueError（不建槽） |
| 盒格点声明 margin | 数据合法性 | None（缺省 ≥2·h）/ 负值 / 非有限 / 布尔 | 建槽 / ValueError（不建槽） |
| 格点声明指纹 | 哈希相等性 | 相符 / 不符（positions/rc/eta/refine/margin/mesh_shape 任一变化） | 消费 / RuntimeError 指路重建 |
| 非公度格距接口 | 参数存在性 | 本卡禁实装 | ``allocate_boxes`` 无 box_spacing_by_species 入参 |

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
from adm.scf.atom_box import build_mask  # noqa: E402
from adm.session import Session, set_positions_charges  # noqa: E402
from adm.session._boxes import require_boxes  # noqa: E402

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


@pytest.fixture
def session():
    created: list[Session] = []

    def factory() -> Session:
        item = _session()
        created.append(item)
        return item

    yield factory
    for item in created:
        item.close()




# --------------------------------------------------------------------------- wave-22/B1
# 盒自有格点（ADR-0064 D2/D6.3）：BoxLocalGrid 声明四元组 + 5-smooth 尺寸 + 声明指纹守卫。


def _five_smooth(value: int) -> bool:
    """独立参考：只含 2/3/5 素因子。"""
    remainder = int(value)
    for factor in (2, 3, 5):
        while remainder % factor == 0:
            remainder //= factor
    return remainder == 1


def _next_five_smooth(target: int) -> int:
    value = max(int(target), 4)
    while not _five_smooth(value):
        value += 1
    return value


def _local_reference(positions: np.ndarray, radius: float, refine: int):
    """独立参考（不调 box_local_grid）：自有格点声明四元组 + mask 采样。"""
    from adm.math.spline import CubicSpline1D  # noqa: PLC0415

    global_step = LATTICE / SHAPE[0]
    step = global_step / refine
    margin = 2.0 * global_step / refine
    snapped = np.floor(positions / step + 0.5) * step
    offset = np.abs(positions - snapped)
    dims = np.asarray(
        [
            _next_five_smooth(int(np.ceil(2.0 * (radius + margin + offset[axis]) / step)))
            for axis in range(3)
        ],
        dtype=np.int64,
    )
    halfwidth = dims.astype(np.float64) * step * 0.5
    origin = snapped - (dims // 2).astype(np.float64) * step
    counts = [int(value) for value in dims]
    axes = [origin[axis] + np.arange(counts[axis]) * step for axis in range(3)]
    mesh_x, mesh_y, mesh_z = np.meshgrid(axes[0], axes[1], axes[2], indexing="ij")
    points = np.stack(
        [mesh_x.ravel(order="C"), mesh_y.ravel(order="C"), mesh_z.ravel(order="C")], axis=1
    )
    radii = np.linalg.norm(points - positions, axis=1)
    mesh = radius * np.arange(1, 201, dtype=np.float64) / 200.0
    table = build_mask(15.0, radius, mesh)
    spline = CubicSpline1D(mesh, table, boundary="not_a_knot")
    return {
        "origin": origin,
        "spacing": np.full(3, step),
        "shape": dims,
        "halfwidth": halfwidth,
        "weights": np.full(radii.size, np.prod(np.full(3, step)), dtype=np.float64),
        "mask": np.where(radii <= radius, spline.evaluate(radii), 0.0),
        "radii": radii,
    }


def test_calc_box_grid_shape_rounds_up_to_five_smooth_and_min_four() -> None:
    """每轴向上取 5-smooth（2·3·5）数、每轴 ≥ 4、向上取整语义严格成立；非法入参显式拒。"""
    from adm.scf.box_local_grid import calc_box_grid_shape

    assert calc_box_grid_shape([1.0, 1.0, 1.0], [1.0, 1.0, 1.0]).tolist() == [4, 4, 4]
    assert calc_box_grid_shape([5.0, 5.5, 6.5], [1.0, 1.0, 1.0]).tolist() == [10, 12, 15]
    shape = calc_box_grid_shape([8.5, 9.5, 12.0], [1.0, 1.0, 1.0])
    assert shape.tolist() == [18, 20, 24]
    for axis, needed in enumerate((8.5, 9.5, 12.0)):
        assert _five_smooth(int(shape[axis]))
        assert shape[axis] * 0.5 >= needed
    # 精确整数比不因浮点误差多跳一格（2·4.5/0.5 = 18 精确）。
    assert calc_box_grid_shape([4.5, 4.5, 4.5], [0.5, 0.5, 0.5]).tolist() == [18, 18, 18]
    for bad in ([1.0, 1.0], [1.0, 0.0, 1.0], [1.0, np.nan, 1.0], [1.0, -1.0, 1.0]):
        with pytest.raises(ValueError, match="halfwidth"):
            calc_box_grid_shape(bad, [1.0, 1.0, 1.0])
    with pytest.raises(ValueError, match="spacing"):
        calc_box_grid_shape([1.0, 1.0, 1.0], [1.0, 1.0])
    with pytest.raises(ValueError, match="spacing"):
        calc_box_grid_shape([1.0, 1.0, 1.0], [1.0, 0.0, 1.0])


def test_box_local_grid_s1_matches_independent_reference(session) -> None:
    """s=1（缺省）：origin 吸附加密格点、spacing=全局 dx、shape 5-smooth、半宽覆盖 rc+margin。"""
    from adm.scf.box_local_grid import BoxLocalGrid

    boxed = session()
    boxed.allocate_boxes(np.array([RC]), eta=15.0)
    positions = np.array([4.0, 4.0, 4.0])
    expected = _local_reference(positions, RC, 1)
    descriptor = boxed.boxes_descriptor()
    assert descriptor["box_refine_by_species"] == [1]
    assert descriptor["box_margin"] == pytest.approx(2.0 * LATTICE / SHAPE[0])
    assert descriptor["grid_shape"] == [expected["shape"].tolist()]
    assert descriptor["grid_npt"] == [int(expected["shape"].prod())]
    assert descriptor["grid_npoint"] == int(expected["shape"].prod())
    assert np.allclose(descriptor["grid_origin"], [expected["origin"]], rtol=0.0, atol=1e-12)
    assert np.allclose(
        descriptor["grid_halfwidth"], [expected["halfwidth"]], rtol=0.0, atol=1e-12
    )
    # 半宽 ≥ rc + margin（盒完整覆盖 rc+margin 球；含吸附偏移）。
    halfwidth = np.asarray(descriptor["grid_halfwidth"], dtype=np.float64)
    assert np.all(halfwidth >= RC + descriptor["box_margin"] - 1e-12)
    origin = boxed.box_grid_origin()
    spacing = boxed.box_grid_spacing()
    shape = boxed.box_grid_shape()
    assert origin.shape == (1, 3) and spacing.shape == (1, 3) and shape.shape == (1, 3)
    step = LATTICE / SHAPE[0]
    assert np.allclose(spacing, [[step, step, step]], rtol=0.0, atol=1e-14)
    assert shape.tolist() == [[float(v) for v in expected["shape"]]]
    assert np.allclose(origin[0], expected["origin"], rtol=0.0, atol=1e-12)
    ratio = origin[0] / step
    assert np.allclose(ratio, np.round(ratio), rtol=0.0, atol=1e-9)  # 吸附到加密格点
    weights = boxed.box_grid_weights()
    mask = boxed.box_grid_mask()
    assert weights.size == mask.size == int(expected["shape"].prod())
    assert np.allclose(weights, expected["weights"], rtol=0.0, atol=1e-15)
    assert np.allclose(mask, expected["mask"], rtol=0.0, atol=1e-13)
    assert np.all(mask[expected["radii"] > RC] == 0.0)  # m(r > rc) 严格为 0
    # 复用 build_atom_boxes 的 rc/原子中心语义（同一中心、同一 rc）。
    assert descriptor["rc"] == [RC]
    assert descriptor["nbox"] == 1
    # 概念类型：BoxLocalGrid 记录字段齐备（plain data record，零领域方法）。
    fields = {field_name for field_name in BoxLocalGrid.__dataclass_fields__}
    assert fields == {
        "atom_index", "center", "rc", "origin", "spacing", "shape", "halfwidth",
        "step_matrix", "anchor_center", "fractional_step",
    }
    assert not [name for name in dir(BoxLocalGrid) if callable(getattr(BoxLocalGrid, name))
                and not name.startswith("__") and name != "__dataclass_fields__"]


def test_box_local_grid_s2_commensurate_refine(session) -> None:
    """s=2（公度加密）：h = dx/2、格点落在加密网格、尺寸 5-smooth 更密、权重 ΔV = h³。"""
    boxed = session()
    boxed.allocate_boxes(np.array([RC]), eta=15.0, box_refine_by_species=np.array([2]))
    positions = np.array([4.0, 4.0, 4.0])
    expected = _local_reference(positions, RC, 2)
    descriptor = boxed.boxes_descriptor()
    assert descriptor["box_refine_by_species"] == [2]
    assert descriptor["box_margin"] == pytest.approx(2.0 * (LATTICE / SHAPE[0]) / 2.0)
    step = (LATTICE / SHAPE[0]) / 2
    assert np.allclose(boxed.box_grid_spacing(), [[step] * 3], rtol=0.0, atol=1e-14)
    assert boxed.box_grid_shape().tolist() == [expected["shape"].astype(float).tolist()]
    assert descriptor["grid_npt"] == [int(expected["shape"].prod())]
    assert descriptor["grid_npoint"] == int(expected["shape"].prod())
    assert boxed.box_grid_weights().size == int(expected["shape"].prod())
    assert boxed.box_grid_mask().size == int(expected["shape"].prod())
    assert np.allclose(boxed.box_grid_origin()[0], expected["origin"], rtol=0.0, atol=1e-12)
    assert np.allclose(boxed.box_grid_weights(), expected["weights"], rtol=0.0, atol=1e-15)
    assert np.allclose(boxed.box_grid_mask(), expected["mask"], rtol=0.0, atol=1e-13)
    ratio = boxed.box_grid_origin()[0] / step
    assert np.allclose(ratio, np.round(ratio), rtol=0.0, atol=1e-9)
    # s=1 的每轴点数严格更小（加密真的加密）。
    plain = session()
    plain.allocate_boxes(np.array([RC]), eta=15.0)
    assert (boxed.box_grid_shape() > plain.box_grid_shape()).all()
    assert (boxed.box_grid_spacing() < plain.box_grid_spacing()).all()


def test_grid_declaration_fingerprint_tracks_each_input_and_guards_consumption(session) -> None:
    """几何锚指纹 = sha256(cell‖rc‖eta‖refine‖margin‖mesh_shape)：任一变化即变；守卫指路重建。

    ADR-0085 D4：指纹**不含实时 positions**（固定锚解耦；positions 变化由 ``init_box_cache`` 的
    S2 代际守卫单独管），晶格矩阵 ``cell`` 入指纹（D8 非正交几何）。
    """
    from adm.session._boxes import grid_declaration_fingerprint

    cell = np.eye(3) * LATTICE
    base = {
        "rc_by_species": np.array([RC]),
        "eta": 15.0,
        "box_refine_by_species": np.array([1], dtype=np.int64),
        "box_margin": 1.5,
        "mesh_shape": (9, 9, 9),
        "cell": cell,
    }
    reference = grid_declaration_fingerprint(**base)
    assert len(reference) == 64
    assert grid_declaration_fingerprint(**base) == reference
    variants = [
        {**base, "cell": np.array([[LATTICE, 0.5, 0.0], [0.0, LATTICE, 0.0], [0.0, 0.0, LATTICE]])},
        {**base, "rc_by_species": np.array([RC + 0.1])},
        {**base, "eta": 12.0},
        {**base, "box_refine_by_species": np.array([2], dtype=np.int64)},
        {**base, "box_margin": 2.5},
        {**base, "mesh_shape": (10, 9, 9)},
        {**base, "eta": 15.0, "box_margin": 1.5, "box_refine_by_species": np.array([1, 1])},
    ]
    for variant in variants:
        assert grid_declaration_fingerprint(**variant) != reference
    boxed = session()
    boxed.allocate_boxes(np.array([RC]), eta=15.0)
    descriptor = boxed.boxes_descriptor()
    assert descriptor["grid_declaration_fingerprint"] == grid_declaration_fingerprint(
        np.array([RC]),
        15.0,
        np.array([1], dtype=np.int64),
        descriptor["box_margin"],
        (9, 9, 9),
        cell,
    )
    require_boxes(boxed)
    # 声明漂移（描述符记账的 declaration_version 与当前写点版本不符）⇒ 消费入口显式报错指路重建
    # （禁布尔 stale；wave-23/C6b 事件化：守卫比对写点版本，声明内容哈希已从守卫体删除）。
    slot = boxed._impl._boxes_descriptor
    recorded = int(slot["declaration_version"])
    slot["declaration_version"] = recorded + 1
    try:
        for call in (lambda: require_boxes(boxed), boxed.box_grid_mask, boxed.boxes_descriptor):
            with pytest.raises(RuntimeError, match="格点声明指纹"):
                call()
    finally:
        slot["declaration_version"] = recorded
    require_boxes(boxed)


def test_box_declaration_branch_closure_rejections(session) -> None:
    """半声明 / 非法显式拒绝且不建槽；非公度任意格距接口本卡禁实装。"""
    import inspect

    from adm.session._boxes import allocate_boxes as allocate

    boxed = session()
    cases = [
        (dict(box_refine_by_species=np.array([1, 1])), "box_refine_by_species"),
        (dict(box_refine_by_species=np.array([[1]])), "box_refine_by_species"),
        (dict(box_refine_by_species=np.array([0])), "box_refine_by_species"),
        (dict(box_refine_by_species=np.array([1.5])), "box_refine_by_species"),
        (dict(box_refine_by_species=np.array([True])), "box_refine_by_species"),
        (dict(box_refine_by_species=np.array([np.nan])), "box_refine_by_species"),
        (dict(box_refine_by_species=1), "box_refine_by_species"),
        (dict(box_margin=-0.5), "box_margin"),
        (dict(box_margin=float("nan")), "box_margin"),
        (dict(box_margin=True), "box_margin"),
    ]
    for kwargs, match in cases:
        with pytest.raises(ValueError, match=match):
            boxed.allocate_boxes(np.array([RC]), eta=15.0, **kwargs)
        assert boxed.boxes_ready is False
    assert "box_spacing_by_species" not in inspect.signature(allocate).parameters
    assert "box_spacing_by_species" not in inspect.signature(boxed.allocate_boxes).parameters
    # 合法显式声明（s=2 + margin=1.0）建槽并通过消费守卫。
    boxed.allocate_boxes(
        np.array([RC]), eta=15.0, box_refine_by_species=np.array([2]), box_margin=1.0
    )
    assert boxed.boxes_ready is True
    descriptor = boxed.boxes_descriptor()
    assert descriptor["box_refine_by_species"] == [2]
    assert descriptor["box_margin"] == 1.0
    require_boxes(boxed)


def test_new_grid_fields_via_existing_data_plane(session) -> None:
    """盒自有格点五场经既有 inspect_field/push_field 显式读写（不新造数据面）。"""
    boxed = session()
    boxed.allocate_boxes(np.array([RC]), eta=15.0)
    registry = SessionRegistry()
    session_id = registry.adopt(boxed)
    for field in (
        "box_grid_origin",
        "box_grid_spacing",
        "box_grid_shape",
        "box_grid_weights",
        "box_grid_mask",
    ):
        metadata = inspect_field(session_id, field, registry=registry)
        assert "error" not in metadata, field
        assert np.asarray(metadata["data"], dtype=np.float64).size == getattr(boxed, field)().size
    original = boxed.box_grid_mask().copy()
    pushed = push_field(
        session_id, "box_grid_mask", (original * 0.5).tolist(), registry=registry
    )
    assert "error" not in pushed
    assert boxed.box_grid_mask().tobytes() == (original * 0.5).tobytes()
    origin = boxed.box_grid_origin().copy()
    written = boxed.push_box_grid_origin(origin + 1.0)
    assert written.shape == (int(boxed.boxes_descriptor()["nbox"]), 3)
    assert np.array_equal(boxed.box_grid_origin(), origin + 1.0)
    # 形状不符写点由 numpy 广播拒绝（既有 data plane 口径）。
    with pytest.raises(ValueError):
        boxed.push_box_grid_shape(np.zeros((1, 2)))
