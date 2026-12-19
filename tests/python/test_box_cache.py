"""wave-22/B2a：S1/S2 盒缓存表 + 插值 stencil（threads 轨门实测）。

覆盖（卡面硬门 1–4 的 threads 侧）：
1. **S2 表双口径**：kb β·Y（uniform / spherical）与 v_sr 盒表 vs **Python 直接样条求值
   oracle**（``CubicSpline1D`` 绑定直接求值 β(r) × ``calc_real_spherical_harmonic``；
   v_sr = V_loc·m 直积）≤1e-12；合成解析径向函数独立参考（样条 O(h⁴) 收敛阶 +
   r[0]=0 首点 l'Hôpital）。
2. **stencil vs W2**：盒自有格点 stencil 稀疏乘 vs ``PeriodicGridInterpolator`` +
   ``interpolate_points`` 逐点 ≤1e-12（s=1 全局网格、s=2 过采样网格）。
3. **生命周期**：关键指纹/计数（S1 β 不受 positions 移动影响、S2 随几何失效；rc/eta 变更
   S1 v_sr 失效；同值写回不触发；agent 改写几何表被守卫拦截；重采样态拒绝；clean 作废）。
4. **setup 一次计量**：重复 ``init_box_cache`` / 重复缓存读不增 ``spline_build_count`` /
   ``table_build_count``（C++ 构造器计数）。
5. **分支闭合负例**：缺盒 / 缺 pwproj / 物种袋不合法 / GPU declare-unsupported。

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

from adm import _core  # noqa: E402
from adm.io import read_upf  # noqa: E402
from adm.math.spline import CubicSpline1D  # noqa: E402
from adm.scf.box_local_grid import BoxLocalGrid, _local_deltas  # noqa: E402
from adm.scf.quadrature import build_spherical_grid  # noqa: E402
from adm.scf.spherical_harmonic import calc_real_spherical_harmonic  # noqa: E402
from adm.session import (  # noqa: E402
    Session,
    init_box_cache,
    init_pwproj_tables,
    set_positions_charges,
)
from adm.session._box_cache import require_box_cache  # noqa: E402
from adm.session._boxes.geometry import mask_radial_table  # noqa: E402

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


def _session(upf: dict, **declarations: object) -> Session:
    """setup + forces + positions + pwproj 三表 + allocate_boxes（未 init_box_cache）。"""
    angular = _angular(upf)
    nmesh = int(np.asarray(upf["mesh"]["r"]).size)
    session = Session()
    session.setup((np.eye(3) * LATTICE).ravel(), CUTOFF, np.zeros((1, 3)))
    session.allocate_eigensolve(2, 2)
    session.allocate_kb(angular, 1)
    session.allocate_forces(
        1, [angular], [nmesh], np.array([0], dtype=np.uint8), np.zeros(1, dtype=np.int32), 4.0
    )
    set_positions_charges(session, POSITIONS.copy(), np.array([4.0]))
    init_pwproj_tables(session, [upf])
    session.allocate_boxes(np.array([declarations.pop("rc", RC)]), eta=float(
        declarations.pop("eta", ETA)
    ), **declarations)
    return session


def _cached_session(upf: dict, **declarations: object) -> Session:
    session = _session(upf, **declarations)
    init_box_cache(session, [upf])
    return session


def _local_grid(session: Session) -> BoxLocalGrid:
    """由驻留盒几何重建 ``BoxLocalGrid``（供独立参考算盒点半径/方向）。"""
    boxes = session.boxes_descriptor()
    return BoxLocalGrid(
        atom_index=0,
        center=POSITIONS[0],
        rc=float(boxes["rc"][0]),
        origin=np.asarray(session.box_grid_origin()[0], dtype=np.float64),
        spacing=np.asarray(session.box_grid_spacing()[0], dtype=np.float64),
        shape=np.asarray(session.box_grid_shape()[0], dtype=np.int64),
        halfwidth=np.asarray(boxes["grid_halfwidth"][0], dtype=np.float64),
    )


def _directions(deltas: np.ndarray, radii: np.ndarray) -> np.ndarray:
    """单位方向 ``δ/|δ|``（零向量给零方向；与 C++ ``calc_displacement_radii_unit`` 同口径）。"""
    safe = np.where(radii > 0.0, radii, 1.0)
    return np.where(radii[:, None] > 0.0, deltas / safe[:, None], 0.0)


def _reference_beta_y(session: Session, radii: np.ndarray, unit: np.ndarray) -> np.ndarray:
    """Python 直接样条求值 oracle：``CubicSpline1D`` 绑定求值 β(r) × 实球谐（行序 l→ζ→m）。

    与 S1 构建同口径：``pwproj_radial`` 是 ``r·β`` 通道串联；``r[0] = 0`` 首点按 l'Hôpital
    ``β(0) = f(0) − f(−1)``（复用 ``CubicSpline1D`` 端点线性外推），其余点 ``β = (r·β)/r``；
    样条 ``NOT_A_KNOT``、逐通道向量值（唯一径向插值实现，禁复活已删的旧求值路）。
    """
    nodes = np.asarray(session.pwproj_grid_radius(0), dtype=np.float64)
    radial = np.asarray(session.pwproj_radial(0), dtype=np.float64)
    momenta = np.asarray(session.pwproj_angular_momenta(0), dtype=np.int64).reshape(-1)
    tables = radial.reshape(momenta.size, nodes.size)
    channels: list[np.ndarray] = []
    for channel in range(momenta.size):
        table = np.asarray(tables[channel], dtype=np.float64)
        if float(nodes[0]) == 0.0:
            first = float(
                table[0]
                - CubicSpline1D(nodes, table, boundary="not_a_knot").evaluate(
                    np.array([-1.0], dtype=np.float64)
                )[0]
            )
            values = np.concatenate(([first], table[1:] / nodes[1:]))
        else:
            values = table / nodes
        channels.append(np.ascontiguousarray(values, dtype=np.float64))
    spline = CubicSpline1D.vector_valued(nodes, channels, boundary="not_a_knot")
    beta = spline.evaluate_vector_batch(radii)
    rows: list[np.ndarray] = []
    for channel, angular in enumerate(momenta):
        for magnetic in range(-int(angular), int(angular) + 1):
            rows.append(
                np.asarray(beta[channel]) * calc_real_spherical_harmonic(int(angular), magnetic, unit)
            )
    return np.stack(rows, axis=0)


def _reference_vsr(upf: dict, session: Session, radii: np.ndarray) -> np.ndarray:
    """v_sr = V_loc·m 直积（S1 定义式）：节点直积后再过 NOT_A_KNOT 样条，r > rc 严格 0。"""
    nodes = np.array(session.pwproj_grid_radius(0), dtype=np.float64, copy=True)
    local = np.asarray(upf["local"], dtype=np.float64)
    mesh, table = mask_radial_table(ETA, RC)
    mask_spline = CubicSpline1D(mesh, table, boundary="not_a_knot")
    mask_at_nodes = np.where(nodes <= RC, mask_spline.evaluate(nodes), 0.0)
    vsr_spline = CubicSpline1D(nodes, local * mask_at_nodes, boundary="not_a_knot")
    return np.where(radii <= RC, vsr_spline.evaluate(radii), 0.0)


def _absolute_points(grid: BoxLocalGrid) -> np.ndarray:
    counts = [int(value) for value in grid.shape]
    axes = [
        grid.origin[axis] + np.arange(counts[axis]) * grid.spacing[axis] for axis in range(3)
    ]
    mesh_x, mesh_y, mesh_z = np.meshgrid(axes[0], axes[1], axes[2], indexing="ij")
    return np.ascontiguousarray(
        np.stack([mesh_x.ravel(order="C"), mesh_y.ravel(order="C"), mesh_z.ravel(order="C")], axis=1)
    )


def _padded_spline(field: np.ndarray) -> _core.spline.CubicSpline3D:
    """W2 pad+wrap 表 → ``CubicSpline3D``（NOT_A_KNOT；Hermite 表与 W2 句柄内部表同构）。"""
    nx, ny, nz = field.shape
    padded = np.empty((nx + 1, ny + 1, nz + 1), dtype=np.float64)
    for index_x in range(nx + 1):
        source_x = 0 if index_x == nx else index_x
        for index_y in range(ny + 1):
            source_y = 0 if index_y == ny else index_y
            for index_z in range(nz + 1):
                source_z = 0 if index_z == nz else index_z
                padded[index_x, index_y, index_z] = field[source_x, source_y, source_z]
    nodes_x = np.arange(nx + 1, dtype=np.float64) / nx
    nodes_y = np.arange(ny + 1, dtype=np.float64) / ny
    nodes_z = np.arange(nz + 1, dtype=np.float64) / nz
    return _core.spline.CubicSpline3D(
        nodes_x, nodes_y, nodes_z, padded.reshape(-1), "not_a_knot"
    )


def _synthetic_bag(upf: dict, node_count: int) -> dict:
    """合成解析径向函数袋：β_0(r)=e^{-a r²}（l=0）、β_1(r)=r·e^{-a r²}（l=1），r[0]=0。"""
    mesh = np.linspace(0.0, 8.0, node_count)
    decay = 0.5
    beta0 = np.exp(-decay * mesh**2)
    beta1 = mesh * np.exp(-decay * mesh**2)
    return {
        **upf,
        "mesh": {"r": mesh, "rab": np.gradient(mesh)},
        "local": -1.0 / (1.0 + mesh),
        "nonlocal": {
            "beta": [
                {"angular_momentum": 0, "radial": mesh * beta0},
                {"angular_momentum": 1, "radial": mesh * beta1},
            ],
            "dij": np.array([[0.5, 0.0], [0.0, 0.3]], dtype=np.float64),
        },
    }


# --------------------------------------------------------------------------- 门 2：S2 双口径


def test_s2_beta_y_uniform_and_vsr_match_python_reference(si_upf: dict) -> None:
    """① kb β·Y uniform 与 v_sr 盒表 vs 既有每 act 求值路（同数学，plumbing）≤1e-12。"""
    session = _cached_session(si_upf)
    try:
        grid = _local_grid(session)
        deltas = _local_deltas(grid)
        radii = np.linalg.norm(deltas, axis=1)
        unit = _directions(deltas, radii)
        descriptor = session.box_cache_descriptor()
        reference = _reference_beta_y(session, radii, unit)
        table = session.box_beta_y_uniform()
        assert table.shape == (reference.size,)
        assert descriptor["beta_y_uniform_rows"] == [reference.shape[0]]
        assert descriptor["beta_y_uniform_offsets"] == [0, reference.size]
        got = table.reshape(reference.shape)
        assert np.max(np.abs(got - reference)) <= 1e-12
        vsr_reference = _reference_vsr(si_upf, session, radii)
        vsr = session.box_short_values()
        assert vsr.shape == vsr_reference.shape
        assert np.max(np.abs(vsr - vsr_reference)) <= 1e-12
        assert np.all(vsr[radii > RC] == 0.0)
        # 「V_loc·m 直积」的节点层校验：S1 节点值 == 裸 V_loc · mask（r > rc 严格 0）。
        nodes = np.array(session.pwproj_grid_radius(0), dtype=np.float64, copy=True)
        mesh, mask_table = mask_radial_table(ETA, RC)
        mask_spline = CubicSpline1D(mesh, mask_table, boundary="not_a_knot")
        product = np.asarray(si_upf["local"]) * np.where(
            nodes <= RC, mask_spline.evaluate(nodes), 0.0
        )
        assert np.allclose(product[nodes > RC], 0.0)
        # 两样条各自求值再乘 vs 直积样条：O(h⁴) 插值级差（非 1e-12 门；记录实测）。
        vsr_hint = np.where(
            radii <= RC,
            CubicSpline1D(nodes, np.asarray(si_upf["local"]), "not_a_knot").evaluate(radii)
            * np.where(radii <= RC, mask_spline.evaluate(radii), 0.0),
            0.0,
        )
        print(f"BOX_CACHE_VSR_TWO_SPLINE_DIFF {float(np.max(np.abs(vsr - vsr_hint))):.3e}")
        # 描述符：cache_bytes 标量与逐盒字节（s=3 stencil 规模可观测）。
        total_points = int(descriptor["vloc_sr_point_count"])
        assert descriptor["stencil_entry_count"] == 64 * total_points
        expected_bytes = 8 * (
            reference.size + total_points + 2 * 64 * total_points
        )
        assert descriptor["cache_bytes"] == expected_bytes
        assert descriptor["cache_bytes_by_box"] == [expected_bytes]
        assert descriptor["fields"] == {
            "beta_y_uniform": "box_beta_y_uniform",
            "beta_y_spherical": "box_beta_y_spherical",
            "short_values": "box_short_values",
            "upload_weights": "box_upload_weights",
            "upload_offsets": "box_upload_offsets",
            "spherical_upload_weights": "spherical_upload_weights",
            "spherical_upload_offsets": "spherical_upload_offsets",
        }
    finally:
        session.close()


def test_s2_beta_y_spherical_matches_reference_and_uses_spherical_tables(si_upf: dict) -> None:
    """kb β·Y 球格点表：同式、格点换既有球格点两表（物种级一次；权重在既有 weights）。"""
    session = _cached_session(
        si_upf,
        spherical_radial_order=SPHERICAL_ORDERS[0],
        spherical_angular_order=SPHERICAL_ORDERS[1],
    )
    try:
        offsets, _weights = build_spherical_grid(
            SPHERICAL_ORDERS[0], SPHERICAL_ORDERS[1], RC
        )
        radii = np.linalg.norm(offsets, axis=1)
        unit = _directions(offsets, radii)
        reference = _reference_beta_y(session, radii, unit)
        table = session.box_beta_y_spherical()
        got = table.reshape(reference.shape)
        descriptor = session.box_cache_descriptor()
        assert descriptor["beta_y_spherical_rows"] == [reference.shape[0]]
        assert descriptor["beta_y_spherical_offsets"] == [0, reference.size]
        assert descriptor["spherical_point_counts"] == [int(radii.size)]
        assert descriptor["spherical_offsets"] == [0, int(radii.size)]
        assert np.max(np.abs(got - reference)) <= 1e-12
        # 球格点权重表未被重建（消费既有 box_spherical_weights；权重在 W1 求积侧折入）。
        assert session.box_spherical_weights().size == int(radii.size)
        # 未 setup 球格点：表为空、行表为空。
        plain = _cached_session(si_upf)
        try:
            assert plain.box_beta_y_spherical().size == 0
            assert plain.box_cache_descriptor()["beta_y_spherical_rows"] == []
        finally:
            plain.close()
    finally:
        session.close()


def test_synthetic_analytic_convergence_and_lhopital_first_point() -> None:
    """② 合成解析径向函数独立参考：O(h⁴) 收敛 + r[0]=0 首点 l'Hôpital（β(0)=f'(0)）。"""
    base_upf = read_upf(DATA)
    errors: list[float] = []
    for node_count in (401, 801):
        bag = _synthetic_bag(base_upf, node_count)
        angular = _angular(bag)
        session = Session()
        try:
            session.setup((np.eye(3) * LATTICE).ravel(), CUTOFF, np.zeros((1, 3)))
            session.allocate_eigensolve(2, 2)
            session.allocate_kb(angular, 1)
            session.allocate_forces(
                1,
                [angular],
                [node_count],
                np.array([0], dtype=np.uint8),
                np.zeros(1, dtype=np.int32),
                4.0,
            )
            set_positions_charges(session, POSITIONS.copy(), np.array([4.0]))
            init_pwproj_tables(session, [bag])
            session.allocate_boxes(np.array([2.0]), eta=ETA)
            init_box_cache(session, [bag])
            grid = _local_grid(session)
            deltas = _local_deltas(grid)
            radii = np.linalg.norm(deltas, axis=1)
            unit = _directions(deltas, radii)
            decay = 0.5
            analytic_beta = [np.exp(-decay * radii**2), radii * np.exp(-decay * radii**2)]
            rows = [
                analytic_beta[0] * calc_real_spherical_harmonic(0, 0, unit),
                *(analytic_beta[1] * calc_real_spherical_harmonic(1, m, unit) for m in (-1, 0, 1)),
            ]
            expected = np.stack(rows, axis=0)
            got = session.box_beta_y_uniform().reshape(expected.shape)
            assert np.all(np.isfinite(got)), "r[0]=0 首点 l'Hôpital 失败（NaN 污染）"
            errors.append(float(np.max(np.abs(got - expected))))
        finally:
            session.close()
    print(f"BOX_CACHE_ANALYTIC_ERRORS {errors}")
    # 4 阶收敛：网格加密 2× ⇒ 误差降 ~16×（判据 ≥8，留 2× 余量）。
    assert errors[0] / errors[1] >= 8.0, errors
    assert errors[1] < 1e-5, errors
    # 首点 l'Hôpital 的非平凡性：l=0 通道 β(0)=f'(0)=1（若首点按 0/0 处理会 NaN/大错）。
    assert errors[1] < 1e-4


# --------------------------------------------------------------------------- 门 1：stencil vs W2


def test_stencil_table_matches_w2_at_box_points_s1_and_s2(si_upf: dict) -> None:
    """盒自有格点 stencil 稀疏乘 vs W2 ``interpolate_points`` 逐点 ≤1e-12（s=1 与 s=2）。"""
    for refine in (1, 2):
        declarations = {} if refine == 1 else {"box_refine_by_species": np.array([refine])}
        session = _cached_session(si_upf, **declarations)
        try:
            grid = _local_grid(session)
            points = _absolute_points(grid)
            dims = (9 * refine, 9 * refine, 9 * refine)
            generator = np.random.default_rng(20261219 + refine)
            field = generator.normal(size=dims)
            interpolator = _core.pw.PeriodicGridInterpolator(field, np.eye(3) * LATTICE)
            expected = np.asarray(_core.pw.interpolate_points(interpolator, points))
            spline = _padded_spline(field)
            tables = [spline.hermite_table(index) for index in range(8)]
            weights = session.box_upload_weights().reshape(-1, 64)
            offsets = session.box_upload_offsets().reshape(-1, 64).astype(np.int64)
            padded_total = (dims[0] + 1) * (dims[1] + 1) * (dims[2] + 1)
            assert offsets.min() >= 0 and offsets.max() < padded_total
            got = np.zeros(points.shape[0])
            for point in range(points.shape[0]):
                total = 0.0
                for entry in range(64):
                    total += tables[entry % 8][offsets[point, entry]] * weights[point, entry]
                got[point] = total
            worst = float(np.max(np.abs(got - expected)))
            print(f"BOX_CACHE_STENCIL_VS_W2 refine={refine} max_abs_diff={worst:.3e}")
            assert worst <= 1e-12
        finally:
            session.close()


# --------------------------------------------------------------------------- 门 3/4：生命周期与计量


def test_lifecycle_keys_counters_invalidation_and_resample_guard(si_upf: dict) -> None:
    """S1/S2 分槽分指纹：positions 移动 S1 不失效 / S2 失效；rc/eta 变更 S1 失效；同值写回不触发。"""
    session = _cached_session(si_upf)
    try:
        first = session.box_cache_descriptor()
        assert first["spline_build_count"] == 2
        assert first["table_build_count"] == 1
        # 门 4：重复 init_box_cache / 重复缓存读不触发 CubicSpline 构造。
        init_box_cache(session, [si_upf])
        assert session.box_spline_build_count == 2
        assert session.box_table_build_count == 1
        for _ in range(3):
            session.box_cache_descriptor()
            session.box_beta_y_uniform()
            session.box_short_values()
            session.box_upload_weights()
            session.box_upload_offsets()
        assert session.box_spline_build_count == 2
        assert session.box_table_build_count == 1
        # positions 移动：B1 守卫指路 allocate_boxes；重建后 S1 β 不失效（计数不变）、S2 失效重建。
        set_positions_charges(session, POSITIONS.copy() + 0.25, np.array([4.0]))
        with pytest.raises(RuntimeError, match="positions 指纹"):
            session.boxes_descriptor()
        session.allocate_boxes(np.array([RC]), eta=ETA)
        with pytest.raises(RuntimeError, match="init_box_cache"):
            session.box_cache_descriptor()
        init_box_cache(session, [si_upf])
        moved = session.box_cache_descriptor()
        assert moved["s1_key"] == first["s1_key"]
        assert moved["s2_key"] != first["s2_key"]
        assert moved["spline_build_count"] == 2  # S1 β 不因 positions 移动失效
        assert moved["table_build_count"] == 2  # S2 随几何失效并重建
        # rc 声明确实变更 ⇒ S1 v_sr 失效（+2 样条：β + v_sr 两家族）。
        session.allocate_boxes(np.array([RC + 0.2]), eta=ETA)
        init_box_cache(session, [si_upf])
        widened = session.box_cache_descriptor()
        assert widened["s1_key"] != moved["s1_key"]
        assert widened["spline_build_count"] == 4
        assert widened["table_build_count"] == 3
        # eta 同步上 ETA 的 rc 回 RC（基线）；eta 变更 ⇒ S1 v_sr 失效。
        session.allocate_boxes(np.array([RC]), eta=12.0)
        init_box_cache(session, [si_upf])
        eta_changed = session.box_cache_descriptor()
        assert eta_changed["s1_key"] != first["s1_key"]
        assert eta_changed["spline_build_count"] == 6
        assert eta_changed["table_build_count"] == 4
        # 同值写回不触发（沿 B1/W5b 指纹语义）：写回相同几何表后守卫仍通过、不重建。
        session.push_box_grid_origin(np.asarray(session.box_grid_origin(), dtype=np.float64))
        session.push_box_grid_shape(np.asarray(session.box_grid_shape(), dtype=np.float64))
        require_box_cache(session)
        init_box_cache(session, [si_upf])
        assert session.box_spline_build_count == 6
        assert session.box_table_build_count == 4
        # agent 改写几何表（push_box_grid_origin 改值）⇒ 守卫指路重建（禁静默消费过期缓存）。
        session.push_box_grid_origin(np.asarray(session.box_grid_origin()) + 0.1)
        with pytest.raises(RuntimeError, match="init_box_cache"):
            session.box_cache_descriptor()
        init_box_cache(session, [si_upf])
        assert session.box_table_build_count == 5  # S2 因几何表改写重建；S1 不动
        assert session.box_spline_build_count == 6
        require_box_cache(session)
        session.push_box_grid_origin(np.asarray(session.box_grid_origin()) - 0.1)
        init_box_cache(session, [si_upf])
        # 重采样态 S1 构建同守卫（与 threads 消费入口同口径，禁绕过）。
        init_pwproj_tables(session, [si_upf], resample_q_max=6.0)
        with pytest.raises(RuntimeError, match="resample_q_max=None"):
            init_box_cache(session, [si_upf])
        init_pwproj_tables(session, [si_upf], resample_q_max=None)
        init_box_cache(session, [si_upf])
        assert session.box_cache_ready is True
    finally:
        session.close()


def test_setup_and_clean_invalidate_cache(si_upf: dict) -> None:
    """clean / 重 setup 沿既有就绪位作废缓存槽（须重 init_box_cache）。"""
    session = _cached_session(si_upf)
    try:
        session.clean()
        assert session.box_cache_ready is False
        with pytest.raises(RuntimeError, match="allocate_boxes"):
            session.box_cache_descriptor()
    finally:
        session.close()


# --------------------------------------------------------------------------- 分支闭合负例


def test_init_box_cache_guards_and_validation(si_upf: dict) -> None:
    """缺盒 / 缺 pwproj / 物种袋不合法 / GPU declare-unsupported 显式拒绝。"""
    bare = Session()
    try:
        bare.setup((np.eye(3) * LATTICE).ravel(), CUTOFF, np.zeros((1, 3)))
        bare.allocate_eigensolve(2, 2)
        bare.allocate_kb(_angular(si_upf), 1)
        nmesh = int(np.asarray(si_upf["mesh"]["r"]).size)
        bare.allocate_forces(
            1,
            [_angular(si_upf)],
            [nmesh],
            np.array([0], dtype=np.uint8),
            np.zeros(1, dtype=np.int32),
            4.0,
        )
        set_positions_charges(bare, POSITIONS.copy(), np.array([4.0]))
        with pytest.raises(RuntimeError, match="allocate_boxes"):
            init_box_cache(bare, [si_upf])
        bare.allocate_boxes(np.array([RC]), eta=ETA)
        with pytest.raises(RuntimeError, match="init_pwproj_tables"):
            init_box_cache(bare, [si_upf])
        init_pwproj_tables(bare, [si_upf])
        with pytest.raises(ValueError, match="species_bag"):
            init_box_cache(bare, [si_upf, si_upf])
        with pytest.raises(ValueError, match="PP_LOCAL"):
            init_box_cache(bare, [{**si_upf, "local": None}])
        assert bare.box_cache_ready is False
        # 解耦应力门：未 allocate_stress 时 S1 v_sr 构建仍可用（读既有 stress_local_radial 槽）。
        assert bare.stress_ready is False
        init_box_cache(bare, [si_upf])
        assert bare.box_cache_ready is True
        assert bare.stress_ready is False
        # threads 零拷贝驻留视图（数据面合同：读路径不搬运大数组）。
        view = bare.box_beta_y_uniform()
        assert np.shares_memory(view, bare.box_beta_y_uniform())
        # 显式数据访问：写回缓存表（threads 零拷贝视图）→ 读回逐位一致。
        original = bare.box_short_values().copy()
        bare.push_box_short_values(original * 0.5)
        assert bare.box_short_values().tobytes() == (original * 0.5).tobytes()
        bare.push_box_short_values(original)
    finally:
        bare.close()

    # 非公度格距 / 混合公度加密 s：本卡只建公度整数 s 的 stencil（单一偏移索引空间），显式拒绝。
    two = Session()
    try:
        two_atoms = np.array([[4.0, 4.0, 4.0], [2.0, 2.0, 2.0]])
        two.setup((np.eye(3) * LATTICE).ravel(), CUTOFF, np.zeros((1, 3)))
        two.allocate_eigensolve(2, 2)
        two.allocate_kb(_angular(si_upf), 2)
        nmesh = int(np.asarray(si_upf["mesh"]["r"]).size)
        two.allocate_forces(
            2,
            [_angular(si_upf)],
            [nmesh],
            np.array([0], dtype=np.uint8),
            np.zeros(2, dtype=np.int32),
            4.0,
        )
        set_positions_charges(two, two_atoms.copy(), np.array([4.0, 4.0]))
        init_pwproj_tables(two, [si_upf])
        two.allocate_boxes(np.array([RC]), eta=ETA)
        step = LATTICE / 9.0
        two.push_box_grid_spacing(np.array([[step * 0.7] * 3, [step] * 3]))
        with pytest.raises(ValueError, match="不公度"):
            init_box_cache(two, [si_upf])
        two.push_box_grid_spacing(np.array([[step / 3.0] * 3, [step / 2.0] * 3]))
        with pytest.raises(ValueError, match="公度加密倍数"):
            init_box_cache(two, [si_upf])
        assert two.box_cache_ready is False
    finally:
        two.close()

    class _GpuStub:
        backend = "gpu"

    with pytest.raises(NotImplementedError, match="declare-unsupported"):
        init_box_cache(_GpuStub(), [si_upf])
    with pytest.raises(NotImplementedError, match="declare-unsupported"):
        require_box_cache(_GpuStub())


# ------------------------------------------------------ wave-22/B6a-3：加密网格 FFT 槽


def test_refined_fft_slot_descriptor_lifecycle_and_bytes(si_upf: dict) -> None:
    """加密网格（s≥2）FFT 槽：仅 s>1 建、同值不重建、指纹变更重建、clean 作废、字节入描述符。"""
    base = _cached_session(si_upf)
    try:
        base_desc = base.box_cache_descriptor()
        base_context = base._impl._context
        assert base_desc["stencil_grid_refine"] == 1
        assert base_desc["refined_fft_refine"] == 1
        assert base_desc["refined_fft_grid_npt"] == 0
        assert base_desc["refined_fft_bytes"] == 0
        assert base_context.refined_fft_ready is False
        assert base_context.refined_fft_build_count == 0
        assert base_context.refined_fft_bytes == 0
        base_npt = int(base_desc["stencil_grid_npt"])
    finally:
        base.close()

    session = _cached_session(si_upf, box_refine_by_species=np.array([2]))
    context = session._impl._context
    try:
        descriptor = session.box_cache_descriptor()
        assert descriptor["stencil_grid_refine"] == 2
        # s=2 ⇒ 加密网格点数 8×（s³）如实记录。
        assert descriptor["refined_fft_refine"] == 2
        assert descriptor["refined_fft_grid_npt"] == 8 * base_npt
        assert descriptor["refined_fft_grid_shape"] == descriptor["stencil_grid_shape"]
        assert descriptor["refined_fft_bytes"] == 16 * 8 * base_npt
        assert context.refined_fft_ready is True
        assert context.refined_fft_refine == 2
        assert context.refined_fft_build_count == 1
        slot_bytes = int(context.refined_fft_bytes)
        assert slot_bytes > 0
        # 同值重入：不重建（build_count 不变）。
        init_box_cache(session, [si_upf])
        assert context.refined_fft_build_count == 1
        assert context.refined_fft_bytes == slot_bytes
        # positions 移动 ⇒ 几何指纹变更 ⇒ S2 重建并重建加密网格 FFT 槽。
        set_positions_charges(session, POSITIONS.copy() + 0.25, np.array([4.0]))
        session.allocate_boxes(np.array([RC]), eta=ETA,
                               box_refine_by_species=np.array([2]))
        assert context.refined_fft_ready is False
        assert context.refined_fft_bytes == 0
        init_box_cache(session, [si_upf])
        assert context.refined_fft_ready is True
        assert context.refined_fft_build_count == 2
        assert context.refined_fft_bytes == slot_bytes
    finally:
        session.close()
    # clean 作废（close 已 clean；另建一个验证显式 clean）。
    session = _cached_session(si_upf, box_refine_by_species=np.array([2]))
    context = session._impl._context
    try:
        assert context.refined_fft_ready is True
        session.clean()
        assert context.refined_fft_ready is False
        assert context.refined_fft_refine == 1
        assert context.refined_fft_bytes == 0
    finally:
        session.close()
