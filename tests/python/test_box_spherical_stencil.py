"""wave-22/B5a-sph：球格点 stencil S2 表（kb ``box_spherical`` 的 ψ 上盒；threads 轨门实测）。

覆盖（卡面硬门 1 + 3（缓存侧）+ 生命周期）：

1. **表正确性**：驻留球格点 stencil 表与既有 free function ``build_interpolation_stencil`` 独立
   重算**逐位**一致（同一实现、同一节点吸附口径；球格点绝对坐标 = 原子中心 + 相对偏移）；
   stencil 稀疏乘 vs W2 ``interpolate_points`` 逐点 ≤1e-12（s=1 全局网格 / s=2 过采样网格）。
2. **生命周期**：与 B2a S2 表同槽同 key——positions 移动 / 重 ``allocate_boxes`` 作废（须重
   ``init_box_cache``）；同值写回不重建；clean 作废；球格点未 setup ⇒ 空表 + 零描述符。
3. **描述符**：``spherical_stencil_point_counts / _offsets / _entry_count`` 与字节单列
   ``spherical_cache_bytes``（不混入 B2a ``cache_bytes``）。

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
from adm.session import Session, init_box_cache, init_pwproj_tables, set_positions_charges  # noqa: E402

DATA = REPO_ROOT / "tests" / "data" / "Si.pz-n-nc.UPF"
LATTICE = 8.0
CUTOFF = 1.0
RC = 2.5
ETA = 15.0
POSITIONS = np.array([[4.0, 4.0, 4.0]])
SPHERICAL_ORDERS = (6, 7)
STENCIL_ENTRIES = 64


@pytest.fixture(scope="module")
def si_upf() -> dict:
    return read_upf(DATA)


def _angular(upf: dict) -> np.ndarray:
    return np.array(
        [int(beta["angular_momentum"]) for beta in upf["nonlocal"]["beta"]], dtype=np.int32
    )


def _session(upf: dict, **declarations: object) -> Session:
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
    session.allocate_boxes(np.array([RC]), eta=ETA, **declarations)
    return session


def _cached_session(upf: dict, *, spherical: bool, **declarations: object) -> Session:
    orders = (
        {
            "spherical_radial_order": SPHERICAL_ORDERS[0],
            "spherical_angular_order": SPHERICAL_ORDERS[1],
        }
        if spherical
        else {}
    )
    session = _session(upf, **orders, **declarations)
    init_box_cache(session, [upf])
    return session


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


def _spherical_points(session: Session) -> np.ndarray:
    """球格点绝对坐标（原子中心 + 相对偏移；单原子例 = positions[0]）。"""
    offsets = np.asarray(session.box_spherical_points(), dtype=np.float64).reshape(-1, 3)
    centers = np.asarray(session.positions(), dtype=np.float64).reshape(-1, 3)
    return np.ascontiguousarray(offsets + centers[0][None, :], dtype=np.float64)


def test_spherical_stencil_matches_builder_and_w2(si_upf: dict) -> None:
    """球格点 stencil 表 == ``build_interpolation_stencil`` 重算（逐位）；稀疏乘 vs W2 ≤1e-12。"""
    for refine in (1, 2):
        declarations = {} if refine == 1 else {"box_refine_by_species": np.array([refine])}
        session = _cached_session(si_upf, spherical=True, **declarations)
        try:
            points = _spherical_points(session)
            dims = (9 * refine, 9 * refine, 9 * refine)
            cell = np.eye(3) * LATTICE
            expected_weights, expected_offsets = _core.pw.build_interpolation_stencil(
                points, dims[0], dims[1], dims[2], cell
            )
            npoint = int(points.shape[0])
            assert npoint == SPHERICAL_ORDERS[0] * 26  # 6 径向 × Lebedev-7 的 26 方向
            descriptor = session.box_cache_descriptor()
            assert descriptor["spherical_stencil_point_counts"] == [npoint]
            assert descriptor["spherical_stencil_point_offsets"] == [0, npoint]
            assert descriptor["spherical_stencil_entry_count"] == STENCIL_ENTRIES * npoint
            assert descriptor["spherical_cache_bytes"] == 24 * STENCIL_ENTRIES * npoint
            weights = session.spherical_upload_weights()
            offsets = session.spherical_upload_offsets()
            assert weights.shape == (STENCIL_ENTRIES * npoint,)
            assert weights.tobytes() == expected_weights.tobytes()
            assert offsets.tobytes() == np.asarray(expected_offsets, dtype=np.float64).tobytes()
            # 稀疏乘 vs W2 evaluate（随机场 + 球格点；球格点不在网格节点上 ⇒ 未吸附对照）。
            generator = np.random.default_rng(20261220 + refine)
            field = generator.normal(size=dims)
            interpolator = _core.pw.PeriodicGridInterpolator(field, cell)
            expected = np.asarray(_core.pw.interpolate_points(interpolator, points))
            spline = _padded_spline(field)
            tables = [spline.hermite_table(index) for index in range(8)]
            w = weights.reshape(-1, STENCIL_ENTRIES)
            o = offsets.reshape(-1, STENCIL_ENTRIES).astype(np.int64)
            padded_total = (dims[0] + 1) * (dims[1] + 1) * (dims[2] + 1)
            assert o.min() >= 0 and o.max() < padded_total
            got = np.zeros(npoint)
            for point in range(npoint):
                total = 0.0
                for entry in range(STENCIL_ENTRIES):
                    total += tables[entry % 8][o[point, entry]] * w[point, entry]
                got[point] = total
            worst = float(np.max(np.abs(got - expected)))
            print(f"SPHERICAL_STENCIL_VS_W2 refine={refine} max_abs_diff={worst:.3e}")
            assert worst <= 1e-12
        finally:
            session.close()


def test_spherical_stencil_table_lifecycle_and_data_access(si_upf: dict) -> None:
    """与 B2a S2 表同槽同 key：几何变更作废、同值写回不重建、数据面读写、未 setup 空表。"""
    session = _cached_session(si_upf, spherical=True)
    try:
        weights = session.spherical_upload_weights()
        assert np.shares_memory(weights, session.spherical_upload_weights())
        original = weights.copy()
        session.push_spherical_upload_weights(original * 0.5)
        assert session.spherical_upload_weights().tobytes() == (original * 0.5).tobytes()
        session.push_spherical_upload_weights(original)
        offsets = session.spherical_upload_offsets()
        assert np.shares_memory(offsets, session.spherical_upload_offsets())
        original_offsets = offsets.copy()
        session.push_spherical_upload_offsets(original_offsets * 0.0)
        assert not np.any(session.spherical_upload_offsets())
        session.push_spherical_upload_offsets(original_offsets)
        # positions 移动 + 重 allocate_boxes ⇒ S2（含球格点 stencil）作废，须重 init_box_cache。
        table_count = session.box_table_build_count
        spline_count = session.box_spline_build_count
        set_positions_charges(session, POSITIONS.copy() + 0.25, np.array([4.0]))
        session.allocate_boxes(
            np.array([RC]),
            eta=ETA,
            spherical_radial_order=SPHERICAL_ORDERS[0],
            spherical_angular_order=SPHERICAL_ORDERS[1],
        )
        with pytest.raises(RuntimeError, match="init_box_cache"):
            session.spherical_upload_weights()
        init_box_cache(session, [si_upf])
        assert session.box_table_build_count == table_count + 1
        assert session.box_spline_build_count == spline_count  # S1 不因 positions 移动失效
        assert session.spherical_upload_weights().size == original.size
        # 同值写回不触发重建。
        session.push_box_grid_origin(np.asarray(session.box_grid_origin(), dtype=np.float64))
        init_box_cache(session, [si_upf])
        assert session.box_table_build_count == table_count + 1
        # clean 作废（沿就绪位）。
        session.clean()
        with pytest.raises(RuntimeError, match="allocate_boxes"):
            session.spherical_upload_weights()
    finally:
        session.close()
    # 球格点未 setup：空表 + 零描述符（stencil 表不建）。
    plain = _cached_session(si_upf, spherical=False)
    try:
        assert plain.spherical_upload_weights().size == 0
        assert plain.spherical_upload_offsets().size == 0
        descriptor = plain.box_cache_descriptor()
        assert descriptor["spherical_stencil_point_counts"] == []
        assert descriptor["spherical_stencil_point_offsets"] == [0, 0]
        assert descriptor["spherical_stencil_entry_count"] == 0
        assert descriptor["spherical_cache_bytes"] == 0
    finally:
        plain.close()
