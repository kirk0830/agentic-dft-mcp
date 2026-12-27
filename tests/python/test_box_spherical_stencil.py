"""wave-22/B5a-sph + wave-39/W3I：球格点 stencil S2 表（kb ``box_spherical`` 的 ψ 上盒）。

覆盖（卡面硬门 1 + 3（缓存侧）+ 生命周期）：

1. **表正确性**（wave-39/W3I，ADR-0085 增补 A2）：驻留球格点紧凑张量积表（每点 24 个一维
   7 次 Lagrange 权 + 3 个基格点下标，内核现场展开 8×8×8=512 项）与测试内**独立写的 8 点
   Lagrange 参考公式**逐位一致（同一 ``round_fraction_to_node`` 吸附口径与 32·eps·n 判据；
   球格点绝对坐标 = 原子中心 + 相对偏移）；显式展开的 512 个下标互不相同且 < prod(stencil_grid_shape)；
   W 与 Wᵀ 互伴（``|<y,Wx>−<Wᵀy,x>|/max(|<y,Wx>|,1) ≤ 1e-13``）；gather 对常数场 = 行和 1。
2. **生命周期**：与 B2a S2 表同槽同 key——positions 移动 / 重 ``allocate_boxes`` 作废（须重
   ``init_box_cache``）；同值写回不重建；clean 作废；球格点未 setup ⇒ 空表 + 零描述符。
3. **描述符**：``spherical_stencil_point_counts / _offsets / _entry_count（24·S）`` 与
   ``spherical_lagrange_axis_width/weights_per_point/base_per_point``、字节单列
   ``spherical_cache_bytes``（8·30·S，不混入 B2a ``cache_bytes``）。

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
from adm.session import Session, init_box_cache, init_pwproj_tables, set_positions_charges  # noqa: E402
from box_spherical_lagrange_ref import AXIS_WIDTH, expand_512, lagrange_table  # noqa: E402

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


def _spherical_points(session: Session) -> np.ndarray:
    """球格点绝对坐标（固定锚中心 + 相对偏移；单原子例 = box_grid_origin + 偏移）。"""
    offsets = np.asarray(session.box_spherical_points(), dtype=np.float64).reshape(-1, 3)
    centers = np.asarray(session.positions(), dtype=np.float64).reshape(-1, 3)
    return np.ascontiguousarray(offsets + centers[0][None, :], dtype=np.float64)


def test_spherical_stencil_matches_lagrange_reference(si_upf: dict) -> None:
    """球格点 512 项 Lagrange 表 == 测试内独立参考（逐位）+ 下标互异 + 行和 + W/Wᵀ 互伴。"""
    for refine in (1, 2):
        declarations = {} if refine == 1 else {"box_refine_by_species": np.array([refine])}
        session = _cached_session(si_upf, spherical=True, **declarations)
        try:
            points = _spherical_points(session)
            dims = (9 * refine, 9 * refine, 9 * refine)
            npoint = int(points.shape[0])
            assert npoint == SPHERICAL_ORDERS[0] * 26  # 6 径向 × Lebedev-7 的 26 方向
            descriptor = session.box_cache_descriptor()
            assert descriptor["spherical_lagrange_axis_width"] == AXIS_WIDTH
            assert descriptor["spherical_lagrange_weights_per_point"] == 3 * AXIS_WIDTH
            assert descriptor["spherical_lagrange_base_per_point"] == 3
            assert descriptor["spherical_stencil_point_counts"] == [npoint]
            assert descriptor["spherical_stencil_point_offsets"] == [0, npoint]
            assert descriptor["spherical_stencil_entry_count"] == 3 * AXIS_WIDTH * npoint
            assert descriptor["spherical_cache_bytes"] == 8 * (24 + 3 + 3) * npoint
            weights = session.spherical_upload_weights().reshape(npoint, 3 * AXIS_WIDTH)
            bases = session.spherical_upload_offsets().reshape(npoint, 3).astype(np.int64)
            grid_npt = int(np.prod(np.asarray(dims, dtype=np.int64)))
            assert bases.min() >= 0 and np.all(bases < np.asarray(dims)[None, :])
            reference_w, reference_b = lagrange_table(
                points, dims, np.diag([1.0 / LATTICE] * 3)
            )
            assert weights.tobytes() == reference_w.tobytes()
            assert bases.tobytes() == reference_b.tobytes()
            flat_w, flat_i = expand_512(weights, bases, dims)
            assert flat_i.min() >= 0 and flat_i.max() < grid_npt
            assert np.array([np.unique(row).size for row in flat_i]).min() == AXIS_WIDTH ** 3
            row_sum_error = float(np.max(np.abs(flat_w.sum(axis=1) - 1.0)))
            print(f"SPHERICAL_STENCIL_LAGRANGE refine={refine} row_sum_err={row_sum_error:.3e}")
            assert row_sum_error <= 1e-13
            context = session._impl._context
            generator = np.random.default_rng(20261220 + refine)
            field = generator.normal(size=(1, grid_npt)) + 1j * generator.normal(size=(1, grid_npt))
            gathered = np.asarray(context.upload_grid_to_spherical(field, 1))
            reference = np.sum(flat_w * field[0][flat_i], axis=1)
            worst = float(np.max(np.abs(gathered[0] - reference)))
            print(f"SPHERICAL_STENCIL_GATHER refine={refine} max_abs_diff={worst:.3e}")
            assert worst <= 1e-12
        finally:
            session.close()


def test_spherical_gather_scatter_adjoint(si_upf: dict) -> None:
    """W 与 Wᵀ 精确互伴（``|<y,Wx>−<Wᵀy,x>|/max(|<y,Wx>|,1) ≤ 1e-13``）＋常数场行和门。"""
    session = _cached_session(si_upf, spherical=True)
    try:
        descriptor = session.box_cache_descriptor()
        dims = tuple(int(value) for value in descriptor["stencil_grid_shape"])
        grid_npt = int(np.prod(np.asarray(dims, dtype=np.int64)))
        count = int(descriptor["spherical_stencil_point_counts"][0])
        context = session._impl._context
        generator = np.random.default_rng(20261226)
        x = generator.normal(size=(1, grid_npt)) + 1j * generator.normal(size=(1, grid_npt))
        y = generator.normal(size=(1, count)) + 1j * generator.normal(size=(1, count))
        w_x = np.asarray(context.upload_grid_to_spherical(np.ascontiguousarray(x), 1))
        w_t_y = np.zeros((1, grid_npt), dtype=np.complex128)
        context.accumulate_spherical_to_grid(np.ascontiguousarray(y), 1, w_t_y)
        left = complex(np.vdot(y, w_x))
        right = complex(np.vdot(w_t_y, x))
        gap = abs(left - right) / max(abs(left), 1.0)
        print(f"SPHERICAL_W_ADJOINT gap={gap:.3e}")
        assert gap <= 1e-13
        ones = np.ones((1, grid_npt), dtype=np.complex128)
        gathered = np.asarray(context.upload_grid_to_spherical(ones, 1))
        assert float(np.max(np.abs(gathered - 1.0))) <= 1e-13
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
