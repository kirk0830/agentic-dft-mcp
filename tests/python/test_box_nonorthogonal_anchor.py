"""W1-A（ADR-0085 D4/D8）：非正交盒几何 + 固定锚 positions 解耦 + S2 ``box_short_gradient``。

threads 主门（``abk-py``；GPU 专项在同目录 ``test_gpu_session/test_gpu_box_nonorthogonal.py``）：

1. **正交不变性**：``box_points`` 与旧式 ``origin + i·spacing`` 逐位相等；``box_grid_weights`` =
   ``hx·hy·hz``；``box_short_values`` 与独立参考 S1 v_sr 样条 ≤1e-12；``box_short_gradient`` 对
   独立参考中心差分（FD）精度实测钉死，且 ``r > rc`` 严格 0。
2. **非正交平行六面体几何**：``box_points`` 满足生成式 ``origin + Σ_j i_j·v_j``；分数步长 =
   ``1/(s·ngrid_j)``；权重 = ``|det(cell)|·du_1·du_2·du_3`` 且总和 = ``N_pts·ΔV``；常数场经
   ``context.upload_boxes_from_grid`` 精确返回常数（≤1e-12，非正交 W 有效性硬门）。
3. **非正交球格点表**：原子在锚位时 ``box_beta_y_spherical`` 与独立参考一致；原子离锚后球表
   值随相对位移变化（与参考一致）而球 stencil（固定锚点）逐位不变。
4. **固定锚 positions 解耦与包含裕度**：小位移 ``δ=0.05`` 后 ``require_boxes`` 通过、``box_points``
   逐位不动、未重跑 ``init_box_cache`` 时 S2 守卫指路 ``init_box_cache``；重跑后 S2 数值与
   ``box_points − R_new`` 参考一致（≤1e-12）而 ``box_upload_weights`` 不动；超裕度位移抛含
   ``allocate_boxes`` 的 ``RuntimeError``，移回后恢复；纯重跑 ``init_box_cache`` 缓存命中
   （``table_build_count`` 不增、``s2_key`` 不变）。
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

from box_cache_cases import reference_beta_y, reference_vsr  # noqa: E402

from adm.io import read_upf  # noqa: E402
from adm.scf.quadrature import build_spherical_grid  # noqa: E402
from adm.session import Session, init_box_cache, init_pwproj_tables, set_positions_charges  # noqa: E402
from adm.session._boxes import require_boxes  # noqa: E402

DATA = REPO_ROOT / "tests" / "data" / "Si.pz-n-nc.UPF"
LATTICE = 8.0
CUTOFF = 1.0
RC = 2.5
ETA = 15.0
POSITIONS = np.array([[4.0, 4.0, 4.0]], dtype=np.float64)
SHEAR = np.array([[LATTICE, 0.5, 0.0], [0.0, LATTICE, 0.0], [0.0, 0.0, LATTICE]], dtype=np.float64)
ORDERS = (6, 7)
GRADIENT_FD_TOL = 1e-7


@pytest.fixture(scope="module")
def si_upf() -> dict:
    return read_upf(DATA)


def _angular(upf: dict) -> np.ndarray:
    return np.array(
        [int(beta["angular_momentum"]) for beta in upf["nonlocal"]["beta"]], dtype=np.int32
    )


def _support_radii(upf: dict) -> np.ndarray:
    betas = sorted(
        upf["nonlocal"]["beta"], key=lambda beta: (int(beta["angular_momentum"]), int(beta["index"]))
    )
    return np.array([float(beta["cutoff_radius"]) for beta in betas], dtype=np.float64)


def _session(upf: dict, *, cell: object = None, positions: object = None, **declarations) -> Session:
    angular = _angular(upf)
    nmesh = int(np.asarray(upf["mesh"]["r"]).size)
    sides = np.eye(3) * LATTICE if cell is None else np.asarray(cell, dtype=np.float64).reshape(3, 3)
    sites = POSITIONS.copy() if positions is None else np.asarray(positions, dtype=np.float64)
    session = Session()
    session.setup(sides.ravel(), CUTOFF, np.zeros((1, 3)))
    session.allocate_eigensolve(2, 2)
    session.allocate_kb(angular, 1)
    session.allocate_forces(
        1, [angular], [nmesh], np.array([0], dtype=np.uint8), np.zeros(1, dtype=np.int32), 4.0
    )
    set_positions_charges(session, sites, np.array([4.0]))
    init_pwproj_tables(session, [upf])
    session.allocate_boxes(np.array([RC]), eta=ETA, **declarations)
    return session


def _cached(upf: dict, **declarations) -> Session:
    session = _session(upf, **declarations)
    init_box_cache(session, [upf])
    return session


def _unit_directions(deltas: np.ndarray, radii: np.ndarray) -> np.ndarray:
    safe = np.where(radii > 0.0, radii, 1.0)
    return np.where(radii[:, None] > 0.0, deltas / safe[:, None], 0.0)


def _centered_fd_vsr(upf: dict, session: Session, deltas: np.ndarray, radii: np.ndarray) -> np.ndarray:
    """独立参考中心差分：``∂_c v_sr(|δ|) = (v(|δ+h e_c|) − v(|δ−h e_c|)) / 2h``。"""
    step = 1e-6
    columns: list[np.ndarray] = []
    for component in range(3):
        shift = np.zeros(3, dtype=np.float64)
        shift[component] = step
        plus = reference_vsr(upf, session, np.linalg.norm(deltas + shift, axis=1))
        minus = reference_vsr(upf, session, np.linalg.norm(deltas - shift, axis=1))
        columns.append((plus - minus) / (2.0 * step))
    del radii
    return np.stack(columns, axis=1)


def test_orthogonal_box_points_weights_and_vsr_gradient(si_upf: dict) -> None:
    """正交逐位不变 + v_sr 盒表/∇v_sr 梯度（FD 精度实测钉死；r > rc 严格 0）。"""
    session = _cached(si_upf)
    try:
        descriptor = session.boxes_descriptor()
        points = session.box_points()
        origin = np.asarray(session.box_grid_origin(), dtype=np.float64).reshape(-1, 3)
        spacing = np.asarray(session.box_grid_spacing(), dtype=np.float64).reshape(-1, 3)
        shape = np.rint(np.asarray(session.box_grid_shape(), dtype=np.float64)).astype(np.int64)
        axes = [
            origin[0, axis] + np.arange(int(shape[0, axis])) * spacing[0, axis] for axis in range(3)
        ]
        mesh_x, mesh_y, mesh_z = np.meshgrid(axes[0], axes[1], axes[2], indexing="ij")
        legacy = np.stack(
            [mesh_x.ravel("C"), mesh_y.ravel("C"), mesh_z.ravel("C")], axis=1
        )
        assert np.array_equal(points, legacy)  # 正交与旧 origin + i·spacing 逐位相等
        assert descriptor["box_step_matrix"][0][0][1] == 0.0
        weights = np.asarray(session.box_grid_weights(), dtype=np.float64)
        assert np.all(weights == float(np.prod(spacing[0])))
        deltas = points - POSITIONS[0]
        radii = np.linalg.norm(deltas, axis=1)
        short = np.asarray(session.box_short_values(), dtype=np.float64)
        assert np.max(np.abs(short - reference_vsr(si_upf, session, radii))) <= 1e-12
        gradient = np.asarray(session.box_short_gradient(), dtype=np.float64)
        assert gradient.shape == (points.shape[0], 3)
        fd = _centered_fd_vsr(si_upf, session, deltas, radii)
        inside = (radii > 1e-6) & (radii <= RC)
        worst = float(np.max(np.abs(gradient[inside] - fd[inside])))
        print(f"BOX_ANCHOR_ORTH_GRAD_FD max_abs={worst:.3e}")
        assert worst <= GRADIENT_FD_TOL
        assert np.all(gradient[radii > RC] == 0.0)
        # 方向抽样：梯度 = 径向导数 × 单位方向（与 FD 方向一致）
        unit = _unit_directions(deltas, radii)
        radial = np.sum(gradient * unit, axis=1)
        assert np.all(np.abs(radial[inside] - np.sum(fd * unit, axis=1)[inside]) <= GRADIENT_FD_TOL)
        assert np.all(gradient[radii == 0.0] == 0.0)
    finally:
        session.close()


def test_nonorthogonal_box_points_weights_and_constant_field(si_upf: dict) -> None:
    """非正交平行六面体：点生成式/分数步长/权重体积元/常数场 ``upload_boxes_from_grid`` ≤1e-12。"""
    session = _cached(si_upf, cell=SHEAR)
    try:
        descriptor = session.boxes_descriptor()
        matrix = np.asarray(descriptor["box_step_matrix"], dtype=np.float64).reshape(-1, 3, 3)[0]
        origin = np.asarray(session.box_grid_origin(), dtype=np.float64).reshape(-1, 3)[0]
        shape = np.rint(np.asarray(session.box_grid_shape(), dtype=np.float64)).astype(np.int64)[0]
        counts = [int(axis) for axis in shape]
        index_x, index_y, index_z = np.meshgrid(
            np.arange(counts[0], dtype=np.float64),
            np.arange(counts[1], dtype=np.float64),
            np.arange(counts[2], dtype=np.float64),
            indexing="ij",
        )
        expected = (
            origin.reshape(1, 3)
            + index_x.reshape(-1, 1) * matrix[0]
            + index_y.reshape(-1, 1) * matrix[1]
            + index_z.reshape(-1, 1) * matrix[2]
        )
        points = session.box_points()
        assert np.array_equal(points, np.ascontiguousarray(expected))
        assert np.all(np.asarray(descriptor["grid_shape"], dtype=np.int64)[0] % 2 == 1)
        inverse = np.linalg.inv(SHEAR)
        du = np.einsum("jc,cj->j", matrix, inverse)
        assert np.allclose(
            du, 1.0 / np.asarray(descriptor["mesh_shape"], dtype=np.float64), rtol=0, atol=1e-15
        )
        assert np.allclose(matrix, du[:, None] * SHEAR, rtol=0, atol=1e-15)
        weights = np.asarray(session.box_grid_weights(), dtype=np.float64)
        delta_v = abs(float(np.linalg.det(SHEAR))) * float(np.prod(du))
        assert np.all(np.abs(weights - delta_v) <= 1e-14 * delta_v)
        assert abs(float(weights.sum()) - points.shape[0] * delta_v) <= 1e-12 * points.shape[0]
        stencil = np.asarray(session.box_upload_weights(), dtype=np.float64).reshape(-1, 64)
        assert np.max(np.abs(stencil.sum(axis=1) - 1.0)) <= 1e-12
        grid_shape = tuple(
            int(axis) for axis in session.box_cache_descriptor()["stencil_grid_shape"]
        )
        grid = np.ones((1, int(np.prod(grid_shape))), dtype=np.complex128)
        context = session._impl._context
        uploaded = np.asarray(
            context.upload_boxes_from_grid(np.ascontiguousarray(grid), 1), dtype=np.complex128
        )
        worst = float(np.max(np.abs(uploaded - 1.0)))
        print(f"BOX_ANCHOR_NONORTH_CONST_FIELD max_abs={worst:.3e}")
        assert worst <= 1e-12  # 非正交 W 有效性硬门（Hermite 权和高 = 1）
    finally:
        session.close()


def test_nonorthogonal_spherical_tables_track_relative_displacement(si_upf: dict) -> None:
    """非正交球格点表：锚位与参考一致；离锚后表值按相对位移更新、球 stencil（固定锚）不动。"""
    session = _cached(
        si_upf, cell=SHEAR, spherical_radial_order=ORDERS[0], spherical_angular_order=ORDERS[1]
    )
    try:
        descriptor = session.box_cache_descriptor()
        offsets, _weights = build_spherical_grid(ORDERS[0], ORDERS[1], RC)
        radii = np.linalg.norm(offsets, axis=1)
        reference = reference_beta_y(
            session, radii, _unit_directions(offsets, radii), _support_radii(si_upf)
        )
        table = np.asarray(session.box_beta_y_spherical(), dtype=np.float64).reshape(reference.shape).copy()
        assert np.max(np.abs(table - reference)) <= 1e-11
        assert descriptor["beta_y_spherical_rows"] == [int(reference.shape[0])]
        assert descriptor["beta_y_spherical_offsets"] == [0, int(reference.size)]
        stencil_before = np.asarray(session.spherical_upload_weights(), dtype=np.float64).copy()
        offsets_before = np.asarray(session.spherical_upload_offsets(), dtype=np.float64).copy()
        # 原子离锚 δ=0.05（不重锚）：球表按 offset − (R_new − anchor) 重建；球 stencil 固定锚不动。
        moved = POSITIONS + np.array([[0.05, 0.0, 0.0]])
        set_positions_charges(session, moved, np.array([4.0]))
        init_box_cache(session, [si_upf])
        relative = offsets - (moved[0] - POSITIONS[0])
        radii_moved = np.linalg.norm(relative, axis=1)
        reference_moved = reference_beta_y(
            session, radii_moved, _unit_directions(relative, radii_moved), _support_radii(si_upf)
        )
        moved_table = np.asarray(session.box_beta_y_spherical(), dtype=np.float64).reshape(
            reference_moved.shape
        )
        assert np.max(np.abs(moved_table - reference_moved)) <= 1e-11
        assert not np.array_equal(moved_table, table)
        assert np.array_equal(np.asarray(session.spherical_upload_weights()), stencil_before)
        assert np.array_equal(np.asarray(session.spherical_upload_offsets()), offsets_before)
        # 反向：原子回到锚位 ⇒ 球表恢复锚位值（逐位/容差）。
        set_positions_charges(session, POSITIONS.copy(), np.array([4.0]))
        init_box_cache(session, [si_upf])
        restored = np.asarray(session.box_beta_y_spherical(), dtype=np.float64).reshape(
            reference.shape
        )
        assert np.max(np.abs(restored - table)) <= 1e-13
    finally:
        session.close()


def test_fixed_anchor_positions_decoupling_and_s2_refresh(si_upf: dict) -> None:
    """D4：小位移后几何仍有效、盒点不动；S2 过期指路 init_box_cache；重建后数值按新相对位移。"""
    session = _cached(si_upf)
    try:
        first = session.box_cache_descriptor()
        points_before = np.asarray(session.box_points(), dtype=np.float64).copy()
        short_before = np.asarray(session.box_short_values(), dtype=np.float64).copy()
        gradient_before = np.asarray(session.box_short_gradient(), dtype=np.float64).copy()
        weights_before = np.asarray(session.box_upload_weights(), dtype=np.float64).copy()
        offsets_before = np.asarray(session.box_upload_offsets(), dtype=np.float64).copy()
        s2_before = int(first["s2_key"])
        # 幂等：同声明重跑 init_box_cache ⇒ 缓存命中（s2_key 不变、计数不增）。
        init_box_cache(session, [si_upf])
        repeat = session.box_cache_descriptor()
        assert int(repeat["s2_key"]) == s2_before
        assert int(repeat["table_build_count"]) == int(first["table_build_count"])
        # 小位移 δ=0.05：require_boxes 通过、box_points 逐位不动、S2 守卫指路 init_box_cache。
        moved = POSITIONS + np.array([[0.05, 0.0, 0.0]])
        set_positions_charges(session, moved, np.array([4.0]))
        require_boxes(session)
        assert np.array_equal(np.asarray(session.box_points()), points_before)
        with pytest.raises(RuntimeError, match="init_box_cache"):
            session.box_short_values()
        with pytest.raises(RuntimeError, match="init_box_cache"):
            session.box_short_gradient()
        init_box_cache(session, [si_upf])
        updated = session.box_cache_descriptor()
        assert int(updated["s2_key"]) != s2_before
        assert int(updated["table_build_count"]) == int(first["table_build_count"]) + 1
        assert np.array_equal(np.asarray(session.box_points()), points_before)
        assert np.array_equal(np.asarray(session.box_upload_weights()), weights_before)
        assert np.array_equal(np.asarray(session.box_upload_offsets()), offsets_before)
        deltas = points_before - moved[0]
        radii = np.linalg.norm(deltas, axis=1)
        short = np.asarray(session.box_short_values(), dtype=np.float64)
        assert np.max(np.abs(short - reference_vsr(si_upf, session, radii))) <= 1e-12
        assert not np.array_equal(short, short_before)
        gradient = np.asarray(session.box_short_gradient(), dtype=np.float64)
        fd = _centered_fd_vsr(si_upf, session, deltas, radii)
        inside = (radii > 1e-6) & (radii <= RC)
        assert float(np.max(np.abs(gradient[inside] - fd[inside]))) <= GRADIENT_FD_TOL
        assert not np.array_equal(gradient, gradient_before)
    finally:
        session.close()


def test_push_box_short_gradient_explicit_writeback(si_upf: dict) -> None:
    """ADR-0056 显式数据面：``box_short_gradient`` 读→改→写回→读回闭环（正交小盒）。"""
    session = _cached(si_upf)
    try:
        # 读取器为 threads 零拷贝视图 ⇒ 先拷贝原文，写回后再比对。
        g0 = np.asarray(session.box_short_gradient(), dtype=np.float64).copy()
        assert g0.ndim == 2 and g0.shape[1] == 3 and g0.shape[0] > 0
        assert np.any(g0 != 0.0)
        g1 = g0 * 0.5 + np.array([1e-3, -2e-3, 3e-3], dtype=np.float64)
        written = session.push_box_short_gradient(g1)
        assert np.asarray(written, dtype=np.float64).reshape(-1).size == g0.size
        g_back = np.asarray(session.box_short_gradient(), dtype=np.float64)
        assert np.allclose(g_back, g1, rtol=0, atol=1e-14)
        assert not np.array_equal(g_back, g0)
    finally:
        session.close()


def test_over_margin_displacement_raises_allocate_boxes_and_recovers(si_upf: dict) -> None:
    """超出 ``rc + box_margin`` 安全裕度 ⇒ ``RuntimeError`` 含 ``allocate_boxes``；移回恢复。"""
    session = _cached(si_upf)
    try:
        far = POSITIONS + np.array([[0.6 * LATTICE, 0.0, 0.0]])
        set_positions_charges(session, far, np.array([4.0]))
        require_boxes(session)  # 几何锚仍有效（不含实时 positions）
        with pytest.raises(RuntimeError, match="allocate_boxes"):
            init_box_cache(session, [si_upf])
        assert session.box_cache_ready is True  # 守卫不销毁已有缓存
        set_positions_charges(session, POSITIONS.copy(), np.array([4.0]))
        init_box_cache(session, [si_upf])
        assert session.box_cache_ready is True
    finally:
        session.close()
