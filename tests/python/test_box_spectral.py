"""wave-22/B3：盒局域 KB 窗 NUFFT 核（BoxSpectral 绑定 + session 驻留原语，threads 轨门实测）。

覆盖：
1. 绑定 oracle：spread_g_to_boxes vs W4 ``adm.pw.spectral_sum``（公度 + 非公度随机 G；
   w=4/6/8/12 实测表；w=8 ≤ 1e-8、w=12 ≤ 1e-12 相对误差硬门）。
2. 伴随：gather_boxes_to_g 为 spread 的离散伴随（⟨spread(c),v⟩ = ⟨c,gather(v)⟩）。
3. 负例/边界：ng=0（spread 清零）、空批 no-op、尺寸/几何/宽度拒绝、非有限 G 传播 NaN。
4. session 驻留面：init_box_spectral / 描述符（padded shapes = max(2n,2w) ≥ 2w）/ 守卫 /
   act 消费驻留窗表（重复 act 零重建计数）；几何与 kernel_width 变更显式指路；clean 作废；
   GPU declare-unsupported。
5. 成本记录（非门）：w 扫描耗时表。
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np  # noqa: I001

REPO_ROOT = Path(__file__).resolve().parents[2]
for _extra in (REPO_ROOT / "python", REPO_ROOT / "tests" / "python"):
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

import pytest  # noqa: E402

pytest.importorskip("adm._core", reason="需要 C++ 扩展 adm._core（cmake --build build-py）")

import adm  # noqa: E402
from adm.io import read_upf  # noqa: E402
from adm.session import Session, init_box_spectral, set_positions_charges  # noqa: E402
from adm.session._box_spectral import require_box_spectral  # noqa: E402

DATA = REPO_ROOT / "tests" / "data" / "Si.pz-n-nc.UPF"
LATTICE = 8.0
CUTOFF = 1.0
RC = 2.5
ETA = 15.0
POSITIONS = np.array([[4.0, 4.0, 4.0]])


def _grid_arrays(shapes: list[tuple[int, int, int]]) -> tuple[np.ndarray, ...]:
    origins = []
    spacings = []
    shapes_flat = []
    offsets = [0]
    for box, dims in enumerate(shapes):
        origins.append([0.13 + 0.07 * box, -0.27 + 0.03 * box, 0.51 - 0.05 * box])
        spacings.append([0.35, 0.33, 0.41])
        shapes_flat.append(list(dims))
        offsets.append(offsets[-1] + int(np.prod(dims)))
    return (
        np.ascontiguousarray(origins, dtype=np.float64).reshape(-1),
        np.ascontiguousarray(spacings, dtype=np.float64).reshape(-1),
        np.ascontiguousarray(shapes_flat, dtype=np.float64).reshape(-1),
        np.ascontiguousarray(offsets, dtype=np.int64),
    )


def _box_points(origin: np.ndarray, spacing: np.ndarray, shapes: np.ndarray) -> np.ndarray:
    origin_rows = np.asarray(origin, dtype=np.float64).reshape(-1, 3)
    spacing_rows = np.asarray(spacing, dtype=np.float64).reshape(-1, 3)
    shape_rows = np.asarray(shapes, dtype=np.float64).reshape(-1, 3)
    points = []
    for box in range(origin_rows.shape[0]):
        dims = [int(value) for value in shape_rows[box]]
        axes = [
            origin_rows[box, axis] + np.arange(dims[axis]) * spacing_rows[box, axis]
            for axis in range(3)
        ]
        mesh_x, mesh_y, mesh_z = np.meshgrid(axes[0], axes[1], axes[2], indexing="ij")
        points.append(
            np.stack(
                [mesh_x.ravel(order="C"), mesh_y.ravel(order="C"), mesh_z.ravel(order="C")],
                axis=1,
            )
        )
    return np.ascontiguousarray(np.concatenate(points, axis=0), dtype=np.float64)


def _relative_error(actual: np.ndarray, expected: np.ndarray) -> float:
    scale = max(1.0, float(np.max(np.abs(expected))))
    return float(np.max(np.abs(actual - expected))) / scale


def _spectral_handle(shapes, width):
    comm = adm.parallel.CommunicationDomain()
    handle = adm.pw.BoxSpectral(comm)
    arrays = _grid_arrays(shapes)
    handle.prepare(*arrays, width)
    return comm, handle, arrays


# --------------------------------------------------------------------------- 绑定 oracle


@pytest.mark.parametrize("commensurate", [False, True])
def test_spread_matches_w4_oracle_commensurate_and_noncommensurate(commensurate: bool) -> None:
    shapes = [(5, 6, 7), (6, 5, 4)] if not commensurate else [(8, 8, 8)]
    origin, spacing, shape, offsets = _grid_arrays(shapes)
    points = _box_points(origin, spacing, shape)
    total = int(offsets[-1])
    ng = 40
    nbands = 2
    rng = np.random.default_rng(20261219 + int(commensurate))
    if commensurate:
        dims = shapes[0]
        spacing_rows = spacing.reshape(-1, 3)
        grid = np.array(
            [
                (mx, my, mz)
                for mx in range(-2, 3)
                for my in range(-1, 2)
                for mz in range(-2, 3)
            ],
            dtype=np.float64,
        )
        g_vectors = np.stack(
            [
                2.0 * np.pi * grid[:, axis] / (dims[axis] * spacing_rows[0, axis])
                for axis in range(3)
            ],
            axis=1,
        )
        ng = int(g_vectors.shape[0])
    else:
        scale = 0.9 * np.pi / np.min(spacing, axis=0)
        g_vectors = rng.uniform(-1.0, 1.0, size=(ng, 3)) * scale
    coefficients = rng.normal(size=(nbands, ng)) + 1j * rng.normal(size=(nbands, ng))
    expected = np.asarray(adm.pw.spectral_sum(coefficients, g_vectors, points))
    errors = {}
    for width in (4, 6, 8, 12):
        _comm, handle, arrays = _spectral_handle(shapes, width)
        values = adm.pw.spread_g_to_boxes(
            handle, *arrays, coefficients, nbands, ng, g_vectors
        )
        assert values.shape == (nbands, total)
        error = _relative_error(values, expected)
        errors[width] = error
        print(
            f"BOX_NUFFT_BIND commensurate={commensurate} width={width} "
            f"max_rel_error={error:.3e}"
        )
        if width == 8:
            assert error <= 1e-8
        if width == 12:
            assert error <= 1e-12
    assert errors[12] < errors[8]


def test_gather_is_discrete_adjoint_and_zero_g_limits() -> None:
    shapes = [(5, 6, 7), (6, 5, 4)]
    origin, spacing, shape, offsets = _grid_arrays(shapes)
    total = int(offsets[-1])
    rng = np.random.default_rng(99)
    nbands, ng = 2, 37
    scale = 0.9 * np.pi / np.min(spacing, axis=0)
    g_vectors = rng.uniform(-1.0, 1.0, size=(ng, 3)) * scale
    coefficients = rng.normal(size=(nbands, ng)) + 1j * rng.normal(size=(nbands, ng))
    probe = rng.normal(size=(nbands, total)) + 1j * rng.normal(size=(nbands, total))
    for width in (8, 12):
        _comm, handle, arrays = _spectral_handle(shapes, width)
        spread = adm.pw.spread_g_to_boxes(handle, *arrays, coefficients, nbands, ng, g_vectors)
        gathered = adm.pw.gather_boxes_to_g(handle, *arrays, probe, nbands, ng, g_vectors)
        assert gathered.shape == (nbands, ng)
        lhs = np.sum(np.conj(spread) * probe)
        rhs = np.sum(np.conj(coefficients) * gathered)
        diff = abs(lhs - rhs) / max(1.0, abs(lhs), abs(rhs))
        print(f"BOX_NUFFT_BIND_ADJOINT width={width} rel={diff:.3e}")
        assert diff <= 1e-12

    # ng == 0：spread 输出显式清零；空批 no-op。
    _comm, handle, arrays = _spectral_handle(shapes, 8)
    zeros = adm.pw.spread_g_to_boxes(
        handle, *arrays, np.zeros((nbands, 0), np.complex128), nbands, 0,
        np.zeros((0, 3), np.float64),
    )
    assert zeros.shape == (nbands, total) and np.all(zeros == 0.0)
    empty = adm.pw.spread_g_to_boxes(
        handle, *arrays, np.zeros((0, 0), np.complex128), 0, 0, np.zeros((0, 3), np.float64)
    )
    assert empty.shape == (0, total)


def test_binding_rejections_and_nonfinite_propagation() -> None:
    shapes = [(4, 5, 6)]
    origin, spacing, shape, offsets = _grid_arrays(shapes)
    total = int(offsets[-1])
    _comm, handle, arrays = _spectral_handle(shapes, 8)
    coefficients = np.ones((2, 3), np.complex128)
    g_vectors = np.array([[0.1, 0.2, 0.3], [-0.4, 0.5, -0.6], [0.7, -0.8, 0.9]])
    # 宽度 0 / 超限拒绝。
    bad_handle = adm.pw.BoxSpectral(adm.parallel.CommunicationDomain())
    with pytest.raises(ValueError):
        bad_handle.prepare(*arrays, 0)
    with pytest.raises(ValueError):
        bad_handle.prepare(*arrays, 10**6)
    # 尺寸/dtype 拒绝。
    with pytest.raises(ValueError):
        adm.pw.spread_g_to_boxes(handle, *arrays, coefficients, 2, 4, g_vectors)
    with pytest.raises(ValueError):
        adm.pw.spread_g_to_boxes(handle, *arrays, coefficients, 2, 3, np.zeros((2, 3)))
    with pytest.raises(ValueError):
        adm.pw.gather_boxes_to_g(handle, *arrays, np.ones((2, total + 1), np.complex128), 2, 3,
                                 g_vectors)
    with pytest.raises(TypeError):
        adm.pw.spread_g_to_boxes(handle, *arrays, np.ones((2, 3), np.float64), 2, 3, g_vectors)
    # 非有限 G 传播 NaN。
    bad_g = g_vectors.copy()
    bad_g[0, 1] = np.nan
    values = adm.pw.spread_g_to_boxes(handle, *arrays, coefficients, 2, 3, bad_g)
    assert np.all(np.isnan(values.real) | np.isnan(values.imag))
    probe = np.ones((2, total), np.complex128)
    gathered = adm.pw.gather_boxes_to_g(handle, *arrays, probe, 2, 3, bad_g)
    assert np.isnan(gathered[0, 0].real)
    assert np.isfinite(gathered[0, 1].real)
    # 几何不符的 act 拒绝；未 prepare 拒绝。
    changed = _grid_arrays(shapes)
    changed[0][0] += 0.25
    with pytest.raises(ValueError, match="prepare"):
        adm.pw.spread_g_to_boxes(handle, *changed, coefficients, 2, 3, g_vectors)
    fresh = adm.pw.BoxSpectral(adm.parallel.CommunicationDomain())
    with pytest.raises(ValueError, match="prepare"):
        adm.pw.spread_g_to_boxes(fresh, *arrays, coefficients, 2, 3, g_vectors)


def test_binding_prepare_metering_padded_shapes_and_width_change() -> None:
    shapes = [(4, 5, 6), (8, 3, 7)]
    _comm, handle, arrays = _spectral_handle(shapes, 8)
    assert handle.window_build_count == 1
    assert handle.kernel_width == 8
    assert handle.window_bytes > 0 and handle.plan_bytes > 0
    padded = np.asarray(handle.padded_shapes)
    assert padded.shape == (2, 3)
    origin, spacing, shape, offsets = arrays
    expected = np.maximum(shape.reshape(-1, 3).astype(np.int64) * 2, 16)
    assert np.array_equal(padded, expected)
    assert np.all(padded >= 16)  # 每轴 padded ≥ 2w
    handle.prepare(*arrays, 8)
    assert handle.window_build_count == 1
    coefficients = np.ones((1, 2), np.complex128)
    g_vectors = np.array([[0.1, 0.2, 0.3], [-0.2, 0.1, 0.4]])
    for _ in range(3):
        adm.pw.spread_g_to_boxes(handle, *arrays, coefficients, 1, 2, g_vectors)
    assert handle.window_build_count == 1
    handle.prepare(*arrays, 12)
    assert handle.window_build_count == 2
    assert handle.kernel_width == 12
    assert np.array_equal(
        np.asarray(handle.padded_shapes),
        np.maximum(shape.reshape(-1, 3).astype(np.int64) * 2, 24),
    )


# --------------------------------------------------------------------------- session 驻留面


@pytest.fixture(scope="module")
def si_upf() -> dict:
    return read_upf(DATA)


def _si_session(upf: dict) -> Session:
    angular = np.array(
        [int(beta["angular_momentum"]) for beta in upf["nonlocal"]["beta"]], dtype=np.int32
    )
    nmesh = int(np.asarray(upf["mesh"]["r"]).size)
    session = Session()
    session.setup((np.eye(3) * LATTICE).ravel(), CUTOFF, np.zeros((1, 3)))
    session.allocate_eigensolve(2, 2)
    session.allocate_kb(angular, 1)
    session.allocate_forces(
        1, [angular], [nmesh], np.array([0], dtype=np.uint8), np.zeros(1, dtype=np.int32), 4.0
    )
    set_positions_charges(session, POSITIONS.copy(), np.array([4.0]))
    session.allocate_boxes(np.array([RC]), eta=ETA)
    return session


def test_box_spectral_session_prepare_descriptor_act_and_metering(si_upf: dict) -> None:
    session = _si_session(si_upf)
    try:
        with pytest.raises(RuntimeError, match="init_box_spectral"):
            session.box_spectral_descriptor()
        with pytest.raises(ValueError):
            init_box_spectral(session, 0)
        init_box_spectral(session, 8)
        assert session.box_spectral_ready is True
        descriptor = session.box_spectral_descriptor()
        assert descriptor["nbox"] == 1
        assert descriptor["kernel_width"] == 8
        assert descriptor["window_build_count"] == 1
        assert descriptor["window_bytes"] > 0 and descriptor["plan_bytes"] > 0
        shape = np.asarray(session.box_grid_shape(), dtype=np.int64).reshape(1, 3)
        padded = np.asarray(descriptor["padded_shapes"], dtype=np.int64)
        assert np.array_equal(padded, np.maximum(2 * shape, 16))
        origin = np.asarray(session.box_grid_origin(), dtype=np.float64)
        spacing = np.asarray(session.box_grid_spacing(), dtype=np.float64)
        points = _box_points(origin, spacing, shape)
        total = int(points.shape[0])
        rng = np.random.default_rng(20261219)
        ng, nbands = 25, 2
        g_vectors = rng.uniform(-1, 1, size=(ng, 3)) * (0.9 * np.pi / np.min(spacing, axis=0))
        coefficients = rng.normal(size=(nbands, ng)) + 1j * rng.normal(size=(nbands, ng))
        values = session.spread_g_to_boxes(coefficients, nbands, ng, g_vectors)
        expected = np.asarray(adm.pw.spectral_sum(coefficients, g_vectors, points))
        error = _relative_error(values, expected)
        print(f"BOX_NUFFT_SESSION_SPREAD w=8 max_rel_error={error:.3e}")
        assert error <= 1e-8
        gathered = session.gather_boxes_to_g(values, nbands, ng, g_vectors)
        assert gathered.shape == (nbands, ng)
        # 伴随恒等式（session 轨）。
        probe = rng.normal(size=values.shape) + 1j * rng.normal(size=values.shape)
        spread_probe = session.spread_g_to_boxes(coefficients, nbands, ng, g_vectors)
        gather_probe = session.gather_boxes_to_g(probe, nbands, ng, g_vectors)
        lhs = np.sum(np.conj(spread_probe) * probe)
        rhs = np.sum(np.conj(coefficients) * gather_probe)
        assert abs(lhs - rhs) / max(1.0, abs(lhs), abs(rhs)) <= 1e-12
        # 重复 init/act：零窗表重建（计量硬门）。
        init_box_spectral(session, 8)
        for _ in range(3):
            session.spread_g_to_boxes(coefficients, nbands, ng, g_vectors)
            session.box_spectral_descriptor()
        assert session.box_spectral_descriptor()["window_build_count"] == 1
        require_box_spectral(session)
    finally:
        session.close()


def test_box_spectral_session_guards_width_change_and_clean(si_upf: dict) -> None:
    session = _si_session(si_upf)
    try:
        with pytest.raises(RuntimeError, match="init_box_spectral"):
            session.spread_g_to_boxes(np.zeros((1, 1), np.complex128), 1, 1, np.zeros((1, 3)))
        init_box_spectral(session, 8)
        init_box_spectral(session, 12)
        assert session.box_spectral_descriptor()["window_build_count"] == 2
        assert session.box_spectral_descriptor()["kernel_width"] == 12
        original_origin = np.asarray(session.box_grid_origin(), dtype=np.float64)
        session.push_box_grid_origin(original_origin + 0.1)
        with pytest.raises(RuntimeError, match="init_box_spectral"):
            session.box_spectral_descriptor()
        with pytest.raises(RuntimeError, match="init_box_spectral"):
            session.spread_g_to_boxes(np.zeros((1, 1), np.complex128), 1, 1, np.zeros((1, 3)))
        init_box_spectral(session, 12)
        assert session.box_spectral_descriptor()["window_build_count"] == 3
        require_box_spectral(session)
        # 同值写回不重建。
        session.push_box_grid_origin(np.asarray(session.box_grid_origin()))
        require_box_spectral(session)
        init_box_spectral(session, 12)
        assert session.box_spectral_descriptor()["window_build_count"] == 3
        # positions 移动 ⇒ B1 守卫指路 allocate_boxes；重建后需重 init。
        set_positions_charges(session, POSITIONS.copy() + 0.25, np.array([4.0]))
        with pytest.raises(RuntimeError, match="positions 指纹"):
            session.box_spectral_descriptor()
        session.allocate_boxes(np.array([RC]), eta=ETA)
        with pytest.raises(RuntimeError, match="init_box_spectral"):
            session.box_spectral_descriptor()
        init_box_spectral(session, 12)
        assert session.box_spectral_ready is True
        session.clean()
        assert session.box_spectral_ready is False
        with pytest.raises(RuntimeError, match="allocate_boxes"):
            session.box_spectral_descriptor()
    finally:
        session.close()


def test_box_spectral_branch_closure_gpu_and_unknown_backend() -> None:
    class _GpuStub:
        backend = "gpu"

    # GPU 轨（wave-25/G3）NUFFT 窗/去卷积 device 表已实装：缺盒几何槽时消费守卫显式指路 allocate_boxes。
    with pytest.raises(RuntimeError, match="allocate_boxes"):
        init_box_spectral(_GpuStub(), 8)
    with pytest.raises(RuntimeError, match="allocate_boxes"):
        require_box_spectral(_GpuStub())

    class _WeirdStub:
        backend = "weird"

    with pytest.raises(NotImplementedError, match="threads / mpi"):
        init_box_spectral(_WeirdStub(), 8)


def test_box_spectral_cost_record_w_scan() -> None:
    """成本如实记录（非门）：w 扫描 spread 单盒单带耗时。"""
    shapes = [(8, 8, 8)]
    origin, spacing, shape, offsets = _grid_arrays(shapes)
    total = int(offsets[-1])
    rng = np.random.default_rng(5)
    ng = 200
    coefficients = np.ones((1, ng), np.complex128)
    g_vectors = rng.uniform(-1, 1, size=(ng, 3)) * (0.9 * np.pi / np.min(spacing, axis=0))
    timings = {}
    for width in (4, 8, 12):
        _comm, handle, arrays = _spectral_handle(shapes, width)
        adm.pw.spread_g_to_boxes(handle, *arrays, coefficients, 1, ng, g_vectors)  # 预热
        best = None
        for _ in range(10):
            start = time.perf_counter()
            adm.pw.spread_g_to_boxes(handle, *arrays, coefficients, 1, ng, g_vectors)
            best = (time.perf_counter() - start) if best is None else min(
                best, time.perf_counter() - start
            )
        timings[width] = float(best * 1e3)
    print(f"BOX_NUFFT_COST w_scan_ms={timings} total_points={total}")
    assert all(value > 0.0 for value in timings.values())
