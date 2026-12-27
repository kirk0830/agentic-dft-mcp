"""wave-24/C19（ADR-0077 D3-a）：G 加权逐盒矩 gather 原语（力/应力共享基础导数核）。

覆盖：
1. 空矩 gather 与既有 gather 逐位相等（共享单一内部实现，空 span = 无矩）。
2. 逐盒参考 M[b,k,g,d] = i·g_d·contrib_b，contrib_b = Σ_{p∈box b} v_p e^{−iG·r_p}
   （w=4/6/8/12 实测精度表；w=8 ≤ 1e-9、w=12 ≤ 1e-12，禁宣称机器精度）。
3. 矩 vs origin-FD 容差（实测钉死，非机器精度门）。
4. 同 rank 重复逐位（矩与系数均 tobytes 相同）。
5. 空批 no-op；尺寸/几何不符 ValueError。
6. 驻留 context 原语 s=1/s≥2 两支：系数与 box_spectral_gather 逐位相同 + 矩参考容差。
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

import adm  # noqa: E402
from adm.io import read_upf  # noqa: E402
from adm.session import init_box_spectral  # noqa: E402

import test_box_coupling as coupling  # noqa: E402

DATA = REPO_ROOT / "tests" / "data" / "Si.pz-n-nc.UPF"


def _grid_arrays(shapes: list[tuple[int, int, int]]) -> tuple[np.ndarray, ...]:
    origins, spacings, shape_rows, offsets = [], [], [], [0]
    for box, dims in enumerate(shapes):
        origins.append([0.13 + 0.07 * box, -0.27 + 0.03 * box, 0.51 - 0.05 * box])
        spacings.append([0.35, 0.33, 0.41])
        shape_rows.append(list(dims))
        offsets.append(offsets[-1] + int(np.prod(dims)))
    return (
        np.ascontiguousarray(origins, dtype=np.float64).reshape(-1),
        np.ascontiguousarray(spacings, dtype=np.float64).reshape(-1),
        np.ascontiguousarray(shape_rows, dtype=np.float64).reshape(-1),
        np.ascontiguousarray(offsets, dtype=np.int64),
    )


def _box_points(origin: np.ndarray, spacing: np.ndarray, shape: np.ndarray) -> np.ndarray:
    origin_rows = np.asarray(origin, dtype=np.float64).reshape(-1, 3)
    spacing_rows = np.asarray(spacing, dtype=np.float64).reshape(-1, 3)
    shape_rows = np.rint(np.asarray(shape, dtype=np.float64)).astype(np.int64).reshape(-1, 3)
    points = []
    for box in range(origin_rows.shape[0]):
        axes = [
            origin_rows[box, axis] + np.arange(shape_rows[box, axis]) * spacing_rows[box, axis]
            for axis in range(3)
        ]
        mesh = np.meshgrid(axes[0], axes[1], axes[2], indexing="ij")
        points.append(np.stack([axis.ravel(order="C") for axis in mesh], axis=1))
    return np.ascontiguousarray(np.concatenate(points, axis=0), dtype=np.float64)


def _analytic_moments(
    origin: np.ndarray,
    spacing: np.ndarray,
    shape: np.ndarray,
    values: np.ndarray,
    nbands: int,
    ng: int,
    g_vectors: np.ndarray,
) -> np.ndarray:
    """独立逐盒参考：M[b,k,g,d] = i·g_d·Σ_{p∈b} v_{k,p} e^{−iG·r_p}。"""
    shape_rows = np.rint(np.asarray(shape, dtype=np.float64)).astype(np.int64).reshape(-1, 3)
    offsets = np.concatenate([[0], np.cumsum(np.prod(shape_rows, axis=1))]).astype(np.int64)
    points = _box_points(origin, spacing, shape)
    phase = np.exp(-1j * (points @ g_vectors.T))
    expected = np.zeros((shape_rows.shape[0], nbands, ng, 3), dtype=np.complex128)
    for box in range(shape_rows.shape[0]):
        start, stop = int(offsets[box]), int(offsets[box + 1])
        contrib = values[:, start:stop] @ phase[start:stop]
        expected[box] = 1j * contrib[:, :, None] * g_vectors[None, :, :]
    return expected


def _relative_error(actual: np.ndarray, expected: np.ndarray) -> float:
    scale = max(1.0, float(np.max(np.abs(expected)))) if expected.size else 1.0
    return float(np.max(np.abs(actual - expected))) / scale if actual.size else 0.0


def _spectral_handle(shapes: list[tuple[int, int, int]], width: int) -> tuple[object, object, tuple]:
    comm = adm.parallel.CommunicationDomain()
    handle = adm.pw.BoxSpectral(comm)
    arrays = _grid_arrays(shapes)
    handle.prepare(*arrays, width)
    return comm, handle, arrays


def _sample(shapes: list[tuple[int, int, int]], seed: int = 20261222):
    origin, spacing, shape, offsets = _grid_arrays(shapes)
    rng = np.random.default_rng(seed)
    nbands, ng = 2, 31
    scale = 0.9 * np.pi / np.min(spacing.reshape(-1, 3), axis=0)
    g_vectors = rng.uniform(-1.0, 1.0, size=(ng, 3)) * scale
    total = int(offsets[-1])
    values = rng.normal(size=(nbands, total)) + 1j * rng.normal(size=(nbands, total))
    values = np.ascontiguousarray(values, dtype=np.complex128)
    return origin, spacing, shape, offsets, values, nbands, ng, g_vectors


def test_empty_moment_gather_is_bitwise_equal_to_gather() -> None:
    shapes = [(5, 6, 7), (6, 5, 4)]
    origin, spacing, shape, offsets, values, nbands, ng, g_vectors = _sample(shapes)
    _comm, handle, arrays = _spectral_handle(shapes, 8)
    gathered = adm.pw.gather_boxes_to_g(handle, *arrays, values, nbands, ng, g_vectors)
    coefficients, moments = adm.pw.gather_boxes_moments(
        handle, *arrays, values, nbands, ng, g_vectors
    )
    assert coefficients.shape == (nbands, ng)
    assert moments.shape == (2, nbands, ng, 3)
    assert coefficients.tobytes() == gathered.tobytes()
    assert gathered.shape == (nbands, ng)


def test_moment_matches_per_box_reference_w4_to_w12() -> None:
    shapes = [(5, 6, 7), (6, 5, 4)]
    origin, spacing, shape, offsets, values, nbands, ng, g_vectors = _sample(shapes)
    expected = _analytic_moments(origin, spacing, shape, values, nbands, ng, g_vectors)
    errors = {}
    for width in (4, 6, 8, 12):
        _comm, handle, arrays = _spectral_handle(shapes, width)
        coefficients, moments = adm.pw.gather_boxes_moments(
            handle, *arrays, values, nbands, ng, g_vectors
        )
        error = _relative_error(moments, expected)
        errors[width] = error
        print(f"BOX_MOMENT_BIND width={width} max_rel_error={error:.3e}")
        if width == 8:
            assert error <= 1e-9
        if width == 12:
            assert error <= 1e-12
    assert errors[12] < errors[8] < errors[6] < errors[4]


def test_moment_matches_origin_finite_difference() -> None:
    shapes = [(4, 5, 6), (5, 4, 4)]
    origin, spacing, shape, offsets, values, nbands, ng, g_vectors = _sample(shapes, seed=7)
    _comm, handle, arrays = _spectral_handle(shapes, 8)
    _coefficients, moments = adm.pw.gather_boxes_moments(
        handle, *arrays, values, nbands, ng, g_vectors
    )
    delta = 1e-5
    worst, scale = 0.0, 1.0
    shape_rows = np.rint(shape).astype(np.int64).reshape(-1, 3).shape[0]
    for box in range(shape_rows):
        for direction in range(3):
            plus = adm.parallel.CommunicationDomain()
            minus = adm.parallel.CommunicationDomain()
            origin_plus = origin.copy()
            origin_minus = origin.copy()
            origin_plus[box * 3 + direction] += delta
            origin_minus[box * 3 + direction] -= delta
            plus_handle = adm.pw.BoxSpectral(plus)
            plus_handle.prepare(origin_plus, spacing, shape, offsets, 8)
            minus_handle = adm.pw.BoxSpectral(minus)
            minus_handle.prepare(origin_minus, spacing, shape, offsets, 8)
            c_plus = adm.pw.gather_boxes_to_g(plus_handle, origin_plus, spacing, shape, offsets,
                                              values, nbands, ng, g_vectors)
            c_minus = adm.pw.gather_boxes_to_g(minus_handle, origin_minus, spacing, shape, offsets,
                                               values, nbands, ng, g_vectors)
            derivative = (c_plus - c_minus) / (2.0 * delta)
            # ∂gather/∂origin_{b,d} = −i·g_d·contrib_b = −M[b,k,g,d]。
            target = -derivative
            diff = np.abs(moments[box, :, :, direction] - target)
            worst = max(worst, float(np.max(diff)))
            scale = max(scale, float(np.max(np.abs(target))))
    relative = worst / scale
    print(f"BOX_MOMENT_ORIGIN_FD delta={delta:.1e} max_rel_error={relative:.3e}")
    assert relative <= 1e-7


def test_moment_gather_repeated_batches_are_bitwise_identical() -> None:
    shapes = [(4, 5, 6), (5, 4, 4)]
    _origin, _spacing, _shape, _offsets, values, nbands, ng, g_vectors = _sample(shapes, seed=11)
    _comm, handle, arrays = _spectral_handle(shapes, 8)
    c_one, m_one = adm.pw.gather_boxes_moments(
        handle, *arrays, values, nbands, ng, g_vectors
    )
    c_two, m_two = adm.pw.gather_boxes_moments(
        handle, *arrays, values, nbands, ng, g_vectors
    )
    assert c_one.tobytes() == c_two.tobytes()
    assert m_one.tobytes() == m_two.tobytes()


def test_moment_gather_empty_batch_and_invalid_arguments() -> None:
    shapes = [(4, 5, 6)]
    origin, spacing, shape, offsets, values, nbands, ng, g_vectors = _sample(shapes, seed=3)
    _comm, handle, arrays = _spectral_handle(shapes, 8)
    total = int(offsets[-1])

    # 空批 no-op（nbands==0）。
    coefficients, moments = adm.pw.gather_boxes_moments(
        handle, *arrays, np.zeros((0, total), np.complex128), 0, ng, g_vectors
    )
    assert coefficients.shape == (0, ng) and moments.shape == (1, 0, ng, 3)
    # ng==0 空和/无矩。
    coefficients, moments = adm.pw.gather_boxes_moments(
        handle, *arrays, values, nbands, 0, np.zeros((0, 3), np.float64)
    )
    assert coefficients.shape == (nbands, 0) and moments.shape == (1, nbands, 0, 3)

    # 尺寸/形状不符拒绝。
    with pytest.raises(ValueError):
        adm.pw.gather_boxes_moments(
            handle, *arrays, np.ones((nbands, total + 1), np.complex128), nbands, ng, g_vectors
        )
    with pytest.raises(ValueError):
        adm.pw.gather_boxes_moments(
            handle, *arrays, values, nbands, ng, np.zeros((ng, 2), np.float64)
        )
    with pytest.raises(TypeError):
        adm.pw.gather_boxes_moments(
            handle, *arrays, values.real.astype(np.float64), nbands, ng, g_vectors
        )
    # 几何不符 / 未 prepare 拒绝。
    moved = origin.copy()
    moved[0] += 0.25
    with pytest.raises(ValueError, match="prepare"):
        adm.pw.gather_boxes_moments(
            handle, moved, spacing, shape, offsets, values, nbands, ng, g_vectors
        )
    fresh = adm.pw.BoxSpectral(adm.parallel.CommunicationDomain())
    with pytest.raises(ValueError, match="prepare"):
        adm.pw.gather_boxes_moments(
            fresh, origin, spacing, shape, offsets, values, nbands, ng, g_vectors
        )


@pytest.fixture(scope="module")
def si_upf() -> dict:
    return read_upf(DATA)


@pytest.mark.parametrize("refine", [1, 2])
def test_context_primitive_s1_and_s2_branches(si_upf: dict, refine: int) -> None:
    session = coupling._session(si_upf, refine=refine)
    try:
        init_box_spectral(session, 8)
        context = session._impl._context
        origin = np.asarray(session.box_grid_origin(), dtype=np.float64)
        spacing = np.asarray(session.box_grid_spacing(), dtype=np.float64)
        shape = np.asarray(session.box_grid_shape(), dtype=np.float64)
        shape_rows = np.rint(shape).astype(np.int64).reshape(-1, 3)
        points = _box_points(origin, spacing, shape)
        total = points.shape[0]
        rng = np.random.default_rng(20261222 + refine)
        nbands, ng = 2, 25
        scale = 0.9 * np.pi / np.min(spacing.reshape(-1, 3), axis=0)
        g_vectors = rng.uniform(-1.0, 1.0, size=(ng, 3)) * scale
        values = np.ascontiguousarray(
            rng.normal(size=(nbands, total)) + 1j * rng.normal(size=(nbands, total)),
            dtype=np.complex128,
        )
        coefficients, moments = context.box_spectral_gather_moment(
            values, nbands, ng, g_vectors
        )
        gathered = context.box_spectral_gather(values, nbands, ng, g_vectors)
        assert coefficients.shape == (nbands, ng)
        assert moments.shape == (shape_rows.shape[0], nbands, ng, 3)
        assert coefficients.tobytes() == gathered.tobytes()
        expected = _analytic_moments(
            origin, spacing, shape_rows.ravel(), values, nbands, ng, g_vectors
        )
        error = _relative_error(moments, expected)
        print(f"BOX_MOMENT_CONTEXT refine={refine} max_rel_error={error:.3e}")
        assert error <= 1e-9
        repeat_coefficients, repeat_moments = context.box_spectral_gather_moment(
            values, nbands, ng, g_vectors
        )
        assert coefficients.tobytes() == repeat_coefficients.tobytes()
        assert moments.tobytes() == repeat_moments.tobytes()
    finally:
        session.close()
