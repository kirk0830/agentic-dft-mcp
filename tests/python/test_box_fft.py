"""wave-22/B3：盒局域 3D FFT 核（adm.pw BoxFft 绑定 + session 驻留原语，threads 轨门实测）。

覆盖：
1. 绑定 oracle：逐盒 fftn/nb 与 nb·ifftn 口径对照（numpy；double + complex128；含 5-smooth 与
   非光滑尺寸），roundtrip 互逆；空批 no-op；尺寸/几何不符拒绝；同值重 prepare + act 零重建计量。
2. session 驻留面：``init_box_fft`` / 描述符 / 守卫 / act 消费驻留 plan（重复 act 零重建计数）；
   positions / 盒几何表改写 ⇒ 显式 RuntimeError 指路；clean 作废；GPU declare-unsupported。
3. 成本记录（非门）：素数 41³ vs 5-smooth 45³ 单盒单带耗时对照（如实打印）。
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
from adm.session import Session, init_box_fft, set_positions_charges  # noqa: E402
from adm.session._box_fft import require_box_fft  # noqa: E402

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
        origins.append([0.11 + 0.07 * box, -0.23 + 0.03 * box, 0.37 - 0.05 * box])
        spacings.append([0.35, 0.33, 0.41])
        shapes_flat.append(list(dims))
        offsets.append(offsets[-1] + int(np.prod(dims)))
    return (
        np.ascontiguousarray(origins, dtype=np.float64).reshape(-1),
        np.ascontiguousarray(spacings, dtype=np.float64).reshape(-1),
        np.ascontiguousarray(shapes_flat, dtype=np.float64).reshape(-1),
        np.ascontiguousarray(offsets, dtype=np.int64),
    )


def _box_fft(shapes: list[tuple[int, int, int]]):
    comm = adm.parallel.CommunicationDomain()
    handle = adm.pw.BoxFft(comm)
    arrays = _grid_arrays(shapes)
    handle.prepare(*arrays)
    return comm, handle, arrays


def _numpy_box_fftn(values: np.ndarray, shapes: list[tuple[int, int, int]], forward: bool):
    total = values.shape[1]
    output = np.zeros_like(values, dtype=np.complex128)
    offset = 0
    for dims in shapes:
        nb = int(np.prod(dims))
        for band in range(values.shape[0]):
            block = np.asarray(values[band, offset : offset + nb]).reshape(dims)
            if forward:
                output[band, offset : offset + nb] = (np.fft.fftn(block) / nb).reshape(-1)
            else:
                output[band, offset : offset + nb] = (np.fft.ifftn(block) * nb).reshape(-1)
        offset += nb
    assert offset == total
    return output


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


# --------------------------------------------------------------------------- 绑定 oracle


def test_box_fft_binding_matches_numpy_oracle_complex_and_real() -> None:
    shapes = [(5, 6, 7), (8, 4, 6)]
    _comm, handle, arrays = _box_fft(shapes)
    origin, spacing, shape, offsets = arrays
    total = int(offsets[-1])
    rng = np.random.default_rng(20261219)
    nbands = 2

    values = rng.normal(size=(nbands, total)) + 1j * rng.normal(size=(nbands, total))
    coeff = adm.pw.fft_boxes_to_g(handle, origin, spacing, shape, offsets, values, nbands)
    assert coeff.shape == (nbands, total) and coeff.dtype == np.complex128
    expected = _numpy_box_fftn(values, shapes, forward=True)
    forward_error = float(np.max(np.abs(coeff - expected)))
    print(f"BOX_FFT_BIND_FORWARD_VS_NUMPY {forward_error:.3e}")
    assert forward_error <= 1e-11

    restored = adm.pw.fft_g_to_boxes(handle, origin, spacing, shape, offsets, coeff, nbands)
    expected_inverse = _numpy_box_fftn(coeff, shapes, forward=False)
    inverse_error = float(np.max(np.abs(restored - expected_inverse)))
    roundtrip = float(np.max(np.abs(restored - values)))
    print(f"BOX_FFT_BIND_INVERSE_VS_NUMPY {inverse_error:.3e} ROUNDTRIP {roundtrip:.3e}")
    assert inverse_error <= 1e-11
    assert roundtrip <= 1e-11

    real_values = rng.normal(size=(nbands, total))
    real_coeff = adm.pw.fft_boxes_to_g(
        handle, origin, spacing, shape, offsets, real_values, nbands
    )
    real_expected = _numpy_box_fftn(real_values, shapes, forward=True)
    real_error = float(np.max(np.abs(real_coeff - real_expected)))
    print(f"BOX_FFT_BIND_REAL_FORWARD_VS_NUMPY {real_error:.3e}")
    assert real_error <= 1e-11
    real_restored = adm.pw.fft_g_to_boxes(
        handle, origin, spacing, shape, offsets, real_coeff, nbands
    )
    assert float(np.max(np.abs(real_restored.real - real_values))) <= 1e-11
    assert float(np.max(np.abs(real_restored.imag))) <= 1e-11


def test_box_fft_binding_metering_and_geometry_change() -> None:
    shapes = [(4, 5, 6), (6, 6, 4)]
    _comm, handle, arrays = _box_fft(shapes)
    first_build = handle.plan_build_count
    first_bytes = handle.plan_bytes
    assert first_build == len(shapes)
    assert first_bytes > 0
    for _ in range(3):
        handle.prepare(*arrays)
    assert handle.plan_build_count == first_build
    assert handle.plan_bytes == first_bytes
    values = np.ones((1, int(arrays[3][-1])), dtype=np.complex128)
    for _ in range(3):
        adm.pw.fft_boxes_to_g(handle, *arrays, values, 1)
    assert handle.plan_build_count == first_build
    # 几何变更（shape/offsets 改变）⇒ 重建并累计。
    changed_shapes = [(4, 5, 6), (6, 6, 8)]
    changed = _grid_arrays(changed_shapes)
    handle.prepare(*changed)
    assert handle.plan_build_count == first_build + len(changed_shapes)
    assert handle.plan_bytes != first_bytes


def test_box_fft_binding_empty_batches_and_rejections() -> None:
    shapes = [(4, 5, 6)]
    _comm, handle, arrays = _box_fft(shapes)
    origin, spacing, shape, offsets = arrays
    total = int(offsets[-1])
    empty = adm.pw.fft_boxes_to_g(
        handle, origin, spacing, shape, offsets, np.zeros((0, total), np.complex128), 0
    )
    assert empty.shape == (0, total)
    # nbox == 0：空几何 prepare + act no-op。
    handle0 = adm.pw.BoxFft(adm.parallel.CommunicationDomain())
    empty_arrays = (
        np.zeros((0, 3), np.float64).reshape(-1),
        np.zeros((0, 3), np.float64).reshape(-1),
        np.zeros((0, 3), np.float64).reshape(-1),
        np.zeros(1, np.int64),
    )
    handle0.prepare(*empty_arrays)
    assert handle0.box_count == 0
    out = adm.pw.fft_boxes_to_g(
        handle0, *empty_arrays, np.zeros((2, 0), np.complex128), 2
    )
    assert out.shape == (2, 0)
    # 尺寸不符。
    with pytest.raises(ValueError):
        adm.pw.fft_boxes_to_g(
            handle, origin, spacing, shape, offsets, np.zeros((1, total + 1), np.complex128), 1
        )
    with pytest.raises(ValueError):
        adm.pw.fft_g_to_boxes(
            handle, origin, spacing, shape, offsets, np.zeros((1, total - 1), np.complex128), 1
        )
    # dtype / 非连续 / 非数组拒绝。
    with pytest.raises(TypeError):
        adm.pw.fft_boxes_to_g(
            handle, origin, spacing, shape, offsets, np.zeros((1, total), np.float32), 1
        )
    with pytest.raises(TypeError):
        adm.pw.fft_boxes_to_g(handle, origin, spacing, shape, offsets, [[0.0] * total], 1)
    strided = np.zeros((1, total * 2), np.complex128)[:, ::2]
    with pytest.raises(ValueError):
        adm.pw.fft_boxes_to_g(handle, origin, spacing, shape, offsets, strided, 1)
    # 非法几何（非整数 shape / offsets 与形状不符）拒绝。
    with pytest.raises(ValueError):
        bad_shape = shape.copy()
        bad_shape[0] = 4.5
        handle.prepare(origin, spacing, bad_shape, offsets)
    with pytest.raises(ValueError):
        bad_offsets = offsets.copy()
        bad_offsets[1] += 1
        handle.prepare(origin, spacing, shape, bad_offsets)
    # 未 prepare 的句柄拒绝（禁静默建 plan）。
    fresh = adm.pw.BoxFft(adm.parallel.CommunicationDomain())
    with pytest.raises(ValueError, match="prepare"):
        adm.pw.fft_boxes_to_g(
            fresh, origin, spacing, shape, offsets, np.zeros((1, total), np.complex128), 1
        )
    # 与已 prepare 几何不符的 act 拒绝（禁静默重建）。
    changed_shapes = [(4, 5, 8)]
    changed = _grid_arrays(changed_shapes)
    with pytest.raises(ValueError, match="prepare"):
        adm.pw.fft_boxes_to_g(
            handle, *changed, np.ones((1, int(changed[3][-1])), np.complex128), 1
        )


# --------------------------------------------------------------------------- session 驻留面


@pytest.fixture(scope="module")
def si_upf() -> dict:
    return read_upf(DATA)


def test_box_fft_session_prepare_descriptor_act_and_metering(si_upf: dict) -> None:
    session = _si_session(si_upf)
    try:
        with pytest.raises(RuntimeError, match="init_box_fft"):
            session.box_fft_descriptor()
        init_box_fft(session)
        assert session.box_fft_ready is True
        descriptor = session.box_fft_descriptor()
        assert descriptor["nbox"] == 1
        assert descriptor["plan_build_count"] == 1
        assert descriptor["plan_bytes"] > 0
        shapes = descriptor["shapes"]
        total = int(np.prod(shapes[0]))
        # 重复 init/描述符：同值不重建。
        init_box_fft(session)
        session.box_fft_descriptor()
        assert session.box_fft_descriptor()["plan_build_count"] == 1
        # act：驻留几何四表 + 驻留 plan；对照 numpy oracle。
        rng = np.random.default_rng(7)
        values = rng.normal(size=(2, total)) + 1j * rng.normal(size=(2, total))
        coeff = session.box_fft_to_g(values, 2)
        assert coeff.shape == (2, total)
        expected = _numpy_box_fftn(values, [tuple(shapes[0])], forward=True)
        assert float(np.max(np.abs(coeff - expected))) <= 1e-11
        # 重复 act 零 plan 重建（计量硬门）。
        for _ in range(3):
            session.box_fft_to_g(values, 2)
            session.box_fft_descriptor()
        assert session.box_fft_descriptor()["plan_build_count"] == 1
        restored = session.box_fft_g_to_boxes(coeff, 2)
        assert float(np.max(np.abs(restored - values))) <= 1e-11
        require_box_fft(session)
    finally:
        session.close()


def test_box_fft_session_guards_geometry_mutation_and_clean(si_upf: dict) -> None:
    session = _si_session(si_upf)
    try:
        with pytest.raises(RuntimeError, match="init_box_fft"):
            session.box_fft_to_g(np.zeros((1, 1), np.complex128), 1)
        init_box_fft(session)
        original_origin = np.asarray(session.box_grid_origin(), dtype=np.float64)
        # wave-23/C2（F3c）：plan 键 = 盒格点**尺寸**（不读 origin/spacing）⇒ 纯平移（只改 origin）
        # 不失效、不重建；plan 仍可用且与 numpy oracle 一致。
        session.push_box_grid_origin(original_origin + 0.1)
        require_box_fft(session)
        descriptor = session.box_fft_descriptor()
        shapes = descriptor["shapes"]
        total = int(np.prod(shapes[0]))
        rng = np.random.default_rng(11)
        moved = rng.normal(size=(1, total)) + 1j * rng.normal(size=(1, total))
        coeff = session.box_fft_to_g(moved, 1)
        expected = _numpy_box_fftn(moved, [tuple(shapes[0])], forward=True)
        assert float(np.max(np.abs(coeff - expected))) <= 1e-11
        init_box_fft(session)
        assert session.box_fft_descriptor()["plan_build_count"] == 1
        require_box_fft(session)
        # 同值写回不触发重建。
        session.push_box_grid_origin(np.asarray(session.box_grid_origin()))
        require_box_fft(session)
        init_box_fft(session)
        assert session.box_fft_descriptor()["plan_build_count"] == 1
        # positions 移动：B1 守卫指路 allocate_boxes；重建后需重 init_box_fft（刷新描述符的
        # 格点声明指纹），但盒格点尺寸未变 ⇒ plan **不**重建（键不变）。
        set_positions_charges(session, POSITIONS.copy() + 0.25, np.array([4.0]))
        with pytest.raises(RuntimeError, match="positions 指纹"):
            session.box_fft_descriptor()
        session.allocate_boxes(np.array([RC]), eta=ETA)
        with pytest.raises(RuntimeError, match="init_box_fft"):
            session.box_fft_descriptor()
        init_box_fft(session)
        assert session.box_fft_ready is True
        assert session.box_fft_descriptor()["plan_build_count"] == 1
        # clean 作废（就绪位清零；须重 setup/allocate_boxes + init）。
        session.clean()
        assert session.box_fft_ready is False
        with pytest.raises(RuntimeError, match="allocate_boxes"):
            session.box_fft_descriptor()
    finally:
        session.close()


def test_box_fft_branch_closure_gpu_and_unknown_backend() -> None:
    class _GpuStub:
        backend = "gpu"

    # GPU 轨（wave-25/G3）盒局域 FFT plan 已 device 化：缺盒几何槽时消费守卫显式指路 allocate_boxes。
    with pytest.raises(RuntimeError, match="allocate_boxes"):
        init_box_fft(_GpuStub())
    with pytest.raises(RuntimeError, match="allocate_boxes"):
        require_box_fft(_GpuStub())

    class _WeirdStub:
        backend = "weird"

    with pytest.raises(NotImplementedError, match="threads / mpi"):
        init_box_fft(_WeirdStub())


def test_box_fft_cost_record_prime_vs_smooth() -> None:
    """成本如实记录（非门）：素数 41³ vs 5-smooth 45³ 单盒单带耗时。"""
    timings = {}
    for dims in ((41, 41, 41), (45, 45, 45)):
        _comm, handle, arrays = _box_fft([dims])
        total = int(arrays[3][-1])
        values = np.ones((1, total), dtype=np.complex128)
        adm.pw.fft_boxes_to_g(handle, *arrays, values, 1)  # 预热
        best = None
        for _ in range(10):
            start = time.perf_counter()
            adm.pw.fft_boxes_to_g(handle, *arrays, values, 1)
            elapsed = time.perf_counter() - start
            best = elapsed if best is None else min(best, elapsed)
        timings[dims] = float(best)
    ratio = timings[(41, 41, 41)] / timings[(45, 45, 45)]
    print(
        f"BOX_FFT_COST prime_41={timings[(41, 41, 41)] * 1e3:.3f}ms "
        f"smooth_45={timings[(45, 45, 45)] * 1e3:.3f}ms ratio={ratio:.2f}"
    )
    assert timings[(41, 41, 41)] > 0.0 and timings[(45, 45, 45)] > 0.0
