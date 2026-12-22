"""wave-25/G3：GPU 盒局域 KB 窗 NUFFT device 表（window/deconv/index/shifted origin）。

覆盖硬门：

1. **device 窗表 vs CPU 数值对照**：NUFFT 窗值表 / 逐盒去卷积表（cupy device）对同式 host
   numpy 参考（``src/pw/box_spectral.cpp`` 封闭式：I₀ 查表 + ``kb_fourier``）相对误差 ≤1e-12＋
   实测地板；padded 索引表逐位相等；padded 形状与 threads C++ ``adm.pw.BoxSpectral`` 句柄逐项
   相等（C++ 绑定不暴露窗/去卷积原始表，数值门用同式参考 + 形状/字节口径对照）。
2. **指纹失效两路**（计数见证，禁计时）：完整几何键（origin/spacing/shape + kernel_width）；
   同键重复 init 不重建；origin 变 / spacing 变 / width 变重建（计数 +1）；setup/clean 重置。
3. **显存 descriptor 入账**：``window_bytes``（窗表 + 去卷积表 + 索引表 + shifted origin）与
   ``plan_bytes``（padded plan 工作缓冲 ``16·Σ padded_nb``，禁 ``ng×ng``）＋ ``vram_bytes`` /
   ``peak_vram_bytes``。
4. **padded 盒批 cuFFT 口径**：末三维 ``fftn/npt`` / ``npt·ifftn`` 对照 numpy（门 1e-12）。
5. **scope 界**：G3 只建窗/索引/plan device 表；``spread_g_to_boxes`` / ``gather_boxes_to_g``
   仍 declare-unsupported（G4）。阶段 A：正交胞 + Γ-only + nspin1 + LDA-PZ + 单物种。

导入顺序：``numpy`` 先于 ``adm``。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from gpu_cases import gpu_only, gpu_session

import adm
from adm.io import read_upf
from adm.session import Session, init_box_spectral, set_positions_charges
from adm.session._box_spectral import require_box_spectral
from adm.session._gpu.box_fft import transform_padded_batch

pytestmark = gpu_only

DATA = Path(__file__).resolve().parents[2] / "data" / "Si.pz-n-nc.UPF"
LATTICE = 8.0
CUTOFF = 1.0
RC = 2.5
ETA = 15.0
POSITIONS = np.array([[4.0, 4.0, 4.0]], dtype=np.float64)
CHARGES = np.array([4.0], dtype=np.float64)
TABLE_POINTS = 16384
TOL = 1e-12


@pytest.fixture(scope="module")
def si_upf() -> dict:
    return read_upf(str(DATA))


def _prepare(session: Session, upf: dict) -> None:
    """套餐 A 前置链：setup + allocate_forces + positions + allocate_boxes。"""
    angular = np.asarray(
        [int(beta["angular_momentum"]) for beta in upf["nonlocal"]["beta"]], dtype=np.int32
    )
    nmesh = int(np.asarray(upf["mesh"]["r"]).size)
    session.setup((np.eye(3) * LATTICE).ravel(), CUTOFF, np.zeros((1, 3)))
    session.allocate_eigensolve(2, 2)
    session.allocate_kb(angular, 1)
    session.allocate_forces(
        1, [angular], [nmesh], np.array([0], dtype=np.uint8), np.zeros(1, dtype=np.int32), 4.0
    )
    set_positions_charges(session, POSITIONS.copy(), CHARGES)
    session.allocate_boxes(np.array([RC]), eta=ETA)


def _ref_fourier(omega: np.ndarray, half_width: float, beta: float) -> np.ndarray:
    """C++ ``kb_fourier`` 同式 numpy 参考（近零泰勒 / sinh / sin 三支）。"""
    omega = np.asarray(omega, dtype=np.float64)
    lam = 2.0 * np.pi * half_width * omega
    arg = beta * beta - lam * lam
    near = np.abs(arg) < 1e-8
    positive = arg > 0.0
    out = np.empty_like(arg)
    if np.any(near):
        value = arg[near]
        out[near] = 2.0 * half_width * (
            1.0 + value / 6.0 + value * value / 120.0 + value * value * value / 5040.0
        )
    pos = positive & ~near
    if np.any(pos):
        root = np.sqrt(arg[pos])
        out[pos] = 2.0 * half_width * np.sinh(root) / root
    neg = (~positive) & (~near)
    if np.any(neg):
        root = np.sqrt(-arg[neg])
        out[neg] = 2.0 * half_width * np.sin(root) / root
    return out


def _ref_window(half_width: float, beta: float) -> np.ndarray:
    """C++ ``prepare`` 同式 KB 窗值表（``N+1`` 点覆盖 ``[-K,K]``）。"""
    step = 2.0 * half_width / float(TABLE_POINTS)
    value = -half_width + np.arange(TABLE_POINTS + 1, dtype=np.float64) * step
    ratio = value / half_width
    return np.i0(beta * np.sqrt(np.maximum(0.0, 1.0 - ratio * ratio)))


def _ref_deconv_index(dims: tuple[int, int, int], padded: tuple[int, int, int],
                      half_width: float, beta: float) -> tuple[np.ndarray, np.ndarray]:
    """C++ 每盒去卷积表 ``1/(Φ_x Φ_y Φ_z)`` 与 padded 线性下标（C-order）。"""
    signed = [np.arange(int(dims[axis]), dtype=np.int64) - int(dims[axis]) // 2 for axis in range(3)]
    factors = [
        _ref_fourier(signed[axis].astype(np.float64) / float(padded[axis]), half_width, beta)
        for axis in range(3)
    ]
    product = factors[0][:, None, None] * factors[1][None, :, None] * factors[2][None, None, :]
    deconv = (1.0 / product).reshape(-1)
    wrapped = [((signed[axis] % int(padded[axis])) + int(padded[axis])) % int(padded[axis])
               for axis in range(3)]
    index = (
        (wrapped[0][:, None, None] * int(padded[1]) + wrapped[1][None, :, None]) * int(padded[2])
        + wrapped[2][None, None, :]
    )
    return deconv, index.reshape(-1).astype(np.int64)


def _rel_diff(actual: np.ndarray, expected: np.ndarray) -> tuple[float, float]:
    """（相对误差 ``max|d|/max(1,max|ref|)``，绝对误差）——box_spectral.h 精度表同口径。"""
    abs_diff = float(np.max(np.abs(actual - expected))) if actual.size else 0.0
    scale = max(1.0, float(np.max(np.abs(expected)))) if expected.size else 1.0
    return abs_diff / scale, abs_diff


def test_gpu_box_spectral_tables_match_cpu_reference(si_upf: dict) -> None:
    """窗表/去卷积表 vs 同式 CPU 参考、索引表逐位、padded 形状 vs C++ 句柄、显存入账。"""
    import cupy

    cpu = Session()
    try:
        _prepare(cpu, si_upf)
        init_box_spectral(cpu, 8)
        cpu_desc = cpu.box_spectral_descriptor()
        box_desc = cpu.boxes_descriptor()
        counts = np.asarray(box_desc["grid_npt"], dtype=np.int64)
        offsets = np.zeros(counts.size + 1, dtype=np.int64)
        offsets[1:] = np.cumsum(counts)
        handle = adm.pw.BoxSpectral(adm.parallel.CommunicationDomain())
        handle.prepare(
            np.asarray(cpu.box_grid_origin(), dtype=np.float64).reshape(-1),
            np.asarray(cpu.box_grid_spacing(), dtype=np.float64).reshape(-1),
            np.asarray(cpu.box_grid_shape(), dtype=np.float64).reshape(-1),
            offsets,
            8,
        )
        shapes = [tuple(int(axis) for axis in row) for row in box_desc["grid_shape"]]
        with gpu_session() as gpu:
            _prepare(gpu, si_upf)
            gpu.init_box_spectral(8)
            desc = gpu.box_spectral_descriptor()
            for key in ("nbox", "kernel_width", "geometry_fingerprint",
                        "grid_declaration_fingerprint", "padded_shapes"):
                assert desc[key] == cpu_desc[key], key
            cpp_padded = np.asarray(handle.padded_shapes, dtype=np.int64)
            assert np.array_equal(cpp_padded, np.asarray(desc["padded_shapes"], dtype=np.int64))
            workspace = gpu._impl._open_workspace()
            data = workspace._data
            table = cupy.asnumpy(data["box_spectral_window_table"])
            deconvs = [cupy.asnumpy(item) for item in data["box_spectral_deconv"]]
            indices = [cupy.asnumpy(item) for item in data["box_spectral_padded_index"]]
            shifted = cupy.asnumpy(data["box_spectral_shifted_origin"])
            width = int(desc["kernel_width"])
            half_width = 0.5 * width + 1.5
            beta = np.pi * half_width * (2.0 - 0.5)
            ref_table = _ref_window(half_width, beta)
            table_rel, table_abs = _rel_diff(table, ref_table)
            print(f"GPU_BOX_SPECTRAL window rel={table_rel:.3e} abs={table_abs:.3e}")
            assert table_rel <= TOL
            padded_rows = [tuple(int(axis) for axis in row) for row in desc["padded_shapes"]]
            for box, dims in enumerate(shapes):
                ref_deconv, ref_index = _ref_deconv_index(
                    dims, padded_rows[box], half_width, beta
                )
                deconv_rel, deconv_abs = _rel_diff(deconvs[box], ref_deconv)
                print(
                    f"GPU_BOX_SPECTRAL box{box} deconv rel={deconv_rel:.3e} "
                    f"abs={deconv_abs:.3e}"
                )
                assert deconv_rel <= TOL
                assert indices[box].dtype == np.int64
                assert np.array_equal(indices[box], ref_index)
            origins = np.asarray(cpu.box_grid_origin(), dtype=np.float64).reshape(-1, 3)
            spacings = np.asarray(cpu.box_grid_spacing(), dtype=np.float64).reshape(-1, 3)
            shape_array = np.asarray(box_desc["grid_shape"], dtype=np.float64)
            ref_shifted = origins + np.floor_divide(shape_array, 2.0) * spacings
            assert np.array_equal(shifted, ref_shifted)
            nb = int(sum(int(np.prod(dims)) for dims in shapes))
            expected_window = 8 * (TABLE_POINTS + 1) + nb * 16 + 3 * 8 * len(shapes)
            assert desc["window_bytes"] == expected_window
            expected_plan = 16 * int(sum(int(np.prod(row)) for row in padded_rows))
            assert desc["plan_bytes"] == expected_plan
            assert desc["vram_bytes"] >= desc["window_bytes"] + desc["plan_bytes"]
            assert desc["peak_vram_bytes"] >= desc["vram_bytes"]
            padded = padded_rows[0]
            batch = (
                np.random.default_rng(20261222).normal(size=(2, *padded))
                + 1j * np.random.default_rng(20261223).normal(size=(2, *padded))
            )
            device_batch = cupy.asarray(batch)
            forward = transform_padded_batch(cupy, device_batch, forward=True)
            npt = float(np.prod(padded))
            expected = np.fft.fftn(batch, axes=(1, 2, 3)) / npt
            forward_diff = float(np.max(np.abs(cupy.asnumpy(forward) - expected)))
            backward = transform_padded_batch(cupy, forward, forward=False)
            back_diff = float(np.max(np.abs(cupy.asnumpy(backward) - batch)))
            print(f"GPU_BOX_SPECTRAL padded_fwd={forward_diff:.3e} back={back_diff:.3e}")
            assert forward_diff <= TOL and back_diff <= TOL
    finally:
        cpu.close()


def test_gpu_box_spectral_fingerprint_counts_and_rebuild(si_upf: dict) -> None:
    """完整几何键失效计数：同键不重建 / origin、spacing、width 变重建 / setup·clean 重置。"""
    with gpu_session() as gpu:
        _prepare(gpu, si_upf)
        gpu.init_box_spectral(8)
        workspace = gpu._impl._open_workspace()
        first = gpu.box_spectral_descriptor()
        assert first["window_build_count"] == 1
        table = workspace._data["box_spectral_window_table"]
        for _ in range(3):
            gpu.init_box_spectral(8)
        assert gpu.box_spectral_descriptor()["window_build_count"] == 1
        assert workspace._data["box_spectral_window_table"] is table
        origin = np.asarray(gpu.box_grid_origin(), dtype=np.float64)
        gpu.push_box_grid_origin(origin.copy())
        require_box_spectral(gpu)
        gpu.init_box_spectral(8)
        assert gpu.box_spectral_descriptor()["window_build_count"] == 1
        gpu.push_box_grid_origin(origin + 0.1)
        with pytest.raises(RuntimeError, match="init_box_spectral"):
            gpu.box_spectral_descriptor()
        gpu.init_box_spectral(8)
        second = gpu.box_spectral_descriptor()
        assert second["window_build_count"] == 2
        assert second["geometry_fingerprint"] != first["geometry_fingerprint"]
        assert second["padded_shapes"] == first["padded_shapes"]
        spacing = np.asarray(gpu.box_grid_spacing(), dtype=np.float64)
        gpu.push_box_grid_spacing(spacing * 1.05)
        with pytest.raises(RuntimeError, match="init_box_spectral"):
            require_box_spectral(gpu)
        gpu.init_box_spectral(8)
        assert gpu.box_spectral_descriptor()["window_build_count"] == 3
        gpu.init_box_spectral(12)
        third = gpu.box_spectral_descriptor()
        assert third["window_build_count"] == 4
        assert third["kernel_width"] == 12
        with pytest.raises(NotImplementedError, match="declare-unsupported"):
            gpu.spread_g_to_boxes(np.zeros((1, 1), np.complex128), 1, 1, np.zeros((1, 3)))
        with pytest.raises(NotImplementedError, match="declare-unsupported"):
            gpu.gather_boxes_to_g(np.zeros((1, 1), np.complex128), 1, 1, np.zeros((1, 3)))
        gpu.clean()
        assert gpu.box_spectral_ready is False
        with pytest.raises(RuntimeError, match="allocate_boxes"):
            gpu.box_spectral_descriptor()
        gpu.setup((np.eye(3) * LATTICE).ravel(), CUTOFF, np.zeros((1, 3)))
        assert gpu.box_spectral_ready is False
        assert gpu._impl._open_workspace().box_spectral_build_count == 0
