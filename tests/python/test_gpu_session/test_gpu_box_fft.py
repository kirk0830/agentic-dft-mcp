"""wave-25/G3：GPU 盒局域 FFT plan 缓存（cuFFT）与指纹失效（wave-25/G3 硬门）。

覆盖硬门：

1. **plan 缓存命中计数**（计数见证，禁计时）：同尺寸指纹重复 init 不重建（``plan_build_count``
   与 plan 工作槽对象身份不变）；origin 变（尺寸键不含 origin/spacing）不重建；尺寸变重建
   （``plan_build_count`` += 盒数）；setup/clean 重置。
2. **cuFFT 口径**：盒批 ``fftn/nb`` 与 ``nb·ifftn`` 对照 numpy ``fftn``（舍入 ~1e-15，门 1e-12）；
   padded 盒批（末三维 ``fftn/npt``）同上。
3. **显存 descriptor 入账**：``plan_bytes`` = 逐盒 plan 工作缓冲 device 字节（``16·Σnb``，
   线性于盒点数，禁 ``ng×ng``）＋ ``vram_bytes`` / ``peak_vram_bytes``。
4. **阶段 A**：正交胞 + Γ-only + nspin1 + LDA-PZ + 单物种（Si.pz-n-nc.UPF）。
5. **scope 界**：G3 只建 plan/窗/index device 表；``box_fft_to_g`` 等 act 仍 declare-unsupported
   （G4）。

导入顺序：``numpy`` 先于 ``adm``。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from gpu_cases import gpu_only, gpu_session

from adm.io import read_upf
from adm.session import Session, init_box_fft, set_positions_charges
from adm.session._box_fft import require_box_fft
from adm.session._gpu.box_fft import transform_boxes, transform_padded_batch

pytestmark = gpu_only

DATA = Path(__file__).resolve().parents[2] / "data" / "Si.pz-n-nc.UPF"
LATTICE = 8.0
CUTOFF = 1.0
RC = 2.5
ETA = 15.0
POSITIONS = np.array([[4.0, 4.0, 4.0]], dtype=np.float64)
CHARGES = np.array([4.0], dtype=np.float64)
TOL = 1e-12


@pytest.fixture(scope="module")
def si_upf() -> dict:
    return read_upf(str(DATA))


def _prepare(session: Session, upf: dict, *, refine: int | None = None) -> None:
    """套餐 A 前置链：setup + allocate_forces + positions + allocate_boxes（不含盒缓存）。"""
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
    extra: dict[str, object] = (
        {} if refine is None else {"box_refine_by_species": np.array([refine], dtype=np.int64)}
    )
    session.allocate_boxes(np.array([RC]), eta=ETA, **extra)


def _numpy_box_fftn(values: np.ndarray, shapes: list[tuple[int, int, int]], forward: bool):
    """numpy 盒局域 FFT oracle（逐盒 fftn/nb 或 nb·ifftn；盒内 C-order）。"""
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
    assert offset == values.shape[1]
    return output


def test_gpu_box_fft_cufft_convention_and_descriptor(si_upf: dict) -> None:
    """cuFFT 口径（正/逆/roundtrip + padded 盒批）与 descriptor/显存入账。"""
    import cupy

    cpu = Session()
    try:
        _prepare(cpu, si_upf)
        init_box_fft(cpu)
        cpu_desc = cpu.box_fft_descriptor()
        with gpu_session() as gpu:
            _prepare(gpu, si_upf)
            gpu.init_box_fft()
            descriptor = gpu.box_fft_descriptor()
            for key in ("nbox", "shapes", "shape_fingerprint", "grid_declaration_fingerprint"):
                assert descriptor[key] == cpu_desc[key], key
            shapes = [tuple(int(axis) for axis in row) for row in descriptor["shapes"]]
            total = int(sum(int(np.prod(dims)) for dims in shapes))
            assert descriptor["plan_build_count"] == len(shapes) == 1
            assert descriptor["plan_bytes"] == 16 * total
            assert descriptor["vram_bytes"] >= descriptor["plan_bytes"] > 0
            assert descriptor["peak_vram_bytes"] >= descriptor["vram_bytes"]
            rng = np.random.default_rng(20261222)
            values = rng.normal(size=(2, total)) + 1j * rng.normal(size=(2, total))
            device_values = cupy.asarray(values)
            forward = transform_boxes(cupy, device_values, shapes, forward=True)
            inverse = transform_boxes(cupy, forward, shapes, forward=False)
            expected_f = _numpy_box_fftn(values, shapes, forward=True)
            expected_b = _numpy_box_fftn(expected_f, shapes, forward=False)
            forward_diff = float(np.max(np.abs(cupy.asnumpy(forward) - expected_f)))
            inverse_diff = float(np.max(np.abs(cupy.asnumpy(inverse) - expected_b)))
            roundtrip = float(np.max(np.abs(cupy.asnumpy(inverse) - values)))
            print(
                f"GPU_BOX_FFT forward={forward_diff:.3e} inverse={inverse_diff:.3e} "
                f"roundtrip={roundtrip:.3e}"
            )
            assert forward_diff <= TOL and inverse_diff <= TOL and roundtrip <= TOL
            padded = cupy.asarray(
                rng.normal(size=(2, *shapes[0]))
                + 1j * rng.normal(size=(2, *shapes[0]))
            )
            padded_f = transform_padded_batch(cupy, padded, forward=True)
            npt = float(np.prod(shapes[0]))
            expected_p = np.fft.fftn(cupy.asnumpy(padded), axes=(1, 2, 3)) / npt
            padded_diff = float(np.max(np.abs(cupy.asnumpy(padded_f) - expected_p)))
            padded_b = transform_padded_batch(cupy, padded_f, forward=False)
            padded_back = float(np.max(np.abs(cupy.asnumpy(padded_b) - cupy.asnumpy(padded))))
            print(f"GPU_BOX_FFT padded={padded_diff:.3e} padded_back={padded_back:.3e}")
            assert padded_diff <= TOL and padded_back <= TOL
    finally:
        cpu.close()


def test_gpu_box_fft_fingerprint_counts_origin_shift_and_rebuild(si_upf: dict) -> None:
    """plan 缓存命中计数：同键不重建 / origin 平移不重建 / 尺寸变重建 / clean 重置。"""
    with gpu_session() as gpu:
        _prepare(gpu, si_upf)
        gpu.init_box_fft()
        workspace = gpu._impl._open_workspace()
        first = gpu.box_fft_descriptor()
        assert first["plan_build_count"] == 1
        plans = workspace._data["box_fft_plan_work"]
        for _ in range(3):
            gpu.init_box_fft()
        assert gpu.box_fft_descriptor()["plan_build_count"] == 1
        assert workspace._data["box_fft_plan_work"] is plans
        origin = np.asarray(gpu.box_grid_origin(), dtype=np.float64)
        gpu.push_box_grid_origin(origin + 0.1)
        require_box_fft(gpu)
        gpu.init_box_fft()
        after_shift = gpu.box_fft_descriptor()
        assert after_shift["plan_build_count"] == 1
        assert after_shift["shape_fingerprint"] == first["shape_fingerprint"]
        assert workspace._data["box_fft_plan_work"] is plans
        set_positions_charges(gpu, POSITIONS + 0.25, CHARGES)
        with pytest.raises(RuntimeError, match="positions 指纹"):
            gpu.box_fft_descriptor()
        gpu.allocate_boxes(np.array([RC]), eta=ETA)
        with pytest.raises(RuntimeError, match="init_box_fft"):
            gpu.box_fft_descriptor()
        gpu.init_box_fft()
        assert gpu.box_fft_descriptor()["plan_build_count"] == 1
        gpu.allocate_boxes(
            np.array([RC]), eta=ETA, box_refine_by_species=np.array([2], dtype=np.int64)
        )
        gpu.init_box_fft()
        second = gpu.box_fft_descriptor()
        assert second["plan_build_count"] == 2
        assert second["shapes"] == [[18, 18, 18]]
        assert second["plan_bytes"] == 16 * 18**3
        assert second["shape_fingerprint"] != first["shape_fingerprint"]
        with pytest.raises(NotImplementedError, match="declare-unsupported"):
            gpu.box_fft_to_g(np.zeros((1, 18**3), dtype=np.complex128), 1)
        gpu.clean()
        assert gpu.box_fft_ready is False
        with pytest.raises(RuntimeError, match="allocate_boxes"):
            gpu.box_fft_descriptor()
        gpu.setup((np.eye(3) * LATTICE).ravel(), CUTOFF, np.zeros((1, 3)))
        assert gpu.box_fft_ready is False
