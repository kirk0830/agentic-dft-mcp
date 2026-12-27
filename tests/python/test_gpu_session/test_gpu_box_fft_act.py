"""wave-25/G4b：GPU 盒局域 FFT act（``box_fft_to_g`` / ``box_fft_g_to_boxes``，cuFFT）。

覆盖硬门：

1. **act vs CPU ≤1e-12＋实测地板**：正/逆/roundtrip 跨轨对照（cuFFT 舍入，禁机器精度宣称）；
   ``fftn/nb`` 与 ``nb·ifftn`` 口径（盒内 C-order）另对 numpy oracle 复核；两档盒尺寸
   （12³ 与 refine=2 的 18³）。
2. **act 零 plan 重建**（计数法，禁计时）：act 期 ``plan_build_count`` 不增、G3 plan 工作槽
   对象同一、无新增驻留 device 槽且 ``vram_bytes`` 不涨；瞬态 O(盒规模) 禁 ``ng×ng``。
3. **分支闭合**：错形状 / 负 nbands 显式 ``ValueError``；空批 no-op；clean 后缺盒槽守卫。
4. **阶段 A**：正交胞 + Γ-only + nspin1 + LDA-PZ + 单物种（Si.pz-n-nc.UPF）。

导入顺序：``numpy`` 先于 ``adm``。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from gpu_cases import gpu_only, gpu_session

from adm.io import read_upf
from adm.session import Session, init_box_fft, set_positions_charges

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
    """套餐 A 前置链：setup + eigensolve + kb + forces + positions + allocate_boxes。"""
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
    """numpy 盒局域 FFT oracle（逐盒 fftn/nb 或 nb·ifftn；盒内 C-order z 最快）。"""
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


def _max_diff(left: np.ndarray, right: np.ndarray) -> float:
    assert left.shape == right.shape, (left.shape, right.shape)
    return float(np.max(np.abs(left - right))) if left.size else 0.0


def _shapes_total(descriptor: dict) -> tuple[list[tuple[int, int, int]], int]:
    shapes = [tuple(int(axis) for axis in row) for row in descriptor["shapes"]]
    total = int(sum(int(np.prod(dims)) for dims in shapes))
    return shapes, total


# --------------------------------------------------------------- 门 1：act vs CPU 容差地板


@pytest.mark.parametrize("refine", [None, 2], ids=["s1-default", "s2-refine2"])
def test_gpu_box_fft_act_matches_cpu_and_roundtrip(si_upf: dict, refine: int | None) -> None:
    """GPU box_fft_to_g / box_fft_g_to_boxes vs CPU ≤1e-12＋numpy oracle＋roundtrip 实测。"""
    cpu = Session()
    try:
        _prepare(cpu, si_upf, refine=refine)
        init_box_fft(cpu)
        cpu_desc = cpu.box_fft_descriptor()
        shapes, total = _shapes_total(cpu_desc)
        with gpu_session() as gpu:
            _prepare(gpu, si_upf, refine=refine)
            gpu.init_box_fft()
            gpu_desc = gpu.box_fft_descriptor()
            assert gpu_desc["shapes"] == cpu_desc["shapes"]
            rng = np.random.default_rng(20261229 + int(refine or 1))
            values = np.ascontiguousarray(
                rng.normal(size=(2, total)) + 1j * rng.normal(size=(2, total)),
                dtype=np.complex128,
            )
            cpu_forward = cpu.box_fft_to_g(values, 2)
            gpu_forward = gpu.box_fft_to_g(values, 2)
            oracle_forward = _numpy_box_fftn(values, shapes, forward=True)
            forward_cross = _max_diff(gpu_forward, cpu_forward)
            forward_oracle = _max_diff(gpu_forward, oracle_forward)
            cpu_backward = cpu.box_fft_g_to_boxes(cpu_forward, 2)
            gpu_backward = gpu.box_fft_g_to_boxes(gpu_forward, 2)
            oracle_backward = _numpy_box_fftn(oracle_forward, shapes, forward=False)
            backward_cross = _max_diff(gpu_backward, cpu_backward)
            backward_oracle = _max_diff(gpu_backward, oracle_backward)
            roundtrip = _max_diff(gpu_backward, values)
            cpu_roundtrip = _max_diff(cpu_backward, values)
            print(
                f"GPU_BOX_FFT_ACT shapes={shapes} forward_cpu={forward_cross:.3e} "
                f"forward_oracle={forward_oracle:.3e} backward_cpu={backward_cross:.3e} "
                f"backward_oracle={backward_oracle:.3e} roundtrip={roundtrip:.3e} "
                f"cpu_roundtrip={cpu_roundtrip:.3e}"
            )
            assert forward_cross <= TOL and forward_oracle <= TOL
            assert backward_cross <= TOL and backward_oracle <= TOL
            assert roundtrip <= TOL
    finally:
        cpu.close()


# --------------------------------------------------------------- 门 2：零重建计数与显存


def test_gpu_box_fft_act_zero_rebuild_and_residency(si_upf: dict) -> None:
    """act 期零 plan 重建（计数法）＋无新增驻留槽＋分支闭合（错形状/负带/空批/clean）。"""
    with gpu_session() as gpu:
        _prepare(gpu, si_upf, refine=2)
        gpu.init_box_fft()
        workspace = gpu._impl._open_workspace()
        descriptor = gpu.box_fft_descriptor()
        shapes, total = _shapes_total(descriptor)
        plans = workspace._data["box_fft_plan_work"]
        before_keys = set(workspace._data)
        before_bytes = int(workspace.vram_bytes())
        rng = np.random.default_rng(20261230)
        values = np.ascontiguousarray(
            rng.normal(size=(2, total)) + 1j * rng.normal(size=(2, total)),
            dtype=np.complex128,
        )
        for _ in range(3):
            forward = gpu.box_fft_to_g(values, 2)
            gpu.box_fft_g_to_boxes(forward, 2)
        after = gpu.box_fft_descriptor()
        assert after["plan_build_count"] == descriptor["plan_build_count"] == 1
        assert workspace._data["box_fft_plan_work"] is plans
        assert set(workspace._data) == before_keys
        assert int(workspace.vram_bytes()) == before_bytes
        empty = gpu.box_fft_to_g(np.zeros((0, total), dtype=np.complex128), 0)
        assert empty.shape == (0, total)
        with pytest.raises(ValueError, match="形状须为"):
            gpu.box_fft_to_g(np.zeros((2, total + 1), dtype=np.complex128), 2)
        with pytest.raises(ValueError, match="nbands"):
            gpu.box_fft_to_g(values, -1)
        with pytest.raises(ValueError, match="形状须为"):
            gpu.box_fft_g_to_boxes(np.zeros((2, total + 1), dtype=np.complex128), 2)
        print(
            f"GPU_BOX_FFT_ACT zero_rebuild=True shapes={shapes} total={total} "
            f"plan_bytes={descriptor['plan_bytes']} vram={before_bytes}"
        )
        assert descriptor["plan_bytes"] == 16 * total
        gpu.clean()
        with pytest.raises(RuntimeError, match="allocate_boxes"):
            gpu.box_fft_to_g(values, 2)
