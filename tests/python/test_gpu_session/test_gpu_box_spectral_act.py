"""wave-25/G4：GPU 盒 NUFFT / 上盒 / 回积 act（gather / spread / upload / accumulate）。

覆盖硬门：

1. **NUFFT gather/spread 跨轨**：GPU（cupy 窗表+cuFFT）vs CPU threads（C++ 核）≤1e-12 并钉死
   实测地板；spread 离散伴随恒等式（GPU 自身）≤1e-12；spread→gather roundtrip 容差实测；
   w=8/w=12 两档；非有限 G 传播语义。
2. **s=1 grid_gather 同后端逐位**：GPU vs GPU 参考（独立 cuFFT+节点下标参考）逐位相等；
   跨轨 GPU vs CPU ≤1e-12；s≥2 grid_refine 精确三角插值（零填充）容差 ≤1e-12；spline vs CPU。
3. **upload/accumulate vs CPU ≤1e-12**：s=1、s=2 refine、off-node 真 Hermite 三档；accumulate
   为 upload 真离散伴随（内积见证 ≤1e-12）且 ``+=`` 就地累加语义。
4. **act 零 plan/窗重建**（计数法）：act 期 ``window_build_count`` / ``spline_build_count`` /
   ``table_build_count`` / ``plan_build_count`` 均不增；无新增驻留 device 槽（显存不涨）。
5. **阶段 A**：正交胞 + Γ-only + nspin1 + LDA-PZ + 单物种（Si.pz-n-nc.UPF）。

导入顺序：``numpy`` 先于 ``adm``。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from gpu_cases import gpu_only, gpu_session

from adm.io import read_upf
from adm.scf.planewave import fft_grid_to_g
from adm.session import (
    Session,
    accumulate_boxes_to_grid,
    init_box_cache,
    init_box_fft,
    init_box_spectral,
    init_pwproj_tables,
    set_positions_charges,
    upload_wave_to_boxes,
)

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


def _prepare(
    session: Session,
    upf: dict,
    *,
    refine: int | None = None,
    width: int | None = None,
    off_node: bool = False,
) -> None:
    """套餐 A 前置链：setup + eigensolve + kb + forces + positions + pwproj + 盒 + 缓存。"""
    angular = np.asarray(
        [int(beta["angular_momentum"]) for beta in upf["nonlocal"]["beta"]], dtype=np.int32
    )
    nmesh = int(np.asarray(upf["mesh"]["r"]).size)
    session.setup((np.eye(3) * LATTICE).ravel(), CUTOFF, np.zeros((1, 3)))
    session.allocate_eigensolve(4, 2)
    session.allocate_kb(angular, 1)
    session.allocate_forces(
        1, [angular], [nmesh], np.array([0], dtype=np.uint8), np.zeros(1, dtype=np.int32), 4.0
    )
    set_positions_charges(session, POSITIONS.copy(), CHARGES)
    init_pwproj_tables(session, [upf])
    extra: dict[str, object] = (
        {} if refine is None else {"box_refine_by_species": np.array([refine], dtype=np.int64)}
    )
    session.allocate_boxes(np.array([RC]), eta=ETA, **extra)
    init_box_cache(session, [upf])
    if off_node:
        origin = np.asarray(session.box_grid_origin(), dtype=np.float64)
        session.push_box_grid_origin(origin + 0.13)
        init_box_cache(session, [upf])
    if width is not None:
        init_box_spectral(session, width)


def _wave(session: Session, nband: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    ng = int(np.asarray(session.map_wave(0).g_index_glb).size)
    return np.ascontiguousarray(
        rng.normal(size=(nband, ng)) + 1j * rng.normal(size=(nband, ng)), dtype=np.complex128
    )


def _box_points(session: Session) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    origin = np.asarray(session.box_grid_origin(), dtype=np.float64).reshape(-1, 3)
    spacing = np.asarray(session.box_grid_spacing(), dtype=np.float64).reshape(-1, 3)
    shape = np.rint(np.asarray(session.box_grid_shape(), dtype=np.float64)).astype(np.int64)
    return origin, spacing, shape.reshape(-1, 3)


def _max_diff(left: np.ndarray, right: np.ndarray) -> float:
    assert left.shape == right.shape, (left.shape, right.shape)
    return float(np.max(np.abs(left - right))) if left.size else 0.0


def _relative(left: np.ndarray, right: np.ndarray) -> float:
    assert left.shape == right.shape, (left.shape, right.shape)
    return _max_diff(left, right) / max(1.0, float(np.max(np.abs(right))))


def _reference_index_map(session: Session, refine: int) -> np.ndarray:
    origin, spacing, shape = _box_points(session)
    mesh = np.array([session.ngrid_x, session.ngrid_y, session.ngrid_z], dtype=np.int64)
    lattice = np.asarray(session.lattice(), dtype=np.float64).reshape(3, 3)
    step = np.diag(lattice) / mesh
    chunks = []
    for box in range(origin.shape[0]):
        axes = []
        for axis in range(3):
            coordinates = origin[box, axis] + np.arange(int(shape[box, axis])) * spacing[box, axis]
            scaled = coordinates * float(refine) / step[axis]
            axes.append(np.rint(scaled).astype(np.int64) % (int(refine) * int(mesh[axis])))
        grid_x, grid_y, grid_z = np.meshgrid(axes[0], axes[1], axes[2], indexing="ij")
        flat = (grid_x * (int(refine) * int(mesh[1])) + grid_y) * (int(refine) * int(mesh[2])) + grid_z
        chunks.append(flat.reshape(-1))
    return np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.int64)


def _rows_for_refine(session: Session, grid_shape: tuple[int, int, int], refine: int) -> np.ndarray:
    if refine == 1:
        return np.asarray(session.map_wave(0).g_index_glb, dtype=np.int64).reshape(-1)
    shape = np.asarray(grid_shape, dtype=np.int64)
    triples = np.asarray(session.map_wave(0).g_miller_index, dtype=np.int64).reshape(-1, 3)
    reduced = triples % shape
    return (reduced[:, 0] * shape[1] + reduced[:, 1]) * shape[2] + reduced[:, 2]


# --------------------------------------------------------------- 门 1：NUFFT gather/spread


@pytest.mark.parametrize("width", [8, 12])
def test_gpu_nufft_spread_gather_match_cpu_and_adjoint(si_upf: dict, width: int) -> None:
    """GPU NUFFT spread/gather vs CPU ≤1e-12＋实测地板＋伴随＋roundtrip＋非有限语义。"""
    cpu = Session()
    try:
        _prepare(cpu, si_upf, width=width)
        with gpu_session() as gpu:
            _prepare(gpu, si_upf, width=width)
            origin, spacing, shape = _box_points(cpu)
            rng = np.random.default_rng(20261222 + width)
            ng, nbands = 25, 2
            g_vectors = rng.uniform(-1.0, 1.0, size=(ng, 3)) * (
                0.9 * np.pi / np.min(spacing, axis=0)
            )
            coefficients = rng.normal(size=(nbands, ng)) + 1j * rng.normal(size=(nbands, ng))
            cpu_values = cpu.spread_g_to_boxes(coefficients, nbands, ng, g_vectors)
            gpu_values = gpu.spread_g_to_boxes(coefficients, nbands, ng, g_vectors)
            spread_abs = _max_diff(gpu_values, cpu_values)
            spread_rel = _relative(gpu_values, cpu_values)
            spread_repeat = gpu.spread_g_to_boxes(coefficients, nbands, ng, g_vectors)
            repeat_gap = _max_diff(spread_repeat, gpu_values)
            print(
                f"GPU_BOX_ACT spread_w{width} rel={spread_rel:.3e} abs={spread_abs:.3e} "
                f"repeat_abs={repeat_gap:.3e}"
            )
            assert spread_rel <= TOL and repeat_gap <= TOL
            cpu_gather = cpu.gather_boxes_to_g(cpu_values, nbands, ng, g_vectors)
            gpu_gather = gpu.gather_boxes_to_g(gpu_values, nbands, ng, g_vectors)
            gather_abs = _max_diff(gpu_gather, cpu_gather)
            gather_rel = _relative(gpu_gather, cpu_gather)
            same_cpu = cpu.gather_boxes_to_g(gpu_values, nbands, ng, g_vectors)
            same_rel = _relative(gpu_gather, same_cpu)
            print(
                f"GPU_BOX_ACT gather_w{width} rel={gather_rel:.3e} abs={gather_abs:.3e} "
                f"same_input_rel={same_rel:.3e}"
            )
            assert gather_rel <= TOL and same_rel <= TOL
            # GPU 离散伴随恒等式（同后端）+ roundtrip 容差实测。
            probe = rng.normal(size=gpu_values.shape) + 1j * rng.normal(size=gpu_values.shape)
            spread_probe = gpu.spread_g_to_boxes(coefficients, nbands, ng, g_vectors)
            gather_probe = gpu.gather_boxes_to_g(probe, nbands, ng, g_vectors)
            lhs = complex(np.sum(np.conj(spread_probe) * probe))
            rhs = complex(np.sum(np.conj(coefficients) * gather_probe))
            gap = abs(lhs - rhs) / max(1.0, abs(lhs), abs(rhs))
            print(f"GPU_BOX_ACT adjoint_w{width} rel={gap:.3e}")
            assert gap <= TOL
            # spread→gather roundtrip（公度 G = 盒格点倒格矢；B3 精度表容差档实测）。
            box_shape = shape[0]
            frequency = rng.integers(-3, 4, size=(12, 3))
            commensurate_g = 2.0 * np.pi * frequency / (
                box_shape[None, :] * spacing[0][None, :]
            )
            rt_coeff = rng.normal(size=(2, 12)) + 1j * rng.normal(size=(2, 12))
            scale = float(np.prod(box_shape))
            cpu_rt = (
                cpu.gather_boxes_to_g(
                    cpu.spread_g_to_boxes(rt_coeff, 2, 12, commensurate_g), 2, 12, commensurate_g
                )
                / scale
            )
            gpu_rt = gpu.gather_boxes_to_g(
                gpu.spread_g_to_boxes(rt_coeff, 2, 12, commensurate_g), 2, 12, commensurate_g
            ) / scale
            rt_error = _relative(gpu_rt, rt_coeff)
            rt_cross = _relative(gpu_rt, cpu_rt)
            print(
                f"GPU_BOX_ACT roundtrip_w{width} rel={rt_error:.3e} vs_cpu_rel={rt_cross:.3e}"
            )
            assert rt_error <= (1e-8 if width == 8 else 1e-12)
            assert rt_cross <= TOL
            # 非有限 G 矢量传播（C++ 语义：spread 整批 NaN / gather 该列 NaN）。
            bad_g = g_vectors.copy()
            bad_g[0, 1] = np.nan
            nan_values = gpu.spread_g_to_boxes(coefficients, nbands, ng, bad_g)
            assert np.all(np.isnan(nan_values))
            nan_gather = gpu.gather_boxes_to_g(gpu_values, nbands, ng, bad_g)
            assert np.all(np.isnan(nan_gather[:, 0]))
            assert np.all(np.isfinite(nan_gather[:, 1:]))
            assert origin.shape[0] == shape.shape[0]
    finally:
        cpu.close()


# --------------------------------------------------------------- 门 2：grid_gather/grid_refine


def test_gpu_grid_gather_bitwise_same_backend_and_cross_track(si_upf: dict) -> None:
    """s=1 grid_gather：GPU vs GPU 参考逐位（同后端）＋跨轨 ≤1e-12；s≥2 grid_refine 容差。"""
    import cupy

    cpu = Session()
    try:
        _prepare(cpu, si_upf, refine=None)
        with gpu_session() as gpu:
            _prepare(gpu, si_upf, refine=None)
            batch = _wave(gpu, 2, 20261223)
            gpu_gather = gpu.upload_wave_to_boxes(0, batch, route="grid_gather")
            cpu_gather = upload_wave_to_boxes(cpu, 0, batch, route="grid_gather")
            gap = _max_diff(gpu_gather, cpu_gather)
            print(f"GPU_BOX_ACT grid_gather cross_track={gap:.3e}")
            assert gap <= TOL
            # 独立 GPU 参考（同 cuFFT 口径 + 同几何节点下标）逐位对照。
            descriptor = gpu.box_cache_descriptor()
            grid_shape = tuple(int(axis) for axis in descriptor["stencil_grid_shape"])
            rows = _rows_for_refine(gpu, grid_shape, 1)
            npt = int(np.prod(grid_shape))
            full = cupy.zeros((2, npt), dtype=cupy.complex128)
            full[:, cupy.asarray(rows)] = cupy.asarray(batch)
            field = (
                cupy.fft.ifftn(full.reshape((2,) + grid_shape), axes=(1, 2, 3)).reshape(2, -1)
                * float(npt)
            )
            index = _reference_index_map(gpu, 1)
            reference = cupy.asnumpy(field[:, cupy.asarray(index)])
            assert gpu_gather.tobytes() == reference.tobytes()
            print("GPU_BOX_ACT grid_gather same_backend bitwise=True")
            # s≥2 grid_refine：零填充精确三角插值（跨轨 ≤1e-12）。
            cpu2 = Session()
            try:
                _prepare(cpu2, si_upf, refine=2)
                gpu2 = Session(backend="gpu")
                try:
                    _prepare(gpu2, si_upf, refine=2)
                    batch2 = _wave(gpu2, 2, 20261224)
                    refined_gpu = gpu2.upload_wave_to_boxes(0, batch2, route="grid_refine")
                    refined_cpu = upload_wave_to_boxes(cpu2, 0, batch2, route="grid_refine")
                    refine_gap = _max_diff(refined_gpu, refined_cpu)
                    print(f"GPU_BOX_ACT grid_refine cross_track={refine_gap:.3e}")
                    assert refine_gap <= TOL
                finally:
                    gpu2.clean()
            finally:
                cpu2.close()
    finally:
        cpu.close()


# --------------------------------------------------------------- 门 3：upload / accumulate


@pytest.mark.parametrize(
    ("refine", "off_node"),
    [(None, False), (2, False), (None, True)],
    ids=["s1-node", "s2-node", "s1-offnode"],
)
def test_gpu_upload_accumulate_match_cpu_and_adjoint(
    si_upf: dict, refine: int | None, off_node: bool
) -> None:
    """spline 上盒 / 伴随回积 vs CPU ≤1e-12（Hermite 真代数）＋内积伴随见证。"""
    cpu = Session()
    try:
        _prepare(cpu, si_upf, refine=refine, off_node=off_node)
        with gpu_session() as gpu:
            _prepare(gpu, si_upf, refine=refine, off_node=off_node)
            descriptor = gpu.box_cache_descriptor()
            grid_shape = tuple(int(axis) for axis in descriptor["stencil_grid_shape"])
            grid_npt = int(np.prod(np.asarray(grid_shape, dtype=np.int64)))
            total = int(descriptor["vloc_sr_point_count"])
            batch = _wave(gpu, 2, 20261225)
            spline_gpu = gpu.upload_wave_to_boxes(0, batch, route="spline")
            spline_cpu = upload_wave_to_boxes(cpu, 0, batch, route="spline")
            upload_gap = _max_diff(spline_gpu, spline_cpu)
            rng = np.random.default_rng(20261226 + (refine or 0) + int(off_node))
            probe = np.ascontiguousarray(
                rng.normal(size=(2, total)) + 1j * rng.normal(size=(2, total)),
                dtype=np.complex128,
            )
            grid_cpu = np.zeros((2, grid_npt), dtype=np.complex128)
            accumulate_boxes_to_grid(cpu, probe, 2, grid_cpu)
            grid_gpu = np.zeros((2, grid_npt), dtype=np.complex128)
            returned = gpu.accumulate_boxes_to_grid(probe, 2, grid_gpu)
            assert returned is grid_gpu or np.shares_memory(returned, grid_gpu)
            accumulate_gap = _max_diff(grid_gpu, grid_cpu)
            print(
                f"GPU_BOX_ACT upload_r{refine or 1}_off{int(off_node)}={upload_gap:.3e} "
                f"accumulate={accumulate_gap:.3e} bitwise_upload="
                f"{spline_gpu.tobytes() == spline_cpu.tobytes()} "
                f"bitwise_accumulate={grid_gpu.tobytes() == grid_cpu.tobytes()}"
            )
            assert upload_gap <= TOL and accumulate_gap <= TOL
            # 内积伴随见证：<upload(batch), probe> = <batch, npt·fft_grid_to_g(accumulate(probe))>。
            refine_value = int(descriptor["stencil_grid_refine"])
            rows = _rows_for_refine(gpu, grid_shape, refine_value)
            lhs = complex(np.sum(np.conj(spline_gpu) * probe))
            adjoint_wave = float(grid_npt) * fft_grid_to_g(grid_gpu, grid_shape)[:, rows]
            rhs = complex(np.sum(np.conj(batch) * adjoint_wave))
            gap = abs(lhs - rhs) / max(1.0, abs(lhs), abs(rhs))
            print(f"GPU_BOX_ACT adjoint_witness_r{refine or 1}_off{int(off_node)}={gap:.3e}")
            assert gap <= TOL
            # 函数形式与方法的 += 语义一致（再累加一次 = 2×）。
            again = gpu.accumulate_boxes_to_grid(probe, 2, grid_gpu)
            assert _max_diff(again, 2.0 * grid_cpu) <= TOL
    finally:
        cpu.close()


# --------------------------------------------------------------- 门 4：零重建计数与显存


def test_gpu_box_act_zero_rebuild_and_residency(si_upf: dict) -> None:
    """act 期零 plan/窗/表重建（计数法）＋ 无新增驻留 device 槽（vram 不涨）。"""
    with gpu_session() as gpu:
        _prepare(gpu, si_upf, refine=2, width=8)
        init_box_fft(gpu)
        workspace = gpu._impl._open_workspace()
        spectral = gpu.box_spectral_descriptor()
        cache = gpu.box_cache_descriptor()
        fft_desc = gpu.box_fft_descriptor()
        before_bytes = int(workspace.vram_bytes())
        before_keys = set(workspace._data)
        batch = _wave(gpu, 1, 20261227)
        rng = np.random.default_rng(20261228)
        descriptor = gpu.box_cache_descriptor()
        total = int(descriptor["vloc_sr_point_count"])
        grid_npt = int(np.prod(np.asarray(descriptor["stencil_grid_shape"], dtype=np.int64)))
        probe = np.ascontiguousarray(
            rng.normal(size=(1, total)) + 1j * rng.normal(size=(1, total)), dtype=np.complex128
        )
        ng = int(batch.shape[1])
        g_vectors = np.asarray(gpu.g_shifted(0), dtype=np.float64).reshape(-1, 3)
        direct = gpu.spread_g_to_boxes(batch, 1, ng, g_vectors)
        nufft = gpu.upload_wave_to_boxes(0, batch, route="box_nufft")
        nufft_gap = _relative(nufft, direct)
        print(f"GPU_BOX_ACT box_nufft_vs_spread_rel={nufft_gap:.3e}")
        assert nufft_gap <= TOL
        grid = np.zeros((1, grid_npt), dtype=np.complex128)
        for _ in range(2):
            gpu.spread_g_to_boxes(batch, 1, ng, g_vectors)
            gpu.gather_boxes_to_g(np.zeros((1, total), dtype=np.complex128), 1, ng, g_vectors)
            gpu.upload_wave_to_boxes(0, batch, route="grid_refine")
            gpu.upload_wave_to_boxes(0, batch, route="spline")
            gpu.upload_wave_to_boxes(0, batch, route="box_nufft")
            gpu.accumulate_boxes_to_grid(probe, 1, grid)
        assert gpu.box_spectral_descriptor()["window_build_count"] == spectral["window_build_count"]
        assert gpu.box_cache_descriptor()["spline_build_count"] == cache["spline_build_count"]
        assert gpu.box_cache_descriptor()["table_build_count"] == cache["table_build_count"]
        assert gpu.box_fft_descriptor()["plan_build_count"] == fft_desc["plan_build_count"]
        assert int(workspace.vram_bytes()) == before_bytes
        assert set(workspace._data) == before_keys
        padded_points = int(sum(int(np.prod(row)) for row in spectral["padded_shapes"]))
        print(
            f"GPU_BOX_ACT zero_rebuild=True vram={before_bytes} "
            f"window_bytes={spectral['window_bytes']} plan_bytes={spectral['plan_bytes']} "
            f"padded_points={padded_points} grid_npt={grid_npt}"
        )
        assert spectral["vram_bytes"] >= spectral["window_bytes"] + spectral["plan_bytes"]
        # 瞬态缓冲规模界：G3 驻留表不变（无 ng×ng 新增）；padded 点数线性于盒尺寸。
        assert padded_points < 16 * grid_npt
