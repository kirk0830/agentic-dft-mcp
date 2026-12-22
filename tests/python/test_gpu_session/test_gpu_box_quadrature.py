"""wave-25/G7：GPU 轨 KB 盒求积＋球格点上盒 device 核（integrate_boxes/upload_points）。

覆盖硬门：

1. **integrate_boxes device vs CPU（W1 核）≤1e-12＋实测钉死地板**：G4 psi 上盒 host 输出喂
   参照；混合档 f64×c128（f=β·Y 实表、g=ψ 复）与单档 f 复×g 复/纯实两档；逐盒多行多带（>8
   带跨 band-chunk）；``kb_flat_index`` 装配 becp 对照；混合档非有限 g 边界（实标量乘语义，
   同 CPU 混合档）。
2. **upload_points（球格点 stencil）device vs CPU threads ≤1e-12**：s=1 节点对齐 / s≥2 refine
   两档 leaf 装配（device ``_grid_field``＋G4 stencil＋G2 球格点 stencil 槽）对照；同网格输入
   隔离 stencil 乘并实测逐位/地板。
3. **band-chunk 显存门（D8）**：逐盒 × ``BAND_CHUNK`` 分块，瞬态峰值 ``O(盒规模×带块 + 输出)``
   解析记账（descriptor 报 chunk/peak）、``vram_bytes`` 不变、无新增驻留槽、禁 ``ng×ng``。
4. **act 零重建（计数法）**：G2 表/S1 样条/球表构建计数、BoxFft plan 计数、BoxSpectral 窗计数
   不变；act 期零几何解码（``build_spherical_grid`` 等构造器零调用）。
5. **阶段 A**：正交胞 + Γ-only + nspin1 + LDA-PZ + 单物种（Si.pz-n-nc.UPF）。

导入顺序：``numpy`` 先于 ``adm``。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from gpu_cases import gpu_only, gpu_session

from adm.io import read_upf
from adm.scf.quadrature import integrate_boxes as cpu_integrate_boxes
from adm.session import (
    Session,
    init_box_cache,
    init_box_fft,
    init_box_spectral,
    init_pwproj_tables,
    set_positions_charges,
)
from adm.session._boxes import require_boxes
from adm.session._expression_box import _psi_spherical
from adm.session._gpu.box_quadrature import (
    BAND_CHUNK,
    box_quadrature_descriptor,
    integrate_boxes,
    spherical_blocks,
    uniform_blocks,
    upload_grid_to_spherical,
    upload_points,
)
from adm.session._gpu.box_spectral_act import _grid_field

pytestmark = gpu_only

DATA = Path(__file__).resolve().parents[2] / "data" / "Si.pz-n-nc.UPF"
LATTICE = 8.0
CUTOFF = 1.0
RC = 2.5
ETA = 15.0
POSITIONS = np.array([[4.0, 4.0, 4.0]], dtype=np.float64)
CHARGES = np.array([4.0], dtype=np.float64)
ORDERS = (6, 7)
TOL = 1e-12


@pytest.fixture(scope="module")
def si_upf() -> dict:
    return read_upf(str(DATA))


def _prepare(
    session: Session,
    upf: dict,
    *,
    spherical: bool = False,
    refine: int | None = None,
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
    if spherical:
        extra |= {"spherical_radial_order": ORDERS[0], "spherical_angular_order": ORDERS[1]}
    session.allocate_boxes(np.array([RC]), eta=ETA, **extra)
    init_box_cache(session, [upf])


def _wave(session: Session, nband: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    width = int(np.asarray(session.map_wave(0).g_index_glb).size)
    return np.ascontiguousarray(
        rng.normal(size=(nband, width)) + 1j * rng.normal(size=(nband, width)),
        dtype=np.complex128,
    )


def _max_diff(left: np.ndarray, right: np.ndarray) -> float:
    assert left.shape == right.shape, (left.shape, right.shape)
    return float(np.max(np.abs(left - right))) if left.size else 0.0


def _relative(left: np.ndarray, right: np.ndarray) -> float:
    assert left.shape == right.shape, (left.shape, right.shape)
    return _max_diff(left, right) / max(1.0, float(np.max(np.abs(right))))


def _cpu_integrate(
    values: np.ndarray, f_blocks: list, weight_blocks: list
) -> np.ndarray:
    """CPU 参照：逐带调 W1 C++ ``integrate_boxes``（多行档逐盒拼接；单行档同式）。"""
    import adm  # noqa: PLC0415

    quadrature = adm.pw.BoxQuadrature(adm.parallel.CommunicationDomain())
    points = [np.zeros((int(weight.size), 3), dtype=np.float64) for weight in weight_blocks]
    offsets = [0]
    for weight in weight_blocks:
        offsets.append(offsets[-1] + int(weight.size))
    flats = []
    for band in range(int(values.shape[0])):
        g_blocks = [
            values[band, offsets[box] : offsets[box + 1]] for box in range(len(weight_blocks))
        ]
        result = cpu_integrate_boxes(quadrature, points, weight_blocks, f_blocks, g_blocks)
        if isinstance(result, (list, tuple)):  # 批量行档：逐盒 (rows_b,) 相接
            flats.append(np.concatenate([np.asarray(item).reshape(-1) for item in result]))
        else:  # 单行档：(nbox,)
            flats.append(np.asarray(result).reshape(-1))
    return np.stack(flats)


def _uniform_host_blocks(session: Session, descriptor: dict, counts: list[int]) -> tuple:
    """threads 轨 uniform f/w 主机块（CPU 参照；镜像 ``_kb_uniform_blocks`` 切片口径）。"""
    table = np.asarray(session.box_beta_y_uniform(), dtype=np.float64).reshape(-1)
    weight_table = np.asarray(session.box_grid_weights(), dtype=np.float64).reshape(-1)
    rows = [int(entry) for entry in descriptor["beta_y_uniform_rows"]]
    offsets = [int(entry) for entry in descriptor["beta_y_uniform_offsets"]]
    point_offsets = [0]
    for count in counts:
        point_offsets.append(point_offsets[-1] + int(count))
    f_blocks = [
        table[offsets[box] : offsets[box] + rows[box] * counts[box]].reshape(
            rows[box], counts[box]
        )
        for box in range(len(rows))
    ]
    weight_blocks = [
        weight_table[point_offsets[box] : point_offsets[box + 1]] for box in range(len(rows))
    ]
    return f_blocks, weight_blocks


def _spherical_host_blocks(session: Session, descriptor: dict) -> tuple:
    """threads 轨球格点 f/w 主机块（CPU 参照；镜像 ``_kb_spherical_blocks`` 切片口径）。"""
    table = np.asarray(session.box_beta_y_spherical(), dtype=np.float64).reshape(-1)
    weight_table = np.asarray(session.box_spherical_weights(), dtype=np.float64).reshape(-1)
    counts = [int(entry) for entry in descriptor["spherical_point_counts"]]
    rows = [int(entry) for entry in descriptor["beta_y_spherical_rows"]]
    table_offsets = [int(entry) for entry in descriptor["beta_y_spherical_offsets"]]
    weight_offsets = [int(entry) for entry in descriptor["spherical_offsets"]]
    f_blocks = []
    weight_blocks = []
    for kappa in [int(entry) for entry in descriptor["box_species"]]:
        first = table_offsets[kappa]
        nrows, npt = rows[kappa], counts[kappa]
        f_blocks.append(table[first : first + nrows * npt].reshape(nrows, npt))
        weight_blocks.append(weight_table[weight_offsets[kappa] : weight_offsets[kappa] + npt])
    return f_blocks, weight_blocks


# --------------------------------------------------------------- 门 1：integrate_boxes device


def test_gpu_integrate_boxes_uniform_matches_cpu(si_upf: dict) -> None:
    """uniform：G4 psi 上盒 host 输出 → device 求积（f=β·Y device 表）vs CPU W1 ≤1e-12。"""
    cpu = Session()
    try:
        _prepare(cpu, si_upf)
        with gpu_session() as gpu:
            _prepare(gpu, si_upf)
            bands = 11  # > BAND_CHUNK 跨带块
            psi = _wave(gpu, bands, 20261222)
            psi_boxes = gpu.upload_wave_to_boxes(0, psi, route="spline")
            descriptor = gpu.box_cache_descriptor()
            counts = [int(entry) for entry in require_boxes(gpu)["grid_npt"]]
            workspace = gpu._impl._open_workspace()
            f_blocks, weight_blocks = uniform_blocks(workspace, descriptor, counts)
            device_out = integrate_boxes(workspace, psi_boxes, f_blocks, weight_blocks)
            device_host = np.asarray(workspace.cupy.asnumpy(device_out), dtype=np.complex128)
            desc_cpu = cpu.box_cache_descriptor()
            assert [int(entry) for entry in require_boxes(cpu)["grid_npt"]] == counts
            f_cpu, w_cpu = _uniform_host_blocks(cpu, desc_cpu, counts)
            cpu_out = _cpu_integrate(psi_boxes, f_cpu, w_cpu)
            diff = _max_diff(device_host, cpu_out)
            rel = _relative(device_host, cpu_out)
            print(
                f"GPU_BOX_QUAD uniform_mixed bands={bands} rel={rel:.3e} abs={diff:.3e} "
                f"rows={device_host.shape[1]}"
            )
            assert device_host.shape == (bands, int(np.sum(desc_cpu["beta_y_uniform_rows"])))
            assert diff <= TOL and rel <= TOL  # 实测地板（禁机器精度宣称）
            index = np.asarray(descriptor["kb_flat_index"], dtype=np.int64)
            becp_gap = _max_diff(device_host[:, index], cpu_out[:, index])
            print(f"GPU_BOX_QUAD uniform_becp abs={becp_gap:.3e} rank={index.size}")
            assert becp_gap <= TOL
    finally:
        cpu.close()


def test_gpu_integrate_boxes_synthetic_matches_cpu() -> None:
    """合成多盒多行×多带（跨 band-chunk）：混合档/复档/实档 vs CPU W1＋边界＋分块同值。"""
    with gpu_session() as gpu:
        gpu.setup((np.eye(3) * LATTICE).ravel(), CUTOFF, np.zeros((1, 3)))
        workspace = gpu._impl._open_workspace()
        cupy = workspace.cupy
        rng = np.random.default_rng(20261223)
        bands = 13
        counts = [7, 5, 11]
        rows = [2, 3, 1]
        total = int(sum(counts))
        values = np.ascontiguousarray(
            rng.normal(size=(bands, total)) + 1j * rng.normal(size=(bands, total))
        )
        g_real = np.ascontiguousarray(rng.normal(size=(bands, total)))
        weights = [rng.random(count) + 0.1 for count in counts]
        f_real = [rng.normal(size=(rows[b], counts[b])) for b in range(len(counts))]
        f_complex = [
            f_real[b] + 1j * rng.normal(size=f_real[b].shape) for b in range(len(counts))
        ]
        cases = (
            ("mixed", values, f_real, True),
            ("complex", values, f_complex, True),
            ("real", g_real, f_real, False),
        )
        for name, vals, f_host, complex_out in cases:
            device = integrate_boxes(
                workspace,
                cupy.asarray(vals),
                [cupy.asarray(block) for block in f_host],
                [cupy.asarray(weight) for weight in weights],
            )
            assert device.dtype == (cupy.complex128 if complex_out else cupy.float64)
            device_host = cupy.asnumpy(device)
            cpu_out = _cpu_integrate(vals, f_host, [w.copy() for w in weights])
            diff = _max_diff(device_host, cpu_out)
            rel = _relative(device_host, cpu_out)
            print(f"GPU_BOX_QUAD synth_{name} rel={rel:.3e} abs={diff:.3e} bands={bands}")
            assert device_host.shape == (bands, int(sum(rows)))
            assert diff <= TOL and rel <= TOL
            if name == "mixed":
                chunk_one = integrate_boxes(
                    workspace,
                    cupy.asarray(vals),
                    [cupy.asarray(block) for block in f_host],
                    [cupy.asarray(weight) for weight in weights],
                    band_chunk=1,
                )
                assert _relative(cupy.asnumpy(chunk_one), cpu_out) <= TOL
        # 单行档（1D f 块，行数由形状导出）：device (bands, nbox) vs CPU 逐带 (nbox,)。
        single_f = [f_real[b][0] for b in range(len(counts))]
        device_single = integrate_boxes(
            workspace,
            cupy.asarray(values),
            [cupy.asarray(block) for block in single_f],
            [cupy.asarray(weight) for weight in weights],
        )
        cpu_single = _cpu_integrate(values, single_f, [w.copy() for w in weights])
        single_gap = _relative(cupy.asnumpy(device_single), cpu_single)
        print(f"GPU_BOX_QUAD synth_single_row rel={single_gap:.3e} shape={device_single.shape}")
        assert tuple(device_single.shape) == (bands, len(counts))
        assert single_gap <= TOL
        # 混合档非有限 g 边界：f=0、g=Inf ⇒ 实标量乘语义 (nan, 0)（同 CPU 混合档）。
        g_inf = np.ones((1, total), dtype=np.complex128)
        g_inf[0, 0] = np.inf + 0.0j
        f_zero = [np.zeros((1, counts[b]), dtype=np.float64) for b in range(len(counts))]
        w_pos = [np.full(counts[b], 0.5, dtype=np.float64) for b in range(len(counts))]
        boundary_dev = cupy.asnumpy(
            integrate_boxes(
                workspace,
                cupy.asarray(g_inf),
                [cupy.asarray(block) for block in f_zero],
                [cupy.asarray(weight) for weight in w_pos],
            )
        )
        boundary_cpu = _cpu_integrate(g_inf, f_zero, w_pos)
        assert np.isnan(boundary_dev[0, 0].real) and np.isnan(boundary_cpu[0, 0].real)
        assert boundary_dev[0, 0].imag == 0.0 and boundary_cpu[0, 0].imag == 0.0
        print("GPU_BOX_QUAD mixed_inf_boundary real_nan=True imag_zero=True")


# --------------------------------------------------------------- 门 2：upload_points


@pytest.mark.parametrize("refine", [None, 2], ids=["s1", "s2"])
def test_gpu_upload_points_spherical_matches_cpu(si_upf: dict, refine: int | None) -> None:
    """球格点上盒 device（_grid_field＋G4 stencil＋G2 球槽）vs CPU threads ≤1e-12。"""
    cpu = Session()
    try:
        _prepare(cpu, si_upf, spherical=True, refine=refine)
        with gpu_session() as gpu:
            _prepare(gpu, si_upf, spherical=True, refine=refine)
            desc_cpu = cpu.box_cache_descriptor()
            desc_gpu = gpu.box_cache_descriptor()
            assert int(desc_gpu["stencil_grid_refine"]) == int(refine or 1)
            psi = _wave(gpu, 3, 20261224 + int(refine or 1))
            cpu_points = _psi_spherical(cpu, cpu._impl, 0, psi, desc_cpu)
            gpu_points = upload_grid_to_spherical(gpu, gpu._impl, 0, psi, desc_gpu)
            diff = _max_diff(gpu_points, cpu_points)
            rel = _relative(gpu_points, cpu_points)
            print(
                f"GPU_BOX_QUAD upload_s{int(refine or 1)} rel={rel:.3e} abs={diff:.3e} "
                f"points={gpu_points.shape[1]} bitwise={gpu_points.tobytes() == cpu_points.tobytes()}"
            )
            assert diff <= TOL and rel <= TOL
            # 隔离 stencil 乘：同一网格场（device _grid_field host 化）走 device upload_points vs CPU 核。
            workspace = gpu._impl._open_workspace()
            cupy = workspace.cupy
            shape = tuple(int(axis) for axis in desc_gpu["stencil_grid_shape"])
            field_dev = _grid_field(
                gpu._impl, workspace, 0, psi, int(desc_gpu["stencil_grid_refine"]), shape
            )
            same_grid = np.asarray(cupy.asnumpy(field_dev), dtype=np.complex128)
            isolated_dev = np.asarray(
                cupy.asnumpy(upload_points(workspace, field_dev, shape)), dtype=np.complex128
            )
            isolated_cpu = np.asarray(
                cpu._impl._context.upload_grid_to_spherical(same_grid, int(psi.shape[0])),
                dtype=np.complex128,
            )
            iso_diff = _max_diff(isolated_dev, isolated_cpu)
            iso_rel = _relative(isolated_dev, isolated_cpu)
            print(
                f"GPU_BOX_QUAD upload_isolated_s{int(refine or 1)} rel={iso_rel:.3e} "
                f"abs={iso_diff:.3e} bitwise={isolated_dev.tobytes() == isolated_cpu.tobytes()}"
            )
            assert iso_diff <= TOL and iso_rel <= TOL
    finally:
        cpu.close()


def test_gpu_integrate_boxes_spherical_matches_cpu(si_upf: dict) -> None:
    """球格点：同一 ψ 球值喂 device（f=β·Y 球表 device 槽）vs CPU W1 求积 → becp ≤1e-12。"""
    cpu = Session()
    try:
        _prepare(cpu, si_upf, spherical=True)
        with gpu_session() as gpu:
            _prepare(gpu, si_upf, spherical=True)
            desc_cpu = cpu.box_cache_descriptor()
            desc_gpu = gpu.box_cache_descriptor()
            psi = _wave(gpu, 5, 20261225)
            psi_points = upload_grid_to_spherical(gpu, gpu._impl, 0, psi, desc_gpu)
            workspace = gpu._impl._open_workspace()
            f_blocks, weight_blocks = spherical_blocks(workspace, desc_gpu)
            device_out = integrate_boxes(workspace, psi_points, f_blocks, weight_blocks)
            device_host = np.asarray(workspace.cupy.asnumpy(device_out), dtype=np.complex128)
            f_cpu, w_cpu = _spherical_host_blocks(cpu, desc_cpu)
            cpu_out = _cpu_integrate(psi_points, f_cpu, w_cpu)
            diff = _max_diff(device_host, cpu_out)
            rel = _relative(device_host, cpu_out)
            rows = int(
                sum(
                    int(desc_gpu["beta_y_spherical_rows"][int(kappa)])
                    for kappa in desc_gpu["box_species"]
                )
            )
            index = np.asarray(desc_gpu["kb_flat_index"], dtype=np.int64)
            becp_gap = _max_diff(device_host[:, index], cpu_out[:, index])
            print(
                f"GPU_BOX_QUAD spherical rel={rel:.3e} abs={diff:.3e} becp={becp_gap:.3e} "
                f"rows={rows} rank={index.size}"
            )
            assert device_host.shape == (int(psi.shape[0]), rows)
            assert diff <= TOL and rel <= TOL and becp_gap <= TOL
    finally:
        cpu.close()


# --------------------------------------------------------------- 门 3/4：显存与零重建


def test_gpu_box_quadrature_band_chunk_vram_and_zero_rebuild(
    si_upf: dict, monkeypatch
) -> None:
    """band-chunk 峰值记账/禁 ng×ng＋act 零重建（计数法，禁计时）＋无新增驻留槽。"""
    import adm.scf.quadrature as quadrature_mod  # noqa: PLC0415
    import adm.session._gpu.box_cache.build as box_cache_build  # noqa: PLC0415

    with gpu_session() as gpu:
        _prepare(gpu, si_upf, spherical=True, refine=2)
        init_box_spectral(gpu, 8)
        init_box_fft(gpu)
        descriptor = gpu.box_cache_descriptor()
        workspace = gpu._impl._open_workspace()
        cupy = workspace.cupy
        keys = ("spline_build_count", "table_build_count", "spherical_table_build_count")
        before_cache = {key: int(descriptor[key]) for key in keys}
        before_window = int(gpu.box_spectral_descriptor()["window_build_count"])
        before_plan = int(gpu.box_fft_descriptor()["plan_build_count"])
        before_vram = int(workspace.vram_bytes())
        before_slots = set(workspace._data)
        calls: list[str] = []

        def _forbidden(name: str, original):
            def wrapper(*args, **kwargs):
                del args, kwargs
                calls.append(name)
                raise AssertionError(f"act 期触发重建/几何解码 {name}")

            return wrapper

        for name in ("build_spherical_grid", "build_lebedev_grid", "build_radial_grid"):
            monkeypatch.setattr(
                quadrature_mod, name, _forbidden(name, getattr(quadrature_mod, name))
            )
        monkeypatch.setattr(
            box_cache_build,
            "prepare_box_cache",
            _forbidden("prepare_box_cache", box_cache_build.prepare_box_cache),
        )
        psi = _wave(gpu, 3, 20261226)
        counts = [int(entry) for entry in require_boxes(gpu)["grid_npt"]]
        repeats = []
        for _ in range(2):
            points = upload_grid_to_spherical(gpu, gpu._impl, 0, psi, descriptor)
            psi_boxes = gpu.upload_wave_to_boxes(0, psi, route="spline")
            f_uniform, w_uniform = uniform_blocks(workspace, descriptor, counts)
            uniform_out = integrate_boxes(workspace, psi_boxes, f_uniform, w_uniform)
            f_sphere, w_sphere = spherical_blocks(workspace, descriptor)
            sphere_out = integrate_boxes(workspace, points, f_sphere, w_sphere)
            repeats.append(
                (
                    np.asarray(cupy.asnumpy(uniform_out), dtype=np.complex128).copy(),
                    np.asarray(cupy.asnumpy(sphere_out), dtype=np.complex128).copy(),
                    points.copy(),
                )
            )
        assert calls == []
        after = gpu.box_cache_descriptor()
        assert {key: int(after[key]) for key in keys} == before_cache
        assert int(gpu.box_spectral_descriptor()["window_build_count"]) == before_window
        assert int(gpu.box_fft_descriptor()["plan_build_count"]) == before_plan
        assert int(workspace.vram_bytes()) == before_vram
        assert set(workspace._data) == before_slots
        assert repeats[0][0].tobytes() == repeats[1][0].tobytes()
        assert repeats[0][1].tobytes() == repeats[1][1].tobytes()
        assert repeats[0][2].tobytes() == repeats[1][2].tobytes()
        tiny = box_quadrature_descriptor(workspace)
        print(
            f"GPU_BOX_QUAD zero_rebuild=True vram={before_vram} "
            f"band_chunk={tiny['band_chunk']} peak_transient={tiny['peak_transient_bytes']} "
            f"cache_counts={before_cache}"
        )
        assert int(tiny["band_chunk"]) == BAND_CHUNK
        assert int(tiny["peak_transient_bytes"]) > 0
        assert int(tiny["vram_bytes"]) == before_vram

        # band-chunk 显存门（D8）：大带数合成求积峰值 = 输出 + 盒规模×带块（禁全带一次性/禁 ng×ng）。
        rng = np.random.default_rng(20261227)
        big_bands = 33
        big_counts = [97, 65, 131]
        big_rows = [3, 2, 1]
        big_values = cupy.asarray(
            rng.normal(size=(big_bands, int(sum(big_counts))))
            + 1j * rng.normal(size=(big_bands, int(sum(big_counts))))
        )
        big_f = [
            cupy.asarray(
                rng.normal(size=(big_rows[b], big_counts[b]))
                + 1j * rng.normal(size=(big_rows[b], big_counts[b]))
            )
            for b in range(len(big_counts))
        ]
        big_w = [cupy.asarray(rng.random(big_counts[b]) + 0.1) for b in range(len(big_counts))]
        workspace.box_quadrature_peak_bytes = 0
        big_out = integrate_boxes(workspace, big_values, big_f, big_w)
        peak_chunk = int(box_quadrature_descriptor(workspace)["peak_transient_bytes"])
        expected = int(big_out.nbytes) + max(
            BAND_CHUNK * big_counts[b] * 16 + BAND_CHUNK * big_rows[b] * 64
            for b in range(len(big_counts))
        )
        assert big_out.shape == (big_bands, int(sum(big_rows)))
        assert peak_chunk == expected
        assert peak_chunk < int(big_out.nbytes) + big_bands * max(big_counts) * 16 // 2
        workspace.box_quadrature_peak_bytes = 0
        integrate_boxes(workspace, big_values, big_f, big_w, band_chunk=1)
        one = box_quadrature_descriptor(workspace)
        assert int(one["band_chunk"]) == BAND_CHUNK
        assert int(one["peak_transient_bytes"]) < peak_chunk
        assert int(workspace.vram_bytes()) == before_vram
        assert set(workspace._data) == before_slots
        assert int(sum(big_counts)) * int(sum(big_rows)) < 8 * 1024 * 1024  # 非 ng×ng 稠密
        print(
            f"GPU_BOX_QUAD band_chunk peak={peak_chunk} expected={expected} "
            f"peak_one={int(one['peak_transient_bytes'])} out={int(big_out.nbytes)} "
            f"full_weighted_bound={int(big_out.nbytes) + big_bands * max(big_counts) * 16}"
        )


# --------------------------------------------------------------- 分支闭合（显式拒绝）


def test_gpu_box_quadrature_rejections(si_upf: dict) -> None:
    """球格点未 setup / dtype 不支持 / 维度不符的显式拒绝（分支闭合，禁静默降级）。"""
    with gpu_session() as gpu:
        _prepare(gpu, si_upf, spherical=False)
        descriptor = gpu.box_cache_descriptor()
        workspace = gpu._impl._open_workspace()
        cupy = workspace.cupy
        with pytest.raises(RuntimeError, match="球格点"):
            spherical_blocks(workspace, descriptor)
        grid = cupy.zeros((1, int(descriptor["stencil_grid_npt"])), dtype=cupy.complex128)
        with pytest.raises(ValueError, match="球格点已 setup"):
            upload_points(workspace, grid, tuple(int(v) for v in descriptor["stencil_grid_shape"]))
        with pytest.raises(TypeError, match="未实例化"):
            integrate_boxes(
                workspace,
                cupy.ones((1, 2), dtype=cupy.float64),
                [cupy.zeros((1, 2), dtype=cupy.complex128)],
                [cupy.ones(2, dtype=cupy.float64)],
            )
        with pytest.raises(ValueError, match="二维"):
            integrate_boxes(workspace, cupy.ones(2, dtype=cupy.float64), [], [])
        with pytest.raises(ValueError, match="逐盒点数之和"):
            integrate_boxes(
                workspace,
                cupy.ones((1, 3), dtype=cupy.complex128),
                [cupy.ones((1, 2), dtype=cupy.complex128)],
                [cupy.ones(2, dtype=cupy.float64)],
            )
