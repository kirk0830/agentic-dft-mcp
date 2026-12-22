"""wave-22/B4：盒↔全局耦合原语（threads 轨门实测；C3 真伴随 + 上盒全路线 + W1 多行）。

覆盖卡面硬门 1–6 的 threads 侧：
1. **s=1 精确**：accumulate vs 直接 scatter-add 参考**逐位**（tobytes）；U1 vs numpy gather 逐位；
   U3 vs U1（节点选择）逐位/容差。
2. **真伴随恒等式**：⟨upload_U3(ψ), f⟩_box = ⟨ψ, Iᵀ accumulate(f)⟩（s=1/s=2 随机复 ψ/f）≤1e-12；
   **Hermite 配对对称**：⟨ψ1, Wᵀ diag(v) W ψ2⟩ = conj(⟨ψ2, Wᵀ diag(v) W ψ1⟩)（随机实 v）≤1e-12。
3. **U2 精确**：s≥2 vs 零填充 numpy FFT 参考 ≤1e-12（无插值地板）；U3 vs W2 evaluate ≤1e-12；
   U4 vs W4 逐位/容差；U5 vs B3 容差档（w=8 ≤1e-8、w=12 ≤1e-12）。
4. **路线×公度拒绝**：非公度、s=1+grid_refine、s≥2+grid_gather、未知 route、混合 s 显式拒绝；
   非节点对齐几何（off-node origin）gather 拒绝 + spline 走真 Hermite 伴随。
5. **setup 计量**：act 重复调用零重建（计数器）；positions/几何改写/clean 指纹守卫显式报错；
   GPU/MPI 轨显式拒绝/指路。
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
from adm.scf.planewave import fft_g_to_grid, fft_grid_to_g  # noqa: E402
from adm.session import (  # noqa: E402
    Session,
    accumulate_boxes_to_grid,
    init_box_cache,
    init_box_spectral,
    init_pwproj_tables,
    set_positions_charges,
    upload_wave_to_boxes,
)
from adm.session._layout import wave_rows  # noqa: E402

DATA = REPO_ROOT / "tests" / "data" / "Si.pz-n-nc.UPF"
LATTICE = 8.0
CUTOFF = 1.0
RC = 2.5
ETA = 15.0
POSITIONS = np.array([[4.0, 4.0, 4.0]])


@pytest.fixture(scope="module")
def si_upf() -> dict:
    return read_upf(DATA)


def _angular(upf: dict) -> np.ndarray:
    return np.array(
        [int(beta["angular_momentum"]) for beta in upf["nonlocal"]["beta"]], dtype=np.int32
    )


def _session(upf: dict, refine: int = 1, set_g: bool = False, natom: int = 1) -> Session:
    angular = _angular(upf)
    nmesh = int(np.asarray(upf["mesh"]["r"]).size)
    positions = POSITIONS if natom == 1 else np.array([[4.0, 4.0, 4.0], [2.0, 2.0, 2.0]])
    session = Session()
    session.setup((np.eye(3) * LATTICE).ravel(), CUTOFF, np.zeros((1, 3)))
    session.allocate_eigensolve(4, 2)
    session.allocate_kb(angular, natom)
    session.allocate_forces(
        natom,
        [angular],
        [nmesh],
        np.zeros(1, dtype=np.uint8),
        np.zeros(natom, dtype=np.int32),
        4.0,
    )
    set_positions_charges(session, positions.copy(), np.full(natom, 4.0))
    init_pwproj_tables(session, [upf])
    declarations = {} if refine == 1 else {"box_refine_by_species": np.array([refine])}
    session.allocate_boxes(np.array([RC]), eta=ETA, **declarations)
    init_box_cache(session, [upf])
    if set_g:
        triples = np.asarray(session.map_wave(0).g_miller_index, dtype=np.int64).reshape(-1, 3)
        reciprocal = 2.0 * np.pi * np.linalg.inv(np.eye(3) * LATTICE).T
        session.push_g_shifted(0, triples @ reciprocal)
    return session


def _stencil_grid_shape(session: Session) -> tuple[int, int, int]:
    return tuple(int(axis) for axis in session.box_cache_descriptor()["stencil_grid_shape"])


def _reference_index_map(session: Session, refine: int) -> np.ndarray:
    """独立参考：B1 origin/spacing 公度整数算术 → stencil 网格 C-order 节点下标。"""
    origin = np.asarray(session.box_grid_origin(), dtype=np.float64).reshape(-1, 3)
    spacing = np.asarray(session.box_grid_spacing(), dtype=np.float64).reshape(-1, 3)
    shapes = np.rint(np.asarray(session.box_grid_shape(), dtype=np.float64)).astype(np.int64)
    shapes = shapes.reshape(-1, 3)
    mesh = np.array([session.ngrid_x, session.ngrid_y, session.ngrid_z], dtype=np.int64)
    lattice = np.asarray(session.lattice(), dtype=np.float64).reshape(3, 3)
    global_spacing = np.diag(lattice) / mesh
    chunks: list[np.ndarray] = []
    for box in range(origin.shape[0]):
        axes = []
        for axis in range(3):
            coords = origin[box, axis] + np.arange(int(shapes[box, axis])) * spacing[box, axis]
            scaled = coords * float(refine) / global_spacing[axis]
            axes.append(np.rint(scaled).astype(np.int64) % (refine * mesh[axis]))
        grid_x, grid_y, grid_z = np.meshgrid(axes[0], axes[1], axes[2], indexing="ij")
        flat = (grid_x * (refine * mesh[1]) + grid_y) * (refine * mesh[2]) + grid_z
        chunks.append(flat.reshape(-1))
    return np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.int64)


def _refined_rows(session: Session) -> np.ndarray:
    """compact 球内行 → s 倍过采样网格 C-order 频域行（Miller 取模落位）。"""
    shape = np.asarray(_stencil_grid_shape(session), dtype=np.int64)
    triples = np.asarray(session.map_wave(0).g_miller_index, dtype=np.int64).reshape(-1, 3)
    reduced = triples % shape
    return (reduced[:, 0] * shape[1] + reduced[:, 1]) * shape[2] + reduced[:, 2]


def _field_from_batch(session: Session, batch: np.ndarray, refine: int) -> np.ndarray:
    """独立参考：ψ_G → stencil 网格实空间场（零填充 FFT / 全局 FFT，既有原语）。"""
    shape = _stencil_grid_shape(session)
    nbands = batch.shape[0]
    if refine == 1:
        rows = np.asarray(wave_rows(session, 0), dtype=np.int64).reshape(-1)
    else:
        rows = _refined_rows(session)
    full = np.zeros((nbands, int(np.prod(shape))), dtype=np.complex128)
    full[:, rows] = batch
    return np.asarray(fft_g_to_grid(full, shape), dtype=np.complex128)


def _random_wave(session: Session, nband: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    ng = int(np.asarray(wave_rows(session, 0)).size)
    return np.ascontiguousarray(
        rng.normal(size=(nband, ng)) + 1j * rng.normal(size=(nband, ng)), dtype=np.complex128
    )


# --------------------------------------------------------------- 门 1：s=1 逐位精确


def test_s1_gather_and_accumulate_are_bitwise_exact(si_upf: dict) -> None:
    session = _session(si_upf, refine=1)
    try:
        descriptor = session.box_cache_descriptor()
        assert descriptor["stencil_grid_refine"] == 1
        assert descriptor["stencil_grid_shape"] == [9, 9, 9]
        assert descriptor["stencil_grid_node_aligned"] is True
        total = int(descriptor["vloc_sr_point_count"])
        batch = _random_wave(session, 2, 20261219)
        gathered = upload_wave_to_boxes(session, 0, batch, route="grid_gather")
        # U1 vs numpy gather 逐位。
        field = _field_from_batch(session, batch, 1)
        index_map = _reference_index_map(session, 1)
        context_index = np.asarray(session._impl._context.box_grid_index(), dtype=np.int64)
        assert np.array_equal(context_index, index_map)
        reference = np.ascontiguousarray(field[:, index_map])
        assert gathered.shape == (2, total)
        assert gathered.tobytes() == reference.tobytes()
        # U1 vs U3（s=1 节点选择）：逐位/容差。
        spline = upload_wave_to_boxes(session, 0, batch, route="spline")
        diff_u1_u3 = float(np.max(np.abs(gathered - spline)))
        print(f"BOX_COUPLING_S1_U1_VS_U3 max_diff={diff_u1_u3:.3e}")
        assert diff_u1_u3 <= 1e-12
        # accumulate vs 直接 scatter-add 逐位。
        rng = np.random.default_rng(20261220)
        box_values = np.ascontiguousarray(
            rng.normal(size=(2, total)) + 1j * rng.normal(size=(2, total)), dtype=np.complex128
        )
        grid = np.zeros((2, int(np.prod(_stencil_grid_shape(session)))), dtype=np.complex128)
        accumulate_boxes_to_grid(session, box_values, 2, grid)
        scatter_reference = np.zeros_like(grid)
        for band in range(2):
            np.add.at(scatter_reference[band], index_map, box_values[band])
        assert grid.tobytes() == scatter_reference.tobytes()
        # 方法形式与函数形式一致。
        grid_method = np.zeros_like(grid)
        session.accumulate_boxes_to_grid(box_values, 2, grid_method)
        assert grid_method.tobytes() == grid.tobytes()
    finally:
        session.close()


# --------------------------------------------------------------- 门 2：真伴随 + Hermite 对称


@pytest.mark.parametrize("refine", [1, 2])
def test_true_adjoint_and_hermite_pairing_symmetry(si_upf: dict, refine: int) -> None:
    session = _session(si_upf, refine=refine)
    try:
        descriptor = session.box_cache_descriptor()
        total = int(descriptor["vloc_sr_point_count"])
        grid_shape = _stencil_grid_shape(session)
        n_grid = int(np.prod(grid_shape))
        batch = _random_wave(session, 2, 20261221 + refine)
        box_values = upload_wave_to_boxes(session, 0, batch, route="spline")
        rng = np.random.default_rng(20261222 + refine)
        probe = np.ascontiguousarray(
            rng.normal(size=(2, total)) + 1j * rng.normal(size=(2, total)), dtype=np.complex128
        )
        grid = np.zeros((2, n_grid), dtype=np.complex128)
        accumulate_boxes_to_grid(session, probe, 2, grid)
        lhs = complex(np.sum(np.conj(box_values) * probe))
        if refine == 1:
            rows = np.asarray(wave_rows(session, 0), dtype=np.int64).reshape(-1)
        else:
            rows = _refined_rows(session)
        adjoint_wave = float(n_grid) * fft_grid_to_g(grid, grid_shape)[:, rows]
        rhs = complex(np.sum(np.conj(batch) * adjoint_wave))
        gap = abs(lhs - rhs) / max(1.0, abs(lhs), abs(rhs))
        print(f"BOX_COUPLING_ADJOINT refine={refine} lhs={lhs:.12g} rhs={rhs:.12g} rel={gap:.3e}")
        assert gap <= 1e-12
        # Hermite 配对对称：Wᵀ diag(v) W 对随机实 v 为 Hermite。
        v = rng.normal(size=(1, total))
        p1 = np.ascontiguousarray(
            rng.normal(size=(1, n_grid)) + 1j * rng.normal(size=(1, n_grid)), dtype=np.complex128
        )
        p2 = np.ascontiguousarray(
            rng.normal(size=(1, n_grid)) + 1j * rng.normal(size=(1, n_grid)), dtype=np.complex128
        )
        weights = np.ascontiguousarray(session.box_upload_weights(), dtype=np.float64).reshape(-1)
        offsets = np.ascontiguousarray(session.box_upload_offsets(), dtype=np.float64).reshape(-1)
        offsets = offsets.astype(np.int64)
        geometry = (
            np.asarray(session.box_grid_origin(), dtype=np.float64).reshape(-1),
            np.asarray(session.box_grid_spacing(), dtype=np.float64).reshape(-1),
            np.asarray(session.box_grid_shape(), dtype=np.float64).reshape(-1),
            np.array([0, total], dtype=np.int64),
        )

        def apply_quadratic(left: np.ndarray, right: np.ndarray) -> complex:
            box_right = adm.pw.upload_boxes_from_grid(
                *geometry, *grid_shape, weights, offsets, right, 1
            )
            applied = np.zeros_like(right)
            adm.pw.accumulate_boxes_to_grid(
                *geometry, *grid_shape, weights, offsets, box_right * v, 1, applied
            )
            return complex(np.sum(np.conj(left) * applied))

        first = apply_quadratic(p1, p2)
        second = np.conj(apply_quadratic(p2, p1))
        symmetry_gap = abs(first - second) / max(1.0, abs(first), abs(second))
        print(f"BOX_COUPLING_PAIRING refine={refine} rel={symmetry_gap:.3e}")
        assert symmetry_gap <= 1e-12
    finally:
        session.close()


def test_off_node_geometry_uses_true_hermite_adjoint(si_upf: dict) -> None:
    session = _session(si_upf, refine=1)
    try:
        reference_map = _reference_index_map(session, 1)
        assert reference_map.size == int(session.box_cache_descriptor()["vloc_sr_point_count"])
        session.push_box_grid_origin(np.asarray(session.box_grid_origin()) + 0.13)
        init_box_cache(session, [si_upf])
        descriptor = session.box_cache_descriptor()
        assert descriptor["stencil_grid_node_aligned"] is False
        batch = _random_wave(session, 1, 20261223)
        with pytest.raises(ValueError, match="节点对齐|节点上"):
            upload_wave_to_boxes(session, 0, batch, route="grid_gather")
        with pytest.raises(ValueError, match="节点对齐|节点上"):
            upload_wave_to_boxes(session, 0, batch, route="grid_refine")
        spline = upload_wave_to_boxes(session, 0, batch, route="spline")
        # U3 vs W2 evaluate ≤1e-12（非节点真 Hermite 插值）。
        grid = _field_from_batch(session, batch, 1)
        shape = _stencil_grid_shape(session)
        origin = np.asarray(session.box_grid_origin(), dtype=np.float64).reshape(-1, 3)
        spacing = np.asarray(session.box_grid_spacing(), dtype=np.float64).reshape(-1, 3)
        counts = np.rint(np.asarray(session.box_grid_shape(), dtype=np.float64)).astype(np.int64)
        points = []
        for box in range(counts.shape[0]):
            axes = [
                origin[box, axis] + np.arange(int(counts[box, axis])) * spacing[box, axis]
                for axis in range(3)
            ]
            mesh_x, mesh_y, mesh_z = np.meshgrid(axes[0], axes[1], axes[2], indexing="ij")
            points.append(
                np.stack(
                    [mesh_x.ravel(order="C"), mesh_y.ravel(order="C"), mesh_z.ravel(order="C")],
                    axis=1,
                )
            )
        all_points = np.ascontiguousarray(np.concatenate(points, axis=0))
        w2 = adm.pw.PeriodicGridInterpolator(
            np.ascontiguousarray(grid[0].real.reshape(shape)), np.eye(3) * LATTICE
        )
        w2_real = adm.pw.interpolate_points(w2, all_points)
        w2_imag_interp = adm.pw.PeriodicGridInterpolator(
            np.ascontiguousarray(grid[0].imag.reshape(shape)), np.eye(3) * LATTICE
        )
        w2_imag = adm.pw.interpolate_points(w2_imag_interp, all_points)
        w2_reference = w2_real + 1j * w2_imag
        diff_w2 = float(np.max(np.abs(spline[0] - w2_reference)))
        print(f"BOX_COUPLING_OFFNODE_U3_VS_W2 max_diff={diff_w2:.3e}")
        assert diff_w2 <= 1e-12
        # off-node 真伴随恒等式 ≤1e-12。
        rng = np.random.default_rng(20261224)
        total = spline.shape[1]
        probe = np.ascontiguousarray(
            rng.normal(size=(1, total)) + 1j * rng.normal(size=(1, total)), dtype=np.complex128
        )
        accumulated = np.zeros_like(grid)
        accumulate_boxes_to_grid(session, probe, 1, accumulated)
        lhs = complex(np.sum(np.conj(spline) * probe))
        rows = np.asarray(wave_rows(session, 0), dtype=np.int64).reshape(-1)
        rhs = complex(
            np.sum(np.conj(batch) * (float(np.prod(shape)) * fft_grid_to_g(accumulated, shape)[:, rows]))
        )
        gap = abs(lhs - rhs) / max(1.0, abs(lhs), abs(rhs))
        print(f"BOX_COUPLING_OFFNODE_ADJOINT rel={gap:.3e}")
        assert gap <= 1e-12
    finally:
        session.close()


# --------------------------------------------------------------- 门 3：U2/U3/U4/U5 精度


def test_grid_refine_exact_vs_zeropad_and_oracle_routes(si_upf: dict) -> None:
    refine = 2
    session = _session(si_upf, refine=refine, set_g=True)
    try:
        descriptor = session.box_cache_descriptor()
        total = int(descriptor["vloc_sr_point_count"])
        shape = _stencil_grid_shape(session)
        batch = _random_wave(session, 2, 20261225)
        refined = upload_wave_to_boxes(session, 0, batch, route="grid_refine")
        # U2 vs 独立零填充 numpy FFT 参考（≤1e-12；无插值地板）。
        rows = _refined_rows(session)
        padded = np.zeros((2, int(np.prod(shape))), dtype=np.complex128)
        padded[:, rows] = batch
        zero_pad = np.fft.ifftn(padded.reshape((2,) + shape), axes=(1, 2, 3))
        zero_pad = (zero_pad.reshape(2, -1) * np.prod(shape)).real + 1j * (
            zero_pad.reshape(2, -1) * np.prod(shape)
        ).imag
        index_map = _reference_index_map(session, refine)
        expected = np.ascontiguousarray(zero_pad[:, index_map])
        gap = float(np.max(np.abs(refined - expected))) / max(1.0, float(np.max(np.abs(expected))))
        print(f"BOX_COUPLING_U2_VS_ZEROPAD rel={gap:.3e}")
        assert gap <= 1e-12
        # U3 vs W2 evaluate ≤1e-12。
        spline = upload_wave_to_boxes(session, 0, batch, route="spline")
        diff_u2_u3 = float(np.max(np.abs(refined - spline)))
        print(f"BOX_COUPLING_U2_VS_U3 max_diff={diff_u2_u3:.3e}")
        assert diff_u2_u3 <= 1e-12
        # U4 spectral oracle vs W4 spectral_sum（独立构造盒点）。
        spectral = upload_wave_to_boxes(session, 0, batch, route="spectral")
        origin = np.asarray(session.box_grid_origin(), dtype=np.float64).reshape(-1, 3)
        spacing = np.asarray(session.box_grid_spacing(), dtype=np.float64).reshape(-1, 3)
        counts = np.rint(np.asarray(session.box_grid_shape(), dtype=np.float64)).astype(np.int64)
        chunks = []
        for box in range(counts.shape[0]):
            axes = [
                origin[box, axis] + np.arange(int(counts[box, axis])) * spacing[box, axis]
                for axis in range(3)
            ]
            grid_x, grid_y, grid_z = np.meshgrid(axes[0], axes[1], axes[2], indexing="ij")
            chunks.append(
                np.stack(
                    [grid_x.ravel(order="C"), grid_y.ravel(order="C"), grid_z.ravel(order="C")],
                    axis=1,
                )
            )
        points = np.ascontiguousarray(np.concatenate(chunks, axis=0))
        g_vectors = np.ascontiguousarray(
            np.asarray(session.g_shifted(0), dtype=np.float64).reshape(-1, 3)
        )
        oracle = np.asarray(adm.pw.spectral_sum(batch, g_vectors, points))
        oracle_gap = float(np.max(np.abs(spectral - oracle))) / max(
            1.0, float(np.max(np.abs(oracle)))
        )
        print(f"BOX_COUPLING_U4_VS_W4 rel={oracle_gap:.3e}")
        assert oracle_gap <= 1e-12
        # U5 box_nufft vs B3 容差档（w=8 ≤1e-8；w=12 ≤1e-12）。
        for width, tolerance in ((8, 1e-8), (12, 1e-12)):
            init_box_spectral(session, width)
            values = upload_wave_to_boxes(session, 0, batch, route="box_nufft")
            direct = session.spread_g_to_boxes(batch, 2, int(batch.shape[1]), g_vectors)
            assert values.tobytes() == np.ascontiguousarray(direct).tobytes()
            # C2 备选返回耦合（B3 type-1 核 session 原语）接线可用（低占有率/非公度备选）。
            gathered = session.gather_boxes_to_g(values, 2, int(batch.shape[1]), g_vectors)
            assert gathered.shape == batch.shape
            error = float(np.max(np.abs(values - oracle))) / max(
                1.0, float(np.max(np.abs(oracle)))
            )
            print(f"BOX_COUPLING_U5_VS_W4 width={width} rel={error:.3e}")
            assert error <= tolerance
            # 重复 act 零窗表重建（计量）。
            count = session.box_spectral_descriptor()["window_build_count"]
            upload_wave_to_boxes(session, 0, batch, route="box_nufft")
            assert session.box_spectral_descriptor()["window_build_count"] == count
    finally:
        session.close()


# --------------------------------------------------------------- 门 4：路线×公度拒绝


def test_route_and_commensurability_rejections(si_upf: dict) -> None:
    one = _session(si_upf, refine=1)
    try:
        batch = _random_wave(one, 1, 20261226)
        with pytest.raises(ValueError, match="route"):
            upload_wave_to_boxes(one, 0, batch, route="unknown")
        with pytest.raises(ValueError, match="grid_refine"):
            upload_wave_to_boxes(one, 0, batch, route="grid_refine")
        original_spacing = np.asarray(one.box_grid_spacing(), dtype=np.float64).copy()
        with pytest.raises(ValueError, match="非公度"):
            # 非公度格距（push 后 cache 指纹变化，但 route 公度性检查先显式拒绝）。
            one.push_box_grid_spacing(original_spacing * 0.7)
            upload_wave_to_boxes(one, 0, batch, route="grid_gather")
        with pytest.raises(ValueError, match="非公度"):
            upload_wave_to_boxes(one, 0, batch, route="grid_refine")
        # U5（box_nufft）是低占有率/非公度备选：非公度格距下需重新 init_box_spectral 后可算
        # （B3 核数学对任意格距成立；接口仍沿 B1 公度声明）。
        init_box_spectral(one, 8)
        nufft = upload_wave_to_boxes(one, 0, batch, route="box_nufft")
        assert nufft.shape == (1, int(one.boxes_descriptor()["grid_npoint"]))
        one.push_box_grid_spacing(original_spacing)
        # wave-23/C6b（几何守卫事件化）：写点版本单调——改值再写回仍是两次写事件，须重
        # init_box_cache 记录新版本（旧内容哈希 ABA 容忍语义已退役）。
        init_box_cache(one, [si_upf])
        assert upload_wave_to_boxes(one, 0, batch, route="grid_gather").shape[0] == 1
    finally:
        one.close()
    two = _session(si_upf, refine=2)
    try:
        batch = _random_wave(two, 1, 20261227)
        with pytest.raises(ValueError, match="grid_gather"):
            upload_wave_to_boxes(two, 0, batch, route="grid_gather")
        assert upload_wave_to_boxes(two, 0, batch, route="grid_refine").shape[0] == 1
        assert upload_wave_to_boxes(two, 0, batch, route="spline").shape[0] == 1
    finally:
        two.close()
    # 混合 s：B2a 口径显式拒绝（两盒格距公度倍数 1 与 2 共存）。
    mixed = _session(si_upf, refine=1, natom=2)
    try:
        step = LATTICE / 9.0
        spacing = np.array(mixed.box_grid_spacing(), dtype=np.float64, copy=True).reshape(-1, 3)
        spacing[1] = spacing[0] * 0.5  # 第二盒 s=2 → 混合 s
        mixed.push_box_grid_spacing(spacing)
        with pytest.raises(ValueError, match="公度加密倍数"):
            init_box_cache(mixed, [si_upf])
    finally:
        mixed.close()


# --------------------------------------------------------------- 门 6：计量与守卫


def test_setup_metering_and_fingerprint_guards(si_upf: dict) -> None:
    session = _session(si_upf, refine=1)
    try:
        descriptor = session.box_cache_descriptor()
        total = int(descriptor["vloc_sr_point_count"])
        grid = np.zeros((1, int(np.prod(_stencil_grid_shape(session)))), dtype=np.complex128)
        batch = _random_wave(session, 1, 20261228)
        rng = np.random.default_rng(20261229)
        box_values = np.ascontiguousarray(
            rng.normal(size=(1, total)) + 1j * rng.normal(size=(1, total)), dtype=np.complex128
        )
        spline_count = session.box_spline_build_count
        table_count = session.box_table_build_count
        for _ in range(3):
            upload_wave_to_boxes(session, 0, batch, route="grid_gather")
            upload_wave_to_boxes(session, 0, batch, route="spline")
            accumulate_boxes_to_grid(session, box_values, 1, grid)
            session.box_cache_descriptor()
        assert session.box_spline_build_count == spline_count
        assert session.box_table_build_count == table_count
        # positions 移动 → 指纹守卫显式 RuntimeError（指路 allocate_boxes）。
        set_positions_charges(session, POSITIONS.copy() + 0.25, np.array([4.0]))
        with pytest.raises(RuntimeError, match="positions 指纹"):
            upload_wave_to_boxes(session, 0, batch, route="spline")
        with pytest.raises(RuntimeError, match="positions 指纹"):
            accumulate_boxes_to_grid(session, box_values, 1, grid)
        session.allocate_boxes(np.array([RC]), eta=ETA)
        with pytest.raises(RuntimeError, match="init_box_cache"):
            upload_wave_to_boxes(session, 0, batch, route="spline")
        init_box_cache(session, [si_upf])
        # 几何表改写（仍公度但节点未对齐）→ s=1 下 grid_gather 显式拒绝（节点对齐守卫）。
        session.push_box_grid_origin(np.asarray(session.box_grid_origin()) + 0.1)
        with pytest.raises(RuntimeError, match="init_box_cache"):
            upload_wave_to_boxes(session, 0, batch, route="spline")
        init_box_cache(session, [si_upf])
        assert session.upload_wave_to_boxes(0, batch, route="spline").shape[0] == 1
        # clean 作废。
        session.clean()
        with pytest.raises(RuntimeError, match="allocate_boxes|init_box_cache|setup"):
            upload_wave_to_boxes(session, 0, batch, route="spline")
    finally:
        session.close()


def test_gpu_and_mpi_tracks_declare_unsupported_or_point_to_b6() -> None:
    batch = np.zeros((1, 4), dtype=np.complex128)
    box_values = np.zeros((1, 4), dtype=np.complex128)
    grid = np.zeros((1, 8), dtype=np.complex128)

    class _GpuStub:
        backend = "gpu"

    # GPU 轨（wave-25/G4）上盒/回积 act 已 device 化：缺盒几何槽时消费守卫显式指路 allocate_boxes。
    with pytest.raises(RuntimeError, match="allocate_boxes"):
        upload_wave_to_boxes(_GpuStub(), 0, batch, route="spline")
    with pytest.raises(RuntimeError, match="allocate_boxes"):
        accumulate_boxes_to_grid(_GpuStub(), box_values, 1, grid)

    class _MpiStub:
        backend = "mpi"

    with pytest.raises(NotImplementedError, match="B6"):
        upload_wave_to_boxes(_MpiStub(), 0, batch, route="grid_gather")
    with pytest.raises(NotImplementedError, match="B6"):
        accumulate_boxes_to_grid(_MpiStub(), box_values, 1, grid)
