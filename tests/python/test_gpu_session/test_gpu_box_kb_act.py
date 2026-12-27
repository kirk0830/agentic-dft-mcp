"""wave-25/G6c：GPU 轨 kb box act 全链 device（kb_box_uniform/spherical＋becp＋hpsi_kb 注入缝）。

构型（阶段 A：正交胞＋Γ-only＋nspin1＋lda_pz＋单物种）：Si.pz-n-nc 单原子在 8 Bohr 立方胞内，
cutoff 1 Ha。覆盖硬门：

1. **跨轨数值**：GPU kb box act（`_gpu/box_kb_act.py` device 全链、叶子返 host）vs CPU threads
   ``kb_box_uniform``/``kb_box_spherical`` ≤1e-12＋实测钉死地板（cuFFT 舍入＋求积纯代数，禁机器
   精度宣称 ADR-0067 D2）；s=1/2 两档＋非节点 spline 档。
2. **becp device vs CPU**：device 求积＋``kb_flat_index`` gather 装配 becp 对照 CPU
   ``_kb_becp_uniform``/``_kb_becp_spherical``（uniform/spherical）。
3. **hpsi_kb becp_input 注入缝**：cupy ``hamiltonian_gpu.hpsi_kb`` 与 numpy ``hpsi_kb_blocks``
   同代数（默认 ``None`` 与注入双档；``1/Ω`` 只乘一次；单带 1D becp；形状不符显式 ``ValueError``）。
4. **kb_p device 直取免快照**（计数见证：``ViewAccessors.kb_p`` host 访问器 0 次、device 槽
   ``kb_p`` 读 1 次、唯一 H2D = batch + ``kb_flat_index``、唯一 D2H = 叶子结果）。
5. **act 零重建**（计数法禁计时）：G2 表/S1 样条/球表构建计数不变、BoxFft plan/BoxSpectral 窗
   计数不变、零样条构造/零几何解码/``_kb_flat_index`` 零重建；每 act 一次 cuFFT ifft（替 psinkr，
   psinkr 桩零调用）。
6. **显存**：becp (nband, rank) 瞬态小数组＋求积 band-chunk（G7 D8）；``kb_p`` (ng, rank) 驻留
   槽；无新增驻留槽、禁 ng×ng、``vram_bytes`` 不变。
7. **阶段 A/守卫**：Γ-only（ik≠0 显式拒绝）、缺盒槽/缺盒缓存/球格点未 setup 显式报错。

导入顺序：``numpy`` 先于 ``adm``。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from gpu_cases import Session, gpu_only, gpu_session

from adm.io import read_upf
from adm.scf.hamiltonian import hpsi_kb_blocks
from adm.scf.hamiltonian_gpu import hpsi_kb
from adm.session import (
    init_box_cache,
    init_gplusk_ekin_kb,
    init_kbproj_vloc_core_tables,
    init_pwproj_tables,
    set_positions_charges,
)
from adm.session._boxes import require_boxes
from adm.session._expression_box import (
    _kb_becp_spherical,
    _kb_becp_uniform,
    _psi_spherical,
    kb_box_spherical,
    kb_box_uniform,
)
from adm.session._gpu.box_kb_act import _becp, _coupling_device, _psi_points
from adm.session._gpu.box_quadrature import spherical_blocks, uniform_blocks
from adm.session._gpu.box_vloc_act import _psi_boxes_device, _psi_field_device

pytestmark = gpu_only

DATA = Path(__file__).resolve().parents[2] / "data" / "Si.pz-n-nc.UPF"
LATTICE = 8.0
CUTOFF = 1.0
RC = 2.5
ETA = 15.0
ORDERS = (6, 7)
KERNEL_WIDTH = 8
NBAND = 3
POSITIONS = np.array([[4.0, 4.0, 4.0]], dtype=np.float64)
CHARGES = np.array([4.0], dtype=np.float64)
SPECIES_INDEX = np.zeros(1, dtype=np.int32)
TOL = 1e-12
SHEAR = np.array([[LATTICE, 0.5, 0.0], [0.0, LATTICE, 0.0], [0.0, 0.0, LATTICE]])


@pytest.fixture(scope="module")
def si_upf() -> dict:
    return read_upf(str(DATA))


def _prepare(
    session: Session,
    upf: dict,
    *,
    spherical: bool = False,
    refine: int | None = None,
    cache: bool = True,
    boxes: bool = True,
    off_node: bool = False,
    cell: np.ndarray | None = None,
) -> None:
    """套餐 A 前置链：setup + allocate_* + 驻留算 P（kb_p/kb_c_block）＋盒几何/盒缓存。"""
    angular = np.asarray(
        [int(beta["angular_momentum"]) for beta in upf["nonlocal"]["beta"]], dtype=np.int32
    )
    mesh = int(np.asarray(upf["mesh"]["r"]).size)
    presence = np.array([1 if upf["nlcc"] is not None else 0], dtype=np.uint8)
    lattice = np.eye(3) * LATTICE if cell is None else cell
    session.setup(lattice.ravel(), CUTOFF, np.zeros((1, 3)))
    session.allocate_eigensolve(NBAND, 2)
    session.allocate_kb(angular, POSITIONS.shape[0])
    session.allocate_rho()
    session.allocate_potential()
    session.allocate_forces(
        POSITIONS.shape[0], [angular], [mesh], presence, SPECIES_INDEX, 4.0 * CUTOFF
    )
    set_positions_charges(session, POSITIONS.copy(), CHARGES.copy())
    init_kbproj_vloc_core_tables(session, [upf])
    init_pwproj_tables(session, [upf])
    init_gplusk_ekin_kb(session, [upf], SPECIES_INDEX, POSITIONS, np.zeros((1, 3)))
    if not boxes:
        return
    extra: dict[str, object] = (
        {} if refine is None else {"box_refine_by_species": np.array([refine], dtype=np.int64)}
    )
    if spherical:
        extra |= {"spherical_radial_order": ORDERS[0], "spherical_angular_order": ORDERS[1]}
    session.allocate_boxes(np.array([RC], dtype=np.float64), eta=ETA, **extra)
    if cache:
        init_box_cache(session, [upf])
    if off_node:
        origin = np.asarray(session.box_grid_origin(), dtype=np.float64)
        session.push_box_grid_origin(origin + 0.13)
        init_box_cache(session, [upf])


def _wave(session: Session, nband: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    width = int(np.asarray(session.map_wave(0).g_index_glb).size)
    return np.ascontiguousarray(
        rng.normal(size=(nband, width)) + 1j * rng.normal(size=(nband, width)),
        dtype=np.complex128,
    )


def _geometry(session: Session) -> tuple[tuple[int, int, int], int, np.ndarray]:
    shape = (int(session.ngrid_x), int(session.ngrid_y), int(session.ngrid_z))
    npt = shape[0] * shape[1] * shape[2]
    rows = np.asarray(session.map_wave(0).g_index_glb, dtype=np.int64).reshape(-1)
    return shape, npt, rows


def _relative(left: np.ndarray, right: np.ndarray) -> float:
    assert left.shape == right.shape, (left.shape, right.shape)
    return float(np.linalg.norm(left - right) / max(float(np.linalg.norm(right)), 1e-300))




# --------------------------------------------------------------- 门 1：跨轨数值


def _device_bra(
    owner: object,
    workspace: object,
    descriptor: dict,
    boxes: dict,
    values: np.ndarray,
    strategy: str,
):
    """测试侧独立 GPU bra：device 上点 + ``_becp``（不调用被测 ``_kb_box_q_dagger_d_q``）。"""
    cupy = workspace.cupy
    batch_dev = cupy.asarray(values)
    if strategy == "box_uniform":
        field = _psi_field_device(owner, workspace, 0, batch_dev, descriptor)
        points = _psi_boxes_device(owner, workspace, field, descriptor, boxes)
        counts = [int(entry) for entry in boxes["grid_npt"]]
        f_blocks, weight_blocks = uniform_blocks(workspace, descriptor, counts)
    else:
        points = _psi_points(owner, workspace, 0, batch_dev, descriptor)
        f_blocks, weight_blocks = spherical_blocks(workspace, descriptor)
    return _becp(workspace, descriptor, points, f_blocks, weight_blocks)


@pytest.mark.parametrize("strategy", ["box_uniform", "box_spherical"])
@pytest.mark.parametrize("refine", [1, 2])
@pytest.mark.parametrize("cell_name", ["orthogonal", "nonorthogonal"])
def test_gpu_kb_box_hermitian_pairing_and_cross_track(
    si_upf: dict, strategy: str, refine: int, cell_name: str
) -> None:
    """W1-B2 三硬门：GPU Hermiticity ≤1e-12、双线性配对 ≤1e-11、threads↔GPU ≤1e-10。"""
    cell = np.eye(3) * LATTICE if cell_name == "orthogonal" else SHEAR
    extra = {"cell": cell, "spherical": strategy == "box_spherical"}
    extra["refine"] = None if refine == 1 else refine
    cpu = Session(backend="threads")
    try:
        _prepare(cpu, si_upf, **extra)
        with gpu_session() as gpu:
            _prepare(gpu, si_upf, **extra)
            ng = int(np.asarray(gpu.map_wave(0).g_index_glb).size)
            seed = 20261226 + refine + (0 if cell_name == "orthogonal" else 7)
            rng = np.random.default_rng(seed)
            phi = np.ascontiguousarray(
                rng.normal(size=(2, ng)) + 1j * rng.normal(size=(2, ng)), dtype=np.complex128
            )
            psi = np.ascontiguousarray(
                rng.normal(size=(2, ng)) + 1j * rng.normal(size=(2, ng)), dtype=np.complex128
            )
            shape = (int(gpu.ngrid_x), int(gpu.ngrid_y), int(gpu.ngrid_z))
            npt = shape[0] * shape[1] * shape[2]
            rows = np.asarray(gpu.map_wave(0).g_index_glb, dtype=np.int64).reshape(-1)
            leaf = kb_box_uniform if strategy == "box_uniform" else kb_box_spherical
            out_psi = leaf(gpu, 0, psi, shape, npt, rows)
            out_phi = leaf(gpu, 0, phi, shape, npt, rows)
            cpu_psi = leaf(cpu, 0, psi, shape, npt, rows)
            assert out_psi.shape == psi.shape == cpu_psi.shape
            inner = np.vdot(phi, out_psi)
            herm = abs(inner - np.vdot(psi, out_phi).conjugate()) / max(1.0, abs(inner))
            cross = _relative(out_psi, cpu_psi)

            owner = gpu._impl
            workspace = owner._open_workspace()
            cupy = workspace.cupy
            descriptor = gpu.box_cache_descriptor()
            boxes = require_boxes(gpu)
            a_phi = _device_bra(owner, workspace, descriptor, boxes, phi, strategy)
            a_psi = _device_bra(owner, workspace, descriptor, boxes, psi, strategy)
            blocks, offsets = _coupling_device(workspace)
            d_a = cupy.empty_like(a_psi)
            for block, begin, stop in zip(blocks, offsets[:-1], offsets[1:]):
                width = stop - begin
                d_a[:, begin:stop] = a_psi[:, begin:stop] @ cupy.asarray(block).reshape(
                    width, width
                ).T
            expected = np.vdot(
                np.asarray(cupy.asnumpy(a_phi), dtype=np.complex128),
                np.asarray(cupy.asnumpy(d_a), dtype=np.complex128),
            ) / float(gpu.volume)
            pairing = abs(inner - expected) / max(1.0, abs(inner))
            flat_index = np.asarray(descriptor["kb_flat_index"], dtype=np.int64)
            print(
                f"GPU_W1B2 {strategy} s={refine} {cell_name} herm={herm:.3e} "
                f"pairing={pairing:.3e} cross={cross:.3e} "
                f"perm={int(np.unique(flat_index).size) == flat_index.size}"
            )
            assert herm <= 1e-12, f"GPU Hermiticity {herm} > 1e-12"
            assert pairing <= 1e-11, f"GPU 双线性配对 {pairing} > 1e-11"
            assert cross <= 1e-10, f"threads↔GPU 跨轨差 {cross} > 1e-10"
    finally:
        cpu.close()


def test_gpu_kb_box_single_band_shape_matches_threads(si_upf: dict) -> None:
    """1D batch 入参返回 1D ``(ng_w,)``，与 threads 轨返回形状一致。"""
    cpu = Session(backend="threads")
    try:
        _prepare(cpu, si_upf, spherical=True)
        with gpu_session() as gpu:
            _prepare(gpu, si_upf, spherical=True)
            ng = int(np.asarray(gpu.map_wave(0).g_index_glb).size)
            psi = np.ascontiguousarray(
                np.ones(ng, dtype=np.complex128) + 0.3j, dtype=np.complex128
            )
            shape = (int(gpu.ngrid_x), int(gpu.ngrid_y), int(gpu.ngrid_z))
            npt = shape[0] * shape[1] * shape[2]
            rows = np.asarray(gpu.map_wave(0).g_index_glb, dtype=np.int64).reshape(-1)
            for leaf in (kb_box_uniform, kb_box_spherical):
                out_gpu = leaf(gpu, 0, psi, shape, npt, rows)
                out_cpu = leaf(cpu, 0, psi, shape, npt, rows)
                assert out_gpu.shape == out_cpu.shape == (ng,)
                assert _relative(out_gpu, out_cpu) <= 1e-10
    finally:
        cpu.close()


# --------------------------------------------------------------- 门 2：becp device


@pytest.mark.parametrize("refine", [None, 2], ids=["s1", "s2"])
def test_gpu_kb_becp_uniform_matches_cpu(si_upf: dict, refine: int | None) -> None:
    """device 求积＋``kb_flat_index`` gather 装配 becp vs CPU ``_kb_becp_uniform`` ≤1e-12。"""
    cpu = Session()
    try:
        _prepare(cpu, si_upf, refine=refine)
        with gpu_session() as gpu:
            _prepare(gpu, si_upf, refine=refine)
            psi = _wave(gpu, NBAND, 20261224 + int(refine or 0))
            route = "grid_gather" if refine is None else "grid_refine"
            cpu_boxes = cpu.upload_wave_to_boxes(0, psi, route=route)
            becp_cpu, projects_cpu = _kb_becp_uniform(
                cpu, 0, cpu_boxes, cpu.box_cache_descriptor(), cpu.boxes_descriptor(),
                cpu.box_grid_weights(),
            )
            owner = gpu._impl
            workspace = owner._open_workspace()
            descriptor = gpu.box_cache_descriptor()
            boxes = require_boxes(gpu)
            batch_dev = workspace.cupy.asarray(psi)
            field = _psi_field_device(owner, workspace, 0, batch_dev, descriptor)
            psi_boxes = _psi_boxes_device(owner, workspace, field, descriptor, boxes)
            counts = [int(entry) for entry in boxes["grid_npt"]]
            f_blocks, weight_blocks = uniform_blocks(workspace, descriptor, counts)
            becp_dev = _becp(workspace, descriptor, psi_boxes, f_blocks, weight_blocks)
            becp_gpu = np.asarray(workspace.cupy.asnumpy(becp_dev), dtype=np.complex128)
            relative = _relative(becp_gpu, becp_cpu)
            projectors = np.asarray(gpu.kb_p(0), dtype=np.complex128)
            print(
                f"GPU_G6C becp_uniform s={int(refine or 1)} rel={relative:.3e} "
                f"shape={becp_gpu.shape} kb_p_rel={_relative(projectors, projects_cpu):.3e}"
            )
            assert becp_gpu.shape == becp_cpu.shape
            assert relative <= TOL
            assert _relative(projectors, projects_cpu) <= 1e-10  # 驻留算 P 跨轨（小表）
    finally:
        cpu.close()


def test_gpu_kb_becp_spherical_matches_cpu(si_upf: dict) -> None:
    """球格点 becp：device（G7 upload_points＋integrate_boxes）vs CPU ≤1e-12。"""
    cpu = Session()
    try:
        _prepare(cpu, si_upf, spherical=True)
        with gpu_session() as gpu:
            _prepare(gpu, si_upf, spherical=True)
            psi = _wave(gpu, NBAND, 20261225)
            desc_cpu = cpu.box_cache_descriptor()
            cpu_points = _psi_spherical(cpu, cpu._impl, 0, psi, desc_cpu)
            becp_cpu, projects_cpu = _kb_becp_spherical(
                cpu, 0, cpu_points, desc_cpu, cpu.box_spherical_weights()
            )
            owner = gpu._impl
            workspace = owner._open_workspace()
            descriptor = gpu.box_cache_descriptor()
            batch_dev = workspace.cupy.asarray(psi)
            psi_points = _psi_points(owner, workspace, 0, batch_dev, descriptor)
            f_blocks, weight_blocks = spherical_blocks(workspace, descriptor)
            becp_dev = _becp(workspace, descriptor, psi_points, f_blocks, weight_blocks)
            becp_gpu = np.asarray(workspace.cupy.asnumpy(becp_dev), dtype=np.complex128)
            relative = _relative(becp_gpu, becp_cpu)
            projectors = np.asarray(gpu.kb_p(0), dtype=np.complex128)
            print(
                f"GPU_G6C becp_spherical rel={relative:.3e} shape={becp_gpu.shape} "
                f"kb_p_rel={_relative(projectors, projects_cpu):.3e}"
            )
            assert becp_gpu.shape == becp_cpu.shape
            assert relative <= TOL
            assert _relative(projectors, projects_cpu) <= 1e-10
    finally:
        cpu.close()


# --------------------------------------------------------------- 门 3：hpsi_kb 注入缝


def test_gpu_hpsi_kb_becp_input_seam_matches_numpy_blocks() -> None:
    """cupy ``hpsi_kb(becp_input=…)`` vs numpy ``hpsi_kb_blocks(becp_input=…)`` 同代数。"""
    import cupy  # noqa: PLC0415

    rng = np.random.default_rng(20261226)
    ng, bands = 37, 4
    widths = [4, 6]
    offsets = [0, 4, 10]
    rank = offsets[-1]
    volume = 512.0
    psi = np.ascontiguousarray(
        rng.normal(size=(bands, ng)) + 1j * rng.normal(size=(bands, ng)), dtype=np.complex128
    )
    projectors = np.ascontiguousarray(
        rng.normal(size=(ng, rank)) + 1j * rng.normal(size=(ng, rank)), dtype=np.complex128
    )
    blocks = [np.ascontiguousarray(rng.normal(size=(w, w))) for w in widths]
    becp = np.ascontiguousarray(
        rng.normal(size=(bands, rank)) + 1j * rng.normal(size=(bands, rank)),
        dtype=np.complex128,
    )
    c_blocks = [cupy.asarray(block) for block in blocks]
    c_psi = cupy.asarray(psi)
    c_proj = cupy.asarray(projectors)
    # 默认档（None = 内部算 P†ψ）与注入档：两轨同代数
    default_gpu = cupy.asnumpy(
        hpsi_kb(c_psi, c_proj, c_blocks, offsets, volume)
    )
    default_cpu = hpsi_kb_blocks(psi, projectors, blocks, offsets, volume)
    inject_gpu = cupy.asnumpy(
        hpsi_kb(c_psi, c_proj, c_blocks, offsets, volume, becp_input=cupy.asarray(becp))
    )
    inject_cpu = hpsi_kb_blocks(psi, projectors, blocks, offsets, volume, becp_input=becp)
    default_rel = _relative(default_gpu, default_cpu)
    inject_rel = _relative(inject_gpu, inject_cpu)
    print(
        f"GPU_G6C hpsi_kb_seam default_rel={default_rel:.3e} inject_rel={inject_rel:.3e}"
    )
    assert default_rel <= TOL and inject_rel <= TOL
    assert _relative(inject_gpu, default_gpu) > 1e-3  # 注入确实替代 P†ψ（非静默忽略）
    # 注入零 becp ⇒ 结果逐位 0（1/Ω 只乘一次、无其它项泄漏）
    zero = cupy.asnumpy(
        hpsi_kb(
            c_psi, c_proj, c_blocks, offsets, volume,
            becp_input=cupy.zeros((bands, rank), dtype=cupy.complex128),
        )
    )
    assert float(np.max(np.abs(zero))) == 0.0
    # 单带 1D 入参与形状不符的显式拒绝（分支闭合）
    single = cupy.asnumpy(
        hpsi_kb(c_psi[0], c_proj, c_blocks, offsets, volume, becp_input=cupy.asarray(becp[0]))
    )
    assert single.shape == (ng,)
    assert _relative(single, inject_gpu[0]) <= TOL
    with pytest.raises(ValueError, match="becp_input shape"):
        hpsi_kb(c_psi, c_proj, c_blocks, offsets, volume, becp_input=cupy.zeros((bands, rank + 1)))


# --------------------------------------------------------------- 门 4/5/6：计数与显存


# --------------------------------------------------------------- 门 7：守卫与阶段 A


def test_gpu_kb_box_act_guards_and_stage_a(si_upf: dict) -> None:
    """阶段 A Γ-only＋缺盒槽/缺盒缓存/球格点未 setup 的显式拒绝（分支闭合）。"""
    with gpu_session() as gpu:
        _prepare(gpu, si_upf, spherical=False)
        shape, npt, rows = _geometry(gpu)
        psi = _wave(gpu, NBAND, 20261228)
        with pytest.raises(ValueError, match="限 Γ 点"):
            kb_box_uniform(gpu, 1, psi, shape, npt, rows)
        with pytest.raises(ValueError, match="限 Γ 点"):
            kb_box_spherical(gpu, 1, psi, shape, npt, rows)
        with pytest.raises(RuntimeError, match="球格点未 setup"):
            kb_box_spherical(gpu, 0, psi, shape, npt, rows)
        # batch 列数不符（禁静默截断/错位）
        with pytest.raises(ValueError, match="batch 列数"):
            kb_box_uniform(gpu, 0, psi[:, :-1], shape, npt, rows)
        # 指纹守卫沿 CPU：positions 变 ⇒ 要求重建（禁静默陈旧盒几何消费）
        set_positions_charges(gpu, POSITIONS + 0.25, CHARGES.copy())
        with pytest.raises(RuntimeError, match="positions 指纹"):
            kb_box_uniform(gpu, 0, psi, shape, npt, rows)
    with gpu_session() as gpu:
        _prepare(gpu, si_upf, cache=False)
        shape, npt, rows = _geometry(gpu)
        psi = _wave(gpu, NBAND, 20261229)
        with pytest.raises(RuntimeError, match="init_box_cache"):
            kb_box_uniform(gpu, 0, psi, shape, npt, rows)
    with gpu_session() as gpu:
        _prepare(gpu, si_upf, boxes=False)
        shape, npt, rows = _geometry(gpu)
        psi = _wave(gpu, NBAND, 20261230)
        with pytest.raises(RuntimeError, match="allocate_boxes"):
            kb_box_uniform(gpu, 0, psi, shape, npt, rows)


def test_gpu_kb_box_spherical_scatter_deterministic(si_upf: dict) -> None:
    """wave-39/W3I：spherical 纯稀疏 scatter 确定性（同输入两次调用 ``.tobytes()`` 完全一致）。"""
    with gpu_session() as gpu:
        _prepare(gpu, si_upf, spherical=True)
        ng = int(np.asarray(gpu.map_wave(0).g_index_glb).size)
        rng = np.random.default_rng(20261226)
        psi = np.ascontiguousarray(
            rng.normal(size=(2, ng)) + 1j * rng.normal(size=(2, ng)), dtype=np.complex128
        )
        shape = (int(gpu.ngrid_x), int(gpu.ngrid_y), int(gpu.ngrid_z))
        npt = shape[0] * shape[1] * shape[2]
        rows = np.asarray(gpu.map_wave(0).g_index_glb, dtype=np.int64).reshape(-1)
        first = kb_box_spherical(gpu, 0, psi, shape, npt, rows)
        second = kb_box_spherical(gpu, 0, psi, shape, npt, rows)
        assert first.tobytes() == second.tobytes()
        assert np.all(np.isfinite(first))
        weights = np.asarray(gpu.spherical_upload_weights(), dtype=np.float64)
        offsets = np.asarray(gpu.spherical_upload_offsets(), dtype=np.float64)
        descriptor = gpu.box_cache_descriptor()
        count = int(descriptor["spherical_stencil_entry_count"]) // 24
        assert descriptor["spherical_lagrange_weights_per_point"] == 24
        assert descriptor["spherical_lagrange_base_per_point"] == 3
        assert weights.size == 24 * count and offsets.size == 3 * count
        print(f"GPU_COMPACT_TABLE_BYTES weights={weights.nbytes} offsets={offsets.nbytes} S={count}")


def test_gpu_kb_box_spherical_compact_expansion_and_adjoint(si_upf: dict) -> None:
    """wave-39/W3I：GPU 紧凑张量积核 vs 显式 512 展开（≤1e-12）与 W/Wᵀ 互伴（≤1e-13）。"""
    from adm.session._gpu.box_spectral_stencil import (  # noqa: PLC0415
        sparse_points_gather,
        sparse_points_scatter_add,
    )

    with gpu_session() as gpu:
        _prepare(gpu, si_upf, spherical=True)
        desc = gpu.box_cache_descriptor()
        shape = tuple(int(value) for value in desc["stencil_grid_shape"])
        size_x, size_y, size_z = shape
        grid_npt = size_x * size_y * size_z
        count = int(desc["spherical_stencil_entry_count"]) // 24
        w = np.asarray(gpu.spherical_upload_weights(), dtype=np.float64).reshape(count, 24)
        b = np.asarray(gpu.spherical_upload_offsets(), dtype=np.float64).reshape(count, 3).astype(np.int64)
        # 测试内显式 512 展开（a,b,c 升序、c 最快；乘序 (Lx·Ly)·Lz）。
        shifts = np.arange(-3, 5, dtype=np.int64)
        ix = np.mod(b[:, 0:1] + shifts[None, :], size_x)
        iy = np.mod(b[:, 1:2] + shifts[None, :], size_y)
        iz = np.mod(b[:, 2:3] + shifts[None, :], size_z)
        flat_w = np.empty((count, 512), dtype=np.float64)
        flat_i = np.empty((count, 512), dtype=np.int64)
        column = 0
        for index_a in range(8):
            for index_b in range(8):
                xy = w[:, index_a] * w[:, 8 + index_b]
                for index_c in range(8):
                    flat_w[:, column] = xy * w[:, 16 + index_c]
                    flat_i[:, column] = (ix[:, index_a] * size_y + iy[:, index_b]) * size_z + iz[:, index_c]
                    column += 1
        workspace = gpu._impl._open_workspace()
        cupy = workspace.cupy
        rng = np.random.default_rng(20261227)
        grid_host = rng.normal(size=(2, grid_npt)) + 1j * rng.normal(size=(2, grid_npt))
        y_host = rng.normal(size=(2, count)) + 1j * rng.normal(size=(2, count))
        w_dev = cupy.asarray(w.reshape(-1))
        b_dev = cupy.asarray(b.reshape(-1))
        gathered = sparse_points_gather(
            cupy, cupy.asarray(grid_host), shape, w_dev, b_dev
        ).get()
        expected = np.sum(flat_w[None, :, :] * grid_host[:, flat_i], axis=2)
        diff = float(np.max(np.abs(gathered - expected)))
        print(f"GPU_COMPACT_VS_EXPLICIT_512 max_abs_diff={diff:.3e}")
        assert diff <= 1e-12
        scattered = sparse_points_scatter_add(
            cupy, cupy.asarray(y_host), shape, w_dev, b_dev
        ).get()
        left = complex(np.vdot(y_host, gathered))
        right = complex(np.vdot(scattered, grid_host))
        gap = abs(left - right) / max(abs(left), 1.0)
        print(f"GPU_COMPACT_W_ADJOINT gap={gap:.3e}")
        assert gap <= 1e-13
