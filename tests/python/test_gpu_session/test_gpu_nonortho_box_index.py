"""wave-39/W6-5：非正交 fcc 晶胞 GPU 盒节点索引硬门（ADR-0085 D4 / 机制 G）。

统一消费与 C++ ``box_grid_index`` 同式的分数坐标映射（host 一次构建 + device 驻留缓存），
禁逐轴 ``np.diag(lattice)`` 对角算术。覆盖：
1. 节点对齐必走 ``stencil_grid_node_aligned=True``，GPU 索引与 C++ 驻留表逐位相等、缓存身份不变；
2. ``upload_wave_to_boxes`` ``grid_gather`` 与 threads 同输入逐点差 ≤1e-12（对角旧式误差对照）；
3. 同冻结 canonical 态下 GPU 与 threads 的 ``box_uniform`` 能量分项跨轨差 ≤1e-10，
   相对 canonical 的非局域/局域偏差 ≤ 实测上限。

纯 Python session 测试，顶层不引入 ``fastmcp``；``abk-py`` 无 cupy 时整体 skip。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from gpu_cases import gpu_only, gpu_session

from adm.io import read_upf
from adm.scf.davidson import (
    DEFAULT_ENERGY_TOLERANCE,
    DEFAULT_EXPANSION_FACTOR,
    DEFAULT_MAX_ITERATIONS,
    DEFAULT_RESIDUAL_TOLERANCE,
)
from adm.scf.ewald import calc_ewald_energy
from adm.session import (
    Session,
    accumulate_rho,
    calc_energy,
    calc_occupation,
    calc_vh_vloc_vxc,
    init_box_cache,
    init_gplusk_ekin_kb,
    init_kbproj_vloc_core_tables,
    init_pwproj_tables,
    init_rho_from_atomic,
    init_vloc_lr_g,
    init_wfc,
    set_positions_charges,
    upload_wave_to_boxes,
)
from adm.session._gpu.box_node_index import node_index_map

pytestmark = gpu_only

DATA = Path(__file__).resolve().parents[2] / "data" / "Si.pz-n-nc.UPF"
A_BOHR = 10.263076  # fcc Si：5.43 Å → Bohr；原胞 diag(lattice) 全为 0
CELL = (A_BOHR / 2.0) * np.array(
    [[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]], dtype=np.float64
)
POSITIONS = np.array(
    [[0.0, 0.0, 0.0], [A_BOHR / 4.0, A_BOHR / 4.0, A_BOHR / 4.0]], dtype=np.float64
)
CHARGES = np.array([4.0, 4.0], dtype=np.float64)
SPECIES_INDEX = np.zeros(2, dtype=np.int32)
CUTOFF = 8.0
RC = 2.5
ETA = 15.0
ORDERS = (6, 7)
NBAND = 8
KWEIGHTS = np.array([1.0], dtype=np.float64)
EWALD = calc_ewald_energy(CELL, POSITIONS, CHARGES, 4.0 * CUTOFF)


@pytest.fixture(scope="module")
def si_upf() -> dict:
    return read_upf(str(DATA))


def _prepare(backend: str, upf: dict) -> Session:
    return _prepare_into(Session(backend=backend), upf)


def _prepare_into(sp: Session, upf: dict) -> Session:
    angular = np.asarray(
        [int(beta["angular_momentum"]) for beta in upf["nonlocal"]["beta"]], dtype=np.int32
    )
    nmesh = int(np.asarray(upf["mesh"]["r"]).size)
    sp.setup(CELL.ravel(), CUTOFF, np.zeros((1, 3)))
    sp.allocate_eigensolve(NBAND, 2)
    sp.allocate_kb(angular, 2)
    sp.allocate_rho()
    sp.allocate_potential()
    sp.allocate_forces(
        2, [angular], [nmesh], np.zeros(1, dtype=np.uint8), SPECIES_INDEX, 4.0 * CUTOFF
    )
    set_positions_charges(sp, POSITIONS.copy(), CHARGES.copy())
    init_pwproj_tables(sp, [upf])
    init_kbproj_vloc_core_tables(sp, [upf])
    init_gplusk_ekin_kb(sp, [upf], SPECIES_INDEX, POSITIONS, np.zeros((1, 3)))
    init_rho_from_atomic(sp, [upf], SPECIES_INDEX, POSITIONS)
    rho_in = np.asarray(sp.rho_grid(), dtype=np.float64).copy()
    sp.allocate_boxes(
        np.array([RC]), eta=ETA,
        spherical_radial_order=ORDERS[0], spherical_angular_order=ORDERS[1],
    )
    init_box_cache(sp, [upf])
    calc_vh_vloc_vxc(sp, rho_in, [upf], SPECIES_INDEX, POSITIONS)
    sp.potential_grid()
    init_vloc_lr_g(sp, "mask")
    return sp


def _occupation(sp: Session) -> tuple[np.ndarray, float, int]:
    sp.eigensolve(
        0, NBAND, DEFAULT_ENERGY_TOLERANCE, DEFAULT_MAX_ITERATIONS,
        DEFAULT_EXPANSION_FACTOR, int(sp.wave_count(0)),
        residual_tolerance=DEFAULT_RESIDUAL_TOLERANCE,
        strategy="canonical", kb_strategy="box_uniform",
    )
    evals = np.asarray(sp.evals(0), dtype=np.float64).reshape(-1)
    occ, counts, _fermi, entropy = calc_occupation(
        sp, KWEIGHTS, float(sum(CHARGES)), 0.0, [evals]
    )
    return occ[0], float(entropy), int(counts[0])


def _energy(sp: Session, occ: np.ndarray, entropy: float, nband: int, strategy: str) -> dict:
    return calc_energy(
        sp, [occ], KWEIGHTS, EWALD, entropy, 0.0, number_of_bands=[nband],
        strategy=strategy, kb_strategy="box_uniform",
    )


def _legacy_diag_index(session: Session, refine: int) -> np.ndarray:
    """诊断对照：旧式逐轴对角步长索引（fcc 原胞 diag=0，加 epsilon 防除零）。"""
    origin = np.asarray(session.box_grid_origin(), dtype=np.float64).reshape(-1, 3)
    spacing = np.asarray(session.box_grid_spacing(), dtype=np.float64).reshape(-1, 3)
    counts = np.asarray(session.box_grid_shape(), dtype=np.int64)
    mesh = np.array([session.ngrid_x, session.ngrid_y, session.ngrid_z], dtype=np.int64)
    step = np.where(np.diag(CELL) != 0.0, np.diag(CELL), 1e-12) / mesh
    chunks = []
    for box, shape in enumerate(counts):
        axes = []
        for axis in range(3):
            coords = origin[box, axis] + np.arange(int(shape[axis])) * spacing[box, axis]
            axes.append(np.rint(coords * refine / step[axis]).astype(np.int64) % (refine * mesh[axis]))
        gx, gy, gz = np.meshgrid(axes[0], axes[1], axes[2], indexing="ij")
        chunks.append(((gx * refine * mesh[1] + gy) * refine * mesh[2] + gz).reshape(-1))
    return np.concatenate(chunks)


def _frozen_state(cpu: Session, gpu: Session, upf: dict) -> tuple[np.ndarray, float, int]:
    """threads 侧 canonical 本征解→占据→密度→势，冻结态同步到 GPU（同 wfc/rho/势）。"""
    occ, entropy, nband = _occupation(cpu)
    acc = accumulate_rho(cpu, [occ], KWEIGHTS)
    rho = np.asarray(acc, dtype=np.float64).copy()
    cpu.push_rho_grid(rho)
    calc_vh_vloc_vxc(cpu, rho, [upf], SPECIES_INDEX, POSITIONS)
    cpu.potential_grid()
    init_vloc_lr_g(cpu, "mask")
    gpu.push_wfc(0, np.asarray(cpu.wfc(0), dtype=np.complex128).copy())
    gpu.push_rho_grid(rho)
    calc_vh_vloc_vxc(gpu, rho, [upf], SPECIES_INDEX, POSITIONS)
    gpu.potential_grid()
    init_vloc_lr_g(gpu, "mask")
    return occ, float(entropy), int(nband)


def test_node_index_matches_cpp_and_resident_cache(si_upf: dict) -> None:
    """节点对齐分支 + C++ 索引逐位相等 + 缓存身份/零 act 期 H2D。"""
    cpu = _prepare("threads", si_upf)
    try:
        with gpu_session() as gpu:
            _prepare_into(gpu, si_upf)
            desc_cpu = cpu.box_cache_descriptor()
            desc_gpu = gpu.box_cache_descriptor()
            assert desc_cpu["stencil_grid_node_aligned"] is True
            assert desc_gpu["stencil_grid_node_aligned"] is True
            mesh = (gpu.ngrid_x, gpu.ngrid_y, gpu.ngrid_z)
            workspace = gpu._impl._open_workspace()
            idx1 = node_index_map(workspace, 1, mesh, CELL, desc_gpu)
            idx2 = node_index_map(workspace, 1, mesh, CELL, desc_gpu)
            assert idx1 is idx2
            assert workspace._data["_box_node_index_map"] is idx1
            cpp_index = np.asarray(cpu._impl._context.box_grid_index(), dtype=np.int64).reshape(-1)
            gpu_index = np.asarray(idx1.get(), dtype=np.int64).reshape(-1)
            assert gpu_index.shape == cpp_index.shape
            assert int(np.max(np.abs(gpu_index - cpp_index))) == 0
            # 计数 cupy.asarray 的 H2D 调用，第二次调用不得增长
            import cupy
            orig = cupy.asarray
            calls = []
            cupy.asarray = lambda obj, *a, **k: (calls.append(1), orig(obj, *a, **k))[1]
            try:
                idx3 = node_index_map(workspace, 1, mesh, CELL, desc_gpu)
            finally:
                cupy.asarray = orig
            assert idx3 is idx1 and not calls
            print(f"GPU_NONORTHO_IDX npt={gpu_index.size} cpp_diff=0 h2d_repeat={len(calls)}")
    finally:
        cpu.close()


def test_grid_gather_matches_threads(si_upf: dict) -> None:
    """``grid_gather`` 跨轨逐点差 ≤1e-12（并对角旧式误差作诊断打印）。"""
    cpu = _prepare("threads", si_upf)
    try:
        with gpu_session() as gpu:
            _prepare_into(gpu, si_upf)
            ng = int(np.asarray(cpu.map_wave(0).g_index_glb).size)
            rng = np.random.default_rng(20261227)
            batch = np.ascontiguousarray(
                rng.normal(size=(2, ng)) + 1j * rng.normal(size=(2, ng)), dtype=np.complex128
            )
            cpu_vals = upload_wave_to_boxes(cpu, 0, batch, route="grid_gather")
            gpu_vals = gpu.upload_wave_to_boxes(0, batch, route="grid_gather")
            diff = float(np.max(np.abs(gpu_vals - cpu_vals)))
            grid = np.zeros((2, cpu.ngrid_x * cpu.ngrid_y * cpu.ngrid_z), dtype=np.complex128)
            rows = np.asarray(cpu.map_wave(0).g_index_glb, dtype=np.int64).reshape(-1)
            grid[:, rows] = batch
            legacy_vals = grid[:, _legacy_diag_index(cpu, 1)]
            legacy_diff = float(np.max(np.abs(legacy_vals - cpu_vals)))
            print(f"GPU_NONORTHO_GATHER cross_track={diff:.3e} legacy_diag={legacy_diff:.3e}")
            assert diff <= 1e-12
            assert legacy_diff > 1e-2
    finally:
        cpu.close()


def test_box_uniform_energy_cross_track_frozen_state(si_upf: dict) -> None:
    """冻结态 GPU/threads 能量分项 ≤1e-10；box_uniform Δnl/Δvloc 达精度硬门。"""
    cpu = _prepare("threads", si_upf)
    try:
        with gpu_session() as gpu:
            _prepare_into(gpu, si_upf)
            desc_gpu = gpu.box_cache_descriptor()
            occ, entropy, nband = _frozen_state(cpu, gpu, si_upf)
            wfc_before = np.asarray(cpu.wfc(0), dtype=np.complex128).copy()
            rho_before = np.asarray(cpu.rho_grid(), dtype=np.float64).copy()
            cpu_can = _energy(cpu, occ, entropy, nband, "canonical")
            cpu_box = _energy(cpu, occ, entropy, nband, "box")
            gpu_can = _energy(gpu, occ, entropy, nband, "canonical")
            gpu_box = _energy(gpu, occ, entropy, nband, "box")
            for key in ("energy", "vloc", "nonlocal"):
                assert abs(gpu_box[key] - cpu_box[key]) <= 1e-10
                assert abs(gpu_can[key] - cpu_can[key]) <= 1e-10
            dnl_gpu = gpu_box["nonlocal"] - gpu_can["nonlocal"]
            dvloc_gpu = gpu_box["vloc"] - gpu_can["vloc"]
            dnl_cpu = cpu_box["nonlocal"] - cpu_can["nonlocal"]
            dvloc_cpu = cpu_box["vloc"] - cpu_can["vloc"]
            print(
                f"GPU_NONORTHO_ENERGY dnl_gpu={dnl_gpu:.3e} dnl_cpu={dnl_cpu:.3e} "
                f"dvloc_gpu={dvloc_gpu:.3e} dvloc_cpu={dvloc_cpu:.3e}"
            )
            assert abs(dnl_gpu) <= 5e-5
            assert abs(dvloc_gpu) <= 1e-5
            assert abs(dnl_gpu - dnl_cpu) <= 1e-10
            assert abs(dvloc_gpu - dvloc_cpu) <= 1e-10
            assert np.array_equal(cpu.wfc(0), wfc_before)
            assert np.array_equal(cpu.rho_grid(), rho_before)
            ws = gpu._impl._open_workspace()
            assert ws._data["_box_node_index_map"] is node_index_map(
                ws, 1, (gpu.ngrid_x, gpu.ngrid_y, gpu.ngrid_z), CELL, desc_gpu
            )
    finally:
        cpu.close()
