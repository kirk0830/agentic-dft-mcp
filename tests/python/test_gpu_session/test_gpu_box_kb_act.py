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
    init_box_fft,
    init_box_spectral,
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
from adm.session._gpu.accessors import ViewAccessors
from adm.session._gpu.box_kb_act import _becp, _psi_points
from adm.session._gpu.box_quadrature import spherical_blocks, uniform_blocks
from adm.session._gpu.box_vloc_act import _psi_boxes_device, _psi_field_device
from adm.session._gpu.workspace import GpuWorkspace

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
) -> None:
    """套餐 A 前置链：setup + allocate_* + 驻留算 P（kb_p/kb_c_block）＋盒几何/盒缓存。"""
    angular = np.asarray(
        [int(beta["angular_momentum"]) for beta in upf["nonlocal"]["beta"]], dtype=np.int32
    )
    mesh = int(np.asarray(upf["mesh"]["r"]).size)
    presence = np.array([1 if upf["nlcc"] is not None else 0], dtype=np.uint8)
    session.setup((np.eye(3) * LATTICE).ravel(), CUTOFF, np.zeros((1, 3)))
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


def _max_diff(left: np.ndarray, right: np.ndarray) -> float:
    assert left.shape == right.shape, (left.shape, right.shape)
    return float(np.max(np.abs(left - right))) if left.size else 0.0


# --------------------------------------------------------------- 门 1：跨轨数值


def _kb_box_uniform_tracks(upf: dict, refine: int | None = None):
    """CPU threads 与 GPU 轨同 setup 链各跑一次 ``kb_box_uniform``（跨轨数值门复用 helper）。"""
    cpu = Session()
    try:
        _prepare(cpu, upf, refine=refine)
        with gpu_session() as gpu:
            _prepare(gpu, upf, refine=refine)
            shape, npt, rows = _geometry(gpu)
            psi = _wave(gpu, NBAND, 20261222 + int(refine or 0))
            got_gpu = kb_box_uniform(gpu, 0, psi, shape, npt, rows)
            got_cpu = kb_box_uniform(cpu, 0, psi, shape, npt, rows)
            return got_gpu, got_cpu, psi
    finally:
        cpu.close()


def compare_kb_box_uniform_tracks(upf: dict, refine: int | None = None) -> float:
    """跨轨 ``kb_box_uniform`` 相对差（``test_box_strategies.py`` 的 G6c 真 GPU 数值门复用）。"""
    got_gpu, got_cpu, _psi = _kb_box_uniform_tracks(upf, refine=refine)
    return _relative(got_gpu, got_cpu)


@pytest.mark.parametrize("refine", [None, 2], ids=["s1", "s2"])
def test_gpu_kb_box_uniform_matches_cpu(si_upf: dict, refine: int | None) -> None:
    """GPU kb box_uniform act（device 全链、叶子返 host）vs CPU threads ≤1e-12＋实测地板。"""
    got_gpu, got_cpu, psi = _kb_box_uniform_tracks(si_upf, refine=refine)
    relative = _relative(got_gpu, got_cpu)
    absolute = _max_diff(got_gpu, got_cpu)
    print(f"GPU_G6C uniform s={int(refine or 1)} rel={relative:.3e} abs={absolute:.3e}")
    assert got_gpu.shape == psi.shape and np.all(np.isfinite(got_gpu))
    assert relative <= TOL  # 跨轨实测地板（cuFFT 舍入＋求积纯代数）


def test_gpu_kb_box_uniform_single_band_squeeze(si_upf: dict) -> None:
    """单带 1D 入参 squeeze 回 ``(ng,)`` 且与批量第 0 行一致（叶子返 host 同形）。"""
    with gpu_session() as gpu:
        _prepare(gpu, si_upf)
        shape, npt, rows = _geometry(gpu)
        psi = _wave(gpu, NBAND, 20261222)
        batched = kb_box_uniform(gpu, 0, psi, shape, npt, rows)
        single = kb_box_uniform(gpu, 0, psi[0], shape, npt, rows)
        assert single.shape == psi.shape[1:]
        assert _relative(single, batched[0]) <= TOL


def test_gpu_kb_box_uniform_off_node_spline_matches_cpu(si_upf: dict) -> None:
    """非节点对齐（G4 Hermite 上盒 stencil 路线）：GPU vs CPU ≤1e-12。"""
    cpu = Session()
    try:
        _prepare(cpu, si_upf, off_node=True)
        with gpu_session() as gpu:
            _prepare(gpu, si_upf, off_node=True)
            assert gpu.box_cache_descriptor()["stencil_grid_node_aligned"] is False
            shape, npt, rows = _geometry(gpu)
            psi = _wave(gpu, NBAND, 20261230)
            got_gpu = kb_box_uniform(gpu, 0, psi, shape, npt, rows)
            got_cpu = kb_box_uniform(cpu, 0, psi, shape, npt, rows)
            relative = _relative(got_gpu, got_cpu)
            print(f"GPU_G6C uniform_off_node rel={relative:.3e}")
            assert np.all(np.isfinite(got_gpu)) and relative <= TOL
    finally:
        cpu.close()


@pytest.mark.parametrize("refine", [None, 2], ids=["s1", "s2"])
def test_gpu_kb_box_spherical_matches_cpu(si_upf: dict, refine: int | None) -> None:
    """GPU kb box_spherical act（G7 upload_points＋integrate_boxes）vs CPU threads ≤1e-12。"""
    cpu = Session()
    try:
        _prepare(cpu, si_upf, spherical=True, refine=refine)
        with gpu_session() as gpu:
            _prepare(gpu, si_upf, spherical=True, refine=refine)
            shape, npt, rows = _geometry(gpu)
            psi = _wave(gpu, NBAND, 20261223 + int(refine or 0))
            got_gpu = kb_box_spherical(gpu, 0, psi, shape, npt, rows)
            got_cpu = kb_box_spherical(cpu, 0, psi, shape, npt, rows)
            relative = _relative(got_gpu, got_cpu)
            absolute = _max_diff(got_gpu, got_cpu)
            print(
                f"GPU_G6C spherical s={int(refine or 1)} rel={relative:.3e} abs={absolute:.3e}"
            )
            assert got_gpu.shape == psi.shape and np.all(np.isfinite(got_gpu))
            assert relative <= TOL
    finally:
        cpu.close()


def test_gpu_kb_box_compose_hpsi_matches_cpu(si_upf: dict) -> None:
    """compose 合同不动：kb box_uniform 表达式 hpsi（kinetic canonical＋kb box）GPU vs CPU。"""
    cpu = Session()
    try:
        _prepare(cpu, si_upf)
        shape, npt, rows = _geometry(cpu)
        psi = _wave(cpu, NBAND, 20261231)
        for name in ("vxc", "vh", "vloc", "kb"):
            cpu.edit_operator_expression("remove", name=name)
        cpu.edit_operator_expression("add", name="kb_box", kind="kb", strategy="box_uniform")
        cpu_out = np.zeros_like(psi)
        cpu.hpsi(0, psi, cpu_out)
        cpu.edit_operator_expression("reset")
        with gpu_session() as gpu:
            _prepare(gpu, si_upf)
            for name in ("vxc", "vh", "vloc", "kb"):
                gpu.edit_operator_expression("remove", name=name)
            gpu.edit_operator_expression("add", name="kb_box", kind="kb", strategy="box_uniform")
            assert gpu.box_cache_descriptor()["kb_flat_index"] is not None
            gpu_out = np.zeros_like(psi)
            gpu.hpsi(0, psi, gpu_out)
            relative = _relative(gpu_out, cpu_out)
            print(f"GPU_G6C compose_hpsi rel={relative:.3e}")
            assert relative <= TOL
            # 叶子返 host numpy（compose 消费 host 口径；返 cupy 会连锁改 compose）
            leaf = kb_box_uniform(gpu, 0, psi, shape, npt, rows)
            assert type(leaf) is np.ndarray and leaf.dtype == np.complex128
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


def test_gpu_kb_box_act_transfers_zero_rebuild_and_vram(si_upf: dict, monkeypatch) -> None:
    """kb_p device 直取（host 访问器 0 次）＋act 零重建（计数法）＋每 act 一次 cuFFT ifft＋显存。"""
    import adm.math.spline as spline_mod  # noqa: PLC0415
    import adm.scf.quadrature as quadrature_mod  # noqa: PLC0415
    import adm.session._box_cache as box_cache_mod  # noqa: PLC0415
    import adm.session._boxes.geometry as boxes_geometry  # noqa: PLC0415
    import adm.session._gpu.box_cache.build as box_cache_build  # noqa: PLC0415
    import adm.session._gpu.box_vloc_act as box_vloc_act_mod  # noqa: PLC0415
    import cupy  # noqa: PLC0415

    with gpu_session() as gpu:
        _prepare(gpu, si_upf, spherical=True)
        init_box_spectral(gpu, KERNEL_WIDTH)
        init_box_fft(gpu)
        owner = gpu._impl
        workspace = owner._open_workspace()
        descriptor = gpu.box_cache_descriptor()
        shape, npt, rows = _geometry(gpu)
        psi = _wave(gpu, NBAND, 20261227)
        keys = ("spline_build_count", "table_build_count", "spherical_table_build_count")
        before_cache = {key: int(descriptor[key]) for key in keys}
        before_window = int(gpu.box_spectral_descriptor()["window_build_count"])
        before_plan = int(gpu.box_fft_descriptor()["plan_build_count"])
        before_vram = int(workspace.vram_bytes())
        before_slots = set(workspace._data)
        kb_p_slot = workspace.array("kb_p", 0)
        rank = int(np.asarray(descriptor["kb_flat_index"]).size)
        ng = int(np.asarray(gpu.map_wave(0).g_index_glb).size)

        calls: dict[str, object] = {
            "forbidden": [], "kb_p_host": 0, "slots": [], "asnumpy": [], "asarray": [],
            "ifftn": 0, "fftn": 0, "planewave": 0, "psinkr": 0,
        }

        def _forbidden(name: str):
            def wrapper(*args, **kwargs):
                del args, kwargs
                calls["forbidden"].append(name)
                raise AssertionError(f"act 期触发重建/几何解码 {name}")

            return wrapper

        for name in ("build_spherical_grid", "build_lebedev_grid", "build_radial_grid"):
            monkeypatch.setattr(
                quadrature_mod, name, _forbidden(name)
            )
        monkeypatch.setattr(
            box_cache_build, "prepare_box_cache", _forbidden("prepare_box_cache")
        )
        monkeypatch.setattr(box_cache_mod, "_kb_flat_index", _forbidden("_kb_flat_index"))
        monkeypatch.setattr(
            boxes_geometry, "_build_geometry", _forbidden("_build_geometry")
        )
        monkeypatch.setattr(
            spline_mod,
            "CubicSpline1D",
            type("_Forbid", (), {"__init__": _forbidden("CubicSpline1D")}),
        )

        real_kb_p = ViewAccessors.kb_p
        real_array = GpuWorkspace.array
        real_asnumpy = cupy.asnumpy
        real_asarray = cupy.asarray
        real_fftn = cupy.fft.fftn
        real_ifftn = cupy.fft.ifftn
        real_g_to_grid = box_vloc_act_mod.fft_g_to_grid

        def count_kb_p(self, ik):
            calls["kb_p_host"] += 1
            return real_kb_p(self, ik)

        def count_array(self, name, index=None):
            calls["slots"].append(str(name))
            return real_array(self, name, index)

        def count_asnumpy(array, *args, **kwargs):
            calls["asnumpy"].append(int(array.size))
            return real_asnumpy(array, *args, **kwargs)

        def count_asarray(obj, *args, **kwargs):
            if not isinstance(obj, cupy.ndarray):
                calls["asarray"].append(int(np.asarray(obj).size))
            return real_asarray(obj, *args, **kwargs)

        def count_fftn(*args, **kwargs):
            calls["fftn"] += 1
            return real_fftn(*args, **kwargs)

        def count_ifftn(*args, **kwargs):
            calls["ifftn"] += 1
            return real_ifftn(*args, **kwargs)

        def count_g_to_grid(*args, **kwargs):
            calls["planewave"] += 1
            return real_g_to_grid(*args, **kwargs)

        def forbid_psinkr(self, ik, iband):
            calls["psinkr"] += 1
            raise AssertionError("GPU kb box act 不得调 psinkr")

        monkeypatch.setattr(ViewAccessors, "kb_p", count_kb_p)
        monkeypatch.setattr(GpuWorkspace, "array", count_array)
        monkeypatch.setattr(cupy, "asnumpy", count_asnumpy)
        monkeypatch.setattr(cupy, "asarray", count_asarray)
        monkeypatch.setattr(cupy.fft, "fftn", count_fftn)
        monkeypatch.setattr(cupy.fft, "ifftn", count_ifftn)
        monkeypatch.setattr(box_vloc_act_mod, "fft_g_to_grid", count_g_to_grid)
        monkeypatch.setattr(type(gpu._impl), "ensure_psinkr", forbid_psinkr)

        def _snapshot_calls() -> dict[str, object]:
            return {
                key: (list(value) if isinstance(value, list) else value)
                for key, value in calls.items()
            }

        uniform = kb_box_uniform(gpu, 0, psi, shape, npt, rows)
        first = _snapshot_calls()
        for key in ("forbidden", "slots", "asnumpy", "asarray"):
            calls[key] = []
        calls["ifftn"] = calls["fftn"] = calls["planewave"] = 0
        spherical = kb_box_spherical(gpu, 0, psi, shape, npt, rows)
        second = _snapshot_calls()
        assert np.all(np.isfinite(uniform)) and np.all(np.isfinite(spherical))

        after = gpu.box_cache_descriptor()
        assert {key: int(after[key]) for key in keys} == before_cache
        assert int(gpu.box_spectral_descriptor()["window_build_count"]) == before_window
        assert int(gpu.box_fft_descriptor()["plan_build_count"]) == before_plan
        assert int(workspace.vram_bytes()) == before_vram
        assert set(workspace._data) == before_slots
        for label, record in (("uniform", first), ("spherical", second)):
            assert record["forbidden"] == [], record["forbidden"]
            assert record["kb_p_host"] == 0, "kb_p 必须 device 直取（禁 host 快照）"
            assert "kb_p" in record["slots"], "kb_p 应经 device 槽直读"
            assert record["asnumpy"] == [NBAND * ng], record["asnumpy"]
            # 唯一 H2D：batch 操作数 (nband·ng) ＋ 小索引（G4 stencil 行 ng、kb_flat_index rank）
            assert sorted(record["asarray"]) == sorted([NBAND * ng, ng, rank]), record["asarray"]
            assert record["ifftn"] == 1 and record["planewave"] == 1, "每 act 一次 cuFFT ifft"
            assert record["psinkr"] == 0
            print(
                f"GPU_G6C {label} kb_p_host=0 slots={sorted(set(record['slots']))} "
                f"asnumpy={record['asnumpy']} asarray={sorted(record['asarray'])} "
                f"ifft={record['ifftn']} psinkr={record['psinkr']}"
            )
        print(
            f"GPU_G6C kb_p_host_calls={first['kb_p_host']} vram={before_vram} "
            f"kb_p_bytes={int(kb_p_slot.nbytes)} becp_bytes={NBAND * rank * 16} "
            f"band_chunk_peak={int(workspace.box_quadrature_peak_bytes)} npt={npt} ng={ng} "
            f"rank={rank} cache_counts={before_cache}"
        )
        # 显存：kb_p 是 (ng, rank) 驻留槽（非 ng×ng）；becp (nband, rank) 瞬态小数组
        assert tuple(kb_p_slot.shape) == (ng, rank)
        assert int(kb_p_slot.nbytes) == ng * rank * 16 < ng * ng * 16
        assert NBAND * rank * 16 < int(workspace.vram_bytes())
        assert int(workspace.vram_bytes()) < npt * npt * 16  # 禁 ng×ng/npt×npt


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
