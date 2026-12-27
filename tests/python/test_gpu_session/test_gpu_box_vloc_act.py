"""wave-25/G6a：GPU 轨 vloc 原语层 device box act（BOX_TRACKS 加 gpu＋vloc_lr_g device）。

覆盖硬门：

1. **跨轨数值**：GPU（device 建表/device act）vs CPU threads（C++ 核 / numpy）≤1e-12 并实测
   钉死地板（禁机器精度宣称 ADR-0067 D2）；vloc_lr act 直读驻留表 ⇒ 同后端逐位（tobytes）；
   s=1 / s=2 refine 两档；独立 oracle（直接相位和 + 细网格 Simpson）对照。
2. **零 FFT / 零重建计数**：vloc_lr_g 建表零 cuFFT；vloc_lr act 零 cuFFT 零 planewave FFT；
   同 key 重入不重建（``vloc_lr_g_build_count`` 不增），几何/内容变才重建。
3. **vloc_g 写点失效守卫**：``push_vloc_g`` 接 ``record_vloc_g_write``（内容变 ⇒ 指纹变 ⇒ 消费
   入口显式 ``RuntimeError`` 指路 setup 链；同值写回不误报）。
4. **显存**：``vloc_lr_g`` device 槽 = ``(ng,)`` 势场（禁 ng×ng），bytes/vram 入账。
5. **阶段 A**：正交胞 + Γ-only + nspin1 + LDA-PZ + 单物种（Si.pz-n-nc.UPF）；ik≠0 显式拒绝。

导入顺序：``numpy`` 先于 ``adm``。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from gpu_cases import gpu_only, gpu_session

from adm.io import read_upf
from adm.scf import planewave_gpu
from adm.session import (
    Session,
    density_g_rows,
    init_box_cache,
    init_pwproj_tables,
    init_vloc_lr_g,
    scatter_rows,
    set_positions_charges,
)
from adm.session._expression_box import vloc_lr_reciprocal, vloc_sr_box
from adm.session._vloc_lr import complex_fingerprint
from resident_blocks_cases import vloc_g_c, vloc_lr_oracle

pytestmark = gpu_only

DATA = Path(__file__).resolve().parents[2] / "data" / "Si.pz-n-nc.UPF"
LATTICE = 8.0
CUTOFF = 1.0
RC = 2.5
ETA = 15.0
NBAND = 4
POSITIONS = np.array([[4.0, 4.0, 4.0]], dtype=np.float64)
CHARGES = np.array([4.0], dtype=np.float64)
TOL = 1e-12
#: 独立 oracle（细网格 Simpson 参考）与生产 sr_dr=0.02 样条的插值地板（U1 实测 5.0e-9，
#: 与 threads test_vloc_lr.py 同口径；跨轨表/act 仍钉 TOL=1e-12）。
ORACLE_TOL = 5e-8


@pytest.fixture(scope="module")
def si_upf() -> dict:
    return read_upf(str(DATA))


def _prepare(
    session: Session, upf: dict, *, refine: int | None = None, lr: bool = True, off_node: bool = False
) -> None:
    """Si Γ-only 单物种种 setup 链到 init_vloc_lr_g（thr/GPU 共用，vloc_g 同源 host 参考）。"""
    angular = np.asarray(
        [int(beta["angular_momentum"]) for beta in upf["nonlocal"]["beta"]], dtype=np.int32
    )
    nmesh = int(np.asarray(upf["mesh"]["r"]).size)
    species = np.zeros(POSITIONS.shape[0], dtype=np.int32)
    session.setup((np.eye(3) * LATTICE).ravel(), CUTOFF, np.zeros((1, 3)))
    session.allocate_eigensolve(NBAND, 2)
    session.allocate_kb(angular, POSITIONS.shape[0])
    session.allocate_rho()
    session.allocate_potential()
    session.allocate_forces(
        POSITIONS.shape[0], [angular], [nmesh], np.array([0], dtype=np.uint8), species, 4.0
    )
    set_positions_charges(session, POSITIONS.copy(), CHARGES.copy())
    init_pwproj_tables(session, [upf])
    extra: dict[str, object] = (
        {} if refine is None else {"box_refine_by_species": np.array([refine], dtype=np.int64)}
    )
    session.allocate_boxes(np.array([RC], dtype=np.float64), eta=ETA, **extra)
    init_box_cache(session, [upf])
    if off_node:
        origin = np.asarray(session.box_grid_origin(), dtype=np.float64)
        session.push_box_grid_origin(origin + 0.13)
        init_box_cache(session, [upf])
    session.push_vloc_g(vloc_g_c(session, [upf], POSITIONS, species))
    if lr:
        init_vloc_lr_g(session, "mask")


def _geometry(session: Session) -> tuple[tuple[int, int, int], int, np.ndarray]:
    shape = (int(session.ngrid_x), int(session.ngrid_y), int(session.ngrid_z))
    npt = shape[0] * shape[1] * shape[2]
    rows = np.asarray(session.map_wave(0).g_index_glb, dtype=np.int64).reshape(-1)
    return shape, npt, rows


def _wave(session: Session, nband: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    width = int(np.asarray(session.map_wave(0).g_index_glb).size)
    return np.ascontiguousarray(
        rng.normal(size=(nband, width)) + 1j * rng.normal(size=(nband, width)),
        dtype=np.complex128,
    )


def _relative(left: np.ndarray, right: np.ndarray) -> float:
    return float(np.linalg.norm(left - right) / max(float(np.linalg.norm(right)), 1e-300))


# --------------------------------------------------------------- 门 1：跨轨数值


@pytest.mark.parametrize("refine", [None, 2])
def test_gpu_vloc_lr_table_and_act_match_cpu(si_upf: dict, refine: int | None) -> None:
    """vloc_lr_g device 建表 + vloc_lr act vs CPU threads ≤1e-12＋独立 oracle＋逐位直读。"""
    cpu = Session()
    try:
        _prepare(cpu, si_upf, refine=refine)
        cpu_table = np.asarray(cpu.vloc_lr_g(), dtype=np.complex128)
        with gpu_session() as gpu:
            _prepare(gpu, si_upf, refine=refine)
            shape, npt, rows = _geometry(gpu)
            gpu_table = np.asarray(gpu.vloc_lr_g(), dtype=np.complex128)
            grows = np.asarray(density_g_rows(gpu), dtype=np.int64)
            assert np.array_equal(grows, np.arange(npt))  # GPU 恒等行序（免 scatter_rows）
            cpu_c = scatter_rows(
                cpu_table, np.asarray(density_g_rows(cpu), dtype=np.int64), npt
            )
            table_rel = _relative(gpu_table, cpu_c)
            table_abs = float(np.max(np.abs(gpu_table - cpu_c)))
            psi = _wave(gpu, 2, 20261222 + int(refine or 0))
            act_gpu = vloc_lr_reciprocal(gpu, 0, psi, shape, npt, rows)
            act_cpu = vloc_lr_reciprocal(cpu, 0, psi, shape, npt, rows)
            act_rel = _relative(act_gpu, act_cpu)
            print(
                f"GPU_VLOC_LR s={int(refine or 1)} table_rel={table_rel:.3e} "
                f"table_abs={table_abs:.3e} act_rel={act_rel:.3e}"
            )
            assert table_rel <= TOL and act_rel <= TOL
            # 直读驻留 device 槽 ⇒ 同后端逐位（act 零 FFT；表已含 1/Ω）
            assert act_gpu.tobytes() == gpu_table.tobytes()
            oracle = vloc_lr_oracle(cpu, si_upf, POSITIONS, RC, ETA)
            oracle_abs = float(np.max(np.abs(gpu_table - oracle)))
            print(f"GPU_VLOC_LR_ORACLE s={int(refine or 1)} abs={oracle_abs:.3e}")
            assert oracle_abs <= ORACLE_TOL
            # 阶段 A：Γ-only（ik≠0 显式拒绝）
            with pytest.raises(ValueError, match="限 Γ 点"):
                vloc_lr_reciprocal(gpu, 1, psi, shape, npt, rows)
    finally:
        cpu.close()


@pytest.mark.parametrize("refine", [None, 2])
def test_gpu_vloc_sr_box_act_matches_cpu(si_upf: dict, refine: int | None) -> None:
    """vloc_sr box act（device 计算、叶子返 host）vs CPU threads ≤1e-12＋实测跨轨地板。"""
    cpu = Session()
    try:
        _prepare(cpu, si_upf, refine=refine)
        with gpu_session() as gpu:
            _prepare(gpu, si_upf, refine=refine)
            shape, npt, rows = _geometry(gpu)
            psi = _wave(gpu, 2, 20261223 + int(refine or 0))
            got_gpu = vloc_sr_box(gpu, 0, psi, shape, npt, rows)
            got_cpu = vloc_sr_box(cpu, 0, psi, shape, npt, rows)
            relative = _relative(got_gpu, got_cpu)
            absolute = float(np.max(np.abs(got_gpu - got_cpu)))
            print(
                f"GPU_VLOC_SR s={int(refine or 1)} rel={relative:.3e} abs={absolute:.3e}"
            )
            assert got_gpu.shape == psi.shape and np.all(np.isfinite(got_gpu))
            assert relative <= TOL
            # 单带 1D 入参 squeeze 回 (ng,) 且与批量第 0 行一致
            single = vloc_sr_box(gpu, 0, psi[0], shape, npt, rows)
            assert single.shape == psi.shape[1:]
            assert float(np.max(np.abs(single - got_gpu[0]))) <= TOL
            with pytest.raises(ValueError, match="限 Γ 点"):
                vloc_sr_box(gpu, 1, psi, shape, npt, rows)
    finally:
        cpu.close()


def test_gpu_vloc_sr_box_off_node_spline_matches_cpu(si_upf: dict) -> None:
    """非节点对齐（spline 上盒路线）：vloc_sr box act GPU vs CPU ≤1e-12。"""
    cpu = Session()
    try:
        _prepare(cpu, si_upf, off_node=True)
        with gpu_session() as gpu:
            _prepare(gpu, si_upf, off_node=True)
            assert gpu.box_cache_descriptor()["stencil_grid_node_aligned"] is False
            shape, npt, rows = _geometry(gpu)
            psi = _wave(gpu, 2, 20261225)
            got_gpu = vloc_sr_box(gpu, 0, psi, shape, npt, rows)
            got_cpu = vloc_sr_box(cpu, 0, psi, shape, npt, rows)
            relative = _relative(got_gpu, got_cpu)
            print(f"GPU_VLOC_SR off_node rel={relative:.3e}")
            assert np.all(np.isfinite(got_gpu)) and relative <= TOL
    finally:
        cpu.close()


# --------------------------------------------------------------- 门 2：零 FFT / 零重建计数


def test_gpu_vloc_lr_zero_fft_and_same_key_no_rebuild(si_upf: dict, monkeypatch) -> None:
    """建表与 act 均**零 cuFFT 零 planewave FFT**；同 key 重入不重建（计数法禁计时）。"""
    import cupy  # noqa: PLC0415

    with gpu_session() as gpu:
        _prepare(gpu, si_upf, lr=False)
        counts = {"planewave": 0, "cufft": 0}
        original_grid_to_g = planewave_gpu.fft_grid_to_g
        original_g_to_grid = planewave_gpu.fft_g_to_grid
        original_fftn = cupy.fft.fftn
        original_ifftn = cupy.fft.ifftn

        def _grid_to_g(*args, **kwargs):
            counts["planewave"] += 1
            return original_grid_to_g(*args, **kwargs)

        def _g_to_grid(*args, **kwargs):
            counts["planewave"] += 1
            return original_g_to_grid(*args, **kwargs)

        def _fftn(*args, **kwargs):
            counts["cufft"] += 1
            return original_fftn(*args, **kwargs)

        def _ifftn(*args, **kwargs):
            counts["cufft"] += 1
            return original_ifftn(*args, **kwargs)

        monkeypatch.setattr(planewave_gpu, "fft_grid_to_g", _grid_to_g)
        monkeypatch.setattr(planewave_gpu, "fft_g_to_grid", _g_to_grid)
        monkeypatch.setattr(cupy.fft, "fftn", _fftn)
        monkeypatch.setattr(cupy.fft, "ifftn", _ifftn)
        init_vloc_lr_g(gpu, "mask")
        build_counts = dict(counts)
        shape, npt, rows = _geometry(gpu)
        psi = _wave(gpu, 2, 20261224)
        table = np.asarray(gpu.vloc_lr_g(), dtype=np.complex128)
        result = vloc_lr_reciprocal(gpu, 0, psi, shape, npt, rows)
        act_counts = dict(counts)
        print(f"GPU_VLOC_LR_FFT build={build_counts} after_act={act_counts}")
        assert build_counts == {"planewave": 0, "cufft": 0}
        assert act_counts == build_counts  # act 零新 FFT
        assert result.tobytes() == table.tobytes()
        # 同 key 重入不重建（build_count 不增）
        before = gpu.vloc_lr_g_build_count
        again = init_vloc_lr_g(gpu, "mask")
        assert again["build_count"] == before == gpu.vloc_lr_g_build_count == 1


# --------------------------------------------------------------- 门 3：写点失效守卫


def test_gpu_vloc_g_write_guard_and_rebuild_counts(si_upf: dict) -> None:
    """``push_vloc_g`` 写点接 ``record_vloc_g_write``：内容变触发重建、同值不误报。"""
    with gpu_session() as gpu:
        _prepare(gpu, si_upf)
        shape, npt, rows = _geometry(gpu)
        owner = gpu._impl
        descriptor = gpu.vloc_lr_g_descriptor()
        assert descriptor["build_count"] == 1 and gpu.vloc_lr_g_build_count == 1
        assert int(descriptor["bytes"]) == npt * 16
        pushed = np.asarray(gpu.vloc_g(), dtype=np.complex128).copy()
        assert getattr(owner, "_vloc_g_fingerprint", None) == complex_fingerprint(pushed)
        # 同值写回：指纹不变 ⇒ 不失效、不重建
        gpu.push_vloc_g(pushed)
        assert getattr(owner, "_vloc_g_fingerprint") == complex_fingerprint(pushed)
        assert init_vloc_lr_g(gpu, "mask")["build_count"] == 1
        # 内容变：指纹变 ⇒ 消费入口显式 RuntimeError（失效守卫）＋重建计数 +1
        changed = pushed + 0.01
        gpu.push_vloc_g(changed)
        assert getattr(owner, "_vloc_g_fingerprint") == complex_fingerprint(changed)
        with pytest.raises(RuntimeError, match="失效指纹"):
            gpu.vloc_lr_g()
        rebuilt = init_vloc_lr_g(gpu, "mask")
        assert rebuilt["build_count"] == 2 and gpu.vloc_lr_g_build_count == 2
        # 几何变（positions 移动）：消费入口显式报错；重跑 setup 链后重建（计数 +1）
        moved = POSITIONS + 0.25
        set_positions_charges(gpu, moved.copy(), CHARGES.copy())
        with pytest.raises(RuntimeError, match="指纹"):
            gpu.vloc_lr_g()
        gpu.allocate_boxes(np.array([RC], dtype=np.float64), eta=ETA)
        init_box_cache(gpu, [si_upf])
        gpu.push_vloc_g(vloc_g_c(gpu, [si_upf], moved, np.zeros(1, dtype=np.int32)))
        third = init_vloc_lr_g(gpu, "mask")
        assert third["build_count"] == 3
        assert third["positions_fingerprint"] != rebuilt["positions_fingerprint"]
        assert gpu.vloc_lr_g().size == npt
        print(
            f"GPU_VLOC_LR_GUARD build_count 1->2->{third['build_count']} "
            f"rebuilt_table_diff="
            f"{float(np.max(np.abs(np.asarray(gpu.vloc_lr_g()) - pushed))):.3e}"
        )
        gpu.clean()
        assert gpu.vloc_lr_g_ready is False


# --------------------------------------------------------------- 门 4：显存入账


def test_gpu_vloc_lr_g_vram_accounting_no_ng_squared(si_upf: dict) -> None:
    """vloc_lr_g device 槽是 ``(ng,)`` 势场（禁 ng×ng）；bytes/vram/peak 入账。"""
    with gpu_session() as gpu:
        _prepare(gpu, si_upf)
        shape, npt, rows = _geometry(gpu)
        descriptor = gpu.vloc_lr_g_descriptor()
        workspace = gpu._impl._workspace
        slot = workspace.array("vloc_lr_g")
        total = int(descriptor["vram_bytes"])
        print(
            f"GPU_VLOC_LR_VRAM slot_bytes={int(slot.nbytes)} descriptor_bytes="
            f"{int(descriptor['bytes'])} vram={total} peak={int(descriptor['peak_vram_bytes'])} "
            f"npt={npt}"
        )
        assert tuple(slot.shape) == (npt,) and int(slot.nbytes) == npt * 16
        assert int(descriptor["bytes"]) == int(slot.nbytes)
        assert total >= int(slot.nbytes)
        assert total == int(gpu.residency_bytes) == int(descriptor["peak_vram_bytes"])
        assert total < npt * npt * 16  # 禁 ng×ng
