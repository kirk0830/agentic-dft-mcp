"""wave-25/G5：GPU device get_or_gather 分轨（ADR-0078 D4）＋ GPU 写点版本计数器。

覆盖硬门（禁计时断言，全部计数法见证）：

1. **rho 零搬**：``get_or_gather(session, "rho")`` 直返 ``workspace.array("rho_g")`` 零拷贝
   device view（cupy ndarray，共享 device 指针，借用期零 ``cupy.asnumpy`` 快照、零 FFT）；
   同键 hit 返回同一对象，同后端逐位。
2. **vxc 一次 FFT**：miss 时一次 cuFFT（计数见证），hit 零 FFT；rho_core 同代条件满足借驻留
   ``vxc_grid`` device FFT，失配/代际陈旧走单一 device fallback（``stress_gpu.calc_lda_pz``
   ＋cuFFT，禁第二套公式）。
3. **GPU 写点版本**：``push_rho_*``/``grid_to_g`` 密度代际 bump、``push_vxc_grid`` 内容变化
   bump 写点版本、``push_positions`` 内容变化 bump positions 版本 ⇒ 旧 entry 删＋misses 增；
   同值重入不误 bump（``positions_version``/``potential_version_of`` 内容比对口径）。
4. **token 全标量**：键失配删旧 entry；预算 ``2×ng×16B``（device 字节）拒存降级＋峰值计数法；
   ``setup``/``clean``/``allocate_potential`` 同位作废槽与版本（防 ABA）。
5. **跨轨容差**：GPU borrow vs CPU threads borrow 同代数 ≤1e-12（cuFFT 舍入地板实测记录；
   禁机器精度宣称，ADR-0069 D1 / ADR-0067 D2）。阶段 A：正交胞＋Γ-only＋nspin1＋lda_pz＋单物种。

导入顺序：``numpy`` 先于 ``adm``（沿 ``gpu_cases`` 约定）；cupy 只在 GPU 真轨函数内导入。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from gpu_cases import Session, gpu_only, gpu_session

from adm.io import read_upf
from adm.scf import fft_grid_to_g
from adm.scf import planewave_gpu
from adm.session import calc_vh_vloc_vxc, init_kbproj_vloc_core_tables, set_positions_charges
from adm.session import _box_borrow
from adm.session._box_borrow import box_borrow_descriptor, get_or_gather
from adm.session._boxes.geometry import positions_version_of
from adm.session._layout import density_g_rows, density_rows, scatter_rows
from adm.session._potential_group import potential_version_of
from adm.session._stress import _guard_state

pytestmark = gpu_only

REPO_ROOT = Path(__file__).resolve().parents[3]
PP_H = REPO_ROOT / "tests" / "data" / "H.LDA.UPF"
PP_C = REPO_ROOT / "tests" / "data" / "C.LDA.UPF"
LENGTH = 12.0
CUTOFF = 4.0
POSITIONS = np.array([[3.0, 6.0, 6.0], [9.0, 7.5, 8.0]], dtype=np.float64)
#: 跨轨（cuFFT vs FFTW/pocketfft）容差门（ADR-0069 D1；实测约 1e-16 量级）。
CROSS_TOL = 1e-12


def _npt(session: Session) -> int:
    return int(session.ngrid_x) * int(session.ngrid_y) * int(session.ngrid_z)


def _shape(session: Session) -> tuple[int, int, int]:
    return (int(session.ngrid_x), int(session.ngrid_y), int(session.ngrid_z))


def _prepare(session: Session, path: Path = PP_H, *, presence: int = 0) -> tuple[dict, np.ndarray]:
    """最小合法备料链（阶段 A：正交胞 12 bohr + Γ-only + 单物种）。"""
    bag = read_upf(str(path))
    angular = np.array(
        [int(item["angular_momentum"]) for item in bag["nonlocal"]["beta"]], dtype=np.int32
    )
    index = np.zeros(POSITIONS.shape[0], dtype=np.int32)
    session.setup((np.eye(3) * LENGTH).ravel(), CUTOFF, np.zeros((1, 3)))
    session.allocate_eigensolve(2, 4)
    session.allocate_kb(angular, int(POSITIONS.shape[0]))
    session.allocate_rho()
    session.allocate_potential()
    session.allocate_forces(
        int(POSITIONS.shape[0]),
        [angular],
        [int(np.asarray(bag["mesh"]["r"]).size)],
        np.array([int(presence)], dtype=np.uint8),
        index,
        4.0 * CUTOFF,
    )
    session.push_positions(POSITIONS)
    set_positions_charges(session, POSITIONS, np.zeros(POSITIONS.shape[0]))
    init_kbproj_vloc_core_tables(session, [bag])
    return bag, index


def _gaussian(session: Session, center: np.ndarray, width: float, total: float) -> np.ndarray:
    """C-order 全网格高斯场（与 CPU ``test_box_borrow._gaussian`` 同式）。"""
    shape = _shape(session)
    cell = np.diag(np.asarray(session.lattice(), dtype=np.float64).reshape(3, 3))
    axes = [
        np.arange(count, dtype=np.float64) * (length / count)
        for count, length in zip(shape, cell, strict=True)
    ]
    mesh = np.meshgrid(*axes, indexing="ij")
    coords = np.stack([axis.ravel() for axis in mesh], axis=1)
    diff = (coords - center + cell / 2.0) % cell - cell / 2.0
    values = np.exp(-np.sum(diff * diff, axis=1) / (2.0 * width * width))
    volume = float(np.prod(cell))
    values *= float(total) / (float(values.sum()) * volume / coords.shape[0])
    return values


def _push_rho(session: Session, values_c_order: np.ndarray) -> None:
    session.push_rho_grid(scatter_rows(values_c_order, density_rows(session), _npt(session)))


def _direct_borrow(session: Session) -> None:
    """把驻留 rho_g 推到新一代（``push_rho_complex`` + ``grid_to_g``，阶段 A host 密度口径）。"""
    npt = _npt(session)
    density = _gaussian(session, POSITIONS[0], 1.2, 2.0)
    session.push_rho_complex(
        scatter_rows(density.astype(np.complex128), density_rows(session), npt)
    )
    session.grid_to_g(None, None)


def _host_vxc_rows(session: Session, rho_c_order: np.ndarray, core_c_order: np.ndarray) -> np.ndarray:
    """独立 numpy 参考：``v_xc(ρ_val + ρ_core)`` 的倒空间系数（C-order 行序 = GPU 恒等行序）。"""
    from adm.scf.potential import calc_exc_vxc_lda_pz

    _, vxc_grid = calc_exc_vxc_lda_pz(rho_c_order + core_c_order)
    return np.asarray(fft_grid_to_g(np.asarray(vxc_grid, dtype=np.float64), _shape(session)))


# ------------------------------------------------------------------ 1. rho 零搬
def test_gpu_rho_borrow_device_zero_copy_and_counts(monkeypatch) -> None:
    """rho 档直取 device 槽零拷贝 view：无 device→host 快照、零 FFT；hit 返同对象。"""
    import cupy

    with gpu_session() as gpu:
        _prepare(gpu)
        _push_rho(gpu, _gaussian(gpu, POSITIONS[0], 1.2, 2.0))
        _direct_borrow(gpu)
        npt = _npt(gpu)
        workspace = gpu._impl._open_workspace()
        slot = workspace.array("rho_g")
        before = box_borrow_descriptor(gpu)
        assert before["enabled"] is True and before["device"] is True
        assert before["entries"] == 0 and before["ng"] == npt

        calls = {"asnumpy": 0, "fft": 0}
        real_asnumpy = cupy.asnumpy
        real_fft = planewave_gpu.fft_grid_to_g

        def count_asnumpy(array, *args, **kwargs):
            calls["asnumpy"] += 1
            return real_asnumpy(array, *args, **kwargs)

        def count_fft(grid, shape):
            calls["fft"] += 1
            return real_fft(grid, shape)

        monkeypatch.setattr(cupy, "asnumpy", count_asnumpy)
        monkeypatch.setattr(planewave_gpu, "fft_grid_to_g", count_fft)
        first = get_or_gather(gpu, "rho")
        assert isinstance(first, cupy.ndarray)
        assert first.dtype == cupy.complex128 and tuple(first.shape) == (npt,)
        assert calls == {"asnumpy": 0, "fft": 0}  # 零快照 / 零 FFT
        monkeypatch.setattr(cupy, "asnumpy", real_asnumpy)
        monkeypatch.setattr(planewave_gpu, "fft_grid_to_g", real_fft)
        assert first.data.ptr == slot.data.ptr  # 零拷贝 view（同 device 指针）
        assert cupy.shares_memory(first, slot)
        assert cupy.asnumpy(first).tobytes() == cupy.asnumpy(slot).tobytes()  # 同后端逐位

        second = get_or_gather(gpu, "rho")
        assert second is first  # 同键 hit 借同一对象
        after = box_borrow_descriptor(gpu)
        assert after["misses"] == before["misses"] + 1
        assert after["hits"] == before["hits"] + 1
        assert after["fields"] == ["rho_g"]
        assert after["retained_bytes"] == after["field_bytes"] == 16 * npt
        assert after["budget_bytes"] == 2 * 16 * npt
        assert after["peak_retained_bytes"] == after["field_bytes"]


# ------------------------------------------------------------------ 2. vxc 一次 FFT
def test_gpu_vxc_borrow_one_fft_and_hits(monkeypatch) -> None:
    """vxc 档 miss 一次 cuFFT、hit 零 FFT；结果 vs numpy 参考 ≤1e-12。"""
    import cupy

    calls = {"fft": 0}
    real_fft = planewave_gpu.fft_grid_to_g

    def count_fft(grid, shape):
        calls["fft"] += 1
        return real_fft(grid, shape)

    monkeypatch.setattr(planewave_gpu, "fft_grid_to_g", count_fft)
    with gpu_session() as gpu:
        _prepare(gpu)
        vxc = _gaussian(gpu, POSITIONS[1], 1.2, 1.6)
        gpu.push_vxc_grid(scatter_rows(vxc, density_rows(gpu), _npt(gpu)))
        expected = np.asarray(fft_grid_to_g(vxc, _shape(gpu)), dtype=np.complex128)
        first = get_or_gather(gpu, "vxc")
        assert calls["fft"] == 1
        assert isinstance(first, cupy.ndarray)
        got = cupy.asnumpy(first)
        assert float(np.max(np.abs(got - expected))) <= CROSS_TOL
        second = get_or_gather(gpu, "vxc")
        assert second is first
        assert calls["fft"] == 1  # hit 零 FFT
        desc = box_borrow_descriptor(gpu)
        assert desc["misses"] == 1 and desc["hits"] == 1
        assert desc["fields"] == ["vxc_g"] and desc["retained_bytes"] == 16 * _npt(gpu)


# ------------------------------------------------------------------ 3. 同代借驻留 / 失配 fallback
def test_gpu_vxc_borrow_resident_core_and_fallback() -> None:
    """rho_core 同代条件满足 ⇒ 借驻留 vxc_grid device FFT；失配/陈旧 ⇒ 单一 device fallback。"""
    import cupy

    with gpu_session() as gpu:
        bag, index = _prepare(gpu, PP_C, presence=1)
        density = _gaussian(gpu, POSITIONS[0], 1.2, 2.0)
        _push_rho(gpu, density)
        core = 0.1 + 0.05 * np.roll(_gaussian(gpu, POSITIONS[1], 1.0, 1.0), 3)
        calc_vh_vloc_vxc(
            gpu, density, [bag], index, POSITIONS, rho_core_grid=core, xc="lda_pz"
        )
        state = _guard_state(gpu)
        assert state is not None and state["meta"]["core"] == _box_borrow.core_digest(core)
        assert int(state["meta"]["generation"]) == int(state["generation"])
        assert potential_version_of(gpu._impl, "vxc") is not None  # GPU 写点版本同步 bump
        resident_expected = np.asarray(fft_grid_to_g(np.asarray(gpu.vxc_grid()), _shape(gpu)))
        old_expected = _host_vxc_rows(gpu, density, core)
        borrowed = get_or_gather(gpu, "vxc", rho_core_grid=core)
        got = cupy.asnumpy(borrowed)
        assert float(np.max(np.abs(got - resident_expected))) <= CROSS_TOL
        assert float(np.max(np.abs(got - old_expected))) <= CROSS_TOL
        desc = box_borrow_descriptor(gpu)
        assert desc["misses"] == 1 and desc["hits"] == 0
        again = get_or_gather(gpu, "vxc", rho_core_grid=core)
        assert again is borrowed
        assert box_borrow_descriptor(gpu)["hits"] == 1
        # core 条件失配 ⇒ 单一 device fallback 重算（独立参考 v_xc(ρ_val + core2) + FFT）。
        core2 = 0.2 + 0.03 * _gaussian(gpu, POSITIONS[0], 1.0, 1.0)
        fallback = get_or_gather(gpu, "vxc", rho_core_grid=core2)
        got2 = cupy.asnumpy(fallback)
        assert float(np.max(np.abs(got2 - _host_vxc_rows(gpu, density, core2)))) <= CROSS_TOL
        assert float(np.max(np.abs(got2 - resident_expected))) > 1e-8  # 确实走了重算
        desc = box_borrow_descriptor(gpu)
        assert desc["misses"] == 2 and desc["entries"] == 1
        # 密度换代（push_rho_grid 内容变 ⇒ meta 代际陈旧）⇒ fallback 用当前 rho_grid 重算。
        density2 = _gaussian(gpu, POSITIONS[1], 1.2, 1.5)
        _push_rho(gpu, density2)
        stale = get_or_gather(gpu, "vxc", rho_core_grid=core)
        got3 = cupy.asnumpy(stale)
        assert float(np.max(np.abs(got3 - _host_vxc_rows(gpu, density2, core)))) <= CROSS_TOL
        assert float(np.max(np.abs(got3 - resident_expected))) > 1e-8


# ------------------------------------------------------------------ 4. 新鲜/陈旧计数见证
def test_gpu_borrow_stale_on_generation_vxc_and_positions_bump() -> None:
    """同代重复借 hits 增 misses 不增；三类版本 bump ⇒ 删旧＋misses 增；同值重入不误 bump。"""
    import cupy

    with gpu_session() as gpu:
        _prepare(gpu)
        _push_rho(gpu, _gaussian(gpu, POSITIONS[0], 1.2, 2.0))
        _direct_borrow(gpu)
        npt = _npt(gpu)
        first = get_or_gather(gpu, "rho")
        base = box_borrow_descriptor(gpu)
        assert get_or_gather(gpu, "rho") is first
        mid = box_borrow_descriptor(gpu)
        assert mid["hits"] == base["hits"] + 1 and mid["misses"] == base["misses"]

        # 密度代际 bump（push_rho_grid）⇒ 旧 entry 删 + misses 增（陈旧拒借）。
        generation_before = int(_guard_state(gpu)["generation"])
        _push_rho(gpu, _gaussian(gpu, POSITIONS[1], 1.0, 1.5))
        assert int(_guard_state(gpu)["generation"]) == generation_before + 1
        second = get_or_gather(gpu, "rho")
        assert second is not first
        assert second.data.ptr == first.data.ptr  # 仍是同一 device 槽（零搬）
        after_gen = box_borrow_descriptor(gpu)
        assert after_gen["misses"] == mid["misses"] + 1 and after_gen["hits"] == mid["hits"]

        # positions_version bump（内容变）⇒ 陈旧拒借；同值重入不误 bump。
        position_version = positions_version_of(gpu._impl)
        assert position_version is not None
        gpu.push_positions(POSITIONS + 0.1)
        assert positions_version_of(gpu._impl) == position_version + 1
        get_or_gather(gpu, "rho")
        assert box_borrow_descriptor(gpu)["misses"] == after_gen["misses"] + 1
        assert box_borrow_descriptor(gpu)["hits"] == after_gen["hits"]
        gpu.push_positions(POSITIONS + 0.1)
        assert positions_version_of(gpu._impl) == position_version + 1

        # vxc 写点版本：内容变化才 bump；bump ⇒ 旧 entry 删 + misses 增。
        field = _gaussian(gpu, POSITIONS[1], 1.2, 1.6)
        gpu.push_vxc_grid(scatter_rows(field, density_rows(gpu), npt))
        vxc_version = potential_version_of(gpu._impl, "vxc")
        assert vxc_version is not None
        gpu.push_vxc_grid(scatter_rows(field, density_rows(gpu), npt))  # 同值重入
        assert potential_version_of(gpu._impl, "vxc") == vxc_version
        cached = get_or_gather(gpu, "vxc")
        misses_before = box_borrow_descriptor(gpu)["misses"]
        gpu.push_vxc_grid(
            scatter_rows(_gaussian(gpu, POSITIONS[0], 1.0, 1.2), density_rows(gpu), npt)
        )
        assert potential_version_of(gpu._impl, "vxc") == vxc_version + 1
        fresh = get_or_gather(gpu, "vxc")
        assert fresh is not cached
        desc = box_borrow_descriptor(gpu)
        assert desc["misses"] == misses_before + 1
        assert isinstance(fresh, cupy.ndarray) and desc["entries"] == 1
        # vh 写点版本同事件化口径（GPU owner 有效版本面）。
        gpu.push_vh_g(scatter_rows(field.astype(np.complex128), density_rows(gpu), npt))
        vh_first = potential_version_of(gpu._impl, "vh")
        assert vh_first is not None and vh_first >= 1
        gpu.push_vh_g(scatter_rows(field.astype(np.complex128), density_rows(gpu), npt))
        assert potential_version_of(gpu._impl, "vh") == vh_first


# ------------------------------------------------------------------ 5. 预算拒存 / 峰值记账
def test_gpu_borrow_budget_refusal_and_peak(monkeypatch) -> None:
    """超预算拒存降级（仍返回本次 device 值）＋峰值计数法记账（禁计时）。"""
    import cupy

    with gpu_session() as gpu:
        _prepare(gpu)
        _push_rho(gpu, _gaussian(gpu, POSITIONS[0], 1.2, 2.0))
        npt = _npt(gpu)
        field_bytes = 16 * npt
        monkeypatch.setattr(
            _box_borrow, "borrow_budget_bytes", lambda _session: field_bytes - 1
        )
        rho = get_or_gather(gpu, "rho")
        assert isinstance(rho, cupy.ndarray) and tuple(rho.shape) == (npt,)
        desc = box_borrow_descriptor(gpu)
        assert desc["refused"] == 1 and desc["entries"] == 0
        assert desc["retained_bytes"] == 0 and desc["peak_retained_bytes"] == 0
        vxc = get_or_gather(gpu, "vxc")
        assert isinstance(vxc, cupy.ndarray) and tuple(vxc.shape) == (npt,)
        desc = box_borrow_descriptor(gpu)
        assert desc["refused"] == 2 and desc["entries"] == 0


# ------------------------------------------------------------------ 6. 生命周期作废槽
def test_gpu_borrow_slot_and_versions_reset_on_setup_clean() -> None:
    """``allocate_potential``/``clean``/``setup`` 同位作废版本与借用槽（防 ABA）。"""
    with gpu_session() as gpu:
        _prepare(gpu)
        npt = _npt(gpu)
        gpu.push_vxc_grid(
            scatter_rows(_gaussian(gpu, POSITIONS[1], 1.2, 1.6), density_rows(gpu), npt)
        )
        assert potential_version_of(gpu._impl, "vxc") == 1
        get_or_gather(gpu, "rho")
        get_or_gather(gpu, "vxc")
        assert box_borrow_descriptor(gpu)["entries"] == 1
        # allocate_potential 重建 vxc_grid 槽（zero-fill 复用）⇒ 写点版本作废（防同版本 ABA）。
        gpu.allocate_potential()
        assert potential_version_of(gpu._impl, "vxc") is None
        assert potential_version_of(gpu._impl, "vh") is None
        gpu.clean()
        desc = box_borrow_descriptor(gpu)
        assert desc["entries"] == 0 and desc["hits"] == 0 and desc["misses"] == 0
        assert desc["retained_bytes"] == 0 and desc["peak_retained_bytes"] == 0
        assert getattr(gpu._impl, "_box_borrow_slot", None) is None
        assert potential_version_of(gpu._impl, "vxc") is None
        assert positions_version_of(gpu._impl) is None
        # setup 重入 ⇒ 槽作废（旧 entry 不复活）；重借从零计数开始。
        _prepare(gpu)
        _push_rho(gpu, _gaussian(gpu, POSITIONS[0], 1.2, 2.0))
        get_or_gather(gpu, "rho")
        desc = box_borrow_descriptor(gpu)
        assert desc["misses"] == 1 and desc["hits"] == 0 and desc["entries"] == 1


# ------------------------------------------------------------------ 7. 跨轨容差（实测地板）
def test_gpu_borrow_matches_cpu_threads_within_tolerance() -> None:
    """GPU borrow vs CPU threads borrow 同代数 ≤1e-12（cuFFT 舍入地板实测；禁机器精度宣称）。"""
    import cupy

    cpu = Session()
    try:
        bag, index = _prepare(cpu, PP_C, presence=1)
        with gpu_session() as gpu:
            _prepare(gpu, PP_C, presence=1)
            npt = _npt(cpu)
            density = _gaussian(cpu, POSITIONS[0], 1.2, 2.0)
            for session in (cpu, gpu):
                _push_rho(session, density)
                session.push_rho_complex(
                    scatter_rows(density.astype(np.complex128), density_rows(session), npt)
                )
                session.grid_to_g(None, None)
            core = 0.1 + 0.05 * np.roll(_gaussian(cpu, POSITIONS[1], 1.0, 1.0), 3)
            for session in (cpu, gpu):
                calc_vh_vloc_vxc(
                    session, density, [bag], index, POSITIONS, rho_core_grid=core, xc="lda_pz"
                )
            rho_cpu = scatter_rows(get_or_gather(cpu, "rho"), density_g_rows(cpu), npt)
            vxc_cpu = scatter_rows(
                get_or_gather(cpu, "vxc", rho_core_grid=core), density_g_rows(cpu), npt
            )
            rho_gpu = cupy.asnumpy(get_or_gather(gpu, "rho"))
            vxc_gpu = cupy.asnumpy(get_or_gather(gpu, "vxc", rho_core_grid=core))
            rho_floor = float(np.max(np.abs(rho_gpu - rho_cpu)))
            vxc_floor = float(np.max(np.abs(vxc_gpu - vxc_cpu)))
            assert rho_floor <= CROSS_TOL, f"rho 跨轨差 {rho_floor:.3e}"
            assert vxc_floor <= CROSS_TOL, f"vxc 跨轨差 {vxc_floor:.3e}"
            # 实测地板记录（禁机器精度宣称：cuFFT 舍入地板 >0）。
            print(f"G5 cross-track floor: rho={rho_floor:.3e} vxc={vxc_floor:.3e}")
    finally:
        cpu.clean()
