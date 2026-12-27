"""K3：GPU 冗余消除 Phase 1（ADR-0080 A1/A2/A3）的计数门（禁计时断言）。

钉三件事（全部计数法，沿 K2 普查口径）：

1. **A1 kb_p 静态 host 快照缓存**：``kb_p(ik)`` 首个读者一次 D2H、稳态零 D2H；返回独立副本
   （改副本不污染缓存与驻留 device 槽）；kb_p 设备写入（``pwproj(ik)``）／``allocate_kb``／
   重 setup 后版本键失效 ⇒ 下个读者重传一次且值随设备。
2. **A2 guard ψ 往返消除**：``solve_warm`` 暖启动 guard 不再把 ``(nband, ng)`` ψ host 快照
   ``cupy.asarray`` 回传（旧路 1 次大 H2D）；guard 的 wfc/hpsi_apply 快照各一次（无别名刷新
   式二次 D2H）。
3. **A3 evals 重复传输去重**：``rayleigh_ritz`` 的 evals 只做一次 D2H（两返回值同值、彼此独立）。
"""

from __future__ import annotations

import gc

import numpy as np
import pytest
from gpu_cases import gpu_only, gpu_session, si_setup_args
from si_fixtures import (
    PP_PATH,
    SI_ANGULAR,
    SI_CUTOFF_RHO,
    SI_EXPANSION,
    SI_NBAND,
    SI_POSITIONS_BOHR,
    SI_SPECIES_INDEX,
    read_upf,
)

from adm import _core
from adm.session import init_gplusk_ekin_kb, init_wfc
from adm.session._warmstart import solve_warm

pytestmark = gpu_only


def _prepare_kb(session) -> tuple[dict, np.ndarray, float, np.ndarray]:
    """setup + 四组备料 + 生产驻留 KB 链（``kb_p`` 设备槽由 ``pwproj`` 路填好）。"""
    upf = read_upf(PP_PATH)
    cell, cutoff, k_cart = si_setup_args()
    natom = int(SI_POSITIONS_BOHR.shape[0])
    mesh = int(np.asarray(upf["mesh"]["r"]).size)
    presence = np.array([1 if upf["nlcc"] is not None else 0], dtype=np.uint8)
    session.setup(np.asarray(cell).ravel(), cutoff, k_cart)
    session.allocate_eigensolve(SI_NBAND, SI_EXPANSION)
    session.allocate_kb(SI_ANGULAR, natom)
    session.allocate_rho()
    session.allocate_potential()
    session.allocate_forces(natom, [SI_ANGULAR], [mesh], presence, SI_SPECIES_INDEX, SI_CUTOFF_RHO)
    init_gplusk_ekin_kb(session, [upf], SI_SPECIES_INDEX, SI_POSITIONS_BOHR, k_cart)
    return upf, cell, cutoff, k_cart


def _spy_asnumpy(cupy, monkeypatch, record: list, target_shape: tuple | None = None):
    """包 ``cupy.asnumpy`` 记录 ``(shape, nbytes)``（只记 ``target_shape`` 匹配项时按形状过滤）。"""
    real = cupy.asnumpy

    def spy(array):
        shape = tuple(array.shape)
        if target_shape is None or shape == target_shape:
            record.append((shape, int(array.nbytes)))
        return real(array)

    monkeypatch.setattr(cupy, "asnumpy", spy)
    return real


def test_kb_p_host_snapshot_cached_across_reads(monkeypatch) -> None:
    """A1：首次 D2H 一次、稳态 0 次；返回独立副本；device 驻留态只读不变。"""
    import cupy

    with gpu_session() as session:
        _prepare_kb(session)
        workspace = session._impl._open_workspace()
        shape = tuple(workspace.array("kb_p", 0).shape)
        calls: list = []
        real_asnumpy = _spy_asnumpy(cupy, monkeypatch, calls)
        device_before = np.array(real_asnumpy(workspace.array("kb_p", 0)), copy=True)
        calls.clear()

        first = session.kb_p(0)
        assert calls == [(shape, first.nbytes)], f"首个读者须恰一次 D2H（实测 {calls}）"
        calls.clear()
        second = session.kb_p(0)
        assert calls == [], f"稳态 kb_p 读不得再 D2H（实测 {calls}）"
        assert first is not second and np.array_equal(first, second)

        second[:] = 0  # 改返回副本不得污染缓存
        calls.clear()
        third = session.kb_p(0)
        assert calls == [] and np.array_equal(third, first), "缓存被返回副本污染"
        after_device = np.array(real_asnumpy(workspace.array("kb_p", 0)), copy=True)
        assert np.array_equal(after_device, device_before), "kb_p 缓存不得改驻留 device 槽"


def test_kb_p_host_cache_invalidated_by_write_and_geometry(monkeypatch) -> None:
    """A1 版本键失效：kb_p 设备写入／``allocate_kb``／重 setup 后首个读者重传且值随设备。"""
    import cupy

    with gpu_session() as session:
        upf, cell, cutoff, k_cart = _prepare_kb(session)
        workspace = session._impl._open_workspace()
        shape = tuple(workspace.array("kb_p", 0).shape)
        assert np.any(np.asarray(session.kb_p(0)))
        gc.collect()  # 丢掉前面返回的存活快照（别名刷新只需在真存活副本上发生）
        calls: list = []
        real_asnumpy = _spy_asnumpy(cupy, monkeypatch, calls, target_shape=shape)

        # ① 重备料写点（``pwproj(ik)`` 覆盖写 kb_p）⇒ 版本键失效、下个读者重传
        calls.clear()
        session.pwproj(0)
        after_write = session.kb_p(0)
        assert calls == [(shape, after_write.nbytes)], f"kb_p 写入后须重传一次（实测 {calls}）"
        assert np.array_equal(after_write, real_asnumpy(workspace.array("kb_p", 0)))
        del after_write
        gc.collect()

        # ② ``allocate_kb`` 重建/清零 kb_p 槽 ⇒ 失效（设备为全零，host 必须跟着变）
        calls.clear()
        session.allocate_kb(SI_ANGULAR, int(SI_POSITIONS_BOHR.shape[0]))
        zeros = session.kb_p(0)
        assert calls == [(shape, zeros.nbytes)], f"allocate_kb 后须重传一次（实测 {calls}）"
        assert not np.any(zeros), "allocate_kb zero-fill 后 host 缓存仍非零 ⇒ 版本键未失效"
        del zeros
        gc.collect()

        # ③ 重备料回填后值跟着设备走（几何/备料变更入口）
        calls.clear()
        init_gplusk_ekin_kb(session, [upf], SI_SPECIES_INDEX, SI_POSITIONS_BOHR, k_cart)
        refilled = session.kb_p(0)
        assert calls == [(shape, refilled.nbytes)], f"重备料后须重传一次（实测 {calls}）"
        assert np.any(refilled)

        # ④ 重 setup（几何变更入口）⇒ 缓存槽清空 + 版本键 bump
        version_before = int(workspace.kb_p_host_version)
        session.setup(np.asarray(cell).ravel(), cutoff, k_cart)
        assert int(workspace.kb_p_host_version) > version_before
        assert workspace.kb_p_host_slots == [], "重 setup 须清空 kb_p host 快照槽"


def test_guard_consumes_resident_wfc_without_h2d(monkeypatch) -> None:
    """A2：guard 消费驻留 wfc（无 (nband, ng) H2D）；快照恰 wfc+hpsi_apply 各一次。"""
    import cupy

    with gpu_session() as session:
        _prepare_kb(session)
        init_wfc(session, 0, SI_NBAND)
        ng = int(session.map_wave(0).ngmax)
        band_shape = (int(SI_NBAND), int(ng))
        h2d: list = []
        d2h: list = []
        real_asarray = cupy.asarray
        real_asnumpy = cupy.asnumpy

        def spy_asarray(obj, *args, **kwargs):
            if isinstance(obj, np.ndarray) and tuple(np.asarray(obj).shape) == band_shape:
                h2d.append(band_shape)
            return real_asarray(obj, *args, **kwargs)

        def spy_asnumpy(array):
            if tuple(array.shape) == band_shape:
                d2h.append(band_shape)
            return real_asnumpy(array)

        monkeypatch.setattr(cupy, "asarray", spy_asarray)
        monkeypatch.setattr(cupy, "asnumpy", spy_asnumpy)
        _evals, _status, _bypass, _converged, _residual, _niter = solve_warm(
            session, 0, nband=SI_NBAND, expansion_factor=SI_EXPANSION
        )
        assert h2d == [], f"guard 不得把 ψ host 快照 H2D 回传（旧路往返）实测 {len(h2d)} 次"
        assert len(d2h) == 2, (
            f"guard 大表 D2H 应恰为 wfc + hpsi_apply 各一次（无别名刷新二次传）实测 {len(d2h)}"
        )


def test_rayleigh_ritz_single_evals_transfer(monkeypatch) -> None:
    """A3：evals 只做一次 D2H；两返回值同值且彼此独立。"""
    import cupy

    with gpu_session() as session:
        _prepare_kb(session)
        init_wfc(session, 0, SI_NBAND)
        session.hpsi(0)
        calls: list = []
        _spy_asnumpy(cupy, monkeypatch, calls, target_shape=(int(SI_NBAND),))
        status, evals, evals_all, evecs = session.rayleigh_ritz(0, SI_NBAND)
        assert status == _core.binding.RayleighRitzStatus.OK
        assert len(calls) == 1, f"evals 应恰一次 D2H（旧路两次），实测 {calls}"
        assert np.array_equal(evals, evals_all), "evals_all 与 evals 同值契约不变"
        assert evals is not evals_all, "两返回值须为独立数组"
        assert evecs.shape == (int(SI_NBAND), int(SI_NBAND))
