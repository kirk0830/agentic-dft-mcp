"""K4：GPU 接口批 Phase 2（ADR-0080 A4 批量 evals join＋§3b guard hpsi 复用）的计数/契约门。

钉五件事（全部计数法与逐位相等，**禁计时断言**，沿 K2 普查口径）：

1. **A4 ``solve_warm`` 可选参**：缺省 ``fetch_evals=True`` ＝既有行为（返回 evals 副本、恰一次
   D2H）；``fetch_evals=False`` 不做 k 尾 D2H、第 0 位为 ``None``（evals 留驻留槽）。
2. **A4 join 批量**：``read_evals_batch`` 一次 D2H 取全 k，与逐 k ``evals(ik)`` 副本**逐位同**；
   各 ik 独立、caller-owned、不被后续写入刷新（副本口径，无隐式 live alias）。
3. **§3b hpsi 复用**：``eigensolve(hpsi_ready=True)`` 在 GPU 轨少一次 ``Hψ`` 算子应用
   （守卫算过一次 ⇒ 首轮免重算），数值与 ``hpsi_ready=False`` **逐位同**；表达式非默认 ⇒
   诚实回退重算（不复用表达式路的 ``hpsi``）。
4. **公开面同形**：``eigensolve`` 的 ``hpsi_ready`` 在三轨／facade 上参数名/种类/默认值一致
   （缺省 False ＝现行为；threads/MPI 诚实回退重算）。
5. **驻留只读**：复用只读 ``hpsi_apply(ik)``，前后逐位不变（不改驻留槽）。
"""

from __future__ import annotations

import inspect

import numpy as np
import pytest
from gpu_cases import GpuSession, ThreadsSession, gpu_only, gpu_session, si_setup_args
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
from adm.session._evals_batch import read_evals_batch
from adm.session._warmstart import solve_warm

pytestmark = gpu_only


def _prepare(session, kmesh: tuple[int, int, int] = (2, 2, 2)) -> None:
    """setup + 四组备料 + 驻留 KB 链（多 k 网格，``kb_p`` 设备槽由 ``pwproj`` 路填好）。"""
    upf = read_upf(PP_PATH)
    cell, cutoff, k_cart = si_setup_args(kmesh)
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


def _capture_asnumpy(cupy, monkeypatch, record: list, shape: tuple) -> None:
    """包 ``cupy.asnumpy`` 记录形状匹配 ``shape`` 的 D2H 次数。"""
    real = cupy.asnumpy

    def spy(array):
        if tuple(array.shape) == shape:
            record.append((tuple(array.shape), int(array.nbytes)))
        return real(array)

    monkeypatch.setattr(cupy, "asnumpy", spy)


def _evals_snapshot_counter(monkeypatch) -> list:
    """包 ``GpuSession._snapshot`` 记 ``evals`` 快照次数（K2 count 驱动同一口径）。"""
    from adm.session._gpu.session import GpuSession

    calls: list = []
    real = GpuSession._snapshot

    def counting(self, name, index=None):
        if name == "evals":
            calls.append(-1 if index is None else int(index))
        return real(self, name, index)

    monkeypatch.setattr(GpuSession, "_snapshot", counting)
    return calls


def test_solve_warm_fetch_evals_default_and_false(monkeypatch) -> None:
    """A4：缺省取副本（一次 D2H）；``fetch_evals=False`` 零 k 尾 D2H 且第 0 位为 None。"""
    with gpu_session() as session:
        _prepare(session)
        band_shape = (int(SI_NBAND),)
        snapshot_calls = _evals_snapshot_counter(monkeypatch)
        init_wfc(session, 0, SI_NBAND)
        evals, _status, _bypass, _converged, _residual, _niter = solve_warm(
            session, 0, nband=SI_NBAND, expansion_factor=SI_EXPANSION
        )
        assert evals is not None and evals.shape == band_shape
        assert snapshot_calls == [0], (
            f"缺省 fetch_evals=True 恰一次 evals 快照（k=0），实测 {snapshot_calls}"
        )

        snapshot_calls.clear()
        init_wfc(session, 0, SI_NBAND)
        evals_none, _status2, _bypass2, _converged2, _residual2, _niter2 = solve_warm(
            session,
            0,
            nband=SI_NBAND,
            expansion_factor=SI_EXPANSION,
            fetch_evals=False,
        )
        assert evals_none is None, "fetch_evals=False 第 0 位须为 None（显式哨兵，非隐藏状态）"
        assert snapshot_calls == [], (
            f"fetch_evals=False 不得做 k 尾 evals 快照/D2H（实测 {snapshot_calls}）"
        )
        # evals 仍驻留且可取（agent 显式数据面 evals(ik) 语义零改）
        resident = np.array(session.evals(0))
        assert resident.shape == band_shape and np.all(np.isfinite(resident))


def test_read_evals_batch_single_d2h_and_bitwise_equal(monkeypatch) -> None:
    """A4：批量一次 D2H 取全 k，与逐 k 副本逐位同；各 k 独立、不随写刷新。"""
    import cupy

    with gpu_session() as session:
        _prepare(session)
        nk = int(session.nk)
        assert nk > 1, f"本用例须多 k 网格（实测 nk={nk}）"
        for ik in range(nk):
            init_wfc(session, ik, SI_NBAND)
            solve_warm(
                session,
                ik,
                nband=SI_NBAND,
                expansion_factor=SI_EXPANSION,
                fetch_evals=False,
            )
        per_k = [np.array(session.evals(ik))[: int(SI_NBAND)] for ik in range(nk)]
        calls: list = []
        _capture_asnumpy(cupy, monkeypatch, calls, (nk, int(SI_NBAND)))
        batch = read_evals_batch(session, SI_NBAND)
        assert len(calls) == 1, f"join 批量须恰一次 D2H（旧路 nk 次），实测 {calls}"
        assert len(batch) == nk
        for ik in range(nk):
            assert batch[ik].tobytes() == per_k[ik].tobytes(), (
                f"k={ik} 批量值须与逐 k 副本逐位同"
            )
        assert all(batch[i] is not batch[j] for i in range(nk) for j in range(i + 1, nk))

        # caller-owned 副本：改返回数组不污染其它 k 与驻留槽；后续写入不刷新旧副本（副本口径）
        before = np.array(batch[0], copy=True)
        batch[0][:] = 123.0
        assert np.array_equal(batch[1], per_k[1]), "改 k=0 副本不得污染 k=1"
        assert np.array_equal(np.asarray(session.evals(0)), per_k[0]), "改副本不得污染驻留槽"
        fresh = read_evals_batch(session, SI_NBAND)
        session.push_evals(0, np.full(int(SI_NBAND), 7.0))
        assert fresh[0].tobytes() == before.tobytes(), "已交出的副本不得被后续写入就地刷新"


def _hpsi_application_counter(monkeypatch) -> list:
    """包 ``_gpu/session.hpsi_cupy`` 记录每算子应用一次（K2 segments 同一口径）。"""
    import adm.session._gpu.session as gpu_session_module

    count: list = []
    real = gpu_session_module.hpsi_cupy

    def counting(*args, **kwargs):
        count.append(tuple(args[0].shape))
        return real(*args, **kwargs)

    monkeypatch.setattr(gpu_session_module, "hpsi_cupy", counting)
    return count


def test_eigensolve_hpsi_ready_skips_one_hpsi_bitwise_equal(monkeypatch) -> None:
    """§3b：``hpsi_ready=True`` 少一次 ``Hψ`` 应用，结果与 ``hpsi_ready=False`` 逐位同。"""
    with gpu_session() as session:
        _prepare(session)
        ngmax = int(session.map_wave(0).ngmax)
        count = _hpsi_application_counter(monkeypatch)

        init_wfc(session, 0, SI_NBAND)
        session.hpsi(0)  # guard 语义：驻留 hpsi_apply = 当前 front 的 Hψ
        applied_before = np.array(session.hpsi_apply(0), copy=True)
        count.clear()
        status_ready, _converged_ready, niter_ready, _residual_ready = session.eigensolve(
            0, SI_NBAND, 1e-10, 100, SI_EXPANSION, ngmax, hpsi_ready=True
        )
        reused_calls = len(count)
        evals_ready = np.array(session.evals(0), copy=True)
        wfc_ready = np.array(session.wfc(0), copy=True)
        assert status_ready == _core.binding.DavidsonStatus.OK
        assert np.array_equal(
            np.asarray(session.hpsi_apply(0)), applied_before
        ), "复用只读 hpsi_apply：驻留槽前后须逐位不变"

        init_wfc(session, 0, SI_NBAND)
        session.hpsi(0)
        count.clear()
        status_plain, _converged_plain, niter_plain, _residual_plain = session.eigensolve(
            0, SI_NBAND, 1e-10, 100, SI_EXPANSION, ngmax, hpsi_ready=False
        )
        plain_calls = len(count)
        assert status_plain == status_ready
        assert plain_calls == reused_calls + 1, (
            f"复用须恰省一次 Hψ 应用（hpsi_ready=False {plain_calls} vs True {reused_calls}）"
        )
        assert int(niter_ready) == int(niter_plain), "迭代数不变（数值轨迹逐位同）"
        assert evals_ready.tobytes() == np.asarray(session.evals(0)).tobytes(), "evals 逐位同"
        assert wfc_ready.tobytes() == np.asarray(session.wfc(0)).tobytes(), "wfc 逐位同"


def test_eigensolve_hpsi_ready_recomputes_when_expression_edited(monkeypatch) -> None:
    """§3b：算符表达式非默认 ⇒ 诚实回退重算（不复用），结果与 ``hpsi_ready=False`` 逐位同。"""
    with gpu_session() as session:
        _prepare(session)
        ngmax = int(session.map_wave(0).ngmax)
        count = _hpsi_application_counter(monkeypatch)
        session.edit_operator_expression("remove", name="kb")

        init_wfc(session, 0, SI_NBAND)
        count.clear()
        session.eigensolve(0, SI_NBAND, 1e-10, 100, SI_EXPANSION, ngmax, hpsi_ready=True)
        edited_calls = len(count)
        evals_edited = np.array(session.evals(0), copy=True)

        init_wfc(session, 0, SI_NBAND)
        count.clear()
        session.eigensolve(0, SI_NBAND, 1e-10, 100, SI_EXPANSION, ngmax, hpsi_ready=False)
        assert len(count) == edited_calls, "表达式非默认时不得复用（须照常重算首轮 Hψ）"
        assert evals_edited.tobytes() == np.asarray(session.evals(0)).tobytes()
        session.edit_operator_expression("reset")


def _parameter_table(member: object) -> list[tuple[str, object, object]]:
    return [
        (item.name, item.kind, item.default)
        for item in inspect.signature(member).parameters.values()  # type: ignore[arg-type]
    ]


def test_eigensolve_hpsi_ready_signature_same_across_tracks() -> None:
    """契约：``hpsi_ready`` 关键字位默认 False（＝现行为），三轨同形。"""
    threads = _parameter_table(ThreadsSession.eigensolve)
    gpu = _parameter_table(GpuSession.eigensolve)
    assert gpu == threads, f"gpu 与 threads 的 eigensolve 签名不一致：{gpu} vs {threads}"
    tail = [item for item in threads if item[0] == "hpsi_ready"]
    assert tail, "eigensolve 须有可选参 hpsi_ready"
    assert tail[0][2] is False, "hpsi_ready 缺省须为 False（＝现行为）"
    assert tail[0][1] is inspect.Parameter.KEYWORD_ONLY
