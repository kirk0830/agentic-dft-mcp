"""wave-26/N2：GPU 轨 psinkr device 惰性块（s=1 命中路免每 act 一次 cuFFT iFFT）。

构型（阶段 A：正交胞＋Γ-only＋nspin1＋lda_pz＋单物种）：与 G6c 同（Si.pz-n-nc 单原子 8 Bohr
立方胞，cutoff 1 Ha）。覆盖硬门（计量法禁计时 ADR-0075 D6）：

1. **同 wfc_version 重复 kb act s=1 命中路 ifft_count 不变**（零重 iFFT）；wfc_version bump
   / ``invalidate_psinkr`` ⇒ 重建 ``ifft_count`` +1。
2. **数值逐位不变**：缓存命中结果 tobytes == 每 act iFFT（``_psi_field_device``）结果 tobytes
   （同 iFFT 结果缓存，禁机器精度宣称）；GPU psinkr vs CPU threads psinkr ≤1e-12（ADR-0069 D1）。
3. **缓存失效正确**：``push_wfc`` / ``accept_wfc`` / eigensolve OK ⇒ wfc_version bump ⇒ 旧缓存
   作废（``psinkr_ready`` False，禁静默陈旧）；``invalidate_psinkr`` 显式作废；setup/clean 重置。
4. **显存**：psinkr device 槽 ``(nbands, npt)`` O(npt) 禁 ng×ng、``vram_bytes`` 记账、惰性首消费建。
5. **agent 显式缝**：ensure_psinkr/psinkr/push_psinkr/invalidate_psinkr/descriptor；标签失配读
   重算非错误、写回显式 ``RuntimeError``。

导入顺序：``numpy`` 先于 ``adm``。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from gpu_cases import Session, gpu_only, gpu_session

from adm.io import read_upf
from adm.session import (
    init_box_cache,
    init_gplusk_ekin_kb,
    init_kbproj_vloc_core_tables,
    init_pwproj_tables,
    set_positions_charges,
)
from adm.session._expression_box import kb_box_spherical, kb_box_uniform
from adm.session._gpu.box_vloc_act import _psi_field_device

pytestmark = gpu_only

DATA = Path(__file__).resolve().parents[2] / "data" / "Si.pz-n-nc.UPF"
LATTICE = 8.0
CUTOFF = 1.0
RC = 2.5
ETA = 15.0
ORDERS = (6, 7)
NBAND = 3
POSITIONS = np.array([[4.0, 4.0, 4.0]], dtype=np.float64)
CHARGES = np.array([4.0], dtype=np.float64)
SPECIES_INDEX = np.zeros(1, dtype=np.int32)
TOL = 1e-12


@pytest.fixture(scope="module")
def si_upf() -> dict:
    return read_upf(str(DATA))


def _prepare(session: Session, upf: dict, *, spherical: bool = False) -> None:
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
    extra: dict[str, object] = {}
    if spherical:
        extra |= {"spherical_radial_order": ORDERS[0], "spherical_angular_order": ORDERS[1]}
    session.allocate_boxes(np.array([RC], dtype=np.float64), eta=ETA, **extra)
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


def _slot(workspace):
    """当前 psinkr device 槽（``_data["psinkr"]``；未建 None）。"""
    return workspace._data.get("psinkr")


def _count_ifft(monkeypatch) -> dict[str, int]:
    """包 ``cupy.fft.ifftn`` 计数（计量法；cuFFT 单次调用 = 一次 iFFT）。"""
    import cupy as cupy_mod  # noqa: PLC0415

    calls = {"ifftn": 0}
    real = cupy_mod.fft.ifftn

    def counted(*args, **kwargs):
        calls["ifftn"] += 1
        return real(*args, **kwargs)

    monkeypatch.setattr(cupy_mod.fft, "ifftn", counted)
    return calls


# --------------------------------------------------------------- 门：命中零 iFFT／bump／失效


def test_gpu_psinkr_kb_hit_zero_ifft_bump_invalidate(si_upf: dict, monkeypatch) -> None:
    """同 wfc_version 重复 kb act s=1 命中路 ifft_count 不变；bump/invalidate ⇒ 重建 +1。"""
    with gpu_session() as gpu:
        _prepare(gpu, si_upf, spherical=True)
        owner = gpu._impl
        workspace = owner._open_workspace()
        descriptor = gpu.box_cache_descriptor()
        assert int(descriptor["stencil_grid_refine"]) == 1  # 阶段 A s=1
        shape, npt, rows = _geometry(gpu)
        psi = _wave(gpu, NBAND, 20261222)
        # 惰性（首消费建）：setup 后无 psinkr 槽
        assert "psinkr" not in workspace._data
        before = gpu.psinkr_descriptor()
        assert before["ready"] is False and before["ik"] is None and before["bytes"] == 0
        assert int(before["ifft_count"]) == 0
        vram_before = int(workspace.vram_bytes())
        gpu.push_wfc(0, psi)
        calls = _count_ifft(monkeypatch)
        # 首消费：psinkr 惰性块建一次（1 次 cuFFT iFFT），slot O(npt) 入 vram 记账
        out_one = kb_box_uniform(gpu, 0, psi, shape, npt, rows)
        assert calls["ifftn"] == 1
        after = gpu.psinkr_descriptor()
        assert after["ready"] is True and after["ik"] == 0 and after["iband"] == 0
        version_one = int(after["wfc_version"])
        assert version_one == 1 and int(after["wfc_version_current"]) == version_one
        assert int(after["nbands"]) == NBAND and int(after["ifft_count"]) == 1
        assert tuple(after["grid_shape"]) == shape and int(after["npt"]) == npt
        slot = _slot(workspace)
        slot_bytes = NBAND * npt * 16
        assert tuple(slot.shape) == (NBAND, npt) and int(slot.nbytes) == slot_bytes
        assert int(after["bytes"]) == slot_bytes
        assert int(workspace.vram_bytes()) == vram_before + slot_bytes
        # 同 wfc_version 重复：零重 iFFT（ifft_count 不变），结果逐位相同
        out_two = kb_box_uniform(gpu, 0, psi, shape, npt, rows)
        assert calls["ifftn"] == 1
        assert int(gpu.psinkr_descriptor()["ifft_count"]) == 1
        assert out_one.tobytes() == out_two.tobytes()
        # 同批球格点 act 共享同一块：零 iFFT
        spherical_one = kb_box_spherical(gpu, 0, psi, shape, npt, rows)
        assert calls["ifftn"] == 1
        # 缓存命中 vs 每 act iFFT 结果逐位相等（同 iFFT 结果缓存，禁机器精度宣称）
        batch_dev = workspace.cupy.asarray(psi)
        before_ref = calls["ifftn"]
        per_act = _psi_field_device(owner, workspace, 0, batch_dev, descriptor)
        assert calls["ifftn"] == before_ref + 1  # 参考路本身是每 act 一次 iFFT
        assert (
            workspace.cupy.asnumpy(slot).tobytes()
            == workspace.cupy.asnumpy(per_act).tobytes()
        )
        rebuilt_calls = calls["ifftn"]
        # wfc_version bump（push_wfc）⇒ 旧缓存作废（ready False）、kb act 重建 +1
        gpu.push_wfc(0, psi)
        assert gpu.psinkr_ready is False
        stale = gpu.psinkr_descriptor()
        assert stale["ready"] is False
        assert int(stale["wfc_version_current"]) == version_one + 1
        out_three = kb_box_uniform(gpu, 0, psi, shape, npt, rows)
        assert calls["ifftn"] == rebuilt_calls + 1
        assert int(gpu.psinkr_descriptor()["ifft_count"]) == 2
        assert out_three.tobytes() == out_one.tobytes()
        # invalidate_psinkr 显式作废 ⇒ 槽丢弃 + 重建 +1，数值逐位不变
        gpu.invalidate_psinkr(0)
        assert gpu.psinkr_ready is False and _slot(workspace) is None
        assert calls["ifftn"] == rebuilt_calls + 1
        spherical_two = kb_box_spherical(gpu, 0, psi, shape, npt, rows)
        assert calls["ifftn"] == rebuilt_calls + 2
        assert int(gpu.psinkr_descriptor()["ifft_count"]) == 3
        assert spherical_two.tobytes() == spherical_one.tobytes()
        print(
            f"GPU_N2 hit_zero_ifft ifft={calls['ifftn']} ifft_count="
            f"{int(gpu.psinkr_descriptor()['ifft_count'])} slot_bytes={slot_bytes} "
            f"vram_delta={int(workspace.vram_bytes()) - vram_before} npt={npt} "
            f"ng={int(np.asarray(gpu.map_wave(0).g_index_glb).size)}"
        )


def test_gpu_psinkr_dirty_events_accept_and_reset(si_upf: dict, monkeypatch) -> None:
    """accept_wfc / eigensolve OK ⇒ wfc_version bump；setup/clean 重置槽与计数。"""
    import adm.session._gpu.hotops as hotops_mod  # noqa: PLC0415

    with gpu_session() as gpu:
        _prepare(gpu, si_upf, spherical=True)
        owner = gpu._impl
        workspace = owner._open_workspace()
        shape, npt, rows = _geometry(gpu)
        psi = _wave(gpu, NBAND, 20261223)
        gpu.push_wfc(0, psi)
        block = gpu.ensure_psinkr(0, 0)
        assert block.shape == (npt,) and int(gpu.psinkr_descriptor()["ifft_count"]) == 1
        version = int(gpu.psinkr_descriptor()["wfc_version_current"])
        # accept_wfc：换 front 指针 ⇒ bump，旧块失效
        psi_two = _wave(gpu, NBAND, 20261224)
        workspace.array("wfc_back", 0)[...] = workspace.cupy.asarray(psi_two)
        gpu.accept_wfc(0)
        assert int(gpu.psinkr_descriptor()["wfc_version_current"]) == version + 1
        assert gpu.psinkr_ready is False
        recomputed = gpu.psinkr()  # 标签失配 ⇒ 用记录标签重算（非错误）
        assert recomputed.shape == block.shape and gpu.psinkr_ready is True
        assert int(gpu.psinkr_descriptor()["ifft_count"]) == 2
        # eigensolve OK 内部 accept_wfc（假 davidson 仅走 accept 脏事件，不跑数值核）
        cupy = workspace.cupy
        band = int(gpu.wfc(0).shape[1])

        def fake_davidson(apply_h, initial, nband, kinetic, **kwargs):
            del apply_h, kinetic, kwargs
            kept = initial.copy()
            evals = cupy.asarray(np.linspace(0.1, 0.2, nband))
            residual = cupy.full(nband, 1e-8, dtype=cupy.float64)
            return evals, kept, kept, 3, cupy.ones(nband, dtype=cupy.bool_), residual

        monkeypatch.setattr(hotops_mod, "davidson_gpu", fake_davidson)
        status, converged, niter, residual_norms = gpu.eigensolve(0, NBAND, 1e-6, 10, 2, 32)
        assert str(getattr(status, "name", "")) == "OK"
        assert bool(np.all(converged)) and int(niter) == 3 and band > 0
        bumped = int(gpu.psinkr_descriptor()["wfc_version_current"])
        assert bumped == version + 2 and gpu.psinkr_ready is False
        # setup 重入重置：槽/标签/ifft_count 归零、wfc 版本表清空
        gpu.setup((np.eye(3) * LATTICE).ravel(), CUTOFF, np.zeros((1, 3)))
        reset = gpu.psinkr_descriptor()
        assert reset["ready"] is False and reset["ik"] is None and reset["bytes"] == 0
        assert int(reset["ifft_count"]) == 0 and reset["wfc_version_current"] is None
        assert "psinkr" not in workspace._data
        assert gpu.eigensolve_ready is False
        _prepare(gpu, si_upf, spherical=True)
        fresh = gpu.psinkr_descriptor()
        assert fresh["ready"] is False and int(fresh["ifft_count"]) == 0
        assert fresh["wfc_version_current"] is None
        gpu.push_wfc(0, psi)
        gpu.ensure_psinkr(0, 0)
        assert int(gpu.psinkr_descriptor()["wfc_version_current"]) == 1
        assert int(gpu.psinkr_descriptor()["ifft_count"]) == 1
        gpu.clean()
        # clean 后槽与计数清零；就绪位 False（不抛）
        assert gpu.closed is True
        gone = gpu.psinkr_descriptor()
        assert gone["ready"] is False and gone["ik"] is None and int(gone["ifft_count"]) == 0
        assert gpu.psinkr_ready is False
        print(
            f"GPU_N2 dirty_events version={version}->{bumped} setup_reset_ifft="
            f"{int(reset['ifft_count'])} clean_bytes={int(gone['bytes'])} shape={shape} "
            f"rows={int(rows.size)}"
        )


# --------------------------------------------------------------- 门：agent 显式缝与显存


def test_gpu_psinkr_agent_seam_and_vram(si_upf: dict) -> None:
    """6 个 psinkr 访问器＋标签守卫＋写回保留＋槽 O(npt) 显存记账。"""
    with gpu_session() as gpu:
        _prepare(gpu, si_upf, spherical=True)
        owner = gpu._impl
        workspace = owner._open_workspace()
        descriptor = gpu.box_cache_descriptor()
        shape, npt, rows = _geometry(gpu)
        psi = _wave(gpu, NBAND, 20261225)
        ng = int(np.asarray(gpu.map_wave(0).g_index_glb).size)
        assert gpu.psinkr_ready is False
        with pytest.raises(RuntimeError, match="ensure_psinkr"):
            gpu.psinkr()
        with pytest.raises(RuntimeError, match="ensure_psinkr"):
            gpu.push_psinkr(np.zeros(npt, dtype=np.complex128))
        gpu.push_wfc(0, psi)
        with pytest.raises(ValueError, match="ik="):
            gpu.ensure_psinkr(1, 0)
        with pytest.raises(ValueError, match="iband="):
            gpu.ensure_psinkr(0, NBAND)
        # ensure 单带：与同带 _psi_field_device iFFT 结果逐位相等
        single_dev = workspace.cupy.asarray(psi[1:2])
        per_act = _psi_field_device(owner, workspace, 0, single_dev, descriptor)
        got_one = gpu.ensure_psinkr(0, 1)
        assert got_one.shape == (npt,)
        assert got_one.tobytes() == workspace.cupy.asnumpy(per_act)[0].tobytes()
        one = gpu.psinkr_descriptor()
        assert one["ready"] is True and one["ik"] == 0 and one["iband"] == 1
        assert int(one["nbands"]) == 1 and int(one["ifft_count"]) == 1
        assert int(one["bytes"]) == npt * 16
        vram_before = int(workspace.vram_bytes())
        # 同标签重复 ensure：零 iFFT
        again = gpu.ensure_psinkr(0, 1)
        assert again.tobytes() == got_one.tobytes()
        assert int(gpu.psinkr_descriptor()["ifft_count"]) == 1
        # 全批 kb act：缓存区间 [1,2) 不覆盖 [0,3) ⇒ 重建批块（nbands×npt），vram 记账
        kb_box_uniform(gpu, 0, psi, shape, npt, rows)
        batch = gpu.psinkr_descriptor()
        assert int(batch["nbands"]) == NBAND and int(batch["ifft_count"]) == 2
        assert int(batch["bytes"]) == NBAND * npt * 16
        assert int(workspace.vram_bytes()) == vram_before + (NBAND - 1) * npt * 16
        # 批块覆盖单带请求 ⇒ ensure_psinkr(0,1) 零 iFFT 直取同一批块行
        inside = gpu.ensure_psinkr(0, 1)
        assert inside.tobytes() == got_one.tobytes()
        assert int(gpu.psinkr_descriptor()["ifft_count"]) == 2
        # push_psinkr：显式写回 device 槽（标签不变、不重算）
        written = np.zeros(NBAND * npt, dtype=np.complex128)
        written[0] = 1.0 + 2.0j
        echoed = gpu.push_psinkr(written)
        assert echoed.tobytes() == written.tobytes()
        assert workspace.cupy.asnumpy(_slot(workspace)).tobytes() == written.tobytes()
        assert gpu.psinkr_descriptor()["ready"] is True
        assert int(gpu.psinkr_descriptor()["ifft_count"]) == 2
        assert gpu.psinkr().tobytes() == written.tobytes()
        with pytest.raises(ValueError, match="push_psinkr 长度"):
            gpu.push_psinkr(np.zeros(npt, dtype=np.complex128))
        # 写回后 wfc 写点 ⇒ 版本失配 ⇒ push 显式拒（禁静默陈旧）；读走重算非错误
        gpu.push_wfc(0, psi)
        assert gpu.psinkr_ready is False
        with pytest.raises(RuntimeError, match="wfc_version"):
            gpu.push_psinkr(written)
        batch_dev = workspace.cupy.asarray(psi)
        per_act = _psi_field_device(owner, workspace, 0, batch_dev, descriptor)
        rebuilt = gpu.psinkr()
        assert rebuilt.tobytes() == workspace.cupy.asnumpy(per_act).tobytes()
        assert gpu.psinkr_ready is True
        assert int(gpu.psinkr_descriptor()["ifft_count"]) == 3
        # invalidate 全 k：槽丢弃、版本全 bump、vram 回落
        before_inv = int(workspace.vram_bytes())
        gpu.invalidate_psinkr()
        assert _slot(workspace) is None
        assert gpu.psinkr_ready is False
        assert int(workspace.vram_bytes()) == before_inv - NBAND * npt * 16
        slot_shape = (int(batch["nbands"]), int(batch["npt"]))
        assert slot_shape == (NBAND, npt)  # O(nbands·npt) 实空间场，非 ng×ng 稠密
        assert npt == int(shape[0]) * int(shape[1]) * int(shape[2])
        print(
            f"GPU_N2 seam ifft_count=3 slot={slot_shape} slot_bytes={NBAND * npt * 16} "
            f"npt={npt} ng={ng} vram_before={vram_before} vram_after_inv="
            f"{int(workspace.vram_bytes())}"
        )


# --------------------------------------------------------------- 门：跨轨数值


def test_gpu_psinkr_matches_cpu_tracks(si_upf: dict) -> None:
    """GPU psinkr（C-order）vs CPU threads psinkr（slab，桥接后）与 kb box act 命中路 ≤1e-12。"""
    cpu = Session()
    try:
        _prepare(cpu, si_upf, spherical=True)
        with gpu_session() as gpu:
            _prepare(gpu, si_upf, spherical=True)
            shape, npt, rows = _geometry(gpu)
            psi = _wave(gpu, NBAND, 20261226)
            cpu.push_wfc(0, psi)
            gpu.push_wfc(0, psi)
            gpu_band = gpu.ensure_psinkr(0, 0)
            cpu_band = np.asarray(cpu.ensure_psinkr(0, 0), dtype=np.complex128).reshape(-1)
            gpu_grid = gpu_band.reshape(shape)
            cpu_grid = cpu_band.reshape(shape[::-1]).transpose(2, 1, 0)
            grid_relative = _relative(gpu_grid, cpu_grid)
            got_gpu = kb_box_uniform(gpu, 0, psi, shape, npt, rows)
            got_cpu = kb_box_uniform(cpu, 0, psi, shape, npt, rows)
            uniform_relative = _relative(got_gpu, got_cpu)
            sph_gpu = kb_box_spherical(gpu, 0, psi, shape, npt, rows)
            sph_cpu = kb_box_spherical(cpu, 0, psi, shape, npt, rows)
            spherical_relative = _relative(sph_gpu, sph_cpu)
            print(
                f"GPU_N2 cross psinkr_rel={grid_relative:.3e} "
                f"kb_uniform_rel={uniform_relative:.3e} "
                f"kb_spherical_rel={spherical_relative:.3e} npt={npt}"
            )
            assert grid_relative <= TOL
            assert uniform_relative <= TOL and spherical_relative <= TOL
    finally:
        cpu.close()


# --------------------------------------------------------------- 门：MCP 数据面（N2 余项①）


def test_gpu_psinkr_mcp_inspect_field_returns_real_snapshot(si_upf: dict) -> None:
    """wave-26/N2 余项①：GPU 会话上 MCP ``inspect_field("psinkr")`` 过 gate 返回真实数据。

    gate = ``usable_spec``（backends 加 GPU）；读取 = ``read_psinkr`` gpu 分派 host 快照。
    ensure 前错误指路 ``ensure_psinkr``（非旧 ``unreachable_field``）；ensure 后句柄 +
    shape/dtype + 内联数据与 ``session.psinkr()`` 逐位一致。
    """
    from adm.mcp import default_registry  # noqa: PLC0415
    from adm.mcp._tools_data import inspect_field, push_field  # noqa: PLC0415

    with gpu_session() as gpu:
        _prepare(gpu, si_upf, spherical=True)
        table = default_registry()
        session_id = table.adopt(gpu)
        try:
            before = inspect_field(session_id, "psinkr")
            assert before["error"]["code"] == "primitive_error", before.get("error")
            assert "ensure_psinkr" in before["error"]["message"]
            psi = _wave(gpu, NBAND, 20261227)
            pushed = push_field(session_id, "wfc", psi, kpoint=0)
            assert "error" not in pushed, pushed.get("error")
            gpu.ensure_psinkr(0, 0)
            after = inspect_field(session_id, "psinkr")
            assert "error" not in after, after.get("error")
            assert after["handles"]["psinkr"] == f"buf://session/{session_id}/psinkr"
            npt = int(gpu.ngrid_x) * int(gpu.ngrid_y) * int(gpu.ngrid_z)
            assert after["format"]["shape"] == [npt]
            assert after["format"]["dtype"] == "complex128"
            assert after["data"] is not None
            snapshot = np.asarray(gpu.psinkr(), dtype=np.complex128)
            assert np.array_equal(np.asarray(after["data"]["real"]), snapshot.real)
            assert np.array_equal(np.asarray(after["data"]["imag"]), snapshot.imag)
            print(
                f"GPU_N2 MCP_psinkr npt={npt} shape={after['format']['shape']} "
                f"ng={int(np.asarray(gpu.map_wave(0).g_index_glb).size)}"
            )
        finally:
            table.close(session_id)
