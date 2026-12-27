"""wave-36/N3c（G1/G2/G5）：device PBE 多物种（C+Si）E/势整装与 D5 搬运计量门。

夹具：C+Si 两物种（``C_ONCV_PBE-1.0.upf`` / ``Si_ONCV_PBE-1.0.upf``，两 ONCV PBE 均无 NLCC 段；
仓内仅这两个 PBE UPF，H 无 PBE UPF 故多物种 PBE 夹具必 C+Si），14 Bohr 正交胞、Γ-only。
复用 ``box_multispecies_cases``（make_config / species_facts / stage_session / scatter_*），
门为固定密度 device-vs-host 对拍（threads host 路，libxc 7.2.1 同版本），非全 SCF 收敛环。

覆盖硬门（镜像 N3b ``test_gpu_device_pbe.py`` :329/:370/:451/:540 单物种门）：

1. **G1** ``pbe × nspin1 × 多物种(C+Si)`` 整势 device 支 vs threads host：``rho_g``/``vh_g``/
   ``vloc_g``/``exc``/``vxc``/驻留槽 ≤1e-12，meta ``xc="pbe"``。
2. **G2** ``pbe × nspin2 × 多物种(C+Si)`` 同口径（逐通道＋``spin_index`` 选槽）；采用**显式自旋
   极化**（ζ∈[0,0.6]，镜像 N3b :370），非 ζ=0 播种；ζ=0 对称化（D14）同源性由 G4 闭壳层门钉住。
3. **G5** D5 搬运计量门多物种延伸：``_store=1``、host 快照 0/0、精确 ``asnumpy``/``asarray``
   尺寸＋驻留显存。多物种 ``_vloc_device`` 逐物种上传小表（每物种 ``positions[atoms]`` 3 标量），
   ``asarray`` 多重集因此多一条小表，**尺寸集合 {3, npt} 不变**（实测记录见卡验收节）。

导入顺序：``numpy`` 先于 ``adm``（沿 ``gpu_cases`` 约定）；cupy 只在 GPU 真轨函数内导入。
"""

from __future__ import annotations

import numpy as np
import pytest
from box_multispecies_cases import (
    PP_C_PBE,
    PP_SI_PBE,
    TOL,
    make_config,
    scatter_g_fields,
    scatter_vxc,
    species_facts,
    stage_session,
)
from gpu_cases import Session, gpu_only, gpu_session

from adm.scf.input import prepare_input
from adm.session import calc_vh_vloc_vxc
from adm.session._gpu.accessors import ViewAccessors
from adm.session._gpu.workspace import GpuWorkspace

pytestmark = gpu_only

LENGTH = 14.0
POSITIONS = np.array([[5.0, 7.2, 7.0], [8.5, 7.2, 7.0]])
PP_PATHS = [str(PP_C_PBE), str(PP_SI_PBE)]
SLOT_SCALARS = int(POSITIONS.size) // 2


def _relative(left: np.ndarray, right: np.ndarray) -> float:
    return float(np.linalg.norm(left - right) / max(float(np.linalg.norm(right)), 1e-300))


def _prepared(nspin: int) -> tuple[dict, dict]:
    """C+Si 多物种 PBE 的 ``(prepared, facts)``（``prepare_input`` 归一化＋夹具元数据）。"""
    config = make_config(["C", "Si"], POSITIONS, PP_PATHS, LENGTH, xc="pbe", nspin=nspin)
    prepared = prepare_input(config)
    return prepared, species_facts(prepared)


def _spin_density(rho: np.ndarray) -> np.ndarray:
    """价密度 → ζ(r) ∈ [0, 0.6] 的自旋分辨 ``(npt, 2)``（两通道处处为正）。"""
    polarization = 0.6 * rho / float(np.max(rho))
    spin_up = 0.5 * rho * (1.0 + polarization)
    return np.stack([spin_up, rho - spin_up], axis=-1)


# ------------------------------------------------------------------ G1 nspin1 整势直接门


def test_gpu_pbe_nspin1_multispecies_matches_host() -> None:
    """G1：pbe×nspin1×多物种(C+Si) device 整势 vs threads host ≤1e-12；meta ``xc="pbe"``。"""
    prepared, facts = _prepared(nspin=1)
    assert list(np.asarray(facts["species_index"]).tolist()) == [0, 1]
    assert len(facts["bags"]) == 2 and not np.any(facts["presence"])
    positions = np.asarray(prepared["atom_positions"], dtype=np.float64)
    cpu = Session()
    try:
        rho, _core = stage_session(cpu, prepared, facts, use_nlcc=False)
        cpu_total, cpu_exc, cpu_vxc = calc_vh_vloc_vxc(
            cpu, rho, facts["bags"], facts["species_index"], positions, xc="pbe"
        )
        cpu_fields = scatter_g_fields(cpu)
        cpu_slot = scatter_vxc(cpu)
        cpu_total = np.array(cpu_total, copy=True)
        cpu_exc = np.array(cpu_exc, copy=True)
        cpu_vxc = np.array(cpu_vxc, copy=True)
    finally:
        cpu.clean()
    with gpu_session() as gpu:
        stage_session(gpu, prepared, facts, use_nlcc=False)
        gpu_total, gpu_exc, gpu_vxc = calc_vh_vloc_vxc(
            gpu, rho, facts["bags"], facts["species_index"], positions, xc="pbe"
        )
        gaps = {
            name: _relative(np.asarray(getattr(gpu, name)()), cpu_fields[name])
            for name in ("rho_g", "vh_g", "vloc_g")
        }
        gap_exc = _relative(np.asarray(gpu_exc), cpu_exc)
        gap_vxc = _relative(np.asarray(gpu_vxc), cpu_vxc)
        slot_gap = _relative(np.asarray(gpu.vxc_grid(), dtype=np.float64), cpu_slot)
        print(
            f"GPU_PBE_MULTI_NSPIN1 gaps={gaps} exc_rel={gap_exc:.3e} "
            f"vxc_rel={gap_vxc:.3e} slot_rel={slot_gap:.3e}"
        )
        assert all(gap <= TOL for gap in gaps.values())
        assert gap_exc <= TOL and gap_vxc <= TOL and slot_gap <= TOL
        assert np.array_equal(np.asarray(gpu_total), cpu_total)
        meta = dict(gpu._vxc_state["meta"])
        assert meta["xc"] == "pbe" and meta["nspin"] == 1 and meta["spin_index"] is None


# ------------------------------------------------------------------ G2 nspin2 整势直接门


def test_gpu_pbe_nspin2_multispecies_matches_host() -> None:
    """G2：pbe×nspin2×多物种(C+Si) device 整势 vs host（逐通道）≤1e-12；槽按 ``spin_index``。"""
    prepared, facts = _prepared(nspin=2)
    positions = np.asarray(prepared["atom_positions"], dtype=np.float64)
    cpu = Session()
    try:
        rho, _core = stage_session(cpu, prepared, facts, use_nlcc=False)
        spin_rho = _spin_density(rho)
        cpu_total, cpu_exc, cpu_vxc = calc_vh_vloc_vxc(
            cpu, spin_rho, facts["bags"], facts["species_index"], positions,
            xc="pbe", spin_index=0,
        )
        cpu_fields = scatter_g_fields(cpu)
        cpu_slot = scatter_vxc(cpu)
        cpu_total = np.array(cpu_total, copy=True)
        cpu_exc = np.array(cpu_exc, copy=True)
        cpu_vxc = np.array(cpu_vxc, copy=True)
    finally:
        cpu.clean()
    with gpu_session() as gpu:
        stage_session(gpu, prepared, facts, use_nlcc=False)
        gpu_total, gpu_exc, gpu_vxc = calc_vh_vloc_vxc(
            gpu, spin_rho, facts["bags"], facts["species_index"], positions,
            xc="pbe", spin_index=0,
        )
        gaps = {
            name: _relative(np.asarray(getattr(gpu, name)()), cpu_fields[name])
            for name in ("rho_g", "vh_g", "vloc_g")
        }
        gap_exc = _relative(np.asarray(gpu_exc), cpu_exc)
        gap_vxc = _relative(np.asarray(gpu_vxc), cpu_vxc)
        channel_gaps = [
            _relative(np.asarray(gpu_vxc)[:, channel], cpu_vxc[:, channel])
            for channel in (0, 1)
        ]
        slot_gap = _relative(np.asarray(gpu.vxc_grid(), dtype=np.float64), cpu_slot)
        print(
            f"GPU_PBE_MULTI_NSPIN2 gaps={gaps} exc_rel={gap_exc:.3e} "
            f"vxc_rel={gap_vxc:.3e} ch={channel_gaps} slot_rel={slot_gap:.3e}"
        )
        assert all(gap <= TOL for gap in gaps.values())
        assert gap_exc <= TOL and gap_vxc <= TOL
        assert all(gap <= TOL for gap in channel_gaps)
        assert slot_gap <= TOL
        assert np.array_equal(np.asarray(gpu_total), cpu_total)
        assert float(
            np.max(np.abs(np.asarray(gpu_vxc)[:, 0] - np.asarray(gpu_vxc)[:, 1]))
        ) > 1e-4
        meta = dict(gpu._vxc_state["meta"])
        assert meta["xc"] == "pbe" and meta["nspin"] == 2
        _, _, gpu_vxc_1 = calc_vh_vloc_vxc(
            gpu, spin_rho, facts["bags"], facts["species_index"], positions,
            xc="pbe", spin_index=1,
        )
        assert _relative(np.asarray(gpu.vxc_grid(), dtype=np.float64), cpu_vxc[:, 1]) <= TOL
        assert _relative(np.asarray(gpu_vxc_1), cpu_vxc) <= TOL
        assert dict(gpu._vxc_state["meta"])["spin_index"] == 1


# ------------------------------------------------------------------ G5 D5 搬运计量门


def _install_meter(monkeypatch: pytest.MonkeyPatch, gpu: Session) -> tuple[dict, dict]:
    """安装 D5 搬运计量 spy（asnumpy/asarray 尺寸 / ``_store`` 计数 / 槽访问 / host 快照）。"""
    import cupy  # noqa: PLC0415

    calls: dict = {"asnumpy": [], "asarray": [], "store": 0, "slots": []}
    reads = {"rho_g": 0, "vloc_form_factor": 0}
    real_asnumpy = cupy.asnumpy
    real_asarray = cupy.asarray
    real_store = gpu._impl._store
    real_array = GpuWorkspace.array
    real_rho_g = ViewAccessors.rho_g
    real_form = ViewAccessors.vloc_form_factor

    def count_asnumpy(array, *args, **kwargs):
        calls["asnumpy"].append(int(array.size))
        return real_asnumpy(array, *args, **kwargs)

    def count_asarray(obj, *args, **kwargs):
        if not isinstance(obj, cupy.ndarray):
            calls["asarray"].append(int(np.asarray(obj).size))
        return real_asarray(obj, *args, **kwargs)

    def count_store(self, name, index, values):
        calls["store"] += 1
        return real_store(name, index, values)

    def count_array(self, name, index=None):
        calls["slots"].append(str(name))
        return real_array(self, name, index)

    def count_rho_g(self):
        reads["rho_g"] += 1
        return real_rho_g(self)

    def count_form(self, kappa):
        reads["vloc_form_factor"] += 1
        return real_form(self, kappa)

    monkeypatch.setattr(cupy, "asnumpy", count_asnumpy)
    monkeypatch.setattr(cupy, "asarray", count_asarray)
    monkeypatch.setattr(type(gpu._impl), "_store", count_store)
    monkeypatch.setattr(GpuWorkspace, "array", count_array)
    monkeypatch.setattr(ViewAccessors, "rho_g", count_rho_g)
    monkeypatch.setattr(ViewAccessors, "vloc_form_factor", count_form)
    return calls, reads


def _assert_metered_slots(gpu: Session, calls: dict, reads: dict, npt: int) -> None:
    """共享的槽/显存/零快照断言（nspin1/nspin2 同口径）。"""
    workspace = gpu._impl._open_workspace()
    slots = ("vh_g", "vloc_g", "vxc_grid")
    print(
        f"store_calls={calls['store']} asnumpy={sorted(calls['asnumpy'])} "
        f"asarray={sorted(calls['asarray'])} host_snapshots={reads} "
        f"slot_bytes={ {name: int(workspace.array(name).nbytes) for name in slots} } "
        f"residency={int(gpu.residency_bytes)} peak={int(workspace.peak_vram_bytes())}"
    )
    assert calls["store"] == 1
    assert reads == {"rho_g": 0, "vloc_form_factor": 0}
    assert "vloc_form_factor" in calls["slots"] and "rho_g" in calls["slots"]
    for name in slots:
        assert int(workspace.array(name).size) == npt
    total_bytes = int(gpu.residency_bytes)
    assert total_bytes >= npt * 16 and total_bytes < npt * npt * 16
    assert int(workspace.peak_vram_bytes()) == total_bytes
    transient_bytes = npt * 2 * 3 * 8  # 梯度/通量 (npt, nspin, 3) 各一份（瞬态、不入驻）
    assert transient_bytes < total_bytes and total_bytes + 8 * transient_bytes < 8 * 2**30


def _stage_density(prepared: dict, facts: dict, nspin: int) -> np.ndarray:
    """CPU 备料到初始价密度（``nspin=2`` 加显式自旋极化），供 GPU 侧同一密度直接对拍。"""
    cpu = Session()
    try:
        rho, _core = stage_session(cpu, prepared, facts, use_nlcc=False)
    finally:
        cpu.clean()
    return _spin_density(rho) if int(nspin) == 2 else rho


def test_gpu_pbe_multispecies_transfer_counts_nspin1(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """G5（nspin1）：多物种 device PBE 搬运计量 ≡ 单物种同形（``_store=1`` / host 快照 0/0）。"""
    prepared, facts = _prepared(nspin=1)
    positions = np.asarray(prepared["atom_positions"], dtype=np.float64)
    density = _stage_density(prepared, facts, 1)
    npt = int(density.size)
    with gpu_session() as gpu:
        stage_session(gpu, prepared, facts, use_nlcc=False)
        calls, reads = _install_meter(monkeypatch, gpu)
        rho_total, exc_grid, vxc_grid = calc_vh_vloc_vxc(
            gpu, density, facts["bags"], facts["species_index"], positions, xc="pbe"
        )
        print("GPU_PBE_MULTI_D5_NSPIN1", end=" ")
        _assert_metered_slots(gpu, calls, reads, npt)
        assert np.asarray(vxc_grid).shape == (npt,)
        assert np.asarray(exc_grid).shape == (npt,)
        assert np.asarray(rho_total).shape == (npt,)
        assert sorted(calls["asnumpy"]) == sorted([15, npt, npt])
        # 逐物种 positions 小表（C 1 原子＋Si 1 原子 ⇒ 两条 size 3）＋push_rho_complex npt
        assert sorted(calls["asarray"]) == sorted([SLOT_SCALARS, SLOT_SCALARS, npt])


def test_gpu_pbe_multispecies_transfer_counts_nspin2(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """G5（nspin2）：多物种 device PBE 搬运计量 ≡ 单物种同形（多一条逐物种 positions 小表）。"""
    prepared, facts = _prepared(nspin=2)
    positions = np.asarray(prepared["atom_positions"], dtype=np.float64)
    spin_rho = _stage_density(prepared, facts, 2)
    npt = int(spin_rho.shape[0])
    with gpu_session() as gpu:
        stage_session(gpu, prepared, facts, use_nlcc=False)
        calls, reads = _install_meter(monkeypatch, gpu)
        rho_total, exc_grid, vxc_grid = calc_vh_vloc_vxc(
            gpu, spin_rho, facts["bags"], facts["species_index"], positions, xc="pbe"
        )
        print("GPU_PBE_MULTI_D5_NSPIN2", end=" ")
        _assert_metered_slots(gpu, calls, reads, npt)
        assert np.asarray(vxc_grid).shape == (npt, 2)
        assert np.asarray(exc_grid).shape == (npt,)
        assert np.asarray(rho_total).shape == (npt, 2)
        assert sorted(calls["asnumpy"]) == sorted([15, npt, 2 * npt])
        # 逐物种 positions 小表（两条 size 3）＋push npt＋caller 自旋入参 2npt
        assert sorted(calls["asarray"]) == sorted(
            [SLOT_SCALARS, SLOT_SCALARS, npt, 2 * npt]
        )
