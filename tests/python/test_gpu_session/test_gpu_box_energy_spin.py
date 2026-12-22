"""wave-26/N1：GPU 能量内环 nspin2 device 支（自旋分辨 LDA-PZ XC 势 device 核＋自旋势装配）。

构型（阶段 A 延伸：正交胞＋Γ-only＋单物种＋``lda_pz``＋``nspin=2``）：H₂（2 H，无 NLCC）在
8 Bohr 立方胞内，cutoff 4 Ha。覆盖硬门：

1. **自旋 PZ device 核 vs CPU**（``adm.scf.potential_gpu.calc_lda_pz_spin`` vs
   ``adm.scf.potential.calc_exc_vxc_lda_spin``，后者是 libxc ``LDA_X``＋``LDA_C_PZ`` 的 CPU
   参考）：两通道为正的自旋分辨密度（含 ζ=0 退化、通道不对称方向、真空掩码）相对范数
   ≤1e-12＋实测地板（~2e-16，禁机器精度宣称 ADR-0067 D2）。``ζ=±1``（某通道恰为 0）端点另测
   并记录实测地板（libxc 对被压到 0 的通道有 ~1e-15 内部下限）。
2. **nspin2 device 支 vs CPU host 路**：``calc_vh_vloc_vxc``（``(npt, 2)`` 价密度）跨轨
   ``rho_g``/``vh_g``/``vloc_g``（**总密度**，ADR-0008 两通道 H 只差 ``v_xc^σ``）＋
   ``rho_total_grid``/``exc_grid``/``vxc_grid``（逐通道）≤1e-12＋实测地板；驻留单通道槽
   ``vxc_grid()`` = ``spin_index`` 选中通道（缺省 0）；``_record_vxc_meta`` 记真实 ``nspin=2``。
3. **nspin1 路径零改**：一维价密度仍走 ``calc_lda_pz``（G6b 路径）且跨轨结果不变
   （回归锚；G6b 套件另有完整覆盖）。
4. **D10 搬运计数**（计数法禁计时 ADR-0075 D6）：nspin2 支只剩 ``push_rho_complex``（既定例外）
   ＋ caller 自旋入参一次性 H2D；``rho_g`` 零 host 快照／``vxc`` 直写免 ``push_*``；写点版本
   meta ``nspin=2``；显存 vxc 瞬态 O(npt×nspin)（禁 ng×ng）。

导入顺序：``numpy`` 先于 ``adm``（沿 ``gpu_cases`` 约定）；cupy 只在 GPU 真轨函数内导入。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from gpu_cases import Session, gpu_only, gpu_session

from adm.io import read_upf
from adm.scf import potential_gpu
from adm.scf.potential import calc_exc_vxc_lda_spin
from adm.session import (
    calc_vh_vloc_vxc,
    init_gplusk_ekin_kb,
    init_kbproj_vloc_core_tables,
    init_pwproj_tables,
    init_rho_from_atomic,
    set_positions_charges,
)
from adm.session._gpu.accessors import ViewAccessors
from adm.session._gpu.workspace import GpuWorkspace
from adm.session._layout import density_g_rows, density_rows, gather_rows, scatter_rows

pytestmark = gpu_only

DATA = Path(__file__).resolve().parents[2] / "data"
PP = DATA / "H.LDA.UPF"
LENGTH = 8.0
CUTOFF = 4.0
NBAND = 2
BOND = 1.4
POSITIONS = np.array([[4.0 - BOND / 2.0, 4.0, 4.0], [4.0 + BOND / 2.0, 4.0, 4.0]])
SPECIES_INDEX = np.zeros(2, dtype=np.int32)
TOL = 1e-12
#: ``ζ=±1`` 端点实测地板（libxc 对被压到 0 的通道有 ~1e-15 内部密度下限，见核 docstring）。
POLARIZED_FLOOR_TOL = 1e-4


def _relative(left: np.ndarray, right: np.ndarray) -> float:
    return float(np.linalg.norm(left - right) / max(float(np.linalg.norm(right)), 1e-300))


def _prepare_alloc(session: Session, upf: dict, positions: np.ndarray) -> np.ndarray:
    """setup + allocate_* + 形状因子/KB/初始价密度（**未调** calc_vh_vloc_vxc）；返回 C-order ρ。"""
    angular = np.array(
        [int(beta["angular_momentum"]) for beta in upf["nonlocal"]["beta"]], dtype=np.int32
    )
    mesh = int(np.asarray(upf["mesh"]["r"]).size)
    presence = np.array([1 if upf["nlcc"] is not None else 0], dtype=np.uint8)
    natom = int(positions.shape[0])
    charges = np.full(natom, float(upf["header"]["z_valence"]), dtype=np.float64)
    session.setup((np.eye(3) * LENGTH).ravel(), CUTOFF, np.zeros((1, 3)))
    session.allocate_eigensolve(NBAND, 2)
    session.allocate_kb(angular, natom)
    session.allocate_rho()
    session.allocate_potential()
    session.allocate_forces(natom, [angular], [mesh], presence, SPECIES_INDEX, 4.0 * CUTOFF)
    set_positions_charges(session, positions.copy(), charges)
    init_kbproj_vloc_core_tables(session, [upf])
    init_pwproj_tables(session, [upf])
    init_gplusk_ekin_kb(session, [upf], SPECIES_INDEX, positions, np.zeros((1, 3)))
    init_rho_from_atomic(session, [upf], SPECIES_INDEX, positions)
    return gather_rows(np.asarray(session.rho_grid()), density_rows(session))


def _spin_density(upf: dict, positions: np.ndarray) -> tuple[Session, np.ndarray]:
    """threads 轨（host 参考）准备＋自旋分辨价密度 ``(npt, 2)``（由 H₂ 密度按 ζ(r) 劈通道）。"""
    session = Session()
    rho = _prepare_alloc(session, upf, positions)
    total = float(np.max(rho))
    # 空间变化的自旋极化 ζ(r) ∈ [0, 0.6]：真空 → 0、密度峰 → 0.6（两通道处处为正）。
    polarization = 0.6 * rho / total
    spin_up = 0.5 * rho * (1.0 + polarization)
    return session, np.stack([spin_up, rho - spin_up], axis=-1)


# ------------------------------------------------------------------ 1. 自旋 PZ device 核


def test_gpu_spin_lda_pz_kernel_matches_cpu() -> None:
    """自旋分辨 LDA-PZ device 核 vs CPU libxc 参考：ε_xc 与两道 v_xc ≤1e-12＋实测地板。"""
    import cupy  # noqa: PLC0415

    rng = np.random.default_rng(20261226)
    radii = np.logspace(-2.0, 2.0, 300)
    total = 3.0 / (4.0 * np.pi * radii**3)
    polarization = rng.uniform(-0.95, 0.95, total.size)
    spin_up = 0.5 * total * (1.0 + polarization)
    grid = np.stack([spin_up, total - spin_up], axis=-1)
    exc_cpu, vxc_cpu = calc_exc_vxc_lda_spin(grid)
    exc_dev, vxc_dev = potential_gpu.calc_lda_pz_spin(cupy.asarray(grid))
    exc_got = cupy.asnumpy(exc_dev)
    vxc_got = cupy.asnumpy(vxc_dev)
    exc_gap = _relative(exc_got, exc_cpu)
    vxc_gap = _relative(vxc_got, vxc_cpu)
    channel_gap = max(
        _relative(vxc_got[:, channel], vxc_cpu[:, channel]) for channel in (0, 1)
    )
    print(f"GPU_N1_KERNEL_SPIN exc_rel={exc_gap:.3e} vxc_rel={vxc_gap:.3e} ch={channel_gap:.3e}")
    assert exc_gap <= TOL and vxc_gap <= TOL and channel_gap <= TOL
    # 通道方向：ρ_up > ρ_dn ⇒ v_xc^up < v_xc^dn（交换主导，逐点同 CPU 符号）。
    majority = spin_up > 1.5 * grid[:, 1]
    assert np.all(vxc_got[majority, 0] < vxc_got[majority, 1])
    assert np.all(vxc_cpu[majority, 0] < vxc_cpu[majority, 1])


def test_gpu_spin_lda_pz_kernel_zeta_zero_degrades_to_unpolarized() -> None:
    """ζ=0 退化：两通道相同且等于非极化 PZ 闭式（``calc_lda_pz`` 同一 device 泛函）。"""
    import cupy  # noqa: PLC0415

    radii = np.logspace(-2.0, 2.0, 200)
    total = 3.0 / (4.0 * np.pi * radii**3)
    grid = np.stack([0.5 * total, 0.5 * total], axis=-1)
    exc_spin, vxc_spin = potential_gpu.calc_lda_pz_spin(cupy.asarray(grid))
    exc_plain, vxc_plain = potential_gpu.calc_lda_pz(cupy.asarray(total))
    assert _relative(cupy.asnumpy(exc_spin), cupy.asnumpy(exc_plain)) <= TOL
    assert _relative(cupy.asnumpy(vxc_spin[:, 0]), cupy.asnumpy(vxc_plain)) <= TOL
    assert np.array_equal(cupy.asnumpy(vxc_spin[:, 0]), cupy.asnumpy(vxc_spin[:, 1]))


def test_gpu_spin_lda_pz_kernel_vacuum_mask_uses_total_density() -> None:
    """真空掩码按**总密度**（同 CPU）：总密度 ≤1e-14 的两通道都取 0，否则两通道都真算。"""
    import cupy  # noqa: PLC0415

    cases = np.array(
        [
            [0.0, 0.0],
            [1e-14, 0.0],
            [5e-15, 5e-15],
            [3e-14, 2e-14],
            [1e-13, 1e-13],
        ]
    )
    exc_cpu, vxc_cpu = calc_exc_vxc_lda_spin(cases)
    exc_dev, vxc_dev = potential_gpu.calc_lda_pz_spin(cupy.asarray(cases))
    exc_got = cupy.asnumpy(exc_dev)
    vxc_got = cupy.asnumpy(vxc_dev)
    assert np.all(exc_got[:3] == 0.0) and np.all(vxc_got[:3] == 0.0)
    assert np.all(exc_cpu[:3] == 0.0) and np.all(vxc_cpu[:3] == 0.0)
    assert _relative(exc_got[3:], exc_cpu[3:]) <= TOL
    assert _relative(vxc_got[3:], vxc_cpu[3:]) <= TOL


def test_gpu_spin_lda_pz_kernel_full_polarization_floor() -> None:
    """ζ=±1 端点：记录实测地板（libxc 对被压到 0 的通道有 ~1e-15 内部下限，非实现错）。"""
    import cupy  # noqa: PLC0415

    radii = np.logspace(np.log10(0.5), 2.0, 200)
    total = 3.0 / (4.0 * np.pi * radii**3)
    for polarization in (1.0, -1.0):
        grid = np.stack(
            [0.5 * total * (1.0 + polarization), 0.5 * total * (1.0 - polarization)], axis=-1
        )
        exc_cpu, vxc_cpu = calc_exc_vxc_lda_spin(grid)
        exc_dev, vxc_dev = potential_gpu.calc_lda_pz_spin(cupy.asarray(grid))
        exc_got = cupy.asnumpy(exc_dev)
        vxc_got = cupy.asnumpy(vxc_dev)
        exc_gap = _relative(exc_got, exc_cpu)
        vxc_gap = _relative(vxc_got, vxc_cpu)
        print(f"GPU_N1_KERNEL_FULLPOL zeta={polarization:+.1f} exc_rel={exc_gap:.3e} "
              f"vxc_rel={vxc_gap:.3e}")
        # libxc 对 ~0 通道有 ~1e-15 内部下限 ⇒ 端点地板实测 exc ~4.7e-12 / vxc ~1.5e-5。
        assert exc_gap <= POLARIZED_FLOOR_TOL
        assert vxc_gap <= POLARIZED_FLOOR_TOL
        majority = 0 if polarization > 0.0 else 1
        assert np.all(vxc_got[:, majority] < vxc_got[:, 1 - majority])


# ------------------------------------------------------------------ 2. nspin2 device 支跨轨


def test_gpu_nspin2_calc_vh_vloc_vxc_matches_cpu() -> None:
    """nspin2 ``calc_vh_vloc_vxc``：device 支 vs CPU host 路（总密度 vh/vloc＋逐通道 vxc）≤1e-12。

    同时核驻留单通道槽 ``vxc_grid()`` 按 ``spin_index`` 选通道（缺省 0 → 再取 1），
    ``_record_vxc_meta`` 记真实 ``nspin=2``。
    """
    upf = read_upf(str(PP))
    cpu, spin_rho = _spin_density(upf, POSITIONS)
    try:
        cpu_total, cpu_exc, cpu_vxc = calc_vh_vloc_vxc(
            cpu, spin_rho, [upf], SPECIES_INDEX, POSITIONS, xc="lda_pz"
        )
        cpu_rows = np.asarray(density_rows(cpu), dtype=np.int64)
        cpu_g_rows = np.asarray(density_g_rows(cpu), dtype=np.int64)
        npt = int(cpu_rows.size)
        cpu_fields = {
            name: scatter_rows(
                np.asarray(getattr(cpu, name)(), dtype=np.complex128), cpu_g_rows, npt
            )
            for name in ("rho_g", "vh_g", "vloc_g")
        }
        cpu_slot_first = gather_rows(np.asarray(cpu.vxc_grid()), cpu_rows)
    finally:
        cpu.clean()

    with gpu_session() as gpu:
        _prepare_alloc(gpu, upf, POSITIONS)
        gpu_total, gpu_exc, gpu_vxc = calc_vh_vloc_vxc(
            gpu, spin_rho, [upf], SPECIES_INDEX, POSITIONS, xc="lda_pz"
        )
        gaps = {}
        for name in ("rho_g", "vh_g", "vloc_g"):
            gaps[name] = _relative(np.asarray(getattr(gpu, name)()), cpu_fields[name])
        total_gap = float(np.max(np.abs(gpu_total - cpu_total)))
        exc_gap = _relative(np.asarray(gpu_exc), np.asarray(cpu_exc))
        vxc_gap = _relative(np.asarray(gpu_vxc), np.asarray(cpu_vxc))
        slot_default = np.asarray(gpu.vxc_grid())
        print(f"GPU_N1_NSPIN2 gaps={ {k: round(v, 18) for k, v in gaps.items()} } "
              f"total_abs={total_gap:.3e} exc_rel={exc_gap:.3e} vxc_rel={vxc_gap:.3e}")
        assert all(gap <= TOL for gap in gaps.values())
        assert total_gap == 0.0  # caller-owned 返回的生命周期口径：同为 (npt, 2) 输入＋核
        assert exc_gap <= TOL and vxc_gap <= TOL
        # 逐通道（v_up ≠ v_dn）与 CPU 一致
        for channel in (0, 1):
            assert _relative(
                np.asarray(gpu_vxc)[:, channel], np.asarray(cpu_vxc)[:, channel]
            ) <= TOL
        assert np.max(np.abs(np.asarray(cpu_vxc)[:, 0] - np.asarray(cpu_vxc)[:, 1])) > 1e-3
        # 单通道槽（GPU 轨恒等行序 = C-order）：缺省（spin_index=None→0）写第 0 通道
        assert _relative(slot_default, np.asarray(cpu_vxc)[:, 0]) <= TOL
        assert _relative(slot_default, cpu_slot_first) <= TOL
        meta = dict(gpu._vxc_state["meta"])
        assert meta["nspin"] == 2 and meta["spin_index"] is None and meta["averaged"] is False
        assert meta["xc"] == "lda_pz"
        assert int(gpu._vxc_state["nspin"]) == 2
        # 选另一通道写槽（spin_index=1），全通道场仍随返回值 caller-owned
        gpu_total_2, gpu_exc_2, gpu_vxc_2 = calc_vh_vloc_vxc(
            gpu, spin_rho, [upf], SPECIES_INDEX, POSITIONS, xc="lda_pz", spin_index=1
        )
        slot_second = np.asarray(gpu.vxc_grid())
        assert _relative(slot_second, np.asarray(cpu_vxc)[:, 1]) <= TOL
        assert _relative(np.asarray(gpu_vxc_2), np.asarray(cpu_vxc)) <= TOL
        assert _relative(np.asarray(gpu_exc_2), np.asarray(cpu_exc)) <= TOL
        assert float(np.max(np.abs(gpu_total_2 - cpu_total))) == 0.0
        meta_second = dict(gpu._vxc_state["meta"])
        assert meta_second["nspin"] == 2 and meta_second["spin_index"] == 1


# ------------------------------------------------------------------ 3. nspin1 路径零改回归锚


def test_gpu_nspin1_device_branch_unchanged() -> None:
    """nspin1 一维价密度仍走 G6b device 支（``calc_lda_pz``）：跨轨 ≤1e-12（数值零改锚）。"""
    upf = read_upf(str(PP))
    cpu, spin_rho = _spin_density(upf, POSITIONS)
    try:
        rho = spin_rho.sum(axis=-1)
        c_total, c_exc, c_vxc = calc_vh_vloc_vxc(
            cpu, rho, [upf], SPECIES_INDEX, POSITIONS, xc="lda_pz"
        )
        cpu_vxc = np.asarray(c_vxc)
        cpu_g_rows = np.asarray(density_g_rows(cpu), dtype=np.int64)
        cpu_vh = scatter_rows(np.asarray(cpu.vh_g(), dtype=np.complex128), cpu_g_rows, rho.size)
    finally:
        cpu.clean()
    with gpu_session() as gpu:
        _prepare_alloc(gpu, upf, POSITIONS)
        g_total, g_exc, g_vxc = calc_vh_vloc_vxc(
            gpu, rho, [upf], SPECIES_INDEX, POSITIONS, xc="lda_pz"
        )
        assert np.asarray(g_vxc).shape == (rho.size,)
        assert _relative(np.asarray(g_vxc), cpu_vxc) <= TOL
        assert _relative(np.asarray(g_exc), np.asarray(c_exc)) <= TOL
        assert float(np.max(np.abs(g_total - c_total))) == 0.0
        assert _relative(np.asarray(gpu.vh_g()), cpu_vh) <= TOL
        meta = dict(gpu._vxc_state["meta"])
        assert meta["nspin"] == 1


# ------------------------------------------------------------------ 4. D10 搬运计数与显存


def test_gpu_nspin2_device_transfer_counts(monkeypatch) -> None:
    """nspin2 device 支：host XC 装配/快照/push 计数归零（只剩 caller 入参下推与返回值 D2H）。"""
    import cupy  # noqa: PLC0415

    upf = read_upf(str(PP))
    cpu, spin_rho = _spin_density(upf, POSITIONS)
    cpu.clean()
    with gpu_session() as gpu:
        rho = _prepare_alloc(gpu, upf, POSITIONS)
        total = float(np.max(rho))
        polarization = 0.6 * rho / total
        local_spin = np.stack(
            [0.5 * rho * (1.0 + polarization), rho - 0.5 * rho * (1.0 + polarization)], axis=-1
        )
        npt = int(rho.size)
        calls: dict[str, list] = {"asnumpy": [], "asarray": [], "store": 0, "slots": []}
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

        rho_total, exc_grid, vxc_grid = calc_vh_vloc_vxc(
            gpu, local_spin, [upf], SPECIES_INDEX, POSITIONS, xc="lda_pz"
        )
        first = {
            key: (list(value) if isinstance(value, list) else value) for key, value in calls.items()
        }
        assert np.asarray(vxc_grid).shape == (npt, 2)
        assert np.asarray(rho_total).shape == (npt, 2)
        assert np.asarray(exc_grid).shape == (npt,)

        store_calls = first["store"]
        asnumpy_sizes = sorted(first["asnumpy"])
        asarray_sizes = sorted(first["asarray"])
        device_reads = len(first["slots"])
        workspace = gpu._impl._open_workspace()
        slots = ("vh_g", "vloc_g", "vxc_grid", "vxc_complex", "vxc_g")
        slot_bytes = {name: int(workspace.array(name).nbytes) for name in slots}
        print(
            f"GPU_N1_D10 store_calls={store_calls} asnumpy_sizes={asnumpy_sizes} "
            f"asarray_sizes={asarray_sizes} slots={sorted(set(first['slots']))} "
            f"host_snapshots={reads} device_slot_reads={device_reads} "
            f"slot_bytes={slot_bytes} residency={int(gpu.residency_bytes)}"
        )
        # 只读点：push_rho_complex（既定例外 16·npt）＋ caller 自旋入参 H2D（16·npt），余归零
        assert store_calls == 1
        assert asnumpy_sizes == sorted([15, npt, 2 * npt])  # ε_xc(npt)＋v_xc(npt·2)＋15 标量摘要
        assert asarray_sizes == sorted([int(POSITIONS.size), npt, 2 * npt])
        assert reads == {"rho_g": 0, "vloc_form_factor": 0}  # 零 host vloc 装配/快照
        assert "vloc_form_factor" in first["slots"] and "rho_g" in first["slots"]
        hit_rate = device_reads / float(device_reads + reads["rho_g"] + reads["vloc_form_factor"])
        assert hit_rate == 1.0
        # 显存：驻留势场槽 (npt,)（单通道槽，禁 npt×npt）；vxc 自旋瞬态 O(npt×nspin) 不入驻
        for name in ("vh_g", "vloc_g", "vxc_grid"):
            assert int(workspace.array(name).size) == npt
        total_bytes = int(gpu.residency_bytes)
        assert total_bytes >= npt * 16 and total_bytes < npt * npt * 16
        assert int(workspace.peak_vram_bytes()) == total_bytes
        # vxc 自旋瞬态（(npt, 2) 返回值）是 caller-owned 副本：O(npt×nspin)，非 ng×ng 稠密表
        transient_bytes = int(np.prod(np.asarray(vxc_grid).shape)) * 8
        assert transient_bytes == npt * 2 * 8 and transient_bytes < total_bytes
