"""wave-25/G6b：GPU 能量内环注入（calc_vh_vloc_vxc device 支＋box 表达式全链＋能量 FD）。

构型（阶段 A：正交胞＋Γ-only＋nspin1＋lda_pz＋单物种）：H₂ 分子（2 H，无 NLCC）在 8 Bohr
立方胞内，cutoff 4 Ha（npt=4913、ng=179）。覆盖硬门：

1. **device staging 跨轨**：GPU ``calc_vh_vloc_vxc``（device 支）vs CPU threads（host 参考）
   的 ``rho_g``/``vh_g``/``vloc_g``/``vxc_grid`` ≤1e-12（cuFFT/PZ 舍入地板实测记录，禁机器精度
   宣称 ADR-0067 D2）；canonical 总能量（``reference_scf``）跨轨同容差。
2. **box 表达式全链**（kinetic canonical＋vloc_sr box_uniform＋vloc_lr reciprocal＋vh/vxc/kb
   canonical）：box hpsi GPU vs CPU ≤1e-12＋实测地板；box SCF 总能量 GPU vs CPU ≤1e-12。
3. **能量 FD 锚**（沿 ``test_box_forces`` 先例）：box 能量对 positions 中心差分 vs 解析力。
4. **D10 搬运计数归零**（计数法禁计时 ADR-0075 D6）：``calc_vh_vloc_vxc`` GPU 支只剩
   ``push_rho_complex``（既定例外）1 次 H2D 与返回值 2×npt D2H＋小摘要，``vh_g``/``vloc_g``/
   ``vxc_grid`` 的 H2D ``push_*`` 归零（``_store`` 计数 1）；``rho_g``/``vloc_form_factor``
   host 快照访问器 0 次（device 槽直取，驻留命中率 1.0）；``vloc_lr_g`` 同 key 不重建。
5. **显存**：device 势场槽 ``(npt,)`` 势场（禁 ``npt×npt``）；``vram_bytes``/峰值入账。

导入顺序：``numpy`` 先于 ``adm``（沿 ``gpu_cases`` 约定）；cupy 只在 GPU 真轨函数内导入。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from gpu_cases import Session, gpu_only, gpu_session

from adm.io import read_upf
from adm.scf import BOHR_PER_ANGSTROM
from adm.scf.input import prepare_input
from adm.session import (
    calc_vh_vloc_vxc,
    init_box_cache,
    init_gplusk_ekin_kb,
    init_kbproj_vloc_core_tables,
    init_pwproj_tables,
    init_rho_from_atomic,
    init_vloc_lr_g,
    init_wfc,
    reference_scf,
    set_positions_charges,
)
from adm.session._gpu.accessors import ViewAccessors
from adm.session._layout import density_g_rows, density_rows, gather_rows, scatter_rows
from adm.session._reduce import accumulate_rho, calc_drho, calc_energy, calc_occupation

pytestmark = gpu_only

DATA = Path(__file__).resolve().parents[2] / "data"
PP = DATA / "H.LDA.UPF"
LENGTH = 8.0
CUTOFF = 4.0
RC = 2.5
ETA = 15.0
KERNEL_WIDTH = 8
NBAND = 2
SIGMA = 0.0
BOND = 1.4
POSITIONS = np.array([[4.0 - BOND / 2.0, 4.0, 4.0], [4.0 + BOND / 2.0, 4.0, 4.0]])
SPECIES_INDEX = np.zeros(2, dtype=np.int32)
TOL = 1e-12
SCF_KWARGS = {"max_iter": 100, "tol_drho": 1e-10, "tol_energy": 1e-10}
BOX_MAX_ITER = 12
BOX_DRHO_TOL = 1e-10
FD_STEP_ANGSTROM = 1e-3
FD_TOL_EV_PER_ANGSTROM = 0.1
EV_PER_HARTREE_BOHR = 27.211386245988 * BOHR_PER_ANGSTROM


def _config(positions_bohr: np.ndarray) -> dict:
    return {
        "cell": np.diag([LENGTH / BOHR_PER_ANGSTROM] * 3),
        "atoms": {
            "symbols": ["H", "H"],
            "positions": (positions_bohr / BOHR_PER_ANGSTROM).tolist(),
            "fractional": False,
        },
        "kmesh": [1, 1, 1],
        "cutoff": CUTOFF,
        "xc": "lda_pz",
        "pp_path": str(PP),
    }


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


def _set_box_expression(session: Session) -> None:
    """kinetic/vh/vxc/kb 保持 canonical；vloc → vloc_sr(box_uniform)＋vloc_lr(reciprocal)。"""
    session.edit_operator_expression("remove", name="vloc")
    session.edit_operator_expression("add", name="vloc_sr", kind="vloc_sr", strategy="box_uniform")
    session.edit_operator_expression(
        "add", name="vloc_lr", kind="vloc_lr", strategy="reciprocal"
    )


def _stage(session: Session, upf: dict, positions: np.ndarray, *, refine: int = 1) -> np.ndarray:
    """完整 stage 链到 vloc_lr_g 建表 + init_wfc（box 表达式 hpsi 的前置）。"""
    rho = _prepare_alloc(session, upf, positions)
    calc_vh_vloc_vxc(session, rho, [upf], SPECIES_INDEX, positions, xc="lda_pz")
    session.potential_grid()
    extra = {} if refine == 1 else {"box_refine_by_species": np.array([refine], dtype=np.int64)}
    session.allocate_boxes(np.array([RC], dtype=np.float64), eta=ETA, **extra)
    init_box_cache(session, [upf])
    session.init_box_spectral(KERNEL_WIDTH)
    init_vloc_lr_g(session, "mask")
    init_wfc(session, 0, NBAND)
    return rho


def _box_energy(session: Session, upf: dict, prepared: dict, result: dict, *, refine: int = 1) -> float:
    """box 表达式自洽能量：box hpsi + RR 固定点（逐原语编排）→ ``calc_energy``。"""
    positions = np.asarray(prepared["atom_positions"], dtype=np.float64)
    species_index = np.asarray(prepared["species_index"], dtype=np.int32)
    kweights = np.asarray(result["kpoints"]["weights"], dtype=np.float64)
    nelec = float(result["n_electrons"])
    extra = {} if refine == 1 else {"box_refine_by_species": np.array([refine], dtype=np.int64)}
    session.allocate_boxes(np.array([RC], dtype=np.float64), eta=ETA, **extra)
    init_box_cache(session, [upf])
    session.init_box_spectral(KERNEL_WIDTH)
    init_vloc_lr_g(session, "mask")
    _set_box_expression(session)
    rho = np.asarray(result["rho_grid"], dtype=np.float64)
    terms: dict = {}
    for _ in range(BOX_MAX_ITER):
        rho_total, exc_grid, _vxc = calc_vh_vloc_vxc(
            session, rho, [upf], species_index, positions, xc="lda_pz"
        )
        session.hpsi(0, None, None)
        status, evals, _all, _vcc = session.rayleigh_ritz(0, NBAND)
        assert status.name == "OK", status
        session.accept_wfc(0)
        session.push_evals(0, evals)
        occupations, nbands, _fermi, entropy = calc_occupation(
            session, kweights, nelec, SIGMA, [evals], "fermi-dirac"
        )
        rho_new = accumulate_rho(session, occupations, kweights)
        drho = calc_drho(session, rho_new, rho, nelec)
        rho = rho_new
        if drho < BOX_DRHO_TOL:
            break
    rho_total, exc_grid, _vxc = calc_vh_vloc_vxc(
        session, rho, [upf], species_index, positions, xc="lda_pz"
    )
    terms = calc_energy(
        session,
        occupations,
        kweights,
        float(result["energy_terms"]["ewald"]),
        entropy,
        SIGMA,
        rho_val_grid=rho,
        rho_total_grid=rho_total,
        exc_grid=exc_grid,
        number_of_bands=nbands,
    )
    return float(terms["energy"])


def _run(session: Session, positions: np.ndarray) -> tuple[dict, dict, float]:
    prepared = prepare_input(_config(positions))
    result = reference_scf(
        session, prepared, smearing_sigma=SIGMA, use_nlcc=False, nband=NBAND, **SCF_KWARGS
    )
    assert result["converged"] is True
    upf = read_upf(str(PP))
    return prepared, result, _box_energy(session, upf, prepared, result)


# ------------------------------------------------------------------ 1. device staging 跨轨


def test_gpu_canonical_staging_matches_cpu() -> None:
    """GPU calc_vh_vloc_vxc device 支 vs CPU threads host 参考：四场 ≤1e-12＋实测地板。"""
    upf = read_upf(str(PP))
    cpu = Session()
    try:
        _stage(cpu, upf, POSITIONS)
        cpu_fields = {
            name: np.asarray(getattr(cpu, name)(), dtype=np.complex128)
            for name in ("rho_g", "vh_g", "vloc_g")
        }
        cpu_vxc = np.asarray(cpu.vxc_grid(), dtype=np.float64)
        with gpu_session() as gpu:
            _stage(gpu, upf, POSITIONS)
            g_rows = np.asarray(density_g_rows(gpu), dtype=np.int64)
            r_rows = np.asarray(density_rows(gpu), dtype=np.int64)
            assert np.array_equal(g_rows, np.arange(g_rows.size))
            assert np.array_equal(r_rows, np.arange(r_rows.size))
            npt = int(g_rows.size)
            gaps = {}
            for name in ("rho_g", "vh_g", "vloc_g"):
                expected = scatter_rows(
                    cpu_fields[name], np.asarray(density_g_rows(cpu), dtype=np.int64), npt
                )
                got = np.asarray(getattr(gpu, name)(), dtype=np.complex128)
                gaps[name] = _relative(got, expected)
                assert gaps[name] <= TOL, f"{name} 跨轨相对差 {gaps[name]:.3e}"
            expected_vxc = scatter_rows(
                cpu_vxc, np.asarray(density_rows(cpu), dtype=np.int64), npt
            )
            got_vxc = np.asarray(gpu.vxc_grid(), dtype=np.float64)
            vxc_gap = float(np.max(np.abs(got_vxc - expected_vxc)))
            print(
                f"GPU_G6B_STAGING gaps={ {k: round(v, 18) for k, v in gaps.items()} } "
                f"vxc_abs={vxc_gap:.3e}"
            )
            assert vxc_gap <= TOL
    finally:
        cpu.clean()


# ------------------------------------------------------------------ 2. box 表达式全链


def test_gpu_box_hpsi_matches_cpu() -> None:
    """box 表达式（vloc_sr box＋vloc_lr reciprocal）hpsi GPU vs CPU ≤1e-12＋实测地板。"""
    upf = read_upf(str(PP))
    rng = np.random.default_rng(20261222)
    cpu = Session()
    try:
        _stage(cpu, upf, POSITIONS)
        _set_box_expression(cpu)
        width = int(np.asarray(cpu.map_wave(0).g_index_glb).size)
        psi = np.ascontiguousarray(
            rng.normal(size=(NBAND, width)) + 1j * rng.normal(size=(NBAND, width)),
            dtype=np.complex128,
        )
        cpu_out = np.zeros_like(psi)
        cpu.hpsi(0, psi, cpu_out)
        with gpu_session() as gpu:
            _stage(gpu, upf, POSITIONS)
            _set_box_expression(gpu)
            assert gpu.vloc_lr_g_ready is True
            gpu_out = np.zeros_like(psi)
            gpu.hpsi(0, psi, gpu_out)
            relative = _relative(gpu_out, cpu_out)
            absolute = float(np.max(np.abs(gpu_out - cpu_out)))
            print(f"GPU_G6B_BOX_HPSI rel={relative:.3e} abs={absolute:.3e}")
            assert np.all(np.isfinite(gpu_out))
            assert relative <= TOL
    finally:
        cpu.clean()


def test_gpu_box_and_canonical_energy_match_cpu() -> None:
    """box SCF 总能量 GPU vs CPU ≤1e-12＋canonical 能量跨轨对照（实测地板记录）。"""
    cpu = Session()
    try:
        _prep_cpu, res_cpu, box_cpu = _run(cpu, POSITIONS)
    finally:
        cpu.clean()
    with gpu_session() as gpu:
        _prep_gpu, res_gpu, box_gpu = _run(gpu, POSITIONS)
    canonical_gap = abs(float(res_gpu["energy"]) - float(res_cpu["energy"]))
    box_gap = abs(box_gpu - box_cpu)
    box_vs_canonical = abs(box_gpu - float(res_gpu["energy"]))
    print(
        f"GPU_G6B_ENERGY canonical={res_gpu['energy']:.12f} gap={canonical_gap:.3e} "
        f"box={box_gpu:.12f} box_gap={box_gap:.3e} box_vs_canonical={box_vs_canonical:.3e}"
    )
    assert canonical_gap <= 1e-10  # 两次独立 SCF 各收敛 1e-10（沿参考环 oracle 口径）
    assert box_gap <= TOL  # 同代数跨轨（cuFFT 舍入地板实测 ~1e-15）
    # U1 统一 v_sr（修复版 mask）后盒求积混叠地板实测 5.35e-8（与 threads test_box_energy
    # dvloc=-8.13e-4 同物理来源）；跨轨 canonical_gap/box_gap 仍钉 1e-10 / TOL。
    assert box_vs_canonical <= 5e-7


# ------------------------------------------------------------------ 3. 能量 FD 锚


def test_gpu_box_energy_force_fd_anchor() -> None:
    """box 能量中心差分（±h）vs 解析力（沿 test_box_forces FD 锚先例，0.1 eV/Å 档）。"""
    h_bohr = FD_STEP_ANGSTROM / BOHR_PER_ANGSTROM
    energies = {}
    forces = {}
    for label, shift in (("0", 0.0), ("+", h_bohr), ("-", -h_bohr)):
        moved = POSITIONS + np.array([[shift, 0.0, 0.0], [0.0, 0.0, 0.0]])
        with gpu_session() as gpu:
            _prep, _res, energy = _run(gpu, moved)
            forces[label] = np.asarray(_res["forces"], dtype=np.float64)
            energies[label] = energy
    fd_force = -(energies["+"] - energies["-"]) / (2.0 * h_bohr)
    analytic = float(forces["0"][0, 0])
    deviation = abs(fd_force - analytic)
    print(
        f"GPU_G6B_FD_ANCHOR E0={energies['0']:.12f} analytic={analytic:.10e} "
        f"fd={fd_force:.10e} dev={deviation:.3e} Ha/Bohr "
        f"({deviation * EV_PER_HARTREE_BOHR:.3e} eV/Ang)"
    )
    assert deviation <= FD_TOL_EV_PER_ANGSTROM / EV_PER_HARTREE_BOHR


# ------------------------------------------------------------------ 4. D10 搬运计数与驻留命中


def test_gpu_calc_vh_vloc_vxc_device_transfer_counts(monkeypatch) -> None:
    """device 支：host vloc 装配/快照/push 计数归零（只剩 caller 入参下推与返回值 D2H）。"""
    import cupy  # noqa: PLC0415
    from adm.session._gpu.workspace import GpuWorkspace  # noqa: PLC0415

    upf = read_upf(str(PP))
    with gpu_session() as gpu:
        rho = _prepare_alloc(gpu, upf, POSITIONS)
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

        calc_vh_vloc_vxc(gpu, rho, [upf], SPECIES_INDEX, POSITIONS, xc="lda_pz")
        first = {key: (list(value) if isinstance(value, list) else value) for key, value in calls.items()}

        monkeypatch.setattr(GpuWorkspace, "array", real_array)
        extra = {"box_refine_by_species": np.array([1], dtype=np.int64)}
        gpu.allocate_boxes(np.array([RC], dtype=np.float64), eta=ETA, **extra)
        init_box_cache(gpu, [upf])
        gpu.init_box_spectral(KERNEL_WIDTH)
        descriptor = init_vloc_lr_g(gpu, "mask")
        second = init_vloc_lr_g(gpu, "mask")
        assert descriptor["build_count"] == second["build_count"] == 1

        store_calls = first["store"]
        asnumpy_sizes = sorted(first["asnumpy"])
        asarray_sizes = sorted(first["asarray"])
        device_reads = len(first["slots"])
        workspace = gpu._impl._open_workspace()
        slots = ("vh_g", "vloc_g", "vxc_grid", "vloc_lr_g")
        slot_bytes = {name: int(workspace.array(name).nbytes) for name in slots}
        print(
            f"GPU_G6B_D10 store_calls={store_calls} asnumpy_sizes={asnumpy_sizes} "
            f"asarray_sizes={asarray_sizes} slots={sorted(set(first['slots']))} "
            f"host_snapshots={reads} device_slot_reads={device_reads} "
            f"slot_bytes={slot_bytes}"
        )
        # 只读点：push_rho_complex（既定例外 16·npt）；vh/vloc/vxc push 归零（旧路 4 次）
        assert store_calls == 1
        assert asnumpy_sizes == [15, npt, npt]  # 返回值 ε_xc/v_xc（各 npt）＋ 15 标量摘要
        assert asarray_sizes == [int(POSITIONS.size), npt]  # positions 小表（6）＋ ρ 入参
        assert reads == {"rho_g": 0, "vloc_form_factor": 0}  # 零 host vloc 装配/快照
        assert "vloc_form_factor" in first["slots"] and "rho_g" in first["slots"]
        hit_rate = device_reads / float(device_reads + reads["rho_g"] + reads["vloc_form_factor"])
        assert hit_rate == 1.0
        # 显存：势场槽 (npt,)（禁 npt×npt）；vram 记账
        assert all(int(workspace.array(name).size) == npt for name in slots)
        total = int(gpu.residency_bytes)
        assert total >= npt * 16 and total < npt * npt * 16
        assert int(descriptor["vram_bytes"]) == total == int(descriptor["peak_vram_bytes"])
