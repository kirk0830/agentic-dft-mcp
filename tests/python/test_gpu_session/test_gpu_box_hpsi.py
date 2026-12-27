"""W2-C（ADR-0085 D2/D7）：GPU device-native 盒 Hψ 接入 ``hpsi`` / ``eigensolve`` 硬门测试。

环境硬要求：``abk-gpu`` + 可用 CUDA 设备；模块导入即 ``assert gpu_available()``，全文件
0 failed / 0 skipped（不使用 skip 标记或 importorskip）。
"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

from adm.io import read_upf
from adm.scf.planewave_gpu import gpu_available

assert gpu_available(), "test_gpu_box_hpsi 需要可用 CUDA GPU（gpu_available() 必须为 True）"

import cupy  # noqa: E402

from adm.session import (  # noqa: E402
    Session,
    accumulate_rho,
    calc_density_residual_energy,
    density_rows,
    gather_rows,
    init_box_cache,
    init_gplusk_ekin_kb,
    init_kbproj_vloc_core_tables,
    init_pwproj_tables,
    init_rho_from_atomic,
    init_vloc_lr_g,
    mix_rho,
    set_positions_charges,
    vloc_lr_g_descriptor,
)
from adm.session._box_cache import box_cache_descriptor  # noqa: E402
from adm.session._box_hpsi import prepare_box_operator  # noqa: E402
from adm.session._gpu.box_hpsi import make_box_hpsi_device  # noqa: E402

DATA = Path(__file__).resolve().parents[2] / "data" / "Si.pz-n-nc.UPF"
LATTICE = 8.0
CUTOFF = 1.0
RC = 2.5
ETA = 15.0
KERNEL_WIDTH = 8
NBAND = 2
POSITIONS = np.array([[4.0, 4.0, 4.0]], dtype=np.float64)
CHARGES = np.array([4.0], dtype=np.float64)
SHEAR = np.array([[LATTICE, 0.5, 0.0], [0.0, LATTICE, 0.0], [0.0, 0.0, LATTICE]], dtype=np.float64)
SPECIES_INDEX = np.zeros(1, dtype=np.int32)


def _upf() -> dict:
    return read_upf(str(DATA))


def _build(
    backend: str,
    upf: dict,
    *,
    cell: np.ndarray | None = None,
    refine: int = 1,
    nband: int = NBAND,
    spherical_setup: bool = True,
    with_cache: bool = True,
    with_vloc_lr: bool = True,
) -> tuple[Session, np.ndarray]:
    """跨轨一致的 setup 链（原子初始密度 → 三势 → 盒几何/S2 缓存 → ``vloc_lr_g``）。"""
    angular = np.array(
        [int(beta["angular_momentum"]) for beta in upf["nonlocal"]["beta"]], dtype=np.int32
    )
    nmesh = int(np.asarray(upf["mesh"]["r"]).size)
    presence = np.array([1 if upf["nlcc"] is not None else 0], dtype=np.uint8)
    sides = np.eye(3) * LATTICE if cell is None else np.asarray(cell, dtype=np.float64)
    session = Session(backend=backend)
    session.setup(sides.ravel(), CUTOFF, np.zeros((1, 3)))
    session.allocate_eigensolve(nband, 2)
    session.allocate_kb(angular, 1)
    session.allocate_rho()
    session.allocate_potential()
    session.allocate_forces(1, [angular], [nmesh], presence, SPECIES_INDEX, 4.0 * CUTOFF)
    set_positions_charges(session, POSITIONS.copy(), CHARGES.copy())
    init_kbproj_vloc_core_tables(session, [upf])
    init_pwproj_tables(session, [upf])
    init_gplusk_ekin_kb(session, [upf], SPECIES_INDEX, POSITIONS.copy(), np.zeros((1, 3)))
    init_rho_from_atomic(session, [upf], SPECIES_INDEX, POSITIONS.copy())
    rho = gather_rows(np.asarray(session.rho_grid()), density_rows(session))
    calc_vh_vloc_vxc_box_setup(session, rho, upf)
    extra: dict[str, object] = {
        "box_refine_by_species": np.array([refine], dtype=np.int64)
    }
    if spherical_setup:
        extra |= {"spherical_radial_order": 6, "spherical_angular_order": 7}
    session.allocate_boxes(np.array([RC], dtype=np.float64), eta=ETA, **extra)
    if with_cache:
        init_box_cache(session, [upf])
        session.init_box_spectral(KERNEL_WIDTH)
        if with_vloc_lr:
            init_vloc_lr_g(session, "mask")
    return session, rho


def calc_vh_vloc_vxc_box_setup(session: Session, rho: np.ndarray, upf: dict) -> None:
    from adm.session._staging import calc_vh_vloc_vxc  # noqa: PLC0415

    calc_vh_vloc_vxc(session, rho, [upf], SPECIES_INDEX, POSITIONS.copy(), xc="lda_pz")
    session.potential_grid()


@contextmanager
def _pair(upf: dict, cell: np.ndarray | None = None, refine: int = 1):
    cpu, _ = _build("threads", upf, cell=cell, refine=refine)
    gpu = None
    try:
        gpu, _ = _build("gpu", upf, cell=cell, refine=refine)
        yield cpu, gpu
    finally:
        if gpu is not None and not gpu.closed:
            gpu.clean()
        if not cpu.closed:
            cpu.clean()


@contextmanager
def _gpu_only(upf: dict, **kwargs):
    session, rho = _build("gpu", upf, **kwargs)
    try:
        yield session, rho
    finally:
        if not session.closed:
            session.clean()


def _random_psi(ng: int, rows: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.ascontiguousarray(
        rng.standard_normal((rows, ng)) + 1j * rng.standard_normal((rows, ng)),
        dtype=np.complex128,
    )


def _apply_box(session: Session, psi: np.ndarray, kb_strategy: str) -> np.ndarray:
    result = np.empty_like(psi)
    session.hpsi(0, psi, result, strategy="box", kb_strategy=kb_strategy)
    return result


def _relative(left: np.ndarray, right: np.ndarray) -> float:
    return float(np.linalg.norm(left - right) / max(float(np.linalg.norm(right)), 1e-300))


# ---------------------------------------------------------------- a. 跨轨 H_box 强对拍


def test_gpu_box_hpsi_cross_track_all_combos() -> None:
    upf = _upf()
    for cname, cell, refine in (
        ("orth", None, 1),
        ("orth", None, 2),
        ("shear", SHEAR, 1),
        ("shear", SHEAR, 2),
    ):
        with _pair(upf, cell, refine) as (cpu, gpu):
            psi = _random_psi(len(cpu.kinetic(0)), NBAND, 11 + refine)
            for kb_strategy in ("box_uniform", "box_spherical"):
                r_cpu = _apply_box(cpu, psi, kb_strategy)
                r_gpu = _apply_box(gpu, psi, kb_strategy)
                rel = _relative(r_gpu, r_cpu)
                print(f"CROSS {cname} s={refine} {kb_strategy} rel={rel:.3e}")
                assert rel <= 1e-11, (cname, refine, kb_strategy, rel)
            # 显式 result=None 走驻留 hpsi_apply：写槽后再 hpsi 显式 result 值一致
            gpu.hpsi(0, psi, None, strategy="box", kb_strategy="box_uniform")
            explicit = np.empty_like(psi)
            gpu.hpsi(0, psi, explicit, strategy="box", kb_strategy="box_uniform")
            assert np.all(np.isfinite(explicit))
            assert _relative(gpu._impl._snapshot("hpsi_apply", 0), explicit) <= 1e-14


# ---------------------------------------------------------------- b. Hermiticity


def test_gpu_box_hpsi_hermiticity_and_rayleigh() -> None:
    upf = _upf()
    for kb_strategy in ("box_uniform", "box_spherical"):
        with _gpu_only(upf) as (gpu, _):
            ng = len(gpu.kinetic(0))
            psi = _random_psi(ng, 4, 29)
            phi = _random_psi(ng, 4, 130)
            h_psi = _apply_box(gpu, psi, kb_strategy)
            h_phi = _apply_box(gpu, phi, kb_strategy)
            left = np.vdot(phi, h_psi)
            right = np.conj(np.vdot(psi, h_phi))
            gap = abs(left - right) / max(1.0, abs(left))
            print(f"HERMIT {kb_strategy} gap={gap:.3e}")
            assert gap <= 1e-12
            assert np.all(np.isfinite(h_psi))
            # 非常量非均匀多列下 <ψ|H|ψ> 实部主导且有限
            expect = np.vdot(psi, h_psi)
            assert np.isfinite(expect.real) and np.isfinite(expect.imag)


# ---------------------------------------------------------------- c. 内环同一算子 + RR + 零 D2H


def test_gpu_box_eigensolve_same_operator_rr_and_zero_d2h() -> None:
    upf = _upf()
    nband = NBAND
    res_tol = 1e-8
    kb_strategy = "box_uniform"
    with _pair(upf, None, 1) as (cpu, gpu):
        ng = len(gpu.kinetic(0))
        picks = np.argsort(np.asarray(gpu.kinetic(0)), kind="stable")[:nband]
        front = np.zeros((nband, ng), dtype=np.complex128)
        for band, pick in enumerate(picks):
            front[band, pick] = 1.0 + 0.0j
        cpu.push_wfc(0, front)
        gpu.push_wfc(0, front)
        st_c, cv_c, _ni_c, _rn_c = cpu.eigensolve(
            0, nband, 1e-7, 80, 2, 24, residual_tolerance=res_tol,
            strategy="box", kb_strategy=kb_strategy,
        )
        st_g, cv_g, _ni_g, _rn_g = gpu.eigensolve(
            0, nband, 1e-7, 80, 2, 24, residual_tolerance=res_tol,
            strategy="box", kb_strategy=kb_strategy,
        )
        assert st_g.name == "OK" and st_c.name == "OK"
        assert bool(np.all(cv_g)) and bool(np.all(cv_c))
        evals_g = np.asarray(gpu.evals(0))
        evals_c = np.asarray(cpu.evals(0))
        de_max = float(np.max(np.abs(evals_g - evals_c)))
        psi = np.asarray(gpu.wfc(0))
        h_psi = _apply_box(gpu, psi, kb_strategy)
        residual = float(
            np.max(np.linalg.norm(h_psi - evals_g[:, None] * psi, axis=1) / np.linalg.norm(psi, axis=1))
        )
        print(f"EIG de_max={de_max:.3e} Ha residual={residual:.3e}")
        assert de_max <= 1e-8
        assert residual <= max(1e-7, 10.0 * res_tol)
        # hpsi 默认写 hpsi_apply → rayleigh_ritz 免 strategy 直接消费
        gpu.hpsi(0, psi, strategy="box", kb_strategy=kb_strategy)
        rr_status, rr_evals, _vcc, _hcc = gpu.rayleigh_ritz(0, nband)
        assert rr_status.name == "OK" and np.all(np.isfinite(rr_evals))
        assert _relative(np.sort(rr_evals), np.sort(evals_g)) <= 1e-5

        # 闭包零 D2H 硬门：只包 factory 的 apply_h 本体（不包 davidson_gpu）
        apply_h = make_box_hpsi_device(gpu._impl, 0, kb_strategy)
        for batch in (2, 5, 3):
            probe = _random_psi(ng, batch, 300 + batch)
            expected = cupy.asnumpy(apply_h(cupy.asarray(probe)))
            with (
                mock.patch("cupy.asnumpy", side_effect=AssertionError("inner apply D2H asnumpy")),
                mock.patch.object(cupy.ndarray, "get", side_effect=AssertionError("inner apply D2H get")),
            ):
                out = apply_h(cupy.asarray(probe))
                assert isinstance(out, cupy.ndarray) and out.shape == (batch, ng)
            assert _relative(cupy.asnumpy(out), expected) == 0.0


# ---------------------------------------------------------------- d. 盒 SCF 自洽收敛


def _box_scf(session: Session, upf: dict) -> tuple[int, float, float, np.ndarray, float]:
    """复用 W2-A ``test_box_hpsi.py`` 的 SCF 更新顺序与参数（单占据带 n_e=2）。"""
    occ = np.array([2.0])
    kweights = np.array([1.0])
    ng = len(session.kinetic(0))
    pick = int(np.argsort(np.asarray(session.kinetic(0)), kind="stable")[0])
    front = np.zeros((1, ng), dtype=np.complex128)
    front[0, pick] = 1.0 + 0.0j
    session.push_wfc(0, front)
    rho = np.full(int(session.ngrid_x) * int(session.ngrid_y) * int(session.ngrid_z), 2.0 / float(session.volume))
    history: list = []
    previous_energy: float | None = None
    final_dr2 = float("inf")
    final_denergy = float("inf")
    energy = float("nan")
    used = 30
    for step in range(30):
        calc_vh_vloc_vxc_box_setup(session, rho, upf)
        status, converged, _niter, _res = session.eigensolve(
            0, 1, 1e-7, 60, 2, 20, residual_tolerance=1e-8,
            strategy="box", kb_strategy="box_uniform",
        )
        assert status.name == "OK" and bool(np.all(converged))
        energy = float(np.dot(occ, np.asarray(session.evals(0))))
        rho_new = accumulate_rho(session, [occ], kweights)
        final_dr2 = float(calc_density_residual_energy(session, rho_new, rho))
        final_denergy = abs(energy - previous_energy) if previous_energy is not None else float("inf")
        previous_energy = energy
        used = step + 1
        if final_dr2 < 1e-8 and final_denergy < 1e-8:
            break
        rho, history = mix_rho(rho_new, rho, history, "pulay", 0.4, 8)
    return used, final_dr2, final_denergy, np.sort(np.asarray(session.evals(0))), energy


def test_gpu_box_scf_self_consistent() -> None:
    upf = _upf()
    for cname, cell in (("orthogonal", None), ("shear", SHEAR)):
        # 用 nband=1 独立会话以复用 W2-A 单带 SCF 参数
        cpu_s, _ = _build("threads", upf, cell=cell, nband=1)
        gpu_s, _ = _build("gpu", upf, cell=cell, nband=1)
        try:
            it_c, dr2_c, de_c, ev_c, en_c = _box_scf(cpu_s, upf)
            it_g, dr2_g, de_g, ev_g, en_g = _box_scf(gpu_s, upf)
        finally:
            gpu_s.clean()
            cpu_s.clean()
        ev_diff = float(np.max(np.abs(ev_g - ev_c)))
        en_diff = abs(en_g - en_c)
        print(
            f"SCF {cname}: gpu it={it_g} dr2={dr2_g:.3e} dE={de_g:.3e}; "
            f"cpu it={it_c} dr2={dr2_c:.3e} dE={de_c:.3e}; ev_diff={ev_diff:.3e} en_diff={en_diff:.3e}"
        )
        assert dr2_g < 1e-8 and de_g < 1e-8 and it_g < 30
        assert dr2_c < 1e-8 and it_c < 30
        assert ev_diff <= 1e-10 and en_diff <= 1e-10


# ------------------------------------------------------- e/f. canonical 原行为与守卫/驻留


def test_gpu_canonical_unchanged_guards_and_residency() -> None:
    upf = _upf()
    with _gpu_only(upf) as (gpu, _):
        psi = _random_psi(len(gpu.kinetic(0)), NBAND, 77)
        default_out = np.empty_like(psi)
        canonical_out = np.empty_like(psi)
        gpu.hpsi(0, psi, default_out)
        gpu.hpsi(0, psi, canonical_out, strategy="canonical")
        assert np.array_equal(default_out, canonical_out)

        gpu.push_wfc(0, psi)
        first = gpu.eigensolve(0, NBAND, 1e-6, 40, 2, 20)
        evals_first = np.asarray(gpu.evals(0)).copy()
        wfc_first = np.asarray(gpu.wfc(0)).copy()
        gpu.push_wfc(0, psi)
        second = gpu.eigensolve(0, NBAND, 1e-6, 40, 2, 20, strategy="canonical")
        assert first[0] == second[0] and first[2] == second[2]
        assert np.array_equal(first[1], second[1])
        assert np.array_equal(first[3], second[3])
        assert np.array_equal(evals_first, np.asarray(gpu.evals(0)))
        assert np.array_equal(wfc_first, np.asarray(gpu.wfc(0)))

        # 守卫与互斥（口径同 threads）
        for fn in (
            lambda: gpu.hpsi(0, psi, strategy="bogus"),
            lambda: gpu.eigensolve(0, NBAND, 1e-6, 20, 2, 20, strategy="bogus"),
        ):
            with pytest.raises(ValueError, match="strategy"):
                fn()
        with pytest.raises(ValueError, match="kb_strategy"):
            gpu.hpsi(0, psi, strategy="box", kb_strategy="bogus")
        with pytest.raises(ValueError, match="二选一"):
            gpu.hpsi(0, psi, strategy="box", custom_contribution={"c": psi})
        with pytest.raises(ValueError, match="二选一"):
            gpu.hpsi(0, psi, strategy="canonical", custom_contribution={"c": psi})
        gpu.edit_operator_expression("add", name="custom_c", kind="custom", contract={
            "inputs": ["psi"],
            "output": {"shape": ["nband", "ng_w(ik)"], "dtype": "complex128",
                       "units": "Hartree·系数", "layout": "C-order (nband, ng_w(ik))"},
            "physical_description": "测试自定义项"})
        try:
            with pytest.raises(ValueError, match="二选一"):
                gpu.hpsi(0, psi, strategy="box")
        finally:
            gpu.edit_operator_expression("reset")
        # ik != 0 在非 1 k 或越界前先过阶段 A Γ-only ValueError
        with pytest.raises(ValueError, match="Γ"):
            gpu.hpsi(1, psi, strategy="box")
        with pytest.raises(ValueError, match="Γ"):
            gpu.eigensolve(1, NBAND, 1e-6, 20, 2, 20, strategy="box")
        with pytest.raises(NotImplementedError, match="use_nlcc"):
            prepare_box_operator(SimpleNamespace(nk=1, use_nlcc=True), 0, "box_uniform")
        with pytest.raises(ValueError, match="Γ"):
            prepare_box_operator(SimpleNamespace(nk=2, use_nlcc=False), 1, "box_uniform")
        # owner 上 use_nlcc 属性触发真实 hpsi 的 NotImplementedError
        gpu._impl.use_nlcc = True
        try:
            with pytest.raises(NotImplementedError, match="use_nlcc"):
                gpu.hpsi(0, psi, strategy="box")
        finally:
            del gpu._impl.use_nlcc

        desc = box_cache_descriptor(gpu)
        vdesc = vloc_lr_g_descriptor(gpu)
        apply_h = make_box_hpsi_device(gpu._impl, 0, "box_uniform")
        npt = int(gpu.ngrid_x) * int(gpu.ngrid_y) * int(gpu.ngrid_z)
        print(f"VRAM factory persistent bytes={apply_h.vram_bytes} (npt*16={npt * 16})")
        assert int(apply_h.vram_bytes) == npt * 16
        for _ in range(2):
            gpu.hpsi(0, psi, strategy="box")
            gpu.eigensolve(0, NBAND, 1e-6, 20, 2, 20, strategy="box")
        assert box_cache_descriptor(gpu)["table_build_count"] == desc["table_build_count"]
        assert vloc_lr_g_descriptor(gpu)["build_count"] == vdesc["build_count"]


def test_gpu_box_missing_setup_guards() -> None:
    upf = _upf()
    # 未 init_box_cache
    with _gpu_only(upf, with_cache=False) as (gpu, _):
        psi = _random_psi(len(gpu.kinetic(0)), NBAND, 9)
        with pytest.raises(RuntimeError, match="init_box_cache"):
            gpu.hpsi(0, psi, strategy="box")
    # 未开球格点却用 box_spherical；缺 init_vloc_lr_g
    with _gpu_only(upf, spherical_setup=False) as (gpu, _):
        psi = _random_psi(len(gpu.kinetic(0)), NBAND, 9)
        with pytest.raises(RuntimeError, match="球格点未 setup"):
            gpu.hpsi(0, psi, strategy="box", kb_strategy="box_spherical")
    with _gpu_only(upf, with_vloc_lr=False) as (gpu, _):
        psi = _random_psi(len(gpu.kinetic(0)), NBAND, 9)
        with pytest.raises(RuntimeError, match="init_vloc_lr_g|vloc_lr"):
            gpu.hpsi(0, psi, strategy="box")
    # positions 移动后未重 init_box_cache
    with _gpu_only(upf) as (gpu, _):
        psi = _random_psi(len(gpu.kinetic(0)), NBAND, 9)
        set_positions_charges(gpu, POSITIONS + np.array([[0.05, 0.0, 0.0]]), CHARGES)
        with pytest.raises(RuntimeError, match="positions 指纹"):
            gpu.hpsi(0, psi, strategy="box")
