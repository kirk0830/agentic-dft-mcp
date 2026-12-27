"""ADR-0085 D4（W4-2）GPU 轨自洽盒力硬门：跨轨一致 / 盒 SCF FD / 守卫与零大 D2H。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

_HERE = Path(__file__).resolve().parent
_PYTEST_ROOT = _HERE.parent
for _extra in (_HERE, _PYTEST_ROOT, _PYTEST_ROOT.parent.parent / "python"):
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

from adm.scf.planewave_gpu import gpu_available  # noqa: E402

assert gpu_available(), "test_gpu_box_force 需要可用 CUDA GPU"

import cupy  # noqa: E402

from adm.session import (
    Session,
    init_box_cache,
    init_vloc_lr_g,
    set_positions_charges,
)  # noqa: E402
from adm.session._box_cache import box_cache_descriptor  # noqa: E402
from adm.session._vloc_lr import vloc_lr_g_descriptor  # noqa: E402
from box_force_state import (  # noqa: E402
    KWEIGHTS,
    NBAND,
    OCC,
    POSITIONS,
    SHEAR,
    SPECIES,
    alpha_of,
    angular,
    box_force,
    box_scf_energy,
    read_upf_si,
    run_scf,
    two_atom_setup,
)
from gpu_cases import gpu_only  # noqa: E402

pytestmark = gpu_only
UPF = read_upf_si()


def _seed_wave(session: Session) -> np.ndarray:
    width = int(session.wave_count(0))
    rng = np.random.default_rng(77)
    wave = rng.standard_normal((NBAND, width)) + 1j * rng.standard_normal((NBAND, width))
    wave /= np.linalg.norm(wave, axis=1, keepdims=True)
    session.push_wfc(0, np.ascontiguousarray(wave))
    return wave


def _backends(cell: np.ndarray | None) -> tuple[Session, Session]:
    cpu = Session(backend="threads")
    gpu = Session(backend="gpu")
    try:
        two_atom_setup(cpu, UPF, cell=cell)
        two_atom_setup(gpu, UPF, cell=cell)
    except BaseException:
        cpu.clean()
        gpu.clean()
        raise
    return cpu, gpu


@pytest.mark.parametrize("cell_name", ["ortho", "shear"])
@pytest.mark.parametrize("kb_strategy", ["box_uniform", "box_spherical"])
def test_gpu_box_force_cross_track(cell_name: str, kb_strategy: str, monkeypatch) -> None:
    """GPU box 力 vs threads ≤1e-12；零借场；禁止大数组 D2H；同输入逐位确定。"""
    from adm.session import _box_borrow

    def forbid(*_args, **_kwargs):
        raise AssertionError("box 力禁止借场")

    monkeypatch.setattr(_box_borrow, "get_or_gather", forbid, raising=False)
    cell = None if cell_name == "ortho" else SHEAR
    cpu, gpu = _backends(cell)
    try:
        wave = _seed_wave(cpu)
        _seed_wave(gpu)
        alpha = alpha_of(cpu)
        cpu_force = box_force(cpu, UPF, kb_strategy, alpha)
        calls: list[int] = []
        state = {"in_asnumpy": 0}
        orig_asnumpy = cupy.asnumpy
        orig_get = cupy.ndarray.get

        def wrapped_asnumpy(arr, *args, **kwargs):
            calls.append(int(arr.nbytes))
            state["in_asnumpy"] += 1
            try:
                return orig_asnumpy(arr, *args, **kwargs)
            finally:
                state["in_asnumpy"] -= 1

        def wrapped_get(arr, *args, **kwargs):
            if state["in_asnumpy"] == 0:
                calls.append(int(arr.nbytes))
            return orig_get(arr, *args, **kwargs)

        monkeypatch.setattr(cupy, "asnumpy", wrapped_asnumpy)
        try:
            monkeypatch.setattr(cupy.ndarray, "get", wrapped_get)
        except (TypeError, AttributeError):
            pass
        gpu_force = box_force(gpu, UPF, kb_strategy, alpha)
        gpu_force_2 = box_force(gpu, UPF, kb_strategy, alpha)
        assert np.all(np.isfinite(gpu_force))
        assert float(np.max(np.abs(gpu_force))) > 1e-6
        assert np.array_equal(gpu_force, gpu_force_2)
        assert calls, "期待至少一次小 D2H（最终 (natom,3)）"
        assert all(nbytes <= 1024 for nbytes in calls), f"大数组 D2H 违规: {calls}"
        diff = float(np.max(np.abs(gpu_force - cpu_force)))
        print(
            f"BOX_FORCE_GPU_CROSS {cell_name} {kb_strategy} abs_diff={diff:.3e} "
            f"max|F|={float(np.max(np.abs(gpu_force))):.6f} d2h={calls}"
        )
        assert diff <= 1e-12
    finally:
        if not gpu.closed:
            gpu.clean()
        if not cpu.closed:
            cpu.clean()


H_UPF = _PYTEST_ROOT.parent / "data" / "H.LDA.UPF"


def _h2_setup(session: Session, cell: np.ndarray | None) -> np.ndarray:
    from adm.io import read_upf

    upf = read_upf(str(H_UPF))
    ang = np.array([int(beta["angular_momentum"]) for beta in upf["nonlocal"]["beta"]], dtype=np.int32)
    nmesh = int(np.asarray(upf["mesh"]["r"]).size)
    sides = np.eye(3) * 8.0 if cell is None else np.asarray(cell, dtype=np.float64)
    session.setup(sides.ravel(), 1.0, np.zeros((1, 3)))
    session.allocate_eigensolve(1, 2)
    session.allocate_kb(ang, 2)
    session.allocate_potential()
    session.allocate_rho()
    session.allocate_forces(
        2, [ang], [nmesh], np.array([0], dtype=np.uint8), SPECIES, 4.0
    )
    set_positions_charges(session, POSITIONS, np.array([1.0, 1.0]))
    from adm.session import (
        init_gplusk_ekin_kb,
        init_kbproj_vloc_core_tables,
    )

    init_kbproj_vloc_core_tables(session, [upf])
    init_gplusk_ekin_kb(session, [upf], SPECIES, POSITIONS, np.zeros((1, 3)))
    session.allocate_boxes(
        np.array([2.5]), eta=15.0, spherical_radial_order=10, spherical_angular_order=13,
        box_refine_by_species=np.array([1]), box_margin=2.0,
    )
    npt = int(session.ngrid_x * session.ngrid_y * session.ngrid_z)
    rho0 = np.full(npt, 2.0 / float(session.volume), dtype=np.float64)
    width = int(session.wave_count(0))
    picks = np.argsort(np.asarray(session.kinetic(0)), kind="stable")[:1]
    front = np.zeros((1, width), dtype=np.complex128)
    front[0, picks] = 1.0
    session.push_wfc(0, front)
    return rho0


def _h2_scf(session: Session, upf: dict, positions: np.ndarray, rho_init: np.ndarray,
            kb_strategy: str):
    from adm.session import (
        accumulate_rho,
        calc_density_residual_energy,
        mix_rho,
    )
    from adm.session._staging import calc_vh_vloc_vxc

    occ = np.array([2.0])
    kw = np.array([1.0])
    charges = np.array([1.0, 1.0])
    set_positions_charges(session, positions, charges)
    rho = rho_init.copy()
    history: list = []
    previous = None
    dr2 = denergy = float("inf")
    rho_new = rho
    for step in range(40):
        calc_vh_vloc_vxc(session, rho, [upf], SPECIES, positions)
        session.potential_grid()
        init_box_cache(session, [upf])
        init_vloc_lr_g(session, "mask")
        status, converged, _nit, _res = session.eigensolve(
            0, 1, 1e-9, 200, 2, 10, residual_tolerance=1e-10,
            strategy="box", kb_strategy=kb_strategy,
        )
        assert status.name == "OK" and bool(np.all(converged)), (status, converged)
        energy = float(np.dot(occ, np.asarray(session.evals(0))[:1]))
        session.rho_from_wfc(0, None, occ)
        rho_new = accumulate_rho(session, [occ], kw)
        dr2 = calc_density_residual_energy(session, rho_new, rho)
        denergy = abs(energy - previous) if previous is not None else float("inf")
        previous = energy
        if dr2 < 1e-11 and (denergy < 1e-9):
            break
        rho, history = mix_rho(rho_new, rho, history, "pulay", 0.4, 8)
    return rho_new, float(dr2), float(denergy), step + 1


def _h2_energy(session: Session, upf: dict, positions: np.ndarray, rho: np.ndarray,
               kb_strategy: str) -> float:
    from adm.scf.ewald import calc_ewald_energy
    from adm.session import calc_energy
    from adm.session._staging import calc_vh_vloc_vxc

    occ = np.array([2.0])
    kw = np.array([1.0])
    charges = np.array([1.0, 1.0])
    set_positions_charges(session, positions, charges)
    calc_vh_vloc_vxc(session, rho, [upf], SPECIES, positions)
    session.potential_grid()
    init_box_cache(session, [upf])
    init_vloc_lr_g(session, "mask")
    cell = np.asarray(session.lattice(), dtype=np.float64).reshape(3, 3)
    ewald = calc_ewald_energy(cell, positions, charges, float(session.forces_cutoff_rho_hartree))
    return float(
        calc_energy(
            session, [occ], kw, ewald, strategy="box", kb_strategy=kb_strategy,
            number_of_bands=[1],
        )["energy"]
    )


def _h2_force(session: Session, upf: dict, kb_strategy: str, alpha: float) -> np.ndarray:
    ang = np.array([int(beta["angular_momentum"]) for beta in upf["nonlocal"]["beta"]], dtype=np.int32)
    status, force = session.forces(
        SPECIES, [ang], np.array([0], dtype=np.uint8), [np.array([2.0])], np.array([1.0]),
        float(alpha), strategy="box", kb_strategy=kb_strategy,
    )
    assert status.name == "OK"
    return np.asarray(force, dtype=np.float64)


@pytest.mark.parametrize("cell_name,comp", [("ortho", 0), ("shear", 1)])
@pytest.mark.parametrize("kb_strategy", ["box_uniform", "box_spherical"])
def test_gpu_box_scf_energy_fd(cell_name: str, comp: int, kb_strategy: str) -> None:
    """硬门 3（GPU）：H₂ 非对称两原子盒自身 SCF 总能 FD vs 解析盒力（代表分量）。"""
    from adm.io import read_upf

    upf = read_upf(str(H_UPF))
    cell = None if cell_name == "ortho" else SHEAR
    gpu = Session(backend="gpu")
    try:
        rho0 = _h2_setup(gpu, cell)
        rho_new, dr2, denergy, _nit = _h2_scf(gpu, upf, POSITIONS, rho0, kb_strategy)
        base_energy = _h2_energy(gpu, upf, POSITIONS, rho_new, kb_strategy)
        del base_energy
        force = _h2_force(gpu, upf, kb_strategy, alpha_of(gpu))
        assert float(np.max(np.abs(force))) > 1e-3
        atom = 0 if comp == 0 else 1
        delta = 5e-4
        values = []
        floors = []
        for sign in (1.0, -1.0):
            moved = POSITIONS.copy()
            moved[atom, comp] += sign * delta
            rho_p, dr2p, dep, nitp = _h2_scf(gpu, upf, moved, rho_new, kb_strategy)
            floors.append((dr2p, dep, nitp))
            values.append(_h2_energy(gpu, upf, moved, rho_p, kb_strategy))
        fd = -(values[0] - values[1]) / (2.0 * delta)
        worst = float(abs(force[atom, comp] - fd))
        print(
            f"BOX_FORCE_GPU_SCF_FD {cell_name} {kb_strategy} atom={atom} comp={comp} "
            f"worst={worst:.3e} dr2={dr2:.2e} dE={denergy:.2e} "
            f"floor_dr2={max(x[0] for x in floors):.2e} floor_dE={max(x[1] for x in floors):.2e} "
            f"iter_max={max(x[2] for x in floors)}"
        )
        assert worst <= 1e-5
    finally:
        if not gpu.closed:
            gpu.clean()


def test_gpu_box_force_guards_and_no_rebuild(monkeypatch) -> None:
    gpu = Session(backend="gpu")
    try:
        two_atom_setup(gpu, UPF)
        _seed_wave(gpu)
        alpha = alpha_of(gpu)
        from adm.session import _box_borrow

        def forbid(*_args, **_kwargs):
            raise AssertionError("box 力禁止借场")

        monkeypatch.setattr(_box_borrow, "get_or_gather", forbid, raising=False)
        bc0 = box_cache_descriptor(gpu)
        lr0 = vloc_lr_g_descriptor(gpu)
        first = box_force(gpu, UPF, "box_uniform", alpha)
        second = box_force(gpu, UPF, "box_uniform", alpha)
        assert np.array_equal(first, second)
        assert box_cache_descriptor(gpu)["table_build_count"] == bc0["table_build_count"]
        assert vloc_lr_g_descriptor(gpu)["build_count"] == lr0["build_count"]
        arrays = (SPECIES, [angular(UPF)], np.array([0], dtype=np.uint8), [OCC], KWEIGHTS)
        with pytest.raises(ValueError, match="bogus"):
            gpu.forces(*arrays, alpha, strategy="bogus")
        with pytest.raises(ValueError, match="kb_strategy"):
            gpu.forces(*arrays, alpha, strategy="box", kb_strategy="bogus")
        with pytest.raises(NotImplementedError, match="NLCC|核芯"):
            gpu.forces(
                SPECIES, [angular(UPF)], np.array([1], dtype=np.uint8), [OCC], KWEIGHTS, alpha,
                strategy="box",
            )
        gpu._impl.use_nlcc = True
        with pytest.raises(NotImplementedError, match="use_nlcc"):
            gpu.forces(*arrays, alpha, strategy="box")
        gpu._impl.use_nlcc = False
        state = gpu._vxc_state
        state["nspin"] = 2
        state["meta"] = {"nspin": 2, "generation": int(state["generation"]), "averaged": False}
        # nspin=2 正例（W6-1：平坦拼接占据 + 显式通道行块；显式 ψ 直入 device 核、不碰驻留槽）
        wave = np.array(gpu.wfc(0))
        occ_flat = np.array([1.0, 1.0, 0.8, 0.6])
        status2, spin_force = gpu.forces(
            SPECIES, [angular(UPF)], np.array([0], dtype=np.uint8), [occ_flat], KWEIGHTS, alpha,
            strategy="box", wfc_by_channel=[wave[:2], wave[2:4]],
        )
        assert status2.name == "OK"
        assert np.all(np.isfinite(spin_force)) and float(np.max(np.abs(spin_force))) > 1e-3
        status3, resident_force = gpu.forces(
            SPECIES, [angular(UPF)], np.array([0], dtype=np.uint8), [occ_flat], KWEIGHTS, alpha,
            strategy="box",
        )
        assert status3.name == "OK" and np.max(np.abs(spin_force - resident_force)) <= 1e-15
        assert np.array_equal(np.array(gpu.wfc(0)), wave)
        state["nspin"] = 1
        state["meta"] = None
        moved = POSITIONS + np.array([[0.05, 0.0, 0.0], [0.0, 0.0, 0.0]])
        set_positions_charges(gpu, moved, np.array([4.0, 4.0]))
        with pytest.raises(RuntimeError, match="positions 指纹"):
            gpu.forces(*arrays, alpha, strategy="box")
        far = POSITIONS.copy()
        far[0, 0] += 20.0
        set_positions_charges(gpu, far, np.array([4.0, 4.0]))
        with pytest.raises(RuntimeError, match="allocate_boxes"):
            init_box_cache(gpu, [UPF])
    finally:
        if not gpu.closed:
            gpu.clean()
