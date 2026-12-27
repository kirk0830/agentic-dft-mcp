"""ADR-0085 D5（W5）GPU 轨自洽盒应力硬门：跨轨一致 / 零大 D2H / 守卫 / SCF FD。"""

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

assert gpu_available(), "test_gpu_box_stress_strategy 需要可用 CUDA GPU"

import cupy  # noqa: E402

from adm.scf.ewald import calc_ewald_energy  # noqa: E402
from adm.scf.stress import STRAIN_COMPONENTS  # noqa: E402
from adm.scf.stress_analytic import ewald_reference  # noqa: E402
from adm.session import (  # noqa: E402
    Session,
    allocate_stress,
    calc_stress,
    init_stress_staging,
    stress_terms,
)
from adm.session._box_cache import box_cache_descriptor  # noqa: E402
from adm.session._vloc_lr import vloc_lr_g_descriptor  # noqa: E402
from box_stress_state import (  # noqa: E402
    KWEIGHTS,
    OCC,
    POSITIONS,
    UPF,
    angular,
    box_declaration,
    box_energy_dict,
    cell_of,
    finish_session,
    prepare_session,
    run_scf,
    strain_geometry,
    voigt6,
)
from gpu_cases import gpu_only  # noqa: E402

pytestmark = gpu_only

COMPONENTS = ("xx", "yy", "zz", "yz", "xz", "xy")


def _inputs(session: Session, rho: np.ndarray, kb_strategy: str) -> dict:
    """同步驻留场 + 应力 staging，返回一次 ``calc_stress`` 的实参 dict。"""
    positions = np.asarray(session.positions(), dtype=np.float64).reshape(-1, 3)
    energy = box_energy_dict(session, UPF, positions, rho, kb_strategy)
    cell = np.asarray(session.lattice(), dtype=np.float64).reshape(3, 3)
    charges = np.asarray(session.charges(), dtype=np.float64).ravel()
    volume = float(session.volume)
    ewald = ewald_reference(
        cell, positions, charges, float(session.forces_cutoff_rho_hartree), volume
    )
    allocate_stress(session, float(ewald["alpha"]))
    init_stress_staging(session, UPF, positions, charges, ewald)
    energies = {
        "hartree": float(energy["hartree"]),
        "xc": float(energy["xc"]),
        "vloc": float(energy["vloc"]),
    }
    return {"energies": energies, "ewald": ewald}


def _initial(session: Session, cell: np.ndarray) -> np.ndarray:
    prepare_session(UPF, cell, POSITIONS, session=session)
    npt = int(session.ngrid_x * session.ngrid_y * session.ngrid_z)
    rho0 = np.full(npt, 8.0 / float(session.volume), dtype=np.float64)
    finish_session(session, UPF, POSITIONS, rho0)
    return rho0


def _stress_matrix(session: Session, inputs: dict, kb_strategy: str, **kwargs):
    return np.asarray(
        calc_stress(
            session, [OCC], KWEIGHTS, inputs["energies"], [angular(UPF)],
            ewald=inputs["ewald"], kb_strategy=kb_strategy, **kwargs,
        ),
        dtype=np.float64,
    )


@pytest.mark.parametrize("cell_name", ["ortho", "shear"])
@pytest.mark.parametrize("kb_strategy", ["box_uniform", "box_spherical"])
def test_gpu_box_stress_cross_track_d2h_and_determinism(
    cell_name: str, kb_strategy: str, monkeypatch
) -> None:
    """GPU 盒应力 vs threads ≤1e-12；零借场；无大数组 D2H；连续调用 ≤1e-15 且不重建缓存。"""
    from adm.session import _box_borrow

    def forbid(*_args, **_kwargs):
        raise AssertionError("box 应力禁止借场")

    monkeypatch.setattr(_box_borrow, "get_or_gather", forbid, raising=False)
    cell = cell_of(cell_name)
    cpu = Session(backend="threads")
    gpu = Session(backend="gpu")
    try:
        cpu_inputs = _inputs(cpu, _initial(cpu, cell), kb_strategy)
        gpu_inputs = _inputs(gpu, _initial(gpu, cell), kb_strategy)
        expected = _stress_matrix(cpu, cpu_inputs, kb_strategy, strategy="box")
        cache_before = box_cache_descriptor(gpu)
        vloc_before = vloc_lr_g_descriptor(gpu)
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
        actual = _stress_matrix(gpu, gpu_inputs, kb_strategy, strategy="box")
        actual_repeat = _stress_matrix(gpu, gpu_inputs, kb_strategy, strategy="box")
        assert np.all(np.isfinite(actual))
        assert float(np.max(np.abs(actual))) > 1e-5
        assert float(np.max(np.abs(actual - actual_repeat))) <= 1e-15
        assert calls, "期待至少一次小 D2H（三个 Voigt 6 小数组等）"
        # canonical 保留四项经既有 GPU 分项原语（其小表豁免 ≤ O(natom²) 字节）；盒应力三项自身
        # 只回 3×6 float64（48 B）。G 规模大数组 D2H 一律禁止。
        assert all(nbytes <= 4096 for nbytes in calls), f"大数组 D2H 违规: {calls}"
        from adm.session._box_hpsi import prepare_box_operator
        from adm.session._box_stress import _box_three_gpu, _box_weights

        calls.clear()
        kb_spherical, layout = prepare_box_operator(gpu, 0, kb_strategy)
        _box_three_gpu(
            gpu, gpu._impl, kb_spherical, layout,
            _box_weights([OCC], KWEIGHTS),
        )
        assert calls and all(nbytes <= 1024 for nbytes in calls), f"盒三项 D2H 越界: {calls}"
        assert sum(1 for nbytes in calls if nbytes == 48) >= 3, f"缺三个 Voigt6 回传: {calls}"
        diff = float(np.max(np.abs(actual - expected)))
        print(
            f"BOX_STRESS_GPU_CROSS {cell_name} {kb_strategy} diff={diff:.3e} "
            f"max|sigma|={float(np.max(np.abs(actual))):.5e} d2h={sorted(set(calls))}"
        )
        assert diff <= 1e-12
        assert box_cache_descriptor(gpu)["table_build_count"] == cache_before["table_build_count"]
        assert (
            vloc_lr_g_descriptor(gpu)["build_count"] == vloc_before["build_count"]
        )
    finally:
        for session in (gpu, cpu):
            if not session.closed:
                session.clean()


def test_gpu_box_stress_canonical_bitwise_and_uniform_without_spherical() -> None:
    """canonical 缺省逐位不变；``box_uniform`` 不要求球格点，``box_spherical`` 无球格点拒绝。"""
    cell = cell_of("ortho")
    gpu = Session(backend="gpu")
    try:
        prepare_session(UPF, cell, POSITIONS, session=gpu, spherical=False)
        npt = int(gpu.ngrid_x * gpu.ngrid_y * gpu.ngrid_z)
        rho0 = np.full(npt, 8.0 / float(gpu.volume), dtype=np.float64)
        finish_session(gpu, UPF, POSITIONS, rho0)
        inputs = _inputs(gpu, rho0, "box_uniform")
        default = calc_stress(
            gpu, [OCC], KWEIGHTS, inputs["energies"], [angular(UPF)], ewald=inputs["ewald"]
        )
        explicit = calc_stress(
            gpu, [OCC], KWEIGHTS, inputs["energies"], [angular(UPF)], ewald=inputs["ewald"],
            strategy="canonical",
        )
        assert np.array_equal(default, explicit)
        terms_default = stress_terms(
            gpu, [OCC], KWEIGHTS, inputs["energies"], [angular(UPF)], ewald=inputs["ewald"]
        )
        assert np.array_equal(terms_default.total, default)
        box_uniform = _stress_matrix(gpu, inputs, "box_uniform", strategy="box")
        assert np.all(np.isfinite(box_uniform))
        assert float(np.max(np.abs(box_uniform))) > 1e-6
        with pytest.raises((ValueError, RuntimeError)):
            _stress_matrix(gpu, inputs, "box_spherical", strategy="box")
    finally:
        if not gpu.closed:
            gpu.clean()


def test_gpu_box_stress_guards_and_no_rebuild(monkeypatch) -> None:
    """守卫：非法策略 ValueError、NLCC/自旋 NotImplementedError、positions 动未重算 RuntimeError。"""
    cell = cell_of("ortho")
    gpu = Session(backend="gpu")
    try:
        rho0 = _initial(gpu, cell)
        inputs = _inputs(gpu, rho0, "box_uniform")
        with pytest.raises(ValueError, match="strategy"):
            _stress_matrix(gpu, inputs, "box_uniform", strategy="bogus")
        with pytest.raises(ValueError, match="kb_strategy"):
            calc_stress(
                gpu, [OCC], KWEIGHTS, inputs["energies"], [angular(UPF)],
                ewald=inputs["ewald"], strategy="box", kb_strategy="bogus",
            )
        with pytest.raises(NotImplementedError):
            calc_stress(
                gpu, [OCC], KWEIGHTS, inputs["energies"], [angular(UPF)],
                ewald=inputs["ewald"], strategy="box", use_nlcc=True,
            )
        gpu._vxc_state["nspin"] = 2
        try:
            # nspin=2 缺 stress_state → 明确 ValueError
            with pytest.raises(ValueError, match="stress_state"):
                _stress_matrix(gpu, inputs, "box_uniform", strategy="box")
            # nspin=2 正例（W6-1：嵌套占据 + 合法 stress_state；显式 ψ 直入 device 核）
            from adm.session import init_box_cache, init_vloc_lr_g  # noqa: PLC0415
            from adm.session._staging import calc_vh_vloc_vxc  # noqa: PLC0415
            from box_force_state import SPECIES  # noqa: PLC0415

            npt = int(gpu.ngrid_x * gpu.ngrid_y * gpu.ngrid_z)
            rho_spin = np.full((npt, 2), 0.5 * 8.0 / float(gpu.volume))
            _rho_xc, _exc, vxc_spin = calc_vh_vloc_vxc(
                gpu, rho_spin, [UPF], SPECIES, POSITIONS, spin_index=0
            )
            gpu.potential_grid()
            init_box_cache(gpu, [UPF])
            init_vloc_lr_g(gpu, "mask")
            wave = np.array(gpu.wfc(0))
            stress_state = {
                "nspin": 2,
                "xc": "lda_pz",
                "rho_spin_grid": rho_spin,
                "vxc_spin": vxc_spin,
                "wfc": [[wave[:2]], [wave[2:4]]],
            }
            occ_nested = [[np.array([2.0, 2.0])], [np.array([2.0, 2.0])]]
            spin_stress = calc_stress(
                gpu, occ_nested, KWEIGHTS, inputs["energies"], [angular(UPF)],
                ewald=inputs["ewald"], stress_state=stress_state, strategy="box",
                kb_strategy="box_uniform",
            )
            assert np.all(np.isfinite(spin_stress))
            assert float(np.max(np.abs(spin_stress))) > 1e-8
            assert np.array_equal(np.array(gpu.wfc(0)), wave)
        finally:
            gpu._vxc_state["nspin"] = 1
        moved = POSITIONS.copy()
        moved[0, 0] += 0.05
        from adm.session import set_positions_charges

        set_positions_charges(gpu, moved, np.asarray(gpu.charges(), dtype=np.float64).ravel())
        with pytest.raises(RuntimeError):
            _stress_matrix(gpu, inputs, "box_uniform", strategy="box")
    finally:
        if not gpu.closed:
            gpu.clean()


@pytest.mark.parametrize("cell_name", ["ortho", "shear"])
@pytest.mark.parametrize("kb_strategy", ["box_uniform", "box_spherical"])
def test_gpu_box_scf_energy_fd(cell_name: str, kb_strategy: str) -> None:
    """硬门 2（GPU）：盒自身 SCF 收敛总能 6 分量中心差分 vs 解析盒应力（≤1e-6）。"""
    cell0 = cell_of(cell_name)
    session = Session(backend="gpu")
    try:
        rho0 = _initial(session, cell0)
        rho_new, dr2, denergy, nit = run_scf(session, UPF, POSITIONS, rho0, kb_strategy)
        inputs = _inputs(session, rho_new, kb_strategy)
        stress = _stress_matrix(session, inputs, kb_strategy, strategy="box")
        declaration = box_declaration(session)
        step = 2e-4
        fd = np.zeros((3, 3))
        floors = []
        for component in COMPONENTS:
            values = []
            for sign in (1.0, -1.0):
                cell, positions = strain_geometry(cell0, POSITIONS, component, sign * step)
                leg = Session(backend="gpu")
                try:
                    prepare_session(
                        UPF, cell, positions, declaration=declaration, session=leg
                    )
                    rho_leg, dr2p, dep, nitp = run_scf(
                        leg, UPF, positions, rho_new, kb_strategy
                    )
                    floors.append((dr2p, dep, nitp))
                    energy = box_energy_dict(leg, UPF, positions, rho_leg, kb_strategy)
                    values.append(float(energy["energy"]))
                finally:
                    if not leg.closed:
                        leg.clean()
            index = COMPONENTS.index(component)
            row, column = STRAIN_COMPONENTS[index]
            value = (values[0] - values[1]) / (2.0 * step) / float(session.volume)
            fd[row, column] = fd[column, row] = value
        worst = float(np.max(np.abs(voigt6(stress) - voigt6(fd))))
        print(
            f"BOX_STRESS_GPU_SCF_FD {cell_name} {kb_strategy} worst={worst:.3e} "
            f"max|sigma|={float(np.max(np.abs(voigt6(fd)))):.5e} step={step:.1e} "
            f"dr2={dr2:.2e} dE={denergy:.2e} iters={nit} "
            f"floor_dr2={max(x[0] for x in floors):.2e} floor_dE={max(x[1] for x in floors):.2e}"
        )
        assert worst <= 1e-6, worst
    finally:
        if not session.closed:
            session.clean()
