"""ADR-0085 增补 A5 / A5.1（W6-1）：``nspin=2`` 盒策略 E/F/S GPU 轨基本门。

固定场跨轨一致（threads vs GPU × 双档 ``kb_strategy``，能量/力/应力 ≤1e-12）、零大数组 D2H
（只回小标量/小数组）、零借场、显式 ψ 直入 device 核不碰驻留 ``wfc`` 槽。
"""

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

assert gpu_available(), "test_gpu_box_nspin2 需要可用 CUDA GPU"

import cupy  # noqa: E402

from adm.session import Session  # noqa: E402
from box_force_state import POSITIONS, alpha_of  # noqa: E402
from box_spin_state import (  # noqa: E402
    channel_rows_for_force,
    expand_for_outputs,
    initial_density,
    spin_box_stress,
    spin_energy,
    spin_force,
    spin_run_scf,
    spin_session,
    spin_stress_state,
    sync_spin_fields,
)
from box_force_state import read_upf_si  # noqa: E402
from gpu_cases import gpu_only  # noqa: E402

pytestmark = gpu_only
UPF = read_upf_si()
STRATEGIES = ("box_uniform", "box_spherical")


def _threads_reference(kb_strategy: str) -> dict:
    session = spin_session(UPF)
    try:
        state = spin_run_scf(
            session, UPF, POSITIONS, initial_density(session), kb_strategy
        )
        _rho_xc, _exc, vxc = expand_for_outputs(session, UPF, POSITIONS, state["rho"])
        channels = channel_rows_for_force(state["wfc"])
        energy = spin_energy(
            session, UPF, POSITIONS, state["rho"], state["evals"], state["wfc"], kb_strategy
        )
        force = spin_force(
            session, UPF, kb_strategy, alpha_of(session), wfc_by_channel=channels
        )
        stress_state = spin_stress_state(state["rho"], vxc, state["wfc"])
        stress = spin_box_stress(session, UPF, kb_strategy, state["energy"], stress_state)
        return {"state": state, "energy": energy, "force": force, "stress": stress, "vxc": vxc}
    finally:
        session.clean()


@pytest.mark.parametrize("kb_strategy", STRATEGIES)
def test_gpu_box_nspin2_e_f_s_matches_threads(kb_strategy: str, monkeypatch) -> None:
    """固定场 ``nspin=2`` 盒能量/力/应力 threads vs GPU ≤1e-12；无大数组 D2H；零借场。"""
    from adm.scf.ewald import calc_ewald_energy
    from adm.session import _box_borrow, calc_energy, calc_stress
    from box_spin_state import OCC_FLAT, OCC_NESTED, spin_stress_inputs
    from box_force_state import CHARGES, KWEIGHTS, SPECIES, angular

    def forbid(*_args, **_kwargs):
        raise AssertionError("box nspin=2 禁止借场 get_or_gather")

    monkeypatch.setattr(_box_borrow, "get_or_gather", forbid, raising=False)
    ref = _threads_reference(kb_strategy)
    state = ref["state"]
    gpu = Session(backend="gpu")
    try:
        spin_session(UPF, session=gpu, backend="gpu")
        sync_spin_fields(gpu, UPF, POSITIONS, state["rho"])
        rho_xc, exc, vxc = expand_for_outputs(gpu, UPF, POSITIONS, state["rho"])
        energies, ewald = spin_stress_inputs(gpu, UPF, state["energy"])
        cell = np.asarray(gpu.lattice(), dtype=np.float64).reshape(3, 3)
        ewald_energy = float(
            calc_ewald_energy(cell, POSITIONS, CHARGES, float(gpu.forces_cutoff_rho_hartree))
        )
        alpha = alpha_of(gpu)
        channels = channel_rows_for_force(state["wfc"])
        stress_state = spin_stress_state(state["rho"], vxc, state["wfc"])
        wave_before = np.array(gpu.wfc(0), copy=True)
        calls: list[int] = []
        state_flag = {"in_asnumpy": 0}
        original_asnumpy = cupy.asnumpy
        original_get = cupy.ndarray.get

        def wrapped_asnumpy(arr, *args, **kwargs):
            calls.append(int(arr.nbytes))
            state_flag["in_asnumpy"] += 1
            try:
                return original_asnumpy(arr, *args, **kwargs)
            finally:
                state_flag["in_asnumpy"] -= 1

        def wrapped_get(arr, *args, **kwargs):
            if state_flag["in_asnumpy"] == 0:
                calls.append(int(arr.nbytes))
            return original_get(arr, *args, **kwargs)

        monkeypatch.setattr(cupy, "asnumpy", wrapped_asnumpy)
        try:
            monkeypatch.setattr(cupy.ndarray, "get", wrapped_get)
        except (TypeError, AttributeError):
            pass
        energy = calc_energy(
            gpu, OCC_NESTED, KWEIGHTS, ewald_energy, nspin=2, strategy="box",
            kb_strategy=kb_strategy, rho_val_grid=state["rho"], rho_total_grid=rho_xc,
            exc_grid=exc, vxc_grid=vxc, wfc_by_channel=state["wfc"],
            evals_by_channel=state["evals"],
        )
        status, force = gpu.forces(
            SPECIES, [angular(UPF)], np.array([0], dtype=np.uint8), [OCC_FLAT], KWEIGHTS,
            alpha, strategy="box", kb_strategy=kb_strategy, wfc_by_channel=channels,
        )
        assert status.name == "OK"
        stress = calc_stress(
            gpu, OCC_NESTED, KWEIGHTS, energies, [angular(UPF)], ewald=ewald,
            stress_state=stress_state, strategy="box", kb_strategy=kb_strategy,
        )
        repeated = calc_stress(
            gpu, OCC_NESTED, KWEIGHTS, energies, [angular(UPF)], ewald=ewald,
            stress_state=stress_state, strategy="box", kb_strategy=kb_strategy,
        )
        assert np.array_equal(stress, repeated)
        worst_e = max(abs(energy[key] - ref["energy"][key]) for key in ref["energy"])
        worst_f = float(np.max(np.abs(force - ref["force"])))
        worst_s = float(np.max(np.abs(stress - ref["stress"])))
        print(
            f"BOX_SPIN_GPU {kb_strategy} dE={worst_e:.3e} dF={worst_f:.3e} dS={worst_s:.3e} "
            f"max|F|={float(np.max(np.abs(force))):.6f} "
            f"max|S|={float(np.max(np.abs(stress))):.5e} d2h_max={max(calls)}"
        )
        assert worst_e <= 1e-12
        assert worst_f <= 1e-12
        assert worst_s <= 1e-12
        assert float(np.max(np.abs(force))) > 1e-3
        assert float(np.max(np.abs(stress))) > 1e-6
        assert calls, "期待至少一次小 D2H（结果标量/小数组）"
        # canonical 保留四项（含 Ewald 实空间 O(natom²) 小表）有小表豁免 ≤4096 B；盒三项自身另测
        assert all(nbytes <= 4096 for nbytes in calls), f"大数组 D2H 违规: {calls}"
        # 盒三项（nspin=2 显式通道拼接 ψ 直入 device 核）只回 3×6 f64
        from adm.session._box_hpsi import prepare_box_operator
        from adm.session._box_spin import (  # noqa: PLC0415
            concat_rows,
            concat_weights,
            spin_channels,
            spin_counts,
        )
        from adm.session._box_stress import _box_three_gpu
        from box_spin_state import OCC_NESTED as SPIN_OCC

        calls.clear()
        kb_spherical, layout = prepare_box_operator(gpu, 0, kb_strategy)
        channels_n = spin_channels(SPIN_OCC, 1)
        counts_n = spin_counts(channels_n, None, 1)
        _box_three_gpu(
            gpu, gpu._impl, kb_spherical, layout,
            concat_weights(channels_n, KWEIGHTS, counts_n),
            psi=concat_rows(state["wfc"], counts_n, 0, int(gpu.wave_count(0))),
        )
        assert calls and all(nbytes <= 1024 for nbytes in calls), f"盒三项 D2H 越界: {calls}"
        assert sum(1 for nbytes in calls if nbytes == 48) >= 3, f"缺三个 Voigt6 回传: {calls}"
        assert np.array_equal(np.array(gpu.wfc(0)), wave_before)
    finally:
        if not gpu.closed:
            gpu.clean()
