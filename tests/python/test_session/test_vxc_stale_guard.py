"""vxc stale 守卫（26q / 修复 4）：自旋力/应力的驻留 ``vxc_grid()`` 单槽有效性拦截。

用户裁决：自旋势槽**加守卫不改双槽**（Python 层拦截；C++ 核与单通道槽设计不变）。守卫三类失败：
未算 vxc、密度换代后 vxc 过期、单通道势非两道均值；``nspin=1`` 与 per-channel ``stress_state``
（``stress_xc_spin`` 路径）豁免。
"""

from __future__ import annotations

import numpy as np
import pytest

from adm.session import calc_stress
from adm.session._layout import mesh_point_count
from adm.session._stress import _guard_vxc, _note_spin_mode, _record_vxc_meta
from si_fixtures import (
    SI_ANGULAR,
    SI_EXPANSION,
    SI_KWEIGHTS,
    SI_NBAND,
    SI_OCCUPATION,
    SI_SPECIES_INDEX,
    make_session,
)


def _session_with_potential():
    session = make_session()
    session.allocate_eigensolve(SI_NBAND, SI_EXPANSION)
    session.allocate_potential()
    session.allocate_rho()
    return session


def _call_forces(session) -> None:
    session.forces(
        SI_SPECIES_INDEX,
        [SI_ANGULAR],
        np.zeros(1, dtype=np.uint8),
        [np.zeros(1, dtype=np.float64)],
        SI_KWEIGHTS,
        0.8,
    )


def _spin_session():
    session = _session_with_potential()
    _note_spin_mode(session, 2)
    return session


def test_spin_forces_require_vxc_before_guard() -> None:
    session = _spin_session()
    with pytest.raises(RuntimeError, match="自旋计算需先调 calc_vh_vloc_vxc"):
        _call_forces(session)


def test_stale_vxc_after_density_change_raises() -> None:
    session = _spin_session()
    _record_vxc_meta(session, 2, 0)
    session.push_rho_grid(np.zeros(mesh_point_count(session)))
    with pytest.raises(RuntimeError, match="vxc 势已过期"):
        _call_forces(session)


def test_single_channel_vxc_rejected_for_spin_forces() -> None:
    session = _spin_session()
    _record_vxc_meta(session, 2, 0)
    with pytest.raises(RuntimeError, match="自旋力需两道均值势"):
        _call_forces(session)


def test_mean_vxc_push_satisfies_spin_guard() -> None:
    session = _spin_session()
    _record_vxc_meta(session, 2, 0)
    npt = mesh_point_count(session)
    session.push_vxc_grid(np.zeros(npt))
    _guard_vxc(session, "forces")
    session.push_rho_grid(np.zeros(npt))
    with pytest.raises(RuntimeError, match="vxc 势已过期"):
        _guard_vxc(session, "forces")


def test_nspin_one_exempt_from_vxc_guard() -> None:
    session = _session_with_potential()
    _guard_vxc(session, "forces")
    _record_vxc_meta(session, 1, None)
    session.push_rho_grid(np.zeros(mesh_point_count(session)))
    _guard_vxc(session, "forces")


def test_calc_stress_per_channel_state_exempt_from_vxc_guard() -> None:
    session = _spin_session()
    _record_vxc_meta(session, 2, 0)
    npt = mesh_point_count(session)
    session.push_rho_grid(np.zeros(npt))
    state = {
        "nspin": 2,
        "xc": "lda_pz",
        "rho_spin_grid": np.zeros((npt, 2)),
        "vxc_spin": np.zeros((npt, 2)),
    }
    with pytest.raises(RuntimeError) as excinfo:
        calc_stress(session, [], np.zeros(0), {}, [], ewald={}, stress_state=state)
    assert "allocate_stress" in str(excinfo.value)
    assert "vxc" not in str(excinfo.value)


def test_calc_stress_without_spin_state_is_guarded() -> None:
    session = _spin_session()
    _record_vxc_meta(session, 2, 0)
    session.push_rho_grid(np.zeros(mesh_point_count(session)))
    with pytest.raises(RuntimeError, match="vxc 势已过期"):
        calc_stress(session, [], np.zeros(0), {}, [], ewald={})


# ---- C4：rho_from_wfc / g_to_grid 覆盖写接入既有密度代际（失效注入）----------------
def _spin_session_with_rho():
    session = _session_with_potential()
    _note_spin_mode(session, 2)
    return session


def _seed_wfc(session) -> None:
    front = np.zeros_like(np.asarray(session.wfc(0)))
    front[0, 0] = 1.0 + 0.0j
    session.push_wfc(0, front)


def test_rho_from_wfc_stales_vxc_for_spin_forces() -> None:
    session = _spin_session_with_rho()
    _seed_wfc(session)
    assert not np.any(np.asarray(session.rho_grid()))
    _record_vxc_meta(session, 2, 0)
    generation = session._vxc_state["generation"]
    session.rho_from_wfc(0, None, SI_OCCUPATION)
    assert session._vxc_state["generation"] == generation + 1
    assert np.any(np.asarray(session.rho_grid()))
    with pytest.raises(RuntimeError, match="vxc 势已过期"):
        _call_forces(session)


def test_rho_from_wfc_stales_vxc_for_spin_calc_stress() -> None:
    session = _spin_session_with_rho()
    _seed_wfc(session)
    _record_vxc_meta(session, 2, 0)
    session.rho_from_wfc(0, None, SI_OCCUPATION)
    with pytest.raises(RuntimeError, match="vxc 势已过期"):
        calc_stress(session, [], np.zeros(0), {}, [], ewald={})


def test_without_rho_from_wfc_vxc_guard_passes() -> None:
    session = _spin_session_with_rho()
    _record_vxc_meta(session, 2, 0)
    session.push_vxc_grid(np.zeros(mesh_point_count(session)))
    _guard_vxc(session, "forces")
    with pytest.raises(RuntimeError) as excinfo:
        calc_stress(session, [], np.zeros(0), {}, [], ewald={})
    assert "allocate_stress" in str(excinfo.value)
    assert "vxc" not in str(excinfo.value)


def test_g_to_grid_stales_vxc_for_spin_forces() -> None:
    session = _spin_session_with_rho()
    _record_vxc_meta(session, 2, 0)
    generation = session._vxc_state["generation"]
    session.g_to_grid(None, None)
    assert session._vxc_state["generation"] == generation + 1
    with pytest.raises(RuntimeError, match="vxc 势已过期"):
        _call_forces(session)


@pytest.mark.parametrize(
    "push_name",
    ["push_rho_complex", "push_rho_grid", "push_rho_g"],
)
def test_push_rho_writes_keep_bumping_generation(push_name: str) -> None:
    session = _spin_session_with_rho()
    _record_vxc_meta(session, 2, 0)
    npt = mesh_point_count(session)
    values = (
        np.zeros(npt, dtype=np.complex128)
        if push_name != "push_rho_grid"
        else np.zeros(npt, dtype=np.float64)
    )
    generation = session._vxc_state["generation"]
    getattr(session, push_name)(values)
    assert session._vxc_state["generation"] == generation + 1
    with pytest.raises(RuntimeError, match="vxc 势已过期"):
        _call_forces(session)
