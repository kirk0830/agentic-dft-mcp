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
    SI_SPECIES_INDEX,
    make_session,
)


def _session_with_potential():
    session = make_session()
    session.allocate_eigensolve(SI_NBAND, SI_EXPANSION)
    session.allocate_potential()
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
