"""I55c：NLCC 应力⑦ 的 run 来源守卫（nspin=2 / 非 lda_pz 显式拒）。

守卫语义（编排者裁决增补）：判据源＝``_vxc_state`` 的 run 级 ``xc``/``nspin``；显式
``push_vxc_grid`` 只抹 ``meta`` 不抹 run 记录；无 run 记录（纯显式 push 数据面）放行。
覆盖四类必含用例：pbe run+push 拒 / lda_pz run+push 放行 / 纯 push 放行 / nspin2 run 拒，
以及多物种 ``_fill_core_staging`` 入口拒。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from si_fixtures import SI_EXPANSION, SI_NBAND

from adm.io import read_upf
from adm.scf.stress_analytic import ewald_reference
from adm.session import (
    Session,
    calc_vh_vloc_vxc,
    fill_forces_staging,
    init_pwproj_tables,
    init_stress_staging,
)
from adm.session._layout import density_rows, mesh_point_count, scatter_rows
from adm.session._reference import _angular_by_species, _flat_angular
from adm.session._staging import _species_mapping
from adm.session._stress import allocate_stress

REPO_ROOT = Path(__file__).resolve().parents[3]
PP_H = REPO_ROOT / "tests" / "data" / "H.LDA.UPF"
PP_C = REPO_ROOT / "tests" / "data" / "C.LDA.UPF"
LENGTH = 12.0
CUTOFF = 4.0
POSITIONS = np.array([[3.0, 6.0, 6.0], [9.0, 7.5, 8.0]], dtype=np.float64)


def _gaussian(session: Session, center: np.ndarray, width: float, total: float) -> np.ndarray:
    """C-order 全网格高斯场（与 ``test_box_borrow._gaussian`` 同式）。"""
    shape = (
        int(session.ngrid_x),
        int(session.ngrid_y),
        int(session.ngrid_z),
    )
    cell = np.diag(np.asarray(session.lattice(), dtype=np.float64).reshape(3, 3))
    axes = [
        np.arange(count, dtype=np.float64) * (length / count)
        for count, length in zip(shape, cell, strict=True)
    ]
    mesh = np.meshgrid(*axes, indexing="ij")
    coords = np.stack([axis.ravel() for axis in mesh], axis=1)
    diff = (coords - center + cell / 2.0) % cell - cell / 2.0
    values = np.exp(-np.sum(diff * diff, axis=1) / (2.0 * width * width))
    volume = float(np.prod(cell))
    values *= float(total) / (float(values.sum()) * volume / coords.shape[0])
    return values


def _synthetic_session(paths: tuple[Path, ...]):
    """最小合法 threads 备料链（单物种两原子 / 多物种每物种一原子）。"""
    bags = [read_upf(str(path)) for path in paths]
    if len(bags) == 1:
        positions = POSITIONS
        index = np.zeros(POSITIONS.shape[0], dtype=np.int32)
    else:
        positions = POSITIONS[: len(bags)]
        index = np.arange(len(bags), dtype=np.int32)
    angular = _angular_by_species(bags)
    session = Session()
    session.setup((np.eye(3) * LENGTH).ravel(), CUTOFF, np.zeros((1, 3)))
    session.allocate_eigensolve(SI_NBAND, SI_EXPANSION)
    session.allocate_kb(_flat_angular(_species_mapping(bags, index)), 1)
    session.allocate_rho()
    session.allocate_potential()
    session.allocate_forces(
        positions.shape[0],
        angular,
        [int(np.asarray(bag["mesh"]["r"]).size) for bag in bags],
        np.array([bag["nlcc"] is not None for bag in bags], dtype=np.uint8),
        index,
        4.0 * CUTOFF,
    )
    fill_forces_staging(session, bags, index, positions)
    init_pwproj_tables(session, bags)
    return session, bags, index, positions


def _ewald(session: Session, bags, index: np.ndarray, positions: np.ndarray) -> dict:
    charges = np.array([float(bags[int(kappa)]["header"]["z_valence"]) for kappa in index])
    cell = np.asarray(session.lattice(), dtype=np.float64).reshape(3, 3)
    return ewald_reference(cell, positions, charges, 4.0 * CUTOFF, float(session.volume))


def _stage_nlcc(session: Session, bags, index, positions, ewald: dict, core: np.ndarray):
    charges = np.asarray(session.charges(), dtype=np.float64).ravel()
    if len(bags) > 1:
        init_stress_staging(
            session,
            bags,
            positions,
            charges,
            ewald,
            use_nlcc=True,
            rho_core_grid=core,
            species_index=index,
        )
    else:
        init_stress_staging(
            session, bags[0], positions, charges, ewald, use_nlcc=True, rho_core_grid=core
        )


def test_pbe_run_then_explicit_push_rejects_nlcc_staging() -> None:
    """精确洞回归：pbe run 后显式 push_vxc_grid 抹掉 meta.xc，run 级 xc 仍须拒。"""
    session, bags, index, positions = _synthetic_session((PP_C,))
    try:
        density = _gaussian(session, positions[0], 1.2, 2.0)
        core = 0.1 + 0.05 * _gaussian(session, positions[1], 1.0, 1.0)
        calc_vh_vloc_vxc(
            session, density, bags, index, positions, rho_core_grid=core, xc="pbe"
        )
        assert session._vxc_state["xc"] == "pbe"
        npt = mesh_point_count(session)
        session.push_vxc_grid(scatter_rows(np.zeros(npt), density_rows(session), npt))
        assert session._vxc_state["meta"]["xc"] is None
        assert session._vxc_state["xc"] == "pbe"
        ewald = _ewald(session, bags, index, positions)
        allocate_stress(session, float(ewald["alpha"]))
        with pytest.raises(NotImplementedError, match="pbe"):
            _stage_nlcc(session, bags, index, positions, ewald, core)
    finally:
        session.clean()


def test_lda_pz_run_then_explicit_push_allows_nlcc_staging() -> None:
    """活路：lda_pz run + 显式 push_vxc_grid 仍放行 NLCC staging。"""
    session, bags, index, positions = _synthetic_session((PP_C,))
    try:
        density = _gaussian(session, positions[0], 1.2, 2.0)
        core = 0.1 + 0.05 * _gaussian(session, positions[1], 1.0, 1.0)
        calc_vh_vloc_vxc(
            session, density, bags, index, positions, rho_core_grid=core, xc="lda_pz"
        )
        npt = mesh_point_count(session)
        session.push_vxc_grid(
            scatter_rows(_gaussian(session, positions[1], 1.2, 1.0), density_rows(session), npt)
        )
        assert session._vxc_state["xc"] == "lda_pz"
        ewald = _ewald(session, bags, index, positions)
        allocate_stress(session, float(ewald["alpha"]))
        _stage_nlcc(session, bags, index, positions, ewald, core)
        assert np.asarray(session.stress_vxc_g()).ndim == 1
    finally:
        session.clean()


def test_pure_push_without_run_allows_nlcc_staging() -> None:
    """纯显式 push 数据面（无 run 记录）放行：边界由 ADR-0056 §3.2 自负其责。"""
    session, bags, index, positions = _synthetic_session((PP_C,))
    try:
        density = _gaussian(session, positions[0], 1.2, 2.0)
        core = 0.1 + 0.05 * _gaussian(session, positions[1], 1.0, 1.0)
        npt = mesh_point_count(session)
        session.push_rho_grid(scatter_rows(density, density_rows(session), npt))
        session.push_vxc_grid(
            scatter_rows(_gaussian(session, positions[1], 1.2, 1.0), density_rows(session), npt)
        )
        assert session._vxc_state["xc"] is None
        ewald = _ewald(session, bags, index, positions)
        allocate_stress(session, float(ewald["alpha"]))
        _stage_nlcc(session, bags, index, positions, ewald, core)
        assert np.asarray(session.stress_vxc_g()).ndim == 1
    finally:
        session.clean()


def test_nspin2_run_rejects_nlcc_staging_host() -> None:
    """nspin=2 run（lda_pz）仍拒：非自旋感知重算无参考与 FD 背书。"""
    session, bags, index, positions = _synthetic_session((PP_C,))
    try:
        density = _gaussian(session, positions[0], 1.2, 2.0)
        spin_density = np.stack((0.6 * density, 0.4 * density), axis=-1)
        core = 0.1 + 0.05 * _gaussian(session, positions[1], 1.0, 1.0)
        calc_vh_vloc_vxc(
            session,
            spin_density,
            bags,
            index,
            positions,
            rho_core_grid=core,
            xc="lda_pz",
            spin_index=0,
        )
        assert session._vxc_state["nspin"] == 2
        ewald = _ewald(session, bags, index, positions)
        allocate_stress(session, float(ewald["alpha"]))
        with pytest.raises(NotImplementedError, match="nspin=2"):
            _stage_nlcc(session, bags, index, positions, ewald, core)
    finally:
        session.clean()


def test_multispecies_entry_rejects_pbe_nlcc_staging() -> None:
    """多物种 ``_fill_core_staging`` 入口同守卫（pbe run 拒）。"""
    session, bags, index, positions = _synthetic_session((PP_H, PP_C))
    try:
        density = _gaussian(session, positions[0], 1.2, 2.0)
        core = 0.1 + 0.05 * _gaussian(session, positions[1], 1.0, 1.0)
        calc_vh_vloc_vxc(
            session, density, bags, index, positions, rho_core_grid=core, xc="pbe"
        )
        ewald = _ewald(session, bags, index, positions)
        allocate_stress(session, float(ewald["alpha"]))
        with pytest.raises(NotImplementedError, match="pbe"):
            _stage_nlcc(session, bags, index, positions, ewald, core)
    finally:
        session.clean()
