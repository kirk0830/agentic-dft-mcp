"""T5a 填充原语门共享常量 / helper / module-scope 夹具（原 ``test_staging.py`` 顶部搬移）。

复用上级 :mod:`conftest` 的 Si 金刚石体系常量 / oracle helper（``make_session`` /
``potential_staging`` / ``SI_*``）与 ``test_scf.conftest`` 的 UPF 路径 / ``diamond_cell``。
本文件只承载共享夹具与 oracle 参考算式，不含测试断言。
"""

from __future__ import annotations

import numpy as np
import pytest

from adm.io import read_upf
from adm.scf import (
    BOHR_PER_ANGSTROM,
    calc_rho_from_atomic,
    calc_structure_factor,
    calc_rho_from_core,
    enumerate_kpoints,
    fft_g_to_grid,
)
from adm.session import (
    Session,
    init_gplusk_ekin_kb,
    init_pwproj_tables,
    fill_forces_staging,
    calc_vh_vloc_vxc,
)
from si_fixtures import (
    SI_ANGULAR,
    SI_CELL_BOHR,
    SI_CUTOFF_HARTREE,
    SI_EXPANSION,
    SI_NBAND,
    SI_POSITIONS_BOHR,
    SI_SPECIES_INDEX,
    make_session,
    potential_staging,
)
from test_scf.conftest import DATA_DIR, H_PP_PATH, PP_PATH, diamond_cell

C_PP_PATH = DATA_DIR / "C.LDA.UPF"
SIC_LATTICE_ANGSTROM = 4.36
SIC_CUTOFF_HARTREE = 20.0
SIC_CELL_BOHR = diamond_cell(SIC_LATTICE_ANGSTROM) * BOHR_PER_ANGSTROM
SIC_FRACTIONAL = np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]])
SIC_POSITIONS_BOHR = SIC_FRACTIONAL @ SIC_CELL_BOHR
SIC_SPECIES_INDEX = np.array([0, 1], dtype=np.int32)
SIC_ANGULAR = [np.array([0, 0, 1, 1], dtype=np.int32)]
C_ANGULAR = np.array([0, 0, 1, 1], dtype=np.int32)
H_ANGULAR = np.array([0, 0, 1], dtype=np.int32)

STAGING_TOL = 1e-13
DENSITY_TOL = 1e-13


def _unit_vectors(npt):
    return np.ones(int(npt), dtype=np.complex128)


def _presence(pseudopotential):
    return np.array([1 if pseudopotential["nlcc"] is not None else 0], dtype=np.uint8)


def _build_session(
    cell,
    cutoff,
    k_cart,
    *,
    natom,
    angular_by_species,
    radial_sizes,
    presence,
    species_index,
):
    """setup + allocate_*（allocate_forces 的驻留前置：eigensolve/kb）。"""
    session = Session()
    session.setup(
        np.asarray(cell, dtype=np.float64).ravel(),
        float(cutoff),
        np.asarray(k_cart, dtype=np.float64),
    )
    session.allocate_eigensolve(SI_NBAND, SI_EXPANSION)
    session.allocate_kb(angular_by_species[0], natom)
    session.allocate_rho()
    session.allocate_potential()
    session.allocate_forces(
        natom, angular_by_species, radial_sizes, presence, species_index, 4.0 * float(cutoff)
    )
    return session


def _core_density(basis, pseudopotential, positions, volume):
    """NLCC 芯密度（C-order 实空间）：逐原子结构因子叠加后逆变换。"""
    structure_factor = calc_structure_factor(np.asarray(basis["g_cart"]), positions)
    core_g = calc_rho_from_core(
        np.sqrt(np.asarray(basis["g2"], dtype=np.float64)),
        structure_factor,
        pseudopotential["mesh"]["r"],
        pseudopotential["mesh"]["rab"],
        np.asarray(pseudopotential["nlcc"], dtype=np.float64),
        float(volume),
    )
    return np.asarray(fft_g_to_grid(core_g, basis["grid_shape"])).real


def _initial_rho_reference(basis, species_bag, species_index, positions, volume):
    """初始猜测 oracle：逐物种 ``calc_rho_from_atomic``/``calc_rho_from_core`` 叠加后逆变换。"""
    g_cart = np.asarray(basis["g_cart"], dtype=np.float64)
    g_norm = np.linalg.norm(g_cart, axis=1)
    index = np.asarray(species_index)
    rho_g = np.zeros(int(basis["npt"]), dtype=np.complex128)
    core_g = np.zeros(int(basis["npt"]), dtype=np.complex128)
    for kappa, pseudopotential in enumerate(species_bag):
        weights = (index == kappa).astype(np.float64)
        factor = calc_structure_factor(g_cart, positions, weights=weights)
        mesh = pseudopotential["mesh"]
        rho_g += calc_rho_from_atomic(
            g_norm, factor, mesh["r"], mesh["rab"], pseudopotential["rhoatom"], float(volume)
        )
        if pseudopotential["nlcc"] is not None:
            core_g += calc_rho_from_core(
                g_norm,
                factor,
                mesh["r"],
                mesh["rab"],
                np.asarray(pseudopotential["nlcc"], dtype=np.float64),
                float(volume),
            )
    return (
        np.asarray(fft_g_to_grid(rho_g, basis["grid_shape"])).real,
        np.asarray(fft_g_to_grid(core_g, basis["grid_shape"])).real,
    )


@pytest.fixture(scope="module")
def si_staged(si_pseudopotential, si_basis, si_scf):
    """Si 全覆盖 staging：位置/电荷 + cache + 逐物种表 + 三势（含 NLCC 芯）+ assembly。"""
    pseudopotential = si_pseudopotential
    radial_size = int(pseudopotential["mesh"]["r"].size)
    session = _build_session(
        SI_CELL_BOHR,
        SI_CUTOFF_HARTREE,
        np.zeros((1, 3)),
        natom=2,
        angular_by_species=[SI_ANGULAR],
        radial_sizes=[radial_size],
        presence=_presence(pseudopotential),
        species_index=SI_SPECIES_INDEX,
    )
    fill_forces_staging(session, [pseudopotential], SI_SPECIES_INDEX, SI_POSITIONS_BOHR)
    init_gplusk_ekin_kb(
        session, [pseudopotential], SI_SPECIES_INDEX, SI_POSITIONS_BOHR, np.zeros((1, 3))
    )
    core_full = _core_density(si_basis, pseudopotential, SI_POSITIONS_BOHR, session.volume)
    rho_val = np.asarray(si_scf["rho_grid"], dtype=np.float64)
    calc_vh_vloc_vxc(
        session,
        rho_val,
        [pseudopotential],
        SI_SPECIES_INDEX,
        SI_POSITIONS_BOHR,
        core_full,
    )
    session.potential_grid()

    proto = make_session()
    proto.allocate_rho()
    proto.allocate_potential()
    reference = potential_staging(proto, si_basis, rho_val, pseudopotential, core_full=core_full)
    proto.clean()

    yield {
        "session": session,
        "pseudopotential": pseudopotential,
        "basis": si_basis,
        "rho_val": rho_val,
        "core_full": core_full,
        "reference": reference,
    }
    session.clean()


@pytest.fixture(scope="module")
def si_mp(si_pseudopotential, si_basis):
    reciprocal = np.asarray(si_basis["reciprocal"], dtype=np.float64)
    kpoints = enumerate_kpoints((2, 2, 2), reciprocal)
    session = _build_session(
        SI_CELL_BOHR,
        SI_CUTOFF_HARTREE,
        kpoints["k_cart"],
        natom=2,
        angular_by_species=[SI_ANGULAR],
        radial_sizes=[int(si_pseudopotential["mesh"]["r"].size)],
        presence=_presence(si_pseudopotential),
        species_index=SI_SPECIES_INDEX,
    )
    init_gplusk_ekin_kb(
        session, [si_pseudopotential], SI_SPECIES_INDEX, SI_POSITIONS_BOHR, kpoints["k_cart"]
    )
    yield {"session": session, "basis": si_basis, "kpoints": kpoints,
           "pseudopotential": si_pseudopotential}
    session.clean()


@pytest.fixture(scope="module")
def sic_staged():
    silicon = read_upf(PP_PATH)
    carbon = read_upf(C_PP_PATH)
    species_bag = [silicon, carbon]
    presence = np.array([_presence(silicon)[0], _presence(carbon)[0]], dtype=np.uint8)
    session = _build_session(
        SIC_CELL_BOHR,
        SIC_CUTOFF_HARTREE,
        np.zeros((1, 3)),
        natom=2,
        angular_by_species=[SI_ANGULAR, C_ANGULAR],
        radial_sizes=[
            int(silicon["mesh"]["r"].size),
            int(carbon["mesh"]["r"].size),
        ],
        presence=presence,
        species_index=SIC_SPECIES_INDEX,
    )
    fill_forces_staging(session, species_bag, SIC_SPECIES_INDEX, SIC_POSITIONS_BOHR)
    # threads 轨径向表走 pwproj F 组（25d-3b）：按 staging 守卫序 allocate_forces → allocate_pwproj。
    init_pwproj_tables(session, species_bag)
    yield {"session": session, "species_bag": species_bag}
    session.clean()
