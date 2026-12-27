"""G1/G2/G5/G6 三势 staging 门：Hartree / 局域 / XC 与 agent 组装势（ADR-0039 T5a）。

三势逐项对 ``adm.scf`` oracle（G1）；改 ``vxc_grid()`` 元素经 ``potential_grid()`` 下游势变（G2）；
SiC 逐物种形状因子乘各自 ``S_κ`` 而非 species[0] 套全原子（G5）；NLCC 芯只进 XC、不进 Hartree（G6）。
"""

from __future__ import annotations

import numpy as np

from adm.scf import (
    calc_exc_vxc_lda_pz,
    calc_structure_factor,
    calc_vloc,
    enumerate_planewaves,
    fft_grid_to_g,
)
from adm.session import (
    density_g_rows,
    density_rows,
    calc_vh_vloc_vxc,
    gather_rows,
)
from adm.session._layout import mesh_point_count, scatter_rows
from si_fixtures import SI_POSITIONS_BOHR, SI_SPECIES_INDEX

from .conftest import (
    SIC_CELL_BOHR,
    SIC_CUTOFF_HARTREE,
    SIC_POSITIONS_BOHR,
    SIC_SPECIES_INDEX,
    STAGING_TOL,
    _unit_vectors,
)

#: 三势 staging vs Python oracle 的相对项（house norm ``atol + HOUSE_RTOL·|reference|``，
#: 卡 B ``assert_close`` 同形；复用卡 B ``GOLDEN_RTOL = 1e-10`` 同值，禁重复校准；与 rank 无关，
#: 不接 MPI 分档）。A1.7② 实测定档：本机 abk-py 全文件实测最坏 ``dev = 2.78e-17`` @ scale 6.21e-2，
#: :65/:130 两处 dev = 0.0 @ scale 3.44e-1 / 2.04e-1 ⇒ 选定 1e-10，裕度 ≫3×；原绝对底保留作地板。
HOUSE_RTOL = 1e-10


def test_potential_staging_matches_python_oracle(si_staged) -> None:
    session = si_staged["session"]
    reference = si_staged["reference"]
    basis = si_staged["basis"]
    g_rows = density_g_rows(session)
    real_rows = density_rows(session)
    assert np.allclose(
        gather_rows(np.asarray(session.rho_g()), g_rows), reference["rho_g"],
        rtol=HOUSE_RTOL, atol=STAGING_TOL,
    )
    assert np.allclose(
        gather_rows(np.asarray(session.vh_g()), g_rows), reference["vh_g"],
        rtol=HOUSE_RTOL, atol=STAGING_TOL,
    )
    assert np.allclose(
        gather_rows(np.asarray(session.vloc_g()), g_rows), reference["vloc_g"],
        rtol=HOUSE_RTOL, atol=STAGING_TOL,
    )
    assert np.allclose(
        gather_rows(np.asarray(session.vxc_grid()), real_rows), reference["vxc_full"],
        rtol=HOUSE_RTOL, atol=STAGING_TOL,
    )
    assembled = fft_grid_to_g(
        scatter_rows(
            np.asarray(session.potential_grid_field()), real_rows, mesh_point_count(session)
        ),
        basis["grid_shape"],
    )
    assert np.allclose(assembled, reference["potential_g"], rtol=HOUSE_RTOL, atol=1e-12)


def test_vxc_staging_flows_into_assembled_potential(si_staged) -> None:
    session = si_staged["session"]
    vxc_view = session.vxc_grid()
    original = float(np.asarray(vxc_view)[5])
    try:
        session.potential_grid()
        baseline = np.asarray(session.potential_grid_field()).copy()
        values = np.asarray(vxc_view).copy()
        values[5] = original + 1e-2
        session.push_vxc_grid(values)
        session.potential_grid()
        perturbed = np.asarray(session.potential_grid_field()).copy()
        assert not np.array_equal(perturbed, baseline)
        assert float(np.max(np.abs(perturbed - baseline))) > 1e-4
    finally:
        values = np.asarray(session.vxc_grid()).copy()
        values[5] = original
        session.push_vxc_grid(values)
        session.potential_grid()


def test_multispecies_potential_uses_each_species(sic_staged) -> None:
    session = sic_staged["session"]
    silicon, carbon = sic_staged["species_bag"]
    basis = enumerate_planewaves(SIC_CELL_BOHR, SIC_CUTOFF_HARTREE)
    g_cart = np.asarray(basis["g_cart"], dtype=np.float64)
    unit = _unit_vectors(basis["npt"])
    g_rows = density_g_rows(session)

    def _single_atom(pseudopotential):
        return calc_vloc(
            g_cart,
            unit,
            pseudopotential["mesh"]["r"],
            pseudopotential["mesh"]["rab"],
            pseudopotential["local"],
            float(basis["volume"]),
            float(pseudopotential["header"]["z_valence"]),
        )

    assert np.allclose(
        gather_rows(np.asarray(session.vloc_form_factor(0)), g_rows),
        _single_atom(silicon),
        rtol=HOUSE_RTOL,
        atol=STAGING_TOL,
    )
    assert np.allclose(
        gather_rows(np.asarray(session.vloc_form_factor(1)), g_rows),
        _single_atom(carbon),
        rtol=HOUSE_RTOL,
        atol=STAGING_TOL,
    )

    rho_val = _unit_vectors(basis["npt"]).real * 1e-3
    calc_vh_vloc_vxc(
        session, rho_val, [silicon, carbon], SIC_SPECIES_INDEX, SIC_POSITIONS_BOHR
    )
    vloc_expected = np.zeros(int(basis["npt"]), dtype=np.complex128)
    vloc_wrong = np.zeros(int(basis["npt"]), dtype=np.complex128)
    for kappa, pseudopotential in enumerate([silicon, carbon]):
        factor = calc_structure_factor(
            g_cart, SIC_POSITIONS_BOHR, weights=(SIC_SPECIES_INDEX == kappa).astype(np.float64)
        )
        vloc_expected += _single_atom(pseudopotential) * factor
        vloc_wrong += _single_atom(silicon) * factor
    got = gather_rows(np.asarray(session.vloc_g()), g_rows)
    assert np.allclose(got, vloc_expected, rtol=HOUSE_RTOL, atol=1e-12)
    assert float(np.max(np.abs(vloc_expected - vloc_wrong))) > 1e-3


def test_nlcc_core_only_enters_exchange_correlation(si_staged) -> None:
    session = si_staged["session"]
    pseudopotential = si_staged["pseudopotential"]
    rho_val = si_staged["rho_val"]
    core_full = si_staged["core_full"]
    g_rows = density_g_rows(session)
    real_rows = density_rows(session)

    calc_vh_vloc_vxc(
        session, rho_val, [pseudopotential], SI_SPECIES_INDEX, SI_POSITIONS_BOHR
    )
    rho_g_bare = gather_rows(np.asarray(session.rho_g()), g_rows).copy()
    vh_bare = gather_rows(np.asarray(session.vh_g()), g_rows).copy()
    vloc_bare = gather_rows(np.asarray(session.vloc_g()), g_rows).copy()
    vxc_bare = gather_rows(np.asarray(session.vxc_grid()), real_rows).copy()
    _exc_bare, vxc_expected = calc_exc_vxc_lda_pz(rho_val)
    assert np.allclose(vxc_bare, vxc_expected, rtol=HOUSE_RTOL, atol=STAGING_TOL)
    assert np.allclose(
        rho_g_bare, si_staged["reference"]["rho_g"], rtol=HOUSE_RTOL, atol=STAGING_TOL
    )
    assert np.allclose(vh_bare, si_staged["reference"]["vh_g"], rtol=HOUSE_RTOL, atol=STAGING_TOL)
    assert np.allclose(vloc_bare, si_staged["reference"]["vloc_g"], rtol=HOUSE_RTOL, atol=STAGING_TOL)

    calc_vh_vloc_vxc(
        session, rho_val, [pseudopotential], SI_SPECIES_INDEX, SI_POSITIONS_BOHR, core_full
    )
    vxc_core = gather_rows(np.asarray(session.vxc_grid()), real_rows)
    _exc_core, vxc_core_expected = calc_exc_vxc_lda_pz(rho_val + core_full)
    assert np.allclose(vxc_core, vxc_core_expected, rtol=HOUSE_RTOL, atol=STAGING_TOL)
    assert float(np.max(np.abs(vxc_core - vxc_bare))) > 1e-6
    assert np.allclose(
        gather_rows(np.asarray(session.rho_g()), g_rows),
        rho_g_bare,
        rtol=HOUSE_RTOL,
        atol=STAGING_TOL,
    )
    assert np.allclose(
        gather_rows(np.asarray(session.vh_g()), g_rows), vh_bare, rtol=HOUSE_RTOL, atol=STAGING_TOL
    )
    session.potential_grid()
