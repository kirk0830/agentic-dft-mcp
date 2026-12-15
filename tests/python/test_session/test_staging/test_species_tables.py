"""G1/G5/G6 逐物种表门：UPF ragged 表 / 形状因子 / NLCC 芯槽（ADR-0039 T5a）。

单物种 Si 的 β/D_ij/径向网格/形状因子对 ``adm.scf`` 显式对照（G1）；SiC 两物种 ragged 表逐物种
形状与形状因子互不串用（G5）；无 NLCC 时芯形状因子为 0 且局域形状因子非零（G6）。
"""

from __future__ import annotations

import numpy as np

from adm.scf import calc_rho_from_core, calc_vloc
from adm.session import (
    density_g_rows,
    set_positions_charges,
    init_kbproj_vloc_core_tables,
    gather_rows,
)
from si_fixtures import (
    SI_ANGULAR,
    SI_CUTOFF_RHO,
    SI_EXPANSION,
    SI_NBAND,
    SI_POSITIONS_BOHR,
    SI_SPECIES_INDEX,
    make_session,
)

from .conftest import STAGING_TOL, _unit_vectors


def test_species_tables_match_upf_arrays(si_staged) -> None:
    session = si_staged["session"]
    pseudopotential = si_staged["pseudopotential"]
    basis = si_staged["basis"]
    expected_beta = np.concatenate(
        [np.asarray(data["radial"], dtype=np.float64).ravel()
         for data in pseudopotential["nonlocal"]["beta"]]
    )
    # threads 轨径向表统一走 pwproj F 组（D 组径向四槽零读写；25d-3b）。
    assert np.array_equal(np.asarray(session.pwproj_radial(0)), expected_beta)
    assert np.array_equal(np.asarray(session.pwproj_grid_radius(0)), pseudopotential["mesh"]["r"])
    assert np.array_equal(np.asarray(session.pwproj_grid_weights(0)), pseudopotential["mesh"]["rab"])
    assert np.asarray(session.pwproj_angular_momenta(0)).tolist() == [0, 1]
    assert np.asarray(session.pwproj_radial_indices(0)).tolist() == [0, 0]

    g_cart = np.asarray(basis["g_cart"], dtype=np.float64)
    unit = _unit_vectors(basis["npt"])
    local = calc_vloc(
        g_cart,
        unit,
        pseudopotential["mesh"]["r"],
        pseudopotential["mesh"]["rab"],
        pseudopotential["local"],
        float(basis["volume"]),
        float(pseudopotential["header"]["z_valence"]),
    )
    rows = density_g_rows(session)
    assert np.allclose(
        gather_rows(np.asarray(session.vloc_form_factor(0)), rows),
        local,
        rtol=0.0,
        atol=STAGING_TOL,
    )
    core = calc_rho_from_core(
        np.linalg.norm(g_cart, axis=1),
        unit,
        pseudopotential["mesh"]["r"],
        pseudopotential["mesh"]["rab"],
        np.asarray(pseudopotential["nlcc"], dtype=np.float64),
        float(basis["volume"]),
    )
    assert np.allclose(
        gather_rows(np.asarray(session.core_form_factor(0)), rows),
        core,
        rtol=0.0,
        atol=STAGING_TOL,
    )


def test_multispecies_ragged_tables(sic_staged) -> None:
    session = sic_staged["session"]
    silicon, carbon = sic_staged["species_bag"]
    # threads 轨逐物种径向表内容断言迁到 pwproj F 组（D 组径向四槽零读写；25d-3b）。
    assert np.array_equal(
        np.asarray(session.pwproj_radial(0)),
        np.concatenate([np.asarray(d["radial"]).ravel() for d in silicon["nonlocal"]["beta"]]),
    )
    assert np.array_equal(
        np.asarray(session.pwproj_radial(1)),
        np.concatenate([np.asarray(d["radial"]).ravel() for d in carbon["nonlocal"]["beta"]]),
    )
    assert np.asarray(session.pwproj_radial(0)).size == 2 * silicon["mesh"]["r"].size
    assert np.asarray(session.pwproj_radial(1)).size == 4 * carbon["mesh"]["r"].size
    assert np.array_equal(
        np.asarray(session.pwproj_grid_radius(0)), silicon["mesh"]["r"]
    )
    assert np.array_equal(
        np.asarray(session.pwproj_grid_weights(0)), silicon["mesh"]["rab"]
    )
    assert np.array_equal(
        np.asarray(session.pwproj_grid_radius(1)), carbon["mesh"]["r"]
    )
    assert np.array_equal(
        np.asarray(session.pwproj_grid_weights(1)), carbon["mesh"]["rab"]
    )
    assert np.asarray(session.pwproj_angular_momenta(0)).tolist() == [0, 1]
    assert np.asarray(session.pwproj_angular_momenta(1)).tolist() == [0, 0, 1, 1]
    assert np.array_equal(
        np.asarray(session.charges()),
        np.array([float(silicon["header"]["z_valence"]), float(carbon["header"]["z_valence"])]),
    )


def test_without_nlcc_core_form_factor_is_zero(si_staged) -> None:
    pseudopotential = dict(si_staged["pseudopotential"])
    pseudopotential["nlcc"] = None
    session = make_session()
    try:
        # prepare_forces 的驻留前置（release 构建保留 assert 后为硬契约）：力组按 nband/波函数
        # 与本 rank 的 g_shifted 尺寸定容，故须先 allocate_eigensolve + allocate_kb。
        session.allocate_eigensolve(SI_NBAND, SI_EXPANSION)
        session.allocate_kb(SI_ANGULAR, 2)
        session.allocate_forces(
            2,
            [SI_ANGULAR],
            [int(pseudopotential["mesh"]["r"].size)],
            np.array([0], dtype=np.uint8),
            SI_SPECIES_INDEX,
            SI_CUTOFF_RHO,
        )
        init_kbproj_vloc_core_tables(session, [pseudopotential])
        assert np.array_equal(
            np.asarray(session.core_form_factor(0)), np.zeros_like(session.core_form_factor(0))
        )
        assert np.any(np.asarray(session.vloc_form_factor(0)) != 0.0)
        set_positions_charges(session, SI_POSITIONS_BOHR, np.full(2, 4.0))
    finally:
        session.clean()
