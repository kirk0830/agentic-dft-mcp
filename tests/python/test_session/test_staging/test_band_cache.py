"""G1/G2/G4/G5 带缓存门：kinetic/g_shifted/kb_p/逐物种耦合块 + k 加权密度（ADR-0039 T5a）。

逐原语对 ``adm.scf``/``map_wave`` 显式对照（G1）；经驻留视图零拷贝写入后下游 ``hpsi`` 确实变（G2）；
Si 2×2×2 MP 非 Γ 多 k 的球/动能与 ``enumerate_planewaves_at_k`` 一致、``Σ_k w_k`` 累加正确（G4）；
多物种 KB 列块（SiC 逐物种块 + 块列偏移）+ H.LDA 多投影子 rank 5。
25e-3b：全矩阵观测 ``kb_c()`` 已删 ⇒ 对照改公开逐物种块 ``kb_c_block(kappa)``。
"""

from __future__ import annotations

import numpy as np

from adm.io import read_upf
from adm.scf import calc_kb_factorization, calc_rho_from_wfc, enumerate_planewaves_at_k
from adm.session import (
    Session,
    accumulate_rho,
    density_rows,
    init_gplusk_ekin_kb,
    gather_rows,
    wave_rows,
)
from adm.session._layout import mesh_point_count
from adm.session._reference import _flat_angular
from adm.session._staging import _species_mapping
from si_fixtures import (
    SI_ANGULAR,
    SI_CELL_BOHR,
    SI_CUTOFF_HARTREE,
    SI_EXPANSION,
    SI_NBAND,
    SI_POSITIONS_BOHR,
    SI_SPECIES_INDEX,
)
from test_scf.conftest import H_PP_PATH, PP_PATH

from .conftest import (
    C_ANGULAR,
    C_PP_PATH,
    DENSITY_TOL,
    H_ANGULAR,
    SIC_CELL_BOHR,
    SIC_CUTOFF_HARTREE,
    SIC_POSITIONS_BOHR,
    SIC_SPECIES_INDEX,
    STAGING_TOL,
    _build_session,
    _presence,
)


def test_band_cache_matches_planewave_oracle(si_staged) -> None:
    session = si_staged["session"]
    pseudopotential = si_staged["pseudopotential"]
    basis = si_staged["basis"]
    reciprocal = np.asarray(basis["reciprocal"], dtype=np.float64)
    triples = np.asarray(session.map_wave(0).g_miller_index, dtype=np.float64).reshape(-1, 3)
    shifted = triples @ reciprocal

    assert np.array_equal(np.asarray(session.g_shifted(0)), shifted)
    assert np.array_equal(
        np.asarray(session.kinetic(0)), 0.5 * np.einsum("ij,ij->i", shifted, shifted)
    )
    projectors, coupling = calc_kb_factorization(
        pseudopotential["nonlocal"]["beta"],
        pseudopotential["nonlocal"]["dij"],
        SI_POSITIONS_BOHR,
        shifted,
        pseudopotential["mesh"]["r"],
        pseudopotential["mesh"]["rab"],
    )
    assert np.allclose(np.asarray(session.kb_p(0)), projectors, rtol=0.0, atol=STAGING_TOL)
    assert np.allclose(
        np.asarray(session.kb_c_block(0)), coupling, rtol=0.0, atol=STAGING_TOL
    )


def test_band_cache_writes_through_resident_views(si_pseudopotential) -> None:
    radial_size = int(si_pseudopotential["mesh"]["r"].size)
    session = _build_session(
        SI_CELL_BOHR,
        SI_CUTOFF_HARTREE,
        np.zeros((1, 3)),
        natom=2,
        angular_by_species=[SI_ANGULAR],
        radial_sizes=[radial_size],
        presence=_presence(si_pseudopotential),
        species_index=SI_SPECIES_INDEX,
    )
    try:
        kinetic_view = session.kinetic(0)
        shifted_view = session.g_shifted(0)
        init_gplusk_ekin_kb(
            session, [si_pseudopotential], SI_SPECIES_INDEX, SI_POSITIONS_BOHR, np.zeros((1, 3))
        )
        assert np.shares_memory(kinetic_view, session.kinetic(0))
        assert np.shares_memory(shifted_view, session.g_shifted(0))
        assert np.any(np.asarray(kinetic_view) > 0.0)
        shifted = np.asarray(shifted_view)
        assert np.array_equal(
            np.asarray(kinetic_view), 0.5 * np.einsum("ij,ij->i", shifted, shifted)
        )

        coefficients = np.zeros_like(np.asarray(session.wfc(0)))
        coefficients[0, 0] = 1.0 + 0.0j
        session.hpsi(0, coefficients, None)
        baseline = np.asarray(session.hpsi_apply(0)).copy()

        original = float(np.asarray(kinetic_view)[0])
        perturbed_kinetic = np.asarray(session.kinetic(0)).copy()
        perturbed_kinetic[0] = original + 1e-3
        session.push_kinetic(0, perturbed_kinetic)
        session.hpsi(0, coefficients, None)
        perturbed = np.asarray(session.hpsi_apply(0)).copy()
        assert not np.array_equal(perturbed, baseline)

        restored_kinetic = np.asarray(session.kinetic(0)).copy()
        restored_kinetic[0] = original
        session.push_kinetic(0, restored_kinetic)
        session.hpsi(0, coefficients, None)
        assert np.array_equal(np.asarray(session.hpsi_apply(0)), baseline)
    finally:
        session.clean()


def test_multik_band_cache_matches_planewaves_at_k(si_mp) -> None:
    session = si_mp["session"]
    basis = si_mp["basis"]
    kpoints = si_mp["kpoints"]
    pseudopotential = si_mp["pseudopotential"]
    assert int(session.nk) == int(kpoints["nk"])
    for ik in range(int(kpoints["nk"])):
        at_k = enumerate_planewaves_at_k(
            basis["integer_triples"], basis["g_cart"], SI_CUTOFF_HARTREE, kpoints["k_cart"][ik]
        )
        rows = wave_rows(session, ik)
        assert np.array_equal(rows, np.asarray(at_k["sphere_index"]))
        assert np.array_equal(np.asarray(session.g_shifted(ik)), np.asarray(at_k["gk_cart"]))
        assert np.array_equal(np.asarray(session.kinetic(ik)), np.asarray(at_k["kinetic"]))
        projectors, coupling = calc_kb_factorization(
            pseudopotential["nonlocal"]["beta"],
            pseudopotential["nonlocal"]["dij"],
            SI_POSITIONS_BOHR,
            at_k["gk_cart"],
            pseudopotential["mesh"]["r"],
            pseudopotential["mesh"]["rab"],
        )
        assert np.allclose(np.asarray(session.kb_p(ik)), projectors, rtol=0.0, atol=STAGING_TOL)
        assert np.allclose(
            np.asarray(session.kb_c_block(0)), coupling, rtol=0.0, atol=STAGING_TOL
        )
    assert np.unique([int(session.map_wave(ik).ngmax) for ik in range(int(session.nk))]).size > 1


def test_accumulate_rho_sums_k_with_weights(si_mp) -> None:
    session = si_mp["session"]
    basis = si_mp["basis"]
    weights = np.asarray(si_mp["kpoints"]["weights"], dtype=np.float64)
    nband = 2
    occupations = [np.array([2.0, 1.0]) for _ in range(int(session.nk))]
    amplitudes = [1.0 + 0.25 * ik for ik in range(int(session.nk))]
    for ik in range(int(session.nk)):
        front = np.zeros_like(np.asarray(session.wfc(ik)))
        front[0, 3] = amplitudes[ik] + 0.0j
        front[1, 7] = 0.25 - 0.5j
        session.push_wfc(ik, front)

    grid_shape = basis["grid_shape"]
    reference = np.zeros(mesh_point_count(session), dtype=np.float64)
    for ik in range(int(session.nk)):
        grid_wfc = np.zeros((nband, mesh_point_count(session)), dtype=np.complex128)
        grid_wfc[:, wave_rows(session, ik)] = np.asarray(session.wfc(ik))[:nband]
        reference += weights[ik] * calc_rho_from_wfc(
            grid_wfc, occupations[ik], float(session.volume), grid_shape
        )

    caller_buffer = np.zeros(mesh_point_count(session), dtype=np.float64)
    returned = accumulate_rho(session, occupations, weights, caller_buffer)
    assert returned is caller_buffer
    assert np.allclose(returned, reference, rtol=0.0, atol=DENSITY_TOL)
    expected_electrons = float(
        np.sum(weights * np.array([2.0 * amplitude**2 + abs(0.25 - 0.5j) ** 2
                                   for amplitude in amplitudes]))
    )
    electrons = float(np.sum(returned) * session.volume / mesh_point_count(session))
    assert np.isclose(electrons, expected_electrons, atol=1e-10)
    resident = gather_rows(np.asarray(session.rho_grid()), density_rows(session))
    assert not np.allclose(resident, returned, rtol=0.0, atol=1e-6)


def test_multispecies_kb_blocks_are_diagonal() -> None:
    """多物种：``kb_p`` 逐物种列块 + ``kb_c_block`` 逐物种块对 ``calc_kb_factorization`` oracle。

    25e-3b：全矩阵观测已删 ⇒ 以公开块访问器 + 块列偏移对照逐物种 oracle（块对角结构 = 偏移）。
    """
    silicon = read_upf(PP_PATH)
    carbon = read_upf(C_PP_PATH)
    species_bag = [silicon, carbon]
    labels = SIC_SPECIES_INDEX
    angular = [SI_ANGULAR, C_ANGULAR]
    radial_sizes = [int(bag["mesh"]["r"].size) for bag in species_bag]
    presence = np.array([1 if bag["nlcc"] is not None else 0 for bag in species_bag], dtype=np.uint8)
    mapping = _species_mapping(species_bag, labels)
    session = Session()
    try:
        session.setup(np.asarray(SIC_CELL_BOHR).ravel(), SIC_CUTOFF_HARTREE, np.zeros((1, 3)))
        session.allocate_eigensolve(SI_NBAND, SI_EXPANSION)
        session.allocate_kb(_flat_angular(mapping), 1)
        session.allocate_rho()
        session.allocate_potential()
        session.allocate_forces(
            SIC_POSITIONS_BOHR.shape[0], angular, radial_sizes, presence, labels,
            4.0 * SIC_CUTOFF_HARTREE,
        )
        init_gplusk_ekin_kb(
            session, species_bag, labels, SIC_POSITIONS_BOHR, np.zeros((1, 3))
        )
        shifted = np.asarray(session.g_shifted(0), dtype=np.float64)
        blocks = [
            calc_kb_factorization(
                pseudopotential["nonlocal"]["beta"],
                pseudopotential["nonlocal"]["dij"],
                SIC_POSITIONS_BOHR[labels == kappa],
                shifted,
                pseudopotential["mesh"]["r"],
                pseudopotential["mesh"]["rab"],
            )
            for kappa, pseudopotential in enumerate(species_bag)
        ]
        silicon_block = blocks[0][0].shape[1]
        carbon_block = blocks[1][0].shape[1]
        assert silicon_block == 4
        assert carbon_block == 8
        offsets = [int(value) for value in mapping.type_column_offsets]
        assert offsets == [0, silicon_block, silicon_block + carbon_block]
        assert [int(value) for value in session.kb_c_block_offsets()] == offsets
        projectors = np.hstack([block[0] for block in blocks])
        assert np.asarray(session.kb_p(0)).shape == (
            shifted.shape[0], silicon_block + carbon_block
        )
        assert np.allclose(np.asarray(session.kb_p(0)), projectors, rtol=0.0, atol=STAGING_TOL)
        for kappa, (_, coupling) in enumerate(blocks):
            observed = np.asarray(session.kb_c_block(kappa), dtype=np.float64)
            assert observed.shape == coupling.shape
            assert observed.flags.writeable is False
            assert np.allclose(observed, coupling, rtol=0.0, atol=1e-14)
    finally:
        session.clean()


def test_hydrogen_multi_projector_rank_five() -> None:
    hydrogen = read_upf(H_PP_PATH)
    cell = np.diag([11.0, 11.0, 11.0])
    positions = np.array([[0.0, 0.0, 0.0]])
    session = _build_session(
        cell,
        12.0,
        np.zeros((1, 3)),
        natom=1,
        angular_by_species=[H_ANGULAR],
        radial_sizes=[int(hydrogen["mesh"]["r"].size)],
        presence=_presence(hydrogen),
        species_index=np.zeros(1, dtype=np.int32),
    )
    try:
        assert int(session.kb_rank) == 5
        init_gplusk_ekin_kb(
            session, [hydrogen], np.zeros(1, dtype=np.int32), positions, np.zeros((1, 3))
        )
        projectors, coupling = calc_kb_factorization(
            hydrogen["nonlocal"]["beta"],
            hydrogen["nonlocal"]["dij"],
            positions,
            np.asarray(session.g_shifted(0)),
            hydrogen["mesh"]["r"],
            hydrogen["mesh"]["rab"],
        )
        assert np.asarray(session.kb_p(0)).shape == (projectors.shape[0], 5)
        assert np.allclose(np.asarray(session.kb_p(0)), projectors, rtol=0.0, atol=STAGING_TOL)
        assert np.allclose(
            np.asarray(session.kb_c_block(0)), coupling, rtol=0.0, atol=STAGING_TOL
        )
    finally:
        session.clean()
