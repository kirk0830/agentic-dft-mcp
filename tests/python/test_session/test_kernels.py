"""G3 九原语对 adm.scf Python oracle 的容差门（golden 1e-11 先例）。

每个原语都拿"同一份驻留输入"分别喂 C++ 绑定与 numpy 参考实现，逐位比较：
eigensolve 用 Rayleigh 商自洽 + 最低带对 davidson oracle；hpsi/rho/potential/fft/forces
直接对 oracle。caller-out tuple 形状（eigensolve 4 元、rayleigh_ritz 4 元、forces 2 元）
也作为 contract 钉死。eigensolve-OK 的自动 accept 单独用 ping-pong 指针验证。
"""

from __future__ import annotations

import numpy as np
import pytest

from si_fixtures import (
    EIGEN_TOL,
    SI_ANGULAR,
    SI_CUTOFF_HARTREE,
    SI_CUTOFF_RHO,
    SI_EXPANSION,
    SI_KWEIGHTS,
    SI_NBAND,
    SI_OCCUPATION,
    density_from_wfc,
    density_g_rows,
    density_rows,
    ewald_alpha,
    init_gplusk_ekin_kb,
    fill_forces_staging,
    gather_rows,
    hpsi_reference,
    make_session,
    potential_staging,
    scatter_rows,
    write_initial_guess,
)
from adm import _core
from adm.scf.davidson import DEFAULT_RESIDUAL_TOLERANCE
from adm.scf import (
    calc_forces,
    davidson,
    fft_g_to_grid,
    fft_grid_to_g,
    hpsi_kinetic,
    hpsi_potential,
    rayleigh_ritz,
)
from adm.scf.hamiltonian import hpsi_kb_blocks
from adm.session._kb_blocks import kb_c_block_layout

#: C++ 原语 vs Python oracle 对照的相对项（house norm ``atol + HOUSE_RTOL·|reference|``，
#: 卡 B ``assert_close`` 同形；复用卡 B ``GOLDEN_RTOL = 1e-10`` 同值，禁重复校准；与 rank 无关，
#: 不接 MPI 分档）。A1.7② 实测定档：本机 abk-py 九原语全量实测最坏相对偏差
#: ``1.92e-9``（力近零量，绝对底 1e-12 仍主导）/ 典型 ``O(1e-15)`` @ scale O(1e-1~1e1)
#: ⇒ 选定 1e-10，裕度 ≫3×；原绝对底（1e-10~1e-14）全部保留作小量地板。
HOUSE_RTOL = 1e-10


@pytest.fixture(scope="module")
def staged(si_pseudopotential, si_basis):
    """全驻留：setup + 四组 prepare + cache 填 + eigensolve + 三势 + hpsi + RR + forces 参考。"""
    session = make_session()
    session.allocate_eigensolve(SI_NBAND, SI_EXPANSION)
    session.allocate_kb(SI_ANGULAR, 2)
    session.allocate_rho()
    session.allocate_potential()
    session.allocate_forces(
        2,
        [np.array([0, 1], dtype=np.int32)],
        [int(si_pseudopotential["mesh"]["r"].size)],
        np.array([1 if si_pseudopotential["nlcc"] is not None else 0], dtype=np.uint8),
        np.zeros(2, dtype=np.int32),
        SI_CUTOFF_RHO,
    )
    init_gplusk_ekin_kb(session, si_basis, si_pseudopotential)
    write_initial_guess(session, 0)
    rho_guess = density_from_wfc(session, 0)
    session.rho_from_wfc(0, session.wfc(0), SI_OCCUPATION)
    staging = potential_staging(session, si_basis, rho_guess, si_pseudopotential)
    front_before = session.wfc(0)
    back_before = session.wfc_back(0)
    eigensolve = session.eigensolve(0, SI_NBAND, EIGEN_TOL, 100, SI_EXPANSION, si_basis["ng"])
    accept_swapped = np.shares_memory(session.wfc(0), back_before)
    accept_kept_front = np.shares_memory(session.wfc(0), front_before)
    wfc = np.asarray(session.wfc(0)).copy()
    rho_full = density_from_wfc(session, 0)
    session.rho_from_wfc(0, session.wfc(0), SI_OCCUPATION)
    session.hpsi(0, session.wfc(0), None)
    hpsi_applied = np.asarray(session.hpsi_apply(0)).copy()
    rr_result = session.rayleigh_ritz(0, SI_NBAND)
    front_after_rr = np.asarray(session.wfc(0)).copy()
    forces_staging = fill_forces_staging(session, si_basis, si_pseudopotential)
    alpha = ewald_alpha(forces_staging["charges"])
    forces_result = session.forces(
        np.zeros(2, dtype=np.int32),
        [np.array([0, 1], dtype=np.int32)],
        forces_staging["presence"],
        [SI_OCCUPATION],
        SI_KWEIGHTS,
        alpha,
    )
    forces_reference = calc_forces(
        tuple(tuple(row) for row in session.lattice().reshape(3, 3)),
        tuple(tuple(row) for row in session.positions()),
        float(session.volume),
        si_basis["g_cart"],
        si_basis["grid_shape"],
        rho_full,
        staging["vxc_full"],
        forces_staging["vloc_form_factor"],
        forces_staging["core_form_factor"],
        forces_staging["betas"],
        np.asarray(si_pseudopotential["nonlocal"]["dij"]),
        si_pseudopotential["mesh"]["r"],
        si_pseudopotential["mesh"]["rab"],
        [wfc],
        [SI_OCCUPATION],
        [np.asarray(session.g_shifted(0)).copy()],
        SI_KWEIGHTS,
        forces_staging["charges"],
        SI_CUTOFF_RHO,
    )
    return {
        "session": session,
        "basis": si_basis,
        "eigensolve": eigensolve,
        "accept_swapped": accept_swapped,
        "accept_kept_front": accept_kept_front,
        "wfc": wfc,
        "rho_full": rho_full,
        "staging": staging,
        "hpsi_applied": hpsi_applied,
        "rr": rr_result,
        "front_after_rr": front_after_rr,
        "forces": forces_result,
        "forces_reference": forces_reference,
    }


def test_eigensolve_caller_out_and_self_consistency(staged) -> None:
    session = staged["session"]
    status, converged, niter, residual_norms = staged["eigensolve"]
    assert status == _core.binding.DavidsonStatus.OK
    assert converged.shape == (SI_NBAND,)
    assert converged.dtype == np.dtype(np.bool_)
    assert residual_norms.shape == (SI_NBAND,)
    assert residual_norms.dtype == np.dtype(np.float64)
    assert np.all(residual_norms < DEFAULT_RESIDUAL_TOLERANCE)
    assert int(niter) >= 1
    evals = np.asarray(session.evals(0)).copy()
    assert np.all(np.diff(evals) >= 0.0)

    wfc = np.asarray(session.wfc(0)).copy()
    overlap = wfc.conj() @ wfc.T
    assert np.allclose(overlap, np.eye(SI_NBAND), atol=1e-12)
    reference_hpsi = hpsi_reference(session, staged["basis"], 0, wfc, staged["staging"]["potential_g"])
    quotients = np.diag(wfc.conj() @ reference_hpsi.T)
    assert np.allclose(evals, quotients.real, rtol=HOUSE_RTOL, atol=1e-12)


def test_eigensolve_lowest_band_matches_davidson_oracle(staged) -> None:
    session = staged["session"]
    basis = staged["basis"]
    map_wave = session.map_wave(0)
    local_basis = {
        "kinetic": np.asarray(session.kinetic(0)).copy(),
        "sphere_index": np.asarray(map_wave.g_index_glb),
    }
    projectors = np.asarray(session.kb_p(0)).copy()
    blocks, offsets = kb_c_block_layout(session)
    potential_g = staged["staging"]["potential_g"]
    volume = float(session.volume)

    def apply_h(batch: np.ndarray) -> np.ndarray:
        # 25e-3b：全矩阵观测已删 ⇒ KB 项消费公开逐物种块（hpsi_kb_blocks，与 hpsi 同一实现）。
        result = np.asarray(hpsi_kinetic(batch, local_basis["kinetic"]), dtype=np.complex128)
        result += hpsi_potential(batch, potential_g, local_basis["sphere_index"],
                                 basis["grid_shape"])
        result += hpsi_kb_blocks(batch, projectors, blocks, offsets, volume)
        return result

    initial = np.zeros((SI_NBAND, map_wave.ngmax), dtype=np.complex128)
    picks = np.argsort(np.asarray(session.kinetic(0)))[:SI_NBAND]
    initial[np.arange(SI_NBAND), picks] = 1.0
    evals_oracle, _psi, _hpsi, _niter, _converged, _residual = davidson(
        apply_h,
        initial,
        SI_NBAND,
        np.asarray(session.kinetic(0)),
        energy_tolerance=EIGEN_TOL,
        max_iterations=100,
        expansion_factor=SI_EXPANSION,
        max_subspace=basis["ng"],
    )
    assert np.asarray(session.evals(0))[0] == pytest.approx(evals_oracle[0], abs=1e-11)


def test_eigensolve_ok_accepts_back_buffer(staged) -> None:
    status = staged["eigensolve"][0]
    assert status == _core.binding.DavidsonStatus.OK
    assert staged["accept_swapped"]
    assert not staged["accept_kept_front"]


def test_eigensolve_non_ok_keeps_front(si_pseudopotential, si_basis) -> None:
    """真秩亏（ADR-0083 D13）：残差未过门但预条件扩增方向范数 < 1e-12 ⇒ RANK_DEFICIENT 且不换 front。

    旧测试用「零 H」触发秩亏；新语义下零 H 残差为零 ⇒ 首轮残差门判收敛（见 davidson 专测）。
    这里用极大动能（P≈2e12）配非零势：残差 O(V) 远大于残差门，但预条件后范数 ≪ 1e-12 ⇒ 真秩亏。
    """
    session = make_session()
    session.allocate_eigensolve(SI_NBAND, SI_EXPANSION)
    session.allocate_kb(SI_ANGULAR, 2)
    session.allocate_rho()
    session.allocate_potential()
    init_gplusk_ekin_kb(session, si_basis, si_pseudopotential)
    npt = int(np.prod(si_basis["grid_shape"]))
    potential_staging(session, si_basis, np.full(npt, 0.1), si_pseudopotential)
    kinetic = np.asarray(session.kinetic(0), dtype=np.float64)
    session.push_kinetic(0, np.full_like(kinetic, 1e12))
    write_initial_guess(session, 0)
    front_before = session.wfc(0)
    status, converged, _niter, residual_norms = session.eigensolve(
        0, SI_NBAND, 1e-12, 10, SI_EXPANSION, session.kinetic(0).size
    )
    assert status == _core.binding.DavidsonStatus.RANK_DEFICIENT
    assert np.shares_memory(session.wfc(0), front_before)
    assert not np.any(converged)
    assert np.all(residual_norms > DEFAULT_RESIDUAL_TOLERANCE)


def test_eigensolve_not_converged_status_exposes_diagnostics(si_pseudopotential, si_basis) -> None:
    """max_iterations 未收敛 ⇒ NOT_CONVERGED 状态码 + 逐带收敛位/残差范数诊断（ADR-0083 D3）。"""
    session = make_session()
    session.allocate_eigensolve(SI_NBAND, SI_EXPANSION)
    session.allocate_kb(SI_ANGULAR, 2)
    session.allocate_rho()
    session.allocate_potential()
    init_gplusk_ekin_kb(session, si_basis, si_pseudopotential)
    npt = int(np.prod(si_basis["grid_shape"]))
    potential_staging(session, si_basis, np.full(npt, 0.1), si_pseudopotential)
    ng = int(session.wave_count(0))
    rng = np.random.default_rng(20261225)
    raw = rng.normal(size=(ng, SI_NBAND)) + 1j * rng.normal(size=(ng, SI_NBAND))
    q, _ = np.linalg.qr(raw)
    session.push_wfc(0, q.conj().T)
    front_before = session.wfc(0)
    status, converged, niter, residual_norms = session.eigensolve(
        0, SI_NBAND, 1e-12, 1, SI_EXPANSION, ng
    )
    assert status == _core.binding.DavidsonStatus.NOT_CONVERGED
    assert int(niter) == 1
    assert converged.shape == (SI_NBAND,) and not np.any(converged)
    assert residual_norms.shape == (SI_NBAND,)
    assert np.all(residual_norms > DEFAULT_RESIDUAL_TOLERANCE)
    # NOT_CONVERGED 是有效核结果态：末轮 Ritz 矢量已 accept（front 换指针），不是失败残留
    assert not np.shares_memory(session.wfc(0), front_before)


def test_hpsi_matches_oracle(staged) -> None:
    session = staged["session"]
    session.hpsi(0, session.wfc(0), None)
    got = np.asarray(session.hpsi_apply(0)).copy()
    reference = hpsi_reference(
        session, staged["basis"], 0, np.asarray(session.wfc(0)), staged["staging"]["potential_g"]
    )
    assert np.allclose(got, reference, rtol=HOUSE_RTOL, atol=1e-14)


def test_rayleigh_ritz_matches_oracle_and_keeps_front(staged) -> None:
    session = staged["session"]
    status, evals_output, evals_all, evecs_all = session.rayleigh_ritz(0, SI_NBAND)
    assert status == _core.binding.RayleighRitzStatus.OK
    assert evals_output.shape == (SI_NBAND,)
    assert evals_all.shape == (SI_NBAND,)
    assert evecs_all.shape == (SI_NBAND, SI_NBAND)

    wfc = np.asarray(session.wfc(0)).copy()
    hpsi_batch = np.asarray(session.hpsi_apply(0)).copy()
    evals_reference, _psi, _hpsi, _vcc = rayleigh_ritz(wfc, hpsi_batch, SI_NBAND)
    assert np.allclose(evals_output, evals_reference, rtol=HOUSE_RTOL, atol=1e-13)

    overlap = evecs_all.conj().T @ evecs_all
    assert np.allclose(overlap, np.eye(SI_NBAND), atol=1e-10)
    assert np.allclose(wfc, staged["front_after_rr"], atol=0.0)


def test_rho_from_wfc_matches_oracle(staged) -> None:
    session = staged["session"]
    session.rho_from_wfc(0, session.wfc(0), SI_OCCUPATION)
    rows = density_rows(session)
    got = gather_rows(session.rho_grid(), rows)
    assert np.allclose(got, staged["rho_full"], rtol=HOUSE_RTOL, atol=1e-14)


def test_fft_roundtrip_matches_oracle(staged) -> None:
    session = staged["session"]
    basis = staged["basis"]
    rows = density_rows(session)
    g_rows = density_g_rows(session)
    session.push_rho_complex(session.rho_grid())
    session.grid_to_g(None, None)
    rho_grid_full = scatter_rows(session.rho_grid(), rows, basis["npt"])
    reference_g = fft_grid_to_g(rho_grid_full, basis["grid_shape"])
    assert np.allclose(gather_rows(session.rho_g(), g_rows), reference_g, rtol=HOUSE_RTOL, atol=1e-14)

    session.g_to_grid(None, None)
    assert np.allclose(session.rho_complex(), session.rho_grid(), rtol=HOUSE_RTOL, atol=1e-13)


def test_potential_grid_matches_oracle(staged) -> None:
    session = staged["session"]
    basis = staged["basis"]
    staging = staged["staging"]
    potential_r = fft_g_to_grid(staging["potential_g"], basis["grid_shape"])
    got = scatter_rows(session.potential_grid_field(), density_rows(session), basis["npt"])
    assert np.allclose(got, potential_r, rtol=HOUSE_RTOL, atol=1e-12)
    vxc_g = gather_rows(session.vxc_g(), density_g_rows(session))
    assert np.allclose(vxc_g, staging["potential_g"], rtol=HOUSE_RTOL, atol=1e-12)


def test_forces_matches_oracle(staged) -> None:
    session = staged["session"]
    status, force_result = staged["forces"]
    assert status == _core.binding.ForcesStatus.OK
    assert force_result.shape == (2, 3)
    assert np.allclose(force_result, staged["forces_reference"], rtol=HOUSE_RTOL, atol=1e-12)


@pytest.fixture(scope="module")
def non_gamma(si_pseudopotential, si_basis):
    """双 k（Γ + 0.25 b1）驻留会话：钉住非 Γ 球大小与 hpsi 的 k 依赖。"""
    reciprocal = np.asarray(si_basis["reciprocal"], dtype=np.float64)
    k_cart = np.array([[0.0, 0.0, 0.0], 0.25 * reciprocal[0]], dtype=np.float64)
    session = make_session(k_cart)
    session.allocate_eigensolve(SI_NBAND, SI_EXPANSION)
    session.allocate_kb(SI_ANGULAR, 2)
    session.allocate_rho()
    session.allocate_potential()
    init_gplusk_ekin_kb(session, si_basis, si_pseudopotential, k_cart)
    write_initial_guess(session, 0)
    write_initial_guess(session, 1)
    rho_guess = density_from_wfc(session, 0)
    session.rho_from_wfc(0, session.wfc(0), SI_OCCUPATION)
    staging = potential_staging(session, si_basis, rho_guess, si_pseudopotential)
    status_1, _converged, _niter, _residual = session.eigensolve(
        1, SI_NBAND, EIGEN_TOL, 100, SI_EXPANSION, session.map_wave(1).ngmax
    )
    return {
        "session": session,
        "basis": si_basis,
        "k_cart": k_cart,
        "staging": staging,
        "status_1": status_1,
    }


def test_non_gamma_sphere_and_hpsi(non_gamma) -> None:
    session = non_gamma["session"]
    basis = non_gamma["basis"]
    assert session.nk == 2
    map_wave = session.map_wave(1)
    triples = np.asarray(map_wave.g_miller_index).reshape(-1, 3)
    g_cart = triples @ np.asarray(basis["reciprocal"]) + non_gamma["k_cart"][1]
    expected = int(np.count_nonzero(0.5 * np.einsum("ij,ij->i", g_cart, g_cart)
                                    <= SI_CUTOFF_HARTREE + 1e-12))
    assert map_wave.ngmax == expected
    assert non_gamma["status_1"] == _core.binding.DavidsonStatus.OK

    wfc = np.asarray(session.wfc(1)).copy()
    session.hpsi(1, wfc, None)
    reference = hpsi_reference(session, basis, 1, wfc, non_gamma["staging"]["potential_g"])
    assert np.allclose(np.asarray(session.hpsi_apply(1)), reference, rtol=HOUSE_RTOL, atol=1e-14)

    evals = np.asarray(session.evals(1)).copy()
    quotients = np.diag(wfc.conj() @ reference.T)
    assert np.allclose(evals, quotients.real, rtol=HOUSE_RTOL, atol=1e-12)
