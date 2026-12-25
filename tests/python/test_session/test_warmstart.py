"""G1 暖启动判定门：RR 旁路 / Davidson 双分支 + 判据对 ``_matrixfree`` oracle 同口径 + 视图重取。

判据的权威实现在 ``adm.scf.driver._matrixfree._calc_rayleigh_ritz_once``（预条件后逐带残差最小值
vs ``WARM_START_GUARD_MARGIN · RANK_DEFICIENT_NORM``）；本文件用**同一批 kernel** 构造"已是不变
子空间"（对固定势做一次稠密谱分解，取最低 ``nband`` 个本征矢）与"被扰动子空间"（QR 正交化的随机
扰动），钉住 :func:`adm.session.solve_warm` 的两个分支与 accept 后的指针语义。

稠密谱分解只在**测试**里出现（小体系 ``ng=283``，逐块 ``hpsi`` 拼装）；生产路径仍禁 ng×ng。
"""

from __future__ import annotations

import numpy as np
import pytest

from adm import _core
from adm.scf import calc_rho_from_core, calc_structure_factor, fft_g_to_grid
from adm.scf.davidson import DEFAULT_RESIDUAL_TOLERANCE, RANK_DEFICIENT_NORM
from adm.scf.driver._matrixfree import (
    WARM_START_GUARD_MARGIN,
    _calc_rayleigh_ritz_once,
)
from adm.session import (
    WARM_START_RESIDUAL_NORM,
    init_wfc,
    solve_warm,
)
from adm.session._warmstart import _calc_guarded_residual
from si_fixtures import (
    SI_ANGULAR,
    SI_EXPANSION,
    SI_NBAND,
    SI_POSITIONS_BOHR,
    init_gplusk_ekin_kb,
    hpsi_reference,
    make_session,
    potential_g_from_field,
    potential_staging,
)

#: 暖启动分支用的一次求解能量阈值：紧到 Davidson 的残差远低于旁路阈值之外的量级。
EIGEN_TOL_TIGHT = 1e-13
#: 本征值/残差对照容差（判据同口径，本征值应到机器精度）。
EVAL_TOL = 1e-10
#: 扰动幅度：足以让预条件残差升到 ~1e-1，远超 1e-11 阈值。
PERTURBATION_SCALE = 0.05
#: 本征值/正交性对照的相对项（house norm ``atol + HOUSE_RTOL·|reference|``，卡 B ``assert_close``
#: 同形；复用卡 B ``ORACLE_RTOL = 1e-6`` 同值，禁重复校准；与 rank 无关，不接 MPI 分档）。
#: A1.7② 实测定档：本机 abk-py 实测最坏 ``max|Δeval| = 3.33e-13`` @ scale 2.59e-1
#: （相对 1.28e-12），正交/往返量 dev ≤ 1.6e-15 @ scale O(1) ⇒ 选定 1e-6，裕度 ≫3×；
#: 原绝对底（``EVAL_TOL`` / 1e-14 / 1e-12）全部保留作小量地板。
HOUSE_RTOL = 1e-6


def _core_density(session, basis, pseudopotential) -> np.ndarray:
    """NLCC 芯密度（C-order 实空间，XC 输入用；不驻留）。"""
    structure_factor = calc_structure_factor(np.asarray(basis["g_cart"]), SI_POSITIONS_BOHR)
    core_g = calc_rho_from_core(
        np.sqrt(np.asarray(basis["g2"], dtype=np.float64)),
        structure_factor,
        pseudopotential["mesh"]["r"],
        pseudopotential["mesh"]["rab"],
        np.asarray(pseudopotential["nlcc"], dtype=np.float64),
        float(session.volume),
    )
    return np.asarray(fft_g_to_grid(core_g, basis["grid_shape"])).real


def _dense_hamiltonian(session) -> np.ndarray:
    """测试专用稠密 H：逐块 ``hpsi``（每块 ``nband`` 个单位矢）按**列**拼装成 ``(ng, ng)``。

    ``hpsi`` 的第 i 行输出是 ``H·e_j``（列 j），故写回时转置；生产路径不做这件事（禁 ng×ng）。
    """
    ng = int(session.map_wave(0).ngmax)
    dense = np.zeros((ng, ng), dtype=np.complex128)
    for start in range(0, ng, SI_NBAND):
        stop = min(start + SI_NBAND, ng)
        block = np.zeros((SI_NBAND, ng), dtype=np.complex128)
        block[: stop - start, start:stop] = np.eye(stop - start)
        applied = np.empty_like(block)
        session.hpsi(0, block, applied)
        dense[:, start:stop] = applied[: stop - start].T
    return dense


def _orthonormalize(front: np.ndarray) -> np.ndarray:
    """按行正交归一化（QR 的 Q 取转置），保持每行单位长。"""
    orthogonal, _ = np.linalg.qr(np.asarray(front).T)
    return orthogonal.T


@pytest.fixture(scope="module")
def warm_setup(si_pseudopotential, si_basis, si_scf):
    """固定势（run 自洽密度）+ 稠密 H 谱：供两支路与判据对照反复使用。"""
    session = make_session()
    session.allocate_eigensolve(SI_NBAND, SI_EXPANSION)
    session.allocate_kb(SI_ANGULAR, 2)
    session.allocate_rho()
    session.allocate_potential()
    init_gplusk_ekin_kb(session, si_basis, si_pseudopotential)
    core_full = _core_density(session, si_basis, si_pseudopotential)
    rho_val = np.asarray(si_scf["rho_grid"], dtype=np.float64)
    potential_staging(session, si_basis, rho_val, si_pseudopotential, core_full=core_full)
    dense_evals, dense_evecs = np.linalg.eigh(_dense_hamiltonian(session))
    yield {
        "session": session,
        "basis": si_basis,
        "pseudopotential": si_pseudopotential,
        "dense_evals": dense_evals,
        "dense_evecs": dense_evecs,
    }
    session.clean()


@pytest.fixture()
def invariant_front(warm_setup):
    """把最低 ``nband`` 个稠密本征矢写成 ``wfc(0)``（数值不变子空间）。"""
    session = warm_setup["session"]
    session.push_wfc(0, warm_setup["dense_evecs"][:, :SI_NBAND].T)
    return warm_setup


@pytest.fixture()
def perturbed_front(warm_setup):
    """取不变子空间后加随机扰动并正交归一化（预条件残差升到 ~1e-1）。"""
    session = warm_setup["session"]
    rng = np.random.default_rng(20261209)
    front = warm_setup["dense_evecs"][:, :SI_NBAND].T.copy()
    noise = rng.standard_normal(front.shape) * PERTURBATION_SCALE
    session.push_wfc(0, _orthonormalize(front + noise))
    return warm_setup


def test_threshold_reuses_kernel_constants() -> None:
    """阈值 = kernel 的护栏常量乘积（ADR-0019：不复制公式/魔数）。"""
    assert WARM_START_RESIDUAL_NORM == WARM_START_GUARD_MARGIN * RANK_DEFICIENT_NORM
    assert WARM_START_RESIDUAL_NORM == pytest.approx(1e-11, rel=1e-15)


def test_init_wfc_writes_lowest_kinetic_unit_vectors(warm_setup) -> None:
    """首代起点 = ``|G+k|²/2`` 最低的 ``nband`` 个单位矢（kernel 公式、确定性、正交归一）。"""
    session = warm_setup["session"]
    session.push_wfc(0, np.zeros_like(np.asarray(session.wfc(0))))
    init_wfc(session, 0, SI_NBAND)
    front = np.asarray(session.wfc(0))
    picks = np.argsort(np.asarray(session.kinetic(0)), kind="stable")[:SI_NBAND]
    expected = np.zeros_like(front)
    expected[np.arange(SI_NBAND), picks] = 1.0
    assert np.array_equal(front, expected)
    assert np.allclose(front @ front.conj().T, np.eye(SI_NBAND), rtol=HOUSE_RTOL, atol=1e-14)


def test_empty_front_is_rejected(invariant_front) -> None:
    """全零 ``wfc`` 是编排错误（没 seed），须给出可操作的 ValueError。"""
    session = invariant_front["session"]
    session.push_wfc(0, np.zeros_like(np.asarray(session.wfc(0))))
    with pytest.raises(ValueError, match="init_wfc"):
        _calc_guarded_residual(session, 0, SI_NBAND)


def test_invariant_subspace_takes_rr_bypass(invariant_front) -> None:
    """已是不变子空间 ⇒ RR 旁路（used_rr_bypass=True，不進 Davidson），本征值即谱。"""
    session = invariant_front["session"]
    _status, _evals, residual, ritz_norms = _calc_guarded_residual(session, 0, SI_NBAND)
    assert residual < WARM_START_RESIDUAL_NORM
    assert np.all(np.asarray(ritz_norms) < DEFAULT_RESIDUAL_TOLERANCE)

    evals, status, used_rr_bypass, converged, residual_norms, niter = solve_warm(
        session, 0, nband=SI_NBAND, energy_tolerance=EIGEN_TOL_TIGHT
    )
    assert used_rr_bypass is True
    assert status == _core.binding.RayleighRitzStatus.OK
    assert np.all(converged) and int(niter) == 0
    assert np.all(residual_norms < DEFAULT_RESIDUAL_TOLERANCE)
    assert np.allclose(evals, invariant_front["dense_evals"][:SI_NBAND], rtol=HOUSE_RTOL, atol=EVAL_TOL)


def test_perturbed_subspace_falls_to_davidson(perturbed_front) -> None:
    """子空间被扰动 ⇒ 走 Davidson（used_rr_bypass=False），仍收敛到同一最低谱。"""
    session = perturbed_front["session"]
    _status, _evals, residual, _norms = _calc_guarded_residual(session, 0, SI_NBAND)
    assert residual > WARM_START_RESIDUAL_NORM

    evals, status, used_rr_bypass, converged, residual_norms, niter = solve_warm(
        session, 0, nband=SI_NBAND, energy_tolerance=EIGEN_TOL_TIGHT
    )
    assert used_rr_bypass is False
    assert status == _core.binding.DavidsonStatus.OK
    assert np.all(converged) and int(niter) >= 1
    assert np.all(residual_norms < DEFAULT_RESIDUAL_TOLERANCE)
    assert np.allclose(evals, perturbed_front["dense_evals"][:SI_NBAND], rtol=HOUSE_RTOL, atol=EVAL_TOL)


@pytest.mark.parametrize("front_fixture", ["invariant_front", "perturbed_front"])
def test_criterion_matches_matrixfree_oracle(warm_setup, front_fixture, request) -> None:
    """判据量与 ``_matrixfree._calc_rayleigh_ritz_once`` 同口径（同 RR、同预条件器、同最小值）。"""
    warm_setup = request.getfixturevalue(front_fixture)
    session = warm_setup["session"]
    basis = warm_setup["basis"]
    coefficients = np.array(session.wfc(0))
    status, evals_module, residual_module, _norms_module = _calc_guarded_residual(
        session, 0, SI_NBAND
    )
    assert status == _core.binding.RayleighRitzStatus.OK

    potential_g = potential_g_from_field(session, basis)

    def apply_h(vectors):
        return hpsi_reference(session, basis, 0, vectors, potential_g)

    evals_oracle, _psi_ritz, residual_oracle, _norms_oracle = _calc_rayleigh_ritz_once(
        apply_h, coefficients, SI_NBAND, np.asarray(session.kinetic(0))
    )
    assert np.allclose(evals_module, evals_oracle, rtol=HOUSE_RTOL, atol=EVAL_TOL)
    assert (residual_module < WARM_START_RESIDUAL_NORM) == (
        residual_oracle < WARM_START_RESIDUAL_NORM
    )
    if front_fixture == "perturbed_front":
        assert residual_module == pytest.approx(residual_oracle, rel=1e-6)
    else:
        assert residual_module < WARM_START_RESIDUAL_NORM
        assert residual_oracle < WARM_START_RESIDUAL_NORM


def test_accept_swaps_wfc_front_and_evals_views(invariant_front) -> None:
    """RR 旁路的 accept 换 wfc 指针：旧 front 视图变 ``wfc_back``，evals 视图同步，返回值是副本。"""
    session = invariant_front["session"]
    old_front = session.wfc(0)
    evals, _status, used_rr_bypass, _converged, _residual_norms, _niter = solve_warm(
        session, 0, nband=SI_NBAND, energy_tolerance=EIGEN_TOL_TIGHT
    )
    assert used_rr_bypass is True
    new_front = session.wfc(0)
    assert np.shares_memory(old_front, session.wfc_back(0))
    assert not np.shares_memory(old_front, new_front)
    assert not np.shares_memory(new_front, session.wfc_back(0))
    assert not np.shares_memory(evals, session.evals(0))
    assert np.allclose(np.asarray(session.evals(0)), evals, rtol=HOUSE_RTOL, atol=1e-14)
    assert np.allclose(
        np.asarray(new_front) @ np.asarray(new_front).conj().T, np.eye(SI_NBAND),
        rtol=HOUSE_RTOL, atol=1e-12
    )
    assert np.allclose(evals, invariant_front["dense_evals"][:SI_NBAND], rtol=HOUSE_RTOL, atol=EVAL_TOL)
