"""``run_scf`` 驱动步骤函数（wave-4/05 结构分解后的单职责 free function）。

原 ``test_scf.py`` "驱动步骤函数" 节的纯搬移；断言 / 容差一字未改。
"""

import math

import numpy as np
import pytest

from abk.scf import EigensolverStrategy, mix_rho
from abk.scf.run_scf import (
    _calc_band_energy,
    _calc_drho,
    _calc_energy_terms,
    _calc_occupation,
    _check_convergence,
    _mix_density,
    _occupied_bands,
    _solve_eigenvalues,
)


# --------------------------------------------------- 驱动步骤函数（wave-4/05 结构分解，单职责）


def test_check_convergence_needs_both_residuals_and_a_previous_energy():
    """收敛判据 = drho < tol **且** |ΔF| < tol；首步无历史能量，一律不判收敛。"""
    assert _check_convergence(1e-12, -9.0, None, 1e-8, 1e-8) is False
    # drho 过线、能量变化未过线
    assert _check_convergence(1e-12, -9.0 + 1e-6, -9.0, 1e-8, 1e-8) is False
    # 能量变化过线、drho 未过线
    assert _check_convergence(1e-6, -9.0 + 1e-12, -9.0, 1e-8, 1e-8) is False
    assert _check_convergence(1e-12, -9.0 + 1e-12, -9.0, 1e-8, 1e-8) is True


def test_calc_drho_is_volume_weighted_l2_norm():
    """drho = sqrt(Ω/npt · Σ Δρ²)/N_e：体积归一化的 L2 残差（不是逐点最大差）。"""
    difference = np.array([3.0, 4.0])
    assert _calc_drho(difference, 2.0, 5.0) == pytest.approx(math.sqrt(2.0 * 25.0) / 5.0, rel=1e-15)


def test_calc_energy_terms_assembles_independent_integrals():
    """各项独立积分（手算对照）：vloc/hartree 用 Ω 与 ρ_val(G)，xc/ρ_vxc 用 Ω/npt。"""
    energy_terms, total_energy, free_energy = _calc_energy_terms(
        rho_g=np.array([1.0, 0.5]),  # ⟨ρ_G|V⟩ 的实部手算：1·2 + 0.5·(−1) = 1.5
        vh_g=np.array([1.0, 1.0]),  # 1·1 + 0.5·1 = 1.5
        vloc_g=np.array([2.0, -1.0]),
        rho_grid=np.array([3.0, 4.0]),  # ρ_val·v_xc：3·1 + 4·0.5 = 5
        rho_total_grid=np.array([1.0, 2.0]),
        exc_grid=np.array([0.5, 0.25]),  # ρ_total·ε_xc：0.5 + 0.5 = 1
        vxc_grid=np.array([1.0, 0.5]),
        volume=8.0,
        cell_volume_per_point=2.0,
        kinetic_energy=1.0,
        nonlocal_energy=2.0,
        band_energy=3.0,
        ewald_energy=4.0,
        entropy=0.5,
        smearing_sigma=0.1,
    )
    assert energy_terms["vloc"] == pytest.approx(8.0 * 1.5, rel=1e-15)
    assert energy_terms["hartree"] == pytest.approx(0.5 * 8.0 * 1.5, rel=1e-15)
    assert energy_terms["xc"] == pytest.approx(2.0 * 1.0, rel=1e-15)
    assert energy_terms["rho_vxc"] == pytest.approx(2.0 * 5.0, rel=1e-15)
    assert set(energy_terms) == {
        "kinetic",
        "vloc",
        "hartree",
        "xc",
        "nonlocal",
        "ewald",
        "band",
        "rho_vxc",
    }
    # E_total = T_s + vloc + hartree + xc + nonlocal + Ewald（band 只是交叉核对，不进总能）
    assert total_energy == pytest.approx(1.0 + 12.0 + 6.0 + 2.0 + 2.0 + 4.0, rel=1e-15)
    assert free_energy == pytest.approx(total_energy - 0.1 * 0.5, rel=1e-15)
    assert energy_terms["band"] == 3.0


def test_calc_band_energy_sums_occupied_prefix_with_k_weights():
    """E_band = Σ_k w_k Σ_{n<nband} f_nk ε_nk（只吃占据非零的前缀带）。"""
    evals_all = [np.array([1.0, 3.0]), np.array([2.0, 5.0])]
    occupations = [np.array([2.0]), np.array([2.0])]
    band_energy = _calc_band_energy(evals_all, occupations, [1, 1], np.array([0.5, 0.5]))
    assert band_energy == pytest.approx(0.5 * 2.0 * 1.0 + 0.5 * 2.0 * 2.0, rel=1e-15)


def test_calc_occupation_fixed_branch_bypasses_smearing_kernel():
    """σ = 0：固定整数占据（每带 2 电子），不调用注入的占据 kernel，无 Fermi 能。"""

    def must_not_be_called(*args, **kwargs):
        raise AssertionError("smearing_sigma=0 不应调用 calc_occ_fermi_entropy")

    evals_all = [np.array([-0.5, 0.1, 0.9]), np.array([-0.4, 0.2, 1.0])]
    occupations, number_of_bands, fermi_energy, entropy = _calc_occupation(
        evals_all, 4, 2, 0.0, "fermi-dirac", np.array([0.5, 0.5]), must_not_be_called
    )
    assert number_of_bands == [2, 2]
    assert fermi_energy is None and entropy == 0.0
    assert [list(values) for values in occupations] == [[2.0, 2.0], [2.0, 2.0]]


def test_occupied_bands_prefix_is_the_single_band_cut():
    """密度与三项能量共用同一"占据非零前缀带"口径（nband 由占据决定，不各写一遍）。"""
    evecs = np.arange(12, dtype=np.float64).reshape(3, 4)  # (ng=3, nbands=4)
    occupations = [np.array([2.0, 2.0, 0.0, 0.0])]
    wfc_sphere, occupied = _occupied_bands([evecs], occupations, [2], 0)
    assert wfc_sphere.shape == (2, 3)
    assert np.array_equal(wfc_sphere, evecs[:, :2].T)
    assert list(occupied) == [2.0, 2.0]


def test_mix_density_returns_new_history_without_touching_input():
    """历史以返回值传递（禁则 1：不就地改跨迭代状态）；超上限从最旧端裁剪。"""
    rho_in = np.array([0.0, 0.0])
    rho_out = np.array([2.0, 4.0])
    old_history = [(np.array([1.0, 1.0]), np.array([1.0, 1.0]))]

    rho_next, history = _mix_density(
        rho_out, rho_in, rho_out - rho_in, old_history, "linear", 0.5, 1, mix_rho
    )

    assert np.allclose(rho_next, rho_in + 0.5 * (rho_out - rho_in))
    assert len(history) == 1 and history[0][0] is rho_out
    assert len(old_history) == 1  # 传入的历史列表未被追加
    assert np.array_equal(old_history[0][0], np.array([1.0, 1.0]))


def test_solve_eigenvalues_honours_injected_diagonalize_kernel():
    """本征求解步骤的注入/策略点：H 由 kinetic + V + KB 装配，对角化走注入的 callable。

    本征求解是**唯一分派点**（wave-4/06）：``DENSE`` 策略才装配 ``ng×ng`` ``H`` 并调
    ``diagonalize_kernel``，``MATRIX_FREE``（生产默认）走 ``hpsi``+RR+Davidson 且**不碰**
    ``diagonalize_kernel``。两条策略共用同一 ``(evals_all, evecs_all)`` 返回契约（差别只是长度）。
    """
    basis = {
        "ng": 2,
        "kinetic": np.array([0.0, 1.0]),
        "sphere_triples": np.array([[0, 0, 0], [1, 0, 0]]),
    }
    seen = []

    def fake_diagonalize(hamiltonian):
        seen.append(np.array(hamiltonian))
        return np.array([-1.0, 2.0]), np.eye(2)

    def forbidden_davidson(*args, **kwargs):
        raise AssertionError("DENSE 策略不应调用矩阵自由的 Davidson 注入点")

    evals_all, evecs_all = _solve_eigenvalues(
        [basis],
        [np.zeros((2, 2))],
        np.zeros(2),
        (2, 1, 1),
        fake_diagonalize,
        None,
        EigensolverStrategy.DENSE,
        1,
        None,
        1.0,
        forbidden_davidson,
    )

    assert len(seen) == 1
    # V(G) 与 KB 全零时 H = δ_ij|G+k|²/2
    assert np.allclose(seen[0], np.diag([0.0, 1.0]))
    assert np.array_equal(evals_all[0], np.array([-1.0, 2.0]))
    assert np.array_equal(evecs_all[0], np.eye(2))
