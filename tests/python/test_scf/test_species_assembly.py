"""局域势 / 价密度播种 / NLCC 芯密度的逐物种装配（任务卡 backlog/MS-04，ADR-0033 决策3/8）。

被测 = ``run_scf._setup`` 的驱动层逐物种求和 helper（数值 kernel ``calc_vloc`` /
``calc_rho_from_atomic`` / ``calc_rho_from_core`` 签名与算法一字不改）：

- ``_species_structure_factors``：``S_κ(G) = Σ_{a∈κ} e^{-iG·R_a}``（mask 由 ``species_index`` 派生）。
- ``_vloc_from_species``：``Σ_κ calc_vloc(S_κ, mesh_κ, local_κ, Z_κ)``。
- ``_rho_grid_from_species``：``Σ_κ calc_rho_from_atomic(S_κ, rhoatom_κ)`` → 实空间（``G = 0`` = ΣZ/Ω）。
- ``_core_grid_from_species``：``Σ_{κ: nlcc_κ≠None} calc_rho_from_core(S_κ, nlcc_κ)`` → 实空间。

容差策略（ADR-0033 决策3 反向禁则）：**per-species 分组 ≠ per-atom 拆分**——同一物种的多个原子
被分组后，``Σ_κ S_κ`` 的求和序与单位权重 ``S(G)`` 不同，故多物种路径只允许容差断言；只有
``nspecies == 1`` 的退化路径（循环恰一次、参数/调用序不变）才用 ``array_equal`` 逐位对照
MS-04 之前的单物种 setup 序列（下方 ``_reference_*`` 逐字复现，不读 git HEAD——HEAD 在本卡
提交后会指向新实现，届时对照方法本身会失效）。全链路 ``run_scf`` 的逐位硬门在
:mod:`test_pp_species_bag`（si + h_spin 含磁矩，比的是公共入口 ``run_scf``）。

运行（abk-py 环境）：
    micromamba run -n abk-py python -m pytest tests/python/test_scf/test_species_assembly.py
"""

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "python"))

from adm.io import read_upf  # noqa: E402  (须在 sys.path 修正后导入)
from adm.scf import (  # noqa: E402
    calc_rho_from_atomic,
    calc_rho_from_core,
    calc_structure_factor,
    calc_vloc,
    enumerate_planewaves,
    fft_g_to_grid,
    prepare_input,
)
from adm.scf.run_scf._setup import (  # noqa: E402
    _core_grid_from_species,
    _rho_grid_from_species,
    _setup_core_density,
    _setup_geometry,
    _setup_initial_rho,
    _species_structure_factors,
    _vloc_from_species,
)

from .conftest import H_PP_PATH, PP_PATH, si_input  # noqa: E402
from .test_input_contract import hsi_input  # noqa: E402  (MS-01 的 H+Si 输入 helper)

#: 逐物种求和序与单物种求和序不同的数值差（决策3 反向禁则：禁 array_equal 逼非物理）。
TOL_SUM = 1e-12
#: ``G = 0`` 的 ΣZ/Ω 锚点容差：H.LDA.UPF 的 PP_RHOATOM 径向积分相对价电子数有 ~9.2e-7 漂移
#: （实测 ``Σ rhoatom·rab = 0.99999908``，Si 为 4.0000000000），故锚点用 rtol 而非逐位。
TOL_RADIAL = 1e-6


# ------------------------------------ MS-04 之前的单物种 setup 序列（逐字复现的对照 oracle）


def _reference_geometry(config, pseudopotential, calc_vloc):
    """MS-04 之前 ``_setup_geometry`` 的单物种序列（逐位回归 oracle，不改用被测 helper）。"""
    pws = enumerate_planewaves(config["cell"], config["cutoff_hartree"])
    volume = pws["volume"]
    mesh = pseudopotential["mesh"]
    structure_factor = calc_structure_factor(pws["g_cart"], config["atom_positions"])
    vloc_g = calc_vloc(
        pws["g_cart"],
        structure_factor,
        mesh["r"],
        mesh["rab"],
        pseudopotential["local"],
        volume,
        float(pseudopotential["header"]["z_valence"]),
    )
    g_norm = np.linalg.norm(pws["g_cart"], axis=1)
    return pws, structure_factor, vloc_g, g_norm


def _reference_initial_rho(structure_factor, mesh, pseudopotential, volume, grid_shape, g_norm):
    """MS-04 之前 ``_setup_initial_rho`` 的单物种序列（单次 kernel + 单次逆 FFT）。"""
    rho_g = calc_rho_from_atomic(
        g_norm, structure_factor, mesh["r"], mesh["rab"], pseudopotential["rhoatom"], volume
    )
    return np.real(fft_g_to_grid(rho_g, grid_shape))


def _reference_core_density(
    use_nlcc, has_nlcc, g_norm, structure_factor, mesh, pseudopotential, volume, grid_shape, npt
):
    """MS-04 之前 ``_setup_core_density`` 的单物种序列（标量 ``has_nlcc`` 开关）。"""
    if use_nlcc and has_nlcc:
        rho_core_g = calc_rho_from_core(
            g_norm, structure_factor, mesh["r"], mesh["rab"], pseudopotential["nlcc"], volume
        )
        return np.real(fft_g_to_grid(rho_core_g, grid_shape))
    return np.zeros(npt)


# --------------------------------------------------------------- H+Si helper 级多物种夹具


@pytest.fixture(scope="module")
def hsi_assembly():
    """H+Si 几何 + PP 袋 + 逐物种 ``S_κ``（helper 级多物种用例共享；不进 ``run_scf``）。"""
    config = prepare_input(hsi_input(pp_path=[str(H_PP_PATH), str(PP_PATH)]))
    species = [read_upf(path) for path in config["pp_paths"]]
    pws = enumerate_planewaves(config["cell"], config["cutoff_hartree"])
    g_norm = np.linalg.norm(pws["g_cart"], axis=1)
    factors = _species_structure_factors(
        pws["g_cart"], config["atom_positions"], species, config["species_index"]
    )
    return {
        "config": config,
        "species": species,
        "pws": pws,
        "g_norm": g_norm,
        "factors": factors,
    }


def _explicit_species_terms(assembly, term):
    """显式逐物种调用 ``term(g_cart, S_κ, pp_κ, volume)``，返回各项（独立于被测 helper）。"""
    g_cart = assembly["pws"]["g_cart"]
    volume = assembly["pws"]["volume"]
    return [
        term(g_cart, factor, pseudopotential, volume)
        for factor, pseudopotential in zip(assembly["factors"], assembly["species"])
    ]


# ------------------------------------------------------------------ 逐物种结构因子 S_κ


def test_structure_factors_sum_to_the_unit_weight_factor(hsi_assembly):
    """``Σ_κ S_κ == S_unit``（容差：分组求和序不同）；``G = 0`` 处 ``S_κ(0) = natom_κ`` 精确。"""
    g_cart = hsi_assembly["pws"]["g_cart"]
    positions = hsi_assembly["config"]["atom_positions"]
    index = hsi_assembly["config"]["species_index"]
    total_z = sum(hsi_assembly["factors"])
    np.testing.assert_allclose(
        total_z, calc_structure_factor(g_cart, positions), rtol=0.0, atol=1e-13
    )
    counts = [int(np.sum(index == kappa)) for kappa in range(len(hsi_assembly["species"]))]
    assert [factor[0].real for factor in hsi_assembly["factors"]] == counts
    assert all(factor[0].imag == 0.0 for factor in hsi_assembly["factors"])


def test_masked_structure_factor_matches_the_position_subset(hsi_assembly):
    """``S_κ``（weights=mask）与 ``calc_structure_factor(positions[mask_κ])`` 同一量（决策3/4 裁决）。"""
    g_cart = hsi_assembly["pws"]["g_cart"]
    positions = hsi_assembly["config"]["atom_positions"]
    index = hsi_assembly["config"]["species_index"]
    for kappa, factor in enumerate(hsi_assembly["factors"]):
        subset = calc_structure_factor(g_cart, positions[index == kappa])
        np.testing.assert_allclose(factor, subset, rtol=0.0, atol=1e-13)


# --------------------------------------------------------------- 局域势逐物种求和


def test_vloc_sums_the_per_species_kernels(hsi_assembly):
    """``_vloc_from_species == Σ_κ calc_vloc(S_κ, mesh_κ, local_κ, Z_κ)``（容差，非逐位）。"""
    pws = hsi_assembly["pws"]
    species = hsi_assembly["species"]
    volume = pws["volume"]
    actual = _vloc_from_species(
        pws["g_cart"], hsi_assembly["factors"], species, volume, calc_vloc
    )
    terms = _explicit_species_terms(
        hsi_assembly,
        lambda g_cart, factor, pp, volume: calc_vloc(
            g_cart,
            factor,
            pp["mesh"]["r"],
            pp["mesh"]["rab"],
            pp["local"],
            volume,
            float(pp["header"]["z_valence"]),
        ),
    )
    expected = terms[0] + terms[1]
    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=TOL_SUM)
    assert actual.dtype == np.complex128 and actual.shape == (pws["npt"],)


def test_vloc_dropping_a_species_or_mixing_form_factors_is_detected(hsi_assembly):
    """抗变异：漏掉某物种（只用 Si 项）/ 用错物种的局域表都会显著改变 ``V_loc``。"""
    pws = hsi_assembly["pws"]
    volume = pws["volume"]
    h_factor, si_factor = hsi_assembly["factors"]
    h_pp, si_pp = hsi_assembly["species"]
    actual = _vloc_from_species(
        pws["g_cart"], hsi_assembly["factors"], hsi_assembly["species"], volume, calc_vloc
    )
    si_only = calc_vloc(
        pws["g_cart"],
        si_factor,
        si_pp["mesh"]["r"],
        si_pp["mesh"]["rab"],
        si_pp["local"],
        volume,
        float(si_pp["header"]["z_valence"]),
    )
    scale = np.max(np.abs(actual))
    assert np.max(np.abs(actual - si_only)) > 1e-6 * scale  # H 项不能被漏掉

    correct_h = calc_vloc(
        pws["g_cart"],
        h_factor,
        h_pp["mesh"]["r"],
        h_pp["mesh"]["rab"],
        h_pp["local"],
        volume,
        float(h_pp["header"]["z_valence"]),
    )
    wrong_form_h = calc_vloc(
        pws["g_cart"],
        h_factor,
        si_pp["mesh"]["r"],
        si_pp["mesh"]["rab"],
        si_pp["local"],
        volume,
        float(si_pp["header"]["z_valence"]),
    )
    assert np.max(np.abs(correct_h - wrong_form_h)) > 1e-6 * np.max(np.abs(correct_h))


# ------------------------------------------------------- 价密度播种逐物种求和 + G=0 锚点


def test_rho_grid_sums_the_per_species_atomic_densities(hsi_assembly):
    """``_rho_grid_from_species == Σ_κ calc_rho_from_atomic(S_κ, rhoatom_κ)`` → 实空间（容差）。"""
    pws = hsi_assembly["pws"]
    volume = pws["volume"]
    grid_shape = pws["grid_shape"]
    actual = _rho_grid_from_species(
        hsi_assembly["g_norm"],
        hsi_assembly["factors"],
        hsi_assembly["species"],
        volume,
        grid_shape,
    )
    terms = _explicit_species_terms(
        hsi_assembly,
        lambda g_cart, factor, pp, volume: calc_rho_from_atomic(
            hsi_assembly["g_norm"],
            factor,
            pp["mesh"]["r"],
            pp["mesh"]["rab"],
            pp["rhoatom"],
            volume,
        ),
    )
    expected = np.real(fft_g_to_grid(terms[0] + terms[1], grid_shape))
    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=TOL_SUM)
    assert actual.shape == (pws["npt"],)


def test_g0_density_is_total_z_over_volume_not_amplified(hsi_assembly):
    """``G = 0`` 均匀背景 ``ρ(0) == ΣZ/Ω = (z_H·n_H + z_Si·n_Si)/Ω``（决策8 解析锚点）。

    ``ρ(G = 0)`` 就是实空间网格均值（``fft_g_to_grid`` 的 ``G = 0`` 项）。抗变异：若把全原子
    ``S`` 对每个物种各乘一次（``G = 0``/对角全局项被物种循环放大 ``nspecies`` 倍），均值会是
    ``2·ΣZ/Ω``，在 ``TOL_RADIAL`` 下被这条断言钉死。
    """
    pws = hsi_assembly["pws"]
    config = hsi_assembly["config"]
    rho_grid = _rho_grid_from_species(
        hsi_assembly["g_norm"],
        hsi_assembly["factors"],
        hsi_assembly["species"],
        pws["volume"],
        pws["grid_shape"],
    )
    total_z = sum(
        float(pp["header"]["z_valence"]) * int(np.sum(config["species_index"] == kappa))
        for kappa, pp in enumerate(hsi_assembly["species"])
    )
    assert total_z == 5.0  # H(1) + Si(4)：钉死物种/原子计数
    anchor = total_z / pws["volume"]
    mean_density = float(np.mean(rho_grid))
    assert np.isclose(mean_density, anchor, rtol=TOL_RADIAL, atol=0.0)
    assert not np.isclose(mean_density, 2.0 * anchor, rtol=TOL_RADIAL, atol=0.0)


# ------------------------------------------------------------ NLCC 芯密度逐物种开关


def test_core_density_only_the_nlcc_species_contributes(hsi_assembly):
    """H（``nlcc = None``）零贡献、Si（``nlcc`` 非 None）贡献：结果 == Si 单项（逐位同，H 只 skip）。"""
    pws = hsi_assembly["pws"]
    volume = pws["volume"]
    g_norm = hsi_assembly["g_norm"]
    actual = _core_grid_from_species(
        True,
        g_norm,
        hsi_assembly["factors"],
        hsi_assembly["species"],
        volume,
        pws["grid_shape"],
        pws["npt"],
    )
    h_pp, si_pp = hsi_assembly["species"]
    assert h_pp["nlcc"] is None
    assert si_pp["nlcc"] is not None
    si_factor = hsi_assembly["factors"][1]
    expected = np.real(
        fft_g_to_grid(
            calc_rho_from_core(
                g_norm,
                si_factor,
                si_pp["mesh"]["r"],
                si_pp["mesh"]["rab"],
                si_pp["nlcc"],
                volume,
            ),
            pws["grid_shape"],
        )
    )
    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=TOL_SUM)
    assert np.max(np.abs(actual)) > 0.0


def test_core_density_is_zero_without_any_nlcc_or_with_the_switch_off(hsi_assembly):
    """全物种无芯段（H 单物种袋）→ zeros；``use_nlcc=False`` → zeros（总开关）。"""
    pws = hsi_assembly["pws"]
    h_factor = hsi_assembly["factors"][0]
    h_pp = hsi_assembly["species"][0]
    no_core = _core_grid_from_species(
        True,
        hsi_assembly["g_norm"],
        [h_factor],
        [h_pp],
        pws["volume"],
        pws["grid_shape"],
        pws["npt"],
    )
    assert not np.any(no_core)
    switched_off = _core_grid_from_species(
        False,
        hsi_assembly["g_norm"],
        hsi_assembly["factors"],
        hsi_assembly["species"],
        pws["volume"],
        pws["grid_shape"],
        pws["npt"],
    )
    assert not np.any(switched_off)


# --------------------------------- nspecies==1 helper 逐位（对照 MS-04 前的单物种序列）


def test_single_species_setup_helpers_are_bitwise_identical_to_the_ms04_sequence():
    """单物种袋：三个 setup helper 输出与 MS-04 前单物种序列 ``array_equal``（退化由构造）。"""
    config = prepare_input(si_input())
    pseudopotential = read_upf(PP_PATH)
    species = [pseudopotential]
    pws, structure_factors, vloc_g, g_norm = _setup_geometry(
        config, species, config["species_index"], calc_vloc
    )
    ref_pws, ref_factor, ref_vloc, ref_g_norm = _reference_geometry(
        config, pseudopotential, calc_vloc
    )
    assert np.array_equal(pws["g_cart"], ref_pws["g_cart"])
    assert np.array_equal(structure_factors[0], ref_factor)
    assert np.array_equal(vloc_g, ref_vloc)
    assert np.array_equal(g_norm, ref_g_norm)

    grid_shape = pws["grid_shape"]
    volume = pws["volume"]
    mesh = pseudopotential["mesh"]
    rho_grid = _setup_initial_rho(structure_factors, species, volume, grid_shape, g_norm)
    ref_rho_grid = _reference_initial_rho(
        ref_factor, mesh, pseudopotential, volume, grid_shape, ref_g_norm
    )
    assert np.array_equal(rho_grid, ref_rho_grid)

    rho_core_grid = _setup_core_density(
        True, g_norm, structure_factors, species, volume, grid_shape, pws["npt"]
    )
    ref_rho_core_grid = _reference_core_density(
        True,
        pseudopotential["nlcc"] is not None,
        ref_g_norm,
        ref_factor,
        mesh,
        pseudopotential,
        volume,
        grid_shape,
        pws["npt"],
    )
    assert np.array_equal(rho_core_grid, ref_rho_core_grid)


def test_single_species_summation_helpers_reduce_to_one_kernel_call():
    """单物种：求和 helper 的返回值与直接调用一次数值 kernel 逐位相同（循环恰一次）。"""
    config = prepare_input(si_input())
    pseudopotential = read_upf(PP_PATH)
    species = [pseudopotential]
    pws = enumerate_planewaves(config["cell"], config["cutoff_hartree"])
    g_norm = np.linalg.norm(pws["g_cart"], axis=1)
    structure_factors = _species_structure_factors(
        pws["g_cart"], config["atom_positions"], species, config["species_index"]
    )
    mesh = pseudopotential["mesh"]
    z_valence = float(pseudopotential["header"]["z_valence"])

    assert np.array_equal(
        structure_factors[0], calc_structure_factor(pws["g_cart"], config["atom_positions"])
    )
    assert np.array_equal(
        _vloc_from_species(pws["g_cart"], structure_factors, species, pws["volume"], calc_vloc),
        calc_vloc(
            pws["g_cart"],
            structure_factors[0],
            mesh["r"],
            mesh["rab"],
            pseudopotential["local"],
            pws["volume"],
            z_valence,
        ),
    )
    assert np.array_equal(
        _rho_grid_from_species(
            g_norm, structure_factors, species, pws["volume"], pws["grid_shape"]
        ),
        np.real(
            fft_g_to_grid(
                calc_rho_from_atomic(
                    g_norm,
                    structure_factors[0],
                    mesh["r"],
                    mesh["rab"],
                    pseudopotential["rhoatom"],
                    pws["volume"],
                ),
                pws["grid_shape"],
            )
        ),
    )
    assert np.array_equal(
        _core_grid_from_species(
            True, g_norm, structure_factors, species, pws["volume"], pws["grid_shape"], pws["npt"]
        ),
        np.real(
            fft_g_to_grid(
                calc_rho_from_core(
                    g_norm,
                    structure_factors[0],
                    mesh["r"],
                    mesh["rab"],
                    pseudopotential["nlcc"],
                    pws["volume"],
                ),
                pws["grid_shape"],
            )
        ),
    )
