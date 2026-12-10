"""力契约扩展 + 局域/NLCC 逐物种 scatter（backlog/MS-08a，ADR-0033 决策3/6/9，A10/A12）。

被测 = 组装层 :func:`adm.scf.forces.calc_forces`（19 个位置参数 + keyword-only
``species_index``）与驱动装配 :func:`adm.scf.run_scf._forces._calc_hellmann_feynman_forces`
（逐物种 ``S ≡ 1`` 形状因子）。**四项数值 kernel 一字不改**：

- 局域 / NLCC 形状因子逐物种（``calc_vloc(ones, mesh_κ, local_κ, Z_κ)`` /
  ``calc_rho_from_core(ones, mesh_κ, nlcc_κ)``），``calc_forces`` 内按 ``species_index`` 的
  原子子集调 ``calc_force_local``/``calc_force_nlcc`` 并 scatter 回全局行。
- **KB 项本文件刻意用单物种输入**（``species[0]`` 的 ``betas/dij/mesh``）以隔离局域/NLCC
  分项；逐物种 KB 力（``betas/dij/mesh`` 多态 + scatter + FD 双契约）在
  :mod:`test_force_kb_species`（MS-08b）。
- **Ewald 单次全原子**（逐原子 ``charges``，决策9 抗放大）：多物种 Ewald 分项 == 单物种同
  charges 的一次 kernel 调用，绝不被 ``nspecies`` 放大。
- ``nspecies == 1``（ndarray 形状因子 / 缺省 ``species_index``）归一化为 list-of-1 + mask 全真，
  与直调 kernel ``array_equal``。

全链路 ``run_scf`` vs ``git show HEAD`` 的 17 键逐位门在 :mod:`test_pp_species_bag`（含力）。

运行（abk-py 环境）：
    micromamba run -n abk-py python -m pytest tests/python/test_scf/test_force_species_assembly.py
"""

import inspect
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "python"))

from adm.io import read_upf  # noqa: E402  (须在 sys.path 修正后导入)
from adm.scf import (  # noqa: E402
    calc_exc_vxc_lda_pz,
    calc_force_ewald,
    calc_force_local,
    calc_force_nlcc,
    calc_force_nonlocal,
    calc_forces,
    calc_rho_from_atomic,
    calc_rho_from_core,
    calc_structure_factor,
    calc_vloc,
    enumerate_planewaves,
    fft_g_to_grid,
    fft_grid_to_g,
    prepare_input,
)
from adm.scf.forces import (  # noqa: E402  (私有 scatter helper)
    _local_force_scatter,
    _nlcc_force_scatter,
    _requires_vxc,
)
from adm.scf.run_scf._setup import _setup_k_bases, _setup_kpoints  # noqa: E402

from .conftest import H_PP_PATH, PP_PATH, h_input, si_input  # noqa: E402

#: 逐物种 scatter 与显式 Σ_κ 的容差（同一 kernel/同一 mask，只差 KB/Ewald 的求和序）。
TOL_SCATTER = 1e-12
#: 抗变异门：错装配让力差远超此值（Ha/Bohr）。
TOL_MUTATION = 1e-6

_UNSET = object()


def _hsi_data():
    """H+Si 异核（袋序 ``[H, Si]``、``species_index = [0, 1]``）；Si 沿 z 位移破对称让力非零。"""
    return si_input(
        atoms={
            "symbols": ["H", "Si"],
            "positions": [[0.0, 0.0, 0.0], [0.25, 0.25, 0.29]],
            "fractional": True,
        },
        pp_path=[str(H_PP_PATH), str(PP_PATH)],
    )


def _si_h_si_data():
    """混合胞 ``[Si, H, Si]``：袋序 ``[Si, H]``、``species_index = [0, 1, 0]``（H 位移破对称）。"""
    return si_input(
        atoms={
            "symbols": ["Si", "H", "Si"],
            "positions": [[0.0, 0.0, 0.0], [0.25, 0.25, 0.29], [0.5, 0.5, 0.5]],
            "fractional": True,
        },
        pp_path={"H": str(H_PP_PATH), "Si": str(PP_PATH)},
    )


def _species_form_factors(species, g_cart, g_norm, unit, volume):
    """逐物种 ``S ≡ 1`` 的局域/芯形状因子（``has_nlcc_κ`` 逐物种开关）。"""
    vloc = [
        calc_vloc(
            g_cart, unit,
            pseudopotential["mesh"]["r"], pseudopotential["mesh"]["rab"],
            pseudopotential["local"], volume,
            float(pseudopotential["header"]["z_valence"]),
        )
        for pseudopotential in species
    ]
    core = [
        None
        if pseudopotential["nlcc"] is None
        else calc_rho_from_core(
            g_norm, unit,
            pseudopotential["mesh"]["r"], pseudopotential["mesh"]["rab"],
            pseudopotential["nlcc"], volume,
        )
        for pseudopotential in species
    ]
    return vloc, core


def _force_case(data):
    """``calc_forces`` 的完整输入（物理量级密度 + 逐物种 S≡1 形状因子 + 单物种 KB 段）。"""
    config = prepare_input(data)
    species = [read_upf(path) for path in config["pp_paths"]]
    index = config["species_index"]
    positions = config["atom_positions"]
    pws = enumerate_planewaves(config["cell"], config["cutoff_hartree"])
    g_cart, g_norm = pws["g_cart"], np.linalg.norm(pws["g_cart"], axis=1)
    grid_shape, volume = tuple(pws["grid_shape"]), pws["volume"]
    unit = np.ones(pws["npt"], dtype=np.complex128)
    rho_val_g = np.zeros(pws["npt"], dtype=np.complex128)
    rho_core_g = np.zeros(pws["npt"], dtype=np.complex128)
    for kappa, pseudopotential in enumerate(species):
        mesh = pseudopotential["mesh"]
        structure_factor = calc_structure_factor(
            g_cart, positions, weights=(index == kappa).astype(np.float64)
        )
        rho_val_g += calc_rho_from_atomic(
            g_norm, structure_factor, mesh["r"], mesh["rab"], pseudopotential["rhoatom"], volume
        )
        if pseudopotential["nlcc"] is not None:
            rho_core_g += calc_rho_from_core(
                g_norm, structure_factor, mesh["r"], mesh["rab"],
                pseudopotential["nlcc"], volume,
            )
    rho_val_grid = np.real(fft_g_to_grid(rho_val_g, grid_shape))
    rho_core_grid = np.real(fft_g_to_grid(rho_core_g, grid_shape))
    _, vxc_grid = calc_exc_vxc_lda_pz(rho_val_grid + rho_core_grid)
    vloc, core = _species_form_factors(species, g_cart, g_norm, unit, volume)
    kpoints, _ = _setup_kpoints(config, pws, False, 1e-5)
    k_bases = _setup_k_bases(pws, config, kpoints)
    gk_cart = [basis["gk_cart"] for basis in k_bases]
    rng = np.random.default_rng(20261210)
    wfc_bands = [
        rng.normal(size=(2, basis["ng"])) + 1j * rng.normal(size=(2, basis["ng"]))
        for basis in k_bases
    ]
    kb_pseudopotential = species[0]
    return {
        "config": config,
        "species": species,
        "species_index": index,
        "positions": positions,
        "cell": config["cell"],
        "volume": volume,
        "g_cart": g_cart,
        "g_norm": g_norm,
        "grid_shape": grid_shape,
        "rho_val_grid": rho_val_grid,
        "vxc_grid": vxc_grid,
        "density_g": fft_grid_to_g(rho_val_grid, grid_shape),
        "vxc_g": fft_grid_to_g(vxc_grid, grid_shape),
        "vloc": vloc,
        "core": core,
        "betas": kb_pseudopotential["nonlocal"]["beta"],
        "dij": kb_pseudopotential["nonlocal"]["dij"],
        "mesh_r": kb_pseudopotential["mesh"]["r"],
        "mesh_rab": kb_pseudopotential["mesh"]["rab"],
        "wfc_bands": wfc_bands,
        "occupations": [np.array([2.0, 2.0]) for _ in k_bases],
        "gk_cart": gk_cart,
        "kweights": np.asarray(kpoints["weights"], dtype=np.float64),
        "charges": np.array(
            [float(pseudopotential["header"]["z_valence"]) for pseudopotential in species]
        )[index],
        "cutoff_rho_hartree": 4.0 * config["cutoff_hartree"],
    }


def _force_call(case, *, vloc=_UNSET, core=_UNSET, index=_UNSET, vxc_grid=_UNSET):
    """调 ``calc_forces``：默认喂逐物种 list + ``species_index``（可选覆盖做抗变异）。"""
    return calc_forces(
        case["cell"],
        case["positions"],
        case["volume"],
        case["g_cart"],
        case["grid_shape"],
        case["rho_val_grid"],
        case["vxc_grid"] if vxc_grid is _UNSET else vxc_grid,
        case["vloc"] if vloc is _UNSET else vloc,
        case["core"] if core is _UNSET else core,
        case["betas"],
        case["dij"],
        case["mesh_r"],
        case["mesh_rab"],
        case["wfc_bands"],
        case["occupations"],
        case["gk_cart"],
        case["kweights"],
        case["charges"],
        case["cutoff_rho_hartree"],
        species_index=case["species_index"] if index is _UNSET else index,
    )


def _explicit_forces(case, vloc, core, index):
    """显式逐物种 Σ_κ 局域/NLCC scatter + 单物种 KB + 一次 Ewald（独立于被测组装）。"""
    positions = case["positions"]
    forces = np.zeros((positions.shape[0], 3), dtype=np.float64)
    for kappa in range(len(case["species"])):
        mask = index == kappa
        forces[mask] += calc_force_local(
            positions[mask], case["g_cart"], case["density_g"], vloc[kappa], case["volume"]
        )
        if core[kappa] is not None:
            forces[mask] += calc_force_nlcc(
                positions[mask], case["g_cart"], case["vxc_g"], core[kappa], case["volume"]
            )
    forces += calc_force_nonlocal(
        case["betas"], case["dij"], positions, case["mesh_r"], case["mesh_rab"],
        case["volume"], case["wfc_bands"], case["occupations"], case["gk_cart"], case["kweights"],
    )
    forces += calc_force_ewald(
        case["cell"], positions, case["charges"], case["cutoff_rho_hartree"]
    )
    return forces


@pytest.fixture(scope="module")
def hsi_case():
    return _force_case(_hsi_data())


@pytest.fixture(scope="module")
def si_h_si_case():
    return _force_case(_si_h_si_data())


# --------------------------------------------- ① nspecies == 1 逐位退化（array_equal 硬门）


@pytest.mark.parametrize("data", [si_input(), h_input()], ids=["si", "h"])
def test_single_species_list_forms_are_bitwise_identical_to_the_ndarray_path(data):
    """单物种：逐物种 list + ``species_index`` 与 19 位置参 ndarray 路径 ``array_equal``。"""
    case = _force_case(data)
    assert np.array_equal(case["species_index"], np.zeros(len(case["positions"]), dtype=np.int64))
    today = calc_forces(
        case["cell"], case["positions"], case["volume"], case["g_cart"], case["grid_shape"],
        case["rho_val_grid"], case["vxc_grid"], case["vloc"][0], case["core"][0],
        case["betas"], case["dij"], case["mesh_r"], case["mesh_rab"],
        case["wfc_bands"], case["occupations"], case["gk_cart"], case["kweights"],
        case["charges"], case["cutoff_rho_hartree"],
    )
    expanded = _force_call(case)
    assert np.array_equal(expanded, today)


# -------------------------------- ② 多物种局域/NLCC scatter == 显式 Σ_κ kernel（~1e-12）


@pytest.mark.parametrize("case_name", ["hsi_case", "si_h_si_case"])
def test_local_and_nlcc_scatter_matches_the_explicit_per_species_sum(request, case_name):
    case = request.getfixturevalue(case_name)
    actual = _force_call(case)
    expected = _explicit_forces(case, case["vloc"], case["core"], case["species_index"])
    assert np.max(np.abs(actual)) > TOL_MUTATION
    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=TOL_SCATTER)


def test_scatter_helpers_equal_explicit_species_terms(hsi_case):
    """``_local_force_scatter`` 与逐物种显式 ``calc_force_local`` 调用逐位一致。"""
    case = hsi_case
    index, positions = case["species_index"], case["positions"]
    local = _local_force_scatter(
        index, positions, case["g_cart"], case["density_g"], case["vloc"], case["volume"]
    )
    for kappa in range(len(case["species"])):
        mask = index == kappa
        np.testing.assert_allclose(
            local[mask],
            calc_force_local(
                positions[mask], case["g_cart"], case["density_g"],
                case["vloc"][kappa], case["volume"],
            ),
            rtol=0.0, atol=0.0,
        )


def test_nlcc_force_scatter_skips_species_without_a_core(hsi_case):
    """无 NLCC 物种（H）的原子行该分项恒 0；有芯物种（Si）行 == 显式 kernel。"""
    case = hsi_case
    index, positions = case["species_index"], case["positions"]
    assert case["species"][0]["nlcc"] is None and case["core"][0] is None
    nlcc = _nlcc_force_scatter(
        index, positions, case["g_cart"], case["vxc_g"], case["core"], case["volume"]
    )
    h_mask, si_mask = index == 0, index == 1
    assert np.array_equal(nlcc[h_mask], np.zeros((int(h_mask.sum()), 3)))
    np.testing.assert_allclose(
        nlcc[si_mask],
        calc_force_nlcc(
            positions[si_mask], case["g_cart"], case["vxc_g"], case["core"][1], case["volume"]
        ),
        rtol=0.0, atol=0.0,
    )
    assert np.max(np.abs(nlcc[si_mask])) > TOL_MUTATION


def test_species_form_factors_are_regenerated_with_unit_structure_factor(hsi_case):
    """形状因子是 ``S ≡ 1`` 重算，不是把 ``V_loc(G)/S_κ`` 反解（``S_κ`` 有零点）。"""
    case = hsi_case
    unit = np.ones(len(case["g_cart"]), dtype=np.complex128)
    for kappa, pseudopotential in enumerate(case["species"]):
        mesh = pseudopotential["mesh"]
        z_valence = float(pseudopotential["header"]["z_valence"])
        assert np.array_equal(
            case["vloc"][kappa],
            calc_vloc(
                case["g_cart"], unit, mesh["r"], mesh["rab"],
                pseudopotential["local"], case["volume"], z_valence,
            ),
        )
        structure_factor = calc_structure_factor(
            case["g_cart"], case["positions"],
            weights=(case["species_index"] == kappa).astype(np.float64),
        )
        with_species_factor = calc_vloc(
            case["g_cart"], structure_factor, mesh["r"], mesh["rab"],
            pseudopotential["local"], case["volume"], z_valence,
        )
        if np.allclose(structure_factor, unit):
            continue  # 原子在原点时 S_κ ≡ 1，无法区分"重算"与"反解"
        assert not np.allclose(with_species_factor, case["vloc"][kappa])


# ----------------------------------------------- ③ Ewald 抗放大（决策9：单次全原子）


@pytest.mark.parametrize("case_name", ["hsi_case", "si_h_si_case"])
def test_ewald_term_is_never_amplified_by_the_species_loop(request, case_name):
    """多物种力的 Ewald 分项 == 同 charges 的一次 ``calc_force_ewald``（≠ nspecies 倍）。"""
    case = request.getfixturevalue(case_name)
    actual = _force_call(case)
    kb = calc_force_nonlocal(
        case["betas"], case["dij"], case["positions"], case["mesh_r"], case["mesh_rab"],
        case["volume"], case["wfc_bands"], case["occupations"], case["gk_cart"], case["kweights"],
    )
    ewald = calc_force_ewald(
        case["cell"], case["positions"], case["charges"], case["cutoff_rho_hartree"]
    )
    explicit = _explicit_forces(case, case["vloc"], case["core"], case["species_index"])
    local_nlcc = explicit - kb - ewald
    assert np.max(np.abs(ewald)) > TOL_MUTATION  # 放大门必须有非零量级才有意义
    np.testing.assert_allclose(actual - local_nlcc - kb, ewald, rtol=0.0, atol=TOL_SCATTER)
    assert not np.allclose(actual - local_nlcc - kb, len(case["species"]) * ewald, atol=TOL_MUTATION)
    # 离子-离子力整体平移不变 ⇒ Σ_a F_a^Ewald = 0（到收敛精度）。
    np.testing.assert_allclose(ewald.sum(axis=0), 0.0, rtol=0.0, atol=1e-10)


# ------------------------------------------------------------- ④ 抗变异（> 1e-6 Ha/Bohr）


def test_misassembled_species_inputs_change_the_forces(hsi_case):
    """错物种形状因子 / species[0] 套全原子 / NLCC 泄漏 / mask 错位都让力显著不同。"""
    case = hsi_case
    reference = _force_call(case)
    mutated = {
        "wrong_species_form_factor": _force_call(
            case, vloc=[case["vloc"][1], case["vloc"][0]]
        ),
        "species0_form_factor_for_all_atoms": _force_call(
            case, vloc=[case["vloc"][0], case["vloc"][0]]
        ),
        "core_leaked_to_coreless_atoms": _force_call(
            case, core=[case["core"][1], case["core"][1]]
        ),
        "scatter_rows_misplaced": _force_call(
            case, index=np.array([1, 0], dtype=np.int64)
        ),
    }
    for label, forces in mutated.items():
        assert np.max(np.abs(forces - reference)) > TOL_MUTATION, label


# --------------------------------------------- ⑤ core None 双语义 + 契约护栏


@pytest.mark.parametrize("case_name", ["hsi_case", "si_h_si_case"])
def test_any_non_none_core_requires_vxc_but_an_all_none_list_does_not(request, case_name):
    """混合袋 list 允许 ``None`` 项；任一非 ``None`` 芯 ⇒ 缺 ``vxc_grid`` 仍 ``ValueError``。"""
    case = request.getfixturevalue(case_name)
    assert any(factor is not None for factor in case["core"])
    with pytest.raises(ValueError, match="vxc_grid is required"):
        _force_call(case, vxc_grid=None)

    none_core = [None] * len(case["species"])
    without_vxc = _force_call(case, core=none_core, vxc_grid=None)
    with_vxc = _force_call(case, core=none_core)
    assert np.array_equal(without_vxc, with_vxc)  # v_xc 不参与力（无芯）
    assert _requires_vxc(none_core) is False and _requires_vxc(case["core"]) is True


def test_per_species_lists_without_species_index_are_rejected(hsi_case):
    """``species_index`` 是逐物种 list 的必需关键字（不能静默套全原子）。"""
    with pytest.raises(ValueError, match="species_index is required"):
        _force_call(hsi_case, index=None)


def test_calc_forces_contract_is_nineteen_positional_plus_keyword_only_species_index():
    """契约：19 个位置参数 + 第 20 个 keyword-only ``species_index``（默认 ``None``）。"""
    parameters = list(inspect.signature(calc_forces).parameters.values())
    assert len(parameters) == 20
    assert [parameter.name for parameter in parameters[:19]] == [
        "cell", "atom_positions", "volume", "g_cart", "grid_shape",
        "rho_val_grid", "vxc_grid", "vloc_form_factor", "core_form_factor",
        "betas", "dij", "mesh_r", "mesh_rab", "wfc_bands", "occupations",
        "gk_cart", "kweights", "charges", "cutoff_rho_hartree",
    ]
    species_index = parameters[19]
    assert species_index.name == "species_index"
    assert species_index.kind is inspect.Parameter.KEYWORD_ONLY
    assert species_index.default is None


# -------------------------------------------------- ⑥ typing / 命名（RULES §3/§4）


@pytest.mark.parametrize("function", [_local_force_scatter, _nlcc_force_scatter, _requires_vxc])
def test_scatter_helpers_are_fully_typed_and_named_within_budget(function):
    signature = inspect.signature(function)
    assert signature.return_annotation is not inspect.Signature.empty, function.__name__
    for name, parameter in signature.parameters.items():
        assert parameter.annotation is not inspect.Parameter.empty, (function.__name__, name)
    assert function.__name__.lstrip("_").count("_") <= 3, function.__name__


def test_calc_forces_is_fully_typed():
    signature = inspect.signature(calc_forces)
    assert signature.return_annotation is not inspect.Signature.empty
    for name, parameter in signature.parameters.items():
        assert parameter.annotation is not inspect.Parameter.empty, name
