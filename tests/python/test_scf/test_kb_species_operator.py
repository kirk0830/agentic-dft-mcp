"""KB 稠密算符逐物种叠加 ``Σ_κ calc_kb_operator``（backlog/MS-07，ADR-0033 决策3/A7）。

被测 = 驱动层逐物种装配 helper ``_kb_operator_from_species`` 与 ``_setup_kb_data`` 的 ``DENSE``
分支（数值 kernel ``calc_kb_operator`` / ``calc_kb_factorization`` / ``hpsi_kb`` 一字不改）：

- ``nspecies == 1``：首次 kernel 调用的结果即返回值，不做加法 ⇒ 与直调 ``calc_kb_operator``
  ``array_equal``（决策3 构造性退化）。
- 多物种：``Σ_κ calc_kb_operator(betas_κ, dij_κ, positions[mask_κ], …, volume)``；异物种原子
  永不耦合（``δ_ab`` 语义按物种扩展）。
- **双契约一致性**（ADR-0033 line77）：多物种 DENSE 算符 == MS-06 矩阵自由 ``P·C·P†/Ω``。
- 抗变异：漏物种 / 错 mask / ``species[0]`` 套全原子（MS-06 旧 DENSE 行为）都显著不同。
- ``l ≥ 2`` 硬拒（继承 kernel，不静默通过）。

多物种流被流级守卫挡住（端到端硬门 = MS-11），故多物种一律在 helper 级测。

运行（abk-py 环境）：
    micromamba run -n abk-py python -m pytest tests/python/test_scf/test_kb_species_operator.py
"""

import copy
import inspect
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "python"))

from adm.io import read_upf  # noqa: E402  (须在 sys.path 修正后导入)
from adm.scf import (  # noqa: E402
    calc_kb_factorization,
    calc_kb_operator,
    prepare_input,
)
from adm.scf.planewave import enumerate_planewaves  # noqa: E402
from adm.scf.run_scf._eigensolve import EigensolverStrategy  # noqa: E402
from adm.scf.run_scf._setup import (  # noqa: E402
    _kb_factorization_from_species,
    _kb_operator_from_species,
    _setup_k_bases,
    _setup_kb_data,
    _setup_kpoints,
)

from .conftest import H_PP_PATH, PP_PATH, h_input, si_input  # noqa: E402
from .test_input_contract import hsi_input  # noqa: E402  (MS-01 的 H+Si 输入 helper)

#: 逐物种 kernel 分组求和只差求和序（决策3），只允许容差断言。
TOL_SUM = 1e-12
#: 抗变异门：错装配让稠密算符的差远超此值（量级 ~0.1 Ha）。
TOL_MUTATION = 1e-6


# ------------------------------------------------------------ PP 袋 + k 球 + 参考装配


def _hsi_data():
    """H+Si 异核（ADR-0033 决策9 锚点）：袋序 ``[H, Si]``、``species_index = [0, 1]``。"""
    return hsi_input(pp_path=[str(H_PP_PATH), str(PP_PATH)])


def _si_h_si_data():
    """混合胞 ``[Si, H, Si]``：袋序 ``[Si, H]``、``species_index = [0, 1, 0]``。"""
    return si_input(
        atoms={
            "symbols": ["Si", "H", "Si"],
            "positions": [[0.0, 0.0, 0.0], [0.25, 0.25, 0.25], [0.5, 0.5, 0.5]],
            "fractional": True,
        },
        pp_path={"H": str(H_PP_PATH), "Si": str(PP_PATH)},
    )


def _bag_and_k_bases(data):
    """归一化输入 + PP 袋（袋序 == ``species_symbols`` 序）+ Γ-only 各 k 球。"""
    config = prepare_input(data)
    species = [read_upf(path) for path in config["pp_paths"]]
    pws = enumerate_planewaves(config["cell"], config["cutoff_hartree"])
    kpoints, _ = _setup_kpoints(config, pws, False, 1e-5)
    return config, species, pws, _setup_k_bases(pws, config, kpoints)


def _explicit_operators(config, species, gk_cart, volume):
    """独立于被测 helper 的显式逐物种 ``calc_kb_operator`` 调用（mask 取物种子集）。"""
    index = config["species_index"]
    return [
        calc_kb_operator(
            pseudopotential["nonlocal"]["beta"],
            pseudopotential["nonlocal"]["dij"],
            config["atom_positions"][index == kappa],
            gk_cart,
            pseudopotential["mesh"]["r"],
            pseudopotential["mesh"]["rab"],
            volume,
        )
        for kappa, pseudopotential in enumerate(species)
    ]


def _dense_fixture(data):
    config, species, pws, k_bases = _bag_and_k_bases(data)
    gk_cart = k_bases[0]["gk_cart"]
    volume = pws["volume"]
    operator = _kb_operator_from_species(
        species, config["species_index"], config["atom_positions"], gk_cart, volume,
        calc_kb_operator,
    )
    projectors, coupling = _kb_factorization_from_species(
        species, config["species_index"], config["atom_positions"], gk_cart,
        calc_kb_factorization,
    )
    return {
        "config": config,
        "species": species,
        "pws": pws,
        "k_bases": k_bases,
        "gk_cart": gk_cart,
        "volume": volume,
        "operator": operator,
        "P": projectors,
        "C": coupling,
        "explicit": _explicit_operators(config, species, gk_cart, volume),
    }


@pytest.fixture(scope="module")
def hsi_dense():
    return _dense_fixture(_hsi_data())


@pytest.fixture(scope="module")
def si_h_si_dense():
    return _dense_fixture(_si_h_si_data())


# --------------------------------------------- ① nspecies == 1 逐位退化（array_equal 硬门）


@pytest.mark.parametrize("data", [si_input(), h_input()], ids=["si", "h"])
def test_single_species_operator_is_bitwise_identical_to_the_kernel(data):
    """单物种袋：helper 稠密算符与直调 ``calc_kb_operator`` ``array_equal``（对象即 kernel 结果）。"""
    config, species, pws, k_bases = _bag_and_k_bases(data)
    pseudopotential = species[0]
    gk_cart = k_bases[0]["gk_cart"]
    volume = pws["volume"]

    actual = _kb_operator_from_species(
        species, config["species_index"], config["atom_positions"], gk_cart, volume,
        calc_kb_operator,
    )
    expected = calc_kb_operator(
        pseudopotential["nonlocal"]["beta"],
        pseudopotential["nonlocal"]["dij"],
        config["atom_positions"],
        gk_cart,
        pseudopotential["mesh"]["r"],
        pseudopotential["mesh"]["rab"],
        volume,
    )
    assert np.array_equal(actual, expected)
    assert actual.shape == (gk_cart.shape[0], gk_cart.shape[0])
    assert actual.dtype == np.complex128


@pytest.mark.parametrize("data", [si_input(), h_input()], ids=["si", "h"])
def test_single_species_setup_kb_data_dense_is_bitwise_identical_to_the_kernel(data):
    """单物种：``_setup_kb_data(DENSE)`` 逐 k 与直调 ``calc_kb_operator`` ``array_equal``。"""
    config, species, pws, k_bases = _bag_and_k_bases(data)
    pseudopotential = species[0]
    positions = config["atom_positions"]
    volume = pws["volume"]

    assembled = _setup_kb_data(
        k_bases, species, config["species_index"], positions, volume,
        calc_kb_operator, EigensolverStrategy.DENSE,
    )
    assert len(assembled) == len(k_bases)
    for basis, operator in zip(k_bases, assembled):
        assert np.array_equal(
            operator,
            calc_kb_operator(
                pseudopotential["nonlocal"]["beta"],
                pseudopotential["nonlocal"]["dij"],
                positions,
                basis["gk_cart"],
                pseudopotential["mesh"]["r"],
                pseudopotential["mesh"]["rab"],
                volume,
            ),
        )


# ------------------------------------------------ ② 多物种：Σ_κ 显式 kernel 调用


@pytest.mark.parametrize("fixture_name", ["hsi_dense", "si_h_si_dense"])
def test_multi_species_operator_is_the_sum_over_the_species_kernels(request, fixture_name):
    """``V_NL == Σ_κ calc_kb_operator(betas_κ, dij_κ, positions[mask_κ], …, volume)``（逐物种求和）。"""
    fixture = request.getfixturevalue(fixture_name)
    expected = sum(fixture["explicit"])
    assert np.max(np.abs(expected)) > TOL_MUTATION
    np.testing.assert_allclose(fixture["operator"], expected, rtol=0.0, atol=TOL_SUM)


@pytest.mark.parametrize("fixture_name", ["hsi_dense", "si_h_si_dense"])
def test_multi_species_setup_kb_data_dense_matches_the_helper(request, fixture_name):
    """``_setup_kb_data(DENSE)`` 逐 k 与 helper 结果逐位一致（同一装配，覆盖多 k 循环）。"""
    fixture = request.getfixturevalue(fixture_name)
    assembled = _setup_kb_data(
        fixture["k_bases"],
        fixture["species"],
        fixture["config"]["species_index"],
        fixture["config"]["atom_positions"],
        fixture["volume"],
        calc_kb_operator,
        EigensolverStrategy.DENSE,
    )
    for basis, operator in zip(fixture["k_bases"], assembled):
        expected = _kb_operator_from_species(
            fixture["species"], fixture["config"]["species_index"],
            fixture["config"]["atom_positions"], basis["gk_cart"], fixture["volume"],
            calc_kb_operator,
        )
        assert np.array_equal(operator, expected)


# ------------------------------------- ③ 双契约一致性：DENSE == P·C·P†/Ω（ADR line77）


@pytest.mark.parametrize("fixture_name", ["hsi_dense", "si_h_si_dense"])
def test_dense_operator_matches_the_matrix_free_contract(request, fixture_name):
    """``Σ_κ operator_κ == P·C·P†/Ω``（P/C 来自 MS-06 逐物种拼接，块对角 C ⇒ 双契约同一物理量）。"""
    fixture = request.getfixturevalue(fixture_name)
    rebuild = fixture["P"] @ fixture["C"] @ fixture["P"].conj().T / fixture["volume"]
    assert np.max(np.abs(rebuild)) > TOL_MUTATION
    np.testing.assert_allclose(fixture["operator"], rebuild, rtol=0.0, atol=TOL_SUM)
    assert fixture["operator"].shape == (fixture["k_bases"][0]["ng"], fixture["k_bases"][0]["ng"])
    assert fixture["operator"].dtype == np.complex128


@pytest.mark.parametrize("fixture_name", ["hsi_dense", "si_h_si_dense"])
def test_dense_operator_is_hermitian(request, fixture_name):
    """``V_NL`` 厄米：``operator == operator.conj().T``（同一 kernel 的逐对 outer 和，容差 1e-12）。"""
    fixture = request.getfixturevalue(fixture_name)
    np.testing.assert_allclose(
        fixture["operator"], fixture["operator"].conj().T, rtol=0.0, atol=TOL_SUM
    )


# ------------------------------------------- ④ 抗变异：错装配 → 算符显著不同（> 1e-6）


def test_misassembled_operators_change_the_dense_matrix(hsi_dense):
    """漏物种 / mask 互换 / ``species[0]`` 套全原子（MS-06 旧 DENSE 行为）都显著不同。"""
    fixture = hsi_dense
    index = fixture["config"]["species_index"]
    positions = fixture["config"]["atom_positions"]
    gk_cart = fixture["gk_cart"]
    volume = fixture["volume"]
    first, second = fixture["species"]

    def dense(pseudopotential, atoms):
        return calc_kb_operator(
            pseudopotential["nonlocal"]["beta"],
            pseudopotential["nonlocal"]["dij"],
            atoms,
            gk_cart,
            pseudopotential["mesh"]["r"],
            pseudopotential["mesh"]["rab"],
            volume,
        )

    mutations = {
        "species_dropped": dense(first, positions[index == 0]),
        "masks_swapped": dense(first, positions[index == 1])
        + dense(second, positions[index == 0]),
        "species0_over_all_atoms": dense(first, positions),
    }
    for label, mutated in mutations.items():
        difference = mutated - fixture["operator"]
        assert np.max(np.abs(difference)) > TOL_MUTATION, label
        # 双契约同门：错装配让 DENSE 与 P·C·P†/Ω 显著失配。
        rebuild = fixture["P"] @ fixture["C"] @ fixture["P"].conj().T / volume
        assert np.max(np.abs(mutated - rebuild)) > TOL_MUTATION, label


# ------------------------------------------------------- ⑤ l ≥ 2 硬拒（继承，不静默通过）


def test_l_ge_2_projectors_are_hard_rejected_through_the_helper_and_setup():
    """含 l=2 投影子的袋：helper 与 ``_setup_kb_data(DENSE)`` 都抛 ``NotImplementedError``。"""
    config, species, pws, k_bases = _bag_and_k_bases(si_input())
    bag = copy.deepcopy(species)
    bag[0]["nonlocal"]["beta"][1]["angular_momentum"] = 2
    with pytest.raises(NotImplementedError, match="not implemented for l=2"):
        _kb_operator_from_species(
            bag, config["species_index"], config["atom_positions"],
            k_bases[0]["gk_cart"], pws["volume"], calc_kb_operator,
        )
    with pytest.raises(NotImplementedError, match="not implemented for l=2"):
        _setup_kb_data(
            k_bases, bag, config["species_index"], config["atom_positions"],
            pws["volume"], calc_kb_operator, EigensolverStrategy.DENSE,
        )


# --------------------------------------------------------------- ⑥ 新/改函数 typing（RULES §4）


def test_new_and_modified_functions_are_fully_typed_and_named_within_budget():
    """``_kb_operator_from_species`` / ``_setup_kb_data`` 形参 + 返回全注释；名字 ≤3 下划线。"""
    for function in (_kb_operator_from_species, _setup_kb_data):
        signature = inspect.signature(function)
        assert signature.return_annotation is not inspect.Signature.empty, function.__name__
        for name, parameter in signature.parameters.items():
            assert parameter.annotation is not inspect.Parameter.empty, (function.__name__, name)
        assert function.__name__.lstrip("_").count("_") <= 3, function.__name__
