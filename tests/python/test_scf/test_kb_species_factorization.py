"""KB 矩阵自由逐物种拼接 ``P = hstack([P_κ])`` + ``C = blockdiag([C_κ])``（backlog/MS-06，ADR-0033 决策5/7）。

被测 = 驱动层逐物种装配 helper（数值 kernel ``calc_kb_factorization`` / ``hpsi_kb`` /
``calc_kb_operator`` / ``_real_spherical_harmonic`` 一字不改）：

- ``_kb_factorization_from_species``：逐物种 ``mask = species_index == κ``、``positions[mask]``、
  从 ``species[κ]`` 读 ``betas/dij/mesh`` → kernel 一次 → ``(P_κ, C_κ)``；``P`` 物种-major
  ``np.hstack``、``C`` ``zeros + 逐块放置``（跨物种块恒 0）。``nspecies == 1`` 时 list-of-1
  由构造逐位（``hstack``/``blockdiag`` 单块值逐位等于 kernel 结果）。
- ``_setup_kb_data``：``MATRIX_FREE`` 逐 k 走上面的 helper；``DENSE`` 逐物种叠加
  （``_kb_operator_from_species``，MS-07，本文件只作边界对照，详见 ``test_kb_species_operator``）。

全链路 ``nspecies == 1`` 逐位硬门在 :mod:`test_pp_species_bag`（``run_scf`` vs ``git show HEAD``）；
多物种流被流级守卫挡住（ADR-0033，MS-06/07 全就绪后移除），故本文件一律在 helper 级测多物种。

运行（abk-py 环境）：
    micromamba run -n abk-py python -m pytest tests/python/test_scf/test_kb_species_factorization.py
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
    hpsi_kb,
    prepare_input,
)
from adm.scf.planewave import enumerate_planewaves  # noqa: E402
from adm.scf.run_scf._eigensolve import EigensolverStrategy  # noqa: E402
from adm.scf.run_scf._setup import (  # noqa: E402
    _kb_factorization_from_species,
    _setup_k_bases,
    _setup_kb_data,
    _setup_kpoints,
)

from .conftest import H_PP_PATH, PP_PATH, h_input, si_input  # noqa: E402
from .test_input_contract import hsi_input  # noqa: E402  (MS-01 的 H+Si 输入 helper)

#: 块对角/加和性的数值容差（同一 kernel 的逐物种分组，只差求和序，决策3）。
TOL_SUM = 1e-12
#: 抗变异门：错装配让 ``hpsi_kb`` 的差远超此值（实测 5e-2 ~ 9e-1，量级 ~1 Ha）。
TOL_MUTATION = 1e-6


# ------------------------------------------------------------------ PP 袋 + k 球 + 参考块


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


def _projector_angular_momenta(pseudopotential):
    return [
        int(beta["angular_momentum"]) for beta in pseudopotential["nonlocal"]["beta"]
    ]


def _rank_per_atom(pseudopotential):
    """``Σ_i(2l_i+1)``（**逐投影子**计，同 l 的两个投影子各占一列，决策7 的 H 双 l=0）。"""
    return sum(2 * l + 1 for l in _projector_angular_momenta(pseudopotential))


def _expected_rank(config, species):
    """``R = Σ_κ natom_κ·Σ_i(2l_i+1)_κ``（anchors 一律从 ``read_upf`` 实读投影子 l 计算）。"""
    index = config["species_index"]
    return sum(
        int(np.sum(index == kappa)) * _rank_per_atom(pseudopotential)
        for kappa, pseudopotential in enumerate(species)
    )


def _explicit_blocks(config, species, gk_cart):
    """独立于被测 helper 的显式逐物种 kernel 调用（mask 取物种子集）。"""
    index = config["species_index"]
    return [
        calc_kb_factorization(
            pseudopotential["nonlocal"]["beta"],
            pseudopotential["nonlocal"]["dij"],
            config["atom_positions"][index == kappa],
            gk_cart,
            pseudopotential["mesh"]["r"],
            pseudopotential["mesh"]["rab"],
        )
        for kappa, pseudopotential in enumerate(species)
    ]


def _block_diagonal(blocks):
    """显式块对角拼接（跨物种块保持 0），返回 ``(C, offsets)``。"""
    offsets = np.cumsum([0] + [coupling.shape[0] for _, coupling in blocks])
    coupling = np.zeros((offsets[-1], offsets[-1]), dtype=np.float64)
    for kappa, (_, coupling_kappa) in enumerate(blocks):
        start, stop = int(offsets[kappa]), int(offsets[kappa + 1])
        coupling[start:stop, start:stop] = coupling_kappa
    return coupling, offsets


def _factorization_fixture(data):
    config, species, pws, k_bases = _bag_and_k_bases(data)
    gk_cart = k_bases[0]["gk_cart"]
    projectors, coupling = _kb_factorization_from_species(
        species, config["species_index"], config["atom_positions"], gk_cart,
        calc_kb_factorization,
    )
    blocks = _explicit_blocks(config, species, gk_cart)
    explicit_coupling, offsets = _block_diagonal(blocks)
    return {
        "config": config,
        "species": species,
        "pws": pws,
        "k_bases": k_bases,
        "gk_cart": gk_cart,
        "P": projectors,
        "C": coupling,
        "blocks": blocks,
        "explicit_C": explicit_coupling,
        "offsets": offsets,
    }


@pytest.fixture(scope="module")
def hsi_factorization():
    return _factorization_fixture(_hsi_data())


@pytest.fixture(scope="module")
def si_h_si_factorization():
    return _factorization_fixture(_si_h_si_data())


# --------------------------------------------- ① nspecies == 1 逐位退化（array_equal 硬门）


@pytest.mark.parametrize("data", [si_input(), h_input()], ids=["si", "h"])
def test_single_species_factorization_is_bitwise_identical_to_the_kernel(data):
    """单物种袋：helper 的 ``(P, C)`` 与直调 ``calc_kb_factorization`` ``array_equal``。"""
    config, species, _, k_bases = _bag_and_k_bases(data)
    pseudopotential = species[0]
    assert config["species_index"].shape == (len(config["symbols"]),)
    assert np.all(config["species_index"] == 0)

    actual = _kb_factorization_from_species(
        species, config["species_index"], config["atom_positions"],
        k_bases[0]["gk_cart"], calc_kb_factorization,
    )
    expected = calc_kb_factorization(
        pseudopotential["nonlocal"]["beta"],
        pseudopotential["nonlocal"]["dij"],
        config["atom_positions"],
        k_bases[0]["gk_cart"],
        pseudopotential["mesh"]["r"],
        pseudopotential["mesh"]["rab"],
    )
    assert np.array_equal(actual[0], expected[0])
    assert np.array_equal(actual[1], expected[1])
    assert actual[0].shape[1] == _expected_rank(config, species)


@pytest.mark.parametrize("data", [si_input(), h_input()], ids=["si", "h"])
def test_single_species_setup_kb_data_is_bitwise_identical_to_the_kernels(data):
    """单物种：``_setup_kb_data`` 两策略逐 k 输出与直调对应 kernel ``array_equal``。"""
    config, species, pws, k_bases = _bag_and_k_bases(data)
    pseudopotential = species[0]
    positions = config["atom_positions"]
    volume = pws["volume"]
    arguments = (k_bases, species, config["species_index"], positions, volume)

    factorized = _setup_kb_data(
        *arguments, calc_kb=calc_kb_factorization,
        eigensolver=EigensolverStrategy.MATRIX_FREE,
    )
    dense = _setup_kb_data(
        *arguments, calc_kb=calc_kb_operator, eigensolver=EigensolverStrategy.DENSE
    )
    assert len(factorized) == len(dense) == len(k_bases)
    for basis, (projectors, coupling), operator in zip(k_bases, factorized, dense):
        reference = calc_kb_factorization(
            pseudopotential["nonlocal"]["beta"],
            pseudopotential["nonlocal"]["dij"],
            positions,
            basis["gk_cart"],
            pseudopotential["mesh"]["r"],
            pseudopotential["mesh"]["rab"],
        )
        assert np.array_equal(projectors, reference[0])
        assert np.array_equal(coupling, reference[1])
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


# ------------------------------------------------ ② 多物种 P 拼接 / C 块对角 / rank 锚点


def test_projectors_are_the_species_major_hstack_of_the_blocks(hsi_factorization):
    """``P == np.hstack([P_κ])``（物种-major，逐位）；dtype complex128、行数 == ng。"""
    fixture = hsi_factorization
    expected = np.hstack([projectors for projectors, _ in fixture["blocks"]])
    assert np.array_equal(fixture["P"], expected)
    assert fixture["P"].dtype == np.complex128
    assert fixture["P"].shape == (fixture["k_bases"][0]["ng"], fixture["offsets"][-1])


def test_coupling_is_the_species_block_diagonal(hsi_factorization, si_h_si_factorization):
    """``C == blockdiag([C_κ])``（逐位），且形状为 ``(R, R)`` float64。"""
    for fixture in (hsi_factorization, si_h_si_factorization):
        rank = fixture["P"].shape[1]
        assert fixture["C"].shape == (rank, rank)
        assert fixture["C"].dtype == np.float64
        assert np.array_equal(fixture["C"], fixture["explicit_C"])


def test_rank_anchor_counts_every_projector_channel_from_read_upf(hsi_factorization, si_h_si_factorization):
    """``R == Σ_κ natom_κ·Σ_i(2l_i+1)_κ``：H nproj=3 含**两个 l=0**（每原子 1+1+3 = 5 列）。

    锚点全部从 ``read_upf`` 实读（H ``l = [0, 0, 1]``、Si ``l = [0, 1]``），不写死列数：
    H+Si → 5 + 4 = 9；``[Si, H, Si]`` → 2·4 + 5 = 13。
    """
    h_pp, si_pp = hsi_factorization["species"]
    assert _projector_angular_momenta(h_pp) == [0, 0, 1]
    assert _projector_angular_momenta(si_pp) == [0, 1]
    assert _rank_per_atom(h_pp) == 5
    assert _rank_per_atom(si_pp) == 4

    assert hsi_factorization["P"].shape[1] == 9
    assert hsi_factorization["P"].shape[1] == _expected_rank(
        hsi_factorization["config"], hsi_factorization["species"]
    )
    assert si_h_si_factorization["P"].shape[1] == 13
    assert si_h_si_factorization["P"].shape[1] == _expected_rank(
        si_h_si_factorization["config"], si_h_si_factorization["species"]
    )


def test_cross_species_coupling_blocks_are_exactly_zero(hsi_factorization, si_h_si_factorization):
    """跨物种 C 块恒 0（``δ_ab`` 语义按物种扩展：异物种原子永不耦合）。"""
    for fixture in (hsi_factorization, si_h_si_factorization):
        coupling = fixture["C"]
        offsets = fixture["offsets"]
        for left in range(len(offsets) - 1):
            for right in range(len(offsets) - 1):
                if left == right:
                    continue
                block = coupling[
                    offsets[left]:offsets[left + 1], offsets[right]:offsets[right + 1]
                ]
                assert block.shape[0] > 0 and block.shape[1] > 0
                assert not np.any(block)


# --------------------------------------------------------- ③ hpsi_kb 跨物种块可加（块对角）


@pytest.mark.parametrize("fixture_name", ["hsi_factorization", "si_h_si_factorization"])
def test_hpsi_kb_is_additive_over_the_species_blocks(request, fixture_name):
    """``hpsi_kb(ψ, P, C, Ω) ≈ Σ_κ hpsi_kb(ψ, P_κ, C_κ, Ω)``（块对角 ⇒ 无跨物种耦合）。"""
    fixture = request.getfixturevalue(fixture_name)
    rng = np.random.default_rng(20261207)
    ng = fixture["k_bases"][0]["ng"]
    psi = rng.standard_normal(ng) + 1j * rng.standard_normal(ng)
    volume = fixture["pws"]["volume"]

    combined = hpsi_kb(psi, fixture["P"], fixture["C"], volume)
    per_species = sum(
        hpsi_kb(psi, projectors, coupling, volume)
        for projectors, coupling in fixture["blocks"]
    )
    assert np.max(np.abs(combined)) > TOL_MUTATION
    np.testing.assert_allclose(combined, per_species, rtol=0.0, atol=TOL_SUM)


# ------------------------------------- ④ 同 l 双投影子（H.LDA.UPF 的 nproj=3，决策7 强制）


def test_h_double_l0_projectors_keep_distinct_columns_and_dij_block(hsi_factorization):
    """H 块（前 5 列）：两个 l=0 投影子各占 1 列、l=1 占 3 列；``C`` 的 ``D_ij`` 块正确。"""
    fixture = hsi_factorization
    h_pp = fixture["species"][0]
    dij = h_pp["nonlocal"]["dij"]
    projectors = fixture["P"][:, :5]
    coupling = fixture["C"][:5, :5]

    # rank = 1+1+3 逐位钉死；两个 l=0 投影子没有并成一列（两列数值不同）。
    assert projectors.shape[1] == 5
    assert np.max(np.abs(projectors[:, 0] - projectors[:, 1])) > TOL_MUTATION
    # C 的 (l=0, m=0) 块 == D 的前 2×2（H 的 D_01 = 0，故只有两条对角）；l=1 三条对角 == D_22。
    assert np.array_equal(coupling[:2, :2], dij[:2, :2])
    assert np.array_equal(np.diag(coupling), [dij[0, 0], dij[1, 1], dij[2, 2], dij[2, 2], dij[2, 2]])
    assert np.count_nonzero(coupling) == 5
    # 稠密参考：P_H·C_H·P_H†/Ω 逐元素回到 calc_kb_operator（H 单物种、mask 后的位置）。
    rebuild = projectors @ coupling @ projectors.conj().T / fixture["pws"]["volume"]
    dense = calc_kb_operator(
        h_pp["nonlocal"]["beta"],
        h_pp["nonlocal"]["dij"],
        fixture["config"]["atom_positions"][:1],
        fixture["gk_cart"],
        h_pp["mesh"]["r"],
        h_pp["mesh"]["rab"],
        fixture["pws"]["volume"],
    )
    np.testing.assert_allclose(rebuild, dense, rtol=0.0, atol=TOL_SUM)


def test_h_column_order_is_l0_projectors_then_m_minus1_zero_plus1():
    """H 列序：两列 l=0 在前，l=1 的三列按 ``m = -1, 0, 1``（立方盒 → G 沿 z 可区分 m）。

    在 G ∥ z 的行上，实球谐 ``(y, z, x)`` 给出 ``m=-1``（y）与 ``m=+1``（x）恰好为 0、
    ``m=0``（z）非零——列序一旦错位（如 ``l=1`` 块提前或 m 顺序反），这条断言会抓到。
    """
    config, species, _, k_bases = _bag_and_k_bases(h_input())
    gk_cart = k_bases[0]["gk_cart"]
    projectors, _ = _kb_factorization_from_species(
        species, config["species_index"], config["atom_positions"], gk_cart,
        calc_kb_factorization,
    )
    along_z = np.where((gk_cart[:, 0] == 0.0) & (gk_cart[:, 1] == 0.0) & (gk_cart[:, 2] != 0.0))[0]
    assert along_z.size > 0
    row = along_z[np.argmax(np.abs(gk_cart[along_z, 2]))]

    assert np.abs(projectors[row, 0]) > TOL_MUTATION  # l=0 投影子 0
    assert np.abs(projectors[row, 1]) > TOL_MUTATION  # l=0 投影子 1
    assert abs(projectors[row, 2]) == 0.0  # l=1, m=-1 → y 分量为 0
    assert np.abs(projectors[row, 3]) > TOL_MUTATION  # l=1, m=0 → z 分量
    assert abs(projectors[row, 4]) == 0.0  # l=1, m=+1 → x 分量为 0


# --------------------------------------------- ⑤ _setup_kb_data：MATRIX_FREE / DENSE 边界


def test_setup_kb_data_matrixfree_assembles_per_species_per_k(hsi_factorization):
    """``MATRIX_FREE``：逐 k 返回逐物种拼接的 ``(P, C)``（== 对每个 k 的 helper 结果，逐位）。"""
    fixture = hsi_factorization
    k_bases = fixture["k_bases"]
    assembled = _setup_kb_data(
        k_bases,
        fixture["species"],
        fixture["config"]["species_index"],
        fixture["config"]["atom_positions"],
        fixture["pws"]["volume"],
        calc_kb_factorization,
        EigensolverStrategy.MATRIX_FREE,
    )
    assert len(assembled) == len(k_bases)
    for basis, (projectors, coupling) in zip(k_bases, assembled):
        expected = _kb_factorization_from_species(
            fixture["species"], fixture["config"]["species_index"],
            fixture["config"]["atom_positions"], basis["gk_cart"], calc_kb_factorization,
        )
        assert np.array_equal(projectors, expected[0])
        assert np.array_equal(coupling, expected[1])


def test_setup_kb_data_dense_assembles_per_species_after_ms07(hsi_factorization):
    """``DENSE`` 逐物种叠加（MS-07）：``Σ_κ calc_kb_operator(betas_κ, dij_κ, positions[mask_κ])``。

    逐位对照显式逐物种 kernel 调用——钉死"DENSE 路径按物种取自己的 betas/dij/mesh 与原子子集"，
    不再是 ``species[0]`` 套全原子（MS-06 的临时单物种边界）。
    """
    fixture = hsi_factorization
    volume = fixture["pws"]["volume"]
    operator = _setup_kb_data(
        fixture["k_bases"],
        fixture["species"],
        fixture["config"]["species_index"],
        fixture["config"]["atom_positions"],
        volume,
        calc_kb_operator,
        EigensolverStrategy.DENSE,
    )[0]
    index = fixture["config"]["species_index"]
    expected = sum(
        calc_kb_operator(
            pseudopotential["nonlocal"]["beta"],
            pseudopotential["nonlocal"]["dij"],
            fixture["config"]["atom_positions"][index == kappa],
            fixture["k_bases"][0]["gk_cart"],
            pseudopotential["mesh"]["r"],
            pseudopotential["mesh"]["rab"],
            volume,
        )
        for kappa, pseudopotential in enumerate(fixture["species"])
    )
    np.testing.assert_allclose(operator, expected, rtol=0.0, atol=TOL_SUM)


# ------------------------------------------------------- ⑥ l ≥ 2 硬拒（继承，不静默通过）


def test_l_ge_2_projectors_are_hard_rejected_through_the_helper_and_setup():
    """含 l=2 投影子的袋：helper 与 ``_setup_kb_data`` 都抛 ``NotImplementedError``（决策7）。

    首个门是径向 j_l（``calc_radial_bessel_transform``），实球谐 ``_real_spherical_harmonic``
    是第二道门——两处都硬拒 l ≥ 2，故错误一定在进入拼接前抛出。
    """
    config, species, pws, k_bases = _bag_and_k_bases(si_input())
    bag = copy.deepcopy(species)
    bag[0]["nonlocal"]["beta"][1]["angular_momentum"] = 2
    with pytest.raises(NotImplementedError, match="not implemented for l=2"):
        _kb_factorization_from_species(
            bag, config["species_index"], config["atom_positions"],
            k_bases[0]["gk_cart"], calc_kb_factorization,
        )
    with pytest.raises(NotImplementedError, match="not implemented for l=2"):
        _setup_kb_data(
            k_bases, bag, config["species_index"], config["atom_positions"],
            pws["volume"], calc_kb_factorization, EigensolverStrategy.MATRIX_FREE,
        )


# ------------------------------------- ⑦ 抗变异：错装配让 hpsi_kb 显著不同（> 1e-6）


def test_misassembled_factorizations_change_hpsi_kb(hsi_factorization):
    """跨物种块误填 / 列序错位 / rank 漏物种 / 块放错偏移，都让 ``hpsi_kb`` 显著不同。"""
    fixture = hsi_factorization
    projectors = fixture["P"]
    coupling = fixture["C"]
    offsets = fixture["offsets"]
    volume = fixture["pws"]["volume"]
    rng = np.random.default_rng(20261208)
    psi = rng.standard_normal(projectors.shape[0]) + 1j * rng.standard_normal(projectors.shape[0])
    reference = hpsi_kb(psi, projectors, coupling, volume)
    assert np.max(np.abs(reference)) > TOL_MUTATION

    filled = coupling.copy()
    filled[offsets[0]:offsets[1], offsets[1]:offsets[2]] = 0.1
    filled[offsets[1]:offsets[2], offsets[0]:offsets[1]] = 0.1
    permuted = np.arange(projectors.shape[1])
    permuted[[0, 1]] = permuted[[1, 0]]
    misplaced = np.zeros_like(coupling)
    stop = int(offsets[1])
    misplaced[stop - 1:stop - 1 + (offsets[2] - stop), stop - 1:stop - 1 + (offsets[2] - stop)] = (
        coupling[stop:offsets[2], stop:offsets[2]]
    )
    misplaced[:stop, :stop] = coupling[:stop, :stop]
    mutations = {
        "cross_species_block_filled": (projectors, filled),
        "column_order_swapped": (projectors[:, permuted], coupling),
        "species_dropped": (projectors[:, :stop], coupling[:stop, :stop]),
        "block_misplaced": (projectors, misplaced),
    }
    for label, (mutated_p, mutated_c) in mutations.items():
        difference = hpsi_kb(psi, mutated_p, mutated_c, volume) - reference
        assert np.max(np.abs(difference)) > TOL_MUTATION, label


# --------------------------------------------------------------- ⑧ 新/改函数 typing（RULES §4）


def test_new_and_modified_functions_are_fully_typed_and_named_within_budget():
    """``_kb_factorization_from_species`` / ``_setup_kb_data`` 形参 + 返回全注释；名字 ≤3 下划线。"""
    for function in (_kb_factorization_from_species, _setup_kb_data):
        signature = inspect.signature(function)
        assert signature.return_annotation is not inspect.Signature.empty, function.__name__
        for name, parameter in signature.parameters.items():
            assert parameter.annotation is not inspect.Parameter.empty, (function.__name__, name)
        assert function.__name__.lstrip("_").count("_") <= 3, function.__name__
