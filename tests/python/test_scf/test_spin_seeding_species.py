"""自旋播种的逐物种 Z 与逐物种磁矩网格（任务卡 backlog/MS-09，ADR-0033 决策8/A14，ADR-0032 决策1a）。

被测（**驱动层装配**，数值 kernel ``calc_rho_from_atomic`` / ``fft_g_to_grid`` 一字不改）：

- ``_setup._check_spin_seeding``：``|m_a| ≤ Z_κ(a)`` **逐原子**上限（同一袋里 H 的 1 与 Si 的 4
  各有自己的界），替代旧单物种标量 ``z_valence``。
- ``_setup._magnetization_factors_from_species``：``S_m_κ(G) = Σ_{a∈κ} e^{-iG·R_a}·ζ_a``，
  ``ζ_a = m_a/Z_κ(a)`` **逐原子**、按 ``species_index`` 的 mask 分组（镜像单物种 ``phases @ zeta``）。
- ``_setup._rho_grid_from_species``（MS-04，零改复用）：``ρ_mag(G) = Σ_κ calc_rho_from_atomic(F_κ, S_m_κ)``
  → 实空间，每物种自己的径向 ``F_κ = PP_RHOATOM_κ``。

期望值来源（独立外部钉死）：``G = 0`` 处 ``S_m_κ(0) = Σ_{a∈κ} ζ_a``，配逐物种径向
``∫4πr²ρ_κdr = z_κ`` 后 ``∫ρ_mag dr = Σ_a m_a``；``nspecies == 1`` 的逐位硬门对照旧单物种表达式
（``_magnetization_structure_factor`` / ``_rho_grid_from_structure_factor`` 仍被本模块的既有测试
直接消费，故保留为参照 oracle；全链路 ``run_scf`` vs HEAD 的逐位硬门在
:mod:`test_pp_species_bag` 的 ``h_spin`` 用例）。

运行（abk-py 环境）：
    micromamba run -n abk-py python -m pytest tests/python/test_scf/test_spin_seeding_species.py
"""

import inspect
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "python"))

from abk.io import read_upf  # noqa: E402  (须在 sys.path 修正后导入)
from abk.scf import (  # noqa: E402
    calc_rho_from_atomic,
    enumerate_planewaves,
    fft_g_to_grid,
    prepare_input,
)
from abk.scf.ewald import calc_ewald_energy  # noqa: E402
from abk.scf.run_scf._setup import (  # noqa: E402
    _check_spin_seeding,
    _magnetization_factors_from_species,
    _magnetization_structure_factor,
    _rho_grid_from_species,
    _rho_grid_from_structure_factor,
    _setup_ewald,
)

from .conftest import H_PP_PATH, PP_PATH, h_input, si_input  # noqa: E402
from .test_input_contract import hsi_input  # noqa: E402  (MS-01 的 H+Si 输入 helper)
from .test_kb_species_factorization import _si_h_si_data  # noqa: E402  ([Si,H,Si] 混合胞)

#: ``∫ρ_mag dr = Σ_a m_a`` 的容差：H.LDA.UPF 的 PP_RHOATOM 径向积分相对价电子数有 ~9.2e-7 漂移。
TOL_SEED_MOMENT = 1e-5
#: 抗变异断言的门：错误装配（统一标量分母 / 漏物种径向 / 错 mask / 错分母物种）必须远超此差。
TOL_VARIANT = 1e-6


def _assembly_case(data):
    """归一化输入 + PP 袋 + 平面波 + 逐原子价电荷 ``Z_κ(a)``（走 MS-05 的 Ewald 单一来源）。"""
    config = prepare_input(data)
    species = [read_upf(path) for path in config["pp_paths"]]
    pws = enumerate_planewaves(config["cell"], config["cutoff_hartree"])
    g_norm = np.linalg.norm(pws["g_cart"], axis=1)
    _, atom_charges = _setup_ewald(
        config, config["atom_positions"], species, config["species_index"], calc_ewald_energy
    )
    return config, species, pws, g_norm, atom_charges


def _z_per_species(species):
    return np.array([float(pp["header"]["z_valence"]) for pp in species], dtype=np.float64)


def _phases(g_cart, positions):
    return np.exp(-1j * (np.asarray(g_cart, dtype=np.float64) @ np.asarray(positions).T))


def _explicit_factors(g_cart, positions, moments, species, species_index):
    """显式逐物种 ``phases_κ @ (m_a/Z_κ(a))``（独立表达式，不复用被测 helper）。"""
    z_per_species = _z_per_species(species)
    factors = []
    for kappa in range(len(species)):
        mask = species_index == kappa
        zeta_kappa = np.asarray(moments)[mask] / z_per_species[kappa]
        factors.append(_phases(g_cart, positions[mask]) @ zeta_kappa)
    return factors


def _explicit_grid(g_norm, factors, species, volume, grid_shape):
    """显式 ``Σ_κ calc_rho_from_atomic(F_κ, S_m_κ)`` → 实空间（kernel 直调，不复用 helper）。"""
    rho_g = np.zeros(len(np.asarray(g_norm)), dtype=np.complex128)
    for factor, pseudopotential in zip(factors, species):
        rho_g += calc_rho_from_atomic(
            g_norm,
            factor,
            pseudopotential["mesh"]["r"],
            pseudopotential["mesh"]["rab"],
            pseudopotential["rhoatom"],
            volume,
        )
    return np.real(fft_g_to_grid(rho_g, grid_shape))


# ------------------------------------------------ ① nspecies == 1：与旧单物种表达式逐位一致


@pytest.mark.parametrize(
    "data",
    [
        si_input(nspin=2, initial_magnetization=[0.5, -0.5]),
        si_input(nspin=2, initial_magnetization=[1.0, 1.0]),
        si_input(nspin=2, initial_magnetization=[0.0, 0.0]),
        h_input(nspin=2, initial_magnetization=[1.0]),
    ],
    ids=["si-afm", "si-fm", "si-zero", "h-full"],
)
def test_nspecies1_seeding_is_bitwise_the_single_species_expressions(data):
    """单物种袋：``S_m_0`` 与 ``ρ_mag`` 逐位等于旧 ``_magnetization_structure_factor`` /
    ``_rho_grid_from_structure_factor``（``atom_charges`` 全等于标量 ``z_valence`` 的退化）。"""
    config, species, pws, g_norm, atom_charges = _assembly_case(data)
    pseudopotential = species[0]
    z_valence = float(pseudopotential["header"]["z_valence"])
    moments = config["initial_magnetization"]
    positions = config["atom_positions"]

    assert np.array_equal(atom_charges, np.full(len(config["symbols"]), z_valence))

    factors = _magnetization_factors_from_species(
        pws["g_cart"], positions, moments, atom_charges, config["species_index"]
    )
    reference = _magnetization_structure_factor(
        pws["g_cart"], positions, moments, z_valence
    )
    assert len(factors) == 1
    assert np.array_equal(factors[0], reference)

    grid = _rho_grid_from_species(
        g_norm, factors, species, pws["volume"], pws["grid_shape"]
    )
    grid_reference = _rho_grid_from_structure_factor(
        reference,
        pseudopotential["mesh"],
        pseudopotential,
        pws["volume"],
        pws["grid_shape"],
        g_norm,
    )
    assert np.array_equal(grid, grid_reference)


# ------------------------------------------------ ② 多物种：逐物种子集 + 逐原子 ζ + G=0 磁矩


def _hsi_case():
    """H+Si 异核：袋序 ``[H, Si]``、``species_index = [0, 1]``（H 的 Z=1、Si 的 Z=4）。"""
    data = hsi_input(pp_path=[str(H_PP_PATH), str(PP_PATH)])
    data.update(nspin=2, initial_magnetization=[0.8, 2.0])
    return data


def _si_h_si_case():
    """``[Si, H, Si]``：``species_index = [0, 1, 0]``（物种 0 有两个原子，mask 必须重复使用）。"""
    data = _si_h_si_data()
    data.update(nspin=2, initial_magnetization=[0.6, 0.4, 1.2])
    return data


@pytest.mark.parametrize("case", [_hsi_case, _si_h_si_case], ids=["h+si", "si+h+si"])
def test_multi_species_seeding_matches_the_explicit_per_species_assembly(case):
    """``S_m_κ list`` 与显式 ``phases_κ @ ζ_κ`` 一致；``ρ_mag`` 与显式 ``Σ_κ F_κ·S_m_κ`` 一致。"""
    config, species, pws, g_norm, atom_charges = _assembly_case(case())
    index = config["species_index"]
    moments = config["initial_magnetization"]
    positions = config["atom_positions"]
    z_per_species = _z_per_species(species)

    # atom_charges 是逐物种查表的单一来源（MS-05）：H 原子 1、Si 原子 4，非统一标量。
    assert np.array_equal(atom_charges, z_per_species[index])
    assert not np.all(atom_charges == atom_charges[0])

    factors = _magnetization_factors_from_species(
        pws["g_cart"], positions, moments, atom_charges, index
    )
    expected = _explicit_factors(pws["g_cart"], positions, moments, species, index)
    assert len(factors) == len(species)
    for kappa, (actual, anchor) in enumerate(zip(factors, expected)):
        assert np.array_equal(actual, anchor), kappa

    grid = _rho_grid_from_species(
        g_norm, factors, species, pws["volume"], pws["grid_shape"]
    )
    grid_anchor = _explicit_grid(
        g_norm, expected, species, pws["volume"], pws["grid_shape"]
    )
    assert np.array_equal(grid, grid_anchor)

    # 逐原子 ζ_a = m_a/Z_κ(a)：同一袋里不同物种用不同分母。
    zeta = moments / atom_charges
    for kappa in range(len(species)):
        mask = index == kappa
        assert np.all(zeta[mask] == moments[mask] / z_per_species[kappa]), kappa
    uniform_denominator = moments / z_per_species[-1]
    assert not np.allclose(zeta, uniform_denominator)

    # G = 0：S_m_κ(0) = Σ_{a∈κ} ζ_a，且 ∫ρ_mag dr = Σ_a m_a（逐物种 ζ_a·z_κ = m_a）。
    zero = int(np.argmin(g_norm))
    assert g_norm[zero] == 0.0
    for kappa, factor in enumerate(factors):
        mask = index == kappa
        assert factor[zero] == pytest.approx(np.sum(zeta[mask]), rel=0, abs=1e-15)
    cell_volume_per_point = pws["volume"] / float(np.prod(pws["grid_shape"]))
    assert np.sum(grid) * cell_volume_per_point == pytest.approx(
        np.sum(moments), abs=TOL_SEED_MOMENT
    )


# ------------------------------------------------ ③ 上限逐原子（同一袋不同界）


def test_seeding_upper_bound_is_per_atom_within_one_bag():
    """H+Si 同袋：H 的上限 1、Si 的上限 4——同一磁矩对不同原子给出不同判定。"""
    config, species, _, _, atom_charges = _assembly_case(_hsi_case())
    assert atom_charges.tolist() == [1.0, 4.0]

    _check_spin_seeding(2, np.array([1.0, 4.0]), atom_charges)  # 各自满极化：恰在上限
    _check_spin_seeding(2, np.array([0.5, 3.0]), atom_charges)
    # m = 1.5 对 H 越界（Z=1），尽管它远小于 Si 的 4。
    with pytest.raises(ValueError, match="Z_kappa"):
        _check_spin_seeding(2, np.array([1.5, 3.0]), atom_charges)
    # 同一数值对 Si 合法但 5.0 对 Si 越界（Z=4）。
    _check_spin_seeding(2, np.array([0.5, 1.5]), atom_charges)
    with pytest.raises(ValueError, match="Z_kappa"):
        _check_spin_seeding(2, np.array([0.5, 5.0]), atom_charges)
    # 形状不符（标量上限的旧形态）被拒，而不是静默广播。
    with pytest.raises(ValueError, match="atom_charges"):
        _check_spin_seeding(2, np.array([0.5, 1.5]), atom_charges[0])


# ------------------------------------------------ ④ 抗变异：错误装配必须显著改变磁矩网格


def test_wrong_denominator_or_radial_assembly_changes_the_magnetization_grid():
    """统一标量分母 / 错分母物种 / 漏物种径向 / 错 mask 都必须让 ``ρ_mag`` 偏离 > 1e-6。"""
    config, species, pws, g_norm, atom_charges = _assembly_case(_hsi_case())
    index = config["species_index"]
    moments = config["initial_magnetization"]
    positions = config["atom_positions"]
    g_cart = pws["g_cart"]
    volume, grid_shape = pws["volume"], pws["grid_shape"]
    z_per_species = _z_per_species(species)

    factors = _magnetization_factors_from_species(
        g_cart, positions, moments, atom_charges, index
    )
    canonical = _rho_grid_from_species(g_norm, factors, species, volume, grid_shape)

    def _deviation(grid):
        return float(np.max(np.abs(grid - canonical)))

    # (a) 统一标量分母（旧行为：H 原子也用 Si 的 Z=4）——单 S_m 全原子 + species[0] 径向。
    single = _phases(g_cart, positions) @ (moments / z_per_species[0])
    uniform = _rho_grid_from_structure_factor(
        single, species[0]["mesh"], species[0], volume, grid_shape, g_norm
    )
    assert _deviation(uniform) > TOL_VARIANT

    # (b) 错分母物种：H 用 Z=4、Si 用 Z=1。
    swapped = [
        _phases(g_cart, positions[index == kappa]) @ (moments[index == kappa] / z_per_species[1 - kappa])
        for kappa in range(len(species))
    ]
    assert _deviation(_rho_grid_from_species(g_norm, swapped, species, volume, grid_shape)) > TOL_VARIANT

    # (c) 漏物种径向：两物种都用 species[0] 的 F（S_m 仍正确求和）。
    merged = _phases(g_cart, positions) @ (moments / atom_charges)
    one_radial = _rho_grid_from_structure_factor(
        merged, species[0]["mesh"], species[0], volume, grid_shape, g_norm
    )
    assert _deviation(one_radial) > TOL_VARIANT

    # (d) 错 mask（把物种子集对调）：Si 的原子被当成 H、H 的原子被当成 Si。
    swapped_mask = [
        _phases(g_cart, positions[index == (1 - kappa)]) @ (moments[index == (1 - kappa)] / z_per_species[kappa])
        for kappa in range(len(species))
    ]
    assert _deviation(_rho_grid_from_species(g_norm, swapped_mask, species, volume, grid_shape)) > TOL_VARIANT


# ------------------------------------------------ ⑤ typing / 命名


def test_new_helpers_are_fully_typed_and_within_the_underscore_budget():
    """新/改 helper 的形参与返回全注释（PEP484）；``lstrip("_").count("_") <= 3``。"""
    for function in (_check_spin_seeding, _magnetization_factors_from_species):
        signature = inspect.signature(function)
        for parameter in signature.parameters.values():
            assert parameter.annotation is not inspect.Parameter.empty, parameter.name
        assert signature.return_annotation is not inspect.Signature.empty, function.__name__
        assert function.__name__.lstrip("_").count("_") <= 3, function.__name__
