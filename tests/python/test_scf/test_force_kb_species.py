"""KB 非局域力逐物种 scatter + 冻结场 E_nl 双契约有限差分（backlog/MS-08b，ADR-0033 决策3/6/9，A11）。

被测 = 组装层 :func:`adm.scf.forces.calc_forces` 的 KB 分项（``betas``/``dij``/``mesh`` 多态：
``dij`` 为 ``ndarray`` ⇒ 单物种（归一化为 list-of-1 + 覆盖全原子的一组）；``list``（长度
nspecies）⇒ 逐物种）与驱动装配
:func:`adm.scf.run_scf._forces._calc_hellmann_feynman_forces`（逐物种 ``betas/dij/mesh``）。
**KB 数值 kernel ``calc_force_nonlocal``（含 ``_calc_kb_channel_sides``）一字不改**：每物种喂
自己的投影子 + 自己的原子子集 ``positions[mask_κ]``，全局带（wfc/occupations/gk/kweights）
原样透传，``forces[mask_κ] += term_κ``（原子行相互独立，ADR-0033 决策3）。

核心硬门（北极星 FD 仲裁，ADR-0016）：多物种 KB 力 vs **独立参考** ``E_nl(R) = Σ_k w_k Σ_n
f_nk ⟨ψ_nk|V_NL(R)|ψ_nk⟩`` 的冻结场中心差分 ``−∂E_nl/∂R``，其中 ``V_NL`` 由 MS-07
:func:`adm.scf.run_scf._setup._kb_operator_from_species`（DENSE，逐物种 ``calc_kb_operator``
叠加）重建——独立于 KB 力内部的 Bessel/球谐重推路径，两条契约必须给同一物理量。

锚点体系（ADR-0033 决策9）：H+Si 异核 + ``[Si,H,Si]`` 混合胞，两个都把 H 沿 z 移出理想
0.25（理想金刚石/高对称位力为零，不能作 FD 锚），力非零。

``l ≥ 2`` 投影子继承 :mod:`adm.scf.kb` / :mod:`adm.scf.bessel` 的 ``NotImplementedError``
（**非** ``ValueError``；ADR-0033 决策7 的支持域 l ≤ 1），本文件明示这一口径。

``nspecies == 1`` 全链路 ``run_scf`` vs ``git show HEAD`` 的 17 键逐位门在
:mod:`test_pp_species_bag`（含力/密度/谱）；本文件另单独钉住力的逐位（nspin=1/2，复用其
``HEAD_RUN_SCF``）与 KB 分项在 ``ndarray``/``list`` 两形态下的 ``array_equal``。

运行（abk-py 环境）：
    micromamba run -n abk-py python -m pytest tests/python/test_scf/test_force_kb_species.py
"""

import copy
import inspect
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "python"))

from adm.scf import (  # noqa: E402
    BOHR_PER_ANGSTROM,
    HARTREE_TO_EV,
    calc_force_ewald,
    calc_force_local,
    calc_force_nlcc,
    calc_force_nonlocal,
    calc_forces,
    calc_kb_operator,
    run_scf,
)
from adm.scf.run_scf._forces import _calc_hellmann_feynman_forces  # noqa: E402
from adm.scf.run_scf._setup import _kb_operator_from_species  # noqa: E402

from .conftest import H_PP_PATH, PP_PATH, h_input, si_input  # noqa: E402
from .test_force_species_assembly import _force_call, _force_case  # noqa: E402
from .test_pp_species_bag import CASES, HEAD_RUN_SCF  # noqa: E402  (17 键逐位基线)

#: 组装 vs 显式 Σ_κ：同一 kernel、同一 mask，只差求和序/两次调用间的舍入。
TOL_SCATTER = 1e-12
#: 抗变异门：错装配让力差远超此值（Ha/Bohr）。
TOL_MUTATION = 1e-6
#: 冻结场 KB 力 vs 中心差分（eV/Å；任务卡 ~1e-5，实测余量见测试注释）。
TOL_FD_EV_PER_ANGSTROM = 1e-5
#: 中心差分步长（Bohr；任务卡 ~1e-4）。
FD_STEP_BOHR = 1e-4

#: 1 Hartree/Bohr = 27.2114 eV / (1/1.8897 Å) —— 力的 I/O 边界换算因子。
EV_PER_HARTREE_BOHR = HARTREE_TO_EV * BOHR_PER_ANGSTROM


def _hsi_data() -> dict:
    """H+Si 异核（袋序 ``[H, Si]``、``species_index = [0, 1]``）；Si 沿 z 位移破对称。"""
    return si_input(
        atoms={
            "symbols": ["H", "Si"],
            "positions": [[0.0, 0.0, 0.0], [0.25, 0.25, 0.29]],
            "fractional": True,
        },
        pp_path=[str(H_PP_PATH), str(PP_PATH)],
    )


def _si_h_si_data() -> dict:
    """混合胞 ``[Si, H, Si]``：袋序 ``[Si, H]``、``species_index = [0, 1, 0]``（H 位移破对称）。"""
    return si_input(
        atoms={
            "symbols": ["Si", "H", "Si"],
            "positions": [[0.0, 0.0, 0.0], [0.25, 0.25, 0.29], [0.5, 0.5, 0.5]],
            "fractional": True,
        },
        pp_path={"H": str(H_PP_PATH), "Si": str(PP_PATH)},
    )


def _kb_case(data: dict) -> dict:
    """``_force_case`` 的完整力输入 + 逐物种 KB 输入（每物种自己的 ``betas/dij/mesh``）。

    KB 带按行归一化（每带 ``Σ_G|ψ|² = 1``，与 :mod:`test_forces` 的冻结场约定一致）：
    力对 ψ 是二次型，归一化只把量级拉到 ~eV/Å，FD 门才有可读的绝对容差。
    """
    case = _force_case(data)
    parameters = case["species"]
    case["kb_betas"] = [pseudopotential["nonlocal"]["beta"] for pseudopotential in parameters]
    case["kb_dij"] = [pseudopotential["nonlocal"]["dij"] for pseudopotential in parameters]
    case["kb_mesh_r"] = [pseudopotential["mesh"]["r"] for pseudopotential in parameters]
    case["kb_mesh_rab"] = [pseudopotential["mesh"]["rab"] for pseudopotential in parameters]
    case["wfc_bands"] = [
        bands / np.linalg.norm(bands, axis=1, keepdims=True) for bands in case["wfc_bands"]
    ]
    return case


def _kb_call(case: dict, *, betas: list | None = None, dij: list | None = None,
             mesh_r: list | None = None, mesh_rab: list | None = None,
             index: np.ndarray | None = None) -> np.ndarray:
    """``calc_forces``（KB 走逐物种 ``list`` 路径）+ 可选覆盖（``None`` = 用 case 原值）。"""
    return calc_forces(
        case["cell"], case["positions"], case["volume"], case["g_cart"], case["grid_shape"],
        case["rho_val_grid"], case["vxc_grid"], case["vloc"], case["core"],
        case["kb_betas"] if betas is None else betas,
        case["kb_dij"] if dij is None else dij,
        case["kb_mesh_r"] if mesh_r is None else mesh_r,
        case["kb_mesh_rab"] if mesh_rab is None else mesh_rab,
        case["wfc_bands"], case["occupations"], case["gk_cart"], case["kweights"],
        case["charges"], case["cutoff_rho_hartree"],
        species_index=case["species_index"] if index is None else index,
    )


def _kb_term(case: dict, *, betas: list | None = None, dij: list | None = None,
             mesh_r: list | None = None, mesh_rab: list | None = None,
             index: np.ndarray | None = None) -> np.ndarray:
    """生产路径的 KB 分项：全量 − (``dij ≡ 0`` 即 KB 归零) 那次调用。

    local/NLCC/Ewald 两次调用的输入逐位相同，相减只剩 KB 项（差 ~1e-16 Ha/Bohr 的舍入）。
    """
    effective = case["kb_dij"] if dij is None else dij
    zero = [np.zeros_like(block) for block in effective]
    with_kb = _kb_call(
        case, betas=betas, dij=effective, mesh_r=mesh_r, mesh_rab=mesh_rab, index=index
    )
    without_kb = _kb_call(
        case, betas=betas, dij=zero, mesh_r=mesh_r, mesh_rab=mesh_rab, index=index
    )
    return with_kb - without_kb


def _kb_scatter(case: dict, index: np.ndarray) -> np.ndarray:
    """显式 ``Σ_κ calc_force_nonlocal(betas_κ, dij_κ, positions[mask_κ], mesh_κ, …, 全局带)`` scatter。"""
    positions = case["positions"]
    forces = np.zeros_like(positions)
    for kappa in range(len(case["kb_betas"])):
        mask = index == kappa
        forces[mask] += calc_force_nonlocal(
            case["kb_betas"][kappa], case["kb_dij"][kappa], positions[mask],
            case["kb_mesh_r"][kappa], case["kb_mesh_rab"][kappa], case["volume"],
            case["wfc_bands"], case["occupations"], case["gk_cart"], case["kweights"],
        )
    return forces


def _explicit_forces(case: dict, index: np.ndarray | None = None) -> np.ndarray:
    """显式逐物种 Σ_κ（local/NLCC/KB scatter）+ 一次 Ewald，独立于被测组装。"""
    selected = case["species_index"] if index is None else index
    positions = case["positions"]
    forces = np.zeros_like(positions)
    for kappa in range(len(case["species"])):
        mask = selected == kappa
        forces[mask] += calc_force_local(
            positions[mask], case["g_cart"], case["density_g"], case["vloc"][kappa], case["volume"]
        )
        if case["core"][kappa] is not None:
            forces[mask] += calc_force_nlcc(
                positions[mask], case["g_cart"], case["vxc_g"], case["core"][kappa], case["volume"]
            )
    forces += _kb_scatter(case, selected)
    forces += calc_force_ewald(case["cell"], positions, case["charges"], case["cutoff_rho_hartree"])
    return forces


def _kb_energy(case: dict, positions: np.ndarray, index: np.ndarray | None = None) -> float:
    """``E_nl(R) = Σ_k w_k Σ_n f_nk ⟨ψ_nk|Σ_κ operator_κ(R)|ψ_nk⟩``（MS-07 DENSE 独立参考）。"""
    selected = case["species_index"] if index is None else index
    total = 0.0
    for ik, vectors in enumerate(case["gk_cart"]):
        operator = _kb_operator_from_species(
            case["species"], selected, positions, vectors, case["volume"], calc_kb_operator
        )
        bands = case["wfc_bands"][ik]
        occupations = case["occupations"][ik]
        total += case["kweights"][ik] * float(
            np.real(np.einsum("i,ij,jk,ik->", occupations, bands.conj(), operator, bands))
        )
    return total


def _central_difference(energy_of_positions: Callable[[np.ndarray], float],
                        positions: np.ndarray, atom: int, axis: int, step: float) -> float:
    """``−(E₊ − E₋)/(2h)``（Hartree/Bohr）。"""
    plus = positions.copy()
    plus[atom, axis] += step
    minus = positions.copy()
    minus[atom, axis] -= step
    return -(energy_of_positions(plus) - energy_of_positions(minus)) / (2.0 * step)


@pytest.fixture(scope="module")
def hsi_kb() -> dict:
    return _kb_case(_hsi_data())


@pytest.fixture(scope="module")
def si_h_si_kb() -> dict:
    return _kb_case(_si_h_si_data())


# ------------------------------------------------ ① nspecies == 1 逐位退化（array_equal 硬门）


@pytest.mark.parametrize("data", [si_input(), h_input()], ids=["si", "h"])
def test_single_species_kb_path_is_bitwise_identical_to_the_ndarray_path(data):
    """单物种：``list`` 长度 1 + 全真 mask 与 ``ndarray`` 单物种路径 ``array_equal``（决策3）。"""
    case = _kb_case(data)
    assert np.array_equal(case["species_index"], np.zeros(len(case["positions"]), dtype=np.int64))
    assert len(case["kb_dij"]) == 1
    today = _force_call(case)  # MS-08a helper：betas/dij/mesh 喂单物种形态
    expanded = _kb_call(case)  # 逐物种 list（长度 1），positions[mask] 为等值拷贝
    assert np.max(np.abs(today)) > TOL_MUTATION
    assert np.array_equal(expanded, today)


@pytest.mark.slow
@pytest.mark.parametrize("name", ["si", "h_spin"])
def test_full_chain_forces_are_bitwise_identical_to_head(name):
    """nspecies==1 全链路力 vs HEAD 逐位（nspin=1 Si / nspin=2 H 自旋力；17 键门在同包）。"""
    case = CASES[name]
    kwargs = {"max_iter": case["max_iter"]}
    if "smearing_sigma" in case:
        kwargs["smearing_sigma"] = case["smearing_sigma"]
    actual = run_scf(case["data"], **kwargs)
    expected = HEAD_RUN_SCF(case["data"], **kwargs)
    assert actual["converged"] is True
    assert np.array_equal(actual["forces"], expected["forces"])


# ------------------------------ ② 多物种 KB scatter == 显式 Σ_κ kernel（~1e-12，隔离 KB 项）


@pytest.mark.parametrize("fixture_name", ["hsi_kb", "si_h_si_kb"])
def test_multi_species_forces_match_the_explicit_per_species_assembly(request, fixture_name):
    """合力 == 显式 Σ_κ（local/NLCC/KB scatter + 一次 Ewald），组装与参考互不依赖。"""
    case = request.getfixturevalue(fixture_name)
    actual = _kb_call(case)
    expected = _explicit_forces(case)
    assert np.max(np.abs(expected)) > TOL_MUTATION
    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=TOL_SCATTER)


@pytest.mark.parametrize("fixture_name", ["hsi_kb", "si_h_si_kb"])
def test_multi_species_kb_term_matches_the_explicit_scatter(request, fixture_name):
    """KB 分项 == 显式 ``Σ_κ calc_force_nonlocal(…, positions[mask_κ], …, 全局带)`` scatter。"""
    case = request.getfixturevalue(fixture_name)
    actual = _kb_term(case)
    expected = _kb_scatter(case, case["species_index"])
    assert np.max(np.abs(expected)) > TOL_MUTATION
    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=TOL_SCATTER)


# ------------------ ③ FD 双契约硬门（核心）：KB 力 vs 冻结场 E_nl（MS-07 DENSE 重建）中心差分


@pytest.mark.parametrize("fixture_name", ["hsi_kb", "si_h_si_kb"])
def test_multi_species_kb_force_matches_the_frozen_field_finite_difference(request, fixture_name):
    """``F^KB = −∂E_nl/∂R``（冻结 ψ；E_nl 由 DENSE 逐物种算符独立重建）。

    h = 1e-4 Bohr，容差 1e-5 eV/Å；实测差见本次交付说明（余量 ≥ 2 个量级）。
    """
    case = request.getfixturevalue(fixture_name)
    positions = case["positions"]
    analytic = _kb_term(case) * EV_PER_HARTREE_BOHR
    assert np.max(np.abs(analytic)) > 1e-2  # 位移构型：KB 力非零，FD 门才有意义
    for atom in range(positions.shape[0]):
        for axis in range(3):
            fd = _central_difference(
                lambda pos: _kb_energy(case, pos), positions, atom, axis, FD_STEP_BOHR
            )
            np.testing.assert_allclose(
                analytic[atom, axis], fd * EV_PER_HARTREE_BOHR, rtol=0.0,
                atol=TOL_FD_EV_PER_ANGSTROM,
                err_msg=f"KB force mismatch at atom {atom} axis {axis} ({fixture_name})",
            )


def test_finite_difference_reference_detects_a_misassembled_species_mask(hsi_kb):
    """FD 参考错装配（物种 mask 互换：Si 位置套 H 投影子、反之）→ 与生产 KB 力差远超容差。"""
    case = hsi_kb
    positions = case["positions"]
    analytic = _kb_term(case) * EV_PER_HARTREE_BOHR
    wrong_index = 1 - case["species_index"]
    deviations = [
        abs(analytic[atom, axis] - _central_difference(
            lambda pos: _kb_energy(case, pos, wrong_index), positions, atom, axis, FD_STEP_BOHR
        ) * EV_PER_HARTREE_BOHR)
        for atom in range(positions.shape[0]) for axis in range(3)
    ]
    assert max(deviations) > 1e3 * TOL_FD_EV_PER_ANGSTROM


# --------------------------------------- ④ 抗变异：错装配 → 力显著不同（> 1e-6 Ha/Bohr）


def test_legacy_single_species_kb_and_swapped_species_blocks_change_the_forces(hsi_kb):
    """``species[0]`` KB 套全原子（MS-08b 前的旧行为）/ 物种块互换 → 力显著不同。"""
    case = hsi_kb
    reference = _kb_call(case)
    legacy = _force_call(case)  # species[0]（Si）的 betas/dij/mesh 喂全部原子
    assert np.max(np.abs(legacy - reference)) > TOL_MUTATION
    swapped = _kb_call(
        case,
        betas=[case["kb_betas"][1], case["kb_betas"][0]],
        dij=[case["kb_dij"][1], case["kb_dij"][0]],
        mesh_r=[case["kb_mesh_r"][1], case["kb_mesh_r"][0]],
        mesh_rab=[case["kb_mesh_rab"][1], case["kb_mesh_rab"][0]],
    )
    assert np.max(np.abs(swapped - reference)) > TOL_MUTATION


def test_kb_scatter_rows_misplaced_change_the_kb_term(hsi_kb):
    """KB scatter 行错位（``species_index`` 翻转）：KB 分项被散到错的原子行 → 显著不同。"""
    case = hsi_kb
    misplaced = _kb_term(case, index=1 - case["species_index"])
    assert np.max(np.abs(misplaced - _kb_term(case))) > TOL_MUTATION


@pytest.mark.parametrize("fixture_name", ["hsi_kb", "si_h_si_kb"])
def test_kb_species_loop_does_not_amplify_the_ewald_term(request, fixture_name):
    """KB 逐物种循环外的非 KB 余项（local+NLCC+Ewald）不被 ``nspecies`` 放大（决策9）。"""
    case = request.getfixturevalue(fixture_name)
    index = case["species_index"]
    remainder = _kb_call(case, dij=[np.zeros_like(block) for block in case["kb_dij"]])
    explicit = _explicit_forces(case) - _kb_scatter(case, index)
    ewald = calc_force_ewald(
        case["cell"], case["positions"], case["charges"], case["cutoff_rho_hartree"]
    )
    assert np.max(np.abs(ewald)) > TOL_MUTATION
    np.testing.assert_allclose(remainder, explicit, rtol=0.0, atol=TOL_SCATTER)
    # 若循环内又多调了一次 Ewald，余项会比正确值多出整份 ewald。
    assert np.max(np.abs(remainder - (explicit + ewald))) > TOL_MUTATION


# ------------------------------------------- ⑤ l ≥ 2 继承硬拒（NotImplementedError，非 ValueError）


def test_per_species_kb_inputs_without_species_index_are_rejected(hsi_kb):
    """逐物种 KB ``list`` 必需 ``species_index``（不能静默套全原子）；form factor 用单物种形态隔离。"""
    case = hsi_kb
    with pytest.raises(ValueError, match="species_index is required"):
        calc_forces(
            case["cell"], case["positions"], case["volume"], case["g_cart"], case["grid_shape"],
            case["rho_val_grid"], None, case["vloc"][0], None,
            case["kb_betas"], case["kb_dij"], case["kb_mesh_r"], case["kb_mesh_rab"],
            case["wfc_bands"], case["occupations"], case["gk_cart"], case["kweights"],
            case["charges"], case["cutoff_rho_hartree"],
        )


def test_l_ge_2_projectors_are_rejected_by_the_inherited_not_implemented_error(hsi_kb):
    """含 l=2 投影子的物种：KB 力继承 kernel（Bessel/球谐）的 ``NotImplementedError``。"""
    case = hsi_kb
    mutated = copy.deepcopy(case["kb_betas"])
    mutated[1][0]["angular_momentum"] = 2  # Si 的 s 投影子改成 d（支持域 l ≤ 1，ADR-0033 决策7）
    with pytest.raises(NotImplementedError, match="not implemented for l=2"):
        _kb_call(case, betas=mutated)


# ---------------------------------------------------- ⑥ typing / 命名（RULES §3/§4）


@pytest.mark.parametrize(
    "function",
    [_hsi_data, _si_h_si_data, _kb_case, _kb_call, _kb_term, _kb_scatter,
     _explicit_forces, _kb_energy, _central_difference],
)
def test_helpers_are_fully_typed_and_named_within_budget(function):
    signature = inspect.signature(function)
    assert signature.return_annotation is not inspect.Signature.empty, function.__name__
    for name, parameter in signature.parameters.items():
        assert parameter.annotation is not inspect.Parameter.empty, (function.__name__, name)
    assert function.__name__.lstrip("_").count("_") <= 3, function.__name__


@pytest.mark.parametrize("function", [calc_forces, _calc_hellmann_feynman_forces])
def test_changed_functions_are_fully_typed_and_named_within_budget(function):
    signature = inspect.signature(function)
    assert signature.return_annotation is not inspect.Signature.empty, function.__name__
    for name, parameter in signature.parameters.items():
        assert parameter.annotation is not inspect.Parameter.empty, (function.__name__, name)
    assert function.__name__.lstrip("_").count("_") <= 3, function.__name__
