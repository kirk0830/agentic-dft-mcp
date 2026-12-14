"""通用 ⟨G|f⟩ 投影核（ADR-0052）验收：对 kb β̃ 路径逐列交叉 + 解析锚点 + 抗变异。

交叉验证用 kb.py 私有球谐 + bessel 径向变换显式重建 β̃·相位列（natom≥2 才暴露
相位/列序错误）；高斯锚点用 e^{−αr²}·r^l·y_lm(r̂) 的闭式 FT 独立验证一般 l。
"""

import inspect
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "python"))

from adm.io import read_upf  # noqa: E402
from adm.scf import (  # noqa: E402
    BOHR_PER_ANGSTROM,
    calc_gf_projection,
    calc_real_spherical_harmonic,
    calc_spherical_bessel,
)
from adm.scf.bessel import calc_radial_bessel_transform  # noqa: E402
from adm.scf.kb import _real_spherical_harmonic  # noqa: E402
from adm.scf.planewave import enumerate_planewaves  # noqa: E402

from .conftest import (  # noqa: E402
    H_CELL_ANGSTROM,
    H_CUTOFF_HARTREE,
    H_PP_PATH,
    PP_PATH,
    SI_CUTOFF_HARTREE,
    SI_LATTICE_ANGSTROM,
    diamond_cell,
)

TOL_CROSS = 1e-12
TOL_MUTATION = 1e-6


# ------------------------------------------------------------------ 夹具与独立参考


def _channels_from_pp(pseudopotential):
    """从 read_upf 输出构造通道（按 (l,ζ) 排序；ζ 为同 l 内从 0 起的编号）。"""
    zeta_counter = {}
    channels = []
    for beta in sorted(
        pseudopotential["nonlocal"]["beta"],
        key=lambda item: (int(item["angular_momentum"]), int(item["index"])),
    ):
        angular_momentum = int(beta["angular_momentum"])
        zeta_index = zeta_counter.get(angular_momentum, 0)
        zeta_counter[angular_momentum] = zeta_index + 1
        channels.append({
            "radial": np.asarray(beta["radial"], dtype=np.float64),
            "angular_momentum": angular_momentum,
            "zeta_index": zeta_index,
        })
    return channels


def _si_case():
    """Si 双原子：natom≥2 + s/p 通道（暴露相位与列序错误）。"""
    pseudopotential = read_upf(PP_PATH)
    cell = diamond_cell(SI_LATTICE_ANGSTROM) * BOHR_PER_ANGSTROM
    planewaves = enumerate_planewaves(cell, SI_CUTOFF_HARTREE)
    gk_cart = planewaves["g_cart"][planewaves["sphere_index"]]
    positions = np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]]) @ cell
    return pseudopotential, positions, gk_cart


def _h_case():
    """H 双原子：l=[0,0,1]（两个 s 通道，ζ 排序必须区分两列）。"""
    pseudopotential = read_upf(H_PP_PATH)
    cell = np.eye(3) * H_CELL_ANGSTROM * BOHR_PER_ANGSTROM
    planewaves = enumerate_planewaves(cell, H_CUTOFF_HARTREE)
    gk_cart = planewaves["g_cart"][planewaves["sphere_index"]]
    positions = np.array([[0.0, 0.0, 0.0], [0.3, 0.4, 0.5]]) @ cell
    return pseudopotential, positions, gk_cart


def _kb_reference(channels, positions, gk_cart, mesh_r, mesh_rab):
    """用 kb.py 私有球谐 + 离散 SBT 显式重建 β̃·e^{−iG·R_a}（列序 (l,ζ,m,atom)）。"""
    norms = np.linalg.norm(gk_cart, axis=1)
    unit_vectors = gk_cart / np.where(norms > 0.0, norms, 1.0)[:, None]
    atom_phases = [np.exp(-1j * (gk_cart @ position)) for position in positions]
    columns = []
    for channel in sorted(channels, key=lambda item: (item["angular_momentum"], item["zeta_index"])):
        angular_momentum = channel["angular_momentum"]
        radial = np.asarray(channel["radial"], dtype=np.float64)
        radial_fourier = calc_radial_bessel_transform(
            radial * mesh_r * mesh_rab, mesh_r, angular_momentum, norms
        )
        for magnetic in range(-angular_momentum, angular_momentum + 1):
            harmonic = _real_spherical_harmonic(angular_momentum, magnetic, unit_vectors)
            channel_values = 4.0 * np.pi * (-1j) ** angular_momentum * harmonic * radial_fourier
            if angular_momentum > 0:
                channel_values = np.where(norms > 0.0, channel_values, 0.0)
            for atom_phase in atom_phases:
                columns.append(channel_values * atom_phase)
    return np.column_stack(columns)


# ------------------------------------------------------------------ ① 对 kb β̃ 路径逐列交叉


@pytest.mark.parametrize("case", ["si", "h"], ids=["si", "h"])
def test_projection_matches_kb_beta_phase_path(case):
    """l≤1 逐列对 kb β̃ 路径 rtol≤1e-12；natom≥2（单原子暴露不了相位/列序错误）。"""
    pseudopotential, positions, gk_cart = _si_case() if case == "si" else _h_case()
    assert positions.shape[0] >= 2
    mesh = pseudopotential["mesh"]
    channels = _channels_from_pp(pseudopotential)
    actual = calc_gf_projection(
        channels, positions, gk_cart, mesh["r"], mesh["rab"]
    )
    expected = _kb_reference(
        channels, positions, gk_cart, mesh["r"], mesh["rab"]
    )
    assert actual.dtype == np.complex128
    assert actual.shape == expected.shape == (
        gk_cart.shape[0],
        sum(2 * c["angular_momentum"] + 1 for c in channels) * positions.shape[0],
    )
    np.testing.assert_allclose(actual, expected, rtol=TOL_CROSS, atol=1e-13)


# ------------------------------------------------------------------ ② G+k=0 与列序


def test_gk_zero_l_ge_1_columns_exact_zero_l0_finite():
    """G+k=0：l≥1 列精确为 0，l=0 列有限且逐原子同相（e^{−i·0·τ}=1）。"""
    mesh_r = np.linspace(0.1, 6.0, 200)
    mesh_rab = np.full_like(mesh_r, 0.01)
    radial = np.exp(-mesh_r**2)
    channels = [
        {"radial": radial, "angular_momentum": 0, "zeta_index": 0},
        {"radial": radial, "angular_momentum": 1, "zeta_index": 0},
    ]
    gk_cart = np.array([[0.0, 0.0, 0.0], [0.5, 0.2, 0.3]])
    positions = np.array([[0.0, 0.0, 0.0], [1.0, -2.0, 0.5]])
    result = calc_gf_projection(channels, positions, gk_cart, mesh_r, mesh_rab)
    # l=0：1 个 m × 2 原子 → 列 0,1；l=1：3 个 m × 2 原子 → 列 2..7
    assert result.shape == (2, 8)
    assert np.all(result[0, 2:8] == 0.0)
    assert np.all(np.isfinite(result[0, 0:2]))
    assert result[0, 0] == pytest.approx(result[0, 1])


# ------------------------------------------------------------------ ③ 高斯解析锚点（一般 l）


def _projection_variant(
    channels, positions, gk_cart, mesh_r, mesh_rab, *,
    wrong_phase_sign=False, missing_r=False, swap_cos_sin=False,
):
    """参考核的可控变体，仅供抗变异门制造"错误实现"对照（不改生产代码）。"""
    norms = np.linalg.norm(gk_cart, axis=1)
    unit_vectors = gk_cart / np.where(norms > 0.0, norms, 1.0)[:, None]
    atom_phases = [np.exp(-1j * (gk_cart @ position)) for position in positions]
    measure = np.ones_like(mesh_r) if missing_r else mesh_r
    columns = []
    for channel in sorted(channels, key=lambda item: (item["angular_momentum"], item["zeta_index"])):
        angular_momentum = channel["angular_momentum"]
        radial = np.asarray(channel["radial"], dtype=np.float64)
        radial_fourier = calc_radial_bessel_transform(
            radial * measure * mesh_rab, mesh_r, angular_momentum, norms
        )
        phase = 1j if wrong_phase_sign else -1j
        for magnetic in range(-angular_momentum, angular_momentum + 1):
            effective_m = -magnetic if swap_cos_sin else magnetic
            harmonic = calc_real_spherical_harmonic(
                angular_momentum, effective_m, unit_vectors
            )
            values = 4.0 * np.pi * phase**angular_momentum * harmonic * radial_fourier
            if angular_momentum > 0:
                values = np.where(norms > 0.0, values, 0.0)
            for atom_phase in atom_phases:
                columns.append(values * atom_phase)
    return np.column_stack(columns)


def test_gaussian_analytic_anchor_l0_to_l3():
    """f(r)=e^{−αr²}·r^l·y_lm(r̂) 闭式 FT，l=0..3 rtol≤1e-8（细网格收敛）。

    收敛实测（dr=0.02 / 0.01 / 0.005，rmax=12，α=1）：worst_rel≈8e-16 全程稳定，
    中点求积对光滑高斯指数收敛，故 dr=0.005 远超 rtol≤1e-8 的门槛。
    """
    alpha = 1.0
    tau = np.array([0.3, -0.2, 0.5])
    gk_cart = np.array([
        [0.7, 0.5, 0.6], [1.1, -0.3, 0.8], [0.2, 0.9, -0.4], [2.0, 0.1, 0.3],
    ])
    norms = np.linalg.norm(gk_cart, axis=1)
    unit_vectors = gk_cart / norms[:, None]
    phase = np.exp(-1j * (gk_cart @ tau))
    # 收敛过程实测（同一组 q/l/m）：dr=0.01→worst_rel 8.1e-16，dr=0.005→8.4e-16，
    # dr=0.002→1.4e-15，dr=0.001→6.5e-16；远优于 1e-8，故取 dr=0.005 即可。
    dr = 0.005
    mesh_r = np.arange(dr, 12.0, dr)
    mesh_rab = np.full_like(mesh_r, dr)
    for angular_momentum in range(0, 4):
        radial = np.exp(-alpha * mesh_r**2) * mesh_r ** (angular_momentum + 1)
        channels = [{
            "radial": radial, "angular_momentum": angular_momentum, "zeta_index": 0
        }]
        actual = calc_gf_projection(
            channels, tau.reshape(1, 3), gk_cart, mesh_r, mesh_rab
        )
        for magnetic in range(-angular_momentum, angular_momentum + 1):
            expected = (
                (-1j) ** angular_momentum
                * (np.pi / alpha) ** 1.5
                * (norms / (2.0 * alpha)) ** angular_momentum
                * np.exp(-norms**2 / (4.0 * alpha))
                * calc_real_spherical_harmonic(angular_momentum, magnetic, unit_vectors)
                * phase
            )
            np.testing.assert_allclose(
                actual[:, magnetic + angular_momentum], expected, rtol=1e-8, atol=1e-11
            )


# ------------------------------------------------------------------ ④ 抗变异门（≥4 变体被抓）


def test_mutations_are_caught():
    """i^l 替 (−i)^l / e^{+iGτ} / 漏一个 r / cos-sin 互换，各让结果显著不同。"""
    mesh_r = np.arange(0.05, 8.0, 0.01)
    mesh_rab = np.full_like(mesh_r, 0.01)
    channels = [
        {"radial": np.exp(-mesh_r**2) * mesh_r**2, "angular_momentum": 1, "zeta_index": 0},
        {"radial": np.exp(-mesh_r**2) * mesh_r**3, "angular_momentum": 2, "zeta_index": 0},
    ]
    positions = np.array([[0.3, -0.2, 0.5]])
    gk_cart = np.array([[0.7, 0.5, 0.6], [1.1, -0.3, 0.8], [0.2, 0.9, -0.4]])
    reference = calc_gf_projection(channels, positions, gk_cart, mesh_r, mesh_rab)
    assert np.max(np.abs(reference)) > TOL_MUTATION
    mutants = {
        "i_power_l": _projection_variant(
            channels, positions, gk_cart, mesh_r, mesh_rab, wrong_phase_sign=True
        ),
        "phase_plus": calc_gf_projection(
            channels, -positions, gk_cart, mesh_r, mesh_rab
        ),
        "missing_r": _projection_variant(
            channels, positions, gk_cart, mesh_r, mesh_rab, missing_r=True
        ),
        "cos_sin_swap": _projection_variant(
            channels, positions, gk_cart, mesh_r, mesh_rab, swap_cos_sin=True
        ),
    }
    for label, mutant in mutants.items():
        assert np.max(np.abs(mutant - reference)) > TOL_MUTATION, label


# ------------------------------------------------------------------ ⑤ 类型/命名纪律


def test_new_functions_fully_typed_and_named_within_budget():
    """新增函数形参 + 返回全注释；名字 ≤3 下划线（RULES §3/§4）。"""
    for function in (calc_gf_projection, calc_real_spherical_harmonic, calc_spherical_bessel):
        signature = inspect.signature(function)
        assert signature.return_annotation is not inspect.Signature.empty, function.__name__
        for name, parameter in signature.parameters.items():
            assert parameter.annotation is not inspect.Parameter.empty, (function.__name__, name)
        assert function.__name__.lstrip("_").count("_") <= 3, function.__name__


# ------------------------------------------------------------------ ⑥ C++ 核与 oracle 交叉（pybind）

def _cpp_projection(channels, positions, gk_cart, mesh_r, mesh_rab):
    """调 C++ 核（``adm._core.binding.calc_gf_projection``）；扩展未构建则 skip。

    通道须按 (l, ζ) 升序（C++ 核零分配、不重排乱序输入）；列序/公式与 oracle 逐列一致。
    """
    core = pytest.importorskip("adm._core")
    ordered = sorted(channels, key=lambda item: (item["angular_momentum"], item["zeta_index"]))
    return core.binding.calc_gf_projection(
        np.stack([np.asarray(item["radial"], dtype=np.float64) for item in ordered]),
        np.array([int(item["angular_momentum"]) for item in ordered], dtype=np.int32),
        np.array([int(item["zeta_index"]) for item in ordered], dtype=np.int32),
        np.ascontiguousarray(positions, dtype=np.float64),
        np.ascontiguousarray(gk_cart, dtype=np.float64),
        np.ascontiguousarray(mesh_r, dtype=np.float64),
        np.ascontiguousarray(mesh_rab, dtype=np.float64),
    )


@pytest.mark.parametrize("case", ["si", "h"], ids=["si", "h"])
def test_cpp_kernel_matches_python_oracle(case):
    """C++ 投影核（pybind 导出）对 Python oracle 逐列 rtol≤1e-12（Si/H，natom≥2）。"""
    pseudopotential, positions, gk_cart = _si_case() if case == "si" else _h_case()
    mesh = pseudopotential["mesh"]
    channels = _channels_from_pp(pseudopotential)
    expected = calc_gf_projection(channels, positions, gk_cart, mesh["r"], mesh["rab"])
    actual = _cpp_projection(channels, positions, gk_cart, mesh["r"], mesh["rab"])
    assert actual.dtype == np.complex128
    assert actual.shape == expected.shape
    np.testing.assert_allclose(actual, expected, rtol=TOL_CROSS, atol=1e-13)
