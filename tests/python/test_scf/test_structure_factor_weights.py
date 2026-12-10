"""加权结构因子加法重载（任务卡 backlog/MS-02，ADR-0033 决策4）。

``calc_structure_factor(g_cart, atom_positions, weights=None)``：
``None`` ⇒ 单位权重（必须与 HEAD 版逐位相同）；``(natom,)`` ⇒ ``Σ_a w_a e^{−iG·R_a}``。

对照基线是 ``git show HEAD:python/adm/scf/potential.py`` 的原函数（本卡前的实现）——
``None`` 分支的求和式与求和序是既有契约，用 ``array_equal``（逐位）而非容差。
"""

import subprocess
from pathlib import Path

import numpy as np
import pytest

from adm.scf import BOHR_PER_ANGSTROM, calc_structure_factor, enumerate_planewaves

from .conftest import (
    H_CELL_ANGSTROM,
    SI_CUTOFF_HARTREE,
    SI_LATTICE_ANGSTROM,
    diamond_cell,
)

REPO_ROOT = Path(__file__).resolve().parents[3]


def _head_calc_structure_factor():
    """加载 HEAD 版 ``potential.py`` 的 ``calc_structure_factor``（逐位回归基线）。"""
    source = subprocess.run(
        ["git", "show", "HEAD:python/adm/scf/potential.py"],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    # 相对导入（from . import libxc）按 __package__ 解析；__name__ 只用于区分。
    namespace = {"__name__": "adm.scf._head_potential", "__package__": "adm.scf"}
    exec(compile(source, "HEAD:python/adm/scf/potential.py", "exec"), namespace)
    return namespace["calc_structure_factor"]


HEAD_CALC_STRUCTURE_FACTOR = _head_calc_structure_factor()


def _si_case():
    """Si 金刚石两原子（真实体系，Bohr）。"""
    cell = diamond_cell(SI_LATTICE_ANGSTROM) * BOHR_PER_ANGSTROM
    positions = np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]]) @ cell
    return enumerate_planewaves(cell, SI_CUTOFF_HARTREE)["g_cart"], positions


def _h_case():
    """单 H 原子（非对称一般位置，Bohr）。"""
    cell = H_CELL_ANGSTROM * np.eye(3) * BOHR_PER_ANGSTROM
    positions = np.array([[0.13, -0.27, 0.41]]) @ cell
    return enumerate_planewaves(cell, 6.0)["g_cart"], positions


def _random_case():
    """随机多原子 + 随机 G（首行含 G = 0）。"""
    rng = np.random.default_rng(20261206)
    positions = rng.uniform(-4.0, 4.0, (5, 3))
    g_cart = rng.uniform(-2.5, 2.5, (40, 3))
    g_cart[0] = 0.0
    return g_cart, positions


CASES = {"si": _si_case(), "h": _h_case(), "random": _random_case()}


@pytest.mark.parametrize("name", ["si", "h", "random"])
def test_none_is_bitwise_identical_to_head(name):
    """``weights=None`` 与 HEAD 版逐位相同（求和式/求和序不变）。"""
    g_cart, positions = CASES[name]
    assert np.array_equal(
        calc_structure_factor(g_cart, positions),
        HEAD_CALC_STRUCTURE_FACTOR(g_cart, positions),
    )


@pytest.mark.parametrize("name", ["si", "h", "random"])
def test_unit_weights_are_bitwise_identical_to_none(name):
    """全 1 权重走加权分支也应逐位等于单位权重（乘 1.0 是精确运算）。"""
    g_cart, positions = CASES[name]
    weights = np.ones(positions.shape[0])
    assert np.array_equal(
        calc_structure_factor(g_cart, positions, weights),
        calc_structure_factor(g_cart, positions),
    )


def test_weights_match_explicit_weighted_sum():
    """随机实权重 vs numpy 显式加权和。"""
    g_cart, positions = CASES["random"]
    rng = np.random.default_rng(4242)
    weights = rng.uniform(-2.0, 2.0, positions.shape[0])
    expect = (np.exp(-1j * (g_cart @ positions.T)) * weights).sum(axis=1)
    actual = calc_structure_factor(g_cart, positions, weights)
    assert np.allclose(actual, expect, rtol=0.0, atol=1e-13)


def test_weights_accepts_integer_list():
    """整型 list 按 float64 读入；[1, 1] 等于单位权重。"""
    g_cart, positions = CASES["si"]
    assert np.array_equal(
        calc_structure_factor(g_cart, positions, [1, 1]),
        calc_structure_factor(g_cart, positions),
    )


def test_per_species_mask_sums_to_unit_weight():
    """per-species mask：H+Si2，S_H + S_Si == S_unit（求和序不同，用容差）。"""
    si_g_cart, si_positions = CASES["si"]
    _, h_positions = CASES["h"]
    positions = np.vstack([h_positions, si_positions])
    h_mask = np.array([1.0, 0.0, 0.0])
    si_mask = np.array([0.0, 1.0, 1.0])

    s_h = calc_structure_factor(si_g_cart, positions, h_mask)
    s_si = calc_structure_factor(si_g_cart, positions, si_mask)
    s_unit = calc_structure_factor(si_g_cart, positions)
    assert np.allclose(s_h + s_si, s_unit, rtol=0.0, atol=1e-13)
    # mask 语义 = 只对该物种子集的原子求和（单位权重）。
    assert np.allclose(s_h, calc_structure_factor(si_g_cart, positions[:1]), rtol=0.0, atol=1e-13)
    assert np.allclose(s_si, calc_structure_factor(si_g_cart, positions[1:]), rtol=0.0, atol=1e-13)


def test_zero_g_equals_weight_sum():
    """G = 0 ⇒ Σ_a w_a（实数，虚部 0），与权重和逐位级一致。"""
    _, positions = CASES["random"]
    weights = np.array([1.0, -0.5, 2.5, 0.0, 3.25])
    g_cart = np.zeros((2, 3))
    g_cart[1] = [0.5, -0.25, 0.75]
    factor = calc_structure_factor(g_cart, positions, weights)
    assert factor[0].imag == 0.0
    assert factor[0].real == pytest.approx(float(np.sum(weights)), abs=1e-15)


@pytest.mark.parametrize("bad", ["wrong_length", "column", "scalar", "nan", "inf"])
def test_invalid_weights_raise_value_error(bad):
    """权重形状必须是 (natom,) 且有限；其余在边界处 ValueError（ADR-0027 禁则4）。"""
    g_cart, positions = CASES["random"]
    natom = positions.shape[0]
    values = {
        "wrong_length": np.ones(natom + 1),
        "column": np.ones((natom, 1)),
        "scalar": 1.0,
        "nan": np.full(natom, np.nan),
        "inf": np.full(natom, np.inf),
    }
    with pytest.raises(ValueError):
        calc_structure_factor(g_cart, positions, values[bad])


def test_conjugate_symmetry_and_unit_weight_bound():
    """实权重：S_w(G) = conj(S_w(−G))；且 |S_unit(G)| ≤ natom。"""
    g_cart, positions = CASES["random"]
    rng = np.random.default_rng(7)
    weights = rng.uniform(0.0, 2.0, positions.shape[0])
    s_plus = calc_structure_factor(g_cart, positions, weights)
    s_minus = calc_structure_factor(-g_cart, positions, weights)
    assert np.allclose(s_plus, np.conj(s_minus), rtol=0.0, atol=1e-13)

    unit = calc_structure_factor(g_cart, positions)
    assert np.all(np.abs(unit) <= positions.shape[0] * (1.0 + 1e-14))
