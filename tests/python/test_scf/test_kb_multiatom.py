"""KB 多原子回归护栏：秩 = 通道数、远距原子谱复制、平移不变，附原子赝密度归一。

原 ``test_scf.py`` "KB 多原子回归护栏" 节的纯搬移（``test_calc_rho_from_atomic_normalization``
随节保留：共享同一多原子 Si 几何与夹具，按职责边界不另立模块）。共享夹具/常量见
包级 :mod:`conftest`，断言 / 容差一字未改。
"""

import numpy as np
import pytest

from adm.scf import (
    calc_kb_operator,
    calc_rho_from_atomic,
    calc_structure_factor,
    fft_g_to_grid,
)

from .conftest import (
    BOHR_PER_ANGSTROM,
    SI_CUTOFF_HARTREE,
    SI_LATTICE_ANGSTROM,
    diamond_cell,
    enumerate_planewaves,
)


# ------------------------------------------------------------------- KB 多原子回归护栏
#
# wave-2/12：多原子 KB 必须按 ``S(G−G') = Σ_a e^{-i(G−G')·R_a}`` 组装（逐原子相位），
# 而不是 ``S(G)S*(G')``。单原子（R = 0）两式恒等（既有 ``origin = np.zeros((1, 3))`` 的
# 测试因此全绿），下面四条用 ``natom ≥ 2`` 把 bug 钉死。


def _kb_nonzero_spectrum(operator, relative=1e-8):
    """非零本征值（升序）：KB 算符的秩 = natom × Σ_l(2l+1)。"""
    values = np.linalg.eigvalsh(operator)
    return values[np.abs(values) > relative * np.abs(values).max()]


def test_calc_kb_operator_multiatom_rank_equals_channel_count(
    si_pseudopotential, si_planewaves
):
    """秩 = ``natom × Σ_l (2l+1)``（Si 双原子 → 8）：``S(G)S*(G')`` 会塌缩成每通道秩 1。

    单原子 = 4（1 个 s + 3 个 p），双原子 = 8。秩塌缩的实现给 4：跨原子干涉项只留下
    对称组合，反对称组合的 KB 排斥整块缺失（也就是 wave-2/09 那个深芯样态的来源）。
    """
    mesh = si_pseudopotential["mesh"]
    betas = si_pseudopotential["nonlocal"]["beta"]
    dij = si_pseudopotential["nonlocal"]["dij"]
    g_cart = si_planewaves["g_cart"][si_planewaves["sphere_index"]]
    volume = si_planewaves["volume"]
    channels_per_atom = sum(2 * int(beta["angular_momentum"]) + 1 for beta in betas)

    def spectrum(positions):
        return _kb_nonzero_spectrum(
            calc_kb_operator(betas, dij, positions, g_cart, mesh["r"], mesh["rab"], volume)
        )

    single = spectrum(np.zeros((1, 3)))
    assert single.size == channels_per_atom == 4

    positions = np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]]) @ si_planewaves["cell"]
    double = spectrum(positions)
    assert double.size == 2 * channels_per_atom == 8
    # 总量级不变（trace 守恒到 ~1%）：错的不是强度，而是秩/分布
    assert double.sum() == pytest.approx(2.0 * single.sum(), rel=2e-2)


@pytest.fixture(scope="module")
def double_box_planewaves():
    """2× 盒（体积 ×8）的平面波球：让两个原子真正可以相距很远而不被周期性折叠。"""
    return enumerate_planewaves(2.0 * diamond_cell(SI_LATTICE_ANGSTROM) * BOHR_PER_ANGSTROM,
                                SI_CUTOFF_HARTREE)


@pytest.mark.slow
def test_calc_kb_operator_far_apart_atoms_duplicate_single_atom_spectrum(
    si_pseudopotential, double_box_planewaves
):
    """两原子相距半个（2×）盒 → 非零本征值 = 单原子谱的两份副本。

    容差 2e-2 Ha（最大本征值 3.92 的 0.5%）：残差不是公式误差，而是 G 球截断让同一原子内
    不同 ``m`` 的投影子不完全正交（``Σ_G Y_lm Y_lm' ≠ δ_mm'``，实测 ~1e-2 Ha 量级）。
    秩塌缩的 ``S(G)S*(G')`` 写法给**单份** 7.84 的谱簇，在 3.9 Ha 开外 —— 差 200 倍容差。
    """
    mesh = si_pseudopotential["mesh"]
    betas = si_pseudopotential["nonlocal"]["beta"]
    dij = si_pseudopotential["nonlocal"]["dij"]
    pws = double_box_planewaves
    g_cart = pws["g_cart"][pws["sphere_index"]]

    def spectrum(positions):
        return _kb_nonzero_spectrum(
            calc_kb_operator(betas, dij, positions, g_cart, mesh["r"], mesh["rab"], pws["volume"])
        )

    single = spectrum(np.zeros((1, 3)))
    assert single.size == 4
    separation = pws["cell"][0] / 2.0  # 半个盒长
    double = spectrum(np.array([[0.0, 0.0, 0.0], separation]))
    assert double.size == 8

    duplicates = np.sort(np.concatenate([single, single]))
    assert np.abs(np.sort(double) - duplicates).max() < 2e-2


def test_calc_kb_operator_translation_invariant(si_pseudopotential, si_planewaves):
    """整体平移（任意矢量 / 格矢）不改变 KB 谱；改原子间距**必须**改变谱。

    相位只以 ``e^{-iG·R_a}`` 的形式进入，故整体平移是酉变换（本征值不变）；而"改间距不变"
    的实现意味着位置没有以差矢形式进入算符。
    """
    mesh = si_pseudopotential["mesh"]
    betas = si_pseudopotential["nonlocal"]["beta"]
    dij = si_pseudopotential["nonlocal"]["dij"]
    g_cart = si_planewaves["g_cart"][si_planewaves["sphere_index"]]
    volume = si_planewaves["volume"]
    cell = si_planewaves["cell"]

    def eigenvalues(positions):
        return np.linalg.eigvalsh(
            calc_kb_operator(betas, dij, positions, g_cart, mesh["r"], mesh["rab"], volume)
        )

    positions = np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]]) @ cell
    reference = eigenvalues(positions)

    arbitrary = np.array([1.37, -2.11, 0.43])
    assert np.abs(eigenvalues(positions + arbitrary) - reference).max() < 1e-10
    lattice = cell[0] + cell[1] - cell[2]
    assert np.abs(eigenvalues(positions + lattice) - reference).max() < 1e-10

    # 反例护栏：只挪动一个原子（改间距）**必须**改变谱
    moved = positions.copy()
    moved[1] += np.array([0.7, 0.0, 0.0])
    assert np.abs(eigenvalues(moved) - reference).max() > 1e-2


def test_calc_rho_from_atomic_normalization(si_pseudopotential, si_planewaves):
    """原子赝密度叠加：G=0 分量 = z_valence·natom/Ω，网格积分 = 8 个价电子。"""
    mesh = si_pseudopotential["mesh"]
    positions = np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]]) @ si_planewaves["cell"]
    structure_factor = calc_structure_factor(si_planewaves["g_cart"], positions)
    g_norm = np.linalg.norm(si_planewaves["g_cart"], axis=1)
    rho_g = calc_rho_from_atomic(
        g_norm, structure_factor, mesh["r"], mesh["rab"],
        si_pseudopotential["rhoatom"], si_planewaves["volume"],
    )
    volume = si_planewaves["volume"]
    z_valence = si_pseudopotential["header"]["z_valence"]
    assert rho_g[0].real == pytest.approx(z_valence * 2.0 / volume, rel=1e-10)
    rho_grid = np.real(fft_g_to_grid(rho_g, si_planewaves["grid_shape"]))
    assert rho_grid.sum() * volume / rho_grid.size == pytest.approx(2.0 * z_valence, rel=1e-3)
