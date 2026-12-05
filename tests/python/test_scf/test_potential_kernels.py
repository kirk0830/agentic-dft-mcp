"""势能 kernels：结构因子、Hartree、LDA-PZ XC、局域势（长尾 / G=0 / erf 参数）与 KB 单原子性质。

原 ``test_scf.py`` "势能 kernels" 节的纯搬移；共享夹具/常量见包级 :mod:`conftest`，
断言 / 容差一字未改。
"""

import importlib
import math

import numpy as np
import pytest

from abk.scf import (
    EigensolverStrategy,
    calc_exc_vxc_lda_pz,
    calc_kb_operator,
    calc_spherical_bessel,
    calc_structure_factor,
    calc_vhartree,
    calc_vloc,
    run_scf,
)

from .conftest import si_input


# --------------------------------------------------------------------------- 势能 kernels


def test_calc_structure_factor(si_planewaves):
    positions = np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]]) @ si_planewaves["cell"]
    factor = calc_structure_factor(si_planewaves["g_cart"], positions)
    # G = 0 处等于原子数
    assert factor[0] == pytest.approx(2.0)
    # 整体平移晶格矢量不改变结构因子
    shifted = positions + si_planewaves["cell"][0]
    assert np.allclose(calc_structure_factor(si_planewaves["g_cart"], shifted), factor, atol=1e-10)


def test_calc_vhartree_formula_and_g0(si_planewaves):
    g2 = si_planewaves["g2"]
    rho_g = np.zeros(si_planewaves["npt"], dtype=np.complex128)
    rho_g[:] = (np.arange(si_planewaves["npt"]) % 7) * 0.1 + 0.3j
    vh_g = calc_vhartree(rho_g, g2)
    zero = g2 == 0.0
    assert zero.sum() == 1
    assert vh_g[zero] == 0.0  # 中性化：G = 0 库仑项在周期体系里精确抵消
    nonzero = ~zero
    assert np.allclose(vh_g[nonzero], 4.0 * np.pi * rho_g[nonzero] / g2[nonzero])


def test_calc_exc_vxc_lda_pz_matches_textbook(si_planewaves):
    """与测试内独立重写的 PZ-1981 公式对比（覆盖 rs<1 与 rs≥1 两支与真空点）。"""

    def reference(density):
        rs = (3.0 / (4.0 * np.pi * density)) ** (1.0 / 3.0)
        exchange_energy = -0.75 * (3.0 / np.pi) ** (1.0 / 3.0) * density ** (1.0 / 3.0)
        exchange_potential = 4.0 / 3.0 * exchange_energy
        a, b, c, d = 0.0311, -0.048, 0.0020, -0.0116
        gamma, beta1, beta2 = -0.1423, 1.0529, 0.3334
        correlation_energy = np.empty_like(density)
        correlation_potential = np.empty_like(density)
        low = rs < 1.0
        log_rs = np.log(rs[low])
        correlation_energy[low] = a * log_rs + b + c * rs[low] * log_rs + d * rs[low]
        correlation_potential[low] = (
            a * log_rs + (b - a / 3.0) + (2.0 / 3.0) * c * rs[low] * log_rs
            + (2.0 * d - c) / 3.0 * rs[low]
        )
        high = ~low
        denominator = 1.0 + beta1 * np.sqrt(rs[high]) + beta2 * rs[high]
        correlation_energy[high] = gamma / denominator
        correlation_potential[high] = (
            gamma / denominator**2 * (1.0 + (7.0 / 6.0) * beta1 * np.sqrt(rs[high])
                                      + (4.0 / 3.0) * beta2 * rs[high]))
        return exchange_energy + correlation_energy, exchange_potential + correlation_potential

    # rs = 0.5, 1.0, 2.0, 5.0 → 覆盖两支与 rs=1 交界
    rs = np.array([0.5, 1.0, 2.0, 5.0])
    density = 3.0 / (4.0 * np.pi * rs**3)
    grid = np.concatenate([density, [0.0, 1e-16]])  # 真空点必须返回 0
    exc, vxc = calc_exc_vxc_lda_pz(grid)
    expected_exc, expected_vxc = reference(density)
    assert np.allclose(exc[: rs.size], expected_exc, rtol=1e-12)
    assert np.allclose(vxc[: rs.size], expected_vxc, rtol=1e-12)
    assert np.all(exc[rs.size:] == 0.0) and np.all(vxc[rs.size:] == 0.0)

    # rs = 1 的教科书锚点：εx = -0.458165、εc = -0.059632、vx = -0.610887、vc = -0.066787
    assert exc[1] == pytest.approx(-0.458165 + -0.059632, abs=2e-5)
    assert vxc[1] == pytest.approx(-0.610887 + -0.066787, abs=2e-5)
    assert np.all(exc[: rs.size] < 0.0) and np.all(vxc[: rs.size] < 0.0)


def test_calc_vloc_against_analytic_gaussian(si_planewaves, si_pseudopotential):
    """用解析可算的高斯"赝势"校验径向变换链的因子（4π/Ω、r²、rab、j₀）。

    ``∫₀^∞ r²e^{-αr²}j₀(qr)dr = √π/(4α^{3/2})·e^{-q²/(4α)}``，故对 ``V(r) = -e^{-αr²}``：
    ``V(q) = -(4π/Ω)·√π/(4α^{3/2})·e^{-q²/(4α)}``（含 ``q = 0``，见下）。

    这里把 ``z_valence = 0``：高斯势没有 ``−Z/r`` 长尾，长尾扣除不应改动任何分量。
    """
    mesh = si_pseudopotential["mesh"]
    alpha = 0.5
    local = -np.exp(-alpha * mesh["r"] ** 2)
    g_cart = si_planewaves["g_cart"]
    unit_structure_factor = np.ones(si_planewaves["npt"], dtype=np.complex128)
    vloc = calc_vloc(
        g_cart, unit_structure_factor, mesh["r"], mesh["rab"], local, si_planewaves["volume"], 0.0
    )

    g_norm = np.linalg.norm(g_cart, axis=1)
    expected = (
        -(4.0 * np.pi / si_planewaves["volume"])
        * np.sqrt(np.pi) / (4.0 * alpha**1.5)
        * np.exp(-g_norm**2 / (4.0 * alpha))
    )
    nonzero = g_norm > 0.0
    assert np.abs(vloc.imag).max() < 1e-15
    assert np.allclose(vloc[nonzero].real, expected[nonzero], atol=1e-4 * np.abs(expected).max())
    # G = 0 不再"丢弃"：它是短程平均 (4π/Ω)∫r²V dr，对高斯势与 q→0 的解析值一致
    assert vloc[~nonzero].real[0] == pytest.approx(expected[0], rel=1e-10)


def test_calc_vloc_long_tail_matches_coulomb_limit(si_planewaves, si_pseudopotential):
    """**小 G 极限必须是裸库仑** ``−4πZ/(ΩG²)``（wave-2/09 的核心判据）。

    赝势的 ``−Z/r`` 尾巴让朴素径向变换**条件收敛**：``∫₀^{r_max}`` 的截断振荡会把小 G 分量
    压成近乎零（本赝势下只剩库仑值的 6%），价电子因此被严重欠束缚。长尾解析扣除后，短程
    修正只应留下百分之几的偏差。
    """
    mesh = si_pseudopotential["mesh"]
    z_valence = float(si_pseudopotential["header"]["z_valence"])
    mesh_r, mesh_rab = mesh["r"], mesh["rab"]
    local = si_pseudopotential["local"]
    volume = si_planewaves["volume"]
    g_cart = si_planewaves["g_cart"]
    g_norm = np.linalg.norm(g_cart, axis=1)
    unit = np.ones(si_planewaves["npt"], dtype=np.complex128)

    vloc = calc_vloc(g_cart, unit, mesh_r, mesh_rab, local, volume, z_valence)
    first = int(np.argmin(np.where(g_norm > 0.0, g_norm, np.inf)))
    coulomb = -4.0 * np.pi * z_valence / (volume * g_norm[first] ** 2)
    # 小 G：短程修正是小量（实测偏差 0.4%），且仍然严格弱于裸库仑（赝势的斥芯）
    assert vloc[first].real == pytest.approx(coulomb, rel=0.01)
    assert abs(vloc[first].real) < 0.999 * abs(coulomb)  # 仍严格弱于裸库仑（赝势的斥芯）

    # 对照：不做长尾扣除的朴素变换（同一网格、同一 j₀ 机器）
    naive = (
        4.0
        * np.pi
        / volume
        * float(
            np.sum(
                mesh_r**2
                * local
                * calc_spherical_bessel(0, np.array([g_norm[first]]) * mesh_r)
                * mesh_rab
            )
        )
    )
    assert abs(naive) < 0.1 * abs(coulomb)  # 朴素变换把小 G 分量几乎完全抵消掉
    assert abs(naive - coulomb) > 10.0 * abs(vloc[first].real - coulomb)

    # 长尾扣除的机制：r·V + Z·erf(r) 指数衰减（朴素积分的被积函数 ~ −Z·r，不衰减）
    short_range = mesh_r * local + z_valence * np.array([math.erf(x) for x in mesh_r])
    assert np.abs(short_range[mesh_r > 15.0]).max() < 1e-5
    assert np.abs(short_range).max() > 1.0  # 芯区仍是强吸引（不是被"扣平"了）


def test_calc_vloc_g0_is_short_range_average(si_planewaves, si_pseudopotential):
    """``V_loc(G=0)`` = 短程平均 ``(4π/Ω)∫[r²V + Zr]dr``（有限，必须留在 H 里）。

    对应文献里的 α_Z：它把裸库仑 ``G = 0`` 发散"截短"了。断言数值等于直接积分、被积函数
    尾部归零（积分收敛）、以及结构因子是**单位权重**（``S(0) = natom``）。
    """
    mesh = si_pseudopotential["mesh"]
    z_valence = float(si_pseudopotential["header"]["z_valence"])
    mesh_r, mesh_rab, local = mesh["r"], mesh["rab"], si_pseudopotential["local"]
    volume = si_planewaves["volume"]
    unit = np.ones(si_planewaves["npt"], dtype=np.complex128)
    g_cart = si_planewaves["g_cart"]

    vloc = calc_vloc(g_cart, unit, mesh_r, mesh_rab, local, volume, z_valence)
    integrand = mesh_r * (mesh_r * local + z_valence) * mesh_rab
    direct = (4.0 * np.pi / volume) * float(np.sum(integrand))
    assert vloc[0].real == pytest.approx(direct, rel=1e-12)
    assert abs(vloc[0].real) < 1e-2  # α_Z 是小量（Hartree）

    # 积分收敛：去掉最外侧 10% 网格点后仍一致（若尾巴没消掉，这里会差出量级）
    truncated = (4.0 * np.pi / volume) * float(np.sum(integrand[: int(0.9 * integrand.size)]))
    assert truncated == pytest.approx(direct, rel=1e-2)

    # 晶体值 = S(0) × 单原子值，S(0) 必须是 natom（单位权重，与 Ewald 的电荷权重 S_Z 不同）
    positions = np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]]) @ si_planewaves["cell"]
    structure_factor = calc_structure_factor(g_cart, positions)
    assert structure_factor[0].real == pytest.approx(2.0)
    crystal = calc_vloc(g_cart, structure_factor, mesh_r, mesh_rab, local, volume, z_valence)
    assert crystal[0].real == pytest.approx(2.0 * vloc[0].real, rel=1e-12)


def test_calc_vloc_erf_parameter_is_not_ewald_alpha(si_planewaves, si_pseudopotential):
    """长尾扣除里的 ``erf(1·r)`` 参数是数值技巧：换任意 μ，结果必须不变。

    测试内独立重写一遍公式（自建 ``sinc`` 代替被测模块的 ``j₀``），用 μ = 0.5 对比实现里的
    μ = 1：两者只在"减一点再加一点"的精度上不同。这条同时记录该 μ 与 Ewald 的分裂参数 α
    **数学上无关**（后者见 :mod:`abk.scf.ewald`）。
    """
    mesh = si_pseudopotential["mesh"]
    z_valence = float(si_pseudopotential["header"]["z_valence"])
    mesh_r, mesh_rab, local = mesh["r"], mesh["rab"], si_pseudopotential["local"]
    volume = si_planewaves["volume"]
    g_cart = si_planewaves["g_cart"]
    g_norm = np.linalg.norm(g_cart, axis=1)
    positions = np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]]) @ si_planewaves["cell"]
    structure_factor = calc_structure_factor(g_cart, positions)

    vloc = calc_vloc(g_cart, structure_factor, mesh_r, mesh_rab, local, volume, z_valence)

    mu = 0.5  # 与被测实现的隐式 1 不同
    auxiliary = mesh_r * local + z_valence * np.array([math.erf(mu * x) for x in mesh_r])
    for index in np.where(g_norm > 0.0)[0][::5]:
        q = g_norm[index]
        radial_sum = float(np.sum(auxiliary * mesh_r * np.sinc(q * mesh_r / np.pi) * mesh_rab))
        reference = (4.0 * np.pi / volume) * (
            radial_sum - z_valence * np.exp(-(q**2) / (4.0 * mu**2)) / q**2
        )
        # V_loc(G)/S(G) 是无量纲结构因子之外的形状因子（实数）
        assert vloc[index] / structure_factor[index] == pytest.approx(reference, rel=1e-4)


def test_calc_vloc_rejects_negative_valence(si_planewaves, si_pseudopotential):
    unit = np.ones(si_planewaves["npt"], dtype=np.complex128)
    mesh = si_pseudopotential["mesh"]
    with pytest.raises(ValueError):
        calc_vloc(
            si_planewaves["g_cart"], unit, mesh["r"], mesh["rab"], si_pseudopotential["local"],
            si_planewaves["volume"], -1.0,
        )


def test_vloc_g0_in_hamiltonian_shifts_eigenvalues_only(si_pseudopotential, monkeypatch):
    """``V_loc(G=0)`` 进 H 的效果：整体刚性平移本征值，密度轨迹逐位不变（wave-2/09 判据）。

    对比同一 SCF 的两次运行：一次用真实 ``V_loc``，一次把 ``G = 0`` 分量置零。``V_loc(0)`` 只
    落在 H 的 ``G = 0`` 对角项（常数平移），故本征矢、``ρ_out``、``drho`` 历史完全一致，本征值
    恰好相差 ``V_loc(0)``、总能相差 ``V_loc(0)·N_e``。这就是"它必须留在 H 里，否则总能含一个
    只依赖几何的常数"的可执行版本（丢掉它只会平移本征值，不会给出别的密度）。

    **显式 ``eigensolver=DENSE``**：本条的判据是"逐位相等"（``drho`` 历史 1e-9、本征值平移
    1e-12），那是 wave-2/09 在稠密的确定性 ``eigh`` 上记录的精确性基线。生产默认的矩阵自由
    策略是**迭代**求解（Davidson 收敛容差 ~1e-8 Ha/带），同一常数平移在其本征值上只到
    ~4e-8、``drho`` 到 ~2e-7（实测），故这条严格基线钉在稠密路径；矩阵自由对稠密的物理一致性
    （含 ``V_loc(0)`` 进势的效应：它按 ``V_loc(0)·N_e`` 平移总能）由
    ``tests/python/test_run_scf_matrixfree.py`` 的 matches_dense golden 钉。
    """
    # ADR-0028 包化后 ``calc_vloc`` 在驱动子模块里解析（"用在哪打在哪"），故替换点打 ``_driver``。
    driver = importlib.import_module("abk.scf.run_scf._driver")
    kept = run_scf(si_input(), max_iter=4, eigensolver=EigensolverStrategy.DENSE)

    pws = kept["pws"]
    structure_factor = calc_structure_factor(pws["g_cart"], kept["config"]["atom_positions"])
    mesh = si_pseudopotential["mesh"]
    vloc0 = float(
        calc_vloc(
            pws["g_cart"], structure_factor, mesh["r"], mesh["rab"], si_pseudopotential["local"],
            pws["volume"], float(si_pseudopotential["header"]["z_valence"]),
        )[0].real
    )
    assert abs(vloc0) > 1e-6

    def calc_vloc_without_g0(*args, **kwargs):
        values = calc_vloc(*args, **kwargs).copy()
        values[0] = 0.0
        return values

    monkeypatch.setattr(driver, "calc_vloc", calc_vloc_without_g0)
    dropped = run_scf(si_input(), max_iter=4, eigensolver=EigensolverStrategy.DENSE)

    assert np.allclose(kept["evals"] - dropped["evals"], vloc0, rtol=0.0, atol=1e-12)
    # 常数平移不改本征矢，但 LAPACK 的舍入仍会带来 ~1e-11 的轨迹差：按舍入量级对齐
    assert kept["drho_history"] == pytest.approx(dropped["drho_history"], rel=0.0, abs=1e-9)
    assert kept["charge"] == pytest.approx(dropped["charge"], rel=0.0, abs=1e-9)
    assert kept["energy"] - dropped["energy"] == pytest.approx(
        vloc0 * kept["n_electrons"], rel=1e-5
    )


def test_calc_kb_operator_hermitian_and_cubic(si_pseudopotential, si_planewaves):
    """KB 算符：厄米、``D`` 线性、且在立方点群下不变（原子置于原点，单物种）。"""
    mesh = si_pseudopotential["mesh"]
    betas = si_pseudopotential["nonlocal"]["beta"]
    dij = si_pseudopotential["nonlocal"]["dij"]
    g_cart = si_planewaves["g_cart"][si_planewaves["sphere_index"]]
    origin = np.zeros((1, 3))
    volume = si_planewaves["volume"]

    operator = calc_kb_operator(betas, dij, origin, g_cart, mesh["r"], mesh["rab"], volume)
    assert operator.shape == (g_cart.shape[0], g_cart.shape[0])
    assert np.abs(operator - operator.conj().T).max() < 1e-14
    assert np.abs(operator).max() > 1e-3  # 不退化：投影子确实进了算符

    doubled = calc_kb_operator(betas, 2.0 * dij, origin, g_cart, mesh["r"], mesh["rab"], volume)
    assert np.allclose(doubled, 2.0 * operator, atol=1e-15)

    # 立方对称：把每个 G 循环置换分量（g' = g·Pᵀ）后，算符只按同一置换重排
    rotation = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
    rotated_g = g_cart @ rotation.T
    index_of = {tuple(np.round(vector, 9)): i for i, vector in enumerate(g_cart)}
    permutation = np.array([index_of[tuple(np.round(vector, 9))] for vector in rotated_g])
    assert len(set(permutation.tolist())) == permutation.size
    rotated = calc_kb_operator(betas, dij, origin, rotated_g, mesh["r"], mesh["rab"], volume)
    assert np.abs(rotated - operator[np.ix_(permutation, permutation)]).max() < 1e-14


def test_calc_kb_operator_requires_dij(si_pseudopotential, si_planewaves):
    mesh = si_pseudopotential["mesh"]
    with pytest.raises(ValueError):
        calc_kb_operator(
            si_pseudopotential["nonlocal"]["beta"], None, np.zeros((1, 3)),
            si_planewaves["g_cart"][si_planewaves["sphere_index"]], mesh["r"], mesh["rab"],
            si_planewaves["volume"],
        )
