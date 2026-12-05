"""Python 参考 SCF 流程自测（任务卡 wave-2/03 / wave-2/08 / wave-2/09 / wave-2/12）。

被测：``python/abk/scf/``（numpy 参考 kernels + ``run_scf`` 驱动，ADR-0017 step2/3）。

期望值来源（不是实现自证）：
- ``j₀``/``j₁`` 与傅里叶变换：解析积分（Gaussian 的 ``∫r²Ve^{-αr²}j₀`` 闭式）；
- 局域势小 ``G`` 极限：裸库仑 ``−4πZ/(ΩG²)``（wave-2/09 的长尾扣除判据）；
- Ewald 离子-离子能：教科书 Madelung 常数（见 ``test_ewald.py``）；
- LDA-PZ：Perdew-Zunger 1981 的教科书公式，在测试里独立重写一遍再对比；
- FFT 归一化：``ρ(G) = (1/Ω)∫ρe^{-iG·r}dr`` 的定义（单平面波的密度必须均匀）；
- Si 金刚石 SCF：断言"电荷守恒 + 能量各项装配 + 量级"；Gamma-only + 固定整数占据在
  wave-2/12 修好 KB 结构因子（``S(G−G')`` 逐原子）后**有**自洽解（12 步收敛，见 §7.0 记录）；
- NLCC：``N_eff = 4π∫r²ρ_c dr = 1.697610``（wave-0/09 净化事实，有效部分芯设计值，
  **不是** 10），峰值 ρ_c(0) ≈ 0.539 Bohr⁻³（远低于真实全芯的 ~699）。

自洽性（wave-2/12）：wave-2/09 曾观察到"Gamma 点价带 5 个能级（多出一个 ~94% 纯 ``G=0`` 的
A1 态）而只占据 4 个带 ⇒ 密度在对称等价的解之间轮转、``drho`` 停在 ~2.5e-2"的极限环，
其根因已定位为 ``kb.py`` 把多原子 KB 算符写成 ``S(G)S*(G')``（跨原子干涉 + 秩塌缩，见
``docs/tasks/wave-2/11-report-spectrum-rootcause.md``）。修复后价带正好 4 个态、固定占据与
展宽两条路径都自洽收敛，故本文件对 Si SCF 也断言收敛。

运行（abk-py 环境）：
    micromamba run -n abk-py python -m pytest tests/python/test_scf.py
"""

import importlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))

from abk.io import read_upf  # noqa: E402  (须在 sys.path 修正后导入)
from abk.scf import (  # noqa: E402
    BOHR_PER_ANGSTROM,
    EigensolverStrategy,
    calc_exc_vxc_lda_pz,
    calc_kb_operator,
    calc_kinetic,
    calc_rho_from_atomic,
    calc_rho_from_core,
    calc_rho_from_wfc,
    calc_spherical_bessel,
    calc_structure_factor,
    calc_vhartree,
    calc_vloc,
    diagonalize,
    enumerate_planewaves,
    fft_g_to_grid,
    fft_grid_to_g,
    mix_linear,
    mix_pulay,
    mix_rho,
    prepare_input,
    read_input,
    run_scf,
)

# 驱动步骤函数（wave-4/05 结构分解后的单职责 free function）：显式输入 → 输出即可单测，
# 不必跑整条 SCF（ADR-0027 禁则 6：可测性由小 free function 获得）。
from abk.scf.run_scf import (  # noqa: E402
    _calc_band_energy,
    _calc_drho,
    _calc_energy_terms,
    _calc_occupation,
    _check_convergence,
    _mix_density,
    _occupied_bands,
    _solve_eigenvalues,
)

DATA_DIR = REPO_ROOT / "tests" / "data"
PP_PATH = DATA_DIR / "Si.pz-n-nc.UPF"

#: 测试基准体系：Si 金刚石，实验晶格常数 5.43 Å（输入用 Å，模块内换算 Bohr）。
SI_LATTICE_ANGSTROM = 5.43
#: 参考流程的测试截断（Hartree，约 217 eV）：小到秒级，大到足以让 SCF 自洽收敛。
SI_CUTOFF_HARTREE = 8.0


def diamond_cell(length_angstrom):
    """金刚石结构的 fcc 原胞（行是晶格矢量，Å）。"""
    half = length_angstrom / 2.0
    return np.array(
        [[0.0, half, half], [half, 0.0, half], [half, half, 0.0]], dtype=np.float64
    )


def si_input(cutoff=SI_CUTOFF_HARTREE, **overrides):
    """Si 金刚石 Gamma-only 输入 dict（几何 Å，契约见 abk.scf.input）。"""
    data = {
        "cell": diamond_cell(SI_LATTICE_ANGSTROM),
        "atoms": {
            "symbols": ["Si", "Si"],
            "positions": [[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]],
            "fractional": True,
        },
        "kmesh": [1, 1, 1],
        "cutoff": cutoff,
        "xc": "lda_pz",
        "pp_path": str(PP_PATH),
    }
    data.update(overrides)
    return data


@pytest.fixture(scope="module")
def si_pseudopotential():
    return read_upf(PP_PATH)


@pytest.fixture(scope="module")
def si_planewaves():
    cell = diamond_cell(SI_LATTICE_ANGSTROM) * BOHR_PER_ANGSTROM
    return enumerate_planewaves(cell, SI_CUTOFF_HARTREE)


@pytest.fixture(scope="module")
def si_scf():
    """Si 金刚石 SCF（Γ-only + 固定整数占据，σ = 0）。修好 KB 结构因子后自洽收敛（12 步）。"""
    return run_scf(si_input(), max_iter=200, tol_drho=1e-8, tol_energy=1e-8)


# --------------------------------------------------------------------------- 平面波与 FFT


def test_enumerate_planewaves_sphere_and_padded_grid(si_planewaves):
    pws = si_planewaves
    shape = np.asarray(pws["grid_shape"])
    # 抗混叠：网格必须能表示到 2·Gmax，即四周留够一倍余量（奇数点，含 0）
    assert np.all(shape % 2 == 1)
    assert np.prod(shape) == pws["npt"]
    assert pws["integer_triples"].shape == (pws["npt"], 3)

    # 球内/球外由 |G|²/2 ≤ cutoff 精确定义，边界分量不被浮点舍入丢掉
    sphere_kinetic = pws["kinetic"][pws["sphere_index"]]
    outside_kinetic = pws["kinetic"][~pws["inside"]]
    assert np.all(sphere_kinetic <= SI_CUTOFF_HARTREE * (1.0 + 1e-12))
    assert np.all(outside_kinetic > SI_CUTOFF_HARTREE)
    assert pws["ng"] == sphere_kinetic.size > 0

    # 球对 -G 封闭（实场密度可无失真往返 FFT 的前提）；三元组按网格取模后唯一定位分量
    modulus = tuple(int(v) for v in shape)
    sphere = {
        tuple(int(value) % size for value, size in zip(triple, modulus))
        for triple in pws["sphere_triples"]
    }
    for triple in sphere:
        opposite = tuple((-value) % size for value, size in zip(triple, modulus))
        assert opposite in sphere
    assert np.allclose(pws["g_cart"][pws["sphere_index"]].sum(axis=0), 0.0, atol=1e-10)

    # 整数三元组必须按 FFT 频率序排列：展平下标 = 三元组的取模位置
    flat = np.ravel_multi_index(
        (pws["integer_triples"] % shape).T, shape
    )
    assert np.array_equal(flat, np.arange(pws["npt"]))


def test_fft_round_trip_and_normalization(si_planewaves):
    pws = si_planewaves
    grid_shape = tuple(pws["grid_shape"])
    volume = pws["volume"]
    npt = pws["npt"]

    rng = np.random.default_rng(20240501)
    coefficients = rng.normal(size=npt) + 1j * rng.normal(size=npt)
    grid = fft_g_to_grid(coefficients, grid_shape)
    assert np.allclose(fft_grid_to_g(grid, grid_shape), coefficients, atol=1e-12)

    # G = 0 单分量 → 常场 1；其积分 = 体积（ρ(G)=1 即平均密度 1）
    unit = np.zeros(npt, dtype=np.complex128)
    unit[0] = 1.0
    constant = fft_g_to_grid(unit, grid_shape)
    assert np.allclose(constant, 1.0)
    assert constant.real.sum() * volume / npt == pytest.approx(volume, rel=1e-12)


def test_calc_kinetic_free_electron_matches_analytic(si_planewaves):
    """自由电子气（最低若干平面波各占 2 电子）的动能与解析值 2·Σ|G|²/2 一致。"""
    pws = si_planewaves
    volume = pws["volume"]
    grid_shape = tuple(pws["grid_shape"])
    kinetic = pws["kinetic"][pws["sphere_index"]]  # 球内（wfc_sphere 的下标空间）

    number_of_bands = 4
    order = np.argsort(kinetic, kind="stable")[:number_of_bands]
    # 球内波函数系数（每个 band 一个平面波）
    wfc_sphere = np.zeros((number_of_bands, pws["ng"]), dtype=np.complex128)
    for band, index in enumerate(order):
        wfc_sphere[band, index] = 1.0
    wfc_g = np.zeros((number_of_bands, pws["npt"]), dtype=np.complex128)
    wfc_g[:, pws["sphere_index"]] = wfc_sphere
    occupation = np.full(number_of_bands, 2.0)

    applied = calc_kinetic(wfc_sphere, kinetic)
    assert np.allclose(applied, wfc_sphere * kinetic[None, :])

    kinetic_energy = float(occupation @ (np.abs(wfc_sphere) ** 2 @ kinetic))
    # 测试内独立重算 |G|²：倒格矢 = 2π·inv(cell)ᵀ，整数三元组由 FFT 频率序给出
    reciprocal = 2.0 * np.pi * np.linalg.inv(pws["cell"]).T
    reference = 0.5 * np.einsum(
        "ij,ij->i", pws["integer_triples"] @ reciprocal, pws["integer_triples"] @ reciprocal
    )
    analytic = float(occupation @ np.sort(reference)[:number_of_bands])
    assert kinetic_energy == pytest.approx(analytic, rel=1e-12)

    # 单平面波的 |ψ|² 处处为 1/Ω：4 个 band × 2 电子 → ρ = 8/Ω，电荷 = 8
    rho_grid = calc_rho_from_wfc(wfc_g, occupation, volume, grid_shape)
    assert np.allclose(rho_grid, 8.0 / volume)
    assert rho_grid.sum() * volume / rho_grid.size == pytest.approx(8.0, rel=1e-12)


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


# --------------------------------------------------------------------------- 混合 / 对角化


def test_mix_linear_and_pulay(si_planewaves):
    rng = np.random.default_rng(7)
    rho_in = rng.normal(size=64)
    rho_out = rng.normal(size=64)
    assert np.allclose(mix_linear(rho_out, rho_in, 0.3), rho_in + 0.3 * (rho_out - rho_in))

    # 无历史 → 降级为线性
    assert np.allclose(mix_pulay(rho_out, rho_in, [], 0.4), mix_linear(rho_out, rho_in, 0.4))
    assert np.allclose(mix_rho(rho_out, rho_in, None, "linear", 0.4),
                       mix_linear(rho_out, rho_in, 0.4))

    # 有历史时权重和为 1，且 Pulay 结果落在历史输出的凸包（仿射组合）内
    history = [(rho_in + 0.2 * np.ones(64), 0.2 * np.ones(64)),
               (rho_in + 0.1 * np.ones(64), 0.1 * np.ones(64))]
    mixed = mix_pulay(rho_out, rho_in, history, 0.4)
    assert mixed.shape == rho_out.shape
    assert np.all(np.isfinite(mixed))
    assert not np.allclose(mixed, mix_linear(rho_out, rho_in, 0.4))

    with pytest.raises(ValueError):
        mix_rho(rho_out, rho_in, None, "broyden", 0.4)


def test_diagonalize_plain_and_generalized():
    hamiltonian = np.array([[1.0, 0.2, 0.0], [0.2, 2.0, 0.1], [0.0, 0.1, 3.0]])
    evals, evecs = diagonalize(hamiltonian)
    assert np.allclose(evals, np.linalg.eigh(hamiltonian)[0])
    assert np.allclose(hamiltonian @ evecs, evecs * evals[None, :])

    overlap = np.array([[2.0, 0.3, 0.0], [0.3, 1.5, 0.1], [0.0, 0.1, 1.2]])
    evals, evecs = diagonalize(hamiltonian, overlap)
    assert np.all(evals > 0.0)  # 非正交基下本征值仍为实数且升序
    assert np.all(np.diff(evals) >= -1e-14)
    assert np.allclose(hamiltonian @ evecs, overlap @ evecs * evals[None, :], atol=1e-12)
    assert np.allclose(evecs.conj().T @ overlap @ evecs, np.eye(3), atol=1e-12)

    with pytest.raises(ValueError):
        diagonalize(hamiltonian, np.zeros((3, 3)))


# --------------------------------------------------------------------------- 输入契约


def test_prepare_input_units_and_validation(tmp_path):
    config = prepare_input(si_input())
    assert np.allclose(config["cell"], diamond_cell(SI_LATTICE_ANGSTROM) * BOHR_PER_ANGSTROM)
    fractional = np.array([0.25, 0.25, 0.25])  # 相对于 5.43 Å fcc 原胞 → Å
    assert np.allclose(
        config["atom_positions"][1],
        fractional @ diamond_cell(SI_LATTICE_ANGSTROM) * BOHR_PER_ANGSTROM,
    )

    path = tmp_path / "si.json"
    serializable = si_input()
    serializable["cell"] = np.asarray(serializable["cell"]).tolist()
    path.write_text(json.dumps(serializable), encoding="utf-8")
    assert np.allclose(read_input(path)["cell"], config["cell"])

    with pytest.raises(ValueError):
        prepare_input({key: value for key, value in si_input().items() if key != "cutoff"})
    # kmesh 自 wave-2/14 起支持任意全 MP 网格（ADR-0008）；非法网格才报错
    assert prepare_input(si_input(kmesh=[2, 2, 2]))["kmesh"] == [2, 2, 2]
    with pytest.raises(ValueError):
        prepare_input(si_input(kmesh=[0, 2, 2]))
    with pytest.raises(ValueError):
        prepare_input(si_input(kmesh=[2, 2]))
    with pytest.raises(NotImplementedError):
        prepare_input(si_input(xc="pbe"))


def test_run_scf_rejects_out_of_scope_inputs():
    with pytest.raises(ValueError):  # kmesh 必须是三个正整数（全 MP 网格本身已支持）
        run_scf(si_input(kmesh=[2, 0, 2]))
    with pytest.raises(NotImplementedError):  # 泛函不支持
        run_scf(si_input(xc="gga_pbe"))
    with pytest.raises(ValueError):  # 元素与赝势不符
        run_scf(si_input(atoms={"symbols": ["C", "C"], "positions": [[0, 0, 0], [0.25, 0.25, 0.25]], "fractional": True}))
    with pytest.raises(NotImplementedError):  # 多物种
        run_scf(si_input(atoms={"symbols": ["Si", "C"], "positions": [[0, 0, 0], [0.25, 0.25, 0.25]], "fractional": True}))


# --------------------------------------------------------------------------- SCF 流程


def test_si_scf_charge_and_energy_assembly(si_scf):
    terms = si_scf["energy_terms"]
    drho = np.asarray(si_scf["drho_history"])
    energies = np.asarray(si_scf["energy_history"])

    # 电荷守恒：∫ρ dr = 价电子数（4 × 2）；占据固定为闭壳层 4 个带
    assert si_scf["n_electrons"] == pytest.approx(8.0)
    assert si_scf["charge"] == pytest.approx(8.0, rel=1e-10)
    assert si_scf["occupation"].tolist() == [2.0, 2.0, 2.0, 2.0]
    # 返回契约（ADR-0023/0025，wave-4/06 **有意变更**）：生产策略（矩阵自由）只给最低 ``nband``
    # 个本征对，σ = 0 的 nband 自动策略 = ``N_e/2``；全谱（``ng``）只在显式 ``DENSE`` 降级/
    # golden 路径返回（矩阵自由对稠密的物理一致性见 test_run_scf_matrixfree.py）。
    assert si_scf["evals"].size == int(si_scf["n_electrons"] // 2) == 4
    assert si_scf["evals"].size < si_scf["pws"]["ng"]

    # 能量装配自洽：六项之和 = 总能量（同一套量、同一密度）
    total = sum(
        terms[key] for key in ("kinetic", "vloc", "hartree", "xc", "nonlocal", "ewald")
    )
    assert total == pytest.approx(si_scf["energy"], rel=1e-12)
    assert terms["kinetic"] > 0.0 and terms["vloc"] < 0.0 and terms["hartree"] > 0.0
    assert terms["xc"] < 0.0 and terms["ewald"] < 0.0

    # 残差轨迹：从初猜的 ~3.0e-2 单调降到阈值以下并收敛（wave-2/12 修 KB 结构因子后
    # Gamma-only + 固定整数占据也有自洽解；wave-2/09 曾在 ~2.5e-2 的极限环上）
    assert drho[0] > 1.0e-2
    assert si_scf["converged"] is True
    assert si_scf["n_iterations"] < 60  # 实测 12 步
    assert drho[-1] < 1e-8  # tol_drho
    assert np.ptp(energies[-3:]) < 1e-6  # 自洽后能量稳定到 ~4e-8（不再是 1e-2 量级抖动）

    # 能量恒等式 E = Σf·ε - E_H - ∫ρv_xc + E_xc + E_Ewald：自洽处严格成立（实测 6e-11）
    identity = terms["band"] - terms["hartree"] - terms["rho_vxc"] + terms["xc"] + terms["ewald"]
    assert identity == pytest.approx(si_scf["energy"], abs=1e-6)

    # 量级：总能实测 −9.0528 Ha（wave-2/10 的错误 KB 给 −8.9938 Ha）
    assert -11.0 < si_scf["energy"] < -8.0
    # 动能/电子：实测 0.51 Ha/e
    kinetic_per_electron = terms["kinetic"] / si_scf["n_electrons"]
    assert 0.5 < kinetic_per_electron < 1.5


def test_calc_spherical_bessel_limits():
    x = np.array([0.0, 1e-12, 1e-3, 1.0, 5.0])
    j0 = calc_spherical_bessel(0, x)
    j1 = calc_spherical_bessel(1, x)
    assert j0[0] == pytest.approx(1.0)
    assert j1[0] == pytest.approx(0.0)
    positive = x > 0.0
    assert np.allclose(j0[positive], np.sin(x[positive]) / x[positive], atol=1e-12)
    assert np.allclose(j1[2:], np.sin(x[2:]) / x[2:] ** 2 - np.cos(x[2:]) / x[2:], atol=1e-12)
    assert j1[1] == pytest.approx(1e-12 / 3.0)
    with pytest.raises(NotImplementedError):
        calc_spherical_bessel(2, x)


# --------------------------------------------------------------------------- NLCC（wave-2/08）

#: 有效部分芯电荷 ``N_eff = 4π∫r²ρ_c dr``（wave-0/09 实测设计值，**不是** Z−Z_val = 10）。
SI_NLCC_NEFF = 1.6976102075278


def test_calc_rho_from_core_is_partial_core_unnormalized(si_pseudopotential, si_planewaves):
    """ρ_c 直接消费（体密度口径），不归一化到 10、无缩放；网格积分 = natom·N_eff。"""
    mesh = si_pseudopotential["mesh"]
    core = si_pseudopotential["nlcc"]
    assert core is not None and core.shape == mesh["r"].shape

    # 文件事实：原点体密度 ≈ 0.539（有效部分芯），远不是真实全芯的 ~699，也不是 699/10
    assert core[0] == pytest.approx(0.53894, abs=1e-5)
    effective_core_charge = float(4.0 * np.pi * np.sum(mesh["r"] ** 2 * core * mesh["rab"]))
    assert effective_core_charge == pytest.approx(SI_NLCC_NEFF, rel=1e-12)
    assert effective_core_charge < 2.0  # 断言"未被归一化到 N_core = 10"

    # 短程：r > 6 Bohr 已无芯密度（无 −Z/r 长尾，故 j₀ 变换收敛良好，不需要尾巴扣除）
    assert np.abs(core[mesh["r"] > 6.0]).max() < 1e-6

    positions = np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]]) @ si_planewaves["cell"]
    structure_factor = calc_structure_factor(si_planewaves["g_cart"], positions)
    g_norm = np.linalg.norm(si_planewaves["g_cart"], axis=1)
    volume = si_planewaves["volume"]
    core_g = calc_rho_from_core(g_norm, structure_factor, mesh["r"], mesh["rab"], core, volume)

    # G = 0 分量 = natom·N_eff/Ω（均匀芯背景）；网格积分与之一致（FFT 保 G=0，故精确）
    assert core_g[0].real == pytest.approx(2.0 * effective_core_charge / volume, rel=1e-12)
    core_grid = np.real(fft_g_to_grid(core_g, si_planewaves["grid_shape"]))
    grid_integral = float(core_grid.sum() * volume / core_grid.size)
    assert grid_integral == pytest.approx(2.0 * SI_NLCC_NEFF, rel=1e-10)
    # 网格峰值 ~0.54（不是被 4πr² 二次污染或放大后的值）
    assert 0.5 < core_grid.max() < 0.6
    assert np.allclose(np.imag(fft_g_to_grid(core_g, si_planewaves["grid_shape"])), 0.0, atol=1e-12)

    with pytest.raises(ValueError):
        calc_rho_from_core(g_norm, structure_factor, mesh["r"], mesh["rab"], core[:-1], volume)


@pytest.fixture(scope="module")
def si_scf_nlcc():
    """Si 金刚石 SCF（NLCC 开，PP_NLCC 进 XC；不要求收敛，理由见模块 docstring）。"""
    return run_scf(si_input(), max_iter=200, tol_drho=1e-8, tol_energy=1e-8, use_nlcc=True)


@pytest.fixture(scope="module")
def si_scf_no_nlcc():
    """Si 金刚石 SCF（NLCC 关，等价于 wave-2/03 的行为；不要求收敛）。"""
    return run_scf(si_input(), max_iter=200, tol_drho=1e-8, tol_energy=1e-8, use_nlcc=False)


def test_si_scf_nlcc_keeps_valence_charge_and_assembly(si_scf, si_scf_nlcc):
    terms = si_scf_nlcc["energy_terms"]

    # 电荷守恒仍按**价**密度：ρ_core 不进 ρ_val，故 ∫ρ_val dr 仍是价电子数
    assert si_scf_nlcc["charge"] == pytest.approx(8.0, rel=1e-10)
    assert si_scf_nlcc["n_electrons"] == pytest.approx(8.0)
    # 能量装配（六项）+ 恒等式（∫ρv_xc 取 ρ_val，E_xc 取 ρ_total）
    total = sum(
        terms[key] for key in ("kinetic", "vloc", "hartree", "xc", "nonlocal", "ewald")
    )
    assert total == pytest.approx(si_scf_nlcc["energy"], rel=1e-12)
    identity = terms["band"] - terms["hartree"] - terms["rho_vxc"] + terms["xc"] + terms["ewald"]
    assert identity == pytest.approx(si_scf_nlcc["energy"], abs=5e-2)
    assert terms["kinetic"] > 0.0 and terms["vloc"] < 0.0 and terms["hartree"] > 0.0
    # 芯密度只进 XC：Hartree/局域势/Ewald 与 NLCC 无关的项不变（几何量）
    assert terms["ewald"] == pytest.approx(si_scf["energy_terms"]["ewald"], rel=1e-12)


def test_si_scf_nlcc_changes_energy(si_scf_nlcc, si_scf_no_nlcc):
    """开/关 NLCC 的能量差几乎全部来自 XC（实测 ≈ −1.93 Ha；ρ_c 不进 Hartree）。

    数值随 KB 结构因子修复而变（wave-2/12：−2.45 → −1.93 Ha），故只钉"差来自 XC"的结构
    与量级，不钉末位。
    """
    difference = si_scf_nlcc["energy"] - si_scf_no_nlcc["energy"]
    assert np.isfinite(difference)
    assert difference == pytest.approx(-1.93, abs=0.15)
    # 差几乎全部来自 XC：多出的是芯密度（2×N_eff ≈ 3.4 电子当量的 ρ_c → ε_xc 更负）
    xc_difference = si_scf_nlcc["energy_terms"]["xc"] - si_scf_no_nlcc["energy_terms"]["xc"]
    assert xc_difference == pytest.approx(difference, abs=2e-1)
    assert si_scf_nlcc["energy_terms"]["xc"] < si_scf_no_nlcc["energy_terms"]["xc"]
    # ρ_core 不进 Hartree：Hartree 项只随 ρ_val 的（微小）变化而动，不是量级变化
    hartree_difference = (
        si_scf_nlcc["energy_terms"]["hartree"] - si_scf_no_nlcc["energy_terms"]["hartree"]
    )
    assert abs(hartree_difference) < 0.2


def test_si_scf_core_density_only_enters_xc(si_planewaves):
    """运行期把关：Hartree 收到的 ρ(G) 只含价电子；XC 收到 ρ_val + ρ_core。

    用 ``run_scf`` 的注入点（签名即契约）截获两次调用的实参，单步迭代即可判定。
    """
    hartree_g0 = []
    xc_integral = []

    def spy_vhartree(rho_g, g2):
        hartree_g0.append(complex(rho_g[0]))
        return calc_vhartree(rho_g, g2)

    def spy_exc_vxc(rho_grid):
        xc_integral.append(float(rho_grid.sum()))
        return calc_exc_vxc_lda_pz(rho_grid)

    result = run_scf(
        si_input(), max_iter=1, calc_vhartree=spy_vhartree, calc_exc_vxc=spy_exc_vxc
    )
    volume = result["pws"]["volume"]
    number_of_points = result["pws"]["npt"]
    assert len(hartree_g0) == 1 and len(xc_integral) == 1

    # Hartree：G=0 分量 = N_elec/Ω（不含芯电荷）
    assert hartree_g0[0].real == pytest.approx(8.0 / volume, rel=1e-10)
    assert hartree_g0[0].real != pytest.approx((8.0 + 2.0 * SI_NLCC_NEFF) / volume, rel=1e-3)
    # XC：输入密度网格积分 = N_elec + natom·N_eff（芯密度已叠加）
    assert xc_integral[0] * volume / number_of_points == pytest.approx(
        8.0 + 2.0 * SI_NLCC_NEFF, rel=1e-6
    )


def test_run_scf_without_nlcc_section_matches_nlcc_off(si_pseudopotential, si_scf_no_nlcc, monkeypatch):
    """ONCV 式（PP_NLCC 缺失 → nlcc=None）路径：ρ_total ≡ ρ_val，与 NLCC 关完全一致（不回归）。"""
    assert read_upf(DATA_DIR / "Si_ONCV_PBE-1.0.upf")["nlcc"] is None

    # 同上：``read_upf`` 也在驱动子模块里解析（ADR-0028 包化，替换点打在用它的那一层）。
    driver = importlib.import_module("abk.scf.run_scf._driver")
    monkeypatch.setattr(driver, "read_upf", lambda path: dict(si_pseudopotential, nlcc=None))
    # 即便显式 use_nlcc=True，缺 PP_NLCC 段也只能走 ρ_total = ρ_val
    result = run_scf(si_input(), max_iter=200, tol_drho=1e-8, tol_energy=1e-8, use_nlcc=True)

    # 两条路径逐步完全一致（同一条轨迹，逐位相同；是否收敛与此无关）
    assert result["energy"] == pytest.approx(si_scf_no_nlcc["energy"], rel=1e-12)
    assert result["n_iterations"] == si_scf_no_nlcc["n_iterations"]
    assert np.allclose(result["drho_history"], si_scf_no_nlcc["drho_history"], rtol=1e-10)



# --------------------------------------------------- 驱动步骤函数（wave-4/05 结构分解，单职责）


def test_check_convergence_needs_both_residuals_and_a_previous_energy():
    """收敛判据 = drho < tol **且** |ΔF| < tol；首步无历史能量，一律不判收敛。"""
    assert _check_convergence(1e-12, -9.0, None, 1e-8, 1e-8) is False
    # drho 过线、能量变化未过线
    assert _check_convergence(1e-12, -9.0 + 1e-6, -9.0, 1e-8, 1e-8) is False
    # 能量变化过线、drho 未过线
    assert _check_convergence(1e-6, -9.0 + 1e-12, -9.0, 1e-8, 1e-8) is False
    assert _check_convergence(1e-12, -9.0 + 1e-12, -9.0, 1e-8, 1e-8) is True


def test_calc_drho_is_volume_weighted_l2_norm():
    """drho = sqrt(Ω/npt · Σ Δρ²)/N_e：体积归一化的 L2 残差（不是逐点最大差）。"""
    difference = np.array([3.0, 4.0])
    assert _calc_drho(difference, 2.0, 5.0) == pytest.approx(math.sqrt(2.0 * 25.0) / 5.0, rel=1e-15)


def test_calc_energy_terms_assembles_independent_integrals():
    """各项独立积分（手算对照）：vloc/hartree 用 Ω 与 ρ_val(G)，xc/ρ_vxc 用 Ω/npt。"""
    energy_terms, total_energy, free_energy = _calc_energy_terms(
        rho_g=np.array([1.0, 0.5]),  # ⟨ρ_G|V⟩ 的实部手算：1·2 + 0.5·(−1) = 1.5
        vh_g=np.array([1.0, 1.0]),  # 1·1 + 0.5·1 = 1.5
        vloc_g=np.array([2.0, -1.0]),
        rho_grid=np.array([3.0, 4.0]),  # ρ_val·v_xc：3·1 + 4·0.5 = 5
        rho_total_grid=np.array([1.0, 2.0]),
        exc_grid=np.array([0.5, 0.25]),  # ρ_total·ε_xc：0.5 + 0.5 = 1
        vxc_grid=np.array([1.0, 0.5]),
        volume=8.0,
        cell_volume_per_point=2.0,
        kinetic_energy=1.0,
        nonlocal_energy=2.0,
        band_energy=3.0,
        ewald_energy=4.0,
        entropy=0.5,
        smearing_sigma=0.1,
    )
    assert energy_terms["vloc"] == pytest.approx(8.0 * 1.5, rel=1e-15)
    assert energy_terms["hartree"] == pytest.approx(0.5 * 8.0 * 1.5, rel=1e-15)
    assert energy_terms["xc"] == pytest.approx(2.0 * 1.0, rel=1e-15)
    assert energy_terms["rho_vxc"] == pytest.approx(2.0 * 5.0, rel=1e-15)
    assert set(energy_terms) == {
        "kinetic",
        "vloc",
        "hartree",
        "xc",
        "nonlocal",
        "ewald",
        "band",
        "rho_vxc",
    }
    # E_total = T_s + vloc + hartree + xc + nonlocal + Ewald（band 只是交叉核对，不进总能）
    assert total_energy == pytest.approx(1.0 + 12.0 + 6.0 + 2.0 + 2.0 + 4.0, rel=1e-15)
    assert free_energy == pytest.approx(total_energy - 0.1 * 0.5, rel=1e-15)
    assert energy_terms["band"] == 3.0


def test_calc_band_energy_sums_occupied_prefix_with_k_weights():
    """E_band = Σ_k w_k Σ_{n<nband} f_nk ε_nk（只吃占据非零的前缀带）。"""
    evals_all = [np.array([1.0, 3.0]), np.array([2.0, 5.0])]
    occupations = [np.array([2.0]), np.array([2.0])]
    band_energy = _calc_band_energy(evals_all, occupations, [1, 1], np.array([0.5, 0.5]))
    assert band_energy == pytest.approx(0.5 * 2.0 * 1.0 + 0.5 * 2.0 * 2.0, rel=1e-15)


def test_calc_occupation_fixed_branch_bypasses_smearing_kernel():
    """σ = 0：固定整数占据（每带 2 电子），不调用注入的占据 kernel，无 Fermi 能。"""

    def must_not_be_called(*args, **kwargs):
        raise AssertionError("smearing_sigma=0 不应调用 calc_occ_fermi_entropy")

    evals_all = [np.array([-0.5, 0.1, 0.9]), np.array([-0.4, 0.2, 1.0])]
    occupations, number_of_bands, fermi_energy, entropy = _calc_occupation(
        evals_all, 4, 2, 0.0, "fermi-dirac", np.array([0.5, 0.5]), must_not_be_called
    )
    assert number_of_bands == [2, 2]
    assert fermi_energy is None and entropy == 0.0
    assert [list(values) for values in occupations] == [[2.0, 2.0], [2.0, 2.0]]


def test_occupied_bands_prefix_is_the_single_band_cut():
    """密度与三项能量共用同一"占据非零前缀带"口径（nband 由占据决定，不各写一遍）。"""
    evecs = np.arange(12, dtype=np.float64).reshape(3, 4)  # (ng=3, nbands=4)
    occupations = [np.array([2.0, 2.0, 0.0, 0.0])]
    wfc_sphere, occupied = _occupied_bands([evecs], occupations, [2], 0)
    assert wfc_sphere.shape == (2, 3)
    assert np.array_equal(wfc_sphere, evecs[:, :2].T)
    assert list(occupied) == [2.0, 2.0]


def test_mix_density_returns_new_history_without_touching_input():
    """历史以返回值传递（禁则 1：不就地改跨迭代状态）；超上限从最旧端裁剪。"""
    rho_in = np.array([0.0, 0.0])
    rho_out = np.array([2.0, 4.0])
    old_history = [(np.array([1.0, 1.0]), np.array([1.0, 1.0]))]

    rho_next, history = _mix_density(
        rho_out, rho_in, rho_out - rho_in, old_history, "linear", 0.5, 1, mix_rho
    )

    assert np.allclose(rho_next, rho_in + 0.5 * (rho_out - rho_in))
    assert len(history) == 1 and history[0][0] is rho_out
    assert len(old_history) == 1  # 传入的历史列表未被追加
    assert np.array_equal(old_history[0][0], np.array([1.0, 1.0]))


def test_solve_eigenvalues_honours_injected_diagonalize_kernel():
    """本征求解步骤的注入/策略点：H 由 kinetic + V + KB 装配，对角化走注入的 callable。

    本征求解是**唯一分派点**（wave-4/06）：``DENSE`` 策略才装配 ``ng×ng`` ``H`` 并调
    ``diagonalize_kernel``，``MATRIX_FREE``（生产默认）走 ``hpsi``+RR+Davidson 且**不碰**
    ``diagonalize_kernel``。两条策略共用同一 ``(evals_all, evecs_all)`` 返回契约（差别只是长度）。
    """
    basis = {
        "ng": 2,
        "kinetic": np.array([0.0, 1.0]),
        "sphere_triples": np.array([[0, 0, 0], [1, 0, 0]]),
    }
    seen = []

    def fake_diagonalize(hamiltonian):
        seen.append(np.array(hamiltonian))
        return np.array([-1.0, 2.0]), np.eye(2)

    def forbidden_davidson(*args, **kwargs):
        raise AssertionError("DENSE 策略不应调用矩阵自由的 Davidson 注入点")

    evals_all, evecs_all = _solve_eigenvalues(
        [basis],
        [np.zeros((2, 2))],
        np.zeros(2),
        (2, 1, 1),
        fake_diagonalize,
        None,
        EigensolverStrategy.DENSE,
        1,
        None,
        1.0,
        forbidden_davidson,
    )

    assert len(seen) == 1
    # V(G) 与 KB 全零时 H = δ_ij|G+k|²/2
    assert np.allclose(seen[0], np.diag([0.0, 1.0]))
    assert np.array_equal(evals_all[0], np.array([-1.0, 2.0]))
    assert np.array_equal(evecs_all[0], np.eye(2))
