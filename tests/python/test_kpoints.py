"""k 点取样自测（任务卡 wave-2/14；决策依据 ADR-0008 全 MP 无对称约化）。

被测：
- ``python/adm/scf/kpoints.py`` 的 :func:`enumerate_kpoints`（完整 MP 网格 + 等权重）；
- ``python/adm/scf/planewave.py`` 的 :func:`enumerate_planewaves_at_k`（per-k ``|G+k|²/2 ≤ cutoff`` 球）；
- ``python/adm/scf/occupation.py`` 的 k 加权分支（``kweights``，全局 Fermi 能）；
- ``run`` 的 k 循环（per-k 对角化、k 加权密度/能量、全局占据）。

期望值来源（不是实现自证）：

- MP 移位 ``(2m + 1 − n)/(2n)`` 的定义（教科书 Monkhorst-Pack，含网格点数与 ``Σ w_k = 1``）；
- per-k 球：测试内**独立重算** ``G = h·2π inv(cell)ᵀ``、``k = k_frac·2π inv(cell)ᵀ``，在整数立方体
  上暴力枚举 ``|G+k|²/2 ≤ cutoff``，与 kernel 给出的三元组集合逐一比对；
- 自由电子气：``ε(k) = |G+k|²/2`` 解析（无势时 H 对角，最低带 = 最近 G 的 ``|k|²/2``）；
- 密度 k-求和：单平面波 ``|ψ|² ≡ 1/Ω``，故 ``Σ_k w_k Σ_n f|ψ_nk|² = N_e/Ω`` 均匀且 ``∫ρ = N_e``；
- 占据：``Σ_k w_k Σ_n f_nk = N_e``（全局 Fermi 能）；权重为 ``1/nk`` 时加权谱必须与"同一谱不带
  权重"逐位一致（同一套填充/熵公式）；
- **Si 金刚石 E(V)（2×2×2 MP）**：wave-2/13 记录的 Γ-only 欠结合（a₀≈8 Å、P(5.43)≈+40 GPa）在
  k 点后回到 LDA 量级（本卡实测 4 点二次拟合：a₀≈5.41 Å、B≈103 GPa、P(5.43)≈−1 GPa）。
  **宽松物理窗**（2×2×2 + 8 Ha 未完全收敛，不钉实验值）；
- Γ-only 基线：wave-2/12/13 记录的收敛数值（``E(σ=0) = −9.052818928087023 Ha``）在引入 k 循环后
  **逐位不变**（k = 0、w = 1 时代数恒等）。

运行（abk-py 环境）：
    micromamba run -n abk-py python -m pytest tests/python/test_kpoints.py
"""

import itertools
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))

from adm.scf import (  # noqa: E402  (须在 sys.path 修正后导入)
    BOHR_PER_ANGSTROM,
    EigensolverStrategy,
    calc_kb_operator,
    calc_occ_fermi_entropy,
    calc_rho_from_wfc,
    diagonalize,
    enumerate_kpoints,
    enumerate_planewaves,
    enumerate_planewaves_at_k,
    run,
)

DATA_DIR = REPO_ROOT / "tests" / "data"
PP_PATH = DATA_DIR / "Si.pz-n-nc.UPF"

#: 测试基准体系：Si 金刚石，实验晶格常数 5.43 Å。
SI_LATTICE_ANGSTROM = 5.43
#: 与既有 Γ-only 测试同一截断（Hartree）：k 点后仍秒级，且足以让 SCF 自洽。
SI_CUTOFF_HARTREE = 8.0
#: Γ-only 收敛态参考值（wave-2/12 记录、wave-2/14 复现）：σ = 0，NLCC 开，8 Ha。
#: wave-26 S1 默认翻转（``use_symmetry=True``）重钉：Γ-only 也做每步密度对称化 + 力投影，轨迹
#: 改变量级 2.6e-8 Ha（容差内物理等价）。旧全网格值保留作显式 ``use_symmetry=False`` 对照腿。
SI_GAMMA_ENERGY_SIGMA0 = -9.052818953667687
SI_GAMMA_EVALS_SIGMA0 = (-0.19271994547871554, 0.2589023955627061, 0.2589023955627076)
SI_GAMMA_ENERGY_SIGMA0_FULL_GRID = -9.052818928087023
SI_GAMMA_EVALS_SIGMA0_FULL_GRID = (-0.19271994811994145, 0.25890240858825325, 0.25890240858825775)

#: 1 Ha/Bohr³ → GPa（体积模量的单位换算）。
HA_BOHR3_TO_GPA = 27.211386245988 / 0.529177210903**3 * 1.602176634e-19 / 1e-10**3 / 1e9


def diamond_cell(length_angstrom):
    """金刚石结构的 fcc 原胞（行是晶格矢量，Å）。"""
    half = length_angstrom / 2.0
    return np.array(
        [[0.0, half, half], [half, 0.0, half], [half, half, 0.0]], dtype=np.float64
    )


def si_input(cutoff=SI_CUTOFF_HARTREE, lattice=SI_LATTICE_ANGSTROM, kmesh=(1, 1, 1), **overrides):
    """Si 金刚石输入 dict（几何 Å，契约见 adm.scf.input）。"""
    data = {
        "cell": diamond_cell(lattice),
        "atoms": {
            "symbols": ["Si", "Si"],
            "positions": [[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]],
            "fractional": True,
        },
        "kmesh": list(kmesh),
        "cutoff": cutoff,
        "xc": "lda_pz",
        "pp_path": str(PP_PATH),
    }
    data.update(overrides)
    return data


@pytest.fixture(scope="module")
def si_planewaves():
    cell = diamond_cell(SI_LATTICE_ANGSTROM) * BOHR_PER_ANGSTROM
    return enumerate_planewaves(cell, SI_CUTOFF_HARTREE)


def brute_force_sphere(cell_bohr, cutoff_hartree, k_fractional, half):
    """独立参考：在整数立方体上暴力枚举 ``|G+k|²/2 ≤ cutoff`` 的 ``(h1,h2,h3)`` 集合。"""
    reciprocal = 2.0 * np.pi * np.linalg.inv(cell_bohr).T
    k_cart = np.asarray(k_fractional, dtype=np.float64) @ reciprocal
    ranges = [range(-(int(count) + 1), int(count) + 2) for count in half]
    keep = set()
    for triple in itertools.product(*ranges):
        g_cart = np.asarray(triple, dtype=np.float64) @ reciprocal + k_cart
        if 0.5 * float(g_cart @ g_cart) <= cutoff_hartree * (1.0 + 1e-12):
            keep.add(triple)
    return keep


# --------------------------------------------------------------------------- k 点枚举


def test_enumerate_kpoints_mp_shift_and_uniform_weights(si_planewaves):
    """标准 MP 移位 ``(2m+1−n)/(2n)``、点数 ``n1n2n3``、权重全等且 ``Σ w_k = 1``。"""
    reciprocal = si_planewaves["reciprocal"]

    # Γ-only：单点、k = 0、权重 1（既有路径的退化条件）
    gamma = enumerate_kpoints([1, 1, 1], reciprocal)
    assert gamma["nk"] == 1
    assert np.array_equal(gamma["k_fractional"], np.zeros((1, 3)))
    assert np.array_equal(gamma["k_cart"], np.zeros((1, 3)))
    assert gamma["weights"].tolist() == [1.0]

    for kmesh in ([2, 2, 2], [3, 3, 3], [2, 4, 1], [4, 4, 4]):
        grid = enumerate_kpoints(kmesh, reciprocal)
        expected = int(np.prod(kmesh))
        assert grid["kmesh"] == tuple(kmesh)
        assert grid["nk"] == expected
        assert grid["k_fractional"].shape == (expected, 3)
        assert grid["k_cart"].shape == (expected, 3)
        # 权重：全等 1/nk，和为 1（无对称性约化 ⇒ 不可能出现不等权）
        assert np.allclose(grid["weights"], 1.0 / expected, rtol=0.0, atol=0.0)
        assert np.sum(grid["weights"]) == pytest.approx(1.0, abs=1e-14)
        # 每轴的取值必须正好是 (2m+1−n)/(2n)
        for axis, count in enumerate(kmesh):
            expected_axis = (2.0 * np.arange(count) + 1.0 - count) / (2.0 * count)
            assert np.array_equal(np.unique(grid["k_fractional"][:, axis]), np.sort(expected_axis))
        # 网格完整且不重复（无对称性约化 ⇒ 点数就是 nk）
        unique = {tuple(np.round(row, 12)) for row in grid["k_fractional"]}
        assert len(unique) == expected
        # 笛卡尔坐标 = 分数坐标 @ 倒格基矢（行 b_i）
        assert np.allclose(grid["k_cart"], grid["k_fractional"] @ reciprocal, atol=1e-15)
        # n 为奇数含 Γ；n 为偶数不含 Γ（标准 MP 的半格移位）
        has_gamma = any(np.allclose(row, 0.0) for row in grid["k_fractional"])
        assert has_gamma == all(count % 2 == 1 for count in kmesh)


def test_enumerate_kpoints_rejects_bad_mesh(si_planewaves):
    reciprocal = si_planewaves["reciprocal"]
    with pytest.raises(ValueError):
        enumerate_kpoints([2, 2], reciprocal)
    with pytest.raises(ValueError):
        enumerate_kpoints([2, 0, 2], reciprocal)
    with pytest.raises(ValueError):
        enumerate_kpoints([2, 2, 2], np.zeros((2, 3)))


# --------------------------------------------------------------------------- per-k 平面波球


def test_enumerate_planewaves_at_k_reproduces_gamma_sphere(si_planewaves):
    """``k = 0`` 时 per-k 球与 Γ 球**逐位相同**（既有 Γ-only 路径不回归的前提）。"""
    pws = si_planewaves
    basis = enumerate_planewaves_at_k(
        pws["integer_triples"], pws["g_cart"], SI_CUTOFF_HARTREE, np.zeros(3)
    )
    assert np.array_equal(basis["sphere_index"], pws["sphere_index"])
    assert np.array_equal(basis["sphere_triples"], pws["sphere_triples"])
    assert np.array_equal(basis["kinetic"], pws["kinetic"][pws["sphere_index"]])
    assert np.array_equal(basis["gk_cart"], pws["g_cart"][pws["sphere_index"]])
    assert basis["ng"] == pws["ng"]


def test_enumerate_planewaves_at_k_matches_brute_force_enumeration(si_planewaves):
    """多 k（2×2×2 全网格）：per-k 三元组集合 = 整数立方体上暴力枚举的结果。"""
    pws = si_planewaves
    grid = enumerate_kpoints([2, 2, 2], pws["reciprocal"])
    half = (np.asarray(pws["grid_shape"]) - 1) // 4  # grid_shape = 4·half+1
    for k_fractional, k_cart in zip(grid["k_fractional"], grid["k_cart"]):
        basis = enumerate_planewaves_at_k(
            pws["integer_triples"], pws["g_cart"], SI_CUTOFF_HARTREE, k_cart
        )
        expected = brute_force_sphere(pws["cell"], SI_CUTOFF_HARTREE, k_fractional, half)
        assert {tuple(row) for row in basis["sphere_triples"]} == expected
        assert basis["ng"] == len(expected)
        # 球内每个分量的动能就是解析 |G+k|²/2，且严格在截断内
        shifted = basis["sphere_triples"] @ pws["reciprocal"] + k_cart
        assert np.allclose(basis["kinetic"], 0.5 * np.einsum("ij,ij->i", shifted, shifted),
                           rtol=0.0, atol=1e-14)
        assert np.all(basis["kinetic"] <= SI_CUTOFF_HARTREE * (1.0 + 1e-12))

    # ng 随 k 变（同一截断下不同 k 的球大小不同），且所有 k 都非空
    sizes = {
        enumerate_planewaves_at_k(
            pws["integer_triples"], pws["g_cart"], SI_CUTOFF_HARTREE, k_cart
        )["ng"]
        for k_cart in grid["k_cart"]
    }
    assert len(sizes) > 1


def test_enumerate_planewaves_at_k_free_electron_dispersion(si_planewaves):
    """自由电子气：无势时 ``H = diag(|G+k|²/2)``，最低带 = 最近 G 的 ``|k|²/2``（解析）。"""
    pws = si_planewaves
    grid = enumerate_kpoints([2, 2, 2], pws["reciprocal"])
    for k_cart in grid["k_cart"]:
        basis = enumerate_planewaves_at_k(
            pws["integer_triples"], pws["g_cart"], SI_CUTOFF_HARTREE, k_cart
        )
        evals, evecs = diagonalize(np.diag(basis["kinetic"]))
        assert np.allclose(evals, np.sort(basis["kinetic"]), rtol=0.0, atol=1e-14)
        # 2×2×2 的 MP 移位 k 都在第一布里渊区内（|k| < |b|/2）⇒ 最近 G 是 0
        assert evals[0] == pytest.approx(0.5 * float(k_cart @ k_cart), rel=1e-12)
        assert np.allclose(evecs.conj().T @ evecs, np.eye(basis["ng"]), atol=1e-12)


# --------------------------------------------------------------------------- 密度 k-求和


def test_density_k_sum_is_uniform_and_normalized(si_planewaves):
    """``ρ(r) = Σ_k w_k Σ_n f_nk|ψ_nk|²``：单平面波基下应均匀且 ``∫ρ dr = N_e``。

    ``|ψ_nk|² = 1/Ω``（平面波振幅 1、归一化 ``Σ_G|c|² = 1``），k 相位在模方里消去，故
    ``ρ = Σ_k w_k Σ_n 2/Ω = 8/Ω``——直接检验驱动的 k 加权求和口径（权重和为 1、不重复计数）。
    """
    pws = si_planewaves
    grid_shape = tuple(pws["grid_shape"])
    volume = pws["volume"]
    grid = enumerate_kpoints([2, 2, 2], pws["reciprocal"])
    occupation = np.full(4, 2.0)

    rho = np.zeros(pws["npt"])
    for weight, k_cart in zip(grid["weights"], grid["k_cart"]):
        basis = enumerate_planewaves_at_k(
            pws["integer_triples"], pws["g_cart"], SI_CUTOFF_HARTREE, k_cart
        )
        order = np.argsort(basis["kinetic"], kind="stable")[: occupation.size]
        wfc_g = np.zeros((occupation.size, pws["npt"]), dtype=np.complex128)
        wfc_g[np.arange(occupation.size), basis["sphere_index"][order]] = 1.0
        rho += weight * calc_rho_from_wfc(wfc_g, occupation, volume, grid_shape)

    assert np.allclose(rho, 8.0 / volume, rtol=1e-12)
    assert rho.sum() * volume / rho.size == pytest.approx(8.0, rel=1e-12)


# --------------------------------------------------------------------------- 占据（k 加权）


def test_calc_occ_fermi_entropy_equal_weights_reduce_to_single_spectrum():
    """权重 ``1/nk`` + 相同谱 ⇒ 与单谱调用一致（k 权重只是把同一电荷函数重记一遍）。"""
    spectrum = np.linspace(-0.4, 0.6, 9)
    reference_occupation, reference_mu, reference_entropy = calc_occ_fermi_entropy(
        spectrum, 8.0, 0.05
    )
    occupation, mu, entropy = calc_occ_fermi_entropy(
        np.stack([spectrum, spectrum]), 8.0, 0.05, kweights=[0.5, 0.5]
    )
    assert occupation.shape == (1, 2, spectrum.size)
    for block in occupation[0]:
        assert np.allclose(block, reference_occupation[0, 0], rtol=0.0, atol=1e-14)
    assert mu == pytest.approx(reference_mu, rel=0.0, abs=1e-14)
    assert entropy == pytest.approx(reference_entropy, rel=0.0, abs=1e-14)


def test_calc_occ_fermi_entropy_global_fermi_level_across_k():
    """Fermi 能**跨全部 k 统一**：占据按全局能量排序，而不是各 k 各有一个 μ。"""
    lower_k = np.array([0.0, 0.02])
    upper_k = np.array([0.10, 0.12])
    weights = np.array([0.5, 0.5])
    occupation, mu, entropy = calc_occ_fermi_entropy(
        np.stack([lower_k, upper_k]), 2.0, 0.02, kweights=weights
    )
    stacked = occupation[0].reshape(-1)
    energies = np.concatenate([lower_k, upper_k])

    # 电荷守恒：Σ_k w_k Σ_n occ_nk = N_e（权重只进 k 求和，不乘进返回的占据）
    assert float(np.sum(weights[:, None] * occupation[0])) == pytest.approx(2.0, rel=1e-12)
    # 单一 μ：占据随能量单调不增（跨 k 也成立）；各 k 独立 μ 会破坏这一条
    assert np.all(np.diff(stacked) <= 1e-15)
    assert stacked[0] > stacked[1] > stacked[2] > stacked[3]
    assert energies[2] < mu < energies[1] or energies[1] < mu < energies[2]
    assert entropy > 0.0


def test_calc_occ_fermi_entropy_kweights_ragged_nspin_two():
    """各 k 的 ``ng`` 可不同（ragged）：pad 到统一 nbands + 有效带掩码；``nspin = 2`` 每带每通道容量 1。"""
    spectra = (np.array([-0.3, -0.1, 0.4]), np.array([0.0, 0.2]))
    weights = np.array([0.25, 0.75])
    padded = np.full((2, 2, 3), np.nan)  # nspin = 2 通道
    valid_bands = np.zeros((2, 2, 3), dtype=bool)
    for ispin in range(2):
        for ik, block in enumerate(spectra):
            padded[ispin, ik, : block.size] = block
            valid_bands[ispin, ik, : block.size] = True
    occupation, mu, entropy = calc_occ_fermi_entropy(
        padded, 4.0, 0.05, nspin=2, kweights=weights, valid_bands=valid_bands
    )
    assert occupation.shape == (2, 2, 3)
    assert np.all(occupation[valid_bands] <= 1.0)  # degeneracy = 2/nspin = 1
    assert np.all(occupation[~valid_bands] == 0.0)  # pad 位不贡献
    # 电荷（含通道维）：Σ_s Σ_k w_k Σ_n occ = N_e
    assert float(np.sum(weights[None, :, None] * occupation)) == pytest.approx(4.0, rel=1e-12)
    assert entropy > 0.0

    # 与"把两通道合成单通道（degeneracy = 2）"的等价性：同一 N_e、μ 相同、占据是单通道的一半
    single, mu_single, _ = calc_occ_fermi_entropy(
        padded[0], 4.0, 0.05, kweights=weights, valid_bands=valid_bands[0]
    )
    assert single.shape == (1, 2, 3)
    assert mu == pytest.approx(mu_single, abs=1e-12)
    assert np.allclose(occupation[0], 0.5 * single[0], rtol=0.0, atol=1e-12)

    # 二维谱（nk, nbands）规整成 (1, nk, nbands)：与显式三维张量逐位一致
    square = np.array([[0.0, 0.1], [0.05, 0.15]])
    as_2d, mu_2d, _ = calc_occ_fermi_entropy(square, 2.0, 0.05, kweights=[0.5, 0.5])
    as_3d, mu_3d, _ = calc_occ_fermi_entropy(square[np.newaxis], 2.0, 0.05, kweights=[0.5, 0.5])
    assert as_2d.shape == (1, 2, 2)
    assert np.array_equal(as_2d, as_3d) and mu_2d == mu_3d


def test_calc_occ_fermi_entropy_kweights_reject_bad_input():
    spectra = np.array([[0.0, 0.1], [0.2, 0.3]])
    with pytest.raises(ValueError):  # 权重和不为 1
        calc_occ_fermi_entropy(spectra, 2.0, 0.05, kweights=[0.5, 0.6])
    with pytest.raises(ValueError):  # 权重数 ≠ k 点数
        calc_occ_fermi_entropy(spectra, 2.0, 0.05, kweights=[1.0])
    with pytest.raises(ValueError):  # 负权重
        calc_occ_fermi_entropy(spectra, 2.0, 0.05, kweights=[1.5, -0.5])
    with pytest.raises(ValueError):  # 电子数超 k 平均容量（2 带 × 2 电子）
        calc_occ_fermi_entropy(spectra, 9.0, 0.05, kweights=[0.5, 0.5])


# --------------------------------------------------------------------------- 驱动（k 循环）


@pytest.fixture(scope="module")
def si_gamma_scf():
    """Γ-only（``kmesh=[1,1,1]``）σ = 0 的 SCF：验证 k 循环在 k = 0 处不退化的基线。

    显式 ``eigensolver=DENSE``：本条钉的是 wave-2/12/13 记录的稠密**全谱**基线（逐位比对
    ``ng`` 个本征值）。矩阵自由策略（生产默认，wave-4/06）只给最低 ``nband`` 个本征对，
    其与稠密的物理一致性由 ``tests/python/test_run_matrixfree.py`` 负责。
    """
    return run(
        si_input(),
        max_iter=200,
        tol_drho=1e-8,
        tol_energy=1e-8,
        eigensolver=EigensolverStrategy.DENSE,
    )


def test_run_gamma_only_path_is_unchanged(si_gamma_scf):
    """``kmesh=[1,1,1]``：单 Γ 点、权重 1、``evals``/``occupation`` 仍是**一维数组**。

    默认（``use_symmetry=True``，wave-26 S1 翻转）Γ-only 也走密度对称化 + 力投影，收敛值已重钉
    （ΔE≈2.6e-8 Ha 相对旧全网格，容差内物理等价）；另显式跑 ``use_symmetry=False`` 对照腿钉住
    旧全网格基线（k 循环在 k = 0、w = 1 时代的代数恒等）。
    """
    result = si_gamma_scf
    kpoints = result["kpoints"]
    assert kpoints["nk"] == 1
    assert kpoints["weights"].tolist() == [1.0]
    assert np.array_equal(kpoints["k_cart"], np.zeros((1, 3)))

    assert np.ndim(result["evals"]) == 1  # 单 k 保持一维契约
    assert np.ndim(result["occupation"]) == 1
    assert result["evals"].size == result["pws"]["ng"]

    # 默认 ir-k Γ-only 基线（S1 重钉）
    assert result["converged"] is True
    assert result["energy"] == pytest.approx(SI_GAMMA_ENERGY_SIGMA0, rel=0.0, abs=1e-9)
    assert np.allclose(result["evals"][:3], SI_GAMMA_EVALS_SIGMA0, rtol=0.0, atol=1e-9)
    assert result["charge"] == pytest.approx(8.0, rel=1e-10)
    assert result["occupation"].tolist() == [2.0, 2.0, 2.0, 2.0]

    # 显式全网格对照腿：旧波-2/12 基线（不含任何对称化）
    full = run(si_input(), max_iter=200, tol_drho=1e-8, tol_energy=1e-8,
               eigensolver=EigensolverStrategy.DENSE, use_symmetry=False)
    assert full["converged"] is True
    assert full["energy"] == pytest.approx(SI_GAMMA_ENERGY_SIGMA0_FULL_GRID, rel=0.0, abs=1e-9)
    assert np.allclose(full["evals"][:3], SI_GAMMA_EVALS_SIGMA0_FULL_GRID, rtol=0.0, atol=1e-9)
    assert np.ndim(full["evals"]) == 1


@pytest.mark.slow
def test_run_kmesh_2x2x2_charge_identity_and_shapes():
    """2×2×2（8 k）σ = 0：电荷 8.000000、能量恒等式、per-k 占据与全局电荷守恒。"""
    result = run(
        si_input(kmesh=(2, 2, 2)), max_iter=200, tol_drho=1e-8, tol_energy=1e-8,
        use_symmetry=False,
    )
    kpoints = result["kpoints"]
    terms = result["energy_terms"]

    assert kpoints["nk"] == 8
    assert result["converged"] is True
    assert result["charge"] == pytest.approx(8.0, rel=1e-9)
    assert result["n_electrons"] == 8.0

    # 多 k：每 k 一个数组（各 k 的 ng 可不同），占据之和按 k 权重 = N_e
    assert isinstance(result["evals"], list) and len(result["evals"]) == 8
    assert isinstance(result["occupation"], list) and len(result["occupation"]) == 8
    for evals, occupation in zip(result["evals"], result["occupation"]):
        assert occupation.tolist() == [2.0, 2.0, 2.0, 2.0]
        assert evals.size >= occupation.size
    weighted = sum(
        float(w) * float(np.sum(occupation))
        for w, occupation in zip(kpoints["weights"], result["occupation"])
    )
    assert weighted == pytest.approx(8.0, rel=1e-12)

    # 能量装配（六项）+ 自洽处恒等式（k 加权后仍成立）
    total = sum(terms[key] for key in ("kinetic", "vloc", "hartree", "xc", "nonlocal", "ewald"))
    assert total == pytest.approx(result["energy"], rel=1e-12)
    identity = terms["band"] - terms["hartree"] - terms["rho_vxc"] + terms["xc"] + terms["ewald"]
    assert identity == pytest.approx(result["energy"], abs=1e-6)
    # E_Ewald 是几何量：与 Γ-only 完全相同（与 k 无关）
    assert terms["ewald"] == pytest.approx(
        run(si_input(), max_iter=1)["energy_terms"]["ewald"], rel=1e-12
    )


def test_run_kloop_calls_injection_points_per_k():
    """驱动契约：``calc_kb`` / ``calc_rho`` **逐 k** 调用，``calc_occ_fermi_entropy`` 拿到 k 权重。

    用 ``DENSE`` 策略跑：这里的 ``spy_kb`` 包的是 ``calc_kb_operator``（收 ``volume``、返回
    ``ng×ng``），那是稠密契约。矩阵自由策略的 ``calc_kb`` 契约是 ``(P, C)`` 分解，逐 k 调用
    由 ``test_run_matrixfree.py`` 钉。
    """
    calls = {"kb": 0, "rho": 0, "occ": []}

    def spy_kb(*args, **kwargs):
        calls["kb"] += 1
        return calc_kb_operator(*args, **kwargs)

    def spy_rho(wfc_g, occupation, volume, grid_shape):
        calls["rho"] += 1
        return calc_rho_from_wfc(wfc_g, occupation, volume, grid_shape)

    def spy_occ(
        evals,
        n_electrons,
        smearing_sigma,
        method="fermi-dirac",
        nspin=1,
        kweights=None,
        valid_bands=None,
    ):
        calls["occ"].append(
            (
                np.shape(evals),
                None if kweights is None else np.asarray(kweights),
                None if valid_bands is None else int(np.count_nonzero(valid_bands)),
            )
        )
        return calc_occ_fermi_entropy(
            evals,
            n_electrons,
            smearing_sigma,
            method=method,
            nspin=nspin,
            kweights=kweights,
            valid_bands=valid_bands,
        )

    result = run(
        si_input(kmesh=(2, 2, 2)),
        max_iter=1,
        smearing_sigma=0.02,
        eigensolver=EigensolverStrategy.DENSE,
        calc_kb=spy_kb,
        calc_rho=spy_rho,
        calc_occ_fermi_entropy=spy_occ,
        use_symmetry=False,
    )
    assert calls["kb"] == 8  # KB 逐 k 一次（循环外，几何静态）
    assert calls["rho"] == 8  # 密度逐 k 累加
    assert len(calls["occ"]) == 1  # 每步一次
    # 占据 kernel 拿到的是一张规整张量 (nspin, nk, nbands)：各 k 不同 ng 已 pad 到最大 ng，
    # 真实本征值由 valid_bands 掩码标出（ADR-0025 决策 1）。
    shape, kweights, n_valid = calls["occ"][0]
    assert shape[0] == 1 and shape[1] == 8
    assert kweights is not None and kweights.shape == (8,)
    assert n_valid == sum(evals.size for evals in result["evals"])
    assert shape[2] == max(evals.size for evals in result["evals"])
    assert float(np.sum(kweights)) == pytest.approx(1.0, rel=1e-15)
    assert result["kpoints"]["nk"] == 8


# --------------------------------------------------------------------------- k 并行（wave-2/19）


def _as_blocks(value):
    """单 k 结果是数组、多 k 是 list：统一成可逐块比较的 list。"""
    return value if isinstance(value, list) else [value]


def _assert_results_identical(reference, candidate):
    """两份 ``run`` 结果**逐位**相同（标量 ``==``，数组 ``np.array_equal``）。

    用于"没有真正并行"的路径：``n_workers=1`` 与 ``n_workers > nk``（取 min 后仍串行）。
    """
    for key in ("energy", "free_energy", "entropy", "fermi_energy", "charge"):
        assert candidate[key] == reference[key], key
    for key in reference["energy_terms"]:
        assert candidate["energy_terms"][key] == reference["energy_terms"][key], key
    assert np.array_equal(candidate["forces"], reference["forces"])
    assert np.array_equal(candidate["rho_grid"], reference["rho_grid"])
    assert candidate["drho_history"] == reference["drho_history"]
    assert candidate["energy_history"] == reference["energy_history"]
    reference_evals = _as_blocks(reference["evals"])
    candidate_evals = _as_blocks(candidate["evals"])
    assert len(candidate_evals) == len(reference_evals)
    for candidate_block, reference_block in zip(candidate_evals, reference_evals):
        assert np.array_equal(candidate_block, reference_block)
    for candidate_block, reference_block in zip(
        _as_blocks(candidate["occupation"]), _as_blocks(reference["occupation"])
    ):
        assert np.array_equal(candidate_block, reference_block)


def _assert_results_close(reference, candidate, rtol=1e-11, atol=1e-11):
    """并行 vs 串行：同一 H、同一 k 求和顺序，差异只来自 BLAS 线程数的浮点 ULP。

    worker 里把 OpenBLAS 线程钉到 1（否则 fork 后继承的 BLAS 线程池在子进程里退化，见
    ``driver._k_worker_main``），而父进程的串行路径用默认多线程 BLAS；``eigh`` 在两种线程数下
    给出 ULP 级不同的本征矢（正交变换的求和顺序不同）。实测 2×2×2：``|ΔE| ≤ 2e-15``、
    ``max|Δε| ≤ 3e-14``、``max|Δρ| ≤ 4e-16``、``max|ΔF| ≤ 1e-15``，全部远小于这里的容差。
    对照实验（``OPENBLAS_NUM_THREADS=1`` 让父进程也单线程）下两者**逐位相同**，说明差异
    确实只来自 BLAS 线程数，而不是并行逻辑。
    """

    def close(left, right):
        return np.allclose(left, right, rtol=rtol, atol=atol)

    for key in ("free_energy", "entropy", "charge"):
        assert close(candidate[key], reference[key]), key
    assert close(candidate["energy"], reference["energy"])
    assert (candidate["fermi_energy"] is None) == (reference["fermi_energy"] is None)
    if reference["fermi_energy"] is not None:
        assert close(candidate["fermi_energy"], reference["fermi_energy"])
    for key in reference["energy_terms"]:
        assert close(candidate["energy_terms"][key], reference["energy_terms"][key]), key
    assert close(candidate["forces"], reference["forces"])
    assert close(candidate["rho_grid"], reference["rho_grid"])
    assert close(candidate["drho_history"], reference["drho_history"])
    assert close(candidate["energy_history"], reference["energy_history"])
    reference_evals = _as_blocks(reference["evals"])
    candidate_evals = _as_blocks(candidate["evals"])
    assert len(candidate_evals) == len(reference_evals)
    for candidate_block, reference_block in zip(candidate_evals, reference_evals):
        assert close(candidate_block, reference_block)
    for candidate_block, reference_block in zip(
        _as_blocks(candidate["occupation"]), _as_blocks(reference["occupation"])
    ):
        assert close(candidate_block, reference_block)


@pytest.mark.slow
def test_run_k_parallel_matches_serial_2x2x2():
    """``n_workers=2`` 与串行一致（2×2×2）：能量 / 本征值 / 密度 / 力到 ``1e-11``。

    正确性硬门：worker 用同一个 ``_calc_hamiltonian``（run 内部），``map`` 保序故 k 求和
    顺序不变，串行的势矩阵装配、占据（全局 μ）、混合仍在父进程。残差只剩 BLAS 线程数带来的
    浮点 ULP（见 ``_assert_results_close``）。
    """
    serial = run(
        si_input(kmesh=(2, 2, 2)), max_iter=200, tol_drho=1e-8, tol_energy=1e-8,
        use_symmetry=False,
    )
    parallel = run(
        si_input(kmesh=(2, 2, 2)),
        max_iter=200,
        tol_drho=1e-8,
        tol_energy=1e-8,
        use_symmetry=False,
        n_workers=2,
    )
    assert serial["converged"] is True and parallel["converged"] is True
    assert parallel["n_iterations"] == serial["n_iterations"]
    _assert_results_close(serial, parallel)


@pytest.mark.slow
def test_run_k_parallel_matches_serial_ir_kpoints():
    """``use_symmetry=True``（ir-k 路径，3×3×3 → 4 k）并行与串行一致到 ``1e-11``。"""
    serial = run(
        si_input(kmesh=(3, 3, 3)),
        max_iter=200,
        tol_drho=1e-8,
        tol_energy=1e-8,
        use_symmetry=True,
    )
    parallel = run(
        si_input(kmesh=(3, 3, 3)),
        max_iter=200,
        tol_drho=1e-8,
        tol_energy=1e-8,
        use_symmetry=True,
        n_workers=2,
    )
    assert serial["kpoints"]["nk"] < 27  # ir-k 确实约化了
    assert parallel["kpoints"]["nk"] == serial["kpoints"]["nk"]
    _assert_results_close(serial, parallel)


def test_run_k_parallel_one_worker_degenerates_to_serial():
    """``n_workers=1``（默认）不建进程池：与不传该参数的结果逐位相同。"""
    default = run(si_input(kmesh=(2, 2, 2)), max_iter=3)
    explicit = run(si_input(kmesh=(2, 2, 2)), max_iter=3, n_workers=1)
    _assert_results_identical(default, explicit)


def test_run_k_parallel_worker_count_is_capped_by_nk():
    """``n_workers`` 大于 k 点数时取 ``min``（Γ-only 的 nk = 1 → 单 worker），不崩、结果不变。"""
    serial = run(si_input(), max_iter=3)
    capped = run(si_input(), max_iter=3, n_workers=64)
    _assert_results_identical(serial, capped)


def test_run_rejects_invalid_n_workers():
    """非法 ``n_workers``（0 / 负 / 非整数 / 布尔）报 ``ValueError``，不静默回退。"""
    for bad in (0, -1, 1.5, "2", True):
        with pytest.raises(ValueError):
            run(si_input(), max_iter=1, n_workers=bad)


# --------------------------------------------------------------------------- Si E(V)（关键验收）


def eos_estimators(points):
    """由 E(a) 扫描点估计平衡晶格常数 a₀、体积模量 B 与 P(a=5.43 Å)。

    ``points`` 是 ``[(a_angstrom, energy_hartree), ...]``。对 ``E(a)`` 做过扫描区间的二次拟合
    （凸抛物线的顶点/曲率），体积关系用金刚石 fcc 原胞 ``V = a³/4`` 与 ``dV/da = 3a²/4``。
    """
    lengths = np.array([point[0] for point in points]) * BOHR_PER_ANGSTROM  # Bohr
    energies = np.array([point[1] for point in points])  # Hartree
    curvature, slope, _ = np.polyfit(lengths, energies, 2)
    a0 = -slope / (2.0 * curvature)
    volume0 = a0**3 / 4.0
    bulk_modulus = (
        volume0 * (2.0 * curvature) / (0.75 * a0**2) ** 2 * HA_BOHR3_TO_GPA
    )  # GPa
    target = 5.43 * BOHR_PER_ANGSTROM
    pressure = -(2.0 * curvature * target + slope) / (0.75 * target**2) * HA_BOHR3_TO_GPA
    return a0 / BOHR_PER_ANGSTROM, bulk_modulus, pressure


@pytest.fixture(scope="module")
def si_kpoint_eos():
    """Si 金刚石 E(a)（2×2×2 MP、8 Ha、σ = 0、NLCC 开）：覆盖实验 5.43 Å 两侧的 4 个点。"""
    points = []
    results = []
    for lattice in (5.15, 5.30, 5.45, 5.60):
        result = run(
            si_input(lattice=lattice, kmesh=(2, 2, 2)),
            max_iter=200,
            tol_drho=1e-8,
            tol_energy=1e-8,
            use_symmetry=False,
        )
        points.append((lattice, result["energy"]))
        results.append(result)
    return points, results


@pytest.mark.slow
def test_si_kpoint_eos_is_physical(si_kpoint_eos):
    """**关键验收**：k 点后 Si 的 E(V) 有极小值、曲率为正、a₀/B 回到 LDA 量级、P(5.43)≈0。

    wave-2/13 记录的 Γ-only 病征：``a₀ ≈ 8 Å``（实验 5.43）、``B ≈ 9–34 GPa``（收敛 LDA ≈ 90）、
    ``P(5.43) ≈ +40 GPa``（应 ≈ 0）——欠结合，根因是丢掉了价带色散。本卡 2×2×2 MP 实测
    ``a₀ ≈ 5.41 Å``、``B ≈ 103 GPa``、``P(5.43) ≈ −1 GPa``，与 LDA 文献量级一致。
    断言用**宽松物理窗**（2×2×2 + 8 Ha 未完全收敛，不钉实验值）。
    """
    points, results = si_kpoint_eos
    a0, bulk_modulus, pressure = eos_estimators(points)

    # 各点自洽且内部一致（能量装配正确性的前提，与 EOS 判据独立）
    for result in results:
        assert result["converged"] is True
        assert result["charge"] == pytest.approx(8.0, rel=1e-9)
        terms = result["energy_terms"]
        identity = (
            terms["band"] - terms["hartree"] - terms["rho_vxc"] + terms["xc"] + terms["ewald"]
        )
        assert identity == pytest.approx(result["energy"], abs=1e-6)

    # 极小值落在扫描区间内（实验 5.43 Å；LDA 典型 5.40 Å）
    assert 5.2 <= a0 <= 5.6, f"a0 = {a0}"
    assert a0 == pytest.approx(SI_LATTICE_ANGSTROM, abs=0.25)
    # 正曲率 ⇒ 体弹模量为正，量级与收敛 LDA（≈90 GPa）同阶
    assert 50.0 < bulk_modulus < 250.0, f"B = {bulk_modulus}"
    # 实验晶格处的压强应≈0（Γ-only 在这里是 +40 GPa）
    assert abs(pressure) < 10.0, f"P(5.43) = {pressure}"
    # 极小：中间两点都低于两端（两侧都上升）
    energies = [point[1] for point in points]
    assert min(energies[1:3]) < energies[0] and min(energies[1:3]) < energies[3]


@pytest.mark.slow
def test_si_kmesh_4x4x4_is_converged_with_2x2x2(si_kpoint_eos):
    """k 网格收敛（可选检查）：a = 5.43 Å 处 4×4×4（64 k）与 2×2×2（8 k）总能量之差很小。

    完整 4×4×4 E(V) 扫描（13 点原型）给 a₀ = 5.410 Å（二次）/5.397 Å（BM）、B = 90.6/96.2 GPa、
    P(5.43) = −0.99 GPa，与 2×2×2 的 5.416/5.397 Å、91.6/100.5 GPa、−0.70 GPa 基本一致——即
    8 Ha 基组误差已大于 k 网格误差，2×2×2 足以支撑上面的物理结论。这里只钉**单个几何点**的
    能量收敛（64 k 的单次 SCF 约 7 秒，全扫描不进常规测试）。
    """
    reference_energy = run(
        si_input(kmesh=(2, 2, 2)), max_iter=200, tol_drho=1e-8, tol_energy=1e-8,
        use_symmetry=False,
    )["energy"]
    dense = run(
        si_input(kmesh=(4, 4, 4)), max_iter=200, tol_drho=1e-8, tol_energy=1e-8,
        use_symmetry=False,
    )

    assert dense["kpoints"]["nk"] == 64
    assert dense["converged"] is True
    assert dense["charge"] == pytest.approx(8.0, rel=1e-9)
    terms = dense["energy_terms"]
    identity = terms["band"] - terms["hartree"] - terms["rho_vxc"] + terms["xc"] + terms["ewald"]
    assert identity == pytest.approx(dense["energy"], abs=1e-6)
    # 加密 k 网格只做小幅修正（实测 6.8 mHa），不是量级变化
    assert 0.0 < reference_energy - dense["energy"] < 0.02


@pytest.mark.slow
def test_gamma_only_eos_is_underbound_for_contrast():
    """对照（wave-2/13 的病征）：同一窗口的 Γ-only E(a) 单调下降、P(5.43) 显著为正。

    这条把"k 点修好了欠结合"钉成**可执行的对立证据**：同一套 kernel、同一窗口，只有 k 点不同。
    （Γ-only 的真实极小在 ~8 Å，落在这个窗口之外，故这里只断言单调与正压强。）
    """
    points = []
    for lattice in (5.15, 5.30, 5.45, 5.60):
        result = run(
            si_input(lattice=lattice), max_iter=200, tol_drho=1e-8, tol_energy=1e-8,
            use_symmetry=False,
        )
        assert result["converged"] is True
        points.append((lattice, result["energy"]))

    energies = [point[1] for point in points]
    assert np.all(np.diff(energies) < 0.0)  # 单调下降：区间内没有极小值（欠结合）
    _, _, pressure = eos_estimators(points)
    assert pressure > 20.0  # Γ-only 实测 ≈ +40 GPa
