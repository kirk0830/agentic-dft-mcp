"""Hellmann-Feynman 解析力自测（任务卡 wave-2/15）。

被测：``python/adm/scf/forces.py``（``calc_force_local`` / ``calc_force_nonlocal`` /
``calc_force_ewald`` / ``calc_force_nlcc`` / ``calc_forces``）与 ``run`` 的 ``forces`` 注入点。

期望值来源（**不是实现自证**）：中心差分的能量导数是独立于解析推导的数值锚点。
本文件把每条力的解析式与其对应能量项的**冻结场有限差分**对照：

    F_a = −dE/dR_a ≈ −[E(R_a + h) − E(R_a − h)] / (2h),  h ≈ 1e-4 Å

- ``local``：``E_loc = Ω Re⟨ρ_val|V_loc(S)⟩``，``ρ_val`` 冻结（原子初猜密度，物理量级）；
- ``nlcc``：``E_xc`` 的芯密度部分 ``= Ω Re⟨v_xc|ρ_core(S)⟩``，``v_xc`` 冻结；
- ``ewald``：直接差分 :func:`adm.scf.ewald.calc_ewald_energy`（教材级能量，已验证）；
- ``nonlocal``：直接差分 :func:`adm.scf.kb.calc_kb_operator` 的能量期望
  ``Σ_k w_k Σ_n f_nk⟨ψ_nk|V_KB(R)|ψ_nk⟩``（``ψ`` 冻结的随机归一化系数即可——导数与被测波函数无关）。

这些冻结场差分检验的是"导数公式对不对"，与自洽与否无关，故可以在原子初猜密度上做（毫秒级）。
自洽性（隐式项在自洽点相消）由 ``test_forces_match_finite_difference_*`` 的全 SCF 差分覆盖。

单位：模块内部一律 Hartree / Bohr；断言里换算到 eV/Å（``EV_PER_HARTREE_BOHR``）便于阅读。

关于"理想位力为零"：标准 Monkhorst-Pack 移位网格在**偶数** ``n`` 下不闭合于 fcc 点群
（``n1·n2·n3 = 8`` 的网格只保持 12/48 个操作，见 ``python/adm/scf/kpoints.py`` 的约定说明，
本文件 ``test_mp_mesh_with_even_n_breaks_cubic_symmetry`` 钉住这条事实），所以偶数网格上理想
金刚石结构的"残力"是**离散能量泛函**的对称性破缺（~1e-2 eV/Å），与力公式无关。故对称零
断言只在 Γ-only（``1×1×1``，点群闭合）上做。

运行（abk-py 环境）：
    micromamba run -n abk-py python -m pytest tests/python/test_forces.py
"""

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))

from adm.io import read_upf  # noqa: E402
from adm.scf import (  # noqa: E402
    BOHR_PER_ANGSTROM,
    HARTREE_TO_EV,
    calc_ewald_energy,
    calc_exc_vxc_lda_pz,
    calc_force_ewald,
    calc_force_local,
    calc_force_nlcc,
    calc_force_nonlocal,
    calc_forces,
    calc_kb_operator,
    calc_rho_from_atomic,
    calc_rho_from_core,
    calc_structure_factor,
    calc_vloc,
    enumerate_kpoints,
    enumerate_planewaves,
    enumerate_planewaves_at_k,
    fft_g_to_grid,
    fft_grid_to_g,
    run,
)

PP_PATH = REPO_ROOT / "tests" / "data" / "Si.pz-n-nc.UPF"
LATTICE = 5.43  # Å（Si 实验晶格常数）
CUTOFF = 8.0  # Hartree（wave-2/14 能量验证用同一截断）
DISPLACEMENT = 0.05  # Å，位移原子 1 沿 x
FD_STEP = 1e-4  # Å，中心差分步长（任务卡要求 ~1e-4 Å）

#: 1 Hartree/Bohr = 27.2114 eV / (1/1.8897 Å) —— 力的 I/O 边界换算因子。
EV_PER_HARTREE_BOHR = HARTREE_TO_EV * BOHR_PER_ANGSTROM

#: 解析力 vs 冻结场有限差分：实测吻合到 ~1e-6 eV/Å（双精度差分的舍入底噪）。
TERM_FD_TOLERANCE = 1e-5
#: 总力 vs 全 SCF 差分：实测吻合到 ~1e-9 eV/Å，任务卡要求 ~1e-3。
TOTAL_FD_TOLERANCE = 1e-3


def ideal_positions_bohr():
    """理想金刚石的两个 Si 原子（Bohr），原子 1 在四面体间隙。"""
    half = LATTICE / 2.0
    frac = np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]])
    cell_ang = np.array([[0.0, half, half], [half, 0.0, half], [half, half, 0.0]])
    return frac @ (cell_ang * BOHR_PER_ANGSTROM)


def displaced_positions_bohr():
    """原子 1 沿 x 位移 0.05 Å（打破对称，力不再为零）。"""
    positions = ideal_positions_bohr()
    positions[1, 0] += DISPLACEMENT * BOHR_PER_ANGSTROM
    return positions


def make_input(positions_bohr, kmesh=(1, 1, 1)):
    """``run`` 输入（几何按 Å 传入，与 ASE 边界一致）。"""
    half = LATTICE / 2.0
    return {
        "cell": np.array([[0.0, half, half], [half, 0.0, half], [half, half, 0.0]]),
        "atoms": {"symbols": ["Si", "Si"], "positions": positions_bohr / BOHR_PER_ANGSTROM},
        "kmesh": list(kmesh),
        "cutoff": CUTOFF,
        "xc": "lda_pz",
        "pp_path": str(PP_PATH),
    }


def run_reference_scf(positions_bohr, kmesh=(1, 1, 1)):
    """紧收敛的全网格参考 SCF（差分对噪声敏感，容差取到 1e-11）。

    显式 ``use_symmetry=False``：本文件的力/平移不变性/偶数网格断缺事实都按全 MP 网格采集
    （wave-26 S1 默认翻转后 driver 默认走 ir-k）。
    """
    return run(
        make_input(positions_bohr, kmesh),
        max_iter=200,
        tol_drho=1e-11,
        tol_energy=1e-11,
        use_symmetry=False,
    )


def central_difference(energy_of_positions, positions, atom, axis, step_bohr):
    """``−(E₊ − E₋)/(2h)``，返回 Hartree/Bohr。"""
    plus = positions.copy()
    plus[atom, axis] += step_bohr
    minus = positions.copy()
    minus[atom, axis] -= step_bohr
    return -(energy_of_positions(plus) - energy_of_positions(minus)) / (2.0 * step_bohr)


@pytest.fixture(scope="module")
def frozen():
    """冻结场分项差分所需的公共量（赝势、平面波球、FFT 网格、原子初猜密度）。"""
    pseudopotential = read_upf(PP_PATH)
    mesh = pseudopotential["mesh"]
    pws = enumerate_planewaves(make_input(ideal_positions_bohr())["cell"] * BOHR_PER_ANGSTROM, CUTOFF)
    volume = pws["volume"]
    g_cart = pws["g_cart"]
    g_norm = np.linalg.norm(g_cart, axis=1)
    unit_factor = np.ones(pws["npt"], dtype=np.complex128)
    positions = displaced_positions_bohr()
    structure_factor = calc_structure_factor(g_cart, positions)
    # 局域势与芯密度的"单原子形状因子"（S ≡ 1），晶体的 G 表象量 = 形状因子 × S(G)。
    vloc_form_factor = calc_vloc(
        g_cart, unit_factor, mesh["r"], mesh["rab"], pseudopotential["local"], volume,
        float(pseudopotential["header"]["z_valence"]),
    )
    core_form_factor = calc_rho_from_core(
        g_norm, unit_factor, mesh["r"], mesh["rab"], pseudopotential["nlcc"], volume
    )
    # 价密度取原子初猜（物理量级、实空间非负）：微分公式与波函数无关，冻结即可。
    rho_val_g = calc_rho_from_atomic(
        g_norm, structure_factor, mesh["r"], mesh["rab"], pseudopotential["rhoatom"], volume
    )
    rho_core_g = calc_rho_from_core(
        g_norm, structure_factor, mesh["r"], mesh["rab"], pseudopotential["nlcc"], volume
    )
    rho_val_grid = np.real(fft_g_to_grid(rho_val_g, pws["grid_shape"]))
    rho_core_grid = np.real(fft_g_to_grid(rho_core_g, pws["grid_shape"]))
    _, vxc_grid = calc_exc_vxc_lda_pz(rho_val_grid + rho_core_grid)
    return {
        "pseudopotential": pseudopotential,
        "mesh": mesh,
        "pws": pws,
        "volume": volume,
        "g_cart": g_cart,
        "g_norm": g_norm,
        "positions": positions,
        "structure_factor": structure_factor,
        "vloc_form_factor": vloc_form_factor,
        "core_form_factor": core_form_factor,
        "rho_val_g": rho_val_g,
        "vxc_g": fft_grid_to_g(vxc_grid, pws["grid_shape"]),
    }


def test_ideal_positions_forces_vanish():
    """理想金刚石（Gamma-only，点群闭合）：解析力必须为零（< 1e-3 eV/Å）。"""
    result = run_reference_scf(ideal_positions_bohr())
    assert result["converged"]
    forces = result["forces"]
    assert forces.shape == (2, 3)
    assert np.all(np.isfinite(forces))
    # 实测 |F| ≈ 7.6e-4 eV/Å（网格/截断带来的离散泛函残差，见模块 docstring）。
    assert np.abs(forces * EV_PER_HARTREE_BOHR).max() < 1e-3
    # 总力（整体平移自由度）实测 ≈ 8e-4 eV/Å，同样来自离散残差；截断升高时单调变小。
    assert np.abs(forces.sum(axis=0) * EV_PER_HARTREE_BOHR).max() < 5e-3


def test_displaced_atom_force_is_nonzero(frozen):
    """位移几何：力非零，且与 ``run`` 返回的是同一份数据（形状/有限性）。"""
    result = run_reference_scf(frozen["positions"])
    assert result["converged"]
    forces_ev = result["forces"] * EV_PER_HARTREE_BOHR
    assert np.abs(forces_ev).max() > 1e-2  # 明显受力，不是零力的伪实现
    # 金刚石沿 x 位移：只有 x 分量是 O(1)，y/z 仍是对称零附近的残差。
    # 实测 F_x = ±1.4591 eV/Å，F_y = 5.0e-5 / 1.86e-4 eV/Å。
    assert np.abs(forces_ev[:, 0]).min() > 1.0
    assert np.abs(forces_ev[:, 1:]).max() < 1e-3
    assert np.sign(forces_ev[0, 0]) == -np.sign(forces_ev[1, 0])
    # 总力（整体平移自由度）≈ 0：实测 (1.6e-3, 2.4e-4, 2.4e-4) eV/Å，
    # 主要来自 NLCC 的芯密度项（离散/截断残差，见模块 docstring）。
    assert np.abs(forces_ev.sum(axis=0)).max() < 5e-3


def test_force_local_matches_finite_difference(frozen):
    """局域势力 = −d/dR [Ω Re⟨ρ_val|V_loc(S)⟩]（ρ_val 冻结）。"""
    g_cart = frozen["g_cart"]
    positions = frozen["positions"]
    rho_val_g = frozen["rho_val_g"]
    form_factor = frozen["vloc_form_factor"]
    mesh = frozen["mesh"]
    volume = frozen["volume"]
    z_valence = float(frozen["pseudopotential"]["header"]["z_valence"])

    analytic = calc_force_local(positions, g_cart, rho_val_g, form_factor, volume)

    def local_energy(pos):
        structure_factor = calc_structure_factor(g_cart, pos)
        values = calc_vloc(
            g_cart, structure_factor, mesh["r"], mesh["rab"],
            frozen["pseudopotential"]["local"], volume, z_valence,
        )
        return volume * np.real(np.vdot(rho_val_g, values))

    step = FD_STEP * BOHR_PER_ANGSTROM
    for atom in range(2):
        for axis in range(3):
            fd = central_difference(local_energy, positions, atom, axis, step)
            np.testing.assert_allclose(
                analytic[atom, axis] * EV_PER_HARTREE_BOHR, fd * EV_PER_HARTREE_BOHR,
                atol=TERM_FD_TOLERANCE, rtol=0.0,
                err_msg=f"loc force mismatch at atom {atom} axis {axis}",
            )


def test_force_nlcc_matches_finite_difference(frozen):
    """NLCC 力 = −d/dR [Ω Re⟨v_xc|ρ_core(S)⟩]（v_xc 冻结，芯密度刚性跟随原子）。"""
    g_cart = frozen["g_cart"]
    positions = frozen["positions"]
    vxc_g = frozen["vxc_g"]
    core_form_factor = frozen["core_form_factor"]
    mesh = frozen["mesh"]
    volume = frozen["volume"]

    analytic = calc_force_nlcc(positions, g_cart, vxc_g, core_form_factor, volume)

    def nlcc_energy(pos):
        core_g = calc_rho_from_core(
            frozen["g_norm"], calc_structure_factor(g_cart, pos), mesh["r"], mesh["rab"],
            frozen["pseudopotential"]["nlcc"], volume,
        )
        return volume * np.real(np.vdot(vxc_g, core_g))

    step = FD_STEP * BOHR_PER_ANGSTROM
    for atom in range(2):
        for axis in range(3):
            fd = central_difference(nlcc_energy, positions, atom, axis, step)
            np.testing.assert_allclose(
                analytic[atom, axis] * EV_PER_HARTREE_BOHR, fd * EV_PER_HARTREE_BOHR,
                atol=TERM_FD_TOLERANCE, rtol=0.0,
                err_msg=f"nlcc force mismatch at atom {atom} axis {axis}",
            )


def test_force_ewald_matches_finite_difference(frozen):
    """Ewald 离子-离子力 = −d/dR E_ewald（实空间 erfc 项 + 倒空间 |S_Z|² 相位项）。"""
    cell_bohr = make_input(ideal_positions_bohr())["cell"] * BOHR_PER_ANGSTROM
    positions = frozen["positions"]
    charges = np.full(2, float(frozen["pseudopotential"]["header"]["z_valence"]))
    cutoff_rho = 4.0 * CUTOFF

    analytic = calc_force_ewald(cell_bohr, positions, charges, cutoff_rho)

    def ewald_energy(pos):
        return calc_ewald_energy(cell_bohr, pos, charges, cutoff_rho)

    step = FD_STEP * BOHR_PER_ANGSTROM
    for atom in range(2):
        for axis in range(3):
            fd = central_difference(ewald_energy, positions, atom, axis, step)
            np.testing.assert_allclose(
                analytic[atom, axis] * EV_PER_HARTREE_BOHR, fd * EV_PER_HARTREE_BOHR,
                atol=TERM_FD_TOLERANCE, rtol=0.0,
                err_msg=f"ewald force mismatch at atom {atom} axis {axis}",
            )


def _frozen_bands(bases, seed=7):
    """冻结的随机归一化"波函数"：导数公式与 ψ 无关，随机系数即可（但必须同一份）。"""
    rng = np.random.default_rng(seed)
    bands = []
    for basis in bases:
        values = rng.normal(size=(4, basis["ng"])) + 1j * rng.normal(size=(4, basis["ng"]))
        bands.append(values / np.linalg.norm(values, axis=1, keepdims=True))
    return bands


def _nonlocal_fd(frozen, kmesh):
    """非局域力 vs 冻结 ψ 的 KB 能量差分（顺带覆盖 k 点权重求和）。"""
    pseudopotential = frozen["pseudopotential"]
    mesh = frozen["mesh"]
    volume = frozen["volume"]
    positions = frozen["positions"]
    pws = frozen["pws"]
    kpoints = enumerate_kpoints(kmesh, pws["reciprocal"])
    bases = [
        enumerate_planewaves_at_k(pws["integer_triples"], pws["g_cart"], CUTOFF, kpoint)
        for kpoint in kpoints["k_cart"]
    ]
    bands = _frozen_bands(bases)
    occupations = [np.array([2.0, 2.0, 1.0, 1.0]) for _ in bases]

    analytic = calc_force_nonlocal(
        pseudopotential["nonlocal"]["beta"], pseudopotential["nonlocal"]["dij"], positions,
        mesh["r"], mesh["rab"], volume, bands, occupations,
        [basis["gk_cart"] for basis in bases], kpoints["weights"],
    )

    def nonlocal_energy(pos):
        total = 0.0
        for ik, basis in enumerate(bases):
            operator = calc_kb_operator(
                pseudopotential["nonlocal"]["beta"], pseudopotential["nonlocal"]["dij"], pos,
                basis["gk_cart"], mesh["r"], mesh["rab"], volume,
            )
            total += kpoints["weights"][ik] * float(
                np.real(np.einsum("i,ij,jk,ik->", occupations[ik], bands[ik].conj(), operator, bands[ik]))
            )
        return total

    step = FD_STEP * BOHR_PER_ANGSTROM
    for atom in range(2):
        for axis in range(3):
            fd = central_difference(nonlocal_energy, positions, atom, axis, step)
            np.testing.assert_allclose(
                analytic[atom, axis] * EV_PER_HARTREE_BOHR, fd * EV_PER_HARTREE_BOHR,
                atol=TERM_FD_TOLERANCE, rtol=0.0,
                err_msg=f"nonlocal force mismatch at atom {atom} axis {axis} (kmesh {kmesh})",
            )


def test_force_nonlocal_matches_finite_difference(frozen):
    """KB 非局域力（Gamma-only）：becp 投影 + ∂β/∂R_a，逐原子 S(G−G')。"""
    _nonlocal_fd(frozen, (1, 1, 1))


def test_force_nonlocal_sums_over_kpoints(frozen):
    """两个 k 点（权重 0.5）：非局域力按 w_k 求和，不能漏权重或多算。"""
    _nonlocal_fd(frozen, (2, 1, 1))


def test_forces_match_finite_difference_total():
    """总力 vs 全 SCF 中心差分（Gamma-only）：含隐式项在自洽点相消的检验。"""
    positions = displaced_positions_bohr()
    result = run_reference_scf(positions)
    assert result["converged"]
    analytic = result["forces"] * EV_PER_HARTREE_BOHR

    def energy_of_positions(pos):
        return run_reference_scf(pos)["energy"]

    step = FD_STEP * BOHR_PER_ANGSTROM
    # 两个原子都查（x/y 分量各一）：解析式对单个原子的导数错误不会被"总分之和"掩盖。
    for atom, axis in ((1, 0), (1, 1), (0, 0)):
        fd = central_difference(energy_of_positions, positions, atom, axis, step)
        np.testing.assert_allclose(
            analytic[atom, axis], fd * EV_PER_HARTREE_BOHR, atol=TOTAL_FD_TOLERANCE, rtol=0.0,
            err_msg=f"total force mismatch at atom {atom} axis {axis}",
        )


def test_forces_match_finite_difference_with_kpoints():
    """总力 vs 全 SCF 差分（2×2×2 网格）：多 k 点下每项都按 w_k 装配。

    只查原子 1 的 x 分量：2×2×2 的**离散能**在整体平移下只有 ~5e-7 Ha 的不变性（XC 逐点乘积
    在 FFT 网格上的混叠残差，见 ``test_translation_invariance_of_discrete_energy``），而
    ``h = 1e-4`` Å 的两点差分把 5e-7 Ha 放大成 ~1e-1 eV/Å 的噪声——这一档精度由 Γ-only 的
    差分负责（那里残差小两个量级）。
    """
    positions = displaced_positions_bohr()
    result = run_reference_scf(positions, kmesh=(2, 2, 2))
    assert result["converged"]
    analytic = result["forces"] * EV_PER_HARTREE_BOHR

    def energy_of_positions(pos):
        return run_reference_scf(pos, kmesh=(2, 2, 2))["energy"]

    step = FD_STEP * BOHR_PER_ANGSTROM
    fd = central_difference(energy_of_positions, positions, 1, 0, step)
    np.testing.assert_allclose(
        analytic[1, 0], fd * EV_PER_HARTREE_BOHR, atol=TOTAL_FD_TOLERANCE, rtol=0.0,
        err_msg="total force mismatch at atom 1 axis 0 (kmesh 2x2x2)",
    )


def test_translation_invariance_of_discrete_energy():
    """钉住离散泛函的平移不变性水平：两个刚性平移等价的几何必须给同一能量。

    实测残差：Γ-only `~6e-9` Ha（两个配对都是），2×2×2 一组 `3e-9` / 另一组 `4.4e-7` Ha
    ——这是 2×2×2 的 `h = 1e-4` Å 全 SCF 差分在原子 0 上被放大的来源（§3.10）：0.44 µHa 的
    能量残差除以 `2h = 3.8e-4` Bohr 就是 `~1e-1` eV/Å。残差远高于能量自洽精度（`~1e-11` Ha），
    且换 mixer / 换容差给同一位数（不同盆地的自洽态，不是收敛不足）。
    """
    positions = displaced_positions_bohr()
    step = FD_STEP * BOHR_PER_ANGSTROM
    for kmesh, tolerance in (((1, 1, 1), 1e-7), ((2, 2, 2), 2e-6)):
        # (原子 0 移 +h) 与 (原子 1 移 −h) 只差一个整体平移 ⇒ 必须是同一能量。
        shifted = positions.copy()
        shifted[0, 0] += step
        other = positions.copy()
        other[1, 0] -= step
        np.testing.assert_allclose(
            run_reference_scf(shifted, kmesh)["energy"],
            run_reference_scf(other, kmesh)["energy"],
            atol=tolerance, rtol=0.0,
            err_msg=f"discrete energy is not translation invariant at kmesh {kmesh}",
        )


def test_calc_forces_rejects_missing_vxc():
    """有 NLCC 芯密度却没给 v_xc 网格：必须报错而不是静默丢掉那一项。"""
    with pytest.raises(ValueError):
        calc_forces(
            cell=None, atom_positions=None, volume=None, g_cart=None, grid_shape=None,
            rho_val_grid=None, vxc_grid=None, vloc_form_factor=None, core_form_factor=np.zeros(1),
            betas=None, dij=None, mesh_r=None, mesh_rab=None, wfc_bands=None, occupations=None,
            gk_cart=None, kweights=None, charges=None, cutoff_rho_hartree=None,
        )


def test_mp_mesh_with_even_n_breaks_cubic_symmetry():
    """钉住离散泛函的既有事实：偶数 n 的标准 MP 网格不闭合于 fcc 点群。

    这不是力模块的行为，而是 ``kpoints.py`` 的网格约定（ADR-0008，不做对称性约化）的推论：
    ``n = 2`` 的移位网格在 48 个立方操作下只有 12 个把网格映到自身，于是理想金刚石的
    **离散能量**本身沿 (1,1,1) 有个小的线性项，解析力如实反映它（~1e-2 eV/Å）。
    """
    half = LATTICE / 2.0
    cell_bohr = np.array([[0.0, half, half], [half, 0.0, half], [half, half, 0.0]]) * BOHR_PER_ANGSTROM
    reciprocal = 2.0 * np.pi * np.linalg.inv(cell_bohr).T

    def broken_operations(kmesh):
        fractional = enumerate_kpoints(kmesh, reciprocal)["k_fractional"]
        if fractional.shape[0] == 1:
            return 0
        broken = 0
        for permutation in ((0, 1, 2), (1, 2, 0), (2, 0, 1), (0, 2, 1), (2, 1, 0), (1, 0, 2)):
            for signs in ((1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)):
                matrix = np.zeros((3, 3))
                for row, column in enumerate(permutation):
                    matrix[row, column] = signs[row]
                mapped = fractional @ (reciprocal @ matrix.T @ np.linalg.inv(reciprocal))
                delta = mapped[:, None, :] - fractional[None, :, :]
                delta -= np.round(delta)
                if not np.all(np.any(np.abs(delta).max(axis=-1) < 1e-8, axis=1)):
                    broken += 1
        return broken

    assert broken_operations((1, 1, 1)) == 0  # Gamma-only：点群闭合 → 理想位力 ≈ 0
    assert broken_operations((3, 3, 3)) == 0  # 奇数网格：含 Gamma，闭合
    assert broken_operations((2, 2, 2)) > 0  # 偶数网格：只保持部分操作
