"""NLCC：部分芯密度直接消费、开/关 NLCC 的能量与 XC 装配、缺 PP_NLCC 段回退。

原 ``test_scf.py`` "NLCC" 节的纯搬移；节内夹具 ``si_scf_nlcc`` / ``si_scf_no_nlcc``
（scope="module"）随节保留。共享常量 / helper 见包级 :mod:`conftest`，断言 / 容差一字未改。
"""

import importlib

import numpy as np
import pytest

from abk.io import read_upf
from abk.scf import (
    calc_exc_vxc_lda_pz,
    calc_rho_from_core,
    calc_structure_factor,
    calc_vhartree,
    fft_g_to_grid,
    run_scf,
)

from .conftest import DATA_DIR, si_input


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
