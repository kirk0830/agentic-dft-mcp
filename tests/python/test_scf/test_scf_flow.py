"""SCF 流程：Si 金刚石电荷 / 能量装配自洽与球贝塞尔函数极限。

原 ``test_scf.py`` "SCF 流程" 节的纯搬移；共享夹具见包级 :mod:`conftest`。
"""

import numpy as np
import pytest

from adm.scf import calc_spherical_bessel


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
    # ADR-0052 D3：l≥2 已支持（旧「只 l=0,1」scope 作废，新级数/递推分支取代硬拒）。
    # 逐值对 scipy 的 l=0..20 交叉验证见 test_bessel_general.py。
    j2 = calc_spherical_bessel(2, x)
    assert np.all(np.isfinite(j2))
    assert j2[0] == pytest.approx(0.0)
