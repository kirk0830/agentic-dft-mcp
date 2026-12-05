"""``run_scf`` 的有限温度（Mermin）装配集成测（``smearing_sigma > 0`` 与 ``= 0`` 两条路径）。

原 ``tests/python/test_occupation.py`` 的"SCF 收敛"段（ADR-0028 §3 包化拆分，纯搬移：
断言 / 容差 / 参考数据一字未改）。收敛判据 / 能量记账 / 谱物理判据的期望值来源与体系夹具
（``si_scf_smeared`` / ``si_scf_smeared_gaussian``，module scope 不变）见包级 :mod:`conftest`。

运行（abk-py 环境）：
    micromamba run -n abk-py python -m pytest tests/python/test_occupation/test_scf_smearing.py
"""

import numpy as np
import pytest

from abk.scf import (
    HARTREE_TO_EV,
    EigensolverStrategy,
    calc_occ_fermi_entropy,
    diagonalize,
    run_scf,
)

from .conftest import SI_SMEARING_SIGMA, si_input

# --------------------------------------------------------------------------- SCF 收敛

#: 重构前（bisection）实现的 Si 金刚石 Γ-only σ = 0.02 Ha 收敛值（wave-4/04 改动前采集）。
#: 换求根器 + 张量接口后这些量必须不动（容差见断言）。
PRE_REFACTOR_SI_GAMMA_FD = {
    "energy": -8.9938022757704,
    "free_energy": -9.08510280192704,
    "entropy": 4.56502630783183,
    "fermi_energy": 0.2892505805381834,
}


def test_si_scf_smearing_converges(si_scf_smeared):
    """Γ-only + 分数占据下 Si 金刚石**自洽收敛**（wave-2/09 的 blocker 已解除）。

    修 KB 结构因子（wave-2/12）后 σ = 0 的整数占据分支也收敛（见 ``test_scf.py``），
    展宽仍保留为收敛工具与 kernel 覆盖。
    """
    result = si_scf_smeared
    drho = np.asarray(result["drho_history"])

    assert result["converged"] is True
    assert result["n_iterations"] < 60  # 实测 10 步（修 KB 结构因子前是 14 步）
    assert drho[-1] < 1e-8  # tol_drho
    assert drho[-1] < 1e-4 * drho[0]  # 从初猜的 3.0e-2 一路降到 1e-12，不是平台抖动

    # 电荷守恒：∫ρ_val dr = 8，且占据之和 = 8（分数占据也不能漏电子）
    assert result["n_electrons"] == 8.0
    assert result["charge"] == pytest.approx(8.0, rel=1e-9)
    assert result["occupation"].sum() == pytest.approx(8.0, rel=1e-12)
    assert result["occupation"].shape == result["evals"].shape  # 展宽时占据覆盖全部本征值
    assert np.all(result["occupation"] >= 0.0) and np.all(result["occupation"] <= 2.0)
    # 占据非零的带只是前缀（谱升序），密度累积据此截断而不丢电子
    nonzero = np.count_nonzero(result["occupation"])
    assert np.all(result["occupation"][:nonzero] > 0.0)
    assert np.all(result["occupation"][nonzero:] == 0.0)


def test_si_scf_smearing_matches_pre_refactor_bisection(si_scf_smeared):
    """物理不变：σ > 0 的 SCF 收敛值对重构前 bisection 实现一致（能量/自由能/熵/Fermi 能）。

    快照是 wave-4/04 改动前在**稠密全谱**上采集的（见 :func:`si_scf_smeared` 的策略说明），
    故按原容差（1e-9）原样比对，不重录。
    """
    result = si_scf_smeared
    assert result["fermi_energy"] == pytest.approx(
        PRE_REFACTOR_SI_GAMMA_FD["fermi_energy"], abs=1e-9
    )
    assert result["entropy"] == pytest.approx(PRE_REFACTOR_SI_GAMMA_FD["entropy"], abs=1e-9)
    assert result["energy"] == pytest.approx(PRE_REFACTOR_SI_GAMMA_FD["energy"], abs=1e-9)
    assert result["free_energy"] == pytest.approx(
        PRE_REFACTOR_SI_GAMMA_FD["free_energy"], abs=1e-9
    )


def test_si_scf_smearing_mermin_energy_accounting(si_scf_smeared):
    """Mermin 组装：``F = E − σ·S``、六项装配、自洽处的能量恒等式。"""
    result = si_scf_smeared
    terms = result["energy_terms"]
    sigma = SI_SMEARING_SIGMA

    # 电子的熵为正 ⇒ 自由能低于内部能；E = F + σ·S 是定义关系，必须到舍入精度
    assert result["entropy"] > 0.0
    assert result["free_energy"] < result["energy"]
    assert result["energy"] == pytest.approx(
        result["free_energy"] + sigma * result["entropy"], rel=0.0, abs=1e-12
    )
    # Fermi 能落在谱内，且与占据一致：占据 > 1.5 的态必须在 μ 之下
    fermi_energy = result["fermi_energy"]
    assert result["evals"].min() < fermi_energy < result["evals"].max()
    deep = result["occupation"] > 1.5
    assert np.all(result["evals"][deep] < fermi_energy)

    # 六项装配 = 总能（同一密度、同一套量）
    total = sum(
        terms[key] for key in ("kinetic", "vloc", "hartree", "xc", "nonlocal", "ewald")
    )
    assert total == pytest.approx(result["energy"], rel=1e-12)
    assert terms["kinetic"] > 0.0 and terms["vloc"] < 0.0 and terms["hartree"] > 0.0
    assert terms["xc"] < 0.0 and terms["ewald"] < 0.0

    # 恒等式 E = Σf·ε − E_H − ∫ρ_val·v_xc + E_xc + E_Ewald：自洽处应到 1e-9 Ha 量级
    # （实测 1.9e-11；wave-2/09 的极限环上是 ~1e-2，这正是"真的收敛了"的独立证据）
    identity = terms["band"] - terms["hartree"] - terms["rho_vxc"] + terms["xc"] + terms["ewald"]
    assert identity == pytest.approx(result["energy"], rel=0.0, abs=1e-6)

    # 量级：修 KB 结构因子（wave-2/12）后总能 −9.0528 Ha（wave-2/10 的错误 KB 给 −8.9938 Ha）；
    # 动能实测 ≈ 0.512 Ha/电子
    assert -11.0 < result["energy"] < -8.0
    assert 0.5 < terms["kinetic"] / result["n_electrons"] < 1.5


def test_si_scf_smearing_degenerate_bands_equally_occupied(si_scf_smeared):
    """退化带等占据：Γ25' 三重态（价带索引 1–3）的占据相同 ⇒ 密度不破坏立方对称性。"""
    result = si_scf_smeared
    evals = result["evals"]
    occupation = result["occupation"]

    triplet = evals[1:4]  # 价带 = Γ1（索引 0）+ Γ25' 三重态（索引 1–3）
    assert np.ptp(triplet) < 1e-4  # 三重态在本征值上就是简并的（数值分裂 ~1e-6 Ha）
    assert np.ptp(occupation[1:4]) < 1e-3 * occupation[1]
    assert 1.0 < occupation[1] < 2.0  # 分数量（整数占据下无解，见 docs §6.3）


def test_si_scf_smearing_spectrum_is_physical(si_scf_smeared):
    """**收敛后**的 Γ 谱物理判据（wave-2/12 修 KB 结构因子后的实测值）。

    真实 Si：价带宽 ``Γ1 → Γ25'`` ≈ 12.5 eV（LDA 同量级）、Γ 点直接带隙 ``Γ25' → Γ15c``
    ≈ 3.4 eV 实验 / LDA ≈ 2.5 eV；价带 4 个态（``Γ1`` 单重 + ``Γ25'`` 三重）。

    实测（8 Ha，σ = 0.02）：``Γ1 = −5.42 eV``、``Γ25' = +6.79 eV``、``Γ15c = +8.99 eV``
    ⇒ 价宽 12.22 eV、直接隙 2.20 eV。修复前的 46.0 eV / 12.7 eV（~4 倍）是 KB 秩塌缩
    （``S(G)S*(G')`` 而非 ``S(G−G')``）的下游症状，见
    ``docs/tasks/wave-2/11-report-spectrum-rootcause.md``。
    """
    evals_ev = si_scf_smeared["evals"] * HARTREE_TO_EV
    gamma_1 = evals_ev[0]
    gamma_25 = evals_ev[1]  # 三重态（Γ25'）的最低位；Γ1 → Γ25' 即价带宽度
    gamma_15 = evals_ev[4]  # 最低导带态

    bandwidth = gamma_25 - gamma_1
    direct_gap = gamma_15 - gamma_25

    assert 11.0 < bandwidth < 14.0
    assert 1.8 < direct_gap < 3.0
    # 价带 4 个态：占据 > 0.5 的带数正好是 4（Γ1 满占据 + Γ25' 三重态分数量占据）
    assert np.count_nonzero(si_scf_smeared["occupation"] > 0.5) == 4
    # 带隙内没有束缚态：Fermi 能落在 VBM（索引 3）与 CBM（索引 4）之间，且二者之间无本征值
    fermi_energy_ev = si_scf_smeared["fermi_energy"] * HARTREE_TO_EV
    valence_top = evals_ev[3]
    assert valence_top < fermi_energy_ev < gamma_15
    assert np.count_nonzero((evals_ev > valence_top) & (evals_ev < gamma_15)) == 0


def test_si_scf_smearing_valence_top_is_g0_dominated(si_scf_smeared):
    """``Γ1`` 价带顶是 ``G=0`` 为主的杂化 s 态（修复后 ``|G=0|² ≈ 0.917``）。

    修复前这里是"第 2 个态 ~95% 纯 ``G=0`` 的多余 A1 态"（5 个价态夹 8 电子），那是 KB 秩塌缩
    把反对称芯样组合的排斥漏掉后的 anti-crossing 上分支。修复后该幽灵态消失、``G=0`` 分量
    直接成为 ``Γ1`` 的主成分（真实 Si 的 Γ1 价带本就如此）。

    本条检查的是**本征矢**（``G=0`` 权重），故必须走 ``DENSE``：``diagonalize_kernel`` 是稠密
    策略的注入点，矩阵自由策略的求解器不返回本征矢（只回 ``evals``/密度），也无法与
    ``si_scf_smeared`` 的全谱逐带对齐。
    """
    captured = {}

    def spy_diagonalize(hamiltonian):
        evals, evecs = diagonalize(hamiltonian)
        captured["evals"] = evals
        captured["evecs"] = evecs
        return evals, evecs

    result = run_scf(
        si_input(),
        max_iter=200,
        tol_drho=1e-8,
        tol_energy=1e-8,
        smearing_sigma=SI_SMEARING_SIGMA,
        eigensolver=EigensolverStrategy.DENSE,
        diagonalize_kernel=spy_diagonalize,
    )
    assert result["converged"] is True
    assert np.allclose(captured["evals"], si_scf_smeared["evals"], rtol=0.0, atol=1e-10)

    sphere_index = result["pws"]["sphere_index"]
    g0_local = int(np.where(sphere_index == 0)[0][0])
    g0_weight = np.abs(captured["evecs"][g0_local, :]) ** 2
    assert g0_weight[0] > 0.5  # 实测 0.917：Γ1 以 G=0 为主
    assert g0_weight[1:4].max() < 0.1  # Γ25' 三重态没有 G=0 分量（p 型）
    # 该态满占据（Γ25' 三重态分担剩下 6 个电子）
    assert result["occupation"][0] == pytest.approx(2.0, abs=1e-6)
    assert 1.5 < result["occupation"][1] < 2.0


def test_si_scf_gaussian_smearing_converges(si_scf_smeared_gaussian):
    """Gaussian 展宽同样收敛（另一条热力学自洽分支），电荷与熵关系不变。"""
    result = si_scf_smeared_gaussian
    assert result["converged"] is True
    assert result["drho_history"][-1] < 1e-8
    assert result["charge"] == pytest.approx(8.0, rel=1e-9)
    assert result["occupation"].sum() == pytest.approx(8.0, rel=1e-12)
    assert result["energy"] == pytest.approx(
        result["free_energy"] + SI_SMEARING_SIGMA * result["entropy"], rel=0.0, abs=1e-12
    )


def test_run_scf_smearing_off_keeps_fixed_integer_occupation():
    """``smearing_sigma = 0``（默认）逐位退化为 wave-2/09 的固定整数占据路径。"""
    default = run_scf(si_input(), max_iter=4)
    explicit_zero = run_scf(si_input(), max_iter=4, smearing_sigma=0.0)

    assert default["occupation"].tolist() == [2.0, 2.0, 2.0, 2.0]
    assert default["entropy"] == 0.0
    assert default["fermi_energy"] is None
    assert default["free_energy"] == default["energy"]  # σ = 0 ⇒ F ≡ E
    assert default["drho_history"] == explicit_zero["drho_history"]
    assert default["energy"] == explicit_zero["energy"]


def test_run_scf_calc_occ_fermi_entropy_injection_point():
    """``calc_occ_fermi_entropy`` 是第 8 个 ML 注入点：签名即契约（张量谱 + k 权重 + 有效带掩码）。"""
    calls = []

    def spy_calc_occ_fermi_entropy(
        evals,
        n_electrons,
        smearing_sigma,
        method="fermi-dirac",
        nspin=1,
        kweights=None,
        valid_bands=None,
    ):
        occupation, fermi_energy, entropy = calc_occ_fermi_entropy(
            evals,
            n_electrons,
            smearing_sigma,
            method=method,
            nspin=nspin,
            kweights=kweights,
            valid_bands=valid_bands,
        )
        calls.append(
            (
                np.asarray(evals).shape,
                n_electrons,
                smearing_sigma,
                method,
                occupation.sum(),
                None if valid_bands is None else int(np.count_nonzero(valid_bands)),
            )
        )
        return occupation, fermi_energy, entropy

    result = run_scf(
        si_input(), max_iter=3, smearing_sigma=SI_SMEARING_SIGMA,
        calc_occ_fermi_entropy=spy_calc_occ_fermi_entropy,
    )
    assert len(calls) == 3  # 每步一次
    shape, n_electrons, smearing_sigma, method, total, n_valid = calls[-1]
    assert n_electrons == 8.0
    assert smearing_sigma == SI_SMEARING_SIGMA
    assert method == "fermi-dirac"
    # 单 k 也走 (nspin, nk, nbands) 张量接口；有效带数 = 该 k 的**谱长度**。生产策略
    # （矩阵自由，wave-4/06）只给最低 nband 个本征对，故这里是 nband = ceil(1.4·N_e/2) = 6，
    # 不再是全 ng（返回契约 ng → nband，ADR-0023/0025；occupation kernel 与带数解耦）。
    assert shape == (1, 1, result["evals"].size)
    assert n_valid == result["evals"].size
    assert total == pytest.approx(8.0, rel=1e-12)
