"""ASE Calculator 自测（任务卡 wave-2/03 §4、wave-2/15、wave-2/16）。

被测：``python/abk/ase.py``。断言：

1. ``calculate`` 返回的单点能 = ``run_scf`` 的能量 × ``HARTREE_TO_EV``（单位只在边界换算）；
2. ``forces`` = ``run_scf`` 的力 × ``HARTREE_TO_EV·BOHR_PER_ANGSTROM``（Hartree/Bohr → eV/Å）；
3. ``stress``：ASE **Voigt 6-矢量 ``[xx, yy, zz, yz, xz, xy]``**、单位 **eV/Å³**
   （Hartree/Bohr³ × ``HARTREE_TO_EV·BOHR_PER_ANGSTROM³``）、符号沿用 ASE 约定
   （拉伸为正，``pressure = −trace/3``）；``implemented_properties`` 含 ``"stress"``；
   且只有请求时才付 12 次 SCF 的代价；
4. 几何 Å 原样进 ``run_scf``（不被二次换算）。

``stress`` 的物理正确性（有限差分应变导数 vs E(V) 压力锚点、h 收敛、立方对称）在
``tests/python/test_stress.py`` 里断言；这里只查 ASE 边界的打包/单位/注入点。

运行（abk-py 环境，需 ase）：
    micromamba run -n abk-py python -m pytest tests/python/test_ase.py
"""

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))

ase = pytest.importorskip("ase", reason="abk.ase 需要 ASE（micromamba install -n abk-py ... ase）")

from ase import Atoms  # noqa: E402

from abk.ase import Calculator, full_to_voigt_stress  # noqa: E402
from abk.scf import BOHR_PER_ANGSTROM, HARTREE_TO_EV, run_scf  # noqa: E402
from abk.scf.stress import calc_stress  # noqa: E402

PP_PATH = REPO_ROOT / "tests" / "data" / "Si.pz-n-nc.UPF"
LATTICE = 5.43  # Å
CUTOFF = 8.0  # Hartree
EV_PER_ANGSTROM3_TO_GPA = 160.21766208  # 1 eV/Å³ = 160.2177 GPa


def si_atoms():
    half = LATTICE / 2.0
    return Atoms(
        "Si2",
        scaled_positions=[[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]],
        cell=[[0.0, half, half], [half, 0.0, half], [half, half, 0.0]],
        pbc=True,
    )


def test_calculator_returns_energy_in_ev():
    atoms = si_atoms()
    atoms.calc = Calculator(cutoff=CUTOFF, pp_path=PP_PATH, scf_options={"tol_drho": 1e-6, "tol_energy": 1e-6})

    energy = atoms.get_potential_energy()
    assert np.isfinite(energy)
    assert energy < 0.0  # 束缚态
    # eV = Ha × 27.2114：与直接跑 run_scf 完全一致（同一份几何、同一套 kernel）
    reference = run_scf(
        {
            "cell": np.asarray(atoms.get_cell()),
            "atoms": {"symbols": list(atoms.get_chemical_symbols()), "positions": atoms.get_positions()},
            "kmesh": [1, 1, 1],
            "cutoff": CUTOFF,
            "xc": "lda_pz",
            "pp_path": str(PP_PATH),
        },
        tol_drho=1e-6,
        tol_energy=1e-6,
    )
    assert energy == pytest.approx(reference["energy"] * HARTREE_TO_EV, rel=1e-12)
    assert atoms.calc.results["free_energy"] == pytest.approx(energy)

    # 完整诊断信息留在计算器上（能量各项、迭代史），方便脚本排查。
    # 注：Gamma-only 固定占据的参考流程在 wave-2/09 修正局域势长尾后没有自洽解
    # （见 tests/python/test_scf.py 模块 docstring），故这里不要求 converged，只核对
    # 电荷守恒与迭代史被完整带回。
    assert atoms.calc.scf_result["charge"] == pytest.approx(8.0, rel=1e-8)
    assert len(atoms.calc.scf_result["drho_history"]) == reference["n_iterations"]
    assert atoms.calc.build_input(atoms)["cutoff"] == CUTOFF


def test_calculator_returns_forces_in_ev_per_angstrom():
    """力：eV/Å = Hartree/Bohr × (27.2114 × 1.8897)，且与直接跑 run_scf 逐分量一致。"""
    atoms = si_atoms()
    atoms.calc = Calculator(cutoff=CUTOFF, pp_path=PP_PATH, scf_options={"tol_drho": 1e-6, "tol_energy": 1e-6})
    positions = atoms.get_positions()
    positions[1, 0] += 0.05  # 位移破对称，避免"零力也过"的假绿
    atoms.set_positions(positions)

    forces = atoms.get_forces()
    assert "forces" in Calculator.implemented_properties
    assert forces.shape == (2, 3)
    assert np.all(np.isfinite(forces))
    assert np.abs(forces).max() > 1e-2  # eV/Å 量级：位移后确实受力

    reference = run_scf(
        {
            "cell": np.asarray(atoms.get_cell()),
            "atoms": {"symbols": list(atoms.get_chemical_symbols()), "positions": atoms.get_positions()},
            "kmesh": [1, 1, 1],
            "cutoff": CUTOFF,
            "xc": "lda_pz",
            "pp_path": str(PP_PATH),
        },
        tol_drho=1e-6,
        tol_energy=1e-6,
    )
    factor = HARTREE_TO_EV * BOHR_PER_ANGSTROM
    np.testing.assert_allclose(forces, reference["forces"] * factor, rtol=0.0, atol=1e-12)
    # 单位换算自检：eV/Å 与 Ha/Bohr 的比值必须正好是 51.4221…，不能被当成 eV/Bohr 或 Ha/Å。
    ratio = np.abs(forces).max() / np.abs(atoms.calc.scf_result["forces"]).max()
    assert ratio == pytest.approx(factor, rel=1e-12)


def test_calculator_stress_voigt_order_and_units():
    """stress：Voigt 序、eV/Å³ 换算、只在请求时计算（注入假内核，不跑 12 次 SCF）。"""
    marker = np.zeros((2,), dtype=int)
    # 每个张量元取值不同（对称矩阵）：一次把 Voigt 序钉死。
    fake_matrix = np.array([[1.0, 2.0, 3.0], [2.0, 4.0, 5.0], [3.0, 5.0, 6.0]])

    def fake_stress(cell, atom_positions, symbols, kmesh, cutoff, xc, pp_path,
                    strain_step=None, scf_options=None):
        marker[0] += 1
        return fake_matrix.copy()

    atoms = si_atoms()
    atoms.calc = Calculator(
        cutoff=CUTOFF, pp_path=PP_PATH, calc_stress_kernel=fake_stress,
        scf_options={"tol_drho": 1e-6, "tol_energy": 1e-6},
    )
    # 1) 只请求能量时不应触发应力计算。
    atoms.get_potential_energy()
    assert marker[0] == 0
    assert "stress" not in atoms.calc.results

    # 2) 请求应力：Voigt 序 [xx, yy, zz, yz, xz, xy] = (1, 4, 6, 5, 3, 2)。
    stress = atoms.get_stress()
    assert marker[0] == 1
    assert stress.shape == (6,)
    factor = HARTREE_TO_EV * BOHR_PER_ANGSTROM**3  # Ha/Bohr³ → eV/Å³
    np.testing.assert_allclose(
        stress, np.array([1.0, 4.0, 6.0, 5.0, 3.0, 2.0]) * factor, rtol=1e-12, atol=0.0
    )
    # 换算因子自检：1 Ha/Bohr³ ≈ 183.63 eV/Å³ ≈ 29421 GPa（不能被当成 eV/Bohr³ 或 Ha/Å³）。
    assert factor == pytest.approx(183.6315, rel=1e-5)
    assert factor * EV_PER_ANGSTROM3_TO_GPA == pytest.approx(29421.0, rel=1e-3)

    # 3) 3x3 → Voigt 的辅助函数与 ASE 自己的打包逐位一致（含非对称输入的平均语义）。
    from ase.stress import full_3x3_to_voigt_6_stress

    for matrix in (fake_matrix, np.arange(9, dtype=np.float64).reshape(3, 3)):
        np.testing.assert_allclose(
            full_to_voigt_stress(matrix), full_3x3_to_voigt_6_stress(matrix),
            rtol=0.0, atol=0.0,
        )


def test_calculator_stress_matches_run_scf_and_eos_anchor():
    """stress：与 ``abk.scf.stress.calc_stress`` 逐位一致，且静水压对上 Γ-only EOS 锚点。"""
    atoms = si_atoms()
    options = {"max_iter": 200, "tol_drho": 1e-11, "tol_energy": 1e-11}
    atoms.calc = Calculator(cutoff=CUTOFF, pp_path=PP_PATH, scf_options=options)

    stress = atoms.get_stress()
    assert "stress" in Calculator.implemented_properties
    assert stress.shape == (6,)
    assert np.all(np.isfinite(stress))
    # 符号约定（ASE：拉伸为正）：Γ-only 欠结合 ⇒ P > 0 ⇒ 对角元为负。
    assert stress[:3].max() < 0.0
    assert stress[:3].sum() / 3.0 < 0.0
    # 非对角元只剩离散残差（实测 |σ_yz| ≈ 2.9e-5 eV/Å³ ≈ 4.7e-3 GPa）。
    assert np.abs(stress[3:]).max() < 1e-4

    direct = calc_stress(
        np.asarray(atoms.get_cell()), atoms.get_positions(), ["Si", "Si"],
        kmesh=[1, 1, 1], cutoff=CUTOFF, xc="lda_pz", pp_path=str(PP_PATH),
        strain_step=1e-3, scf_options=options,
    )
    factor = HARTREE_TO_EV * BOHR_PER_ANGSTROM**3
    np.testing.assert_allclose(stress, full_to_voigt_stress(direct) * factor, rtol=1e-12)

    # 独立锚点：−Tr(σ)/3 是 Γ-only EOS 压力（wave-2/13 记录 ≈ +40 GPa，本配置实测 +38.7）。
    hydrostatic_gpa = -stress[:3].sum() / 3.0 * EV_PER_ANGSTROM3_TO_GPA
    assert hydrostatic_gpa == pytest.approx(40.0, abs=5.0)
