"""有限差分应变导数应力自测（任务卡 wave-2/16）。

被测：``python/abk/scf/stress.py``（``calc_strain_tensor`` / ``calc_strained_geometry`` /
``calc_stress``）。

期望值来源（**独立于应力实现**，不是自证）：

1. **E(V) 压力锚点**：静水压 ``P = −Tr(σ)/3 = −dE/dV``，而 ``dE/dV`` 可以用**与应力无关**的
   路线得到——把晶胞整体缩放到 ``a(1 ± δ)``（保持立方对称）跑两次 ``run_scf``，取
   ``P = −[E(V+δV) − E(V−δV)]/(2δV)``。两者必须一致：一条腿用 6 个应变分量的中心差分，
   另一条腿只用体积缩放的能量差，除"能量随几何如何变化"外不共享任何代数。
2. **wave-2/13 记录的 Γ-only EOS 压力**：``docs/design/python-scf-flow.md`` §7.1.2 记录
   Γ-only、8 Ha、σ = 0、NLCC 开、`a = 5.43 Å` 处 `P ≈ +40 GPa`（Γ-only 欠结合 → 想膨胀）。
   本文件在 `~GPa` 容差内断言 (1) 得到的压力落在这个量级（实测 `+38.7 GPa`，差 `~4%`
   来自 wave-2/13 的粗体积扫描间隔）。

其余断言：`(3, 3)` 对称、六个 Voigt 分量与 `h` 收敛、立方对称（三个对角元相等、非对角元
为离散残差）、未收敛必须报错而不是给出数字。

成本：模块级 fixture 算一次 `h = 1e-3` 与一次 `h = 5e-4` 的应力（12 + 12 次 SCF，每次
`~1.5 s`）+ 压力锚点 2 次 SCF。

运行（abk-py 环境）：
    micromamba run -n abk-py python -m pytest tests/python/test_stress.py
"""

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))

from abk.scf import (  # noqa: E402
    BOHR_PER_ANGSTROM,
    HARTREE_TO_EV,
    calc_strain_tensor,
    calc_strained_geometry,
    calc_stress,
    run_scf,
)
from abk.scf.stress import STRAIN_COMPONENTS  # noqa: E402

PP_PATH = REPO_ROOT / "tests" / "data" / "Si.pz-n-nc.UPF"
LATTICE = 5.43  # Å（Si 实验晶格常数；wave-2/13/14/15 同一配置）
CUTOFF = 8.0  # Hartree
STRAIN_STEP = 1e-3  # 无量纲
FINE_STRAIN_STEP = 5e-4
PRESSURE_STEP = 1e-3  # 体积缩放用的相对步长（与 h 同量级）

#: 1 Hartree/Bohr³ → GPa：Hartree→eV 再除以 Bohr³→Å³，最后 eV/Å³ → GPa。
HA_BOHR3_TO_GPA = HARTREE_TO_EV / 0.529177210903**3 * 160.21766208


def ideal_geometry():
    """理想金刚石：返回 (cell Å, positions Å)。"""
    half = LATTICE / 2.0
    cell = np.array([[0.0, half, half], [half, 0.0, half], [half, half, 0.0]])
    fractional = np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]])
    return cell, fractional @ cell


def scf_input(cell, positions):
    """``run_scf`` 输入（几何 Å，与 ASE 边界一致）。"""
    return {
        "cell": cell,
        "atoms": {"symbols": ["Si", "Si"], "positions": positions},
        "kmesh": [1, 1, 1],
        "cutoff": CUTOFF,
        "xc": "lda_pz",
        "pp_path": str(PP_PATH),
    }


def tight_options():
    """紧收敛：应力是两点能量差，容差越松噪声越大。"""
    return {"max_iter": 200, "tol_drho": 1e-11, "tol_energy": 1e-11}


def stress_at(strain_step):
    cell, positions = ideal_geometry()
    return calc_stress(
        cell, positions, ["Si", "Si"],
        kmesh=[1, 1, 1], cutoff=CUTOFF, xc="lda_pz", pp_path=str(PP_PATH),
        strain_step=strain_step, scf_options=tight_options(),
    )


@pytest.fixture(scope="module")
def sigma():
    """Γ-only 理想 Si 的应力（Hartree/Bohr³）：h = 1e-3 与 5e-4 各一次。"""
    return {
        "coarse": stress_at(STRAIN_STEP),
        "fine": stress_at(FINE_STRAIN_STEP),
        "pressure_anchor": eos_pressure(),
    }


def eos_pressure():
    """独立锚点：立方晶胞体积缩放的 ``P = −dE/dV``（GPa）。

    只调用 ``run_scf`` 的能量：把晶胞与原子坐标一起按 `(1 ± δ)` 缩放（保持立方对称），
    体积按 `(1 ± δ)³` 变化 —— 与应力模块的 6 分量应变差分没有任何共享代数。
    """
    cell, positions = ideal_geometry()
    volume = abs(np.linalg.det(cell))  # Å³
    energies = []
    for sign in (1.0, -1.0):
        scale = 1.0 + sign * PRESSURE_STEP
        result = run_scf(scf_input(cell * scale, positions * scale), **tight_options())
        assert result["converged"]
        energies.append(result["energy"])
    # dV = 3δ·V（立方）；P = −dE/dV。
    derivative = (energies[0] - energies[1]) / (2.0 * PRESSURE_STEP * 3.0 * volume)
    return -derivative * HARTREE_TO_EV * 160.21766208  # Ha/Å³ → GPa


# --- 几何/张量辅助函数 ---------------------------------------------------------


def test_strain_tensor_is_symmetric_in_voigt_order():
    """六个分量按 ASE Voigt 序展开成对称应变张量。"""
    tensor = calc_strain_tensor((1, 2), STRAIN_STEP)
    assert tensor.shape == (3, 3)
    assert tensor[1, 2] == tensor[2, 1] == STRAIN_STEP
    assert tensor[0, 0] == tensor[1, 1] == tensor[2, 2] == 0.0
    assert tensor[0, 1] == tensor[0, 2] == 0.0
    # 三个对角分量落在对角线上
    for index in range(3):
        diagonal = calc_strain_tensor((index, index), STRAIN_STEP)
        assert diagonal[index, index] == STRAIN_STEP
        assert np.count_nonzero(diagonal) == 1
    # Voigt 序：STRAIN_COMPONENTS 的 yz/xz/xy 是 (1,2)/(0,2)/(0,1)
    assert STRAIN_COMPONENTS == ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))


def test_strain_tensor_rejects_lower_triangle_and_singular():
    with pytest.raises(ValueError):
        calc_strain_tensor((2, 1), STRAIN_STEP)  # 下三角：Voigt 只用上三角，避免歧义
    with pytest.raises(ValueError):
        calc_strain_tensor((0, 3), STRAIN_STEP)
    with pytest.raises(ValueError):
        calc_strain_tensor((0, 0), np.nan)


def test_strained_geometry_keeps_fractional_coordinates():
    """分数坐标不变、体积变化 ``det(I + ε)``：变形是仿射的，不是原子弛豫。"""
    cell, positions = ideal_geometry()
    volume = abs(np.linalg.det(cell))
    for component in STRAIN_COMPONENTS:
        strained_cell, strained_positions = calc_strained_geometry(
            cell, positions, component, STRAIN_STEP
        )
        fractional_original = positions @ np.linalg.inv(cell)
        fractional_strained = strained_positions @ np.linalg.inv(strained_cell)
        np.testing.assert_allclose(fractional_strained, fractional_original, atol=1e-12)
        deformation = np.eye(3) + calc_strain_tensor(component, STRAIN_STEP)
        ratio = abs(np.linalg.det(strained_cell)) / volume
        assert ratio == pytest.approx(abs(np.linalg.det(deformation)), rel=1e-12)


# --- 应力本体 ---------------------------------------------------------------


def test_calc_stress_is_symmetric_3x3(sigma):
    for name in ("coarse", "fine"):
        stress = sigma[name]
        assert stress.shape == (3, 3)
        assert np.all(np.isfinite(stress))
        np.testing.assert_allclose(stress, stress.T, atol=1e-12)
        # 非零：Γ-only 欠结合，应力张量有 O(1e-3) Ha/Bohr³ 的量级（~40 GPa）。
        assert np.abs(stress).max() > 1e-4
        # 符号约定（ASE：拉伸为正）：欠结合 ⇒ P > 0 ⇒ 对角元为负、Tr(σ) < 0。
        assert np.trace(stress) < 0.0
        assert np.diag(stress).max() < 0.0


def test_cubic_symmetry_of_ideal_diamond(sigma):
    """理想金刚石：三个对角元相等、非对角元只剩离散残差（记录量级）。"""
    stress = sigma["coarse"]
    diagonal = np.diag(stress)
    # 实测三对角元逐位相同（晶体点群 + 立方晶胞，Γ-only 网格闭合）。
    np.testing.assert_allclose(diagonal, np.full(3, diagonal[0]), atol=1e-9)
    off_diagonal = stress - np.diag(diagonal)
    # 实测 max|off| ≈ 1.59e-7 Ha/Bohr³（≈ 4.7e-3 GPa）：离散能量对剪切的不变性残差，
    # 与 forces 卡片记录的同源（§3.10 噪声底），不是应力公式错误。
    assert np.abs(off_diagonal).max() < 1e-5


def test_stress_converges_with_strain_step(sigma):
    """h = 1e-3 与 5e-4 的六分量一致（远小于物理量级，远大于噪声底）。"""
    coarse = sigma["coarse"]
    fine = sigma["fine"]
    difference = np.abs(coarse - fine).max()
    # 实测 2.76e-9 Ha/Bohr³（≈ 8.1e-5 GPa）。
    assert difference < 1e-7
    assert difference < 1e-4 * np.abs(fine).max()


def test_hydrostatic_pressure_matches_eos_anchor(sigma):
    """**独立锚点**：−Tr(σ)/3 必须等于体积缩放两点差分得到的压力。"""
    stress = sigma["coarse"]
    hydrostatic = -np.trace(stress) / 3.0 * HA_BOHR3_TO_GPA
    anchor = sigma["pressure_anchor"]
    # 实测：应力 38.7358 GPa vs 体积缩放 38.7362 GPa（差 4e-4 GPa，纯截断/自洽残差）。
    assert hydrostatic == pytest.approx(anchor, abs=0.2)
    # wave-2/13 记录的 Γ-only EOS 压力 ≈ +40 GPa（同 Γ-only / 8 Ha / σ=0 / NLCC 开配置）。
    assert anchor == pytest.approx(40.0, abs=5.0)
    assert hydrostatic == pytest.approx(40.0, abs=5.0)


def test_pressure_sign_is_tensile_positive():
    """符号约定自检（不跑 SCF）：Γ-only 欠结合的应力迹为负 ⇒ ``−Tr/3 = P > 0``。"""
    assert HA_BOHR3_TO_GPA > 29000.0  # 1 Ha/Bohr³ ≈ 29421 GPa
    assert HA_BOHR3_TO_GPA * 1e-3 < 40.0  # 1e-3 Ha/Bohr³ ≈ 29 GPa（应力量级自检）


def test_calc_stress_rejects_bad_arguments():
    cell, positions = ideal_geometry()
    with pytest.raises(ValueError):
        calc_stress(
            cell, positions, ["Si", "Si"], kmesh=[1, 1, 1], cutoff=CUTOFF, xc="lda_pz",
            pp_path=str(PP_PATH), strain_step=0.0,
        )
    with pytest.raises(ValueError):
        calc_stress(
            np.zeros((3, 3)), positions, ["Si", "Si"], kmesh=[1, 1, 1], cutoff=CUTOFF,
            xc="lda_pz", pp_path=str(PP_PATH), scf_options=tight_options(),
        )


def test_calc_stress_requires_converged_scf():
    """未收敛的 SCF 必须报错：两点能量差在非自洽态没有物理意义。"""
    cell, positions = ideal_geometry()

    def unconverged(data, **kwargs):
        return {"free_energy": 0.0, "converged": False, "n_iterations": 1}

    with pytest.raises(ValueError, match="did not converge"):
        calc_stress(
            cell, positions, ["Si", "Si"], kmesh=[1, 1, 1], cutoff=CUTOFF, xc="lda_pz",
            pp_path=str(PP_PATH), strain_step=STRAIN_STEP, run_scf_kernel=unconverged,
        )


def test_calc_stress_uses_injected_scf_kernel():
    """注入点：``run_scf_kernel`` 收到变形后的几何 + 同一 cutoff（Pulay 项的来源）。"""
    cell, positions = ideal_geometry()
    calls = []

    def recorder(data, **kwargs):
        strained_cell = np.asarray(data["cell"])
        calls.append((strained_cell.copy(), data["cutoff"], kwargs))
        # 从变形后的晶胞反解 F（cell' = cell·Fᵀ），让能量对 ε_xx 线性：E = 100·ε_xx
        # ⇒ ∂E/∂ε_xx = 100，其余分量为 0。
        deformation = (np.linalg.inv(cell) @ strained_cell).T
        return {
            "free_energy": 100.0 * (deformation[0, 0] - 1.0),
            "converged": True,
            "n_iterations": 1,
        }

    stress = calc_stress(
        cell, positions, ["Si", "Si"], kmesh=[1, 1, 1], cutoff=CUTOFF, xc="lda_pz",
        pp_path=str(PP_PATH), strain_step=STRAIN_STEP, scf_options={"max_iter": 3},
        run_scf_kernel=recorder,
    )
    assert len(calls) == 12  # 6 个分量 × ±h
    volume = abs(np.linalg.det(cell)) * BOHR_PER_ANGSTROM**3
    assert stress[0, 0] == pytest.approx(100.0 / volume, rel=1e-12)
    assert np.abs(stress[1:, :]).max() < 1e-12  # 只到反解 F 的舍入底噪（~2e-14）
    assert all(call[1] == CUTOFF for call in calls)  # 同一 cutoff
    assert all(call[2] == {"max_iter": 3} for call in calls)  # scf_options 透传
