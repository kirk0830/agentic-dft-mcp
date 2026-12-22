"""Ewald 离子-离子能自测（任务卡 wave-2/09；公式来源 docs/tasks/wave-0/10-report-vloc-tail-ewald.md §3）。

被测：``python/adm/scf/ewald.py`` 的 ``calc_ewald_energy``（自由函数，四项配对
``E = ½(Σ_R + Σ_G − Σ_{G=0} − Σ_self)``）。

期望值来源（不是实现自证）：

- **教科书的 Madelung 常数**（与实现无关的独立锚点）：
  简单立方 ``M = 2.8372974794``（``E/ion = −M/2``，``a = 1``、``Z = 1``）、
  NaCl 型 ``M = 1.7475645946``（``E/pair = −M/d``，``d`` = 最近邻距离）；
- **α 无关性**：``α`` 只是分裂宽度，结果必须与它无关（在 ``G_max`` 支撑得住的前提下）；
- **α 选取规则**：报告 §3.4 的截断误差 ``err = 2Q²√(2α/π)·erfc(G_max/2√α) < 1e-7``。

注：α 无关性**需要足够的 ``G_max``**。倒空间求和被截断在 ``G_max = √(2·cutoff_rho)``，
所以同一组 ``α`` 在小 ``cutoff_rho`` 下会显出 ``α`` 依赖（``test_alpha_independence_needs_gmax``
把这条限制钉成显式断言）。α 与 :func:`adm.scf.potential.calc_vloc` 里 ``erf(r)`` 的隐式参数 1
无关，见 ``test_scf.py::test_calc_vloc_erf_parameter_is_not_ewald_alpha``。

运行（abk-py 环境）：
    micromamba run -n abk-py python -m pytest tests/python/test_ewald.py
"""

import importlib
import math
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))

from adm.scf import BOHR_PER_ANGSTROM, calc_ewald_energy  # noqa: E402

#: 文献 Madelung 常数（教科书值，独立于本实现）。
MADELUNG_SIMPLE_CUBIC = 2.8372974794
MADELUNG_ROCK_SALT = 1.7475645946

#: 足够大的电荷密度截断：``G_max = √(2·cutoff_rho) ≈ 24.5``，足以支撑 ``α ∈ [1, 2.9]``。
AMPLE_RHO_CUTOFF = 300.0


def rock_salt_cell(distance):
    """NaCl 型常规立方胞（边长 ``2d``，``d`` = 最近邻距离）。"""
    return np.eye(3) * (2.0 * distance)


def rock_salt_positions(distance):
    """4 个 Na 位（fcc）+ 4 个 Cl 位，坐标单位 = ``d``。"""
    return np.array(
        [
            [0.0, 0.0, 0.0],
            [0.0, 1.0, 1.0],
            [1.0, 0.0, 1.0],
            [1.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
        ]
    ) * distance


def si_diamond_cell():
    """测试基准体系：Si 金刚石 fcc 原胞（Bohr）。"""
    half = 0.5 * 5.43 * BOHR_PER_ANGSTROM
    return np.array(
        [[0.0, half, half], [half, 0.0, half], [half, half, 0.0]], dtype=np.float64
    )


def si_diamond_positions():
    cell = si_diamond_cell()
    return np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]]) @ cell


# --------------------------------------------------------------------------- 教科书锚点


def test_madelung_constant_simple_cubic():
    """``a = 1``、``Z = 1`` 的简单立方：``E/ion = −M/2``（M = 2.8372974794）。"""
    energy = calc_ewald_energy(np.eye(3), np.zeros((1, 3)), [1.0], AMPLE_RHO_CUTOFF)
    madelung = -2.0 * energy
    assert madelung == pytest.approx(MADELUNG_SIMPLE_CUBIC, rel=1e-6)


def test_madelung_constant_rock_salt():
    """NaCl 型（``Z = ±1``）：``E/pair = −M/d``（M = 1.7475645946）。"""
    distance = 2.3
    energy = calc_ewald_energy(
        rock_salt_cell(distance),
        rock_salt_positions(distance),
        [1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0],
        AMPLE_RHO_CUTOFF,
    )
    # 每晶胞 4 个 "离子对"：E_cell = 4 · (−M/d)
    madelung = -energy * distance / 4.0
    assert madelung == pytest.approx(MADELUNG_ROCK_SALT, rel=1e-6)


def test_charge_scaling_is_quadratic():
    """仅 ``Z → λZ`` 时能量按 ``λ²`` 缩放（四项都是双线性配对）。"""
    cell, positions = si_diamond_cell(), si_diamond_positions()
    single = calc_ewald_energy(cell, positions, [4.0, 4.0], AMPLE_RHO_CUTOFF)
    doubled = calc_ewald_energy(cell, positions, [8.0, 8.0], AMPLE_RHO_CUTOFF)
    assert doubled == pytest.approx(4.0 * single, rel=1e-10)


def test_lattice_translation_invariance():
    """整体平移一个晶格矢量不改变离子-离子能（几何只由相对位置决定）。"""
    cell, positions = si_diamond_cell(), si_diamond_positions()
    base = calc_ewald_energy(cell, positions, [4.0, 4.0], AMPLE_RHO_CUTOFF)
    shifted = calc_ewald_energy(cell, positions + cell[0], [4.0, 4.0], AMPLE_RHO_CUTOFF)
    assert shifted == pytest.approx(base, rel=1e-10)


# --------------------------------------------------------------------------- α 无关性


@pytest.mark.parametrize("alpha_pair", [(1.0, 2.5), (1.5, 2.5), (0.8, 2.9)])
def test_alpha_independence_with_ample_gmax(alpha_pair):
    """``α`` 是分裂宽度而非物理参数：同一几何、不同 ``α`` 的 Ewald 能必须一致。

    ``cutoff_rho = 300`` ⇒ ``G_max ≈ 24.5``，实空间半径 ``r_max = 4/√α ≤ 4.5`` Bohr，
    两条求和都被充分支撑，故相对差应在 ``1e-6`` 以下。
    """
    cell, positions, charges = si_diamond_cell(), si_diamond_positions(), [4.0, 4.0]
    low, high = (
        calc_ewald_energy(cell, positions, charges, AMPLE_RHO_CUTOFF, alpha=value)
        for value in alpha_pair
    )
    assert low == pytest.approx(high, rel=1e-6)
    # 绝对值落在离子-离子能的物理量级（8 个价电荷 / 小原胞 ⇒ 数个 Hartree）
    assert -20.0 < low < 0.0


def test_alpha_independence_needs_gmax():
    """限制（显式记录，不是缺陷）：倒空间被截断在 ``G_max``，``α`` 过大时截断主导结果。

    ``cutoff_rho = 32`` ⇒ ``G_max = 8``：此时 ``α = 2.5`` 的截断误差已远超 ``1e-7`` Hartree
    （报告 §3.4 的判据会拒绝它），因此不能在这个 ``G_max`` 上做 ``α`` 无关性把关。
    默认自动选取的 ``α`` 仍给出与 ``G_max = 24.5`` 一致的结果（见下一用例）。
    """
    cell, positions, charges = si_diamond_cell(), si_diamond_positions(), [4.0, 4.0]
    small = [calc_ewald_energy(cell, positions, charges, 32.0, alpha=a) for a in (1.5, 2.5)]
    assert abs(small[0] - small[1]) > 1e-6  # 断言的是"此处不可用于把关"，不是实现正确性
    error_at_2p5 = (
        2.0 * 64.0 * math.sqrt(2.0 * 2.5 / math.pi) * math.erfc(8.0 / (2.0 * math.sqrt(2.5)))
    )
    assert error_at_2p5 > 1e-7  # 报告 §3.4 的判据确实拒绝 α = 2.5


def test_auto_alpha_selection_matches_cutoff():
    """自动 ``α`` 随 ``G_max`` 变，但给出的能量与充足 ``G_max`` 的结果一致。"""
    cell, positions, charges = si_diamond_cell(), si_diamond_positions(), [4.0, 4.0]
    reference = calc_ewald_energy(cell, positions, charges, AMPLE_RHO_CUTOFF)
    for cutoff_rho in (8.0, 32.0):
        value = calc_ewald_energy(cell, positions, charges, cutoff_rho)
        assert value == pytest.approx(reference, rel=1e-6)


def test_auto_alpha_starts_at_report_initial_value():
    """选取规则从 2.90 起步、每次 −0.10（报告 §3.4；大 ``G_max`` 时第一个候选即满足门限）。"""
    module = importlib.import_module("adm.scf.ewald")
    assert module._select_alpha(1.0, 200.0) == pytest.approx(2.90)
    # 小 G_max 时逐步下降，且落在 0.1 的整数倍网格上
    small = module._select_alpha(8.0, 8.0)
    assert small < 2.90
    steps = (2.90 - small) / 0.10
    assert steps == pytest.approx(round(steps))
    # 该 α 满足报告 §3.4 的误差门限
    error = (
        2.0 * 64.0 * math.sqrt(2.0 * small / math.pi) * math.erfc(8.0 / (2.0 * math.sqrt(small)))
    )
    assert error < 1e-7


def test_auto_alpha_raises_when_gmax_too_small():
    """``G_max`` 小到任何 ``α ≥ 0.1`` 都不满足门限时报错，而不是静默返回坏数。"""
    cell, positions, charges = si_diamond_cell(), si_diamond_positions(), [4.0, 4.0]
    with pytest.raises(ValueError, match="alpha"):
        calc_ewald_energy(cell, positions, charges, 1e-6)


def test_auto_alpha_boundary_step_is_evaluated_at_literal_minimum():
    """浮点累减边界：仅 α=0.10 满足门限时返回字面值 0.10，而不是提前抛错。

    ``Q = 1, G_max = 2.4``：``err(0.2) ≈ 1.05e-4 ≥ 1e-7``（前 28 档全拒绝），
    ``err(0.1) ≈ 4.05e-8 < 1e-7``（边界档 α=0.10 合法）。
    """
    module = importlib.import_module("adm.scf.ewald")
    err_at_0p2 = 2.0 * math.sqrt(2.0 * 0.2 / math.pi) * math.erfc(2.4 / (2.0 * math.sqrt(0.2)))
    err_at_0p1 = 2.0 * math.sqrt(2.0 * 0.1 / math.pi) * math.erfc(2.4 / (2.0 * math.sqrt(0.1)))
    assert err_at_0p2 >= 1e-7
    assert err_at_0p1 < 1e-7
    selected = module._select_alpha(1.0, 2.4)
    assert selected == 0.10  # 恰为 _ALPHA_MIN 字面值，不是 0.0999…
    assert selected == module._ALPHA_MIN


def test_auto_alpha_boundary_still_raises_when_alpha_0p10_fails():
    """边界档 α=0.10 也不满足门限时仍抛 ValueError（``Q = 1, G_max = 1.0``）。"""
    module = importlib.import_module("adm.scf.ewald")
    err_at_0p1 = 2.0 * math.sqrt(2.0 * 0.1 / math.pi) * math.erfc(1.0 / (2.0 * math.sqrt(0.1)))
    assert err_at_0p1 >= 1e-7
    with pytest.raises(ValueError, match="alpha"):
        module._select_alpha(1.0, 1.0)


def test_auto_alpha_existing_levels_bitwise_unchanged():
    """边界修复不得改变现行可返回档位的浮点值（逐位钉死累减序列）。"""
    module = importlib.import_module("adm.scf.ewald")
    # 中间档（2.90 − 21 次 0.10 的累减值）
    assert module._select_alpha(8.0, 8.0) == 0.7999999999999984
    # 紧邻边界档的最后成功档（2.90 − 27 次 0.10 的累减值，< 原 0.10 下的边界拒绝）
    assert module._select_alpha(2.0, 4.0) == 0.19999999999999848


# --------------------------------------------------------------------------- 参数校验与集成


def test_argument_validation():
    cell, positions = si_diamond_cell(), si_diamond_positions()
    with pytest.raises(ValueError):  # 晶胞形状
        calc_ewald_energy(np.eye(2), np.zeros((1, 3)), [1.0], 32.0)
    with pytest.raises(ValueError):  # 退化晶胞
        calc_ewald_energy(np.zeros((3, 3)), np.zeros((1, 3)), [1.0], 32.0)
    with pytest.raises(ValueError):  # 位置形状
        calc_ewald_energy(cell, np.zeros((2, 2)), [1.0, 1.0], 32.0)
    with pytest.raises(ValueError):  # 电荷数不匹配
        calc_ewald_energy(cell, positions, [4.0], 32.0)
    with pytest.raises(ValueError):  # α 非正
        calc_ewald_energy(cell, positions, [4.0, 4.0], 32.0, alpha=0.0)


def test_run_scf_ewald_term_matches_direct_call():
    """集成口径：``run_scf`` 用 ``cutoff_rho = 4·cutoff_wfc`` 与 ``Z_a = z_valence`` 调一次。"""
    from adm.io import read_upf
    from adm.scf import run_scf

    # ADR-0028 包化后 ``calc_ewald_energy`` 在驱动子模块里解析（"用在哪打在哪"）。
    driver = importlib.import_module("adm.scf.run_scf._driver")
    captured = []

    def spy(cell, atom_positions, charges, cutoff_rho_hartree, alpha=None):
        captured.append(
            (np.array(cell), np.array(atom_positions), np.array(charges), cutoff_rho_hartree)
        )
        return driver.calc_ewald_energy(
            cell, atom_positions, charges, cutoff_rho_hartree, alpha=None
        )

    data = {
        "cell": si_diamond_cell() / BOHR_PER_ANGSTROM,
        "atoms": {
            "symbols": ["Si", "Si"],
            "positions": [[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]],
            "fractional": True,
        },
        "kmesh": [1, 1, 1],
        "cutoff": 8.0,
        "xc": "lda_pz",
        "pp_path": str(REPO_ROOT / "tests" / "data" / "Si.pz-n-nc.UPF"),
    }
    result = run_scf(data, max_iter=2, calc_ewald=spy)
    assert len(captured) == 1  # 只算一次（几何量，与密度无关）
    cell, atom_positions, charges, cutoff_rho = captured[0]
    assert cutoff_rho == pytest.approx(4.0 * 8.0)  # 模守恒：4× 波函数截断
    z_valence = float(read_upf(data["pp_path"])["header"]["z_valence"])
    assert charges.tolist() == [z_valence, z_valence]
    assert np.allclose(cell, si_diamond_cell(), rtol=1e-12)
    assert np.allclose(atom_positions, si_diamond_positions(), rtol=1e-12)
    assert result["energy_terms"]["ewald"] == pytest.approx(
        calc_ewald_energy(cell, atom_positions, charges, cutoff_rho), rel=1e-12
    )
