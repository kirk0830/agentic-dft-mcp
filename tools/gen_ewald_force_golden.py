"""生成 Ewald 离子-离子**力**的 Python 基准（wave-3/16a-2）。

被测实现：``include/adm/scf/ewald.h`` 的 ``calc_force_ewald``。
基准值取 :func:`adm.scf.forces.calc_force_ewald`（wave-2/15 已验收），并做两重交叉校验：

1. **中心差分**：``−[E(R+h)−E(R−h)]/(2h)`` 用 ``adm.scf.ewald.calc_ewald_energy`` 独立复算
   （同一 α / 同一截断），钉死力与能量的一致性（相位/符号/总因子）；
2. **平移不变**：``Σ_a F_a = 0`` 到收敛精度（``|·| < 1e-10``）。

用例与 :mod:`tools.gen_stress_ewald_golden` 的 4 个配置逐字节相同（cell / charges / 分数坐标
/ cutoff / α），便于把「同构型上的能量-应力-力」三套基准互相印证。输出
``tests/data/ewald_force/<case>.txt``（全局力数组；C++ 测试按构型直接比对，与 rank 数无关）。
用法（仓库根目录）::

    micromamba run -n abk-py python tools/gen_ewald_force_golden.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from adm.scf.ewald import _select_alpha, calc_ewald_energy  # noqa: E402
from adm.scf.forces import calc_force_ewald  # noqa: E402

OUTPUT_DIR = REPO_ROOT / "tests" / "data" / "ewald_force"

#: 中心差分步长（Bohr）。力 ~ O(1) Hartree/Bohr，h = 1e-5 给舍入底 ~1e-11、O(h²) 误差 ~1e-8。
FD_STEP = 1.0e-5
#: 力 vs 能量中心差分的一致性判据（远大于实测 ~1e-10，远小于任何符号/相位错的 O(1)）。
FD_TOLERANCE = 1.0e-7
#: 平移不变判据（Σ_a F_a = 0 到收敛精度）。
SUM_TOLERANCE = 1.0e-10


def cubic_cell():
    return 8.0 * np.eye(3)


def triclinic_cell():
    return np.array([[4.0, 0.0, 0.0], [0.6, 5.0, 0.0], [0.2, 0.4, 6.5]])


def compact_cell():
    return np.array([[3.2, 0.0, 0.0], [0.4, 3.8, 0.0], [0.1, 0.3, 4.1]])


def neutral_cell():
    return 6.0 * np.eye(3)


def origin_positions(cell, _charges):
    return np.zeros((1, 3)) @ cell


def triclinic_positions(cell, _charges):
    fractional = np.array([[0.0, 0.0, 0.0], [0.173, 0.361, 0.529], [0.611, 0.107, 0.883]])
    return fractional @ cell


def compact_positions(cell, _charges):
    fractional = np.array([[0.05, 0.1, 0.15], [0.55, 0.45, 0.6]])
    return fractional @ cell


def neutral_positions(cell, _charges):
    fractional = np.array([[0.1, 0.2, 0.3], [0.6, 0.55, 0.5]])
    return fractional @ cell


#: 与 gen_stress_ewald_golden.py 的 CASES 同构型（cell/charges/positions/cutoff/alpha）。
CASES = (
    {
        "name": "cubic_symmetric",
        "cell": cubic_cell,
        "charges": (4.0,),
        "positions": origin_positions,
        "cutoff": 8.0,
        "alpha": None,  # 生产路径：adm.scf.ewald._select_alpha
    },
    {
        "name": "triclinic_general",
        "cell": triclinic_cell,
        "charges": (4.0, 3.0, 5.0),
        "positions": triclinic_positions,
        "cutoff": 10.0,
        "alpha": None,
    },
    {
        "name": "compact_triclinic",
        "cell": compact_cell,
        "charges": (2.0, 1.0),
        "positions": compact_positions,
        "cutoff": 6.0,
        "alpha": 0.3,  # 显式 α：把实空间壳层推到 erfc(√α r) 可分辨
    },
    {
        "name": "neutral_two_sites",
        "cell": neutral_cell,
        "charges": (2.0, -2.0),
        "positions": neutral_positions,
        "cutoff": 6.0,
        "alpha": 0.3,  # Q = 0 ⇒ 背景项精确为 0；实空间仍非空
    },
)


def format_double(values):
    return " ".join(f"{float(value):.17g}" for value in np.asarray(values, dtype=np.float64).ravel())


def finite_difference_force(cell, positions, charges, cutoff, alpha):
    """力的中心差分（对每个原子每个笛卡尔分量），能量走 ``calc_ewald_energy``。"""
    force = np.zeros_like(positions)
    for atom in range(positions.shape[0]):
        for coordinate in range(3):
            plus = positions.copy()
            plus[atom, coordinate] += FD_STEP
            minus = positions.copy()
            minus[atom, coordinate] -= FD_STEP
            energy_plus = calc_ewald_energy(cell, plus, charges, cutoff, alpha=alpha)
            energy_minus = calc_ewald_energy(cell, minus, charges, cutoff, alpha=alpha)
            force[atom, coordinate] = -(energy_plus - energy_minus) / (2.0 * FD_STEP)
    return force


def build_case(case):
    cell = np.asarray(case["cell"](), dtype=np.float64)
    charges = np.asarray(case["charges"], dtype=np.float64)
    positions = np.asarray(case["positions"](cell, charges), dtype=np.float64)
    volume = float(abs(np.linalg.det(cell)))
    alpha = case["alpha"]
    if alpha is None:
        alpha = _select_alpha(float(charges.sum()), math.sqrt(2.0 * float(case["cutoff"])))

    force = np.asarray(calc_force_ewald(cell, positions, charges, case["cutoff"], alpha=alpha))
    assert force.shape == positions.shape, f"{case['name']}: force shape {force.shape}"
    assert np.all(np.isfinite(force)), f"{case['name']}: force 含非有限值"

    # 交叉校验 ①：力 vs 能量中心差分。
    fd_force = finite_difference_force(cell, positions, charges, case["cutoff"], alpha)
    fd_gap = float(np.max(np.abs(force - fd_force)))
    assert fd_gap < FD_TOLERANCE, (
        f"{case['name']}: calc_force_ewald vs 能量中心差分 {fd_gap:.3e} >= {FD_TOLERANCE:.1e}"
    )
    # 交叉校验 ②：平移不变 Σ_a F_a = 0。
    force_sum = force.sum(axis=0)
    sum_gap = float(np.max(np.abs(force_sum)))
    assert sum_gap < SUM_TOLERANCE, f"{case['name']}: ΣF {sum_gap:.3e} >= {SUM_TOLERANCE:.1e}"
    return positions, charges, volume, alpha, force, fd_force, force_sum, fd_gap


def write_case(case):
    positions, charges, volume, alpha, force, fd_force, force_sum, fd_gap = build_case(case)
    natom = positions.shape[0]
    lines = [
        "version 1",
        f"case {case['name']}",
        "reference python_force_ewald_term_finite_difference",
        f"natom {natom}",
        f"volume {volume:.17g}",
        f"cutoff {float(case['cutoff']):.17g}",
        f"alpha {alpha:.17g}",
        f"total_charge {float(charges.sum()):.17g}",
        "force_ewald " + str(force.size) + " " + format_double(force),
        "force_ewald_finite_difference " + str(fd_force.size) + " " + format_double(fd_force),
        "force_ewald_sum 3 " + format_double(force_sum),
    ]
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / f"{case['name']}.txt"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(
        f"wrote {path.relative_to(REPO_ROOT)}  (natom={natom}, alpha={alpha:.4g}, "
        f"Q={float(charges.sum()):.4g})"
    )
    print(f"  max|force|             = {np.max(np.abs(force)):.3e}")
    print(f"  max|force-fd|          = {fd_gap:.3e}")
    print(f"  max|ΣF|                = {np.max(np.abs(force_sum)):.3e}")


def main():
    for case in CASES:
        write_case(case)
    return 0


if __name__ == "__main__":
    sys.exit(main())
