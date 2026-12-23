"""三斜/剪切胞应力 FD 闭环（wave-8/19b：Voigt 对称填充解锁的代表构型）。

**被测**：``adm.validation.validate_stress_fd``（解析应力 ↔ 全 SCF 应变中心差分）在**真有非零
非对角应力**的晶胞上闭合到 ``1e-3`` Hartree/Bohr³——容差按 ADR-0042 D7，**不放宽**。

**构型**：金刚石位 Si 的两原子胞沿 ``a3`` 剪切 0.4 Å（Γ-only / LDA-PZ / 12 Ha）。参考 SCF 54 代
收敛；全 SCF FD 实测 ``max|analytic-fd|`` ≈ ``1.7e-5``（远低于容差，硬截断壳层跳变量级）。
剪切胞的非对角应力非零（``~4e-5`` 量级），故完整 ``(3, 3)`` 对比确实在检查剪切分量，不退化成
只测对角。

**为什么单列一个文件**：``calc_stress_nonlocal_analytic`` 修复前只写 Voigt 上三角，FD harness
比完整 ``(3, 3)`` 时下三角缺 ⑤ 的贡献 ⇒ 剪切胞出现伪偏差（BL-stress-voigt-symmetric-fill）。
本文件除闭环外还断言解析总应力对称：其余六项核天然对称，破缺只来自浮点累加顺序（实测 ``~1e-18``），
故 ``atol`` 取 ``1e-12``；缺项是 ``O(1e-4)``。逐项对称回归见
``tests/python/test_stress_analytic.py`` 与 ``tests/python/test_stress_multispecies.py``。

运行（abk-py 环境；单格约 20 s）：
    micromamba run -n abk-py python -m pytest tests/python/test_stress_triclinic_closed_loop.py -m slow
"""

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))

from adm.validation import validate_stress_fd  # noqa: E402

DATA_DIR = REPO_ROOT / "tests" / "data"
PP_PATH = DATA_DIR / "Si.pz-n-nc.UPF"

#: 与 ``test_stress_analytic.py`` 同档的 FD 口径（容差 1e-3 是 ADR-0042 D7 的裁决，不放宽）。
STRAIN_STEP = 1e-3
LOOP_TOL = 1e-3
TIGHT_SCF = {"max_iter": 300, "tol_drho": 1e-11, "tol_energy": 1e-11, "use_symmetry": False}
#: 解析应力对称归零判据的相对项（house norm ``atol + SYMMETRY_RTOL·|ref|``，卡 B ``assert_close``
#: 同形；复用卡 B ``GOLDEN_RTOL = 1e-10`` 同值，禁重复校准；与 rank 无关，不接 MPI 分档）。
#: A1.7② 实测定档：本机 abk-py 实测对称破缺 ``~1e-18``（模块 docstring 记录）、剪切非对角 O(4e-5) ⇒
#: 选定 1e-10，绝对底 1e-12 仍主导，裕度 ≫3×；FD 闭环 ``LOOP_TOL=1e-3`` 不动（ADR-0042 D7）。
SYMMETRY_RTOL = 1e-10


@pytest.mark.slow
@pytest.mark.timeout(1800)  # pytest.ini 全局 600 s；本格 13 次紧 SCF 实测 ~20 s，留足余量
def test_closed_loop_on_sheared_triclinic_cell():
    """剪切 Si 胞：解析 ↔ 全 SCF FD ≤ ``1e-3``，且解析总应力对称（19b 的区分点）。"""
    half = 2.6
    config = {
        "cell": np.array([[0.0, half, half], [half, 0.0, half], [half + 0.4, half, 0.0]]),
        "atoms": {"symbols": ["Si", "Si"],
                  "positions": np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]]),
                  "fractional": True},
        "kmesh": [1, 1, 1],
        "cutoff": 12.0,
        "xc": "lda_pz",
        "pp_path": str(PP_PATH),
    }
    result = validate_stress_fd(
        config, step_strain=STRAIN_STEP, scf_kwargs=dict(TIGHT_SCF),
        components=(0, 1, 2, 3, 4, 5),
    )
    deviation = result.max_abs_deviation_hartree_per_bohr3
    assert result.passed, f"max|analytic-fd| = {deviation:.3e} >= {LOOP_TOL:.1e}"
    assert deviation <= LOOP_TOL
    assert deviation > 0.0  # 残差非零：两条腿枚举的 G 球不同（硬截断壳层跳变）
    # 本格确实有非零剪切应力（否则闭环退化成只测对角）。
    off_diagonal = max(
        abs(result.analytic_stress[row, column]) for row, column in ((0, 1), (0, 2), (1, 2)))
    assert off_diagonal > 1e-5, f"剪切分量太小（{off_diagonal:.3e}）⇒ 本格没有区分度"
    # 19b：下三角必须有与上三角相同的贡献（修复前 ⑤ 只写上三角）。其余六项核的对称破缺只
    # 来自浮点累加顺序，故 atol 取 1e-12；缺项是 O(1e-4)。
    assert np.allclose(result.analytic_stress, result.analytic_stress.T,
                       rtol=SYMMETRY_RTOL, atol=1e-12)
