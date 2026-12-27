"""smearing / 分数占据自测（任务卡 wave-2/10；谱判据重标 wave-2/12；ADR-0008；张量接口 + brentq 见 wave-4/04 / ADR-0025）。

被测：
- ``python/adm/scf/occupation.py`` 的 :func:`calc_occ_fermi_entropy`（温度展宽占据 + Fermi 能 + 电子熵，
  ``(nspin, nk, nbands)`` 张量接口、brentq 电荷精确求根、与带数解耦、ragged 有效带掩码）；
- ``run`` 的有限温度（Mermin）组装：``F = E_total − σ·S``、自由能与恒等式、收敛判据。

期望值来源（不是实现自证）：

- **电荷守恒是求根约束**：``Σ_k w_k Σ_n occupation_nk = n_electrons`` 必须到求根容差（~1e-12）。
  这条同时钉住"占据含自旋简并、未乘 k 权重"的口径与"Fermi 能跨全部 k 统一"的表述；
- **热力学自洽**：``F = Σf·ε − σ·S`` 必须是占据的变分量，于是 ``dF/dσ = −S``（测试用中心差分
  独立核对）。这一条同时钉住"占据函数与熵公式必须成对"——把 Fermi-Dirac 的熵配 Gaussian 的
  占据会立刻违反它；
- **解析锚点**：简并态 ``f = N/(g·n_state)``、``S = −g·Σ[f ln f + (1−f)ln(1−f)]``（可手算）；
  Gaussian 的 ``occupation = 2·½erfc(x)``（``math.erfc`` 逐点对照）；
- ``σ → 0``：干净带隙谱必须回到整数占据（σ = 1e-4 Ha，残差 < 1e-9）；
- **重构前快照**（``PRE_REFACTOR_*`` 常量）：wave-4/04 把求根器从 bisection 换成 brentq、接口换成
  张量，**物理不许动**，故把重构前实现的输出钉成参考值（同输入比到 1e-10）；
- **Si 金刚石 Γ-only 的收敛数值**：本卡实测并记录在 ``docs/design/python-scf-flow.md`` §7
  （``converged = True``、``∫ρ_val dr = 8``、能量恒等式残差 ~1e-11 Ha）。

**谱（wave-2/12 修 KB 结构因子后）**：收敛后的 Γ 点价带宽 ``Γ1 → Γ25'`` ≈ 12.29 eV、直接带隙
``Γ25' → Γ15c`` ≈ 2.09 eV、价带态数 = 4（``Γ1`` 单重 + ``Γ25'`` 三重），与真实 Si
（≈ 12.5 eV / ≈ 3.4 eV 实验、LDA ≈ 2.5 eV）同量级。下面的谱断言因此是**物理判据**
（价宽 ∈ [11, 14] eV、隙 ∈ [1.8, 3.0] eV、价带 4 态、``Γ1`` 以 ``G=0`` 为主），不再是
"记录错误实现"的回归护栏；根因与修复见 ``docs/tasks/wave-2/11-report-spectrum-rootcause.md``
与 ``docs/design/python-scf-flow.md`` §7.1。

包结构（ADR-0028 §3：``test_occupation.py`` → ``test_occupation/`` 包，pytest 发现不变）：
本文件 = 包级 conftest，只承载**共享夹具与体系常量**（Si 金刚石 Γ-only 输入 + 两个 module-scope
展宽 SCF 夹具，scope 与原单文件一致）；测试本体见 :mod:`test_kernel`（占据 kernel 单测）与
:mod:`test_scf_smearing`（SCF 有限温度装配集成测）。不在本文件承载任何测试断言。

运行（abk-py 环境）：
    micromamba run -n abk-py python -m pytest tests/python/test_occupation
"""

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "python"))

from adm.scf import EigensolverStrategy, run  # noqa: E402  (须在 sys.path 修正后导入)

DATA_DIR = REPO_ROOT / "tests" / "data"
PP_PATH = DATA_DIR / "Si.pz-n-nc.UPF"

#: 测试基准体系：Si 金刚石，实验晶格常数 5.43 Å。
SI_LATTICE_ANGSTROM = 5.43
#: 小截断（Hartree）：秒级，且足以让 SCF 自洽收敛（本卡实测）。
SI_CUTOFF_HARTREE = 8.0
#: 温度展宽 σ = k_B T（Hartree）。0.02 Ha ≈ 0.54 eV ≈ 6300 K：足够宽以抹平 Γ 点的退化流形，
#: 又窄到不模糊占据结构（见 docs/design/python-scf-flow.md §7）。
SI_SMEARING_SIGMA = 0.02


def diamond_cell(length_angstrom):
    """金刚石结构的 fcc 原胞（行是晶格矢量，Å）。"""
    half = length_angstrom / 2.0
    return np.array(
        [[0.0, half, half], [half, 0.0, half], [half, half, 0.0]], dtype=np.float64
    )


def si_input(cutoff=SI_CUTOFF_HARTREE, **overrides):
    """Si 金刚石 Gamma-only 输入 dict（几何 Å，契约见 adm.scf.input）。"""
    data = {
        "cell": diamond_cell(SI_LATTICE_ANGSTROM),
        "atoms": {
            "symbols": ["Si", "Si"],
            "positions": [[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]],
            "fractional": True,
        },
        "kmesh": [1, 1, 1],
        "cutoff": cutoff,
        "xc": "lda_pz",
        "pp_path": str(PP_PATH),
    }
    data.update(overrides)
    return data


@pytest.fixture(scope="module")
def si_scf_smeared():
    """Si 金刚石 Γ-only + Fermi-Dirac smearing（σ = 0.02 Ha）的 SCF，要求**收敛**。

    **显式钉 ``eigensolver=DENSE``**：本文件这一族断言钉的是 wave-2/10 在稠密**全谱**上记录的
    展宽基线（``PRE_REFACTOR_SI_GAMMA_FD`` 快照到 1e-9、价带三重态的简并分裂 < 1e-4、``Γ1`` 的
    ``G=0`` 权重 = 0.917 需要看本征矢）。矩阵自由策略（生产默认，wave-4/06）只求最低 ``nband``
    个本征对，展宽的占据尾**依赖谱的范围**：同一体系 σ = 0.02 的自动策略给 6 带，实测收敛值对
    稠密全谱差 ``ΔE = 1.4e-2 Ha``、``Δμ = 7.0e-3 Ha``（把带数补到 16 则回到 ``ΔE = 2.8e-8``、
    同一 SCF 容差下的残差）。故严格基线留在稠密路径，矩阵自由 σ > 0 的物理一致性（能量 / μ /
    密度 / 电荷 ~1e-10、电荷精确 ~1e-12）由 ``tests/python/test_run_matrixfree.py`` 的
    ``smearing_pair``（显式补足带数）钉。生产默认路径在本文件仍由下面几条走：
    ``test_run_smearing_off_keeps_fixed_integer_occupation`` /
    ``test_run_calc_occ_fermi_entropy_injection_point``。
    """
    return run(
        si_input(),
        max_iter=200,
        tol_drho=1e-8,
        tol_energy=1e-8,
        smearing_sigma=SI_SMEARING_SIGMA,
        eigensolver=EigensolverStrategy.DENSE,
        # 显式全网格：本夹具钉的是 wave-2/10 稠密全谱预重构快照（S1 默认翻转后须显式关对称）。
        use_symmetry=False,
    )


@pytest.fixture(scope="module")
def si_scf_smeared_gaussian():
    """同上，但用 Gaussian 展宽（另一条热力学自洽分支）。"""
    return run(
        si_input(),
        max_iter=200,
        tol_drho=1e-8,
        tol_energy=1e-8,
        smearing_sigma=SI_SMEARING_SIGMA,
        smearing_method="gaussian",
        eigensolver=EigensolverStrategy.DENSE,
        use_symmetry=False,
    )
