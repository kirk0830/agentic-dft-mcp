"""Si 金刚石 SCF 自测包级夹具（ADR-0028 §3：原 ``tests/python/test_scf.py`` 包化）。

本文件只承载**共享常量 / 体系 helpers / 共享夹具**（``DATA_DIR`` / ``PP_PATH`` /
``SI_LATTICE_ANGSTROM`` / ``SI_CUTOFF_HARTREE``，``diamond_cell`` / ``si_input``，
module-scope 夹具 ``si_pseudopotential`` / ``si_planewaves`` / ``si_scf``），scope 与原单文件一致
（module）。测试本体见 :mod:`test_planewave_fft` / :mod:`test_potential_kernels` /
:mod:`test_kb_multiatom` / :mod:`test_mix_diagonalize` / :mod:`test_input_contract` /
:mod:`test_scf_flow` / :mod:`test_nlcc` / :mod:`test_driver_steps` / :mod:`test_spin_eigen` /
:mod:`test_spin_driver`；期望值来源与自洽性记录见包
docstring。不在本文件承载任何测试断言。

运行（abk-py 环境）：
    micromamba run -n abk-py python -m pytest tests/python/test_scf
"""

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "python"))

from adm.io import read_upf  # noqa: E402  (须在 sys.path 修正后导入)
from adm.scf import (  # noqa: E402
    BOHR_PER_ANGSTROM,
    enumerate_planewaves,
    run,
)

DATA_DIR = REPO_ROOT / "tests" / "data"
PP_PATH = DATA_DIR / "Si.pz-n-nc.UPF"
#: 单电子（z_valence = 1）LDA 赝势：真磁收敛门体系（BL-spin-06b；docs/design/pp-data.md）。
H_PP_PATH = DATA_DIR / "H.LDA.UPF"

#: 测试基准体系：Si 金刚石，实验晶格常数 5.43 Å（输入用 Å，模块内换算 Bohr）。
SI_LATTICE_ANGSTROM = 5.43
#: 参考流程的测试截断（Hartree，约 217 eV）：小到秒级，大到足以让 SCF 自洽收敛。
SI_CUTOFF_HARTREE = 8.0

#: H 原子的立方盒边长（Å）：1s 半径约 1 Bohr，11.3 Bohr 的盒子已足以把镜像重叠压到可忽略。
H_CELL_ANGSTROM = 6.0
#: H 的测试截断（Hartree）：小到秒级，足以覆盖 1s 与盒内几个低激发态。
H_CUTOFF_HARTREE = 12.0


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


def h_input(cutoff=H_CUTOFF_HARTREE, **overrides):
    """H 原子立方盒 Gamma-only 输入 dict（自旋真磁体系，z_valence = 1）。"""
    length = H_CELL_ANGSTROM
    data = {
        "cell": [[length, 0.0, 0.0], [0.0, length, 0.0], [0.0, 0.0, length]],
        "atoms": {
            "symbols": ["H"],
            "positions": [[0.0, 0.0, 0.0]],
            "fractional": True,
        },
        "kmesh": [1, 1, 1],
        "cutoff": cutoff,
        "xc": "lda_pz",
        "pp_path": str(H_PP_PATH),
    }
    data.update(overrides)
    return data


# ------------------------------------- H+Si 异核端到端共享常量（MS-11：力 FD / 应力 FD 拆模块）
#: 异核共用截断：同时收敛 H（参考 12 Ha）与 Si（参考 8 Ha），且理想位离散 ΣF < 1e-6。
HSI_CUTOFF_HARTREE = 20.0
#: 奇数电子（5）的开壳层 SCF 需分数占据（Mermin free energy）。
HSI_SMEARING_SIGMA = 0.02
#: 紧 SCF：力/应力差分把能量残差放大 1/2h。
HSI_TIGHT_SCF = {"max_iter": 300, "tol_drho": 1e-11, "tol_energy": 1e-11}
#: 赝势对（H 在前、Si 在后）：与 ``atoms["symbols"]`` 逐位对应。
HSI_PP_PATH = [str(H_PP_PATH), str(PP_PATH)]
HSI_CELL = diamond_cell(SI_LATTICE_ANGSTROM)
HSI_FRACTIONAL = np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]])
HSI_IDEAL_POSITIONS = HSI_FRACTIONAL @ HSI_CELL


def hsi_scf_options():
    """H+Si 端到端 SCF 选项：紧 SCF + Mermin 分数占据。"""
    return {**HSI_TIGHT_SCF, "smearing_sigma": HSI_SMEARING_SIGMA}


@pytest.fixture(scope="module")
def si_pseudopotential():
    return read_upf(PP_PATH)


@pytest.fixture(scope="module")
def si_planewaves():
    cell = diamond_cell(SI_LATTICE_ANGSTROM) * BOHR_PER_ANGSTROM
    return enumerate_planewaves(cell, SI_CUTOFF_HARTREE)


@pytest.fixture(scope="module")
def si_scf():
    """Si 金刚石全网格 SCF（Γ-only + 固定整数占据，σ = 0；修好 KB 结构因子后 12 步收敛）。

    显式 ``use_symmetry=False``：本夹具是会话/Session 全网格参考与旧基线的对照腿（wave-26 S1
    默认翻转后 driver 默认走 ir-k；需要默认对称轨迹的测试自己显式给 ``use_symmetry=True``）。
    """
    return run(
        si_input(), max_iter=200, tol_drho=1e-8, tol_energy=1e-8, use_symmetry=False
    )
