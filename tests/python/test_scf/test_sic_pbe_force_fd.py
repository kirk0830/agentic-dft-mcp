"""异元素 PBE（C+Si 闪锌矿）力 FD 硬门（wave-26/D2 格②）。

补齐 D1 测绘的力 FD 缺格「真异元素 × PBE（任何 nspin）」。构型沿
:mod:`test_sic_end_to_end`（LDA C+Si 力 FD）与 :mod:`test_gga_forces`（PBE 力 FD）先例：

- 3C-SiC 闪锌矿 ``a=4.36 Å``（PBE 平衡晶格），``C_ONCV_PBE-1.0.upf`` +
  ``Si_ONCV_PBE-1.0.upf``（同族 ONCV PBE，``core_correction=F`` 无 NLCC）；
- ΣZ = 4 + 4 = 8（偶）⇒ ``nspin=1`` 闭壳层，σ=0（差分用总能 ``energy``）；
- 紧 SCF 沿 e 格 / GGA 力先例：``max_iter=400``，``tol_drho = tol_energy = 1e-10``；
- 位移 C 沿 x ``0.05 Å`` 破位使力非零；两档 ``h``（0.02 / 0.01 Å）验证 ``h²`` 标度；
- 容差 ``1e-2 eV/Å``（MS-11/sic 系同值，实测远低于容差，见验收记录）。

运行（abk-py 环境）：
    micromamba run -n abk-py python -m pytest tests/python/test_scf/test_sic_pbe_force_fd.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "python"))

from adm.validation import (  # noqa: E402
    EV_PER_HARTREE_BOHR,
    ForceFiniteDifferenceResult,
    validate_forces_fd,
)

from .conftest import diamond_cell, si_input  # noqa: E402

DATA_DIR = REPO_ROOT / "tests" / "data"
C_PBE_PATH = DATA_DIR / "C_ONCV_PBE-1.0.upf"
SI_PBE_PATH = DATA_DIR / "Si_ONCV_PBE-1.0.upf"

#: 3C-SiC PBE 平衡晶格（Å；与 MCP 应力 e 格同构型）。
SIC_LATTICE_ANGSTROM = 4.36
#: 异核共用截断（Ha；沿 sic 力 FD 先例）。
CUTOFF_HARTREE = 20.0
#: 紧 SCF（GGA 先例：差分把能量残差放大 1/2h）。
GGA_SCF = {"max_iter": 400, "tol_drho": 1e-10, "tol_energy": 1e-10}
#: 力 FD 两档步长（h 与 h/2）。
COARSE_STEP_ANGSTROM = 2e-2
FINE_STEP_ANGSTROM = 1e-2
#: 位移构型的原子位移（Å），沿 x 使力非零。
DISPLACEMENT_ANGSTROM = 0.05
#: 力 FD 容差（eV/Å；MS-11/sic 系同值）。
FORCE_TOLERANCE_EV_PER_ANGSTROM = 1e-2

#: 物种序沿 :mod:`test_sic_end_to_end`（Si 在原点、C 在 ¼ 位）；该取向的 FFT 网格
#: 离散误差较小（C 在原点时实测 ~1.5e-2 eV/Å，超出本容差）。
_PP_LIST = [str(SI_PBE_PATH), str(C_PBE_PATH)]
_CELL = diamond_cell(SIC_LATTICE_ANGSTROM)
_FRACTIONAL = [[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]]
_IDEAL_POSITIONS = np.array(_FRACTIONAL) @ _CELL


def _sic_pbe_input(positions: np.ndarray | None = None) -> dict:
    """SiC 闪锌矿 PBE 输入 dict（``nspin=1`` + 20 Ha）；``positions=None`` 用分数坐标理想位。"""
    if positions is None:
        atoms = {"symbols": ["Si", "C"], "positions": _FRACTIONAL, "fractional": True}
    else:
        atoms = {"symbols": ["Si", "C"], "positions": np.asarray(positions).tolist()}
    return si_input(cutoff=CUTOFF_HARTREE, xc="pbe", pp_path=_PP_LIST, cell=_CELL, atoms=atoms)


def _displaced_positions() -> np.ndarray:
    """C 沿 x 位移 ``0.05 Å``（破位使力非零，与 sic 力 FD 构型同法）。"""
    positions = _IDEAL_POSITIONS.copy()
    positions[1, 0] += DISPLACEMENT_ANGSTROM
    return positions


@pytest.fixture(scope="module")
def shifted_config() -> dict:
    return _sic_pbe_input(_displaced_positions())


@pytest.fixture(scope="module")
def force_coarse(shifted_config: dict) -> ForceFiniteDifferenceResult:
    return validate_forces_fd(
        shifted_config,
        step_angstrom=COARSE_STEP_ANGSTROM,
        scf_kwargs=GGA_SCF,
        components=[(0, 0), (1, 0)],
        tolerance_hartree_per_bohr=FORCE_TOLERANCE_EV_PER_ANGSTROM / EV_PER_HARTREE_BOHR,
    )


@pytest.fixture(scope="module")
def force_fine(shifted_config: dict) -> ForceFiniteDifferenceResult:
    return validate_forces_fd(
        shifted_config,
        step_angstrom=FINE_STEP_ANGSTROM,
        scf_kwargs=GGA_SCF,
        components=[(0, 0), (1, 0)],
        tolerance_hartree_per_bohr=FORCE_TOLERANCE_EV_PER_ANGSTROM / EV_PER_HARTREE_BOHR,
    )


@pytest.mark.slow
def test_sic_pbe_force_fd_ratio(force_coarse: ForceFiniteDifferenceResult,
                                force_fine: ForceFiniteDifferenceResult) -> None:
    """C+Si PBE nspin=1 力 FD 通过且 ``h²`` 标度（0.02 Å vs 0.01 Å）。"""
    for result in (force_coarse, force_fine):
        assert result.passed is True
        assert result.scf_convergence["converged"] is True
        assert result.energy_quantity == "energy"  # σ=0（偶电子闭壳层）
        assert result.max_abs_deviation_ev_per_angstrom < FORCE_TOLERANCE_EV_PER_ANGSTROM
    # 位移构型力非零（非空断言）：解析力沿 x 非零。
    assert np.abs(force_fine.analytic_force[1, 0]) * EV_PER_HARTREE_BOHR > 0.1
    ratio = (
        force_coarse.max_abs_deviation_hartree_per_bohr
        / force_fine.max_abs_deviation_hartree_per_bohr
    )
    # 纯 h² 标度；中心差分 h⁴ 修正把实测比推到 ~5.3（实测 1.03e-3 / 1.94e-4 eV/Å）。
    assert 3.0 < ratio < 6.0, ratio
