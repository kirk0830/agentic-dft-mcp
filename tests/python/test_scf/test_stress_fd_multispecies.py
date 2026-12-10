"""多物种（H+Si）应力 FD 端到端硬门（任务卡 backlog/MS-11，ADR-0033 决策10/A19）。

本文件是原 ``test_multispecies_end_to_end.py`` 的**应力 FD 半**（AST 等价拆模块，断言/容差逐字不变）：
拆模块只为暴露模块级并行（``-n N --dist loadscope`` 下力 FD 与应力 FD 落到不同 worker，
降低 critical path），物理判据与期望值**完全未改**。

体系与截断同力 FD 半（H+Si、20 Ha、``nspin=2`` + Mermin 分数占据，见
:mod:`test_force_fd_multispecies`），本文件只钉应力的两条独立锚点：

- **应力 FD**：``calc_stress`` 的 h 收敛（1e-3 vs 5e-4）；
- **静水压**：``−Tr(σ)/3`` vs 体积缩放 ``−dE/dV``（异核无立方对称锚点，跳过）。

成本：应力 FD 24 次 SCF + 体积锚点 2 次 SCF；module-scope fixture 各算一次，勿与 pytest 全门
并发跑。

运行（abk-py 环境）：
    micromamba run -n abk-py python -m pytest tests/python/test_scf/test_stress_fd_multispecies.py
"""

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "python"))

from adm.scf import (  # noqa: E402
    BOHR_PER_ANGSTROM,
    calc_stress,
    run_scf,
)

from .conftest import (  # noqa: E402
    HSI_CELL,
    HSI_CUTOFF_HARTREE,
    HSI_IDEAL_POSITIONS,
    HSI_PP_PATH,
    hsi_scf_options,
    si_input,
)

STRAIN_STEP = 1e-3
FINE_STRAIN_STEP = 5e-4
PRESSURE_STEP = 1e-3


def _calc_hsi_stress(strain_step: float) -> np.ndarray:
    """H+Si 理想位在给定应变步长的 FD 应力（Hartree/Bohr³）。"""
    return calc_stress(
        HSI_CELL,
        HSI_IDEAL_POSITIONS,
        ["H", "Si"],
        kmesh=[1, 1, 1],
        cutoff=HSI_CUTOFF_HARTREE,
        xc="lda_pz",
        pp_path=HSI_PP_PATH,
        strain_step=strain_step,
        scf_options=hsi_scf_options(),
        input_options={"nspin": 2},
    )


def _calc_eos_pressure() -> float:
    """独立锚点：体积缩放两点差分的 ``P = −dE/dV``（Hartree/Bohr³，取 free_energy）。"""
    volume = float(abs(np.linalg.det(HSI_CELL))) * BOHR_PER_ANGSTROM**3
    energies = []
    for sign in (1.0, -1.0):
        scale = 1.0 + sign * PRESSURE_STEP
        result = run_scf(
            si_input(
                cutoff=HSI_CUTOFF_HARTREE,
                nspin=2,
                pp_path=HSI_PP_PATH,
                cell=HSI_CELL * scale,
                atoms={
                    "symbols": ["H", "Si"],
                    "positions": (HSI_IDEAL_POSITIONS * scale).tolist(),
                },
            ),
            **hsi_scf_options(),
        )
        assert result["converged"]
        energies.append(float(result["free_energy"]))
    return -(energies[0] - energies[1]) / (2.0 * PRESSURE_STEP * 3.0 * volume)


@pytest.fixture(scope="module")
def stress_coarse() -> np.ndarray:
    return _calc_hsi_stress(STRAIN_STEP)


@pytest.fixture(scope="module")
def stress_fine() -> np.ndarray:
    return _calc_hsi_stress(FINE_STRAIN_STEP)


@pytest.fixture(scope="module")
def eos_pressure() -> float:
    return _calc_eos_pressure()


@pytest.mark.slow
def test_stress_h_convergence(stress_coarse: np.ndarray, stress_fine: np.ndarray) -> None:
    """应力对称、有限、非零，且 h = 1e-3 与 5e-4 的六分量一致。"""
    for stress in (stress_coarse, stress_fine):
        assert stress.shape == (3, 3)
        assert np.array_equal(stress, stress.T)
        assert np.all(np.isfinite(stress))
        assert np.abs(stress).max() > 1e-4
    assert np.abs(stress_coarse - stress_fine).max() < 1e-7


@pytest.mark.slow
def test_stress_hydrostatic_eos(stress_coarse: np.ndarray, eos_pressure: float) -> None:
    """**独立锚点**：``−Tr(σ)/3`` 必须等于体积缩放两点差分 ``P = −dE/dV``（异核无立方锚点）。"""
    hydrostatic = -float(np.trace(stress_coarse)) / 3.0
    assert hydrostatic == pytest.approx(eos_pressure, abs=1e-8)
