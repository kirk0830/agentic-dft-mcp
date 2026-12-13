"""G2 完整环对 oracle 门：Si 金刚石 Γ-only 的 ``reference_scf`` 复现 ``run_scf`` 收敛量。

收敛量（能量 / 自由能 / 熵 / μ / 力 / 电荷 / 密度 / 逐 k 谱与占据）容差 1e-8；迭代数可异。
另钉两条结构契约：返回 dict 与 ``run_scf`` 同键同形状（单 k 的一维 ``evals``/``occupation``），
以及**前几代能量轨迹**与 oracle 同量级（正确实现 ~1e-7 以内；漏掉 Pulay 历史会差 ~1e-1，
这是"参考环用了同一套混合记账"的可执行证据）。``max_iter`` 非正仍在入口拒绝；
nspin/xc 的物理边界已由 wave-7/18f 放开，正向覆盖见 ``test_spin_gga_oracle.py``。
"""

from __future__ import annotations

import numpy as np
import pytest

from adm.scf.input import prepare_input
from adm.session import Session, reference_scf
from test_scf.conftest import si_input

from .conftest import ORACLE_TOL, SCF_KWARGS, THREADING_FORCES_ATOL, assert_matches_oracle

#: 前几代轨迹对照的容差：正确实现 Γ-only 早期能量差 ~1e-7，漏历史会差 ~1e-1。
EARLY_GENERATIONS = 5
TRAJECTORY_ENERGY_TOL = 1e-5
TRAJECTORY_DRHO_TOL = 1e-6


def test_reference_matches_oracle_converged_quantities(si_reference, si_oracle) -> None:
    # forces 逐量覆盖：与 threading 族其它 assert_matches_oracle 用点同因同险——
    # 两次独立 SCF 的导出量噪声 > 收敛门（实测 1.262e-8），见 THREADING_FORCES_ATOL 定档注释。
    assert_matches_oracle(
        si_reference, si_oracle, atol_overrides={"forces": THREADING_FORCES_ATOL}
    )
    assert si_reference["n_iterations"] >= 1
    assert si_reference["drho_history"][-1] < SCF_KWARGS["tol_drho"]


def test_reference_mixing_trajectory_matches_oracle(si_reference, si_oracle) -> None:
    """早期轨迹同量级 + 两侧收敛；**不钉总代数**（A1.3 不可比量，非放宽）。

    总代数是**路径依赖量**：两独立 SCF（C++ 驻留参考环 vs 纯 Python oracle）的 Pulay 历史
    对舍入敏感，CI 同一代码在不同 runner 上出现 18 vs 22 代（PR#18 job 150971031780）。
    「总代数精确相等」是结构性脆弱断言，改为只钉：双方 ``converged is True`` + 前
    ``EARLY_GENERATIONS`` 代能量/残差同量级；路径依赖量不设「差 ≤ N」的新绝对界。
    """
    assert si_reference["converged"] is True
    assert si_oracle["converged"] is True
    reference_energies = np.asarray(si_reference["energy_history"], dtype=np.float64)
    oracle_energies = np.asarray(si_oracle["energy_history"], dtype=np.float64)
    reference_drhos = np.asarray(si_reference["drho_history"], dtype=np.float64)
    oracle_drhos = np.asarray(si_oracle["drho_history"], dtype=np.float64)
    sizes = (
        reference_energies.size,
        oracle_energies.size,
        reference_drhos.size,
        oracle_drhos.size,
    )
    early = min(EARLY_GENERATIONS, *sizes)
    assert np.allclose(reference_energies[:early], oracle_energies[:early], atol=TRAJECTORY_ENERGY_TOL)
    assert np.allclose(reference_drhos[:early], oracle_drhos[:early], atol=TRAJECTORY_DRHO_TOL)


def test_reference_result_contract(si_reference, si_oracle) -> None:
    """返回 dict 与 ``run_scf`` 同键；单 k 的 ``evals``/``occupation`` 保持一维（既有契约）。"""
    assert set(si_reference) == set(si_oracle)
    assert si_reference["n_iterations"] == len(si_reference["drho_history"])
    assert si_reference["n_iterations"] == len(si_reference["energy_history"])
    assert np.asarray(si_reference["evals"]).ndim == 1
    assert np.asarray(si_reference["occupation"]).ndim == 1
    assert np.asarray(si_reference["forces"]).shape == np.asarray(si_oracle["forces"]).shape
    assert si_reference["rho_spin"] is None
    assert si_reference["total_moment"] == pytest.approx(0.0, abs=ORACLE_TOL)


# 自旋 / GGA 正向覆盖见 test_spin_gga_oracle.py（wave-7/18f）。


def test_reference_rejects_non_positive_max_iter() -> None:
    session = Session()
    try:
        with pytest.raises(ValueError, match="max_iter"):
            reference_scf(
                session,
                prepare_input(si_input()),
                max_iter=0,
                tol_drho=SCF_KWARGS["tol_drho"],
                tol_energy=SCF_KWARGS["tol_energy"],
            )
    finally:
        session.clean()
