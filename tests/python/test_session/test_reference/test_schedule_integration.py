"""两 oracle 集成 QE ethr 自适应阈值调度门（ADR-0083 D11）。

门覆盖：
- **reference_scf 积分**：每代 ``dr2 → get_davidson_conv_thr → solve_warm(energy_tolerance=ethr)``
  的阈值序列从首轮锚值（``energy_tolerance``）单调收紧到 floor，且逐代等于律的解析值；
- **run() 积分**：同一调度接线（``davidson_kernel`` 实收当步 ``ethr``）；
- **首轮锚值语义**：首代 threshold == 显式 ``energy_tolerance`` 入参（不是每代恒固定门）；
- **默认收敛＋精度门保**：两 oracle 缺省（含 smearing）收敛且收敛量互相对上（``|Δε|`` 驱动）。

实测轨迹、基线重铸与全量回归数见 DB-C3 自测报告（任务卡验收节）。
"""

from __future__ import annotations

import numpy as np
import pytest

from adm.scf import get_davidson_conv_thr, run
from adm.scf.davidson import DEFAULT_ENERGY_TOLERANCE, davidson
from adm.scf.schedule import SCF_SCHEDULE_FLOOR
from adm.session import _reference
from test_scf.conftest import si_input

from .conftest import (
    ORACLE_TOL,
    SCF_KWARGS,
    THREADING_FORCES_ATOL,
    assert_close,
    run_reference,
)


def _spy_reference_schedule(monkeypatch: pytest.MonkeyPatch, **scf_kwargs):
    """包一层 reference_scf 的两个调度原语调用，记录每代 ``(ethr, dr2)``（其余行为一字不改）。"""
    used_ethr: list[float] = []
    seen_dr2: list[float] = []
    original_solve = _reference.solve_warm
    original_dr2 = _reference.calc_density_residual_energy

    def spy_solve(session, ik, **kwargs):
        used_ethr.append(float(kwargs["energy_tolerance"]))
        return original_solve(session, ik, **kwargs)

    def spy_dr2(session, rho_out, rho_in):
        value = float(original_dr2(session, rho_out, rho_in))
        seen_dr2.append(value)
        return value

    monkeypatch.setattr(_reference, "solve_warm", spy_solve)
    monkeypatch.setattr(_reference, "calc_density_residual_energy", spy_dr2)
    result = run_reference(si_input(), **scf_kwargs)
    return result, used_ethr, seen_dr2


def _assert_schedule_trajectory(used_ethr: list[float], seen_dr2: list[float], n_electrons: float):
    """阈值序列单调收紧、末值触 floor、逐代等于 QE ethr 律的解析值。"""
    assert len(used_ethr) == len(seen_dr2)
    assert used_ethr[0] == DEFAULT_ENERGY_TOLERANCE  # 首轮锚值
    differences = np.diff(np.asarray(used_ethr, dtype=np.float64))
    assert np.all(differences <= 0.0), f"ethr 不得放宽：{used_ethr}"
    assert np.any(differences < 0.0), f"schedule 未发生任何收紧：{used_ethr}"
    assert used_ethr[-1] == SCF_SCHEDULE_FLOOR
    for previous, following, dr2 in zip(used_ethr[:-1], used_ethr[1:], seen_dr2[:-1]):
        expected = get_davidson_conv_thr(
            previous, dr2, n_electrons, floor=SCF_SCHEDULE_FLOOR
        )
        assert following == pytest.approx(expected, rel=1e-15, abs=0.0)


def test_reference_scf_integrates_schedule_and_tightens_monotonically(monkeypatch) -> None:
    """reference_scf 每代 dr2→get_davidson_conv_thr→solve_warm(ethr)（ADR-0083 D11）。"""
    result, used_ethr, seen_dr2 = _spy_reference_schedule(monkeypatch, **SCF_KWARGS)
    assert result["converged"] is True
    assert len(used_ethr) == int(result["n_iterations"])
    _assert_schedule_trajectory(used_ethr, seen_dr2, float(result["n_electrons"]))


def test_reference_scf_first_round_uses_energy_tolerance_anchor(monkeypatch) -> None:
    """首轮锚值语义：首代 threshold == ``energy_tolerance`` 入参（显式值覆盖缺省锚值）。"""
    anchor = 5e-6
    result, used_ethr, _seen_dr2 = _spy_reference_schedule(
        monkeypatch, **{**SCF_KWARGS, "max_iter": 2}, energy_tolerance=anchor
    )
    assert int(result["n_iterations"]) == len(used_ethr)
    assert used_ethr[0] == anchor
    assert used_ethr[1] <= anchor


def test_run_integrates_schedule_and_kernel_receives_ethr(monkeypatch) -> None:
    """run() 每代 dr2→QE ethr 律，且注入的 ``davidson_kernel`` 实收当步 ``ethr``。"""
    import adm.scf.driver._driver as driver

    used_ethr: list[float] = []
    seen_dr2: list[float] = []
    current = {"ethr": None}
    kernel_pairs: list[tuple[float | None, float]] = []
    original_solve = driver._solve_eigenvalues
    original_dr2 = driver.calc_density_residual_energy

    def spy_solve(*args, **kwargs):
        current["ethr"] = float(kwargs["energy_tolerance"])
        used_ethr.append(current["ethr"])
        return original_solve(*args, **kwargs)

    def spy_dr2(delta_rho, grid_shape, g2, volume):
        value = float(original_dr2(delta_rho, grid_shape, g2, volume))
        seen_dr2.append(value)
        return value

    def spy_davidson(*args, **kwargs):
        kernel_pairs.append((current["ethr"], float(kwargs["energy_tolerance"])))
        return davidson(*args, **kwargs)

    monkeypatch.setattr(driver, "_solve_eigenvalues", spy_solve)
    monkeypatch.setattr(driver, "calc_density_residual_energy", spy_dr2)
    result = run(
        si_input(), **SCF_KWARGS, use_symmetry=False, davidson_kernel=spy_davidson
    )
    assert result["converged"] is True
    assert len(used_ethr) == int(result["n_iterations"])
    _assert_schedule_trajectory(used_ethr, seen_dr2, 8.0)
    assert kernel_pairs, "首代应进入 Davidson（注入点收到当步 ethr）"
    for generation_ethr, kernel_ethr in kernel_pairs:
        assert kernel_ethr == generation_ethr
    observed = {kernel_ethr for _, kernel_ethr in kernel_pairs}
    assert observed <= set(used_ethr)


def test_default_oracles_converge_with_schedule_and_keep_precision(
    si_reference, si_oracle, sigma_reference, sigma_oracle
) -> None:
    """默认（含 smearing）两 oracle 都收敛；精度由 ``|Δε|`` 门驱动（收敛量互相一致）。"""
    assert si_reference["converged"] is True and si_oracle["converged"] is True
    assert sigma_reference["converged"] is True and sigma_oracle["converged"] is True
    assert_close(
        si_reference["energy"], si_oracle["energy"], atol=ORACLE_TOL, label="si_energy"
    )
    assert_close(
        si_reference["free_energy"], si_oracle["free_energy"], atol=ORACLE_TOL,
        label="si_free_energy",
    )
    assert si_reference["forces"].shape == si_oracle["forces"].shape
    # forces 与 threading 族其它 oracle 对照用点同因同险（两次独立 SCF 的导出量噪声）。
    assert np.allclose(
        si_reference["forces"], si_oracle["forces"], atol=THREADING_FORCES_ATOL, rtol=0.0
    )
    assert_close(
        sigma_reference["free_energy"], sigma_oracle["free_energy"], atol=ORACLE_TOL,
        label="sigma_free_energy",
    )
    assert_close(
        sigma_reference["energy"], sigma_oracle["energy"], atol=ORACLE_TOL, label="sigma_energy"
    )
