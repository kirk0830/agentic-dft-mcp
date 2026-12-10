"""07a 门 3：GPU 轨**内部** run-to-run 确定性（与"对 CPU oracle 的紧容差"互相独立的一钉）。

跨实现（GPU vs numpy CPU）逐位不可达（归约序不同），但**同一实现对同一输入两次独立运行**必须
逐位相同：cupy 归约序是设备/W 决定的确定序，若出现差异即隐藏的状态泄漏（跨会话残留、未同步的
异步写、随机初猜未定种）。两次运行**各起一个独立 Session**（不共享 device 缓冲）才有意义。
"""

from __future__ import annotations

import numpy as np
import pytest
from gpu_cases import CASES, gpu_only, gpu_session
from abk.scf.input import prepare_input
from abk.session import reference_scf

pytestmark = gpu_only

#: 确定性只钉一个代表案例（Γ-only Si）：多 k/SiC 的同一代码路径已由 oracle 对照覆盖。
DETERMINISM_CASE = "si-gamma"


def _run_once(name: str) -> dict:
    builder, kwargs, extra = CASES[name]
    with gpu_session() as session:
        return reference_scf(session, prepare_input(builder()), **kwargs, **extra)


def test_run_to_run_bitwise_identical() -> None:
    """两次独立 Session 的参考环：能量/自由能逐位相等，密度/力/谱/占据逐位相等。"""
    first = _run_once(DETERMINISM_CASE)
    second = _run_once(DETERMINISM_CASE)
    assert first["converged"] is True
    assert second["converged"] is True
    assert first["energy"] == second["energy"]
    assert first["free_energy"] == second["free_energy"]
    assert np.array_equal(first["forces"], second["forces"])
    assert np.array_equal(first["rho_grid"], second["rho_grid"])
    assert np.array_equal(first["occupation"], second["occupation"])
    for lhs, rhs in zip(first["evals"], second["evals"]):
        assert np.array_equal(lhs, rhs)


def test_live_session_reread_is_stable() -> None:
    """同一会话内重复取同一视图不漂移（device→host 拷贝无隐式重算/未同步写）。"""
    builder, kwargs, extra = CASES[DETERMINISM_CASE]
    with gpu_session() as session:
        result = reference_scf(session, prepare_input(builder()), **kwargs, **extra)
        assert result["converged"] is True
        first = np.array(session.rho_grid())
        second = np.array(session.rho_grid())
        assert np.array_equal(first, second)
