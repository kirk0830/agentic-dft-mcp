"""07a 门 2：``reference_scf(GpuSession)`` 对 ``run_scf`` oracle 的紧容差全案对照。

数值门（ADR-0030 增补 A1 契约 7）：GPU 侧 cupy 归约 / FFT / cuSOLVER 的加法序与 numpy CPU 不同
⇒ 与 oracle **逐位不可达**；门取 ``ORACLE_TOL = 1e-8`` 的紧容差 compare（非 bitwise）。收敛量
覆盖能量 / 力 / 密度 / 逐 k 谱与占据（``assert_matches_oracle`` 已含全部字段）。

四个案例取自 T5b 参考环夹具：Si Γ-only、Si 2×2×2 多 k、SiC 异核多物种（紧 SCF 门 1e-10）、
Si 温度展宽（σ = 0.02，Mermin 自由能）。
"""

from __future__ import annotations

import pytest

from gpu_cases import (
    CASE_NAMES,
    ORACLE_TOL,
    assert_matches_oracle,
    gpu_only,
    gpu_reference,
    oracle_result,
)

pytestmark = gpu_only


def test_oracle_tolerance_pinned() -> None:
    """门本身的容差钉住：ADR-0030 增补 A1 契约 7 要求 atol ≤ 1e-8。"""
    assert ORACLE_TOL <= 1e-8


@pytest.mark.parametrize("name", CASE_NAMES)
def test_reference_matches_oracle(name: str) -> None:
    """每个案例：GPU 轨参考环跑到底，逐项收敛量与冻结 oracle 在紧容差内一致。"""
    reference = gpu_reference(name)
    oracle = oracle_result(name)
    assert reference["converged"] is True
    # forces 绝对底对齐 threads/MPI 的 6e-8 档（同因：两次独立 SCF 各收敛 1e-8，力是导出量，
    # 差可达数倍收敛门；属 GPU 轨自己的常数，禁跨族 import）。其余量仍走 ORACLE_TOL/ORACLE_RTOL。
    assert_matches_oracle(reference, oracle, atol=ORACLE_TOL,
                          atol_overrides={"forces": 6e-8})


@pytest.mark.parametrize("name", CASE_NAMES)
def test_reference_result_keyset_matches_oracle(name: str) -> None:
    """返回 dict 的键集与 oracle 完全一致（防"少填字段"式假绿；数值另由上一测试对照）。"""
    assert set(gpu_reference(name)) == set(oracle_result(name))
