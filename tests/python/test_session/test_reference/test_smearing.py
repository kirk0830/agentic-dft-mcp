"""G4 σ>0 占据路径门：Mermin 自由能 ``F = E − σS`` 与分数占据对 oracle。

σ>0 时占据 kernel 走 ``calc_occ_fermi_entropy``（唯一 Fermi 能跨 k 统一），能量组装改用
``F = E − σS``；带数按 ``ceil(1.4·N_e/2)`` 留展宽余量（Si: 6 条）。本门钉住：内部能/自由能/熵/μ
与 oracle 一致、``F`` 恒等式、占据尾是分数且 ``Σf = N_e``。
"""

from __future__ import annotations

import numpy as np
import pytest

from .conftest import (
    ORACLE_TOL,
    SMEARING_SIGMA,
    THREADING_FORCES_ATOL,
    assert_matches_oracle,
    per_k_values,
)

#: Si Γ 展宽下的自动带数（``ceil(1.4 · 8/2) = 6``）。
SMEARING_NBAND = 6


def test_mermin_matches_oracle(sigma_reference, sigma_oracle) -> None:
    # forces 与 Γ-only 用点同因同险（两次独立 SCF 的导出量噪声），逐量覆盖见 THREADING_FORCES_ATOL。
    assert_matches_oracle(
        sigma_reference, sigma_oracle, atol_overrides={"forces": THREADING_FORCES_ATOL}
    )
    assert sigma_reference["fermi_energy"] is not None
    assert sigma_reference["fermi_energy"] == pytest.approx(
        sigma_oracle["fermi_energy"], abs=ORACLE_TOL
    )


def test_free_energy_identity_holds(sigma_reference) -> None:
    """``F = E − σ·S``（σ = 0.02）；三项都由同一代占据/能量装配给出。"""
    assert sigma_reference["entropy"] > 0.0
    expected_free_energy = sigma_reference["energy"] - SMEARING_SIGMA * sigma_reference["entropy"]
    assert sigma_reference["free_energy"] == pytest.approx(expected_free_energy, abs=1e-12)
    assert sigma_reference["free_energy"] != pytest.approx(sigma_reference["energy"], abs=1e-6)


def test_fractional_occupations_sum_to_electrons(sigma_reference) -> None:
    """展宽占据：带数 6、尾带分数、``Σ_n f_n = N_e``（单 k 权重 1）。"""
    occupations = per_k_values(sigma_reference["occupation"])[0]
    assert occupations.size == SMEARING_NBAND
    assert occupations.min() >= -1e-12
    assert occupations.max() <= 2.0 + 1e-12
    assert np.any((occupations > 1e-6) & (occupations < 2.0 - 1e-6))
    assert occupations.sum() == pytest.approx(sigma_reference["n_electrons"], abs=1e-8)
