"""Davidson 收敛阈自适应调度原语（``adm.scf.schedule.get_davidson_conv_thr``）纯函数门。

被测：``python/adm/scf/schedule.py``——QE ``ethr`` 律的无状态纯函数（全标量 Hartree）。
门覆盖：主律数值 / floor 截断 / MIN 单调收紧 / anchor 复位 / ``n_electrons = 0`` 护栏 /
入参校验（非正阈值、负残差、非有限值）。

运行（abk-py 环境）：
    micromamba run -n abk-py python -m pytest tests/python/test_davidson/test_schedule.py
"""

from __future__ import annotations

import math

import pytest

from adm.scf import get_davidson_conv_thr as exported
from adm.scf.schedule import (
    DEFAULT_SCHEDULE_COEFFICIENT,
    DEFAULT_SCHEDULE_FLOOR,
    get_davidson_conv_thr,
)


def test_constants_match_qe_mapping() -> None:
    """系数 0.1（QE 普通情形）；floor ＝ 1e-13 Ry ＝ 5e-14 Ha（1 Ry ＝ 0.5 Ha）。"""
    assert DEFAULT_SCHEDULE_COEFFICIENT == 0.1
    assert DEFAULT_SCHEDULE_FLOOR == 5e-14
    assert exported is get_davidson_conv_thr


def test_main_law_tightens_when_residual_is_small() -> None:
    """主律：``max(floor, min(ethr_prev, coefficient·dr2/max(1, nelec)))``（收紧分支）。"""
    ethr_next = get_davidson_conv_thr(1e-3, 1e-6, 8)
    assert ethr_next == pytest.approx(0.1 * 1e-6 / 8.0, rel=1e-15, abs=0.0)
    assert ethr_next < 1e-3


def test_min_never_loosens() -> None:
    """``MIN`` 只收紧不放宽：候选值大于 ``ethr_prev`` 时返回 ``ethr_prev`` 本身。"""
    ethr_prev = 3e-9
    assert get_davidson_conv_thr(ethr_prev, 1e-3, 8) == ethr_prev


def test_floor_clamps_and_is_a_floor() -> None:
    """下限截断：候选低于 ``floor`` 时取 ``floor``（缺省 5e-14 Ha）。"""
    assert get_davidson_conv_thr(1e-9, 1e-12, 8) == 5e-14
    assert get_davidson_conv_thr(1e-3, 1e-6, 8, floor=1e-6) == 1e-6
    # 显式 floor 高于 ethr_prev 时也由 floor 兜底（阈值链不允许低于下限）
    assert get_davidson_conv_thr(1e-9, 1e-3, 8, floor=1e-7) == 1e-7


def test_monotonic_tightening_across_iterations() -> None:
    """跨轮累积：dr2 逐代下降时 ethr 单调不增，且每代等于律的解析值。"""
    ethr_prev = 5e-3
    for dr2 in (1e-4, 1e-5, 1e-6, 1e-8, 1e-10, 1e-16):
        ethr_next = get_davidson_conv_thr(ethr_prev, dr2, 8)
        expected = max(5e-14, min(ethr_prev, 0.1 * dr2 / 8))
        assert ethr_next == pytest.approx(expected, rel=1e-15, abs=0.0)
        assert ethr_next <= ethr_prev
        ethr_prev = ethr_next
    assert ethr_prev == 5e-14


def test_anchor_resets_base() -> None:
    """``anchor`` 给定＝复位：``MIN`` 项从它起算（可回到比 ``ethr_prev`` 松的锚值）。"""
    # 候选 1.25e-5 > anchor 5e-6 ⇒ 锚值生效（不复位的话会停在 ethr_prev = 1e-10）
    assert get_davidson_conv_thr(1e-10, 1e-3, 8, anchor=5e-6) == 5e-6
    assert get_davidson_conv_thr(1e-10, 1e-3, 8) == 1e-10
    # 锚值起算后仍走 MIN 收紧：候选 1.25e-11 < anchor 5e-6 ⇒ 取候选
    assert get_davidson_conv_thr(1e-3, 1e-9, 8, anchor=5e-6) == pytest.approx(
        0.1 * 1e-9 / 8.0, rel=1e-15, abs=0.0
    )


def test_zero_electrons_uses_max_one_guard() -> None:
    """``max(1, n_electrons)`` 护栏：0 与 1 同结果；nelec=2 使阈值减半。"""
    assert get_davidson_conv_thr(1e-3, 1e-6, 0) == get_davidson_conv_thr(1e-3, 1e-6, 1)
    assert get_davidson_conv_thr(1e-3, 1e-6, 2) == pytest.approx(0.5e-1 * 1e-6, rel=1e-15, abs=0.0)
    assert get_davidson_conv_thr(1e-3, 1e-6, 0.5) == get_davidson_conv_thr(1e-3, 1e-6, 1)


def test_zero_residual_gives_floor() -> None:
    """``dr2 = 0``（零密度残差）⇒ 阈值收到 floor。"""
    assert get_davidson_conv_thr(1e-3, 0.0, 8) == DEFAULT_SCHEDULE_FLOOR


@pytest.mark.parametrize(
    "kwargs",
    (
        {"ethr_prev": 0.0, "dr2_energy": 1e-6, "n_electrons": 8},
        {"ethr_prev": -1e-3, "dr2_energy": 1e-6, "n_electrons": 8},
        {"ethr_prev": math.nan, "dr2_energy": 1e-6, "n_electrons": 8},
        {"ethr_prev": 1e-3, "dr2_energy": -1e-6, "n_electrons": 8},
        {"ethr_prev": 1e-3, "dr2_energy": math.inf, "n_electrons": 8},
        {"ethr_prev": 1e-3, "dr2_energy": 1e-6, "n_electrons": -1.0},
        {"ethr_prev": 1e-3, "dr2_energy": 1e-6, "n_electrons": 8, "coefficient": 0.0},
        {"ethr_prev": 1e-3, "dr2_energy": 1e-6, "n_electrons": 8, "floor": 0.0},
        {"ethr_prev": 1e-3, "dr2_energy": 1e-6, "n_electrons": 8, "floor": -5e-14},
        {"ethr_prev": 1e-3, "dr2_energy": 1e-6, "n_electrons": 8, "anchor": 0.0},
    ),
)
def test_invalid_arguments_raise_value_error(kwargs: dict) -> None:
    """物理上不可能的入参显式报错（不静默吸收成阈值）。"""
    with pytest.raises(ValueError):
        get_davidson_conv_thr(**kwargs)


def test_coefficient_override_tightens_more() -> None:
    """``coefficient`` 可显式覆写（QE 轨道分辨分支 0.05 更紧）。"""
    loose = get_davidson_conv_thr(1e-3, 1e-6, 8)
    tight = get_davidson_conv_thr(1e-3, 1e-6, 8, coefficient=0.05)
    assert tight == pytest.approx(loose / 2.0, rel=1e-15, abs=0.0)
