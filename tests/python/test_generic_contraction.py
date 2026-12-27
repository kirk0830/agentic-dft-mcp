"""W6-3a（ADR-0085 A3.3 G-C/G-D）threads / GPU 独立参考对拍（去算符语义、零 KB 依赖）。"""

from __future__ import annotations

import numpy as np
import pytest

from adm.session import (
    Session,
    field_form_factor_force,
    quadratic_form_contract,
    quadratic_form_value,
)
from generic_contraction_cases import (
    make_gc_case,
    make_gd_case,
    reference_gc_contract,
    reference_gc_value,
    reference_gd_force_energy,
)

pytest.importorskip("adm._core", reason="需要 C++ 扩展 adm._core")


@pytest.mark.parametrize("ncomp", [1, 3, 6])
def test_threads_quadratic_matches_independent_reference(ncomp: int) -> None:
    """干净 session（未 allocate_kb）、任意随机实对称块、normalization 显式透传。"""
    case = make_gc_case(ncomp)
    session = Session(backend="threads")
    try:
        energy = quadratic_form_value(
            session, case["projection"], case["block_data"], case["block_offsets"],
            case["band_weights"], case["normalization"],
        )
        force = quadratic_form_contract(
            session, case["projection"], case["projection_gradient"], case["block_data"],
            case["block_offsets"], case["atom_of_column"], case["band_weights"],
            case["normalization"], case["natom"], ncomp,
        )
    finally:
        session.close()
    expected_energy = reference_gc_value(case)
    expected_force = reference_gc_contract(case)
    assert abs(energy - expected_energy) <= 1e-12 * max(1.0, abs(expected_energy))
    assert np.max(np.abs(force - expected_force)) <= 1e-12 * max(1.0, np.max(np.abs(expected_force)))
    assert force.shape == (case["natom"], ncomp)


def test_threads_quadratic_default_normalization_is_unity() -> None:
    """缺省 normalization=1.0，不隐式乘 1/Ω 或 −2。"""
    case = make_gc_case(3)
    case["normalization"] = 1.0
    session = Session(backend="threads")
    try:
        energy = quadratic_form_value(
            session, case["projection"], case["block_data"], case["block_offsets"],
            case["band_weights"],
        )
        force = quadratic_form_contract(
            session, case["projection"], case["projection_gradient"], case["block_data"],
            case["block_offsets"], case["atom_of_column"], case["band_weights"],
        )
    finally:
        session.close()
    assert abs(energy - reference_gc_value(case)) <= 1e-12
    assert np.max(np.abs(force - reference_gc_contract(case))) <= 1e-12


def test_threads_form_factor_force_energy_and_fd() -> None:
    """两物种子集回写不同行；力与独立 numpy 公式一致，且与能量 FD 配对。"""
    case = make_gd_case()
    session = Session(backend="threads")
    try:
        force, energy = field_form_factor_force(
            session, case["field_g"], case["terms"], case["natom"], case["volume"],
            case["g_cart"], case["normalization"], case["positions"],
        )
    finally:
        session.close()
    expected_force, expected_energy = reference_gd_force_energy(
        case["positions"], case["g_cart"], case["field_g"], case["terms"],
        case["volume"], case["normalization"],
    )
    assert abs(energy - expected_energy) <= 1e-12 * max(1.0, abs(expected_energy))
    assert np.max(np.abs(force - expected_force)) <= 1e-12 * max(1.0, np.max(np.abs(expected_force)))
    step = 1e-6
    for atom, component in ((0, 0), (1, 2), (2, 1)):
        plus = case["positions"].copy()
        minus = case["positions"].copy()
        plus[atom, component] += step
        minus[atom, component] -= step
        _, energy_plus = reference_gd_force_energy(
            plus, case["g_cart"], case["field_g"], case["terms"],
            case["volume"], case["normalization"],
        )
        _, energy_minus = reference_gd_force_energy(
            minus, case["g_cart"], case["field_g"], case["terms"],
            case["volume"], case["normalization"],
        )
        fd = (energy_plus - energy_minus) / (2.0 * step)
        assert abs(fd - force[atom, component]) <= 1e-6 * max(1.0, abs(force[atom, component]))


def test_gpu_quadratic_and_form_factor_match_independent_reference() -> None:
    """GPU device 核与独立 numpy 参考 ≤1e-12（仅 cupy 不存在时 skip）。"""
    pytest.importorskip("cupy", reason="GPU 轨需要 cupy")
    gc = make_gc_case(3)
    gd = make_gd_case()
    session = Session(backend="gpu")
    try:
        energy = quadratic_form_value(
            session, gc["projection"], gc["block_data"], gc["block_offsets"],
            gc["band_weights"], gc["normalization"],
        )
        force = quadratic_form_contract(
            session, gc["projection"], gc["projection_gradient"], gc["block_data"],
            gc["block_offsets"], gc["atom_of_column"], gc["band_weights"],
            gc["normalization"], gc["natom"], 3,
        )
        gd_force, gd_energy = field_form_factor_force(
            session, gd["field_g"], gd["terms"], gd["natom"], gd["volume"],
            gd["g_cart"], gd["normalization"], gd["positions"],
        )
    finally:
        session.close()
    assert abs(energy - reference_gc_value(gc)) <= 1e-12
    assert np.max(np.abs(force - reference_gc_contract(gc))) <= 1e-12
    expected_force, expected_energy = reference_gd_force_energy(
        gd["positions"], gd["g_cart"], gd["field_g"], gd["terms"],
        gd["volume"], gd["normalization"],
    )
    assert abs(gd_energy - expected_energy) <= 1e-12
    assert np.max(np.abs(gd_force - expected_force)) <= 1e-12
