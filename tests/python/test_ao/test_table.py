"""AO 径向表单测（wave-23/A1 阶段 1 门）：表值对**独立实空间直接积分** + R→0 + 稀疏性/宇称。

门 1（阶段 1 判据）：
- 径向表 × 角向 ↔ 实空间三维直接求积（:func:`conftest.direct_two_center`）；
- ``R→0`` 极限 ↔ 解析同中心重叠；
- 稀疏性：``R > rcut_a + rcut_b``（≤ ``2·max(rcut)``）精确为 0；
- 宇称规则：``table.keys`` 只含 ``l_a + l_b + l`` 偶 / 三角允许的耦合 ``l``。
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from adm.ao.angular import build_gaunt_table, calc_solid_harmonic
from adm.ao.two_center import (
    AoTwoCenterTable,
    build_two_center_table,
    calc_profile_values,
)
from adm.ao_basis import load_basis
from adm.ao.radial import (
    OPERATOR_KINETIC,
    OPERATOR_OVERLAP,
    calc_coupling_values,
    calc_radial_fourier,
)

from .conftest import ALPHA, direct_two_center, gaussian_basis

REPO_ROOT = Path(__file__).resolve().parents[3]
ABACUS_ORB = Path.home() / "deepmodeling" / "abacus-develop" / "tests" / "PP_ORB"
CONVERT_SCRIPT = REPO_ROOT / "tools" / "convert_ao_basis.py"


def two_center_value(
    table: AoTwoCenterTable,
    gaunt: dict,
    radial_a: int,
    radial_b: int,
    l1: int,
    m1: int,
    l2: int,
    m2: int,
    vector: np.ndarray,
    operator: str,
) -> float:
    """由表值 + Gaunt + 立体谐按闭式算两中心积分（消费表的最小公式，与装配层独立）。"""
    radius = float(np.linalg.norm(vector))
    values = calc_profile_values(table, radius, operator)
    total = 0.0
    for angular in range(abs(l1 - l2), l1 + l2 + 1, 2):
        key = (min(radial_a, radial_b), max(radial_a, radial_b), angular)
        solid = calc_solid_harmonic(angular, np.asarray(vector)[np.newaxis, :])[0]
        sign = -1.0 if ((l1 - l2 - angular) // 2) % 2 else 1.0
        weight = sign * float(
            gaunt[(l1, l2, angular)][m1 + l1, m2 + l2, :] @ solid
        )
        total += values[table.index[key]] * weight
    return 4.0 * np.pi * total


@pytest.fixture(scope="module")
def synthetic(tmp_path_factory):
    path = tmp_path_factory.mktemp("ao") / "gaussian_sp.npz"
    basis = gaussian_basis(path, [0, 1])
    table = build_two_center_table([basis])
    return basis, table, build_gaunt_table(1)


def _cases(l1: int, l2: int):
    return [
        (l1, m1, l2, m2)
        for m1 in range(-l1, l1 + 1)
        for m2 in range(-l2, l2 + 1)
    ]


def test_table_matches_direct_real_space_integration(synthetic):
    """阶段 1 硬门：表 × 角向 vs 实空间直接三维求积（重叠 + 动能，多方向）。

    实测最坏相对偏差 1.5e-9（受参照求积自身精度限制）；门取 1e-7。
    """
    basis, table, gaunt = synthetic
    vectors = [np.array([0.0, 0.0, 1.2]), np.array([1.2, 0.0, 0.0]),
               np.array([0.8, 0.5, 0.6]), np.array([0.0, 0.0, 3.0])]
    worst = 0.0
    for vector in vectors:
        for index_a, index_b, l1, l2 in [(0, 0, 0, 0), (0, 1, 0, 1), (1, 1, 1, 1)]:
            radial_a = index_a
            radial_b = index_b
            for l1_c, m1, l2_c, m2 in _cases(l1, l2):
                for operator in (OPERATOR_OVERLAP, OPERATOR_KINETIC):
                    value = two_center_value(
                        table, gaunt, radial_a, radial_b, l1_c, m1, l2_c, m2, vector, operator
                    )
                    reference = direct_two_center(
                        basis, radial_a, radial_b, l1_c, m1, l2_c, m2, vector,
                        operator=operator, alpha=ALPHA,
                    )
                    scale = max(abs(reference), 1e-3)
                    worst = max(worst, abs(value - reference) / scale)
                    assert abs(value - reference) / scale < 1e-7, (
                        vector, index_a, index_b, l1_c, m1, l2_c, m2, operator,
                        value, reference,
                    )
    assert worst < 1e-7


def test_table_r_zero_limit_equals_same_center_overlap(synthetic):
    """``R→0`` 解析极限：同 l 同中心重叠 = 径向重叠；异 l 同中心为 0。"""
    basis, table, gaunt = synthetic
    grid = np.asarray(basis.arrays["r"], dtype=np.float64)
    first = np.asarray(basis.arrays["radial_chi_0"], dtype=np.float64)
    origin = np.zeros(3)
    radial_overlap = float(np.sum(grid**2 * first * first * (grid[1] - grid[0])))
    value = two_center_value(table, gaunt, 0, 0, 0, 0, 0, 0, origin, OPERATOR_OVERLAP)
    assert value == pytest.approx(1.0, abs=1e-12)
    assert radial_overlap == pytest.approx(1.0, abs=1e-10)
    assert two_center_value(table, gaunt, 0, 1, 0, 0, 1, 0, origin, OPERATOR_OVERLAP) == 0.0
    p_self = two_center_value(table, gaunt, 1, 1, 1, 0, 1, 0, origin, OPERATOR_OVERLAP)
    assert p_self == pytest.approx(1.0, abs=1e-12)
    p_orthogonal = two_center_value(table, gaunt, 1, 1, 1, 1, 1, 0, origin, OPERATOR_OVERLAP)
    assert abs(p_orthogonal) < 1e-14
    kinetic = two_center_value(table, gaunt, 0, 0, 0, 0, 0, 0, origin, OPERATOR_KINETIC)
    assert kinetic == pytest.approx(1.5 * ALPHA, rel=1e-8)  # Ha：⟨χ|−½∇²|χ⟩ = 3α/2


def test_kinetic_table_matches_gaussian_ha_closed_form(tmp_path):
    """Ha 闭式锚点：归一高斯 ``χ∝e^{−αr²}`` 的 ``⟨χ|−½∇²|χ⟩ = 3α/2``（Ha）与 ``⟨χ|χ⟩ = 1``。"""
    alpha = ALPHA
    step = 0.01
    basis = gaussian_basis(tmp_path / "gaussian_ha.npz", [0], alpha=alpha, step=step, rcut=7.0)
    table = build_two_center_table([basis], step=step)
    key = table.index[(0, 0, 0)]
    separation = 1.2
    overlap_r = float(np.exp(-0.5 * alpha * separation**2))
    kinetic_r = float(alpha * (1.5 - 0.5 * alpha * separation**2) * overlap_r)
    for radius, expected_kinetic, expected_overlap, tolerance in (
        (0.0, 1.5 * alpha, 1.0, 1e-10),
        (separation, kinetic_r, overlap_r, 1e-8),
    ):
        kinetic = float(calc_profile_values(table, radius, OPERATOR_KINETIC)[key])
        overlap = float(calc_profile_values(table, radius, OPERATOR_OVERLAP)[key])
        assert abs(kinetic - expected_kinetic) < tolerance
        assert abs(overlap - expected_overlap) < tolerance


def test_kinetic_table_is_half_of_raw_coupling_values(tmp_path):
    """一致性门：表中 ``kinetic`` 样条 = ``0.5 × calc_coupling_values(..., 'kinetic')``（防漏乘/重乘 0.5）。"""
    step = 0.01
    basis = gaussian_basis(tmp_path / "gaussian_factor.npz", [0], alpha=ALPHA, step=step, rcut=7.0)
    table = build_two_center_table([basis], step=step)
    grid = table.radial_grid
    raw_samples = np.asarray(basis.arrays["radial_chi_0"], dtype=np.float64)
    padded = np.zeros(grid.size, dtype=np.float64)
    padded[: raw_samples.size] = raw_samples
    fourier = calc_radial_fourier(padded, 0, step)
    raw_kinetic = calc_coupling_values(fourier, fourier, 0, step, OPERATOR_KINETIC)
    raw_kinetic = np.where(grid <= table.entry_cutoffs[0], raw_kinetic, 0.0)
    key = table.index[(0, 0, 0)]
    for radius in (0.0, 0.5, 1.2, 2.5):
        value = float(calc_profile_values(table, radius, OPERATOR_KINETIC)[key])
        assert abs(value - 0.5 * float(np.interp(radius, grid, raw_kinetic))) < 1e-12


def test_table_parity_and_triangle_selection(synthetic):
    """宇称/三角规则：表的键只含 ``l_a + l_b + l`` 偶 + 三角允许的 ``l``。"""
    _, table, _ = synthetic
    for radial_a, radial_b, angular in table.keys:
        l_a = table.radial_angular[radial_a]
        l_b = table.radial_angular[radial_b]
        assert (l_a + l_b + angular) % 2 == 0
        assert abs(l_a - l_b) <= angular <= l_a + l_b
    assert set(table.keys) == {(0, 0, 0), (0, 1, 1), (1, 1, 0), (1, 1, 2)}


def test_table_sparsity_beyond_pair_cutoff(tmp_path):
    """稀疏性：``R ≥ rcut_a + rcut_b`` 的项**精确** 0；超出网格亦精确 0。"""
    short = gaussian_basis(tmp_path / "short.npz", [0], alpha=0.5, rcut=4.0)
    long = gaussian_basis(tmp_path / "long.npz", [0], alpha=0.5, rcut=7.0)
    table = build_two_center_table([short, long])
    assert table.radial_grid[-1] == pytest.approx(14.0)
    for key, position in table.index.items():
        cutoff = table.entry_cutoffs[position]
        assert np.all(np.abs(calc_profile_values(table, cutoff - 1e-9, OPERATOR_OVERLAP)) < 1e-6)
        assert calc_profile_values(table, cutoff + 1e-9, OPERATOR_OVERLAP)[position] == 0.0
    assert np.all(calc_profile_values(table, 14.5, OPERATOR_OVERLAP) == 0.0)
    assert np.all(calc_profile_values(table, 0.0, OPERATOR_OVERLAP) > 0.0)


def test_table_rejects_basis_without_radial_grid(tmp_path):
    """无 ``radial_grid`` 形态的 basis 显式拒绝（不静默用别的东西）。"""
    basis = _basis_with_sbf_form_only(tmp_path / "sbf.npz")
    with pytest.raises(ValueError):
        build_two_center_table([basis])


def test_table_step_override_and_profile_rejects_unknown_operator(synthetic):
    basis, table, _ = synthetic
    assert table.step == pytest.approx(basis.meta["radial_grid"]["dr"])
    coarser = build_two_center_table([basis], step=0.02)
    assert coarser.step == pytest.approx(0.02)
    assert coarser.radial_grid.size == int(round(14.0 / 0.02)) + 1
    with pytest.raises(ValueError):
        calc_profile_values(table, 1.0, "coulomb")
    with pytest.raises(ValueError):
        calc_profile_values(table, -1.0, OPERATOR_OVERLAP)


@pytest.mark.skipif(
    not (ABACUS_ORB / "H_gga_8au_60Ry_2s1p.orb").exists(),
    reason="external ABACUS orb sample not present (read-only reference)",
)
def test_table_from_real_abacus_orbital_sample(tmp_path):
    """真实 ABACUS 样本（经 B2 转换脚本 → 契约 → 表）：R→0 同中心重叠 ≈ 1、截断外精确 0。"""
    output = tmp_path / "H.npz"
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(REPO_ROOT / "python")
    subprocess.run(
        [
            sys.executable, str(CONVERT_SCRIPT), "abacus",
            "--orb", str(ABACUS_ORB / "H_gga_8au_60Ry_2s1p.orb"),
            "--out", str(output), "--species", "H",
        ],
        cwd=REPO_ROOT, env=environment, capture_output=True, text=True, check=True,
    )
    basis = load_basis(output)
    table = build_two_center_table([basis])
    assert table.step == pytest.approx(basis.meta["radial_grid"]["dr"])
    assert len(table.keys) > 0
    rcut = float(basis.meta["rcut"])
    origin = np.zeros(3)
    first = two_center_value(table, build_gaunt_table(1), 0, 0, 0, 0, 0, 0, origin,
                             OPERATOR_OVERLAP)
    second = two_center_value(table, build_gaunt_table(1), 1, 1, 0, 0, 0, 0, origin,
                              OPERATOR_OVERLAP)
    assert first == pytest.approx(1.0, abs=1e-3)
    assert second == pytest.approx(1.0, abs=1e-3)
    assert np.all(calc_profile_values(table, 2.0 * rcut + 1e-6, OPERATOR_OVERLAP) == 0.0)
    finite = calc_profile_values(table, 1.5, OPERATOR_OVERLAP)
    assert np.all(np.isfinite(finite))


def _basis_with_sbf_form_only(path):
    from adm.ao_basis import (
        FORMAT, RADIAL_CONVENTION, SCHEMA_VERSION, SPHERICAL_HARMONICS, UNITS, write_basis,
    )

    meta = {
        "format": FORMAT,
        "schema_version": SCHEMA_VERSION,
        "forms": ["sbf_coeff"],
        "species": "H",
        "lmax": 0,
        "zeta_counts": [1],
        "orbitals": [{"l": 0, "zeta": 0}],
        "rcut": 7.0,
        "sigma": None,
        "sigma_note": "sbf-only synthetic basis",
        "units": dict(UNITS),
        "radial_convention": dict(RADIAL_CONVENTION),
        "spherical_harmonics": dict(SPHERICAL_HARMONICS),
        "sbf_basis": {"ecut": 100.0, "ecut_note": None, "q_per_l": [2]},
        "basis_kind": "raw",
        "provenance": {
            "source": "unit-test",
            "source_files": [{"role": "orb", "path": "memory.orb", "sha256": "0" * 64}],
            "converter": "tests",
            "converter_version": "1",
            "timestamp_utc": "2026-12-20T00:00:00+00:00",
            "parameters": {},
            "actions": [],
        },
    }
    return write_basis(path, meta, {"sbf_coeff_0": np.array([0.5, 0.5])})
