"""AO-P02：双中心表默认步长、批量求值/解析导数、S/T 精度门与冻结表显式干预。"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import replace

import numpy as np
import pytest

from adm.ao.angular import build_gaunt_table, calc_solid_harmonic
from adm.ao.blocks import assemble_pair_blocks
from adm.ao.neighbors import build_neighbor_pairs
from adm.ao.radial import OPERATOR_KINETIC, OPERATOR_OVERLAP
from adm.ao.two_center import (
    build_two_center_table,
    calc_profile_derivatives_batch,
    calc_profile_values,
    calc_profile_values_batch,
)

from .conftest import ALPHA, direct_two_center, gaussian_basis

RCUT = 7.0


@pytest.fixture(scope="module")
def st_setup(tmp_path_factory):
    basis_path = tmp_path_factory.mktemp("ao_st") / "gaussian_sp.npz"
    basis = gaussian_basis(basis_path, [0, 1], alpha=ALPHA, step=0.01, rcut=RCUT)
    table = build_two_center_table([basis], step=0.01)
    gaunt = build_gaunt_table(1)
    positions = np.array([[0.0, 0.0, 0.0], [0.37, -0.21, 2.53]], dtype=np.float64)
    lattice = np.diag([6.0, 6.0, 6.0])
    return dict(basis=basis, table=table, gaunt=gaunt, positions=positions, lattice=lattice)


def test_two_center_batch_default_step_and_analytic_derivative(st_setup, tmp_path):
    """默认 step=0.01、批量/标量一致、解析 dG_l/dR 与 FD 对拍、截断严格 0。"""
    table = st_setup["table"]
    assert table.step == pytest.approx(0.01)
    assert table.radial_grid.size == int(math.ceil(2.0 * RCUT / 0.01)) + 1
    assert np.allclose(np.diff(table.radial_grid), 0.01, rtol=0.0, atol=1e-12)
    radii = np.array([0.0, 0.3047, 1.2345, 3.14159, 6.9, 7.05, 14.0])
    for operator in (OPERATOR_OVERLAP, OPERATOR_KINETIC):
        batch = calc_profile_values_batch(table, radii, operator)
        for index, radius in enumerate(radii):
            assert np.allclose(batch[index], calc_profile_values(table, radius, operator),
                               rtol=0.0, atol=1e-15)
        assert np.all(batch[radii >= table.radial_grid[-1]] == 0.0)
        delta = 1e-5
        interior = radii[1:5]
        fd = (calc_profile_values_batch(table, interior + delta, operator)
              - calc_profile_values_batch(table, interior - delta, operator)) / (2.0 * delta)
        analytic = calc_profile_derivatives_batch(table, interior, operator)
        assert np.max(np.abs(fd - analytic)) < 1e-9
        assert np.all(calc_profile_derivatives_batch(table, np.array([14.5]), operator) == 0.0)
    subset = calc_profile_values_batch(table, radii, OPERATOR_OVERLAP, np.array([0, 2]))
    assert subset.shape == (radii.size, 2)
    assert np.allclose(subset, calc_profile_values_batch(table, radii, OPERATOR_OVERLAP)[:, [0, 2]])
    with pytest.raises(ValueError):
        calc_profile_values_batch(table, np.array([-0.1]), OPERATOR_OVERLAP)
    with pytest.raises(ValueError):
        calc_profile_values_batch(table, np.array([np.nan]), OPERATOR_OVERLAP)
    with pytest.raises(ValueError):
        calc_profile_derivatives_batch(table, np.array([1.0]), "unknown")
    with pytest.raises(ValueError):
        calc_profile_values_batch(table, np.array([1.0]), OPERATOR_OVERLAP, np.array([999]))
    short = gaussian_basis(tmp_path / "short.npz", [0], step=0.01, rcut=4.0)
    long = gaussian_basis(tmp_path / "long.npz", [0], step=0.01, rcut=7.0)
    mixed = build_two_center_table([short, long], step=0.01)
    assert mixed.entry_cutoffs[0] == pytest.approx(8.0)
    assert calc_profile_derivatives_batch(mixed, np.array([8.5]), OPERATOR_OVERLAP)[0, 0] == 0.0
    assert np.all(calc_profile_derivatives_batch(mixed, np.array([14.5]), OPERATOR_OVERLAP) == 0.0)


def test_s_t_against_analytic_gaussian_and_direct_integration(st_setup):
    """dr=0.01 默认表对独立实空间直接积分：S < 5e-10、T_Ha < 1e-10；Ha 动能闭式锚点。"""
    basis, table, gaunt = st_setup["basis"], st_setup["table"], st_setup["gaunt"]
    vectors = [np.array([0.5, -0.8, 1.1]), np.array([1.2, 0.3, -0.7])]
    worst = {OPERATOR_OVERLAP: 0.0, OPERATOR_KINETIC: 0.0}
    for vector in vectors:
        radius = float(np.linalg.norm(vector))
        for operator in worst:
            values = calc_profile_values_batch(table, np.array([radius]), operator)[0]
            for l1, l2 in ((0, 0), (0, 1), (1, 1)):
                for m1 in range(-l1, l1 + 1):
                    for m2 in range(-l2, l2 + 1):
                        built = 0.0
                        for angular in range(abs(l1 - l2), l1 + l2 + 1, 2):
                            solid = calc_solid_harmonic(angular, vector[np.newaxis, :])[0]
                            sign = -1.0 if ((l1 - l2 - angular) // 2) % 2 else 1.0
                            weight = sign * float(
                                gaunt[(l1, l2, angular)][m1 + l1, m2 + l2, :] @ solid
                            )
                            built += values[table.index[(min(l1, l2), max(l1, l2), angular)]] * weight
                        built *= 4.0 * np.pi
                        ref = direct_two_center(
                            basis, l1, l2, l1, m1, l2, m2, vector, operator=operator,
                            alpha=ALPHA, radial_nodes=240, angular_order=131, outer_radius=16.0,
                        )
                        worst[operator] = max(worst[operator], abs(built - ref))
    assert worst[OPERATOR_OVERLAP] < 5e-10
    assert worst[OPERATOR_KINETIC] < 1e-10
    # Ha 动能闭式：⟨χ|−½∇²|χ⟩ = 3α/2，R≠0 为 α(1.5−0.5αR²)exp(−0.5αR²)。
    key = table.index[(0, 0, 0)]
    separation = 1.2
    expected_t = ALPHA * (1.5 - 0.5 * ALPHA * separation**2) * math.exp(-0.5 * ALPHA * separation**2)
    assert abs(float(calc_profile_values(table, separation, OPERATOR_KINETIC)[key]) - expected_t) < 1e-10
    assert abs(float(calc_profile_values(table, 0.0, OPERATOR_KINETIC)[key]) - 1.5 * ALPHA) < 1e-10


def test_dataclass_replace_intervention_and_table_reuse(st_setup, monkeypatch):
    """显式干预：dataclasses.replace 修改样条后下游响应；多几何复用表不重算径向傅里叶。"""
    setup = st_setup
    import adm.ao.two_center as two_center_module

    calls = {"count": 0}
    original = two_center_module.calc_radial_fourier

    def counting_fourier(*args, **kwargs):
        calls["count"] += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(two_center_module, "calc_radial_fourier", counting_fourier)
    table = build_two_center_table([setup["basis"]], step=0.01)
    assert calls["count"] == 2  # 两条 AO 径向通道
    for shift in (0.0, 0.37, -0.62):
        positions = setup["positions"] + np.array([shift, 0.0, 0.0])
        pairs = build_neighbor_pairs(positions, setup["lattice"], np.array([RCUT, RCUT]))
        assemble_pair_blocks([setup["basis"]], np.array([0, 0]), setup["gaunt"],
                             table, positions, setup["lattice"], pairs)
    assert calls["count"] == 2
    # agent 显式写回：修改一条样条系数后下游装配结果确实改变
    splines = table.splines.copy()
    splines[0, table.index[(0, 0, 0)], :, :] *= 2.0
    edited = dataclasses.replace(table, splines=splines)
    pairs = build_neighbor_pairs(setup["positions"], setup["lattice"], np.array([RCUT, RCUT]))
    args = ([setup["basis"]], np.array([0, 0]), setup["gaunt"])
    tail = (setup["positions"], setup["lattice"], pairs)
    before = assemble_pair_blocks(*(args + (table,) + tail))[OPERATOR_OVERLAP]
    after = assemble_pair_blocks(*(args + (edited,) + tail))[OPERATOR_OVERLAP]
    assert any(not np.allclose(before[key], after[key]) for key in before)
    assert replace(table).splines is table.splines
