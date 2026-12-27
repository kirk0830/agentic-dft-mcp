"""AO 近邻表单测（wave-23/A1 阶段 2 门）：近邻表对**暴力枚举**（含周期镜像）。

门 2（阶段 2 判据）：近邻表对暴力枚举对照（含周期镜像）；截断用严格小于。
"""

from __future__ import annotations

import numpy as np
import pytest

from adm.ao.neighbors import build_image_offsets, build_neighbor_pairs

from .conftest import brute_force_pairs


def _as_tuples(pairs) -> list[tuple[int, int, int, int, int]]:
    return sorted(
        (int(i), int(j), int(offset[0]), int(offset[1]), int(offset[2]))
        for i, j, offset in zip(pairs[0], pairs[1], pairs[2])
    )


def test_neighbor_pairs_match_brute_force_isolated():
    positions = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.2], [2.5, 0.0, 0.0]])
    cutoffs = np.array([2.0, 2.0, 1.0])
    pairs = build_neighbor_pairs(positions, None, cutoffs)
    assert _as_tuples(pairs) == brute_force_pairs(positions, None, cutoffs)


def test_neighbor_pairs_match_brute_force_periodic():
    lattice = np.diag([3.0, 3.0, 3.0])
    positions = np.array([[0.0, 0.0, 0.0], [0.7, 0.1, 0.2]])
    cutoffs = np.array([1.6, 1.3])
    pairs = build_neighbor_pairs(positions, lattice, cutoffs)
    assert _as_tuples(pairs) == brute_force_pairs(positions, lattice, cutoffs, image_limit=2)
    offsets = np.unique(pairs[2], axis=0)
    assert offsets.shape[0] > 1  # 确有周期镜像参与


def test_neighbor_pairs_match_brute_force_triclinic():
    lattice = np.array([[3.0, 0.0, 0.0], [1.1, 2.8, 0.0], [0.4, -0.6, 3.2]])
    positions = np.array([[0.2, 0.1, 0.0], [1.2, 1.0, 0.9]])
    cutoffs = np.array([1.5, 1.5])
    pairs = build_neighbor_pairs(positions, lattice, cutoffs)
    assert _as_tuples(pairs) == brute_force_pairs(positions, lattice, cutoffs, image_limit=2)


def test_pair_cutoff_is_strict_inequality():
    positions = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    cutoffs = np.array([1.0, 1.0])
    pairs = build_neighbor_pairs(positions, None, cutoffs)
    assert (0, 1, 0, 0, 0) not in _as_tuples(pairs)
    assert (0, 0, 0, 0, 0) in _as_tuples(pairs)
    assert (1, 1, 0, 0, 0) in _as_tuples(pairs)
    shifted = np.array([[0.0, 0.0, 0.0], [1.999999, 0.0, 0.0]])
    assert (0, 1, 0, 0, 0) in _as_tuples(build_neighbor_pairs(shifted, None, cutoffs))


def test_neighbor_pairs_are_sorted_and_symmetric():
    lattice = np.diag([2.5, 2.5, 2.5])
    positions = np.array([[0.0, 0.0, 0.0], [0.4, 0.0, 0.0]])
    cutoffs = np.array([1.2, 1.2])
    pairs = build_neighbor_pairs(positions, lattice, cutoffs)
    tuples = _as_tuples(pairs)
    assert tuples == sorted(tuples)
    for atom_i, atom_j, ox, oy, oz in tuples:
        assert (atom_j, atom_i, -ox, -oy, -oz) in tuples or (atom_i, atom_j) == (atom_j, atom_i)


def test_image_offsets_cover_cutoff_sphere():
    lattice = np.diag([2.0, 2.0, 2.0])
    cutoff = 3.0
    offsets = build_image_offsets(lattice, cutoff)
    assert (0, 0, 0) in map(tuple, offsets)
    lengths = np.linalg.norm(offsets.astype(float) @ lattice, axis=1)
    assert lengths.min() == 0.0
    # 覆盖性：球内（|offset·L| < cutoff）的整格矢全在表内
    for ix in range(-2, 3):
        for iy in range(-2, 3):
            for iz in range(-2, 3):
                offset = np.array([ix, iy, iz], dtype=float)
                if np.linalg.norm(offset @ lattice) < cutoff:
                    assert (ix, iy, iz) in map(tuple, offsets)
    assert offsets.shape == (125, 3)  # 保守方盒：每轴 ⌈cutoff/d⌉ = 2 → (−2..2)³


def test_neighbor_pairs_reject_bad_arguments():
    positions = np.zeros((2, 3))
    with pytest.raises(ValueError):
        build_neighbor_pairs(positions, None, np.array([1.0]))
    with pytest.raises(ValueError):
        build_neighbor_pairs(positions, None, np.array([-1.0, 1.0]))
    with pytest.raises(ValueError):
        build_neighbor_pairs(positions, np.eye(2), np.array([1.0, 1.0]))
    with pytest.raises(ValueError):
        build_image_offsets(np.zeros((3, 3)), 1.0)
