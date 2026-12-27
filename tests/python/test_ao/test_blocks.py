"""AO 块装配 / k 折叠单测（wave-23/A1 阶段 2 门）。

门 2（阶段 2 判据）：
- 块装配对**稠密参考**（同数据直接构造 -> 此处用更强的实空间三维直接求积）逐元素对照；
- k 折叠 ``H(k) = Σ_R H(R) e^{i k·R}`` 对显式求和对照（含非 Γ 点相位）。
"""

from __future__ import annotations

import numpy as np
import pytest

from adm.ao.angular import build_gaunt_table
from adm.ao.blocks import assemble_pair_blocks, calc_system_layout, fold_to_k
from adm.ao.neighbors import build_neighbor_pairs
from adm.ao.radial import OPERATOR_KINETIC, OPERATOR_OVERLAP
from adm.ao.sparse import calc_dense
from adm.ao.two_center import build_two_center_table

from .conftest import ALPHA, direct_two_center, gaussian_basis

RCUT = 7.0
DIMER_POSITIONS = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.2]])


def function_table(basis) -> list[tuple[int, int, int]]:
    """basis 内基函数序 → ``(orbital_index, l, m)``（m 升序，与装配层一致的唯一约定）。"""
    table: list[tuple[int, int, int]] = []
    for orbital_index, orbital in enumerate(basis.meta["orbitals"]):
        angular = int(orbital["l"])
        for magnetic in range(-angular, angular + 1):
            table.append((orbital_index, angular, magnetic))
    return table


@pytest.fixture(scope="module")
def dimer(tmp_path_factory):
    path = tmp_path_factory.mktemp("ao_blocks") / "gaussian_sp.npz"
    basis = gaussian_basis(path, [0, 1])
    table = build_two_center_table([basis])
    gaunt = build_gaunt_table(1)
    return basis, table, gaunt


def _dimer_blocks(basis, table, gaunt):
    atom_basis = np.array([0, 0])
    pairs = build_neighbor_pairs(DIMER_POSITIONS, None, np.array([RCUT, RCUT]))
    return assemble_pair_blocks(
        [basis], atom_basis, gaunt, table, DIMER_POSITIONS, None, pairs
    )


def test_block_assembly_matches_direct_real_space(dimer):
    """阶段 2 硬门：每个 ``(I, J, R)`` 块的每个元素对实空间直接求积（门 1e-7 相对）。"""
    basis, table, gaunt = dimer
    blocks = _dimer_blocks(basis, table, gaunt)
    mapping = function_table(basis)
    worst = 0.0
    for operator in (OPERATOR_OVERLAP, OPERATOR_KINETIC):
        for atom_i, atom_j in [(0, 0), (0, 1), (1, 0), (1, 1)]:
            block = blocks[operator][(atom_i, atom_j, (0, 0, 0))]
            vector = DIMER_POSITIONS[atom_j] - DIMER_POSITIONS[atom_i]
            for local_a, (orbital_a, l_a, m_a) in enumerate(mapping):
                for local_b, (orbital_b, l_b, m_b) in enumerate(mapping):
                    reference = direct_two_center(
                        basis, orbital_a, orbital_b, l_a, m_a, l_b, m_b, vector,
                        operator=operator, alpha=ALPHA,
                    )
                    scale = max(abs(reference), 1e-3)
                    error = abs(block[local_a, local_b] - reference) / scale
                    worst = max(worst, error)
                    assert error < 1e-7, (
                        operator, atom_i, atom_j, local_a, local_b,
                        block[local_a, local_b], reference,
                    )
    assert worst < 1e-7
    assert len(blocks[OPERATOR_OVERLAP]) == 4


def test_block_symmetry_zeros_are_exact(dimer):
    """角向选择规则：``R ∥ z`` 时与 z 轴正交的 m 分量矩阵元**精确** 0。"""
    basis, table, gaunt = dimer
    blocks = _dimer_blocks(basis, table, gaunt)
    overlap = blocks[OPERATOR_OVERLAP][(0, 1, (0, 0, 0))]
    mapping = function_table(basis)
    for local_a, (_, l_a, m_a) in enumerate(mapping):
        for local_b, (_, l_b, m_b) in enumerate(mapping):
            value = overlap[local_a, local_b]
            assert value == 0.0 or abs(value) > 1e-4
            if l_a and not l_b:
                expected_nonzero = m_a == 0
            elif l_b and not l_a:
                expected_nonzero = m_b == 0
            elif l_a and l_b:
                expected_nonzero = m_a == m_b
            else:
                expected_nonzero = True
            assert (value != 0.0) == expected_nonzero, (local_a, local_b, value)


def test_fold_to_k_gamma_equals_block_dense_sum(dimer):
    """Γ 点折叠 = 各块按 ``(I, J)`` 落位后求和（实数、对称）。"""
    basis, table, gaunt = dimer
    blocks = _dimer_blocks(basis, table, gaunt)
    atom_basis = np.array([0, 0])
    folded = fold_to_k(blocks, None, None, [basis], atom_basis)
    n_functions, atom_offsets = calc_system_layout([basis], atom_basis)
    assert n_functions == 8
    for operator in (OPERATOR_OVERLAP, OPERATOR_KINETIC):
        dense = calc_dense(folded[operator])
        reference = np.zeros((n_functions, n_functions))
        for (atom_i, atom_j, _), block in blocks[operator].items():
            rows = slice(atom_offsets[atom_i], atom_offsets[atom_i + 1])
            columns = slice(atom_offsets[atom_j], atom_offsets[atom_j + 1])
            reference[rows, columns] += block
        assert np.allclose(dense, reference, rtol=0.0, atol=1e-14)
        assert np.allclose(dense, dense.T, rtol=0.0, atol=1e-12)
    assert folded[OPERATOR_OVERLAP].data.dtype == np.float64


def test_fold_to_k_periodic_phase_matches_explicit_sum(dimer):
    """周期 ``H(k) = Σ_S H_S e^{i k·(S·L)}``：非 Γ 点对显式求和逐元对照 + 厄米性。"""
    basis, table, gaunt = dimer
    lattice = np.diag([3.4, 3.4, 3.4])
    positions = np.array([[0.0, 0.0, 0.0], [0.4, 0.3, 0.2]])
    atom_basis = np.array([0, 0])
    pairs = build_neighbor_pairs(positions, lattice, np.array([RCUT, RCUT]))
    assert np.unique(pairs[2], axis=0).shape[0] > 1
    blocks = assemble_pair_blocks([basis], atom_basis, gaunt, table, positions, lattice, pairs)
    wavevector = np.array([0.0, 0.0, 0.7])
    folded = fold_to_k(blocks, lattice, wavevector, [basis], atom_basis)
    n_functions, atom_offsets = calc_system_layout([basis], atom_basis)
    for operator in (OPERATOR_OVERLAP, OPERATOR_KINETIC):
        dense = calc_dense(folded[operator])
        reference = np.zeros((n_functions, n_functions), dtype=np.complex128)
        for (atom_i, atom_j, offset), block in blocks[operator].items():
            phase = np.exp(1j * float(wavevector @ (np.asarray(offset) @ lattice)))
            rows = slice(atom_offsets[atom_i], atom_offsets[atom_i + 1])
            columns = slice(atom_offsets[atom_j], atom_offsets[atom_j + 1])
            reference[rows, columns] += block * phase
        assert np.allclose(dense, reference, rtol=0.0, atol=1e-13)
        assert np.allclose(dense, dense.conj().T, rtol=0.0, atol=1e-11)
    assert folded[OPERATOR_OVERLAP].data.dtype == np.complex128
    negative = fold_to_k(blocks, lattice, -wavevector, [basis], atom_basis)
    assert np.allclose(
        calc_dense(folded[OPERATOR_OVERLAP]),
        calc_dense(negative[OPERATOR_OVERLAP]).conj(),
        rtol=0.0, atol=1e-11,
    )


def test_fold_to_k_skips_pairs_beyond_cutoff(dimer):
    """离截断外的近邻对即使被传进装配层也被跳过（双保险）。"""
    basis, table, gaunt = dimer
    atom_basis = np.array([0, 0])
    far_positions = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 20.0]])
    pairs = (
        np.array([0, 1], dtype=np.int64),
        np.array([1, 0], dtype=np.int64),
        np.zeros((2, 3), dtype=np.int64),
    )
    blocks = assemble_pair_blocks(
        [basis], atom_basis, gaunt, table, far_positions, None, pairs
    )
    assert blocks[OPERATOR_OVERLAP] == {}
    folded = fold_to_k(blocks, None, None, [basis], atom_basis)
    assert folded[OPERATOR_OVERLAP].nnz == 0
    assert calc_dense(folded[OPERATOR_OVERLAP]).shape == (8, 8)


def test_system_layout_matches_orbital_expansion(dimer):
    """布局：每原子基函数数 = Σ(2l+1)（s+p = 1+3 = 4），原子偏移为前缀和。"""
    basis, _, _ = dimer
    n_functions, atom_offsets = calc_system_layout([basis], np.array([0, 0, 0]))
    assert n_functions == 12
    assert list(atom_offsets) == [0, 4, 8, 12]
    with pytest.raises(ValueError):
        calc_system_layout([basis], np.array([1]))
