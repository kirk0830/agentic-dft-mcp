"""AO 最小闭环端到端单测（wave-23/A1 阶段 4 门）：写回 + 能量/占据数对独立参考。

门 4（阶段 4 判据）：
- 端到端能量 / 占据数对**独立参考**：二原子 s-only 体系的广义本征值有闭式 2 级解
  ``ε± = (t0 ± t)/(1 ± s)``（t0/t/s 由实空间三维求积**独立**给出）；
- 占据数由仓库既有占据 kernel 给（``adm.scf.occupation``，Hartree 制：1 Ry = ½ Ha）；
- 本征对写回我方对象 ``AoEigenPair``（字段/形状/收敛判读）。
"""

from __future__ import annotations

import numpy as np
import pytest

from adm.ao import run_minimal_loop
from adm.ao.angular import build_gaunt_table
from adm.ao.blocks import assemble_pair_blocks, fold_to_k
from adm.ao.neighbors import build_neighbor_pairs
from adm.ao.radial import OPERATOR_OVERLAP
from adm.ao.solve import AoEigenPair
from adm.ao.sparse import calc_dense
from adm.ao.two_center import build_two_center_table
from adm.scf.occupation import calc_occ_fermi_entropy

from .conftest import ALPHA, direct_two_center, gaussian_basis

RCUT = 7.0
SMOKE = 0.001  # Hartree 展宽

__all__ = ["calc_occupations"]


def calc_occupations(eigenvalues_ry: np.ndarray, n_electrons: float, sigma_ha: float) -> np.ndarray:
    """本征值（Ry）→ 占据数（消费仓库占据 kernel；Hartree 换算在边界做）。"""
    occupation, _, _ = calc_occ_fermi_entropy(
        np.asarray(eigenvalues_ry, dtype=np.float64) / 2.0, n_electrons, sigma_ha
    )
    return np.asarray(occupation, dtype=np.float64).ravel()


@pytest.fixture(scope="module")
def s_only_basis(tmp_path_factory):
    path = tmp_path_factory.mktemp("ao_loop") / "gaussian_s.npz"
    return gaussian_basis(path, [0])


def _two_level_reference(basis, positions) -> np.ndarray:
    """闭式 2 级参考：``ε± = (t0 ± t)/(1 ± s)``（三个量由实空间直接求积给出）。"""
    t0 = direct_two_center(basis, 0, 0, 0, 0, 0, 0, np.zeros(3), operator="kinetic", alpha=ALPHA)
    t = direct_two_center(basis, 0, 0, 0, 0, 0, 0, positions[1], operator="kinetic", alpha=ALPHA)
    s = direct_two_center(basis, 0, 0, 0, 0, 0, 0, positions[1], operator="overlap", alpha=ALPHA)
    return np.array(sorted([(t0 - t) / (1.0 - s), (t0 + t) / (1.0 + s)]))


def test_closed_loop_energies_match_two_level_reference(s_only_basis):
    """阶段 4 硬门：端到端能量对闭式 2 级参考（lobpcg 与 dense 两路由一致）。"""
    positions = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.2]])
    atom_basis = np.zeros(2, dtype=np.int64)
    reference = _two_level_reference(s_only_basis, positions)
    for method in ("lobpcg", "dense"):
        result = run_minimal_loop(
            [s_only_basis], atom_basis, positions, n_bands=2, method=method
        )
        assert isinstance(result, AoEigenPair)
        assert result.eigenvalues.shape == (2,)
        assert result.coefficients.shape == (2, 2)
        assert result.converged
        assert np.allclose(result.eigenvalues, reference, rtol=1e-7, atol=1e-8)
    assert reference[0] < reference[1]


def test_closed_loop_coefficients_are_s_orthonormal(s_only_basis):
    """写回的本征矢满足 ``cᵀ S c = I``、且残差 ``‖Hc − εSc‖`` 达收敛门。"""
    positions = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.2]])
    atom_basis = np.zeros(2, dtype=np.int64)
    result = run_minimal_loop([s_only_basis], atom_basis, positions, n_bands=2, method="dense")
    table = build_two_center_table([s_only_basis])
    pairs = build_neighbor_pairs(positions, None, np.full(2, RCUT))
    blocks = assemble_pair_blocks(
        [s_only_basis], atom_basis, build_gaunt_table(0), table, positions, None, pairs
    )
    overlap = calc_dense(fold_to_k(blocks, None, None, [s_only_basis], atom_basis)[OPERATOR_OVERLAP])
    gram = result.coefficients.T @ overlap @ result.coefficients
    assert np.allclose(gram, np.eye(2), atol=1e-10)
    assert np.all(result.residuals < 1e-10)


def test_closed_loop_occupations_match_integer_filling(s_only_basis):
    """占据数对独立参考（2 电子、带隙远大于展宽 ⇒ [2, 0]）+ 带能对参考。"""
    positions = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.2]])
    atom_basis = np.zeros(2, dtype=np.int64)
    result = run_minimal_loop([s_only_basis], atom_basis, positions, n_bands=2, method="dense")
    reference = _two_level_reference(s_only_basis, positions)
    occupations = calc_occupations(result.eigenvalues, 2.0, SMOKE)
    reference_occupations = calc_occupations(reference, 2.0, SMOKE)
    assert occupations == pytest.approx(reference_occupations, abs=1e-12)
    assert occupations[0] == pytest.approx(2.0, abs=1e-6)
    assert occupations[1] < 1e-20
    band_energy = float(np.dot(occupations, result.eigenvalues))
    assert band_energy == pytest.approx(2.0 * reference[0], rel=1e-7)


def test_closed_loop_periodic_k_point_inversion_symmetry(s_only_basis):
    """周期 1 原子胞：``ε(k) = ε(−k)``，且与 Γ 点不同（k 折叠确实作用于相位）。"""
    short_basis = gaussian_basis_small()
    positions = np.array([[0.0, 0.0, 0.0]])
    atom_basis = np.zeros(1, dtype=np.int64)
    lattice = np.diag([5.0, 5.0, 5.0])
    wavevector = np.array([0.0, 0.0, 0.3])
    gamma = run_minimal_loop([short_basis], atom_basis, positions, lattice=lattice, n_bands=1)
    forward = run_minimal_loop(
        [short_basis], atom_basis, positions, lattice=lattice, k_point=wavevector, n_bands=1
    )
    backward = run_minimal_loop(
        [short_basis], atom_basis, positions, lattice=lattice, k_point=-wavevector, n_bands=1
    )
    assert forward.eigenvalues == pytest.approx(backward.eigenvalues, rel=1e-10)
    assert abs(forward.eigenvalues[0] - gamma.eigenvalues[0]) > 1e-3
    del s_only_basis


_CACHE: dict[str, object] = {}


def gaussian_basis_small():
    """周期测试用短截断 basis（``rcut=4``，镜像数少、跑得快）。"""
    if "small" not in _CACHE:
        import tempfile
        from pathlib import Path

        path = Path(tempfile.mkdtemp()) / "gaussian_s_small.npz"
        _CACHE["small"] = gaussian_basis(path, [0], rcut=4.0)
    return _CACHE["small"]
