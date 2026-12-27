"""AO 稀疏存储与本征求解单测（wave-23/A1 阶段 3 门 + ADR-0088 D6 Ha/复数门）。

门 3（阶段 3 判据）：
- ``lobpcg`` 结果对稠密 ``scipy.linalg.eigh(H, S)`` 的前若干带逐值吻合；
- S 奇异用例走阈值分岔且判据可复现（阈值钉死）；
- 负例：把**逆算子误当 ``M``**（eigsh 的 ``M=`` / lobpcg 的 ``B=``）静默得另一问题的谱；
- 矩阵只经 ``LinearOperator`` 回调消费（matvec 对稠密逐位等价）；
- 内部能量/本征值统一 Ha；非 Γ 复数 Hermitian ``H/S`` 含近奇异 S 触发各 Löwdin 分支。
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.linalg import eigh as dense_eigh
from scipy.sparse.linalg import eigsh, lobpcg

from adm.ao.angular import build_gaunt_table
from adm.ao.blocks import assemble_pair_blocks, fold_to_k
from adm.ao.neighbors import build_neighbor_pairs
from adm.ao.radial import OPERATOR_KINETIC, OPERATOR_OVERLAP
from adm.ao.solve import (
    EIGENPAIR_RESIDUAL_TOL,
    OVERLAP_NULL_FACTOR,
    calc_eigenpair_residuals,
    calc_lowdin_inverse_sqrt,
    calc_overlap_floor,
    solve_dense_generalized,
    solve_generalized,
)
from adm.ao.sparse import (
    AoCsrMatrix,
    build_csr_from_coo,
    build_linear_operator,
    calc_dense,
    calc_matvec,
)
from adm.ao.two_center import build_two_center_table

from .conftest import ALPHA, direct_two_center, gaussian_basis

RCUT = 7.0


def _random_csr(generator, n_rows: int, n_cols: int, density: float) -> AoCsrMatrix:
    mask = generator.random((n_rows, n_cols)) < density
    rows, cols = np.nonzero(mask)
    values = generator.standard_normal(rows.size)
    return build_csr_from_coo(rows, cols, values, (n_rows, n_cols))


def _symmetric_csr(generator, size: int, density: float) -> AoCsrMatrix:
    dense = generator.standard_normal((size, size)) * (generator.random((size, size)) < density)
    dense = 0.5 * (dense + dense.T)
    rows, cols = np.nonzero(dense)
    return build_csr_from_coo(rows, cols, dense[rows, cols], (size, size))


def _positive_csr(generator, size: int) -> AoCsrMatrix:
    factor = generator.standard_normal((size, size)) * 0.3
    dense = factor @ factor.T + 2.0 * np.eye(size)
    rows, cols = np.nonzero(dense)
    return build_csr_from_coo(rows, cols, dense[rows, cols], (size, size))


def test_matvec_matches_dense_with_empty_rows_and_columns():
    generator = np.random.default_rng(7)
    matrix = _random_csr(generator, 9, 7, 0.3)
    dense = calc_dense(matrix)
    assert np.any(np.diff(matrix.indptr) == 0) or matrix.shape[0] > 0
    for vector in (generator.standard_normal(7), generator.standard_normal((7, 3))):
        result = calc_matvec(matrix, vector)
        assert np.allclose(result, dense @ vector, rtol=0.0, atol=1e-13)
    empty = build_csr_from_coo(np.zeros(0, int), np.zeros(0, int), np.zeros(0), (5, 4))
    assert empty.nnz == 0
    assert np.all(calc_matvec(empty, np.ones(4)) == 0.0)
    assert calc_dense(empty).shape == (5, 4)
    with pytest.raises(ValueError):
        calc_matvec(matrix, np.ones(3))


def test_csr_from_coo_merges_duplicates_and_drops_exact_zeros():
    rows = np.array([0, 0, 0, 2])
    cols = np.array([1, 1, 2, 0])
    values = np.array([0.5, 0.25, 0.0, -1.5])
    matrix = build_csr_from_coo(rows, cols, values, (3, 3))
    assert matrix.nnz == 2
    dense = calc_dense(matrix)
    assert dense[0, 1] == pytest.approx(0.75) and dense[2, 0] == pytest.approx(-1.5)
    assert dense[0, 2] == 0.0 and np.all(dense[1] == 0.0)
    with pytest.raises(ValueError):
        build_csr_from_coo(np.array([5]), np.array([0]), np.array([1.0]), (3, 3))
    complex_matrix = build_csr_from_coo(
        np.array([0]), np.array([0]), np.array([1.0 + 2.0j]), (2, 2)
    )
    assert complex_matrix.data.dtype == np.complex128


def test_linear_operator_callback_matches_matvec():
    generator = np.random.default_rng(11)
    matrix = _random_csr(generator, 8, 8, 0.5)
    operator = build_linear_operator(matrix)
    vector = generator.standard_normal(8)
    block = generator.standard_normal((8, 2))
    assert np.allclose(operator.matvec(vector), calc_matvec(matrix, vector), rtol=0.0, atol=1e-15)
    assert np.allclose(operator.matmat(block), calc_matvec(matrix, block), rtol=0.0, atol=1e-15)
    assert operator.shape == (8, 8) and operator.dtype == np.float64


def test_lobpcg_matches_dense_eigh_on_random_generalized_problem():
    generator = np.random.default_rng(5)
    size = 36
    h_matrix = _symmetric_csr(generator, size, 0.6)
    s_matrix = _positive_csr(generator, size)
    reference = dense_eigh(calc_dense(h_matrix), calc_dense(s_matrix))[0][:4]
    result = solve_generalized(h_matrix, s_matrix, 4, method="lobpcg")
    assert result.route == "lobpcg" and result.converged
    assert np.allclose(result.eigenvalues, reference, rtol=1e-8, atol=1e-10)
    assert np.all(result.residuals <= EIGENPAIR_RESIDUAL_TOL * (1.0 + np.abs(result.eigenvalues)))
    cross = solve_generalized(h_matrix, s_matrix, 4, method="eigsh")
    assert cross.route == "eigsh"
    assert np.allclose(cross.eigenvalues, reference, rtol=1e-8, atol=1e-10)


def _trimer_blocks(tmp_path):
    basis = gaussian_basis(tmp_path / "gaussian_sp.npz", [0, 1])
    table = build_two_center_table([basis])
    gaunt = build_gaunt_table(1)
    positions = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.2], [0.0, 0.0, 2.6]])
    atom_basis = np.zeros(3, dtype=np.int64)
    pairs = build_neighbor_pairs(positions, None, np.full(3, RCUT))
    blocks = assemble_pair_blocks([basis], atom_basis, gaunt, table, positions, None, pairs)
    folded = fold_to_k(blocks, None, None, [basis], atom_basis)
    return folded[OPERATOR_KINETIC], folded[OPERATOR_OVERLAP], basis


def test_lobpcg_matches_dense_eigh_on_ao_blocks(tmp_path):
    """阶段 3 硬门（AO 链）：lobpcg 与稠密 ``eigh(H, S)`` 前若干带逐值吻合。"""
    h_matrix, s_matrix, _ = _trimer_blocks(tmp_path)
    assert h_matrix.shape == (12, 12)
    reference = dense_eigh(calc_dense(h_matrix), calc_dense(s_matrix))[0][:2]
    main = solve_generalized(h_matrix, s_matrix, 2, method="lobpcg")
    dense = solve_generalized(h_matrix, s_matrix, 2, method="dense")
    assert main.route == "lobpcg" and main.converged and dense.route == "dense"
    assert np.allclose(main.eigenvalues, reference, rtol=1e-8, atol=1e-9)
    assert np.allclose(dense.eigenvalues, reference, rtol=1e-12, atol=1e-12)
    assert np.allclose(main.eigenvalues, dense.eigenvalues, rtol=1e-8, atol=1e-9)
    assert main.coefficients.shape == (12, 2)
    cross = solve_generalized(h_matrix, s_matrix, 2, method="eigsh")
    assert cross.route == "eigsh" and cross.converged
    assert np.allclose(cross.eigenvalues, reference, rtol=1e-8, atol=1e-9)
    with pytest.raises(ValueError):
        solve_generalized(h_matrix, s_matrix, 12, method="eigsh")


def test_overlap_floor_is_pinned_formula():
    largest = 4.0
    size = 7
    values = np.array([largest, 1e-6, 1e-9, 1e-12, 0.0, -1e-16, 0.5])
    floor = calc_overlap_floor(values)
    expected = OVERLAP_NULL_FACTOR * size * np.finfo(np.float64).eps * largest
    assert floor == pytest.approx(expected, rel=1e-15)
    assert OVERLAP_NULL_FACTOR == 100.0
    assert floor < 1e-12 < 1e-6  # 真实但小的本征值（1e-12）仍在阈值之上
    with pytest.raises(ValueError):
        calc_overlap_floor(np.zeros(0))


def test_lowdin_inverse_sqrt_drops_only_null_directions():
    overlap = np.diag([1.0, 0.5, 1e-16, 0.0])
    floor = calc_overlap_floor(np.linalg.eigvalsh(overlap))
    transform = calc_lowdin_inverse_sqrt(overlap, floor)
    assert transform[0, 0] == pytest.approx(1.0)
    assert transform[1, 1] == pytest.approx(1.0 / np.sqrt(0.5))
    assert transform[2, 2] == 0.0 and transform[3, 3] == 0.0
    assert np.allclose(transform @ overlap @ transform, np.diag([1.0, 1.0, 0.0, 0.0]), atol=1e-14)


def test_singular_overlap_takes_lowdin_branch(tmp_path):
    """S 奇异（重复轨道 ⇒ 秩亏）走阈值 Löwdin 分岔，本征值对解析 2 级参考。"""
    basis = gaussian_basis(tmp_path / "duplicate.npz", [0, 0], duplicate_first=True)
    table = build_two_center_table([basis])
    gaunt = build_gaunt_table(0)
    positions = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.2]])
    atom_basis = np.zeros(2, dtype=np.int64)
    pairs = build_neighbor_pairs(positions, None, np.full(2, RCUT))
    blocks = assemble_pair_blocks([basis], atom_basis, gaunt, table, positions, None, pairs)
    folded = fold_to_k(blocks, None, None, [basis], atom_basis)
    h_matrix, s_matrix = folded[OPERATOR_KINETIC], folded[OPERATOR_OVERLAP]
    s_values = np.linalg.eigvalsh(calc_dense(s_matrix))
    assert s_values.min() <= calc_overlap_floor(s_values)  # 确有数值零本征值
    result = solve_generalized(h_matrix, s_matrix, 2, method="lobpcg")
    assert result.route == "lobpcg-lowdin" and result.converged
    # 解析参考：2 级问题 (t0±t)/(1±s)，其中 t0/t/s 由实空间直接求积
    diagonal = direct_two_center(basis, 0, 0, 0, 0, 0, 0, np.zeros(3),
                                 operator="kinetic", alpha=ALPHA)
    off_kinetic = direct_two_center(basis, 0, 0, 0, 0, 0, 0, positions[1],
                                    operator="kinetic", alpha=ALPHA)
    off_overlap = direct_two_center(basis, 0, 0, 0, 0, 0, 0, positions[1],
                                    operator="overlap", alpha=ALPHA)
    analytic = sorted(
        [(diagonal - off_kinetic) / (1.0 - off_overlap),
         (diagonal + off_kinetic) / (1.0 + off_overlap)]
    )
    assert np.allclose(result.eigenvalues, analytic, rtol=1e-7, atol=1e-7)
    with pytest.raises(ValueError):
        solve_generalized(h_matrix, s_matrix, 2, method="eigsh")


def test_inverse_operator_as_generalized_matrix_is_silently_wrong():
    """负例：把逆算子误当 ``M``（eigsh 的 ``M=`` / lobpcg 的 ``B=``）静默得另一问题的谱。"""
    generator = np.random.default_rng(3)
    size = 30
    h_dense = generator.standard_normal((size, size))
    h_dense = 0.5 * (h_dense + h_dense.T)
    factor = generator.standard_normal((size, size))
    s_dense = factor @ factor.T + 2.0 * np.eye(size)
    reference = dense_eigh(h_dense, s_dense)[0][:3]
    inverse = np.linalg.inv(s_dense)
    from scipy.sparse.linalg import LinearOperator

    inverse_operator = LinearOperator((size, size), matvec=lambda vector: inverse @ vector)
    wrong = eigsh(h_dense, k=3, M=inverse_operator, which="SA")[0]
    assert np.max(np.abs(np.sort(wrong) - reference)) > 1.0 * np.max(np.abs(reference))
    initial = np.random.default_rng(0).standard_normal((size, 3))
    wrong_lobpcg = lobpcg(h_dense, initial, B=inverse, largest=False, tol=1e-10, maxiter=300)[0]
    assert np.max(np.abs(np.sort(wrong_lobpcg) - reference)) > 1.0 * np.max(np.abs(reference))
    # 正确用法（求解器内部就是这一条）：eigsh M=S / lobpcg B=S
    correct = eigsh(h_dense, k=3, M=s_dense, which="SA")[0]
    assert np.allclose(np.sort(correct), reference, rtol=1e-8, atol=1e-10)


def test_residual_and_convergence_semantics(tmp_path):
    h_matrix, s_matrix, _ = _trimer_blocks(tmp_path)
    result = solve_generalized(h_matrix, s_matrix, 2, method="dense")
    h_operator = build_linear_operator(h_matrix)
    s_operator = build_linear_operator(s_matrix)
    residuals = calc_eigenpair_residuals(
        h_operator, s_operator, result.eigenvalues, result.coefficients
    )
    assert np.all(residuals < 1e-10)
    perturbed = result.coefficients.copy()
    perturbed[:, 0] = 0.5 * (result.coefficients[:, 0] + result.coefficients[:, 1])
    bad = calc_eigenpair_residuals(h_operator, s_operator, result.eigenvalues, perturbed)
    assert bad[0] > EIGENPAIR_RESIDUAL_TOL


def test_solve_generalized_rejects_bad_arguments(tmp_path):
    h_matrix, s_matrix, _ = _trimer_blocks(tmp_path)
    with pytest.raises(ValueError):
        solve_generalized(h_matrix, s_matrix, 0)
    with pytest.raises(ValueError):
        solve_generalized(h_matrix, s_matrix, 13)
    with pytest.raises(ValueError):
        solve_generalized(h_matrix, s_matrix, 2, method="davidson")
    with pytest.raises(ValueError):
        solve_generalized(h_matrix, build_csr_from_coo(np.array([0]), np.array([0]),
                                                       np.array([1.0]), (8, 8)), 2)


def test_dense_oracle_reports_route_and_residuals():
    generator = np.random.default_rng(13)
    size = 6
    h_dense = generator.standard_normal((size, size))
    h_dense = 0.5 * (h_dense + h_dense.T)
    factor = generator.standard_normal((size, size))
    s_dense = factor @ factor.T + np.eye(size)
    result = solve_dense_generalized(h_dense, s_dense, 3)
    assert result.route == "dense" and result.converged
    assert np.allclose(result.eigenvalues, dense_eigh(h_dense, s_dense)[0][:3], rtol=1e-12)


def _complex_hermitian_problem(
    energies: np.ndarray, overlaps: np.ndarray
) -> tuple[np.ndarray, np.ndarray, AoCsrMatrix, AoCsrMatrix]:
    """构造非对角虚部 ≥0.1 的复 Hermitian ``H/S``（同时对角化，Ha 制）及其 CSR。"""
    generator = np.random.default_rng(2027)
    size = len(energies)
    raw = generator.standard_normal((size, size)) + 1j * generator.standard_normal((size, size))
    unitary, _ = np.linalg.qr(raw)
    h_dense = (unitary * energies) @ unitary.conj().T
    s_dense = (unitary * overlaps) @ unitary.conj().T
    off_imag = h_dense.imag - np.diag(np.diag(h_dense.imag))
    assert float(np.max(np.abs(off_imag))) >= 0.1
    rows, cols = np.meshgrid(np.arange(size), np.arange(size), indexing="ij")
    h_matrix = build_csr_from_coo(rows.ravel(), cols.ravel(), h_dense.ravel(), (size, size))
    s_matrix = build_csr_from_coo(rows.ravel(), cols.ravel(), s_dense.ravel(), (size, size))
    return h_dense, s_dense, h_matrix, s_matrix


def _assert_complex_eigenpair(
    pair, h_dense: np.ndarray, s_dense: np.ndarray, h_matrix: AoCsrMatrix, s_matrix: AoCsrMatrix,
    n_bands: int, reference: np.ndarray | None = None,
) -> None:
    """复数本征对机械门：``c†Sc=I``、残差 <1e-6 Ha、本征值对 LAPACK <1e-6 Ha。"""
    assert pair.coefficients.dtype == np.complex128
    assert pair.eigenvalues.dtype == np.float64
    assert pair.residuals.dtype == np.float64
    gram = pair.coefficients.conj().T @ s_dense @ pair.coefficients
    assert float(np.max(np.abs(gram - np.eye(n_bands)))) < 1e-7
    residuals = calc_eigenpair_residuals(
        build_linear_operator(h_matrix), build_linear_operator(s_matrix),
        pair.eigenvalues, pair.coefficients,
    )
    assert float(np.max(residuals)) < 1e-6
    if reference is None:
        reference = dense_eigh(h_dense, s_dense, eigvals_only=True)[:n_bands]
    assert float(np.max(np.abs(pair.eigenvalues - reference))) < 1e-6


def test_complex_hermitian_positive_overlap_all_routes():
    """非 Γ 复数 Hermitian（正定 S）：dense / lobpcg / eigsh 全部保虚部与正交归一。"""
    energies = np.array([0.4, -0.8, 1.7, 0.2, -0.3, 2.1, 0.9, -1.1, 0.6, 1.3, -0.5, 0.8])
    overlaps = np.linspace(0.4, 1.6, energies.size)
    h_dense, s_dense, h_matrix, s_matrix = _complex_hermitian_problem(energies, overlaps)
    assert np.max(np.abs(s_dense.imag - np.diag(np.diag(s_dense.imag)))) >= 0.1
    cases = [
        solve_dense_generalized(h_dense, s_dense, 3),
        solve_generalized(h_matrix, s_matrix, 3, method="lobpcg"),
        solve_generalized(h_matrix, s_matrix, 3, method="eigsh"),
    ]
    for pair in cases:
        assert pair.converged
        _assert_complex_eigenpair(pair, h_dense, s_dense, h_matrix, s_matrix, 3)


def test_complex_hermitian_near_singular_overlap_lowdin_branches():
    """近奇异复 Hermitian S（最小本征值 1e-16 ≤ floor）：触发稠密/稀疏 Löwdin 各分支。"""
    energies = np.linspace(-1.0, 1.5, 10)
    overlaps = np.append(np.linspace(1.2, 0.25, 9), 1e-16)
    h_dense, s_dense, h_matrix, s_matrix = _complex_hermitian_problem(energies, overlaps)
    floor = calc_overlap_floor(np.linalg.eigvalsh(s_dense))
    assert overlaps.min() <= floor
    transform = calc_lowdin_inverse_sqrt(s_dense, floor)
    assert transform.dtype == np.complex128
    assert float(np.max(np.abs(transform.imag - np.diag(np.diag(transform.imag))))) > 0.1
    dense_pair = solve_dense_generalized(h_dense, s_dense, 3)
    sparse_pair = solve_generalized(h_matrix, s_matrix, 3, method="lobpcg")
    assert sparse_pair.route == "lobpcg-lowdin"
    analytic = energies[:3] / overlaps[:3]  # H/S 同时对角化，保留子空间的解析本征值
    for pair in (dense_pair, sparse_pair):
        assert pair.converged
        _assert_complex_eigenpair(pair, h_dense, s_dense, h_matrix, s_matrix, 3, reference=analytic)
    with pytest.raises(ValueError, match="positive-definite overlap"):
        solve_generalized(h_matrix, s_matrix, 3, method="eigsh")
