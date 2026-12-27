"""AO-P02 解析位置导数验收：立体谐齐次多项式梯度、S/T/V_kb 跨结点 FD 与本征/力链。

所有导数均来自 :func:`adm.ao.two_center.calc_profile_derivatives_batch` 的同一三次样条解析导
与立体谐齐次多项式解析微分（无表格差分）；中心 FD 探针钉死符号与归一因子。
"""

from __future__ import annotations

import numpy as np
import pytest

from adm.ao.angular import build_gaunt_table, calc_solid_harmonic
from adm.ao.blocks import assemble_pair_blocks, fold_to_k
from adm.ao.derivatives import (
    calc_pair_block_position_gradient,
    calc_solid_harmonic_gradient,
)
from adm.ao.kb import (
    assemble_kb_matrix_blocks,
    build_kb_projection_table,
    calc_kb_matrix_block_derivatives,
    extract_kb_projector_radials,
)
from adm.ao.neighbors import build_neighbor_pairs
from adm.ao.radial import OPERATOR_KINETIC, OPERATOR_OVERLAP
from adm.ao.solve import solve_dense_generalized
from adm.ao.sparse import calc_dense
from adm.ao.two_center import build_two_center_table, calc_profile_derivatives_batch

from .conftest import ALPHA, gaussian_basis

K_IRRATIONAL = np.array([0.37, -0.21, 0.53], dtype=np.float64)
RCUT = 7.0
NON_ORTHOGONAL_CELL = np.array(
    [[5.4, 0.3, -0.2], [0.1, 5.8, 0.4], [-0.3, 0.2, 6.1]], dtype=np.float64
)
NON_AXIS_DIRECTION = np.array([0.61, -0.37, 0.70], dtype=np.float64)
NON_AXIS_DIRECTION /= np.linalg.norm(NON_AXIS_DIRECTION)


def test_solid_harmonic_gradient_is_analytic_for_all_l():
    """``∇(r^l y_lm)`` 齐次多项式解析微分在一般向量与 d=0 极限均对齐中心 FD。"""
    vector = np.array([0.43, -0.71, 0.92])
    delta = 1e-6
    for angular in range(5):
        analytic = calc_solid_harmonic_gradient(angular, vector)
        fd = np.zeros_like(analytic)
        for axis in range(3):
            step = np.zeros(3)
            step[axis] = delta
            fd[axis] = (
                calc_solid_harmonic(angular, (vector + step)[np.newaxis, :])[0]
                - calc_solid_harmonic(angular, (vector - step)[np.newaxis, :])[0]
            ) / (2.0 * delta)
        assert np.max(np.abs(analytic - fd)) < 1e-9
        # 齐次性：∇S_lm(d)·d = l·S_lm(d)
        assert np.allclose(analytic.T @ vector, angular * calc_solid_harmonic(angular, vector[np.newaxis, :])[0],
                           rtol=0.0, atol=1e-12)
    assert np.all(calc_solid_harmonic_gradient(0, np.zeros(3)) == 0.0)
    # l=1 在原点梯度为常数（非 0/0）
    assert np.allclose(
        calc_solid_harmonic_gradient(1, np.zeros(3)),
        np.stack([
            calc_solid_harmonic(1, np.eye(3)[axis][np.newaxis, :])[0]
            for axis in range(3)
        ], axis=0),
        rtol=0.0, atol=1e-14,
    )


def test_profile_derivatives_against_gaussian_analytic(tmp_path):
    """对解析高斯重叠/动能的 dG/dR 验证单位与归一（overlap Bohr⁻¹、kinetic Ha/Bohr）。"""
    basis = gaussian_basis(tmp_path / "gaussian_deriv.npz", [0], alpha=ALPHA, step=0.01, rcut=RCUT)
    table = build_two_center_table([basis], step=0.01)
    key = table.index[(0, 0, 0)]
    radii = np.array([0.005, 0.01, 0.31, 1.2, 2.53])
    overlap_analytic = -ALPHA * radii * np.exp(-0.5 * ALPHA * radii**2)
    kinetic_analytic = (
        ALPHA * (-ALPHA * radii * (1.5 - 0.5 * ALPHA * radii**2) - ALPHA * radii)
        * np.exp(-0.5 * ALPHA * radii**2)
    )
    d_overlap = calc_profile_derivatives_batch(table, radii, OPERATOR_OVERLAP, np.array([key]))[:, 0]
    d_kinetic = calc_profile_derivatives_batch(table, radii, OPERATOR_KINETIC, np.array([key]))[:, 0]
    assert np.max(np.abs(d_overlap - overlap_analytic)) < 1e-8
    assert np.max(np.abs(d_kinetic - kinetic_analytic)) < 1e-8


def _s_t_position_gradient_fd(
    positions: np.ndarray,
    lattice: np.ndarray | None,
    basis,
    table,
    gaunt,
    pairs,
    delta: float,
    direction: np.ndarray,
) -> tuple[float, float]:
    """对 bra/ket 原子沿非轴向方向位移的中心差分与解析梯度最大误差 (S, T_Ha)。"""
    coords = np.asarray(positions, dtype=np.float64)
    atom_basis = np.zeros(coords.shape[0], dtype=np.int64)
    cutoffs = np.full(coords.shape[0], RCUT)
    grad_operators = {
        operator: calc_pair_block_position_gradient(
            [basis], atom_basis, gaunt, table, coords, lattice, pairs, operator
        )
        for operator in (OPERATOR_OVERLAP, OPERATOR_KINETIC)
    }
    worst = {OPERATOR_OVERLAP: 0.0, OPERATOR_KINETIC: 0.0}
    for moved_atom in range(coords.shape[0]):
        displaced = np.zeros_like(coords)
        displaced[moved_atom] = delta * direction
        plus = assemble_pair_blocks([basis], atom_basis, gaunt, table,
                                    coords + displaced, lattice, pairs)
        minus = assemble_pair_blocks([basis], atom_basis, gaunt, table,
                                     coords - displaced, lattice, pairs)
        for operator in worst:
            for key, gradient in grad_operators[operator].items():
                block_plus = plus[operator].get(key, np.zeros_like(gradient[0]))
                block_minus = minus[operator].get(key, np.zeros_like(gradient[0]))
                fd = (block_plus - block_minus) / (2.0 * delta)
                # ∂M/∂τ_i = −∇_{R_vec}M，∂M/∂τ_j = +∇_{R_vec}M；自块 i==j 两贡献抵消
                sign = (-1.0 if moved_atom == key[0] else 0.0) + (
                    1.0 if moved_atom == key[1] else 0.0
                )
                expected = sign * np.tensordot(gradient, direction, axes=([0], [0]))
                worst[operator] = max(worst[operator], float(np.max(np.abs(fd - expected))))
    return worst[OPERATOR_OVERLAP], worst[OPERATOR_KINETIC]


@pytest.mark.parametrize("delta", [1e-4, 5e-5])
def test_s_t_position_derivative_low_symmetry_periodic_fd(tmp_path, delta):
    """非正交低对称胞、非轴向位移、跨样条节点与 R≈0：S/T 解析导数 vs 中心 FD <1e-7。"""
    basis = gaussian_basis(tmp_path / "gaussian_fd.npz", [0, 1], alpha=ALPHA, step=0.01, rcut=RCUT)
    table = build_two_center_table([basis], step=0.01)
    gaunt = build_gaunt_table(1)
    # 构型 1：低对称非正交周期胞（含多个周期镜像）
    positions = np.array([[0.0, 0.0, 0.0], [0.37, -0.21, 2.53]], dtype=np.float64)
    pairs = build_neighbor_pairs(positions, NON_ORTHOGONAL_CELL, np.array([RCUT, RCUT]))
    err_s, err_t = _s_t_position_gradient_fd(
        positions, NON_ORTHOGONAL_CELL, basis, table, gaunt, pairs, delta, NON_AXIS_DIRECTION
    )
    assert err_s < 1e-7 and err_t < 1e-7
    # 构型 2：R≈0 小距离 + 非轴向方向（样条节点附近）
    close_positions = np.array([[0.0, 0.0, 0.0], [0.0023, -0.0017, 0.0011]], dtype=np.float64)
    close_pairs = build_neighbor_pairs(close_positions, None, np.array([RCUT, RCUT]))
    err_s0, err_t0 = _s_t_position_gradient_fd(
        close_positions, None, basis, table, gaunt, close_pairs, delta, NON_AXIS_DIRECTION
    )
    assert err_s0 < 1e-7 and err_t0 < 1e-7
    # 构型 3：距离落在样条节点 1.23 附近
    knot_positions = np.array([[0.0, 0.0, 0.0], [0.61, -0.82, 0.76]], dtype=np.float64)
    assert float(np.linalg.norm(knot_positions[1] - knot_positions[0])) == pytest.approx(1.274, abs=0.01)
    knot_pairs = build_neighbor_pairs(knot_positions, None, np.array([RCUT, RCUT]))
    err_sk, err_tk = _s_t_position_gradient_fd(
        knot_positions, None, basis, table, gaunt, knot_pairs, delta, NON_AXIS_DIRECTION
    )
    assert err_sk < 1e-7 and err_tk < 1e-7
    # 刚性平移不变：两原子共同平移时同一 offset 块不变（∂/∂τ_i + ∂/∂τ_j = 0）
    reference = assemble_pair_blocks([basis], np.zeros(2, dtype=np.int64), gaunt, table,
                                     positions, NON_ORTHOGONAL_CELL, pairs)[OPERATOR_OVERLAP]
    shifted = assemble_pair_blocks(
        [basis], np.zeros(2, dtype=np.int64), gaunt, table,
        positions + np.array([0.13, -0.07, 0.05]), NON_ORTHOGONAL_CELL, pairs,
    )[OPERATOR_OVERLAP]
    assert max(float(np.max(np.abs(reference[key] - shifted[key]))) for key in reference) < 1e-13


@pytest.fixture(scope="module")
def kb_deriv_setup(tmp_path_factory):
    basis = gaussian_basis(tmp_path_factory.mktemp("ao_kb_deriv") / "gaussian_sp.npz",
                           [0, 1], alpha=ALPHA, step=0.01, rcut=RCUT)
    mesh = np.arange(0.0, 12.0 + 1e-9, 0.01)
    channels = ((0, 0.35, 0.8), (0, -0.2, 1.4), (1, 0.15, 0.9))
    nonlocal_data = {"beta": [
        {"radial": mesh * c * np.exp(-a * mesh**2), "angular_momentum": l, "cutoff_radius": 6.0}
        for l, c, a in channels
    ]}
    projectors = extract_kb_projector_radials(nonlocal_data, mesh, dr=0.01, margin=4.0)
    projector_meta = {"H": projectors}
    dij = np.array([[0.4, 0.12, 0.0], [0.12, -0.25, 0.0], [0.0, 0.0, 0.3]], dtype=np.float64)
    dij_by_species = {"H": dij}
    projector_table = build_kb_projection_table([basis], projector_meta, dr=0.01)
    table = build_two_center_table([basis], step=0.01)
    gaunt = build_gaunt_table(2)
    return dict(
        basis=basis, projector_meta=projector_meta, dij_by_species=dij_by_species,
        projector_table=projector_table, table=table, gaunt=gaunt,
        atom_basis=np.array([0, 0], dtype=np.int64), species_of_atom=("H", "H"),
    )


@pytest.mark.parametrize("delta", [1e-4, 5e-5])
def test_kb_position_derivative_fd_and_translation_invariance(kb_deriv_setup, delta):
    """V_kb 对 bra/ket/投影子中心的解析导数 vs 中心 FD <1e-7，且 Σ_a ∂V/∂τ_a = 0。"""
    setup = kb_deriv_setup
    positions = np.array([[0.0, 0.0, 0.0], [0.37, -0.21, 2.53]], dtype=np.float64)
    args = (
        [setup["basis"]], setup["atom_basis"], positions, NON_ORTHOGONAL_CELL,
        setup["projector_table"], setup["projector_meta"], setup["dij_by_species"],
        setup["species_of_atom"],
    )
    derivatives = calc_kb_matrix_block_derivatives(*args)
    for moved_atom in range(positions.shape[0]):
        displaced = np.zeros_like(positions)
        displaced[moved_atom] = delta * NON_AXIS_DIRECTION
        plus = assemble_kb_matrix_blocks(*(args[:2] + (positions + displaced,) + args[3:]))
        minus = assemble_kb_matrix_blocks(*(args[:2] + (positions - displaced,) + args[3:]))
        worst = 0.0
        for key in set(plus) | set(minus):
            fd = (plus.get(key, np.zeros((4, 4))) - minus.get(key, np.zeros((4, 4)))) / (2.0 * delta)
            analytic = np.tensordot(
                derivatives.get(key, {}).get(moved_atom, np.zeros((3, 4, 4))),
                NON_AXIS_DIRECTION, axes=([0], [0]),
            )
            worst = max(worst, float(np.max(np.abs(fd - analytic))))
        assert worst < 1e-7
    invariance = max(
        float(np.max(np.abs(sum(atom_derivs.values()))))
        for atom_derivs in derivatives.values()
    )
    assert invariance < 1e-12


def _fold_gradient(gradient_blocks: dict, lattice, k_point, basis, atom_basis, axis: int, moved_atom: int):
    """把 (3, n_i, n_j) 导数块按 +ik·R 相位折叠成稠密矩阵（含 bra/ket 符号与自块抵消）。"""
    signed = {}
    for key, value in gradient_blocks.items():
        sign = (-1.0 if moved_atom == key[0] else 0.0) + (
            1.0 if moved_atom == key[1] else 0.0
        )
        if sign != 0.0:
            signed[key] = sign * value[axis]
    return calc_dense(fold_to_k({"d": signed}, lattice, k_point, basis, atom_basis)["d"])


def _fold_atom_gradient(atom_derivs: dict, lattice, k_point, basis, atom_basis, moved_atom: int, axis: int):
    """折叠 V_kb 按原子索引的导数块 ``{key: {atom: (3, n_i, n_j)}}``。"""
    blocks = {
        key: value[moved_atom][axis]
        for key, value in atom_derivs.items()
        if moved_atom in value
    }
    return calc_dense(fold_to_k({"d": blocks}, lattice, k_point, basis, atom_basis)["d"])


def test_eigenvalue_and_force_like_derivatives(kb_deriv_setup):
    """本征值/力链消费：S(k) 正定、dε/dτ 与 Tr(D dH/dτ) 对中心 FD 误差 <1e-7。"""
    setup = kb_deriv_setup
    lattice = NON_ORTHOGONAL_CELL
    positions = np.array([[0.0, 0.0, 0.0], [0.37, -0.21, 2.53]], dtype=np.float64)
    atom_basis = setup["atom_basis"]
    basis = [setup["basis"]]
    pairs = build_neighbor_pairs(positions, lattice, np.array([RCUT, RCUT]))
    common = (basis, atom_basis, positions, lattice, setup["projector_table"],
              setup["projector_meta"], setup["dij_by_species"], setup["species_of_atom"])

    def folded_matrices(coords):
        s_blocks = assemble_pair_blocks(basis, atom_basis, build_gaunt_table(1),
                                        setup["table"], coords, lattice, pairs)
        t_blocks = s_blocks[OPERATOR_KINETIC]
        v_blocks = assemble_kb_matrix_blocks(*(common[:2] + (coords,) + common[3:]))
        s = calc_dense(fold_to_k({"s": s_blocks[OPERATOR_OVERLAP]}, lattice, K_IRRATIONAL, basis, atom_basis)["s"])
        h = calc_dense(fold_to_k({"kinetic": t_blocks}, lattice,
                                 K_IRRATIONAL, basis, atom_basis)["kinetic"])
        h += calc_dense(fold_to_k({"vkb": v_blocks}, lattice,
                                  K_IRRATIONAL, basis, atom_basis)["vkb"])
        return s, h, s_blocks[OPERATOR_OVERLAP], t_blocks, v_blocks

    s_dense, h_dense, s_blocks, t_blocks, v_blocks = folded_matrices(positions)
    assert np.min(np.linalg.eigvalsh(s_dense)) > 0.0
    eigenpair = solve_dense_generalized(h_dense, s_dense)
    values, vectors = eigenpair.eigenvalues, eigenpair.coefficients
    assert values[1] - values[0] > 1e-3  # 非简并最低本征值
    coefficient = vectors[:, 0]
    density = np.outer(coefficient, coefficient.conj())

    grad_s = calc_pair_block_position_gradient(
        basis, atom_basis, build_gaunt_table(1), setup["table"], positions, lattice,
        pairs, OPERATOR_OVERLAP,
    )
    grad_t = calc_pair_block_position_gradient(
        basis, atom_basis, build_gaunt_table(1), setup["table"], positions, lattice,
        pairs, OPERATOR_KINETIC,
    )
    grad_v = calc_kb_matrix_block_derivatives(*common)
    delta = 1e-4
    worst_eigen = 0.0
    worst_force = 0.0
    for moved_atom in range(positions.shape[0]):
        for axis in range(3):
            dh = _fold_gradient(grad_t, lattice, K_IRRATIONAL, basis, atom_basis, axis, moved_atom)
            dh += _fold_atom_gradient(grad_v, lattice, K_IRRATIONAL, basis,
                                      atom_basis, moved_atom, axis)
            ds = _fold_gradient(grad_s, lattice, K_IRRATIONAL, basis, atom_basis, axis, moved_atom)
            analytic_eigen = float(np.real(coefficient.conj() @ (dh - values[0] * ds) @ coefficient))
            analytic_force = -float(np.real(np.sum(density * dh.T)))
            step = np.zeros_like(positions)
            step[moved_atom, axis] = delta
            s_plus, h_plus, *_ = folded_matrices(positions + step)
            s_minus, h_minus, *_ = folded_matrices(positions - step)
            e_plus = solve_dense_generalized(h_plus, s_plus).eigenvalues[0]
            e_minus = solve_dense_generalized(h_minus, s_minus).eigenvalues[0]
            fd_eigen = (e_plus - e_minus) / (2.0 * delta)
            fd_force = -(float(np.real(np.sum(density * h_plus.T)))
                         - float(np.real(np.sum(density * h_minus.T)))) / (2.0 * delta)
            worst_eigen = max(worst_eigen, abs(analytic_eigen - fd_eigen))
            worst_force = max(worst_force, abs(analytic_force - fd_force))
    assert worst_eigen < 1e-7
    assert worst_force < 1e-7
