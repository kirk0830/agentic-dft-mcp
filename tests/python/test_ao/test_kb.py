"""AO-P02：双中心批量求值、KB 交叉表与 ``V_kb`` 稀疏块原语验收测试。

覆盖：解析 β 恢复、有序交叉键、实空间直接积分对拍、二阶投影子稀疏连通、
非 Γ Hermitian / 非对称虚部、公开原语重组（硬门 4）、多物种偏移与非法输入恢复。
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest
from numpy.polynomial.legendre import leggauss
from scipy.interpolate import CubicSpline

from adm.ao.angular import build_gaunt_table
from adm.ao.blocks import (
    assemble_pair_blocks,
    calc_pair_block,
    calc_system_layout,
    fold_to_k,
)
from adm.ao.kb import (
    assemble_kb_matrix_blocks,
    build_kb_projection_table,
    extract_kb_projector_radials,
)
from adm.ao.neighbors import build_image_offsets, build_neighbor_pairs
from adm.ao.radial import OPERATOR_OVERLAP
from adm.ao.sparse import calc_dense
from adm.ao.two_center import (
    OPERATOR_KB_OVERLAP,
    build_two_center_table,
    calc_profile_values_batch,
)
from adm.ao_basis import write_basis
from adm.scf.quadrature import build_lebedev_grid
from adm.scf.spherical_harmonic import calc_real_spherical_harmonic

from .conftest import ALPHA, gaussian_basis

#: 合成 β 通道 ``(l, amplitude, gaussian_alpha)``；β(r) = c·exp(−αr²) 在 cutoff 处 ≈ 1e-13。
BETA_CHANNELS = ((0, 0.35, 0.8), (0, -0.2, 1.4), (1, 0.15, 0.9))
BETA_CUTOFF = 6.0
DIJ = np.array([[0.4, 0.12, 0.0], [0.12, -0.25, 0.0], [0.0, 0.0, 0.3]], dtype=np.float64)
K_IRRATIONAL = np.array([0.37, -0.21, 0.53], dtype=np.float64)
RCUT = 7.0


def analytic_beta(radius: float, channel: tuple[int, float, float]) -> float:
    """未归一合成 β(r) = c·exp(−αr²)，严格在 UPF cutoff 外为 0。"""
    _, amplitude, alpha = channel
    return float(amplitude * np.exp(-alpha * radius**2) * (radius <= BETA_CUTOFF))


def make_nonlocal_dict(mesh: np.ndarray, channels=BETA_CHANNELS, cutoff: float = BETA_CUTOFF) -> dict:
    """按 ``read_upf`` 契约构造 ``nonlocal`` 字典（``radial`` = r·β(r)）。"""
    return {
        "beta": [
            {
                "radial": mesh * np.array([analytic_beta(r, ch) for r in mesh]),
                "angular_momentum": ch[0],
                "cutoff_radius": float(cutoff),
                "cutoff_radius_index": int(np.searchsorted(mesh, cutoff)),
            }
            for ch in channels
        ],
        "dij": DIJ.copy(),
    }


def direct_projection(
    basis,
    index_a: int,
    l1: int,
    m1: int,
    beta_channel: tuple[int, float, float],
    l2: int,
    m2: int,
    vector: np.ndarray,
    radial_nodes: int = 320,
    angular_order: int = 131,
    outer_radius: float = 18.0,
) -> float:
    """独立 3D Lebedev×Gauss-Legendre 求积：``∫ χ_a(r)y_l1m1(r̂) β(|r−d|)y_l2m2(d̂) d³r``。"""
    unit_points, angular_weights = build_lebedev_grid(angular_order)
    nodes, radial_weights = leggauss(radial_nodes)
    radii = 0.5 * outer_radius * (nodes + 1.0)
    radial_weights = 0.5 * outer_radius * radial_weights
    cartesian = (radii[:, None, None] * unit_points[None, :, :]).reshape(-1, 3)
    weights = np.outer(radial_weights * radii**2, angular_weights).reshape(-1)
    shifted = cartesian - np.asarray(vector, dtype=np.float64)
    r_a = np.linalg.norm(cartesian, axis=1)
    r_b = np.linalg.norm(shifted, axis=1)
    grid = np.asarray(basis.arrays["r"], dtype=np.float64)
    spline = CubicSpline(grid, np.asarray(basis.arrays[f"radial_chi_{index_a}"]), extrapolate=False)
    chi = np.nan_to_num(np.asarray(spline(r_a), dtype=np.float64))
    beta = np.array([analytic_beta(r, beta_channel) for r in r_b])
    unit_a = np.zeros_like(cartesian)
    unit_b = np.zeros_like(cartesian)
    nonzero_a = r_a > 0.0
    nonzero_b = r_b > 0.0
    unit_a[nonzero_a] = cartesian[nonzero_a] / r_a[nonzero_a, None]
    unit_b[nonzero_b] = shifted[nonzero_b] / r_b[nonzero_b, None]
    harmonic_a = calc_real_spherical_harmonic(l1, m1, unit_a)
    harmonic_b = calc_real_spherical_harmonic(l2, m2, unit_b)
    return float(np.sum(weights * chi * harmonic_a * beta * harmonic_b))


@pytest.fixture(scope="module")
def kb_setup(tmp_path_factory):
    basis_path = tmp_path_factory.mktemp("ao_kb") / "gaussian_sp.npz"
    basis = gaussian_basis(basis_path, [0, 1], alpha=ALPHA, step=0.01, rcut=RCUT)
    mesh = np.arange(0.0, 12.0 + 1e-9, 0.01)
    nonlocal_dict = make_nonlocal_dict(mesh)
    projectors = extract_kb_projector_radials(nonlocal_dict, mesh, dr=0.01, margin=4.0)
    projector_meta = {"H": projectors}
    dij_by_species = {"H": DIJ.copy()}
    projector_table = build_kb_projection_table([basis], projector_meta, dr=0.01)
    table = build_two_center_table([basis], step=0.01)
    gaunt = build_gaunt_table(2)
    positions = np.array([[0.0, 0.0, 0.0], [0.37, -0.21, 2.53]], dtype=np.float64)
    lattice = np.diag([6.0, 6.0, 6.0])
    atom_basis = np.array([0, 0], dtype=np.int64)
    species_of_atom = ("H", "H")
    return dict(
        basis=basis, mesh=mesh, nonlocal_dict=nonlocal_dict, projectors=projectors,
        projector_meta=projector_meta, dij_by_species=dij_by_species,
        projector_table=projector_table, table=table, gaunt=gaunt,
        positions=positions, lattice=lattice, atom_basis=atom_basis,
        species_of_atom=species_of_atom,
    )


def test_extract_beta_recovers_analytic_exponential():
    """合成 β(r)=c·exp(−αr) 的恢复相对误差 <1e-6，r=0 解析极限误差 <1e-6，截断外严格 0。"""
    amplitude, alpha, cutoff = 0.35, 0.7, 4.0
    mesh = np.arange(0.0, 12.0 + 1e-9, 0.01)
    r_beta = amplitude * mesh * np.exp(-alpha * mesh)
    result = extract_kb_projector_radials(
        {"beta": [{"radial": r_beta, "angular_momentum": 0, "cutoff_radius": cutoff}]},
        mesh, dr=0.01, margin=4.0,
    )
    assert len(result) == 1
    samples, angular, beta_cutoff = result[0]
    radii = np.arange(samples.size, dtype=np.float64) * 0.01
    exact = amplitude * np.exp(-alpha * radii)
    exact[radii > cutoff] = 0.0
    assert angular == 0 and beta_cutoff == cutoff
    assert samples.size == int(math.ceil((cutoff + 4.0) / 0.01)) + 1
    assert np.max(np.abs(samples - exact)) / amplitude < 1e-6
    assert abs(samples[0] - amplitude) / amplitude < 1e-6
    assert np.all(samples[radii > cutoff] == 0.0)


def test_extract_rejects_invalid_inputs():
    """非法 dr、mesh 或 beta 长度抛清晰 ValueError（硬门 1）。"""
    mesh = np.arange(0.0, 6.0 + 1e-9, 0.01)
    nonlocal_data = {"beta": [{"radial": mesh * np.exp(-mesh), "angular_momentum": 0,
                          "cutoff_radius": 4.0}]}
    with pytest.raises(ValueError, match="dr"):
        extract_kb_projector_radials(nonlocal_data, mesh, dr=0.0)
    with pytest.raises(ValueError, match="mesh_r"):
        extract_kb_projector_radials(nonlocal_data, mesh[::-1])
    with pytest.raises(ValueError, match="radial"):
        extract_kb_projector_radials({"beta": [{"radial": np.zeros(3), "angular_momentum": 0,
                                               "cutoff_radius": 4.0}]}, mesh)


def test_kb_projection_matches_analytic_and_direct_quadrature(kb_setup):
    """KB 交叉表有序键、<χ|β> 与解析高斯闭式 / 3D 直接求积对拍。"""
    basis, table = kb_setup["basis"], kb_setup["projector_table"]
    gaunt = kb_setup["gaunt"]
    assert table.operators == (OPERATOR_KB_OVERLAP,)
    assert table.left_radial_family == "ao" and table.right_radial_family == "kb_beta"
    assert (1, 0, 1) in table.index and (0, 2, 1) in table.index  # 有序键，不做左右交换
    assert (1, 0, 0) not in table.index  # AO l=1 × β l=0 只耦合 l=1
    assert table.entry_cutoffs[table.index[(1, 2, 0)]] == pytest.approx(RCUT + BETA_CUTOFF)
    groups_ao = ((0, 1, 0, (0,)), (1, 1, 1, (1,)))
    groups_beta = ((0, 1, 0, (0,)), (0, 1, 1, (1,)), (1, 1, 2, (2,)))
    vector = np.array([0.5, -0.8, 1.1])
    projection = calc_pair_block(
        groups_ao, groups_beta, table, gaunt, vector, OPERATOR_KB_OVERLAP, ordered_keys=True
    )
    assert projection.shape == (4, 5)
    # s-s 解析高斯闭式：<χ_0|β_0> = N c/(4π)(π/(α+αβ))^{3/2} exp(−ααβ/(α+αβ)R²)
    norm = math.sqrt(math.sqrt(math.pi) / (4.0 * (2.0 * ALPHA) ** 1.5))
    amplitude, alpha_b = BETA_CHANNELS[0][1], BETA_CHANNELS[0][2]
    expected = (1.0 / norm) * amplitude / (4.0 * np.pi) * (np.pi / (ALPHA + alpha_b)) ** 1.5 * math.exp(
        -ALPHA * alpha_b / (ALPHA + alpha_b) * float(vector @ vector)
    )
    assert abs(float(projection[0, 0]) - expected) < 1e-9
    # p-p 角向分量与高分辨 3D 直接求积对拍
    # AO p(m=0) × β(l=1,b2,m=0)：β 通道 2 位于投影列 2..4
    reference = direct_projection(basis, 1, 1, 0, BETA_CHANNELS[2], 1, 0, vector)
    assert abs(float(projection[2, 3]) - reference) < 1e-7


def test_kb_rejects_beta_norm_or_taper_and_symmetric_key_swap():
    """KB 表不做 β 归一化/taper，也不做左右键交换；截断取 UPF 自带 cutoff_radius。"""
    mesh = np.arange(0.0, 12.0 + 1e-9, 0.01)
    nonlocal_data = make_nonlocal_dict(mesh)
    projectors = extract_kb_projector_radials(nonlocal_data, mesh, dr=0.01, margin=4.0)
    assert projectors[0][0][0] == pytest.approx(BETA_CHANNELS[0][1], rel=1e-6)
    radii = np.arange(projectors[0][0].size, dtype=np.float64) * 0.01
    assert np.all(projectors[0][0][radii > BETA_CUTOFF] == 0.0)
    assert projectors[0][2] == BETA_CUTOFF


def _direct_vkb_elements(kb_setup, key, elements: list[tuple[int, int]], cell) -> dict[tuple[int, int], float]:
    """独立实空间直接积分参考：Σ_{A,L} Σ_{bb'm} P_{μ,C,b,m} D_{bb'} Q_{C,b',m,ν}。

    缓存每个 (投影中心, β 通道, m, AO 指标) 的 P/Q，避免对不同矩阵元素重复 3D 求积。
    """
    basis = kb_setup["basis"]
    coords = kb_setup["positions"]
    atom_i, atom_j, offset = key
    dij = kb_setup["dij_by_species"]["H"]
    matrix = np.zeros((3, 3)) if cell is None else np.asarray(cell, dtype=np.float64)
    target = coords[atom_j] + np.asarray(offset, dtype=np.float64) @ matrix
    # basis 轨道序：index 0 → (l=0,m=0)；index 1,2,3 → (l=1,m=−1,0,+1)
    def orbital_quantum(index: int) -> tuple[int, int, int]:
        return (0, 0, 0) if index == 0 else (1, 1, index - 2)

    images = (
        np.zeros((1, 3), dtype=np.int64)
        if cell is None
        else build_image_offsets(cell, 2.0 * (RCUT + BETA_CUTOFF))
    )
    results = {element: 0.0 for element in elements}
    p_cache: dict[tuple, float] = {}
    q_cache: dict[tuple, float] = {}
    for proj_atom in range(coords.shape[0]):
        for image in images:
            center = coords[proj_atom] + image.astype(np.float64) @ matrix
            u = center - coords[atom_i]
            v = target - center
            if np.linalg.norm(u) >= RCUT + BETA_CUTOFF or np.linalg.norm(v) >= RCUT + BETA_CUTOFF:
                continue
            for b1, channel1 in enumerate(BETA_CHANNELS):
                for b2, channel2 in enumerate(BETA_CHANNELS):
                    if channel1[0] != channel2[0] or dij[b1, b2] == 0.0:
                        continue
                    for m in range(-channel1[0], channel1[0] + 1):
                        for local_a, local_b in elements:
                            orbital_a, l_a, m_a = orbital_quantum(local_a)
                            orbital_b, l_b, m_b = orbital_quantum(local_b)
                            p_key = (proj_atom, image.tobytes(), b1, m, local_a)
                            if p_key not in p_cache:
                                p_cache[p_key] = direct_projection(
                                    basis, orbital_a, l_a, m_a, channel1, channel1[0], m, u
                                )
                            q_key = (proj_atom, image.tobytes(), b2, m, local_b)
                            if q_key not in q_cache:
                                # ⟨β|χ⟩(v) = P_{χ,β}(−v)†（实转置交换 m）
                                q_cache[q_key] = direct_projection(
                                    basis, orbital_b, l_b, m_b, channel2, channel2[0], m, -v
                                )
                            results[(local_a, local_b)] += p_cache[p_key] * dij[b1, b2] * q_cache[q_key]
    return results


def test_kb_blocks_match_direct_real_space_integration(kb_setup):
    """V_kb(R) 块逐元素对独立 3D 求积 + 二阶投影团稀疏连通（非 S 非零键）。"""
    setup = kb_setup
    positions = setup["positions"]
    args = (
        [setup["basis"]], setup["atom_basis"], positions, None,
        setup["projector_table"], setup["projector_meta"], setup["dij_by_species"],
        setup["species_of_atom"],
    )
    blocks = assemble_kb_matrix_blocks(*args)
    s_blocks = assemble_pair_blocks(
        [setup["basis"]], setup["atom_basis"], build_gaunt_table(1), setup["table"],
        positions, None, build_neighbor_pairs(positions, None, np.array([RCUT, RCUT])),
    )[OPERATOR_OVERLAP]
    assert set(s_blocks) <= set(blocks)
    # 代表性元素与独立 3D 直接求积对拍（含 s-s、p-s、p-p）
    worst = 0.0
    for key, elements in [
        ((0, 1, (0, 0, 0)), [(0, 0), (1, 1), (0, 2)]),
        ((0, 0, (0, 0, 0)), [(2, 3)]),
    ]:
        references = _direct_vkb_elements(setup, key, elements, None)
        for local_a, local_b in elements:
            worst = max(worst, abs(float(blocks[key][local_a, local_b]) - references[(local_a, local_b)]))
    assert worst < 1e-7


def test_kb_second_order_connectivity_beyond_overlap(tmp_path):
    """两个窄轨道彼此不重叠，却共同覆盖一个 β 投影子：断言 V_kb 块存在且数值非零。"""
    narrow_rcut, beta_cutoff = 2.0, 2.5
    basis = gaussian_basis(tmp_path / "narrow.npz", [0], alpha=2.0, step=0.01, rcut=narrow_rcut)
    mesh = np.arange(0.0, 10.0 + 1e-9, 0.01)
    nonlocal_data = {"beta": [
        {"radial": mesh * 0.4 * np.exp(-mesh**2), "angular_momentum": 0,
         "cutoff_radius": beta_cutoff}
    ]}
    projectors = extract_kb_projector_radials(nonlocal_data, mesh, dr=0.01, margin=4.0)
    projector_meta = {"H": projectors}
    dij_by_species = {"H": np.array([[0.5]])}
    projector_table = build_kb_projection_table([basis], projector_meta, dr=0.01)
    positions = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 4.2]], dtype=np.float64)
    atom_basis = np.array([0, 0])
    species_of_atom = ("H", "H")
    table = build_two_center_table([basis])
    s_pairs = build_neighbor_pairs(positions, None, np.array([narrow_rcut, narrow_rcut]))
    s_blocks = assemble_pair_blocks([basis], atom_basis, build_gaunt_table(0), table,
                                    positions, None, s_pairs)[OPERATOR_OVERLAP]
    assert (0, 1, (0, 0, 0)) not in s_blocks
    assert (1, 0, (0, 0, 0)) not in s_blocks
    vkb = assemble_kb_matrix_blocks(
        [basis], atom_basis, positions, None, projector_table,
        projector_meta, dij_by_species, species_of_atom,
    )
    assert (0, 1, (0, 0, 0)) in vkb and abs(float(vkb[(0, 1, (0, 0, 0))][0, 0])) > 1e-8
    assert (1, 0, (0, 0, 0)) in vkb and abs(float(vkb[(1, 0, (0, 0, 0))][0, 0])) > 1e-8


def test_hermitian_and_non_symmetric_imaginary_parts(kb_setup):
    """多组非 Γ k 点 S/T/V_kb Hermitian <1e-12；块级 M(−R)=M(R)† <1e-14；虚部非零。"""
    setup = kb_setup
    pairs = build_neighbor_pairs(setup["positions"], setup["lattice"], np.array([RCUT, RCUT]))
    s_t_blocks = assemble_pair_blocks(
        [setup["basis"]], setup["atom_basis"], setup["gaunt"], setup["table"],
        setup["positions"], setup["lattice"], pairs,
    )
    vkb_blocks = assemble_kb_matrix_blocks(
        [setup["basis"]], setup["atom_basis"], setup["positions"], setup["lattice"],
        setup["projector_table"], setup["projector_meta"], setup["dij_by_species"],
        setup["species_of_atom"],
    )
    all_blocks = {**s_t_blocks, "vkb": vkb_blocks}
    for operator, operator_blocks in all_blocks.items():
        worst_block = 0.0
        for (i, j, offset), block in operator_blocks.items():
            partner = operator_blocks.get((j, i, (-offset[0], -offset[1], -offset[2])))
            if partner is not None:
                worst_block = max(worst_block, float(np.max(np.abs(block - partner.conj().T))))
        assert worst_block < 1e-14, (operator, worst_block)
    for k_point in (K_IRRATIONAL, np.array([0.17, 0.61, -0.29]), np.array([-0.83, 0.11, 0.42])):
        folded = fold_to_k(all_blocks, setup["lattice"], k_point, [setup["basis"]], setup["atom_basis"])
        for operator, csr in folded.items():
            dense = calc_dense(csr)
            assert np.max(np.abs(dense - dense.conj().T)) < 1e-12
            # 非对称 μ≠ν 虚部非零（钉死行列/相位方向，防止实对称掩盖转置 bug）
            offdiag = dense - np.diag(np.diag(dense))
            assert np.max(np.abs(offdiag.imag)) > 1e-6
            _, atom_offsets = calc_system_layout([setup["basis"]], setup["atom_basis"])
            reference = np.zeros_like(dense)
            for (i, j, offset), block in all_blocks[operator].items():
                phase = np.exp(1j * float(k_point @ (np.asarray(offset) @ setup["lattice"])))
                rows = slice(atom_offsets[i], atom_offsets[i + 1])
                cols = slice(atom_offsets[j], atom_offsets[j + 1])
                reference[rows, cols] += block * phase
            assert np.max(np.abs(dense - reference)) < 1e-13


def test_public_recomposition_of_kb_blocks_and_k_folding(kb_setup):
    """硬门 4：仅用公开原语在测试侧重组 V_kb(R) 与 V_kb(k) 并对拍内置装配。"""
    setup = kb_setup
    coords, cell = setup["positions"], setup["lattice"]
    dij = setup["dij_by_species"]["H"]
    projector_table = setup["projector_table"]
    gaunt = setup["gaunt"]
    channels = setup["projectors"]
    images = [
        image for image in build_image_offsets(cell, 2.0 * (RCUT + BETA_CUTOFF))
        if np.linalg.norm(image.astype(np.float64) @ cell) < RCUT + BETA_CUTOFF
    ]
    built = assemble_kb_matrix_blocks(
        [setup["basis"]], setup["atom_basis"], coords, cell,
        projector_table, setup["projector_meta"], setup["dij_by_species"],
        setup["species_of_atom"],
    )
    # 公开原语重组：P_{μ,C}(u) 与 Q_{C,ν}(v) = P_{ν,C}(−v)†，显式 β 通道/m 循环
    rebuilt: dict[tuple, np.ndarray] = {}
    for atom_i, atom_j, offset_tuple in built:
        offset = np.asarray(offset_tuple, dtype=np.float64)
        block = np.zeros((4, 4), dtype=np.float64)
        for proj_atom in range(coords.shape[0]):
            for image in images:
                center = coords[proj_atom] + image.astype(np.float64) @ cell
                u = center - coords[atom_i]
                v = coords[atom_j] + offset @ cell - center
                for b1 in range(len(channels)):
                    for b2 in range(len(channels)):
                        if channels[b1][1] != channels[b2][1] or dij[b1, b2] == 0.0:
                            continue
                        if not (np.linalg.norm(u) < RCUT + channels[b1][2]
                                and np.linalg.norm(v) < RCUT + channels[b2][2]):
                            continue
                        l_beta = channels[b1][1]
                        beta_groups = ((l_beta, 1, 0, (b1,)),)
                        p = calc_pair_block(
                            ((0, 1, 0, (0,)), (1, 1, 1, (1,))), beta_groups,
                            projector_table, gaunt, u, OPERATOR_KB_OVERLAP,
                            ordered_keys=True,
                        )
                        q_transpose = calc_pair_block(
                            ((0, 1, 0, (0,)), (1, 1, 1, (1,))),
                            ((l_beta, 1, 0, (b2,)),),
                            projector_table, gaunt, -v, OPERATOR_KB_OVERLAP,
                            ordered_keys=True,
                        )
                        beta_funcs = 2 * l_beta + 1
                        block += (
                            p @ (dij[b1, b2] * np.eye(beta_funcs))
                            @ q_transpose.T
                        )
        rebuilt[(atom_i, atom_j, offset_tuple)] = block
    assert max(float(np.max(np.abs(rebuilt[key] - built[key]))) for key in built) < 1e-12
    # k 空间独立公式 V_kb(k) = Σ_A P^A(k) D_A P^A(k)†（用 fold_to_k 折叠 P 块）
    beta_groups_all = ((0, 1, 0, (0,)), (0, 1, 1, (1,)), (1, 1, 2, (2,)))
    p_blocks = {}
    for proj_atom in range(coords.shape[0]):
        for image in images:
            center = coords[proj_atom] + image.astype(np.float64) @ cell
            for atom_i in range(coords.shape[0]):
                u = center - coords[atom_i]
                key_p = (atom_i, proj_atom, tuple(int(v) for v in image))
                if np.linalg.norm(u) < RCUT + BETA_CUTOFF:
                    p_blocks[key_p] = calc_pair_block(
                        ((0, 1, 0, (0,)), (1, 1, 1, (1,))),
                        beta_groups_all,
                        projector_table, gaunt, u, OPERATOR_KB_OVERLAP, ordered_keys=True,
                    )
    n_functions, atom_offsets = calc_system_layout([setup["basis"]], setup["atom_basis"])
    # P^A(k)_{μ,(b,m)} = Σ_L e^{+ik·L} P_{μ,(A+L),(b,m)}（矩形 4×(n_beta_funcs) 块，独立相位折叠）
    p_folded = {
        proj_atom: np.zeros((n_functions, 5), dtype=np.complex128)
        for proj_atom in range(coords.shape[0])
    }
    for (atom_i, proj_atom, image), p_block in p_blocks.items():
        phase = np.exp(1j * float(K_IRRATIONAL @ (np.asarray(image) @ cell)))
        rows = slice(atom_offsets[atom_i], atom_offsets[atom_i + 1])
        p_folded[proj_atom][rows, :] += p_block * phase
    # β 基函数序：(l=0,b0,m0), (l=0,b1,m0), (l=1,b2,m=-1,0,+1)
    d_full = np.zeros((5, 5), dtype=np.float64)
    for b1 in range(3):
        for b2 in range(3):
            if channels[b1][1] == channels[b2][1]:
                size = 2 * channels[b1][1] + 1
                s1 = sum(2 * channels[b][1] + 1 for b in range(b1))
                s2 = sum(2 * channels[b][1] + 1 for b in range(b2))
                d_full[s1:s1 + size, s2:s2 + size] = dij[b1, b2] * np.eye(size)
    k_formula = sum(p @ d_full @ p.conj().T for p in p_folded.values())
    folded_v = fold_to_k({"vkb": built}, cell, K_IRRATIONAL, [setup["basis"]], setup["atom_basis"])
    assert np.max(np.abs(calc_dense(folded_v["vkb"]) - k_formula)) < 1e-11


def test_multispecies_channel_offsets(tmp_path):
    """双物种不同 l 结构混合：通道/轨道偏移不串位，Hermitian 成立。"""
    species_a = gaussian_basis(tmp_path / "sa.npz", [0], alpha=0.5, step=0.01, rcut=5.0)
    species_b = gaussian_basis(tmp_path / "sb.npz", [0, 1], alpha=0.8, step=0.01, rcut=6.0)
    meta_b = dict(species_b.meta)
    meta_b["species"] = "X"
    species_b = write_basis(tmp_path / "xb.npz", meta_b, species_b.arrays)
    mesh = np.arange(0.0, 12.0 + 1e-9, 0.01)
    proj_a = extract_kb_projector_radials(
        {"beta": [{"radial": mesh * 0.3 * np.exp(-mesh**2), "angular_momentum": 0,
                   "cutoff_radius": 4.0}]}, mesh, dr=0.01, margin=4.0,
    )
    proj_b = extract_kb_projector_radials(
        {"beta": [
            {"radial": mesh * 0.2 * np.exp(-mesh**2), "angular_momentum": 0, "cutoff_radius": 4.0},
            {"radial": mesh * 0.1 * np.exp(-mesh**2), "angular_momentum": 1, "cutoff_radius": 4.0},
        ]}, mesh, dr=0.01, margin=4.0,
    )
    projector_meta = {"H": proj_a, "X": proj_b}
    projector_table = build_kb_projection_table([species_a, species_b], projector_meta, dr=0.01)
    assert projector_table.right_basis_offsets == (0, 1)
    assert projector_table.basis_radial_offsets == (0, 1)
    dij = {"H": np.array([[0.4]]), "X": np.array([[0.3, 0.0], [0.0, -0.2]])}
    positions = np.array([[0.0, 0.0, 0.0], [1.3, -0.4, 2.1], [2.7, 0.5, 1.4]])
    atom_basis = np.array([0, 1, 1])
    species_of_atom = ("H", "X", "X")
    lattice = np.diag([6.0, 6.0, 6.0])
    blocks = assemble_kb_matrix_blocks(
        [species_a, species_b], atom_basis, positions, lattice,
        projector_table, projector_meta, dij, species_of_atom,
    )
    folded = fold_to_k({"vkb": blocks}, lattice, K_IRRATIONAL,
                       [species_a, species_b], atom_basis)
    dense = calc_dense(folded["vkb"])
    assert dense.shape == (9, 9)
    assert np.max(np.abs(dense - dense.conj().T)) < 1e-12
    assert np.max(np.abs(dense[:1, 1:].imag)) > 1e-6


def test_invalid_inputs_return_value_error(kb_setup):
    """非法表/步长/dij 形状/非对称或跨 l 耦合/缺物种均抛清晰 ValueError（硬门 1）。"""
    setup = kb_setup
    base = (
        [setup["basis"]], setup["atom_basis"], setup["positions"], setup["lattice"],
        setup["projector_table"], setup["projector_meta"], setup["dij_by_species"],
        setup["species_of_atom"],
    )
    with pytest.raises(ValueError, match="step"):
        build_two_center_table([setup["basis"]], step=-0.01)
    with pytest.raises(ValueError, match="dr"):
        build_kb_projection_table([setup["basis"]], setup["projector_meta"], dr=0.0)
    with pytest.raises(ValueError, match="kb_overlap"):
        bad_table = replace(setup["projector_table"], operators=(OPERATOR_OVERLAP,))
        assemble_kb_matrix_blocks(*(list(base[:4]) + [bad_table] + list(base[5:])))
    with pytest.raises(ValueError, match="shape"):
        bad_dij = {"H": np.zeros((2, 2))}
        assemble_kb_matrix_blocks(*(list(base[:6]) + [bad_dij] + list(base[7:])))
    with pytest.raises(ValueError, match="Hermitian"):
        nonsymmetric = DIJ.copy()
        nonsymmetric[0, 1] = 0.2
        assemble_kb_matrix_blocks(
            *(list(base[:6]) + [{"H": nonsymmetric}] + list(base[7:]))
        )
    with pytest.raises(ValueError, match="different l"):
        cross_l = DIJ.copy()
        cross_l[0, 2] = 1e-6
        cross_l[2, 0] = 1e-6
        assemble_kb_matrix_blocks(*(list(base[:6]) + [{"H": cross_l}] + list(base[7:])))
    with pytest.raises(ValueError, match="max_images_cutoff"):
        assemble_kb_matrix_blocks(*(base[:8] + (0.1,)))
