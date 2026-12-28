"""AO-P03 点集基函数/密度/统一矩阵元回积自测（四硬门 + 4.0 电子锚点）。

不依赖未跟踪数据文件：使用 ``conftest.gaussian_basis`` 合成的契约 ``.npz`` 基组。
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.interpolate import CubicSpline
from scipy.linalg import eigh

from adm.ao.angular import build_gaunt_table
from adm.ao.blocks import (
    assemble_pair_blocks,
    calc_system_layout,
    fold_to_k,
)
from adm.ao.co_point_set import (
    build_ao_co_moving_point_set,
    calc_co_moving_quadrature_weights,
    co_moving_points,
)
from adm.ao.neighbors import build_image_offsets, build_neighbor_pairs
from adm.ao.point_quadrature import (
    eval_ao_basis_on_points,
    eval_ao_density_on_points,
    integrate_field_matrix_blocks,
)
from adm.ao.sparse import calc_dense
from adm.ao.two_center import build_two_center_table
from adm.scf.spherical_harmonic import calc_real_spherical_harmonic
from .conftest import gaussian_basis

CELL = np.diag([14.0, 14.0, 14.0])
POSITIONS = np.array([[2.0, 3.0, 3.0], [9.0, 7.0, 5.0]])
RCUT = 5.0
MAPPING = np.array([0, 0])


@pytest.fixture(scope="module")
def ao_model(tmp_path_factory):
    """合成基组 + 双中心 S(R) + 多 k 点 ρ(k) 与 D(R)（4.0 电子锚点）。"""
    basis = gaussian_basis(tmp_path_factory.mktemp("ao03") / "basis.npz", [0, 1], rcut=RCUT)
    bases = [basis]
    first, second, offsets = build_neighbor_pairs(POSITIONS, CELL, np.array([RCUT, RCUT]))
    table = build_two_center_table(bases, step=0.01)
    gaunt = build_gaunt_table(2)
    s_blocks = assemble_pair_blocks(
        bases, MAPPING, gaunt, table, POSITIONS, CELL, (first, second, offsets)
    )["overlap"]
    n_functions, atom_offsets = calc_system_layout(bases, MAPPING)
    recip = 2.0 * np.pi * np.linalg.inv(CELL).T
    # 非 Γ 对称的移位 k 网格（不含 −k 对，专抓 D(R) 的 e^{−ik·R} 反号）
    grid = np.stack(
        np.meshgrid([0.13, 0.63], [0.27, 0.77], [0.41, 0.91], indexing="ij"), axis=-1
    ).reshape(-1, 3)
    k_points = grid @ recip
    omega = np.full(k_points.shape[0], 1.0 / k_points.shape[0])
    rho_blocks = {}
    coeff_blocks = {}
    for index, k_point in enumerate(k_points):
        s_k = calc_dense(fold_to_k({"s": s_blocks}, CELL, k_point, bases, MAPPING)["s"])
        eigenvalues, vectors = eigh(s_k)
        vectors = vectors[:, eigenvalues > 1e-6]
        vectors = vectors / np.sqrt(np.einsum("ij,ij->j", vectors.conj(), s_k @ vectors))[None, :]
        occupied = vectors[:, :2] * np.sqrt(2.0)  # 2 个双占据带 → 4.0 电子
        rho = occupied @ occupied.conj().T
        for atom_i in range(2):
            for atom_j in range(2):
                key = (atom_i, atom_j, index)
                sl_i = slice(atom_offsets[atom_i], atom_offsets[atom_i + 1])
                sl_j = slice(atom_offsets[atom_j], atom_offsets[atom_j + 1])
                rho_blocks[key] = rho[sl_i, sl_j]
                coeff_blocks[key] = occupied[sl_i, :]
    d_blocks = {}
    for (atom_i, atom_j, offset), _ in s_blocks.items():
        cart = np.asarray(offset, dtype=np.float64) @ CELL
        accumulated = np.zeros((4, 4), dtype=np.complex128)
        for index, (k_point, weight) in enumerate(zip(k_points, omega)):
            accumulated += (
                weight
                * np.exp(-1j * float(np.dot(k_point, cart)))
                * rho_blocks[(atom_i, atom_j, index)]
            )
        d_blocks[(atom_i, atom_j, tuple(int(value) for value in offset))] = accumulated
    return {
        "bases": bases,
        "s_blocks": s_blocks,
        "d_blocks": d_blocks,
        "k_points": k_points,
        "omega": omega,
        "rho_blocks": rho_blocks,
        "coeff_blocks": coeff_blocks,
        "offsets": np.unique(offsets, axis=0),
        "atom_offsets": atom_offsets,
        "n_functions": n_functions,
    }


def _effective_weights(point_set, positions, *, image_shell=5, s=2.0):
    """共动单胞积分点权 W = w_base·p_{(center(g),0)}（旧折叠列 Q_a 配方已废）。

    外扩球半径由调用方 build_ao_co_moving_point_set 显式传入以覆盖非紧支撑 Becke 尾；
    s=4 加速尾部衰减，image_shell=4 保证镜像截断误差远小于物理容差。
    """
    return (
        co_moving_points(point_set, positions),
        calc_co_moving_quadrature_weights(
            point_set, positions, lattice=CELL, image_shell=image_shell, s=s
        ),
    )


def test_basis_values_and_analytic_gradient_fd():
    """φ = χ·y_lm 与独立样条×球谐一致；∇φ 对点坐标 FD <1e-8。"""
    basis = gaussian_basis("/tmp/ao03-basis-value.npz", [0, 1, 2], rcut=RCUT)
    bases = [basis]
    positions = np.array([[1.0, 2.0, 3.0], [8.0, 6.0, 4.0]])
    rng = np.random.default_rng(1201)
    points = rng.normal(size=(18, 3)) + np.array([3.0, 3.0, 3.0])
    phi, dphi = eval_ao_basis_on_points(bases, np.array([0, 0]), positions, points)
    grid = np.asarray(basis.arrays["r"], dtype=np.float64)
    radii = np.linalg.norm(points - positions[0], axis=1)
    unit = np.divide(points - positions[0], np.where(radii > 0.0, radii, 1.0)[:, None])
    expected = []
    for orbital_index, orbital in enumerate(basis.meta["orbitals"]):
        angular = int(orbital["l"])
        spline = CubicSpline(grid, basis.arrays[f"radial_chi_{orbital_index}"], extrapolate=False)
        radial = np.nan_to_num(np.asarray(spline(radii)), nan=0.0)
        radial[radii > min(RCUT, grid[-1])] = 0.0
        for magnetic in range(-angular, angular + 1):
            expected.append(radial * calc_real_spherical_harmonic(angular, magnetic, unit))
    assert np.max(np.abs(phi[:, : len(expected)] - np.stack(expected, axis=1))) < 1e-12
    eps = 1e-6
    fd = np.stack(
        [
            (
                eval_ao_basis_on_points(bases, np.array([0, 0]), positions, points + eps * np.eye(3)[axis])[0]
                - eval_ao_basis_on_points(bases, np.array([0, 0]), positions, points - eps * np.eye(3)[axis])[0]
            )
            / (2.0 * eps)
            for axis in range(3)
        ],
        axis=-1,
    )
    assert np.max(np.abs(dphi - fd)) < 1e-8
    # image_shell 显式折回：平移整格矢后原胞轨道值不变
    phi_shift, _ = eval_ao_basis_on_points(
        bases, np.array([0, 0]), positions, points + CELL[0], CELL, image_shell=1
    )
    assert np.max(np.abs(phi_shift - phi)) < 1e-12
    with pytest.raises(ValueError, match="image_shell requires"):
        eval_ao_basis_on_points(bases, np.array([0, 0]), positions, points, image_shell=1)
    with pytest.raises(ValueError, match="points must"):
        eval_ao_basis_on_points(bases, np.array([0, 0]), positions, np.array([[np.nan, 0.0, 0.0]]))


@pytest.mark.parametrize("radial_order,angular_order,tolerance", [(25, 11, 1e-4), (45, 17, 1e-5)])
def test_overlap_grid_vs_two_center(ao_model, radial_order, angular_order, tolerance):
    """球格点+划分权重回积 S(R) 与 AO-P02 无格点双中心 S(R) 交叉对拍。"""
    point_set = build_ao_co_moving_point_set(
        np.array([8.0, 8.0]), radial_order=radial_order, angular_order=angular_order
    )
    points, weights = _effective_weights(point_set, POSITIONS)
    s_grid = integrate_field_matrix_blocks(
        np.ones(points.shape[0]),
        weights,
        ao_model["bases"],
        MAPPING,
        POSITIONS,
        CELL,
        offsets_R=ao_model["offsets"],
        block_keys=list(ao_model["s_blocks"]),
        points=points,
    )
    error = max(
        float(np.max(np.abs(s_grid[key] - block)))
        for key, block in ao_model["s_blocks"].items()
    )
    assert error < tolerance


def test_electron_number_density_phase_and_periodicity(ao_model):
    """4.0 电子锚点、逐 k ψ_k 直算、反号负向断言、周期性 n(r+L)=n(r) 与 ∇n FD。"""
    d_blocks, s_blocks = ao_model["d_blocks"], ao_model["s_blocks"]
    for key, block in d_blocks.items():
        atom_i, atom_j, offset = key
        partner = (atom_j, atom_i, tuple(-value for value in offset))
        if partner in d_blocks:
            assert np.max(np.abs(d_blocks[partner] - block.conj().T)) < 1e-12
    ne_trace = float(np.real(sum(np.sum(d_blocks[key] * block) for key, block in s_blocks.items())))
    assert abs(ne_trace - 4.0) < 1e-12
    for radial_order, angular_order, tolerance in [(25, 11, 1e-4), (45, 17, 1e-5)]:
        point_set = build_ao_co_moving_point_set(
            np.array([8.0, 8.0]), radial_order=radial_order, angular_order=angular_order
        )
        points, weights = _effective_weights(point_set, POSITIONS)
        density, _ = eval_ao_density_on_points(
            d_blocks, ao_model["bases"], MAPPING, POSITIONS, points, CELL
        )
        assert abs(float(np.sum(weights * density)) - ne_trace) < tolerance
    # 逐 k ψ_k(r_g) 直算对照（专抓 e^{−ik·R} 反号）
    rng = np.random.default_rng(1202)
    probes = rng.uniform(0.0, 14.0, size=(12, 3))
    density, grad_density = eval_ao_density_on_points(
        d_blocks, ao_model["bases"], MAPPING, POSITIONS, probes, CELL
    )
    bra_shifts = []
    for shift in build_image_offsets(CELL, 30.0):
        cart = shift.astype(np.float64) @ CELL
        if any(
            np.min(np.linalg.norm(probes - cart - position, axis=1)) < RCUT
            for position in POSITIONS
        ):
            bra_shifts.append(tuple(int(value) for value in shift))
    shifted_phi = {}
    for offset in bra_shifts:
        cart = np.asarray(offset, dtype=np.float64) @ CELL
        shifted_phi[offset] = eval_ao_basis_on_points(
            ao_model["bases"], MAPPING, POSITIONS, probes - cart, CELL
        )[0]
    direct = np.zeros(probes.shape[0], dtype=np.float64)
    for index, k_point in enumerate(ao_model["k_points"]):
        wave = np.zeros((probes.shape[0], 2), dtype=np.complex128)
        for offset, phi in shifted_phi.items():
            phase = np.exp(1j * float(np.dot(k_point, np.asarray(offset, dtype=np.float64) @ CELL)))
            for atom in range(2):
                sl = slice(ao_model["atom_offsets"][atom], ao_model["atom_offsets"][atom + 1])
                wave += phase * (phi[:, sl] @ ao_model["coeff_blocks"][(atom, 1, index)])
        direct += ao_model["omega"][index] * np.sum(np.abs(wave) ** 2, axis=1)
    assert np.max(np.abs(density - direct.real)) < 1e-6
    # 故意反号 e^{+ik·R} 的负向自检：D(R) 块本身与电子数迹均显著偏离。
    # 注：实 AO + 厄米 ρ(k) 下 n(r) 对 D(R)→D(R)† 有精确代数对称（镜像指标重标号），
    # 因此逐点 n(r) 不变；相位反号由本条块级/迹级断言与上方逐 k ψ_k 直算共同钉死。
    flipped = {}
    for (atom_i, atom_j, offset), block in s_blocks.items():
        cart = np.asarray(offset, dtype=np.float64) @ CELL
        accumulated = np.zeros_like(block, dtype=np.complex128)
        for index, (k_point, weight) in enumerate(zip(ao_model["k_points"], ao_model["omega"])):
            accumulated += (
                weight
                * np.exp(+1j * float(np.dot(k_point, cart)))
                * ao_model["rho_blocks"][(atom_i, atom_j, index)]
            )
        flipped[(atom_i, atom_j, offset)] = accumulated
    assert max(
        float(np.max(np.abs(d_blocks[key] - flipped[key]))) for key in d_blocks
    ) > 1e-3
    flipped_trace = float(
        np.real(sum(np.sum(flipped[key] * block) for key, block in s_blocks.items()))
    )
    assert abs(flipped_trace - ne_trace) > 1e-6
    # 晶格平移不变性与解析 ∇n FD
    for axis in range(3):
        lattice_vector = CELL[axis]
        shifted_density, shifted_grad = eval_ao_density_on_points(
            d_blocks, ao_model["bases"], MAPPING, POSITIONS, probes + lattice_vector, CELL
        )
        assert np.max(np.abs(shifted_density - density)) < 1e-12
        assert np.max(np.abs(shifted_grad - grad_density)) < 1e-12
    eps = 1e-6
    fd = np.stack(
        [
            (
                eval_ao_density_on_points(
                    d_blocks, ao_model["bases"], MAPPING, POSITIONS, probes + eps * np.eye(3)[axis], CELL
                )[0]
                - eval_ao_density_on_points(
                    d_blocks, ao_model["bases"], MAPPING, POSITIONS, probes - eps * np.eye(3)[axis], CELL
                )[0]
            )
            / (2.0 * eps)
            for axis in range(3)
        ],
        axis=-1,
    )
    assert np.max(np.abs(grad_density - fd)) < 1e-8


def test_unified_back_integration_hermitian_recomposition_and_data_plane(ao_model):
    """统一回积：解析周期场、H(k) Hermitian、公开原语重组 <1e-11、显式点权干预。"""
    shape = (8, 8, 8)
    fraction = np.stack(
        np.meshgrid(
            *[np.arange(count, dtype=np.float64) / count for count in shape], indexing="ij"
        ),
        axis=-1,
    ).reshape(-1, 3)
    points = np.ascontiguousarray(fraction @ CELL)
    weights = np.full(points.shape[0], abs(np.linalg.det(CELL)) / points.shape[0])
    g_zero = 2.0 * np.pi * np.linalg.inv(CELL).T @ np.array([1.0, 0.0, 0.0])
    charges = np.array([1.3, -0.7])
    field = sum(
        charge * np.cos(np.dot(points - position, g_zero))
        for charge, position in zip(charges, POSITIONS)
    )
    keys = list(ao_model["s_blocks"])
    h_blocks = integrate_field_matrix_blocks(
        field,
        weights,
        ao_model["bases"],
        MAPPING,
        POSITIONS,
        CELL,
        offsets_R=ao_model["offsets"],
        block_keys=keys,
        points=points,
    )
    folded = fold_to_k({"h": h_blocks}, CELL, ao_model["k_points"][3], ao_model["bases"], MAPPING)
    h_k = calc_dense(folded["h"])
    assert np.max(np.abs(h_k - h_k.conj().T)) < 1e-12
    # 公开原语 Python 重组：逐 (μ,ν,R) 显式积分后按 +ik·R 折叠
    bra_shifts = [(0, 0, 0), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
    phi_cache = {}
    for shift in bra_shifts:
        for atom in range(2):
            cart = np.asarray(shift, dtype=np.float64) @ CELL
            phi_cache[(atom, shift)] = eval_ao_basis_on_points(
                ao_model["bases"], MAPPING, POSITIONS, points - cart, CELL
            )[0][:, ao_model["atom_offsets"][atom] : ao_model["atom_offsets"][atom + 1]]
    weighted_field = weights * field
    k_point = ao_model["k_points"][3]
    rebuilt = np.zeros((ao_model["n_functions"], ao_model["n_functions"]), dtype=np.complex128)
    for atom_i, atom_j, offset in keys:
        block = np.zeros((4, 4), dtype=np.float64)
        for shift in bra_shifts:
            ket_shift = tuple(shift[axis] + offset[axis] for axis in range(3))
            if ket_shift not in [(0, 0, 0), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]:
                continue
            block += (phi_cache[(atom_i, shift)] * weighted_field[:, None]).T @ phi_cache[(atom_j, ket_shift)]
        cart = np.asarray(offset, dtype=np.float64) @ CELL
        phase = np.exp(1j * float(np.dot(k_point, cart)))
        rebuilt[
            ao_model["atom_offsets"][atom_i] : ao_model["atom_offsets"][atom_i + 1],
            ao_model["atom_offsets"][atom_j] : ao_model["atom_offsets"][atom_j + 1],
        ] += (block * phase).astype(np.complex128)
    assert np.max(np.abs(h_k - rebuilt)) < 1e-11
    # 显式 agent 点权干预：点权乘 2 → 矩阵元严格 2 倍
    doubled = integrate_field_matrix_blocks(
        field,
        2.0 * weights,
        ao_model["bases"],
        MAPPING,
        POSITIONS,
        CELL,
        offsets_R=ao_model["offsets"],
        block_keys=keys,
        points=points,
        hermitian_pair=False,
    )
    plain = integrate_field_matrix_blocks(
        field,
        weights,
        ao_model["bases"],
        MAPPING,
        POSITIONS,
        CELL,
        offsets_R=ao_model["offsets"],
        block_keys=keys,
        points=points,
        hermitian_pair=False,
    )
    for key in keys:
        assert np.array_equal(doubled[key], 2.0 * plain[key])
    # 稀疏块_keys 控制（仅算指定块）
    subset = keys[:2]
    sparse_blocks = integrate_field_matrix_blocks(
        field,
        weights,
        ao_model["bases"],
        MAPPING,
        POSITIONS,
        CELL,
        offsets_R=ao_model["offsets"],
        block_keys=subset,
        points=points,
        hermitian_pair=False,
    )
    assert set(sparse_blocks) == set(subset)
    for key in subset:
        assert np.array_equal(sparse_blocks[key], plain[key])
    # 复场不做 Hermitian 投影且保持复数精度
    complex_field = field.astype(np.complex128) + 0.3j * np.sin(np.dot(points, g_zero))
    complex_blocks = integrate_field_matrix_blocks(
        complex_field,
        weights,
        ao_model["bases"],
        MAPPING,
        POSITIONS,
        CELL,
        offsets_R=ao_model["offsets"],
        block_keys=subset,
        points=points,
        hermitian_pair=True,
    )
    assert all(np.iscomplexobj(block) for block in complex_blocks.values())


def test_quadrature_invalid_arguments(ao_model):
    """非法参数抛清晰 ValueError，不崩溃。"""
    points = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    with pytest.raises(ValueError, match="finite"):
        integrate_field_matrix_blocks(
            np.ones(2), np.array([1.0, np.nan]), ao_model["bases"], MAPPING, POSITIONS, CELL, points=points
        )
    with pytest.raises(ValueError, match="offsets_R"):
        integrate_field_matrix_blocks(
            np.ones(2), np.ones(2), ao_model["bases"], MAPPING, POSITIONS, CELL,
            offsets_R=np.array([[0.5, 0.0, 0.0]]), points=points,
        )
    with pytest.raises(ValueError, match="absent from offsets_R"):
        integrate_field_matrix_blocks(
            np.ones(2), np.ones(2), ao_model["bases"], MAPPING, POSITIONS, CELL,
            offsets_R=np.array([[0, 0, 0]]), block_keys=[(0, 0, (1, 0, 0))], points=points,
        )
    with pytest.raises(ValueError, match="density block shape"):
        eval_ao_density_on_points(
            {(0, 0, (0, 0, 0)): np.ones((2, 2))},
            ao_model["bases"],
            MAPPING,
            POSITIONS,
            points,
            CELL,
        )
