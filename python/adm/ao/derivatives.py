"""AO 双中心矩阵元的解析位置导数（供力链消费；与立体谐/样条同源，禁查表差分）。

空间/布局与单位（ADR-0088 D1/D2/D6）
    ``M(R)_{μν} = ⟨χ_μ^{(0)} | Ô | χ_ν^{(R)}⟩``，行 μ 是 bra、列 ν 是 ket（实球谐 m 升序
    ``−l..+l``），``R_vec = τ_j + offset·L − τ_i``（Bohr）。同一 ``offset`` 下：
    ``∂M(R)/∂τ_i = −∇_{R_vec} M``、``∂M(R)/∂τ_j = +∇_{R_vec} M``，
    故 ``∂/∂τ_i + ∂/∂τ_j = 0``（刚性平移不变）。

链式公式（对 ``G_l(R)·(|R|^l y_lm(R̂))`` 求解析导）::

    ∇_{R_vec} M = 4π Σ_{l,m} (±) Gaunt · [ G_l'(r)·S_lm(R_vec)·(R_vec/r)
                                            + G_l(r)·∇_{R_vec} S_lm(R_vec) ]

``G_l'`` 来自 :func:`adm.ao.two_center.calc_profile_derivatives_batch`（同一三次样条解析导，
``"overlap"`` 单位 Bohr⁻¹、``"kinetic"`` Ha/Bohr、``"kb_overlap"`` Bohr⁻¹）；
``∇S_lm`` 由本模块的正则立体谐**齐次多项式解析微分**给出（无球坐标极点奇异、无有限差分）。
"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from adm.ao.angular import build_gaunt_table, calc_solid_harmonic
from adm.ao.blocks import (
    _calc_angular_weight,
    _calc_basis_groups,
    _key_index_array,
    calc_angular_weight_gradient,
    calc_system_layout,
)
from adm.ao.two_center import (
    AoTwoCenterTable,
    calc_profile_derivatives_batch,
    calc_profile_values_batch,
)

__all__ = [
    "calc_solid_harmonic_gradient",
    "calc_pair_block_vector_gradient",
    "calc_pair_block_position_gradient",
    "calc_kb_projection_vector_gradient",
]


def calc_solid_harmonic_gradient(angular_momentum: int, vectors: np.ndarray) -> np.ndarray:
    """正则立体谐 ``S_lm(d) = |d|^l y_lm(d̂)`` 的笛卡尔解析梯度。

    Args
        angular_momentum: ``l ≥ 0``。
        vectors: (n, 3) 或 (3,) 位移向量（Bohr）。

    Returns
        ``(n, 3, 2l+1)``（对 (n,3) 输入）或 ``(3, 2l+1)``（对 (3,) 输入）float64，
        列序 ``m = −l..+l``，轴 1 为 ``(∂/∂x, ∂/∂y, ∂/∂z)``。
        在 ``d = 0`` 处由齐次多项式微分给出精确极限（``l=0`` 为 0，``l=1`` 为常数）。
    """
    if angular_momentum < 0:
        raise ValueError(f"angular_momentum must be >= 0, got {angular_momentum}")
    cartesian = np.asarray(vectors, dtype=np.float64)
    single = cartesian.ndim == 1
    if single:
        cartesian = cartesian[np.newaxis, :]
    if cartesian.ndim != 2 or cartesian.shape[1] != 3:
        raise ValueError(f"vectors must be (n, 3) or (3,), got {cartesian.shape}")
    polynomials = _solid_harmonic_polynomials(angular_momentum)
    result = np.zeros((cartesian.shape[0], 3, 2 * angular_momentum + 1), dtype=np.float64)
    x, y, z = cartesian[:, 0], cartesian[:, 1], cartesian[:, 2]
    powers = (x, y, z)
    for column, m in enumerate(range(-angular_momentum, angular_momentum + 1)):
        coefficients = polynomials[m]
        for axis in range(3):
            total = np.zeros(cartesian.shape[0], dtype=np.float64)
            for (ex, ey, ez), coeff in coefficients.items():
                exponent = (ex, ey, ez)[axis]
                if exponent == 0:
                    continue
                reduced = list((ex, ey, ez))
                reduced[axis] -= 1
                total += (
                    coeff * exponent
                    * powers[0] ** reduced[0] * powers[1] ** reduced[1] * powers[2] ** reduced[2]
                )
            result[:, axis, column] = total
    return result[0] if single else result


def calc_pair_block_vector_gradient(
    groups_left: tuple,
    groups_right: tuple,
    table: AoTwoCenterTable,
    gaunt: dict[tuple[int, int, int], np.ndarray],
    vector: np.ndarray,
    operator: str,
    *,
    ordered_keys: bool = False,
    values: np.ndarray | None = None,
    derivatives: np.ndarray | None = None,
) -> np.ndarray:
    """矩形双中心块 ``F(d)`` 对位移向量 ``d`` 的解析梯度 ``(3, n_rows, n_cols)``。

    ``groups_left``/``groups_right``/``ordered_keys`` 与
    :func:`adm.ao.blocks.calc_pair_block` 完全一致。``d`` 从左族中心指向右族中心。
    """
    cartesian = np.asarray(vector, dtype=np.float64).reshape(3)
    radius = float(np.linalg.norm(cartesian))
    radii = np.array([radius], dtype=np.float64)
    if values is None:
        values = calc_profile_values_batch(table, radii, operator)[0]
    if derivatives is None:
        derivatives = calc_profile_derivatives_batch(table, radii, operator)[0]
    max_l = max(group[0] for group in groups_left) + max(group[0] for group in groups_right)
    solid = {l: calc_solid_harmonic(l, cartesian[np.newaxis, :])[0] for l in range(max_l + 1)}
    solid_gradient = {l: calc_solid_harmonic_gradient(l, cartesian) for l in range(max_l + 1)}
    unit = cartesian / radius if radius > 0.0 else np.zeros(3, dtype=np.float64)
    n_rows = sum(n_zeta * (2 * l + 1) for l, n_zeta, _, _ in groups_left)
    n_cols = sum(n_zeta * (2 * l + 1) for l, n_zeta, _, _ in groups_right)
    result = np.zeros((3, n_rows, n_cols), dtype=np.float64)
    for l1, zeta_i, function_i, radial_i in groups_left:
        rows = slice(function_i, function_i + zeta_i * (2 * l1 + 1))
        for l2, zeta_j, function_j, radial_j in groups_right:
            columns = slice(function_j, function_j + zeta_j * (2 * l2 + 1))
            for angular in range(abs(l1 - l2), l1 + l2 + 1, 2):
                index = _key_index_array(table, radial_i, radial_j, angular, ordered_keys)
                weight = _calc_angular_weight(gaunt, l1, l2, angular, solid[angular])
                weight_gradient = calc_angular_weight_gradient(
                    gaunt, l1, l2, angular, solid_gradient[angular]
                )
                couplings = values[index]
                radial_deriv = derivatives[index]
                term = (
                    radial_deriv[:, :, np.newaxis, np.newaxis, np.newaxis]
                    * unit[np.newaxis, np.newaxis, :, np.newaxis, np.newaxis]
                    * weight[np.newaxis, np.newaxis, np.newaxis, :, :]
                    + couplings[:, :, np.newaxis, np.newaxis, np.newaxis]
                    * weight_gradient[np.newaxis, np.newaxis, :, :, :]
                )
                result[:, rows, columns] += np.transpose(term, (2, 0, 3, 1, 4)).reshape(
                    3, zeta_i * (2 * l1 + 1), zeta_j * (2 * l2 + 1)
                )
    return result


def calc_pair_block_position_gradient(
    bases: tuple | list,
    atom_basis: np.ndarray,
    gaunt: dict[tuple[int, int, int], np.ndarray],
    table: AoTwoCenterTable,
    positions: np.ndarray,
    lattice: np.ndarray | None,
    pairs: tuple[np.ndarray, np.ndarray, np.ndarray],
    operator: str,
) -> dict[tuple[int, int, tuple[int, int, int]], np.ndarray]:
    """同族 ``S``/``T_Ha`` 块的 ``∇_{R_vec} M(R)``（形状 ``(3, n_i, n_j)``）。

    对 ``(atom_i, atom_j, offset)`` 键，``∂M/∂τ_i = −grad``、``∂M/∂τ_j = +grad``。
    用 :func:`adm.ao.two_center.calc_profile_derivatives_batch` 的解析导与立体谐解析梯度
    组合，跨样条节点与 ``R≈0`` 均无差分台阶。
    """
    coords = np.atleast_2d(np.asarray(positions, dtype=np.float64))
    mapping = np.asarray(atom_basis, dtype=np.int64)
    cell = np.zeros((3, 3)) if lattice is None else np.asarray(lattice, dtype=np.float64)
    _, atom_offsets = calc_system_layout(bases, mapping)
    group_cache = [
        _calc_basis_groups(basis, table.basis_radial_offsets[index])
        for index, basis in enumerate(bases)
    ]
    first, second, offsets = pairs
    result: dict[tuple[int, int, tuple[int, int, int]], np.ndarray] = {}
    for pair_index in range(first.size):
        atom_i, atom_j = int(first[pair_index]), int(second[pair_index])
        vector = coords[atom_j] + offsets[pair_index].astype(np.float64) @ cell - coords[atom_i]
        radius = float(np.linalg.norm(vector))
        basis_i, basis_j = int(mapping[atom_i]), int(mapping[atom_j])
        if radius >= float(bases[basis_i].meta["rcut"]) + float(bases[basis_j].meta["rcut"]):
            continue
        key = (atom_i, atom_j, tuple(int(value) for value in offsets[pair_index]))
        result[key] = calc_pair_block_vector_gradient(
            group_cache[basis_i], group_cache[basis_j], table, gaunt, vector, operator
        )
    return result


def calc_kb_projection_vector_gradient(
    groups_left: tuple,
    groups_right: tuple,
    table: AoTwoCenterTable,
    gaunt: dict[tuple[int, int, int], np.ndarray],
    vector: np.ndarray,
) -> np.ndarray:
    """KB 投影重叠块 ``P(d)`` 对位移 ``d`` 的解析梯度（有序交叉键，单位 Bohr⁻¹）。"""
    return calc_pair_block_vector_gradient(
        groups_left, groups_right, table, gaunt, vector, "kb_overlap", ordered_keys=True
    )


@lru_cache(maxsize=32)
def _solid_harmonic_polynomials(angular_momentum: int) -> dict[int, dict[tuple[int, int, int], float]]:
    """``r^l y_lm(r̂)`` 的精确齐次多项式系数 ``{(ex,ey,ez): c}``（按 m 索引）。"""
    result: dict[int, dict[tuple[int, int, int], float]] = {}
    for m in range(-angular_momentum, angular_momentum + 1):
        order = abs(m)
        norm = _real_harmonic_norm(angular_momentum, m, order)
        double_factorial = 1.0
        for factor in range(1, order + 1):
            double_factorial *= 2.0 * factor - 1.0
        complex_poly = _multiply_polynomials(
            _complex_xy_power(order), _gegenbauer_polynomial(angular_momentum - order, order + 0.5)
        )
        coefficients: dict[tuple[int, int, int], float] = {}
        for exponent, coeff in complex_poly.items():
            value = norm * double_factorial * (coeff.real if m >= 0 else coeff.imag)
            if value != 0.0:
                coefficients[exponent] = value
        result[m] = coefficients
    return result


def _real_harmonic_norm(l: int, m: int, order: int) -> float:
    ratio = 1.0
    for divisor in range(l - order + 1, l + order + 1):
        ratio /= divisor
    diagonal = 1.0 if m == 0 else 0.0
    return math.sqrt((2.0 * l + 1.0) / (4.0 * math.pi) * ratio * (2.0 - diagonal))


def _complex_xy_power(order: int) -> dict[tuple[int, int, int], complex]:
    """``(x + i y)^order`` 的系数字典。"""
    poly: dict[tuple[int, int, int], complex] = {}
    for exponent_x in range(order + 1):
        exponent_y = order - exponent_x
        coeff = math.comb(order, exponent_x) * (1.0j) ** exponent_y
        poly[(exponent_x, exponent_y, 0)] = coeff
    return poly


def _gegenbauer_polynomial(degree: int, lam: float) -> dict[tuple[int, int, int], float]:
    """``r^n C_n^λ(z/r)`` 的齐次多项式系数（``n = degree``）。

    ``C_n^λ(x) = Σ_k (−1)^k (λ)_{n−k} (2x)^{n−2k} / (k!(n−2k)!)``，
    乘 ``r^n`` 后 ``x^{n−2k} → z^{n−2k}(x²+y²+z²)^k``。
    """
    poly: dict[tuple[int, int, int], float] = {}
    for k in range(degree // 2 + 1):
        pochhammer = 1.0
        for term in range(degree - k):
            pochhammer *= lam + term
        coeff = (
            (-1.0) ** k * pochhammer * 2.0 ** (degree - 2 * k)
            / (math.factorial(k) * math.factorial(degree - 2 * k))
        )
        for a in range(k + 1):
            for b in range(k + 1 - a):
                c = k - a - b
                multiplicity = math.factorial(k) // (
                    math.factorial(a) * math.factorial(b) * math.factorial(c)
                )
                key = (2 * a, 2 * b, degree - 2 * k + 2 * c)
                poly[key] = poly.get(key, 0.0) + coeff * multiplicity
    return {key: value for key, value in poly.items() if value != 0.0}


def _multiply_polynomials(left: dict, right: dict) -> dict[tuple[int, int, int], complex]:
    product: dict[tuple[int, int, int], complex] = {}
    for (ax, ay, az), ca in left.items():
        for (bx, by, bz), cb in right.items():
            key = (ax + bx, ay + by, az + bz)
            product[key] = product.get(key, 0.0j) + ca * cb
    return {key: value for key, value in product.items() if value != 0.0}
