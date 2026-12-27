"""A3 自测共享夹具（wave-23/A3）：H2 小体系 + 独立 PW canonical 参照件。

独立参照四件（不消费被测 AO 模块的内部公式）：
1. :func:`grid_points` / :func:`grid_g_cart` —— 与 FFT 展平序一致的网格点/倒格矢；
2. :func:`direct_orbital_values` —— 径向三次样条 × 核心实球谐的独立 AO 点值（不调 A2 的私有
   ``_orbital_values``）；
3. :func:`canonical_ao_matrices` —— PW canonical 矩阵元：AO 函数在周期网格上的 Fourier 系数
   经 ``adm.scf.hamiltonian.hpsi_potential``（FFT 势作用）收缩得 ``V``，另有 ``|G|²`` 动能与网格
   重叠（与 A1 双中心表独立）；
4. :func:`direct_ewald_terms` —— Ewald 四项（``Σ_R / Σ_G / Σ_{G=0} / Σ_self``）的直接求和参照。
"""

from __future__ import annotations

import math

import numpy as np
from scipy.interpolate import CubicSpline

from adm.scf.spherical_harmonic import calc_real_spherical_harmonic

#: H2 小体系常量（Bohr）：立方盒 14 Bohr（> 2·rcut，无周期镜像重叠）。
CELL_SIZE = 14.0
#: 两原子坐标（Bohr）。
POSITIONS = np.array([[4.0, 7.0, 7.0], [5.3, 7.4, 6.8]], dtype=np.float64)
#: 合成高斯 basis 的截断（Bohr）与指数（同 conftest 的默认族）。
RCUT = 6.0
STEP = 0.01
ALPHA = 0.5
#: 平滑合成赝势的局部项参数：``V(r) = -Z·erf(r)/r - A·exp(-(r/w)²)``（短程解析可积）。
SMOOTH_AMPLITUDE = 0.5
SMOOTH_WIDTH = 1.5


def get_cell() -> np.ndarray:
    """(3, 3) 立方晶胞（Bohr，C 连续）。"""
    return np.ascontiguousarray(np.diag([CELL_SIZE] * 3))


def grid_points(grid_shape: tuple[int, int, int], cell: np.ndarray) -> np.ndarray:
    """网格点笛卡尔坐标 (npt, 3)（C 序、z 最快，与 FFT 展平序一致）。"""
    fractions = [np.arange(count, dtype=np.float64) / float(count) for count in grid_shape]
    fractional = np.stack(np.meshgrid(*fractions, indexing="ij"), axis=-1).reshape(-1, 3)
    return fractional @ np.asarray(cell, dtype=np.float64)


def grid_g_cart(grid_shape: tuple[int, int, int], cell: np.ndarray) -> np.ndarray:
    """FFT 频率序的倒格矢 (npt, 3)（Bohr⁻¹；与 ``enumerate_planewaves`` 同约定）。"""
    axes = [np.rint(np.fft.fftfreq(count) * count).astype(int) for count in grid_shape]
    triples = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    return triples @ (2.0 * np.pi * np.linalg.inv(np.asarray(cell, dtype=np.float64)).T)


def smooth_pseudopotential(
    z_valence: float = 1.0,
    amplitude: float = SMOOTH_AMPLITUDE,
    width: float = SMOOTH_WIDTH,
    dr: float = 0.02,
    r_max: float = 10.0,
) -> dict:
    """合成平滑局域赝势数据袋（``calc_vloc`` 同接口；``V = -Z erf(r)/r - A e^{-(r/w)²}``）。

    ``r`` 网格 0..r_max（Bohr）均匀 + 梯形 ``rab`` 权重；不含非局域/芯段（参考档单物种）。
    """
    radii = np.arange(0, int(round(r_max / dr)) + 1, dtype=np.float64) * dr
    erf = np.array([math.erf(value) for value in radii], dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        coulomb = np.where(
            radii > 0.0, -z_valence * erf / radii, -2.0 * z_valence / math.sqrt(math.pi)
        )
    local = coulomb - amplitude * np.exp(-((radii / width) ** 2))
    weights = np.full(radii.size, dr, dtype=np.float64)
    weights[0] *= 0.5
    weights[-1] *= 0.5
    return {
        "mesh": {"r": radii, "rab": weights},
        "local": local,
        "header": {"z_valence": z_valence},
    }


def analytic_local_potential_g(
    g_cart: np.ndarray,
    positions: np.ndarray,
    volume: float,
    z_valence: float = 1.0,
    amplitude: float = SMOOTH_AMPLITUDE,
    width: float = SMOOTH_WIDTH,
) -> np.ndarray:
    """``smooth_pseudopotential`` 的解析 ``V_loc(G)``（Hartree；结构因子 = 单位权重）。

    由 ``calc_vloc`` 的解析式：``short_range = rV + Z erf(r) = -A r e^{-(r/w)²}``，
    ``I(G) = -A (√π/4) w³ e^{-G²w²/4}``；``V_loc(G) = S(G)(4π/Ω)[I(G) − Z e^{-G²/4}/G²]``，
    ``G=0`` 为 ``S(0)(4π/Ω)[Z/4 − A√π w³/4]``。
    """
    vectors = np.asarray(g_cart, dtype=np.float64)
    coords = np.asarray(positions, dtype=np.float64)
    structure = np.exp(-1j * (vectors @ coords.T)).sum(axis=1)
    norms = np.linalg.norm(vectors, axis=1)
    nonzero = norms > 0.0
    form = np.zeros_like(norms)
    form[nonzero] = -z_valence * np.exp(-0.25 * norms[nonzero] ** 2) / norms[nonzero] ** 2
    form -= amplitude * (width**3) * math.sqrt(math.pi) / 4.0 * np.exp(
        -0.25 * norms**2 * width**2
    )
    form[~nonzero] = z_valence / 4.0 - amplitude * width**3 * math.sqrt(math.pi) / 4.0
    return (4.0 * math.pi / float(volume)) * form * structure


def direct_orbital_values(basis, points: np.ndarray) -> np.ndarray:
    """独立 AO 点值 ``(n_funcs, npts)``：径向样条查值（rcut 外 0）× 核心实球谐（无 A2 私有调用）。"""
    radii = np.linalg.norm(points, axis=1)
    unit = np.zeros_like(points)
    positive = radii > 0.0
    unit[positive] = points[positive] / radii[positive, np.newaxis]
    grid = np.asarray(basis.arrays["r"], dtype=np.float64)
    limit = min(float(basis.meta["rcut"]), float(grid[-1]))
    rows = []
    for index, orbital in enumerate(basis.meta["orbitals"]):
        angular = int(orbital["l"])
        spline = CubicSpline(
            grid, np.asarray(basis.arrays[f"radial_chi_{index}"], dtype=np.float64),
            extrapolate=False,
        )
        radial = spline(radii)
        radial = np.where(radii > limit, 0.0, np.nan_to_num(radial))
        harmonic = np.stack(
            [
                calc_real_spherical_harmonic(angular, magnetic, unit)
                for magnetic in range(-angular, angular + 1)
            ],
            axis=-1,
        )
        rows.append((radial[:, np.newaxis] * harmonic).T)
    return np.concatenate(rows, axis=0)


def canonical_ao_matrices(
    basis,
    positions: np.ndarray,
    cell: np.ndarray,
    grid_shape: tuple[int, int, int],
    v_total_ha: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """PW canonical 矩阵元（同 AO 基、同场）：返回 ``(S, T_Ha, V_Ha)`` 三个 (n, n) 矩阵。

    - AO 函数值按周期网格采样（cell > 2·rcut，单胞局部函数即周期化函数）；
    - ``S = (Ω/npt) Σ_r φ_m φ_n``；
    - ``T_Ha = ½ Ω Re Σ_G |G|² φ_m(G)* φ_n(G)``（``φ(G)=fftn(φ)/npt``，``½|G|²`` 为 Ha 动能）；
    - ``V_Ha`` 经 ``adm.scf.hamiltonian.hpsi_potential``（PW FFT 势作用）收缩：
      ``V_mn = Ω Re Σ_G φ_m(G)* (V φ_n)(G)``。
    """
    from adm.scf.hamiltonian import hpsi_potential  # noqa: PLC0415（参照件延迟导入）

    npt = int(np.prod(grid_shape))
    volume = float(abs(np.linalg.det(np.asarray(cell, dtype=np.float64))))
    points = grid_points(grid_shape, cell)
    coords = np.asarray(positions, dtype=np.float64)
    phi = direct_orbital_values(basis, points - coords[0])
    for atom in range(1, coords.shape[0]):
        phi = np.concatenate([phi, direct_orbital_values(basis, points - coords[atom])], axis=0)
    coefficients = np.stack(
        [np.fft.fftn(phi[row].reshape(grid_shape)).reshape(-1) / float(npt) for row in range(phi.shape[0])]
    )
    overlap = (volume / float(npt)) * (phi @ phi.T)
    g_cart = grid_g_cart(grid_shape, cell)
    g2 = np.einsum("ij,ij->i", g_cart, g_cart)
    kinetic_ha = 0.5 * volume * np.real(
        np.einsum("g,mg,ng->mn", g2, coefficients.conj(), coefficients)
    )
    potential_g = np.fft.fftn(
        np.asarray(v_total_ha, dtype=np.float64).reshape(grid_shape)
    ).reshape(-1) / float(npt)
    images = hpsi_potential(coefficients, potential_g, np.arange(npt), grid_shape)
    potential_ha = volume * np.real(
        np.einsum("mg,ng->mn", coefficients.conj(), images)
    )
    return overlap, kinetic_ha, potential_ha


def direct_ewald_terms(
    cell: np.ndarray,
    positions: np.ndarray,
    charges: np.ndarray,
    cutoff_rho_hartree: float,
    alpha: float,
) -> dict:
    """Ewald 四项的直接求和参照（``Σ_R / Σ_G / Σ_{G=0} / Σ_self`` + 总量，Hartree）。

    逐字按 ``adm.scf.ewald`` 模块 docstring 的公式实现（不调该模块的函数），供对拍。
    """
    cell_rows = np.asarray(cell, dtype=np.float64)
    volume = float(abs(np.linalg.det(cell_rows)))
    reciprocal = 2.0 * np.pi * np.linalg.inv(cell_rows).T
    coords = np.asarray(positions, dtype=np.float64)
    charge = np.asarray(charges, dtype=np.float64).reshape(-1)
    g_max = math.sqrt(2.0 * float(cutoff_rho_hartree))
    half_width = np.ceil(g_max * np.linalg.norm(cell_rows, axis=1) / (2.0 * np.pi)).astype(int)
    triples = np.stack(
        np.meshgrid(*[np.arange(-width, width + 1) for width in half_width], indexing="ij"),
        axis=-1,
    ).reshape(-1, 3)
    g_cart = triples @ reciprocal
    g_norm = np.linalg.norm(g_cart, axis=1)
    inside = (g_norm > 0.0) & (g_norm <= g_max * (1.0 + 1e-12))
    weighted = np.exp(1j * (g_cart[inside] @ coords.T)) @ charge
    reciprocal_sum = float(
        (4.0 * math.pi / volume)
        * np.sum(np.abs(weighted) ** 2 * np.exp(-0.25 * g_norm[inside] ** 2 / alpha) / g_norm[inside] ** 2)
    )
    r_max = 4.0 / math.sqrt(alpha)
    width = np.ceil(r_max * np.linalg.norm(reciprocal, axis=1) / (2.0 * np.pi)).astype(int)
    root_alpha = math.sqrt(alpha)
    pair_charges = np.outer(charge, charge)
    real_sum = 0.0
    for n1 in range(-width[0], width[0] + 1):
        for n2 in range(-width[1], width[1] + 1):
            for n3 in range(-width[2], width[2] + 1):
                translation = n1 * cell_rows[0] + n2 * cell_rows[1] + n3 * cell_rows[2]
                distance = np.linalg.norm(
                    translation + coords[:, None, :] - coords[None, :, :], axis=-1
                )
                keep = (distance <= r_max) & (distance > 1e-12)
                if np.any(keep):
                    values = distance[keep]
                    screened = np.array(
                        [math.erfc(root_alpha * value) / value for value in values], dtype=np.float64
                    )
                    real_sum += float(np.sum(pair_charges[keep] * screened))
    charge_total = float(np.sum(charge))
    background = (4.0 * math.pi / volume) * charge_total**2 / (4.0 * alpha)
    self_energy = 2.0 * math.sqrt(alpha / math.pi) * float(np.sum(charge**2))
    return {
        "real": real_sum,
        "reciprocal": reciprocal_sum,
        "background": background,
        "self": self_energy,
        "total": 0.5 * (real_sum + reciprocal_sum - background - self_energy),
    }
