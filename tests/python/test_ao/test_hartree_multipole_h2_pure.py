"""H2 多极 Hartree 纯 Python 硬门测试（默认紧支撑点集、链式能量—力 FD、显式点权线性）。

本文件不 import ``adm.session`` / ``adm._core``，CI ``python-pure`` 档照跑。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
for _extra in (REPO_ROOT / "python", REPO_ROOT / "tests" / "python"):
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

from adm.ao._hartree_multipole_tables import g_sphere  # noqa: E402
from adm.ao.hartree_multipole_matrix import (  # noqa: E402
    build_compact_co_moving_quadrature,
    calc_hartree_chain_energy,
    calc_hartree_chain_force,
)
from adm.ao.point_quadrature import integrate_field_matrix_blocks  # noqa: E402
from adm.io import read_upf  # noqa: E402
from adm.scf import eval_g_field_on_points  # noqa: E402
from adm.scf.potential import calc_vhartree  # noqa: E402

A_SI = 10.2612
LATTICE = (A_SI / 2.0) * np.array([[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]])
POSITIONS = np.array(
    [[0.0, 0.0, 0.0], [A_SI / 4 + 0.07, A_SI / 4 - 0.03, A_SI / 4 + 0.05]], dtype=np.float64
)


def reciprocal(cell: np.ndarray = LATTICE) -> np.ndarray:
    return 2.0 * np.pi * np.linalg.inv(cell).T


def si_free_table() -> tuple[np.ndarray, np.ndarray]:
    """tracked UPF ``Si.pz-n-nc.UPF`` 的自由原子径向表（UPF 只经 adm.io 纯函数读取）。"""
    data = read_upf(str(REPO_ROOT / "tests" / "data" / "Si.pz-n-nc.UPF"))
    return data["mesh"]["r"], data["rhoatom"]


def test_default_compact_quadrature_normalization_and_plane_waves():
    mesh, rhoatom = si_free_table()
    points, weights, info = build_compact_co_moving_quadrature(
        POSITIONS, LATTICE, mesh, rhoatom
    )
    assert info["n_points"] == 115392
    assert points.shape == (info["n_points"], 3)
    assert weights.shape == (info["n_points"],)
    # 实测 sum_weights_rel_err = 3.99e-6（B1 §4 报 4.05e-6），阈值 2e-5 留约 5 倍裕量。
    assert abs(info["sum_weights_rel_err"]) < 2e-5
    assert np.isfinite(info["min_denom"]) and info["min_denom"] > 0.0
    assert np.all(np.isfinite(weights)) and np.all(weights >= 0.0)
    recip = reciprocal()
    worst = 0.0
    for miller in ((1, 0, 0), (1, 1, 0), (1, 1, 1)):
        g_vector = np.asarray(miller, dtype=np.float64) @ recip
        value = abs(np.sum(weights * np.exp(1j * (points @ g_vector)))) / info["omega"]
        worst = max(worst, value)
    # 实测最大 1.80e-7，阈值取约 2.8 倍裕量（平面波平铺恒等式）。
    assert worst < 5e-7
    for bad in (
        {"r0_c": 7.0, "r1_c": 5.5},
        {"r0_c": -1.0, "r1_c": 2.0},
        {"radial_order": 0},
        {"angular_order": -3},
        {"L_c": 0},
        {"min_denom_tol": 1e3},
    ):
        with pytest.raises(ValueError):
            build_compact_co_moving_quadrature(POSITIONS, LATTICE, mesh, rhoatom, **bad)


# ---- 链式力 FD 用的解析周期高斯模型（简单立方，源与 G 级数势自洽，不依赖 C++ / Session）----
LATTICE_FD = 8.0 * np.eye(3)
TAU = np.array([[0.0, 0.0, 0.0], [3.1, 2.7, 3.4]], dtype=np.float64)
Z_VAL, ALPHA = 4.0, 0.25
G_CUT = 5.5
NORM = Z_VAL * (ALPHA / np.pi) ** 1.5
_OFF_FD = (
    np.array([[i, j, k] for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)], dtype=np.float64)
    @ LATTICE_FD
)
_G_CACHE_FD: dict[float, tuple[np.ndarray, np.ndarray]] = {}


def _image_tau(tau: np.ndarray) -> np.ndarray:
    """原子主序 + 27 个周期镜像中心，展平为 ``(3*natom, 3)``。"""
    return (tau[:, None, :] + _OFF_FD[None, :, :]).reshape(-1, 3)


def gaussian_density(x: np.ndarray, tau: np.ndarray) -> np.ndarray:
    """周期镜像高斯密度 ``n(x)``（Bohr⁻³），与 :func:`gaussian_vh_reference` 同源。"""
    centers = _image_tau(tau)
    diff = x[:, None, :] - centers[None, :, :]
    vals = NORM * np.exp(-ALPHA * np.einsum("nki,nki->nk", diff, diff))
    return vals.reshape(x.shape[0], tau.shape[0], 27).sum(axis=2).sum(axis=1)


def gaussian_dn_dtau(x: np.ndarray, tau: np.ndarray) -> np.ndarray:
    """解析 ``∂n(r_g)/∂τ_a = +2α(r_g−τ_a+周期镜像) ρ_a``（Bohr⁻⁴），布局 ``(npts, natom, 3)``。"""
    centers = _image_tau(tau)
    diff = x[:, None, :] - centers[None, :, :]
    vals = (2.0 * ALPHA * NORM) * diff * np.exp(-ALPHA * np.einsum("nki,nki->nk", diff, diff))[:, :, None]
    return vals.reshape(x.shape[0], tau.shape[0], 27, 3).sum(axis=2)


def gaussian_vh_reference(points: np.ndarray, tau: np.ndarray, g_cut: float = G_CUT) -> np.ndarray:
    """周期高斯密度的 Hartree 势 G 级数（零均值规范，G=0 排除；Ha）。"""
    if g_cut not in _G_CACHE_FD:
        g_cart, _k = g_sphere(reciprocal(LATTICE_FD), g_cut, LATTICE_FD)
        _G_CACHE_FD[g_cut] = (g_cart, np.einsum("gi,gi->g", g_cart, g_cart))
    g_cart, q2 = _G_CACHE_FD[g_cut]
    omega = abs(float(np.linalg.det(LATTICE_FD)))
    rho_g = Z_VAL * np.exp(-q2 / (4.0 * ALPHA)) * np.sum(np.exp(-1j * (g_cart @ tau.T)), axis=1)
    return eval_g_field_on_points(
        g_cart, calc_vhartree(rho_g / omega, q2), points, prefactor=1.0, take_real=True,
        chunk_size=2048,
    )


def fd_quadrature() -> tuple[np.ndarray, np.ndarray]:
    mesh = np.linspace(0.0, 24.0, 6001)
    rhoatom = 4.0 * np.pi * mesh**2 * NORM * np.exp(-ALPHA * mesh**2)
    points, weights, _info = build_compact_co_moving_quadrature(
        TAU, LATTICE_FD, mesh, rhoatom, r0_c=5.5, r1_c=7.0, radial_order=32, angular_order=41
    )
    return points, weights


def test_chain_energy_force_central_difference():
    points, weights = fd_quadrature()
    # g_cut=5.5 自收敛：α=0.25 下 exp(-5.5²)≈7e-14，与 8.0 的最大场差 < 1e-10 Ha。
    assert float(np.max(np.abs(
        gaussian_vh_reference(points[:64], TAU, 5.5) - gaussian_vh_reference(points[:64], TAU, 8.0)
    ))) < 1e-10
    # 先钉死解析 dn_dtau 自身的 FD < 1e-10，再拿它测链式力。
    step_d = 1e-5
    analytic_dn = gaussian_dn_dtau(points, TAU)
    for atom in range(TAU.shape[0]):
        for axis in range(3):
            shift = np.zeros_like(TAU)
            shift[atom, axis] = step_d
            numeric = (
                gaussian_density(points, TAU + shift) - gaussian_density(points, TAU - shift)
            ) / (2.0 * step_d)
            assert float(np.max(np.abs(numeric - analytic_dn[:, atom, axis]))) < 1e-10
    # 实验室固定点权：FD 位移期间 (points, weights) 不动。
    v_h = gaussian_vh_reference(points, TAU)
    n_val = gaussian_density(points, TAU)
    energy = calc_hartree_chain_energy(weights, n_val, v_h)
    assert np.isfinite(energy)
    force = calc_hartree_chain_force(weights, v_h, analytic_dn)
    assert force.shape == (TAU.shape[0], 3)
    # 实测最大 FD 误差 4.22e-7（h=1e-3/5e-4），阈值 <1e-5 留 >20 倍裕量；
    # 误差地板为求积交叉项残差而非 h² 截断，故不做步长减半硬比。
    for step in (1e-3, 5e-4):
        for axis in (0, 1):
            shift = np.zeros_like(TAU)
            shift[0, axis] = step
            e_plus = calc_hartree_chain_energy(
                weights, gaussian_density(points, TAU + shift), gaussian_vh_reference(points, TAU + shift)
            )
            e_minus = calc_hartree_chain_energy(
                weights, gaussian_density(points, TAU - shift), gaussian_vh_reference(points, TAU - shift)
            )
            fd_force = -(e_plus - e_minus) / (2.0 * step)
            assert abs(fd_force - force[0, axis]) < 1e-5
    # 编排者实测参考值（原子 0 前两轴，Ha/Bohr）：(-0.11974173, -0.14700081)。
    np.testing.assert_allclose(force[0, :2], np.array([-0.11974173, -0.14700081]), atol=1e-5, rtol=0.0)
    np.testing.assert_array_equal(
        calc_hartree_chain_force(weights, v_h, np.zeros_like(analytic_dn)),
        np.zeros((TAU.shape[0], 3)),
    )
    with pytest.raises(ValueError):
        calc_hartree_chain_energy(weights[:-1], n_val, v_h)
    with pytest.raises(ValueError):
        calc_hartree_chain_force(weights, v_h, analytic_dn[:, :, :2])


def test_explicit_point_weight_linearity(tmp_path):
    from .conftest import gaussian_basis

    basis = gaussian_basis(tmp_path / "h2_pure_basis.npz", [0], rcut=4.0)
    points, weights = fd_quadrature()
    points = points[::16]
    weights = weights[::16]
    field = gaussian_vh_reference(points, TAU)
    offsets = np.zeros((1, 3), dtype=np.int64)
    atom_basis = np.array([0, 0])
    first = integrate_field_matrix_blocks(
        field, weights, [basis], atom_basis, TAU, LATTICE_FD, offsets, points=points
    )
    doubled = integrate_field_matrix_blocks(
        field, 2.0 * weights, [basis], atom_basis, TAU, LATTICE_FD, offsets, points=points
    )
    assert set(first) == set(doubled)
    for key in first:
        np.testing.assert_allclose(doubled[key], 2.0 * first[key], atol=1e-13, rtol=0.0)
