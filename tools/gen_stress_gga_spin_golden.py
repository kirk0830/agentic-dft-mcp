"""生成**自旋极化（nspin = 2 共线）GGA XC 应力**的 Python 解析 + 独立前向 FD 双基准。

被测实现：``include/adm/scf/stress.h`` 的 ``calc_stress_xc_spin``（per-channel 对角，BL-stress
-gga-02）与 ``calc_stress_flux_spin``（GGA 交叉通道通量）。完整自旋 XC 应力 = 对角 + 通量。

物理（本仓库约定 σ = +(1/Ω)∂E/∂ε，拉伸正、Hartree、e2 = 1）：

    σ^xc,spin_ij = δ_ij·(E_xc − Σ_s ∫v_xc^s·ρ_s dr)/Ω  −  (1/Ω)·∫Σ_s A_s,i·(∂_jρ_s) dr
    A_up   = 2·vsigma_uu·∇ρ_up +   vsigma_ud·∇ρ_down
    A_down =   vsigma_ud·∇ρ_up + 2·vsigma_dd·∇ρ_down        （交叉 vsigma_ud **无因子 2**）
    v_xc^s = vrho_s − ∇·A_s                                 （完整 GGA 自旋势）

A / v_xc 直接复用**本仓库自旋 GGA 势管线**（``calc_exc_vxc_gga_spin_libxc``，BL-spin-02 已被
2-channel FD 硬门验证）；不重新引入 vsigma 标量。ζ=0 退化（ρ_up = ρ_down）另存 nspin=1 的
rho/vxc/gradient/flux，供 C++ 用**未改动的** nspin=1 核交叉验证机器精度退化。

FD 口径（与 stress-01/02、NLCC/Ewald/KB/gga-01 生成器逐字同源）：固定参考 G 集合，只做仿射
变形 ``G(ε) = (1+ε)^{-T}G``、``Ω(ε) = det(1+ε)·Ω₀``、``ρ_s(ε) = ρ_s/det``（S_e = Ωρ 应变不
变量）；每通道梯度用**同一谱算子**在变形 G 上求。真空点判据用**总密度** ρ_up+ρ_down > 1e-14
（与势核逐字一致）。中心差分 h = 1e-5（i≠j 时 ε_ij = ε_ji = h/2，与 C++ 解析式同口径）。

输出 ``tests/data/stress_gga_spin/<case>.txt``（``%.17g`` 纯 token 流）；C++ 测试按
``[npt·rank/nrank, npt·(rank+1)/nrank)`` 块切分 slab，一份文件服务 P = 1/2/4。

用法（仓库根目录）::

    micromamba run -n abk-py python tools/gen_stress_gga_spin_golden.py
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from adm.scf import calc_exc_vxc_gga_libxc, calc_exc_vxc_gga_spin_libxc, libxc  # noqa: E402
from adm.scf.planewave import calc_grid_gradient  # noqa: E402

DATA_DIR = REPO_ROOT / "tests" / "data" / "stress_gga_spin"

#: 与 stress.h 的 Voigt 序一致：xx/yy/zz/yz/xz/xy（上三角）。
STRAIN_COMPONENTS = ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))

#: 立方胞 a = 2π（Bohr）⇒ 倒格矢 = 整数频率；GRID³ 网格。
GRID = 6
CELL = 2.0 * np.pi
VOLUME = CELL**3

#: 无量纲应变步长（固定 G 集合，能量对应变光滑）。
FD_STEP = 1e-5

#: 真空掩码判据（总密度；与 gga.h/势核逐字一致）。
OCCUPIED_THRESHOLD = 1e-14


def grid():
    """实空间坐标 (npt,3) 与 FFT 频率序倒格矢 (npt,3)（Bohr⁻¹）。"""
    spacing = CELL / GRID
    axes = [np.arange(GRID) * spacing for _ in range(3)]
    coords = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    frequencies = [np.rint(np.fft.fftfreq(GRID) * GRID).astype(np.float64) for _ in range(3)]
    g_cart = np.stack(np.meshgrid(*frequencies, indexing="ij"), axis=-1).reshape(-1, 3)
    return coords, g_cart


def strain_tensor(component, strain):
    """对称应变张量（ASE 口径）：i≠j 时每边写 strain/2，总扰动量 = strain。"""
    rows, columns = component
    tensor = np.zeros((3, 3))
    if rows == columns:
        tensor[rows, columns] = strain
    else:
        tensor[rows, columns] = tensor[columns, rows] = 0.5 * strain
    return tensor


def deform(vectors, deformation):
    """仿射变形 q(ε) = (1+ε)^{-T}·q。"""
    return np.asarray(vectors) @ np.linalg.inv(deformation).T


def spin_fields(density, g_cart, shape):
    """每通道 ∇ρ、ε_xc、vrho、vsigma（后二者按**总密度**掩码，与势核逐字一致）。"""
    gradient = np.stack(
        [calc_grid_gradient(density[..., channel], g_cart, shape) for channel in range(2)],
        axis=-2,
    )
    sigma = np.stack(
        [
            np.einsum("...i,...i->...", gradient[..., a, :], gradient[..., b, :])
            for a, b in ((0, 0), (0, 1), (1, 1))
        ],
        axis=-1,
    )
    exchange = libxc.calc_gga_exc_vxc_spin(density, sigma, 2, libxc.GGA_X_PBE)
    correlation = libxc.calc_gga_exc_vxc_spin(density, sigma, 2, libxc.GGA_C_PBE)
    occupied = density.sum(axis=-1) > OCCUPIED_THRESHOLD
    exc = np.where(occupied, exchange[0] + correlation[0], 0.0)
    vrho = np.where(occupied[..., None], exchange[1] + correlation[1], 0.0)
    vsigma = np.where(occupied[..., None], exchange[2] + correlation[2], 0.0)
    return gradient, sigma, exc, vrho, vsigma


def spin_flux_field(vsigma, gradient):
    """A_a = Σ_b C_ab·∇ρ_b，C = [[2·vsigma_uu, vsigma_ud], [vsigma_ud, 2·vsigma_dd]]。"""
    coupling = np.empty(vsigma.shape[:-1] + (2, 2))
    coupling[..., 0, 0] = 2.0 * vsigma[..., 0]
    coupling[..., 0, 1] = vsigma[..., 1]
    coupling[..., 1, 0] = vsigma[..., 1]
    coupling[..., 1, 1] = 2.0 * vsigma[..., 2]
    return np.einsum("...ab,...bi->...ai", coupling, gradient)


def xc_energy(reference, deformation):
    """应变下的离散自旋 GGA XC 能量（FD 的唯一能量入口）。"""
    det = float(np.linalg.det(deformation))
    density = reference["rho"] / det
    _, _, exc, _, _ = spin_fields(density, deform(reference["g_cart"], deformation),
                                  reference["shape"])
    return VOLUME * det / reference["npt"] * float(np.sum(density.sum(axis=-1) * exc))


def finite_difference(reference):
    """六分量中心差分应力 + 体变迹 FD。"""
    stress = np.zeros(6)
    for index, component in enumerate(STRAIN_COMPONENTS):
        plus = xc_energy(reference, np.eye(3) + strain_tensor(component, FD_STEP))
        minus = xc_energy(reference, np.eye(3) + strain_tensor(component, -FD_STEP))
        stress[index] = (plus - minus) / (2.0 * FD_STEP * VOLUME)
    plus = xc_energy(reference, np.eye(3) + FD_STEP * np.eye(3))
    minus = xc_energy(reference, np.eye(3) - FD_STEP * np.eye(3))
    trace = (plus - minus) / (2.0 * FD_STEP * VOLUME)
    return stress, trace


def flux_from(field, gradient):
    """σ^flux_ij = −(1/npt)·Σ[field_up,i·∇_jρ_up + field_down,i·∇_jρ_down]。"""
    return np.array(
        [
            -np.sum(field[..., 0, i] * gradient[..., 0, j]
                    + field[..., 1, i] * gradient[..., 1, j]) / field.shape[0]
            for i, j in STRAIN_COMPONENTS
        ]
    )


def nspin_one_arrays(density_total, g_cart, shape):
    """ζ=0 退化对照：nspin=1 的 rho/vxc/gradient/flux（喂未改动的 nspin=1 核）。"""
    gradient = calc_grid_gradient(density_total, g_cart, shape)
    sigma = np.einsum("...i,...i->...", gradient, gradient)
    exchange = libxc.calc_gga_exc_vxc(density_total, sigma, libxc.GGA_X_PBE)
    correlation = libxc.calc_gga_exc_vxc(density_total, sigma, libxc.GGA_C_PBE)
    occupied = density_total > OCCUPIED_THRESHOLD
    vsigma = np.where(occupied, exchange[2] + correlation[2], 0.0)
    exc = np.where(occupied, exchange[0] + correlation[0], 0.0)
    _, vxc = calc_exc_vxc_gga_libxc(density_total, g_cart, shape)
    npt = density_total.size
    return {
        "rho_total": density_total,
        "vxc_total": vxc,
        "exc_energy_total": VOLUME / npt * float(np.sum(density_total * exc)),
        "gradient_total": gradient,
        "flux_total": 2.0 * vsigma[..., None] * gradient,
    }


def analytic(reference):
    """解析对角（完整 v_xc^σ）+ 交叉通道通量（复用 A），以及落盘所需的中间量。"""
    npt = reference["npt"]
    density = reference["rho"]
    gradient, _, exc, vrho, vsigma = spin_fields(density, reference["g_cart"],
                                                 reference["shape"])
    exc_grid, vxc = calc_exc_vxc_gga_spin_libxc(density, reference["g_cart"],
                                                reference["shape"])
    flux_field = spin_flux_field(vsigma, gradient)
    exc_energy = VOLUME / npt * float(np.sum(density.sum(axis=-1) * exc_grid))
    integral = VOLUME / npt * float(np.sum(vxc * density))
    diagonal = (exc_energy - integral) / VOLUME
    flux = flux_from(flux_field, gradient)
    diagonals = np.array([diagonal, diagonal, diagonal, 0.0, 0.0, 0.0])
    return {
        "gradient": gradient,
        "flux_field": flux_field,
        "vxc": vxc,
        "vrho": vrho,
        "vsigma": vsigma,
        "exc_energy": exc_energy,
        "flux": flux,
        "diagonal": diagonals,
        "total": diagonals + flux,
    }


def _format(values):
    return " ".join(f"{float(value):.17g}" for value in np.asarray(values).ravel())


def _vector(name, values):
    array = np.asarray(values)
    return f"{name} {array.size} {_format(array)}"


def write_case(name, density, g_cart, shape, degenerate):
    reference = {"rho": density, "g_cart": g_cart, "shape": shape, "npt": density.shape[0]}
    terms = analytic(reference)
    (fd_stress, trace) = finite_difference(reference)
    total = terms["diagonal"] + terms["flux"]
    lines = [
        "version 1",
        f"case {name}",
        "reference python_gga_spin_stress_finite_difference",
        f"grid {GRID} {GRID} {GRID}",
        f"npt {reference['npt']}",
        f"volume {VOLUME:.17g}",
        f"fd_step {FD_STEP:.17g}",
    ]
    for label, array in (
        ("rho_up", density[..., 0]), ("rho_down", density[..., 1]),
        ("vxc_up", terms["vxc"][..., 0]), ("vxc_down", terms["vxc"][..., 1]),
        ("vrho_up", terms["vrho"][..., 0]), ("vrho_down", terms["vrho"][..., 1]),
        ("vsigma_uu", terms["vsigma"][..., 0]), ("vsigma_ud", terms["vsigma"][..., 1]),
        ("vsigma_dd", terms["vsigma"][..., 2]),
        ("gradient_up_x", terms["gradient"][..., 0, 0]),
        ("gradient_up_y", terms["gradient"][..., 0, 1]),
        ("gradient_up_z", terms["gradient"][..., 0, 2]),
        ("gradient_down_x", terms["gradient"][..., 1, 0]),
        ("gradient_down_y", terms["gradient"][..., 1, 1]),
        ("gradient_down_z", terms["gradient"][..., 1, 2]),
        ("flux_up_x", terms["flux_field"][..., 0, 0]),
        ("flux_up_y", terms["flux_field"][..., 0, 1]),
        ("flux_up_z", terms["flux_field"][..., 0, 2]),
        ("flux_down_x", terms["flux_field"][..., 1, 0]),
        ("flux_down_y", terms["flux_field"][..., 1, 1]),
        ("flux_down_z", terms["flux_field"][..., 1, 2]),
    ):
        lines.append(_vector(label, array))
    lines += [
        f"exc_energy {terms['exc_energy']:.17g}",
        "analytic_diagonal 6 " + _format(terms["diagonal"]),
        "analytic_flux 6 " + _format(terms["flux"]),
        "analytic_total 6 " + _format(total),
        "fd_xc 6 " + _format(fd_stress),
        f"trace_fd_xc {trace:.17g}",
    ]
    if degenerate:
        single = nspin_one_arrays(density.sum(axis=-1), g_cart, shape)
        lines.append(_vector("rho_total", single["rho_total"]))
        lines.append(_vector("vxc_total", single["vxc_total"]))
        for axis, suffix in enumerate("xyz"):
            lines.append(_vector(f"gradient_total_{suffix}",
                                 single["gradient_total"][..., axis]))
            lines.append(_vector(f"flux_total_{suffix}",
                                 single["flux_total"][..., axis]))
        lines.append(f"exc_energy_total {single['exc_energy_total']:.17g}")

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    path = DATA_DIR / f"{name}.txt"
    text = "\n".join(lines) + "\n"
    path.write_text(text, encoding="utf-8")
    residual = np.max(np.abs(total - fd_stress))
    print(f"wrote {path.relative_to(REPO_ROOT)}  sha256={hashlib.sha256(text.encode()).hexdigest()}")
    print(f"  max|analytic−fd| = {residual:.3e}  flux={np.array2string(terms['flux'], precision=6)}")
    for label, wrong in (
        ("missing_flux", terms["diagonal"]),
        ("flipped_sign", terms["diagonal"] - terms["flux"]),
        ("double_flux", terms["diagonal"] + 2.0 * terms["flux"]),
    ):
        print(f"  max|{label}−fd| = {np.max(np.abs(wrong - fd_stress)):.3e}")


def density_isotropic(coords):
    """立方对称密度（各向同性锚点：非对角应精确为 0）。"""
    x, y, z = coords[:, 0], coords[:, 1], coords[:, 2]
    return (1.0 + 0.2 * (np.cos(x) + np.cos(y) + np.cos(z))
            + 0.05 * np.cos(2.0 * x) * np.cos(2.0 * y) * np.cos(2.0 * z))


def density_anisotropic(coords):
    """各向异性密度（非零非对角通量：∂_iρ∂_jρ 的相关项不抵消）。"""
    x, y, z = coords[:, 0], coords[:, 1], coords[:, 2]
    return (1.0 + 0.35 * np.cos(x + y) + 0.25 * np.cos(y + z)
            + 0.2 * np.sin(x + z) + 0.1 * np.cos(2.0 * z))


def spin_cases(coords):
    """五个自旋构型：ζ=0 退化（iso/aniso）、真极化、真空洞（总密度掩码）、均匀。"""
    isotropic = density_isotropic(coords)
    anisotropic = density_anisotropic(coords)
    hole = ((coords[:, 2] < 4.0) & (coords[:, 2] > 1.5)).astype(np.float64)
    return (
        ("spin_zeta0_isotropic", np.stack([isotropic / 2, isotropic / 2], axis=-1), True),
        ("spin_zeta0_anisotropic", np.stack([anisotropic / 2, anisotropic / 2], axis=-1), True),
        ("spin_polarized_anisotropic",
         np.stack([0.65 * anisotropic, 0.35 * anisotropic], axis=-1), False),
        ("spin_vacuum", np.stack([0.65 * anisotropic * hole, 0.35 * anisotropic * hole],
                                 axis=-1), False),
        ("spin_uniform", np.stack([np.full_like(isotropic, 0.5)] * 2, axis=-1), False),
    )


def main():
    coords, g_cart = grid()
    shape = (GRID, GRID, GRID)
    for name, density, degenerate in spin_cases(coords):
        write_case(name, density, g_cart, shape, degenerate)
    return 0


if __name__ == "__main__":
    sys.exit(main())
