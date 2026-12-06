"""生成 GGA（PBE）XC 应力 vsigma 通量项的 **Python 解析 + 独立前向 FD** 双基准。

被测实现：``include/abk/scf/stress.h`` 的 ``calc_stress_gga_flux``（BL-stress-gga-01）。

物理（本仓库约定 σ = +(1/Ω)∂E/∂ε，拉伸正、Hartree、e2 = 1）：

    σ^xc_ij   = δ_ij·(E_xc − ∫v_xc·ρ dr)/Ω  −  (1/Ω)·∫ A_i·(∂_jρ) dr
    A         = 2·vsigma·∇ρ                （gga.h::calc_gga_flux 的通量场）
    v_xc      = vrho − ∇·A                 （gga.h::calc_vxc_gga 的完整 GGA 势）

**对角项喂完整 GGA v_xc（含通量散度）、通量项复用 A**——两处都是 FD 仲裁，不照抄外部实现。

FD 口径（与 stress-01/02、NLCC/Ewald/KB 生成器逐字同源）：
固定参考 G 集合，只做仿射变形 ``G(ε) = (1+ε)^{-T}G``、``Ω(ε) = det(1+ε)·Ω₀``、
``ρ(ε) = ρ/det``（S_e = Ωρ 应变不变量）；梯度用**同一谱算子**在变形 G 上求（等价于
``(1+ε)^{-T}∇ρ/det``，因常数矩阵与逆 FFT 交换），于是

    E_xc(ε) = [Ω·det/npt]·Σ_r ρ_r(ε)·ε_xc(ρ_r(ε), |∇_ε ρ_r(ε)|²)

是离散精确的能量函数（vacuum mask 在本例全部占据点，不介入）。中心差分 h = 1e-5
（自适应半入口径：i≠j 时 ε_ij = ε_ji = h/2，与 C++ 解析式同口径）。

输出 ``tests/data/stress_gga/<case>.txt``（``%.17g`` 纯 token 流）；C++ 测试按
``[npt·rank/nrank, npt·(rank+1)/nrank)`` 块切分 slab，一份文件服务 P = 1/2/4。

用法（仓库根目录）::

    micromamba run -n abk-py python tools/gen_stress_gga_golden.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from abk.scf import calc_exc_vxc_gga_libxc, libxc  # noqa: E402
from abk.scf.planewave import calc_grid_gradient  # noqa: E402

DATA_DIR = REPO_ROOT / "tests" / "data" / "stress_gga"

#: 与 stress.h 的 Voigt 序一致：xx/yy/zz/yz/xz/xy（上三角）。
STRAIN_COMPONENTS = ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))

#: 立方胞 a = 2π（Bohr）⇒ 倒格矢 = 整数频率；GRID³ 网格。
GRID = 6
CELL = 2.0 * np.pi
VOLUME = CELL**3

#: 无量纲应变步长（固定 G 集合，能量对应变光滑）。
FD_STEP = 1e-5

#: 真空掩码判据（与 gga.h/势核逐字一致；本例所有格点占据）。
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
    """仿射变形 q(ε) = (1+ε)^{-T}·q（行向量写法 q @ inv(F).T）。"""
    return np.asarray(vectors) @ np.linalg.inv(deformation).T


def gga_fields(density, g_cart, shape):
    """∇ρ、ε_xc、vrho、vsigma（后二者按占据掩码归零，与势核逐字一致）。"""
    gradient = calc_grid_gradient(density, g_cart, shape)
    sigma = np.einsum("...a,...a->...", gradient, gradient)
    exchange = libxc.calc_gga_exc_vxc(density, sigma, libxc.GGA_X_PBE)
    correlation = libxc.calc_gga_exc_vxc(density, sigma, libxc.GGA_C_PBE)
    occupied = density > OCCUPIED_THRESHOLD
    exc = np.where(occupied, exchange[0] + correlation[0], 0.0)
    vrho = np.where(occupied, exchange[1] + correlation[1], 0.0)
    vsigma = np.where(occupied, exchange[2] + correlation[2], 0.0)
    return gradient, exc, vrho, vsigma


def xc_energy(reference, deformation):
    """应变下的离散 GGA XC 能量（FD 的唯一能量入口）。"""
    det = float(np.linalg.det(deformation))
    density = reference["rho"] / det
    gradient = calc_grid_gradient(density, deform(reference["g_cart"], deformation),
                                  reference["shape"])
    sigma = np.einsum("...a,...a->...", gradient, gradient)
    exchange = libxc.calc_gga_exc_vxc(density, sigma, libxc.GGA_X_PBE)
    correlation = libxc.calc_gga_exc_vxc(density, sigma, libxc.GGA_C_PBE)
    occupied = density > OCCUPIED_THRESHOLD
    exc = np.where(occupied, exchange[0] + correlation[0], 0.0)
    return VOLUME * det / reference["npt"] * float(np.sum(density * exc))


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


def analytic(reference):
    """解析对角项（完整 v_xc）+ 通量项（复用 A），以及下游落盘所需的中间量。"""
    npt = reference["npt"]
    density = reference["rho"]
    gradient, exc, vrho, vsigma = gga_fields(density, reference["g_cart"], reference["shape"])
    _, vxc = calc_exc_vxc_gga_libxc(density, reference["g_cart"], reference["shape"])
    exc_energy = VOLUME / npt * float(np.sum(density * exc))
    integral = VOLUME / npt * float(np.sum(vxc * density))
    diagonal = (exc_energy - integral) / VOLUME
    flux_field = 2.0 * vsigma[..., None] * gradient
    flux = -np.array(
        [
            np.sum(flux_field[..., 0] * gradient[..., 0]),
            np.sum(flux_field[..., 1] * gradient[..., 1]),
            np.sum(flux_field[..., 2] * gradient[..., 2]),
            np.sum(flux_field[..., 1] * gradient[..., 2]),
            np.sum(flux_field[..., 0] * gradient[..., 2]),
            np.sum(flux_field[..., 0] * gradient[..., 1]),
        ]
    ) / npt
    diagonals = np.array([diagonal, diagonal, diagonal, 0.0, 0.0, 0.0])
    return {
        "gradient": gradient,
        "flux_field": flux_field,
        "vxc": vxc,
        "vrho": vrho,
        "exc_energy": exc_energy,
        "flux": flux,
        "diagonal": diagonals,
    }


def _format(values):
    return " ".join(f"{float(value):.17g}" for value in np.asarray(values).ravel())


def write_case(name, density, g_cart, shape):
    reference = {"rho": density, "g_cart": g_cart, "shape": shape, "npt": density.size}
    terms = analytic(reference)
    (fd_stress, trace) = finite_difference(reference)
    total = terms["diagonal"] + terms["flux"]
    residual = np.max(np.abs(total - fd_stress))
    lines = [
        "version 1",
        f"case {name}",
        "reference python_gga_stress_vsigma_flux_finite_difference",
        f"grid {GRID} {GRID} {GRID}",
        f"npt {density.size}",
        f"volume {VOLUME:.17g}",
        f"fd_step {FD_STEP:.17g}",
        f"rho_slab {density.size} {_format(density)}",
        f"vxc_slab {density.size} {_format(terms['vxc'])}",
        f"vrho_slab {density.size} {_format(terms['vrho'])}",
        f"gradient_x {density.size} {_format(terms['gradient'][..., 0])}",
        f"gradient_y {density.size} {_format(terms['gradient'][..., 1])}",
        f"gradient_z {density.size} {_format(terms['gradient'][..., 2])}",
        f"flux_x {density.size} {_format(terms['flux_field'][..., 0])}",
        f"flux_y {density.size} {_format(terms['flux_field'][..., 1])}",
        f"flux_z {density.size} {_format(terms['flux_field'][..., 2])}",
        f"exc_energy {terms['exc_energy']:.17g}",
        "analytic_diagonal 6 " + _format(terms["diagonal"]),
        "analytic_flux 6 " + _format(terms["flux"]),
        "analytic_total 6 " + _format(total),
        "fd_xc 6 " + _format(fd_stress),
        f"trace_fd_xc {trace:.17g}",
    ]
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    path = DATA_DIR / f"{name}.txt"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {path.relative_to(REPO_ROOT)}")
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


def main():
    coords, g_cart = grid()
    shape = (GRID, GRID, GRID)
    write_case("pbe_isotropic", density_isotropic(coords), g_cart, shape)
    write_case("pbe_anisotropic", density_anisotropic(coords), g_cart, shape)
    write_case("pbe_uniform", np.ones_like(coords[:, 0]), g_cart, shape)
    return 0


if __name__ == "__main__":
    sys.exit(main())
