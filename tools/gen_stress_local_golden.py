"""生成解析应力**局域赝势项**（report ②）的 Python 有限差分 + 解析双基准。

被测实现：``include/abk/scf/stress.h`` 的 ``calc_stress_local`` 与 ``calc_vloc_derivative``。

局域项（已转我们约定 σ = +(1/Ω)∂E/∂ε，拉伸正、Hartree、e2 = 1）：

    E_loc(ε)   = 4π·Σ_G ρ₀*(G)/det(1+ε)·S(G)·F(|G(ε)|²)          （G(ε) = (1+ε)^{-T}G）
    F(q²)      = I(q) − Z·exp(−q²/4)/q²,   I(q) = Σ_k integrand_k·j₀(q·r_k)  (q² > 0)
    F(0)       = α_Z = Σ_k r_k·(r_k·V_k + Z)·rab_k               （含 G=0 的有限分量）
    σ^loc_ij   = −δ_ij·(E_loc/Ω) − 2·Σ_{G≠0}(dṽ/dG²)·Re[ρ*(G)S(G)]·G_iG_j
    dṽ/dG²     = (4π/Ω)·[ −(1/(2G))·Σ_k short_range_k·r_k²·rab_k·j₁(G·r_k)
                          + Z·exp(−G²/4)·(G²/4+1)/G⁴ ]

径向网格 / V_loc(r) / Z 来自真实 UPF（``tests/data/Si.pz-n-nc.UPF``）：短程化核
``short_range(r) = r·V_loc(r) + Z·erf(r)`` 的裸库仑尾被真实赝势携带，FD 因此能钉住
「type3 负 / 库仑正」的相对符号（report 的未定项）。生成器同时用**相反相对符号**算一遍，打印
它与 FD 的差距（量级 O(10)），而正确符号与 FD 差 ~1e-8——这就是本卡的钉死证据。

FD 约定与 ``tools/gen_stress_golden.py`` 一致（ASE 半入口径）：
    ε_ij = ε_ji = strain/2,  σ_ij = [E(+strain) − E(−strain)] / (2·strain·Ω₀)
固定参考 G 集合**不重枚举**，只让 G(ε)/det 仿射变形，故 h = 1e-3 的能量光滑。

输出 ``tests/data/stress_local/<case>.txt``（全局数组；C++ 测试按 rank 切块，一份文件服务
P = 1/2/4）。用法（仓库根目录）：

    micromamba run -n abk-py python tools/gen_stress_local_golden.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from abk.io import read_upf  # noqa: E402
from abk.scf.planewave import enumerate_planewaves  # noqa: E402
from abk.scf.potential import calc_structure_factor  # noqa: E402

OUTPUT_DIR = REPO_ROOT / "tests" / "data" / "stress_local"
UPF_PATH = REPO_ROOT / "tests" / "data" / "Si.pz-n-nc.UPF"

#: 与 C++ ``STRAIN_COMPONENTS`` / Python STRAIN_COMPONENTS 同序：xx/yy/zz/yz/xz/xy。
STRAIN_COMPONENTS = ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))
SEED = 20261206
FD_STEP = 1e-3
COULOMB_FACTOR = 4.0 * np.pi


def j0(values):
    """球 Bessel j₀(x) = sin x / x（x = 0 取 1，与 C++ calc_spherical_bessel(0, ·) 同）。"""
    return np.sinc(np.asarray(values, dtype=np.float64) / np.pi)


def j1(values):
    """球 Bessel j₁：x ≥ 1 用闭式，x < 1 用**收敛幂级数**（与 C++ 的稳定分支一致到舍入）。

    ``j₁(x) = x/3·Σ_k (−1)^k x^{2k}/(2^k k! (2k+3)!!)``；x < 1 的闭式有 1/x 相消误差，
    x 越小越差，故这里换成全正收敛级数（固定迭代数在本区间已远低于 1e-17 相对）。
    """
    argument = np.asarray(values, dtype=np.float64)
    result = np.empty_like(argument)
    large = argument >= 1.0
    x = argument[large]
    result[large] = np.sin(x) / (x * x) - np.cos(x) / x
    small = ~large
    xs = argument[small]
    term = xs / 3.0
    total = term.copy()
    for order in range(1, 40):
        term = term * (-xs * xs) / (2.0 * order * (2.0 * order + 3.0))
        total = total + term
    result[small] = total
    return result


def outer_bessel(order, q_norm, radius):
    """(ng, nmesh) 的 j_l(q·r) 求值（生成器/参考实现可物化；C++ 热路径禁止）。"""
    return (j1 if order == 1 else j0)(np.outer(q_norm, radius))


def erf_grid(values):
    """``erf`` 逐点求值：标准库 ``math.erf`` 向量化（不引入 scipy，与 Python 参考同法）。"""
    data = np.asarray(values, dtype=np.float64)
    function = np.fromiter(
        (math.erf(value) for value in data.ravel()), dtype=np.float64, count=data.size
    )
    return function.reshape(data.shape)


def read_radial():
    """UPF 径向数据：r/rab（Bohr）、V_loc(r)（Hartree）与 Z。"""
    pseudopotential = read_upf(UPF_PATH)
    radius = np.asarray(pseudopotential["mesh"]["r"], dtype=np.float64)
    weights = np.asarray(pseudopotential["mesh"]["rab"], dtype=np.float64)
    local_radial = np.asarray(pseudopotential["local"], dtype=np.float64)
    return radius, weights, local_radial, float(pseudopotential["header"]["z_valence"])


class RadialReference:
    """固定径向网格上的 F(q²) 与 dṽ/dG²——解析与 FD **同一份**径向数据。"""

    def __init__(self, radius, weights, local_radial, valence_charge, volume):
        self.radius = radius
        self.weights = weights
        self.local_radial = local_radial
        self.valence_charge = valence_charge
        self.volume = volume
        short_range = radius * local_radial + valence_charge * erf_grid(radius)
        self.integrand = short_range * radius * weights
        self.derivative_integrand = short_range * radius * radius * weights
        #: G = 0 的有限分量 α_Z（与 calc_vloc 逐字一致：**不含 erf**）。
        self.alpha_zero = float(np.sum(radius * (radius * local_radial + valence_charge) * weights))

    def form_factor(self, g_squared):
        """F(q²)：q² > 0 走 I(G) − 库仑尾，q² = 0 取 α_Z（C++ calc_vloc 的同一分支）。"""
        squared = np.asarray(g_squared, dtype=np.float64)
        q_norm = np.sqrt(squared)
        radial = self.integrand @ outer_bessel(0, q_norm, self.radius).T
        form = np.empty_like(squared)
        nonzero = squared > 0.0
        form[nonzero] = radial[nonzero] - self.valence_charge * np.exp(
            -0.25 * squared[nonzero]
        ) / squared[nonzero]
        form[~nonzero] = self.alpha_zero
        return form

    def derivative(self, g_squared, flip_sign=False):
        """dṽ/dG²；flip_sign 只给「相对符号未定」的钉死证据（不写入被测期望值）。"""
        squared = np.asarray(g_squared, dtype=np.float64)
        derivative = np.zeros_like(squared)
        nonzero = squared > 0.0
        q_norm = np.sqrt(squared[nonzero])
        radial = self.derivative_integrand @ outer_bessel(1, q_norm, self.radius).T
        type3 = -0.5 * radial / q_norm
        coulomb = self.valence_charge * np.exp(-0.25 * squared[nonzero]) * (
            0.25 * squared[nonzero] + 1.0
        ) / (squared[nonzero] ** 2)
        if flip_sign:
            type3, coulomb = -type3, -coulomb
        derivative[nonzero] = COULOMB_FACTOR / self.volume * (type3 + coulomb)
        return derivative


def strain_tensor(component, strain):
    """对称应变张量（ASE 半入口径：i≠j 每边 strain/2）。"""
    rows, columns = component
    tensor = np.zeros((3, 3))
    if rows == columns:
        tensor[rows, columns] = strain
    else:
        tensor[rows, columns] = tensor[columns, rows] = 0.5 * strain
    return tensor


def deformed(vectors, factor):
    """参考 G 集合的仿射变形：G(ε) = (1+ε)^{-T}·G。"""
    return np.asarray(vectors) @ np.linalg.inv(factor).T


def voigt(matrix):
    return np.array([matrix[i, j] for i, j in STRAIN_COMPONENTS])


def reference_energy(g_cart, rho_g, structure_factor, radial):
    """E_loc = 4π·Σ_G Re[ρ*(G)·S(G)·F(|G|²)]（Hartree；含 G=0 的 α_Z 分量）。"""
    g_squared = np.einsum("gi,gi->g", g_cart, g_cart)
    form = radial.form_factor(g_squared)
    return float(COULOMB_FACTOR * np.real(np.sum(np.conj(rho_g) * structure_factor * form)))


def strained_energy(g_cart, rho_g, structure_factor, radial, factor):
    """E_loc(ε)：同一 G 集合只仿射变形 + 密度稀释 ρ → ρ/det。"""
    determinant = float(np.linalg.det(factor))
    g_strained = deformed(g_cart, factor)
    g_squared = np.einsum("gi,gi->g", g_strained, g_strained)
    form = radial.form_factor(g_squared)
    return float(
        COULOMB_FACTOR
        * np.real(np.sum(np.conj(rho_g) * structure_factor * form))
        / determinant
    )


def analytic_stress(g_cart, rho_g, structure_factor, local_energy, radial, flip_sign=False):
    """σ^loc = −δ·E_loc/Ω − 2·Σ (dṽ/dG²)·Re[ρ*S]·G_iG_j。"""
    g_squared = np.einsum("gi,gi->g", g_cart, g_cart)
    derivative = radial.derivative(g_squared, flip_sign=flip_sign)
    overlap = np.real(np.conj(rho_g) * structure_factor)
    weights = -2.0 * derivative * overlap
    flux = np.einsum("g,gi,gj->ij", weights, g_cart, g_cart)
    return flux - np.eye(3) * local_energy / radial.volume


def finite_difference_stress(g_cart, rho_g, structure_factor, radial):
    """六分量中心差分 + 体变迹 FD（固定 G 集合，ASE 半入口径）。返回 (Voigt 6, Tr)。"""
    volume = radial.volume
    component_stress = np.zeros(6)
    for component_index, component in enumerate(STRAIN_COMPONENTS):
        plus = strained_energy(
            g_cart, rho_g, structure_factor, radial, np.eye(3) + strain_tensor(component, FD_STEP)
        )
        minus = strained_energy(
            g_cart, rho_g, structure_factor, radial, np.eye(3) + strain_tensor(component, -FD_STEP)
        )
        component_stress[component_index] = (plus - minus) / (2.0 * FD_STEP * volume)
    plus = strained_energy(g_cart, rho_g, structure_factor, radial, np.eye(3) + FD_STEP * np.eye(3))
    minus = strained_energy(g_cart, rho_g, structure_factor, radial, np.eye(3) - FD_STEP * np.eye(3))
    trace = float((plus - minus) / (2.0 * FD_STEP * volume))
    return component_stress, trace


def cubic_cell():
    return 8.0 * np.eye(3)


def triclinic_cell():
    return np.array([[4.0, 0.0, 0.0], [0.6, 5.0, 0.0], [0.2, 0.4, 6.5]])


def large_cell():
    """单原子大胞：小 G 上库仑回加项显著，type3/库仑相对符号的钉死最灵敏。"""
    return 16.0 * np.eye(3)


def origin_positions(_cell):
    return np.zeros((1, 3))


def triclinic_positions(cell):
    fractional = np.array([[0.0, 0.0, 0.0], [0.173, 0.361, 0.529], [0.611, 0.107, 0.883]])
    return fractional @ cell


CASES = (
    {
        "name": "si_cubic_symmetric",
        "cell": cubic_cell,
        "cutoff": 6.0,
        "positions": origin_positions,
        "symmetric": True,
    },
    {
        "name": "si_triclinic_general",
        "cell": triclinic_cell,
        "cutoff": 4.0,
        "positions": triclinic_positions,
        "symmetric": False,
    },
    {
        "name": "si_large_cell_coulomb",
        "cell": large_cell,
        "cutoff": 3.0,
        "positions": origin_positions,
        "symmetric": True,
    },
)


def make_density(case, g_cart, symmetric, rng):
    ng = g_cart.shape[0]
    if symmetric:
        # 只依赖 |G| 的实密度 + 单原子 S≡1 ⇒ 立方球壳权重各向同性（非对角精确 0、对角相等）。
        g_squared = np.einsum("gi,gi->g", g_cart, g_cart)
        return 0.05 / (1.0 + g_squared) + 0j
    return 0.02 * (rng.normal(size=ng) + 1j * rng.normal(size=ng))


def format_complex(values):
    flat = np.asarray(values, dtype=np.complex128).ravel()
    return " ".join(f"{value.real:.17g} {value.imag:.17g}" for value in flat)


def format_double(values):
    return " ".join(f"{float(value):.17g}" for value in np.asarray(values, dtype=np.float64).ravel())


def write_case(case, radius, weights, local_radial, valence_charge):
    cell = np.asarray(case["cell"](), dtype=np.float64)
    positions = np.asarray(case["positions"](cell), dtype=np.float64)
    planewaves = enumerate_planewaves(cell, case["cutoff"])
    # 只取球内分量（g_cart 是完整 padded FFT 网格；球外必须丢弃，同 stress-01 的 sphere_index）。
    sphere_index = np.asarray(planewaves["sphere_index"], dtype=np.int64)
    g_cart = np.asarray(planewaves["g_cart"][sphere_index], dtype=np.float64)
    volume = float(planewaves["volume"])
    structure_factor = np.asarray(calc_structure_factor(g_cart, positions), dtype=np.complex128)
    rng = np.random.default_rng(SEED)
    rho_g = np.asarray(make_density(case, g_cart, case["symmetric"], rng), dtype=np.complex128)
    radial = RadialReference(radius, weights, local_radial, valence_charge, volume)

    local_energy = reference_energy(g_cart, rho_g, structure_factor, radial)
    analytic = analytic_stress(g_cart, rho_g, structure_factor, local_energy, radial)
    analytic_flipped = analytic_stress(
        g_cart, rho_g, structure_factor, local_energy, radial, flip_sign=True
    )
    fd_stress, trace_fd = finite_difference_stress(g_cart, rho_g, structure_factor, radial)

    lines = [
        "version 1",
        f"case {case['name']}",
        "reference python_stress_local_term_finite_difference",
        f"impose_cubic {int(case['symmetric'])}",
        f"ng {g_cart.shape[0]}",
        f"nmesh {radius.size}",
        f"volume {volume:.17g}",
        f"cutoff {case['cutoff']:.17g}",
        f"fd_step {FD_STEP:.17g}",
        f"valence_charge {valence_charge:.17g}",
        "grid_radius " + format_double(radius),
        "grid_weights " + format_double(weights),
        "local_radial " + format_double(local_radial),
        "g_cart " + str(g_cart.size) + " " + format_double(g_cart),
        "structure_factor " + str(2 * structure_factor.size) + " "
        + format_complex(structure_factor),
        "rho_g " + str(2 * rho_g.size) + " " + format_complex(rho_g),
        f"local_energy {local_energy:.17g}",
        "analytic_local 6 " + format_double(voigt(analytic)),
        "analytic_local_flipped 6 " + format_double(voigt(analytic_flipped)),
        "fd_local 6 " + format_double(fd_stress),
        f"trace_fd_local {trace_fd:.17g}",
    ]
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / f"{case['name']}.txt"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {path.relative_to(REPO_ROOT)}")
    difference = fd_stress - voigt(analytic)
    flipped_difference = fd_stress - voigt(analytic_flipped)
    print(f"  max|analytic-fd| = {np.max(np.abs(difference)):.3e}")
    print(f"  max|flipped -fd| = {np.max(np.abs(flipped_difference)):.3e}  (符号钉死证据)")


def main():
    radius, weights, local_radial, valence_charge = read_radial()
    for case in CASES:
        write_case(case, radius, weights, local_radial, valence_charge)
    return 0


if __name__ == "__main__":
    sys.exit(main())
