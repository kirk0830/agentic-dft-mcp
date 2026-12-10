"""生成解析应力**NLCC 芯密度项**（report ⑦，第三子卡）的 Python 有限差分 + 解析双基准。

被测实现：``include/adm/scf/stress.h`` 的 ``calc_stress_nlcc``、
``calc_rho_core_transform``（type1）与 ``calc_rho_core_derivative``（type0）。

统一约定（σ = +(1/Ω)∂E/∂ε，拉伸正、Hartree、e2 = 1；与 stress-01/02 同一套）：

    E_cc(ε)   = (4π/det(1+ε))·Σ_G Re[V_xc*(G)·S(G)]·R(|G(ε)|)
    R(q)      = Σ_k r_k²·ρ_c(r_k)·rab_k·j₀(q·r_k)
    G(ε)      = (1+ε)^{-T}G,   ρ_c 经 |G(ε)|   （固定参考 G 集合不重枚举）
    σ^cc_ij   = −δ_ij·(E_cc/Ω) − Σ_{G≠0} Re[V_xc*·S·dρ_c/dG]·G_iG_j/|G|
    dρ_c/dG   = −(4π/Ω)·Σ_k r_k³·ρ_c(r_k)·rab_k·j₁(|G|·r_k)
              = (4π/Ω)·Σ_k r_k·ρ_c·[r_k cos(Gr_k)/G − sin(Gr_k)/G²]·rab_k

**符号钉死**（report ⑦ 通量符号与本地约定可能相反，不照抄）：生成器同时算「翻转通量符号」
（= report 的 +Σ 形式）的解析应力写入数据，并打印两者与独立前向 FD 的差距。FD 定义与
``tools/gen_stress_golden.py`` 一致（ASE 半入口径）：

    ε_ij = ε_ji = strain/2,   σ_ij = [E(+strain) − E(−strain)] / (2·strain·Ω₀)

UPF 径向数据：``tests/data/Si.pz-n-nc.UPF`` 的 ``mesh.r``/``mesh.rab``/``nlcc``。PP_NLCC 是
**体密度** ρ_c(r)（Bohr⁻³，不含 4πr²，docs/design/upf-parser.md §9），故 R 的被积函数是
r²ρ_c·rab，type1 的 4π 前缀就是把它还原成 4πr²ρ_c。

输出 ``tests/data/stress_nlcc/<case>.txt``（全局数组；C++ 测试按 rank 切块，一份文件服务
P = 1/2/4）。用法（仓库根目录）：

    micromamba run -n abk-py python tools/gen_stress_nlcc_golden.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from adm.io import read_upf  # noqa: E402
from adm.scf.planewave import enumerate_planewaves  # noqa: E402
from adm.scf.potential import calc_structure_factor  # noqa: E402

OUTPUT_DIR = REPO_ROOT / "tests" / "data" / "stress_nlcc"
UPF_PATH = REPO_ROOT / "tests" / "data" / "Si.pz-n-nc.UPF"

#: 与 C++ ``STRAIN_COMPONENTS`` / Python STRAIN_COMPONENTS 同序：xx/yy/zz/yz/xz/xy。
STRAIN_COMPONENTS = ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))
SEED = 20261206
FD_STEP = 1e-3
COULOMB_FACTOR = 4.0 * np.pi


def j0(values):
    """球 Bessel j₀(x) = sin x / x（x = 0 取 1）。"""
    return np.sinc(np.asarray(values, dtype=np.float64) / np.pi)


def j1(values):
    """球 Bessel j₁：x ≥ 1 用闭式，x < 1 用收敛幂级数（与 C++ 稳定分支一致到舍入）。"""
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
    """(nq, nmesh) 的 j_l(q·r) 求值（生成器可物化；C++ 热路径禁止）。"""
    return (j1 if order == 1 else j0)(np.outer(q_norm, radius))


def read_core_radial():
    """UPF 的 ρ_c(r)（体密度 Bohr⁻³）、径向网格 r/rab（Bohr）。"""
    pseudopotential = read_upf(UPF_PATH)
    if pseudopotential["nlcc"] is None:
        raise ValueError(f"{UPF_PATH} 缺少 PP_NLCC 段")
    radius = np.asarray(pseudopotential["mesh"]["r"], dtype=np.float64)
    weights = np.asarray(pseudopotential["mesh"]["rab"], dtype=np.float64)
    core_radial = np.asarray(pseudopotential["nlcc"], dtype=np.float64)
    return radius, weights, core_radial


class CoreReference:
    """固定径向网格上的 R(q)、type1、type0——解析与 FD **同一份**径向数据。"""

    def __init__(self, radius, weights, core_radial, volume):
        self.radius = radius
        self.volume = volume
        self.integrand_zero = radius * radius * core_radial * weights
        self.integrand_one = radius * radius * radius * core_radial * weights

    def radial(self, q_norm):
        return self.integrand_zero @ outer_bessel(0, q_norm, self.radius).T

    def transform(self, g_squared):
        """type1：ρ_c(G) = (4π/Ω)·Σ r²ρ_c·rab·j₀(|G|r)（G=0 亦有限）。"""
        return COULOMB_FACTOR / self.volume * self.radial(np.sqrt(g_squared))

    def derivative(self, g_squared):
        """type0：dρ_c/dG = −(4π/Ω)·Σ r³ρ_c·rab·j₁(|G|r)；G=0 为 0。"""
        squared = np.asarray(g_squared, dtype=np.float64)
        derivative = np.zeros_like(squared)
        nonzero = squared > 0.0
        radial = self.integrand_one @ outer_bessel(1, np.sqrt(squared[nonzero]), self.radius).T
        derivative[nonzero] = -COULOMB_FACTOR / self.volume * radial
        return derivative

    def energy(self, g_cart, vxc_g, structure_factor, factor=None):
        """E_cc(ε) = (4π/det)·Σ Re[V*S]·R(|G(ε)|)；factor=None 表示参考胞。"""
        vectors = np.asarray(g_cart, dtype=np.float64)
        determinant = 1.0
        if factor is not None:
            vectors = vectors @ np.linalg.inv(factor).T
            determinant = float(np.linalg.det(factor))
        squared = np.einsum("gi,gi->g", vectors, vectors)
        overlap = np.real(np.conj(vxc_g) * structure_factor)
        return float(COULOMB_FACTOR * np.sum(overlap * self.radial(np.sqrt(squared))) / determinant)


def strain_tensor(component, strain):
    """对称应变张量（ASE 半入口径：i≠j 每边 strain/2）。"""
    rows, columns = component
    tensor = np.zeros((3, 3))
    if rows == columns:
        tensor[rows, columns] = strain
    else:
        tensor[rows, columns] = tensor[columns, rows] = 0.5 * strain
    return tensor


def voigt(matrix):
    return np.array([matrix[i, j] for i, j in STRAIN_COMPONENTS])


def analytic_stress(g_cart, vxc_g, structure_factor, nlcc_energy, core, flip_sign=False):
    """σ^cc = −δ·E_cc/Ω − Σ Re[V*S·dρ_c/dG]·G_iG_j/|G|；翻转只作钉死证据。"""
    squared = np.einsum("gi,gi->g", g_cart, g_cart)
    q_norm = np.sqrt(squared)
    derivative = core.derivative(squared)
    nonzero = squared > 0.0
    weights = np.zeros(squared.size)
    weights[nonzero] = -np.real(np.conj(vxc_g[nonzero]) * structure_factor[nonzero] *
                                derivative[nonzero]) / q_norm[nonzero]
    if flip_sign:
        weights = -weights
    coupling = np.einsum("g,gi,gj->ij", weights, g_cart, g_cart)
    return coupling - np.eye(3) * nlcc_energy / core.volume


def finite_difference_stress(g_cart, vxc_g, structure_factor, core):
    """六分量中心差分 + 体变迹 FD。返回 (Voigt 6, Tr)。"""
    volume = core.volume
    component_stress = np.zeros(6)
    for component_index, component in enumerate(STRAIN_COMPONENTS):
        plus = core.energy(g_cart, vxc_g, structure_factor,
                           np.eye(3) + strain_tensor(component, FD_STEP))
        minus = core.energy(g_cart, vxc_g, structure_factor,
                            np.eye(3) - strain_tensor(component, FD_STEP))
        component_stress[component_index] = (plus - minus) / (2.0 * FD_STEP * volume)
    plus = core.energy(g_cart, vxc_g, structure_factor, np.eye(3) + FD_STEP * np.eye(3))
    minus = core.energy(g_cart, vxc_g, structure_factor, np.eye(3) - FD_STEP * np.eye(3))
    trace = float((plus - minus) / (2.0 * FD_STEP * volume))
    return component_stress, trace


def cubic_cell():
    return 8.0 * np.eye(3)


def triclinic_cell():
    return np.array([[4.0, 0.0, 0.0], [0.6, 5.0, 0.0], [0.2, 0.4, 6.5]])


def large_cell():
    """单原子大胞：小 G 上 type0 权重最大，通量符号最灵敏。"""
    return 16.0 * np.eye(3)


def origin_positions(_cell):
    return np.zeros((1, 3))


def triclinic_positions(cell):
    fractional = np.array([[0.0, 0.0, 0.0], [0.173, 0.361, 0.529], [0.611, 0.107, 0.883]])
    return fractional @ cell


def isotropic_vxc(g_cart, amplitude):
    """V_xc(G) = amplitude/(1+|G|²)（实数、各向同性）⇒ 立方球壳权重各向同性。"""
    squared = np.einsum("gi,gi->g", g_cart, g_cart)
    return (amplitude / (1.0 + squared)).astype(np.complex128)


def random_vxc(ng, amplitude, rng):
    return amplitude * (rng.normal(size=ng) + 1j * rng.normal(size=ng))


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
        "name": "si_large_cell_isotropic",
        "cell": large_cell,
        "cutoff": 3.0,
        "positions": origin_positions,
        "symmetric": True,
    },
)


def format_complex(values):
    flat = np.asarray(values, dtype=np.complex128).ravel()
    return " ".join(f"{value.real:.17g} {value.imag:.17g}" for value in flat)


def format_double(values):
    return " ".join(f"{float(value):.17g}" for value in np.asarray(values, dtype=np.float64).ravel())


def write_case(case, radius, weights, core_radial):
    cell = np.asarray(case["cell"](), dtype=np.float64)
    positions = np.asarray(case["positions"](cell), dtype=np.float64)
    planewaves = enumerate_planewaves(cell, case["cutoff"])
    sphere_index = np.asarray(planewaves["sphere_index"], dtype=np.int64)
    g_cart = np.asarray(planewaves["g_cart"][sphere_index], dtype=np.float64)
    volume = float(planewaves["volume"])
    structure_factor = np.asarray(calc_structure_factor(g_cart, positions), dtype=np.complex128)
    rng = np.random.default_rng(SEED)
    if case["symmetric"]:
        vxc_g = isotropic_vxc(g_cart, 1.0)
    else:
        vxc_g = random_vxc(g_cart.shape[0], 0.2, rng)
    core = CoreReference(radius, weights, core_radial, volume)

    g_squared = np.einsum("gi,gi->g", g_cart, g_cart)
    nlcc_energy = core.energy(g_cart, vxc_g, structure_factor)
    analytic = analytic_stress(g_cart, vxc_g, structure_factor, nlcc_energy, core)
    analytic_flipped = analytic_stress(g_cart, vxc_g, structure_factor, nlcc_energy, core,
                                       flip_sign=True)
    fd_stress, trace_fd = finite_difference_stress(g_cart, vxc_g, structure_factor, core)

    lines = [
        "version 1",
        f"case {case['name']}",
        "reference python_stress_nlcc_term_finite_difference",
        f"impose_cubic {int(case['symmetric'])}",
        f"ng {g_cart.shape[0]}",
        f"nmesh {radius.size}",
        f"volume {volume:.17g}",
        f"cutoff {case['cutoff']:.17g}",
        f"fd_step {FD_STEP:.17g}",
        "grid_radius " + format_double(radius),
        "grid_weights " + format_double(weights),
        "core_radial " + format_double(core_radial),
        "g_cart " + str(g_cart.size) + " " + format_double(g_cart),
        "structure_factor " + str(2 * structure_factor.size) + " "
        + format_complex(structure_factor),
        "vxc_g " + str(2 * vxc_g.size) + " " + format_complex(vxc_g),
        "core_transform " + str(core.transform(g_squared).size) + " "
        + format_double(core.transform(g_squared)),
        "core_derivative " + str(core.derivative(g_squared).size) + " "
        + format_double(core.derivative(g_squared)),
        f"nlcc_energy {nlcc_energy:.17g}",
        "analytic_nlcc 6 " + format_double(voigt(analytic)),
        "analytic_nlcc_flipped 6 " + format_double(voigt(analytic_flipped)),
        "fd_nlcc 6 " + format_double(fd_stress),
        f"trace_fd_nlcc {trace_fd:.17g}",
    ]
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / f"{case['name']}.txt"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {path.relative_to(REPO_ROOT)}")
    difference = fd_stress - voigt(analytic)
    flipped_difference = fd_stress - voigt(analytic_flipped)
    print(f"  max|analytic-fd| = {np.max(np.abs(difference)):.3e}")
    print(f"  max|flipped -fd| = {np.max(np.abs(flipped_difference)):.3e}  (通量符号钉死证据)")


def main():
    radius, weights, core_radial = read_core_radial()
    for case in CASES:
        write_case(case, radius, weights, core_radial)
    return 0


if __name__ == "__main__":
    sys.exit(main())
