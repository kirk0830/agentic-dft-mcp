"""生成解析应力**Ewald 离子-离子项**（report ⑥，第四子卡）的 Python 有限差分 + 解析双基准。

被测实现：``include/abk/scf/stress.h`` 的 ``calc_stress_ewald``。

统一约定（σ = +(1/Ω)∂E/∂ε，拉伸正、Hartree、e2 = 1；与 stress-01/02/03 同一套）。
Ewald 能量取 :mod:`abk.scf.ewald` 的同一分解（本生成器逐项镜像它，并用它做交叉校验）：

    E_ewald  = ½·[Σ_R + Σ_G − Σ_{G=0} − Σ_self]
    Σ_G      = (4π/Ω)·Σ_{G≠0} |S_Z(G)|²·e^{−G²/4α}/G²,   S_Z(G) = Σ_a Z_a e^{iG·R_a}
    Σ_R      = Σ_pairs Z_aZ_b·erfc(√α r)/r
    Σ_{G=0}  = (4π/Ω)·Q²/(4α),   Q = Σ_a Z_a
    Σ_self   = 2√(α/π)·Σ_a Z_a²

应力解析式（本核组装的三部分）：

    σ^rec_ij  = −δ_ij·(E_rec/Ω) + (4π/Ω²)Σ_{G≠0}|S_Z|²e^{−G²/4α}(G²/4α+1)G_iG_j/G⁴
    σ^real_ij = −(1/2Ω)Σ_pairs Z_aZ_b r_i r_j[erfc(√α r)/r³ + 2√(α/π)e^{−αr²}/r²]
    σ^bg_ij   = +δ_ij·πQ²/(2αΩ²)

**report ⑥ 的两处待钉**：① 倒空间通量 report 写 ``4π/Ω``（少一次 1/Ω：E_rec 自带 1/Ω，
σ = (1/Ω)∂E/∂ε 再除一次，正确系数 4π/Ω²）；② 「G=0/本底 ∝ Q²/(αΩ²)」未给系数/Ω 幂/α 单位。
生成器同时算「rec 通量翻转」「real 通量翻转」「两者都翻转」「背景 Ω 幂写成 Ω¹」四种错解析值
写入数据；FD 用固定 G 集合 + 固定 pair 列表 + 固定分数坐标，只让
``G(ε) = (1+ε)^{-T}G``、``d(ε) = (1+ε)d``、``Ω(ε) = det(1+ε)Ω₀`` 仿射变形（ASE 半入口径）：

    ε_ij = ε_ji = strain/2,   σ_ij = [E(+strain) − E(−strain)] / (2·strain·Ω₀)

``E_rec``/``Σ_R``/``Σ_{G=0}``/``Σ_self`` 四个分项也写入数据，C++ 侧从输入 span 独立重建，
把「输入标量的口径（含/不含 G=0、1/2π 系数、α 单位）」钉死。

输出 ``tests/data/stress_ewald/<case>.txt``（全局数组；C++ 测试按 rank 切块，一份文件服务
P = 1/2/4）。用法（仓库根目录）：

    micromamba run -n abk-py python tools/gen_stress_ewald_golden.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from abk.scf.ewald import _RADIUS_FACTOR, _select_alpha, calc_ewald_energy  # noqa: E402

OUTPUT_DIR = REPO_ROOT / "tests" / "data" / "stress_ewald"

#: 与 C++ ``STRAIN_COMPONENTS`` 同序：xx/yy/zz/yz/xz/xy。
STRAIN_COMPONENTS = ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))

#: 差分步长（无量纲应变）。背景项 ∝ 1/det(1+ε) 的三阶曲率给 FD 的 O(h²) 误差 ≈ h²·σ_bg·Ω
#: （σ_bg 越大、胞越大越明显）；实测 max|analytic−fd|：h=1e-3 → 9.9e-8、
#: h=3e-4 → 8.9e-9、h=1e-4 → 9.9e-10（Q=12 的最大用例）。取 1e-4 给 1e-6 判据留 3 个量级余量
#: （舍入仍 ~1e-11）。实测表见 README。
FD_STEP = 1.0e-4
COULOMB_FACTOR = 4.0 * np.pi
#: numpy 无 erfc；用标准库逐元素（不引入 scipy，生成器零新依赖）。
erfc = np.vectorize(math.erfc, otypes=[np.float64])


def reciprocal_lattice(cell):
    """倒格基矢（行）：b = 2π·A^{-T}。"""
    return 2.0 * np.pi * np.linalg.inv(cell).T


def g_sphere(cell, cutoff):
    """与 ``abk.scf.ewald._calc_reciprocal_sum`` 同一 G 球（含 G = 0，供本核的掩码路径）。"""
    g_max = math.sqrt(2.0 * float(cutoff))
    half_width = np.ceil(g_max * np.linalg.norm(cell, axis=1) / (2.0 * np.pi)).astype(int)
    triples = np.stack(
        np.meshgrid(*[np.arange(-width, width + 1) for width in half_width], indexing="ij"),
        axis=-1,
    ).reshape(-1, 3)
    g_cart = triples @ reciprocal_lattice(cell)
    g_squared = np.einsum("gi,gi->g", g_cart, g_cart)
    inside = g_squared <= (g_max * (1.0 + 1e-12)) ** 2
    return g_cart[inside], g_squared[inside]


def charge_structure_factor(g_cart, positions, charges):
    """S_Z(G) = Σ_a Z_a e^{iG·R_a}（电荷权重；与 Python ``_calc_reciprocal_sum`` 同相因子）。"""
    return np.exp(1j * (g_cart @ positions.T)) @ charges


def pair_list(cell, positions, charges, alpha):
    """镜像 ``abk.scf.ewald._calc_real_sum``：固定分数壳层 rmax = 4/√α 内的周期镜像 pair。"""
    reciprocal = reciprocal_lattice(cell)
    r_max = _RADIUS_FACTOR / math.sqrt(alpha)
    width = np.ceil(r_max * np.linalg.norm(reciprocal, axis=1) / (2.0 * np.pi)).astype(int)
    charge_pairs = np.outer(charges, charges)
    vectors, distances, products = [], [], []
    for n1 in range(-width[0], width[0] + 1):
        for n2 in range(-width[1], width[1] + 1):
            for n3 in range(-width[2], width[2] + 1):
                translation = n1 * cell[0] + n2 * cell[1] + n3 * cell[2]
                delta = translation + positions[:, None, :] - positions[None, :, :]
                distance = np.linalg.norm(delta, axis=-1)
                keep = (distance <= r_max) & (distance > 1e-12)
                if not np.any(keep):
                    continue
                vectors.append(delta[keep])
                distances.append(distance[keep])
                products.append(charge_pairs[keep])
    if not vectors:
        return np.zeros((0, 3)), np.zeros(0), np.zeros(0)
    return np.concatenate(vectors), np.concatenate(distances), np.concatenate(products)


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


class EwaldReference:
    """固定 G 集合 / pair 列表 / α 的 Ewald 分项——解析与 FD **同一份**输入。"""

    def __init__(self, g_cart, g_squared, s_ion, alpha, volume, charges, pairs):
        self.g_cart = g_cart
        self.g_squared = g_squared
        self.s_ion = s_ion
        self.alpha = alpha
        self.volume = volume
        self.charges = np.asarray(charges, dtype=np.float64)
        self.total_charge = float(self.charges.sum())
        self.pair_vectors, self.pair_distances, self.pair_products = pairs

    def reciprocal_energy(self):
        """E_rec = (2π/Ω)Σ_{G≠0}|S_Z|²e^{−G²/4α}/G²（Hartree）。"""
        nonzero = self.g_squared > 0.0
        damping = np.exp(-0.25 * self.g_squared[nonzero] / self.alpha) / self.g_squared[nonzero]
        return float(2.0 * np.pi / self.volume *
                     np.sum(np.abs(self.s_ion[nonzero]) ** 2 * damping))

    def real_energy(self):
        """½Σ_R = ½Σ_pairs Z_aZ_b erfc(√α r)/r（Hartree）。"""
        screened = erfc(math.sqrt(self.alpha) * self.pair_distances) / self.pair_distances
        return float(0.5 * np.sum(self.pair_products * screened))

    def background_energy(self):
        """−½Σ_{G=0} = −½(4π/Ω)Q²/(4α)（Hartree）。"""
        return float(-0.5 * COULOMB_FACTOR / self.volume * self.total_charge**2 /
                     (4.0 * self.alpha))

    def self_energy(self):
        """−½Σ_self = −√(α/π)Σ_a Z_a²（Hartree；应变无关）。"""
        return float(-math.sqrt(self.alpha / np.pi) * self.charge_squares())

    def energy(self, factor=None):
        """E_ewald(ε)（固定 G 集合/pair 列表/α；factor = 1+ε，None 为参考胞）。"""
        determinant = 1.0
        g_cart = self.g_cart
        pair_vectors = self.pair_vectors
        if factor is not None:
            determinant = float(np.linalg.det(factor))
            g_cart = g_cart @ np.linalg.inv(factor).T
            pair_vectors = pair_vectors @ factor.T
        g_squared = np.einsum("gi,gi->g", g_cart, g_cart)
        nonzero = g_squared > 0.0
        reciprocal = COULOMB_FACTOR / (self.volume * determinant) * np.sum(
            np.abs(self.s_ion[nonzero]) ** 2 * np.exp(-0.25 * g_squared[nonzero] / self.alpha) /
            g_squared[nonzero])
        distance = np.linalg.norm(pair_vectors, axis=1)
        real = np.sum(self.pair_products *
                      erfc(math.sqrt(self.alpha) * distance) / distance)
        background = (COULOMB_FACTOR / (self.volume * determinant) * self.total_charge**2 /
                      (4.0 * self.alpha))
        return float(0.5 * (real + reciprocal - background - self.self_energy_total()))

    def charge_squares(self):
        """Σ_a Z_a²（自能项的唯一几何无关输入）。"""
        return float(np.sum(self.charges**2))

    def self_energy_total(self):
        """Σ_self = 2√(α/π)Σ_a Z_a²（正量；能量式中被减掉）。"""
        return 2.0 * math.sqrt(self.alpha / np.pi) * self.charge_squares()

    def stress(self, flip_rec=False, flip_real=False, background_power=2):
        """解析应力 3×3（错项只作钉死证据）。"""
        nonzero = self.g_squared > 0.0
        weights = np.zeros(self.g_squared.size)
        weights[nonzero] = (COULOMB_FACTOR / self.volume**2 * np.abs(self.s_ion[nonzero]) ** 2 *
                            np.exp(-0.25 * self.g_squared[nonzero] / self.alpha) *
                            (0.25 * self.g_squared[nonzero] / self.alpha + 1.0) /
                            self.g_squared[nonzero] ** 2)
        if flip_rec:
            weights = -weights
        matrix = np.einsum("g,gi,gj->ij", weights, self.g_cart, self.g_cart)
        matrix -= np.eye(3) * self.reciprocal_energy() / self.volume

        inverse = 1.0 / self.pair_distances
        kernel = (erfc(math.sqrt(self.alpha) * self.pair_distances) * inverse**3 +
                  2.0 * math.sqrt(self.alpha / np.pi) *
                  np.exp(-self.alpha * self.pair_distances**2) * inverse**2)
        pair_weights = -0.5 / self.volume * self.pair_products * kernel
        if flip_real:
            pair_weights = -pair_weights
        matrix += np.einsum("p,pi,pj->ij", pair_weights, self.pair_vectors, self.pair_vectors)

        matrix += np.eye(3) * np.pi * self.total_charge**2 / (
            2.0 * self.alpha * self.volume**background_power)
        return matrix


def finite_difference_stress(reference):
    """六分量中心差分 + 体变迹 FD。返回 (Voigt 6, Tr)。"""
    volume = reference.volume
    component_stress = np.zeros(6)
    for component_index, component in enumerate(STRAIN_COMPONENTS):
        plus = reference.energy(np.eye(3) + strain_tensor(component, FD_STEP))
        minus = reference.energy(np.eye(3) - strain_tensor(component, FD_STEP))
        component_stress[component_index] = (plus - minus) / (2.0 * FD_STEP * volume)
    plus = reference.energy(np.eye(3) + FD_STEP * np.eye(3))
    minus = reference.energy(np.eye(3) - FD_STEP * np.eye(3))
    trace = float((plus - minus) / (2.0 * FD_STEP * volume))
    return component_stress, trace


def cubic_cell():
    return 8.0 * np.eye(3)


def triclinic_cell():
    return np.array([[4.0, 0.0, 0.0], [0.6, 5.0, 0.0], [0.2, 0.4, 6.5]])


def compact_cell():
    return np.array([[3.2, 0.0, 0.0], [0.4, 3.8, 0.0], [0.1, 0.3, 4.1]])


def neutral_cell():
    return 6.0 * np.eye(3)


def origin_positions(cell, _charges):
    return np.zeros((1, 3)) @ cell


def triclinic_positions(cell, _charges):
    fractional = np.array([[0.0, 0.0, 0.0], [0.173, 0.361, 0.529], [0.611, 0.107, 0.883]])
    return fractional @ cell


def compact_positions(cell, _charges):
    fractional = np.array([[0.05, 0.1, 0.15], [0.55, 0.45, 0.6]])
    return fractional @ cell


def neutral_positions(cell, _charges):
    fractional = np.array([[0.1, 0.2, 0.3], [0.6, 0.55, 0.5]])
    return fractional @ cell


CASES = (
    {
        "name": "cubic_symmetric",
        "cell": cubic_cell,
        "charges": (4.0,),
        "positions": origin_positions,
        "cutoff": 8.0,
        "alpha": None,  # 生产路径：abk.scf.ewald._select_alpha
        "symmetric": True,
    },
    {
        "name": "triclinic_general",
        "cell": triclinic_cell,
        "charges": (4.0, 3.0, 5.0),
        "positions": triclinic_positions,
        "cutoff": 10.0,
        "alpha": None,
        "symmetric": False,
    },
    {
        "name": "compact_triclinic",
        "cell": compact_cell,
        "charges": (2.0, 1.0),
        "positions": compact_positions,
        "cutoff": 6.0,
        "alpha": 0.3,  # 显式 α：把实空间壳层推到 erfc(√α r) 可分辨
        "symmetric": False,
    },
    {
        "name": "neutral_two_sites",
        "cell": neutral_cell,
        "charges": (2.0, -2.0),
        "positions": neutral_positions,
        "cutoff": 6.0,
        "alpha": 0.3,  # Q = 0 ⇒ 背景项精确为 0；实空间仍非空
        "symmetric": False,
    },
)


def format_complex(values):
    flat = np.asarray(values, dtype=np.complex128).ravel()
    return " ".join(f"{value.real:.17g} {value.imag:.17g}" for value in flat)


def format_double(values):
    return " ".join(f"{float(value):.17g}" for value in np.asarray(values, dtype=np.float64).ravel())


def build_case(case):
    cell = np.asarray(case["cell"](), dtype=np.float64)
    charges = np.asarray(case["charges"], dtype=np.float64)
    positions = np.asarray(case["positions"](cell, charges), dtype=np.float64)
    volume = float(abs(np.linalg.det(cell)))
    g_cart, g_squared = g_sphere(cell, case["cutoff"])
    s_ion = np.asarray(charge_structure_factor(g_cart, positions, charges), dtype=np.complex128)
    g_max = math.sqrt(2.0 * float(case["cutoff"]))
    alpha = case["alpha"]
    if alpha is None:
        alpha = _select_alpha(float(charges.sum()), g_max)
    pairs = pair_list(cell, positions, charges, alpha)
    reference = EwaldReference(g_cart, g_squared, s_ion, alpha, volume, charges, pairs)

    # 交叉校验：逐项镜像的能量必须等于 Python ewald 参考的能量（同一 α / 同一截断）。
    python_energy = calc_ewald_energy(cell, positions, charges, case["cutoff"], alpha=alpha)
    mirror_energy = reference.energy()
    assert abs(mirror_energy - python_energy) < 1e-11 * max(1.0, abs(python_energy)), (
        f"{case['name']}: 镜像能量 {mirror_energy} != abk.scf.ewald {python_energy}"
    )
    return reference, alpha, python_energy


def write_case(case):
    reference, alpha, python_energy = build_case(case)
    analytic = reference.stress()
    variants = {
        "rec_flipped": reference.stress(flip_rec=True),
        "real_flipped": reference.stress(flip_real=True),
        "flux_flipped": reference.stress(flip_rec=True, flip_real=True),
        "background_power_wrong": reference.stress(background_power=1),
    }
    fd_stress, trace_fd = finite_difference_stress(reference)

    lines = [
        "version 1",
        f"case {case['name']}",
        "reference python_stress_ewald_term_finite_difference",
        f"impose_cubic {int(case['symmetric'])}",
        f"ng {reference.g_cart.shape[0]}",
        f"npairs {reference.pair_vectors.shape[0]}",
        f"volume {reference.volume:.17g}",
        f"cutoff {float(case['cutoff']):.17g}",
        f"alpha {alpha:.17g}",
        f"fd_step {FD_STEP:.17g}",
        f"total_charge {reference.total_charge:.17g}",
        f"charge_squares {float(np.sum(reference.charges**2)):.17g}",
        f"ewald_reciprocal_energy {reference.reciprocal_energy():.17g}",
        f"ewald_real_energy {reference.real_energy():.17g}",
        f"ewald_background_energy {reference.background_energy():.17g}",
        f"ewald_self_energy {reference.self_energy():.17g}",
        f"ewald_energy {python_energy:.17g}",
        "g_cart " + str(reference.g_cart.size) + " " + format_double(reference.g_cart),
        "g_squared " + str(reference.g_squared.size) + " " + format_double(reference.g_squared),
        "charge_structure_factor " + str(2 * reference.s_ion.size) + " "
        + format_complex(reference.s_ion),
        "pair_vectors " + str(reference.pair_vectors.size) + " "
        + format_double(reference.pair_vectors),
        "pair_distances " + str(reference.pair_distances.size) + " "
        + format_double(reference.pair_distances),
        "pair_charge_products " + str(reference.pair_products.size) + " "
        + format_double(reference.pair_products),
        "analytic_ewald 6 " + format_double(voigt(analytic)),
        "analytic_ewald_rec_flipped 6 " + format_double(voigt(variants["rec_flipped"])),
        "analytic_ewald_real_flipped 6 " + format_double(voigt(variants["real_flipped"])),
        "analytic_ewald_flux_flipped 6 " + format_double(voigt(variants["flux_flipped"])),
        "analytic_ewald_background_power_wrong 6 "
        + format_double(voigt(variants["background_power_wrong"])),
        "fd_ewald 6 " + format_double(fd_stress),
        f"trace_fd_ewald {trace_fd:.17g}",
    ]
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / f"{case['name']}.txt"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {path.relative_to(REPO_ROOT)}  (ng={reference.g_cart.shape[0]}, "
          f"npairs={reference.pair_vectors.shape[0]}, alpha={alpha:.4g}, Q={reference.total_charge})")
    print(f"  max|analytic-fd|              = {np.max(np.abs(fd_stress - voigt(analytic))):.3e}")
    for key, value in variants.items():
        print(f"  max|{key:24s}-analytic| = "
              f"{np.max(np.abs(voigt(value) - voigt(analytic))):.3e}"
              f"   max|{key:24s}-fd| = {np.max(np.abs(voigt(value) - fd_stress)):.3e}")


def main():
    for case in CASES:
        write_case(case)
    return 0


if __name__ == "__main__":
    sys.exit(main())
