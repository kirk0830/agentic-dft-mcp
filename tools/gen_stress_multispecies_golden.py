"""生成解析应力**多物种**三项（局域 ④ / NLCC ⑦ / KB 非局域 ⑤）的 Python 有限差分 + 解析双基准。

被测实现：``python/adm/scf/stress_multispecies.py``（逐物种调分项核 + 累加）与它在
``python/adm/scf/stress_analytic.py`` 里调用的三个分项核（``calc_stress_local_analytic`` /
``calc_stress_nlcc_analytic`` / ``calc_stress_nonlocal_analytic``）。

**为什么要这份数据**：单物种 golden（``tests/data/stress_local`` / ``stress_nlcc`` /
``stress_nonlocal``）已把三个核的公式钉死，但"多物种 = 逐物种调同一批核再累加"这个驱动层命题
（ADR-0033 决策3）需要独立钉死，否则三类典型错法只有/连 SCF 闭环（1e-3 容差）才可能暴露：

1. **局域项用了总结构因子** ``S_tot = Σ_κ S_κ``（每个物种都乘同一个 S）⇒ 异物种相位串进同一
   径向表，物理上等于把异核当同核（``analytic_local_total_structure_factor``）；
2. **局域项对角拿总 E_loc 传单物种核** ⇒ ``−δ·E_loc/Ω`` 被放大 ``nspecies`` 倍
   （BL-stress-multispecies 调研风险 2 的 G=0 对角陷阱，``analytic_local_diagonal_nspecies``）；
3. **KB 项把全部原子位置喂给每个物种的 betas**（= 物种循环但原子不分子集）⇒ 异物种原子在
   ``P_κ`` 里重复计数、``becp`` 列序与该物种 ``C_κ`` 对不上（``analytic_nonlocal_all_atoms``）；
   只算第一个物种（漏项）由 ``analytic_nonlocal_first_species_only`` 钉住。

生成器把上三条错值各算一份写进数据，并用**独立前向有限差分**（同一份输入、固定参考 G 集合）
证明它们与正确解析值的差别远大于判据——这就是永久 TrapPinning 证据。

统一约定（``σ = +(1/Ω)∂E/∂ε``、拉伸正、Hartree、``e² = 1``；与 stress-01..07 同一套）。固定参考
胞的 {G 集合, ρ(G), V_xc(G), ψ_nk, f_nk, 逐物种径向表} 只做仿射变形
``G(ε) = (1+ε)^{-T}G``、``Ω(ε) = det(1+ε)·Ω₀``、``R_a(ε) = (1+ε)R_a``，三个能量分项逐物种求和：

    E_loc(ε) = (4π/det)·Σ_κ Σ_G Re[ρ*(G)·S_κ(G)]·F_κ(|G(ε)|²)
    E_cc(ε)  = (4π/det)·Σ_κ Σ_G Re[V_xc*(G)·S_κ(G)]·R_κ(|G(ε)|)      （仅 κ 有芯密度时）
    E_nl(ε)  = (1/(Ω₀·det))·Σ_κ Σ_n f_nk·becp_κ†·C_κ·becp_κ

``S_κ(G) = Σ_{a∈κ} e^{-iG·R_a}`` 是**该物种原子子集的单位权重**结构因子；``F_κ`` /
``dṽ_κ/dG²`` / ``R_κ`` / ``dρ_c,κ/dG`` 与该物种自己的 ``α_Z,κ``（G = 0 有限分量）逐字对应单物种
golden 的式子。逐项解析式：

    σ_loc,κ = −δ·E_loc,κ/Ω − 2·Σ_G (dṽ_κ/dG²)·Re[ρ*·S_κ]·G_iG_j
    σ_cc,κ  = −δ·E_cc,κ/Ω  − Σ_{G≠0} Re[V_xc*·S_κ·dρ_c,κ/dG]·G_iG_j/|G|
    σ_nl,κ  = −δ·E_nl,κ/Ω²  + (2/Ω²)·Σ_n f_nk·Re[conj(dbecp_κ)†·C_κ·becp_κ]

UPF 径向数据（``tests/data/`` 既有文件，全部 NC/LDA）：

- ``H.LDA.UPF``：``z = 1``、**无 PP_NLCC**（⇒ 多物种 NLCC 项必须跳过该物种）、``l = [0, 0, 1]``；
- ``C.LDA.UPF``：``z = 4``、有 PP_NLCC、``l = [0, 0, 1, 1]``；
- ``Si.pz-n-nc.UPF``：``z = 4``、有 PP_NLCC、``l = [0, 1]``。

FD 约定与 ``tools/gen_stress_golden.py`` 一致（ASE 半入口径）：``ε_ij = ε_ji = strain/2``，
``σ_ij = [E(+strain) − E(−strain)] / (2·strain·Ω₀)``。

输出 ``tests/data/stress_multispecies/<case>.txt``。用法（仓库根目录）：

    micromamba run -n abk-py python tools/gen_stress_multispecies_golden.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from adm.io import read_upf  # noqa: E402
from adm.scf.hamiltonian_gpu import calc_kb_factorization  # noqa: E402
from adm.scf.planewave import enumerate_planewaves, enumerate_planewaves_at_k  # noqa: E402
from adm.scf.potential import calc_structure_factor  # noqa: E402

OUTPUT_DIR = REPO_ROOT / "tests" / "data" / "stress_multispecies"
DATA_DIR = REPO_ROOT / "tests" / "data"
H_UPF_PATH = DATA_DIR / "H.LDA.UPF"
C_UPF_PATH = DATA_DIR / "C.LDA.UPF"
SI_UPF_PATH = DATA_DIR / "Si.pz-n-nc.UPF"

#: 与 C++ ``STRAIN_COMPONENTS`` / Python STRAIN_COMPONENTS 同序：xx/yy/zz/yz/xz/xy。
STRAIN_COMPONENTS = ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))
SEED = 20261210
FD_STEP = 1e-3
COULOMB_FACTOR = 4.0 * np.pi
HARMONIC_PREFACTOR = math.sqrt(3.0 / (4.0 * math.pi))
MAGNETIC_COMPONENT = {-1: 1, 0: 2, 1: 0}


# --------------------------------------------------------------------------------- 球 Bessel
def j0(values):
    """球 Bessel ``j₀(x) = sin x / x``（``x = 0`` 取 1）。"""
    return np.sinc(np.asarray(values, dtype=np.float64) / np.pi)


def j1(values):
    """球 Bessel ``j₁``：``x ≥ 1`` 用闭式，``x < 1`` 用**全正收敛级数**（稳定分支，无 1/x 相消）。"""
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


def j1_prime(values):
    """``j₁'(x) = j₀(x) − 2·j₁(x)/x``（``x = 0`` 的极限 1/3）。"""
    argument = np.asarray(values, dtype=np.float64)
    result = np.empty_like(argument)
    zero = argument == 0.0
    result[zero] = 1.0 / 3.0
    x = argument[~zero]
    result[~zero] = j0(x) - 2.0 * j1(x) / x
    return result


def outer_bessel(order, q_norm, radius):
    """``(nq, nmesh)`` 的 ``j_l(q·r)`` 求值（生成器可物化；生产热路径不物化）。"""
    return (j1 if order == 1 else j0)(np.outer(q_norm, radius))


def erf_grid(values):
    """``erf`` 逐点：标准库 ``math.erf`` 向量化（不引入 scipy，与参考实现同法）。"""
    data = np.asarray(values, dtype=np.float64)
    return np.fromiter(
        (math.erf(value) for value in data.ravel()), dtype=np.float64, count=data.size
    ).reshape(data.shape)


# ---------------------------------------------------------------------------------- 逐物种表
class SpeciesReference:
    """单个物种的径向参考：局域 ``F_κ``/``dṽ_κ/dG²``、芯 ``R_κ``/``dρ_c,κ/dG``、KB 投影子。"""

    def __init__(self, upf_path, volume):
        pseudopotential = read_upf(upf_path)
        self.symbol = str(pseudopotential["header"]["element"])
        self.volume = float(volume)
        self.radius = np.asarray(pseudopotential["mesh"]["r"], dtype=np.float64)
        self.weights = np.asarray(pseudopotential["mesh"]["rab"], dtype=np.float64)
        self.local_radial = np.asarray(pseudopotential["local"], dtype=np.float64)
        self.valence_charge = float(pseudopotential["header"]["z_valence"])
        nonlocal_data = pseudopotential["nonlocal"]
        self.beta_radial = np.stack(
            [np.asarray(entry["radial"], dtype=np.float64) for entry in nonlocal_data["beta"]]
        )
        self.angular_momenta = np.array(
            [int(entry["angular_momentum"]) for entry in nonlocal_data["beta"]], dtype=np.int64
        )
        self.coupling = np.asarray(nonlocal_data["dij"], dtype=np.float64)
        self.core_radial = (
            None
            if pseudopotential["nlcc"] is None
            else np.asarray(pseudopotential["nlcc"], dtype=np.float64)
        )
        short_range = self.radius * self.local_radial + self.valence_charge * erf_grid(self.radius)
        self.integrand = short_range * self.radius * self.weights
        self.derivative_integrand = short_range * self.radius * self.radius * self.weights
        #: ``G = 0`` 的有限分量（**不含 erf**，与 ``calc_vloc`` 逐字一致）。
        self.alpha_zero = float(
            np.sum(self.radius * (self.radius * self.local_radial + self.valence_charge)
                   * self.weights)
        )
        if self.core_radial is not None:
            self.core_integrand_zero = self.radius * self.radius * self.core_radial * self.weights
            self.core_integrand_one = self.radius**3 * self.core_radial * self.weights

    def betas(self):
        """``calc_kb_factorization`` 的投影子输入（逐投影子的 ``r·β`` + 角动量）。"""
        return [
            {"radial": self.beta_radial[index],
             "angular_momentum": int(self.angular_momenta[index])}
            for index in range(self.angular_momenta.size)
        ]

    def form_factor(self, g_squared):
        """``F_κ(q²) = I_κ(q) − Z_κ·e^{−q²/4}/q²``，``q² = 0`` 取 ``α_Z,κ``。"""
        squared = np.asarray(g_squared, dtype=np.float64)
        radial = self.integrand @ outer_bessel(0, np.sqrt(squared), self.radius).T
        form = np.empty_like(squared)
        nonzero = squared > 0.0
        form[nonzero] = radial[nonzero] - self.valence_charge * np.exp(
            -0.25 * squared[nonzero]) / squared[nonzero]
        form[~nonzero] = self.alpha_zero
        return form

    def form_derivative(self, g_squared):
        """``dṽ_κ/dG²``：type3（球变换核，**负**）+ 库仑回加（**正**）。"""
        squared = np.asarray(g_squared, dtype=np.float64)
        derivative = np.zeros_like(squared)
        nonzero = squared > 0.0
        q_norm = np.sqrt(squared[nonzero])
        radial = self.derivative_integrand @ outer_bessel(1, q_norm, self.radius).T
        type3 = -0.5 * radial / q_norm
        coulomb = self.valence_charge * np.exp(-0.25 * squared[nonzero]) * (
            0.25 * squared[nonzero] + 1.0) / squared[nonzero] ** 2
        derivative[nonzero] = COULOMB_FACTOR / self.volume * (type3 + coulomb)
        return derivative

    def core_transform(self, q_norm):
        """``ρ_c,κ(G) = R_κ(q) = Σ_k r²ρ_c·rab·j₀(q·r)``（``ρ_c`` 是**体**密度，G = 0 亦有限）。"""
        return self.core_integrand_zero @ outer_bessel(0, q_norm, self.radius).T

    def core_derivative(self, g_squared):
        """``dρ_c,κ/dG = −(4π/Ω)·Σ_k r³ρ_c·rab·j₁(|G|r)``（``G = 0`` 为 0）。"""
        squared = np.asarray(g_squared, dtype=np.float64)
        derivative = np.zeros_like(squared)
        nonzero = squared > 0.0
        radial = self.core_integrand_one @ outer_bessel(
            1, np.sqrt(squared[nonzero]), self.radius).T
        derivative[nonzero] = -COULOMB_FACTOR / self.volume * radial
        return derivative


# ---------------------------------------------------------------------------------- 通用工具
def strain_tensor(component, strain):
    """对称应变张量（ASE 半入口径：``i ≠ j`` 每边 ``strain/2``）。"""
    rows, columns = component
    tensor = np.zeros((3, 3))
    if rows == columns:
        tensor[rows, columns] = strain
    else:
        tensor[rows, columns] = tensor[columns, rows] = 0.5 * strain
    return tensor


def deformed(vectors, factor):
    """参考 G 集合的仿射变形 ``G(ε) = (1+ε)^{-T}G``（应变张量对称，故 ``inv`` 即其转置）。"""
    return np.asarray(vectors) @ np.linalg.inv(factor).T


def voigt(matrix):
    return np.array([matrix[i, j] for i, j in STRAIN_COMPONENTS])


def flux(weights, vectors):
    """``Σ_G w_G·vector_i·vector_j``（权重已含全部系数，禁再乘 2）。"""
    values = np.asarray(weights)
    points = np.asarray(vectors)
    return np.einsum("g,gi,gj->ij", values, points, points)


def becp_of(coefficients, projectors):
    """``becp_{n,a} = Σ_G conj(P[G,a])·c_nG``。"""
    return coefficients @ np.conj(projectors)


def kb_contraction(coefficients, projectors, coupling):
    """``C_ab·Re[conj(becp_a)·becp_b]`` 的逐带值。"""
    becp = becp_of(coefficients, projectors)
    return np.real(np.einsum("na,ab,nb->n", np.conj(becp), coupling, becp))


def kb_radial_tables(species, q_norm):
    """``R_p(|q|)`` 与 ``dR_p/d|q|``（同一条被积函数 ``r·β × r × rab``，逐投影子按 l 取 Bessel）。"""
    integrand = species.beta_radial * species.radius * species.weights
    argument = np.outer(q_norm, species.radius)
    momenta = [int(value) for value in species.angular_momenta]
    radial = np.empty((len(momenta), q_norm.size))
    derivative = np.empty_like(radial)
    for projector, angular_momentum in enumerate(momenta):
        if angular_momentum == 0:
            radial[projector] = integrand[projector] @ j0(argument).T
            derivative[projector] = -(integrand[projector] * species.radius) @ j1(argument).T
        elif angular_momentum == 1:
            radial[projector] = integrand[projector] @ j1(argument).T
            derivative[projector] = (
                (integrand[projector] * species.radius) @ j1_prime(argument).T)
        else:
            raise NotImplementedError(f"l={angular_momentum} 未实现（高 l 需另立卡）")
    return radial, derivative


def projector_derivative(species, positions, q_cart, strain_row, strain_column):
    """``∂P_κ/∂ε_ij``（``(ng, rank_κ)``），列序 ``(l, m, atom, projector)`` 与该物种 ``C_κ`` 一致。"""
    ng = q_cart.shape[0]
    q_norm = np.linalg.norm(q_cart, axis=1)
    safe_norm = np.where(q_norm > 0.0, q_norm, 1.0)
    unit_vectors = q_cart / safe_norm[:, None]
    valid = q_norm > 0.0
    momenta = [int(value) for value in species.angular_momenta]
    radial, derivative = kb_radial_tables(species, q_norm)
    radial_argument = np.where(
        valid, -q_cart[:, strain_row] * q_cart[:, strain_column] / safe_norm, 0.0)
    rank = positions.shape[0] * sum(
        momenta.count(value) * (2 * value + 1) for value in sorted(set(momenta)))
    result = np.zeros((ng, rank), dtype=np.complex128)
    atom_phases = [np.exp(-1j * (q_cart @ position)) for position in positions]
    column = 0
    for angular_momentum in sorted(set(momenta)):
        projectors = [index for index, value in enumerate(momenta) if value == angular_momentum]
        phase = (-1j) ** angular_momentum
        for magnetic in range(-angular_momentum, angular_momentum + 1):
            if angular_momentum == 0:
                harmonic = np.full(ng, 1.0 / math.sqrt(4.0 * math.pi))
                harmonic_derivative = np.zeros(ng)
            else:
                component = MAGNETIC_COMPONENT[magnetic]
                harmonic = HARMONIC_PREFACTOR * unit_vectors[:, component]
                delta = np.where(component == strain_column, -unit_vectors[:, strain_row], 0.0)
                harmonic_derivative = HARMONIC_PREFACTOR * (
                    delta + unit_vectors[:, component]
                    * unit_vectors[:, strain_row] * unit_vectors[:, strain_column])
            for atom_phase in atom_phases:
                for projector in projectors:
                    value = COULOMB_FACTOR * (
                        harmonic_derivative * radial[projector]
                        + harmonic * derivative[projector] * radial_argument)
                    result[:, column] = np.where(valid, value, 0.0) * atom_phase * phase
                    column += 1
    return result


def species_structure_factors(g_cart, positions, species_index, nspecies):
    """逐物种单位权重结构因子 ``S_κ(G)``（mask 加权重载；``G = 0`` 处为 ``natom_κ``）。"""
    index = np.asarray(species_index)
    return [np.asarray(calc_structure_factor(
        g_cart, positions, weights=(index == kappa).astype(np.float64)), dtype=np.complex128)
        for kappa in range(nspecies)]


# --------------------------------------------------------------------------- 三项（解析 + 错变体）
def local_term(g_cart, rho_g, structure_factors, species, volume, mode="correct"):
    """④ 局域三项求和（``mode`` 给钉死用的错变体）。返回 ``(Voigt 6, E_loc)``。"""
    squared = np.einsum("gi,gi->g", g_cart, g_cart)
    total_factor = np.sum(np.stack(structure_factors), axis=0)
    if mode == "total_structure_factor":
        chosen = [total_factor] * len(species)
    else:
        chosen = list(structure_factors)
    matrix = np.zeros((3, 3))
    energy = 0.0
    for factor, entry in zip(chosen, species):
        form = entry.form_factor(squared)
        energy += float(COULOMB_FACTOR * np.real(np.sum(np.conj(rho_g) * factor * form)))
        overlap = np.real(np.conj(rho_g) * factor)
        matrix += flux(-2.0 * entry.form_derivative(squared) * overlap, g_cart)
    scale = float(len(species)) if mode == "diagonal_nspecies" else 1.0
    matrix -= np.eye(3) * scale * energy / volume
    return voigt(matrix), energy


def nlcc_term(g_cart, vxc_g, structure_factors, species, volume, mode="correct"):
    """⑦ NLCC 三项求和（无芯密度的物种跳过）。返回 ``(Voigt 6, E_cc)``。"""
    squared = np.einsum("gi,gi->g", g_cart, g_cart)
    q_norm = np.sqrt(squared)
    nonzero = squared > 0.0
    total_factor = np.sum(np.stack(structure_factors), axis=0)
    if mode == "total_structure_factor":
        chosen = [total_factor] * len(species)
    else:
        chosen = list(structure_factors)
    matrix = np.zeros((3, 3))
    energy = 0.0
    for factor, entry in zip(chosen, species):
        if entry.core_radial is None:
            continue
        overlap = np.real(np.conj(vxc_g) * factor)
        energy += float(COULOMB_FACTOR * np.sum(overlap * entry.core_transform(q_norm)))
        derivative = entry.core_derivative(squared)
        weights = np.zeros(squared.size)
        weights[nonzero] = -overlap[nonzero] * derivative[nonzero] / q_norm[nonzero]
        matrix += flux(weights, g_cart)
    matrix -= np.eye(3) * energy / volume
    return voigt(matrix), energy


def nonlocal_term(q_cart, positions, species_index, species, volume,
                  coefficients, occupation, mode="correct"):
    """⑤ KB 非局域三项求和（``mode`` 给"全部原子"/"只第一个物种"的错变体）。返回 ``(Voigt 6, E_nl)``。"""
    index = np.asarray(species_index)
    matrix = np.zeros((3, 3))
    energy = 0.0
    for kappa, entry in enumerate(species):
        if mode == "first_species_only" and kappa > 0:
            continue
        subset = positions if mode == "all_atoms" else positions[index == kappa]
        projectors, coupling = calc_kb_factorization(
            entry.betas(), entry.coupling, subset, q_cart, entry.radius, entry.weights)
        projectors = np.asarray(projectors, dtype=np.complex128)
        coupling = np.asarray(coupling, dtype=np.float64)
        becp = becp_of(coefficients, projectors)
        term = np.real(np.einsum("na,ab,nb->n", np.conj(becp), coupling, becp))
        species_energy = float(occupation @ term)
        energy += species_energy
        for row, column in STRAIN_COMPONENTS:
            derivative = projector_derivative(entry, subset, q_cart, row, column)
            dbecp = becp_of(coefficients, derivative)
            value = float(occupation @ np.real(
                np.einsum("na,ab,nb->n", np.conj(dbecp), coupling, becp)))
            matrix[row, column] += (
                -float(row == column) * species_energy + 2.0 * value) / volume**2
    return voigt(matrix), energy


# ------------------------------------------------------------------------------------- FD 侧
def local_energy_at(g_cart, rho_g, structure_factors, species, factor):
    """``E_loc(ε)``：同一 G 集合只仿射变形 + 密度稀释 ``ρ → ρ/det``。"""
    squared = np.einsum("gi,gi->g", deformed(g_cart, factor), deformed(g_cart, factor))
    total = 0.0
    for weight, entry in zip(structure_factors, species):
        form = entry.form_factor(squared)
        total += COULOMB_FACTOR * float(np.real(np.sum(np.conj(rho_g) * weight * form)))
    return total / float(np.linalg.det(factor))


def nlcc_energy_at(g_cart, vxc_g, structure_factors, species, factor):
    """``E_cc(ε)``：芯半径变换取 ``|G(ε)|``，整体除 ``det``。"""
    vectors = deformed(g_cart, factor)
    squared = np.einsum("gi,gi->g", vectors, vectors)
    q_norm = np.sqrt(squared)
    total = 0.0
    for weight, entry in zip(structure_factors, species):
        if entry.core_radial is None:
            continue
        overlap = np.real(np.conj(vxc_g) * weight)
        total += COULOMB_FACTOR * float(np.sum(overlap * entry.core_transform(q_norm)))
    return total / float(np.linalg.det(factor))


def nonlocal_energy_at(q_cart, positions, species_index, species, volume,
                       coefficients, occupation, factor):
    """``E_nl(ε)``：``q(ε) = q·(1+ε)^{-T}``、``R_a(ε) = (1+ε)R_a``（相位应变不变）。"""
    index = np.asarray(species_index)
    vectors = deformed(q_cart, factor)
    strained = np.asarray(positions) @ factor
    total = 0.0
    for kappa, entry in enumerate(species):
        projectors, coupling = calc_kb_factorization(
            entry.betas(), entry.coupling, strained[index == kappa], vectors,
            entry.radius, entry.weights)
        total += float(occupation @ kb_contraction(
            coefficients, np.asarray(projectors, dtype=np.complex128),
            np.asarray(coupling, dtype=np.float64)))
    return total / (volume * float(np.linalg.det(factor)))


def finite_difference(energy_at, volume):
    """六分量中心差分 + 体变迹 FD（固定参考 G 集合，ASE 半入口径）。返回 ``(Voigt 6, Tr)``。"""
    values = np.zeros(6)
    identity = np.eye(3)
    for position, component in enumerate(STRAIN_COMPONENTS):
        plus = energy_at(identity + strain_tensor(component, FD_STEP))
        minus = energy_at(identity - strain_tensor(component, FD_STEP))
        values[position] = (plus - minus) / (2.0 * FD_STEP * volume)
    plus = energy_at(identity + FD_STEP * identity)
    minus = energy_at(identity - FD_STEP * identity)
    return values, float((plus - minus) / (2.0 * FD_STEP * volume))


# ------------------------------------------------------------------------------------ 用例
def cubic_cell():
    return 8.0 * np.eye(3)


def triclinic_cell():
    return np.array([[4.0, 0.0, 0.0], [0.6, 5.0, 0.0], [0.2, 0.4, 6.5]])


def two_site_positions(cell):
    """异核两原子：原点 + 一般分数坐标（复数结构因子、非对角分量非零）。"""
    return np.array([[0.0, 0.0, 0.0], [0.173, 0.361, 0.529]]) @ cell


def body_centre_positions(cell):
    """原点 + 体心（半格点 ⇒ 立方点群封闭；``S_κ`` 实、非对角解析值 ~0）。"""
    return np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]]) @ cell


CASES = (
    {
        # H（无芯密度）+ Si（有芯密度）：钉住"NLCC 跳过无芯物种"与多物种 KB/NLCC 列序。
        "name": "h_si_triclinic",
        "upf": (H_UPF_PATH, SI_UPF_PATH),
        "cell": triclinic_cell,
        "cutoff": 4.0,
        "positions": two_site_positions,
        "wavevector": np.array([0.23, 0.41, -0.19]),
        "bands": 3,
        "envelope": 0.1,
        "occupation": (0.85, 0.4, 0.0),
        "symmetric": False,
    },
    {
        # C + Si（两者都有芯密度）：立方对称 ⇒ 对角三分量相等、非对角解析值 ~0（独立锚点）。
        "name": "c_si_cubic",
        "upf": (C_UPF_PATH, SI_UPF_PATH),
        "cell": cubic_cell,
        "cutoff": 6.0,
        "positions": body_centre_positions,
        "wavevector": np.zeros(3),
        "bands": 1,
        "envelope": 0.05,
        "occupation": (4.0,),
        "symmetric": True,
    },
)


def wavefunctions(case, q_cart, rng):
    """固定系数的波函数（``(nb, ng)``，逐带归一 ``Σ_G|c|² = 1``）与占据数。"""
    envelope = np.exp(-case["envelope"] * np.linalg.norm(q_cart, axis=1) ** 2)
    bands = case["bands"]
    coefficients = (
        rng.normal(size=(bands, q_cart.shape[0]))
        + 1j * rng.normal(size=(bands, q_cart.shape[0]))
    ) * envelope[np.newaxis, :]
    norm = np.sqrt(np.sum(np.abs(coefficients) ** 2, axis=1, keepdims=True))
    return coefficients / norm, np.asarray(case["occupation"], dtype=np.float64)


def make_density(case, g_cart, rng):
    """价密度谱：对称用例取只依赖 ``|G|`` 的实密度（各向同性），否则随机复数。"""
    if case["symmetric"]:
        squared = np.einsum("gi,gi->g", g_cart, g_cart)
        return (0.05 / (1.0 + squared)).astype(np.complex128)
    return 0.02 * (rng.normal(size=g_cart.shape[0])
                   + 1j * rng.normal(size=g_cart.shape[0]))


def make_vxc(case, g_cart, rng):
    """``V_xc(G)``：对称用例各向同性实值，否则随机复数（NLCC 通量最灵敏）。"""
    if case["symmetric"]:
        squared = np.einsum("gi,gi->g", g_cart, g_cart)
        return (1.0 / (1.0 + squared)).astype(np.complex128)
    return 0.2 * (rng.normal(size=g_cart.shape[0]) + 1j * rng.normal(size=g_cart.shape[0]))


def format_complex(values):
    flat = np.asarray(values, dtype=np.complex128).ravel()
    return " ".join(f"{value.real:.17g} {value.imag:.17g}" for value in flat)


def format_double(values):
    return " ".join(
        f"{float(value):.17g}" for value in np.asarray(values, dtype=np.float64).ravel())


def write_case(case):
    cell = np.asarray(case["cell"](), dtype=np.float64)
    positions = np.asarray(case["positions"](cell), dtype=np.float64)
    planewaves = enumerate_planewaves(cell, case["cutoff"])
    sphere = enumerate_planewaves_at_k(
        planewaves["integer_triples"], planewaves["g_cart"], case["cutoff"], case["wavevector"]
    )
    q_cart = np.asarray(sphere["gk_cart"], dtype=np.float64)
    bare_q = np.asarray(planewaves["g_cart"][planewaves["sphere_index"]], dtype=np.float64)
    volume = float(planewaves["volume"])
    species_index = np.arange(positions.shape[0], dtype=np.int64)
    nspecies = len(case["upf"])
    species = [SpeciesReference(path, volume) for path in case["upf"]]
    rng = np.random.default_rng(SEED + len(case["name"]))
    rho_g = make_density(case, bare_q, rng)
    vxc_g = make_vxc(case, bare_q, rng)
    coefficients, occupation = wavefunctions(case, q_cart, rng)
    structure_factors = species_structure_factors(
        bare_q, positions, species_index, nspecies)

    analytic_local, local_energy = local_term(
        bare_q, rho_g, structure_factors, species, volume)
    analytic_local_total = local_term(
        bare_q, rho_g, structure_factors, species, volume, mode="total_structure_factor")[0]
    analytic_local_diagonal = local_term(
        bare_q, rho_g, structure_factors, species, volume, mode="diagonal_nspecies")[0]
    analytic_nlcc, nlcc_energy = nlcc_term(
        bare_q, vxc_g, structure_factors, species, volume)
    analytic_nlcc_total = nlcc_term(
        bare_q, vxc_g, structure_factors, species, volume, mode="total_structure_factor")[0]
    analytic_nonlocal, nonlocal_energy = nonlocal_term(
        q_cart, positions, species_index, species, volume, coefficients, occupation)
    analytic_nonlocal_all_atoms = nonlocal_term(
        q_cart, positions, species_index, species, volume, coefficients, occupation,
        mode="all_atoms")[0]
    analytic_nonlocal_first = nonlocal_term(
        q_cart, positions, species_index, species, volume, coefficients, occupation,
        mode="first_species_only")[0]

    fd_local, _ = finite_difference(
        lambda factor: local_energy_at(bare_q, rho_g, structure_factors, species, factor),
        volume)
    fd_nlcc, _ = finite_difference(
        lambda factor: nlcc_energy_at(bare_q, vxc_g, structure_factors, species, factor),
        volume)
    fd_nonlocal, _ = finite_difference(
        lambda factor: nonlocal_energy_at(
            q_cart, positions, species_index, species, volume, coefficients, occupation, factor),
        volume)
    analytic_total = analytic_local + analytic_nlcc + analytic_nonlocal
    fd_total = fd_local + fd_nlcc + fd_nonlocal

    lines = [
        "version 1",
        f"case {case['name']}",
        "reference python_stress_multispecies_terms_finite_difference",
        f"impose_cubic {int(case['symmetric'])}",
        f"nspecies {nspecies}",
        f"natom {positions.shape[0]}",
        f"ng {bare_q.shape[0]}",
        f"nband {coefficients.shape[0]}",
        "symbols " + " ".join(entry.symbol for entry in species),
        "nmesh " + " ".join(str(entry.radius.size) for entry in species),
        "nproj " + " ".join(str(entry.angular_momenta.size) for entry in species),
        f"volume {volume:.17g}",
        f"cutoff {case['cutoff']:.17g}",
        f"fd_step {FD_STEP:.17g}",
        "species_index " + " ".join(str(int(value)) for value in species_index),
        "g_cart " + format_double(bare_q),
        "rho_g " + format_complex(rho_g),
        "vxc_g " + format_complex(vxc_g),
        "atom_positions " + format_double(positions),
        "g_shifted " + format_double(q_cart),
        "wfc_bands " + str(2 * coefficients.size) + " " + format_complex(coefficients),
        "occupation " + format_double(occupation),
    ]
    for kappa, entry in enumerate(species):
        prefix = f"species_{kappa}_"
        lines.extend([
            prefix + "symbol " + entry.symbol,
            prefix + "valence_charge " + f"{entry.valence_charge:.17g}",
            prefix + "grid_radius " + format_double(entry.radius),
            prefix + "grid_weights " + format_double(entry.weights),
            prefix + "local_radial " + format_double(entry.local_radial),
            prefix + "angular_momenta " + " ".join(
                str(int(value)) for value in entry.angular_momenta),
            prefix + "beta_radial " + format_double(entry.beta_radial),
            prefix + "projector_coupling " + format_double(entry.coupling),
            prefix + "structure_factor " + format_complex(structure_factors[kappa]),
        ])
        if entry.core_radial is not None:
            lines.append(prefix + "core_radial " + format_double(entry.core_radial))
    lines.extend([
        f"local_energy {local_energy:.17g}",
        f"nlcc_energy {nlcc_energy:.17g}",
        f"nonlocal_energy {nonlocal_energy:.17g}",
        "analytic_local 6 " + format_double(analytic_local),
        "analytic_local_total_structure_factor 6 " + format_double(analytic_local_total),
        "analytic_local_diagonal_nspecies 6 " + format_double(analytic_local_diagonal),
        "analytic_nlcc 6 " + format_double(analytic_nlcc),
        "analytic_nlcc_total_structure_factor 6 " + format_double(analytic_nlcc_total),
        "analytic_nonlocal 6 " + format_double(analytic_nonlocal),
        "analytic_nonlocal_all_atoms 6 " + format_double(analytic_nonlocal_all_atoms),
        "analytic_nonlocal_first_species_only 6 " + format_double(analytic_nonlocal_first),
        "analytic_total 6 " + format_double(analytic_total),
        "fd_local 6 " + format_double(fd_local),
        "fd_nlcc 6 " + format_double(fd_nlcc),
        "fd_nonlocal 6 " + format_double(fd_nonlocal),
        "fd_total 6 " + format_double(fd_total),
    ])
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / f"{case['name']}.txt"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {path.relative_to(REPO_ROOT)}")
    for label, value, derivative in (
        ("local", analytic_local, fd_local),
        ("nlcc", analytic_nlcc, fd_nlcc),
        ("nonlocal", analytic_nonlocal, fd_nonlocal),
        ("total", analytic_total, fd_total),
    ):
        print(f"  max|analytic-{label:8s} - fd| = {np.max(np.abs(value - derivative)):.3e}")
    for label, value in (
        ("local_total_S", analytic_local_total),
        ("local_diag_nspecies", analytic_local_diagonal),
        ("nlcc_total_S", analytic_nlcc_total),
        ("nonlocal_all_atoms", analytic_nonlocal_all_atoms),
        ("nonlocal_first_species", analytic_nonlocal_first),
    ):
        print(f"  max|wrong {label:20s} - fd| = {np.max(np.abs(value - fd_total)):.3e}")


def main():
    for case in CASES:
        write_case(case)
    return 0


if __name__ == "__main__":
    sys.exit(main())
