"""解析应力生产参考（numpy 七项组装 + k 循环；ADR-0042 D7 / BL-stress-analytic 的 Python 侧）。

C++ 解析应力核（``include/adm/scf/stress.h`` 的七项 free function + ``calc_stress_total``）已
建成验收；本模块是**同一套约定的 Python 生产参考**：七项的 numpy 组装 + **k 循环**（k 求和属
driver 层，ADR-0015/0019 分层——C++ ``calc_stress_total`` 只是 thin accumulator，不做 k 循环），
供 SCF 编排驱动（agent 一轮一轮）取用，也是 :mod:`adm.validation` 应力 FD harness 的解析侧。

**范围**：``nspin ∈ {1, 2}``（自旋为共线 LSDA/PBE）+ ``xc ∈ {lda_pz, pbe}`` + NCPP。**任意物种数**：
局域 ④ / KB 非局域 ⑤ / NLCC ⑦ 三项对逐物种势线性，故由驱动层逐物种调同一批分项核再累加
（:mod:`adm.scf.stress_multispecies`，kernel 零改，ADR-0033 决策3 的同一模式）；其余四项只依赖
总密度或逐原子电荷，天然多物种安全。**自旋/GGA 的 XC 项**（per-channel 对角 + GGA 通量）在
:mod:`adm.scf.stress_xc_spin`——它与物种循环无共享状态，故与多物种是**直积**组合（wave-7/18e）。
NLCC 项按 BL report 口径**标实验性**（隔壁自述未测且缺 G = 0 项）。C++ 侧的 binding staging
（自旋/GGA 接线）归 wave-7/18f。

物理契约（照 C++ 验收约定，**不照抄 report 公式**——report 曾三次出错，均靠 FD 钉死纠正）：

- **符号/单位**：``σ_ij = +(1/Ω)∂E/∂ε_ij``（**拉伸为正**），Hartree / Bohr³，``e² = 1``；
  静水压 ``P = −Tr(σ)/3``。晶胞 ``A → (1+ε)A``、分数坐标固定 ⇒ 应力**不含原子位移响应**
  （只在受力 ≈ 0 的构型上才等于全导数 FD）。
- **唯一求导原语**：``∂|G+k|²/∂ε_ij = −2(G+k)_i(G+k)_j``（``q = G+k``）。所有通量项共用
  :func:`_strain_flux`，**权重里已含 −2 等全部系数，绝不再乘 2**（历史最易犯错）。
- **Voigt 序**：``xx, yy, zz, yz, xz, xy``；非对角是**矩阵元导数**（ASE 半格口径
  ``ε_ij = ε_ji = h/2``），不是工程剪切的 2 倍。
- **归一化口径（跨项约定风险点）**：动能用归一化系数 ``c``（``Σ_G|c_G|² = 1``，
  ``E_kin = ½Σf|c|²|q|²``，**无显式 1/Ω**）⇒ ``σ_kin`` 只有 ``−1/Ω`` 一处；KB 非局域用 bare
  ``becp = c†P``（``E_nl = (1/Ω)·becp†C·becp``，**显式 1/Ω**）⇒ ``σ_nl`` 是 ``1/Ω²``（通量
  ``2/Ω²``、对角 ``−G_k/Ω²``）。两者口径差异是 C++ 总 FD 钉死过的跨项命题
  （``tests/data/stress_total/README.md``），本模块逐位复现。
- **``−ε_nk·⟨β_a|β_b⟩`` 项不进 NCPP 应力**（``q_ab`` 是超软赝势增强重叠的应变项；本仓库 NCPP
  能量对固定系数的应变导数没有它 ⇒ 本模块不需要本征值输入）。照抄 report ⑤ 会引入 USPP 污染
  （BL-05 裁定）。
- **Pulay 已含**：固定参考 G 集合 + 仿射变形 ``G(ε) = (1+ε)^{-T}G``，各能量项对 G² 的通量
  （``dX/dG²·G_iG_j``）之和就是 Pulay/基组应力：**不重枚举 G 球、无独立 Pulay 模块**。
- **硬截断局限**（工程偏差，非公式错）：参考球固定 ⇒ 解析应力 vs 重枚举 G 球的 FD 在小 ``h``
  下有壳层跳变量级的差（BL report :28-31）；:mod:`adm.validation` 应力 harness 因此把总闭合
  容差放宽到 ``1e-3`` Hartree/Bohr³ 级并注明来源。

用法（生产路径，经 Session facade 视图取数，backend-agnostic）::

    reference = reference_scf(session, prepare_input(data), use_nlcc=False)
    stress = calc_stress_analytic(stress_state_from_reference(session, reference, use_nlcc=False))

用法（oracle/对照路径，纯 numpy 入参）：:func:`calc_stress_analytic` 的 ``state`` 是普通
mapping，键见该函数 docstring；``tools/gen_stress_*_golden.py`` 的 numpy 母本就是同一套量。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, NamedTuple

import numpy as np

from .ewald import _RADIUS_FACTOR, _select_alpha
from .hamiltonian_gpu import calc_kb_factorization
from .planewave import enumerate_planewaves, fft_grid_to_g
from .potential import calc_exc_vxc_lda_pz, calc_structure_factor

#: 六个独立应变分量，ASE Voigt 序 ``xx, yy, zz, yz, xz, xy``（上三角）。
STRAIN_COMPONENTS = ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))

#: 库仑因子（Hartree、``e² = 1``）。
COULOMB_FACTOR = 4.0 * np.pi

#: 七项名字（顺序与 C++ ``calc_stress_total`` 的加和顺序一致）。
TERM_NAMES = ("kinetic", "hartree", "xc", "local", "nonlocal_kb", "ewald", "nlcc")

#: 实球谐 ``Y_1m`` 与笛卡尔分量的对应（m = −1 → y、0 → z、+1 → x；与 KB 分解同序）。
_MAGNETIC_COMPONENT = {-1: 1, 0: 2, 1: 0}
_HARMONIC_PREFACTOR = math.sqrt(3.0 / (4.0 * math.pi))


# ------------------------------------------------------------------- 球 Bessel / 径向变换
def _bessel(order, argument):
    """球 Bessel ``j_l``（l = 0/1）：``x < 1`` 用**全正收敛级数**（闭式在 x→0 有 1/x 相消误差，
    与 C++ ``calc_spherical_bessel`` 的稳定分支、golden 生成器逐位同源）。"""
    values = np.asarray(argument, dtype=np.float64)
    if order == 0:
        return np.sinc(values / np.pi)
    result = np.empty_like(values)
    large = np.abs(values) >= 1.0
    x = values[large]
    result[large] = np.sin(x) / (x * x) - np.cos(x) / x
    xs = values[~large]
    term = xs / 3.0
    total = term.copy()
    for index in range(1, 40):
        term = term * (-xs * xs) / (2.0 * index * (2.0 * index + 3.0))
        total = total + term
    result[~large] = total
    return result


def _bessel_prime(order, argument):
    """``dj_l/dx``：``j₀' = −j₁``、``j₁' = j₀ − 2j₁/x``（``x = 0`` 取极限 1/3）。"""
    values = np.asarray(argument, dtype=np.float64)
    if order == 0:
        return -_bessel(1, values)
    result = _bessel(0, values) - 2.0 * _bessel(1, values) / np.where(values == 0.0, 1.0, values)
    result[values == 0.0] = 1.0 / 3.0
    return result


def _radial_transform(integrand, radius, order, q_norm, derivative=False):
    """``Σ_k integrand_k·j_l(q·r_k)``（``derivative=True`` 换成 ``j_l'``）；被积函数自带 rab。"""
    bessel = _bessel_prime if derivative else _bessel
    return bessel(order, np.outer(np.asarray(q_norm, dtype=np.float64), radius)) @ integrand


def _erf(values):
    """``erf`` 逐点（标准库 ``math.erf`` 向量化；与 golden 生成器同一做法、零新依赖）。"""
    return np.vectorize(math.erf, otypes=[np.float64])(values)


def _erfc(values):
    """``erfc`` 逐点（**不写** ``1 − erf``：大自变量下相消会把 1e-8 的尾项毁掉 8 位）。"""
    return np.vectorize(math.erfc, otypes=[np.float64])(values)


# ------------------------------------------------------------------------------- 通用原语
def _g_squared(vectors):
    """``|G|²``（或 ``|G+k|²``）。"""
    return np.einsum("gi,gi->g", vectors, vectors)


def _strain_flux(weights, vectors):
    """**唯一求导原语**的累加形式：``Σ_G w_G·vector_i·vector_j``。

    ``weights`` 由各分项自己给出（已含 ``−2``、``1/Ω`` 等全部系数）。禁在这里再乘 2——历史
    「重复 2 倍」错全部出在这个原语被复用时。
    """
    return np.einsum("g,gi,gj->ij", weights, vectors, vectors)


def voigt(matrix):
    """``(3, 3)`` → Voigt 6（``xx, yy, zz, yz, xz, xy``，矩阵元导数口径）。"""
    return np.array([matrix[i, j] for i, j in STRAIN_COMPONENTS])


class _LocalRadial(NamedTuple):
    """局域赝势固定径向参考：``short_range = r·V_loc + Z·erf(r)`` 的两条积分表 + ``α_Z``。"""

    radius: np.ndarray
    integrand: np.ndarray
    derivative_integrand: np.ndarray
    alpha_zero: float
    valence_charge: float


class _CoreRadial(NamedTuple):
    """NLCC 的两条径向积分表（``r²ρ_c`` 与 ``r³ρ_c``，已含 ``rab``；ρ_c 是**体**密度）。"""

    radius: np.ndarray
    integrand_zero: np.ndarray
    integrand_one: np.ndarray


# ----------------------------------------------------------------------------------- 七项
def calc_stress_kinetic_analytic(k_states, volume):
    """① 动能：``σ_kin = −(1/Ω)·Σ_k w_k Σ_n f_nk Σ_G |c_nk(G)|² q_i q_j``（``q = G+k``）。

    归一化系数 ``c``（``Σ_G|c|² = 1``）⇒ **无对角项、无显式 1/Ω**（``E_kin = ½Σf|c|²|q|²``）。
    """
    matrix = np.zeros((3, 3))
    for state in k_states:
        weights = state["occupation"][:, None] * np.abs(state["coefficients"]) ** 2
        matrix -= _strain_flux(weights.sum(axis=0) * float(state["k_weight"]), state["g_shifted"])
    return matrix / float(volume)


def calc_stress_hartree_analytic(rho_g, g_cart, volume):
    """② Hartree：``σ_H = −δ·(E_H/Ω) + 4π Σ_{G≠0} |ρ|² G_iG_j / G⁴``（``e² = 1``，跳 G = 0）。

    迹检验 ``Tr σ_H = −E_H/Ω < 0``（电子自斥给正压 ``P_H = +E_H/(3Ω)``）是符号/单位锚点。
    """
    squared = _g_squared(g_cart)
    nonzero = squared > 0.0
    density, g2 = rho_g[nonzero], squared[nonzero]
    energy = 2.0 * np.pi * float(volume) * float(np.sum(np.abs(density) ** 2 / g2))
    weights = COULOMB_FACTOR * np.abs(density) ** 2 / g2**2
    return _strain_flux(weights, g_cart[nonzero]) - np.eye(3) * energy / float(volume)


def calc_stress_xc_analytic(rho_grid, volume, rho_core_grid=None):
    """③ XC（LDA-PZ）：``σ_xc = +δ·(E_xc − ∫v_xc·ρ_val)/Ω``（**纯对角，无非对角**）。

    ``E_xc = (Ω/npt)Σ ε_xc(ρ_total)ρ_total``（``ρ_total = ρ_val + ρ_core``）；``∫v_xc ρ_val`` 取
    **价**密度（``δE_xc/δρ_val = v_xc(ρ_total)``）。应变经价密度稀释 ``∂ρ_v/∂ε = −δ ρ_v`` 只给
    对角（GGA 梯度项不在本卡范围）。
    """
    valence = np.asarray(rho_grid, dtype=np.float64)
    total = valence if rho_core_grid is None else valence + np.asarray(rho_core_grid, np.float64)
    exc, vxc = calc_exc_vxc_lda_pz(total)
    weight = float(volume) / float(valence.size)
    energy = weight * float(np.sum(exc * total))
    integral = weight * float(np.sum(vxc * valence))
    return np.eye(3) * (energy - integral) / float(volume)


def calc_stress_local_analytic(g_cart, rho_g, structure_factor, radial, volume):
    """④ 局域：``E_loc = 4πΣ_G Re[ρ*·S·F(|G|²)]``；``σ_loc = −δ(E_loc/Ω) − 2Σ(dṽ/dG²)Re[ρ*S]G_iG_j``。

    ``F(q²) = Σ_k short_range_k·r_k·rab_k·j₀(q r_k) − Z e^{−q²/4}/q²``（``q² = 0`` 取 α_Z）；
    ``dṽ/dG² = (4π/Ω)[−(1/2G)Σ short_range·r²·rab·j₁(Gr) + Z e^{−G²/4}(G²/4+1)/G⁴]``——type3
    （球变换核，**负**）与库仑回加（**正**）的相对符号由 FD 钉死（report ② 的未定项）。
    """
    squared = _g_squared(g_cart)
    q_norm = np.sqrt(squared)
    nonzero = squared > 0.0
    form = _radial_transform(radial.integrand, radial.radius, 0, q_norm)
    type3 = -0.5 * _radial_transform(
        radial.derivative_integrand, radial.radius, 1, q_norm[nonzero]
    ) / q_norm[nonzero]
    coulomb = radial.valence_charge * np.exp(-0.25 * squared[nonzero]) * (
        0.25 * squared[nonzero] + 1.0
    ) / squared[nonzero] ** 2
    derivative = np.zeros_like(squared)
    derivative[nonzero] = COULOMB_FACTOR / float(volume) * (type3 + coulomb)
    form[nonzero] -= radial.valence_charge * np.exp(-0.25 * squared[nonzero]) / squared[nonzero]
    form[~nonzero] = radial.alpha_zero
    energy = float(COULOMB_FACTOR * np.real(np.sum(np.conj(rho_g) * structure_factor * form)))
    overlap = np.real(np.conj(rho_g) * structure_factor)
    return _strain_flux(-2.0 * derivative * overlap, g_cart) - np.eye(3) * energy / float(volume)


def calc_stress_nlcc_core_energy(g_cart, vxc_g, structure_factor, core):
    """NLCC 能量 ``E_cc = 4π·Σ_G Re[V_xc*(G)·S(G)]·R(|G|)``（Hartree；``R = Σ r²ρ_c·rab·j₀``）。"""
    radial_zero = _radial_transform(core.integrand_zero, core.radius, 0, np.sqrt(
        _g_squared(g_cart)))
    return float(COULOMB_FACTOR * np.sum(np.real(np.conj(vxc_g) * structure_factor) * radial_zero))


def calc_stress_nlcc_analytic(g_cart, vxc_g, structure_factor, core, core_energy, volume):
    """⑦ NLCC（**实验性**）：``σ_cc = −δ(E_cc/Ω) − Σ_{G≠0}Re[V_xc*·S·dρ_c/dG]·G_iG_j/|G|``。

    ``dρ_c/dG = −(4π/Ω)Σ r³ρ_c·rab·j₁(Gr)``（type0）。BL report ⑦ 的通量号与本地约定相反
    （report 写 ``+Σ``），本实现按 FD 钉死的**负号**；隔壁自述该式未测且缺 G = 0，故标实验性。
    """
    squared = _g_squared(g_cart)
    q_norm = np.sqrt(squared)
    nonzero = squared > 0.0
    derivative = -COULOMB_FACTOR / float(volume) * _radial_transform(
        core.integrand_one, core.radius, 1, q_norm[nonzero]
    )
    weights = np.zeros(squared.size)
    weights[nonzero] = -np.real(
        np.conj(vxc_g[nonzero]) * structure_factor[nonzero] * derivative
    ) / q_norm[nonzero]
    return _strain_flux(weights, g_cart) - np.eye(3) * float(core_energy) / float(volume)


def _kb_radial_tables(beta_radial, angular_momenta, radius, weights, q_norm):
    """KB 径向表 ``R_p(|q|)`` 与 ``R_p'(|q|)``（与 :func:`calc_kb_factorization` 同一条被积函数）。"""
    integrand = np.asarray(beta_radial, dtype=np.float64) * radius * weights
    radial = np.empty((integrand.shape[0], q_norm.size))
    derivative = np.empty_like(radial)
    for projector, angular_momentum in enumerate(angular_momenta):
        radial[projector] = _radial_transform(integrand[projector], radius,
                                              int(angular_momentum), q_norm)
        derivative[projector] = _radial_transform(integrand[projector] * radius, radius,
                                                  int(angular_momentum), q_norm, derivative=True)
    return radial, derivative


def kb_projector_derivative(angular_momenta, positions, q_cart, radial, radial_derivative,
                            strain_row, strain_column):
    """``∂P/∂ε_ij``（``(ng, rank)``）：``∂β/∂ε = 4π(−i)^l e^{−iq·R}[∂Y·R_p + Y·R_p'·(−q_iq_j/|q|)]``。

    列序 **``(l, m, atom, projector)``，与 ``calc_kb_factorization`` 逐列一致**（否则与同一
    ``C_ab`` 的收缩错配）。``∂Y_1m/∂ε_ij = √(3/4π)(−δ_{c,j}u_i + u_c u_i u_j)``（``u = q/|q|``）。
    """
    q_norm = np.linalg.norm(q_cart, axis=1)
    safe_norm = np.where(q_norm > 0.0, q_norm, 1.0)
    unit_vectors = q_cart / safe_norm[:, None]
    valid = q_norm > 0.0
    radial_argument = np.where(
        valid, -q_cart[:, strain_row] * q_cart[:, strain_column] / safe_norm, 0.0
    )
    momenta = [int(value) for value in angular_momenta]
    rank = positions.shape[0] * sum(momenta.count(value) * (2 * value + 1)
                                    for value in set(momenta))
    result = np.zeros((q_cart.shape[0], rank), dtype=np.complex128)
    phases = [np.exp(-1j * (q_cart @ position)) for position in positions]
    column = 0
    for angular_momentum in sorted(set(momenta)):
        projectors = [index for index, value in enumerate(momenta) if value == angular_momentum]
        phase = (-1j) ** angular_momentum
        for magnetic in range(-angular_momentum, angular_momentum + 1):
            if angular_momentum == 0:
                harmonic = np.full(q_cart.shape[0], 1.0 / math.sqrt(4.0 * math.pi))
                harmonic_derivative = np.zeros(q_cart.shape[0])
            else:
                component = _MAGNETIC_COMPONENT[magnetic]
                harmonic = _HARMONIC_PREFACTOR * unit_vectors[:, component]
                delta = np.where(component == strain_column, -unit_vectors[:, strain_row], 0.0)
                harmonic_derivative = _HARMONIC_PREFACTOR * (
                    delta + unit_vectors[:, component]
                    * unit_vectors[:, strain_row] * unit_vectors[:, strain_column]
                )
            for phase_atom in phases:
                for projector in projectors:
                    value = COULOMB_FACTOR * (
                        harmonic_derivative * radial[projector]
                        + harmonic * radial_derivative[projector] * radial_argument
                    )
                    result[:, column] = np.where(valid, value, 0.0) * phase_atom * phase
                    column += 1
    return result


def calc_stress_nonlocal_analytic(k_states, kb_data, volume):
    """⑤ KB 非局域：``σ_nl = −δ·G_k/Ω² + (2/Ω²)Σ_n f_nk Σ_ab Re[conj(dbecp_a)·C_ab·becp_b]``。

    bare ``becp = c†P`` ⇒ ``E_nl = (1/Ω)becp†C·becp`` 让本项带 **1/Ω²**（与动能的无 1/Ω 口径
    不同，是 C++ 总 FD 钉死过的跨项约定）。``−ε_nk·⟨β_a|β_b⟩`` **不进入** NCPP 应力。

    ``kb_data`` = ``(betas, coupling, positions, radius, weights, angular_momenta)``（与
    :func:`adm.scf.hamiltonian_gpu.calc_kb_factorization` 的入参同源）。
    """
    betas, coupling_upf, positions, radius, weights, angular_momenta = kb_data
    beta_radial = np.stack([np.asarray(beta["radial"], dtype=np.float64) for beta in betas])
    matrix = np.zeros((3, 3))
    inverse_volume_squared = 1.0 / float(volume) ** 2
    for state in k_states:
        q_cart = state["g_shifted"]
        projectors, coupling = calc_kb_factorization(
            betas, coupling_upf, positions, q_cart, radius, weights
        )
        projectors = np.asarray(projectors, dtype=np.complex128)
        coupling = np.asarray(coupling, dtype=np.float64)
        coefficients, occupation = state["coefficients"], state["occupation"]
        becp = coefficients @ np.conj(projectors)
        energy = float(occupation @ np.real(
            np.einsum("na,ab,nb->n", np.conj(becp), coupling, becp)))
        radial, radial_derivative = _kb_radial_tables(
            beta_radial, angular_momenta, radius, weights, np.linalg.norm(q_cart, axis=1))
        for row, column in STRAIN_COMPONENTS:
            dbecp = coefficients @ np.conj(kb_projector_derivative(
                angular_momenta, positions, q_cart, radial, radial_derivative, row, column))
            flux = float(occupation @ np.real(
                np.einsum("na,ab,nb->n", np.conj(dbecp), coupling, becp)))
            contribution = float(state["k_weight"]) * (
                -float(row == column) * energy + 2.0 * flux) * inverse_volume_squared
            matrix[row, column] += contribution
            if row != column:
                # 剪切分量同样属于 ``(column, row)``（应力张量对称）：Voigt 上三角只写一次
                # 会留下零下三角，全 ``(3, 3)`` 对比（FD harness）因此出现伪偏差。
                matrix[column, row] += contribution
    return matrix


def _ewald_sphere(cell, cutoff):
    """Ewald 倒空间 G 球（含 G = 0；与 ``adm.scf.ewald`` 同一截断 ``|G| ≤ √(2E_cut)``）。"""
    g_max = math.sqrt(2.0 * float(cutoff))
    reciprocal = 2.0 * np.pi * np.linalg.inv(cell).T
    width = np.ceil(g_max * np.linalg.norm(cell, axis=1) / (2.0 * np.pi)).astype(int)
    triples = np.stack(
        np.meshgrid(*[np.arange(-value, value + 1) for value in width], indexing="ij"), axis=-1
    ).reshape(-1, 3)
    g_cart = triples @ reciprocal
    squared = _g_squared(g_cart)
    inside = squared <= (g_max * (1.0 + 1e-12)) ** 2
    return g_cart[inside], squared[inside]


def _ewald_pairs(cell, positions, charges, alpha):
    """固定分数壳层 ``r_max = 4/√α`` 内的周期镜像 pair（与 ``calc_ewald_energy`` 同一规则）。"""
    reciprocal = 2.0 * np.pi * np.linalg.inv(cell).T
    radius_max = _RADIUS_FACTOR / math.sqrt(alpha)
    width = np.ceil(radius_max * np.linalg.norm(reciprocal, axis=1) / (2.0 * np.pi)).astype(int)
    charge_pairs = np.outer(charges, charges)
    vectors, distances, products = [], [], []
    for n1 in range(-width[0], width[0] + 1):
        for n2 in range(-width[1], width[1] + 1):
            for n3 in range(-width[2], width[2] + 1):
                translation = n1 * cell[0] + n2 * cell[1] + n3 * cell[2]
                delta = translation + positions[:, None, :] - positions[None, :, :]
                distance = np.linalg.norm(delta, axis=-1)
                keep = (distance <= radius_max) & (distance > 1e-12)
                if np.any(keep):
                    vectors.append(delta[keep])
                    distances.append(distance[keep])
                    products.append(charge_pairs[keep])
    if not vectors:
        return np.zeros((0, 3)), np.zeros(0), np.zeros(0)
    return np.concatenate(vectors), np.concatenate(distances), np.concatenate(products)


def ewald_reference(cell, positions, charges, cutoff, volume, alpha=None):
    """Ewald 分项的固定参考量（G 球 / α / pair 列表 / 电荷结构因子）；解析与 FD 共用同一份。"""
    positions = np.asarray(positions, dtype=np.float64)
    charges = np.asarray(charges, dtype=np.float64)
    if alpha is None:
        alpha = _select_alpha(float(charges.sum()), math.sqrt(2.0 * float(cutoff)))
    g_cart, g_squared = _ewald_sphere(np.asarray(cell, dtype=np.float64), float(cutoff))
    vectors, distances, products = _ewald_pairs(
        np.asarray(cell, dtype=np.float64), positions, charges, float(alpha))
    return {
        "alpha": float(alpha),
        "g_cart": g_cart,
        "g_squared": g_squared,
        "s_ion": np.exp(1j * (g_cart @ positions.T)) @ charges,
        "pair_vectors": vectors,
        "pair_distances": distances,
        "pair_charge_products": products,
        "total_charge": float(charges.sum()),
        "volume": float(volume),
    }


def calc_stress_ewald_analytic(reference):
    """⑥ Ewald：``σ_ew = −δ E_rec/Ω + (4π/Ω²)Σ|S_Z|²e^{−G²/4α}(G²/4α+1)G_iG_j/G⁴ + σ_real + σ_bg``。

    ``σ_real = −(1/2Ω)Σ_pairs Z_aZ_b r_ir_j[erfc(√α r)/r³ + 2√(α/π)e^{−αr²}/r²]``（应变无关的
    自能项不进应力）；``σ_bg = +δ·πQ²/(2αΩ²)``（G = 0/本底项；report ⑥ 只写「∝ Q²/(αΩ²)」，
    系数/Ω 幂/α 单位由 FD 钉死）。倒空间通量系数是 **4π/Ω²**（不是 report 的 4π/Ω）。
    """
    volume = float(reference["volume"])
    g_cart = np.asarray(reference["g_cart"], dtype=np.float64)
    squared = np.asarray(reference["g_squared"], dtype=np.float64)
    s_ion = np.asarray(reference["s_ion"], dtype=np.complex128)
    alpha = float(reference["alpha"])
    nonzero = squared > 0.0
    damping = np.exp(-0.25 * squared[nonzero] / alpha) / squared[nonzero]
    energy = float(2.0 * np.pi / volume * np.sum(np.abs(s_ion[nonzero]) ** 2 * damping))
    weights = np.zeros(squared.size)
    weights[nonzero] = (
        COULOMB_FACTOR / volume**2 * np.abs(s_ion[nonzero]) ** 2
        * np.exp(-0.25 * squared[nonzero] / alpha)
        * (0.25 * squared[nonzero] / alpha + 1.0) / squared[nonzero] ** 2
    )
    matrix = _strain_flux(weights, g_cart) - np.eye(3) * energy / volume
    distances = np.asarray(reference["pair_distances"], dtype=np.float64)
    if distances.size:
        inverse = 1.0 / distances
        kernel = _erfc(math.sqrt(alpha) * distances) * inverse**3 + 2.0 * math.sqrt(
            alpha / np.pi) * np.exp(-alpha * distances**2) * inverse**2
        matrix += _strain_flux(
            -0.5 / volume * np.asarray(reference["pair_charge_products"], np.float64) * kernel,
            np.asarray(reference["pair_vectors"], dtype=np.float64),
        )
    return matrix + np.eye(3) * np.pi * float(reference["total_charge"]) ** 2 / (
        2.0 * alpha * volume**2)


# ----------------------------------------------------------------------------------- 总装
@dataclass(frozen=True)
class StressAnalytic:
    """七项解析应力 + 总装（Hartree/Bohr³，``σ = +(1/Ω)∂E/∂ε``，**拉伸为正**，对称 ``(3, 3)``）。

    每项独立算出（可逐项对 FD/golden 钉死）；``total`` 是七项之和——k 循环与 k 权重已在
    :func:`calc_stress_analytic` 里做过一次，本容器不加任何数值。

    ``xc_flux`` 是 XC 项里的 **GGA 通量部分**（``xc`` 已含它；LDA 时零矩阵），只为逐项诊断
    与 TrapPinning 保留，**不在** :data:`TERM_NAMES` 里（七项加和顺序是 C++ 契约，不扩项）。
    """

    kinetic: np.ndarray
    hartree: np.ndarray
    xc: np.ndarray
    local: np.ndarray
    nonlocal_kb: np.ndarray
    ewald: np.ndarray
    nlcc: np.ndarray
    volume: float
    xc_flux: np.ndarray | None = None

    @property
    def total(self):
        """七项之和：``Σ_k w_k[σ_kin+σ_nl] + σ_H + σ_xc + σ_loc + σ_cc + σ_ew``。"""
        return sum(getattr(self, name) for name in TERM_NAMES)

    def terms(self):
        """逐项 ``(3, 3)`` 的 dict（键见 :data:`TERM_NAMES`；输入缺失的项为零矩阵）。"""
        return {name: getattr(self, name) for name in TERM_NAMES}

    def voigt(self, name="total"):
        """指定项的 Voigt 6（``xx, yy, zz, yz, xz, xy``）；``name="total"`` 取总装。"""
        return voigt(self.total if name == "total" else self.terms()[name])


def _k_states(state):
    """归一化逐 k 输入（``coefficients`` / ``occupation`` / ``g_shifted`` / ``k_weight``）。"""
    states = []
    for entry in state["k_states"]:
        occupation = np.asarray(entry["occupation"], dtype=np.float64)
        coefficients = np.asarray(entry["coefficients"], dtype=np.complex128)
        g_shifted = np.asarray(entry["g_shifted"], dtype=np.float64)
        if coefficients.shape != (occupation.size, g_shifted.shape[0]):
            raise ValueError(
                f"coefficients shape {coefficients.shape} does not match "
                f"(occupation {occupation.size}, sphere {g_shifted.shape[0]})")
        states.append({
            "coefficients": coefficients,
            "occupation": occupation,
            "g_shifted": g_shifted,
            "k_weight": float(entry.get("k_weight", 1.0)),
        })
    return states


def _sphere(state, cutoff):
    """参考 G 球（球内，Bohr⁻¹）：显式 ``g_cart`` 优先，否则按 :func:`enumerate_planewaves`。"""
    if "g_cart" in state:
        return np.asarray(state["g_cart"], dtype=np.float64)
    if "cell" not in state:
        raise ValueError("stress state needs 'g_cart' (sphere) or 'cell' + 'cutoff'")
    pws = enumerate_planewaves(np.asarray(state["cell"], np.float64), float(cutoff))
    return np.asarray(pws["g_cart"][pws["sphere_index"]], dtype=np.float64)


def _density_in_g(state, g_cart, cutoff):
    """``ρ(G)``（球内）：显式 ``rho_g`` 优先，否则由 ``rho_grid`` 按 FFT 归一约定变换。"""
    if "rho_g" in state:
        return np.asarray(state["rho_g"], dtype=np.complex128)
    if "rho_grid" not in state:
        raise ValueError("stress state needs 'rho_g' (sphere) or 'rho_grid' (real-space grid)")
    pws = enumerate_planewaves(np.asarray(state["cell"], np.float64), float(cutoff))
    if g_cart.shape[0] != pws["sphere_index"].size:
        raise ValueError(
            f"g_cart has {g_cart.shape[0]} points, sphere expects {pws['sphere_index'].size}")
    spectrum = fft_grid_to_g(np.asarray(state["rho_grid"], np.float64), pws["grid_shape"])
    return spectrum[pws["sphere_index"]]


def _vxc_in_g(state, g_cart, cutoff):
    """``v_xc(G)``（球内）：NLCC 项的自变量，由 ``ρ_total = ρ_val + ρ_core`` 的 PZ 势 FFT 得。

    本约定（v_xc 恒 LDA-PZ）与力侧（泛函场）在 pbe 下口径不同；pbe/nspin2 + NLCC 应力组合
    已在 session staging 入口显式拒（I55c），泛函跟随路线见 future-plans FP-04（未来 ADR）。
    """
    total = np.asarray(state["rho_grid"], dtype=np.float64)
    if state.get("rho_core_grid") is not None:
        total = total + np.asarray(state["rho_core_grid"], dtype=np.float64)
    _, vxc = calc_exc_vxc_lda_pz(total)
    pws = enumerate_planewaves(np.asarray(state["cell"], np.float64), float(cutoff))
    if g_cart.shape[0] != pws["sphere_index"].size:
        raise ValueError(
            f"g_cart has {g_cart.shape[0]} points, sphere expects {pws['sphere_index'].size}")
    return fft_grid_to_g(np.asarray(vxc, np.float64), pws["grid_shape"])[pws["sphere_index"]]


def _local_radial(state):
    """局域赝势径向表（``r·V_loc`` / Bohr / 积分权重 / Z ⇒ ``short_range`` 两条积分表 + α_Z）。"""
    radius = np.asarray(state["grid_radius"], dtype=np.float64)
    weights = np.asarray(state["grid_weights"], dtype=np.float64)
    local_radial = np.asarray(state["local_radial"], dtype=np.float64)
    charge = float(state["valence_charge"])
    short_range = radius * local_radial + charge * _erf(radius)
    return _LocalRadial(
        radius=radius,
        integrand=short_range * radius * weights,
        derivative_integrand=short_range * radius * radius * weights,
        #: G = 0 的有限分量（**不含 erf**，与 ``calc_vloc`` 逐字一致）。
        alpha_zero=float(np.sum(radius * (radius * local_radial + charge) * weights)),
        valence_charge=charge,
    )


def _structure_factor(state, g_cart):
    """``S(G)``：显式给出优先，否则由 ``positions`` 算（局域/NLCC 项的自变量）。"""
    if state.get("structure_factor") is not None:
        return np.asarray(state["structure_factor"], dtype=np.complex128)
    return calc_structure_factor(g_cart, state["positions"])


def calc_stress_analytic(state: Mapping[str, Any]) -> StressAnalytic:
    """七项解析应力总装（``nspin ∈ {1, 2}`` / ``xc ∈ {lda_pz, pbe}`` / NCPP，任意物种数；
    Hartree/Bohr³，拉伸为正）。

    ``state`` 是普通 mapping（纯 numpy 入参；生产路径见 :func:`stress_state_from_reference`）。
    **可选键缺失即跳过对应项并留零矩阵**（单项对照可只喂该项输入，见各键后缀）：

    - ``volume``：晶胞体积（Bohr³）；缺省取 ``|det cell|``。几乎所有项都需要。
    - ``cell``：``(3, 3)`` 晶格矢量（行，**Bohr**）——只在需要枚举 G 球/构造 Ewald 时必需。
    - ``positions``：``(natom, 3)`` 离子坐标（**Bohr**；分数坐标不随应变 ⇒ 应力无位移项）[④⑤⑥⑦]。
    - ``species``：**多物种**分支的逐物种表列表（局域径向 / KB 投影子 / 可选芯密度；契约见
      :mod:`adm.scf.stress_multispecies` 的模块文档）。给出它时 ④⑤⑦ 由驱动层逐物种调核累加，
      扁平的单物种键必须缺席（混写即报错）；②③⑥ 与 ``g_cart``/``rho_g``/``charges`` 一律共享
      （它们在物理上就只依赖总密度与逐原子电荷）。缺省（无 ``species``）走单物种扁平键。
    - ``species_index``：``(natom,)`` 原子 → 物种下标（边界派生，恰好配 ``species`` 用）。
    - ``charges``：``(natom,)`` 逐原子价电荷 ``Z_κ``（无量纲）[⑥]。
    - ``cutoff``：动能截断（**Hartree**），枚举参考 G 球 / Ewald 球 / α [②④⑤⑥⑦]。
    - ``g_cart``：``(ng, 3)`` 参考 G 球（球内）；缺省按 ``enumerate_planewaves`` [②④⑦]。
    - ``rho_g``：``(ng,)`` 复价密度 ``ρ(G) = (1/Ω)∫ρe^{−iGr}``（球序同 ``g_cart``）；缺省由
      ``rho_grid`` 经 FFT 得 [②④]。
    - ``rho_grid``：``(npt,)`` 实空间价密度（Bohr⁻³，C-order 展平 FFT 网格）[③]。
    - ``xc``：``"lda_pz"``（缺省）或 ``"pbe"``；后者让 ③ 走 GGA（对角 + 通量）[③]。
    - ``rho_spin_grid``：``(npt, nspin)`` 逐通道价密度（``nspin=2`` 共线自旋）[③]；给出即走
      自旋 per-channel 对角项（物种无关）。
    - ``xc_energy`` / ``rho_vxc_integral``：参考 SCF 的 ``E_xc`` 与 ``Σ_s∫v_xc^s·ρ_s``（Hartree）；
      给出即**直接用**（与 run_scf 能量项同源），缺则由同一批势核从密度现算 [③]。
    - ``grid_g_cart`` / ``grid_shape``：**全网格**倒格矢与 FFT 形状（GGA 通量场的谱梯度入参；
      与球内 ``g_cart`` 不同）[③]。
    - ``rho_core_grid``：``(npt,)`` NLCC 芯密度（**体**密度 Bohr⁻³，只进 XC 与 ⑦）。
    - ``structure_factor``：``(ng,)`` 单位权重 ``S(G)``；缺省由 ``positions`` 算 [④⑦]。
    - ``vxc_g``：``(ng,)`` ``v_xc(G)`` [⑦]；缺省由 ``ρ_total`` 的 PZ 势 FFT 得。
    - ``grid_radius`` / ``grid_weights`` / ``local_radial`` / ``valence_charge``：局域赝势径向表
      （``r·V_loc`` Hartree、Bohr、积分权重）与 Z [④⑦]。
    - ``core_radial``：``(nmesh,)`` NLCC 体密度 ρ_c ⇒ 决定 ⑦。
    - ``beta_radial`` / ``angular_momenta`` / ``projector_coupling``：KB 投影子（r·β、l、``D_ij``
      Hartree）⇒ 决定 ⑤。
    - ``k_states``：逐 k dict 序列，每项 ``coefficients``（``(nb, ngk)``，``Σ_G|c|² = 1``）、
      ``occupation``（``(nb,)``，含自旋简并、**未**乘 k 权重）、``g_shifted``（``(ngk, 3)`` =
      ``G+k``）、``k_weight``（该 k 的权重）[①⑤]。
    - ``ewald``：:func:`ewald_reference` 的 dict；缺省由 ``cell``/``positions``/``charges``/
      ``cutoff`` 内部构造 [⑥]。

    Returns
        :class:`StressAnalytic`：七项 ``(3, 3)`` + ``total`` + ``voigt(name)``。

    Raises
        ValueError: 形状不符，或缺某项必需的输入（``cell``/``rho_g``/``positions``…）。
    """
    if "volume" in state:
        volume = float(state["volume"])
    else:
        volume = float(abs(np.linalg.det(np.asarray(state["cell"], dtype=np.float64))))
    cutoff = float(state["cutoff"])
    k_states = _k_states(state)
    has_density = "rho_g" in state or "rho_grid" in state
    g_cart = _sphere(state, cutoff) if (
        has_density or "core_radial" in state or "species" in state) else None
    rho_g = _density_in_g(state, g_cart, cutoff) if has_density else None

    terms = {name: np.zeros((3, 3)) for name in TERM_NAMES}
    xc_flux = np.zeros((3, 3))
    terms["kinetic"] = calc_stress_kinetic_analytic(k_states, volume)
    if rho_g is not None:
        terms["hartree"] = calc_stress_hartree_analytic(rho_g, g_cart, volume)
    if "rho_grid" in state:
        if state.get("xc", "lda_pz") != "lda_pz" or state.get("rho_spin_grid") is not None:
            # ③ 自旋/GGA：对角（per-channel）+ GGA 通量，核与组装见 stress_xc_spin。
            from .stress_xc_spin import calc_stress_xc_terms

            terms["xc"], xc_flux = calc_stress_xc_terms(state, volume)
        else:
            terms["xc"] = calc_stress_xc_analytic(
                state["rho_grid"], volume, state.get("rho_core_grid"))
    if "species" in state:
        # 多物种：④⑤⑦ 由驱动层逐物种调同一批分项核再累加（kernel 零改，见 stress_multispecies）。
        from .stress_multispecies import calc_stress_species_terms

        terms.update(calc_stress_species_terms(
            state, g_cart, rho_g, k_states, volume, cutoff))
    if "local_radial" in state and rho_g is not None:
        terms["local"] = calc_stress_local_analytic(
            g_cart, rho_g, _structure_factor(state, g_cart), _local_radial(state), volume)
    if "beta_radial" in state:
        angular_momenta = [int(value) for value in state["angular_momenta"]]
        beta_radial = np.asarray(state["beta_radial"], dtype=np.float64)
        terms["nonlocal_kb"] = calc_stress_nonlocal_analytic(
            k_states,
            ([{"radial": beta_radial[index], "angular_momentum": angular_momenta[index]}
              for index in range(len(angular_momenta))],
             np.asarray(state["projector_coupling"], dtype=np.float64),
             np.asarray(state["positions"], dtype=np.float64),
             np.asarray(state["grid_radius"], dtype=np.float64),
             np.asarray(state["grid_weights"], dtype=np.float64),
             angular_momenta),
            volume,
        )
    ewald = state.get("ewald")
    if ewald is None and "charges" in state and "cell" in state:
        ewald = ewald_reference(state["cell"], state["positions"], state["charges"], cutoff, volume)
    if ewald is not None:
        terms["ewald"] = calc_stress_ewald_analytic(ewald)
    if "core_radial" in state:
        radius = np.asarray(state["grid_radius"], dtype=np.float64)
        weights = np.asarray(state["grid_weights"], dtype=np.float64)
        core_radial = np.asarray(state["core_radial"], dtype=np.float64)
        core = _CoreRadial(
            radius=radius,
            integrand_zero=radius * radius * core_radial * weights,
            integrand_one=radius**3 * core_radial * weights,
        )
        vxc_g = state.get("vxc_g")
        if vxc_g is None:
            vxc_g = _vxc_in_g(state, g_cart, cutoff)
        vxc_g = np.asarray(vxc_g, dtype=np.complex128)
        structure_factor = _structure_factor(state, g_cart)
        energy = calc_stress_nlcc_core_energy(g_cart, vxc_g, structure_factor, core)
        terms["nlcc"] = calc_stress_nlcc_analytic(
            g_cart, vxc_g, structure_factor, core, energy, volume)
    return StressAnalytic(volume=volume, xc_flux=xc_flux, **terms)


def stress_state_from_reference(session, reference, *, use_nlcc=None, rho_core_grid=None) -> dict:
    """从 **Session 视图 + 参考 SCF 结果** 组装 :func:`calc_stress_analytic` 的 ``state``。

    backend-agnostic（threads / mpi / gpu 同一视图面；只读视图、不写驻留、不重跑 SCF），为 4b
    的驻留绑定铺路：应力与力共享**同一份**收敛参考态直到最后一层微分才分叉
    （``∂/∂τ = −iG`` vs ``∂/∂ε = −2q_iq_j``）。

    Args
        session: :class:`adm.session.Session`（其 ``setup`` 已由参考 SCF 驱动做过）。只读
            ``volume`` / ``lattice`` / ``positions`` / ``charges`` / ``rho_g`` / ``rho_grid`` /
            ``wfc(ik)`` / ``g_shifted(ik)`` 与密度布局桥（``density_rows``/``density_g_rows``）。
        reference: :func:`adm.session.reference_scf`（或 ``run_scf``，同键 dict）的返回：取
            ``config``（pp_paths/cutoff）、``occupation``、``kpoints`` 权重。
        use_nlcc: 参考 SCF 是否把芯密度叠加进 XC 输入密度。``False`` ⇒ 本 state **不含** ⑦
            （与 SCF 的 XC 输入密度一致）；``True`` ⇒ 必须同时给 ``rho_core_grid``；``None``
            （缺省）只在赝势无 ``PP_NLCC`` 段时可用，否则报错（不猜）。
        rho_core_grid: ``(npt,)`` 芯密度（实空间 **C-order**，Bohr⁻³，caller-owned；与
            ``adm.session.init_rho_from_atomic`` 填出的缓冲同一量）。

    Returns
        可直接喂 :func:`calc_stress_analytic` 的 ``state``（纯 numpy；Bohr / Hartree）。
        **单物种**回落既有扁平键（10 个键，逐位不变）；**多物种**给 ``species``（逐物种表列表）+
        ``species_index``，其余键（``cell``/``positions``/``charges``/``rho_g``/``rho_grid``/
        ``k_states``…）两种口径相同。

    **自旋 / GGA**（``rho_spin`` 非 None 或 ``xc != lda_pz``）：驻留视图仍限 ``nspin=1`` /
    ``lda_pz``（``reference_scf`` 的边界），自旋波函数与逐通道密度不在 Session 视图上，故本函数
    **转调** :func:`adm.scf.stress_run_scf.stress_state_from_result`（同一 ``state`` 契约，参考侧
    改由 ``run_scf`` + :func:`adm.scf.stress_run_scf.reference_scf_with_wfc` 捕获的球内波函数
    提供，键 ``reference["wavefunctions"]``）。两条路径的 ④⑤⑦ 表与 ``state`` 键集合同源。

    Raises
        NotImplementedError: ``use_nlcc`` 与芯密度不自洽。
        ValueError: 自旋/GGA 参考态缺 ``wavefunctions``（无法凭空造出逐通道波函数）。
    """
    from adm.io import read_upf
    from adm.session._layout import density_g_rows, density_rows, gather_rows

    from .stress_multispecies import flat_species_tables, species_tables_list

    config = reference["config"]
    pseudopotentials = [read_upf(path) for path in config["pp_paths"]]
    if use_nlcc and rho_core_grid is None:
        raise NotImplementedError(
            "use_nlcc=True 需要 caller-owned rho_core_grid（Session 视图没有芯密度槽位）")
    if use_nlcc is None and any(
        pseudopotential["nlcc"] is not None for pseudopotential in pseudopotentials
    ):
        raise NotImplementedError(
            "赝势带 PP_NLCC：请显式声明参考 SCF 的 NLCC 口径（use_nlcc=False，或 "
            "use_nlcc=True + rho_core_grid），本适配器不猜 SCF 的 XC 输入密度")
    if reference.get("rho_spin") is not None or str(config.get("xc", "lda_pz")) != "lda_pz":
        from .stress_run_scf import stress_state_from_result

        if reference.get("wavefunctions") is None:
            raise ValueError(
                "自旋/GGA 参考态需要球内波函数：请用 "
                "adm.scf.stress_run_scf.reference_scf_with_wfc 跑参考 SCF（它把捕获的波函数放进 "
                "result['wavefunctions']）——reference_scf 的驻留视图仍限 nspin=1 / lda_pz")
        return stress_state_from_result(
            reference, reference["wavefunctions"], use_nlcc=bool(use_nlcc))
    #: 视图的 ``lattice``/``positions`` 在 C++ 侧是展平行主序（docstring 写 ``(3, 3)``），
    #: 读侧统一 reshape——两种形状都能吃，不赌某条 backend 的具体展平约定。
    cell = np.asarray(session.lattice(), dtype=np.float64).reshape(3, 3)
    charges = np.asarray(session.charges(), dtype=np.float64).ravel()
    positions = np.asarray(session.positions(), dtype=np.float64).reshape(charges.size, 3)
    cutoff = float(config["cutoff_hartree"])
    pws = enumerate_planewaves(cell, cutoff)
    index = np.asarray(pws["sphere_index"])
    npt = int(pws["npt"])
    rho_g_full = np.zeros(npt, dtype=np.complex128)
    rho_g_full[np.asarray(density_g_rows(session))] = np.asarray(session.rho_g())
    rho_grid_full = np.asarray(
        gather_rows(np.asarray(session.rho_grid(), dtype=np.float64), density_rows(session)),
        dtype=np.float64,
    )
    occupations = reference["occupation"]
    if not isinstance(occupations, (list, tuple)):
        occupations = [occupations]
    k_weights = np.asarray(reference["kpoints"]["weights"], dtype=np.float64)
    state = {
        "cell": cell,
        "positions": positions,
        "charges": charges,
        "cutoff": cutoff,
        "volume": float(session.volume),
        "g_cart": np.asarray(pws["g_cart"][index], dtype=np.float64),
        "rho_g": rho_g_full[index],
        "rho_grid": rho_grid_full,
        "k_states": [
            {
                "coefficients": np.asarray(session.wfc(ik), dtype=np.complex128),
                "occupation": np.asarray(occupations[ik], dtype=np.float64),
                "g_shifted": np.asarray(session.g_shifted(ik), dtype=np.float64),
                "k_weight": float(k_weights[ik]),
            }
            for ik in range(len(occupations))
        ],
    }
    if len(pseudopotentials) == 1:
        # 单物种：扁平键（既有契约逐位不变；``core_radial`` 只在 use_nlcc 且该赝势有 PP_NLCC 时出现）。
        state.update(flat_species_tables(pseudopotentials[0], use_nlcc=bool(use_nlcc)))
    else:
        # 多物种（ADR-0033）：逐物种表 + 边界派生的 species_index；④⑤⑦ 由驱动层逐物种调核累加。
        state["species"] = species_tables_list(pseudopotentials, use_nlcc=bool(use_nlcc))
        state["species_index"] = np.asarray(config["species_index"], dtype=np.int64)
    if use_nlcc:
        state["rho_core_grid"] = np.asarray(rho_core_grid, dtype=np.float64)
    return state
