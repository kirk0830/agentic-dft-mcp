"""生成 C++ 解析应力**总装**（七项求和）的 Python 有限差分 + 解析双基准。

被测实现：``include/adm/scf/stress.h`` 的 ``calc_stress_total``（第六子卡，收官）。

本生成器的**唯一新增物理**是「七项能量加在一起」这一件事；各分项能量函数直接复用
此前五个生成器（``gen_stress_golden`` / ``_local_`` / ``_nlcc_`` / ``_ewald_`` /
``_nonlocal_``）的**同一份**实现，从而保证总 FD 与逐分项 FD 用完全相同的中间量口径
（同一 ``ρ(G)`` / ``ρ(r)`` / ``v_xc`` / ``ψ_nk`` / ``f_nk`` / ``S(G)`` / ``V_loc`` /
``ρ_c`` / Ewald pair 列表与 α / KB 投影子与 C）。本脚本只做**加和**与**对总能量的
独立前向 FD**，不重新实现任何分项公式。

    总应力  σ_total = Σ_k w_k·[σ_kinetic(k) + σ_nonlocal(k)]
                      + σ_hartree + σ_xc + σ_local + σ_nlcc + σ_ewald

总能量（FD 的唯一入口；固定参考 G 集合 / pair 列表 / α / 波函数系数 / 径向表，只做仿射
变形 ``G(ε) = (1+ε)^{-T}G``、``Ω(ε) = det(1+ε)Ω₀``、``ρ → ρ/det``、pair 矢量 ``d → (1+ε)d``、
KB 的 ``q → (1+ε)^{-T}q`` 与 ``R_a → (1+ε)R_a``）：

    E_total(ε) = Σ_k w_k·[E_kin,k(ε) + E_nl,k(ε)]
                 + E_H(ε) + E_xc(ε) + E_loc(ε) + E_cc(ε) + E_ewald(ε)

**约定一致性钉死（本卡核心）**：动能用归一化系数 c（``E_kin = ½Σf|c|²|q|²``，**无显式 1/Ω**），
非局域用 bare ``becp = c†P``（``E_nl = (1/Ω)ΣC|becp|²``，**显式 1/Ω**）。两者逐分项自洽，
但「七项求和是否约定一致」只能由**总 FD** 判定。生成器因此同时写出三种错总应力：

  * ``kinetic_scale_wrong``：把动能按「也应带 1/Ω」统一 ⇒ 多乘 1/Ω（差 (1/Ω−1)·σ_kin）；
  * ``nonlocal_scale_wrong``：把非局域按「不该多除 Ω」统一 ⇒ 去掉 1/Ω（差 (Ω−1)·σ_nl）；
  * 以及漏项（漏 Ewald）、错 k 权重（w_k≡1）、重复计数（Hartree 加两次）、翻 Ewald 符号。
C++ 测试永久断言它们与总 FD 的差远大于容差，而正确值落在容差内。

FD 约定与五个分项生成器逐字一致（ASE 半入口径）：
    ε_ij = ε_ji = strain/2,   σ_ij = [E(+strain) − E(−strain)] / (2·strain·Ω₀)
步长 h = 1e-4：总能量含 Ewald 背景项 ∝ 1/det（三阶曲率 O(h²)），h = 1e-3 的截断误差
~1e-7，1e-4 降到 ~1e-9（实测见 tests/data/stress_total/README.md）。

输出 ``tests/data/stress_total/<case>.txt``（全局数组；C++ 测试按 rank 切块，一份文件服务
P = 1/2/4）。用法（仓库根目录）：

    micromamba run -n abk-py python tools/gen_stress_total_golden.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))
sys.path.insert(0, str(REPO_ROOT / "tools"))

from adm.io import read_upf  # noqa: E402
from adm.scf.planewave import enumerate_planewaves, enumerate_planewaves_at_k  # noqa: E402
from adm.scf.potential import calc_exc_vxc_lda_pz, calc_structure_factor  # noqa: E402

import gen_stress_golden as basic  # noqa: E402
import gen_stress_ewald_golden as ewaldterm  # noqa: E402
import gen_stress_local_golden as localterm  # noqa: E402
import gen_stress_nlcc_golden as nlccterm  # noqa: E402
import gen_stress_nonlocal_golden as nlterm  # noqa: E402

OUTPUT_DIR = REPO_ROOT / "tests" / "data" / "stress_total"
UPF_PATH = REPO_ROOT / "tests" / "data" / "Si.pz-n-nc.UPF"

STRAIN_COMPONENTS = basic.STRAIN_COMPONENTS
SEED = 20261206
#: 总 FD 步长（比逐分项更小：总能量含 Ewald 背景项的 1/det 三阶曲率，见模块 docstring）。
FD_STEP = 1.0e-4


def cubic_cell():
    return 8.0 * np.eye(3)


def triclinic_cell():
    return np.array([[4.0, 0.0, 0.0], [0.6, 5.0, 0.0], [0.2, 0.4, 6.5]])


def single_atom_cell():
    """单原子大胞：对角相等、非对角 0；库仑尾与 Ewald 背景占比更显著。"""
    return 10.0 * np.eye(3)


def origin_positions(_cell):
    return np.zeros((1, 3))


def cesium_positions(cell):
    """{0,(½,½,½)}：立方点群封闭（与 gen_stress_nonlocal_golden 的对称用例同位置）。"""
    return np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]]) @ cell


def triclinic_positions(cell):
    fractional = np.array([[0.0, 0.0, 0.0], [0.173, 0.361, 0.529], [0.611, 0.107, 0.883]])
    return fractional @ cell


#: 三个用例：一般三斜（两 k 点、非均匀权重，钉死 k 权重）＋立方对称（对角相等/非对角 0）＋
#: 单原子大胞（非对角 0、库仑尾主导）。
CASES = (
    {
        "name": "triclinic_general",
        "cell": triclinic_cell,
        "cutoff": 8.0,
        "positions": triclinic_positions,
        "charges": (4.0, 4.0, 4.0),
        "wavevectors": ((0.23, 0.41, -0.19), (-0.37, 0.11, 0.28)),
        "k_weights": (0.7, 0.3),
        "kind": "random",
        "bands": 3,
        "envelope": 0.1,
        "occupation": (0.85, 0.4, 0.0),
        "symmetric": False,
    },
    {
        "name": "cubic_symmetric",
        "cell": cubic_cell,
        "cutoff": 8.0,
        "positions": cesium_positions,
        "charges": (4.0, 4.0),
        "wavevectors": ((0.0, 0.0, 0.0),),
        "k_weights": (1.0,),
        "kind": "cubic",
        "bands": 3,
        "envelope": 0.05,
        "occupation": 4.0,
        "symmetric": True,
    },
    {
        "name": "single_atom_large",
        "cell": single_atom_cell,
        "cutoff": 8.0,
        "positions": origin_positions,
        "charges": (4.0,),
        "wavevectors": ((0.0, 0.0, 0.0),),
        "k_weights": (1.0,),
        "kind": "isotropic",
        "bands": 1,
        "envelope": 0.02,
        "occupation": 8.0,
        "symmetric": True,
    },
)


def voigt(matrix):
    return basic.voigt(matrix)


class KState:
    """一个 k 点的固定参考量：q 球、系数/占据、KB 参考对象与解析动能应力。"""

    def __init__(self, case, upf, planewaves, volume, rho_slab, positions, wavevector,
                 weight, rng):
        sphere = enumerate_planewaves_at_k(
            planewaves["integer_triples"], planewaves["g_cart"], case["cutoff"], wavevector
        )
        self.q_cart = np.asarray(sphere["gk_cart"], dtype=np.float64)
        bare_q = np.asarray(planewaves["g_cart"][planewaves["sphere_index"]], dtype=np.float64)
        self.coefficients, self.occupation = nlterm.wavefunctions(case, self.q_cart, rng)
        # KB 参考（与 gen_stress_nonlocal_golden 同一 CaseReference：P/C 分解、能量与解析式）。
        self.reference = nlterm.CaseReference(
            upf, case, self.q_cart, positions, bare_q, volume, self.coefficients, self.occupation
        )
        self.weight = float(weight)
        self.rho_slab = rho_slab

    def kinetic_analytic(self):
        """动能的 numpy 解析值：复用 basic.analytic_stress 的动能分支（不重写公式）。"""
        surrogate = {
            "occupation": self.occupation,
            "coefficients": self.coefficients,
            "q_vectors": self.q_cart,
            "volume": self.reference.volume,
            "g_vectors": self.q_cart,
            "rho_g": np.zeros(self.q_cart.shape[0], dtype=np.complex128),
        }
        matrix = basic.analytic_stress(surrogate, self.rho_slab)[0]
        return voigt(matrix)

    def nonlocal_analytic(self):
        stress, _, _ = self.reference.analytic()
        return np.asarray(stress, dtype=np.float64)

    def kinetic_energy(self, factor):
        return basic.kinetic_energy(self.coefficients, self.occupation,
                                    basic.deform(self.q_cart, factor))

    def nonlocal_energy(self, factor):
        return self.reference.energy_at(factor)


class CaseState:
    """一个 case 的全部固定参考量与总能量/解析总应力。"""

    def __init__(self, case, upf, radius, weights, local_radial, core_radial):
        self.case = case
        cell = np.asarray(case["cell"](), dtype=np.float64)
        self.positions = np.asarray(case["positions"](cell), dtype=np.float64)
        self.charges = np.asarray(case["charges"], dtype=np.float64)
        planewaves = enumerate_planewaves(cell, case["cutoff"])
        self.volume = float(planewaves["volume"])
        sphere_index = np.asarray(planewaves["sphere_index"], dtype=np.int64)
        self.g_cart = np.asarray(planewaves["g_cart"][sphere_index], dtype=np.float64)
        g_squared = np.einsum("gi,gi->g", self.g_cart, self.g_cart)
        rng = np.random.default_rng(SEED + int(case["cutoff"] * 100))
        if case["symmetric"]:
            self.rho_g = (0.05 / (1.0 + g_squared)).astype(np.complex128)
            self.vxc_g = (1.0 / (1.0 + g_squared)).astype(np.complex128)
        else:
            self.rho_g = 0.02 * (rng.normal(size=g_squared.size)
                                 + 1j * rng.normal(size=g_squared.size))
            self.vxc_g = 0.2 * (rng.normal(size=g_squared.size)
                                + 1j * rng.normal(size=g_squared.size))
        self.structure_factor = np.asarray(
            calc_structure_factor(self.g_cart, self.positions), dtype=np.complex128
        )
        self.rho_slab = basic.density_slab(512)
        self.exc_energy, vxc = calc_exc_vxc_lda_pz(self.rho_slab)
        self.vxc_slab = np.asarray(vxc, dtype=np.float64)
        self.exchange_correlation_energy = basic.xc_energy(self.rho_slab, self.volume)
        self.vxc_rho_integral = float(
            self.volume / self.rho_slab.size * np.sum(self.vxc_slab * self.rho_slab)
        )
        self.hartree_energy = basic.hartree_energy(self.rho_g, self.g_cart, self.volume)
        self.radial = localterm.RadialReference(
            radius, weights, local_radial, float(upf["z_valence"]), self.volume
        )
        self.local_energy = localterm.reference_energy(
            self.g_cart, self.rho_g, self.structure_factor, self.radial
        )
        self.core = nlccterm.CoreReference(radius, weights, core_radial, self.volume)
        self.nlcc_energy = self.core.energy(
            self.g_cart, self.vxc_g, self.structure_factor
        )
        # Ewald（独立 G 球 / pair 列表 / α，与分项卡同一选择规则）。
        ewald_g, ewald_g2 = ewaldterm.g_sphere(cell, case["cutoff"])
        ewald_s = np.asarray(
            ewaldterm.charge_structure_factor(ewald_g, self.positions, self.charges),
            dtype=np.complex128,
        )
        g_max = np.sqrt(2.0 * float(case["cutoff"]))
        self.alpha = ewaldterm._select_alpha(float(self.charges.sum()), g_max)
        pairs = ewaldterm.pair_list(cell, self.positions, self.charges, self.alpha)
        self.ewald_g = ewald_g
        self.ewald_g_squared = ewald_g2
        self.ewald_s = ewald_s
        self.ewald = ewaldterm.EwaldReference(
            ewald_g, ewald_g2, ewald_s, self.alpha, self.volume, self.charges, pairs
        )
        self.pairs = pairs
        # 每 k 点（kb 参考需要原子位置，故先建对象再 bind）。
        self.k_states = []
        for index, (wavevector, weight) in enumerate(
            zip(case["wavevectors"], case["k_weights"])
        ):
            rng_k = np.random.default_rng(SEED + 7919 * (index + 1))
            state = KState(case, upf, planewaves, self.volume, self.rho_slab, self.positions,
                           wavevector, weight, rng_k)
            self.k_states.append(state)
        self.k_weights = np.asarray(case["k_weights"], dtype=np.float64)

    # ------------------------------------------------------------------ 解析总应力
    def analytic_kinetic(self):
        return np.stack([state.kinetic_analytic() for state in self.k_states])

    def analytic_nonlocal(self):
        return np.stack([state.nonlocal_analytic() for state in self.k_states])

    def analytic_global(self):
        # Hartree/XC 的 numpy 解析式复用 basic.analytic_stress 的对应分支（surrogate 只喂
        # 真实 ρ(G)/ρ(r) 与空波函数；动能分支为零、被丢弃），避免在本脚本重写公式。
        surrogate = {
            "occupation": np.zeros(1),
            "coefficients": np.zeros((1, 1), dtype=np.complex128),
            "q_vectors": np.zeros((1, 3)),
            "volume": self.volume,
            "g_vectors": self.g_cart,
            "rho_g": self.rho_g,
        }
        _, hartree, exchange_correlation = basic.analytic_stress(surrogate, self.rho_slab)
        local = voigt(localterm.analytic_stress(
            self.g_cart, self.rho_g, self.structure_factor, self.local_energy, self.radial))
        nlcc = voigt(nlccterm.analytic_stress(
            self.g_cart, self.vxc_g, self.structure_factor, self.nlcc_energy, self.core))
        ewald = voigt(self.ewald.stress())
        return {
            "hartree": voigt(hartree),
            "exchange_correlation": voigt(exchange_correlation),
            "local": local,
            "nlcc": nlcc,
            "ewald": ewald,
        }

    def analytic_total(self):
        kinetic = self.analytic_kinetic()
        nonlocal_term = self.analytic_nonlocal()
        total = np.zeros(6)
        for index, weight in enumerate(self.k_weights):
            total += weight * (kinetic[index] + nonlocal_term[index])
        for term in self.analytic_global().values():
            total += term
        return total

    # ------------------------------------------------------------------ 总能量 / 总 FD
    def total_energy(self, factor):
        determinant = float(np.linalg.det(factor))
        total = 0.0
        for state, weight in zip(self.k_states, self.k_weights):
            total += weight * state.kinetic_energy(factor)
            total += weight * state.nonlocal_energy(factor)
        g_strained = basic.deform(self.g_cart, factor)
        total += basic.hartree_energy(self.rho_g / determinant, g_strained,
                                      self.volume * determinant)
        total += basic.xc_energy(self.rho_slab / determinant, self.volume * determinant)
        total += localterm.strained_energy(
            self.g_cart, self.rho_g, self.structure_factor, self.radial, factor)
        total += self.core.energy(self.g_cart, self.vxc_g, self.structure_factor, factor)
        total += self.ewald.energy(factor)
        return float(total)

    def finite_difference_total(self):
        component = np.zeros(6)
        identity = np.eye(3)
        for index, (rows, columns) in enumerate(STRAIN_COMPONENTS):
            plus = self.total_energy(identity + basic.strain_tensor((rows, columns), FD_STEP))
            minus = self.total_energy(identity - basic.strain_tensor((rows, columns), FD_STEP))
            component[index] = (plus - minus) / (2.0 * FD_STEP * self.volume)
        plus = self.total_energy(identity + FD_STEP * identity)
        minus = self.total_energy(identity - FD_STEP * identity)
        trace = (plus - minus) / (2.0 * FD_STEP * self.volume)
        return component, float(trace)


def wrong_totals(state, analytic_total, global_terms):
    """构造钉死用错总应力（只写数据，判定在 C++ 测试）。"""
    kinetic = state.analytic_kinetic()
    nonlocal_term = state.analytic_nonlocal()
    k_sum_kinetic = np.zeros(6)
    k_sum_nonlocal = np.zeros(6)
    k_sum_unweighted = np.zeros(6)
    for index, weight in enumerate(state.k_weights):
        k_sum_kinetic += weight * kinetic[index]
        k_sum_nonlocal += weight * nonlocal_term[index]
        k_sum_unweighted += kinetic[index] + nonlocal_term[index]
    global_sum = sum(global_terms.values())
    return {
        # 漏项：漏 Ewald。
        "missing_ewald": analytic_total - global_terms["ewald"],
        # 错 k 权重：w_k ≡ 1（不乘权重）。
        "unit_kweight": k_sum_unweighted + global_sum,
        # 重复计数：Hartree 加两次。
        "double_hartree": analytic_total + global_terms["hartree"],
        # 约定不一致：动能「补」1/Ω（把归一化 c 的口径误当需显式 1/Ω）。
        "kinetic_scale_wrong": analytic_total + (1.0 / state.volume - 1.0) * k_sum_kinetic,
        # 约定不一致：非局域「去掉」1/Ω（把 bare becp 的口径误当无需显式 1/Ω）。
        "nonlocal_scale_wrong": analytic_total + (state.volume - 1.0) * k_sum_nonlocal,
        # 翻某项符号：Ewald 整体取反。
        "ewald_flipped": analytic_total - 2.0 * global_terms["ewald"],
    }


def write_case(case, upf, radius, weights, local_radial, core_radial):
    state = CaseState(case, upf, radius, weights, local_radial, core_radial)
    global_terms = state.analytic_global()
    kinetic = state.analytic_kinetic()
    nonlocal_term = state.analytic_nonlocal()
    analytic_total = state.analytic_total()
    fd_total, trace_fd = state.finite_difference_total()
    variants = wrong_totals(state, analytic_total, global_terms)

    format_double = basic.format_double
    format_complex = basic.format_complex
    ng = state.g_cart.shape[0]
    ngk = [kstate.q_cart.shape[0] for kstate in state.k_states]
    nband = state.k_states[0].coefficients.shape[0]
    rank = state.k_states[0].reference.projectors.shape[1]
    nproj = upf["angular_momenta"].size
    channel = state.k_states[0].reference.coupling
    lines = [
        "version 1",
        f"case {case['name']}",
        "reference python_stress_total_finite_difference",
        f"impose_cubic {int(case['symmetric'])}",
        f"nk {len(state.k_states)}",
        f"nband {nband}",
        f"ng {ng}",
        f"nmesh {radius.size}",
        f"natom {state.positions.shape[0]}",
        f"nproj {nproj}",
        f"rank {rank}",
        f"npt {state.rho_slab.size}",
        f"volume {state.volume:.17g}",
        f"cutoff {case['cutoff']:.17g}",
        f"fd_step {FD_STEP:.17g}",
        f"alpha {state.alpha:.17g}",
        f"total_charge {float(state.charges.sum()):.17g}",
        f"charge_squares {float(np.sum(state.charges ** 2)):.17g}",
        f"valence_charge {float(upf['z_valence']):.17g}",
        "k_weights " + str(state.k_weights.size) + " " + format_double(state.k_weights),
        "k_ng " + " ".join(str(value) for value in ngk),
        "k_g_shifted "
        + format_double(np.concatenate([kstate.q_cart for kstate in state.k_states])),
        # 各 k 的 G 球大小可不同（k≠0 时球不对 G→−G 封闭），故逐 k 展平后拼接，
        # C++ 侧按 k_ng 前缀和切回每 k 的 (nband, ngk) 行主序布局。
        "k_wfc_bands " + format_complex(
            np.concatenate([kstate.coefficients.ravel() for kstate in state.k_states])),
        "k_occupation "
        + format_double(np.concatenate([kstate.occupation.ravel() for kstate in state.k_states])),
        "k_kb_overlap " + format_complex(
            np.concatenate([(kstate.reference.coefficients @ np.conj(kstate.reference.projectors))
                            .ravel() for kstate in state.k_states])),
        "g_cart " + format_double(state.g_cart),
        "rho_g " + format_complex(state.rho_g),
        "structure_factor " + format_complex(state.structure_factor),
        "vxc_g " + format_complex(state.vxc_g),
        "rho_slab " + format_double(state.rho_slab),
        "vxc_slab " + format_double(state.vxc_slab),
        "grid_radius " + format_double(radius),
        "grid_weights " + format_double(weights),
        "local_radial " + format_double(local_radial),
        "core_radial " + format_double(core_radial),
        "beta_radial " + format_double(upf["beta_radial"]),
        "angular_momenta " + " ".join(str(int(value)) for value in upf["angular_momenta"]),
        "projector_coupling " + format_double(upf["coupling"]),
        "channel_coupling " + format_double(channel),
        "atom_positions " + format_double(state.positions),
        f"hartree_energy {state.hartree_energy:.17g}",
        f"exchange_correlation_energy {state.exchange_correlation_energy:.17g}",
        f"vxc_rho_integral {state.vxc_rho_integral:.17g}",
        f"local_energy {state.local_energy:.17g}",
        f"nlcc_energy {state.nlcc_energy:.17g}",
        f"ewald_reciprocal_energy {state.ewald.reciprocal_energy():.17g}",
        "ewald_g_cart " + str(state.ewald_g.size) + " " + format_double(state.ewald_g),
        "ewald_g_squared " + str(state.ewald_g_squared.size) + " "
        + format_double(state.ewald_g_squared),
        "charge_structure_factor " + str(2 * state.ewald_s.size) + " "
        + format_complex(state.ewald_s),
        "pair_vectors " + str(state.pairs[0].size) + " " + format_double(state.pairs[0]),
        "pair_distances " + str(state.pairs[1].size) + " " + format_double(state.pairs[1]),
        "pair_charge_products " + str(state.pairs[2].size) + " " + format_double(state.pairs[2]),
        "analytic_kinetic " + format_double(kinetic.ravel()),
        "analytic_nonlocal " + format_double(nonlocal_term.ravel()),
        "analytic_hartree 6 " + format_double(global_terms["hartree"]),
        "analytic_exchange_correlation 6 " + format_double(global_terms["exchange_correlation"]),
        "analytic_local 6 " + format_double(global_terms["local"]),
        "analytic_nlcc 6 " + format_double(global_terms["nlcc"]),
        "analytic_ewald 6 " + format_double(global_terms["ewald"]),
        "analytic_total 6 " + format_double(analytic_total),
        "fd_total 6 " + format_double(fd_total),
        f"trace_fd_total {trace_fd:.17g}",
    ]
    for name, values in variants.items():
        lines.append(f"analytic_total_{name} 6 " + format_double(values))
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / f"{case['name']}.txt"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"wrote {path.relative_to(REPO_ROOT)}  (ng={ng}, ngk={ngk}, natom="
          f"{state.positions.shape[0]}, nk={len(state.k_states)}, alpha={state.alpha:.4g})")
    print(f"  max|analytic_total-fd_total| = {np.max(np.abs(analytic_total - fd_total)):.3e}")
    print(f"  trace analytic={np.sum(analytic_total[:3]):.12g} fd={trace_fd:.12g}")
    for name, values in variants.items():
        print(f"  max|{name:22s}-fd| = {np.max(np.abs(values - fd_total)):.3e}")
    if case["symmetric"]:
        spread = float(np.max(np.abs(analytic_total[:3] - analytic_total[0])))
        print(f"  cubic: diag spread={spread:.3e}, max|offdiag|="
              f"{np.max(np.abs(analytic_total[3:])):.3e}")
    return state


def main():
    upf = nlterm.read_nonlocal()
    radius, weights, local_radial, z_valence = localterm.read_radial()
    _, _, core_radial = nlccterm.read_core_radial()
    assert abs(z_valence - 4.0) < 1e-12, "本卡只做单物种 Si（Z=4）"
    pseudopotential = read_upf(UPF_PATH)
    upf["z_valence"] = float(pseudopotential["header"]["z_valence"])
    del pseudopotential
    for case in CASES:
        write_case(case, upf, radius, weights, local_radial, core_radial)
    return 0


if __name__ == "__main__":
    sys.exit(main())
