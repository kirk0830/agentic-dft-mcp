"""生成解析应力 **KB 非局域赝势项**（report ⑤，第五子卡）的 Python 有限差分 + 解析双基准。

被测实现：``include/adm/scf/stress.h`` 的 ``calc_stress_nonlocal``、``calc_kb_radial_derivative``、
``calc_kb_projector_derivative`` 与 ``calc_kb_projector_overlap``。

统一约定（σ = +(1/Ω)∂E/∂ε，拉伸正、Hartree、e2 = 1；与 stress-01..04 同一套）。固定参考胞
的 {G 集合, 波函数系数 c_nk, 占据 f_nk, 径向表, C}，只做仿射变形
``G(ε) = (1+ε)^{-T}G``、``Ω(ε) = det(1+ε)·Ω0``、``R_a(ε) = (1+ε)R_a``：

    E_k(ε) = (1/Ω(ε))·Σ_n f_nk·becp_n(ε)†·C·becp_n(ε)
    becp_n(ε) = Σ_G conj(P[G,a](ε))·c_nG,   P = 4π(−i)^l·Y_lm(q̂)·R_p(|q|)·e^{−i q·R_a}, q = G+k

**相位应变不变**（分数坐标固定 ⇒ q(ε)·R_a(ε) = q·R_a 精确不变），故 E 的应变依赖只经 |q| 与 Ω。

解析应力（本仓库 FD 已钉死的 NCPP 口径）：

    σ^nl_ij = −δ_ij·G_k/Ω² + (2/Ω²)·Σ_n f_nk·Σ_ab C_ab·Re[conj(dbecp^{ij}_{n,a})·becp_{n,b}]
    dP/dε_ij = 4π(−i)^l·e^{−i q·R_a}·[ (∂Y_lm/∂ε_ij)·R_p + Y_lm·R_p'(|q|)·(−q_i q_j/|q|) ]

**report ⑤ 的 −ε_nk·⟨β_a|β_b⟩ 项不进入 NCPP 应力**（本卡的核对结论）：它是超软赝势增强重叠
的应变项；本仓库的 NCPP 能量对固定系数 c 的应变导数没有它。生成器把「按同一括号归一化加上
该项」的错值写入 ``analytic_overlap``（``overlap_shift`` 是所加的 6 个分量），并打印它与独立
前向 FD 的差距——量级远大于判据，构成永久 TrapPinning 测试的证据。同理写入
``analytic_flipped``（通量整体取反）与 ``analytic_doubled``（通量错系数 4/Ω²）。

UPF 径向数据：Si 用例用 ``tests/data/Si.pz-n-nc.UPF``（s + p，l 各异），同 l 多投影子用例用
``tests/data/H.LDA.UPF``（ONCV，``l = [0, 0, 1]`` ⇒ rank = 5/原子）；两者都取
``nonlocal.beta``（r·β(r)）与 ``nonlocal.dij``（Hartree）、``mesh.r``/``mesh.rab``。本脚本文档中的
q / β 是物理记号，C++ 标识符用全称。

输出 ``tests/data/stress_nonlocal/<case>.txt``（全局数组；C++ 测试按 rank 切 G 行，一份文件服务
P = 1/2/4）。用法（仓库根目录）：

    micromamba run -n abk-py python tools/gen_stress_nonlocal_golden.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from adm.io import read_upf  # noqa: E402
from adm.scf.kb import calc_kb_operator  # noqa: E402
from adm.scf.hamiltonian_gpu import calc_kb_factorization  # noqa: E402
from adm.scf.planewave import enumerate_planewaves, enumerate_planewaves_at_k  # noqa: E402

OUTPUT_DIR = REPO_ROOT / "tests" / "data" / "stress_nonlocal"
UPF_PATH = REPO_ROOT / "tests" / "data" / "Si.pz-n-nc.UPF"
#: ONCV 的 H 赝势：**同 l 多投影子**（l = [0, 0, 1]，两个 s + 一个 p）⇒ rank = 5/原子，
#: 暴露「rank 漏乘 channel_projectors_l ⇒ ∂P 越界写」的列秩缺陷。
H_UPF_PATH = REPO_ROOT / "tests" / "data" / "H.LDA.UPF"

#: 与 C++ ``STRAIN_COMPONENTS`` 同序：xx/yy/zz/yz/xz/xy。
STRAIN_COMPONENTS = ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))
SEED = 20261206
FD_STEP = 1e-3
COULOMB_FACTOR = 4.0 * np.pi
HARMONIC_PREFACTOR = np.sqrt(3.0 / (4.0 * np.pi))
MAGNETIC_COMPONENT = {-1: 1, 0: 2, 1: 0}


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


def j1_prime(values):
    """j₁'(x) = j₀(x) − 2j₁(x)/x（x = 0 的极限 1/3）。"""
    argument = np.asarray(values, dtype=np.float64)
    result = np.empty_like(argument)
    zero = argument == 0.0
    result[zero] = 1.0 / 3.0
    nonzero = ~zero
    x = argument[nonzero]
    result[nonzero] = j0(x) - 2.0 * j1(x) / x
    return result


def read_nonlocal(upf_path):
    """UPF 的非局域数据：beta 径向表（r·β）+ l、D_ij（Hartree）、径向网格 r / rab。"""
    pseudopotential = read_upf(upf_path)
    nonlocal_data = pseudopotential["nonlocal"]
    beta_radial = np.stack(
        [np.asarray(entry["radial"], dtype=np.float64) for entry in nonlocal_data["beta"]], axis=0
    )
    angular_momenta = np.array(
        [int(entry["angular_momentum"]) for entry in nonlocal_data["beta"]], dtype=np.int64
    )
    return {
        "beta_radial": beta_radial,
        "angular_momenta": angular_momenta,
        "coupling": np.asarray(nonlocal_data["dij"], dtype=np.float64),
        "radius": np.asarray(pseudopotential["mesh"]["r"], dtype=np.float64),
        "weights": np.asarray(pseudopotential["mesh"]["rab"], dtype=np.float64),
    }


def betas_of(upf):
    return [
        {"radial": upf["beta_radial"][index], "angular_momentum": int(upf["angular_momenta"][index])}
        for index in range(upf["angular_momenta"].size)
    ]


def radial_tables(upf, q_norm):
    """R_p(|q|) 与 R_p'(|q|)：与 kb.h 同一条被积函数（rβ × r × rab），逐 q 求和。"""
    radius = upf["radius"]
    weights = upf["weights"]
    integrand = upf["beta_radial"] * radius * weights
    derivative_integrand = integrand * radius
    argument = np.outer(q_norm, radius)
    radial = np.empty((integrand.shape[0], q_norm.size))
    derivative = np.empty_like(radial)
    for projector, angular_momentum in enumerate(upf["angular_momenta"]):
        if angular_momentum == 0:
            radial[projector] = integrand[projector] @ j0(argument).T
            derivative[projector] = -(derivative_integrand[projector] @ j1(argument).T)
        elif angular_momentum == 1:
            radial[projector] = integrand[projector] @ j1(argument).T
            derivative[projector] = derivative_integrand[projector] @ j1_prime(argument).T
        else:
            raise NotImplementedError(f"l={angular_momentum} 未实现（高 l 需另立卡）")
    return radial, derivative


def build_projector_derivative(upf, positions, q_cart, radial, derivative, strain_row, strain_column):
    """∂P/∂ε_ij（(ng, rank)），列序与 calc_kb_factorization 完全一致：(l, m, atom, projector)。"""
    ng = q_cart.shape[0]
    q_norm = np.linalg.norm(q_cart, axis=1)
    safe_norm = np.where(q_norm > 0.0, q_norm, 1.0)
    unit_vectors = q_cart / safe_norm[:, None]
    valid = q_norm > 0.0
    angular_momenta = [int(value) for value in upf["angular_momenta"]]
    natom = positions.shape[0]
    # rank = natom·Σ_l channel_projectors_l·(2l+1)：同 l 多投影子（真实 H 的 l = [0, 0, 1]）
    # 时每个投影子各占一列，漏乘 channel_projectors 会让下面的列走查写出 result 之外。
    rank = natom * sum(
        angular_momenta.count(l) * (2 * l + 1) for l in sorted(set(angular_momenta))
    )
    result = np.zeros((ng, rank), dtype=np.complex128)
    atom_phases = [np.exp(-1j * (q_cart @ position)) for position in positions]
    column = 0
    for angular_momentum in sorted(set(angular_momenta)):
        projectors = [i for i, value in enumerate(angular_momenta) if value == angular_momentum]
        phase = (-1j) ** angular_momentum
        for magnetic in range(-angular_momentum, angular_momentum + 1):
            if angular_momentum == 0:
                harmonic = np.full(ng, 1.0 / np.sqrt(4.0 * np.pi))
                harmonic_derivative = np.zeros(ng)
            else:
                component = MAGNETIC_COMPONENT[magnetic]
                harmonic = HARMONIC_PREFACTOR * unit_vectors[:, component]
                delta = np.zeros(ng)
                if component == strain_column:
                    delta = -unit_vectors[:, strain_row]
                harmonic_derivative = HARMONIC_PREFACTOR * (
                    delta
                    + unit_vectors[:, component]
                    * unit_vectors[:, strain_row]
                    * unit_vectors[:, strain_column]
                )
            radial_argument = np.where(
                valid, -q_cart[:, strain_row] * q_cart[:, strain_column] / safe_norm, 0.0
            )
            for atom_phase in atom_phases:
                for projector in projectors:
                    value = 4.0 * np.pi * (
                        harmonic_derivative * radial[projector]
                        + harmonic * derivative[projector] * radial_argument
                    )
                    value = np.where(valid, value, 0.0)
                    result[:, column] = value * atom_phase * phase
                    column += 1
    return result


def becp_of(coefficients, projectors):
    """becp_{n,a} = Σ_G conj(P[G,a])·c_{nG}（(nb, rank)）。"""
    return coefficients @ np.conj(projectors)


def contraction(coefficients, projectors, coupling):
    """Σ_ab C_ab·conj(becp_a)·becp_b 的实部（逐带）。"""
    becp = becp_of(coefficients, projectors)
    return np.real(np.einsum("na,ab,nb->n", np.conj(becp), coupling, becp))


def strain_tensor(component, strain):
    rows, columns = component
    tensor = np.zeros((3, 3))
    if rows == columns:
        tensor[rows, columns] = strain
    else:
        tensor[rows, columns] = tensor[columns, rows] = 0.5 * strain
    return tensor


def voigt(matrix):
    return np.array([matrix[i, j] for i, j in STRAIN_COMPONENTS])


class CaseReference:
    """固定参考胞上的 P/C、becp、dbecp 与能量（解析与 FD **同一份**输入）。"""

    def __init__(self, upf, case, q_cart, positions, bare_q, volume, coefficients, occupation):
        self.upf = upf
        self.betas = betas_of(upf)
        self.case = case
        self.q_cart = q_cart
        self.positions = positions
        self.bare_q = bare_q
        self.volume = volume
        self.coefficients = coefficients
        self.occupation = occupation
        self.projectors, self.coupling = calc_kb_factorization(
            self.betas,
            upf["coupling"],
            positions,
            q_cart,
            upf["radius"],
            upf["weights"],
        )
        self.projectors = np.asarray(self.projectors, dtype=np.complex128)
        self.coupling = np.asarray(self.coupling, dtype=np.float64)
        self.radial, self.radial_derivative = radial_tables(upf, np.linalg.norm(q_cart, axis=1))
        bare_projectors, _ = calc_kb_factorization(
            self.betas, upf["coupling"], positions, bare_q, upf["radius"], upf["weights"]
        )
        bare_projectors = np.asarray(bare_projectors, dtype=np.complex128)
        self.projector_overlap = np.conj(bare_projectors).T @ bare_projectors

    def energy_at(self, factor):
        """E(ε)：(1/(Ω0·det))·Σ_n f_n·becp†C·becp（P 在变形后的 q / R 上重建）。"""
        q_cart = self.q_cart @ np.linalg.inv(factor)
        positions = self.positions @ factor
        projectors, _ = calc_kb_factorization(
            self.betas, self.upf["coupling"], positions, q_cart, self.upf["radius"], self.upf["weights"]
        )
        projectors = np.asarray(projectors, dtype=np.complex128)
        per_band = contraction(self.coefficients, projectors, self.coupling)
        determinant = float(np.linalg.det(factor))
        return float(self.occupation @ per_band / (self.volume * determinant))

    def energy_dense(self, q_cart, volume, positions):
        """稠密交叉：Σ_n f_n·c†·(1/Ω)·P·C·P†·c 与 calc_kb_operator 的 E 逐位比较。"""
        operator = calc_kb_operator(
            self.betas, self.upf["coupling"], positions, q_cart, self.upf["radius"],
            self.upf["weights"], volume,
        )
        per_band = np.real(
            np.einsum("ng,gh,nh->n", np.conj(self.coefficients), operator, self.coefficients)
        )
        return float(self.occupation @ per_band)

    def analytic(self, strain_rows=None, strain_columns=None):
        """dP/dε → dbecp → 应力（可选只算子集分量）。"""
        becp = becp_of(self.coefficients, self.projectors)
        energy = float(
            self.occupation @ np.real(np.einsum("na,ab,nb->n", np.conj(becp), self.coupling, becp))
        )
        stress = np.zeros(6)
        overlap_term = np.zeros(6)
        band_energy = np.sum(np.abs(self.coefficients) ** 2, axis=1)
        q_squared = np.einsum("gi,gi->g", self.q_cart, self.q_cart)
        eigenvalue = 0.5 * (np.abs(self.coefficients) ** 2 @ q_squared) / band_energy
        for index, (strain_row, strain_column) in enumerate(STRAIN_COMPONENTS):
            derivative = build_projector_derivative(
                self.upf, self.positions, self.q_cart, self.radial, self.radial_derivative,
                strain_row, strain_column,
            )
            dbecp = becp_of(self.coefficients, derivative)
            flux = self.occupation @ np.real(
                np.einsum("na,ab,nb->n", np.conj(dbecp), self.coupling, becp)
            )
            overlap = (self.occupation * eigenvalue) @ np.real(
                np.einsum("na,ab,nb->n", np.conj(dbecp), self.projector_overlap, becp)
            )
            weight = 1.0 if strain_row == strain_column else 0.0
            stress[index] = -weight * energy / self.volume**2 + 2.0 * flux / self.volume**2
            overlap_term[index] = 2.0 * overlap / self.volume**2
        return stress, overlap_term, energy


def finite_difference(reference):
    stress = np.zeros(6)
    identity = np.eye(3)
    for index, component in enumerate(STRAIN_COMPONENTS):
        plus = reference.energy_at(identity + strain_tensor(component, FD_STEP))
        minus = reference.energy_at(identity - strain_tensor(component, FD_STEP))
        stress[index] = (plus - minus) / (2.0 * FD_STEP * reference.volume)
    plus = reference.energy_at(identity + FD_STEP * identity)
    minus = reference.energy_at(identity - FD_STEP * identity)
    trace = (plus - minus) / (2.0 * FD_STEP * reference.volume)
    return stress, trace


def wavefunctions(case, q_cart, rng):
    """固定系数的波函数（nb, ng）：立方用例取 q_x/q_y/q_z 三带（对称集），其余随机/各向同性。"""
    q_norm = np.linalg.norm(q_cart, axis=1)
    envelope = np.exp(-case["envelope"] * q_norm**2)
    if case["kind"] == "cubic":
        coefficients = np.stack([q_cart[:, axis] * envelope for axis in range(3)], axis=0)
        occupation = np.array([float(case["occupation"])] * 3)
    elif case["kind"] == "isotropic":
        coefficients = envelope[np.newaxis, :]
        occupation = np.array([float(case["occupation"])])
    else:
        coefficients = (
            rng.normal(size=(case["bands"], q_cart.shape[0]))
            + 1j * rng.normal(size=(case["bands"], q_cart.shape[0]))
        ) * envelope[np.newaxis, :]
        occupation = np.array([0.85, 0.4, 0.0])[: case["bands"]]
    norm = np.sqrt(np.sum(np.abs(coefficients) ** 2, axis=1, keepdims=True))
    return coefficients / norm, occupation


def cubic_cell():
    return 6.0 * np.eye(3)


def triclinic_cell():
    return np.array([[4.0, 0.0, 0.0], [0.6, 5.0, 0.0], [0.2, 0.4, 6.5]])


def small_cell():
    return 4.0 * np.eye(3)


def cesium_positions(cell):
    """两原子 {0, (½,½,½)}：半格点使该基元在立方点群下封闭（diamond 的 (¼,¼,¼) 不是）。"""
    return np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]]) @ cell


def origin_position(_cell):
    return np.zeros((1, 3))


def triclinic_positions(cell):
    fractional = np.array([[0.0, 0.0, 0.0], [0.173, 0.361, 0.529], [0.611, 0.107, 0.883]])
    return fractional @ cell


CASES = (
    {
        "name": "si_cubic_symmetric",
        "upf": UPF_PATH,
        "cell": cubic_cell,
        "cutoff": 6.0,
        "positions": cesium_positions,
        "wavevector": np.zeros(3),
        "kind": "cubic",
        "envelope": 0.05,
        "occupation": 4.0,
        "symmetric": True,
    },
    {
        "name": "si_triclinic_general",
        "upf": UPF_PATH,
        "cell": triclinic_cell,
        "cutoff": 4.0,
        "positions": triclinic_positions,
        "wavevector": np.array([0.23, 0.41, -0.19]),
        "kind": "random",
        "envelope": 0.1,
        "bands": 3,
        "symmetric": False,
    },
    {
        "name": "si_small_cell_strong_flux",
        "upf": UPF_PATH,
        "cell": small_cell,
        "cutoff": 8.0,
        "positions": origin_position,
        "wavevector": np.array([0.4, -0.3, 0.2]),
        "kind": "isotropic",
        "envelope": 0.02,
        "occupation": 8.0,
        "symmetric": False,
    },
    {
        # 同 l 多投影子（真实 H 的 l = [0, 0, 1]，rank = 2·5 = 10）：∂P/∂ε 的列走查必须与
        # kb_column_rank 一致；两原子同时钉住逐原子相位在应变下不变。
        "name": "h_multi_projector",
        "upf": H_UPF_PATH,
        "cell": small_cell,
        "cutoff": 4.0,
        "positions": cesium_positions,
        "wavevector": np.array([0.23, 0.41, -0.19]),
        "kind": "random",
        "envelope": 0.05,
        "bands": 2,
        "symmetric": False,
    },
)


def format_complex(values):
    flat = np.asarray(values, dtype=np.complex128).ravel()
    return " ".join(f"{value.real:.17g} {value.imag:.17g}" for value in flat)


def format_double(values):
    return " ".join(f"{float(value):.17g}" for value in np.asarray(values, dtype=np.float64).ravel())


def write_case(upf, case):
    cell = np.asarray(case["cell"](), dtype=np.float64)
    positions = np.asarray(case["positions"](cell), dtype=np.float64)
    planewaves = enumerate_planewaves(cell, case["cutoff"])
    sphere = enumerate_planewaves_at_k(
        planewaves["integer_triples"], planewaves["g_cart"], case["cutoff"], case["wavevector"]
    )
    q_cart = np.asarray(sphere["gk_cart"], dtype=np.float64)
    bare_q = np.asarray(planewaves["g_cart"][planewaves["sphere_index"]], dtype=np.float64)
    volume = float(planewaves["volume"])
    rng = np.random.default_rng(SEED + int(round(1000.0 * np.linalg.norm(case["wavevector"]))))
    coefficients, occupation = wavefunctions(case, q_cart, rng)
    reference = CaseReference(upf, case, q_cart, positions, bare_q, volume, coefficients, occupation)

    analytic, overlap_shift, energy = reference.analytic()
    identity = np.eye(3)
    decomposition = reference.energy_at(identity)
    if q_cart.shape[0] <= 200:
        dense = reference.energy_dense(q_cart, volume, positions)
        print(f"  max|E_decomposition-E_dense| = {abs(decomposition - dense):.3e}")
    analytic_flipped = analytic.copy()
    analytic_doubled = analytic.copy()
    for index, (strain_row, strain_column) in enumerate(STRAIN_COMPONENTS):
        weight = 1.0 if strain_row == strain_column else 0.0
        diagonal = -weight * energy / volume**2
        flux_term = analytic[index] - diagonal
        analytic_flipped[index] = diagonal - flux_term
        analytic_doubled[index] = diagonal + 2.0 * flux_term
    analytic_overlap = analytic - overlap_shift
    finite_difference_stress, trace_fd = finite_difference(reference)
    if q_cart.shape[0] <= 200:
        factor = identity + strain_tensor((0, 1), FD_STEP)
        q_strained = q_cart @ np.linalg.inv(factor)
        strain_dense = reference.energy_dense(
            q_strained, volume * float(np.linalg.det(factor)), positions @ factor
        )
        strain_decomposition = reference.energy_at(factor)
        print(f"  max|E_decomposition-E_dense|@strain = "
              f"{abs(strain_decomposition - strain_dense):.3e}")

    lines = [
        "version 1",
        f"case {case['name']}",
        "reference python_stress_nonlocal_term_finite_difference",
        f"impose_cubic {int(case['symmetric'])}",
        f"ng {q_cart.shape[0]}",
        f"nbare {bare_q.shape[0]}",
        f"nmesh {upf['radius'].size}",
        f"nproj {upf['angular_momenta'].size}",
        f"rank {reference.projectors.shape[1]}",
        f"nband {coefficients.shape[0]}",
        f"natom {positions.shape[0]}",
        f"volume {volume:.17g}",
        f"cutoff {case['cutoff']:.17g}",
        f"fd_step {FD_STEP:.17g}",
        "angular_momenta " + " ".join(str(int(value)) for value in upf["angular_momenta"]),
        "grid_radius " + format_double(upf["radius"]),
        "grid_weights " + format_double(upf["weights"]),
        "beta_radial " + format_double(upf["beta_radial"]),
        "projector_coupling " + format_double(upf["coupling"]),
        "channel_coupling " + format_double(reference.coupling),
        "atom_positions " + format_double(positions),
        "g_shifted " + format_double(q_cart),
        "reference_g_cart " + format_double(bare_q),
        "wfc_bands " + str(2 * coefficients.size) + " " + format_complex(coefficients),
        "occupation " + format_double(occupation),
        "kb_overlap " + str(2 * coefficients.shape[0] * reference.projectors.shape[1]) + " "
        + format_complex(becp_of(coefficients, reference.projectors)),
        "projector_overlap " + str(2 * reference.projector_overlap.size) + " "
        + format_complex(reference.projector_overlap),
        "analytic 6 " + format_double(analytic),
        "analytic_flipped 6 " + format_double(analytic_flipped),
        "analytic_doubled 6 " + format_double(analytic_doubled),
        "analytic_overlap 6 " + format_double(analytic_overlap),
        "overlap_shift 6 " + format_double(overlap_shift),
        "fd_nonlocal 6 " + format_double(finite_difference_stress),
        f"trace_fd_nonlocal {trace_fd:.17g}",
    ]
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / f"{case['name']}.txt"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {path.relative_to(REPO_ROOT)}")
    print(f"  max|analytic-fd| = {np.max(np.abs(analytic - finite_difference_stress)):.3e}")
    print(f"  max|flipped -fd| = {np.max(np.abs(analytic_flipped - finite_difference_stress)):.3e}")
    print(f"  max|doubled -fd| = {np.max(np.abs(analytic_doubled - finite_difference_stress)):.3e}")
    print(f"  max|overlap -fd| = {np.max(np.abs(analytic_overlap - finite_difference_stress)):.3e}"
          "  (report ⑤ 的 q 项：FD 否决)")
    print(f"  max|overlap_shift| = {np.max(np.abs(overlap_shift)):.3e}")


def main():
    for case in CASES:
        write_case(read_nonlocal(case["upf"]), case)
    return 0


if __name__ == "__main__":
    sys.exit(main())
