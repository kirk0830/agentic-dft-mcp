"""生成 KB 非局域力（``calc_force_nonlocal``）的 Python 基准（wave-3/16a-4）。

被测实现：``include/adm/scf/forces.h`` 的 ``calc_force_nonlocal``。基准值取
``adm.scf.forces.calc_force_nonlocal``（wave-2/15 已验收），并对**同一份**冻结波函数做
独立的**冻结场中心差分**交叉校验：

    E_nl(R) = Σ_k w_k Σ_n f_nk · (1/Ω)·becp_n(R)†·C·becp_n(R)
    becp_n(R) = Σ_G conj(P[G,a](R))·ψ_nG,   P[G,a](R) = β̃_p(G+k)·e^{−i(G+k)·R_a}

``ψ``（平面波系数）与 ``f_nk`` 冻结，只有 P 的相位随原子位置变；``P/C`` 由
``adm.scf.hamiltonian_gpu.calc_kb_factorization``（与 C++ ``calc_kb_factorization`` 同一分解、
同一列序 (l, m, atom, projector)）给出，故 FD 钉死的正是本内核用的那对算子：
``F_a = −[E(R+h e) − E(R−h e)]/(2h)`` 必须与解析式
``−(1/Ω)Σ_k w_k Σ_n f_nk Σ_ij D_ij Re[conj(u_i)A_j + conj(A_i)u_j]`` 一致。

径向数据来自真实 UPF（``tests/data/Si.pz-n-nc.UPF`` 的 l = 0,1；``tests/data/H.LDA.UPF``
的 l = 0,0,1，**原样全用**——同一 l 的两个 s 投影子专测同通道内 ``D_ij`` 块与 ``rank`` 的
``channel_projectors`` 因子，每原子 5 列），故被测量含真实赝势的 s、p 通道。

用例覆盖：Si 金刚石（Γ + 一般 k、分数占据）/ H 全赝势（l = 0,0,1，同 l 多投影子）/
三斜多原子（相位与跨原子）/ 单原子原点 / 含 ``G+k = 0`` 行的球（l ≥ 1 列精确 0）。

用法（仓库根目录，纯串行 numpy，无 scipy）::

    micromamba run -n abk-py python tools/gen_kb_force_golden.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from adm.io import read_upf  # noqa: E402
from adm.scf import BOHR_PER_ANGSTROM  # noqa: E402
from adm.scf import planewave as pw  # noqa: E402
from adm.scf.forces import calc_force_nonlocal  # noqa: E402
from adm.scf.hamiltonian_gpu import calc_kb_factorization  # noqa: E402

OUTPUT_DIR = REPO_ROOT / "tests" / "data" / "kb_force"
UPF_SI = REPO_ROOT / "tests" / "data" / "Si.pz-n-nc.UPF"
UPF_H = REPO_ROOT / "tests" / "data" / "H.LDA.UPF"

#: 固定随机种子（波函数系数合成用；无随机漂移）。
SEED = 20261207
#: 中心差分步长（Bohr）。力 ~ O(0.1–10) Hartree/Bohr，h = 1e-5 给舍入底 ~1e-10、O(h²) ~1e-9。
FD_STEP = 1.0e-5
#: 解析力 vs 冻结场中心差分的一致性判据（远大于实测，远小于漏项/符号错的 O(1)）。
FD_TOLERANCE = 1.0e-5


def read_nonlocal(path):
    """读 UPF 的 β/D/网格（**全部投影子原样保留**，含同 l 的多套 β）。

    C++ 侧 ``kb_column_rank`` / ``calc_kb_factorization`` 的 rank 已含 ``channel_projectors``
    因子（``rank = natom·Σ_l channel_projectors_l·(2l+1)``），故 H/C/ONCV 这类
    ``PP_BETA = l(0,0,1[,…])`` 的真实赝势可原样进内核，不需要截断。
    """
    pseudopotential = read_upf(path)
    nonlocal_data = pseudopotential["nonlocal"]
    angular_momenta = np.array(
        [int(entry["angular_momentum"]) for entry in nonlocal_data["beta"]], dtype=np.int64
    )
    coupling = np.asarray(nonlocal_data["dij"], dtype=np.float64)
    return {
        "beta_radial": np.stack(
            [
                np.asarray(nonlocal_data["beta"][index]["radial"], dtype=np.float64)
                for index in range(angular_momenta.size)
            ],
            axis=0,
        ),
        "angular_momenta": angular_momenta,
        "coupling": coupling,
        "radius": np.asarray(pseudopotential["mesh"]["r"], dtype=np.float64),
        "weights": np.asarray(pseudopotential["mesh"]["rab"], dtype=np.float64),
    }


def betas_of(upf):
    return [
        {
            "radial": upf["beta_radial"][index],
            "angular_momentum": int(upf["angular_momenta"][index]),
        }
        for index in range(upf["angular_momenta"].size)
    ]


def si_fcc_cell():
    """真实 Si 金刚石（a = 5.43 Å）的 fcc 原胞。"""
    half = 5.43 / 2.0
    return np.array([[0.0, half, half], [half, 0.0, half], [half, half, 0.0]]) * BOHR_PER_ANGSTROM


def triclinic_cell():
    return np.array([[4.0, 0.0, 0.0], [0.6, 5.0, 0.0], [0.2, 0.4, 6.5]])


def cubic_cell(width):
    return width * np.eye(3)


#: (用例名, UPF, cell 构造器, cutoff (Ha), 分数坐标, [(k 标签, k 矢量, 权重)], 每 k 的占据)
CASES = (
    (
        "si_diamond",
        UPF_SI,
        si_fcc_cell,
        4.0,
        np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]]),
        (("k0", np.zeros(3), 0.6), ("k_general", np.array([0.31, -0.47, 0.23]), 0.4)),
        (np.array([2.0, 2.0, 1.2, 0.3]), np.array([2.0, 1.5, 0.5, 0.0])),
    ),
    (
        # 真实 H.LDA 的 PP_BETA 是 l = (0, 0, 1) 即**同一 l 有两个投影子**（每原子 rank 5）：
        # l=0 通道的 2×2 D_ij 块（D = diag(−3.3307, −1.0390) Ry）专测 channel_projectors 因子。
        "h_multi_projector",
        UPF_H,
        lambda: cubic_cell(4.0),
        5.0,
        np.array([[0.0, 0.0, 0.0], [0.5, 0.2, 0.35]]),
        (("k_general", np.array([0.2, -0.3, 0.1]), 1.0),),
        (np.array([2.0, 1.0, 0.4]),),
    ),
    (
        "triclinic_multi_atom",
        UPF_SI,
        triclinic_cell,
        5.0,
        np.array([[0.0, 0.0, 0.0], [0.173, 0.361, 0.529], [0.611, 0.107, 0.883]]),
        (("k_general", np.array([0.23, 0.41, -0.19]), 1.0),),
        (np.array([2.0, 1.4, 0.2]),),
    ),
    (
        "single_atom_origin",
        UPF_SI,
        lambda: cubic_cell(6.0),
        6.0,
        np.zeros((1, 3)),
        (("k_general", np.array([0.4, -0.3, 0.2]), 1.0),),
        (np.array([2.0, 1.0]),),
    ),
    (
        "g_shifted_zero",
        UPF_SI,
        lambda: cubic_cell(8.0),
        2.0,
        np.zeros((1, 3)),
        # k = −b1：球内 G = +b1 处 G+k = 0 ⇒ l ≥ 1 的 P 列精确 0（s 通道正常）。
        (("k_minus_b1", np.array([-(2.0 * np.pi / 8.0), 0.0, 0.0]), 1.0),),
        (np.array([2.0, 2.0]),),
    ),
)


def synthetic_bands(gk_cart, nband, label):
    """确定性合成波函数：逐带归一化的随机复系数（与原子位置无关 = 冻结 ψ）。"""
    rng = np.random.default_rng(SEED + sum(ord(token) for token in label))
    coefficients = rng.normal(size=(nband, gk_cart.shape[0])) + 1j * rng.normal(
        size=(nband, gk_cart.shape[0])
    )
    norms = np.linalg.norm(coefficients, axis=1, keepdims=True)
    return np.asarray(coefficients / norms, dtype=np.complex128)


def build_case(name, upf_path, cell_builder, cutoff, fractional, wavevectors, occupations):
    upf = read_nonlocal(upf_path)
    betas = betas_of(upf)
    cell = np.asarray(cell_builder(), dtype=np.float64)
    positions = np.asarray(fractional, dtype=np.float64) @ cell
    pws = pw.enumerate_planewaves(cell, cutoff)
    volume = float(pws["volume"])
    entries = []
    for sign, (label, wavevector, weight) in enumerate(wavevectors):
        sphere = pw.enumerate_planewaves_at_k(
            pws["integer_triples"], pws["g_cart"], cutoff, np.asarray(wavevector, dtype=np.float64)
        )
        gk_cart = np.asarray(sphere["gk_cart"], dtype=np.float64)
        occupation = np.asarray(occupations[sign], dtype=np.float64)
        entries.append(
            {
                "label": label,
                "k_cart": np.asarray(wavevector, dtype=np.float64),
                "weight": float(weight),
                "gk_cart": gk_cart,
                "occupations": occupation,
                "wfc_bands": synthetic_bands(gk_cart, occupation.size, label),
            }
        )
    return {
        "name": name,
        "upf": upf,
        "betas": betas,
        "positions": positions,
        "volume": volume,
        "entries": entries,
    }


def frozen_energy(case, positions):
    """E_nl(R) = Σ_k w_k Σ_n f_nk·(1/Ω)·becp†C·becp（ψ/f 冻结，仅 P 的相位随 R 变）。"""
    total = 0.0
    for entry in case["entries"]:
        projectors, channel_coupling = calc_kb_factorization(
            case["betas"], case["upf"]["coupling"], positions, entry["gk_cart"],
            case["upf"]["radius"], case["upf"]["weights"],
        )
        becp = np.conj(projectors).T @ entry["wfc_bands"].T  # (rank, nband)
        quadratic = np.einsum(
            "an,ab,bn->n", becp.conj(), channel_coupling, becp
        ).real
        total += entry["weight"] * float(np.dot(entry["occupations"], quadratic))
    return total / case["volume"]


def finite_difference_force(case):
    positions = case["positions"]
    force = np.zeros_like(positions)
    for atom in range(positions.shape[0]):
        for coordinate in range(3):
            plus = positions.copy()
            minus = positions.copy()
            plus[atom, coordinate] += FD_STEP
            minus[atom, coordinate] -= FD_STEP
            force[atom, coordinate] = -(
                frozen_energy(case, plus) - frozen_energy(case, minus)
            ) / (2.0 * FD_STEP)
    return force


def analytic_force(case):
    return np.asarray(
        calc_force_nonlocal(
            case["betas"], case["upf"]["coupling"], case["positions"],
            case["upf"]["radius"], case["upf"]["weights"], case["volume"],
            [entry["wfc_bands"] for entry in case["entries"]],
            [entry["occupations"] for entry in case["entries"]],
            [entry["gk_cart"] for entry in case["entries"]],
            np.array([entry["weight"] for entry in case["entries"]], dtype=np.float64),
        ),
        dtype=np.float64,
    )


def format_double(values):
    return " ".join(f"{float(value):.17g}" for value in np.asarray(values, dtype=np.float64).ravel())


def format_complex(values):
    flat = np.asarray(values, dtype=np.complex128).ravel()
    return " ".join(f"{value.real:.17g} {value.imag:.17g}" for value in flat)


def write_case(specification):
    name, upf_path, cell_builder, cutoff, fractional, wavevectors, occupations = specification
    case = build_case(name, upf_path, cell_builder, cutoff, fractional, wavevectors, occupations)
    upf = case["upf"]
    force = analytic_force(case)
    assert force.shape == case["positions"].shape, f"{name}: 力形状 {force.shape}"
    assert np.all(np.isfinite(force)), f"{name}: 力含非有限值"
    fd_force = finite_difference_force(case)
    gap = float(np.max(np.abs(force - fd_force)))
    assert gap < FD_TOLERANCE, (
        f"{name}: 解析力 vs 冻结场中心差分 {gap:.3e} >= {FD_TOLERANCE:.1e}"
    )

    natom = case["positions"].shape[0]
    # 与 kb.h::kb_column_rank 一致：rank = natom·Σ_i(2l_i+1) = natom·Σ_l channel_projectors_l·(2l+1)
    # （同 l 多投影子时逐投影子各占 (2l+1) 列；H 的 l = (0,0,1) ⇒ 每原子 5 列）。
    rank = natom * int(sum(2 * int(value) + 1 for value in upf["angular_momenta"]))
    lines = [
        "version 1",
        f"case {name}",
        "reference python_calc_force_nonlocal_frozen_field_fd",
        f"nproj {upf['angular_momenta'].size}",
        f"nmesh {upf['radius'].size}",
        f"natom {natom}",
        f"nk {len(case['entries'])}",
        f"rank {rank}",
        f"volume {case['volume']:.17g}",
        f"angular_momenta {upf['angular_momenta'].size} "
        + " ".join(str(int(value)) for value in upf["angular_momenta"]),
        f"grid_radius {upf['radius'].size} " + format_double(upf["radius"]),
        f"grid_weights {upf['weights'].size} " + format_double(upf["weights"]),
        f"beta_radial {upf['beta_radial'].size} " + format_double(upf["beta_radial"]),
        f"projector_coupling {upf['coupling'].size} " + format_double(upf["coupling"]),
        f"atom_positions {case['positions'].size} " + format_double(case["positions"]),
        f"kweights {len(case['entries'])} "
        + format_double([entry["weight"] for entry in case["entries"]]),
        f"k_cart {3 * len(case['entries'])} "
        + format_double([entry["k_cart"] for entry in case["entries"]]),
    ]
    for entry in case["entries"]:
        gk_cart = entry["gk_cart"]
        bands = entry["wfc_bands"]
        lines.extend(
            [
                f"wavevector {entry['label']}",
                f"ng {gk_cart.shape[0]}",
                f"nband {entry['occupations'].size}",
                f"occupations {entry['occupations'].size} "
                + format_double(entry["occupations"]),
                f"g_shifted {gk_cart.size} " + format_double(gk_cart),
                f"wfc_bands {2 * bands.size} " + format_complex(bands),
            ]
        )
    lines.append(f"force_nonlocal {force.size} " + format_double(force))
    lines.append(
        f"force_nonlocal_finite_difference {fd_force.size} " + format_double(fd_force)
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / f"{name}.txt"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {path.relative_to(REPO_ROOT)}", flush=True)
    print(
        f"  natom={natom} rank={rank} nk={len(case['entries'])}  "
        f"max|F| = {np.max(np.abs(force)):.3e}   max|F-FD| = {gap:.3e}",
        flush=True,
    )


def main():
    for specification in CASES:
        write_case(specification)
    return 0


if __name__ == "__main__":
    sys.exit(main())
