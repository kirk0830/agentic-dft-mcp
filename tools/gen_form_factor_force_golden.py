"""生成 form-factor 力（局域赝势力 + NLCC 芯力）的 Python 基准（wave-3/16a-3）。

被测实现：``include/abk/scf/forces.h`` 的 ``calc_force_local`` / ``calc_force_nlcc``
（共用 ``calc_form_factor_force`` 代数）。基准值取 ``abk.scf.forces.calc_force_local`` /
``calc_force_nlcc``（wave-2/15 已验收），每例做**冻结场中心差分**交叉校验：

    E_loc  = Ω Re Σ_G ρ_val*(G)·ṽ_loc(G)·S(G),   S(G) = Σ_a e^{−iG·R_a}
    E_nlcc = Ω Re Σ_G v_xc*(G)·f_c(G)·S(G)

field/form_factor 冻结（与原子位置无关），只有 S(G) 随位置变；故
``F_a = −[E(R+h e) − E(R−h e)]/(2h)`` 与解析式 ``−Ω Re Σ_G field*·f·(−iG)e^{−iG·R_a}`` 必须
一致（相位 / conj / 符号 / Ω 因子的唯一数值仲裁）。

输入构型是**冻结场**而非自洽场：``g_cart`` 取中心化 FFT 网格（含 G = 0），``field_g`` /
``form_factor`` 是解析合成的（带复相位的 Gauss 包络）或真实 Si UPF 的单原子变换。这样基准
文件自带全部输入（positions / g_cart / field / form / volume），C++ 测试不依赖任何 case 表。

用法（仓库根目录，纯串行 numpy，无随机数）::

    micromamba run -n abk-py python tools/gen_form_factor_force_golden.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from abk.io import read_upf  # noqa: E402
from abk.scf import calc_rho_from_core, calc_vloc  # noqa: E402
from abk.scf.forces import calc_force_local, calc_force_nlcc  # noqa: E402

OUTPUT_DIR = REPO_ROOT / "tests" / "data" / "form_factor_force"
UPF_PATH = REPO_ROOT / "tests" / "data" / "Si.pz-n-nc.UPF"

#: 中心差分步长（Bohr）。力 ~ O(1–10) Hartree/Bohr，h = 1e-5 给舍入底 ~1e-10、O(h²) 误差 ~1e-9。
FD_STEP = 1.0e-5
#: 解析力 vs 冻结场中心差分的一致性判据（远大于实测 ~1e-9，远小于相位/conj/符号错的 O(1)）。
FD_TOLERANCE = 1.0e-6


def centered_frequencies(count):
    """中心化 FFT 网格频率（G = 0 必在，正负频率对称）。"""
    return np.arange(-(count // 2), count - count // 2)


def fft_grid(cell, shape):
    """以倒格基矢 b = 2π·A^{-T}（行）生成中心化 FFT 网格的 ``g_cart``（Bohr⁻¹，含 G = 0）。"""
    reciprocal = 2.0 * np.pi * np.linalg.inv(cell).T
    frequencies = [centered_frequencies(count) for count in shape]
    triples = [(first, second, third) for first in frequencies[0]
               for second in frequencies[1] for third in frequencies[2]]
    return np.asarray([np.asarray(triple) @ reciprocal for triple in triples], dtype=np.float64)


def gaussian_envelope(g_cart, scale):
    return np.exp(-scale * np.sum(g_cart * g_cart, axis=1))


def complex_field(g_cart, scale, tilt, amplitude):
    """带线性复相位的 Gauss 包络场（G = 0 处为实数 amplitude；其余 G 有实/虚部）。"""
    phase = np.exp(1j * (g_cart @ np.asarray(tilt, dtype=np.float64)))
    return amplitude * gaussian_envelope(g_cart, scale) * phase


def zero_index(g_cart):
    return int(np.argmin(np.sum(g_cart * g_cart, axis=1)))


def triclinic_cell():
    return np.array([[4.0, 0.0, 0.0], [0.6, 5.0, 0.0], [0.2, 0.4, 6.5]])


def cubic_cell():
    return 8.0 * np.eye(3)


def compact_cell():
    return np.array([[3.2, 0.0, 0.0], [0.4, 3.8, 0.0], [0.1, 0.3, 4.1]])


def si_form_factors(cell, positions, g_cart, volume):
    """真实 Si UPF 的单原子变换：ṽ_loc = calc_vloc(S ≡ 1)，f_c = calc_rho_from_core(S ≡ 1)。"""
    pseudopotential = read_upf(UPF_PATH)
    mesh = pseudopotential["mesh"]
    unit = np.ones(g_cart.shape[0], dtype=np.complex128)
    vloc_form_factor = calc_vloc(
        g_cart, unit, mesh["r"], mesh["rab"], pseudopotential["local"], volume,
        float(pseudopotential["header"]["z_valence"]),
    )
    core_form_factor = calc_rho_from_core(
        np.linalg.norm(g_cart, axis=1), unit, mesh["r"], mesh["rab"],
        pseudopotential["nlcc"], volume,
    )
    return np.asarray(vloc_form_factor), np.asarray(core_form_factor)


def build_case(name):
    if name == "triclinic_multi_atom":
        cell = triclinic_cell()
        fractional = np.array([[0.0, 0.0, 0.0], [0.173, 0.361, 0.529], [0.611, 0.107, 0.883]])
        positions = fractional @ cell
        g_cart = fft_grid(cell, (3, 3, 3))
        volume = float(abs(np.linalg.det(cell)))
        density_g = complex_field(g_cart, 0.30, (0.5, -0.25, 0.4), 0.05)
        vxc_g = complex_field(g_cart, 0.50, (-0.3, 0.6, 0.2), 0.05)
        vloc_form_factor = gaussian_envelope(g_cart, 0.35).astype(np.complex128)
        core_form_factor = gaussian_envelope(g_cart, 0.60).astype(np.complex128)
    elif name == "single_atom_origin":
        cell = cubic_cell()
        positions = np.zeros((1, 3))
        g_cart = fft_grid(cell, (2, 2, 2))
        volume = float(abs(np.linalg.det(cell)))
        density_g = complex_field(g_cart, 0.25, (0.2, 0.1, -0.3), 0.2)
        vxc_g = complex_field(g_cart, 0.40, (-0.4, 0.3, 0.25), 0.2)
        vloc_form_factor = gaussian_envelope(g_cart, 0.20).astype(np.complex128)
        core_form_factor = gaussian_envelope(g_cart, 0.45).astype(np.complex128)
    elif name == "complex_form_factor":
        cell = compact_cell()
        fractional = np.array([[0.05, 0.1, 0.15], [0.55, 0.45, 0.6]])
        positions = fractional @ cell
        g_cart = fft_grid(cell, (3, 2, 2))
        volume = float(abs(np.linalg.det(cell)))
        density_g = complex_field(g_cart, 0.35, (0.45, 0.2, -0.35), 0.08)
        vxc_g = complex_field(g_cart, 0.55, (-0.25, 0.5, 0.3), 0.08)
        vloc_form_factor = (gaussian_envelope(g_cart, 0.30) * (1.0 + 0.4j)).astype(np.complex128)
        core_form_factor = (gaussian_envelope(g_cart, 0.65) * (0.7 - 0.3j)).astype(np.complex128)
    elif name == "zero_mode_only":
        cell = triclinic_cell()
        fractional = np.array([[0.1, 0.2, 0.3], [0.6, 0.55, 0.5]])
        positions = fractional @ cell
        g_cart = fft_grid(cell, (2, 2, 2))
        volume = float(abs(np.linalg.det(cell)))
        origin = zero_index(g_cart)
        density_g = np.zeros(g_cart.shape[0], dtype=np.complex128)
        vxc_g = np.zeros(g_cart.shape[0], dtype=np.complex128)
        density_g[origin] = 1.3 + 0.0j
        vxc_g[origin] = -0.8 + 0.0j
        vloc_form_factor = np.zeros(g_cart.shape[0], dtype=np.complex128)
        core_form_factor = np.zeros(g_cart.shape[0], dtype=np.complex128)
        vloc_form_factor[origin] = 0.9 + 0.2j
        core_form_factor[origin] = 0.6 - 0.1j
    elif name == "si_realistic":
        cell = triclinic_cell()
        fractional = np.array([[0.0, 0.0, 0.0], [0.173, 0.361, 0.529], [0.611, 0.107, 0.883]])
        positions = fractional @ cell
        g_cart = fft_grid(cell, (3, 3, 2))
        volume = float(abs(np.linalg.det(cell)))
        density_g = complex_field(g_cart, 0.20, (0.3, -0.15, 0.25), 0.02)
        vxc_g = complex_field(g_cart, 0.45, (-0.2, 0.4, 0.1), 0.02)
        vloc_form_factor, core_form_factor = si_form_factors(cell, positions, g_cart, volume)
    else:
        raise ValueError(f"unknown case {name}")
    return {
        "name": name,
        "positions": np.asarray(positions, dtype=np.float64),
        "g_cart": np.asarray(g_cart, dtype=np.float64),
        "volume": volume,
        "density_g": np.asarray(density_g, dtype=np.complex128),
        "vxc_g": np.asarray(vxc_g, dtype=np.complex128),
        "vloc_form_factor": np.asarray(vloc_form_factor, dtype=np.complex128),
        "core_form_factor": np.asarray(core_form_factor, dtype=np.complex128),
    }


def frozen_energy(g_cart, positions, field_g, form_factor, volume):
    """冻结场能量 Ω Re Σ_G field*(G)·f(G)·S(G)（只 S 随位置变）。"""
    structure = np.exp(-1j * (g_cart @ positions.T)).sum(axis=1)
    return float(volume * np.real(np.sum(np.conj(field_g) * form_factor * structure)))


def finite_difference_force(g_cart, positions, field_g, form_factor, volume):
    force = np.zeros_like(positions)
    for atom in range(positions.shape[0]):
        for coordinate in range(3):
            plus = positions.copy()
            minus = positions.copy()
            plus[atom, coordinate] += FD_STEP
            minus[atom, coordinate] -= FD_STEP
            energy_plus = frozen_energy(g_cart, plus, field_g, form_factor, volume)
            energy_minus = frozen_energy(g_cart, minus, field_g, form_factor, volume)
            force[atom, coordinate] = -(energy_plus - energy_minus) / (2.0 * FD_STEP)
    return force


def format_double(values):
    return " ".join(f"{float(value):.17g}" for value in np.asarray(values, dtype=np.float64).ravel())


def format_complex(values):
    pairs = np.asarray(values, dtype=np.complex128).ravel()
    return " ".join(f"{value.real:.17g} {value.imag:.17g}" for value in pairs)


def write_case(name):
    case = build_case(name)
    g_cart = case["g_cart"]
    positions = case["positions"]
    volume = case["volume"]
    forces = {}
    deviations = {}
    for label, field_key, form_key, reference in (
        ("force_local", "density_g", "vloc_form_factor", calc_force_local),
        ("force_nlcc", "vxc_g", "core_form_factor", calc_force_nlcc),
    ):
        field_g = case[field_key]
        form_factor = case[form_key]
        force = np.asarray(reference(positions, g_cart, field_g, form_factor, volume))
        assert force.shape == positions.shape, f"{name}/{label}: shape {force.shape}"
        assert np.all(np.isfinite(force)), f"{name}/{label}: force 含非有限值"
        fd_force = finite_difference_force(g_cart, positions, field_g, form_factor, volume)
        gap = float(np.max(np.abs(force - fd_force)))
        assert gap < FD_TOLERANCE, (
            f"{name}/{label}: 解析力 vs 冻结场中心差分 {gap:.3e} >= {FD_TOLERANCE:.1e}"
        )
        forces[label] = force
        forces[f"{label}_finite_difference"] = fd_force
        deviations[label] = gap

    natom = positions.shape[0]
    npt = g_cart.shape[0]
    lines = [
        "version 1",
        f"case {name}",
        "reference python_force_local_force_nlcc_frozen_field_fd",
        f"natom {natom}",
        f"npt {npt}",
        f"volume {volume:.17g}",
        "positions " + str(positions.size) + " " + format_double(positions),
        "g_cart " + str(g_cart.size) + " " + format_double(g_cart),
        "density_g " + str(2 * npt) + " " + format_complex(case["density_g"]),
        "vloc_form_factor " + str(2 * npt) + " " + format_complex(case["vloc_form_factor"]),
        "vxc_g " + str(2 * npt) + " " + format_complex(case["vxc_g"]),
        "core_form_factor " + str(2 * npt) + " " + format_complex(case["core_form_factor"]),
    ]
    for label in ("force_local", "force_nlcc"):
        lines.append(f"{label} {forces[label].size} " + format_double(forces[label]))
        lines.append(
            f"{label}_finite_difference {forces[label + '_finite_difference'].size} "
            + format_double(forces[label + "_finite_difference"])
        )
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / f"{name}.txt"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {path.relative_to(REPO_ROOT)}  (natom={natom}, npt={npt}, Ω={volume:.4g})")
    for label in ("force_local", "force_nlcc"):
        print(
            f"  {label:11s} max|F| = {np.max(np.abs(forces[label])):.3e}   "
            f"max|F-FD| = {deviations[label]:.3e}"
        )


CASES = (
    "triclinic_multi_atom",
    "single_atom_origin",
    "complex_form_factor",
    "zero_mode_only",
    "si_realistic",
)


def main():
    for name in CASES:
        write_case(name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
