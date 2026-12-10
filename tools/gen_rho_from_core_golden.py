"""生成原子芯密度装配核的 **Python 对照基准**（任务卡 wave-3/16a-6c）。

被测实现：``include/adm/scf/rho.h::calc_rho_from_core``（单物种 NLCC 倒空间芯密度
``ρ_core(G) = (1/Ω) Σ_k [4π r_k²ρ_c(r_k)]·rab_k·j₀(G·r_k) · S(G)``）。

对照基线是 **Python 串行参考** ``python/adm/scf/density.py::calc_rho_from_core``，即任务卡硬门
「C++ == Python ~1e-12」（bessel 求和序与 Python BLAS dot 不同，非逐位）。Python 侧不因本卡改动。

径向数据来自真实有芯 UPF：``tests/data/Si.pz-n-nc.UPF``（Si 金刚石，``PP_NLCC`` 存在），取
``mesh.r`` / ``mesh.rab`` / ``nlcc``（**体密度** ρ_c，Bohr⁻³，不含 4πr²）与
``header.z_valence``；``core_charge`` 是原始有效芯电荷 ``Σ 4πr²ρ_c·rab``（Si TM 约 1.6976，
**不是** z_valence），供测试侧钉「不归一化」。倒格矢用
``adm.scf.planewave.enumerate_planewaves``（Γ 球），结构因子用
``adm.scf.potential.calc_structure_factor``（负相位）。

内核**无通信**：输入（径向网格、core 体密度、Ω、整份 g_norm 与 S）各 rank 复制，故基准文件内容
与 rank 数无关，本生成器纯串行生成一份（测试在 1/2/4 rank 下读同一文件）。

用法::

    micromamba run -n abk-py python tools/gen_rho_from_core_golden.py

输出：``tests/data/rho_core/<case>.txt``（``%.17g`` 落盘，可精确回读）。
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
from adm.scf.density import calc_rho_from_core  # noqa: E402
from adm.scf.potential import calc_structure_factor  # noqa: E402

OUTPUT_DIR = REPO_ROOT / "tests" / "data" / "rho_core"


def cell_si_fcc():
    """Si 金刚石（a=5.43 Å）：两原子，S(G) 有真实相位。"""
    half = 5.43 / 2.0
    return np.array([[0.0, half, half], [half, 0.0, half], [half, half, 0.0]]) * BOHR_PER_ANGSTROM


def positions_si_diamond(cell):
    return np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]]) @ cell


#: (case 名, UPF 路径, cell 构造器, 截断 Hartree, 位置构造器)。
CASES = (
    ("si_diamond", REPO_ROOT / "tests" / "data" / "Si.pz-n-nc.UPF", cell_si_fcc, 4.0,
     positions_si_diamond),
)


def _format_double(values):
    return " ".join(f"{float(value):.17g}" for value in np.asarray(values, dtype=np.float64).ravel())


def _format_complex(values):
    flat = np.asarray(values, dtype=np.complex128).ravel()
    return " ".join(f"{value.real:.17g} {value.imag:.17g}" for value in flat)


def write_case(name, upf_path, cell_builder, cutoff, position_builder):
    pseudopotential = read_upf(upf_path)
    if pseudopotential["nlcc"] is None:
        raise ValueError(f"{upf_path} has no PP_NLCC")
    grid_radius = np.asarray(pseudopotential["mesh"]["r"], dtype=np.float64)
    grid_weights = np.asarray(pseudopotential["mesh"]["rab"], dtype=np.float64)
    core_radial = np.asarray(pseudopotential["nlcc"], dtype=np.float64)
    z_valence = float(pseudopotential["header"]["z_valence"])

    cell = np.asarray(cell_builder(), dtype=np.float64)
    atom_positions = np.asarray(position_builder(cell), dtype=np.float64)
    pws = pw.enumerate_planewaves(cell, cutoff)
    sphere = np.asarray(pws["sphere_index"], dtype=np.int64)
    g_cart = np.asarray(pws["g_cart"], dtype=np.float64)[sphere]
    g_norm = np.sqrt(np.asarray(pws["g2"], dtype=np.float64)[sphere])
    volume = float(pws["volume"])

    structure_factor = np.asarray(
        calc_structure_factor(g_cart.reshape(-1, 3), atom_positions), dtype=np.complex128
    )
    rho_g = np.asarray(
        calc_rho_from_core(g_norm, structure_factor, grid_radius, grid_weights, core_radial, volume),
        dtype=np.complex128,
    )
    # 有效部分芯电荷（4πr²ρ_c 的离散积分）：赝势设计值，不归一化。
    core_charge = float(np.sum(4.0 * np.pi * grid_radius * grid_radius * core_radial * grid_weights))

    lines = [
        "version 1",
        f"case {name}",
        "reference python_calc_rho_from_core",
        f"natom {atom_positions.shape[0]}",
        f"volume {volume:.17g}",
        f"z_valence {z_valence:.17g}",
        f"core_charge {core_charge:.17g}",
        "atom_positions " + _format_double(atom_positions),
        f"nmesh {grid_radius.size}",
        "grid_radius " + _format_double(grid_radius),
        "grid_weights " + _format_double(grid_weights),
        "core_radial " + _format_double(core_radial),
        f"npt {g_norm.size}",
        "g_cart " + _format_double(g_cart),
        "g_norm " + _format_double(g_norm),
        "structure_factor " + _format_complex(structure_factor),
        "rho_g " + _format_complex(rho_g),
    ]
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / f"{name}.txt"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {path.relative_to(REPO_ROOT)}", flush=True)


def main():
    for case in CASES:
        write_case(*case)
    return 0


if __name__ == "__main__":
    sys.exit(main())
