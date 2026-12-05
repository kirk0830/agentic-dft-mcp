"""生成局域赝势内核的 **Python 对照基准**（任务卡 wave-3/08）。

被测实现：``include/abk/scf/potential.h::calc_vloc``
（UPF 局域赝势的倒空间值，长程 ``−Z/r`` 尾解析扣除 + 结构因子 + 有限的 ``G=0`` 分量 α_Z）。

对照基线是 **Python 串行参考** ``python/abk/scf/potential.py::calc_vloc``，即任务卡硬门
「C++ == Python ~1e-12」。Python 侧不因本卡改动。

径向数据来自真实 UPF（``tests/data/Si.pz-n-nc.UPF``，``abk.io.read_upf`` 产
``mesh.r`` / ``mesh.rab`` / ``local``（已换算到 Hartree）/ ``header.z_valence``），
故被测量含真实赝势的芯区结构与大 r 的裸库仑尾（短程化正是针对它）。

与本 rank 有关的只有**索引划分**（``planewave_mpi.decompose_sticks``，与 wave-3/02–07 同一份
T005 输入）：``g_squared`` / ``S(G)`` / ``V_loc(G)`` 都是逐 G 的量，故按全局球内数组算一次，
再取本 rank 局部系数序的子集；径向网格、Ω、Z 与 rank 无关，文件里只存一份。

用法（每个 P 各跑一次；同一份数据按 rank 切分，故必须用对应的 ``-n``）::

    for P in 1 2 4; do
      micromamba run -n abk-mpi mpiexec -n $P python tools/gen_vloc_golden.py
    done

输出：``tests/data/vloc/<case>_p<P>.txt``（数值 ``%.17g`` 落盘，可精确回读）。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from mpi4py import MPI

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from abk.io import read_upf  # noqa: E402
from abk.scf import BOHR_PER_ANGSTROM  # noqa: E402  (须在 sys.path 修正后导入)
from abk.scf import planewave as pw  # noqa: E402
from abk.scf import planewave_mpi as pwm  # noqa: E402
from abk.scf.potential import calc_structure_factor, calc_vloc  # noqa: E402

OUTPUT_DIR = REPO_ROOT / "tests" / "data" / "vloc"
#: wave-1 解析出的 Si 赝势（PP_LOCAL 来自文件，Ry 已在 I/O 边界换算成 Hartree）。
UPF_PATH = REPO_ROOT / "tests" / "data" / "Si.pz-n-nc.UPF"


def cell_cubic():
    """简单立方 8 Bohr：球内含 G=0，且倒格矢是解析值，便于人工核对。"""
    return 8.0 * np.eye(3)


def cell_si_fcc():
    """真实体系：Si 金刚石（a=5.43 Å）。"""
    half = 5.43 / 2.0
    return np.array([[0.0, half, half], [half, 0.0, half], [half, half, 0.0]]) * BOHR_PER_ANGSTROM


def cell_triclinic():
    """非对称三斜 cell：抓相位符号约定与 ``2π·inv(cell).T`` 的转置约定（对称 cell 抓不到）。"""
    return np.array([[4.0, 0.0, 0.0], [0.6, 5.0, 0.0], [0.2, 0.4, 6.5]])


def positions_single_at_origin(_cell):
    """单原子 R = 0：S(G) ≡ 1，``V_loc(G) = (4π/Ω)·form_factor``（装配路径的解析钉）。"""
    return np.zeros((1, 3))


def positions_si_diamond(cell):
    """金刚石两原子：分数坐标 [0,0,0] 与 [1/4,1/4,1/4]。"""
    return np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]]) @ cell


def positions_triclinic_asym(cell):
    """三个一般位置（分数坐标非对称、非有理简单比）：S(G) 有真实相位，抓组装与 G·R 序。"""
    fractional = np.array([[0.0, 0.0, 0.0], [0.173, 0.361, 0.529], [0.611, 0.107, 0.883]])
    return fractional @ cell


#: (名字, cell 构造器, 截断 Hartree, 位置构造器, 要生成的 rank 数集合)。
#: ``zero_wavevector_only`` 的球内只有 G=0（1 个系数）：专测 α_Z 分支，
#: 且 P=2/4 时出现**零本地系数 rank**，覆盖空本地集路径。
CASES = (
    ("si_triclinic", cell_triclinic, 6.0, positions_triclinic_asym, (1, 2, 4)),
    ("si_diamond", cell_si_fcc, 4.0, positions_si_diamond, (1, 2, 4)),
    ("single_at_origin", cell_cubic, 2.0, positions_single_at_origin, (1, 2, 4)),
    ("zero_wavevector_only", cell_triclinic, 0.05, positions_triclinic_asym, (1, 2, 4)),
)


def _format_complex(values):
    flat = np.asarray(values, dtype=np.complex128).ravel()
    return " ".join(f"{value.real:.17g} {value.imag:.17g}" for value in flat)


def _format_double(values):
    return " ".join(f"{float(value):.17g}" for value in np.asarray(values, dtype=np.float64).ravel())


def _read_radial():
    """UPF 径向数据：V_loc(r)（Hartree）、r/rab（Bohr）与 Z（价电子数）。"""
    pseudopotential = read_upf(UPF_PATH)
    return (
        np.asarray(pseudopotential["mesh"]["r"], dtype=np.float64),
        np.asarray(pseudopotential["mesh"]["rab"], dtype=np.float64),
        np.asarray(pseudopotential["local"], dtype=np.float64),
        float(pseudopotential["header"]["z_valence"]),
    )


def run_case(name, cell_builder, cutoff, position_builder, comm):
    grid_radius, grid_weights, local_radial, valence_charge = _read_radial()
    cell = np.asarray(cell_builder(), dtype=np.float64)
    atom_positions = np.asarray(position_builder(cell), dtype=np.float64)
    pws = pw.enumerate_planewaves(cell, cutoff)
    sticks = pwm.decompose_sticks(pws, comm)
    g_cart = np.asarray(pws["g_cart"], dtype=np.float64)
    g_squared = np.asarray(pws["g2"], dtype=np.float64)
    volume = float(pws["volume"])

    local = np.asarray(sticks["ig2npt"], dtype=np.int64)  # 本 rank 局部系数序 → 全局球内序号
    local_g_cart = g_cart[local]
    # Python 参考：只对本 rank 的局部 G 算 S(G) 与 V_loc(G)（与 C++ 侧同输入）。
    local_factor = np.asarray(
        calc_structure_factor(local_g_cart.reshape(-1, 3), atom_positions), dtype=np.complex128
    )
    local_vloc = np.asarray(
        calc_vloc(
            local_g_cart.reshape(-1, 3),
            local_factor,
            grid_radius,
            grid_weights,
            local_radial,
            volume,
            valence_charge,
        ),
        dtype=np.complex128,
    )
    item = {
        "ng": int(local.size),
        "g_squared": g_squared[local],
        "structure_factor": local_factor,
        "vloc_g": local_vloc,
    }
    payload = {"ranks": comm.gather(item, root=0)}
    comm.Barrier()
    if comm.Get_rank() != 0:
        return 0

    lines = [
        "version 1",
        f"case {name}",
        "reference python_calc_vloc",
        f"nrank {comm.Get_size()}",
        f"natom {atom_positions.shape[0]}",
        "cell " + _format_double(cell),
        f"cutoff {cutoff:.17g}",
        "atom_positions " + _format_double(atom_positions),
        f"volume {volume:.17g}",
        f"valence_charge {valence_charge:.17g}",
        f"nmesh {grid_radius.size}",
        "grid_radius " + _format_double(grid_radius),
        "grid_weights " + _format_double(grid_weights),
        "local_radial " + _format_double(local_radial),
    ]
    for rank, entry in enumerate(payload["ranks"]):
        lines.append(f"rank {rank}")
        lines.append(f"ng {entry['ng']}")
        lines.append(f"g_squared {entry['g_squared'].size} " + _format_double(entry["g_squared"]))
        lines.append(
            f"structure_factor {entry['structure_factor'].size} "
            + _format_complex(entry["structure_factor"])
        )
        lines.append(f"vloc_g {entry['vloc_g'].size} " + _format_complex(entry["vloc_g"]))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / f"{name}_p{comm.Get_size()}.txt"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {path.relative_to(REPO_ROOT)}", flush=True)
    return 0


def main():
    comm = MPI.COMM_WORLD
    for name, cell_builder, cutoff, position_builder, ranks in CASES:
        if comm.Get_size() not in ranks:
            continue
        run_case(name, cell_builder, cutoff, position_builder, comm)
        comm.Barrier()
    return 0


if __name__ == "__main__":
    sys.exit(main())
