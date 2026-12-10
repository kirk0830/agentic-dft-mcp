"""生成结构因子内核的 **Python 对照基准**（任务卡 wave-3/06）。

被测实现：``include/adm/scf/structure_factor.h::calc_structure_factor``
（``S(G) = Σ_a e^{−iG·R_a}``，离子位置单位权重，G 空间逐系数本地 elementwise）。

对照基线是 **Python 串行参考** ``python/adm/scf/potential.py::calc_structure_factor``
（``np.exp(-1j * (g_cart @ atom_positions.T)).sum(axis=1)``），即任务卡硬门「C++ == Python ~1e-12」。
Python 侧不因本卡改动。

与本 rank 有关的只有**索引划分**（``planewave_mpi.decompose_sticks``，与 wave-3/02–05 同一份
T005 输入）：``g_cart`` 是逐 G 的量，故按全局球内数组算一次，再取本 rank 局部系数序
（``ig2isz`` 升序）的子集；原子位置与 rank 无关，文件里只存一份。

用法（每个 P 各跑一次；同一份数据按 rank 切分，故必须用对应的 ``-n``）::

    for P in 1 2 4; do
      micromamba run -n abk-mpi mpiexec -n $P python tools/gen_structure_factor_golden.py
    done

输出：``tests/data/structure_factor/<case>_p<P>.txt``（数值 ``%.17g`` 落盘，可精确回读）。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from mpi4py import MPI

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from adm.scf import BOHR_PER_ANGSTROM  # noqa: E402  (须在 sys.path 修正后导入)
from adm.scf import planewave as pw  # noqa: E402
from adm.scf import planewave_mpi as pwm  # noqa: E402
from adm.scf.potential import calc_structure_factor  # noqa: E402

OUTPUT_DIR = REPO_ROOT / "tests" / "data" / "structure_factor"


def cell_cubic():
    """简单立方 8 Bohr：球内含 G=0，解析 S(0) = natom。"""
    return 8.0 * np.eye(3)


def cell_si_fcc():
    """真实体系：Si 金刚石（a=5.43 Å），截断 0.6 Ha。"""
    half = 5.43 / 2.0
    return np.array([[0.0, half, half], [half, 0.0, half], [half, half, 0.0]]) * BOHR_PER_ANGSTROM


def cell_triclinic():
    """非对称三斜 cell：抓相位符号约定与 G·R 点积序（对称 cell 抓不到）。"""
    return np.array([[4.0, 0.0, 0.0], [0.6, 5.0, 0.0], [0.2, 0.4, 6.5]])


def positions_single_atom():
    """单原子、非对称一般位置（不在原点）：S(G) 模恒 1、相位 −G·R。"""
    return np.array([[0.37, -1.13, 2.71]])


def positions_si_diamond(cell):
    """金刚石两原子：分数坐标 [0,0,0] 与 [1/4,1/4,1/4]。"""
    return np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]]) @ cell


def positions_triclinic_asym(cell):
    """三个一般位置的原子（分数坐标非对称、非有理简单比）。"""
    fractional = np.array([[0.0, 0.0, 0.0], [0.173, 0.361, 0.529], [0.611, 0.107, 0.883]])
    return fractional @ cell


#: (名字, cell 构造器, 截断 Hartree, 位置构造器, 要生成的 rank 数集合)。
#: ``small_sphere`` 的球内只有 G=0（1 个系数）：P=2/4 时出现**零本地系数 rank**，覆盖空本地集路径。
CASES = (
    ("single_atom", cell_cubic, 2.0, lambda cell: positions_single_atom(), (1, 2, 4)),
    ("si_diamond", cell_si_fcc, 0.6, positions_si_diamond, (1, 2, 4)),
    ("triclinic_asym", cell_triclinic, 1.5, positions_triclinic_asym, (1, 2, 4)),
    ("small_sphere", cell_triclinic, 0.05, positions_triclinic_asym, (1, 2, 4)),
)


def _format_complex(values):
    flat = np.asarray(values, dtype=np.complex128).ravel()
    return " ".join(f"{value.real:.17g} {value.imag:.17g}" for value in flat)


def _format_double(values):
    return " ".join(f"{float(value):.17g}" for value in np.asarray(values, dtype=np.float64).ravel())


def run_case(name, cell_builder, cutoff, position_builder, comm):
    cell = np.asarray(cell_builder(), dtype=np.float64)
    atom_positions = np.asarray(position_builder(cell), dtype=np.float64)
    pws = pw.enumerate_planewaves(cell, cutoff)
    sticks = pwm.decompose_sticks(pws, comm)
    g_cart = np.asarray(pws["g_cart"], dtype=np.float64)

    local = np.asarray(sticks["ig2npt"], dtype=np.int64)  # 本 rank 局部系数序 → 全局球内序号
    local_g_cart = g_cart[local]
    # Python 参考：只对本 rank 的局部 G 求 S(G)（与 C++ 侧同输入）。
    local_factor = np.asarray(
        calc_structure_factor(local_g_cart.reshape(-1, 3), atom_positions), dtype=np.complex128
    )
    item = {
        "ng": int(local.size),
        "g_cart": local_g_cart.ravel(),
        "structure_factor": local_factor,
    }
    payload = {"ranks": comm.gather(item, root=0)}
    comm.Barrier()
    if comm.Get_rank() != 0:
        return 0

    lines = [
        "version 1",
        f"case {name}",
        "reference python_calc_structure_factor",
        f"nrank {comm.Get_size()}",
        f"natom {atom_positions.shape[0]}",
        "cell " + _format_double(cell),
        f"cutoff {cutoff:.17g}",
        "atom_positions " + _format_double(atom_positions),
    ]
    for rank, entry in enumerate(payload["ranks"]):
        lines.append(f"rank {rank}")
        lines.append(f"ng {entry['ng']}")
        lines.append(f"g_cart {entry['g_cart'].size} " + _format_double(entry["g_cart"]))
        lines.append(
            f"structure_factor {entry['structure_factor'].size} "
            + _format_complex(entry["structure_factor"])
        )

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
