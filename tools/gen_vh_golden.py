"""生成 G 空间对角场 + Hartree 势内核的 **Python 对照基准**（任务卡 wave-3/04）。

被测实现：``include/adm/scf/potential.h``
  - ``calc_g_squared_kinetic``（Miller 指标 + 倒格基本矢 → g_cart / |G|² / 动能对角）；
  - ``calc_vhartree``（vh(G)=4πρ(G)/|G|²，G=0 → 0）。
对照基线是 **Python 串行参考**：
  - ``python/adm/scf/planewave.py::enumerate_planewaves`` 的 ``g_cart`` / ``g2`` / ``kinetic``
    （``reciprocal = 2π·inv(cell).T``、``g_cart = triples @ reciprocal``、``kinetic = g2/2``）；
  - ``python/adm/scf/potential.py::calc_vhartree``。
即任务卡硬门「C++ == Python ~1e-12」。Python 侧不因本卡改动。

与本 rank 相关的只有**索引划分**（``planewave_mpi.decompose_sticks``，与 wave-3/02/03 同一份
T005 输入）：g_cart/g2/kinetic/rho_g/vh_g 都是逐 G 的量、与 rank 无关，故按全局球内数组算一次，
再取本 rank 局部系数序（``ig2isz`` 升序，= ``decompose_sticks`` 的 ``ig2npt`` 序列）的子集。

用法（每个 rank 数各跑一次；同一份数据按 rank 切分，故必须用对应的 ``-n``）::

    for P in 1 2 4; do
      micromamba run -n abk-mpi mpiexec -n $P python tools/gen_vh_golden.py
    done

输出：``tests/data/vh/<case>_p<P>.txt``（数值 ``%.17g`` 落盘，可精确回读）。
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
from adm.scf.potential import calc_vhartree  # noqa: E402

OUTPUT_DIR = REPO_ROOT / "tests" / "data" / "vh"
#: 密度系数种子（与 rank 无关：各 rank 只取自己那一列子集）。
SEED = 20250711


def cell_cubic():
    """简单立方 8 Bohr：倒格矢解析 |G|²=(2π/a)²(h²+k²+l²)，含 G=0。"""
    return 8.0 * np.eye(3)


def cell_si_fcc():
    """真实体系：Si 金刚石（a=5.43 Å），截断 0.6 Ha。"""
    half = 5.43 / 2.0
    return np.array([[0.0, half, half], [half, 0.0, half], [half, half, 0.0]]) * BOHR_PER_ANGSTROM


def cell_triclinic():
    """非对称三斜 cell：抓 ``reciprocal = 2π·inv(cell).T`` 的转置约定（对称 cell 抓不到）。"""
    return np.array([[4.0, 0.0, 0.0], [0.6, 5.0, 0.0], [0.2, 0.4, 6.5]])


#: (名字, cell 构造器, 截断 Hartree, 要生成的 rank 数集合)。
CASES = (
    ("cubic", cell_cubic, 2.0, (1, 2, 4)),
    ("si_fcc", cell_si_fcc, 0.6, (1, 2, 4)),
    ("triclinic", cell_triclinic, 1.5, (1, 2, 4)),
)


def _sticks_layout(pws):
    """球内棒升序的 (stick_len, stick_columns)；与 C++ 侧 T005 输入同一读法。"""
    nx, ny, nz = pws["grid_shape"]
    istick = (np.asarray(pws["sphere_index"], dtype=np.int64) // nz) % (nx * ny)
    counts = np.bincount(istick, minlength=nx * ny)
    active = np.flatnonzero(counts > 0)
    columns = np.stack([active // ny, active % ny], axis=1)
    return counts[active].astype(np.int64), columns.astype(np.int64)


def _format_complex(values):
    flat = np.asarray(values, dtype=np.complex128).ravel()
    return " ".join(f"{value.real:.17g} {value.imag:.17g}" for value in flat)


def _format_double(values):
    return " ".join(f"{float(value):.17g}" for value in np.asarray(values, dtype=np.float64).ravel())


def _format_int(values):
    return " ".join(str(int(value)) for value in np.asarray(values).ravel())


def run_case(name, builder, cutoff, comm):
    cell = np.asarray(builder(), dtype=np.float64)
    pws = pw.enumerate_planewaves(cell, cutoff)
    ngrid = pws["grid_shape"]
    npt = int(np.prod(ngrid))
    slab = pwm.decompose_slab(ngrid, comm)
    sticks = pwm.decompose_sticks(pws, comm)
    sphere = np.asarray(pws["sphere_index"], dtype=np.int64)

    # 全局球内密度系数：种子与 rank 无关（各 rank 只取自己那一份）。
    rng = np.random.default_rng(SEED)
    global_rho = rng.normal(size=sphere.size) + 1j * rng.normal(size=sphere.size)
    full_rho = np.zeros(npt, dtype=np.complex128)
    full_rho[sphere] = global_rho
    # Python 参考：整网格 vh（球外系数为 0；G=0 分量按中性化取 0），再取本 rank 子集。
    full_vh = np.asarray(calc_vhartree(full_rho, pws["g2"]), dtype=np.complex128)

    triples = np.asarray(pws["integer_triples"], dtype=np.int64)
    g_cart = np.asarray(pws["g_cart"], dtype=np.float64)
    g2 = np.asarray(pws["g2"], dtype=np.float64)
    kinetic = np.asarray(pws["kinetic"], dtype=np.float64)

    local = np.asarray(sticks["ig2npt"], dtype=np.int64)  # 本 rank 局部系数序 → 网格展平下标
    item = {
        "ng": int(local.size),
        "g_index_fft": np.asarray(sticks["ig2isz"], dtype=np.int64),
        "miller": triples[local].ravel(),
        "g_cart": g_cart[local].ravel(),
        "g_squared": g2[local],
        "kinetic": kinetic[local],
        "rho_g": full_rho[local],
        "vh_g": full_vh[local],
    }
    payload = {"ranks": comm.gather(item, root=0)}
    comm.Barrier()
    if comm.Get_rank() != 0:
        return 0

    stick_len, stick_columns = _sticks_layout(pws)
    owner = np.asarray(sticks["owner"], dtype=np.int64)
    active = np.flatnonzero(owner >= 0)
    lines = [
        "version 1",
        f"case {name}",
        "reference python_calc_vhartree",
        "ngrid {} {} {}".format(*ngrid),
        f"nrank {slab['nrank']}",
        f"ns_total {stick_len.size}",
        "stick_len " + _format_int(stick_len),
        "stick_columns " + _format_int(stick_columns),
        "owner " + _format_int(owner[active]),
        "nplane " + _format_int(slab["nplane"]),
        "cell " + _format_double(cell),
        f"cutoff {cutoff:.17g}",
        "reciprocal " + _format_double(pws["reciprocal"]),
    ]
    for rank, entry in enumerate(payload["ranks"]):
        lines.append(f"rank {rank}")
        lines.append(f"ng {entry['ng']}")
        lines.append(
            f"g_index_fft {entry['g_index_fft'].size} " + _format_int(entry["g_index_fft"])
        )
        lines.append(f"miller {entry['miller'].size} " + _format_int(entry["miller"]))
        lines.append(f"g_cart {entry['g_cart'].size} " + _format_double(entry["g_cart"]))
        lines.append(f"g_squared {entry['g_squared'].size} " + _format_double(entry["g_squared"]))
        lines.append(f"kinetic {entry['kinetic'].size} " + _format_double(entry["kinetic"]))
        lines.append(f"rho_g {entry['rho_g'].size} " + _format_complex(entry["rho_g"]))
        lines.append(f"vh_g {entry['vh_g'].size} " + _format_complex(entry["vh_g"]))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / f"{name}_p{comm.Get_size()}.txt"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {path.relative_to(REPO_ROOT)}", flush=True)
    return 0


def main():
    comm = MPI.COMM_WORLD
    for name, builder, cutoff, ranks in CASES:
        if comm.Get_size() not in ranks:
            continue
        run_case(name, builder, cutoff, comm)
        comm.Barrier()
    return 0


if __name__ == "__main__":
    sys.exit(main())
