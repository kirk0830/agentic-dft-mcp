"""生成势组装核的 **Python 对照基准**（任务卡 wave-3/16a-6e）。

被测实现：``include/abk/scf/potential.h::calc_potential_grid``
（三势独立输入 ``vh_g``（G 空间）/ ``vxc_grid``（实空间 double）/ ``vloc_g``（G 空间）
→ 两次 FFT + G 空间求和 → ``V(r)``）。

对照基线是 **Python 串行参考**（与 C++ 分布契约同源，见下）::

    V(G) = _assemble_potential(vh_g, vxc_grid, vloc_g, grid_shape)   # = vh + fft(vxc) + vloc
    V(r) = fft_g_to_grid(V(G), grid_shape)                          # = npt·ifftn(V(G))

即 ``python/abk/scf/run_scf/_potential.py::_assemble_potential`` 与
``python/abk/scf/planewave.py::fft_g_to_grid`` 逐字调用，**独立于 C++ 核**。三势本身只用来造
输入：``vh_g`` 由 ``calc_vhartree(fft(ρ))``、``vxc_grid`` 由 ``calc_exc_vxc_lda_pz(ρ)``、
``vloc_g`` 由真实 UPF 的 ``calc_vloc`` —— 都已在各自卡验收，落盘后 C++ 侧**用同值回调**，
从而隔离「组装」本身的正确性。

密度 ``ρ(r) = Σ_atoms A·exp(−α|r−R|²_minimage)``（解析、局部化 → 存在 ρ ≤ 1e-14 的真空区，
供 T4 钉 vxc==0）。

分布：密度 fullmesh（球 = 整个 FFT 网格）。本脚本**纯串行**算一遍全网格，再用
``planewave_mpi.decompose_slab`` / ``decompose_sticks``（以伪 comm 指定 P）取每个 rank 的
slab/stick 索引，把全局数组切成本地输入/输出落盘 —— 分布数学与 C++ 侧 T005 同一份 Python
参考（不另写一套划分）。这样 golden 不依赖 mpi4py，一个进程即可生成所有 P 的文件。

用法::

    micromamba run -n abk-py python tools/gen_potential_grid_golden.py

输出：``tests/data/potential_grid/<case>_p<P>.txt``（``%.17g`` 落盘，可精确回读）。
"""

from __future__ import annotations

# golden 必须逐字节可复现：多线程 BLAS 的求和序不确定，故在 import numpy 之前钉成单线程
# （numpy 在 import 时读取这些变量；须先于所有 abk/numpy 间接导入）。
import os

for _var in (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_var] = "1"

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from abk.io import read_upf  # noqa: E402
from abk.scf import BOHR_PER_ANGSTROM  # noqa: E402  (须在 sys.path 修正后导入)
from abk.scf import planewave as pw  # noqa: E402
from abk.scf import planewave_mpi as pwm  # noqa: E402
from abk.scf.potential import (  # noqa: E402
    calc_exc_vxc_lda_pz,
    calc_structure_factor,
    calc_vhartree,
    calc_vloc,
)
from abk.scf.run_scf._potential import _assemble_potential  # noqa: E402

OUTPUT_DIR = REPO_ROOT / "tests" / "data" / "potential_grid"
SI_UPF_PATH = REPO_ROOT / "tests" / "data" / "Si.pz-n-nc.UPF"
H_UPF_PATH = REPO_ROOT / "tests" / "data" / "H.LDA.UPF"


class _FakeComm:
    """固定 rank 数的伪通讯域：只充当 ``decompose_slab``/``decompose_sticks`` 的 (P, rank) 来源。"""

    def __init__(self, size):
        self._size = int(size)

    def Get_size(self):
        return self._size

    def Get_rank(self):
        return 0

    def Bcast(self, _buffer, root=0):  # 单进程即 root：广播是恒等
        return _buffer


def cell_si_fcc():
    """Si 金刚石（a=5.43 Å）。"""
    half = 5.43 / 2.0
    return np.array([[0.0, half, half], [half, 0.0, half], [half, half, 0.0]]) * BOHR_PER_ANGSTROM


def cell_cubic(a):
    return a * np.eye(3)


def positions_si_diamond(cell):
    return np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]]) @ cell


def positions_single_at_origin(_cell):
    return np.zeros((1, 3))


def full_mesh_pws(cell, grid_shape):
    """密度 fullmesh：球 = 整个 FFT 网格（在 FFT 频率序的展平下标上取全集）。"""
    axes = [np.rint(np.fft.fftfreq(count) * count).astype(int) for count in grid_shape]
    triples = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    reciprocal = 2.0 * np.pi * np.linalg.inv(np.asarray(cell)).T
    g_cart = triples @ reciprocal
    return {
        "grid_shape": tuple(int(value) for value in grid_shape),
        "sphere_index": np.arange(int(np.prod(grid_shape)), dtype=np.int64),
        "integer_triples": triples,
        "g_cart": g_cart,
        "g2": np.einsum("ij,ij->i", g_cart, g_cart),
        "volume": float(abs(np.linalg.det(np.asarray(cell)))),
    }


#: (case 名, UPF 路径, cell 构造器, 网格来源, 位置构造器, 高斯幅度, 高斯宽度, rank 集合)。
#: ``grid`` 为 ``("cutoff", cutoff)`` 取 enumerate_planewaves 的抗混叠网格，或 ``("shape", (nx,ny,nz))``
#: 用显式网格（sparse 用例：棒数 < rank 数 → 零棒/零行 rank 的集合语义）。
CASES = (
    ("si_diamond", SI_UPF_PATH, cell_si_fcc, ("cutoff", 2.0), positions_si_diamond, 1.0, 0.8,
     (1, 2, 4)),
    ("h_cubic", H_UPF_PATH, lambda: cell_cubic(8.0), ("cutoff", 2.0),
     positions_single_at_origin, 1.0, 1.2, (1, 2, 4)),
    ("sparse_grid", H_UPF_PATH, lambda: cell_cubic(8.0), ("shape", (3, 1, 5)),
     positions_single_at_origin, 0.8, 1.2, (1, 2, 4)),
)


def _format_complex(values):
    flat = np.asarray(values, dtype=np.complex128).ravel()
    return " ".join(f"{value.real:.17g} {value.imag:.17g}" for value in flat)


def _format_double(values):
    return " ".join(f"{float(value):.17g}" for value in np.asarray(values, dtype=np.float64).ravel())


def _format_int(values):
    return " ".join(str(int(value)) for value in np.asarray(values).ravel())


def _density_full(cell, positions, amplitude, width, grid_shape):
    """解析局部密度 → 全局网格（numpy C 序 ``(nx,ny,nz)``，与 ``fft_grid_to_g`` 同序）。"""
    nx, ny, nz = grid_shape
    frac = np.stack(
        np.meshgrid(np.arange(nx) / nx, np.arange(ny) / ny, np.arange(nz) / nz, indexing="ij"),
        axis=-1,
    )
    cart = frac @ np.asarray(cell)
    inverse_cell = np.linalg.inv(np.asarray(cell))
    rho = np.zeros(cart.shape[:-1], dtype=np.float64)
    for atom in np.asarray(positions):
        delta = (cart - atom) @ inverse_cell
        delta -= np.rint(delta)
        cart_delta = delta @ np.asarray(cell)
        rho += amplitude * np.exp(-width * np.einsum("...i,...i", cart_delta, cart_delta))
    return rho


def _to_slab_order(full, grid_shape):
    """C 序 ``(nx,ny,nz)`` → slab 序 ``[iz][iy][ix]``（x 最快）。"""
    nx, ny, nz = grid_shape
    return np.ascontiguousarray(np.asarray(full).reshape(nx, ny, nz).transpose(2, 1, 0)).ravel()


def _sticks_tables(pws):
    """升序球内棒的 (stick_len, stick_columns)，与 C++ 侧 T005 输入同一读法。"""
    nx, ny, nz = pws["grid_shape"]
    istick = (np.asarray(pws["sphere_index"], dtype=np.int64) // nz) % (nx * ny)
    lengths = np.bincount(istick, minlength=nx * ny)
    active = np.flatnonzero(lengths > 0)
    columns = np.stack([active // ny, active % ny], axis=1)
    return lengths[active].astype(np.int64), columns.astype(np.int64)


def _mapping_tables(pws, sticks):
    """本 rank 的 T003 索引表（局部系数序 = ``ig2isz`` 升序）。"""
    idx = np.asarray(sticks["ig2npt"], dtype=np.int64)
    nx, ny, _ = pws["grid_shape"]
    triples = np.asarray(pws["integer_triples"], dtype=np.int64)[idx]
    ix, iy, iz = np.unravel_index(idx, pws["grid_shape"])
    return {
        "g_index_fft": np.asarray(sticks["ig2isz"], dtype=np.int64),
        "g_index_grid": np.asarray((iz * ny + iy) * nx + ix, dtype=np.int64),
        "g_index_glb": np.searchsorted(np.asarray(pws["sphere_index"]), idx).astype(np.int64),
        "g_miller_index": triples.astype(np.int64).ravel(),
    }


def _global_arrays(upf_path, cell, positions, amplitude, width, pws):
    """串行参考：三势输入与 V(G)/V(r) 全网格（C 序），逐字调用权威参考函数。"""
    grid_radius, grid_weights, local_radial, valence_charge = _read_radial(upf_path)
    grid_shape = pws["grid_shape"]
    rho_full = _density_full(cell, positions, amplitude, width, grid_shape).reshape(-1)

    rho_g = np.asarray(pw.fft_grid_to_g(rho_full, grid_shape), dtype=np.complex128)
    vh_full = np.asarray(calc_vhartree(rho_g, pws["g2"]), dtype=np.complex128)
    _, vxc_flat = calc_exc_vxc_lda_pz(rho_full)
    vxc_full = np.ascontiguousarray(vxc_flat, dtype=np.float64)

    atom_factor = np.asarray(
        calc_structure_factor(np.asarray(pws["g_cart"]).reshape(-1, 3), positions),
        dtype=np.complex128,
    )
    vloc_full = np.asarray(
        calc_vloc(
            np.asarray(pws["g_cart"]).reshape(-1, 3),
            atom_factor,
            grid_radius,
            grid_weights,
            local_radial,
            float(pws["volume"]),
            valence_charge,
        ),
        dtype=np.complex128,
    )

    potential_g = np.asarray(_assemble_potential(vh_full, vxc_full, vloc_full, grid_shape),
                             dtype=np.complex128)
    vxc_only = np.asarray(pw.fft_grid_to_g(vxc_full, grid_shape), dtype=np.complex128)
    potential_grid = np.asarray(pw.fft_g_to_grid(potential_g, grid_shape), dtype=np.complex128)
    return {
        "rho_slab_order": _to_slab_order(rho_full, grid_shape),
        "vxc_slab_order": _to_slab_order(vxc_full, grid_shape),        "vh_full": vh_full,
        "vloc_full": vloc_full,
        "vxc_only": vxc_only,
        "potential_g": potential_g,
        "potential_grid_slab_order": _to_slab_order(potential_grid, grid_shape),
    }


def _read_radial(upf_path):
    pseudopotential = read_upf(upf_path)
    return (
        np.asarray(pseudopotential["mesh"]["r"], dtype=np.float64),
        np.asarray(pseudopotential["mesh"]["rab"], dtype=np.float64),
        np.asarray(pseudopotential["local"], dtype=np.float64),
        float(pseudopotential["header"]["z_valence"]),
    )


def _rank_entries(pws, globals_, nrank):
    """每个 rank 的本地索引与数值切片（分布数学来自 pwm，带伪 comm 指定 P）。"""
    stick_len, stick_columns = _sticks_tables(pws)
    comm = _FakeComm(nrank)
    slab = pwm.decompose_slab(pws["grid_shape"], comm)
    sticks = pwm.decompose_sticks(pws, comm)
    nx, ny, _ = pws["grid_shape"]
    npt_plane = nx * ny
    entries = []
    for irank in range(nrank):
        nplane = int(slab["nplane"][irank])
        zstart = int(slab["zstart"][irank])
        indexes = (np.arange(zstart, zstart + nplane)[:, None] * npt_plane
                   + np.arange(npt_plane)[None, :]).ravel()
        local = _local_coefficients(pws, np.asarray(sticks["stick_groups"][irank], dtype=np.int64))
        entries.append(
            {
                "npt_loc": int(indexes.size),
                "ng": int(local["idx"].size),
                **local["tables"],
                "vh_g": globals_["vh_full"][local["idx"]],
                "vloc_g": globals_["vloc_full"][local["idx"]],
                "vxc_only": globals_["vxc_only"][local["idx"]],
                "potential_g": globals_["potential_g"][local["idx"]],
                "vxc_grid": globals_["vxc_slab_order"][indexes],
                "rho_grid": globals_["rho_slab_order"][indexes],
                "potential_grid": globals_["potential_grid_slab_order"][indexes],
            }
        )
    return stick_len, stick_columns, sticks["owner"], slab["nplane"], entries


def _local_coefficients(pws, mine):
    """给定本 rank 的全局棒号，产本地系数序（棒升序 × iz 升序）与其 T003 索引表。"""
    nx, ny, nz = pws["grid_shape"]
    sphere = np.asarray(pws["sphere_index"], dtype=np.int64)
    ix, iy, iz = np.unravel_index(sphere, pws["grid_shape"])
    istick = ix * ny + iy
    chosen = np.flatnonzero(np.isin(istick, mine))
    local_of_stick = np.full(nx * ny, -1, dtype=np.int64)
    local_of_stick[mine] = np.arange(mine.size, dtype=np.int64)
    key = local_of_stick[istick[chosen]] * nz + iz[chosen]
    order = np.argsort(key)
    idx = sphere[chosen][order]
    triples = np.asarray(pws["integer_triples"], dtype=np.int64)[idx]
    rx, ry, rz = np.unravel_index(idx, pws["grid_shape"])
    tables = {
        "g_index_fft": key[order].astype(np.int64),
        "g_index_grid": np.asarray((rz * ny + ry) * nx + rx, dtype=np.int64),
        "g_index_glb": np.searchsorted(sphere, idx).astype(np.int64),
        "g_miller_index": triples.astype(np.int64).ravel(),
    }
    return {"idx": idx, "tables": tables}


def run_case(name, upf_path, cell_builder, grid_source, position_builder, amplitude, width, ranks):
    cell = np.asarray(cell_builder(), dtype=np.float64)
    positions = np.asarray(position_builder(cell), dtype=np.float64)
    if grid_source[0] == "cutoff":
        grid_shape = pw.enumerate_planewaves(cell, grid_source[1])["grid_shape"]
    else:
        grid_shape = tuple(int(value) for value in grid_source[1])
    pws = full_mesh_pws(cell, grid_shape)
    globals_ = _global_arrays(upf_path, cell, positions, amplitude, width, pws)

    for nrank in ranks:
        if nrank > grid_shape[2]:
            continue
        stick_len, stick_columns, owner, nplane, entries = _rank_entries(pws, globals_, nrank)
        lines = [
            "version 1",
            f"case {name}",
            "reference python_assemble_potential",
            "ngrid {} {} {}".format(*grid_shape),
            f"nrank {nrank}",
            f"ns_total {stick_len.size}",
            f"volume {float(pws['volume']):.17g}",
            "stick_len " + _format_int(stick_len),
            "stick_columns " + _format_int(stick_columns),
            "owner " + _format_int(owner[np.flatnonzero(owner >= 0)]),
            "nplane " + _format_int(nplane),
        ]
        for irank, entry in enumerate(entries):
            lines.append(f"rank {irank}")
            lines.append(f"npt_loc {entry['npt_loc']}")
            lines.append(f"ng {entry['ng']}")
            lines.append(
                f"g_index_fft {entry['g_index_fft'].size} " + _format_int(entry["g_index_fft"])
            )
            lines.append(
                f"g_index_grid {entry['g_index_grid'].size} " + _format_int(entry["g_index_grid"])
            )
            lines.append(
                f"g_index_glb {entry['g_index_glb'].size} " + _format_int(entry["g_index_glb"])
            )
            lines.append(
                f"g_miller_index {entry['g_miller_index'].size} "
                + _format_int(entry["g_miller_index"])
            )
            lines.append(f"vh_g {entry['ng']} " + _format_complex(entry["vh_g"]))
            lines.append(f"vloc_g {entry['ng']} " + _format_complex(entry["vloc_g"]))
            lines.append(f"vxc_grid {entry['npt_loc']} " + _format_double(entry["vxc_grid"]))
            lines.append(f"rho_grid {entry['npt_loc']} " + _format_double(entry["rho_grid"]))
            lines.append(f"vxc_only {entry['ng']} " + _format_complex(entry["vxc_only"]))
            lines.append(f"potential_g {entry['ng']} " + _format_complex(entry["potential_g"]))
            lines.append(
                f"potential_grid {entry['npt_loc']} " + _format_complex(entry["potential_grid"])
            )
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        path = OUTPUT_DIR / f"{name}_p{nrank}.txt"
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"wrote {path.relative_to(REPO_ROOT)}", flush=True)


def main():
    for case in CASES:
        run_case(*case)
    return 0


if __name__ == "__main__":
    sys.exit(main())
