"""生成 C++ 实空间密度内核 ``calc_rho_from_wfc`` 的 **Python 对照基准**（任务卡 wave-3/03）。

被测实现：``include/abk/scf/rho.h`` 的 ``calc_rho_from_wfc``（单 k、逐带循环调用 wave-3/02
单带 3-pass FFT）。对照基线是 **Python 串行参考**
``python/abk/scf/density.py::calc_rho_from_wfc``（``ρ=Σ_i f_i|ψ_i|²``、``ψ=fft_g_to_grid/√volume``），
即任务卡硬门「C++ rho == Python calc_rho_from_wfc ~1e-12」。

索引序陷阱（``docs/design/python-scf-flow.md`` §3.16）：Python 串行 ``reshape(nx,ny,nz)`` C 序是
**z 最快**，C++ slab 是 ``[iz][iy][ix]`` **x 最快**。ρ 是逐格点实数量，故按存储序换序即可：
``rho_slab = reshape(rho_c, (nx,ny,nz)).transpose(2,1,0).ravel()``，再按 rank 的 z 区间切 slab。

波函数系数在分布式下按 T003 本地系数序切给各 rank（与 ``gen_fft_golden.py`` 同一读法）：
每个 rank 只持有 ``g_index_glb`` 指定的那几列全局球内系数；所有 rank 的切片合起来覆盖整份
全局球内系数，逐带逆 FFT 重建出同一物理场。

用法（每个 rank 数各跑一次；同一份数据按 rank 切分，故必须用对应的 ``-n``）::

    for P in 1 2 4; do
      micromamba run -n abk-mpi mpiexec -n $P python tools/gen_rho_golden.py
    done

输出：``tests/data/rho/<case>_p<P>.txt``（数值 ``%.17g`` 落盘，可精确回读）。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from mpi4py import MPI

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from abk.scf import BOHR_PER_ANGSTROM  # noqa: E402  (须在 sys.path 修正后导入)
from abk.scf import planewave as pw  # noqa: E402
from abk.scf import planewave_mpi as pwm  # noqa: E402
from abk.scf.density import calc_rho_from_wfc  # noqa: E402

OUTPUT_DIR = REPO_ROOT / "tests" / "data" / "rho"
#: 随机数据种子基数（与 P 和 rank 一起决定，保证可复现）。
SEED = 20250710


def _sphere_index(grid_shape, columns):
    """由 [(ix,iy,[iz...])] 构造串行 C 序展平下标 ``(ix*ny+iy)*nz+iz``（升序去重）。"""
    nx, ny, nz = grid_shape
    index = []
    for ix, iy, planes in columns:
        assert 0 <= ix < nx and 0 <= iy < ny
        for iz in planes:
            assert 0 <= iz < nz
            index.append((ix * ny + iy) * nz + iz)
    return {"grid_shape": tuple(grid_shape), "sphere_index": np.unique(np.array(index, dtype=np.int64))}


def case_grid4x3x5():
    """小网格、多根球内棒、``nz`` 不被 rank 数整除；三轴长度全不同（抓 x 最快/z 最快混淆）。"""
    return _sphere_index(
        (4, 3, 5),
        [(0, 0, [0, 1, 4]), (3, 2, [2]), (2, 1, [0, 2, 3, 4]), (1, 0, [1]), (3, 0, [0])],
    )


def case_zero_stick():
    """只有两根球内棒：``P=4`` 时必有 rank 一条棒都分不到（零棒 rank 的集合语义）。"""
    return _sphere_index((3, 3, 4), [(1, 1, [0, 2, 3]), (0, 2, [1, 3])])


def case_si_tiny():
    """真实体系：Si 金刚石 0.6 Ha → 9³ 网格、7 根球内棒。"""
    half = 5.43 / 2.0
    cell = np.array([[0.0, half, half], [half, 0.0, half], [half, half, 0.0]]) * BOHR_PER_ANGSTROM
    pws = pw.enumerate_planewaves(cell, 0.6)
    return pws, abs(float(np.linalg.det(cell)))


def _si_tiny():
    return case_si_tiny()[0]


def _si_tiny_volume():
    return case_si_tiny()[1]


#: (名字, 构造器, 体积, [带占据数], 要生成的 rank 数集合)。
#: 多带用例含一条占据 0 的带（不贡献）与一条部分占据带（比例权重）；单带用例取闭壳层 2。
CASES = (
    ("grid4x3x5", case_grid4x3x5, 100.0, (2.0, 1.3, 0.0), (1, 2, 4)),
    ("zero_stick", case_zero_stick, 40.0, (1.0, 0.7), (2, 4)),
    ("si_tiny", _si_tiny, None, (2.0,), (2, 4)),  # volume=None ⇒ 用晶胞体积
)


def _sticks_layout(pws):
    """球内棒升序的 (stick_len, stick_columns)；与 C++ 侧 T005 输入同一读法。"""
    nx, ny, nz = pws["grid_shape"]
    istick = (np.asarray(pws["sphere_index"], dtype=np.int64) // nz) % (nx * ny)
    counts = np.bincount(istick, minlength=nx * ny)
    active = np.flatnonzero(counts > 0)
    columns = np.stack([active // ny, active % ny], axis=1)
    return counts[active].astype(np.int64), columns.astype(np.int64)


def _mapping_tables(pws, sticks):
    """本 rank 的 T003 索引表（局部系数序 = ``ig2isz`` 升序，与 Python 参考同一索引空间）。"""
    idx = np.asarray(sticks["ig2npt"], dtype=np.int64)
    nx, ny, nz = pws["grid_shape"]
    ix, iy, iz = np.unravel_index(idx, pws["grid_shape"])
    sphere = np.asarray(pws["sphere_index"], dtype=np.int64)
    return {
        "g_index_fft": np.asarray(sticks["ig2isz"], dtype=np.int64),
        "g_index_grid": np.asarray((iz * ny + iy) * nx + ix, dtype=np.int64),
        "g_index_glb": np.searchsorted(sphere, idx).astype(np.int64),
        "g_miller_index": np.stack([ix, iy, iz], axis=1).astype(np.int64).ravel(),
    }


def _to_slab_order(serial_values, ngrid):
    """串行 C 序 ``(nx,ny,nz)`` 展平 → slab 序 ``[iz][iy][ix]``（x 最快）。"""
    nx, ny, nz = ngrid
    values = np.reshape(np.asarray(serial_values), (nx, ny, nz))
    return np.ascontiguousarray(values.transpose(2, 1, 0)).ravel()


def _format_complex(values):
    flat = np.asarray(values, dtype=np.complex128).ravel()
    return " ".join(f"{value.real:.17g} {value.imag:.17g}" for value in flat)


def _format_double(values):
    return " ".join(f"{float(value):.17g}" for value in np.asarray(values, dtype=np.float64).ravel())


def _format_int(values):
    return " ".join(str(int(value)) for value in np.asarray(values).ravel())


def run_case(name, builder, volume, occupations, comm):
    pws = builder()
    ngrid = pws["grid_shape"]
    npt = int(np.prod(ngrid))
    slab = pwm.decompose_slab(ngrid, comm)
    sticks = pwm.decompose_sticks(pws, comm)
    sphere = np.asarray(pws["sphere_index"], dtype=np.int64)
    occupations = np.asarray(occupations, dtype=np.float64)
    nband = occupations.size
    if volume is None:
        volume = _si_tiny_volume()

    # 全局球内系数：种子与 rank 无关（各 rank 只取自己那一份 ⇒ 合起来是同一物理波函数）。
    rng = np.random.default_rng(SEED)
    global_wfc = rng.normal(size=(nband, sphere.size)) + 1j * rng.normal(
        size=(nband, sphere.size)
    )

    # Python 串行参考：整网格 (nband, npt) 系数（球外 0）→ calc_rho_from_wfc → C 序 ρ → slab 序。
    full_wfc = np.zeros((nband, npt), dtype=np.complex128)
    full_wfc[:, sphere] = global_wfc
    rho_c = np.asarray(calc_rho_from_wfc(full_wfc, occupations, volume, ngrid), dtype=np.float64)
    rho_slab = _to_slab_order(rho_c, ngrid)

    tables = _mapping_tables(pws, sticks)
    # 本 rank 本地系数序 (nb, ng)：取全局球内系数在 g_index_glb 处的列。
    wfc_local = np.ascontiguousarray(global_wfc[:, tables["g_index_glb"]])
    npt_plane = slab["npt_plane"]
    local = slice(
        slab["zstart_loc"] * npt_plane, (slab["zstart_loc"] + slab["nplane_loc"]) * npt_plane
    )
    item = {
        "npt_loc": int(slab["npt_loc"]),
        "ng": int(sticks["ng"]),
        "g_index_fft": np.asarray(tables["g_index_fft"], dtype=np.int64),
        "wfc": np.ascontiguousarray(wfc_local, dtype=np.complex128),
        "rho": np.ascontiguousarray(rho_slab[local], dtype=np.float64),
    }
    payload = {
        "owner": np.asarray(sticks["owner"], dtype=np.int64),
        "ranks": comm.gather(item, root=0),
    }
    comm.Barrier()
    if comm.Get_rank() != 0:
        return 0

    stick_len, stick_columns = _sticks_layout(pws)
    active = np.flatnonzero(payload["owner"] >= 0)
    lines = [
        "version 1",
        f"case {name}",
        "reference serial_rho",
        "ngrid {} {} {}".format(*ngrid),
        f"nrank {slab['nrank']}",
        f"ns_total {stick_len.size}",
        "stick_len " + _format_int(stick_len),
        "stick_columns " + _format_int(stick_columns),
        "owner " + _format_int(payload["owner"][active]),
        "nplane " + _format_int(slab["nplane"]),
        f"volume {volume:.17g}",
        f"nband {nband}",
        "occupation " + _format_double(occupations),
    ]
    for rank, item in enumerate(payload["ranks"]):
        lines.append(f"rank {rank}")
        lines.append(f"npt_loc {item['npt_loc']}")
        lines.append(f"ng {item['ng']}")
        lines.append(f"g_index_fft {item['g_index_fft'].size} " + _format_int(item["g_index_fft"]))
        lines.append(f"wfc {item['wfc'].size} " + _format_complex(item["wfc"]))
        lines.append(f"rho {item['rho'].size} " + _format_double(item["rho"]))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / f"{name}_p{comm.Get_size()}.txt"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {path.relative_to(REPO_ROOT)}", flush=True)
    return 0


def main():
    comm = MPI.COMM_WORLD
    for name, builder, volume, occupations, ranks in CASES:
        if comm.Get_size() not in ranks:
            continue
        run_case(name, builder, volume, occupations, comm)
        comm.Barrier()
    return 0


if __name__ == "__main__":
    sys.exit(main())
