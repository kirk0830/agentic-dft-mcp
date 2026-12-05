"""生成 C++ 3-pass FFT 内核的 **Python 对照基准**（任务卡 wave-3/02）。

被对照的实现分两类（任务卡硬门）：

1. **并行参考**（``python/abk/scf/planewave_mpi.py``，wave-2/22）：
   :func:`fft_grid_to_g_mpi` / :func:`fft_g_to_grid_mpi`——同样的 z-slab/z-pencil 分布、
   同样的 3-pass 变换序，故 C++ 与它同输入同输出（FFTW vs pocketfft 的舍入差异 ~1e-12）。
2. **串行参考**（``python/abk/scf/planewave.py``）：:func:`fft_grid_to_g` / :func:`fft_g_to_grid`。
   只用于"单轴分项"用例——网格取 ``(nx,1,1)`` / ``(1,ny,1)`` / ``(1,1,nz)``，另两轴长度为 1
   （1D 变换退化为恒等），于是**唯一非平凡的 1D 轴**就是被验的那一轴；同时这三种退化网格上
   slab 展平序与串行 ``reshape(nx,ny,nz)`` C 序**恰好重合**（脚本里断言），故无需换序。
   一般网格不能这样比：串行 C 序是 z 最快、slab 序是 x 最快（python-scf-flow §3.16 陷阱）。

落盘原因同 wave-3/01：C++ 单测不能依赖 mpi4py，而"对 Python 对照"是硬门；落盘后 C++ 侧按
本 rank 读自己那一段（``rank <r>`` 段），无数值运行期依赖。

用法（每个 rank 数各跑一次；同一份数据按 rank 切分，故必须用对应的 ``-n``）::

    for P in 1 2 4; do
      micromamba run -n abk-mpi mpiexec -n $P python tools/gen_fft_golden.py
    done

输出：``tests/data/fft_kernel/<case>_p<P>.txt``（格式见该目录 README.md）。
数值用 ``%.17g`` 落盘（双精度 17 位有效数字可精确回读）。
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

OUTPUT_DIR = REPO_ROOT / "tests" / "data" / "fft_kernel"
#: 随机数据种子基数（与 P 和 rank 一起决定，保证可复现）。
SEED = 20250709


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
    """小网格、多根球内棒、``nz`` 不被 rank 数整除（z-slab 长短不一）；三轴长度全不同。"""
    return _sphere_index(
        (4, 3, 5),
        [(0, 0, [0, 1, 4]), (3, 2, [2]), (2, 1, [0, 2, 3, 4]), (1, 0, [1]), (3, 0, [0])],
    )


def case_zero_stick():
    """只有两根球内棒：``P=4`` 时必有 rank 一条棒都分不到（零棒 rank 的集合语义）。"""
    return _sphere_index((3, 3, 4), [(1, 1, [0, 2, 3]), (0, 2, [1, 3])])


def case_si_tiny():
    """真实体系：Si 金刚石 0.6 Ha → 9³ 网格、7 根球内棒（与 mpi_fft_validate 的退化档同源）。"""
    half = 5.43 / 2.0
    cell = np.array([[0.0, half, half], [half, 0.0, half], [half, half, 0.0]]) * BOHR_PER_ANGSTROM
    return pw.enumerate_planewaves(cell, 0.6)


def case_axis_x():
    """单轴分项 x：网格 (8,1,1)，全部格点在球内 → y/z 轴长度 1（恒等），只剩 x 轴。"""
    return _sphere_index((8, 1, 1), [(ix, 0, [0]) for ix in range(8)])


def case_axis_y():
    """单轴分项 y：网格 (1,6,1)，只剩 y 轴（stride=nx=1 的退化情形由此覆盖）。"""
    return _sphere_index((1, 6, 1), [(0, iy, [0]) for iy in range(6)])


def case_axis_z():
    """单轴分项 z：网格 (1,1,8)，只剩 z 轴；P>1 时同时覆盖 batch=ns_local 与 z 切段。"""
    return _sphere_index((1, 1, 8), [(0, 0, list(range(8)))])


#: (名字, 构造函数, 参考实现, 要生成的 rank 数集合)。
#: ``reference`` 决定 slab_out/g_out 取自并行参考还是串行参考（单轴用例必须用串行参考，
#: 否则验的就是同一段代码，称不上"与串行对应轴一致"）。
CASES = (
    ("grid4x3x5", case_grid4x3x5, "mpi", (1, 2, 4)),
    ("zero_stick", case_zero_stick, "mpi", (2, 4)),
    ("si_tiny", case_si_tiny, "mpi", (2, 4)),
    ("axis_x", case_axis_x, "serial", (1,)),
    ("axis_y", case_axis_y, "serial", (1,)),
    ("axis_z", case_axis_z, "serial", (1, 2, 4)),
)


def _sticks_layout(pws):
    """球内棒升序的 (stick_len, stick_columns)；与 C++ 侧 T005 输入同一读法。"""
    nx, ny, nz = pws["grid_shape"]
    istick = (np.asarray(pws["sphere_index"], dtype=np.int64) // nz) % (nx * ny)
    counts = np.bincount(istick, minlength=nx * ny)
    active = np.flatnonzero(counts > 0)
    columns = np.stack([active // ny, active % ny], axis=1)
    return counts[active].astype(np.int64), columns.astype(np.int64)


def _to_slab_order(serial_values, ngrid):
    """串行 C 序 ``(nx,ny,nz)`` 展平 → slab 序 ``[iz][iy][ix]``（x 最快）。

    一般网格上这是真的换序；单轴用例的三种退化网格上它是恒等置换（脚本中断言）。
    """
    nx, ny, nz = ngrid
    values = np.reshape(np.asarray(serial_values), (nx, ny, nz))
    return np.ascontiguousarray(values.transpose(2, 1, 0)).ravel()


def _format_complex(values):
    flat = np.asarray(values, dtype=np.complex128).ravel()
    return " ".join(f"{value.real:.17g} {value.imag:.17g}" for value in flat)


def _format_int(values):
    return " ".join(str(int(value)) for value in np.asarray(values).ravel())


def _render(name, reference, pws, slab, sticks, payload):
    stick_len, stick_columns = _sticks_layout(pws)
    lines = [
        "version 1",
        f"case {name}",
        f"reference {reference}",
        "ngrid {} {} {}".format(*pws["grid_shape"]),
        f"nrank {slab['nrank']}",
        f"ns_total {stick_len.size}",
        "stick_len " + _format_int(stick_len),
        "stick_columns " + _format_int(stick_columns),
        "owner " + _format_int(payload["owner"]),
        "nplane " + _format_int(slab["nplane"]),
    ]
    for rank, item in enumerate(payload["ranks"]):
        lines.append(f"rank {rank}")
        lines.append(f"npt_loc {item['slab_in'].size}")
        lines.append(f"ng {item['g_out'].size}")
        lines.append(f"slab_in {item['slab_in'].size} " + _format_complex(item["slab_in"]))
        lines.append(f"g_out {item['g_out'].size} " + _format_complex(item["g_out"]))
        lines.append(f"g_in {item['g_in'].size} " + _format_complex(item["g_in"]))
        lines.append(f"slab_out {item['slab_out'].size} " + _format_complex(item["slab_out"]))
        lines.append(f"g_index_fft {item['g_index_fft'].size} " + _format_int(item["g_index_fft"]))
        lines.append(
            f"g_index_grid {item['g_index_grid'].size} " + _format_int(item["g_index_grid"])
        )
        lines.append(f"g_index_glb {item['g_index_glb'].size} " + _format_int(item["g_index_glb"]))
        lines.append(
            f"g_miller_index {item['g_miller_index'].size} " + _format_int(item["g_miller_index"])
        )
    return "\n".join(lines) + "\n"


def _mapping_tables(pws, sticks, irank):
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


def run_mpi_reference(name, builder, comm):
    """并行参考路径：C++ 内核要逐项等于 wave-2/22 的 mpi FFT。"""
    pws = builder()
    slab = pwm.decompose_slab(pws["grid_shape"], comm)
    sticks = pwm.decompose_sticks(pws, comm)
    rng = np.random.default_rng(SEED + 1000 * slab["nrank"] + slab["irank"])
    slab_in = rng.normal(size=slab["npt_loc"]) + 1j * rng.normal(size=slab["npt_loc"])
    g_in = rng.normal(size=sticks["ng"]) + 1j * rng.normal(size=sticks["ng"])
    tables = _mapping_tables(pws, sticks, slab["irank"])
    item = {
        "slab_in": np.ascontiguousarray(slab_in, dtype=np.complex128),
        "g_out": np.ascontiguousarray(pwm.fft_grid_to_g_mpi(slab_in, pws, comm), dtype=np.complex128),
        "g_in": np.ascontiguousarray(g_in, dtype=np.complex128),
        "slab_out": np.ascontiguousarray(pwm.fft_g_to_grid_mpi(g_in, pws, comm), dtype=np.complex128),
        **tables,
    }
    return pws, slab, sticks, item


def run_serial_reference(name, builder, comm):
    """串行参考路径（单轴用例）：整网格随机场 → 串行 numpy FFT → 按划分切给各 rank。

    前置断言：该退化网格上 slab 展平序与串行 C 序重合（否则"直接切片"不成立，须换序）。
    """
    pws = builder()
    slab = pwm.decompose_slab(pws["grid_shape"], comm)
    sticks = pwm.decompose_sticks(pws, comm)
    ngrid = pws["grid_shape"]
    npt = slab["npt"]
    npt_plane = slab["npt_plane"]

    # 全场数据与 rank 无关地生成（同一种子 → 各 rank 看到同一场）。
    rng = np.random.default_rng(SEED + 7)
    full_slab_order = rng.normal(size=npt) + 1j * rng.normal(size=npt)
    assert np.array_equal(_to_slab_order(full_slab_order, ngrid), full_slab_order), (
        "单轴用例要求 slab 序与串行 C 序重合（另两轴长度为 1）"
    )

    full_g = np.asarray(pw.fft_grid_to_g(full_slab_order, ngrid), dtype=np.complex128)
    ig2npt = np.asarray(sticks["ig2npt"], dtype=np.int64)
    tables = _mapping_tables(pws, sticks, slab["irank"])
    # G 系数按**全局**球内序生成（种子与 rank 无关），各 rank 只取自己那一份——这样整份
    # 基准描述的是同一个全局 G 向量（与并行参考的“本地各随机”不同：串行参考要的是全场）。
    sphere = np.asarray(pws["sphere_index"], dtype=np.int64)
    rng_g = np.random.default_rng(SEED + 11)
    global_g = rng_g.normal(size=sphere.size) + 1j * rng_g.normal(size=sphere.size)
    g_in = global_g[tables["g_index_glb"]]
    # 逆向是**分布式**语义：每个 rank 的系数散射进自己的棒，转置后再合成到所有 rank 的 slab，
    # 故全场的 G 向量必须由所有 rank 的切片合成（各 rank 的 g_index_glb 互不重叠 ⇒ allreduce 求和
    # 正好复原 global_g）。只填本 rank 一份会漏掉其他 rank 的贡献（P>1 时逆向基准就错了）。
    owned = np.zeros(sphere.size, dtype=np.complex128)
    owned[tables["g_index_glb"]] = g_in
    assembled = comm.allreduce(owned, op=MPI.SUM)
    full_g_in = np.zeros(npt, dtype=np.complex128)
    full_g_in[sphere] = assembled
    full_r = np.asarray(pw.fft_g_to_grid(full_g_in, ngrid), dtype=np.complex128)

    local = slice(
        slab["zstart_loc"] * npt_plane, (slab["zstart_loc"] + slab["nplane_loc"]) * npt_plane
    )
    item = {
        "slab_in": np.ascontiguousarray(full_slab_order[local], dtype=np.complex128),
        "g_out": np.ascontiguousarray(full_g[ig2npt], dtype=np.complex128),
        "g_in": np.ascontiguousarray(g_in, dtype=np.complex128),
        "slab_out": np.ascontiguousarray(full_r[local], dtype=np.complex128),
        **tables,
    }
    return pws, slab, sticks, item


def run_case(name, builder, reference, comm):
    runner = run_mpi_reference if reference == "mpi" else run_serial_reference
    pws, slab, sticks, item = runner(name, builder, comm)
    payload = {"owner": np.asarray(sticks["owner"], dtype=np.int64), "ranks": comm.gather(item, root=0)}
    if comm.Get_rank() != 0:
        return 0
    active = np.flatnonzero(payload["owner"] >= 0)
    payload["owner"] = payload["owner"][active]
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / f"{name}_p{comm.Get_size()}.txt"
    path.write_text(_render(name, reference, pws, slab, sticks, payload), encoding="utf-8")
    print(f"wrote {path.relative_to(REPO_ROOT)}", flush=True)
    return 0


def main():
    comm = MPI.COMM_WORLD
    for name, builder, reference, ranks in CASES:
        if comm.Get_size() not in ranks:
            continue
        run_case(name, builder, reference, comm)
        comm.Barrier()
    return 0


if __name__ == "__main__":
    sys.exit(main())
