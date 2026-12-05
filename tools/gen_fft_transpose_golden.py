"""生成 C++ slab↔stick 转置的 **Python 逐位对照基准**（任务卡 wave-3/01）。

被对照的实现是 ``python/abk/scf/planewave_mpi.py``（wave-2/22）：
:func:`transpose_slab_to_stick` / :func:`transpose_stick_to_slab`。生成的文本文件由
``tests/fft_transpose_test.cpp`` 读取，逐位（差 0）比对 C++ 的
``abk::transpose_slab_to_stick`` / ``abk::transpose_stick_to_slab``。

为什么把基准落盘：C++ 单测不能依赖 mpi4py，而"对 Python 逐位对照"是硬门。落盘后 C++ 侧
只需按本 rank 读自己那一段（``rank <r>`` 段），无需任何 Python 运行期依赖。

用法（每个 rank 数各跑一次；同一份数据按 rank 切分，故必须用对应的 ``-n``）::

    for P in 1 2 4; do
      micromamba run -n abk-mpi mpiexec -n $P python tools/gen_fft_transpose_golden.py
    done

输出：``tests/data/fft_transpose/<case>_p<P>.txt``（格式见该目录 README.md）。
数值用 ``%.17g`` 落盘（双精度 17 位有效数字可精确回读，故"逐位"比较是严格的）。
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

OUTPUT_DIR = REPO_ROOT / "tests" / "data" / "fft_transpose"
#: 随机数据种子基数（与 P 和 rank 一起决定，保证可复现）。
SEED = 20250622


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
    """小网格、多根球内棒、``nz`` 不被 rank 数整除（z-slab 长短不一）。"""
    return _sphere_index(
        (4, 3, 5),
        [(0, 0, [0, 1, 4]), (3, 2, [2]), (2, 1, [0, 2, 3, 4]), (1, 0, [1]), (3, 0, [0])],
    )


def case_zero_stick():
    """只有两根球内棒：``P=4`` 时必有 rank 一条棒都分不到（集合操作用例）。"""
    return _sphere_index((3, 3, 4), [(1, 1, [0, 2, 3]), (0, 2, [1, 3])])


def case_si_tiny():
    """真实体系：Si 金刚石 0.6 Ha → 9³ 网格、7 根球内棒（与 mpi_fft_validate 的退化档同源）。"""
    half = 5.43 / 2.0
    cell = np.array([[0.0, half, half], [half, 0.0, half], [half, half, 0.0]]) * BOHR_PER_ANGSTROM
    return pw.enumerate_planewaves(cell, 0.6)


#: (名字, 构造函数, 要生成的 rank 数集合)。真实体系只保留 P=4（体积大，机制已由小网格覆盖）。
CASES = (
    ("grid4x3x5", case_grid4x3x5, (1, 2, 4)),
    ("zero_stick", case_zero_stick, (1, 2, 4)),
    ("si_tiny", case_si_tiny, (4,)),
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
    tokens = []
    for value in flat:
        tokens.append(f"{value.real:.17g} {value.imag:.17g}")
    return " ".join(tokens)


def _render(name, pws, slab, sticks, payload):
    stick_len, stick_columns = _sticks_layout(pws)
    lines = [
        "version 1",
        f"case {name}",
        "ngrid {} {} {}".format(*pws["grid_shape"]),
        f"nrank {slab['nrank']}",
        f"ns_total {stick_len.size}",
        "stick_len " + " ".join(str(int(value)) for value in stick_len),
        "stick_columns " + " ".join(str(int(value)) for value in stick_columns.ravel()),
        "owner " + " ".join(str(int(value)) for value in payload["owner"]),
        "nplane " + " ".join(str(int(value)) for value in slab["nplane"]),
    ]
    for rank, item in enumerate(payload["ranks"]):
        lines.append(f"rank {rank}")
        lines.append(f"slab_in {item['slab_in'].size} " + _format_complex(item["slab_in"]))
        lines.append(f"stick_out {item['stick_out'].size} " + _format_complex(item["stick_out"]))
        lines.append(f"stick_in {item['stick_in'].size} " + _format_complex(item["stick_in"]))
        lines.append(f"slab_out {item['slab_out'].size} " + _format_complex(item["slab_out"]))
    return "\n".join(lines) + "\n"


def run_case(name, builder, comm):
    pws = builder()
    slab = pwm.decompose_slab(pws["grid_shape"], comm)
    sticks = pwm.decompose_sticks(pws, comm)
    nz = slab["nz"]
    rng = np.random.default_rng(SEED + 1000 * slab["nrank"] + slab["irank"])
    slab_in = rng.normal(size=slab["npt_loc"]) + 1j * rng.normal(size=slab["npt_loc"])
    stick_in = rng.normal(size=(sticks["ns"], nz)) + 1j * rng.normal(size=(sticks["ns"], nz))

    item = {
        "slab_in": np.ascontiguousarray(slab_in, dtype=np.complex128),
        "stick_out": np.ascontiguousarray(
            pwm.transpose_slab_to_stick(slab_in, slab, sticks, comm), dtype=np.complex128
        ).ravel(),
        "stick_in": np.ascontiguousarray(stick_in, dtype=np.complex128).ravel(),
        "slab_out": np.ascontiguousarray(
            pwm.transpose_stick_to_slab(stick_in, slab, sticks, comm), dtype=np.complex128
        ),
    }
    payload = {"owner": np.asarray(sticks["owner"], dtype=np.int64), "ranks": comm.gather(item, root=0)}
    if comm.Get_rank() != 0:
        return 0
    active = np.flatnonzero(payload["owner"] >= 0)
    payload["owner"] = payload["owner"][active]
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / f"{name}_p{comm.Get_size()}.txt"
    path.write_text(_render(name, pws, slab, sticks, payload), encoding="utf-8")
    print(f"wrote {path.relative_to(REPO_ROOT)}", flush=True)
    return 0


def main():
    comm = MPI.COMM_WORLD
    for name, builder, ranks in CASES:
        if comm.Get_size() not in ranks:
            continue
        run_case(name, builder, comm)
        comm.Barrier()
    return 0


if __name__ == "__main__":
    sys.exit(main())
