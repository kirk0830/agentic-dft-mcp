"""生成球 Bessel 内核的 **Python 对照基准**（任务卡 wave-3/07）。

被测实现：

- ``include/adm/scf/bessel.h::calc_spherical_bessel``（C++ 通用 l，Python 参考只覆盖 l=0/1）
- ``include/adm/scf/bessel.h::calc_radial_bessel_transform``（离散求和 ``f(q) = Σ_k integrand_k·j_l(q·r_k)``）

对照基线是 **Python 串行参考** ``python/adm/scf/bessel.py``（``calc_spherical_bessel`` /
``calc_radial_bessel_transform``），即任务卡硬门「C++ == Python ~1e-12」。Python 侧不因本卡改动。

两个产物：

- ``tests/data/bessel/points_p<P>.txt``：l=0/1 的 j_l 逐点值（x 覆盖 0 / 近零 <1e-8 / 一般 / 大）。
- ``tests/data/bessel/<case>_p<P>.txt``：径向变换的 (mesh_radius, integrand, g_norm, f(q))。

变换本身**无通信、与本 rank 无关**（各 rank 都用整份 mesh 与整份 g_norm，见任务卡「无 comm
参数」）；仍按 P=1/2/4 各生成一份，用 mpi4py 在 1/2/4 rank 下各跑一遍，把「文件内容与 rank 数
无关」变成可核验的事实（三份内容逐位相同）。

用法（每个 P 各跑一次；文件名后缀必须与 ``-n`` 一致）::

    for P in 1 2 4; do
      micromamba run -n abk-mpi mpiexec -n $P python tools/gen_bessel_golden.py
    done

输出数值 ``%.17g`` 落盘，可精确回读。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from mpi4py import MPI

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from adm.scf.bessel import calc_radial_bessel_transform, calc_spherical_bessel  # noqa: E402

OUTPUT_DIR = REPO_ROOT / "tests" / "data" / "bessel"

#: j_l 逐点扫描的自变量：0（解析极限）、近零（<1e-8，Python 走 x/3 分支）、一般、大。
POINT_ARGUMENTS = np.array(
    [
        0.0,
        1e-12,
        1e-10,
        1e-9,
        1e-8,
        1e-6,
        1e-3,
        0.01,
        0.1,
        0.25,
        0.5,
        1.0,
        2.0,
        3.7,
        5.0,
        7.5,
        10.0,
        15.0,
        20.0,
        33.3,
        50.0,
        80.0,
        100.0,
    ],
    dtype=np.float64,
)


def mesh_uniform(nmesh=128):
    """类 UPF 线性径向网格（Bohr，不含 0 点，UPF 的 r_i 从第一格开始）。"""
    return np.linspace(1e-3, 8.0, nmesh)


def mesh_decaying(nmesh=200):
    """快速衰减且带符号变化的 integrand：抓求和序（正负相消）与 j_l 大自变量的分支。"""
    radial = np.linspace(0.02, 6.0, nmesh)
    integrand = radial**2 * np.exp(-radial) * np.cos(3.0 * radial)
    return radial, integrand


CASES = {
    # 多 mesh（nmesh ≥ 2）：integrand 已含 rab/r 因子，本函数只做离散求和。
    "uniform_mesh": (
        mesh_uniform(),
        mesh_uniform() ** 2 * np.exp(-mesh_uniform()),
    ),
    "decaying_mesh": mesh_decaying(),
    # 单 mesh 点 + integrand = 1：解析钉 f(q) = j_l(q·r)。
    "single_point": (np.array([1.7]), np.array([1.0])),
    # 宽 q 扫描（含 q=0 与近零），抓 q·r 在大自变量下仍走对分支。
    "wide_q": (
        np.linspace(1e-2, 5.0, 64),
        np.exp(-np.linspace(1e-2, 5.0, 64)),
    ),
}

#: 每个用例的自变量网格 q（Bohr⁻¹）。
#:
#: 近零 q 取 1e-12 而非 1e-9…1e-8：Python 参考的 j₁ 只在 ``|x| < 1e-8`` 走精确的 ``x/3``
#: 分支，稍大的 x 用 ``sin(x)/x² − cos(x)/x``（两个 ~1/x 的项相减，自带 ~ε/x 的相消误差）。
#: q·r_max < 1e-8 才算「近零也精确」，故 q 取 1e-12（r_max ≤ 8 → q·r ≤ 8e-12）。
G_NORM_SETS = {
    "uniform_mesh": np.array([0.0, 1e-12, 0.05, 0.3, 1.0, 2.5, 4.0, 6.5, 9.0, 12.0]),
    "decaying_mesh": np.array([0.0, 1e-12, 0.17, 0.9, 2.2, 3.6, 5.5, 8.0]),
    "single_point": np.array([0.0, 1e-12, 0.1, 0.75, 1.9, 4.0, 7.25, 11.0, 18.0, 30.0]),
    "wide_q": np.array([0.0, 1e-12, 0.05, 0.4, 1.3, 2.9, 5.0, 7.7, 12.5]),
}


def _format_double(values):
    flat = np.asarray(values, dtype=np.float64).ravel()
    return " ".join(f"{float(value):.17g}" for value in flat)


def _write(path: Path, lines):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_points(nrank):
    values = {}
    for angular_momentum in (0, 1):
        values[angular_momentum] = calc_spherical_bessel(angular_momentum, POINT_ARGUMENTS)
    lines = [
        "version 1",
        "reference python_calc_spherical_bessel",
        f"npoint {POINT_ARGUMENTS.size}",
        "arguments " + _format_double(POINT_ARGUMENTS),
    ]
    for angular_momentum in (0, 1):
        lines.append(f"angle {angular_momentum}")
        lines.append("bessel " + _format_double(values[angular_momentum]))
    path = OUTPUT_DIR / f"points_p{nrank}.txt"
    _write(path, lines)
    return path


def write_case(name, nrank):
    mesh_radius, integrand = CASES[name]
    g_norm = G_NORM_SETS[name]
    lines = [
        "version 1",
        "reference python_calc_radial_bessel_transform",
        f"case {name}",
        f"nmesh {mesh_radius.size}",
        "mesh_radius " + _format_double(mesh_radius),
        "integrand " + _format_double(integrand),
        f"npt {g_norm.size}",
        "g_norm " + _format_double(g_norm),
    ]
    for angular_momentum in (0, 1):
        transformed = calc_radial_bessel_transform(integrand, mesh_radius, angular_momentum, g_norm)
        lines.append(f"angle {angular_momentum}")
        lines.append("transform " + _format_double(transformed))
    path = OUTPUT_DIR / f"{name}_p{nrank}.txt"
    _write(path, lines)
    return path


def main():
    comm = MPI.COMM_WORLD
    nrank = comm.Get_size()
    # 变换与 j_l 都与 rank 无关，只由 root 落盘；在 P=1/2/4 各跑一遍用于核验「三份内容逐位相同」。
    if comm.Get_rank() == 0:
        paths = [write_points(nrank)] + [write_case(name, nrank) for name in CASES]
        for path in paths:
            print(f"wrote {path.relative_to(REPO_ROOT)}", flush=True)
    comm.Barrier()
    return 0


if __name__ == "__main__":
    sys.exit(main())
