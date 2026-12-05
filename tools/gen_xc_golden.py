"""生成实空间 XC LDA PZ 内核 ``calc_exc_vxc_lda_pz`` 的 **Python 对照基准**（任务卡 wave-3/05）。

被测实现：``include/abk/scf/potential.h`` 的 ``calc_exc_vxc_lda_pz``（实空间逐格点 ε_xc / v_xc）。
对照基线是 **Python 串行参考** ``python/abk/scf/potential.py::calc_exc_vxc_lda_pz``，即任务卡硬门
「C++ exc/vxc == Python ~1e-12」。Python 侧**不**因本卡改动。

本内核是**逐格点 elementwise**、与 G 空间/FFT 无关，故基准只需一份实空间 ρ slab：按
``planewave_mpi.decompose_slab``（与 wave-3/02/03 同一份 T005 输入）把整网格切成各 rank 的 z 段，
每个 rank 拿到自己的 ρ slab 与参考 exc/vxc slab（同序 ``[iz][iy][ix]``、x 最快）。各 rank 的输出
互不影响，因此基准同时验证「无通信、各 rank 本地独立」。

ρ 取值刻意覆盖三个物理区（任务卡要求）：
  - ``ρ ≤ 1e-14`` 真空/阈值（含 0、denormal、``1e-14`` 本身、``nextafter(1e-14, ±)``）；
  - ``ρ > 3/(4π)`` 高密度 ⇒ ``rs < 1``（PZ 对数支）；
  - ``ρ < 3/(4π)`` 低密度 ⇒ ``rs ≥ 1``（PZ 有理支），含 ``rs = 1`` 精确点及其两侧 nextafter。

用法（每个 rank 数各跑一次；同一份数据按 rank 切分，故必须用对应的 ``-n``）::

    for P in 1 2 4; do
      micromamba run -n abk-mpi mpiexec -n $P python tools/gen_xc_golden.py
    done

输出：``tests/data/xc/<case>_p<P>.txt``（数值 ``%.17g`` 落盘，可精确回读）。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from mpi4py import MPI

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from abk.scf import planewave_mpi as pwm  # noqa: E402  (须在 sys.path 修正后导入)
from abk.scf.potential import calc_exc_vxc_lda_pz  # noqa: E402

OUTPUT_DIR = REPO_ROOT / "tests" / "data" / "xc"
#: 对数分布 ρ 的种子（与 rank 无关：各 rank 只取自己那段 z 的切片）。
SEED = 20250712

#: ``rs = 1`` 对应的密度（rs = (3/(4πρ))^{1/3} = 1 ⇔ ρ = 3/(4π)）：PZ 两支的分界。
RS_ONE_DENSITY = 3.0 / (4.0 * np.pi)

#: 边界/极端值（阈值、真空、两支分界及其两侧 nextafter）。
SPECIAL_DENSITIES = (
    0.0,
    5e-324,  # denormal：仍要判成真空
    1e-300,
    1e-15,
    np.nextafter(1e-14, 0.0),  # 阈值下侧：真空
    1e-14,  # 阈值本身：Python 判据 ρ > 1e-14 ⇒ 真空
    np.nextafter(1e-14, 1.0),  # 阈值上侧：占据（rs ≈ 2.9e4）
    1e-13,
    1e-6,
    1e-3,
    np.nextafter(RS_ONE_DENSITY, 0.0),  # rs 略大于 1（有理支）
    RS_ONE_DENSITY,  # rs = 1 精确（Python 走 rs >= 1 支）
    np.nextafter(RS_ONE_DENSITY, 1.0),  # rs 略小于 1（对数支）
    0.5,
    1.0,
    10.0,
    1e3,
)


def _log_spread(count, seed):
    """[1e-16, 1e2] 上的确定性对数分布密度（覆盖两支的连续区间）。"""
    rng = np.random.default_rng(seed)
    return 10.0 ** rng.uniform(-16.0, 2.0, size=count)


def _densities(npt, seed):
    """整网格 ρ（slab 序 ``[iz][iy][ix]``）：先铺特殊值，其余取对数分布。"""
    specials = np.asarray(SPECIAL_DENSITIES, dtype=np.float64)
    rest = _log_spread(max(npt - specials.size, 0), seed)
    return np.concatenate([specials, rest])[:npt]


#: (名字, 网格 (nx,ny,nz), 密度种子, 要生成的 rank 数集合)。
#: 三轴长度全不同抓 x 最快序；``nz`` 不被 P 整除时 z 切段不均（P=2 时 5 平面 ⇒ 3/2）。
CASES = (
    ("spread4x3x5", (4, 3, 5), SEED, (1, 2, 4)),
    ("threshold2x2x4", (2, 2, 4), SEED + 1, (1, 2, 4)),
)


def _format_double(values):
    return " ".join(f"{float(value):.17g}" for value in np.asarray(values, dtype=np.float64).ravel())


def _format_int(values):
    return " ".join(str(int(value)) for value in np.asarray(values).ravel())


def run_case(name, ngrid, seed, comm):
    npt = int(np.prod(ngrid))
    slab = pwm.decompose_slab(ngrid, comm)
    npt_plane = slab["npt_plane"]

    rho_slab = _densities(npt, seed)  # 整网格，slab 序
    exc_slab, vxc_slab = calc_exc_vxc_lda_pz(rho_slab)  # 逐格点参考（与 rank 无关）

    local = slice(
        slab["zstart_loc"] * npt_plane, (slab["zstart_loc"] + slab["nplane_loc"]) * npt_plane
    )
    item = {
        "npt_loc": int(slab["npt_loc"]),
        "rho": np.ascontiguousarray(rho_slab[local], dtype=np.float64),
        "exc": np.ascontiguousarray(exc_slab[local], dtype=np.float64),
        "vxc": np.ascontiguousarray(vxc_slab[local], dtype=np.float64),
    }
    payload = {"ranks": comm.gather(item, root=0)}
    comm.Barrier()
    if comm.Get_rank() != 0:
        return 0

    lines = [
        "version 1",
        f"case {name}",
        "reference python_calc_exc_vxc_lda_pz",
        "ngrid {} {} {}".format(*ngrid),
        f"nrank {slab['nrank']}",
        "nplane " + _format_int(slab["nplane"]),
    ]
    for rank, entry in enumerate(payload["ranks"]):
        lines.append(f"rank {rank}")
        lines.append(f"npt_loc {entry['npt_loc']}")
        lines.append(f"rho {entry['rho'].size} " + _format_double(entry["rho"]))
        lines.append(f"exc {entry['exc'].size} " + _format_double(entry["exc"]))
        lines.append(f"vxc {entry['vxc'].size} " + _format_double(entry["vxc"]))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / f"{name}_p{comm.Get_size()}.txt"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {path.relative_to(REPO_ROOT)}", flush=True)
    return 0


def main():
    comm = MPI.COMM_WORLD
    for name, ngrid, seed, ranks in CASES:
        if comm.Get_size() not in ranks:
            continue
        run_case(name, ngrid, seed, comm)
        comm.Barrier()
    return 0


if __name__ == "__main__":
    sys.exit(main())
