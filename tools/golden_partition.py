"""golden 生成器共用的单 k 球**串行**划分表（planewave_mpi 退休后的替代）。

``planewave_mpi`` 已按 ADR-0061 退休（并行 FFT 路线终结）；golden 生成器只需要它的索引划分
（z-slab 切段与棒归属），不需要任何并行计算。划分数学消费生产侧既有的串行 C++ 镜像
``adm.session._mpi.layout_math``（``plane_counts`` / ``balanced_owner``，ADR-0041 D7），
本模块只把给定 ``pws`` 的球切成各 rank 的 slab / 本地系数序；语义与已冻结 golden 的
T003/T005 表逐项一致（由各目录 committed golden 的串行再生对照确认）。纯 numpy，无 mpi4py。
"""

from __future__ import annotations

import numpy as np

from adm.session._mpi.layout_math import balanced_owner, plane_counts


def slab_layout(grid_shape: tuple[int, int, int], nrank: int, irank: int) -> dict:
    """``irank`` 的 z-slab 划分（键与旧 ``decompose_slab`` 对齐，只产生成器消费的字段）。"""
    nx, ny, nz = (int(axis) for axis in grid_shape)
    nplane = plane_counts(nz, int(nrank))
    zstart = np.concatenate([[0], np.cumsum(nplane)[:-1]]).astype(np.int64)
    npt_plane = nx * ny
    return {
        "nrank": int(nrank),
        "nz": nz,
        "npt": npt_plane * nz,
        "npt_plane": npt_plane,
        "nplane": nplane,
        "zstart": zstart,
        "irank": int(irank),
        "zstart_loc": int(zstart[int(irank)]),
        "nplane_loc": int(nplane[int(irank)]),
        "npt_loc": int(nplane[int(irank)]) * npt_plane,
    }


def stick_layout(pws: dict, nrank: int, irank: int) -> dict:
    """``irank`` 的棒/本地系数划分表（键与旧 ``decompose_sticks`` 对齐）。

    返回 ``owner``（长度 nstick，球外棒为 -1）、``stick_groups``（每 rank 的全局棒号升序）、
    ``ig2npt``（本地系数序 → 全局网格展平下标）与 ``ig2isz``（本地系数序 → 本地棒空间位置
    ``local_row*nz + iz``，即 T003 的 ``g_index_fft``）。
    """
    nx, ny, nz = (int(axis) for axis in pws["grid_shape"])
    nstick = nx * ny
    sphere = np.asarray(pws["sphere_index"], dtype=np.int64)
    istick = sphere // nz
    counts = np.bincount(istick, minlength=nstick).astype(np.int64)
    owner = np.where(counts > 0, balanced_owner(counts, int(nrank)), -1).astype(np.int64)
    mine = np.flatnonzero(owner == int(irank))
    local_of_stick = np.full(nstick, -1, dtype=np.int64)
    local_of_stick[mine] = np.arange(mine.size, dtype=np.int64)
    chosen = np.flatnonzero(owner[istick] == int(irank))
    key = local_of_stick[istick[chosen]] * nz + sphere[chosen] % nz
    order = np.argsort(key, kind="stable")
    return {
        "owner": owner,
        "ns": int(mine.size),
        "ng": int(order.size),
        "ig2npt": sphere[chosen][order],
        "ig2isz": key[order].astype(np.int64),
        "stick_groups": [np.flatnonzero(owner == rank) for rank in range(int(nrank))],
    }
