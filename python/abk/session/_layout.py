"""布局桥：驻留视图的逐行顺序 ↔ numpy C-order 展平网格（ADR-0039 T5a）。

C++ 侧三套线性化互不相同：density 实空间与倒空间是 FFTW 的 transpose 关系，wave 球则是
按 ``ik`` 各自的行序。故 numpy 侧只能做**行序下标置换/散射**，不能对视图直接 reshape。
本模块零物理量、零分配（除散射的出缓冲），是填充与归约原语的公共底座。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from ._threads import Session


def mesh_point_count(session: Session) -> int:
    """全网格点数 ``npt``（threads 轨 serial = 整张 FFT 网格）。"""
    return int(session.ngrid_x) * int(session.ngrid_y) * int(session.ngrid_z)


def density_rows(session: Session) -> NDArray[np.int32]:
    """density **实空间**布局逐行 → numpy C-order 展平网格下标。"""
    return np.asarray(session.map_density().g_index_grid)


def density_g_rows(session: Session) -> NDArray[np.int64]:
    """density **倒空间**布局逐行 → numpy C-order 展平网格下标（Miller 三元组重算）。

    倒空间行序与实空间行序用不同的 FFTW 线性化（transpose 关系），故**不能**复用
    :func:`density_rows`：行序到 C-order 的唯一正确桥是 ``(mx%nx·ny + my%ny)·nz + mz%nz``。
    """
    triples = np.asarray(session.map_density().g_miller_index, dtype=np.int64).reshape(-1, 3)
    miller_x = triples[:, 0] % int(session.ngrid_x)
    miller_y = triples[:, 1] % int(session.ngrid_y)
    miller_z = triples[:, 2] % int(session.ngrid_z)
    return (miller_x * int(session.ngrid_y) + miller_y) * int(session.ngrid_z) + miller_z


def wave_rows(session: Session, ik: int) -> NDArray[np.int32]:
    """第 ``ik`` 个 k 的球内逐行 → numpy C-order 展平网格下标。"""
    return np.asarray(session.map_wave(ik).g_index_glb)


def scatter_rows(values: np.ndarray, rows: NDArray[np.integer], npt: int) -> np.ndarray:
    """布局行序 → 全网格（未列点置 0）；``values`` 可带尾随维（逐行向量/三元组）。"""
    array = np.asarray(values)
    full = np.zeros((int(npt),) + array.shape[1:], dtype=array.dtype)
    full[rows] = array
    return full


def gather_rows(values: np.ndarray, rows: NDArray[np.integer]) -> np.ndarray:
    """全网格 → 布局行序（:func:`scatter_rows` 的逆）。"""
    return np.asarray(values)[rows]
