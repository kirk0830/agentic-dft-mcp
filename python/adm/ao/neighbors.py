"""AO 近邻对表：``cKDTree`` + 周期镜像 wrapper（scipy 无 PBC 语义，I6c §1 缺口）。

枚举**全部有序对** ``(i, j, offset)``：``i`` 在主场胞、``j`` 是 ``offset`` 镜像胞里的原子，
满足 ``|r_j + offset·L − r_i| < rcut_i + rcut_j``（严格小于：界点数值噪声不破坏可复现性，I6b §1）。
含 ``i == j, offset == 0`` 的自对块（同原子轨道间矩阵元需要它）。非周期体系 ``lattice=None``
时只有 ``offset = (0,0,0)``。

镜像范围由晶格面间距定：沿 ``a`` 方向的镜像数 ``⌈cutoff/d_a⌉``（``d_a = V/|a_2×a_3|``）。
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

__all__ = ["build_image_offsets", "build_neighbor_pairs", "NeighborTableCache"]


def build_image_offsets(lattice: np.ndarray, cutoff: float) -> np.ndarray:
    """满足 ``|offset·L| ≤ cutoff`` 所需的全部整格矢（(n_images, 3) int，含 (0,0,0)）。

    Args
        lattice: (3, 3) 晶格矢量（行 = a1/a2/a3，Bohr）。
        cutoff: 搜索截断半径（Bohr，≥ 0）。

    Returns
        (n_images, 3) int64，按字典序升序。

    Raises
        ValueError: ``lattice`` 形状非法或体积为 0。
    """
    cell = np.asarray(lattice, dtype=np.float64)
    if cell.shape != (3, 3):
        raise ValueError(f"lattice must be (3, 3), got {cell.shape}")
    volume = abs(float(np.linalg.det(cell)))
    if volume <= 0.0:
        raise ValueError("lattice has zero volume")
    limits = []
    for axis in range(3):
        others = [index for index in range(3) if index != axis]
        cross = np.cross(cell[others[0]], cell[others[1]])
        spacing = volume / float(np.linalg.norm(cross))
        limits.append(int(np.ceil(float(cutoff) / spacing)) if cutoff > 0 else 0)
    grid = np.stack(
        np.meshgrid(
            np.arange(-limits[0], limits[0] + 1),
            np.arange(-limits[1], limits[1] + 1),
            np.arange(-limits[2], limits[2] + 1),
            indexing="ij",
        ),
        axis=-1,
    )
    offsets = grid.reshape(-1, 3).astype(np.int64)
    order = np.lexsort((offsets[:, 2], offsets[:, 1], offsets[:, 0]))
    return offsets[order]


def build_neighbor_pairs(
    positions: np.ndarray,
    lattice: np.ndarray | None,
    cutoffs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """原子对近邻表 ``(first, second, offsets)``（cKDTree 搜索 + 周期镜像 wrapper）。

    Args
        positions: (natom, 3) 原子坐标（Bohr，主场胞）。
        lattice: (3, 3) 晶格矢量（行，Bohr）；``None`` 表示孤立分子（仅 offset=0）。
        cutoffs: (natom,) 每个原子的截断半径 ``rcut_i``（对 (i,j) 用 ``rcut_i + rcut_j``）。

    Returns
        ``(first, second, offsets)``：``first``/``second`` (n_pairs,) int64 原子下标，
        ``offsets`` (n_pairs, 3) int64 镜像晶格矢量；按 ``(first, second, offsets)`` 升序。

    Raises
        ValueError: 形状非法、coord/rcut 非有限或 ``cutoffs`` 含负值。
    """
    coords = np.atleast_2d(np.asarray(positions, dtype=np.float64))
    radii = np.asarray(cutoffs, dtype=np.float64)
    if coords.ndim != 2 or coords.shape[1] != 3:
        raise ValueError(f"positions must be (natom, 3), got {coords.shape}")
    if radii.shape != (coords.shape[0],):
        raise ValueError(f"cutoffs must be ({coords.shape[0]},), got {radii.shape}")
    if not np.all(np.isfinite(coords)) or not np.all(np.isfinite(radii)) or np.any(radii < 0.0):
        raise ValueError("positions/cutoffs must be finite and cutoffs non-negative")
    if lattice is None:
        image_offsets = np.zeros((1, 3), dtype=np.int64)
    else:
        image_offsets = build_image_offsets(lattice, 2.0 * max(float(radii.max()), 0.0))
    image_positions = coords[np.newaxis, :, :] + np.einsum(
        "ij,jk->ik", image_offsets.astype(np.float64), _as_lattice(lattice)
    )[:, np.newaxis, :]
    flat_positions = image_positions.reshape(-1, 3)
    flat_atoms = np.tile(np.arange(coords.shape[0]), image_offsets.shape[0])
    flat_images = np.repeat(np.arange(image_offsets.shape[0]), coords.shape[0])
    tree = cKDTree(flat_positions)
    search_radius = radii + float(radii.max())
    first_parts: list[np.ndarray] = []
    second_parts: list[np.ndarray] = []
    offset_parts: list[np.ndarray] = []
    for atom in range(coords.shape[0]):
        candidates = np.asarray(
            tree.query_ball_point(coords[atom], float(search_radius[atom])), dtype=np.int64
        )
        if candidates.size == 0:
            continue
        other = flat_atoms[candidates]
        distance = np.linalg.norm(flat_positions[candidates] - coords[atom], axis=1)
        keep = distance < radii[atom] + radii[other]
        if not np.any(keep):
            continue
        kept = candidates[keep]
        first_parts.append(np.full(kept.size, atom, dtype=np.int64))
        second_parts.append(flat_atoms[kept])
        offset_parts.append(image_offsets[flat_images[kept]])
    if not first_parts:
        return (
            np.zeros(0, dtype=np.int64),
            np.zeros(0, dtype=np.int64),
            np.zeros((0, 3), dtype=np.int64),
        )
    first = np.concatenate(first_parts)
    second = np.concatenate(second_parts)
    offsets = np.concatenate(offset_parts, axis=0)
    order = np.lexsort((offsets[:, 2], offsets[:, 1], offsets[:, 0], second, first))
    return first[order], second[order], offsets[order]


def _as_lattice(lattice: np.ndarray | None) -> np.ndarray:
    if lattice is None:
        return np.zeros((3, 3), dtype=np.float64)
    cell = np.asarray(lattice, dtype=np.float64)
    if cell.shape != (3, 3):
        raise ValueError(f"lattice must be (3, 3), got {cell.shape}")
    return cell


def _geometry_key(
    positions: np.ndarray,
    lattice: np.ndarray | None,
    cutoffs: np.ndarray,
) -> tuple:
    """几何键：``(positions, lattice, cutoffs)`` 的逐位快照（`bytes` + shape）。

    在调用时把数组拷贝成不可变字节串，避免外部就地修改数组时键跟着变而静默复用旧表。
    """
    if lattice is None:
        lattice_key = None
    else:
        cell = np.asarray(lattice, dtype=np.float64)
        lattice_key = (cell.shape, np.ascontiguousarray(cell).tobytes())
    return (
        (positions.shape, np.ascontiguousarray(positions, dtype=np.float64).tobytes()),
        lattice_key,
        (cutoffs.shape, np.ascontiguousarray(cutoffs, dtype=np.float64).tobytes()),
    )


class NeighborTableCache:
    """近邻表的几何键控缓存（setup 一次建、同几何复用、几何变化即重建）。

    键 = ``(positions, lattice, cutoffs)`` 的逐位快照；生命周期 = 该键。缓存只保存
    一个键对应的表：键不同就重建并替换，不做跨几何复用，也不含任何布尔 stale 旗标。
    本对象由调用方显式持有（非全局单例）；:attr:`build_count` 记录实际构建次数。
    """

    def __init__(self) -> None:
        self._key: tuple | None = None
        self._value: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        self.build_count = 0

    @property
    def key(self) -> tuple | None:
        """当前缓存条目对应的几何键；尚未构建时为 ``None``。"""
        return self._key

    def get(
        self,
        positions: np.ndarray,
        lattice: np.ndarray | None,
        cutoffs: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """按几何键返回近邻表；键未变则复用，键变化（或首次）则重建。"""
        coords = np.atleast_2d(np.asarray(positions, dtype=np.float64))
        radii = np.asarray(cutoffs, dtype=np.float64)
        key = _geometry_key(coords, lattice, radii)
        if self._key is not None and key == self._key:
            return self._value  # type: ignore[return-value]
        value = build_neighbor_pairs(coords, lattice, radii)
        self._key = key
        self._value = value
        self.build_count += 1
        return value
