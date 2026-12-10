"""MPI 轨布局桥：规范全序归并/拆分置换表 + 计数交叉校验（ADR-0041 D7 + M3b 卡）。

**规范全序（本卡核心洞察）**：把各 rank 段按规范序归并后，Python 侧非热点原语
（``_staging`` / ``_reduce`` / ``_warmstart``）看到的行序与 threads/串行**逐位相同**——数值差异
因此只剩 C++ 分布式核本身（~1e-12），P=1 必须逐位相同。三种归并口径：

1. **实空间 slab**（``rho_grid`` / ``vxc_grid`` / ``potential_grid_field`` / 复数实空间）：
   rank r 持 z 层 ``[plane_start[r], +nplane[r])`` 的连续块，rank 序**直接拼接**即串行缓冲。
2. **density 倒空间**（``rho_g`` / ``vh_g`` / ``vloc_g`` / ``vxc_g`` / 形状因子）：rank r 按棒升序
   持 ``nz`` 行/棒，故按 ``g_index_glb = istick*nz + plane_z`` 升序归并（= 串行全网格行序）。
3. **wave 球内**（``wfc`` / ``hpsi_apply`` / ``kinetic`` / ``g_shifted`` / ``kb_p``）：逐 k 按
   ``g_index_glb`` 升序归并（= 串行枚举序 = ``map_wave(ik).g_index_glb``）。

划分数学（球枚举/并集棒表/平衡贪心/密度继承）的 C++ 镜像在 :mod:`adm.session._mpi.layout_math`；
本模块只消费它们建置换表。置换表在建表时算一次并缓存（本卡「置换一次算好缓存」）。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from .layout_math import (
    balanced_owner,
    inherit_owner,
    plane_counts,
    reciprocal_lattice,
    signed_frequencies,
    sphere_rows,
    stick_union,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray


@dataclass(frozen=True)
class PlanewaveMap:
    """客户端重建的平面波映射（**plain data**，不是 C++ 绑定对象）。

    语义 = 串行（P=1）口径的**全局等价量**（ADR-0041 D7「MPI 口径 = 全局等价量」）：``ngmax``
    是该 k 的全局球长，``g_index_*`` 是全局行序表。这样 ``_layout.py`` / ``_staging.py`` /
    ``_warmstart.py`` 的下标运算与 threads 轨逐位一致（它们只消费这四个属性 + ``ngmax``）。
    """

    nk: int
    ngmax: int
    ng_per_k: tuple[int, ...]
    g_index_glb: NDArray[np.int32]
    g_miller_index: NDArray[np.int32]
    g_index_fft: NDArray[np.int32]
    g_index_grid: NDArray[np.int32]


class Layout:
    """一次 setup 的客户端布局表 + 三种归并/拆分置换（setup 变更即整体重建）。"""

    def __init__(
        self,
        ngrid: Sequence[int],
        lattice: NDArray[np.float64],
        cutoff: float,
        k_cart: NDArray[np.float64],
        nrank: int,
    ) -> None:
        self.nrank = int(nrank)
        self.ngrid = tuple(int(axis) for axis in ngrid)
        ngrid_x, ngrid_y, ngrid_z = self.ngrid
        if self.nrank < 1:
            raise ValueError(f"n_ranks 至少为 1（收到 {self.nrank}）")
        if self.nrank > ngrid_z:
            raise ValueError(
                f"n_ranks {self.nrank} 超过 z 层数 {ngrid_z}：每个 rank 至少一层 z-slab"
            )
        self.npt = ngrid_x * ngrid_y * ngrid_z
        self.nstick = ngrid_x * ngrid_y
        self.reciprocal = reciprocal_lattice(lattice)
        self.k_cart = np.asarray(k_cart, dtype=np.float64).reshape(-1, 3)
        self.cutoff = float(cutoff)

        self.sphere_glb, self.sphere_miller = sphere_rows(
            self.ngrid, self.reciprocal, self.cutoff, self.k_cart
        )
        self.union_columns, self.union_len, self.parent_stick = stick_union(
            self.ngrid, self.sphere_glb
        )
        self.ns_union = int(self.union_len.size)

        self.wave_owner = balanced_owner(self.union_len, self.nrank)
        density_len = np.full(self.nstick, ngrid_z, dtype=np.int64)
        self.density_owner = inherit_owner(
            density_len, self.parent_stick, self.wave_owner, self.nrank
        )
        self.nplane = plane_counts(ngrid_z, self.nrank)
        self.plane_start = np.concatenate([[0], np.cumsum(self.nplane)[:-1]]).astype(np.int64)
        self.slab_counts = self.nplane * (ngrid_x * ngrid_y)

        self._build_wave_tables()
        self._build_density_tables()

    # ---- 置换表（一次算好，_merge/_split 只用它们） --------------------------------
    def _build_wave_tables(self) -> None:
        """逐 k 的 rank 段行序 + 归并置换（本地行 = 串行行序的稳定过滤）。"""
        ngrid_z = self.ngrid[2]
        # 球内行所在并集棒（棒号 = glb / nz）⇒ 该行的 owner rank。
        self.wave_counts: list[NDArray[np.int64]] = []
        self.wave_order: list[NDArray[np.int64]] = []
        self.wave_inverse: list[NDArray[np.int64]] = []
        for glb in self.sphere_glb:
            owner_of_row = self.wave_owner[
                self.parent_stick[np.asarray(glb, dtype=np.int64) // ngrid_z]
            ]
            counts = np.zeros(self.nrank, dtype=np.int64)
            concat_glb: list[NDArray[np.int32]] = []
            for rank in range(self.nrank):
                rows = np.nonzero(owner_of_row == rank)[0]
                counts[rank] = rows.size
                concat_glb.append(glb[rows])
            flat = np.concatenate(concat_glb)
            order = np.argsort(flat, kind="stable")
            self.wave_counts.append(counts)
            self.wave_order.append(order)
            self.wave_inverse.append(np.argsort(order))

    def _build_density_tables(self) -> None:
        """密度布局的 rank 段行数 + 归并置换（棒主序 × 全 z ⇒ 串行全网格行序）。"""
        ngrid_z = self.ngrid[2]
        counts = np.zeros(self.nrank, dtype=np.int64)
        concat_glb: list[NDArray[np.int32]] = []
        planes = np.arange(ngrid_z, dtype=np.int64)
        for rank in range(self.nrank):
            sticks = np.nonzero(self.density_owner == rank)[0].astype(np.int64)
            counts[rank] = sticks.size * ngrid_z
            concat_glb.append(
                ((sticks[:, None] * ngrid_z + planes[None, :]).ravel()).astype(np.int32)
            )
        self.density_counts = counts
        flat = np.concatenate(concat_glb)
        self.density_order = np.argsort(flat, kind="stable")
        self.density_inverse = np.argsort(self.density_order)
        self.density_start = np.concatenate([[0], np.cumsum(counts)[:-1]]).astype(np.int64)

    # ---- 元数据交叉校验（R2：wire 只有计数 ⇒ 不符即 fail-fast） ---------------------
    def check_counts(
        self,
        rank_nplane: Sequence[int],
        wave_ngmax: Sequence[int],
        nplane_scalar: int,
        ng_density_scalar: int,
    ) -> None:
        """用 ``FETCH_METADATA`` 的计数交叉校验本地复算，不符即 ``ValueError``（禁静默错序）。"""
        reported_nplane = np.asarray(rank_nplane, dtype=np.int64)
        if reported_nplane.size != self.nrank:
            raise ValueError(
                f"rank_nplane 项数 {reported_nplane.size} 与 n_ranks {self.nrank} 不符"
            )
        if not np.array_equal(reported_nplane, self.nplane):
            raise ValueError(
                f"复算的 z-slab 计数 {self.nplane.tolist()} 与 server 的 "
                f"{reported_nplane.tolist()} 不符：布局桥与 C++ 划分漂移"
            )
        if int(nplane_scalar) != int(self.nplane[0]):
            raise ValueError(
                f"FETCH_METADATA 的 nplane_local {int(nplane_scalar)} 与复算 {int(self.nplane[0])} 不符"
            )
        reported_wave = np.asarray(wave_ngmax, dtype=np.int64)
        if reported_wave.size != self.nrank:
            raise ValueError(f"wave_ngmax 项数 {reported_wave.size} 与 n_ranks {self.nrank} 不符")
        computed_wave = np.max(np.stack(self.wave_counts), axis=0)
        if not np.array_equal(reported_wave, computed_wave):
            raise ValueError(
                f"复算的逐 rank 球长 {computed_wave.tolist()} 与 server 的 "
                f"{reported_wave.tolist()} 不符：球枚举/平衡划分漂移"
            )
        if int(ng_density_scalar) != int(self.density_counts[0]):
            raise ValueError(
                f"FETCH_METADATA 的 ng_local_density {int(ng_density_scalar)} 与复算的 rank0 "
                f"密度行数 {int(self.density_counts[0])} 不符"
            )

    # ---- 标量 -------------------------------------------------------------------
    def wave_ng(self, ik: int) -> int:
        """第 ik 个 k 的**全局**球长（串行口径，供 ``map_wave(ik).ngmax``）。"""
        return int(self.sphere_glb[int(ik)].size)

    # ---- 实空间 slab --------------------------------------------------------------
    def merge_slab(self, segments: Sequence[NDArray[np.generic]]) -> NDArray[np.generic]:
        """rank 序 z-slab 段 → 串行实空间缓冲（直接拼接，无需置换）。"""
        self._check_lengths(segments, self.slab_counts, "实空间 slab")
        return np.concatenate([np.asarray(segment).ravel() for segment in segments])

    def split_slab(self, values: NDArray[np.generic]) -> list[NDArray[np.generic]]:
        """串行实空间缓冲 → rank 序 z-slab 段。"""
        flat = np.asarray(values).ravel()
        if flat.size != int(self.slab_counts.sum()):
            raise ValueError(f"实空间写入长度 {flat.size} 与 npt {int(self.slab_counts.sum())} 不符")
        bounds = np.concatenate([[0], np.cumsum(self.slab_counts)])
        return [flat[bounds[rank]: bounds[rank + 1]] for rank in range(self.nrank)]

    # ---- density 倒空间 ------------------------------------------------------------
    def merge_density(self, segments: Sequence[NDArray[np.generic]]) -> NDArray[np.generic]:
        """rank 序密度行段 → 串行全网格行序（``g_index_glb`` 升序）。"""
        self._check_lengths(segments, self.density_counts, "density 倒空间")
        concat = np.concatenate([np.asarray(segment).ravel() for segment in segments])
        return concat[self.density_order]

    def split_density(self, values: NDArray[np.generic]) -> list[NDArray[np.generic]]:
        """串行全网格行序 → rank 序密度行段。"""
        flat = np.asarray(values).ravel()
        if flat.size != self.npt:
            raise ValueError(f"密度写入长度 {flat.size} 与 npt {self.npt} 不符")
        scattered = flat[self.density_inverse]
        return [
            scattered[self.density_start[rank]: self.density_start[rank] + self.density_counts[rank]]
            for rank in range(self.nrank)
        ]

    # ---- density 倒空间（带尾随宽度：应力 staging 的 (ng, 3) 表） -------------------
    def merge_density_rows(
        self, segments: Sequence[NDArray[np.generic]], width: int
    ) -> NDArray[np.generic]:
        """rank 序密度行段（行主序，尾随维 ``width``）→ 串行 ``(npt, width)``。"""
        width = int(width)
        self._check_lengths(segments, self.density_counts * width, "density 倒空间（行主序）")
        concat = np.concatenate([np.asarray(segment).ravel() for segment in segments])
        return concat.reshape(-1, width)[self.density_order]

    def split_density_rows(
        self, values: NDArray[np.generic], width: int
    ) -> list[NDArray[np.generic]]:
        """串行 ``(npt, width)`` → rank 序密度行段（行主序）。"""
        width = int(width)
        array = np.asarray(values).reshape(-1, width)
        if array.shape[0] != self.npt:
            raise ValueError(f"密度写入行数 {array.shape[0]} 与 npt {self.npt} 不符")
        scattered = array[self.density_inverse]
        bounds = np.concatenate([[0], np.cumsum(self.density_counts)])
        return [
            scattered[bounds[rank]: bounds[rank + 1]].ravel() for rank in range(self.nrank)
        ]

    # ---- 块分段（Ewald 表：容量驻留、只填前缀） --------------------------------------
    def block_counts(self, total: int) -> NDArray[np.int64]:
        """全局行数 → 逐 rank 行数（``total·r/nrank`` 块切分，与 C++ ``block_bounds`` 同式）。"""
        edges = np.arange(self.nrank + 1, dtype=np.int64) * int(total) // self.nrank
        return np.diff(edges)

    def merge_blocks(
        self, segments: Sequence[NDArray[np.generic]], rows: int, width: int
    ) -> NDArray[np.generic]:
        """rank 序**块前缀**段 → 串行 ``(rows, width)`` 全局表（块序即全局行序）。"""
        width = int(width)
        total = int(rows)
        if len(segments) != self.nrank:
            raise ValueError(f"块分段场段数 {len(segments)} 与 n_ranks {self.nrank} 不符")
        dtype = np.asarray(segments[0]).dtype if len(segments) else np.float64
        if total <= 0:  # 未填 staging 前视图为空（等价 threads 的"前缀 0 行有效"）
            return np.zeros(0 if width == 1 else (0, width), dtype=dtype)
        counts = self.block_counts(total)
        pieces = []
        for rank, segment in enumerate(segments):
            array = np.asarray(segment).reshape(-1, width)
            if array.shape[0] < int(counts[rank]):
                raise ValueError(
                    f"块分段场第 {rank} 段行数 {array.shape[0]} 小于本 rank 的块长 "
                    f"{int(counts[rank])}"
                )
            pieces.append(array[: int(counts[rank])])
        return np.concatenate(pieces, axis=0)

    def split_blocks(
        self, values: NDArray[np.generic], width: int
    ) -> list[NDArray[np.generic]]:
        """串行 ``(rows, width)`` → rank 序块前缀段（尾部容量由 server 保持原内容）。"""
        width = int(width)
        array = np.asarray(values).reshape(-1, width)
        counts = self.block_counts(array.shape[0])
        bounds = np.concatenate([[0], np.cumsum(counts)])
        return [
            array[bounds[rank]: bounds[rank + 1]].ravel() for rank in range(self.nrank)
        ]

    # ---- wave 球内 -----------------------------------------------------------------
    def merge_wave_rows(
        self, ik: int, segments: Sequence[NDArray[np.generic]], width: int
    ) -> NDArray[np.generic]:
        """rank 序球内行段（行主序，尾随维 ``width``）→ 串行球内行序。"""
        rows = self.wave_counts[int(ik)]
        self._check_lengths(segments, rows * int(width), "wave 球内（行主序）")
        concat = np.concatenate(
            [np.asarray(segment).ravel() for segment in segments]
        ).reshape(-1, int(width))
        return concat[self.wave_order[int(ik)]]

    def split_wave_rows(self, ik: int, values: NDArray[np.generic]) -> list[NDArray[np.generic]]:
        """串行球内行序 → rank 序球内行段（行主序）。"""
        array = np.asarray(values)
        if array.shape[0] != self.wave_ng(int(ik)):
            raise ValueError(
                f"球内写入行数 {array.shape[0]} 与全局球长 {self.wave_ng(int(ik))} 不符"
            )
        width = int(np.prod(array.shape[1:], dtype=np.int64)) if array.ndim > 1 else 1
        flat = array.reshape(-1, width)[self.wave_inverse[int(ik)]]
        bounds = np.concatenate([[0], np.cumsum(self.wave_counts[int(ik)])])
        return [
            flat[bounds[rank]: bounds[rank + 1]].ravel() for rank in range(self.nrank)
        ]

    def merge_wave_bands(
        self, ik: int, segments: Sequence[NDArray[np.generic]], rows: int
    ) -> NDArray[np.generic]:
        """rank 序带主序段（``(rows, ng_local)`` 展平）→ 串行 ``(rows, ng_global)``。

        段内是本 rank 的**带主序**（``rows`` 行 × ``ng_local`` 列，行主序展平），故跨 rank 归并须
        先按段 reshape 再**列向拼接**（rank 序 ⇒ 全局列序），最后按 ``wave_order`` 还原串行列序。
        """
        ranks = self.wave_counts[int(ik)]
        self._check_lengths(segments, ranks * int(rows), "wave 球内（带主序）")
        blocks = [
            np.asarray(segment).ravel().reshape(int(rows), -1) for segment in segments
        ]
        concat = np.concatenate(blocks, axis=1)
        return concat[:, self.wave_order[int(ik)]]

    def split_wave_bands(self, ik: int, values: NDArray[np.generic]) -> list[NDArray[np.generic]]:
        """串行 ``(rows, ng_global)`` → rank 序带主序段。"""
        array = np.asarray(values)
        if array.shape[1] != self.wave_ng(int(ik)):
            raise ValueError(
                f"带主序写入列数 {array.shape[1]} 与全局球长 {self.wave_ng(int(ik))} 不符"
            )
        scattered = array[:, self.wave_inverse[int(ik)]]
        bounds = np.concatenate([[0], np.cumsum(self.wave_counts[int(ik)])])
        return [
            scattered[:, bounds[rank]: bounds[rank + 1]].ravel() for rank in range(self.nrank)
        ]

    # ---- 全局（串行口径）map 视图 ---------------------------------------------------
    def map_wave(self, ik: int) -> PlanewaveMap:
        """串行口径的第 ik 个 k 映射（``_layout``/``_staging``/``_warmstart`` 的下标来源）。"""
        ik = int(ik)
        glb = np.asarray(self.sphere_glb[ik], dtype=np.int32)
        miller = np.asarray(self.sphere_miller[ik], dtype=np.int32)
        ngrid_x, ngrid_y, ngrid_z = self.ngrid
        union_of_row = self.parent_stick[glb.astype(np.int64) // ngrid_z]
        plane_z = glb.astype(np.int64) % ngrid_z
        column_x = self.union_columns[union_of_row, 0].astype(np.int64)
        column_y = self.union_columns[union_of_row, 1].astype(np.int64)
        fft_index = union_of_row.astype(np.int64) * ngrid_z + plane_z
        grid_index = plane_z * (ngrid_x * ngrid_y) + column_y * ngrid_x + column_x
        return PlanewaveMap(
            nk=1,
            ngmax=int(glb.size),
            ng_per_k=(int(glb.size),),
            g_index_glb=glb,
            g_miller_index=miller.reshape(-1),
            g_index_fft=fft_index.astype(np.int32),
            g_index_grid=grid_index.astype(np.int32),
        )

    def map_density(self) -> PlanewaveMap:
        """串行口径的密度 fullmesh 映射（行序 = 棒主序 × 全 z）。"""
        ngrid_x, ngrid_y, ngrid_z = self.ngrid
        sticks = np.arange(self.nstick, dtype=np.int64)
        column_x = sticks // ngrid_y
        column_y = sticks % ngrid_y
        frequency_x = signed_frequencies(ngrid_x)
        frequency_y = signed_frequencies(ngrid_y)
        frequency_z = signed_frequencies(ngrid_z)
        planes = np.arange(ngrid_z, dtype=np.int64)
        glb = (sticks[:, None] * ngrid_z + planes[None, :]).ravel().astype(np.int32)
        miller = np.stack(
            [
                np.broadcast_to(frequency_x[column_x][:, None], (self.nstick, ngrid_z)),
                np.broadcast_to(frequency_y[column_y][:, None], (self.nstick, ngrid_z)),
                np.broadcast_to(frequency_z[None, :], (self.nstick, ngrid_z)),
            ],
            axis=2,
        ).reshape(-1).astype(np.int32)
        grid_index = (
            planes[None, :] * (ngrid_x * ngrid_y)
            + column_y[:, None] * ngrid_x
            + column_x[:, None]
        ).reshape(-1).astype(np.int32)
        return PlanewaveMap(
            nk=1,
            ngmax=self.npt,
            ng_per_k=(self.npt,),
            g_index_glb=glb,
            g_miller_index=miller,
            g_index_fft=glb.copy(),
            g_index_grid=grid_index,
        )

    # ---- 内部 ---------------------------------------------------------------------
    def _check_lengths(
        self, segments: Sequence[NDArray[np.generic]], expected: NDArray[np.int64], what: str
    ) -> None:
        """逐 rank 段长校验（fail-fast）：本地复算与 server 驻留段长必须逐项相同。"""
        if len(segments) != self.nrank:
            raise ValueError(f"{what} 段数 {len(segments)} 与 n_ranks {self.nrank} 不符")
        for rank, segment in enumerate(segments):
            actual = int(np.asarray(segment).size)
            if actual != int(expected[rank]):
                raise ValueError(
                    f"{what} 第 {rank} 段长度 {actual} 与复算 {int(expected[rank])} 不符："
                    "布局桥与 server 驻留段漂移"
                )
