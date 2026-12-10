"""GPU 轨布局桥：**恒等行序**（density = C-order 展平网格，wave = 球内 ``sphere_index`` 升序）。

与 MPI 轨（``_mpi/layout.py`` 要建跨 rank 置换表）不同，GPU 轨没有划分：整张 FFT 网格与整个球都
在设备上，故「驻留行序 == 串行口径行序」逐位成立（ADR-0035 行主序双布局）。本模块因此只做两件事：

1. **枚举**——直接复用 numpy 参考实现的球/网格枚举（``enumerate_planewaves`` /
   ``enumerate_planewaves_at_k``，ADR-0019 不复制公式）。故 GPU 轨的球与 ``run_scf`` oracle
   的球**逐位同一组**（同一份 ``integer_triples`` / ``sphere_index``），这就是数值门的布局前提。
2. **映射对象**——交出与 threads/MPI 轨同形的 ``PlanewaveMap`` 等价物（``ngmax`` /
   ``g_index_glb`` / ``g_miller_index`` / ``g_index_fft`` / ``g_index_grid``），使
   ``_layout.py`` / ``_staging.py`` / ``_warmstart.py`` 的下标运算零改。

行序约定（与 C++ serial 的消费口径一致）：

- density **实空间**：行 ``s`` ↔ numpy C-order 展平下标 ``s``（``g_index_grid = arange(npt)``）。
- density **倒空间**：行 ``s`` ↔ 同一 C-order 下标（``integer_triples`` 本身就是 FFT 频率序，
  故 ``_layout.density_g_rows`` 复算出的 ``(mx%nx·ny + my%ny)·nz + mz%nz`` 恰为 ``s``）。
- wave **球内**：行 ``r`` ↔ ``enumerate_planewaves_at_k(...)["sphere_index"][r]``（升序）。
  ``hamiltonian_gpu.hpsi_potential`` 的 scatter/gather 就用这份 ``sphere_index``，故二者同源。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from abk.scf.planewave import enumerate_planewaves, enumerate_planewaves_at_k

if TYPE_CHECKING:
    from numpy.typing import NDArray


@dataclass(frozen=True)
class GpuPlanewaveMap:
    """GPU 轨的平面波映射（**plain data**，与 ``_mpi.layout.PlanewaveMap`` 同字段）。

    语义 = 串行口径的全局量：``ngmax`` 是该 k 的球长，``g_index_*`` 是 C-order 行序表。消费方
    （``_layout.py`` / ``_staging.py`` / ``_warmstart.py``）只用到 ``ngmax`` / ``g_index_glb`` /
    ``g_miller_index`` / ``g_index_grid``。
    """

    nk: int
    ngmax: int
    ng_per_k: tuple[int, ...]
    g_index_glb: NDArray[np.int32]
    g_miller_index: NDArray[np.int32]
    g_index_fft: NDArray[np.int32]
    g_index_grid: NDArray[np.int32]


class GpuLayout:
    """一次 ``setup`` 的几何/球/网格表（setup 变更即整体重建；不持任何设备内存）。"""

    def __init__(
        self,
        lattice: NDArray[np.float64],
        cutoff: float,
        k_cart: NDArray[np.float64],
    ) -> None:
        cell = np.asarray(lattice, dtype=np.float64).reshape(3, 3)
        points = np.asarray(k_cart, dtype=np.float64).reshape(-1, 3)
        if points.shape[0] < 1:
            raise ValueError("k_cart 不能为空（至少一个 k 点）")
        if not float(cutoff) > 0.0:
            raise ValueError(f"cutoff 必须为正（Hartree），收到 {cutoff}")
        self.lattice = cell
        self.cutoff = float(cutoff)
        self.k_cart = points
        # 网格/球枚举的唯一实现在 numpy 参考实现里（ADR-0019：不复制公式，只消费）。
        self.basis = enumerate_planewaves(cell, self.cutoff)
        self.grid_shape = tuple(int(axis) for axis in self.basis["grid_shape"])
        self.npt = int(self.basis["npt"])
        self.volume = float(self.basis["volume"])
        self.reciprocal = np.asarray(self.basis["reciprocal"], dtype=np.float64)
        self.integer_triples = np.asarray(self.basis["integer_triples"], dtype=np.int32).reshape(
            -1, 3
        )
        self.g_cart = np.asarray(self.basis["g_cart"], dtype=np.float64).reshape(-1, 3)
        self._bases = [
            enumerate_planewaves_at_k(
                self.basis["integer_triples"], self.basis["g_cart"], self.cutoff, point
            )
            for point in points
        ]
        self._sphere = [
            np.asarray(item["sphere_index"], dtype=np.int32).reshape(-1) for item in self._bases
        ]
        self._kinetic = [
            np.asarray(item["kinetic"], dtype=np.float64).reshape(-1) for item in self._bases
        ]

    # ---- 标量 ---------------------------------------------------------------------
    @property
    def nk(self) -> int:
        return len(self._bases)

    def ng(self, ik: int) -> int:
        """第 ``ik`` 个 k 的球长（``map_wave(ik).ngmax``）。"""
        return self.ng_per_k()[int(ik)]

    def ng_per_k(self) -> tuple[int, ...]:
        return tuple(int(item["ng"]) for item in self._bases)

    def sphere_index(self, ik: int) -> NDArray[np.int32]:
        """球内逐行在 C-order 展平网格里的下标（``hamiltonian_gpu`` 的 scatter/gather 索引）。"""
        return self._sphere[int(ik)]

    def kinetic(self, ik: int) -> NDArray[np.float64]:
        """球内 ``|G+k|²/2``（Hartree；Davidson 的 Teter 预条件输入）。"""
        return self._kinetic[int(ik)]

    def basis_at(self, ik: int) -> dict:
        """``hamiltonian_gpu.hpsi`` 需要的基组视图（``kinetic`` / ``sphere_index``）。"""
        return {"kinetic": self._kinetic[int(ik)], "sphere_index": self._sphere[int(ik)]}

    # ---- 映射对象（消费方下标来源） ------------------------------------------------
    def map_wave(self, ik: int) -> GpuPlanewaveMap:
        index = int(ik)
        glb = self._sphere[index]
        miller = np.asarray(self._bases[index]["sphere_triples"], dtype=np.int32).reshape(-1, 3)
        return GpuPlanewaveMap(
            nk=1,
            ngmax=int(glb.size),
            ng_per_k=(int(glb.size),),
            g_index_glb=glb.copy(),
            g_miller_index=miller.reshape(-1),
            g_index_fft=glb.copy(),
            g_index_grid=glb.copy(),
        )

    def map_density(self) -> GpuPlanewaveMap:
        identity = np.arange(self.npt, dtype=np.int32)
        return GpuPlanewaveMap(
            nk=1,
            ngmax=self.npt,
            ng_per_k=(self.npt,),
            g_index_glb=identity,
            g_miller_index=self.integer_triples.reshape(-1),
            g_index_fft=identity,
            g_index_grid=identity,
        )

    # ---- FFTW 棒表的等价信息（仅访问器/诊断用；GPU 做整网格 FFT，不用棒分解） -------
    def stick_columns_density(self) -> NDArray[np.int32]:
        """密度布局棒表 ``(ix, iy)`` 平铺（整网格 ⇒ 全部 ``nx·ny`` 根棒，行主序）。"""
        ngrid_x, ngrid_y, _ = self.grid_shape
        sticks = np.arange(ngrid_x * ngrid_y, dtype=np.int32)
        return np.stack([sticks // ngrid_y, sticks % ngrid_y], axis=1).reshape(-1)

    def stick_columns_wave(self) -> NDArray[np.int32]:
        """各 k 球内点所在列的并集棒表 ``(ix, iy)``（按棒号升序平铺）。"""
        _, ngrid_y, ngrid_z = self.grid_shape
        columns = np.zeros(0, dtype=np.int64)
        for index in self._sphere:
            sticks = np.unique(index.astype(np.int64) // ngrid_z)
            columns = np.union1d(columns, sticks)
        return np.stack([columns // ngrid_y, columns % ngrid_y], axis=1).astype(np.int32).reshape(-1)
