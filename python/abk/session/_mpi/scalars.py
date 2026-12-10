"""``MpiSession`` 的标量/对象访问器（M3b 卡「标量访问器 → FETCH_METADATA 缓存」段）。

本模块是 ``MpiSession`` 的 mixin：**不持状态、不加数值**，只把 ``FETCH_METADATA`` 快照与客户端
复算的布局表翻成 threads 轨同名的标量/对象属性。缓存失效（setup / allocate_* / clean）由
:class:`abk.session._mpi.session.MpiSession` 的 ``_invalidate`` 统一负责。

**口径（ADR-0041 D7「MPI 口径 = 全局等价量」）**：``nplane_local`` / ``ng_local_density`` 在
threads 轨是**本进程**的本地量，在 MPI 轨按串行等价量给出（``ngrid_z`` / ``npt``），使
``_layout``/``_staging`` 的尺寸运算与 threads 轨逐位一致。逐 rank 真值只用于
:meth:`abk.session._mpi.layout.Layout.check_counts` 交叉校验。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .layout import Layout, PlanewaveMap
    from .metadata import Metadata


class ScalarAccessors:
    """标量访问器 mixin（``FETCH_METADATA`` 快照 + 客户端缓存入参）。"""

    if TYPE_CHECKING:  # 运行期由 MpiSession 提供（mixin 只声明依赖，不复制实现）
        _backend: str
        _n_threads: int
        _closed: bool
        _kb_rank: int
        _forces_cutoff: float

        def _metadata(self) -> Metadata: ...

    @property
    def backend(self) -> str:
        return self._backend

    @property
    def n_threads(self) -> int:
        return self._n_threads

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def ngrid_x(self) -> int:
        return int(self._metadata().ngrid_x)

    @property
    def ngrid_y(self) -> int:
        return int(self._metadata().ngrid_y)

    @property
    def ngrid_z(self) -> int:
        return int(self._metadata().ngrid_z)

    @property
    def volume(self) -> float:
        return float(self._metadata().volume)

    @property
    def nk(self) -> int:
        return int(self._metadata().nk)

    @property
    def nband(self) -> int:
        return int(self._metadata().nband)

    @property
    def expansion_factor(self) -> int:
        return int(self._metadata().expansion_factor)

    @property
    def kb_rank(self) -> int:
        """KB 列秩（客户端由 ``allocate_kb`` 入参推出：``natom·Σ_l channel_l·(2l+1)``）。"""
        return int(self._kb_rank)

    @property
    def nplane_local(self) -> int:
        """z-slab 层数（**串行等价量** ``ngrid_z``，ADR-0041 D7「MPI 口径 = 全局等价量」）。"""
        return int(self._metadata().ngrid_z)

    @property
    def ng_local_density(self) -> int:
        """密度布局 G 行数（**串行等价量** ``npt``，同 D7 口径）。"""
        return int(self._metadata().npt)

    @property
    def setup_done(self) -> bool:
        return self._metadata().setup_done

    @property
    def eigensolve_ready(self) -> bool:
        return self._metadata().eigensolve_ready

    @property
    def kb_ready(self) -> bool:
        return self._metadata().kb_ready

    @property
    def rho_ready(self) -> bool:
        return self._metadata().rho_ready

    @property
    def potential_ready(self) -> bool:
        return self._metadata().potential_ready

    @property
    def forces_ready(self) -> bool:
        return self._metadata().forces_ready

    @property
    def forces_natom(self) -> int:
        return int(self._metadata().natom)

    @property
    def forces_nspecies(self) -> int:
        return int(self._metadata().nspecies)

    @property
    def forces_cutoff_rho_hartree(self) -> float:
        """``allocate_forces`` 的电荷密度截断（客户端缓存；wire 没有该项）。"""
        return float(self._forces_cutoff)


class ObjectAccessors:
    """对象访问器 mixin（``map_wave``/``map_density`` 的串行口径 plain data；comm/partition 拒绝）。"""

    if TYPE_CHECKING:  # 运行期由 MpiSession 提供
        def _layout(self) -> Layout: ...

        @property
        def nk(self) -> int: ...

    @property
    def comm(self) -> object:
        """通讯域对象是 threads 轨 affordance（C++ ``CommunicationDomain`` 无客户端等价物）。"""
        raise NotImplementedError(
            "comm 是 threads 轨 affordance：MPI 轨的并行度由 server 的 n_ranks 决定，"
            "客户端不持 CommunicationDomain；请用 n_ranks / setup 后的逐 rank 计数判断并行布局"
        )

    @property
    def partition_wave(self) -> object:
        """``FftGridRankPartition`` 对象是 threads 轨 affordance（MPI 轨只复算计数与行序）。"""
        raise NotImplementedError(
            "partition_wave 是 threads 轨 affordance：MPI 轨的划分表由客户端按 C++ 同算法复算"
            "（abk.session._mpi.layout.Layout），不暴露 C++ 划分对象"
        )

    @property
    def partition_density(self) -> object:
        raise NotImplementedError(
            "partition_density 是 threads 轨 affordance：MPI 轨的划分表由客户端按 C++ 同算法复算"
            "（abk.session._mpi.layout.Layout），不暴露 C++ 划分对象"
        )

    def map_wave(self, ik: int) -> PlanewaveMap:
        """第 ik 个 k 的**串行口径**映射（plain data：全局 ``g_index_glb`` / Miller 三元组）。"""
        layout = self._layout()
        if not 0 <= int(ik) < int(self.nk):
            raise ValueError(f"ik {int(ik)} 越界（nk = {int(self.nk)}）")
        return layout.map_wave(int(ik))

    def map_density(self) -> PlanewaveMap:
        """密度 fullmesh 布局的**串行口径**映射（行序 = 棒主序 × 全 z）。"""
        return self._layout().map_density()
