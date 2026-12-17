"""``GpuSession`` 的标量/对象访问器与几何视图（原语面同形段）。

本模块是 mixin：**不持状态、不加数值**，只把驻留工作区与布局表翻成 threads 轨同名的属性 /
方法。三组口径差异（都源自「GPU 轨没有 MPI 划分」）：

- **标量**：``nplane_local`` / ``ng_local_density`` 在 threads 轨是**本 rank** 的本地量，GPU 轨
  按串行等价量给出（``ngrid_z`` / ``npt``），使 ``_layout`` / ``_staging`` 的尺寸运算与 threads
  轨一致（GPU 轨 P=1，无分布）。
- **对象访问器**：``comm`` / ``partition_wave`` / ``partition_density`` 是 threads/MPI 轨的
  affordance，GPU 轨没有对应物 ⇒ 显式 ``NotImplementedError``（不返回假对象）；``map_wave`` /
  ``map_density`` 交出 :class:`adm.session._gpu.layout.GpuPlanewaveMap`（恒等行序的 plain data）。
- **几何视图**：``reciprocal`` / ``lattice`` / ``stick_columns_*`` 是 numpy 副本（几何表本身在
  host，与设备驻留无关），故每次调用都新取。

未 ``setup`` 时标量一律返回 0（与 threads 轨 ``CpuCalculationContext`` 的未初始化口径同形：
属性可读、数值无意义），几何视图则报 ``RuntimeError``。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from .layout import GpuLayout, GpuPlanewaveMap

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from .workspace import GpuWorkspace


class ScalarAccessors:
    """标量访问器 mixin（计数/就绪位/体积；未 setup 给 0）。"""

    if TYPE_CHECKING:  # 运行期由 GpuSession 提供（mixin 只声明依赖，不复制实现）
        _backend: str
        _n_threads: int
        _closed: bool
        _layout: GpuLayout | None
        _workspace: GpuWorkspace | None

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
        return 0 if self._layout is None else int(self._layout.grid_shape[0])

    @property
    def ngrid_y(self) -> int:
        return 0 if self._layout is None else int(self._layout.grid_shape[1])

    @property
    def ngrid_z(self) -> int:
        return 0 if self._layout is None else int(self._layout.grid_shape[2])

    @property
    def volume(self) -> float:
        return 0.0 if self._layout is None else float(self._layout.volume)

    @property
    def nk(self) -> int:
        return 0 if self._layout is None else int(self._layout.nk)

    @property
    def nband(self) -> int:
        return 0 if self._workspace is None else int(self._workspace.nband)

    @property
    def expansion_factor(self) -> int:
        return 0 if self._workspace is None else int(self._workspace.expansion_factor)

    @property
    def kb_rank(self) -> int:
        return 0 if self._workspace is None else int(self._workspace.kb_rank)

    @property
    def nplane_local(self) -> int:
        """本 rank 的 z 层数；GPU 轨无划分 ⇒ 整网格（serial 口径）。"""
        return self.ngrid_z

    @property
    def ng_local_density(self) -> int:
        """本 rank 的密度 G 数；GPU 轨无划分 ⇒ 整网格 ``npt``（serial 口径）。"""
        return 0 if self._layout is None else int(self._layout.npt)

    @property
    def setup_done(self) -> bool:
        return self._workspace is not None and self._workspace.ready("setup")

    @property
    def eigensolve_ready(self) -> bool:
        return self._workspace is not None and self._workspace.ready("eigensolve")

    @property
    def kb_ready(self) -> bool:
        return self._workspace is not None and self._workspace.ready("kb")

    @property
    def rho_ready(self) -> bool:
        return self._workspace is not None and self._workspace.ready("rho")

    @property
    def potential_ready(self) -> bool:
        return self._workspace is not None and self._workspace.ready("potential")

    @property
    def forces_ready(self) -> bool:
        return self._workspace is not None and self._workspace.ready("forces")

    @property
    def forces_natom(self) -> int:
        return 0 if self._workspace is None else int(self._workspace.natom)

    @property
    def forces_nspecies(self) -> int:
        return 0 if self._workspace is None else int(self._workspace.nspecies)

    @property
    def forces_cutoff_rho_hartree(self) -> float:
        return 0.0 if self._workspace is None else float(self._workspace.cutoff_rho_hartree)


class ObjectAccessors:
    """对象/几何访问器 mixin（GPU 轨无划分 ⇒ 划分类 affordance 显式不支持）。"""

    if TYPE_CHECKING:
        _layout: GpuLayout | None
        _workspace: GpuWorkspace | None

        def _require_layout(self) -> GpuLayout: ...

    @property
    def comm(self) -> object:
        raise NotImplementedError("GPU 轨没有 MPI 通信域（comm 是 threads/mpi 轨的 affordance）")

    @property
    def partition_wave(self) -> object:
        raise NotImplementedError("GPU 轨没有波函数布局划分（partition_wave 是 threads 轨的）")

    @property
    def partition_density(self) -> object:
        raise NotImplementedError("GPU 轨没有密度布局划分（partition_density 是 threads 轨的）")

    def map_wave(self, ik: int) -> GpuPlanewaveMap:
        return self._require_layout().map_wave(int(ik))

    def wave_count(self, ik: int) -> int:
        """第 ``ik`` 个 k 的全局球内平面波数（GPU 轨按布局球长；越界查 nk 上界）。"""
        key = int(ik)
        layout = self._require_layout()
        nk = int(layout.nk)
        if not 0 <= key < nk:
            raise ValueError(f"wave_count 的 k 下标 {key} 越界（nk = {nk}）")
        return int(layout.ng(key))

    def map_density(self) -> GpuPlanewaveMap:
        return self._require_layout().map_density()

    def reciprocal(self) -> NDArray:
        return self._require_layout().reciprocal.copy()

    def lattice(self) -> NDArray:
        return self._require_layout().lattice.copy()

    def stick_columns_wave(self) -> NDArray:
        return self._require_layout().stick_columns_wave()

    def stick_columns_density(self) -> NDArray:
        return self._require_layout().stick_columns_density()
