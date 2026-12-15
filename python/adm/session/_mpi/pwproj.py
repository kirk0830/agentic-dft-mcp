"""``MpiSession`` 的 pwproj F 组接口面（25e-1b：消费 25e-1a 的 RPC 新 op 面）。

本模块是 ``MpiSession`` 的 mixin：**不持数值、不做编排**，只把 25e-1a 的协议实体翻成与
threads 轨同名的接口面（``_staging.init_pwproj_tables`` / ``_init_kb_resident`` 零分叉复用）：

- 生命周期 op：``allocate_pwproj``（``OP_PREPARE_PWPROJ``：natom + 逐物种 (l, ζ) ragged +
  radial_sizes ragged）/ ``prepare_kb_from_pwproj``（``OP_PREPARE_KB_PWPROJ``：mapping 置换表
  下行——mapping 单一权威仍在 Python，ADR-0055 D1）；
- 热点 op：``kb_from_pwproj(ik)``（``OP_KB_FROM_PWPROJ``：服务器驻留算 P 并按置换表重排写
  ``kb_p(ik)``）；
- 元数据读视图：``pwproj_angular_momenta`` / ``pwproj_radial_indices`` 由 ``allocate_pwproj``
  入参在客户端缓存派生（同 ``allocate_forces`` 缓存应力逐物种标量的先例，无需新
  ``FETCH_METADATA`` 字段）；``pwproj_ready`` 经 ``FETCH_METADATA`` 的 ``READY_PWPROJ`` 位；
- ``pwproj_p(ik)`` 读视图：wire 上未单列该 G 规模场（25e-1a 只上径向三场 + Dij 块），
  **列序投影表是全局单射置换**时由 ``kb_p(ik)`` 纯索引还原（零数值、零额外 wire）；多物种
  `pwproj 列块含非本物种原子列（``pwproj_column_total > kb_rank``）时无 wire 载体，明确拒。

``pwproj_radial`` / ``pwproj_grid_radius`` / ``pwproj_grid_weights`` 走 ``ViewAccessors`` 的
通用数据平面读（25e-1a 三张 f64 物种索引场）；``push_pwproj_*`` / ``push_kb_c_block`` 走
``WriteAccessors`` 的通用写点。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from adm.rpc import ops

from .._pwproj import clear_mapping, session_mapping

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

    from .metadata import Metadata


class PwprojOps:
    """pwproj F 组 RPC 接口 mixin（与 threads 轨 ``PwprojOps`` 同名同形，公开入口是 facade）。"""

    if TYPE_CHECKING:  # 运行期由 MpiSession 提供（mixin 只声明依赖，不复制实现）
        kb_rank: int

        def _open(self, op: int, payload: Sequence[object] = ()) -> tuple[int, list[object]]: ...
        def kb_p(self, ik: int) -> NDArray[np.complex128]: ...
        def _metadata(self) -> Metadata: ...
        def _invalidate(self) -> None: ...
        def _refresh(self, name: str, index: int | None = None) -> None: ...

    def _reset_pwproj_meta(self) -> None:
        """清空 allocate_pwproj 入参派生的客户端小元数据（setup/clean 时随驻留态失效）。"""
        self._pwproj_natom = 0
        self._pwproj_columns_by_species: list[int] = []
        self._pwproj_angular_by_species: list[NDArray[np.int32]] = []
        self._pwproj_indices_by_species: list[NDArray[np.int32]] = []
        self._pwproj_column_total = 0

    def allocate_pwproj(
        self,
        natom: int,
        angular_by_species: object,
        radial_indices_by_species: object,
        radial_sizes: object,
    ) -> None:
        """分配 pwproj F 组（``OP_PREPARE_PWPROJ``）：(l, ζ) 元数据 + ``radial_sizes`` 下行。

        前置（server 守卫）：``setup`` + ``allocate_kb`` + ``allocate_forces``。通道须按
        ``(l, ζ)`` 升序，乱序/形状不符由 server 以可恢复 ``BAD_REQUEST`` 拒绝（``RpcStatusError``）。
        ``allocate_pwproj`` 重建列布局即作废旧 mapping（禁消费过期列序）。
        """
        angular = [
            np.ascontiguousarray(np.asarray(item, dtype=np.int32).reshape(-1))
            for item in angular_by_species
        ]
        indices = [
            np.ascontiguousarray(np.asarray(item, dtype=np.int32).reshape(-1))
            for item in radial_indices_by_species
        ]
        sizes = [int(size) for size in radial_sizes]
        mesh = [np.array([size], dtype=np.int32) for size in sizes]
        self._open(ops.OP_PREPARE_PWPROJ, [int(natom), angular, indices, mesh])
        self._invalidate()
        self._pwproj_natom = int(natom)
        self._pwproj_angular_by_species = [array.copy() for array in angular]
        self._pwproj_indices_by_species = [array.copy() for array in indices]
        self._pwproj_columns_by_species = [
            int(natom) * int(sum(2 * int(angular_momentum) + 1 for angular_momentum in item))
            for item in angular
        ]
        self._pwproj_column_total = int(sum(self._pwproj_columns_by_species))
        for array in (*self._pwproj_angular_by_species, *self._pwproj_indices_by_species):
            array.setflags(write=False)
        clear_mapping(self)

    def prepare_kb_from_pwproj(self, columns: object) -> None:
        """下载 mapping 置换表（``OP_PREPARE_KB_PWPROJ``）：第 j 个 KB 列取 pwproj 第 columns[j] 列。

        前置（server 守卫）：``setup`` + ``allocate_kb`` + ``allocate_pwproj``。置换表来源唯一
        权威是 Python ``AtomicRadialFlattenedMapping.pwproj_column_indices()``（禁 C++ 生成器）。
        """
        table = np.ascontiguousarray(np.asarray(columns, dtype=np.int32).reshape(-1))
        self._open(ops.OP_PREPARE_KB_PWPROJ, [table])

    def kb_from_pwproj(self, ik: int) -> None:
        """服务器驻留侧算 P 并按置换表重排覆盖写 ``kb_p(ik)``（``OP_KB_FROM_PWPROJ``）。

        前置（server 守卫）：``setup`` + ``allocate_kb`` + ``allocate_forces`` + ``pwproj_ready``
        + ``kb_from_pwproj_ready``；``ik`` 越界为可恢复 ``NOT_READY``。
        """
        self._open(ops.OP_KB_FROM_PWPROJ, [int(ik)])
        self._refresh("kb_p", int(ik))

    # ---- 标量就绪位 / 形状（与 threads 轨 PwprojOps 同名）--------------------------------
    @property
    def pwproj_ready(self) -> bool:
        """pwproj 组就绪位（``READY_PWPROJ`` 位经 ``FETCH_METADATA`` 缓存）。"""
        return bool(self._metadata().pwproj_ready)

    @property
    def pwproj_natom(self) -> int:
        """``allocate_pwproj`` 登记的原子数（= ``allocate_forces`` 的原子数）。"""
        return int(self._pwproj_natom)

    @property
    def pwproj_nspecies(self) -> int:
        """``allocate_pwproj`` 登记的逐物种通道族数（``kappa`` 取值域大小）。"""
        return len(self._pwproj_columns_by_species)

    def _pwproj_species(self, kappa: int, what: str) -> int:
        slot = int(kappa)
        if not 0 <= slot < len(self._pwproj_columns_by_species):
            raise ValueError(
                f"{what} 的物种序号 {slot} 越界（pwproj_nspecies = "
                f"{len(self._pwproj_columns_by_species)}；须先 allocate_pwproj 且 kappa 在域内）"
            )
        return slot

    def pwproj_columns(self, kappa: int = 0) -> int:
        """物种 κ 的投影列块长 ``ncol_κ = (Σ_通道 (2l+1))·natom``（入参缓存派生）。"""
        slot = self._pwproj_species(kappa, "pwproj_columns")
        return int(self._pwproj_columns_by_species[slot])

    @property
    def pwproj_column_total(self) -> int:
        """``pwproj_p(ik)`` 的列数 ``Σ_κ ncol_κ``；未备料时为 0。"""
        return int(self._pwproj_column_total)

    def pwproj_angular_momenta(self, kappa: int = 0) -> NDArray[np.int32]:
        """物种 κ 的逐通道角量子数 l（int32 只读副本，长 ``nchan_κ``；入参缓存派生）。"""
        slot = self._pwproj_species(kappa, "pwproj_angular_momenta")
        array = self._pwproj_angular_by_species[slot].copy()
        array.setflags(write=False)
        return array

    def pwproj_radial_indices(self, kappa: int = 0) -> NDArray[np.int32]:
        """物种 κ 的逐通道 ζ（int32 只读副本，长 ``nchan_κ``；入参缓存派生）。"""
        slot = self._pwproj_species(kappa, "pwproj_radial_indices")
        array = self._pwproj_indices_by_species[slot].copy()
        array.setflags(write=False)
        return array

    def pwproj_p(self, ik: int) -> NDArray[np.complex128]:
        """第 ik 个 k 的投影系数 P ``(ng_w(ik), Σ_κ ncol_κ)`` complex128（读视图）。

        wire 上未单列该 G 规模场；**列序投影表覆盖全 pwproj 列块**（单物种体系，或
        ``pwproj_column_total == kb_rank``）时由 ``kb_p(ik)`` 的逆列序纯索引还原（零数值、
        零额外 wire）；多物种的 pwproj 列块含非本物种原子列（无 wire 载体）⇒ 明确拒并指路
        ``kb_p(ik)`` / threads 轨。
        """
        mapping = session_mapping(self)
        columns = np.asarray(mapping.pwproj_column_indices(), dtype=np.int64)
        total = int(mapping.pwproj_column_total)
        rank = int(self.kb_rank)
        if total != rank or columns.size != rank or np.unique(columns).size != rank:
            raise NotImplementedError(
                "MPI 轨 pwproj_p 读视图只能由 kb_p(ik) 逆列序还原（须置换表覆盖全 pwproj 列块）："
                f"本体系 pwproj_column_total={total} / kb_rank={rank}。多物种 pwproj 列块含"
                "非本物种原子列，wire 无载体；请消费 kb_p(ik) 或使用 threads 轨读 pwproj_p"
            )
        kb = np.asarray(self.kb_p(int(ik)), dtype=np.complex128)
        if kb.ndim != 2 or kb.shape[1] != rank:
            raise ValueError(f"kb_p({int(ik)}) 形状 {kb.shape} 与 kb_rank={rank} 不符")
        pwproj = np.empty((kb.shape[0], total), dtype=np.complex128)
        pwproj[:, columns] = kb
        return pwproj
