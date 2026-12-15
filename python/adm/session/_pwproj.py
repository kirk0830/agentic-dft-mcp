"""pwproj F 组（wave-14/25c-2）的 backend-agnostic 访问面 —— facade 与 threads 后端共用的 mixin。

**为什么单独成文件**：:mod:`adm.session._threads` 已贴着 ADR-0028 的 500 行代码硬门，
`_facade.py` 也只剩极小余量；逐方法复制一遍访问器会把两处都顶破门。本 mixin 只做
1:1 委托（无数值、无编排），由 :class:`adm.session.Session` 与
:class:`adm.session._threads.ThreadsSession` 同时继承，公开面仍只有 ``Session``。

**消费声明（机制 G）**：只消费 25c-1 已导出的 ``CpuCalculationContext`` F 组绑定
（``prepare_pwproj`` / staging 视图 / ``pwproj(ik)`` / ``pwproj_p(ik)``），零重实现。
本卡（ADR-0052 D7）只落地 threads 轨；MPI/GPU 轨不驻留 F 组，调用即 ``NotImplementedError``。

**命名与空间**（ADR-0042 D3/D4）：``allocate_pwproj`` 是纯内存备料（绑定名仍为
``prepare_pwproj``）；``init_pwproj_tables`` 是内容初始化，在 ``adm.session._staging``；
``pwproj(ik)`` 是独立原语核（禁 fusion）；倒空间投影系数场名带 ``_p`` 后缀，
逐 k 访问器 ``pwproj_p(ik)`` 返回 ``(ng_w(ik), ncol)`` complex128 驻留视图。

**ADR-0053 数据流**：径向小表从 Python 经 staging push 下行，P 在 C++ 驻留侧就地算并
覆盖写 ``pwproj_p(ik)``；本模块不返回 P 数组本体（tool 层只回 ``buf://`` 句柄 + 元数据）。

**mapping 小元数据（25f-2，ADR-0055 D1）**：通道顺序的单一权威是
``AtomicRadialFlattenedMapping``；本模块持有 session 层的两件小元数据（不新建驻留 C++ 槽）：
``allocate_forces`` 记录的物种聚簇序（mapping 构建期 ``species_index`` 校验）与
``init_pwproj_tables`` 构建后存下的 mapping 本体（供 KB 置换表/应力行序消费）。
``allocate_pwproj`` 重建列布局即作废旧 mapping（禁消费到过期列序）。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from ._atomic_radial_mapping import AtomicRadialFlattenedMapping

#: session 实现对象上的私有元数据槽名（Python 小元数据；**不**新建驻留 C++ 槽，ADR-0053 D1）。
_FORCES_SPECIES_ATTR = "_forces_species_meta"
_MAPPING_ATTR = "_atomic_radial_mapping"


def record_species_meta(session: object, species_index: object, natom: int, nspecies: int) -> None:
    """记录 ``allocate_forces`` 的物种聚簇序（mapping 构建期 ``species_index`` 校验用）。

    空 ``species_index`` = 单袋惯例 ⇒ 全部原子归物种 0；非空须长 ``natom``。元数据是 int 小表，
    存于 session 实现对象（Python 侧），与 C++ 的 ``prepare_forces`` 状态同源。
    """
    index = np.asarray(species_index, dtype=np.int64).ravel()
    if index.size == 0:
        index = np.zeros(int(natom), dtype=np.int64)
    elif index.size != int(natom):
        raise ValueError(f"species_index 长度 {index.size} != natom {int(natom)}")
    owner = getattr(session, "_impl", session)
    setattr(owner, _FORCES_SPECIES_ATTR, (index.copy(), int(natom), int(nspecies)))


def species_meta(session: object) -> tuple[NDArray[np.int64], int, int]:
    """取 ``allocate_forces`` 记录的 ``(species_index, natom, nspecies)``；未记录抛 ``RuntimeError``。"""
    owner = getattr(session, "_impl", session)
    meta = getattr(owner, _FORCES_SPECIES_ATTR, None)
    if meta is None:
        raise RuntimeError(
            "mapping 构建需要 allocate_forces 的物种聚簇序（species_index）：请先调 allocate_forces"
        )
    return meta


def remember_mapping(session: object, mapping: AtomicRadialFlattenedMapping) -> None:
    """把 ``init_pwproj_tables`` 构建的 mapping 存到 session 层（通道序单一权威，ADR-0055 D1）。"""
    owner = getattr(session, "_impl", session)
    setattr(owner, _MAPPING_ATTR, mapping)


def session_mapping(session: object) -> AtomicRadialFlattenedMapping:
    """取 session 持有的 mapping；未构建抛 ``RuntimeError``（须先 ``init_pwproj_tables``）。"""
    owner = getattr(session, "_impl", session)
    mapping = getattr(owner, _MAPPING_ATTR, None)
    if mapping is None:
        raise RuntimeError(
            "session 未构建 AtomicRadialFlattenedMapping：请先调 init_pwproj_tables"
            "（mapping 是 pwproj 通道序权威）"
        )
    return mapping


def clear_mapping(session: object) -> None:
    """作废 session 持有的 mapping（``allocate_pwproj`` 重建列布局时）。"""
    owner = getattr(session, "_impl", session)
    setattr(owner, _MAPPING_ATTR, None)


class PwprojOps:
    """pwproj F 组的逐方法 1:1 委托（公开入口是 ``Session``，本类不独立实例化）。"""

    # ---- 备料 / 原语核 -------------------------------------------------------------
    def allocate_pwproj(
        self,
        natom: int,
        angular_by_species: object,
        radial_indices_by_species: object,
        radial_sizes: object,
    ) -> None:
        """分配 pwproj F 组（**纯内存，无数值**；C++ 侧方法名仍是 ``prepare_pwproj``）。

        逐物种径向 staging（``nchan_κ·nmesh_κ`` 的 ``r·f(r)`` 串联 + 网格/权重）、通道
        元数据 (l, ζ) 与逐 k 输出槽 ``pwproj_p(ik)``（``(ng_w(ik), ncol)`` complex128，
        ``ncol = Σ_κ ncol_κ``）。通道须按 (l, ζ) 升序，乱序/形状不符由绑定备料期拒绝
        （``ValueError``）。前置：``setup`` + ``allocate_kb`` + ``allocate_forces``
        （绑定守卫）；就绪位 ``pwproj_ready`` 置真。**只 threads 轨可用**。
        """
        self._pwproj_context().prepare_pwproj(
            natom, angular_by_species, radial_indices_by_species, radial_sizes
        )
        clear_mapping(self)

    def pwproj(self, ik: int) -> None:
        """逐物种 ⟨G+k|f⟩ 投影 → **覆盖写**驻留 ``pwproj_p(ik)``（独立原语，禁 fusion）。

        消费驻留 ``g_shifted(ik)``（G+k）、``positions()`` 与 pwproj staging；列块按物种
        升序相接，块内 (l, ζ) → m → atom。``G+k=0`` 的 l≥1 列精确 0。scratch 全来自
        F 组定尺缓冲，本层零分配、无通信。前置：``allocate_pwproj`` + 填好 staging
        + ``init_gplusk_ekin_kb`` + ``set_positions_charges``。
        """
        self._pwproj_context().pwproj(int(ik))

    # ---- 标量就绪位 / 形状 ---------------------------------------------------------
    @property
    def pwproj_ready(self) -> bool:
        """pwproj 组就绪位（``allocate_pwproj`` 已完成）。"""
        return bool(self._pwproj_context().pwproj_ready)

    @property
    def pwproj_natom(self) -> int:
        """``allocate_pwproj`` 登记的原子数（= ``allocate_forces`` 的原子数）。"""
        return int(self._pwproj_context().pwproj_natom)

    @property
    def pwproj_nspecies(self) -> int:
        """``allocate_pwproj`` 登记的逐物种通道族数（``kappa`` 取值域大小）。"""
        return int(self._pwproj_context().pwproj_nspecies)

    def pwproj_columns(self, kappa: int = 0) -> int:
        """物种 κ 的投影列块长 ``ncol_κ = (Σ_通道 (2l+1))·natom``。"""
        return int(self._pwproj_context().pwproj_columns(int(kappa)))

    @property
    def pwproj_column_total(self) -> int:
        """``pwproj_p(ik)`` 的列数 ``Σ_κ ncol_κ``；未备料时为 0。"""
        return int(self._pwproj_context().pwproj_column_total)

    # ---- 驻留视图（零拷贝；threads 轨专属 affordance）-----------------------------
    def pwproj_radial(self, kappa: int = 0) -> NDArray[np.float64]:
        """物种 κ 的 ``r·f(r)`` 通道表（长 ``nchan_κ·nmesh_κ``，每通道一张串联，可写）。"""
        return self._pwproj_context().pwproj_radial(int(kappa))

    def pwproj_angular_momenta(self, kappa: int = 0) -> NDArray[np.int32]:
        """物种 κ 的逐通道角量子数 l（int32 只读，长 ``nchan_κ``）。"""
        return self._pwproj_context().pwproj_angular_momenta(int(kappa))

    def pwproj_radial_indices(self, kappa: int = 0) -> NDArray[np.int32]:
        """物种 κ 的逐通道 ζ（同 l 内径向函数编号，int32 只读）。"""
        return self._pwproj_context().pwproj_radial_indices(int(kappa))

    def pwproj_grid_radius(self, kappa: int = 0) -> NDArray[np.float64]:
        """物种 κ 的径向网格 r（Bohr，长 ``nmesh_κ``，可写）。"""
        return self._pwproj_context().pwproj_grid_radius(int(kappa))

    def pwproj_grid_weights(self, kappa: int = 0) -> NDArray[np.float64]:
        """物种 κ 的径向求积权重（长 ``nmesh_κ``；rab 或重采样节点权重，可写）。"""
        return self._pwproj_context().pwproj_grid_weights(int(kappa))

    def pwproj_p(self, ik: int) -> NDArray[np.complex128]:
        """第 ik 个 k 的投影系数 P ``(ng_w(ik), ncol)`` complex128 驻留视图（行主序）。

        **只读口径**：由 :meth:`pwproj` 覆盖写；本访问器供数据平面 ``fetch``，
        不在 tool 层把 G 规模数组搬回 Python（ADR-0053 D1）。
        """
        return self._pwproj_context().pwproj_p(int(ik))

    # ---- push 写点（threads push = 零拷贝视图写，返回写入的视图）-------------------
    def push_pwproj_radial(self, kappa: int, values: NDArray[np.float64]) -> NDArray[np.float64]:
        """写 ``pwproj_radial(kappa)``（r·f 通道表串联），返回写入的视图。"""
        view = self.pwproj_radial(int(kappa))
        view[:] = values
        return view

    def push_pwproj_grid_radius(
        self, kappa: int, values: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """写 ``pwproj_grid_radius(kappa)``（径向网格 r），返回写入的视图。"""
        view = self.pwproj_grid_radius(int(kappa))
        view[:] = values
        return view

    def push_pwproj_grid_weights(
        self, kappa: int, values: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """写 ``pwproj_grid_weights(kappa)``（径向求积权重），返回写入的视图。"""
        view = self.pwproj_grid_weights(int(kappa))
        view[:] = values
        return view

    # ---- 内部 ---------------------------------------------------------------------
    def _pwproj_context(self) -> object:
        """取持有者的 CpuCalculationContext：facade → ``_impl`` → ``_context``。"""
        owner = getattr(self, "_impl", self)
        context = getattr(owner, "_context", None)
        if context is None:
            raise NotImplementedError("pwproj F 组本卡只在 threads 轨实现（ADR-0052 D7）")
        return context
