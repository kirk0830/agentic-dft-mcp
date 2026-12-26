"""pwproj F 组（wave-14/25c-2）的 backend-agnostic 访问面 —— facade 与 threads 后端共用的 mixin。

**为什么单独成文件**：:mod:`adm.session._threads` 已贴着 ADR-0028 的 500 行代码硬门，
`_facade.py` 也只剩极小余量；逐方法复制一遍访问器会把两处都顶破门。本 mixin 只做
1:1 委托（无数值、无编排），由 :class:`adm.session.Session` 与
:class:`adm.session._threads.ThreadsSession` 同时继承，公开面仍只有 ``Session``。

**消费声明（机制 G）**：threads 轨消费 25c-1 已导出的 ``CpuCalculationContext`` F 组绑定
（``prepare_pwproj`` / staging 视图 / ``pwproj(ik)`` / ``pwproj_p(ik)``），零重实现；
MPI 轨（25e-1b）消费 25e-1a 的 RPC op 面（``OP_PREPARE_PWPROJ`` / ``OP_PREPARE_KB_PWPROJ``
/ ``OP_KB_FROM_PWPROJ`` 与三张 f64 场），由 :class:`adm.session._mpi.session.MpiSession`
同名实装；本 mixin 只做 1:1 委托。GPU 轨（25e-2b）经 ``_pwproj_rpc()`` 委托 ``GpuSession`` 同名实装。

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
_FORCES_PRESENCE_ATTR = "_forces_presence_mask"
_MAPPING_ATTR = "_atomic_radial_mapping"


def record_species_meta(
    session: object,
    species_index: object,
    natom: int,
    nspecies: int,
    presence: object = None,
) -> None:
    """记录 ``allocate_forces`` 的物种聚簇序（mapping 构建期 ``species_index`` 校验用）。

    空 ``species_index`` = 单袋惯例 ⇒ 全部原子归物种 0；非空须长 ``natom``。元数据是 int 小表，
    存于 session 实现对象（Python 侧），与 C++ 的 ``prepare_forces`` 状态同源。

    ``presence``（可选，``(nspecies,)`` uint8，1 = 该物种有 NLCC 芯）：同时记一份 O(nspecies)
    小元数据，供 box 应力守卫零字段读取判"有无芯"（不触发 MPI 大场 fetch / GPU D2H）。
    """
    index = np.asarray(species_index, dtype=np.int64).ravel()
    if index.size == 0:
        index = np.zeros(int(natom), dtype=np.int64)
    elif index.size != int(natom):
        raise ValueError(f"species_index 长度 {index.size} != natom {int(natom)}")
    owner = getattr(session, "_impl", session)
    setattr(owner, _FORCES_SPECIES_ATTR, (index.copy(), int(natom), int(nspecies)))
    if presence is not None:
        mask = np.asarray(presence, dtype=np.uint8).reshape(-1)
        setattr(owner, _FORCES_PRESENCE_ATTR, mask.copy())


def forces_presence(session: object) -> NDArray[np.uint8] | None:
    """取 ``allocate_forces`` 记录的 ``presence`` 掩码；未记录返回 ``None``（不猜）。"""
    owner = getattr(session, "_impl", session)
    mask = getattr(owner, _FORCES_PRESENCE_ATTR, None)
    return None if mask is None else np.asarray(mask, dtype=np.uint8).reshape(-1)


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


def find_mapping(session: object) -> AtomicRadialFlattenedMapping | None:
    """取 session 持有的 mapping；未构建返回 ``None``（发现侧用，不抛错）。"""
    owner = getattr(session, "_impl", session)
    return getattr(owner, _MAPPING_ATTR, None)


def session_mapping(session: object) -> AtomicRadialFlattenedMapping:
    """取 session 持有的 mapping；未构建抛 ``RuntimeError``（须先 ``init_pwproj_tables``）。"""
    mapping = find_mapping(session)
    if mapping is None:
        raise RuntimeError(
            "session 未构建 AtomicRadialFlattenedMapping：请先调 init_pwproj_tables"
            "（mapping 是 pwproj 通道序权威）"
        )
    return mapping


def pwproj_p_covered_columns(
    mapping: object | None, kb_rank: int
) -> NDArray[np.int64] | None:
    """pwproj 列序置换覆盖全 pwproj 列块时返回置换表列号；未建立/未覆盖返回 ``None``。

    覆盖判据（MPI/GPU 读视图与 MCP 发现/响应共用）：``pwproj_column_total == kb_rank``、
    置换表长度 == ``kb_rank``、列号无重复（全局单射覆盖全列块）。mapping 缺省视为未覆盖。
    """
    if mapping is None:
        return None
    columns = np.asarray(mapping.pwproj_column_indices(), dtype=np.int64)  # type: ignore[attr-defined]
    total = int(mapping.pwproj_column_total)  # type: ignore[attr-defined]
    rank = int(kb_rank)
    if total != rank or columns.size != rank or np.unique(columns).size != rank:
        return None
    return columns


def pwproj_p_readable(session: object) -> bool:
    """只读探测：mapping 已建立且置换表覆盖全 pwproj 列块（未建 mapping ⇒ ``False``，不抛错）。"""
    mapping = find_mapping(session)
    if mapping is None:
        return False
    return pwproj_p_covered_columns(mapping, int(getattr(session, "kb_rank", 0))) is not None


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
        （绑定守卫）；就绪位 ``pwproj_ready`` 置真。threads 轨调驻留 context，MPI 轨走
        ``OP_PREPARE_PWPROJ``（(l, ζ) 元数据首次上 wire，同形契约）。
        """
        rpc = self._pwproj_rpc()
        if rpc is not None:
            rpc.allocate_pwproj(natom, angular_by_species, radial_indices_by_species, radial_sizes)
        else:
            self._pwproj_context().prepare_pwproj(
                natom, angular_by_species, radial_indices_by_species, radial_sizes
            )
        clear_mapping(self)

    def pwproj(self, ik: int) -> None:
        """逐物种 ⟨G+k|f⟩ 投影 → **覆盖写**驻留投影系数槽（独立原语，禁 fusion）。

        threads 轨覆盖写 ``pwproj_p(ik)``；GPU 轨复用 ``GpuPwprojOps.pwproj`` 覆盖写
        ``kb_p(ik)``（KB 列序；单物种置换表覆盖全列块时由 ``pwproj_p`` 逆列序还原，多物种
        读全视图仍拒）；MPI 轨无独立 ``pwproj`` wire op（驻留 P 由 :meth:`kb_from_pwproj`
        的 ``OP_KB_FROM_PWPROJ`` 产出），调用即 ``NotImplementedError`` 并指路。

        threads 数值路径消费驻留 ``g_shifted(ik)``（G+k）、``positions()`` 与 pwproj
        staging；其 ``pwproj_p`` 列块按物种升序相接，块内 (l, ζ) → m → atom，
        ``G+k=0`` 的 l≥1 列精确 0；scratch 全来自 F 组定尺缓冲，零分配、无通信。
        上述全 P 列序与零分配约束仅指 threads 数值路径，不代表 GPU 写 ``kb_p`` 的 KB 列序
        或其暂存实现。前置：``allocate_pwproj`` + 填好 staging + ``init_gplusk_ekin_kb``
        + ``set_positions_charges``。
        """
        rpc = self._pwproj_rpc()
        if rpc is not None:
            if str(getattr(rpc, "backend", "")) == "gpu":
                rpc.pwproj(int(ik))
                return
            raise NotImplementedError(
                "MPI 轨无独立 pwproj(ik) wire op：驻留算 P 由 init_gplusk_ekin_kb 的驻留路"
                "（init_pwproj_tables → prepare_kb_from_pwproj → kb_from_pwproj）完成"
            )
        self._pwproj_context().pwproj(int(ik))

    # ---- 标量就绪位 / 形状 ---------------------------------------------------------
    @property
    def pwproj_ready(self) -> bool:
        """pwproj 组就绪位（``allocate_pwproj`` 已完成）。"""
        rpc = self._pwproj_rpc()
        if rpc is not None:
            return bool(rpc.pwproj_ready)
        return bool(self._pwproj_context().pwproj_ready)

    @property
    def pwproj_natom(self) -> int:
        """``allocate_pwproj`` 登记的原子数（= ``allocate_forces`` 的原子数）。"""
        rpc = self._pwproj_rpc()
        if rpc is not None:
            return int(rpc.pwproj_natom)
        return int(self._pwproj_context().pwproj_natom)

    @property
    def pwproj_nspecies(self) -> int:
        """``allocate_pwproj`` 登记的逐物种通道族数（``kappa`` 取值域大小）。"""
        rpc = self._pwproj_rpc()
        if rpc is not None:
            return int(rpc.pwproj_nspecies)
        return int(self._pwproj_context().pwproj_nspecies)

    def pwproj_columns(self, kappa: int = 0) -> int:
        """物种 κ 的投影列块长 ``ncol_κ = (Σ_通道 (2l+1))·natom``。"""
        rpc = self._pwproj_rpc()
        if rpc is not None:
            return int(rpc.pwproj_columns(int(kappa)))
        return int(self._pwproj_context().pwproj_columns(int(kappa)))

    @property
    def pwproj_column_total(self) -> int:
        """``pwproj_p(ik)`` 的列数 ``Σ_κ ncol_κ``；未备料时为 0。"""
        rpc = self._pwproj_rpc()
        if rpc is not None:
            return int(rpc.pwproj_column_total)
        return int(self._pwproj_context().pwproj_column_total)

    # ---- 驻留视图（threads 零拷贝视图；MPI 经数据平面归并快照）---------------------
    def pwproj_radial(self, kappa: int = 0) -> NDArray[np.float64]:
        """物种 κ 的 ``r·f(r)`` 通道表（长 ``nchan_κ·nmesh_κ``，每通道一张串联；只读视图）。"""
        rpc = self._pwproj_rpc()
        if rpc is not None:
            return rpc.pwproj_radial(int(kappa))
        return self._pwproj_context().pwproj_radial(int(kappa))

    def pwproj_angular_momenta(self, kappa: int = 0) -> NDArray[np.int32]:
        """物种 κ 的逐通道角量子数 l（int32 只读，长 ``nchan_κ``；MPI 客户端入参缓存供值）。"""
        rpc = self._pwproj_rpc()
        if rpc is not None:
            return rpc.pwproj_angular_momenta(int(kappa))
        return self._pwproj_context().pwproj_angular_momenta(int(kappa))

    def pwproj_radial_indices(self, kappa: int = 0) -> NDArray[np.int32]:
        """物种 κ 的逐通道 ζ（同 l 内径向函数编号，int32 只读；MPI 客户端入参缓存供值）。"""
        rpc = self._pwproj_rpc()
        if rpc is not None:
            return rpc.pwproj_radial_indices(int(kappa))
        return self._pwproj_context().pwproj_radial_indices(int(kappa))

    def pwproj_grid_radius(self, kappa: int = 0) -> NDArray[np.float64]:
        """物种 κ 的径向网格 r（Bohr，长 ``nmesh_κ``；只读视图）。"""
        rpc = self._pwproj_rpc()
        if rpc is not None:
            return rpc.pwproj_grid_radius(int(kappa))
        return self._pwproj_context().pwproj_grid_radius(int(kappa))

    def pwproj_grid_weights(self, kappa: int = 0) -> NDArray[np.float64]:
        """物种 κ 的径向求积权重（长 ``nmesh_κ``；rab 或重采样节点权重；只读视图）。"""
        rpc = self._pwproj_rpc()
        if rpc is not None:
            return rpc.pwproj_grid_weights(int(kappa))
        return self._pwproj_context().pwproj_grid_weights(int(kappa))

    def pwproj_p(self, ik: int) -> NDArray[np.complex128]:
        """第 ik 个 k 的投影系数 P ``(ng_w(ik), ncol)`` complex128 驻留视图（行主序）。

        **只读口径**：由 :meth:`pwproj` 覆盖写；本访问器供数据平面 ``fetch``，
        不在 tool 层把 G 规模数组搬回 Python（ADR-0053 D1）。MPI/GPU 轨由 ``kb_p`` 逆列序
        纯索引还原（共用覆盖判据 :func:`pwproj_p_covered_columns`：置换表覆盖全 pwproj 列块
        时可读，未建映射/多物种非覆盖明确拒）。
        """
        rpc = self._pwproj_rpc()
        if rpc is not None:
            return rpc.pwproj_p(int(ik))
        return self._pwproj_context().pwproj_p(int(ik))

    # ---- push 写点（threads push = 内部写句柄零拷贝写、返回只读视图；MPI = 逆置换 + PUSH_FIELD）----
    def push_pwproj_radial(self, kappa: int, values: NDArray[np.float64]) -> NDArray[np.float64]:
        """写 ``pwproj_radial(kappa)``（r·f 通道表串联），返回只读视图/数组。"""
        rpc = self._pwproj_rpc()
        if rpc is not None:
            return rpc.push_pwproj_radial(int(kappa), values)
        view = self._pwproj_context().pwproj_radial(int(kappa), writeable=True)
        view[:] = values
        view.setflags(write=False)
        return view

    def push_pwproj_grid_radius(
        self, kappa: int, values: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """写 ``pwproj_grid_radius(kappa)``（径向网格 r），返回只读视图/数组。"""
        rpc = self._pwproj_rpc()
        if rpc is not None:
            return rpc.push_pwproj_grid_radius(int(kappa), values)
        view = self._pwproj_context().pwproj_grid_radius(int(kappa), writeable=True)
        view[:] = values
        view.setflags(write=False)
        return view

    def push_pwproj_grid_weights(
        self, kappa: int, values: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """写 ``pwproj_grid_weights(kappa)``（径向求积权重），返回只读视图/数组。"""
        rpc = self._pwproj_rpc()
        if rpc is not None:
            return rpc.push_pwproj_grid_weights(int(kappa), values)
        view = self._pwproj_context().pwproj_grid_weights(int(kappa), writeable=True)
        view[:] = values
        view.setflags(write=False)
        return view

    # ---- 内部 ---------------------------------------------------------------------
    def _pwproj_rpc(self) -> object | None:
        """MPI/GPU 实现对象（facade → ``_impl``，无 ``_context`` 且有 pwproj RPC 面）。"""
        owner = getattr(self, "_impl", None)
        if owner is None or getattr(owner, "_context", None) is not None:
            return None
        if callable(getattr(owner, "allocate_pwproj", None)):
            return owner
        return None

    def _pwproj_context(self) -> object:
        """取持有者的 CpuCalculationContext：facade → ``_impl`` → ``_context``。"""
        owner = getattr(self, "_impl", self)
        context = getattr(owner, "_context", None)
        if context is None:
            raise NotImplementedError(
                "pwproj F 组在 threads / mpi / gpu 三轨可用（GPU 经 _pwproj_rpc 委托 GpuSession）"
            )
        return context
