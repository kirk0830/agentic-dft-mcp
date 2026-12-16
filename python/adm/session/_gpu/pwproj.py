"""``GpuSession`` 的 pwproj F 组接口面 + 驻留算 P 适配器（25e-2b，ADR-0052 A3）。

**消费声明（机制 G）**：P 由既有 cupy 纯核 :func:`adm.scf.pwproj_gpu.calc_pwproj` 在 device 上
就地算出（输入 ``g_shifted``/positions 为 device 数组，零 G 规模 host↔device 搬运，ADR-0053 D1）；
列序只消费 Python :class:`adm.session._atomic_radial_mapping.AtomicRadialFlattenedMapping` 的
``pwproj_column_indices()``（禁第二套排序生成器，ADR-0055 D1）；F 组径向三场是 device 小表槽
（``pwproj_radial``/``pwproj_grid_radius``/``pwproj_grid_weights``，group ``pwproj``）。

**名面同形**：本 mixin 的 16 个公开方法与 threads 轨 ``PwprojOps`` 同名同参（``test_gpu_method_surface``
门）；``_GpuKbResident`` 是 ``_staging._init_kb_resident`` 的驻留对象（三接口
``prepare_kb_from_pwproj`` / ``kb_from_pwproj`` / ``push_kb_c_block`` 与 threads/MPI 同名直调），
**不是** GpuSession 的公开名（避免撑破 GPU 同形面钉）。

**槽语义**：生产驻留 P 写既有 ``kb_p(ik)`` 槽（KB 列序，hpsi 消费点零改动）；GPU 无独立
``pwproj_p`` G 规模槽，单物种（置换表覆盖全 pwproj 列块）时由 ``kb_p(ik)`` 逆列序纯索引还原
（沿 MPI 25e-1b 口径），多物种明确拒。``pwproj(ik)`` 独立原语按映射列序覆盖写 ``kb_p(ik)``。

**forces/stress 的 F 组小表源**（25e-2b D→F 切换）：``species_kb_inputs`` / ``species_kb_data``
给 ``hotops.forces`` 与 ``_gpu/stress.py`` 的保留 host 重算提供 F 组径向小表 + 由逐物种耦合块
``kb_c_block`` 按 mapping 元数据还原的 ``D_ij``（D 组径向槽三轨零装填）。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from adm.scf import pwproj_gpu

from .._pwproj import clear_mapping, session_mapping

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from .workspace import GpuWorkspace


def _host_array(workspace: GpuWorkspace, name: str, index: int | None) -> NDArray[np.generic]:
    """device 槽 → host numpy（显式 ``asnumpy``；小表口径，禁隐式转换）。"""
    return np.asarray(workspace.cupy.asnumpy(workspace.array(name, index)), dtype=np.float64)


def _mapping_channels(mapping: object, kappa: int) -> tuple[list[int], list[int]]:
    """mapping 元数据 → 物种 ``kappa`` 的通道 ``(l 表, ζ 表)``（l 升序 → 每 l nrdl 个 irdl）。"""
    momenta: list[int] = []
    radial_indices: list[int] = []
    for angular in mapping.angular_momenta_per_type[kappa]:
        nrdl = int(mapping.radial_counts_per_type[kappa][angular])
        momenta.extend([int(angular)] * nrdl)
        radial_indices.extend(range(nrdl))
    return momenta, radial_indices


def channel_count(mapping: object, kappa: int) -> int:
    """物种 ``kappa`` 的通道数 ``Σ_l nrdl``（mapping 元数据，禁 D 槽反推）。"""
    return int(sum(int(count) for count in mapping.radial_counts_per_type[kappa].values()))


def species_kb_rank(mapping: object, kappa: int) -> int:
    """物种 ``kappa`` 的 KB 列秩（mapping 列块偏移差；禁 D 槽/隐式 walk 反推）。"""
    offsets = mapping.type_column_offsets
    if not 0 <= int(kappa) < len(offsets) - 1:
        raise ValueError(f"物种 {int(kappa)} 越界（mapping ntyp = {len(offsets) - 1}）")
    return int(offsets[int(kappa) + 1]) - int(offsets[int(kappa)])


def reconstruct_dij(
    workspace: GpuWorkspace, mapping: object, kappa: int
) -> NDArray[np.float64]:
    """由逐物种耦合块 ``kb_c_block(kappa)`` + mapping 元数据还原 ``D_ij``（F 组同源）。

    块内每个 ``(l, m, atom)`` 的 ζ×ζ 子块是 ``D_ij`` 同 l 连续段（``_kb_coupling_blocks`` 布局），
    取该 l 段首块即得 ``D_ij`` 的该 l 子块（纯 copy，零数值）。
    """
    slot = int(kappa)
    moments, _ = _mapping_channels(mapping, slot)
    block = _host_array(workspace, "kb_c_block", slot)
    rank = species_kb_rank(mapping, slot)
    if block.size != rank * rank:
        raise ValueError(
            f"物种 {slot} 的 kb_c_block 长度 {block.size} != rank_κ² ({rank * rank})"
        )
    coupling = block.reshape(rank, rank)
    dij = np.zeros((len(moments), len(moments)), dtype=np.float64)
    atoms = int(mapping.atoms_per_type[slot])
    cursor = 0
    projector = 0
    for angular in mapping.angular_momenta_per_type[slot]:
        nrdl = int(mapping.radial_counts_per_type[slot][angular])
        dij[projector : projector + nrdl, projector : projector + nrdl] = coupling[
            cursor : cursor + nrdl, cursor : cursor + nrdl
        ]
        cursor += (2 * int(angular) + 1) * atoms * nrdl
        projector += nrdl
    if cursor != rank or projector != len(moments):
        raise ValueError(f"物种 {slot} 耦合块秩 {cursor}/{projector} 与 mapping 不符")
    return dij


def species_kb_inputs(
    workspace: GpuWorkspace,
    mapping: object,
    kappa: int,
    angular: NDArray[np.integer],
) -> tuple[list[dict], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """物种 ``kappa`` 的 hosts 小表 ``(betas, dij, radius, weights)``（F 组小表源，禁 D 槽）。

    ``betas`` 按调用方 ``angular``（逐投影子 l）切片 ``pwproj_radial``（F 组通道表）；``dij`` 由
    ``kb_c_block`` + mapping 元数据还原；``radius``/``weights`` 取 ``pwproj_grid_*``。
    """
    slot = int(kappa)
    moments = [int(value) for value in np.asarray(angular).reshape(-1)]
    expected = len(workspace.pwproj_angular_by_species[slot])
    if len(moments) != expected:
        raise ValueError(
            f"物种 {slot} 的角动量表长 {len(moments)} != F 组通道数 {expected}"
        )
    size = int(workspace.pwproj_radial_sizes[slot])
    flat = _host_array(workspace, "pwproj_radial", slot)
    if flat.size != len(moments) * size:
        raise ValueError(
            f"物种 {slot} 的 pwproj_radial 长度 {flat.size} != nchan·nmesh ({len(moments) * size})"
        )
    betas = [
        {"radial": flat[slot_index * size : (slot_index + 1) * size],
         "angular_momentum": moments[slot_index]}
        for slot_index in range(len(moments))
    ]
    return (
        betas,
        reconstruct_dij(workspace, mapping, slot),
        _host_array(workspace, "pwproj_grid_radius", slot),
        _host_array(workspace, "pwproj_grid_weights", slot),
    )


def species_kb_data(
    workspace: GpuWorkspace,
    mapping: object,
    angular: NDArray[np.integer],
    kappa: int,
    positions: NDArray[np.float64],
) -> tuple:
    """``_gpu/stress.py::_kb_data`` 的 F 组同源形态：``(betas, coupling, positions, r, w, l)``。"""
    betas, coupling, radius, weights = species_kb_inputs(workspace, mapping, kappa, angular)
    return (
        betas,
        coupling,
        positions.reshape(-1, 3),
        radius,
        weights,
        [int(value) for value in np.asarray(angular).reshape(-1)],
    )


def _write_kb_projection(
    owner: object,
    ik: int,
    column_indices: NDArray[np.integer],
    radials: dict[int, NDArray[np.float64]] | None = None,
) -> None:
    """算 device ``P`` 并覆盖写驻留 ``kb_p(ik)``（KB 列序，形状须与槽一致）。"""
    workspace = owner._open_workspace()
    key = owner._check_ik(ik, "kb_from_pwproj")
    workspace.require("setup", "kb", "forces", "pwproj")
    projection = _compute_projection_at(workspace, key, column_indices, radials)
    target = workspace.array("kb_p", key)
    if tuple(projection.shape) != tuple(target.shape):
        raise ValueError(
            f"device P 形状 {tuple(projection.shape)} 与 kb_p({key}) 槽 {tuple(target.shape)} 不符"
        )
    target[...] = projection
    owner._refresh("kb_p", key)


def _compute_projection_at(
    workspace: GpuWorkspace,
    key: int,
    column_indices: NDArray[np.integer],
    radials: dict[int, NDArray[np.float64]] | None,
) -> object:
    """device 算 KB 列序 ``P``：逐物种 ``calc_pwproj`` 块 → 拼接 → 按 mapping 列序 gather。"""
    cupy = workspace.cupy
    indices = np.asarray(column_indices, dtype=np.int64).reshape(-1)
    total = int(workspace.pwproj_column_total)
    if indices.size != int(workspace.kb_rank):
        raise ValueError(f"列序置换表长 {indices.size} != kb_rank {int(workspace.kb_rank)}")
    if indices.size and (indices.min() < 0 or indices.max() >= total):
        raise ValueError(f"列序置换表越界 [0, {total})：最大值 {indices.max()}")
    gk_cart = workspace.array("g_shifted", int(key))
    positions = workspace.array("positions")
    species_count = int(workspace.pwproj_nspecies)
    blocks = []
    for kappa in range(species_count):
        levels = workspace.pwproj_angular_by_species[kappa]
        zetas = workspace.pwproj_radial_indices_by_species[kappa]
        flat = (
            radials[kappa]
            if radials is not None
            else _host_array(workspace, "pwproj_radial", kappa)
        )
        size = int(workspace.pwproj_radial_sizes[kappa])
        if flat.size != levels.size * size:
            raise ValueError(
                f"物种 {kappa} 的 pwproj_radial 长度 {flat.size} != nchan·nmesh "
                f"({levels.size * size})"
            )
        channels = [
            {"radial": flat[c * size : (c + 1) * size],
             "angular_momentum": int(levels[c]), "zeta_index": int(zetas[c])}
            for c in range(levels.size)
        ]
        radius = workspace.array("pwproj_grid_radius", kappa)
        weights = workspace.array("pwproj_grid_weights", kappa)
        if species_count == 1:
            return pwproj_gpu.calc_pwproj(
                channels, positions, gk_cart, radius, weights, column_indices=indices
            )
        blocks.append(pwproj_gpu.calc_pwproj(channels, positions, gk_cart, radius, weights))
    projection = (
        cupy.hstack(blocks) if blocks else cupy.zeros((gk_cart.shape[0], 0), cupy.complex128)
    )
    return projection[:, cupy.asarray(indices.astype(np.int64, copy=False))]


class GpuPwprojOps:
    """pwproj F 组公开面 mixin（签名逐项同 threads ``PwprojOps``；运行期依赖由 GpuSession 提供）。"""

    if TYPE_CHECKING:  # pragma: no cover - 仅类型检查
        def _open_workspace(self): ...
        def _snapshot(self, name: str, index: int | None = None): ...
        def _store(self, name: str, index: int | None, values): ...
        def _check_ik(self, ik: int, what: str) -> int: ...
        def _refresh(self, name: str, index: int | None = None) -> None: ...

        @property
        def kb_rank(self) -> int: ...

    def allocate_pwproj(
        self,
        natom: int,
        angular_by_species: object,
        radial_indices_by_species: object,
        radial_sizes: object,
    ) -> None:
        """分配 pwproj F 组（纯内存；GPU 走 workspace 三场 device 槽 + 通道/列元数据）。"""
        workspace = self._open_workspace()
        workspace.allocate_pwproj(
            int(natom), angular_by_species, radial_indices_by_species, radial_sizes
        )
        self._live.clear()
        clear_mapping(self)

    def pwproj(self, ik: int) -> None:
        """逐物种 ⟨G+k|f⟩ 投影 → **覆盖写**驻留 ``kb_p(ik)``（GPU 无独立 ``pwproj_p`` 槽）。

        列序消费 ``session_mapping(self)`` 的 ``pwproj_column_indices()``；单物种时 ``pwproj_p(ik)``
        由 ``kb_p(ik)`` 逆列序还原（同 MPI 25e-1b 口径）。
        """
        workspace = self._open_workspace()
        workspace.require("setup", "kb", "forces", "pwproj")
        mapping = session_mapping(self)
        indices = mapping.pwproj_column_indices()
        _write_kb_projection(self, int(ik), indices)

    @property
    def pwproj_ready(self) -> bool:
        """pwproj 组就绪位（``allocate_pwproj`` 已完成）。"""
        workspace = self._workspace
        return workspace is not None and workspace.ready("pwproj")

    @property
    def pwproj_natom(self) -> int:
        """``allocate_pwproj`` 登记的原子数（= ``allocate_forces`` 的原子数）。"""
        workspace = self._workspace
        return 0 if workspace is None else int(workspace.pwproj_natom)

    @property
    def pwproj_nspecies(self) -> int:
        """``allocate_pwproj`` 登记的逐物种通道族数（``kappa`` 取值域大小）。"""
        workspace = self._workspace
        return 0 if workspace is None else int(workspace.pwproj_nspecies)

    def _pwproj_species(self, kappa: int, what: str) -> tuple[GpuWorkspace, int]:
        workspace = self._open_workspace()
        slot = int(kappa)
        if not workspace.ready("pwproj") or not 0 <= slot < workspace.pwproj_nspecies:
            raise ValueError(
                f"{what} 的物种序号 {slot} 越界（pwproj_nspecies = "
                f"{0 if not workspace.ready('pwproj') else workspace.pwproj_nspecies}；"
                "须先 allocate_pwproj 且 kappa 在域内）"
            )
        return workspace, slot

    def pwproj_columns(self, kappa: int = 0) -> int:
        """物种 κ 的投影列块长 ``ncol_κ = (Σ_通道 (2l+1))·natom``。"""
        workspace, slot = self._pwproj_species(kappa, "pwproj_columns")
        return int(workspace.pwproj_columns_by_species[slot])

    @property
    def pwproj_column_total(self) -> int:
        """``pwproj_p(ik)`` 的列数 ``Σ_κ ncol_κ``；未备料时为 0。"""
        workspace = self._workspace
        return 0 if workspace is None else int(workspace.pwproj_column_total)

    def pwproj_radial(self, kappa: int = 0) -> NDArray[np.float64]:
        """物种 κ 的 ``r·f(r)`` 通道表（长 ``nchan_κ·nmesh_κ``，每通道一张串联）。"""
        return self._snapshot("pwproj_radial", int(kappa))

    def pwproj_angular_momenta(self, kappa: int = 0) -> NDArray[np.int32]:
        """物种 κ 的逐通道角量子数 l（int32 只读副本，长 ``nchan_κ``；mapping 元数据派生）。"""
        workspace, slot = self._pwproj_species(kappa, "pwproj_angular_momenta")
        array = workspace.pwproj_angular_by_species[slot].copy()
        array.setflags(write=False)
        return array

    def pwproj_radial_indices(self, kappa: int = 0) -> NDArray[np.int32]:
        """物种 κ 的逐通道 ζ（int32 只读副本，长 ``nchan_κ``；mapping 元数据派生）。"""
        workspace, slot = self._pwproj_species(kappa, "pwproj_radial_indices")
        array = workspace.pwproj_radial_indices_by_species[slot].copy()
        array.setflags(write=False)
        return array

    def pwproj_grid_radius(self, kappa: int = 0) -> NDArray[np.float64]:
        """物种 κ 的径向网格 r（Bohr，长 ``nmesh_κ``）。"""
        return self._snapshot("pwproj_grid_radius", int(kappa))

    def pwproj_grid_weights(self, kappa: int = 0) -> NDArray[np.float64]:
        """物种 κ 的径向求积权重（长 ``nmesh_κ``；rab 或重采样节点权重）。"""
        return self._snapshot("pwproj_grid_weights", int(kappa))

    def pwproj_p(self, ik: int) -> NDArray[np.complex128]:
        """第 ik 个 k 的投影系数 P ``(ng_w(ik), Σ_κ ncol_κ)`` complex128（只读快照）。

        GPU 轨无独立 ``pwproj_p`` G 规模槽；置换表覆盖全 pwproj 列块（单物种体系）时由
        ``kb_p(ik)`` 逆列序纯索引还原（零数值）；多物种列块含非本物种原子列 ⇒ 明确拒并指路
        ``kb_p(ik)`` / threads 轨（沿 MPI 25e-1b 口径）。
        """
        mapping = session_mapping(self)
        columns = np.asarray(mapping.pwproj_column_indices(), dtype=np.int64)
        total = int(mapping.pwproj_column_total)
        rank = int(self.kb_rank)
        if total != rank or columns.size != rank or np.unique(columns).size != rank:
            raise NotImplementedError(
                "GPU 轨 pwproj_p 读视图只能由 kb_p(ik) 逆列序还原（须置换表覆盖全 pwproj 列块）："
                f"本体系 pwproj_column_total={total} / kb_rank={rank}。多物种 pwproj 列块含"
                "非本物种原子列，GPU 无该 G 规模槽；请消费 kb_p(ik) 或使用 threads 轨读 pwproj_p"
            )
        kb = self._snapshot("kb_p", self._check_ik(ik, "pwproj_p"))
        if kb.ndim != 2 or kb.shape[1] != rank:
            raise ValueError(f"kb_p({int(ik)}) 形状 {kb.shape} 与 kb_rank={rank} 不符")
        projection = np.empty((kb.shape[0], total), dtype=np.complex128)
        projection[:, columns] = kb
        return projection

    def push_pwproj_radial(self, kappa: int, values: NDArray[np.float64]) -> NDArray[np.float64]:
        """写 ``pwproj_radial(kappa)``（r·f 通道表串联），返回写入数组。"""
        return self._store("pwproj_radial", int(kappa), values)

    def push_pwproj_grid_radius(
        self, kappa: int, values: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """写 ``pwproj_grid_radius(kappa)``（径向网格 r），返回写入数组。"""
        return self._store("pwproj_grid_radius", int(kappa), values)

    def push_pwproj_grid_weights(
        self, kappa: int, values: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """写 ``pwproj_grid_weights(kappa)``（径向求积权重），返回写入数组。"""
        return self._store("pwproj_grid_weights", int(kappa), values)


class _GpuKbResident:
    """GPU 驻留算 P 对象（``_staging._init_kb_resident`` 的三接口，内部对象）。

    生命周期随一次 ``init_gplusk_ekin_kb`` 调用：``prepare_kb_from_pwproj`` 校验置换表并缓存
    F 组径向小表的 host 副本（小表一次性 D2H）；``kb_from_pwproj(ik)`` 逐 k 调
    ``pwproj_gpu.calc_pwproj`` 覆盖写 ``kb_p(ik)``；``push_kb_c_block`` 逐物种推 Dij 块。
    """

    def __init__(self, owner: object) -> None:
        self._owner = owner
        self._columns: NDArray[np.int64] | None = None
        self._radials: dict[int, NDArray[np.float64]] | None = None

    def prepare_kb_from_pwproj(self, columns: object) -> None:
        """固定 KB 列序置换表（mapping ``pwproj_column_indices()`` 小表）并缓存小表 host 副本。"""
        workspace = self._owner._open_workspace()
        workspace.require("setup", "kb", "forces", "pwproj")
        indices = np.asarray(columns)
        if indices.ndim != 1:
            raise ValueError(f"column_indices 须为一维，收到形状 {indices.shape}")
        if indices.size and not np.issubdtype(indices.dtype, np.integer):
            raise ValueError(f"column_indices dtype 须为整数，收到 {indices.dtype}")
        array = np.ascontiguousarray(indices, dtype=np.int64).reshape(-1)
        total = int(workspace.pwproj_column_total)
        if array.size != int(workspace.kb_rank):
            raise ValueError(f"列序置换表长 {array.size} != kb_rank {int(workspace.kb_rank)}")
        if array.size and (array.min() < 0 or array.max() >= total):
            raise ValueError(f"列序置换表取值须在 [0, {total})，收到 [{array.min()}, {array.max()}]")
        self._columns = array
        self._radials = {
            kappa: _host_array(workspace, "pwproj_radial", kappa)
            for kappa in range(int(workspace.pwproj_nspecies))
        }

    def kb_from_pwproj(self, ik: int) -> None:
        """device 算 P（KB 列序）并覆盖写 ``kb_p(ik)``（零 G 规模 host↔device 搬运）。"""
        if self._columns is None:
            raise RuntimeError("kb_from_pwproj 须先 prepare_kb_from_pwproj（列序置换表未备）")
        _write_kb_projection(self._owner, int(ik), self._columns, self._radials)

    def push_kb_c_block(self, kappa: int, values: NDArray[np.float64]) -> None:
        """逐物种 Dij 块写 ``kb_c_block(kappa)``（``rank_κ²`` 行主序，小表下行）。"""
        workspace = self._owner._open_workspace()
        workspace.push_kb_c_block(int(kappa), values)
        self._owner._refresh("kb_c_block", int(kappa))
