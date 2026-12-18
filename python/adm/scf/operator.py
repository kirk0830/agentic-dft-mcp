"""统一算符抽象（wave-18/E1，ADR-0059）。

把单粒子哈密顿量里的算符统一成 ``Operator.apply(psi, boxes, session) -> H|ψ>`` 接口，本模块落
三个具体类（**纯加法**，既有 hpsi 函数一律不动）：

- :class:`Operator`：抽象基类，唯一抽象方法是 :meth:`Operator.apply`（不能直接实例化）。
- :class:`KineticOperator`：``T = −½∇²``，G 空间对角 ``T(G) = ½|G|²``（逐 G 相乘，无 FFT）。
- :class:`LocalOperator`：``V(r)`` 对角于实空间的局域算符。

  - ``is_localized=True``（默认）→ **小盒实空间路径**：把 ``v_r`` 采样到各小盒格点，经
    :func:`adm.scf.atom_box.atom_box_apply` 的 ``l_channels = [0]`` 局域乘路径得到全网格实空间
    场 ``V(r)·ψ(r)``（盒外为 0），再 :func:`adm.scf.planewave.fft_grid_to_g` 回 G 取球内分量；
  - ``is_localized=False`` → **倒空间路径**：``V(G) = fft_grid_to_g(v_r)``，交给
    :func:`adm.scf.hamiltonian.hpsi_potential`（倒空间 FFT 实空间乘，即
    ``V(G_i − G_j)·ψ_j`` 的循环卷积）。
- :class:`NonlocalOperator`：``Σ_i |proj_i> D_ij <proj_j|`` 可分离算符。

  - **实空间投影子**（每个 ``(npt,)`` 实数、支撑落在 ``boxes`` 内）→ **小盒投影路径**：
    :func:`adm.scf.atom_box.atom_box_apply` 的 ``l > 0`` 投影路径给出逐盒
    ``⟨proj_i|ψ⟩ = Σ_r proj_i(r)·ψ(r)·ΔV``（``ΔV`` 取 ``box.quadrature_weights``）→ 按盒求和
    归一成 ``nproj`` 列 → 乘 ``D_ij``（``x_i = Σ_j D_ij·⟨proj_j|ψ⟩``）→ 逐盒实空间反投影
    ``result(r) = Σ_i proj_i(r)·x_i`` → FFT 回 G 取球内。
  - **G 空间投影子**（每个 ``(ng,)``）→ 直接交给 :func:`adm.scf.hamiltonian.hpsi_kb`
    （``(1/Ω)·P·(C·(P†ψ))``；ADR-0059「hpsi_kb 保留为 NonlocalOperator 的实现」）。
- **范围分离复用 D1**：:meth:`LocalOperator.from_range_separated` 用
  :func:`adm.scf.range_separation.hpsi_vloc_range_separated`（短程走小盒、长程走倒空间）。

**与卡片字面的两处口径差异（依据：验收硬门，与 D1/D2 既有裁决同口径）**：

1. 卡片 ``LocalOperator._apply_reciprocal`` 步骤 2 写的是 ``V(G) * ψ(G)`` 逐元素乘，但那是
   G 空间**对角**截断（静默丢掉 ``G_i ≠ G_j`` 的势矩阵元），无法满足卡面验收「与既有
   ``hpsi_potential`` 数值等价（容差 1e-10）」。本模块改走 ``hpsi_potential``（倒空间 FFT
   实空间乘），与 ADR-0059「hpsi_potential：保留为 LocalOperator 的 C++ 实现」一致。
2. 小盒路径的适用边界（物理前提，非实现细节）：局域势 / 实空间投影子的支撑须落在 ``boxes``
   的并集内（盒外的非零部分小盒路径看不到——这正是 ``is_localized`` 的语义）；实空间投影子
   须为实数值（``atom_box_apply`` 的 float64 契约，与 A2 实球谐投影子一致），复投影子请给
   G 空间形式。跨盒重叠的格点按盒序只归属**首个**罩住它的盒（:func:`_box_ownership`），
   避免同一格点在多盒累加中被计两次。

单位 Hartree / Bohr（RULES §5）；阶段 A 边界同 :mod:`adm.scf.atom_box`（正交胞 + Γ 点 +
串行 threads 轨）。``psi`` 沿用球内平面波系数布局 ``(nbands, ng)`` 或一维 ``(ng,)``（一维入参
squeeze 回一维）；系数归一由调用方负责，本模块只做线性作用。

**两层抽象（ADR-0059 统一算符抽象 vs ADR-0046 D2 算符表达式）**：不同职责，当前独立演进。

1. :class:`Operator`（本模块）：**单个**算符的统一接口，``apply(psi, boxes, session) -> H|ψ>``。
   叶子节点：:class:`LocalOperator`、:class:`NonlocalOperator`、:class:`KineticOperator`；每个
   算符自己决定实现策略（小盒 FFT / 倒空间 FFT / G 空间对角）。
2. ``OperatorExpression``（:mod:`adm.session._expression`）：算符**和**的惰性求值
   （``H = K + Vloc + Vh + Vxc + KB``），管理算符列表并在 ``act``（作用到 ``psi``）时求值，
   类似 Eigen expression templates。

关系：``OperatorExpression`` 可以包含 :class:`Operator` 实例作为叶子；未来可将它的内置项
（kinetic/vloc/kb）替换为 :class:`Operator` 实例；当前两层独立演进——``Operator`` 提供统一
接口，``OperatorExpression`` 提供算符和与惰性求值（本模块**不改** ``OperatorExpression``）。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

import numpy as np

from .atom_box import AtomBox, OperatorDescription, _as_batch, _session_grid, atom_box_apply
from .hamiltonian import hpsi_kb, hpsi_kinetic, hpsi_potential
from .planewave import fft_grid_to_g

__all__ = ["KineticOperator", "LocalOperator", "NonlocalOperator", "Operator"]


# --------------------------------------------------------------------------- 接口


class Operator(ABC):
    """统一算符接口（ADR-0059）：唯一抽象方法 :meth:`apply` 返回 ``H|ψ>``。"""

    @abstractmethod
    def apply(
        self, psi: np.ndarray, boxes: Sequence[AtomBox], session: object
    ) -> np.ndarray:
        """把算符作用在波函数系数上，返回 ``H|ψ>``（G 空间球内系数）。

        Args:
            psi: (nbands, ng) 或 (ng,) G 空间球内系数。
            boxes: 原子小盒列表（:func:`adm.scf.atom_box.build_atom_boxes` 的输出）。
            session: ``adm.session.Session``（取其网格几何与 Γ 球行序；阶段 A 仅串行 threads 轨）。

        Returns:
            与 ``psi`` 同形（批量 ``(nbands, ng)``；一维入参 squeeze 回 ``(ng,)``）的 ``H|ψ>``。
        """
        raise NotImplementedError


# --------------------------------------------------------------------------- 动能算符


class KineticOperator(Operator):
    """动能算符：``T = −½∇²``，G 空间对角 ``T(G) = ½|G|²``（Hartree，逐 G 相乘，无 FFT）。

    Attributes:
        g_magnitude_sq: (ng,) float64 球内 ``|G|²``（Bohr⁻²）。
    """

    def __init__(self, g_magnitude_sq: np.ndarray) -> None:
        """
        Args:
            g_magnitude_sq: (ng,) 球内 ``|G|²``（Bohr⁻²）。Γ 点即 ``pws["g2"][sphere_index]``；
                k≠0 时须传含 k 偏移的 ``|G+k|²``（:func:`adm.scf.planewave.enumerate_planewaves_at_k`
                的 ``gk2`` 球内切片），此时 ``½|G+k|²`` 才是正确的动能本征值。

        Raises:
            ValueError: ``g_magnitude_sq`` 非一维、含非有限值或含负值（``|G|² ≥ 0``）。
            TypeError: ``g_magnitude_sq`` 非实数数组。
        """
        values = np.asarray(g_magnitude_sq)
        if values.ndim != 1:
            raise ValueError(f"g_magnitude_sq 须为一维球内 |G|² (ng,)，收到 {values.shape}")
        if not (np.issubdtype(values.dtype, np.floating) or np.issubdtype(values.dtype, np.integer)):
            raise TypeError(f"g_magnitude_sq 须为实数数组（|G|²），收到 dtype={values.dtype}")
        array = values.astype(np.float64, copy=False)
        if not np.all(np.isfinite(array)):
            raise ValueError("g_magnitude_sq 含非有限值（NaN/Inf）")
        if np.any(array < 0.0):
            raise ValueError("g_magnitude_sq 须非负（|G|² ≥ 0）")
        self.g_magnitude_sq = array

    def apply(self, psi: np.ndarray, boxes: Sequence[AtomBox], session: object) -> np.ndarray:
        """返回 ``T|ψ> = ½|G|²·ψ(G)``，形状同 ``psi``（G 空间逐元素乘，不读 ``boxes``/``session``）。

        数值路径复用 :func:`adm.scf.hamiltonian.hpsi_kinetic`（既有实现，不另写公式）。
        """
        return hpsi_kinetic(psi, 0.5 * self.g_magnitude_sq)


# --------------------------------------------------------------------------- 局域算符


class LocalOperator(Operator):
    """局域算符：``V(r)`` 对角于实空间（小盒 FFT 与倒空间 FFT 两条路径）。

    Attributes:
        v_r: (npt,) float64 全网格实空间势（:meth:`apply` 时按 ``session`` 的网格形状解释）。
        is_localized: 是否局域在原子附近（``True`` → 小盒路径，``False`` → 倒空间路径）。
    """

    def __init__(self, v_r: np.ndarray, is_localized: bool = True) -> None:
        """
        Args:
            v_r: (npt,) 实空间势（全网格）。须为**实**数组；局域路径（``is_localized=True``）
                要求其支撑落在 ``boxes`` 的并集内（盒外非零部分被小盒路径丢弃）。
            is_localized: ``True``（默认）走小盒 FFT 路径，``False`` 走倒空间 FFT 路径。

        Raises:
            ValueError: ``v_r`` 非一维，或含非有限值。
            TypeError: ``v_r`` 非实数数组（复势请拆实/虚部自行组合，或改用 G 空间算符）。
        """
        values = np.asarray(v_r)
        if values.ndim != 1:
            raise ValueError(f"v_r 须为一维全网格实空间势 (npt,)，收到 {values.shape}")
        if not (np.issubdtype(values.dtype, np.floating) or np.issubdtype(values.dtype, np.integer)):
            raise TypeError(f"v_r 须为实数数组（实空间势），收到 dtype={values.dtype}")
        array = values.astype(np.float64, copy=False)
        if not np.all(np.isfinite(array)):
            raise ValueError("v_r 含非有限值（NaN/Inf）")
        self.v_r = array
        self.is_localized = bool(is_localized)
        self._range_separated: tuple[OperatorDescription, np.ndarray] | None = None

    @classmethod
    def from_range_separated(
        cls, vloc_short_op: OperatorDescription, vloc_long_g: np.ndarray
    ) -> "LocalOperator":
        """由范围分离的两部分（短程算子 + 长程 G 空间势）构造（D1 复用入口）。

        返回的实例 :meth:`apply` 内部委托 :func:`adm.scf.range_separation.hpsi_vloc_range_separated`
        （短程走 ``atom_box_apply`` 小盒路径、长程走 ``hpsi_potential`` 倒空间路径，两项在 G 表象
        相加）；短程/长程的拆分与构造分别在 :func:`adm.scf.range_separation.separate_potential_range`
        / :func:`adm.scf.range_separation.build_vloc_short_operator` /
        :func:`adm.scf.range_separation.calc_vloc_long_g`。

        Args:
            vloc_short_op: 短程算子描述（``l_channels = [0]`` 的 :class:`OperatorDescription`）。
            vloc_long_g: (ng,) 球内或 (npt,) 完整 FFT 网格的长程 ``V_long(G)``。

        Returns:
            :class:`LocalOperator` 实例（``is_localized = True``、``v_r = None``；``apply`` 走
            D1 范围分离路径）。
        """
        return _RangeSeparatedLocalOperator(vloc_short_op, vloc_long_g)

    def apply(self, psi: np.ndarray, boxes: Sequence[AtomBox], session: object) -> np.ndarray:
        """返回 ``V|ψ>``，形状同 ``psi``（``(nbands, ng)`` 或 ``(ng,)``）。"""
        if self._range_separated is not None:
            from .range_separation import hpsi_vloc_range_separated  # noqa: PLC0415

            short_op, long_g = self._range_separated
            return hpsi_vloc_range_separated(psi, short_op, long_g, boxes, session)
        if self.is_localized:
            return self._apply_small_box(psi, boxes, session)
        return self._apply_reciprocal(psi, session)

    def _apply_small_box(
        self, psi: np.ndarray, boxes: Sequence[AtomBox], session: object
    ) -> np.ndarray:
        """小盒路径：``v_r`` 采样到盒格点 → ``atom_box_apply`` l=0 场乘 → FFT 回 G 取球内。"""
        batch, single = _as_batch(psi)
        shape, rows, _volume = _session_context(session, batch.shape[1])
        blocks = tuple(_sample_box_values(self.v_r, boxes))
        description = OperatorDescription(l_channels=[0], box_values={0: blocks})
        field = atom_box_apply(description, boxes, batch, session)["local_field"]
        result = fft_grid_to_g(field, shape)[:, rows]
        return result[0] if single else result

    def _apply_reciprocal(self, psi: np.ndarray, session: object) -> np.ndarray:
        """倒空间路径：``V(r) → V(G)`` 后交 ``hpsi_potential``（倒空间 FFT 实空间乘）。"""
        batch, single = _as_batch(psi)
        shape, rows, _volume = _session_context(session, batch.shape[1])
        potential_g = fft_grid_to_g(self.v_r, shape)
        result = hpsi_potential(batch, potential_g, rows, shape)
        return result[0] if single else result


class _RangeSeparatedLocalOperator(LocalOperator):
    """范围分离局域势（D1/D2 输出的薄包装；``apply`` 委托 D1 同一实现，不另写数值路径）。"""

    def __init__(self, vloc_short_op: OperatorDescription, vloc_long_g: np.ndarray) -> None:
        self.v_r = None
        self.is_localized = True
        self._range_separated = (vloc_short_op, np.asarray(vloc_long_g))


# --------------------------------------------------------------------------- 非局域算符


class NonlocalOperator(Operator):
    """非局域可分离算符：``Σ_i |proj_i> D_ij <proj_j|``（小盒投影路径 + 倒空间路径）。

    Attributes:
        projectors: 投影子列表，每项一维数组（整组同在全网格 ``(npt,)`` 或同球内 ``(ng,)``）。
        D_ij: (nproj, nproj) 耦合矩阵（``x_i = Σ_j D_ij·⟨proj_j|ψ⟩``）。
    """

    def __init__(self, projectors: Sequence[np.ndarray], D_ij: np.ndarray) -> None:
        """
        Args:
            projectors: 投影子序列，每个一维数组——``(npt,)`` 全网格**实**空间值（实数值，支撑须
                落在 ``boxes`` 内；走小盒投影路径）或 ``(ng,)`` 球内 G 系数（走 ``hpsi_kb``）。
                整组须同在一套表象（长度一致且全为 ``npt`` 或全为 ``ng``）。
            D_ij: (nproj, nproj) 耦合矩阵（实或复）。

        Raises:
            ValueError: ``projectors`` 为空、某项非一维、各项长度不一致，或 ``D_ij`` 形状不是
                ``(nproj, nproj)``。
        """
        entries = [np.asarray(projector) for projector in projectors]
        if not entries:
            raise ValueError("projectors 须至少含一个投影子")
        for index, entry in enumerate(entries):
            if entry.ndim != 1:
                raise ValueError(
                    f"projectors[{index}] 须为一维（(npt,) 实空间或 (ng,) G 空间），收到 {entry.shape}"
                )
        lengths = {int(entry.size) for entry in entries}
        if len(lengths) != 1:
            raise ValueError(
                f"projectors 各项长度须一致（同在全网格或同球内），收到 {sorted(lengths)}"
            )
        coupling = np.asarray(D_ij)
        rank = len(entries)
        if coupling.shape != (rank, rank):
            raise ValueError(f"D_ij 形状 {coupling.shape} != ({rank}, {rank})")
        self.projectors = entries
        self.D_ij = coupling

    def apply(self, psi: np.ndarray, boxes: Sequence[AtomBox], session: object) -> np.ndarray:
        """返回 ``Σ_i |proj_i> D_ij <proj_j|ψ>``，形状同 ``psi``（``(nbands, ng)`` 或 ``(ng,)``）。"""
        batch, single = _as_batch(psi)
        shape, rows, volume = _session_context(session, batch.shape[1])
        size = int(self.projectors[0].size)
        npt = int(np.prod(shape))
        if size == npt:
            result = self._apply_small_box_projection(batch, boxes, session, shape, rows)
        elif size == rows.size:
            result = self._apply_g_space(batch, rows, volume)
        else:
            raise ValueError(
                f"projectors 长度 {size} 既非全网格点数 {npt} 也非球内分量数 {rows.size}"
                "（实空间给 (npt,)、G 空间给 (ng,)）"
            )
        return result[0] if single else result

    def _apply_g_space(
        self, batch: np.ndarray, rows: np.ndarray, volume: float
    ) -> np.ndarray:
        """G 空间路径：投影子堆成 ``(ng, rank)`` 后直接交 :func:`adm.scf.hamiltonian.hpsi_kb`。"""
        projectors = np.stack(self.projectors, axis=1)
        if projectors.shape[0] != rows.size:
            raise ValueError(
                f"G 空间投影子长度 {projectors.shape[0]} != 球内分量数 {rows.size}"
            )
        return hpsi_kb(batch, projectors, self.D_ij, volume)

    def _apply_small_box_projection(
        self,
        batch: np.ndarray,
        boxes: Sequence[AtomBox],
        session: object,
        shape: tuple[int, int, int],
        rows: np.ndarray,
    ) -> np.ndarray:
        """小盒投影路径：盒内投影（``atom_box_apply`` l>0）→ ``D_ij`` 耦合 → 实空间反投影 → FFT。"""
        for index, projector in enumerate(self.projectors):
            values = np.asarray(projector)
            if np.iscomplexobj(values) and np.any(values.imag != 0.0):
                raise ValueError(
                    f"实空间投影子 projectors[{index}] 须为实数（atom_box_apply 的 float64 契约）；"
                    "复投影子请改用 (ng,) G 空间形式（走 hpsi_kb）"
                )
        rank = len(self.projectors)
        blocks = _sampled_projector_blocks(self.projectors, boxes)
        description = OperatorDescription(l_channels=[1], box_values={1: blocks})
        projections = atom_box_apply(description, boxes, batch, session)["projections"][1]
        overlaps = projections.reshape(batch.shape[0], len(boxes), rank).sum(axis=1)
        coupled = overlaps @ np.asarray(self.D_ij).T  # x_i = Σ_j D_ij·<proj_j|ψ>
        npt = int(np.prod(shape))
        field = np.zeros((batch.shape[0], npt), dtype=np.complex128)
        for box, block in zip(boxes, blocks, strict=True):
            if block.shape[1]:
                field[:, box.grid_indices] += coupled @ block
        return fft_grid_to_g(field, shape)[:, rows]


# --------------------------------------------------------------------------- 内部工具


def _session_context(
    session: object, ng: int
) -> tuple[tuple[int, int, int], np.ndarray, float]:
    """session 的 ``(网格形状, Γ 球行序, 晶胞体积)``，并校验 ``psi`` 球内分量数（阶段 A 正交胞）。"""
    shape, _spacing, lengths = _session_grid(session)
    rows = np.asarray(session.map_wave(0).g_index_glb, dtype=np.int64).reshape(-1)
    if rows.size != ng:
        raise ValueError(f"psi 球内分量数 {ng} != session Γ 球行数 {rows.size}")
    return shape, rows, float(np.prod(lengths))


def _box_ownership(boxes: Sequence[AtomBox]) -> list[np.ndarray]:
    """逐盒布尔掩码：True = 该盒格点归属本盒（跨盒共享格点按盒序只归首个罩住它的盒）。

    小盒路径按盒累加（``atom_box_apply`` 的场乘/投影都是逐盒贡献相加）；同一格点若被多个盒
    罩住而不去重，同一势/投影子会被加两次。
    """
    masks: list[np.ndarray] = []
    seen = np.empty(0, dtype=np.int64)
    for box in boxes:
        indices = np.asarray(box.grid_indices, dtype=np.int64).reshape(-1)
        owned = ~np.isin(indices, seen)
        masks.append(owned)
        seen = np.concatenate([seen, indices[owned]])
    return masks


def _sample_box_values(values: np.ndarray, boxes: Sequence[AtomBox]) -> list[np.ndarray]:
    """把全网格值 ``(npt,)`` 按归属采样到各盒格点（非归属点置 0，逐盒长度对齐盒格点数）。"""
    blocks: list[np.ndarray] = []
    for box, owned in zip(boxes, _box_ownership(boxes), strict=True):
        indices = np.asarray(box.grid_indices, dtype=np.int64).reshape(-1)
        block = np.zeros(indices.size, dtype=np.float64)
        if np.any(owned):
            block[owned] = values[indices[owned]]
        blocks.append(block)
    return blocks


def _sampled_projector_blocks(
    projectors: Sequence[np.ndarray], boxes: Sequence[AtomBox]
) -> tuple[np.ndarray, ...]:
    """实空间投影子按归属采样成逐盒 ``(nproj, npts)`` 块（非归属点置 0；列序 = 投影子序）。"""
    rank = len(projectors)
    blocks: list[np.ndarray] = []
    for box, owned in zip(boxes, _box_ownership(boxes), strict=True):
        indices = np.asarray(box.grid_indices, dtype=np.int64).reshape(-1)
        block = np.zeros((rank, indices.size), dtype=np.float64)
        if np.any(owned):
            block[:, owned] = np.stack(
                [np.asarray(projector, dtype=np.float64)[indices[owned]] for projector in projectors],
                axis=0,
            )
        blocks.append(block)
    return tuple(blocks)
