"""CPU box 力装配（ADR-0077 D5 步骤 1；C20，裁决修正后仅 part1）。

**一句话**：``forces(strategy="box")`` 的 act 接线——局域 HF / NLCC 用盒 gather 的 ρ(G)/v_xc(G)
近似场喂既有 ``calc_force_local`` / ``calc_force_nlcc``（代数零改），KB 非局域用 B5a-sph 球格点
ψ + S2 β·Y / ∇β·Y 表经既有 W1 多行求积得 A/u，再交 ``calc_force_nonlocal_box`` 二次型（消费
``accumulate_nonlocal_force``），Ewald 由 ``calc_forces_box`` 走与 canonical 同一全局核。

**裁决 1（2026-12-22）**：HF/NLCC box 力 = 仅 part1（力位置依赖全在既有代数的显式相位
``e^{−iG·R_a}``，forces.cpp:94；box gather 只供 ρ(G)/v_xc(G) 近似场）。**无 part2 矩收缩项**；
C19 矩（∂gather/∂origin）留给 C21 应力（本模块取 coefficients 场，矩输出空）。

**阶段 A 边界**：限正交胞 + Γ 点（``nk == 1``）；违规显式 ``ValueError`` 指路
``strategy="canonical"``（分支闭合）。box 策略是加速枚举、非取代：缺省 canonical 逐位不变。

**数据面（ADR-0056）**：ρ/v_xc 读驻留 slab（threads 只读视图；s=1 节点对齐走既有
``_box_slab_rows`` 零全网格拷贝，s≥2 走既有 G 系数过采样 + 既有 ``gather_boxes_from_grid`` /
``upload_boxes_from_grid``，禁第二套上盒）；盒 gather 消费既有 ``session.gather_boxes_to_g``
（C19 共享内部实现）；KB A/u 经既有 ``_kb_integrate``（W1）与描述符 ``kb_flat_index``（权威，
禁第二置换表）。不新增大数组 owner/wire/FFT/融合。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ._box_cache import require_box_cache
from ._box_coupling import _box_slab_rows
from ._box_spectral import require_box_spectral
from ._boxes import require_boxes
from ._expression_box import (
    _kb_integrate,
    _kb_spherical_blocks,
    _psi_spherical,
    _require_stage_a,
    _threads_context,
)
from ._layout import density_g_rows, density_rows, gather_rows

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

__all__ = ["ForcesOps", "forces_box", "forces_dispatch"]


def _owner(session: object) -> object:
    return getattr(session, "_impl", session)


def _track(owner: object) -> str:
    return str(getattr(owner, "backend", ""))


def _density_g_vectors(session: object) -> tuple[NDArray[np.float64], int]:
    """density G 行序的 active G 矢量 ``(active_rows, 3)``（与 C++ map_density 同序）。"""
    map_density = session.map_density()  # type: ignore[attr-defined]
    ng_per_k = np.asarray(map_density.ng_per_k, dtype=np.int64).reshape(-1)
    active_rows = int(ng_per_k[0]) if ng_per_k.size else 0
    triples = np.asarray(map_density.g_miller_index, dtype=np.float64).reshape(-1, 3)
    reciprocal = np.asarray(session.reciprocal(), dtype=np.float64).reshape(3, 3)  # type: ignore[attr-defined]
    g_cart = np.ascontiguousarray(triples @ reciprocal, dtype=np.float64)
    return np.ascontiguousarray(g_cart[:active_rows], dtype=np.float64), active_rows


def _field_boxes(
    session: object,
    owner: object,
    descriptor: dict,
    slab: NDArray[np.float64],
) -> NDArray[np.complex128]:
    """驻留实空间 slab → 盒自有格点值 ``(1, Σnb)`` complex128（s=1 节点 / s≥2 refine / spline）。

    s=1 且节点对齐：直接复用既有 ``_box_slab_rows`` 缓存取 slab 行（零全网格拷贝）；
    其余：既有布局桥转 C-order，s≥2 以既有 ``fft_grid_to_g`` 取 G 系数后按 Miller 三元组嵌入
    过采样网格（与 ``_grid_field`` 同口径）再用既有 ``fft_g_to_grid``；最后按节点对齐性走既有
    ``gather_boxes_from_grid``（节点取值）或 ``upload_boxes_from_grid``（Hermite 上盒）。
    """
    refine = int(descriptor["stencil_grid_refine"])
    node_aligned = bool(descriptor["stencil_grid_node_aligned"])
    values = np.asarray(slab, dtype=np.float64).reshape(-1)
    if refine == 1 and node_aligned:
        slab_rows = _box_slab_rows(session, owner, descriptor)
        return np.ascontiguousarray(values[slab_rows], dtype=np.complex128)[np.newaxis, :]
    context = _threads_context(owner, "forces(strategy='box')")
    grid_c = np.ascontiguousarray(
        gather_rows(values.astype(np.complex128), density_rows(session)), dtype=np.complex128
    )
    mesh_shape = (
        int(session.ngrid_x),  # type: ignore[attr-defined]
        int(session.ngrid_y),  # type: ignore[attr-defined]
        int(session.ngrid_z),  # type: ignore[attr-defined]
    )
    if refine == 1:
        stencil_grid = np.ascontiguousarray(grid_c[np.newaxis, :], dtype=np.complex128)
    else:
        from adm.scf.planewave import fft_g_to_grid, fft_grid_to_g  # noqa: PLC0415

        stencil_shape = tuple(int(axis) for axis in descriptor["stencil_grid_shape"])
        coeff_c = np.asarray(fft_grid_to_g(grid_c, mesh_shape), dtype=np.complex128).reshape(-1)
        rows = np.asarray(density_g_rows(session), dtype=np.int64).reshape(-1)
        if rows.size != coeff_c.size:
            raise RuntimeError(
                f"density G 行数 {rows.size} 与 FFT 网格点数 {coeff_c.size} 不符（布局漂移）"
            )
        coeff_rows = coeff_c[rows]
        triples = np.asarray(
            session.map_density().g_miller_index, dtype=np.int64  # type: ignore[attr-defined]
        ).reshape(-1, 3)
        shape_array = np.asarray(stencil_shape, dtype=np.int64)
        reduced = triples % shape_array
        refined_index = (
            (reduced[:, 0] * shape_array[1] + reduced[:, 1]) * shape_array[2] + reduced[:, 2]
        )
        refined_g = np.zeros(int(np.prod(shape_array)), dtype=np.complex128)
        refined_g[refined_index] = coeff_rows
        stencil_grid = np.ascontiguousarray(
            np.asarray(fft_g_to_grid(refined_g, stencil_shape), dtype=np.complex128)[np.newaxis, :]
        )
    if node_aligned:
        box_values = np.asarray(
            context.gather_boxes_from_grid(stencil_grid, 1), dtype=np.complex128  # type: ignore[attr-defined]
        )
    else:
        box_values = np.asarray(
            context.upload_boxes_from_grid(stencil_grid, 1), dtype=np.complex128  # type: ignore[attr-defined]
        )
    return np.ascontiguousarray(box_values, dtype=np.complex128)


def _gather_field_g(
    session: object,
    owner: object,
    descriptor: dict,
    slab: NDArray[np.float64],
    g_vectors: NDArray[np.float64],
    active_rows: int,
) -> NDArray[np.complex128]:
    """ρ/v_xc slab → 盒求积 G 空间场（``(active_rows,)`` complex128）。

    盒值乘盒求积权重 ``w_p``（Bohr³）与 ``1/Ω``（连续 Fourier 系数归一化：``ρ(G) =
    (1/Ω)∫ρ e^{−iG·r}``，与 canonical ``fft_grid_to_g`` 同口径），再经 C19 共享内部实现的
    ``session.gather_boxes_to_g``（空矩 = 力不用矩，矩留 C21 应力）。
    """
    box_values = _field_boxes(session, owner, descriptor, slab)
    weights = np.asarray(session.box_grid_weights(), dtype=np.float64).reshape(-1)  # type: ignore[attr-defined]
    if weights.size != int(box_values.shape[1]):
        raise ValueError(
            f"盒求积权重长 {weights.size} != 盒点数 {int(box_values.shape[1])}"
        )
    scale = weights / float(session.volume)  # type: ignore[attr-defined]
    scaled = np.ascontiguousarray(box_values * scale[np.newaxis, :], dtype=np.complex128)
    coefficients = np.asarray(
        session.gather_boxes_to_g(scaled, 1, int(active_rows), g_vectors),  # type: ignore[attr-defined]
        dtype=np.complex128,
    )
    if coefficients.shape != (1, int(active_rows)):
        raise RuntimeError(
            f"盒 gather 输出形状 {coefficients.shape} 与期望 (1, {active_rows}) 不符"
        )
    return np.ascontiguousarray(coefficients[0], dtype=np.complex128)


def _kb_box_projection_gradient(
    session: object,
    owner: object,
    descriptor: dict,
    occupation: object,
) -> tuple[NDArray[np.complex128], NDArray[np.complex128]]:
    """盒 KB 的全局 A/u（source-major ``(rank, nband)`` / ``(rank, nband, 3)``）。

    A = 既有 W1（S2 ``box_beta_y_spherical``）；u = 同一 W1 多行档（f = 3× 行梯度表
    ``box_beta_y_gradient``，取负号 = 分部积分 ``u = −∫∇(βY)ψ``）；列选描述符
    ``kb_flat_index``（权威，禁第二置换表）。``occupation`` 长 = 占据带数（wfc(0) 前缀）。
    """
    occupied = np.asarray(occupation, dtype=np.float64).reshape(-1)
    nband = int(occupied.size)
    flat_index = np.asarray(descriptor["kb_flat_index"], dtype=np.int64)
    rank = int(flat_index.size)
    if nband == 0 or rank == 0:
        return (
            np.zeros((rank, nband), dtype=np.complex128),
            np.zeros((rank, nband, 3), dtype=np.complex128),
        )
    wfc = np.asarray(session.wfc(0), dtype=np.complex128)  # type: ignore[attr-defined]
    if wfc.ndim != 2 or int(wfc.shape[0]) < nband:
        raise ValueError(
            f"驻留 wfc(0) 形状 {wfc.shape} 不足以提供占据带数 {nband}"
        )
    psi_points = _psi_spherical(session, owner, 0, wfc[:nband], descriptor)
    weights = np.asarray(session.box_spherical_weights(), dtype=np.float64).reshape(-1)  # type: ignore[attr-defined]
    rows, counts, f_blocks, weight_blocks = _kb_spherical_blocks(session, descriptor, weights)
    del rows
    grad_table = np.asarray(
        session.box_beta_y_gradient(), dtype=np.float64  # type: ignore[attr-defined]
    ).reshape(-1)
    species_rows = [int(value) for value in descriptor["beta_y_spherical_rows"]]
    species_offsets = [int(value) for value in descriptor["beta_y_spherical_offsets"]]
    species_counts = [int(value) for value in descriptor["spherical_point_counts"]]
    box_species = [int(value) for value in descriptor["box_species"]]
    species_grad_blocks: list[NDArray[np.float64]] = []
    for kappa in range(len(species_rows)):
        first = 3 * species_offsets[kappa]
        count = species_rows[kappa] * species_counts[kappa]
        block = grad_table[first : first + 3 * count]
        if block.size != 3 * count:
            raise RuntimeError(
                f"β·Y 梯度表物种 {kappa} 切片长 {block.size} != 3·{count}（缓存表不完整）"
            )
        species_grad_blocks.append(block.reshape(3 * species_rows[kappa], species_counts[kappa]))
    grad_blocks = [species_grad_blocks[kappa] for kappa in box_species]
    per_band_a = _kb_integrate(session, psi_points, counts, f_blocks, weight_blocks)
    per_band_g = _kb_integrate(session, psi_points, counts, grad_blocks, weight_blocks)
    projection = np.empty((rank, nband), dtype=np.complex128)
    gradient = np.empty((rank, nband, 3), dtype=np.complex128)
    base_index = 3 * flat_index
    for band in range(nband):
        flat_a = np.concatenate([np.asarray(item, dtype=np.complex128) for item in per_band_a[band]])
        flat_g = np.concatenate([np.asarray(item, dtype=np.complex128) for item in per_band_g[band]])
        projection[:, band] = flat_a[flat_index]
        for component in range(3):
            gradient[:, band, component] = -flat_g[base_index + component]
    return np.ascontiguousarray(projection), np.ascontiguousarray(gradient)


def forces_dispatch(
    session: object,
    strategy: str,
    species_index: NDArray[np.int32],
    angular_by_species: object,
    presence: NDArray[np.uint8],
    occupations_by_k: object,
    kweights: NDArray[np.float64],
    alpha: float,
) -> tuple[object, NDArray[np.float64]]:
    """``Session.forces`` 的策略分派（缺省 canonical 逐位不变；box 走本模块）。"""
    if strategy not in ("canonical", "box"):
        raise ValueError(
            f"forces 的 strategy 须为 'canonical' 或 'box'（力策略枚举），收到 {strategy!r}"
        )
    if strategy == "canonical":
        return session._impl.forces(  # type: ignore[attr-defined]
            species_index, angular_by_species, presence, occupations_by_k, kweights, alpha
        )
    return forces_box(
        session, species_index, angular_by_species, presence, occupations_by_k, kweights, alpha
    )


def forces_box(
    session: object,
    species_index: NDArray[np.int32],
    angular_by_species: object,
    presence: NDArray[np.uint8],
    occupations_by_k: object,
    kweights: NDArray[np.float64],
    alpha: float,
) -> tuple[object, NDArray[np.float64]]:
    """CPU box 力装配（threads 轨；阶段 A Γ-only + 正交胞；缺省 canonical 不变）。

    前置：``setup`` + ``allocate_forces`` + staging（位置/电荷/形状因子）+ 收敛态 ``rho_grid``
    + ``allocate_boxes``（含球格点声明）+ ``init_box_cache`` + ``init_box_spectral``。
    违规：非 Γ/非正交胞 ⇒ ``ValueError`` 指路 ``strategy="canonical"``；缺盒/缺缓存/positions
    指纹变 ⇒ 既有 ``RuntimeError`` 指路重建（禁静默陈旧）。
    """
    from ._guard import require_pwproj_a_route  # noqa: PLC0415

    owner = _owner(session)
    track = _track(owner)
    if track == "gpu":
        raise NotImplementedError(
            "GPU 轨 forces(strategy='box') declare-unsupported（C20 只建 CPU threads 盒力；"
            "请用 strategy='canonical'）"
        )
    if track == "mpi":
        raise NotImplementedError(
            "MPI 轨 forces(strategy='box') 未接线（C20 threads 先行；请用 strategy='canonical'）"
        )
    if track != "threads":
        raise NotImplementedError(
            f"forces(strategy='box') 不支持的 backend {track!r}（只 threads；请用 strategy='canonical'）"
        )
    require_pwproj_a_route(session, "forces(strategy='box')")
    _require_stage_a(session, 0, "forces", "box", "strategy='canonical'")
    require_boxes(session)
    descriptor = require_box_cache(session)
    require_box_spectral(session)
    if not descriptor.get("spherical_point_counts"):
        raise RuntimeError(
            "forces(strategy='box') 需要球格点盒缓存（KB 盒力借 B5a-sph 球格点）：请调 "
            "allocate_boxes(rc_by_species, eta=..., spherical_radial_order=..., "
            "spherical_angular_order=...) + init_box_cache(species_bag)"
        )
    occupations_list = list(occupations_by_k)  # type: ignore[arg-type]
    if len(occupations_list) != 1:
        raise ValueError(
            f"forces(strategy='box') 限 Γ 点单 k（occupations_by_k 长 {len(occupations_list)}）；"
            "请用 strategy='canonical'"
        )
    kweight_array = np.asarray(kweights, dtype=np.float64).reshape(-1)
    if kweight_array.size != 1:
        raise ValueError(
            f"forces(strategy='box') 限 Γ 点单 k（kweights 长 {kweight_array.size}）；"
            "请用 strategy='canonical'"
        )
    g_vectors, active_rows = _density_g_vectors(session)
    rho_slab = np.asarray(session.rho_grid(), dtype=np.float64).reshape(-1)  # type: ignore[attr-defined]
    if rho_slab.size == 0:
        raise RuntimeError("forces(strategy='box') 需要驻留 rho_grid（先 setup/allocate_rho 并填充）")
    rho_g = _gather_field_g(session, owner, descriptor, rho_slab, g_vectors, active_rows)
    presence_array = np.asarray(presence, dtype=np.uint8).reshape(-1)
    core_present = bool(np.any(presence_array != 0))
    vxc_g = np.zeros(0, dtype=np.complex128)
    if core_present and bool(getattr(session, "potential_ready", False)):
        vxc_slab = np.asarray(session.vxc_grid(), dtype=np.float64).reshape(-1)  # type: ignore[attr-defined]
        if vxc_slab.size != 0:
            vxc_g = _gather_field_g(session, owner, descriptor, vxc_slab, g_vectors, active_rows)
    projection, gradient = _kb_box_projection_gradient(
        session, owner, descriptor, occupations_list[0]
    )
    context = _threads_context(owner, "forces(strategy='box')")
    return context.forces_box(  # type: ignore[attr-defined]
        species_index,
        angular_by_species,
        presence,
        occupations_list,
        kweights,
        float(alpha),
        rho_g,
        vxc_g,
        projection,
        gradient,
    )


class ForcesOps:
    """``Session.forces`` 策略分派 mixin（缺省 canonical 逐位不变；box 走本模块）。"""

    def forces(
        self,
        species_index: NDArray[np.int32],
        angular_by_species: Sequence[NDArray[np.int32]],
        presence: NDArray[np.uint8],
        occupations_by_k: Sequence[NDArray[np.float64]],
        kweights: NDArray[np.float64],
        alpha: float,
        strategy: str = "canonical",
    ) -> tuple[object, NDArray[np.float64]]:
        """总 Hellmann-Feynman 力，返回 ``(status, forces)``：``forces`` ``(natom, 3)`` **Hartree/Bohr**。

        物理：``F_a = −dE/dR_a``（Hellmann-Feynman + 非局域 KB + 局域赝势 + NLCC + 离子-离子 Ewald 全
        含在内；公式唯一实现在 C++/``adm.scf.forces``）。``status`` = ``ForcesStatus``，**非 OK 则不
        返回可信力**（mpi 轨给全 0 占位）。

        参数：
            species_index: ``(natom,)`` int32 原子→物种索引（caller-owned，不驻留）。
            angular_by_species: 逐物种投影子角动量（须与 ``allocate_forces`` 时一致）。
            presence: ``(nspecies,)`` uint8，1 = 有 NLCC 芯。
            occupations_by_k: 逐 k 占据（长度 ≤ ``nband``；力只用占据加权，不重算 μ）。
            kweights: ``(nk,)`` float64，``Σ_k w_k = 1``（漏乘会让力整体偏 ``nk`` 倍）。
            alpha: Ewald 分裂参数（Bohr⁻¹）：惯例由 ``ΣZ`` 与 ``cutoff_rho``（密度截断，
                ``g_max=√(2·cutoff_rho)``；见 ``forces_cutoff_rho_hartree``）选；GPU 轨校验它与该
                规则一致，不一致即 ``ValueError``（不静默忽略）。
                〔superseded by ADR-0030 A2，2026-12-13：旧文档写的「与 ``4·cutoff`` 选」把 NCPP
                的 4×（密度截断 = 4·波函数截断）在 caller 侧又乘了一次，与能量侧
                （``ewald.py`` ``g_max=√(2·cutoff_rho)``）分裂；``cutoff_rho`` 已是密度截断，
                下游禁再乘 NCPP 因子。〕
            strategy: 力核策略枚举 ``"canonical"``（缺省，全局倒空间整套精确力，逐位不变）或
                ``"box"``（ADR-0077 加速策略，C20 CPU box 力：局域 HF/NLCC 用盒 gather 近似
                ρ(G)/v_xc(G) 场、KB 用球格点盒求积 A/u、Ewald 仍全局；限 threads 轨 + 正交胞 +
                Γ 点，前置 ``allocate_boxes`` + ``init_box_cache``（含球格点）+ ``init_box_spectral``）。
                box 策略是近似求积（容差门，非机器精度）；非 Γ/非正交胞/MPI/GPU 显式报错并指路
                canonical。未知策略值抛 ``ValueError``。

        前置：``allocate_forces`` + staging 已填（位置/电荷/形状因子）+ 收敛态 ``rho_grid`` 与
        ``vxc_grid`` 就位（力核读驻留，不读 push 数组）。自旋（``nspin=2``）守卫：驻留
        ``vxc_grid()`` 单槽必须是两道均值势且与当前密度同代（``calc_vh_vloc_vxc`` 后 ``push_vxc_grid``
        均值），否则 ``RuntimeError``；``nspin=1`` 不受此守卫限制。
        """
        from . import _stress  # noqa: PLC0415

        _stress._guard_vxc(self, "forces")
        return forces_dispatch(
            self, strategy, species_index, angular_by_species, presence, occupations_by_k,
            kweights, alpha,
        )
