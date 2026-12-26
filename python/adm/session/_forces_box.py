"""box 力装配（ADR-0077 D5 步骤 1；C20 CPU threads 先行，G8 GPU 搭车；仅 part1）。

**一句话**：``forces(strategy="box")`` 的 act 接线——局域 HF / NLCC 借能量驻留场
（``_box_borrow.get_or_gather``：ρ(G) 直借驻留 ``rho_g()``、v_xc(G) 由驻留 ``vxc_grid`` FFT
一次）喂既有 ``calc_force_local`` / ``calc_force_nlcc``（代数零改），KB 非局域用 B5a-sph 球格点
ψ + S2 β·Y / ∇β·Y 表经既有 W1 多行求积得 A/u，再交 ``calc_force_nonlocal_box`` 二次型（消费
``accumulate_nonlocal_force``），Ewald 由 ``calc_forces_box`` 走与 canonical 同一全局核。

**分轨（wave-25/G8）**：threads 轨走 C++ 盒力核（``context.forces_box``，本模块的
``_kb_box_projection_gradient``）；GPU 轨整段委托 :mod:`adm.session._gpu.box_forces` 的 device
装配（G5 借用 device 直取、G6c ψ 上球、G7 球求积、新 cupy 盒二次型
``forces_gpu.calc_nonlocal_force_box``、Ewald 小表豁免；叶子返 host ``(natom, 3)``）。MPI 轨
未接线显式拒（指路 canonical）。

**裁决 1（2026-12-22）**：HF/NLCC box 力 = 仅 part1（力位置依赖全在既有代数的显式相位
``e^{−iG·R_a}``，forces.cpp:94；局域场复用能量驻留场）。**无 part2 矩收缩项**；C19 矩
（∂gather/∂origin）**无默认生产消费者**（力/应力加速路线均 part1-only，不消费矩；
矩核保留为 agent 显式方法开发/未来原语，ADR-0077 D3(a)/ADR-0056）。本模块取 coefficients 场，
矩输出空。

**阶段 A 边界**：限正交胞 + Γ 点（``nk == 1``）；违规显式 ``ValueError`` 指路
``strategy="canonical"``（分支闭合）。box 策略是加速枚举、非取代：缺省 canonical 逐位不变。

**数据面（ADR-0056）**：KB A/u 经既有 ``_kb_integrate``（W1）与描述符 ``kb_flat_index``
（权威，禁第二置换表）。不新增大数组 owner/wire/FFT/融合。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ._box_cache import require_box_cache
from ._box_spectral import require_box_spectral
from ._boxes import require_boxes
from ._expression_box import (
    _kb_integrate,
    _psi_spherical,
    _require_stage_a,
    _threads_context,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

__all__ = ["ForcesOps", "forces_box", "forces_dispatch"]


def _owner(session: object) -> object:
    return getattr(session, "_impl", session)


def _track(owner: object) -> str:
    return str(getattr(owner, "backend", ""))


def _spherical_box_blocks(
    session: object, descriptor: dict
) -> tuple[list[int], list[int], list[NDArray[np.float64]], list[NDArray[np.float64]]]:
    """``box_spherical`` 的 f/权重块（**按盒堆叠**布局直读；ADR-0085 D4）。

    同物种不同盒的固定锚与相对位移不同 ⇒ ``box_beta_y_spherical`` 逐盒堆叠（``beta_y_spherical_
    rows``/``_offsets`` 逐盒）；本函数按盒切活表 view（零拷贝、不折权重），权重 = 既有球格点
    物种切片。禁再走物种共享表（旧布局已废）。
    """
    table = np.asarray(session.box_beta_y_spherical(), dtype=np.float64).reshape(-1)  # type: ignore[attr-defined]
    weights = np.asarray(session.box_spherical_weights(), dtype=np.float64).reshape(-1)  # type: ignore[attr-defined]
    rows = [int(entry) for entry in descriptor["beta_y_spherical_rows"]]
    table_offsets = [int(entry) for entry in descriptor["beta_y_spherical_offsets"]]
    counts_by_species = [int(entry) for entry in descriptor["spherical_point_counts"]]
    weight_offsets = [int(entry) for entry in descriptor["spherical_offsets"]]
    box_species = [int(entry) for entry in descriptor["box_species"]]
    if not counts_by_species or not box_species:
        raise RuntimeError(
            "球格点缓存表（β·Y 球表）未构建：请先 allocate_boxes(…, spherical_radial_order, "
            "spherical_angular_order) + init_box_cache(species_bag)"
        )
    counts = [counts_by_species[kappa] for kappa in box_species]
    f_blocks = [
        table[table_offsets[box] : table_offsets[box] + rows[box] * counts[box]].reshape(
            rows[box], counts[box]
        )
        for box in range(len(box_species))
    ]
    weight_blocks = [
        weights[weight_offsets[kappa] : weight_offsets[kappa] + counts_by_species[kappa]]
        for kappa in box_species
    ]
    return rows, counts, f_blocks, weight_blocks


def _spherical_gradient_blocks(
    session: object, descriptor: dict
) -> list[NDArray[np.float64]]:
    """``box_beta_y_gradient`` 的按盒块 view（``(3·rows_b, npt_b)``；行序 3·table_row+component）。"""
    grad_table = np.asarray(
        session.box_beta_y_gradient(), dtype=np.float64  # type: ignore[attr-defined]
    ).reshape(-1)
    rows = [int(value) for value in descriptor["beta_y_spherical_rows"]]
    offsets = [int(value) for value in descriptor["beta_y_spherical_offsets"]]
    counts = [int(value) for value in descriptor["spherical_point_counts"]]
    box_species = [int(value) for value in descriptor["box_species"]]
    boxes: list[NDArray[np.float64]] = []
    for box, kappa in enumerate(box_species):
        first = 3 * offsets[box]
        count = rows[box] * counts[kappa]
        block = grad_table[first : first + 3 * count]
        if block.size != 3 * count:
            raise RuntimeError(
                f"β·Y 梯度表盒 {box} 切片长 {block.size} != 3·{count}（缓存表不完整）"
            )
        boxes.append(block.reshape(3 * rows[box], counts[kappa]))
    return boxes


def _kb_box_projection_gradient(
    session: object,
    owner: object,
    descriptor: dict,
    occupation: object,
) -> tuple[NDArray[np.complex128], NDArray[np.complex128]]:
    """盒 KB 的全局 A/u（source-major ``(rank, nband)`` / ``(rank, nband, 3)``）。

    A = 既有 W1（S2 ``box_beta_y_spherical``，按盒堆叠）；u = 同一 W1 多行档（f = 3× 行梯度表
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
    _rows, counts, f_blocks, weight_blocks = _spherical_box_blocks(session, descriptor)
    grad_blocks = _spherical_gradient_blocks(session, descriptor)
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
    """box 力装配（threads / gpu 轨；阶段 A Γ-only + 正交胞；缺省 canonical 不变）。

    前置：``setup`` + ``allocate_forces`` + staging（位置/电荷/形状因子）+ 收敛态 ``rho_grid``
    + ``allocate_boxes``（含球格点声明）+ ``init_box_cache`` + ``init_box_spectral``。
    违规：非 Γ/非正交胞 ⇒ ``ValueError`` 指路 ``strategy="canonical"``；缺盒/缺缓存/positions
    指纹变 ⇒ 既有 ``RuntimeError`` 指路重建（禁静默陈旧）。threads 轨走 C++ 核；gpu 轨委托
    :mod:`adm.session._gpu.box_forces` 的 device 装配（叶子返 host ``(natom, 3)``）。
    """
    from ._guard import require_pwproj_a_route  # noqa: PLC0415

    owner = _owner(session)
    track = _track(owner)
    if track == "mpi":
        raise NotImplementedError(
            "MPI 轨 forces(strategy='box') 未接线（C20 threads 先行；请用 strategy='canonical'）"
        )
    if track not in ("threads", "gpu"):
        raise NotImplementedError(
            f"forces(strategy='box') 不支持的 backend {track!r}（只 threads / gpu；"
            "请用 strategy='canonical'）"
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
    presence_array = np.asarray(presence, dtype=np.uint8).reshape(-1)
    core_present = bool(np.any(presence_array != 0))
    from . import _box_borrow  # noqa: PLC0415

    rho_g = _box_borrow.get_or_gather(session, "rho")
    vxc_g: object = None
    if core_present and bool(getattr(session, "potential_ready", False)):
        vxc_g = _box_borrow.get_or_gather(session, "vxc")
    if track == "gpu":
        from ._gpu.box_forces import forces_box as gpu_forces_box  # noqa: PLC0415（避开导入环）

        return gpu_forces_box(
            session,
            owner,
            descriptor,
            rho_g,
            vxc_g,
            species_index,
            angular_by_species,
            presence_array,
            occupations_list[0],
            float(kweight_array[0]),
            float(alpha),
        )
    if vxc_g is None:
        vxc_g = np.zeros(0, dtype=np.complex128)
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
                ``"box"``（ADR-0077 加速策略，C20 box 力＋wave-25/G8 GPU 搭车：局域 HF/NLCC 用
                盒 gather 近似 ρ(G)/v_xc(G) 场、KB 用球格点盒求积 A/u、Ewald 仍全局；限
                threads/gpu 轨 + 正交胞 + Γ 点，前置 ``allocate_boxes`` + ``init_box_cache``
                （含球格点）+ ``init_box_spectral``）。
                box 策略是近似求积（容差门，非机器精度）；非 Γ/非正交胞/MPI 显式报错并指路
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
