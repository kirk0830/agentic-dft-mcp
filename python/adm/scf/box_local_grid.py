"""盒自有格点几何（ADR-0064 D2/D6.3，wave-22/B1）：每盒独立原点/格距/尺寸。

**与 :class:`adm.scf.atom_box.AtomBox` 的本质区别**（ADR-0064 D2「每个盒子自己操心自己的
格点」）：:class:`BoxLocalGrid` 的格点由盒自有声明决定，**不持有全局展平下标**
``grid_indices``；点坐标隐式 ``r_p = origin + (i·hx, j·hy, k·hz)``（盒内 C-order，z 最快），
盒点可越出胞界（周期性由消费侧上盒路线处理，禁 ``periodic_images`` 枚举）。旧全局子集语义的
``AtomBox`` 字段由 B5-del 取代卡删除（ADR-0064 D6.5），本模块只提供新表示与配套几何助手。

**类型审问（ADR-0010，随卡登记）**：

1. 对象还是描述？——**描述**（纯几何声明，零领域方法，镜像 ``AtomBox`` 形态）。
2. 可数还是单例？——**可数**：每原子一盒（沿 E3「每原子一盒」契约），顺序 = ``positions`` 行序。
3. 静态还是动态、生命周期多长？——**动态**：``allocate_boxes`` setup 期一次构建；positions /
   几何声明改变即指纹失效（E3/B1 语义），不跨 setup 复用。
4. 携带数据否？——携带**几何**（origin/spacing/shape/halfwidth 四个 (3,) 小数组 + 原子身份），
   不携带物理场，也不携带全局展平下标（与旧 ``AtomBox`` 的根本区别）。
5. 管理内存否？——**否**：普通 numpy 小数组，无 RAII 行为、无所有权。
6. 内存能否连续规整？——可以：驻留侧按 (nbox, 3) f64 整表保存（E3 口径，< 2^53 精确保存整数
   ``shape``）；点坐标隐式不物化（O(Σnb·3) 大数组只在消费侧按需派生）。
7. 是否一种划分？——**不是**（不承载 MPI 划分；盒划分归 server 编排层，ADR-0063）。
8. 几个量是真构成对象还是仅被一起消费？——**构成对象**：七项一起描述「一个盒的自有格点」，
   拆散传递会失去几何自洽（origin/shape/halfwidth 任一不自洽即非法盒）。

**点坐标约定**（RULES §5，Hartree / Bohr）：``r_p = origin + (i·hx, j·hy, k·hz)``，
``0 ≤ i < nx, 0 ≤ j < ny, 0 ≤ k < nz``，盒内 **C-order（z 最快）**，与全局网格同口径。
``shape`` 每轴 ≥ 4（三次样条下限）且每轴取 **5-smooth（2·3·5）** 数——FFT 友好尺寸是 setup
声明的职责，核不猜尺寸（设计问 3 §3.2）。

**公度加密（ADR-0064 D6.3 单一物理旋钮）**：``box_refine_by_species`` 给每物种整数 ``s ≥ 1``，
盒格距 ``h_a = 全局 dx / s``（缺省 s=1）；原子中心吸附到加密格点
``c_a = floor(τ_a / h_a + 0.5)·h_a``（half-up，确定性），``origin = c_a − (n_a // 2)·h_a``。
于是 s=1 时盒点与全局 FFT 网格公度、s≥2 时与 (s·n)³ 加密网格公度。**半宽要求含吸附偏移**：
``halfwidth ≥ rc + margin + |τ_a − c_a|``，保证 rc+margin 球被盒完整覆盖（τ 恰在加密格点上时
退化为设计式 ``R ≥ rc + margin`` 与 ``origin = τ − (n//2)·h``）。**非公度任意格距接口本卡禁
实装**（机器先行、接口后置裁决）。

**复用**：mask 径向表仍由 :func:`adm.scf.atom_box.build_mask` 一次构造，本模块只把同一张
（同一三次样条、同一 ``r ≤ rc`` 截断）表采样到自有格点半径上（:func:`calc_local_grid_mask`）——
禁第二套 mask 径向实现；输入校验复用 ``atom_box`` 的既有助手（单一口径）。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

__all__ = [
    "BoxLocalGrid",
    "build_box_local_grids",
    "calc_box_grid_shape",
    "calc_local_grid_mask",
    "grid_points",
    "grid_step_matrix",
    "resolve_box_declarations",
    "single_box_refine",
]

#: 5-smooth（光滑）数的素因子：FFT 友好尺寸（设计问 3 §3.2）。
_SMOOTH_FACTORS = (2, 3, 5)

#: 每轴最小格点数（三次样条 / FFT 的下限，设计问 1 §1.1）。
_MIN_AXIS_POINTS = 4


@dataclass(frozen=True, eq=False)
class BoxLocalGrid:
    """盒自有格点描述（纯数据、无计算；ADR-0064 D2，wave-22/B1）。

    Attributes:
        atom_index: 原子号（``positions`` 行号；每原子一盒）。
        center: (3,) 原子位置 ``τ_a``（Bohr，原样不折回胞内）。
        rc: 截断半径（Bohr）。
        origin: (3,) 盒原点 ``o_a``（Bohr；正交 = 吸附加密格点后回退 ``(n//2)·h``；
            非正交 = 分数原点 ``f_origin @ cell``，即第 ``(0,0,0)`` 点的精确笛卡尔坐标）。
        spacing: (3,) 盒格距元数据（Bohr，> 0；正交 = 逐轴 ``dx/s``；非正交 =
            ``(||v_1||, ||v_2||, ||v_3||)``，仅元数据，**禁**由它重建非正交盒点）。
        shape: (3,) int64 每轴格点数 ``n_a``（每轴 ≥ 4 且 5-smooth；非正交奇数且 ≥ 3）。
        halfwidth: (3,) 盒半宽（Bohr）：正交 ``n_a·h_a/2``；非正交为逐轴垂直半厚度
            ``0.5·(n_j−1)·du_j / ||inv_cell[:, j]||``。
        step_matrix: (3, 3) 行 = 盒步进矢量 ``v_j``（正交 = ``diag(spacing)``；非正交 =
            ``du_j·cell[j, :]``）；``None`` = 未提供（按 ``diag(spacing)`` 解释）。
        anchor_center: (3,) 固定锚中心（Bohr；盒几何中心，ADR-0085 D4 代际内不动）。
    """

    atom_index: int
    center: np.ndarray
    rc: float
    origin: np.ndarray
    spacing: np.ndarray
    shape: np.ndarray
    halfwidth: np.ndarray
    step_matrix: np.ndarray | None = None
    anchor_center: np.ndarray | None = None
    fractional_step: np.ndarray | None = None


def _is_five_smooth(value: int) -> bool:
    """``value`` 是否只含 2/3/5 素因子（1 视为光滑）。"""
    remainder = int(value)
    for factor in _SMOOTH_FACTORS:
        while remainder % factor == 0:
            remainder //= factor
    return remainder == 1


def _round_five_smooth(target: int) -> int:
    """不小于 ``max(target, 4)`` 的最小 5-smooth 数。"""
    value = max(int(target), _MIN_AXIS_POINTS)
    while not _is_five_smooth(value):
        value += 1
    return value


def calc_box_grid_shape(halfwidth: object, spacing: object) -> NDArray[np.int64]:
    """每轴把 ``2·halfwidth/spacing`` 向上取整到 5-smooth（2·3·5）数；每轴 ≥ 4。

    FFT 友好尺寸是 **setup 声明的职责**（设计问 3 §3.2：核接受任意 ``n_a``、核内禁静默改尺寸，
    setup 把每轴向上取整到光滑数并把实际 dims 写进描述符与指纹）。返回的 ``shape`` 保证
    ``shape·spacing/2 ≥ halfwidth``（向上取整语义严格成立，含浮点下溢兜底）。

    Args:
        halfwidth: (3,) 每轴盒半宽（Bohr，正数）。
        spacing: (3,) 每轴盒格距（Bohr，正数）。

    Returns:
        (3,) int64 每轴格点数（≥ 4 且 5-smooth）。

    Raises:
        ValueError: 形状不是 3 / 非有限 / 非正。
    """
    widths = np.asarray(halfwidth, dtype=np.float64).reshape(-1)
    steps = np.asarray(spacing, dtype=np.float64).reshape(-1)
    if widths.size != 3 or steps.size != 3:
        raise ValueError(
            f"calc_box_grid_shape 需要 (3,) halfwidth 与 (3,) spacing，收到 {widths.size}/"
            f"{steps.size} 项"
        )
    if not np.all(np.isfinite(widths)) or not np.all(widths > 0.0):
        raise ValueError(f"halfwidth 须为三个有限正数（Bohr），收到 {widths.tolist()}")
    if not np.all(np.isfinite(steps)) or not np.all(steps > 0.0):
        raise ValueError(f"spacing 须为三个有限正数（Bohr），收到 {steps.tolist()}")
    ratios = 2.0 * widths / steps
    dims: list[int] = []
    for axis in range(3):
        # 相对容差：整数比被浮点写成 10.000000000000002 时仍取 10（不是 11）。
        count = _round_five_smooth(int(np.ceil(ratios[axis] - 1e-9 * max(1.0, ratios[axis]))))
        while count * steps[axis] * 0.5 < widths[axis]:
            count = _round_five_smooth(count + 1)
        dims.append(count)
    return np.asarray(dims, dtype=np.int64)


def resolve_box_declarations(
    nspecies: int, mesh_spacing: object, box_refine_by_species: object, box_margin: object
) -> tuple[NDArray[np.int64], float]:
    """校验并解析盒格点声明为 ``(refine_by_species int64, margin Bohr)``。

    ``box_refine_by_species`` 省略（None）= 全物种 s=1（D6.3 缺省）；给则须为长度 ``nspecies``
    的一维整数数组且每项 ≥ 1。``box_margin`` 省略（None）= ``2·max(全局 dx)/min(s)``（≥ 2·h
    对每个物种与轴都成立）；给则须为有限非负标量（Bohr）。**非法/半声明显式 ``ValueError``**
    （不静默取缺省、不建槽）。

    Args:
        nspecies: 物种数（``allocate_forces`` 的物种数）。
        mesh_spacing: (3,) 全局网格格距（Bohr）。
        box_refine_by_species: 每物种公度加密整数 s ≥ 1，或 None（缺省全 1）。
        box_margin: 盒半宽余量（Bohr，标量 ≥ 0），或 None（缺省 ≥ 2·h）。

    Returns:
        ``(refine, margin)``：refine 为 (nspecies,) int64，margin 为 float（Bohr）。

    Raises:
        ValueError: 长度不符 / 非整数 / < 1 / 非有限 / margin 负值或非数。
    """
    steps = np.asarray(mesh_spacing, dtype=np.float64).reshape(-1)
    if steps.size != 3 or not np.all(np.isfinite(steps)) or not np.all(steps > 0.0):
        raise ValueError(f"mesh_spacing 须为三个有限正数，收到 {mesh_spacing!r}")
    if nspecies < 1:
        raise ValueError(f"盒格点声明需要至少 1 个物种，收到 nspecies={int(nspecies)}")
    if box_refine_by_species is None:
        refine = np.ones(int(nspecies), dtype=np.int64)
    else:
        raw = np.asarray(box_refine_by_species)
        if raw.dtype == np.bool_:
            raise ValueError("box_refine_by_species 须为整数数组（布尔不是加密倍数）")
        if raw.ndim != 1 or raw.size != int(nspecies):
            raise ValueError(
                f"box_refine_by_species 须为长度 nspecies={int(nspecies)} 的一维数组"
                f"（半声明显式拒绝），收到 shape={raw.shape}"
            )
        if not np.issubdtype(raw.dtype, np.number):
            raise ValueError(f"box_refine_by_species 须为整数数组，收到 dtype={raw.dtype}")
        numeric = raw.astype(np.float64)
        if not np.all(np.isfinite(numeric)) or np.any(numeric != np.floor(numeric)):
            raise ValueError(
                f"box_refine_by_species 须为整数（公度加密倍数 s ≥ 1），收到 {raw.tolist()}"
            )
        refine = numeric.astype(np.int64)
        if np.any(refine < 1):
            raise ValueError(
                f"box_refine_by_species 每项须 ≥ 1（s 是全局 ecutrho 的倍数），收到 {refine.tolist()}"
            )
    if box_margin is None:
        margin = 2.0 * float(np.max(steps)) / float(np.min(refine))
    else:
        if isinstance(box_margin, (bool, np.bool_)):
            raise ValueError("box_margin 须为有限非负标量（Bohr），收到布尔值")
        margin = float(box_margin) + 0.0  # 归一化 -0.0 → +0.0（指纹逐字节稳定）
        if not np.isfinite(margin) or margin < 0.0:
            raise ValueError(f"box_margin 须为有限非负标量（Bohr），收到 {box_margin!r}")
    return refine, margin


def single_box_refine(box_refine_by_species: object) -> int:
    """逐物种公度加密倍数解析为单一全局 ``s``（单一 stencil 索引空间须全盒同一 s）。

    Raises:
        ValueError: 空数组或各物种 s 不一致（混合 s 显式拒绝，禁静默取整）。
    """
    refine = np.asarray(box_refine_by_species, dtype=np.int64).reshape(-1)
    if refine.size < 1:
        raise ValueError("box_refine_by_species 须至少 1 项（公度加密倍数 s ≥ 1）")
    if np.any(refine != refine[0]):
        raise ValueError(
            f"各物种公度加密倍数 s 须一致（混合 s 的单一 stencil 索引空间不可表示；"
            f"收到 {refine.tolist()}）"
        )
    return int(refine[0])


def grid_step_matrix(grid: BoxLocalGrid) -> NDArray[np.float64]:
    """盒步进矢量矩阵 ``(3, 3)``（行 = ``v_j``；缺 ``step_matrix`` ⇒ ``diag(spacing)``）。"""
    if grid.step_matrix is None:
        return np.diag(np.asarray(grid.spacing, dtype=np.float64).reshape(3))
    return np.asarray(grid.step_matrix, dtype=np.float64).reshape(3, 3)


def build_box_local_grids(
    positions: object,
    rc_by_species: object,
    species_index: object,
    mesh_shape: object,
    mesh_spacing: object,
    cell_lengths: object,
    box_refine_by_species: NDArray[np.int64],
    box_margin: float,
    cell: object = None,
) -> list[BoxLocalGrid]:
    """构建盒自有格点几何（纯几何、无波函数；ADR-0064 D2；ADR-0085 D8 非正交）。

    消费 :func:`adm.scf.atom_box.build_atom_boxes` 的同一几何语义（每原子一盒的 ``rc`` 与
    原子中心 ``τ_a``），但格点自有：``h_a = dx/s``、原点吸附到加密格点、尺寸 5-smooth、半宽
    覆盖 ``rc + margin`` 球（含吸附偏移）。``cell`` 给非对角非奇异晶格矩阵 ⇒ 盒为沿 ``a_j``
    的平行六面体（分数步长 ``du_j = 1/(s·ngrid_j)``、步进矢量 ``v_j = du_j·cell[j,:]``、
    分数原点吸附到精化网格节点）；``cell`` 省略或严格对角 ⇒ 沿用现役正交式（逐位不变）。

    Args:
        positions: (natom, 3) 原子位置（Bohr）。
        rc_by_species: (nspecies,) 每物种截断半径（Bohr）。
        species_index: (natom,) 每原子物种号（取值域 = ``rc_by_species`` 下标）。
        mesh_shape: 全局网格形状 ``(nx, ny, nz)``。
        mesh_spacing: 全局格距元数据 ``(dx, dy, dz)``（Bohr）。
        cell_lengths: 晶胞长 ``(Lx, Ly, Lz)``（Bohr）；须等于 ``mesh_shape × mesh_spacing``。
        box_refine_by_species: (nspecies,) int64 公度加密倍数 s ≥ 1（已由
            :func:`resolve_box_declarations` 解析）。
        box_margin: 盒半宽余量（Bohr，≥ 0；已解析）。
        cell: 可选 ``(3, 3)`` 晶格矩阵（行 = 晶格矢量 ``a_j``；非奇异）。

    Returns:
        ``List[BoxLocalGrid]``：顺序与 ``positions`` 行序一致（第 a 项 ``atom_index = a``）。

    Raises:
        ValueError: 形状不符、物种号越界、胞长与网格不自洽、rc 非正、refine 长度不符、
            晶格奇异。
    """
    from .atom_box import _as_lengths, _as_shape, _as_spacing  # noqa: PLC0415（避开导入环）

    sites = np.asarray(positions, dtype=np.float64)
    if sites.ndim != 2 or sites.shape[1] != 3:
        raise ValueError(f"positions must be (natom, 3), got {sites.shape}")
    natom = int(sites.shape[0])
    species = np.asarray(species_index).reshape(-1)
    if species.size != natom:
        raise ValueError(f"species_index 长度 {species.size} != natom {natom}")
    radii = np.asarray(rc_by_species, dtype=np.float64).reshape(-1)
    if species.size and (int(species.min()) < 0 or int(species.max()) >= radii.size):
        raise ValueError(f"species_index 越界：取值范围须在 [0, {radii.size})")
    shape = _as_shape(mesh_shape)
    spacing = _as_spacing(mesh_spacing)
    lengths = _as_lengths(cell_lengths)
    extent = spacing * np.asarray(shape, dtype=np.float64)
    if not np.allclose(extent, lengths, rtol=0.0, atol=1e-10):
        raise ValueError(
            f"mesh_spacing × mesh_shape = {extent.tolist()} 须等于 cell_lengths "
            f"{lengths.tolist()}（网格须覆盖整胞）"
        )
    refine = np.asarray(box_refine_by_species, dtype=np.int64).reshape(-1)
    if refine.size != radii.size:
        raise ValueError(
            f"box_refine_by_species 长度 {refine.size} != nspecies {radii.size}"
        )
    matrix: NDArray[np.float64] | None = None
    if cell is not None:
        candidate = np.asarray(cell, dtype=np.float64).reshape(3, 3)
        if not np.all(np.isfinite(candidate)) or float(np.linalg.det(candidate)) == 0.0:
            raise ValueError("cell 须为有限非奇异 3×3 晶格矩阵（行 = 晶格矢量）")
        if not np.all(candidate == np.diag(np.diag(candidate))):
            matrix = candidate
    inverse = None if matrix is None else np.linalg.inv(matrix)
    normals = None if inverse is None else np.linalg.norm(inverse, axis=0)
    grid_counts = np.asarray(shape, dtype=np.float64)
    grids: list[BoxLocalGrid] = []
    for site in range(natom):
        kappa = int(species[site])
        rc = float(radii[kappa])
        if rc <= 0.0:
            raise ValueError(f"物种 {kappa} 的截断半径须为正，收到 {rc}")
        center = sites[site].copy()
        if matrix is None:
            step = spacing / float(refine[kappa])
            # 原子中心吸附到加密格点（half-up，确定性）：盒点与全局加密网格公度。
            snapped = np.floor(center / step + 0.5) * step
            offset = np.abs(center - snapped)
            dims = calc_box_grid_shape(rc + float(box_margin) + offset, step)
            halfwidth = dims.astype(np.float64) * step * 0.5
            origin = snapped - (dims // 2).astype(np.float64) * step
            grids.append(
                BoxLocalGrid(
                    atom_index=site,
                    center=center,
                    rc=rc,
                    origin=origin,
                    spacing=step,
                    shape=dims,
                    halfwidth=halfwidth,
                    step_matrix=np.diag(step).copy(),
                    anchor_center=origin + (dims // 2).astype(np.float64) * step,
                )
            )
            continue
        assert inverse is not None and normals is not None
        fractional_step = 1.0 / (float(refine[kappa]) * grid_counts)
        fractional_center = center @ inverse
        snapped_index = np.floor(fractional_center / fractional_step + 0.5)
        snap_offset = np.abs(fractional_center - snapped_index * fractional_step)
        # 垂直半厚度目标（Bohr）= rc + margin + 吸附垂直偏移 ⇒ 换算分数半宽 hf = 目标·||inv_cell[:,j]||
        target = (rc + float(box_margin) + snap_offset / normals) * normals
        counts: list[int] = []
        for axis in range(3):
            count = max(3, 2 * int(np.floor(target[axis] / fractional_step[axis])) + 1)
            while 0.5 * (count - 1) * fractional_step[axis] < target[axis]:
                count += 2
            counts.append(count)
        dims = np.asarray(counts, dtype=np.int64)
        fractional_origin = (snapped_index - (dims - 1) // 2) * fractional_step
        origin = fractional_origin @ matrix
        step_matrix = fractional_step[:, None] * matrix
        halfwidth = 0.5 * (dims - 1).astype(np.float64) * fractional_step / normals
        anchor = origin + (dims // 2).astype(np.float64) @ step_matrix
        grids.append(
            BoxLocalGrid(
                atom_index=site,
                center=center,
                rc=rc,
                origin=origin,
                spacing=np.linalg.norm(step_matrix, axis=1),
                shape=dims,
                halfwidth=halfwidth,
                step_matrix=step_matrix,
                anchor_center=anchor,
                fractional_step=fractional_step,
            )
        )
    return grids


def grid_points(
    origin: object, spacing: object, shape: object, step_matrix: object
) -> NDArray[np.float64]:
    """单个盒的绝对点坐标 ``(npts, 3)``（C-order，``i3`` 最快）——**唯一盒点生成实现**。

    严格对角步进矩阵（正交分支）沿用逐轴笛卡尔式 ``origin[a] + i·spacing[a]``（逐位不变）；
    非对角（非正交平行六面体）用 ``origin + Σ_j i_j·v_j``（``v_j`` = ``step_matrix`` 行 j）。
    """
    counts = [int(value) for value in shape]
    base = np.asarray(origin, dtype=np.float64).reshape(3)
    steps = np.asarray(spacing, dtype=np.float64).reshape(3)
    matrix = np.asarray(step_matrix, dtype=np.float64).reshape(3, 3)
    if np.all(matrix == np.diag(np.diag(matrix))):
        axes = [base[axis] + np.arange(counts[axis]) * steps[axis] for axis in range(3)]
        mesh_x, mesh_y, mesh_z = np.meshgrid(axes[0], axes[1], axes[2], indexing="ij")
        return np.stack(
            [mesh_x.ravel(order="C"), mesh_y.ravel(order="C"), mesh_z.ravel(order="C")], axis=1
        )
    index_x, index_y, index_z = np.meshgrid(
        np.arange(counts[0], dtype=np.float64),
        np.arange(counts[1], dtype=np.float64),
        np.arange(counts[2], dtype=np.float64),
        indexing="ij",
    )
    points = (
        base.reshape(1, 3)
        + index_x.reshape(-1, 1) * matrix[0]
        + index_y.reshape(-1, 1) * matrix[1]
        + index_z.reshape(-1, 1) * matrix[2]
    )
    return np.ascontiguousarray(points)


def _box_points(grid: BoxLocalGrid) -> NDArray[np.float64]:
    """盒点绝对坐标 ``(npts, 3)``（C-order，``i3`` 最快；委托 :func:`grid_points`）。"""
    return grid_points(grid.origin, grid.spacing, grid.shape, grid_step_matrix(grid))


def _local_deltas(grid: BoxLocalGrid) -> NDArray[np.float64]:
    """盒点到**原子中心** ``τ_a`` 的位移 (npts, 3)（C-order，z 最快）。"""
    return _box_points(grid) - np.asarray(grid.center, dtype=np.float64).reshape(1, 3)


def calc_local_grid_mask(
    mask: object, mesh: object, grids: Sequence[BoxLocalGrid]
) -> tuple[NDArray[np.float64], ...]:
    """把径向 mask 表插值到各盒**自有格点**（同一三次样条与 ``r ≤ rc`` 截断口径）。

    与 :func:`adm.scf.atom_box.build_mask` 共用同一径向表、同一
    样条边界条件与同一 ``np.where(r ≤ rc, spline(r), 0)`` 截断——**禁第二套 mask 径向实现**；
    差别只在采样点集（自有格点半径 ``|r_p − τ_a|``，C-order z 最快，而不是旧全局子集下标）。

    Args:
        mask: :func:`adm.scf.atom_box.build_mask` 的返回（径向表，长度 = ``mesh`` 长度）。
        mesh: 与该 mask 表对应的径向网格（Bohr）。
        grids: 盒自有格点列表（顺序即返回元组顺序）。

    Returns:
        逐盒 ``(npts,)`` 数组的元组（``npts = prod(shape)``）。

    Raises:
        ValueError: ``mask`` 与 ``mesh`` 长度不符、``mesh`` 长度 < 4 或非严格递增。
    """
    from adm.math.spline import CubicSpline1D  # noqa: PLC0415（避开模块顶层导入环风险）

    from .atom_box import _SPLINE_BOUNDARY  # noqa: PLC0415（同一径向样条边界条件）

    nodes = np.asarray(mesh, dtype=np.float64).reshape(-1)
    table = np.asarray(mask, dtype=np.float64).reshape(-1)
    if nodes.size != table.size:
        raise ValueError(f"mask 长度 {table.size} != mesh 长度 {nodes.size}")
    if nodes.size < 4 or not np.all(np.diff(nodes) > 0.0):
        raise ValueError("mesh 须严格递增且长度 ≥ 4（三次样条插值需要）")
    spline = CubicSpline1D(nodes, table, boundary=_SPLINE_BOUNDARY)
    sampled: list[NDArray[np.float64]] = []
    for grid in grids:
        radii = np.linalg.norm(_local_deltas(grid), axis=1)
        # m(r > rc) 严格为 0：对表外推段显式兜底（同一截断口径）。
        sampled.append(np.where(radii <= grid.rc, spline.evaluate(radii), 0.0))
    return tuple(sampled)
