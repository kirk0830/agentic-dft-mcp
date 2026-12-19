"""原子小盒（atom-box）实空间局域计算核心（ADR-0058 D1 Layer 1-4，wave-18/A2+A3）。

三层核心 + Layer 4a 的 vkb 注入（自下而上）：

0. :func:`hpsi_with_small_box_vkb` —— Layer 4a（wave-18/A3）：把 ``l > 0`` 通道的小盒投影
   ⟨β_i|ψ⟩ 经 :func:`adm.scf.hamiltonian.hpsi_kb_blocks` 的 ``becp_input`` 注入缝塞进既有
   KB 收缩（``C·becp`` 与 ``P·x/Ω`` 不改）；``l = 0`` 通道仍走倒空间投影子（下条 dispatcher
   把 ``l = 0`` 留给局域算符路径）。

1. :func:`build_mask` —— Wang mask 数值构造（PRB 64, 201107(R), 2001）：一次性径向表，
   把投影子/局域势的实空间作用截断到 ``r_c``；``m(r > r_c) = 0`` 严格成立，故原子移动时
   进出截断球的格点权重从零连续起步（无能量抖动），代价是 q 空间非严格截断。
2. :class:`AtomBox` / :func:`build_atom_boxes` —— 小盒几何（纯数据）：哪些全局格点落在某个
   原子的 ``r_c`` 球内、周期镜像偏移、均匀求积权重 ΔV。
3. :func:`atom_box_apply` —— 计算核心（dispatcher pattern）：入口**只做分支判断**，
   ``l_channels == [0]`` 走 :func:`_atom_box_local_multiply`（V_sr·ψ 实空间场乘积），
   全 l>0 走 :func:`_atom_box_project_channels`（⟨β_i|ψ⟩ 投影到各 l 通道），其余走
   :func:`_atom_box_mixed_channels`（组合前两者，不重写算式）。

**核心数据流（两条路径都显式写出）**：G 系数 → scatter 到全网格（球外显式补零）→ 逆 FFT
（:func:`adm.scf.planewave.fft_g_to_grid`）→ 实空间 ``u(r) = Σ_G ψ_G e^{iG·r}``（本仓库
u_k gauge：逆变换不带 ``1/√Ω``）→ 取盒格点。盒格点是**全局 C-order 展平下标**（与
``sphere_index`` 同口径），故无需任何布局转换。

**阶段 A 边界**（ADR-0058 A4）：只支持正交胞 + Γ 点（k=0）+ 串行 threads 轨。非正交胞的
周期镜像、MPI 分片、k≠0 相位留阶段 B/C。

**约定与单位**（RULES §5，Hartree / Bohr）：

- 格点坐标 ``r_i = (ix·dx, iy·dy, iz·dz)``（0 ≤ ix < ngrid_x），C-order 展平下标
  ``(ix·ny + iy)·nz + iz`` —— 与 :func:`adm.scf.planewave.enumerate_planewaves` 的
  ``sphere_index`` 及 ``np.fft`` 的展平口径一致。
- 求积权重 ``ΔV = dx·dy·dz = Ω/npt``：对带限函数，离散和 ``ΔV·Σ_i f_i g_i`` 精确等于连续积分
  （Wang 文献首个公式；抗混叠 padded 网格保证 ``|G_i−G_j| ≤ 2G_max`` 不折叠）。
- 投影子实空间值 ``β_{lζ}(r)·Y_lm(r̂)`` 由 :func:`calc_beta_values` 用**三次样条**
  （ADR-0058 D2，``adm.math.spline``）插值 pwproj 径向表得到；禁绕过该插值（不做「G→R 取 β」
  的替代路径）。
- 通道列序（投影输出 = ``box_values`` 的原序）：**box 升序 → 盒内通道升序**。盒内通道由
  :func:`calc_beta_values` 按 ``(ζ 升序, m 升序)`` 铺列（ζ 序即 pwproj 通道表序）。
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from adm.math.spline import CubicSpline1D

from .hamiltonian import hpsi_kb_blocks
from .planewave import fft_g_to_grid
from .spherical_harmonic import calc_real_spherical_harmonic

__all__ = [
    "AtomBox",
    "OperatorDescription",
    "atom_box_apply",
    "build_atom_boxes",
    "build_mask",
    "calc_beta_values",
    "calc_box_radii",
    "calc_mask_values",
    "hpsi_with_small_box_vkb",
]

#: 径向表插值的样条边界条件（节点 ≥ 4 才可用）：not-a-knot 复现全体三次多项式，且与
#: ``scipy.interpolate`` 默认口径一致；两种边界条件的差只在端点区间、远低于插值误差预算。
_SPLINE_BOUNDARY = "not_a_knot"

#: 归一化积分求积的加密倍数（mask 表的 4π∫m r²dr；见 :func:`_mask_volume`）。
_QUADRATURE_REFINE = 16


# --------------------------------------------------------------------------- Layer 1


def build_mask(eta: float, rc: float, mesh: np.ndarray) -> np.ndarray:
    """Wang mask 数值构造（PRB 64, 201107(R), 2001）——一次性径向表。

    Minimize ``O = ∫_η^{πM} |m_n(q')|² q'² dq'``（``m_n(q')`` 是 ``m_n(x)`` 的径向 FT，
    ``x = r/r_c``，``q' = q·r_c``）在 3D 归一化约束下：等价于对称矩阵
    :func:`_penalty_matrix` 的最小本征值问题，本征向量即 ``m_n(x_i)·x_i``。按下式取 ``m_n``
    后再把它归一化为 ``∫ m(r) d³r = 1``（规模是任意约定：``w_m'·m`` 在 ``m`` 的整体缩放下不变，
    见 Wang Eq. 4）。

    Args:
        eta: ``η = q_c·r_c``（推荐 15，统一适配所有 Ecut 与 r_c；文献实测 η=15 时
            ``|m_n(q' > η)|`` 降到 ~1e-6 量级）。
        rc: 截断半径 ``r_c``（Bohr），``m(r > r_c) = 0`` 严格成立。
        mesh: 径向网格 r（Bohr），长度 M（推荐 M=200；须严格递增且 > 0）。网格点 r ≤ rc
            参与本征值问题（``x_i = r_i/r_c``），r > rc 的点返回严格 0。归一化积分覆盖
            ``mesh`` 在 ``≤ rc`` 段所覆盖的区间，故推荐 ``mesh = rc·arange(1, M+1)/M``（末端
            正好落在 rc）。

    Returns:
        ``m(r)``，与 ``mesh`` 同长同形的 float64 数组：``r ≤ rc`` 为正的平滑 mask 值，
        ``r > rc`` 严格为 0。

    Raises:
        ValueError: ``mesh`` 非一维/长度 < 4/非严格递增/含非正值，``rc`` 或 ``eta`` 非正，
            或 ``mesh`` 全在 ``rc`` 之外。

    Note:
        本征值问题的约束是 ``‖m_n(x_i)·x_i‖₂ = 1``（该约束让问题成为本征值问题，与文献一致）；
        3D 归一化 ``∫ m d³r = 1`` 是其后确定整体规模的**约定**（由 :func:`_mask_volume` 施加）。
    """
    radii = np.asarray(mesh, dtype=np.float64)
    if radii.ndim != 1 or radii.size < 4:
        raise ValueError(f"mesh 须为一维径向网格且长度 ≥ 4（样条插值/求积需要），收到 {radii.shape}")
    if not np.all(np.diff(radii) > 0.0) or float(radii[0]) <= 0.0:
        raise ValueError("mesh 须严格递增且全为正值（r 为 Bohr 半径）")
    if float(rc) <= 0.0 or float(eta) <= 0.0:
        raise ValueError(f"rc 与 eta 须为正，收到 rc={rc}, eta={eta}")
    covered = radii <= float(rc)
    if not np.any(covered):
        raise ValueError(f"mesh 全部落在 rc={rc} 之外，无法构造 mask")
    nodal = radii[covered]
    scaled = nodal / float(rc)
    eigenvector = np.linalg.eigh(_penalty_matrix(scaled, float(eta), np.pi * scaled.size))[1][:, 0]
    values = eigenvector / scaled
    # 除以 3D 体积积分：既归一化（∫m d³r = 1）又把本征向量的任意符号钉成正号。
    values = values / _mask_volume(values, nodal)
    mask = np.zeros_like(radii)
    mask[covered] = values
    return mask


def _penalty_matrix(x: np.ndarray, eta: float, upper: float) -> np.ndarray:
    """``O`` 的对称矩阵元（Wang Eq. 7 的解析积分，一般节点间距也成立）。

    ``A_ij = ∫_η^{upper} sin(q'x_i) sin(q'x_j) dq'``，解析式::

        ½[(sin(x₋·upper)/x₋ − sin(x₊·upper)/x₊) − (sin(x₋·η)/x₋ − sin(x₊·η)/x₊)]

    ``x± = x_i ± x_j``，``x₋ = 0``（对角）处取解析极限 ``sin(x₋·a)/x₋ → a``。节点取
    ``x_i = i/M``、``upper = πM`` 时 ``sin(x₊·upper) = sin(π(i+j)) = 0``，
    ``sin(x₋·upper) = sin(π(i−j)) = 0``（i≠j），退化为文献 Eq. 7 方括号与 ``½`` 因子。
    """
    total = x[:, None] + x[None, :]
    diff = x[:, None] - x[None, :]
    return 0.5 * (_sin_over(diff, upper) - _sin_over(total, upper)
                  - _sin_over(diff, eta) + _sin_over(total, eta))


def _sin_over(x: np.ndarray, scale: float) -> np.ndarray:
    """``sin(scale·x)/x``，在 ``x = 0`` 处取解析极限 ``scale``。"""
    zero = x == 0.0
    safe = np.where(zero, 1.0, x)
    return np.where(zero, scale, np.sin(scale * safe) / safe)


def _mask_volume(values: np.ndarray, radii: np.ndarray) -> float:
    """``4π∫ m(r) r² dr``：把表加密后梯形求积（r² 在两端归零，端点外推不影响积分）。

    加密走 :class:`adm.math.spline.CubicSpline1D`（A1 基础设施），故不依赖网格等距，
    也不受网格点梯形求积的 O(h²) 截断误差影响（M=200 时与 Simpson 参照差 < 1e-10）。
    """
    spline = CubicSpline1D(radii, values, boundary=_SPLINE_BOUNDARY)
    dense = np.linspace(0.0, float(radii[-1]), _QUADRATURE_REFINE * radii.size)
    return float(np.trapezoid(4.0 * np.pi * spline.evaluate(dense) * dense * dense, dense))


# --------------------------------------------------------------------------- Layer 2


@dataclass(frozen=True, eq=False)
class AtomBox:
    """原子小盒描述（纯数据、无计算；ADR-0058 D1 Layer 2）。

    Attributes:
        atom_index: 原子号（``positions`` 行号）。
        center: (3,) 原子位置 ``τ_a``（Bohr，原样不折回胞内）。
        rc: 截断半径（Bohr）。
        grid_indices: (npts,) int64，**全局 C-order 展平下标**（升序去重；与
            ``sphere_index`` 同口径）。
        periodic_images: 逐项 (3,) int64 周期镜像偏移（晶格矢量整数系数，正交胞假设）——
            只含真正落在胞内的镜像球（即给 ``grid_indices`` 供点的那些）；格点到原子的距离
            取这些镜像中的**最近**者（:func:`calc_box_radii`）。
        quadrature_weights: (npts,) 求积权重（均匀 ΔV = dx·dy·dz）。
    """

    atom_index: int
    center: np.ndarray
    rc: float
    grid_indices: np.ndarray
    periodic_images: tuple[np.ndarray, ...]
    quadrature_weights: np.ndarray


def build_atom_boxes(
    positions: np.ndarray,
    rc_by_species: np.ndarray,
    species_index: np.ndarray,
    mesh_shape: tuple[int, int, int],
    mesh_spacing: tuple[float, float, float],
    cell_lengths: tuple[float, float, float],
) -> list[AtomBox]:
    """构建原子小盒几何（纯几何、无波函数；ADR-0058 D1 Layer 2）。

    阶段 A 限制：正交胞 + Γ 点（k=0）；非正交胞通用处理留阶段 B。

    Args:
        positions: (natom, 3) 原子位置（Bohr）。
        rc_by_species: (nspecies,) 每物种截断半径（Bohr）。
        species_index: (natom,) 每原子的物种号（取值域 = ``rc_by_species`` 下标）。
        mesh_shape: 全局网格形状 ``(nx, ny, nz)``。
        mesh_spacing: 格距 ``(dx, dy, dz)``（Bohr）。
        cell_lengths: 晶胞长 ``(Lx, Ly, Lz)``（Bohr，正交胞假设）；须等于
            ``mesh_shape × mesh_spacing``（网格覆盖整胞，否则周期边界不自洽 → 报错）。

    Returns:
        ``List[AtomBox]``：顺序与 ``positions`` 行序一致（第 a 项 ``atom_index = a``）。

    Raises:
        ValueError: 形状不符、物种号越界、胞长与网格不自洽（或非正交）、rc 非正。

    Note:
        周期镜像：对每个原子枚举所有「球与胞有交集」的晶格偏移 ``n ∈ Z³``
        （图像中心 ``τ_a + n·L``），逐图像取球内格点后按展平下标**去重**（同一格点被同原子的
        两个镜像球同时罩住时只计一次；阶段 A 不累加多镜像贡献——要求 ``rc ≤ min(L)/2`` 时
        每格点至多一个镜像，即小盒驻留的相称条件）。
    """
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
    cell_volume = float(np.prod(spacing))
    boxes: list[AtomBox] = []
    for site in range(natom):
        rc = float(radii[int(species[site])])
        if rc <= 0.0:
            raise ValueError(f"物种 {int(species[site])} 的截断半径须为正，收到 {rc}")
        center = sites[site].copy()
        images = _periodic_images(center, rc, lengths)
        indices = _box_indices(center, rc, images, shape, spacing, lengths)
        boxes.append(
            AtomBox(
                atom_index=site,
                center=center,
                rc=rc,
                grid_indices=indices,
                periodic_images=images,
                quadrature_weights=np.full(indices.size, cell_volume, dtype=np.float64),
            )
        )
    return boxes


def _periodic_images(center: np.ndarray, rc: float, lengths: np.ndarray) -> tuple[np.ndarray, ...]:
    """枚举「球与胞有交集」的周期镜像偏移（3D 整数向量，升序）。"""
    ranges = []
    for axis in range(3):
        low = int(np.floor((-center[axis] - rc) / lengths[axis]))
        high = int(np.ceil((lengths[axis] - center[axis] + rc) / lengths[axis]))
        ranges.append(range(low, high + 1))
    images: list[np.ndarray] = []
    for triple in itertools.product(*ranges):
        shift = np.asarray(triple, dtype=np.int64)
        image_center = center + shift * lengths
        if np.all(image_center + rc > 0.0) and np.all(image_center - rc < lengths):
            images.append(shift)
    return tuple(images)


def _box_indices(
    center: np.ndarray,
    rc: float,
    images: tuple[np.ndarray, ...],
    shape: tuple[int, int, int],
    spacing: np.ndarray,
    lengths: np.ndarray,
) -> np.ndarray:
    """盒内格点的展平下标（各镜像球内格点之并，升序去重）。"""
    parts = [
        _sphere_indices(center + shift * lengths, rc, shape, spacing) for shift in images
    ]
    parts = [part for part in parts if part.size]
    if not parts:
        return np.empty(0, dtype=np.int64)
    return np.unique(np.concatenate(parts))


def _sphere_indices(
    image_center: np.ndarray, rc: float, shape: tuple[int, int, int], spacing: np.ndarray
) -> np.ndarray:
    """单个球（给定中心、自旋无关）内的展平网格下标：包围盒逐轴取模 → 逐点距离筛。

    包围盒用 ``floor``/``ceil`` 向两侧各多取一点（保守），精确筛由 ``|r − c| < rc`` 完成；
    逐轴取模即正交胞的周期卷绕（镜像格点不重复计数由 :func:`_box_indices` 的 ``unique`` 兜底）。
    """
    nx, ny, nz = shape
    low = np.floor((image_center - rc) / spacing).astype(int)
    high = np.ceil((image_center + rc) / spacing).astype(int)
    grid_x = np.arange(low[0], high[0] + 1) % nx
    grid_y = np.arange(low[1], high[1] + 1) % ny
    grid_z = np.arange(low[2], high[2] + 1) % nz
    index_x, index_y, index_z = np.meshgrid(grid_x, grid_y, grid_z, indexing="ij")
    flat = ((index_x * ny + index_y) * nz + index_z).ravel()
    coordinates = np.stack(
        [index_x.ravel() * spacing[0], index_y.ravel() * spacing[1], index_z.ravel() * spacing[2]],
        axis=1,
    )
    inside = np.linalg.norm(coordinates - image_center, axis=1) < rc
    return flat[inside].astype(np.int64)


# --------------------------------------------------------------------------- 盒格点几何与取值


def calc_box_radii(
    box: AtomBox,
    mesh_shape: tuple[int, int, int],
    mesh_spacing: tuple[float, float, float],
    cell_lengths: tuple[float, float, float],
) -> np.ndarray:
    """盒格点到原子的距离 r（Bohr），顺序与 ``box.grid_indices`` 一致（最近周期镜像）。"""
    _delta, radii = _box_displacements(box, mesh_shape, mesh_spacing, cell_lengths)
    return radii


def calc_mask_values(
    mask: np.ndarray,
    mesh: np.ndarray,
    boxes: list[AtomBox],
    mesh_shape: tuple[int, int, int],
    mesh_spacing: tuple[float, float, float],
    cell_lengths: tuple[float, float, float],
) -> tuple[np.ndarray, ...]:
    """把径向 mask 表插值到各盒格点（:class:`adm.math.spline.CubicSpline1D`，禁线性插值）。

    结果直接可用作 ``OperatorDescription.mask``（``apply_mask=True`` 时由核心逐点乘进算子值）。

    Args:
        mask: :func:`build_mask` 的返回（径向表，长度 = ``mesh`` 长度）。
        mesh: 与该 mask 表对应的径向网格（Bohr）。
        boxes: 小盒列表（顺序即返回元组顺序）。
        mesh_shape / mesh_spacing / cell_lengths: 全局网格几何（同 :func:`build_atom_boxes`）。

    Returns:
        逐盒 ``(npts,)`` 数组的元组（``npts = box.grid_indices.size``）。

    Raises:
        ValueError: ``mask`` 与 ``mesh`` 长度不符、``mesh`` 长度 < 4 或非严格递增。
    """
    nodes = np.asarray(mesh, dtype=np.float64).reshape(-1)
    table = np.asarray(mask, dtype=np.float64).reshape(-1)
    if nodes.size != table.size:
        raise ValueError(f"mask 长度 {table.size} != mesh 长度 {nodes.size}")
    if nodes.size < 4 or not np.all(np.diff(nodes) > 0.0):
        raise ValueError("mesh 须严格递增且长度 ≥ 4（三次样条插值需要）")
    spline = CubicSpline1D(nodes, table, boundary=_SPLINE_BOUNDARY)
    sampled = []
    for box in boxes:
        radii = calc_box_radii(box, mesh_shape, mesh_spacing, cell_lengths)
        # m(r > rc) 严格为 0：盒内点本就 r < box.rc，此处对表外推段显式兜底。
        sampled.append(np.where(radii <= box.rc, spline.evaluate(radii), 0.0))
    return tuple(sampled)


def calc_beta_values(
    session: object,
    boxes: list[AtomBox],
    species_index: np.ndarray,
    l_channels: list[int],
) -> dict[int, tuple[np.ndarray, ...]]:
    """pwproj 径向表 → 盒格点上的 ``β_{lζ}(r)·Y_lm(r̂)``（**三次样条**插值，ADR-0058 D2）。

    返回结构可直接放进 ``OperatorDescription.box_values``（l>0 部分）。径向表取自 session 的
    驻留面（``pwproj_radial`` / ``pwproj_grid_radius`` / ``pwproj_angular_momenta``，即
    25c/25e 已落的 F 组）；表存 ``r·f(r)``（r× 约定），先除以节点 r 得 ``β(r)`` 再插值 ——
    于是格点正好落在原子中心（``r = 0``）也有定义。

    Args:
        session: ``adm.session.Session``（阶段 A 仅串行 threads 轨）。
        boxes: 小盒列表（顺序即返回元组顺序）。
        species_index: (natom,) 每原子的物种号（须与 session 建表时的物种序一致）。
        l_channels: 需要的角动量通道（如 ``[1]`` 或 ``[0, 1]``）；物种没有该 l 的通道时该盒
            返回 ``(0, npts)`` 的空列块（不报错）。

    Returns:
        ``{l: (box_a 的 (n_chan_a, npts_a) 数组, ...)}``；盒内列序 = pwproj 通道表序（ζ 升序），
        每通道内 ``m = −l..+l`` 升序 —— 与 ``adm.scf.pwproj.calc_pwproj`` 的 m 序一致。
        ``n_chan_a = n_zeta_a(l)·(2l+1)``。

    Raises:
        ValueError: ``species_index`` 长度与盒子（原子数）不符，或 session 未备好 pwproj 表。
    """
    species = np.asarray(species_index).reshape(-1)
    channels = sorted({int(value) for value in l_channels})
    if any(value < 0 for value in channels):
        raise ValueError(f"l_channels 须为非负整数，收到 {list(l_channels)}")
    if boxes and max(box.atom_index for box in boxes) >= species.size:
        raise ValueError(
            f"species_index 长度 {species.size} 覆盖不到盒的原子号 "
            f"{max(box.atom_index for box in boxes)}"
        )
    shape, spacing, lengths = _session_grid(session)
    splines: dict[int, tuple[object, np.ndarray]] = {}
    values: dict[int, list[np.ndarray]] = {value: [] for value in channels}
    for box in boxes:
        kappa = int(species[box.atom_index])
        if kappa not in splines:
            splines[kappa] = _species_splines(session, kappa)
        spline, momenta = splines[kappa]
        delta, radii = _box_displacements(box, shape, spacing, lengths)
        unit = _unit_vectors(delta, radii)
        tables = spline.evaluate_vector_batch(radii)  # 逐通道 β(r)（表已除过节点 r）
        for angular in channels:
            rows = []
            for channel in np.flatnonzero(momenta == angular):
                beta = np.asarray(tables[int(channel)])
                for magnetic in range(-angular, angular + 1):
                    rows.append(beta * calc_real_spherical_harmonic(angular, magnetic, unit))
            values[angular].append(
                np.stack(rows, axis=0) if rows else np.empty((0, radii.size), dtype=np.float64)
            )
    return {angular: tuple(blocks) for angular, blocks in values.items()}


def _species_splines(session: object, kappa: int) -> tuple[object, np.ndarray]:
    """物种 ``kappa`` 的径向函数族样条（向量值：多通道共用同一径向网格）+ 通道角动量表。

    径向表存 ``f(r) = r·β(r)``；``r[0] > 0`` 时直接 ``f(r_i)/r_i`` 得节点 β 值（逐位不变）。
    ``r[0] = 0``（ONCV/PseudoDojo 合法网格）时 ``f(0) = 0``，首点 ``f/r`` 是 0/0 → NaN 并
    污染整条样条；由 l'Hôpital（双轨同口径，C++ 镜像见 ``server/box_kernels.cpp`` 的
    ``build_species_spline``）::

        β(0) = lim_{r→0} f(r)/r = lim_{r→0} (f(r) − f(0))/(r − 0) = f'(0),

    首点取 ``f`` 表的三次样条（同节点、同 NOT_A_KNOT）在 r=0 的导数；``l ≥ 1`` 时
    ``f(r) ~ r^{l+1}`` ⇒ 解析极限 f'(0)=0（离散样条留 O(h) 小量，不特判）。导数取值复用
    ``CubicSpline1D`` 端点线性外推语义（``x < nodes[0]`` 时 ``f(x)=f(0)+f'(0)·x``）：
    取 ``x = -1`` 得 ``f'(0) = f(0) − f(-1)``。
    """
    nodes = np.asarray(session.pwproj_grid_radius(kappa), dtype=np.float64).reshape(-1)
    momenta = np.asarray(session.pwproj_angular_momenta(kappa)).reshape(-1)
    flat = np.asarray(session.pwproj_radial(kappa), dtype=np.float64).reshape(-1)
    if nodes.size >= 4 and momenta.size and flat.size % nodes.size == 0:
        blocks = flat.reshape(-1, nodes.size)
        if blocks.shape[0] != momenta.size:
            raise ValueError(
                f"物种 {kappa} 的 pwproj_radial 通道数 {blocks.shape[0]} != 角动量表长度 "
                f"{momenta.size}"
            )
        if nodes[0] != 0.0:
            channels = [block / nodes for block in blocks]
        else:
            table_spline = CubicSpline1D.vector_valued(nodes, blocks, boundary=_SPLINE_BOUNDARY)
            below = table_spline.evaluate_vector_batch(np.array([-1.0], dtype=np.float64))
            channels = [np.concatenate(([block[0] - value[0]], block[1:] / nodes[1:]))
                        for block, value in zip(blocks, below, strict=True)]
        spline = CubicSpline1D.vector_valued(nodes, channels, boundary=_SPLINE_BOUNDARY)
        return spline, momenta
    raise ValueError(
        f"物种 {kappa} 的 pwproj 径向表不可用（grid_radius 长度 {nodes.size}、通道 {momenta.size}、"
        f"radial 长度 {flat.size}）：请先 init_pwproj_tables"
    )


# --------------------------------------------------------------------------- Layer 3


@dataclass(frozen=True, eq=False)
class OperatorDescription:
    """算子描述（纯数据；ADR-0058 D1 Layer 3 的输入契约，核心本身**算子无关**）。

    Attributes:
        l_channels: 通道角动量表。``[0]`` = 局域算子（V_sr，走实空间场乘积）；全 ``> 0`` =
            非局域投影子（走 ⟨β_i|ψ⟩ 投影）；同时含 0 与 l>0 = 混合（两条实现各跑一次再合并）。
            （阶段 A 约定 ``0`` 专指局域算子，见 :func:`atom_box_apply` 的分支口径。）
        box_values: ``{l: (逐盒的数块, ...)}``，数块顺序对齐 ``boxes``、列顺序即投影输出列序：

            - 每块 ``(n_chan, npts)``（``n_chan = 1`` 时也接受 ``(npts,)``），``npts =
              box.grid_indices.size``；
            - ``l = 0``：该盒格点上的算符值（如 V_sr(r) 的采样）——**局域乘路径要求每盒恰好
              1 列**；
            - ``l > 0``：该盒格点上的 ``β_{lζ}(r)·Y_lm(r̂)``（由 :func:`calc_beta_values` 给出）。

            mask 可以已经折进这些值里（Wang Eq. 4 的 ``w_m'·m`` 口径）——那时不要再开
            :attr:`apply_mask`，否则重复乘一次。
        apply_mask: 是否把 :attr:`mask` 逐点乘进算子值。
        mask: ``apply_mask=True`` 时必给的逐盒 ``(npts,)`` 掩码采样（:func:`calc_mask_values`
            的输出）。

    Note:
        形状/缺失校验不发生在本数据类，而在 :func:`atom_box_apply` 消费时（见
        :func:`_box_values` / :func:`_box_masks`）。
    """

    l_channels: list[int]
    box_values: dict[int, tuple[np.ndarray, ...]]
    apply_mask: bool = False
    mask: tuple[np.ndarray, ...] | None = None


def atom_box_apply(
    operator_description: OperatorDescription,
    boxes: list[AtomBox],
    wfn_g: np.ndarray,
    session: object,
) -> dict[str, object]:
    """小盒计算核心入口（**dispatcher only**：只按 ``l_channels`` 分支，不做数值计算）。

    Args:
        operator_description: 算子描述（见 :class:`OperatorDescription`）。
        boxes: 小盒列表（:func:`build_atom_boxes` 的输出）。
        wfn_g: (nbands, ng) 或 (ng,) 球内 G 系数（``ng = session`` 第 0 个 k 的球内行数）。
        session: ``adm.session.Session``（阶段 A 仅串行 threads 轨 / Γ 点；用到的只有网格几何
            ``ngrid_x/y/z`` 与 ``map_wave(0).g_index_glb`` 的行序）。

    Returns:
        ``{'local_field': (nbands, npt) complex128}``（l=0 路径；全网格 C-order 实空间场）、
        ``{'projections': {l: (nbands, n_proj_l) complex128}}``（l>0 路径；
        ``n_proj_l = Σ_box n_chan_box``）、或两者合并（混合通道）。一维 ``wfn_g`` 入参时
        相应维度被 squeeze 掉（与 :func:`adm.scf.hamiltonian.hpsi_potential` 同口径）。
    """
    channels = [int(value) for value in operator_description.l_channels]
    if channels == [0]:
        return _atom_box_local_multiply(operator_description, boxes, wfn_g, session)
    if channels and all(value > 0 for value in channels):
        return _atom_box_project_channels(operator_description, boxes, wfn_g, session)
    return _atom_box_mixed_channels(operator_description, boxes, wfn_g, session)


def _atom_box_local_multiply(
    operator_description: OperatorDescription,
    boxes: list[AtomBox],
    wfn_g: np.ndarray,
    session: object,
) -> dict[str, object]:
    """l=0 局域路径：``V_sr(r)·ψ(r)`` 的实空间场乘积，写回全局 C-order 场。

    数据流：G 系数 → scatter（球外补零）→ 逆 FFT → u(r) → 对每盒取 ``box.grid_indices``
    的格点值、乘盒格点算符值（及 mask 若开）→ **累加**进全局场（多盒重叠格点相加）。
    """
    field, single = _grid_field(wfn_g, session)
    values = _box_values(operator_description, 0, boxes)
    masks = _box_masks(operator_description, boxes)
    result = np.zeros_like(field)
    for box, block, mask in zip(boxes, values, masks, strict=True):
        if block.shape[0] != 1:
            raise ValueError(
                f"局域乘路径要求 l=0 每盒恰 1 列算符值，盒 {box.atom_index} 收到 {block.shape[0]} 列"
            )
        result[:, box.grid_indices] += (block[0] * mask) * field[:, box.grid_indices]
    return {"local_field": result[0] if single else result}


def _atom_box_project_channels(
    operator_description: OperatorDescription,
    boxes: list[AtomBox],
    wfn_g: np.ndarray,
    session: object,
) -> dict[str, object]:
    """l>0 非局域投影路径：``⟨β_i|ψ⟩ = Σ_{r∈盒} β_i(r)·u(r)·ΔV``（逐 l 通道）。

    数据流与 :func:`_atom_box_local_multiply` 同一条（scatter → 逆 FFT → 取盒格点），差别只在
    盒格点上做的是**求积**（乘 ΔV）而非场乘积，且输出是每个 ``(盒, ζ, m)`` 一列的标量投影。
    """
    field, single = _grid_field(wfn_g, session)
    masks = _box_masks(operator_description, boxes)
    projections: dict[int, np.ndarray] = {}
    for angular in operator_description.l_channels:
        columns: list[np.ndarray] = []
        values = _box_values(operator_description, int(angular), boxes)
        for box, block, mask in zip(boxes, values, masks, strict=True):
            weighted = (block * mask) * box.quadrature_weights[np.newaxis, :]
            overlap = weighted @ field[:, box.grid_indices].T  # (n_chan, nbands)
            columns.append(overlap.T)
        width = sum(column.shape[1] for column in columns)
        stacked = np.concatenate(columns, axis=1) if width else np.empty((field.shape[0], 0))
        projections[int(angular)] = stacked[0] if single else stacked
    return {"projections": projections}


def _atom_box_mixed_channels(
    operator_description: OperatorDescription,
    boxes: list[AtomBox],
    wfn_g: np.ndarray,
    session: object,
) -> dict[str, object]:
    """混合 l 通道：l=0（局域场）与 l>0（投影）分别走各自实现后合并，不重写第二套算式。"""
    channels = [int(value) for value in operator_description.l_channels]
    positive = [value for value in channels if value > 0]
    if 0 not in channels or not positive:
        raise ValueError(
            f"l_channels 须为 [0]、全 >0、或同时含 0 与 l>0；收到 {channels}（空表/非法通道）"
        )
    local = _atom_box_local_multiply(
        _slice_description(operator_description, [0]), boxes, wfn_g, session
    )
    projected = _atom_box_project_channels(
        _slice_description(operator_description, positive), boxes, wfn_g, session
    )
    return {**local, **projected}


def _slice_description(
    operator_description: OperatorDescription, channels: list[int]
) -> OperatorDescription:
    """取 ``l_channels`` 子集的新算子描述（box_values 同步按子集裁剪）。"""
    return OperatorDescription(
        l_channels=[int(value) for value in channels],
        box_values={
            int(value): operator_description.box_values[int(value)]
            for value in channels
            if int(value) in operator_description.box_values
        },
        apply_mask=operator_description.apply_mask,
        mask=operator_description.mask,
    )


# --------------------------------------------------------------------------- Layer 4：vkb 注入

def hpsi_with_small_box_vkb(
    wfn_g: np.ndarray, boxes: list[AtomBox], species_index: np.ndarray,
    kb_projectors: np.ndarray, kb_coupling_blocks: Sequence[np.ndarray],
    kb_coupling_offsets: Sequence[int], volume: float, session: object,
    mapping: object | None = None,
) -> np.ndarray:
    """小盒投影注入既有 ``hpsi_kb`` 流程（ADR-0058 D1 Layer 4a，wave-18/A3）。

    只替 ``becp = P†ψ`` 这一步：``l > 0`` 通道的 becp 由小盒实空间求积给出（:func:`atom_box_apply`
    的投影路径），``l = 0`` 通道仍取倒空间投影子（阶段 A 的 ``l_channels`` 语义把 0 留给局域算符
    路径，见 :func:`atom_box_apply`：``[0]`` = V_sr 场乘积，不是 ⟨β_0|ψ⟩）。两路按 ``mapping`` 的
    **KB 列序**拼成完整 becp 后经 :func:`adm.scf.hamiltonian.hpsi_kb_blocks` 的 ``becp_input``
    注入缝消费——``C·becp`` 与 ``P·x/Ω`` 两步一字不改。

    **不施加 Wang mask**：mask 是为截断不在 ``r_c`` 归零的算符（V_sr / range-separated 局域部）设计
    的，乘进投影子会改掉 ⟨β|ψ⟩ 本身（实测 rc=3.4 Bohr、η=15 下 m(r) 在 β 支撑区内变化 ~8×），
    破坏与倒空间投影子的逐位等价；vkb 投影子已由赝势自带的 ``r_cut`` 归零，无需 mask。

    Args:
        wfn_g: (nbands, ng) 或 (ng,) 球内 G 系数（阶段 A 仅 Γ 点 / 正交胞）。
        boxes: 小盒列表（:func:`build_atom_boxes` 输出；顺序即投影列块的盒序）。
        species_index: (natom,) 每原子物种号（与 session pwproj 物种序一致）。
        kb_projectors: (ng, rank) 倒空间投影子（KB 列序；l=0 列与 hpsi_kb_blocks 的 P 同一数组）。
        kb_coupling_blocks / kb_coupling_offsets: 逐物种 D_κ 块与块列偏移（同 hpsi_kb_blocks）。
        volume: 晶胞体积（Bohr³）。
        session: ``adm.session.Session``（阶段 A 仅串行 threads 轨；pwproj 径向表与网格几何来源）。
        mapping: 通道列序权威；缺省取 session 持有的 mapping（``init_pwproj_tables`` 建）。

    Returns:
        与 ``wfn_g`` 同形（批量 ``(nbands, ng)``）的 vkb 贡献（Hartree）。
    """
    from adm.session._pwproj import session_mapping  # noqa: PLC0415（避开 adm.scf ↔ adm.session 导入环）

    band = np.asarray(wfn_g)
    single = band.ndim == 1
    batch = band[np.newaxis, :] if single else band
    projectors = np.asarray(kb_projectors)
    knots = session_mapping(session) if mapping is None else mapping
    channels = sorted(
        {int(l) for per_type in knots.angular_momenta_per_type for l in per_type if int(l) > 0}
    )
    projections: dict[int, np.ndarray] = {}
    if channels:
        values = calc_beta_values(session, boxes, species_index, channels)
        description = OperatorDescription(l_channels=channels, box_values=values)
        projections = atom_box_apply(description, boxes, batch, session)["projections"]
    becp = _box_becp_in_kb_order(batch, projectors, projections, boxes, species_index, knots)
    result = hpsi_kb_blocks(
        batch, projectors, kb_coupling_blocks, kb_coupling_offsets, volume, becp_input=becp
    )
    return result[0] if single else result


def _box_becp_in_kb_order(
    batch: np.ndarray,
    projectors: np.ndarray,
    projections: dict[int, np.ndarray],
    boxes: list[AtomBox],
    species_index: np.ndarray,
    knots: object,
) -> np.ndarray:
    """按 ``mapping`` 的 KB 列序拼完整 becp：``l > 0`` 取小盒投影，``l = 0`` 取倒空间 ``P†ψ``。

    ``projections[l]`` 的列序是「盒升序 → 盒内 (ζ 升序, m 升序)」，KB 列序是「ityp → l → m →
    atom → irdl」；两套序不对齐，故逐列用 ``knots.tuple_of`` 的显式元组换位（禁假设同序）。
    """
    rank = int(projectors.shape[1])
    if rank != int(knots.rank):
        raise ValueError(f"kb_projectors 列数 {rank} != mapping 的 KB 秩 {knots.rank}")
    species = np.asarray(species_index).reshape(-1)
    starts: dict[tuple[int, int], int] = {}
    cursor = {int(angular): 0 for angular in projections}
    for box in boxes:
        counts = knots.radial_counts_per_type[int(species[int(box.atom_index)])]
        for angular in projections:
            starts[(int(box.atom_index), int(angular))] = cursor[int(angular)]
            cursor[int(angular)] += int(counts.get(int(angular), 0)) * (2 * int(angular) + 1)
    shapes = {int(angular): int(np.shape(table)[1]) for angular, table in projections.items()}
    if shapes != cursor:
        raise ValueError(f"小盒投影列数 {shapes} != mapping 派生列数 {cursor}")
    folds = batch @ projectors.conj()  # l=0 列仍走倒空间 P†ψ
    becp = np.empty((batch.shape[0], rank), dtype=np.complex128)
    for column in range(rank):
        _ityp, atom, angular, radial, magnetic = knots.tuple_of(column)
        if angular == 0:
            becp[:, column] = folds[:, column]
            continue
        start = starts[(int(atom), int(angular))] + int(radial) * (2 * int(angular) + 1)
        becp[:, column] = projections[angular][:, start + int(magnetic) + int(angular)]
    return becp


# --------------------------------------------------------------------------- 核心内部工具


def _as_batch(coefficients: np.ndarray) -> tuple[np.ndarray, bool]:
    """把 G 系数规整成 ``(nbands, ng)``（一维入参按单带处理），返回 ``(batch, single)``。"""
    batch = np.asarray(coefficients)
    if batch.ndim == 1:
        return batch[np.newaxis, :], True
    if batch.ndim != 2:
        raise ValueError(f"wfn_g 须为 (nbands, ng) 或 (ng,)，收到 {batch.shape}")
    return batch, False


def _grid_field(wfn_g: np.ndarray, session: object) -> tuple[np.ndarray, bool]:
    """G 系数 → 全网格实空间 ``u(r)``：scatter 球内分量（球外显式补零）+ 逆 FFT（Γ 点 ik=0）。"""
    batch, single = _as_batch(wfn_g)
    shape, _spacing, _lengths = _session_grid(session)
    rows = np.asarray(session.map_wave(0).g_index_glb, dtype=np.int64).reshape(-1)
    if rows.size != batch.shape[1]:
        raise ValueError(f"wfn_g 球内分量数 {batch.shape[1]} != session Γ 球行数 {rows.size}")
    full = np.zeros((batch.shape[0], int(np.prod(shape))), dtype=np.complex128)
    full[:, rows] = batch  # 球外保持 0：变分基只有球内分量，残留会被 FFT 当真分量带回来
    return fft_g_to_grid(full, shape), single


def _box_values(
    operator_description: OperatorDescription, channel: int, boxes: list[AtomBox]
) -> list[np.ndarray]:
    """取某 l 通道的逐盒算符值块并校验形状为 ``(n_chan, npts)``（一维入参升成单列）。"""
    entry = operator_description.box_values.get(int(channel))
    if entry is None:
        raise ValueError(f"OperatorDescription.box_values 缺 l={channel} 通道")
    blocks = _box_sequence(entry, boxes, f"box_values[{channel}]")
    resolved: list[np.ndarray] = []
    for box, block in zip(boxes, blocks, strict=True):
        array = np.asarray(block, dtype=np.float64)
        if array.ndim == 1:
            array = array[np.newaxis, :]
        if array.ndim != 2 or array.shape[1] != box.grid_indices.size:
            raise ValueError(
                f"box_values[{channel}] 在盒 {box.atom_index} 的块形状 {array.shape} 与盒格点数 "
                f"{box.grid_indices.size} 不符（须为 (n_chan, npts) 或 (npts,)）"
            )
        resolved.append(array)
    return resolved


def _box_masks(operator_description: OperatorDescription, boxes: list[AtomBox]) -> list[np.ndarray]:
    """逐盒掩码采样；``apply_mask=False`` 时给全 1（形状 (npts,)）。"""
    if not operator_description.apply_mask:
        return [np.ones(box.grid_indices.size, dtype=np.float64) for box in boxes]
    if operator_description.mask is None:
        raise ValueError("apply_mask=True 须同时给 OperatorDescription.mask（calc_mask_values 的输出）")
    blocks = _box_sequence(operator_description.mask, boxes, "mask")
    resolved = []
    for box, block in zip(boxes, blocks, strict=True):
        array = np.asarray(block, dtype=np.float64).reshape(-1)
        if array.size != box.grid_indices.size:
            raise ValueError(
                f"mask 在盒 {box.atom_index} 的长度 {array.size} != 盒格点数 {box.grid_indices.size}"
            )
        resolved.append(array)
    return resolved


def _box_sequence(entry: object, boxes: list[AtomBox], name: str) -> list[object]:
    """逐盒序列整形：单盒时也接受裸数组（避免单原子体系多一层包装）。"""
    if isinstance(entry, np.ndarray) and entry.ndim <= 2:
        if len(boxes) != 1:
            raise ValueError(f"{name} 给的是单个数组，但 boxes 有 {len(boxes)} 个盒（须逐盒序列）")
        return [entry]
    items = list(entry)  # type: ignore[arg-type]
    if len(items) != len(boxes):
        raise ValueError(f"{name} 长度 {len(items)} != boxes 数 {len(boxes)}")
    return items


def _box_displacements(
    box: AtomBox,
    mesh_shape: tuple[int, int, int],
    mesh_spacing: tuple[float, float, float],
    cell_lengths: tuple[float, float, float],
) -> tuple[np.ndarray, np.ndarray]:
    """盒格点相对「最近周期镜像原子中心」的位移（(npts, 3)）与距离 r（(npts,)）。"""
    shape = _as_shape(mesh_shape)
    spacing = _as_spacing(mesh_spacing)
    lengths = _as_lengths(cell_lengths)
    indices = np.asarray(box.grid_indices, dtype=np.int64).reshape(-1)
    nx, ny, nz = shape
    index_x = indices // (ny * nz)
    index_y = (indices // nz) % ny
    index_z = indices % nz
    coordinates = np.stack(
        [index_x * spacing[0], index_y * spacing[1], index_z * spacing[2]], axis=1
    )
    if not box.periodic_images:
        raise ValueError(f"盒 {box.atom_index} 没有周期镜像（几何非法）")
    deltas = np.stack(
        [coordinates - (box.center + shift * lengths) for shift in box.periodic_images], axis=0
    )
    distances = np.linalg.norm(deltas, axis=2)
    nearest = np.argmin(distances, axis=0)
    rows = np.arange(indices.size)
    return deltas[nearest, rows], distances[nearest, rows]


def _unit_vectors(delta: np.ndarray, radii: np.ndarray) -> np.ndarray:
    """位移 → 单位方向 ``r̂``（格点正好在原子中心处给零向量：l≥1 的谐波随之取 0）。"""
    nonzero = radii > 0.0
    safe = np.where(nonzero, radii, 1.0)
    return np.where(nonzero[:, np.newaxis], delta / safe[:, np.newaxis], 0.0)


def _session_grid(
    session: object,
) -> tuple[tuple[int, int, int], np.ndarray, np.ndarray]:
    """session 的网格几何 ``(mesh_shape, mesh_spacing, cell_lengths)``（正交胞；阶段 A 限制）。"""
    shape = (int(session.ngrid_x), int(session.ngrid_y), int(session.ngrid_z))
    lattice = np.asarray(session.lattice(), dtype=np.float64).reshape(3, 3)
    lengths = np.diag(lattice).copy()
    if not np.allclose(lattice, np.diag(lengths), rtol=0.0, atol=1e-10):
        raise ValueError("阶段 A 只支持正交胞：session.lattice 须为对角阵（非正交胞留阶段 B）")
    spacing = lengths / np.asarray(shape, dtype=np.float64)
    return shape, spacing, lengths


def _as_shape(mesh_shape: tuple[int, int, int]) -> tuple[int, int, int]:
    shape = tuple(int(value) for value in mesh_shape)
    if len(shape) != 3 or min(shape) <= 0:
        raise ValueError(f"mesh_shape 须为三个正整数，收到 {mesh_shape}")
    return shape  # type: ignore[return-value]


def _as_spacing(mesh_spacing: tuple[float, float, float]) -> np.ndarray:
    spacing = np.asarray(mesh_spacing, dtype=np.float64).reshape(-1)
    if spacing.size != 3 or not np.all(spacing > 0.0):
        raise ValueError(f"mesh_spacing 须为三个正数，收到 {mesh_spacing}")
    return spacing


def _as_lengths(cell_lengths: tuple[float, float, float]) -> np.ndarray:
    lengths = np.asarray(cell_lengths, dtype=np.float64).reshape(-1)
    if lengths.size != 3 or not np.all(lengths > 0.0):
        raise ValueError(f"cell_lengths 须为三个正数，收到 {cell_lengths}")
    return lengths
