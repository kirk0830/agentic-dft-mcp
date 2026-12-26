"""原子小盒几何与 Wang mask 构造（ADR-0058 D1 Layer 1-2，wave-18/A2）。

1. :func:`build_mask` —— Wang mask 数值构造（PRB 64, 201107(R), 2001）：一次性径向表，
   把投影子/局域势的实空间作用截断到 ``r_c``；``m(r > r_c) = 0`` 严格成立，故原子移动时
   进出截断球的格点权重从零连续起步（无能量抖动），代价是 q 空间非严格截断。盒自有格点的
   mask 采样（:func:`adm.scf.box_local_grid.calc_local_grid_mask`）与 v_sr 径向表共用本表。
2. :class:`AtomBox` / :func:`build_atom_boxes` —— 每原子一盒的几何声明（纯数据：原子号 /
   原子中心 / 截断半径）；盒自有格点（原点/格距/尺寸/半宽）见
   :class:`adm.scf.box_local_grid.BoxLocalGrid`。

〔wave-22/B5-del（ADR-0064 D6.5）：旧「全局 FFT + 盒掩码」数据流（全局展平下标盒格点、
周期镜像枚举、盒格点上的算子求值/投影 dispatcher、小盒 vkb 注入）已按取代卡删除；
盒自有格点与上盒/耦合由 B5-impl / B6 重建。〕

**约定与单位**（RULES §5，Hartree / Bohr）：格点坐标 ``r_i = (ix·dx, iy·dy, iz·dz)``；
``ΔV = dx·dy·dz = Ω/npt``（:func:`build_mask` 的 3D 归一化 ``∫ m d³r = 1`` 口径同此）。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from adm.math.spline import CubicSpline1D

__all__ = [
    "AtomBox",
    "build_atom_boxes",
    "build_mask",
    "session_cell",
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
    """

    atom_index: int
    center: np.ndarray
    rc: float


def build_atom_boxes(
    positions: np.ndarray,
    rc_by_species: np.ndarray,
    species_index: np.ndarray,
    mesh_shape: tuple[int, int, int],
    mesh_spacing: tuple[float, float, float],
    cell_lengths: tuple[float, float, float],
) -> list[AtomBox]:
    """构建逐原子小盒几何声明（每原子一盒：原子号 / 中心 / 截断半径；ADR-0058 D1 Layer 2）。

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
        盒自有格点（原点/格距/尺寸/半宽）由 :func:`adm.scf.box_local_grid.build_box_local_grids`
        构建（ADR-0064 D2：每盒自己的格点，不持有全局展平下标）；本函数只给逐原子几何声明。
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
    boxes: list[AtomBox] = []
    for site in range(natom):
        rc = float(radii[int(species[site])])
        if rc <= 0.0:
            raise ValueError(f"物种 {int(species[site])} 的截断半径须为正，收到 {rc}")
        boxes.append(AtomBox(atom_index=site, center=sites[site].copy(), rc=rc))
    return boxes


def session_cell(session: object) -> np.ndarray:
    """session 晶格矩阵 ``(3, 3)``（行 = 晶格矢量 ``a_j``；ADR-0085 D8 允许任意非奇异晶胞）。

    Raises:
        ValueError: 含非有限分量或奇异（``det == 0``）——盒几何需要可逆晶胞。
    """
    lattice = np.asarray(session.lattice(), dtype=np.float64).reshape(3, 3)
    if not np.all(np.isfinite(lattice)):
        raise ValueError("session.lattice 含非有限分量：盒几何需要有限晶格矩阵")
    if float(np.linalg.det(lattice)) == 0.0:
        raise ValueError("session.lattice 奇异（det = 0）：盒几何需要非奇异晶胞")
    return lattice


def _session_grid(
    session: object,
) -> tuple[tuple[int, int, int], np.ndarray, np.ndarray]:
    """session 的网格几何 ``(mesh_shape, mesh_spacing, cell_lengths)``。

    正交胞（非对角元严格 ``==0.0``）沿用现役对角分支（逐位不变）；非正交胞取逐晶格矢量行范数
    ``||a_j||`` 作为 ``cell_lengths``（``mesh_spacing = cell_lengths / mesh_shape``，仅作步长
    标量元数据；非正交盒点由 ``box_local_grid`` 的平行六面体步进矢量生成，禁逐轴笛卡尔乘积）。
    """
    shape = (int(session.ngrid_x), int(session.ngrid_y), int(session.ngrid_z))
    lattice = session_cell(session)
    diagonal = np.diag(lattice).copy()
    if np.all(lattice == np.diag(diagonal)):
        lengths = diagonal
    else:
        lengths = np.linalg.norm(lattice, axis=1)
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
