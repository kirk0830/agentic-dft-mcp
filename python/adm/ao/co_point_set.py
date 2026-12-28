"""AO 共动球格点点集（T044）与周期 Becke-tanh 划分及解析位置导数（纯 Python）。

空间/布局与单位契约（显式入参，无隐含全局状态）：
- ``offsets`` (npts, 3) float64 为各点相对其归属中心原子的笛卡尔偏移 ``u``（Bohr），
  ``base_weights`` (npts,) float64 为基础体积权重 ``w_base``（Bohr³，**已含 r²**，
  由 :func:`adm.scf.quadrature.build_spherical_grid` 产出，消费方严禁再乘 r²），
  ``center_of_point`` (npts,) int64 为归属中心在原胞 ``atom_positions`` 中的序号；
  绝对点 ``r_g = atom_positions[center_of_point[g]] + offsets[g]``（Bohr）。
- ``lattice`` (3, 3) float64 行为晶格矢量 ``a_i``（Bohr）；``positions`` (natom, 3) Bohr。
- 周期 Becke-tanh 划分：枚举镜像中心 ``c_{a,L} = τ_a + L·lattice``（``L`` 在
  ``[-image_shell, image_shell]^3`` 内），对点 ``r_g`` 与每个镜像中心 ``b``：
  ``d_{gb} = |r_g − c_b|``，``r_{bc} = |c_b − c_c|``，
  ``x_{gbc} = (d_{gb} − d_{gc}) / r_{bc}``（``c = b`` 时 0），
  ``f_{gbc} = 0.5·(1 − tanh(s·x_{gbc}))``，``u_{gb} = Π_{c≠b} f_{gbc}``；
  在 log 域用 ``logaddexp`` 与 ``logsumexp`` 归一化（避免连乘下溢到全零）：
  ``w_img[g, b] = u_{gb} / Σ_{b'} u_{gb'}``，按原胞归属原子聚合
  ``p[g, a] = Σ_{b_img 属于 a} w_img[g, b_img]``，故 ``Σ_a p[g, a] = 1``（<1e-14）。
  ``p`` 是**周期折叠权** ``Q_a = Σ_L p_{(a,L)}``（已把同一原子的全部镜像加总），
  **不是**共动求积体积点权；误用 ``w_base · p_A`` 会在重叠球小胞导致严重体积过计。
  共动单胞积分点权须用 :func:`calc_co_moving_quadrature_weights`（单个 home 镜像列）。
- 加权导数 ``D[B, k] = ∂/∂τ_{B,k} [ Σ_{g,a} coeff_weights[g, a] · p[g, a] ]``：
  同一原子 ``B`` 的全部镜像位置 ``τ_B + L`` 随 ``τ_B`` 同步平移，解析链式包含全部
  镜像中心贡献并在原胞 ``B`` 上聚合（符号与镜像移动规则由中心差分 FD 钉死）。
  推导使用 ``∂log f_{gbc}/∂c_b = 2s·(1−f_{gbc})·(E_{gb} + x_{gbc}·V_{bc}) / r_{bc}``
  与 ``∂log f_{gbc}/∂c_c = −2s·(1−f_{gbc})·(E_{gc} + x_{gbc}·V_{bc}) / r_{bc}``，其中
  ``E_{gb} = (r_g − c_b)/d_{gb}``、``V_{bc} = (c_b − c_c)/r_{bc}``；
  按中心块向量化，不物化全局 ``(n_img, n_img, 3)`` 镜像对数组。

性能与严格误差界：单套 ``log_u`` 内核对任意保留列 ``b`` 均对**全部** ``n_images``
个中心 ``c`` 精确求和 ``log u_{gb} = Σ_{c≠b} log f_{gbc}``（中心间 ``1/r_bc`` 只在
有界瓦片内临时计算，不建全局 ``inv_r`` 表）。逐行按距离升序渐进计算近邻 ``log u``
精确值；对 rank ≥ ``cap`` 的远中心用反三角不等式 ``|d_b−d_c| ≤ r_bc``（即
``a ≥ −2s``，``log f ≤ −log(1+e^{−2s})``）与三角不等式代理给出严格上界 ``u_tail``。
由 ``max_b log u_{gb} ≥ log u_{g,nearest}``（精确算出），丢弃 ``m_cnt`` 之后中心引入的
``p`` / ``w_img`` 误差 ``≤ n_img·exp(−K)``，其中 ``K = −log(prune_tol/n_images)``。
逐行独立选 ``m_cnt`` 使该界 ``≤ prune_tol``，故 ``prune_tol`` 与 ``chunk_size`` 无关
且逐块一致；``s=1`` 下严阈值（默认 ``1e-14``）剪枝收益有限，提速主要来自去全局
镜像对物化与中心瓦片向量化；``s`` 较大或 ``prune_tol`` 稍宽时剪枝收益显著。``s=1``
的镜像壳慢收敛（每壳约 0.6 指数率）是 tanh 划分固有性质。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.special import logsumexp

from adm.scf.quadrature import build_spherical_grid

__all__ = [
    "AoCoMovingPointSet",
    "build_ao_co_moving_point_set",
    "co_moving_points",
    "calc_becke_partition",
    "calc_becke_partition_weighted_derivative",
    "calc_co_moving_quadrature_weights",
]

#: 严格默认剪枝误差上界（保证既有 1e-14/1e-12 阈值原样通过）。
_DEFAULT_PRUNE_TOL = 1e-14
#: 每点候选中心数上限（超出即退回全中心精确路径）。
_CANDIDATE_RANK_CAP = 384
#: 单点块目标行数（实际取 ``min(chunk_size, _ROW_TARGET)``，不破坏 chunk_size 契约）。
_ROW_TARGET = 512
#: 单个 ``(rows, b_tile, c_tile)`` 瓦片元素预算（约 64 MiB / float64 临时数组）。
_PAIR_ELEMENT_BUDGET = 8_000_000
#: 导数路径的 ``(rows, b_tile, n_img)`` 元素预算（控制峰值 <300 MB）。
_DERIV_ELEMENT_BUDGET = 2_000_000


@dataclass(frozen=True)
class AoCoMovingPointSet:
    """多壳刚性共动求积点集元数据（T044；纯数据描述，零领域方法，不含绝对坐标）。"""

    offsets: np.ndarray
    base_weights: np.ndarray
    center_of_point: np.ndarray
    partition: str = "becke"
    partition_param: float = 1.0
    radial_order: int = 45
    angular_order: int = 17
    shell_radii: np.ndarray = field(
        default_factory=lambda: np.zeros(0, dtype=np.float64)
    )


@dataclass(frozen=True)
class _PartitionGeometry:
    """已校验的划分几何与镜像中心索引（无全局 ``(n_img, n_img[, 3])`` 物化）。"""

    coords: np.ndarray
    centers: np.ndarray
    home: np.ndarray
    natom: int
    zero_shift_index: int
    rows: int
    s: float
    prune_tol: float


def build_ao_co_moving_point_set(
    atom_radii: np.ndarray,
    radial_order: int = 45,
    angular_order: int = 17,
    partition: str = "becke",
    partition_param: float = 1.0,
) -> AoCoMovingPointSet:
    """合并各原子共动球格点为单一刚性点集记录（T044）。

    ``base_weights`` 是各原子半径 ``R_a`` 的**完整球**基础体积权（已含 r²），
    并非晶胞体积点权；有效的共动单胞体积点权须经
    :func:`calc_co_moving_quadrature_weights` 并满足球外尾部覆盖条件。

    Args:
        atom_radii: (natom,) 每原子球格点外半径（Bohr，有限正数；调用方显式传入，无暗设）。
        radial_order: 径向点数（正整数）。
        angular_order: Lebedev order（正整数，取值由 scipy 支持表决定）。
        partition: 划分函数种类，目前仅 ``"becke"``。
        partition_param: Becke-tanh 缩放 ``s``（有限正数，默认 1.0）。

    Returns:
        :class:`AoCoMovingPointSet`：各壳点按原子序号分段连续，``base_weights`` 已含 r²。

    Raises:
        ValueError: 半径/阶数/参数非法或 ``partition`` 不支持。
    """
    radii = np.asarray(atom_radii, dtype=np.float64)
    if radii.ndim != 1 or radii.size == 0 or not np.all(np.isfinite(radii)) or np.any(radii <= 0.0):
        raise ValueError(f"atom_radii must be finite positive (natom,), got {atom_radii!r}")
    radial = _check_positive_int(radial_order, "radial_order")
    angular = _check_positive_int(angular_order, "angular_order")
    if partition != "becke":
        raise ValueError(f"unsupported partition {partition!r}; only 'becke' is implemented")
    scale = float(partition_param)
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError(f"partition_param must be finite positive, got {partition_param!r}")

    offsets_list: list[np.ndarray] = []
    weights_list: list[np.ndarray] = []
    centers_list: list[np.ndarray] = []
    for atom, radius in enumerate(radii):
        points, weights = build_spherical_grid(radial, angular, float(radius))
        offsets_list.append(points)
        weights_list.append(weights)
        centers_list.append(np.full(points.shape[0], atom, dtype=np.int64))
    return AoCoMovingPointSet(
        offsets=np.ascontiguousarray(np.concatenate(offsets_list, axis=0), dtype=np.float64),
        base_weights=np.ascontiguousarray(np.concatenate(weights_list, axis=0), dtype=np.float64),
        center_of_point=np.ascontiguousarray(np.concatenate(centers_list, axis=0), dtype=np.int64),
        partition=partition,
        partition_param=scale,
        radial_order=radial,
        angular_order=angular,
        shell_radii=np.ascontiguousarray(radii, dtype=np.float64),
    )


def co_moving_points(points_set: AoCoMovingPointSet, atom_positions: np.ndarray) -> np.ndarray:
    """由刚性共动点集与当前原子坐标生成绝对点 ``r_g = τ_{center[g]} + u_g``（Bohr）。

    位置更新只重算绝对坐标，不重建 :func:`build_spherical_grid` 的相对偏移与权重。
    """
    coords = _as_positions(atom_positions, allow_empty=False)
    center = np.asarray(points_set.center_of_point, dtype=np.int64)
    offset = np.asarray(points_set.offsets, dtype=np.float64)
    if center.ndim != 1 or offset.ndim != 2 or offset.shape[1] != 3 or center.shape[0] != offset.shape[0]:
        raise ValueError("inconsistent center_of_point/offsets in point set")
    if center.size and (center.min() < 0 or center.max() >= coords.shape[0]):
        raise ValueError("center_of_point exceeds number of atoms")
    return np.ascontiguousarray(coords[center] + offset, dtype=np.float64)


def calc_becke_partition(
    points: np.ndarray,
    atom_positions: np.ndarray,
    lattice: np.ndarray,
    s: float = 1.0,
    image_shell: int = 2,
    chunk_size: int = 2048,
    prune_tol: float = _DEFAULT_PRUNE_TOL,
) -> np.ndarray:
    """周期 Becke-tanh 折叠划分权 ``Q_a``，形状 ``(npts, natom)`` float64，行和 1（<1e-14）。

    返回列 ``Q_a = Σ_L p_{(a,L)}`` 已对同一原子的全部镜像中心求和，是晶格周期函数，
    **不可**直接乘 ``base_weights`` 当作共动体积点权（重叠球小胞会数倍过计体积）；
    共动单胞积分点权请用 :func:`calc_co_moving_quadrature_weights`。

    Args:
        points: (npts, 3) 求值点（Bohr）。
        atom_positions: (natom, 3) 原胞原子坐标（Bohr）。
        lattice: (3, 3) 晶格矢量（行，Bohr）。
        s: Becke-tanh 缩放（有限正数，默认 1.0）。
        image_shell: 镜像壳半径（非负整数，``L ∈ [-shell, shell]^3``）。
        chunk_size: 单点块最大行数（正整数）；结果对 ``chunk_size`` 不变。
        prune_tol: 候选中心剪枝的 ``p`` 绝对误差上界 ``(0, 1)``，默认 ``1e-13``；
            必须保证加倍 ``image_shell`` 时 ``max|Δp| < 1e-12``（大球半径可增大）。

    Raises:
        ValueError: 形状/参数非法或含 NaN/Inf。
    """
    geometry = _partition_geometry(
        points, atom_positions, lattice, s, image_shell, chunk_size, prune_tol
    )
    result = np.zeros((geometry.coords.shape[0], geometry.natom), dtype=np.float64)
    for begin in range(0, geometry.coords.shape[0], geometry.rows):
        end = min(begin + geometry.rows, geometry.coords.shape[0])
        block = _eval_block(geometry.coords[begin:end], geometry)
        for group in (0, 1):
            rows = block["rows"][group]
            if rows.size == 0:
                continue
            cand_home = geometry.home[block["cand_idx"][group]]
            result[begin + rows] = np.sum(
                np.where(
                    (cand_home[:, :, None] == np.arange(geometry.natom, dtype=np.int64)[None, None, :])
                    & block["valid"][group][:, :, None],
                    block["w_img"][group][:, :, None],
                    0.0,
                ),
                axis=1,
            )
    return result


def calc_becke_partition_weighted_derivative(
    points: np.ndarray,
    coeff_weights: np.ndarray,
    atom_positions: np.ndarray,
    lattice: np.ndarray,
    s: float = 1.0,
    image_shell: int = 2,
    chunk_size: int = 2048,
    prune_tol: float = _DEFAULT_PRUNE_TOL,
) -> np.ndarray:
    """加权收缩的解析位置导数 ``D[B, k] = ∂/∂τ_{B,k} Σ_{g,a} coeff_weights[g,a] p[g,a]``。

    Args:
        points: (npts, 3) 求值点（Bohr）。
        coeff_weights: (npts, natom) 每个原胞点与原子的收缩系数（调用方持有的标量场权重）。
        atom_positions: (natom, 3) 原胞原子坐标（Bohr）。
        lattice: (3, 3) 晶格矢量（行，Bohr）。
        s, image_shell, chunk_size, prune_tol: 同 :func:`calc_becke_partition`。

    Returns:
        (natom, 3) float64，单位 Bohr⁻¹（若 ``coeff_weights`` 含能量量纲则为 Ha/Bohr）。

    Raises:
        ValueError: 形状/参数非法或含 NaN/Inf。
    """
    geometry = _partition_geometry(
        points, atom_positions, lattice, s, image_shell, chunk_size, prune_tol
    )
    weights = np.asarray(coeff_weights, dtype=np.float64)
    if weights.shape != (geometry.coords.shape[0], geometry.natom) or not np.all(np.isfinite(weights)):
        raise ValueError(
            f"coeff_weights must be finite ({geometry.coords.shape[0]}, {geometry.natom}), got {weights.shape}"
        )
    centers = geometry.centers
    n_images = centers.shape[0]
    onehot = np.eye(geometry.natom, dtype=np.float64)
    derivative = np.zeros((geometry.natom, 3), dtype=np.float64)
    rows = max(1, min(geometry.rows, 128))
    for begin in range(0, geometry.coords.shape[0], rows):
        end = min(begin + rows, geometry.coords.shape[0])
        chunk_points = geometry.coords[begin:end]
        dist_full = np.linalg.norm(chunk_points[:, None, :] - centers[None, :, :], axis=-1)
        log_u = _log_u_full(dist_full, centers, geometry.s)
        w_img = _normalize_log_u(log_u)
        w_home = weights[begin:end][:, geometry.home]
        charge = np.sum(w_img * w_home, axis=1)
        centered = w_img * (w_home - charge[:, None])
        diff_g = chunk_points[:, None, :] - centers[None, :, :]
        safe_dist = np.where(dist_full > 0.0, dist_full, 1.0)
        unit_gb = np.divide(diff_g, safe_dist[:, :, None]) * (dist_full > 0.0)[:, :, None]
        b_tile = max(1, min(32, _DERIV_ELEMENT_BUDGET // max((end - begin) * n_images, 1)))
        for b0 in range(0, n_images, b_tile):
            b1 = min(b0 + b_tile, n_images)
            diff_bc = centers[b0:b1, None, :] - centers[None, :, :]
            r_bc = np.linalg.norm(diff_bc, axis=-1)
            inv_r_bc = np.divide(1.0, r_bc, out=np.zeros_like(r_bc), where=r_bc > 0.0)
            unit_bc = diff_bc * inv_r_bc[:, :, None]
            x_val = (dist_full[:, b0:b1, None] - dist_full[:, None, :]) * inv_r_bc[None, :, :]
            one_minus_f = np.exp(-np.logaddexp(0.0, -2.0 * geometry.s * x_val))
            factor = (2.0 * geometry.s * one_minus_f * inv_r_bc[None, :, :]) * (r_bc > 0.0)[None, :, :]
            fx = factor * x_val
            cross = np.einsum("gbc,bck->gbk", fx, unit_bc)
            own_vec = unit_gb[:, b0:b1] * factor.sum(axis=2)[:, :, None] + cross
            centered_b = centered[:, b0:b1]
            owner = onehot[geometry.home[b0:b1]]
            own = np.einsum("gb,gbi,ba->ai", centered_b, own_vec, owner)
            f_col = np.einsum("gb,gbc->gc", centered_b, factor)
            off_1 = np.einsum("gc,gck,ca->ak", f_col, unit_gb, onehot[geometry.home])
            off_2 = np.einsum(
                "gb,gbc,bck,ca->ak",
                centered_b,
                fx,
                unit_bc,
                onehot[geometry.home],
                optimize=True,
            )
            derivative += own - off_1 - off_2
    return derivative


def calc_co_moving_quadrature_weights(
    point_set: AoCoMovingPointSet,
    atom_positions: np.ndarray,
    *,
    lattice: np.ndarray,
    image_shell: int,
    s: float | None = None,
    chunk_size: int = 2048,
    prune_tol: float = _DEFAULT_PRUNE_TOL,
) -> np.ndarray:
    """共动单胞积分点权 ``W[g] = base_weights[g] · p_{(center(g), 0)}(r_g)``（Bohr³）。

    (i) 精确公式与单镜像列含义：``p_{(a,0)}`` 是 Becke 划分中**未按子晶格加总的
    单个 home 镜像中心** ``(a, L=0)`` 的归一化权重
    ``w_img[g, b0(a)] = u_{g,b0(a)} / Σ_{b'} u_{g,b'}``（所有镜像中心的 ``w_img`` 逐点
    和为 1），其中 ``b0(a)`` 由镜像格点索引 ``(0,0,0)`` 与原子序号 ``a`` 精确映射得到，
    ``a = center_of_point[g]``。它**不是** :func:`calc_becke_partition` 返回的周期折叠列
    ``Q_a = Σ_L p_{(a,L)}``；内部复用同一套 ``log_u`` 计算核，仅按单列取值。

    (ii) 恒等式依据：对周期场 ``F``，由 ``Σ_a Q_a ≡ 1`` 与周期平移不变性得
    ``∫_cell F = Σ_a ∫_cell F Q_a = Σ_a Σ_L ∫_{cell−L} F(x) p_{(a,0)}(x) dx
    = Σ_a ∫_{R³} F(x) p_{(a,0)}(x) dx``，故用 ``W[g]`` 回积逼近晶胞积分。

    (iii) 适用边界（关键）：Becke tanh 划分**非紧支撑**，``p_{(a,0)}`` 的球外尾部衰减
    尺度约为 ``r_bc/(2s)``（``s`` 越小衰减越慢、所需球半径越大）。因此各原子球半径
    ``R_a`` 必须外扩到 ``p_{(a,0)}`` 的球外尾部可忽略，且 ``image_shell`` 必须大到镜像
    截断误差达标（``s=1`` 收敛慢）。不满足时 ``Σ W`` 会明显偏离晶胞体积 ``Ω``。

    (iv) 权重 ``W`` 已含 ``r²`` 体积元（``base_weights`` 来自
    :func:`adm.scf.quadrature.build_spherical_grid`），回积时直接传给
    :func:`adm.ao.integrate_field_matrix_blocks` 等原语，**不再乘 r²**。

    Args:
        point_set: 共动球格点点集，``partition == "becke"``。
        atom_positions: (natom, 3) 原胞原子坐标（Bohr）。
        lattice: (3, 3) 晶格矢量（行，Bohr）；用于枚举镜像中心（必需关键字参数）。
        image_shell: 镜像壳半径（非负整数，显式传入）。
        s: Becke-tanh 缩放，``None`` 时取 ``point_set.partition_param``。
        chunk_size: 单点块最大行数（正整数）。
        prune_tol: 候选剪枝的 ``w_img`` 绝对误差上界 ``(0, 1)``，默认 ``1e-13``。

    Returns:
        (npts,) float64 共动单胞积分点权。

    Raises:
        ValueError: 参数/点集/坐标非法或含 NaN/Inf。
    """
    if not isinstance(point_set, AoCoMovingPointSet):
        raise ValueError(f"point_set must be AoCoMovingPointSet, got {type(point_set).__name__!r}")
    if point_set.partition != "becke":
        raise ValueError(f"unsupported partition {point_set.partition!r}; only 'becke' is implemented")
    base_weights = np.asarray(point_set.base_weights, dtype=np.float64)
    center_of_point = np.asarray(point_set.center_of_point, dtype=np.int64)
    if base_weights.ndim != 1 or center_of_point.ndim != 1 or base_weights.shape != center_of_point.shape:
        raise ValueError("inconsistent base_weights/center_of_point in point set")
    if not np.all(np.isfinite(base_weights)):
        raise ValueError("base_weights must be finite")
    scale = point_set.partition_param if s is None else float(s)
    coords = co_moving_points(point_set, atom_positions)
    geometry = _partition_geometry(
        coords, atom_positions, lattice, scale, image_shell, chunk_size, prune_tol
    )
    extra_cols = geometry.zero_shift_index * geometry.natom + center_of_point
    result = np.empty(coords.shape[0], dtype=np.float64)
    for begin in range(0, coords.shape[0], geometry.rows):
        end = min(begin + geometry.rows, coords.shape[0])
        block = _eval_block(geometry.coords[begin:end], geometry, extra_cols=extra_cols[begin:end])
        full_rows = block["rows"][0]
        prune_rows = block["rows"][1]
        if full_rows.size:
            result[begin + full_rows] = (
                base_weights[begin + full_rows] * block["w_img"][0][
                    np.arange(full_rows.size), extra_cols[begin + full_rows]
                ]
            )
        if prune_rows.size:
            result[begin + prune_rows] = base_weights[begin + prune_rows] * block["w_img"][1][:, -1]
    return result


def _partition_geometry(
    points: np.ndarray,
    atom_positions: np.ndarray,
    lattice: np.ndarray,
    s: float,
    image_shell: int,
    chunk_size: int,
    prune_tol: float,
) -> _PartitionGeometry:
    """校验输入并构造镜像中心索引（不物化全局镜像对向量）。"""
    coords = np.asarray(points, dtype=np.float64)
    if coords.ndim != 2 or coords.shape[1] != 3 or not np.all(np.isfinite(coords)):
        raise ValueError(f"points must be finite (npts, 3), got shape {coords.shape}")
    positions = _as_positions(atom_positions, allow_empty=False)
    cell = np.asarray(lattice, dtype=np.float64)
    if cell.shape != (3, 3) or not np.all(np.isfinite(cell)) or abs(float(np.linalg.det(cell))) <= 0.0:
        raise ValueError(f"lattice must be finite invertible (3, 3), got {lattice!r}")
    scale = float(s)
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError(f"s must be finite positive, got {s!r}")
    if isinstance(image_shell, bool) or int(image_shell) != image_shell or int(image_shell) < 0:
        raise ValueError(f"image_shell must be a non-negative integer, got {image_shell!r}")
    if isinstance(chunk_size, bool) or int(chunk_size) != chunk_size or int(chunk_size) < 1:
        raise ValueError(f"chunk_size must be a positive integer, got {chunk_size!r}")
    tolerance = float(prune_tol)
    if not np.isfinite(tolerance) or tolerance <= 0.0 or tolerance >= 1.0:
        raise ValueError(f"prune_tol must be finite in (0, 1), got {prune_tol!r}")

    shell = int(image_shell)
    side = 2 * shell + 1
    grid = np.stack(
        np.meshgrid(
            np.arange(-shell, shell + 1, dtype=np.int64),
            np.arange(-shell, shell + 1, dtype=np.int64),
            np.arange(-shell, shell + 1, dtype=np.int64),
            indexing="ij",
        ),
        axis=-1,
    ).reshape(-1, 3)
    shifts = grid.astype(np.float64) @ cell
    natom = positions.shape[0]
    centers = (positions[None, :, :] + shifts[:, None, :]).reshape(-1, 3)
    home = np.tile(np.arange(natom, dtype=np.int64), grid.shape[0])
    zero_shift_index = shell * (side * side + side + 1)
    return _PartitionGeometry(
        coords=coords,
        centers=centers,
        home=home,
        natom=natom,
        zero_shift_index=zero_shift_index,
        rows=max(1, min(int(chunk_size), _ROW_TARGET)),
        s=scale,
        prune_tol=tolerance,
    )


def _pair_kernel(
    dist_b: np.ndarray, dist_c: np.ndarray, inv_r_bc: np.ndarray, s: float
) -> tuple[np.ndarray, np.ndarray]:
    """返回对称核 ``sym`` 与反对称核 ``a``；``log_f(a) = 0.5·(sym − a)``，``log_f(−a) = 0.5·(sym + a)``。

    ``sym = −|a| − 2·log1p(exp(−|a|))``、``a = 2s(d_b − d_c)/r_bc``，即
    ``−logaddexp(0, a)`` 与其反向配对，单次 ``exp``/``log1p`` 算完一对。
    """
    signed_a = 2.0 * s * (dist_b - dist_c) * inv_r_bc
    abs_a = np.abs(signed_a)
    return -abs_a - 2.0 * np.log1p(np.exp(-abs_a)), signed_a


def _log_u_columns(
    dist_b: np.ndarray,
    centers_b: np.ndarray,
    b_idx: np.ndarray,
    dist_full: np.ndarray,
    centers: np.ndarray,
    s: float,
) -> np.ndarray:
    """单套精确 ``log_u`` 内核：对每列 ``b_idx[g,j]`` 遍历**全部** ``n_images`` 个中心 ``c`` 求和。

    ``b == c`` 对角贡献严格置 0；``1/r_bc`` 只在有界瓦片内临时计算，不建全局表。
    """
    n_rows, width = dist_b.shape
    n_images = centers.shape[0]
    log_u = np.zeros((n_rows, width), dtype=np.float64)
    c_tile = max(32, min(n_images, _PAIR_ELEMENT_BUDGET // max(3 * n_rows * width, 1)))
    for c0 in range(0, n_images, c_tile):
        c1 = min(c0 + c_tile, n_images)
        diff = centers_b[:, :, None, :] - centers[None, None, c0:c1, :]
        r_bc = np.sqrt(np.einsum("gjck,gjck->gjc", diff, diff))
        inv_r_bc = np.divide(1.0, r_bc, out=np.zeros_like(r_bc), where=r_bc > 0.0)
        sym, signed_a = _pair_kernel(
            dist_b[:, :, None], dist_full[:, None, c0:c1], inv_r_bc, s
        )
        same = b_idx[:, :, None] == np.arange(c0, c1, dtype=np.int64)[None, None, :]
        log_u += np.where(same, 0.0, 0.5 * (sym - signed_a)).sum(axis=2)
    return log_u


def _log_u_full(dist_full: np.ndarray, centers: np.ndarray, s: float) -> np.ndarray:
    """全中心精确 ``log_u``：复用 :func:`_pair_kernel` 按中心对上三角块一次算两列。"""
    n_rows, n_images = dist_full.shape
    log_u = np.zeros((n_rows, n_images), dtype=np.float64)
    tile = max(8, min(64, int(np.sqrt(_PAIR_ELEMENT_BUDGET / max(3 * n_rows, 1)))))
    for b0 in range(0, n_images, tile):
        b1 = min(b0 + tile, n_images)
        cb = centers[b0:b1]
        for c0 in range(b0, n_images, tile):
            c1 = min(c0 + tile, n_images)
            diff = cb[:, None, :] - centers[None, c0:c1, :]
            r_bc = np.linalg.norm(diff, axis=-1)
            inv_r_bc = np.divide(1.0, r_bc, out=np.zeros_like(r_bc), where=r_bc > 0.0)
            sym, signed_a = _pair_kernel(
                dist_full[:, b0:b1, None], dist_full[:, None, c0:c1], inv_r_bc, s
            )
            if c0 == b0:
                upper = np.triu(np.ones((b1 - b0, c1 - c0), dtype=bool), 1)
                sym = np.where(upper, sym, 0.0)
                signed_a = np.where(upper, signed_a, 0.0)
            log_u[:, b0:b1] += 0.5 * (sym - signed_a).sum(axis=2)
            log_u[:, c0:c1] += 0.5 * (sym + signed_a).sum(axis=1)
    return log_u


def _normalize_log_u(log_u: np.ndarray, valid: np.ndarray | None = None) -> np.ndarray:
    """log 域归一化并对 padded 候选列置零，行和严格 1。"""
    masked = np.where(valid, log_u, -np.inf) if valid is not None else log_u
    log_w = masked - logsumexp(masked, axis=1, keepdims=True)
    w_img = np.where(np.isfinite(log_w), np.exp(log_w), 0.0)
    w_img /= w_img.sum(axis=1, keepdims=True)
    return w_img


def _row_candidates(
    dist_full: np.ndarray, geometry: _PartitionGeometry
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """逐行独立给出距离升序索引、严格界候选数 ``m_cnt``、剪枝掩码与已算精确 ``log_u``。

    行 ``g`` 的选择只依赖该行距离与 ``geometry``，与 ``chunk_size`` 及同块其它行无关。
    对渐进展开的近邻 ranks 直接复算精确 ``log_u``，用其后缀最大值与 ``u_tail`` 拼出
    被丢弃中心的严格 ``log u`` 上界；满足 ``≤ threshold`` 即保证丢弃质量 ``≤ prune_tol``。
    """
    n_rows, n_images = dist_full.shape
    order = np.argsort(dist_full, axis=1)
    d_sorted = np.take_along_axis(dist_full, order, axis=1)
    centers = geometry.centers
    cap = min(n_images, _CANDIDATE_RANK_CAP)
    rank_tile = 16
    first_width = min(cap, rank_tile)
    first_idx = order[:, :first_width]
    log_u_near = np.full((n_rows, cap), -np.inf, dtype=np.float64)
    log_u_near[:, :first_width] = _log_u_columns(
        np.take_along_axis(dist_full, first_idx, axis=1),
        centers[first_idx],
        first_idx,
        dist_full,
        centers,
        geometry.s,
    )
    log_u_lb = log_u_near[:, 0]
    k_eff = -np.log(geometry.prune_tol / n_images)
    threshold = log_u_lb - k_eff
    # 反三角不等式 |d_b−d_c| ≤ r_bc ⇒ a ≥ −2s，故任意中心对
    # log f(a) ≤ −log(1+e^{−2s})；结合 r_bc ≤ d_b+d_c 对前 cap 近中心的精确代理，
    # 给出所有 rank ≥ cap 的单调上界 u_tail（无需全局 inv_r 表）。
    d_cap = d_sorted[:, cap - 1, None]
    denom_cap = d_cap + d_sorted[:, :cap]
    inv_cap = np.divide(1.0, denom_cap, out=np.zeros_like(denom_cap), where=denom_cap > 0.0)
    sym_cap, a_cap = _pair_kernel(d_cap, d_sorted[:, :cap], inv_cap, geometry.s)
    const = -np.log1p(np.exp(-2.0 * geometry.s))
    u_tail = (0.5 * (sym_cap - a_cap)).sum(axis=1) + (n_images - cap) * const
    tail_ok = u_tail <= threshold
    active = tail_ok.copy()
    for m0 in range(first_width, cap, rank_tile):
        rows_active = np.flatnonzero(active)
        if rows_active.size == 0:
            break
        m1 = min(m0 + rank_tile, cap)
        b_idx = order[rows_active, m0:m1]
        dist_b = np.take_along_axis(dist_full[rows_active], b_idx, axis=1)
        log_u_near[rows_active, m0:m1] = _log_u_columns(
            dist_b, centers[b_idx], b_idx, dist_full[rows_active], centers, geometry.s
        )
        combined = np.concatenate(
            [log_u_near[rows_active, :m1], u_tail[rows_active, None]], axis=1
        )
        suffix = np.maximum.accumulate(combined[:, ::-1], axis=1)[:, ::-1]
        active[rows_active] = suffix[:, m1 - 1] > threshold[rows_active]
    combined = np.concatenate([log_u_near, u_tail[:, None]], axis=1)
    u_suffix = np.maximum.accumulate(combined[:, ::-1], axis=1)[:, ::-1][:, :cap]
    reached = u_suffix <= threshold[:, None]
    reached[:, 0] = False  # rank 0 中心始终保留
    m_cnt = np.where(np.any(reached, axis=1), np.argmax(reached, axis=1), cap)
    prune_row = tail_ok & np.any(reached, axis=1) & (m_cnt < 0.7 * n_images)
    return order, m_cnt, prune_row, log_u_near


def _eval_block(
    chunk_points: np.ndarray,
    geometry: _PartitionGeometry,
    extra_cols: np.ndarray | None = None,
) -> dict:
    """逐行独立选择全量或严格有界候选路径，返回两组行结果。

    ``rows[0]`` / ``rows[1]`` 是全量行与剪枝行在原块内的行号；对应
    ``cand_idx`` (rows, width)、``valid`` (rows, width)、``w_img`` (rows, width)。
    当 ``extra_cols`` 给定时，剪枝行的最后一列即该行要求的单 home 镜像列。
    """
    n_rows = chunk_points.shape[0]
    n_images = geometry.centers.shape[0]
    dist_full = np.linalg.norm(chunk_points[:, None, :] - geometry.centers[None, :, :], axis=-1)
    order, m_cnt, prune_row, log_u_near = _row_candidates(dist_full, geometry)
    full_rows = np.flatnonzero(~prune_row)
    prune_rows = np.flatnonzero(prune_row)
    full_idx = np.broadcast_to(np.arange(n_images, dtype=np.int64), (full_rows.size, n_images))
    full_valid = np.ones((full_rows.size, n_images), dtype=bool)
    prune_idx = np.empty((prune_rows.size, 0), dtype=np.int64)
    prune_valid = np.ones((prune_rows.size, 0), dtype=bool)
    if prune_rows.size:
        width = max(int(m_cnt[prune_rows].max()), 1)
        column = np.arange(width, dtype=np.int64)[None, :]
        cand_idx = np.take_along_axis(
            order[prune_rows], np.repeat(column, prune_rows.size, axis=0), axis=1
        )
        cand_valid = column < m_cnt[prune_rows][:, None]
        cand_idx = np.where(cand_valid, cand_idx, 0)
        log_u = log_u_near[prune_rows, :width]
        if extra_cols is not None:
            home_col = np.asarray(extra_cols, dtype=np.int64)[prune_rows][:, None]
            cand_valid = cand_valid & (cand_idx != home_col)
            cand_idx = np.concatenate([cand_idx, home_col], axis=1)
            cand_valid = np.concatenate([cand_valid, np.ones((prune_rows.size, 1), dtype=bool)], axis=1)
            extra_log_u = _log_u_columns(
                dist_full[prune_rows][np.arange(prune_rows.size), home_col[:, 0]][:, None],
                geometry.centers[home_col[:, 0]][:, None, :],
                home_col,
                dist_full[prune_rows],
                geometry.centers,
                geometry.s,
            )
            log_u = np.concatenate([log_u, extra_log_u], axis=1)
        prune_idx, prune_valid = cand_idx, cand_valid
        prune_w = _normalize_log_u(log_u, cand_valid)
    else:
        prune_w = np.empty((0, 0), dtype=np.float64)
    full_w = (
        _normalize_log_u(_log_u_full(dist_full[full_rows], geometry.centers, geometry.s))
        if full_rows.size
        else np.empty((0, 0), dtype=np.float64)
    )
    return {
        "rows": (full_rows, prune_rows),
        "cand_idx": (full_idx, prune_idx),
        "valid": (full_valid, prune_valid),
        "w_img": (full_w, prune_w),
    }


def _as_positions(atom_positions: np.ndarray, *, allow_empty: bool) -> np.ndarray:
    coords = np.atleast_2d(np.asarray(atom_positions, dtype=np.float64))
    if coords.ndim != 2 or coords.shape[1] != 3 or not np.all(np.isfinite(coords)):
        raise ValueError(f"positions must be finite (natom, 3), got shape {coords.shape}")
    if not allow_empty and coords.shape[0] == 0:
        raise ValueError("positions must contain at least one atom")
    return coords


def _check_positive_int(value: int, name: str) -> int:
    if isinstance(value, bool) or int(value) != value or int(value) < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return int(value)
