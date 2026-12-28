"""周期 Hartree 多极 Ewald 私有建表辅助（ADR-0089 增补 B1 §2/§3；纯 numpy/scipy，无新类型）。

空间 / 布局 / 单位 / 缩放约定（本模块唯一权威；公开面见 :mod:`adm.ao.hartree_multipole`）：
- 坐标：绝对笛卡尔 Bohr；``positions`` ``(natom, 3)``、``points`` ``(npts, 3)``；
  ``lattice`` ``(3, 3)`` 行晶格矢量 ``a_i``（Bohr），体积 ``Ω = |det(lattice)|``（Bohr³），
  倒格矢矩阵 ``recip = 2π·inv(lattice).T``（行 ``b_j`` 满足 ``a_i·b_j = 2πδ_ij``，Bohr⁻¹）；
  G 矢量 = 整数 Miller 行向量 ``k @ recip``（``k`` int64 ``(n_g, 3)``）。
- 场 / 能量 / 矩阵元单位 Ha；径向积分权 ``w_r_vol`` **已含体积元 r²**（配 ``∫ r²dr``，
  消费方不再乘 ``r²``）；点权（若使用）同样已含体积元。
- 通道顺序固定：``l = 0..l_max`` 外层、``m = -l..l`` 内层，``n_ch = (l_max+1)**2``；
  实球谐唯一实现 = :func:`adm.scf.spherical_harmonic.calc_real_spherical_harmonic`
  （正交归一 ``Y_00 = 1/sqrt(4π)``，无 Condon–Shortley）。G 球枚举排除 ``G = 0``；
  G = 0 背景常数 ``c_bg = −π Q_cell/(β²Ω)`` 单列、只在最终结果加一次。
- Ewald 分裂：``1/r = erfc(βr)/r + erf(βr)/r``，``β`` 单位 Bohr⁻¹（等价 Ewald α = β²）。
- 自由基线短程径向势用闭式 μ 原函数 ``B(d)`` 与 ``r'=r`` 精确分段 GL（kink-split）；
  多极短程用 ``θ = π t⁴`` 映射的勒让德展开核 ``K_l``（``β→0`` 极限 ``r_<^l/r_>^{l+1}``）。
"""

from __future__ import annotations

import hashlib
from collections import OrderedDict

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.interpolate import CubicSpline
from scipy.special import erfc, eval_legendre, spherical_jn

from adm.scf.potential import calc_vhartree
from adm.scf.spherical_harmonic import calc_real_spherical_harmonic

#: 圆周率（显式字面常量，避免平台宏差异）。
PI = 3.14159265358979323846
#: 多极短程径向求值网格步长 / 默认上限（Bohr）。
SR_DR = 0.01
SR_TABLE_R_MAX = 30.0
#: K_l 极角求积节点数（四次映射 θ = π t⁴ + GL）。
N_THETA_LEGENDRE = 96
#: 自由基线短程表默认步长 / 上限 / 每段 GL 节点数。
BASE_DR = 0.002
BASE_R_TAB_MAX = 30.0
N_LEG_BASE = 96
#: 自由基线长程 j0 积分 GL 节点数 / 单原子电荷积分 GL 节点数。
N_FT_BASE = 256
N_FT_CHARGE = 512
#: 通道 0 球谐常数 ``Y_00 = 1/√(4π)`` 与其倒数（标量基线短程表入 C++ 核前预乘 ``√(4π)``，
#: 让同一核的 ``Y_00`` 通道因子还原成物理径向势；见 :mod:`adm.ao.hartree_multipole`）。
Y00_CONST = 1.0 / np.sqrt(4.0 * PI)
Y00_INV = np.sqrt(4.0 * PI)
#: 模块级有界缓存容量（防测试改 β 累积内存）。
CACHE_LIMIT = 2
#: 点块大小（控制 W1 划分与自由晶格求和临时矩阵内存）。
POINT_BLOCK = 4096

_K_CACHE: OrderedDict[tuple, np.ndarray] = OrderedDict()
_BASE_CACHE: OrderedDict[tuple, dict] = OrderedDict()


def _store_cache(cache: OrderedDict, key: tuple, value: object) -> None:
    while len(cache) >= CACHE_LIMIT:
        cache.popitem(last=False)
    cache[key] = value


def channel_list(l_max: int) -> list[tuple[int, int]]:
    """通道表 ``[(l, m) ...]``（``l`` 升序外层、``m = −l..l`` 升序内层）。"""
    return [(l, m) for l in range(int(l_max) + 1) for m in range(-l, l + 1)]


def harmonic_matrix(l_max: int, unit_dirs: np.ndarray) -> np.ndarray:
    """实球谐矩阵 ``(n_dirs, n_ch)``（列序同 :func:`channel_list`；仅初始化/参考用）。"""
    directions = np.ascontiguousarray(np.asarray(unit_dirs, dtype=np.float64))
    values = [calc_real_spherical_harmonic(l, m, directions) for (l, m) in channel_list(l_max)]
    return np.stack(values, axis=1)


def g_sphere(
    recip: np.ndarray, g_cut: float, lattice: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """G 球：``|G| <= g_cut`` 的整数 Miller 集合（排除 G=0，闭球含 ±G 对称对）。

    返回 ``(g_cart (n_g, 3) float64, k_int (n_g, 3) int64)``（按 ``k_int`` 字典序排序）；满足
    ``g_cart @ lattice.T ≈ 2π·k_int``。整数上界 ``k_max_d = ceil(g_cut·‖a_d‖/(2π))`` 由
    ``|k_d| = |G·a_d|/(2π) <= |G|‖a_d‖/(2π)`` 给出（保守再按 ``|k @ recip| <= g_cut`` 过滤）。
    """
    cell = np.ascontiguousarray(np.asarray(lattice, dtype=np.float64))
    bound = np.ceil(float(g_cut) * np.linalg.norm(cell, axis=1) / (2.0 * PI)).astype(np.int64)
    axes = [np.arange(-int(bound[d]), int(bound[d]) + 1, dtype=np.int64) for d in range(3)]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    vectors = grid.astype(np.float64) @ np.asarray(recip, dtype=np.float64)
    squared = np.einsum("gi,gi->g", vectors, vectors)
    keep = squared <= float(g_cut) * float(g_cut)
    keep &= np.any(grid != 0, axis=1)
    k_int = grid[keep]
    vectors = vectors[keep]
    order = np.lexsort((k_int[:, 2], k_int[:, 1], k_int[:, 0]))
    return np.ascontiguousarray(vectors[order]), np.ascontiguousarray(k_int[order])


def read_free_density(free_mesh_r: object, free_rhoatom: object) -> dict:
    """把 UPF 约定 (``mesh.r``, ``rhoatom = 4πr²ρ``) 恢复成自由原子体密度封装（**唯一实现**）。

    ``r = 0`` 不禁置零：用前两个正节点线性外推到 ``r = 0`` 取 ``rho0 >= 0``；``r ∈ (r1, r_eff]``
    用 **log r 上的 CubicSpline**（`extrapolate=False`）；``r > r_eff`` 严格 0。
    ``r_eff`` 判据 ``rhoatom < 1e-8 且反向累计电荷 < 1e-7`` 的首个正节点；``rhoatom`` 的小负值
    噪声夹紧到 0 并记 ``clamped_count``。
    """
    radii = np.ascontiguousarray(np.asarray(free_mesh_r, dtype=np.float64)).reshape(-1)
    radial = np.ascontiguousarray(np.asarray(free_rhoatom, dtype=np.float64)).reshape(-1)
    if radii.shape != radial.shape:
        raise ValueError(f"free_mesh_r 与 free_rhoatom 形状不一致：{radii.shape} vs {radial.shape}")
    if radii.size < 10:
        raise ValueError(f"free_mesh_r 至少需 10 个节点，收到 {radii.size}")
    if not np.all(np.isfinite(radii)) or not np.all(np.isfinite(radial)):
        raise ValueError("free_mesh_r / free_rhoatom 含 NaN/Inf")
    if np.any(radii < 0.0) or np.any(np.diff(radii) <= 0.0):
        raise ValueError("free_mesh_r 必须非负且严格递增")
    if not np.any(radii > 0.0):
        raise ValueError("free_mesh_r 全为 0（无正半径节点）")
    mesh_digest = hashlib.sha256(radii.tobytes()).hexdigest()
    rho_digest = hashlib.sha256(radial.tobytes()).hexdigest()
    clamped = int(np.sum(radial < 0.0))
    radial = np.where(radial < 0.0, 0.0, radial)
    positive = radii > 0.0
    r_pos = np.ascontiguousarray(radii[positive])
    rhoatom_pos = np.ascontiguousarray(radial[positive])
    if r_pos.size < 2:
        raise ValueError("free_mesh_r 正半径节点不足 2 个（无法外推 r=0 体密度）")
    rho_vol = rhoatom_pos / (4.0 * PI * r_pos * r_pos)
    r1 = float(r_pos[0])
    slope = (rho_vol[1] - rho_vol[0]) / (r_pos[1] - r_pos[0])
    rho0 = max(0.0, float(rho_vol[0] - slope * r_pos[0]))
    log_r = np.log(r_pos)
    spline = CubicSpline(log_r, rho_vol, extrapolate=False)
    weights = np.zeros_like(log_r)
    weights[1:-1] = 0.5 * (log_r[2:] - log_r[:-2])
    weights[0] = 0.5 * (log_r[1] - log_r[0])
    weights[-1] = 0.5 * (log_r[-1] - log_r[-2])
    contrib = rhoatom_pos * r_pos * weights
    tail = np.cumsum(contrib[::-1])[::-1]
    hits = np.flatnonzero((rhoatom_pos < 1e-8) & (tail < 1e-7))
    r_eff = float(r_pos[hits[0]]) if hits.size else float(r_pos[-1])
    return {
        "r_pos": r_pos,
        "rhoatom_pos": rhoatom_pos,
        "rho0": rho0,
        "r1": r1,
        "r_eff": r_eff,
        "spline": spline,
        "clamped_count": clamped,
        "trapezoid_charge": float(np.sum(contrib)),
        "mesh_digest": mesh_digest,
        "rhoatom_digest": rho_digest,
    }


def rho_free_of_r(free: dict, radii: object) -> np.ndarray:
    """自由原子体密度 ``ρ_free(r)``（Bohr⁻³）：``r<=r1`` 取 ``rho0``、``(r1,r_eff]`` 取样条、外 0。"""
    array = np.asarray(radii, dtype=np.float64)
    flat = array.reshape(-1)
    result = np.zeros(flat.shape, dtype=np.float64)
    result[flat <= free["r1"]] = free["rho0"]
    inner = (flat > free["r1"]) & (flat <= free["r_eff"])
    if np.any(inner):
        result[inner] = np.asarray(free["spline"](np.log(flat[inner])), dtype=np.float64)
    return result.reshape(array.shape)


def free_atom_charge(free: dict, n_ft: int = N_FT_CHARGE) -> float:
    """单自由原子电荷 ``∫ ρ_free(r)·4πr²dr``（非原点 GL ``n_ft`` 点，范围 ``(0, r_eff)``）。"""
    nodes, weights = leggauss(int(n_ft))
    radii = 0.5 * free["r_eff"] * (nodes + 1.0)
    w_vol = 0.5 * free["r_eff"] * weights * radii * radii
    # w_vol 含 r² 但**不含角向 4π**（球对称全角度积分 ∫dΩ = 4π 由此处显式补上）。
    return float(4.0 * PI * np.sum(w_vol * rho_free_of_r(free, radii)))


def cosine_cutoff(radii: np.ndarray, r0_c: float, r1_c: float) -> np.ndarray:
    """紧支撑余弦窗 ``c_cut(r)``：``r<=r0_c`` 为 1、``r>=r1_c`` 严格 0、之间半余弦。"""
    array = np.asarray(radii, dtype=np.float64)
    window = np.zeros(array.shape, dtype=np.float64)
    window[array <= r0_c] = 1.0
    mid = (array > r0_c) & (array < r1_c)
    window[mid] = 0.5 * (1.0 + np.cos(PI * (array[mid] - r0_c) / (r1_c - r0_c)))
    return window


def image_offsets(limit: int) -> np.ndarray:
    """整数镜像偏移盒 ``[-limit, limit]^3``（固定 meshgrid ij 顺序，含 (0,0,0)）。"""
    axis = np.arange(-int(limit), int(limit) + 1, dtype=np.int64)
    return np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1).reshape(-1, 3)


def image_centers(
    positions: np.ndarray, lattice: np.ndarray, limit: int
) -> tuple[np.ndarray, np.ndarray]:
    """镜像中心列表 ``(centers (natom·n_off, 3), owner (natom·n_off,) int64)``（行 ``b·n_off+o``）。"""
    coords = np.ascontiguousarray(np.asarray(positions, dtype=np.float64))
    shifts = image_offsets(limit).astype(np.float64) @ np.asarray(lattice, dtype=np.float64)
    centers = (coords[:, None, :] + shifts[None, :, :]).reshape(-1, 3)
    owner = np.repeat(np.arange(coords.shape[0], dtype=np.int64), shifts.shape[0])
    return np.ascontiguousarray(centers), np.ascontiguousarray(owner)


def _distance_matrix(points: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """``(n_pts, n_centers)`` 欧氏距离（BLAS 内积形态，避免 3 维广播临时内存）。"""
    x2 = np.einsum("gi,gi->g", points, points)
    c2 = np.einsum("gi,gi->g", centers, centers)
    squared = x2[:, None] + c2[None, :] - 2.0 * (points @ centers.T)
    return np.sqrt(np.maximum(squared, 0.0))


def home_partition(
    points: np.ndarray,
    positions: np.ndarray,
    lattice: np.ndarray,
    r0_c: float,
    r1_c: float,
    L_c: int,
    free_fn: object,
) -> tuple[np.ndarray, dict]:
    """紧支撑 W1 划分的 home 权重 ``p_home (npts, natom)``（列 ``b`` = 单 home 中心 ``(b,0)`` 权）。

    归一权重 ``p_{b,L}(x) = g_{b,L}(x)/Σ_{b',L'} g_{b',L'}(x)``，``g = rho_free(d)·c_cut(d)``，
    分母对盒 ``L ∈ [-L_c, L_c]³`` 求和；同时做精确几何覆盖自检（外盒中心到任一原子 home 中心
    的最小间距须 ``> 2·r1_c``，否则抛 ``ValueError`` 提示增大 ``L_c``）。
    """
    coords = np.ascontiguousarray(np.asarray(positions, dtype=np.float64))
    cell = np.ascontiguousarray(np.asarray(lattice, dtype=np.float64))
    x = np.ascontiguousarray(np.asarray(points, dtype=np.float64))
    natom = coords.shape[0]
    offsets = image_offsets(L_c)
    shifts = offsets.astype(np.float64) @ cell
    centers = np.ascontiguousarray((coords[:, None, :] + shifts[None, :, :]).reshape(-1, 3))
    zero = np.flatnonzero(np.all(offsets == 0, axis=1))
    if zero.size != 1:
        raise ValueError("镜像偏移盒缺少唯一 (0,0,0) 参考偏移")
    ref_idx = np.arange(natom, dtype=np.int64) * offsets.shape[0] + int(zero[0])
    if not np.allclose(centers[ref_idx], coords, atol=1e-12, rtol=0.0):
        raise ValueError("home 参考镜像中心与原子位置不一致（lattice/positions 单位检查）")
    _require_outer_cover(coords, cell, int(L_c), float(r1_c))
    p_home = np.zeros((x.shape[0], natom), dtype=np.float64)
    min_denom = float("inf")
    max_dev = 0.0
    for start in range(0, x.shape[0], POINT_BLOCK):
        stop = min(start + POINT_BLOCK, x.shape[0])
        dist = _distance_matrix(x[start:stop], centers)
        near = dist < float(r1_c)
        weights = np.zeros(dist.shape, dtype=np.float64)
        if np.any(near):
            d_near = dist[near]
            weights[near] = free_fn(d_near) * cosine_cutoff(d_near, float(r0_c), float(r1_c))
        denom = weights.sum(axis=1)
        min_denom = min(min_denom, float(denom.min()))
        full = np.zeros_like(weights)
        safe = denom > 0.0
        full[safe] = weights[safe] / denom[safe, None]
        max_dev = max(max_dev, float(np.max(np.abs(full.sum(axis=1) - 1.0))))
        p_home[start:stop] = full[:, ref_idx]
    info = {"min_denom": min_denom, "sum_p_max_dev": max_dev, "L_c": int(L_c)}
    return p_home, info


def _require_outer_cover(
    coords: np.ndarray, cell: np.ndarray, limit: int, r1_c: float
) -> None:
    """几何覆盖自检：放大盒 ``limit+1`` 的盒外镜像中心须离所有原子 ``> 2·r1_c``。"""
    outer = image_offsets(limit + 1)
    outer = outer[~np.all(np.abs(outer) <= limit, axis=1)]
    if outer.shape[0] == 0:
        return
    shifts = outer.astype(np.float64) @ cell
    centers = (coords[:, None, :] + shifts[None, :, :]).reshape(-1, 3)
    dist = _distance_matrix(centers, coords)
    d_min = float(dist.min())
    if d_min <= 2.0 * r1_c:
        raise ValueError(
            f"镜像盒 L_c={limit} 覆盖不足：盒外镜像中心到原子最小间距 {d_min:.6g} "
            f"<= 2·r1_c={2.0 * r1_c:.6g} Hadamard-球内可能落入外盒中心，请增大 L_c"
        )


def free_lattice_density(
    points: np.ndarray,
    positions: np.ndarray,
    lattice: np.ndarray,
    L_free_lat: int,
    free_fn: object,
    r_eff: float,
) -> np.ndarray:
    """自由原子晶格叠加密度 ``n_free^lat(x) = Σ_c ρ_free(|x−c|)``（盒 ``L_free_lat``，``d<=r_eff``）。"""
    x = np.ascontiguousarray(np.asarray(points, dtype=np.float64))
    centers, _owner = image_centers(positions, lattice, int(L_free_lat))
    total = np.zeros(x.shape[0], dtype=np.float64)
    for start in range(0, x.shape[0], POINT_BLOCK):
        stop = min(start + POINT_BLOCK, x.shape[0])
        dist = _distance_matrix(x[start:stop], centers)
        near = dist <= float(r_eff)
        if np.any(near):
            total[start:stop] = np.where(near, free_fn(np.where(near, dist, 0.0)), 0.0).sum(
                axis=1
            )
    return total


def legendre_core(
    beta: float, r_nodes: np.ndarray, r_v: np.ndarray, l_max: int, n_theta: int = N_THETA_LEGENDRE
) -> np.ndarray:
    """勒让德展开核 ``K_l (l_max+1, n_rv, n_r)``（模块级有界缓存，键为内容摘要 + 标量参数）。"""
    nodes = np.ascontiguousarray(np.asarray(r_nodes, dtype=np.float64))
    table_r = np.ascontiguousarray(np.asarray(r_v, dtype=np.float64))
    key = (
        float(beta),
        hashlib.sha256(nodes.tobytes()).hexdigest(),
        hashlib.sha256(table_r.tobytes()).hexdigest(),
        int(l_max),
        int(n_theta),
    )
    cached = _K_CACHE.get(key)
    if cached is not None:
        _K_CACHE.move_to_end(key)
        return cached
    t0, wt0 = leggauss(int(n_theta))
    t = 0.5 * (t0 + 1.0)
    weights = 0.5 * wt0
    theta = PI * t**4
    angular = weights * (2.0 * PI * t**3 * np.sin(theta))
    sin_half2 = np.sin(0.5 * theta) ** 2
    cos_theta = np.cos(theta)
    kernels = np.empty((int(l_max) + 1, table_r.size, nodes.size), dtype=np.float64)
    block = 32
    for start in range(0, table_r.size, block):
        stop = min(start + block, table_r.size)
        radii = table_r[start:stop]
        diff = radii[:, None, None] - nodes[None, :, None]
        squared = (
            diff * diff
            + 4.0 * nodes[None, :, None] * radii[:, None, None] * sin_half2[None, None, :]
        )
        distance = np.sqrt(np.maximum(squared, 0.0))
        safe = np.where(distance > 1e-13, distance, 1.0)
        kernel = np.where(distance > 1e-13, erfc(beta * distance) / safe, 2.0 * beta / np.sqrt(PI))
        for l in range(int(l_max) + 1):
            angular_l = (2 * l + 1) * angular * eval_legendre(l, cos_theta)
            kernels[l, start:stop, :] = np.einsum("t,bct->bc", angular_l, kernel)
    _store_cache(_K_CACHE, key, kernels)
    return kernels


def vsr_tables(
    kernel: np.ndarray, f_channels: np.ndarray, w_r_vol: np.ndarray, l_max: int
) -> np.ndarray:
    """多极短程径向势表 ``(natom, n_rv, n_ch)``：按 ``l`` 分组 BLAS
    ``Vtab[b, :, ch] = 4π/(2l+1) · (K_l·w_r_vol) @ F[b,lm,:]^T``。"""
    natom, n_ch, _n_r = f_channels.shape
    tables_out = np.zeros((natom, kernel.shape[1], n_ch), dtype=np.float64)
    weighted_r = np.asarray(w_r_vol, dtype=np.float64)
    index = 0
    for l in range(int(l_max) + 1):
        width = 2 * l + 1
        cols = slice(index, index + width)
        weighted = kernel[l] * weighted_r[None, :]
        scale = 4.0 * PI / (2 * l + 1)
        for b in range(natom):
            tables_out[b, :, cols] = scale * (weighted @ f_channels[b, cols, :].T)
        index += width
    return tables_out


def tail_radius(envelope: np.ndarray, r_v: np.ndarray, tail_tol: float) -> float:
    """尾包络 ``< tail_tol`` 且其后全部节点亦 ``< tail_tol`` 的首个半径（``r_v[max(i0,1)]``）。"""
    values = np.asarray(envelope, dtype=np.float64)
    remaining = np.maximum.accumulate(values[::-1])[::-1]
    hits = np.flatnonzero(remaining < float(tail_tol))
    if hits.size == 0:
        raise ValueError("径向势表尾未衰减到 tail_tol：请增大 sr_table_r_max 或检查参数")
    index = max(int(hits[0]), 1)
    return float(np.asarray(r_v, dtype=np.float64)[index])


def pack_spline_coeffs(r_v: np.ndarray, tables_in: np.ndarray) -> np.ndarray:
    """逐表 ``CubicSpline`` 系数 → ``(n_table, n_ch, n_seg, 4)`` C 连续 float64（Horner 降幂）。"""
    grid = np.asarray(r_v, dtype=np.float64)
    values = np.asarray(tables_in, dtype=np.float64)
    stacked = np.stack(
        [CubicSpline(grid, values[t], axis=0).c for t in range(values.shape[0])], axis=0
    )
    # stacked: (n_table, 4, n_seg, n_ch)（scipy CubicSpline.c 轴序）→ (n_table, n_ch, n_seg, 4)。
    return np.ascontiguousarray(np.transpose(stacked, (0, 3, 2, 1)))


def scalar_spline_coeffs(r_v: np.ndarray, values: np.ndarray) -> np.ndarray:
    """单张标量表样条系数 → ``(1, 1, n_seg, 4)`` C 连续 float64（基线 ``n_ch = 1`` 视图）。"""
    coeffs = CubicSpline(np.asarray(r_v, dtype=np.float64), np.asarray(values, dtype=np.float64)).c
    return np.ascontiguousarray(np.transpose(coeffs, (1, 0))[None, None, :, :])


def _b_kernel(distances: np.ndarray, beta: float) -> np.ndarray:
    """自由原子闭式 μ 原函数 ``B(d) = d·erfc(βd) + (1 − e^{−β²d²})/(β√π)``。"""
    return distances * erfc(beta * distances) + (1.0 - np.exp(-beta * beta * distances * distances)) / (
        beta * np.sqrt(PI)
    )


def free_short_range(
    free: dict,
    beta: float,
    free_r_src: float | None,
    base_dr: float = BASE_DR,
    n_leg: int = N_LEG_BASE,
    r_tab_max: float = BASE_R_TAB_MAX,
) -> dict:
    """自由原子基线短程径向势表 ``V_tab_base``（kink-split 分段 GL，``r'=r`` 处精确分段）。

    ``V(r) = (2π/r)∫_0^{R_src} ρ_free(r')·r'·[B(r+r') − B(|r−r'|)] dr'``；``r=0`` 取解析极限
    ``4π∫ ρ_free(r')·r'·erfc(βr') dr'``。返回含 ``r_v / values / r_cut / coeffs / cache_hit``。
    """
    r_src = float(max(free["r_eff"] + 0.5, 16.0) if free_r_src is None else free_r_src)
    if r_src < free["r_eff"]:
        raise ValueError(f"free_r_src={r_src} 必须 >= r_eff={free['r_eff']}")
    key = (
        free["mesh_digest"],
        free["rhoatom_digest"],
        round(float(beta), 12),
        None if free_r_src is None else round(float(free_r_src), 12),
        round(float(base_dr), 12),
        int(n_leg),
        round(float(r_tab_max), 12),
    )
    cached = _BASE_CACHE.get(key)
    if cached is not None:
        _BASE_CACHE.move_to_end(key)
        return {**cached, "cache_hit": True}
    n_tab = int(round(r_tab_max / base_dr)) + 1
    r_v = np.arange(n_tab, dtype=np.float64) * float(base_dr)
    t0, w0 = leggauss(int(n_leg))
    values = np.empty(n_tab, dtype=np.float64)
    r_zero = 0.5 * r_src * (t0 + 1.0)
    w_zero = 0.5 * r_src * w0
    values[0] = 4.0 * PI * float(
        np.sum(w_zero * rho_free_of_r(free, r_zero) * r_zero * erfc(float(beta) * r_zero))
    )
    block = 128
    for start in range(1, n_tab, block):
        stop = min(start + block, n_tab)
        radii = r_v[start:stop]
        total = np.zeros_like(radii)
        upper = np.minimum(radii, r_src)
        nodes = 0.5 * upper[:, None] * t0[None, :] + 0.5 * upper[:, None]
        weights = 0.5 * upper[:, None] * w0[None, :]
        total += np.sum(
            weights
            * rho_free_of_r(free, nodes)
            * nodes
            * (
                _b_kernel(radii[:, None] + nodes, float(beta))
                - _b_kernel(np.abs(radii[:, None] - nodes), float(beta))
            ),
            axis=1,
        )
        inside = radii < r_src
        if np.any(inside):
            sub = radii[inside]
            span = r_src - sub
            nodes = 0.5 * span[:, None] * t0[None, :] + 0.5 * (r_src + sub)[:, None]
            weights = 0.5 * span[:, None] * w0[None, :]
            total[inside] += np.sum(
                weights
                * rho_free_of_r(free, nodes)
                * nodes
                * (
                    _b_kernel(sub[:, None] + nodes, float(beta))
                    - _b_kernel(np.abs(sub[:, None] - nodes), float(beta))
                ),
                axis=1,
            )
        values[start:stop] = (2.0 * PI / radii) * total
    r_cut = tail_radius(np.abs(values), r_v, 1e-12)
    if not r_cut <= 0.85 * float(r_tab_max):
        raise ValueError(
            f"基线短程 r_cut_base={r_cut:.6g} 超过 0.85·{float(r_tab_max):.6g}：请增大 base 表上限"
        )
    result = {
        "r_v": r_v,
        "values": values,
        "r_cut": r_cut,
        "coeffs": scalar_spline_coeffs(r_v, values),
        "free_r_src": r_src,
    }
    _store_cache(_BASE_CACHE, key, result)
    return {**result, "cache_hit": False}


def multipole_long_range(
    g_cart: np.ndarray,
    positions: np.ndarray,
    lattice: np.ndarray,
    beta: float,
    l_max: int,
    f_channels: np.ndarray,
    r_nodes: np.ndarray,
    w_r_vol: np.ndarray,
) -> np.ndarray:
    """多极长程 G 场系数 ``vg_lr(G)``（含 ``4π/(Ω G²)`` 与 Ewald 阻尼 ``exp(−G²/(4β²))``）。

    ``ρ_δn(G)/Ω = Σ_{b,l,m} [4π(−i)^l/Ω]·Y_lm(Ĝ)·F_{b,lm}(|G|)·e^{−iG·τ_b}``，交公开
    :func:`adm.scf.potential.calc_vhartree`（``G=0`` 置零）后再乘阻尼。
    """
    rows = np.ascontiguousarray(np.asarray(g_cart, dtype=np.float64))
    coords = np.asarray(positions, dtype=np.float64)
    omega = abs(float(np.linalg.det(np.asarray(lattice, dtype=np.float64))))
    q = np.sqrt(np.einsum("gi,gi->g", rows, rows))
    phase = np.exp(-1j * (rows @ coords.T))
    directions = rows / np.where(q > 0.0, q, 1.0)[:, None]
    harmonics = harmonic_matrix(int(l_max), directions)
    nodes = np.asarray(r_nodes, dtype=np.float64)
    weights = np.asarray(w_r_vol, dtype=np.float64)
    rho_over_omega = np.zeros(rows.shape[0], dtype=np.complex128)
    index = 0
    for l in range(int(l_max) + 1):
        width = 2 * l + 1
        cols = slice(index, index + width)
        bessel = spherical_jn(l, q[:, None] * nodes[None, :]) * weights[None, :]
        fourier = f_channels[:, cols, :] @ bessel.T
        selected = harmonics[:, cols]
        factor = 4.0 * PI * ((-1j) ** l) / omega
        for b in range(coords.shape[0]):
            rho_over_omega += factor * np.sum(selected * fourier[b].T, axis=1) * phase[:, b]
        index += width
    squared = q * q
    damped = np.exp(-squared / (4.0 * beta * beta))
    return np.asarray(calc_vhartree(rho_over_omega, squared), dtype=np.complex128) * damped


def free_long_range(
    g_cart: np.ndarray,
    positions: np.ndarray,
    lattice: np.ndarray,
    beta: float,
    free: dict,
    n_ft: int = N_FT_BASE,
    r_ft: float | None = None,
) -> np.ndarray:
    """自由基线长程 G 场系数 ``vg_base(G)``：``F_0(q) = ∫ w_vol ρ_free(r) j_0(qr) dr`` 经
    ``ρ_base(G)/Ω = (4π y00/Ω)·F_0(|G|)·Σ_e^{−iG·τ_a}`` → ``calc_vhartree`` → Ewald 阻尼。"""
    rows = np.ascontiguousarray(np.asarray(g_cart, dtype=np.float64))
    coords = np.asarray(positions, dtype=np.float64)
    omega = abs(float(np.linalg.det(np.asarray(lattice, dtype=np.float64))))
    r_ft_used = float(max(free["r_eff"] + 1.0, 21.0) if r_ft is None else r_ft)
    if r_ft_used < free["r_eff"]:
        raise ValueError(f"R_ft={r_ft_used} 必须 >= r_eff={free['r_eff']}")
    nodes, weights = leggauss(int(n_ft))
    radii = 0.5 * r_ft_used * (nodes + 1.0)
    w_vol = 0.5 * r_ft_used * weights * radii * radii
    rho_ft = rho_free_of_r(free, radii)
    q = np.sqrt(np.einsum("gi,gi->g", rows, rows))
    j0 = spherical_jn(0, q[:, None] * radii[None, :])
    f0 = (j0 * w_vol[None, :]) @ rho_ft
    phase = np.sum(np.exp(-1j * (rows @ coords.T)), axis=1)
    # 球对称密度傅里叶变换 = 4π·∫ r²ρ(r) j_0(qr) dr（角向积分给 4π；F0 已含 r² 权）。
    # 与多极通道公式的等价写法：4π·y_00·(F_ch) 其中 F_ch = √(4π)·F0 = (4π y_00)^{-1}-归一通道投影。
    rho_over_omega = (4.0 * PI / omega) * f0 * phase
    squared = q * q
    damped = np.exp(-squared / (4.0 * beta * beta))
    return np.asarray(calc_vhartree(rho_over_omega, squared), dtype=np.complex128) * damped
