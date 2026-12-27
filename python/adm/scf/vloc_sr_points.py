"""实空间短程局域势点值原语（``V_SR(r_g)``；纯 numpy，零 ``adm._core`` 依赖）。

**一句话**：给定每物种径向短程势表 ``v_sr,κ(r)``（均匀 ``sr`` 网格节点 + 节点值，与后端
``adm::build_short_radial_spline`` 同一表）与原子位置/物种/晶格，求任意点的实空间周期求和

    V_SR(x) = Σ_{a∈原胞} Σ_{L∈Z³, |x−τ_a−L·A| ≤ r_cut,κ(a)} v_sr,κ(a)(|x−τ_a−L·A|)

其中 ``v_sr,κ(r > r_cut,κ) ≡ 0``（严格截断），``A`` 的**行** = 晶格矢（Bohr），``τ_a`` = 原子
分数坐标原点下的笛卡尔位置（Bohr）。周期镜像枚举范围由晶格面间距与 ``max(cutoff_radii)``
保守推出（斜晶胞不漏镜像；测试以「壳层翻倍」对拍 < 1e-12）。

配合 :func:`adm.scf.g_series.eval_g_field_on_points`（长程 ``V_LR`` G 级数点值）即 AO 点势
``V_tot(r_g) = V_SR(r_g) + V_LR(r_g)`` 的两半；**短程不经 G 级数小 G 截断求和**（会丢短程
高频细节）。

径向插值：not-a-knot 三次样条（与后端 ``CubicSpline1D(NOT_A_KNOT)`` 同边界条件），节点表
来自 ``session.vloc_sr_radial_tables()``（同一表 ⇒ ``session.eval_vloc_sr_on_points`` 与本
函数逐位一致）。``r`` 超出节点表末节点 ⇒ 0（支撑外严格 0）。
"""

from __future__ import annotations

import numpy as np

__all__ = ["eval_vloc_sr_on_points"]


def _not_a_knot_second_derivatives(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """not-a-knot 三次样条的二阶导表 ``M``（Thomas 三对角，O(n)）。要求 ``n >= 4``。"""
    n = int(x.size)
    h = np.diff(x)
    d = np.diff(y) / h
    second = np.zeros(n, dtype=np.float64)
    if n < 4:
        return second
    # 未知量 M_1..M_{n-2}（n-2 个）；首末方程由 not-a-knot 条件消去 M_0 / M_{n-1}。
    size = n - 2
    lower = np.zeros(size, dtype=np.float64)   # 次对角（i 行对 M_{i-1} 的系数）
    diag = np.zeros(size, dtype=np.float64)
    upper = np.zeros(size, dtype=np.float64)   # 超对角
    rhs = np.zeros(size, dtype=np.float64)
    # 行 0（对应 M_1）：由 h1 M0 − (h0+h1) M1 + h0 M2 = 0 消去 M0。
    h0, h1 = h[0], h[1]
    diag[0] = h0 * (h0 + h1) / h1 + 2.0 * (h0 + h1)
    upper[0] = h1 - h0 * h0 / h1
    rhs[0] = 6.0 * (d[1] - d[0])
    for row in range(1, size - 1):
        index = row + 1  # = i
        lower[row] = h[index - 1]
        diag[row] = 2.0 * (h[index - 1] + h[index])
        upper[row] = h[index]
        rhs[row] = 6.0 * (d[index] - d[index - 1])
    # 行 size-1（对应 M_{n-2}）：由 not-a-knot 条件消去 M_{n-1}。
    hm2, hm1 = h[n - 3], h[n - 2]
    lower[size - 1] = hm2 - hm1 * hm1 / hm2
    diag[size - 1] = 2.0 * (hm2 + hm1) + hm1 * (hm2 + hm1) / hm2
    rhs[size - 1] = 6.0 * (d[n - 2] - d[n - 3])
    # Thomas 消元（原地前扫 + 回代）。
    for row in range(1, size):
        factor = lower[row] / diag[row - 1]
        diag[row] -= factor * upper[row - 1]
        rhs[row] -= factor * rhs[row - 1]
    interior = np.zeros(size, dtype=np.float64)
    interior[-1] = rhs[-1] / diag[-1]
    for row in range(size - 2, -1, -1):
        interior[row] = (rhs[row] - upper[row] * interior[row + 1]) / diag[row]
    second[1 : n - 1] = interior
    second[0] = ((h0 + h1) * interior[0] - h0 * interior[1]) / h1
    second[n - 1] = ((hm2 + hm1) * interior[-1] - hm1 * interior[-2]) / hm2
    return second


def _evaluate_spline(
    radii: np.ndarray, x: np.ndarray, y: np.ndarray, second: np.ndarray
) -> np.ndarray:
    """not-a-knot 三次样条求值；``r > x[-1]`` 或 ``r < x[0]`` 处返回 0（支撑外严格 0 口径）。"""
    out = np.zeros(radii.shape, dtype=np.float64)
    inside = (radii >= x[0]) & (radii <= x[-1])
    if not np.any(inside):
        return out
    query = radii[inside]
    index = np.searchsorted(x, query, side="right") - 1
    index = np.clip(index, 0, x.size - 2)
    h = x[index + 1] - x[index]
    left = x[index + 1] - query
    right = query - x[index]
    value = (
        second[index] * left**3 / (6.0 * h)
        + second[index + 1] * right**3 / (6.0 * h)
        + (y[index] - second[index] * h * h / 6.0) * left / h
        + (y[index + 1] - second[index + 1] * h * h / 6.0) * right / h
    )
    out[inside] = value
    return out


def _image_integer_offsets(lattice: np.ndarray, cutoff: float) -> np.ndarray:
    """保守周期镜像整数偏移集合（由晶格面间距推出；斜晶胞不漏镜像）。"""
    inverse = np.linalg.inv(lattice)
    plane_spacing = 1.0 / np.linalg.norm(inverse, axis=0)
    counts = np.maximum(1, np.ceil(cutoff / plane_spacing)).astype(np.int64)
    ranges = [np.arange(-int(c), int(c) + 1, dtype=np.int64) for c in counts]
    grid = np.stack(np.meshgrid(*ranges, indexing="ij"), axis=-1)
    return grid.reshape(-1, 3)


def eval_vloc_sr_on_points(
    points: np.ndarray,
    positions: np.ndarray,
    species_of_atom: np.ndarray,
    lattice: np.ndarray,
    v_sr_tables: object,
    r_nodes: object,
    cutoff_radii: np.ndarray,
    *,
    chunk_size: int = 2048,
) -> np.ndarray:
    """实空间短程局域势点值 ``V_SR(x)``（纯 numpy；显式入参、零 session 依赖）。

    定义（单位 Bohr / Ha，库仑常数 1）：对每个点 ``x``

        V_SR(x) = Σ_{a∈原胞} Σ_{L: |x−τ_a−L·A| ≤ r_cut,κ(a)} v_sr,κ(a)(|x−τ_a−L·A|)

    ``A`` 的**行** = 晶格矢（Bohr）；``v_sr,κ`` 在 ``r > r_cut,κ`` 严格 0。

    Args:
        points: ``(n_points, 3)`` float64 求值点（Bohr，笛卡尔）。
        positions: ``(natom, 3)`` float64 原胞内原子位置（Bohr）。
        species_of_atom: ``(natom,)`` int 逐原子物种号（取值域 ``0..nspecies-1``）。
        lattice: ``(3, 3)`` float64 晶格（**行** = 晶格矢，Bohr）。
        v_sr_tables: 逐物种 ``v_sr`` 节点值表（序列，长 = nspecies；每项一维 float64）。
        r_nodes: 径向节点表。一维 float64 数组（全部物种共用）或逐物种序列（长 = nspecies）。
        cutoff_radii: ``(nspecies,)`` 逐物种短程截断半径（Bohr，正数）。
        chunk_size: 点分块大小（正整数；控制 ``(块, 镜像)`` 临时数组规模）。

    Returns:
        ``(n_points,)`` float64 ``V_SR`` 值（Ha）。

    Raises:
        ValueError: 形状/dtype 非法、``points``/``positions``/``lattice`` 含 ``NaN/Inf``、
            ``lattice`` 奇异、``chunk_size`` 非正整数、物种号越界、表与节点长度不符。
    """
    query_points = np.asarray(points, dtype=np.float64)
    if query_points.ndim != 2 or query_points.shape[1] != 3:
        raise ValueError(
            f"points 须为 (n_points, 3) float64 数组（Bohr），收到形状 {query_points.shape}"
        )
    if not np.all(np.isfinite(query_points)):
        raise ValueError("points 含 NaN/Inf（求值点须有限）")
    atom_positions = np.asarray(positions, dtype=np.float64)
    if atom_positions.ndim != 2 or atom_positions.shape[1] != 3:
        raise ValueError(
            f"positions 须为 (natom, 3) float64 数组（Bohr），收到形状 {atom_positions.shape}"
        )
    if not np.all(np.isfinite(atom_positions)):
        raise ValueError("positions 含 NaN/Inf")
    species = np.asarray(species_of_atom).reshape(-1)
    if species.dtype.kind not in "iu":
        raise ValueError(f"species_of_atom 须为整数数组，收到 dtype {species.dtype}")
    species = species.astype(np.int64, copy=False)
    if species.size != atom_positions.shape[0]:
        raise ValueError(
            f"species_of_atom 长 {species.size} != positions 原子数 {atom_positions.shape[0]}"
        )
    cell = np.asarray(lattice, dtype=np.float64)
    if cell.shape != (3, 3):
        raise ValueError(f"lattice 须为 (3, 3) float64 数组（行 = 晶格矢），收到形状 {cell.shape}")
    if not np.all(np.isfinite(cell)):
        raise ValueError("lattice 含 NaN/Inf")
    if abs(float(np.linalg.det(cell))) <= 1e-12:
        raise ValueError("lattice 奇异（行列式 ≤ 1e-12），无法枚举周期镜像")
    if int(chunk_size) != chunk_size or int(chunk_size) <= 0:
        raise ValueError(f"chunk_size 须为正整数，收到 {chunk_size!r}")
    cutoffs = np.asarray(cutoff_radii, dtype=np.float64).reshape(-1)
    if cutoffs.size < 1 or not np.all(np.isfinite(cutoffs)) or np.any(cutoffs <= 0.0):
        raise ValueError("cutoff_radii 须为非空有限正数数组（Bohr）")
    tables = [np.asarray(table, dtype=np.float64).reshape(-1) for table in v_sr_tables]
    if len(tables) != cutoffs.size:
        raise ValueError(
            f"v_sr_tables 物种数 {len(tables)} != cutoff_radii 长 {cutoffs.size}"
        )
    if species.size and (int(species.min()) < 0 or int(species.max()) >= len(tables)):
        raise ValueError(
            f"species_of_atom 越界（取值须在 0..{len(tables) - 1}，"
            f"收到 [{int(species.min())}, {int(species.max())}]）"
        )
    node_tables = _resolve_nodes(r_nodes, len(tables))
    for kappa, table in enumerate(tables):
        if table.size != node_tables[kappa].size:
            raise ValueError(
                f"物种 {kappa} 的 v_sr 表长 {table.size} != 径向节点数 {node_tables[kappa].size}"
            )
        if table.size < 4:
            raise ValueError(f"物种 {kappa} 的 v_sr 径向节点数须 ≥ 4，收到 {table.size}")
    if query_points.shape[0] == 0:
        return np.zeros(0, dtype=np.float64)
    if species.size == 0:
        return np.zeros(query_points.shape[0], dtype=np.float64)
    second_tables = [
        _not_a_knot_second_derivatives(node_tables[kappa], tables[kappa])
        for kappa in range(len(tables))
    ]
    offsets = _image_integer_offsets(cell, float(np.max(cutoffs[species])))
    shifts = offsets @ cell  # (n_images, 3)
    result = np.zeros(query_points.shape[0], dtype=np.float64)
    step = int(chunk_size)
    for start in range(0, query_points.shape[0], step):
        stop = min(start + step, query_points.shape[0])
        block = query_points[start:stop]
        accumulator = np.zeros(stop - start, dtype=np.float64)
        for atom in range(atom_positions.shape[0]):
            kappa = int(species[atom])
            cutoff = float(cutoffs[kappa])
            centers = atom_positions[atom] + shifts  # (n_images, 3)
            deltas = block[:, None, :] - centers[None, :, :]
            radii = np.sqrt(np.sum(deltas * deltas, axis=2))
            inside = radii <= cutoff
            if not np.any(inside):
                continue
            values = _evaluate_spline(
                radii[inside], node_tables[kappa], tables[kappa], second_tables[kappa]
            )
            accumulator += _sum_per_point(inside, values)
        result[start:stop] = accumulator
    return result


def _sum_per_point(inside: np.ndarray, values: np.ndarray) -> np.ndarray:
    """把 ``inside`` 掩码下的样条值按点累加（``values`` 顺序 = 掩码 True 的行主序展平）。"""
    flat_mask = inside.reshape(-1)
    totals = np.zeros(inside.shape[0], dtype=np.float64)
    np.add.at(totals, np.nonzero(flat_mask)[0] // inside.shape[1], values)
    return totals


def _resolve_nodes(r_nodes: object, nspecies: int) -> list[np.ndarray]:
    """径向节点表归一化为逐物种一维 float64 数组列表。"""
    if isinstance(r_nodes, np.ndarray) and r_nodes.ndim == 1:
        shared = np.asarray(r_nodes, dtype=np.float64).reshape(-1)
        if not np.all(np.isfinite(shared)):
            raise ValueError("r_nodes 含 NaN/Inf")
        return [shared for _ in range(nspecies)]
    nodes = [np.asarray(item, dtype=np.float64).reshape(-1) for item in r_nodes]
    if len(nodes) != nspecies:
        raise ValueError(f"r_nodes 物种数 {len(nodes)} != v_sr_tables 物种数 {nspecies}")
    for kappa, table in enumerate(nodes):
        if not np.all(np.isfinite(table)):
            raise ValueError(f"r_nodes[{kappa}] 含 NaN/Inf")
    return nodes
