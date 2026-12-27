"""AO 原子对块装配（`(I, J, R)` 键控稠密块）与 k 折叠（元素级 CSR）。

角向 + 径向的闭式（本仓库约定，``adm.ao.angular`` 的实球谐/实 Gaunt）::

    <φ_{1,l1m1} | O | φ_{2,l2m2}>(R)
      = 4π Σ_{l=|l1−l2|}^{l1+l2} Σ_m (−1)^{(l1−l2−l)/2} G(l1,m1,l2,m2,l,m)
            · G_l^{O}(|R|) · (|R|^l y_lm(R))

其中 ``G_l^{O}`` 是 :class:`adm.ao.two_center.AoTwoCenterTable` 的表值（``S_l(R)/R^l``），
``|R|^l y_lm(R)`` 是正则立体谐（:func:`adm.ao.angular.calc_solid_harmonic`）。
相位因子 ``i^{l1−l2}(−i)^l = (−1)^{(l1−l2−l)/2}``（仅偶宇称 ``l1+l2+l`` 项非零）。
稀疏性：``|R| ≥ rcut_1 + rcut_2`` 精确为 0（表截断）+ Gaunt/宇称选择规则（块内精确 0）。

k 折叠（P=1，不做 ScaLAPACK）：``H_{IJ}(k) = Σ_S H_{IJ}(R) e^{i k·(S·L)}``（``S`` = 镜像格矢），
直接落成元素级 CSR（:class:`adm.ao.sparse.AoCsrMatrix`；**不补齐块**）。
"""

from __future__ import annotations

import numpy as np

from adm.ao.angular import calc_solid_harmonic
from adm.ao.sparse import AoCsrMatrix, build_csr_from_coo
from adm.ao.two_center import AoTwoCenterTable, calc_profile_values_batch

__all__ = [
    "calc_system_layout",
    "calc_pair_block",
    "calc_angular_weight_gradient",
    "assemble_pair_blocks",
    "add_pair_blocks",
    "fold_to_k",
]


def calc_system_layout(bases: tuple | list, atom_basis: np.ndarray) -> tuple[int, np.ndarray]:
    """体系 AO 基函数布局：``(n_functions, atom_offsets)``（``atom_offsets`` 长度 natom+1）。

    每原子内的基函数序 = basis 的 ``meta.orbitals`` 序（(l, zeta) 升序），每条轨道按 m 升序
    ``−l..+l`` 展开（与 ``adm.ao_basis`` 契约的 m 序一致）。

    Args
        bases: 物种 basis 列表。
        atom_basis: (natom,) 每原子用哪个 basis 的下标。

    Returns
        ``(n_functions, atom_offsets)``：``atom_offsets[atom]`` 是该原子首个基函数的全局下标。

    Raises
        ValueError: ``atom_basis`` 含越界下标。
    """
    mapping = np.asarray(atom_basis, dtype=np.int64)
    sizes = np.array(
        [sum(2 * int(orbital["l"]) + 1 for orbital in basis.meta["orbitals"]) for basis in bases],
        dtype=np.int64,
    )
    if mapping.size and (mapping.min() < 0 or mapping.max() >= sizes.size):
        raise ValueError(f"atom_basis index out of range for {sizes.size} bases")
    counts = sizes[mapping]
    atom_offsets = np.concatenate(([0], np.cumsum(counts))).astype(np.int64)
    return int(atom_offsets[-1]), atom_offsets


def assemble_pair_blocks(
    bases: tuple | list,
    atom_basis: np.ndarray,
    gaunt: dict[tuple[int, int, int], np.ndarray],
    table: AoTwoCenterTable,
    positions: np.ndarray,
    lattice: np.ndarray | None,
    pairs: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> dict[str, dict[tuple[int, int, tuple[int, int, int]], np.ndarray]]:
    """按 ``(I, J, offset)`` 键控装配稠密块（每个算子一份 dict）。

    Args
        bases: 物种 basis 列表（顺序与 ``atom_basis``/``table`` 构建时一致）。
        atom_basis: (natom,) 每个原子用哪个 basis 的下标。
        gaunt: :func:`adm.ao.angular.build_gaunt_table` 的表。
        table: :class:`adm.ao.two_center.AoTwoCenterTable`。
        positions: (natom, 3) 坐标（Bohr）。
        lattice: (3, 3) 晶格矢量（行，Bohr）或 ``None``（孤立分子）。
        pairs: :func:`adm.ao.neighbors.build_neighbor_pairs` 的输出。

    Returns
        ``{operator: {(atom_i, atom_j, (ox, oy, oz)): 块 (n_i, n_j)}}``；离截断外的对跳过
        （应已被近邻表排除，此处双保险）。

    Raises
        KeyError: 表缺 ``(radial_a, radial_b, l)`` 键（表与 basis 不匹配）。
    """
    coords = np.atleast_2d(np.asarray(positions, dtype=np.float64))
    mapping = np.asarray(atom_basis, dtype=np.int64)
    cell = _as_cell(lattice)
    _, atom_offsets = calc_system_layout(bases, mapping)
    group_cache = [
        _calc_basis_groups(basis, table.basis_radial_offsets[index])
        for index, basis in enumerate(bases)
    ]
    first, second, offsets = pairs
    blocks: dict[str, dict[tuple[int, int, tuple[int, int, int]], np.ndarray]] = {
        operator: {} for operator in table.operators
    }
    for pair_index in range(first.size):
        atom_i = int(first[pair_index])
        atom_j = int(second[pair_index])
        vector = coords[atom_j] + offsets[pair_index].astype(np.float64) @ cell - coords[atom_i]
        radius = float(np.linalg.norm(vector))
        basis_i, basis_j = int(mapping[atom_i]), int(mapping[atom_j])
        cutoff = float(bases[basis_i].meta["rcut"]) + float(bases[basis_j].meta["rcut"])
        if radius >= cutoff:
            continue
        size_i = int(atom_offsets[atom_i + 1] - atom_offsets[atom_i])
        size_j = int(atom_offsets[atom_j + 1] - atom_offsets[atom_j])
        solid = {
            angular: calc_solid_harmonic(angular, vector[np.newaxis, :])[0]
            for angular in range(
                int(bases[basis_i].meta["lmax"]) + int(bases[basis_j].meta["lmax"]) + 1
            )
        }
        key = (atom_i, atom_j, tuple(int(value) for value in offsets[pair_index]))
        radii = np.array([radius], dtype=np.float64)
        for operator in table.operators:
            values = calc_profile_values_batch(table, radii, operator)[0]
            block = np.zeros((size_i, size_j), dtype=np.float64)
            _fill_block(block, group_cache[basis_i], group_cache[basis_j], table, gaunt,
                        values, solid)
            blocks[operator][key] = block
    return blocks


def calc_pair_block(
    groups_left: tuple,
    groups_right: tuple,
    table: AoTwoCenterTable,
    gaunt: dict[tuple[int, int, int], np.ndarray],
    vector: np.ndarray,
    operator: str,
    *,
    ordered_keys: bool = False,
    values: np.ndarray | None = None,
    solid: dict[int, np.ndarray] | None = None,
) -> np.ndarray:
    """通用矩形双中心块装配（S/T 同族与 KB 交叉族共享的唯一角向装配入口）。

    ``vector`` 是从左族中心指向右族中心的笛卡尔位移（Bohr）；块指标序为
    「左族 ``groups_left`` 展开 × 右族 ``groups_right`` 展开」，每组
    ``(l, n_zeta_or_1, function_start, radial_ids)``，右族为 β 通道时 ``n_zeta=1``
    且 ``function_start`` 为该 β 通道在 β 基函数序中的起点。
    ``ordered_keys=False`` 用同族对称键 ``(min(a,b), max(a,b), l)``；
    ``True`` 用有序交叉键 ``(a, b, l)``（KB 投影表，禁左右交换）。
    ``values`` 可传预计算的 ``(n_keys,)`` 表值（批量求值复用）。
    """
    cartesian = np.asarray(vector, dtype=np.float64).reshape(3)
    radius = float(np.linalg.norm(cartesian))
    if values is None:
        values = calc_profile_values_batch(table, np.array([radius]), operator)[0]
    if solid is None:
        max_l = max(group[0] for group in groups_left) + max(group[0] for group in groups_right)
        solid = {
            angular: calc_solid_harmonic(angular, cartesian[np.newaxis, :])[0]
            for angular in range(max_l + 1)
        }
    n_rows = sum(n_zeta * (2 * l + 1) for l, n_zeta, _, _ in groups_left)
    n_cols = sum(n_zeta * (2 * l + 1) for l, n_zeta, _, _ in groups_right)
    block = np.zeros((n_rows, n_cols), dtype=np.float64)
    _fill_block(
        block, groups_left, groups_right, table, gaunt, values, solid,
        ordered_keys=ordered_keys,
    )
    return block


def calc_angular_weight_gradient(
    gaunt: dict[tuple[int, int, int], np.ndarray],
    l1: int,
    l2: int,
    angular: int,
    solid_gradient: np.ndarray,
) -> np.ndarray:
    """``∂/∂d_α [4π·相位·Σ_m G(l1,m1,l2,m2,l,m)·(|d|^l y_lm(d̂))]``。

    ``solid_gradient`` 形状 ``(3, 2l+1)``，为正则立体谐对笛卡尔位移的解析梯度；
    返回 ``(3, 2l1+1, 2l2+1)``。
    """
    sign = _angular_sign(l1, l2, angular)
    weighted = np.einsum("abm,cm->cab", gaunt[(l1, l2, angular)], solid_gradient)
    return 4.0 * np.pi * sign * weighted


def add_pair_blocks(
    first: dict[tuple[int, int, tuple[int, int, int]], np.ndarray],
    second: dict[tuple[int, int, tuple[int, int, int]], np.ndarray],
) -> dict[tuple[int, int, tuple[int, int, int]], np.ndarray]:
    """逐 ``(I, J, offset)`` 块相加（势块与 S/T 块合流为 ``H_eff`` 块，再走 ``fold_to_k``）。

    两个块集的键可以不同（缺块按零块处理）；形状不一致显式报错。不改输入块内容。
    """
    result: dict[tuple[int, int, tuple[int, int, int]], np.ndarray] = {}
    for key in sorted(set(first) | set(second)):
        block = first.get(key)
        other = second.get(key)
        if block is None:
            result[key] = np.array(other, dtype=np.float64, copy=True)
        elif other is None:
            result[key] = np.array(block, dtype=np.float64, copy=True)
        elif block.shape != other.shape:
            raise ValueError(f"block shapes differ at {key}: {block.shape} vs {other.shape}")
        else:
            result[key] = block + other
    return result


def fold_to_k(
    blocks: dict[str, dict[tuple[int, int, tuple[int, int, int]], np.ndarray]],
    lattice: np.ndarray | None,
    k_point: np.ndarray | None,
    bases: tuple | list,
    atom_basis: np.ndarray,
) -> dict[str, AoCsrMatrix]:
    """k 折叠 ``M_{IJ}(k) = Σ_S M_{IJ}(R) e^{i k·(S·L)}``，直接落成元素级 CSR。

    Args
        blocks: :func:`assemble_pair_blocks` 的输出。
        lattice: (3, 3) 晶格矢量或 ``None``。
        k_point: (3,) 笛卡尔 k 点（Bohr⁻¹）；``None`` = Γ 点（相位恒 1，实数矩阵）。
        bases, atom_basis: 布局来源（与装配时一致）。

    Returns
        ``{operator: AoCsrMatrix}``；Γ 点实数、非 Γ 点 complex128。
    """
    n_functions, atom_offsets = calc_system_layout(bases, atom_basis)
    cell = _as_cell(lattice)
    wavevector = np.zeros(3, dtype=np.float64) if k_point is None else np.asarray(
        k_point, dtype=np.float64
    )
    gamma = bool(np.all(wavevector == 0.0))
    result: dict[str, AoCsrMatrix] = {}
    for operator, operator_blocks in blocks.items():
        row_parts: list[np.ndarray] = []
        col_parts: list[np.ndarray] = []
        value_parts: list[np.ndarray] = []
        for (atom_i, atom_j, offset), block in operator_blocks.items():
            rows = atom_offsets[atom_i] + np.arange(block.shape[0], dtype=np.int64)
            cols = atom_offsets[atom_j] + np.arange(block.shape[1], dtype=np.int64)
            if gamma:
                phase: complex | float = 1.0
            else:
                phase = np.exp(1j * float(np.dot(wavevector, np.asarray(offset) @ cell)))
            grid_rows, grid_cols = np.meshgrid(rows, cols, indexing="ij")
            row_parts.append(grid_rows.reshape(-1))
            col_parts.append(grid_cols.reshape(-1))
            value_parts.append((block * phase).reshape(-1))
        if row_parts:
            rows_all = np.concatenate(row_parts)
            cols_all = np.concatenate(col_parts)
            values_all = np.concatenate(value_parts)
        else:
            rows_all = np.zeros(0, dtype=np.int64)
            cols_all = np.zeros(0, dtype=np.int64)
            values_all = np.zeros(0, dtype=np.float64)
        result[operator] = build_csr_from_coo(
            rows_all, cols_all, values_all, (n_functions, n_functions)
        )
    return result


def _as_cell(lattice: np.ndarray | None) -> np.ndarray:
    if lattice is None:
        return np.zeros((3, 3), dtype=np.float64)
    cell = np.asarray(lattice, dtype=np.float64)
    if cell.shape != (3, 3):
        raise ValueError(f"lattice must be (3, 3), got {cell.shape}")
    return cell


def _calc_basis_groups(basis, radial_offset: int) -> tuple[tuple[int, int, int, tuple[int, ...]], ...]:
    """每组 = ``(l, n_zeta, function_start, radial_ids)``（同 l 轨道在 basis 里连续）。"""
    orbitals = basis.meta["orbitals"]
    groups: list[tuple[int, int, int, tuple[int, ...]]] = []
    start = 0
    position = 0
    while position < len(orbitals):
        angular = int(orbitals[position]["l"])
        begin = position
        while position < len(orbitals) and int(orbitals[position]["l"]) == angular:
            position += 1
        n_zeta = position - begin
        radial_ids = tuple(radial_offset + begin + step for step in range(n_zeta))
        groups.append((angular, n_zeta, start, radial_ids))
        start += n_zeta * (2 * angular + 1)
    return tuple(groups)


def _fill_block(
    block: np.ndarray,
    groups_i: tuple,
    groups_j: tuple,
    table: AoTwoCenterTable,
    gaunt: dict[tuple[int, int, int], np.ndarray],
    values: np.ndarray,
    solid: dict[int, np.ndarray],
    *,
    ordered_keys: bool = False,
) -> None:
    """把 ``block`` 按 (l1, m1) × (l2, m2) 分组就地累加（同族/交叉族共用）。"""
    for l1, zeta_i, function_i, radial_i in groups_i:
        rows = slice(function_i, function_i + zeta_i * (2 * l1 + 1))
        for l2, zeta_j, function_j, radial_j in groups_j:
            columns = slice(function_j, function_j + zeta_j * (2 * l2 + 1))
            for angular in range(abs(l1 - l2), l1 + l2 + 1, 2):
                index = _key_index_array(table, radial_i, radial_j, angular, ordered_keys)
                couplings = values[index]
                weight = _calc_angular_weight(gaunt, l1, l2, angular, solid[angular])
                contribution = np.einsum("ab,mn->ambn", couplings, weight)
                block[rows, columns] += contribution.reshape(
                    zeta_i * (2 * l1 + 1), zeta_j * (2 * l2 + 1)
                )


def _key_index_array(
    table: AoTwoCenterTable,
    radial_i: tuple[int, ...],
    radial_j: tuple[int, ...],
    angular: int,
    ordered_keys: bool,
) -> np.ndarray:
    """按同族对称键或交叉有序键查表行号（形状 ``(len(radial_i), len(radial_j))``）。"""
    if ordered_keys:
        return np.array(
            [[table.index[(a, b, angular)] for b in radial_j] for a in radial_i],
            dtype=np.int64,
        )
    return np.array(
        [
            [table.index[(min(a, b), max(a, b), angular)] for b in radial_j]
            for a in radial_i
        ],
        dtype=np.int64,
    )


def _angular_sign(l1: int, l2: int, angular: int) -> float:
    """``i^{l1−l2}(−i)^{angular} = (−1)^{(l1−l2−angular)/2}`` 的实符号。"""
    return -1.0 if ((l1 - l2 - angular) // 2) % 2 else 1.0


def _calc_angular_weight(
    gaunt: dict[tuple[int, int, int], np.ndarray],
    l1: int,
    l2: int,
    angular: int,
    solid: np.ndarray,
) -> np.ndarray:
    """``[m1, m2] = 4π · 相位 × Σ_m G(l1,m1,l2,m2,l,m) · (|R|^l y_lm(R))``。"""
    weighted = np.einsum("abm,m->ab", gaunt[(l1, l2, angular)], solid)
    return 4.0 * np.pi * _angular_sign(l1, l2, angular) * weighted
