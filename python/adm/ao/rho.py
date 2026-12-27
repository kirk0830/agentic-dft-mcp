"""AO 密度矩阵与实空间密度 ``ρ(r) = Σ_μν D_μν φ_μ(r) φ_ν(r)``（辅助周期网格直评，参考档）。

路线依据 ADR-0073 D1（候选 A）：AO SCF 每迭代 ① D→ρ(r)（辅助网格）→ 既有 ``fft_grid_to_g`` →
``calc_vhartree``。本模块交付 **AO→ρ(r) 构造**（此前缺失件，ADR-0073 D7；A1 披露 3）：
D 由本征对 + 占据数构造（:func:`build_density_matrix`），ρ 在**周期辅助网格**上直评
（:func:`calc_rho_grid`）：

- **Γ 点周期密度**（``lattice`` 给定）：AO 基函数按 Bloch 和周期化，
  ``ρ(r) = Σ_{(I,J,R)} Σ_{μ∈I,ν∈J} D_μν φ_μ(r−τ_I) φ_ν(r−τ_J−R)``（``R = offset·L``），
  对全部重叠对求和（``pairs`` = :func:`adm.ao.neighbors.build_neighbor_pairs` 的**有序对**）。
  网格积分 ``∫_Ω ρ dr = Tr(D · S_Γ) = Σ_n f_n``（电荷守恒；``S_Γ`` = A1 双中心表的 Γ 折叠重叠块），
  ``ρ ≥ 0``（``D = Σ_n f_n c_n c_nᵀ`` 半正定）。
- **AO 点值**：复用 A2 ``potential`` 的径向样条查值 × 角向（:func:`adm.ao.angular.calc_solid_harmonic`
  唯一球谐核）实现（``_radial_evaluators`` / ``_orbital_values``，**禁第二套球谐/样条**）。
- **网格约定**：``(nx, ny, nz)`` 网格节点 ``r_{ijk} = (i/nx, j/ny, k/nz)·cell``（C 序、z 最快），
  与 :func:`adm.scf.planewave.fft_grid_to_g` 的 FFT 频率/展平序**同一约定**；调用方据此把
  ``ρ`` 喂 ``fft_grid_to_g``（``ρ(G) = (1/Ω)∫ρe^{−iG·r}``）→ ``calc_vhartree``。
- **缓存**：AO 点值在几何固定时与 SCF 迭代无关，:func:`calc_orbital_grid_values` 一次性预计算、
  :func:`calc_rho_grid` 的 ``orbital_values`` 参数复用（driver 在循环外调用一次；无键控缓存对象、
  无构建计数）。本模块只消费调用方传入的 basis/positions/lattice/pairs，不持全局状态。

单位约定（RULES §5）：长度 Bohr、密度 Bohr⁻³；D 无量纲（占据数含自旋简并）。

数据面（ADR-0056 §9）：默认参考档非热点计算；D/ρ 缓冲由本模块按调用分配并返回（调用方持有；
无 host↔device / MPI 搬运）；几何量（``positions``/``lattice``/``pairs``/``orbital_values``）
为只读借用；``AoDensityMatrix`` 是可读/可改写的显式数据记录。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from adm.ao.blocks import calc_system_layout
from adm.ao.potential import _orbital_values, _radial_evaluators
from adm.ao.solve import AoEigenPair

__all__ = [
    "AoDensityMatrix",
    "build_density_matrix",
    "calc_orbital_grid_values",
    "calc_rho_grid",
]


@dataclass(frozen=True)
class AoDensityMatrix:
    """AO 基密度矩阵记录（T041）：``matrix`` + 占据数 + 电子数（纯数据，零领域方法）。

    字段
        ``matrix``: (n_functions, n_functions) 密度矩阵 ``D_μν = Σ_n f_n c_μn c_νn*``（实/复，
            取决本征矢；Γ 点实对称）。
        ``occupations``: (n_bands,) 占据数（含自旋简并，未乘 k 权重）。
        ``n_electrons``: 占据数之和（= ``Tr(D S_Γ)`` = 网格积分电子数）。
    """

    matrix: np.ndarray
    occupations: np.ndarray
    n_electrons: float


def build_density_matrix(eigenpair: AoEigenPair, occupations: np.ndarray) -> AoDensityMatrix:
    """由本征对 + 占据数构造 AO 密度矩阵 ``D = Σ_n f_n c_n c_n†``。

    Args
        eigenpair: :class:`adm.ao.solve.AoEigenPair`（用其 ``coefficients``，形状 ``(n, n_bands)``）。
        occupations: (n_bands,) 占据数（含自旋简并；非负有限）。

    Returns
        :class:`AoDensityMatrix`；``matrix = (c·f) @ c†``（无量纲；实本征矢 ⇒ 实对称，复本征矢 ⇒ Hermitian）。

    Raises
        ValueError: 形状不匹配、占据数非有限/为负，或本征对无 ``coefficients``。
    """
    coefficients = np.asarray(eigenpair.coefficients)
    if coefficients.ndim != 2:
        raise ValueError(
            f"eigenpair.coefficients must be (n_functions, n_bands), got {coefficients.shape}"
        )
    weights = np.asarray(occupations, dtype=np.float64).reshape(-1)
    if weights.size != coefficients.shape[1]:
        raise ValueError(
            f"occupations size {weights.size} != n_bands {coefficients.shape[1]}"
        )
    if not np.all(np.isfinite(weights)) or np.any(weights < 0.0):
        raise ValueError("occupations must be finite and non-negative")
    matrix = (coefficients * weights[np.newaxis, :]) @ coefficients.conj().T
    if not np.iscomplexobj(matrix):
        matrix = np.asarray(matrix, dtype=np.float64)
    return AoDensityMatrix(
        matrix=matrix,
        occupations=weights,
        n_electrons=float(np.sum(weights)),
    )


def calc_orbital_grid_values(
    bases: tuple | list,
    atom_basis: np.ndarray,
    positions: np.ndarray,
    lattice: np.ndarray | None,
    pairs: tuple[np.ndarray, np.ndarray, np.ndarray],
    grid_shape: tuple[int, int, int],
    cell: np.ndarray,
) -> dict[tuple[int, tuple[int, int, int]], np.ndarray]:
    """几何固定时一次性预计算全部 ``(atom, offset)`` 的 AO 网格点值（供迭代内复用）。

    ``pairs`` 中的每一对 ``(I, J, offset)`` 需要两个中心：bra 恒在主场胞 ``τ_I``（offset=0），
    ket 在镜像中心 ``τ_J + offset·cell``。返回字典的值形状 ``(n_funcs_atom, npt)``（行序 = 该物种
    basis 的 AO 布局）；网格点序与 FFT 展平序一致（:func:`calc_rho_grid` 的约定）。

    Args
        bases, atom_basis: 物种 basis 列表与每原子 basis 下标。
        positions: (natom, 3) 原子坐标（Bohr）。
        lattice: (3, 3) 周期晶格或 ``None``（孤立分子）；给定则须与 ``cell`` 一致。
        pairs: :func:`adm.ao.neighbors.build_neighbor_pairs` 的输出。
        grid_shape: FFT 网格各轴点数（正整数三元组）。
        cell: (3, 3) 网格晶胞（行 = 晶格矢，Bohr）。

    Returns
        ``{(atom, (ox, oy, oz)): (n_funcs_atom, npt)}``（只含 ``pairs`` 实际需要的键）。

    Raises
        ValueError: 形状/取值非法，或 ``cell`` 与 ``lattice`` 不一致、basis 缺 ``radial_grid`` 形态。
    """
    coords = np.atleast_2d(np.asarray(positions, dtype=np.float64))
    mapping = np.asarray(atom_basis, dtype=np.int64)
    cell_matrix = _grid_cell(cell, lattice)
    shape = _grid_shape(grid_shape)
    evaluators, radial_offsets = _radial_evaluators(bases)
    points = _grid_points(shape, cell_matrix)
    first, second, offsets = pairs
    needed: set[tuple[int, tuple[int, int, int]]] = set()
    for pair_index in range(first.size):
        needed.add((int(first[pair_index]), (0, 0, 0)))
        needed.add(
            (int(second[pair_index]), tuple(int(value) for value in offsets[pair_index]))
        )
    values: dict[tuple[int, tuple[int, int, int]], np.ndarray] = {}
    for key in sorted(needed):
        atom, offset = key
        if atom < 0 or atom >= coords.shape[0]:
            raise ValueError(f"pair atom index {atom} out of range for {coords.shape[0]} atoms")
        center = coords[atom] + np.asarray(offset, dtype=np.float64) @ cell_matrix
        basis_index = int(mapping[atom])
        values[key] = _orbital_values(
            bases[basis_index], evaluators, radial_offsets[basis_index], points - center
        )
    return values


def calc_rho_grid(
    bases: tuple | list,
    atom_basis: np.ndarray,
    positions: np.ndarray,
    lattice: np.ndarray | None,
    pairs: tuple[np.ndarray, np.ndarray, np.ndarray],
    density: AoDensityMatrix | np.ndarray,
    grid_shape: tuple[int, int, int],
    cell: np.ndarray,
    orbital_values: dict[tuple[int, tuple[int, int, int]], np.ndarray] | None = None,
) -> np.ndarray:
    """在周期辅助网格上直评 ``ρ(r) = Σ_μν D_μν φ_μ(r) φ_ν(r)``（Γ 点参考档）。

    Args
        bases, atom_basis, positions, lattice, pairs, grid_shape, cell: 同
            :func:`calc_orbital_grid_values`。
        density: :class:`AoDensityMatrix`（或直接 (n_functions, n_functions) 实密度矩阵）。
        orbital_values: :func:`calc_orbital_grid_values` 的产物；``None`` = 本调用内现算
            （SCF 迭代内应传入循环外预计算的一份）。

    Returns
        (npt,) float64 实空间价密度（Bohr⁻³，展平 C 序，网格点序同 :func:`calc_orbital_grid_values`）。

    Raises
        ValueError: 矩阵形状/实性非法、``cell`` 与 ``lattice`` 不一致，或缺预计算键。
    """
    coords = np.atleast_2d(np.asarray(positions, dtype=np.float64))
    mapping = np.asarray(atom_basis, dtype=np.int64)
    cell_matrix = _grid_cell(cell, lattice)
    shape = _grid_shape(grid_shape)
    matrix = density.matrix if isinstance(density, AoDensityMatrix) else np.asarray(density)
    if np.iscomplexobj(matrix):
        raise ValueError("calc_rho_grid needs a real density matrix (Γ-point reference)")
    matrix = np.asarray(matrix, dtype=np.float64)
    n_functions, atom_offsets = calc_system_layout(bases, mapping)
    if matrix.shape != (n_functions, n_functions):
        raise ValueError(
            f"density matrix shape {matrix.shape} != ({n_functions}, {n_functions})"
        )
    if not np.all(np.isfinite(matrix)):
        raise ValueError("density matrix contains non-finite values")
    values = (
        calc_orbital_grid_values(bases, mapping, coords, lattice, pairs, shape, cell_matrix)
        if orbital_values is None
        else orbital_values
    )
    npt = int(np.prod(shape))
    rho = np.zeros(npt, dtype=np.float64)
    first, second, offsets = pairs
    for pair_index in range(first.size):
        atom_i = int(first[pair_index])
        atom_j = int(second[pair_index])
        offset = tuple(int(value) for value in offsets[pair_index])
        bra = _lookup(values, (atom_i, (0, 0, 0)))
        ket = _lookup(values, (atom_j, offset))
        start_i, start_j = int(atom_offsets[atom_i]), int(atom_offsets[atom_j])
        block = matrix[
            start_i : start_i + bra.shape[0], start_j : start_j + ket.shape[0]
        ]
        rho += np.einsum("mn,mk,nk->k", block, bra, ket)
    return rho


def _lookup(
    values: dict[tuple[int, tuple[int, int, int]], np.ndarray],
    key: tuple[int, tuple[int, int, int]],
) -> np.ndarray:
    try:
        return values[key]
    except KeyError:
        raise ValueError(f"orbital_values missing entry for {key}") from None


def _grid_points(grid_shape: tuple[int, int, int], cell: np.ndarray) -> np.ndarray:
    """网格点笛卡尔坐标 (npt, 3)（C 序、z 最快，对应 FFT 展平序）。"""
    fractions = [np.arange(count, dtype=np.float64) / float(count) for count in grid_shape]
    fractional = np.stack(np.meshgrid(*fractions, indexing="ij"), axis=-1).reshape(-1, 3)
    return fractional @ cell


def _grid_shape(grid_shape: tuple[int, int, int]) -> tuple[int, int, int]:
    shape = tuple(int(count) for count in grid_shape)
    if len(shape) != 3 or any(count < 1 for count in shape):
        raise ValueError(f"grid_shape must be three positive integers, got {grid_shape!r}")
    return shape  # type: ignore[return-value]


def _grid_cell(cell: np.ndarray, lattice: np.ndarray | None) -> np.ndarray:
    matrix = np.asarray(cell, dtype=np.float64)
    if matrix.shape != (3, 3) or not np.all(np.isfinite(matrix)):
        raise ValueError(f"cell must be finite (3, 3), got shape {matrix.shape}")
    if lattice is not None:
        reference = np.asarray(lattice, dtype=np.float64)
        if reference.shape != (3, 3) or not np.allclose(reference, matrix, rtol=0.0, atol=1e-12):
            raise ValueError("cell must match lattice for periodic systems")
    return matrix
