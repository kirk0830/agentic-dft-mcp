"""AO KB 非局域矩阵原语：β 投影子径向恢复、交叉双中心表、``V_kb`` 块与解析位置导数。

物理/布局契约（ADR-0087 第一部分、ADR-0088 D3/D5/D6）
    - UPF ``nonlocal.beta[i].radial`` 存 ``r·β(r)``（Bohr，不归一化、不加 taper），
      ``cutoff_radius`` 为逐投影子自带截断；``nonlocal.dij`` 已是 **Ha**。
    - 耦合严格对齐 :mod:`adm.scf.kb` (``python/adm/scf/kb.py:111-136``)：``dij[i,j]``
      仅耦合**相同 l** 的 β 通道、对 m 对角。
    - ``P_{μ i}(A; R) = ⟨χ_μ^{(0)} | β_i^{A+R}⟩`` 用 ``"kb_overlap"`` 交叉表（``p=0`` 重叠核），
      复用 :func:`adm.ao.radial.calc_radial_fourier` 与
      :func:`adm.ao.two_center.build_table_from_radials`，不另写第二套变换/样条。
    - ``V_kb(k) = Σ_{A∈原胞} P^A(k) D_A P^A(k)†``（+ik·R 由 :func:`adm.ao.blocks.fold_to_k`
      提供），**Ha**，无自旋因子；实空间块按共享投影子中心 ``A+L`` 的二阶团 ``L_A×L_A`` 枚举。
    - ``M_{μν} = ⟨χ_μ|Ô|χ_ν⟩``：行 bra、列 ket；实球谐 m 升序 ``−l..+l``；
      ``V_kb(−R) = V_kb(R)†``（块级）、``V_kb(k)† = V_kb(k)``。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import CubicSpline

from adm.ao.angular import build_gaunt_table
from adm.ao.blocks import _calc_basis_groups, calc_pair_block, calc_system_layout
from adm.ao.derivatives import calc_kb_projection_vector_gradient
from adm.ao.neighbors import build_neighbor_pairs
from adm.ao.two_center import (
    DEFAULT_STEP,
    FAMILY_AO,
    FAMILY_KB_BETA,
    OPERATOR_KB_OVERLAP,
    AoTwoCenterTable,
    _grid_size,
    _resample,
    _sample_radials,
    build_table_from_radials,
)

__all__ = [
    "extract_kb_projector_radials",
    "build_kb_projection_table",
    "assemble_kb_matrix_blocks",
    "calc_kb_matrix_block_derivatives",
]

#: ``dij`` 跨 l 耦合与非对称容差（Ha）：超出即拒绝，避免静默忽略非法耦合。
DIJ_TOL = 1e-10


def extract_kb_projector_radials(
    nonlocal_dict: dict,
    mesh_r: np.ndarray,
    dr: float = DEFAULT_STEP,
    margin: float = 4.0,
) -> list[tuple[np.ndarray, int, float]]:
    """从 UPF ``nonlocal`` 恢复未归一 β 径向函数并采样到均匀 ``r_n = n·dr`` 网格。

    ``nonlocal_dict`` 为 :func:`adm.io.upf.read_upf` 的 ``"nonlocal"`` 段（``"beta"`` 每项含
    ``radial`` = ``r·β(r)``、``angular_momentum``、``cutoff_radius``，按 ``index`` 升序）；
    ``mesh_r`` 为严格递增非负 UPF 网格（Bohr）。返回 ``[(beta_samples, l, cutoff_radius), ...]``，
    长度 ``int(ceil((cutoff_radius + margin)/dr)) + 1``，``r_n > cutoff_radius`` 严格 0，
    ``r=0`` 取 ``d(r·β(r))/dr|_{r=0}``（``not-a-knot`` 样条解析导，无 0/0）。不加 taper、不归一化。
    """
    radii = np.asarray(mesh_r, dtype=np.float64)
    if radii.ndim != 1 or radii.size < 2 or not np.all(np.isfinite(radii)):
        raise ValueError(f"mesh_r must be 1-D finite with >= 2 points, got shape {radii.shape}")
    if np.any(np.diff(radii) <= 0.0) or radii[0] < 0.0:
        raise ValueError("mesh_r must be strictly increasing and non-negative")
    step = float(dr)
    if not np.isfinite(step) or step <= 0.0:
        raise ValueError(f"dr must be finite and > 0, got {dr!r}")
    extra = float(margin)
    if not np.isfinite(extra) or extra < 0.0:
        raise ValueError(f"margin must be finite and >= 0, got {margin!r}")
    betas = nonlocal_dict.get("beta") if isinstance(nonlocal_dict, dict) else None
    if not isinstance(betas, list) or not betas:
        raise ValueError("nonlocal_dict must contain a non-empty 'beta' list")
    result: list[tuple[np.ndarray, int, float]] = []
    for index, beta in enumerate(betas):
        samples = np.asarray(beta.get("radial"), dtype=np.float64)
        if samples.shape != radii.shape or not np.all(np.isfinite(samples)):
            raise ValueError(f"beta[{index}].radial shape {samples.shape} != mesh_r {radii.shape}")
        angular = int(beta["angular_momentum"])
        cutoff = float(beta["cutoff_radius"])
        if angular < 0 or not np.isfinite(cutoff) or cutoff <= 0.0:
            raise ValueError(f"beta[{index}] has invalid angular_momentum/cutoff_radius")
        spline = CubicSpline(radii, samples, bc_type="not-a-knot")
        origin_limit = float(spline(0.0, 1))  # β(0) = d(r·β)/dr|_{r=0}
        target = np.arange(_grid_size(cutoff + extra, step), dtype=np.float64) * step
        with np.errstate(divide="ignore", invalid="ignore"):
            beta_samples = np.where(target > 0.0, spline(target) / target, origin_limit)
        beta_samples = np.where(target <= cutoff, beta_samples, 0.0)
        result.append((np.asarray(beta_samples, dtype=np.float64), angular, cutoff))
    return result


def build_kb_projection_table(
    bases: tuple | list,
    projector_radials: dict[str, list[tuple[np.ndarray, int, float]]]
    | list[tuple[np.ndarray, int, float]],
    dr: float = DEFAULT_STEP,
) -> AoTwoCenterTable:
    """构建 AO 径向通道 × KB β 的交叉双中心表（``operators=("kb_overlap",)``）。

    ``bases`` 为**物种 basis 列表**（顺序与 ``atom_basis`` 一致）；
    ``projector_radials`` 可为物种符号键控的 dict（按 ``bases`` 顺序展平并登记
    ``right_basis_offsets``）或单组扁平列表（默认 ``right_basis_offsets=(0, n_beta)``）。
    返回 :class:`AoTwoCenterTable`：``keys`` 为**有序** ``(left_ao_radial, right_beta, l)``，
    ``entry_cutoffs = rcut_ao + cutoff_radius_β``；``radial_*`` 描述左族 AO，
    ``right_radial_*`` 描述右族 β（``left_radial_family="ao"``、``right_radial_family="kb_beta"``）。
    """
    basis_list = list(bases)
    if not basis_list:
        raise ValueError("bases must contain at least one AtomicOrbitalBasis")
    step = float(dr)
    if not np.isfinite(step) or step <= 0.0:
        raise ValueError(f"dr must be finite and > 0, got {dr!r}")
    left_angular: list[int] = []
    left_rcut: list[float] = []
    offsets: list[int] = []
    for basis in basis_list:
        if "radial_grid" not in basis.meta.get("forms", []):
            raise ValueError("KB projection table needs the radial_grid form of every basis")
        offsets.append(len(left_angular))
        for orbital in basis.meta["orbitals"]:
            left_angular.append(int(orbital["l"]))
            left_rcut.append(float(basis.meta["rcut"]))
    if isinstance(projector_radials, dict):
        species_order = [str(basis.meta["species"]) for basis in basis_list]
        missing = [name for name in species_order if name not in projector_radials]
        if missing:
            raise ValueError(f"projector_radials missing species {missing!r}")
        right_offsets: list[int] = []
        flat: list[tuple[np.ndarray, int, float]] = []
        for name in species_order:
            right_offsets.append(len(flat))
            flat.extend(projector_radials[name])
        right_basis_offsets: tuple[int, ...] | None = tuple(right_offsets)
    else:
        flat = list(projector_radials)
        right_basis_offsets = (0,) * len(basis_list)
    if not flat:
        raise ValueError("projector_radials must be non-empty")
    right_angular: list[int] = []
    right_rcut: list[float] = []
    for index, entry in enumerate(flat):
        samples, angular, cutoff = entry
        array = np.asarray(samples, dtype=np.float64)
        if array.ndim != 1 or not np.all(np.isfinite(array)):
            raise ValueError(f"projector_radials[{index}] has invalid radial samples")
        if int(angular) < 0 or not np.isfinite(float(cutoff)) or float(cutoff) <= 0.0:
            raise ValueError(f"projector_radials[{index}] has invalid l/cutoff")
        right_angular.append(int(angular))
        right_rcut.append(float(cutoff))
    target_grid = np.arange(_grid_size(max(left_rcut) + max(right_rcut), step), dtype=np.float64) * step
    right_samples: list[np.ndarray] = []
    for index, entry in enumerate(flat):
        array = np.asarray(entry[0], dtype=np.float64)
        source_grid = np.arange(array.size, dtype=np.float64) * step
        if array.size < 2:
            raise ValueError(f"projector_radials[{index}] needs >= 2 samples")
        # 复用 two_center._resample：β 样本短于交叉表网格时三次样条延拓、截断外补 0。
        right_samples.append(_resample(array, source_grid, target_grid))
    left_samples = _sample_radials(basis_list, tuple(offsets), target_grid)
    keys: list[tuple[int, int, int]] = []
    for radial_a, l_a in enumerate(left_angular):
        for radial_b, l_b in enumerate(right_angular):
            for angular in range(abs(l_a - l_b), l_a + l_b + 1, 2):
                keys.append((radial_a, radial_b, angular))
    return build_table_from_radials(
        left_samples=left_samples,
        left_angular=tuple(left_angular),
        left_rcut=tuple(left_rcut),
        right_samples=right_samples,
        right_angular=tuple(right_angular),
        right_rcut=tuple(right_rcut),
        step=step,
        operators=(OPERATOR_KB_OVERLAP,),
        keys=keys,
        basis_radial_offsets=tuple(offsets),
        left_radial_family=FAMILY_AO,
        right_radial_family=FAMILY_KB_BETA,
        right_radial_angular=tuple(right_angular),
        right_radial_rcut=tuple(right_rcut),
        right_basis_offsets=right_basis_offsets,
    )


@dataclass(frozen=True)
class _KbContext:
    """一次几何下的 KB 装配上下文（表/gaunt/物种映射只构建一次，多几何复用表）。"""

    coords: np.ndarray
    cell: np.ndarray
    mapping: np.ndarray
    bases: list
    atom_offsets: np.ndarray
    group_cache: list
    gaunt: dict
    projector_meta: dict
    dij_by_species: dict
    species_of_atom: tuple[str, ...]
    beta_groups: dict[str, tuple]
    dij_blocks: dict[str, np.ndarray]
    beta_cutoffs: dict[str, np.ndarray]
    beta_l: dict[str, np.ndarray]
    beta_func_starts: dict[str, list[int]]
    cutoffs: np.ndarray
    candidate_pairs: tuple[np.ndarray, np.ndarray, np.ndarray]
    projector_pairs_by_atom: dict[int, list[tuple[int, tuple[int, int, int]]]]


def _prepare_kb(
    bases: tuple | list,
    atom_basis: np.ndarray,
    positions: np.ndarray,
    lattice: np.ndarray | None,
    projector_table: AoTwoCenterTable,
    projector_meta: dict[str, list[tuple[np.ndarray, int, float]]],
    dij_by_species: dict[str, np.ndarray],
    species_of_atom: tuple[str, ...] | list[str],
    max_images_cutoff: float | None,
) -> _KbContext:
    """校验 KB 输入契约并预计算物种/β 通道布局与二阶投影团候选对。"""
    if OPERATOR_KB_OVERLAP not in projector_table.operators:
        raise ValueError(f"projector_table must contain {OPERATOR_KB_OVERLAP!r}")
    if projector_table.right_radial_angular is None or projector_table.right_radial_rcut is None:
        raise ValueError("projector_table lacks right beta channel metadata")
    coords = np.atleast_2d(np.asarray(positions, dtype=np.float64))
    mapping = np.asarray(atom_basis, dtype=np.int64)
    natom = coords.shape[0]
    if coords.ndim != 2 or coords.shape[1] != 3 or not np.all(np.isfinite(coords)):
        raise ValueError("positions must be finite (natom, 3)")
    if mapping.shape != (natom,):
        raise ValueError("atom_basis shape must be (natom,)")
    species = tuple(str(name) for name in species_of_atom)
    basis_list = list(bases)
    species_order = [str(basis.meta["species"]) for basis in basis_list]
    species_index = {name: index for index, name in enumerate(species_order)}
    if len(species) != natom or any(name not in species_order for name in species):
        raise ValueError("species_of_atom length/species mismatch with positions/bases")
    if any(name not in projector_meta or name not in dij_by_species for name in species_order):
        raise ValueError("projector_meta/dij_by_species missing species in bases")
    cell = np.zeros((3, 3)) if lattice is None else np.asarray(lattice, dtype=np.float64)
    if cell.shape != (3, 3):
        raise ValueError(f"lattice must be (3, 3), got {cell.shape}")
    _, atom_offsets = calc_system_layout(bases, mapping)
    group_cache = [
        _calc_basis_groups(basis, projector_table.basis_radial_offsets[index])
        for index, basis in enumerate(basis_list)
    ]
    beta_groups: dict[str, tuple] = {}
    dij_blocks: dict[str, np.ndarray] = {}
    beta_cutoffs: dict[str, np.ndarray] = {}
    beta_l: dict[str, np.ndarray] = {}
    beta_starts: dict[str, list[int]] = {}
    max_l_beta = 0
    right_offsets = projector_table.right_basis_offsets
    for name, beta_list in projector_meta.items():
        beta_base = (
            right_offsets[species_order.index(name)]
            if right_offsets is not None and len(right_offsets) == len(species_order)
            else 0
        )
        if not beta_list:
            raise ValueError(f"projector_meta[{name!r}] is empty")
        l_list = [int(entry[1]) for entry in beta_list]
        cutoffs_b = [float(entry[2]) for entry in beta_list]
        max_l_beta = max(max_l_beta, *l_list)
        dij = np.asarray(dij_by_species[name], dtype=np.float64)
        if dij.shape != (len(beta_list), len(beta_list)) or not np.all(np.isfinite(dij)):
            raise ValueError(f"dij_by_species[{name!r}] shape must be ({len(beta_list)}, {len(beta_list)})")
        if not np.allclose(dij, dij.T, rtol=0.0, atol=DIJ_TOL):
            raise ValueError(f"dij_by_species[{name!r}] must be real symmetric (Hermitian)")
        for i, l_i in enumerate(l_list):
            for j, l_j in enumerate(l_list):
                if l_i != l_j and abs(dij[i, j]) > DIJ_TOL:
                    raise ValueError(
                        f"dij_by_species[{name!r}][{i},{j}] couples different l "
                        f"({l_i} vs {l_j}); kb.py rule is l-diagonal only"
                    )
        starts: list[int] = []
        function_groups: list[tuple] = []
        position = 0
        for index, (l_beta, cutoff) in enumerate(zip(l_list, cutoffs_b)):
            starts.append(position)
            function_groups.append((l_beta, 1, position, (beta_base + index,)))
            position += 2 * l_beta + 1
        n_beta_funcs = position
        coupling = np.zeros((n_beta_funcs, n_beta_funcs), dtype=np.float64)
        for i, l_i in enumerate(l_list):
            for j, l_j in enumerate(l_list):
                if l_i == l_j and dij[i, j] != 0.0:
                    block = dij[i, j] * np.eye(2 * l_i + 1, dtype=np.float64)
                    coupling[starts[i]: starts[i] + 2 * l_i + 1,
                             starts[j]: starts[j] + 2 * l_j + 1] = block
        beta_groups[name] = tuple(function_groups)
        dij_blocks[name] = coupling
        beta_cutoffs[name] = np.asarray(cutoffs_b, dtype=np.float64)
        beta_l[name] = np.asarray(l_list, dtype=np.int64)
        beta_starts[name] = starts
    flat_meta = [
        (int(entry[1]), float(entry[2]))
        for name in species_order for entry in projector_meta[name]
    ]
    if tuple(l for l, _ in flat_meta) != projector_table.right_radial_angular:
        raise ValueError("projector_table right beta angular momenta mismatch projector_meta")
    if tuple(c for _, c in flat_meta) != projector_table.right_radial_rcut:
        raise ValueError("projector_table right beta cutoff radii mismatch projector_meta")
    max_l_ao = max(int(basis.meta["lmax"]) for basis in basis_list)
    gaunt = build_gaunt_table(max_l_ao + max_l_beta)
    global_beta_cutoff = max(float(np.max(cutoffs)) for cutoffs in beta_cutoffs.values())
    rcut_atom = np.array(
        [float(basis_list[species_index[name]].meta["rcut"]) for name in species],
        dtype=np.float64,
    )
    cutoffs = rcut_atom + global_beta_cutoff
    if max_images_cutoff is not None:
        bound = float(max_images_cutoff)
        if not np.isfinite(bound) or bound < 2.0 * float(np.max(cutoffs)):
            raise ValueError(
                f"max_images_cutoff={bound} is smaller than required "
                f"2*max(rcut+beta_cutoff)={2.0 * float(np.max(cutoffs))}"
            )
    candidate_pairs = build_neighbor_pairs(coords, None if lattice is None else cell, cutoffs)
    projector_pairs_by_atom: dict[int, list[tuple[int, tuple[int, int, int]]]] = {
        atom: [] for atom in range(natom)
    }
    first, second, offsets = candidate_pairs
    for pair_index in range(first.size):
        projector_pairs_by_atom[int(first[pair_index])].append(
            (int(second[pair_index]), tuple(int(v) for v in offsets[pair_index]))
        )
    return _KbContext(
        coords=coords,
        cell=cell,
        mapping=mapping,
        bases=basis_list,
        atom_offsets=atom_offsets,
        group_cache=group_cache,
        gaunt=gaunt,
        projector_meta=projector_meta,
        dij_by_species=dij_by_species,
        species_of_atom=species,
        beta_groups=beta_groups,
        dij_blocks=dij_blocks,
        beta_cutoffs=beta_cutoffs,
        beta_l=beta_l,
        beta_func_starts=beta_starts,
        cutoffs=cutoffs,
        candidate_pairs=candidate_pairs,
        projector_pairs_by_atom=projector_pairs_by_atom,
    )


def _active_beta_columns(
    context: _KbContext, species: str, distance_u: float, distance_v: float, rcut_i: float, rcut_j: float
) -> np.ndarray | None:
    """同时覆盖投影中心与 bra/ket 轨道的 β 基函数列下标（严格截断）。"""
    columns: list[int] = []
    for index, cutoff in enumerate(context.beta_cutoffs[species]):
        if distance_u < rcut_i + cutoff and distance_v < rcut_j + cutoff:
            begin = context.beta_func_starts[species][index]
            columns.extend(range(begin, begin + 2 * int(context.beta_l[species][index]) + 1))
    return None if not columns else np.asarray(columns, dtype=np.int64)


def _kb_accumulate(
    context: _KbContext,
    projector_table: AoTwoCenterTable,
    *,
    with_derivatives: bool,
) -> tuple[
    dict[tuple[int, int, tuple[int, int, int]], np.ndarray],
    dict[tuple[int, int, tuple[int, int, int]], dict[int, np.ndarray]],
]:
    """单一 KB 装配核：产出实空间块与（可选）对每个原子的解析位置导数块。"""
    coords, cell = context.coords, context.cell
    # P_{χ,β}(u)（u = C − τ_atom，实矩阵）；ket 侧 ⟨β_C|χ_ν⟩(v) = P_{χ,β}(−v)†（实转置），
    # 故两侧共用同一有序交叉键投影缓存，无需反序键表。
    p_left: dict[tuple[int, int, tuple[int, int, int]], np.ndarray] = {}
    grad_left: dict[tuple[int, int, tuple[int, int, int]], np.ndarray] = {}
    for atom in range(coords.shape[0]):
        for proj_atom, offset_l in context.projector_pairs_by_atom[atom]:
            key = (atom, proj_atom, offset_l)
            species = context.species_of_atom[proj_atom]
            center = coords[proj_atom] + np.asarray(offset_l, dtype=np.float64) @ cell
            groups_atom = context.group_cache[int(context.mapping[atom])]
            beta_groups = context.beta_groups[species]
            u = center - coords[atom]
            p_left[key] = calc_pair_block(
                groups_atom, beta_groups, projector_table, context.gaunt,
                u, OPERATOR_KB_OVERLAP, ordered_keys=True,
            )
            if with_derivatives:
                grad_left[key] = calc_kb_projection_vector_gradient(
                    groups_atom, beta_groups, projector_table, context.gaunt, u
                )
    first, second, offsets = context.candidate_pairs
    blocks: dict[tuple[int, int, tuple[int, int, int]], np.ndarray] = {}
    derivatives: dict[tuple[int, int, tuple[int, int, int]], dict[int, np.ndarray]] = {}
    for pair_index in range(first.size):
        atom_i, atom_j = int(first[pair_index]), int(second[pair_index])
        offset = tuple(int(v) for v in offsets[pair_index])
        key = (atom_i, atom_j, offset)
        size_i = int(context.atom_offsets[atom_i + 1] - context.atom_offsets[atom_i])
        size_j = int(context.atom_offsets[atom_j + 1] - context.atom_offsets[atom_j])
        block = np.zeros((size_i, size_j), dtype=np.float64)
        deriv_bra = np.zeros((3, size_i, size_j), dtype=np.float64)
        deriv_ket = np.zeros((3, size_i, size_j), dtype=np.float64)
        deriv_proj: dict[int, np.ndarray] = {}
        for proj_atom, offset_l in context.projector_pairs_by_atom[atom_i]:
            offset_lj = (offset_l[0] - offset[0], offset_l[1] - offset[1],
                         offset_l[2] - offset[2])
            key_j = (atom_j, proj_atom, offset_lj)
            if key_j not in p_left:
                continue
            species = context.species_of_atom[proj_atom]
            center_i = coords[proj_atom] + np.asarray(offset_l, dtype=np.float64) @ cell
            center_j = coords[proj_atom] + np.asarray(offset_lj, dtype=np.float64) @ cell
            distance_u = float(np.linalg.norm(center_i - coords[atom_i]))
            distance_v = float(np.linalg.norm(coords[atom_j] - center_j))
            columns = _active_beta_columns(
                context, species, distance_u, distance_v,
                float(context.bases[int(context.mapping[atom_i])].meta["rcut"]),
                float(context.bases[int(context.mapping[atom_j])].meta["rcut"]),
            )
            if columns is None:
                continue
            d_matrix = context.dij_blocks[species][np.ix_(columns, columns)]
            p_u = p_left[(atom_i, proj_atom, offset_l)][:, columns]
            q_v = p_left[key_j].T[columns, :]
            block += p_u @ d_matrix @ q_v
            if with_derivatives:
                dp_u = grad_left[(atom_i, proj_atom, offset_l)][:, :, columns]
                # ⟨β_C|χ_ν⟩(v) = P_{χ,β}(−v)†，故 ∂/∂v = −(∇_u P)†（实转置）。
                dq_v = -np.transpose(grad_left[key_j], (0, 2, 1))[:, columns, :]
                term_bra = -np.einsum("aij,jk->aik", dp_u, d_matrix @ q_v)
                term_ket = np.einsum("ij,ajk->aik", p_u @ d_matrix, dq_v)
                deriv_bra += term_bra
                deriv_ket += term_ket
                deriv_proj[proj_atom] = deriv_proj.get(
                    proj_atom, np.zeros((3, size_i, size_j), dtype=np.float64)
                ) - (term_bra + term_ket)
        if np.any(block != 0.0):
            blocks[key] = block
        if with_derivatives and (np.any(deriv_bra != 0.0) or np.any(deriv_ket != 0.0)):
            result: dict[int, np.ndarray] = {}
            # 自块 (i == j == proj_atom) 时三类贡献落在同一原子，必须累加而非覆盖。
            for atom, value in (
                [(atom_i, deriv_bra), (atom_j, deriv_ket)] + list(deriv_proj.items())
            ):
                if np.any(value != 0.0):
                    result[atom] = result.get(
                        atom, np.zeros((3, size_i, size_j), dtype=np.float64)
                    ) + value
            if result:
                derivatives[key] = result
    return blocks, derivatives


def assemble_kb_matrix_blocks(
    bases: tuple | list,
    atom_basis: np.ndarray,
    positions: np.ndarray,
    lattice: np.ndarray | None,
    projector_table: AoTwoCenterTable,
    projector_meta: dict[str, list[tuple[np.ndarray, int, float]]],
    dij_by_species: dict[str, np.ndarray],
    species_of_atom: tuple[str, ...] | list[str],
    max_images_cutoff: float | None = None,
) -> dict[tuple[int, int, tuple[int, int, int]], np.ndarray]:
    """装配实空间 ``V_kb(R)`` 稀疏块（可直接喂 :func:`adm.ao.blocks.fold_to_k`）。

    按共享投影子中心 ``A+L`` 的二阶团 ``L_A×L_A`` 枚举（**不复用** ``S`` 的非零键）；
    返回 ``{(atom_i, atom_j, (ox,oy,oz)): (n_i, n_j)}``，Ha、实矩阵、无自旋因子。
    """
    context = _prepare_kb(
        bases, atom_basis, positions, lattice, projector_table,
        projector_meta, dij_by_species, species_of_atom, max_images_cutoff,
    )
    blocks, _ = _kb_accumulate(context, projector_table, with_derivatives=False)
    return blocks


def calc_kb_matrix_block_derivatives(
    bases: tuple | list,
    atom_basis: np.ndarray,
    positions: np.ndarray,
    lattice: np.ndarray | None,
    projector_table: AoTwoCenterTable,
    projector_meta: dict[str, list[tuple[np.ndarray, int, float]]],
    dij_by_species: dict[str, np.ndarray],
    species_of_atom: tuple[str, ...] | list[str],
    max_images_cutoff: float | None = None,
) -> dict[tuple[int, int, tuple[int, int, int]], dict[int, np.ndarray]]:
    """``V_kb(R)`` 对各原子的解析导数 ``∂V_kb(R)_{μν}/∂τ_a``（Ha/Bohr）。

    返回 ``{key: {atom_index: (3, n_i, n_j)}}``（轴 0 = xyz）；刚性平移不变 ``Σ_a ∂V/∂τ_a = 0``。
    """
    context = _prepare_kb(
        bases, atom_basis, positions, lattice, projector_table,
        projector_meta, dij_by_species, species_of_atom, max_images_cutoff,
    )
    _, derivatives = _kb_accumulate(context, projector_table, with_derivatives=True)
    return derivatives
