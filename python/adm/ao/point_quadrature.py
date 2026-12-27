"""任意点集上的 AO 基函数值/解析梯度、密度与统一矩阵元回积（纯 Python，算符中立）。

空间/布局与单位契约（与 :mod:`adm.ao.blocks` 严格同构）：
- 轨道序与 :func:`adm.ao.blocks.calc_system_layout` 同源（每原子按 ``meta.orbitals``
  顺序，同 ``l`` 通道按 ``m = −l..+l`` 升序），实球谐约定唯一权威为
  :func:`adm.scf.spherical_harmonic.calc_real_spherical_harmonic`（无 Condon-Shortley、
  正交归一），径向函数 ``χ(r)`` 满足 ``∫ χ² r² dr = 1``；
  **显式轨道公式**：``φ_{l,m}(r) = χ_l(|r − τ_A|) · y_{l,m}((r − τ_A)/|r − τ_A|)``
  （即 ``calc_solid_harmonic`` 的 ``r^l y_lm`` 除以 ``r^l``，与 ``blocks.py`` 同一配对，
  无额外 ``4π`` 或 ``r`` 因子；``r > min(rcut, r_grid[-1])`` 处精确 0）。
- ``points`` (npts, 3) 为绝对笛卡尔点（Bohr）；``lattice`` (3, 3) 行向量 Bohr；
  ``offsets_R`` (n_R, 3) 为整数晶格平移 ``R``，块键 ``(atom_i, atom_j, offset_tuple)``
  与 ``blocks.py`` 内层块字典同构，可直接交 :func:`adm.ao.blocks.fold_to_k`。
- 实空间块 ``M(R)_{μν} = ⟨χ_μ^{(0)}|Ô|χ_ν^{(R)}⟩``：μ 固定在原胞，ν 所属原子整体平移
  ``R·lattice``；算符折叠 ``M(k) = Σ_R e^{+ik·R} M(R)``，密度矩阵折叠
  ``D(R)_{μν} = Σ_k ω_k e^{−ik·R} ρ(k)_{μν}``（反号，ADR-0088 D2）。
- 密度 ``n(r_g) = Re Σ_R Σ_{μν} D(R)_{μν} φ_μ^{(0)}(r_g) · φ_ν^{(R)}(r_g)``，
  ``∇n`` 由径向三次样条解析导与实球谐解析梯度链式求得（**禁格点有限差分**）。
- 回积 ``M(R)_{μν} = Σ_g (point_weights[g]·field_on_points[g]) ·
  φ_μ^{(0)}(r_g)* · φ_ν^{(R)}(r_g)``；``point_weights`` 由调用方显式给出
  （如 ``w_base·p_A`` 或任意自定义点权），原语不读内部状态、不暗乘 ``r²`` 或体积。
  实场默认按 ``M(-R) = M(R)†`` 成对保证 Hermitian（``hermitian_pair=False`` 可关
  闭以获得纯逐键直接求积）；复场不做 Hermitian 投影。
- 内存：逐块矩阵乘，不构造 ``(npts, n_orb, n_orb)`` 三维临时数组；基函数只在截断半径
  内的活动点子集求值，镜像缓存跨 ``bra_shift`` 轮次共享并按字节预算 LRU 淘汰，
  矩阵回积不求梯度。
"""

from __future__ import annotations

from collections import OrderedDict

import numpy as np
from scipy.interpolate import CubicSpline

from adm.ao.blocks import calc_system_layout
from adm.scf.spherical_harmonic import calc_real_spherical_harmonic

__all__ = [
    "eval_ao_basis_on_points",
    "eval_ao_density_on_points",
    "integrate_field_matrix_blocks",
]

#: 球谐角向梯度在 r=0 或 ρ=0 的除零保护（Bohr）。
_ZERO_GUARD = 1e-12

#: 跨 ``bra_shift`` 轮次共享镜像缓存的字节预算（只计 active/phi/dphi 数组）。
_CACHE_BUDGET_BYTES = 400 * 1024 * 1024


def eval_ao_basis_on_points(
    bases: tuple | list,
    atom_basis: np.ndarray,
    positions: np.ndarray,
    points: np.ndarray,
    lattice: np.ndarray | None = None,
    image_shell: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """原胞轨道在 ``points`` 上的值与解析梯度 ``∇_r φ``。

    默认 ``image_shell=None`` 严格求 ``φ_μ^{(0)}(r_g)``（原胞原子中心，无隐式周期折回）；
    周期镜像对 ``φ_μ(r_g − R)`` 的影响在密度/回积原语中由 ``R`` 移位显式体现，两者等价：
    全周期和 ``Σ_R φ_μ^{(0)}(r − R)`` 与对点做最短周期镜像折回是同一周期函数的两种写法。
    若显式传 ``image_shell``（非负整数），则对每个原子按 ``[-shell, shell]^3`` 晶格移位
    选取使 ``|r_g − R − τ_A|`` 最小的镜像后再求 ``φ_μ^{(0)}(r_g − R)``（供直接评估周期
    轨道使用；密度/回积调用内部不启用此折回，避免与 ``offsets_R`` 重复计数）。

    Returns:
        ``(phi, dphi)``：``phi`` (npts, n_functions) float64，``dphi``
        (npts, n_functions, 3) float64（对点坐标的梯度，单位 Bohr⁻¹）。
    """
    coords, cell = _validate_points_lattice(points, lattice)
    context = _make_context(bases, atom_basis, positions, cell)
    n_points = coords.shape[0]
    phi = np.zeros((n_points, context["n_functions"]), dtype=np.float64)
    dphi = np.zeros((n_points, context["n_functions"], 3), dtype=np.float64)
    shifts = np.zeros((1, 3), dtype=np.float64) if image_shell is None else _image_shifts(image_shell, cell)
    for atom in range(context["natom"]):
        if shifts.shape[0] == 1:
            disp = coords - context["positions"][atom] - shifts[0]
        else:
            delta = coords[:, None, :] - context["positions"][atom] - shifts[None, :, :]
            best = np.argmin(np.sum(delta**2, axis=-1), axis=1)
            disp = delta[np.arange(n_points), best]
        values, gradients = _eval_atom(context, atom, disp)
        start, end = context["atom_offsets"][atom], context["atom_offsets"][atom + 1]
        phi[:, start:end] = values
        dphi[:, start:end, :] = gradients
    return phi, dphi


def eval_ao_density_on_points(
    d_blocks: dict[tuple[int, int, tuple[int, int, int]], np.ndarray],
    bases: tuple | list,
    atom_basis: np.ndarray,
    positions: np.ndarray,
    points: np.ndarray,
    lattice: np.ndarray | None = None,
    spin_channel: object = None,
) -> tuple[np.ndarray, np.ndarray]:
    """由实空间 ``D(R)`` 块求任意点集上的 ``n(r_g)`` 与解析 ``∇n(r_g)``。

    ``d_blocks`` 是调用方选定的某一个实空间密度通道（总密度或某个自旋通道）；
    多通道组合由上层对不同 ``d_blocks`` 分别调用并相加，接口不内置 ``nspin`` 黑盒。
    ``spin_channel`` 仅作调用方标签透传，不改变数值（显式数据面约定）。

    Returns:
        ``(density, grad_density)``：``(npts,)`` float64 与 ``(npts, 3)`` float64。
    """
    del spin_channel
    coords, cell = _validate_points_lattice(points, lattice)
    context = _make_context(bases, atom_basis, positions, cell)
    density = np.zeros(coords.shape[0], dtype=np.float64)
    grad_density = np.zeros((coords.shape[0], 3), dtype=np.float64)
    parsed = [
        (*_validate_key(key, context["natom"]), np.asarray(raw_block))
        for key, raw_block in d_blocks.items()
    ]
    for atom_i, atom_j, offset, block in parsed:
        size_i = context["atom_offsets"][atom_i + 1] - context["atom_offsets"][atom_i]
        size_j = context["atom_offsets"][atom_j + 1] - context["atom_offsets"][atom_j]
        if block.shape != (size_i, size_j):
            raise ValueError(f"density block shape {block.shape} != {(size_i, size_j)}")
    bra_shifts = _bra_image_shifts(context, coords, [item[2] for item in parsed])
    get_atom = _make_atom_cache()
    for bra_shift in bra_shifts:
        for atom_i, atom_j, offset, block in parsed:
            active_i, phi_i, dphi_i = get_atom(
                context, atom_i, bra_shift, coords, need_grad=True
            )
            if phi_i is None:
                continue
            ket_shift = _add_offset(bra_shift, offset)
            active_j, phi_j, dphi_j = get_atom(
                context, atom_j, ket_shift, coords, need_grad=True
            )
            if phi_j is None:
                continue
            common, row_i, row_j = _common_rows(active_i, active_j)
            phi_i_sub, phi_j_sub = phi_i[row_i], phi_j[row_j]
            prod = phi_i_sub @ block
            density[common] += np.einsum("gb,gb->g", prod, phi_j_sub).real
            grad_prod = np.matmul(dphi_i[row_i].swapaxes(1, 2), block)
            grad_density[common] += np.einsum("gkb,gb->gk", grad_prod, phi_j_sub).real
            grad_density[common] += np.einsum("gb,gbk->gk", prod, dphi_j[row_j]).real
    return density, grad_density


def integrate_field_matrix_blocks(
    field_on_points: np.ndarray,
    point_weights: np.ndarray,
    bases: tuple | list,
    atom_basis: np.ndarray,
    positions: np.ndarray,
    lattice: np.ndarray | None = None,
    offsets_R: np.ndarray | None = None,
    block_keys: list[tuple[int, int, tuple[int, int, int]]] | None = None,
    *,
    points: np.ndarray,
    hermitian_pair: bool = True,
) -> dict[tuple[int, int, tuple[int, int, int]], np.ndarray]:
    """统一矩阵元回积：显式 ``(points, weights, field)`` → 实空间 ``(i, j, R)`` 块字典。

    ``points`` 为关键字专用必填入参，与 ``point_weights``/``field_on_points`` 同序
    （`(npts, 3)` Bohr）；保留卡面 §3.3.3 的位置参数顺序，同时严格遵守 §1「只吃显式
    ``(points, weights, field_on_points)``」的算符中立契约。
    ``field_on_points`` 与 ``point_weights`` 均为 ``(npts,)``（实或复），按调用方显式
    权重与场做 ``Σ_g W_g V_g φ_μ^{(0)}(r_g)* φ_ν^{(R)}(r_g)``；不暗含划分或势来源。
    ``block_keys=None`` 枚举 ``offsets_R`` 内全部原子对；给定 ``block_keys`` 时只算指定
    稀疏块（键格式与 ``blocks.py`` 同构，可直接交 :func:`adm.ao.blocks.fold_to_k`）。
    ``hermitian_pair=True``（实场默认）按 ``M(-R) = M(R)†`` 成对生成；复场不做投影。
    """
    coords, cell = _validate_points_lattice(points, lattice)
    field = np.asarray(field_on_points)
    weights = np.asarray(point_weights)
    if field.shape != (coords.shape[0],) or weights.shape != (coords.shape[0],):
        raise ValueError("field_on_points and point_weights must both be (npts,)")
    if not np.all(np.isfinite(field)) or not np.all(np.isfinite(weights)):
        raise ValueError("field_on_points and point_weights must be finite")
    context = _make_context(bases, atom_basis, positions, cell)
    if offsets_R is None:
        offsets = np.zeros((1, 3), dtype=np.int64)
    else:
        offsets = np.asarray(offsets_R)
        if offsets.dtype.kind not in ("i", "u") or offsets.ndim != 2 or offsets.shape[1] != 3:
            raise ValueError(f"offsets_R must be integer (n_R, 3), got {offsets.shape}")
        offsets = offsets.astype(np.int64)
    allowed = {tuple(int(value) for value in row) for row in offsets}
    if block_keys is None:
        keys = [
            (atom_i, atom_j, offset)
            for offset in sorted(allowed)
            for atom_i in range(context["natom"])
            for atom_j in range(context["natom"])
        ]
    else:
        keys = [_validate_key(key, context["natom"]) for key in block_keys]
        for _, _, offset in keys:
            if offset not in allowed:
                raise ValueError(f"block key offset {offset} absent from offsets_R")
    weighted = weights * field
    blocks: dict[tuple[int, int, tuple[int, int, int]], np.ndarray] = {
        key: np.zeros(
            (
                context["atom_offsets"][key[0] + 1] - context["atom_offsets"][key[0]],
                context["atom_offsets"][key[1] + 1] - context["atom_offsets"][key[1]],
            ),
            dtype=np.result_type(weighted, np.float64),
        )
        for key in keys
    }
    bra_shifts = _bra_image_shifts(context, coords, [key[2] for key in keys])
    get_atom = _make_atom_cache()
    for bra_shift in bra_shifts:
        for atom_i, atom_j, offset in keys:
            active_i, phi_i, _ = get_atom(context, atom_i, bra_shift, coords, need_grad=False)
            if phi_i is None:
                continue
            active_j, phi_j, _ = get_atom(
                context, atom_j, _add_offset(bra_shift, offset), coords, need_grad=False
            )
            if phi_j is None:
                continue
            common, row_i, row_j = _common_rows(active_i, active_j)
            blocks[(atom_i, atom_j, offset)] += (phi_i[row_i].conj() * weighted[common, None]).T @ phi_j[row_j]
    if hermitian_pair and np.isrealobj(field) and np.isrealobj(weights):
        for atom_i, atom_j, offset in list(blocks):
            partner = (atom_j, atom_i, tuple(-value for value in offset))
            key = (atom_i, atom_j, offset)
            if partner not in blocks:
                active_i, phi_i, _ = get_atom(context, atom_j, (0, 0, 0), coords, need_grad=False)
                active_j, phi_j, _ = get_atom(context, atom_i, partner[2], coords, need_grad=False)
                if phi_i is not None and phi_j is not None:
                    common, row_i, row_j = _common_rows(active_i, active_j)
                    blocks[partner] = (phi_i[row_i] * weighted[common, None]).T @ phi_j[row_j]
                else:
                    blocks[partner] = np.zeros_like(blocks[key])
            averaged = 0.5 * (blocks[key] + blocks[partner].conj().T)
            blocks[key], blocks[partner] = averaged, averaged.conj().T
    return blocks


def _make_context(
    bases: tuple | list, atom_basis: np.ndarray, positions: np.ndarray, lattice: np.ndarray | None
) -> dict:
    mapping = np.asarray(atom_basis, dtype=np.int64)
    if mapping.ndim != 1 or mapping.size == 0:
        raise ValueError(f"atom_basis must be a non-empty 1D index array, got {atom_basis!r}")
    coords = np.atleast_2d(np.asarray(positions, dtype=np.float64))
    if coords.ndim != 2 or coords.shape[1] != 3 or not np.all(np.isfinite(coords)):
        raise ValueError(f"positions must be finite (natom, 3), got shape {coords.shape}")
    if mapping.shape[0] != coords.shape[0]:
        raise ValueError("atom_basis length must match positions")
    n_functions, atom_offsets = calc_system_layout(bases, mapping)
    basis_rcuts = [float(basis.meta["rcut"]) for basis in bases]
    evaluators: list[tuple[CubicSpline, CubicSpline, float, float, float, float]] = []
    radial_offsets: list[int] = []
    orbital_l: list[list[int]] = []
    function_starts: list[list[int]] = []
    for basis in bases:
        if "radial_grid" not in basis.meta.get("forms", []):
            raise ValueError("point quadrature requires the radial_grid form of the AO basis")
        grid = np.asarray(basis.arrays["r"], dtype=np.float64)
        limit = min(float(basis.meta["rcut"]), float(grid[-1]))
        radial_offsets.append(len(evaluators))
        angular_list: list[int] = []
        starts: list[int] = []
        cursor = 0
        for orbital_index, orbital in enumerate(basis.meta["orbitals"]):
            values = np.asarray(basis.arrays[f"radial_chi_{orbital_index}"], dtype=np.float64)
            spline = CubicSpline(grid, values, extrapolate=False)
            derivative = spline.derivative()
            evaluators.append(
                (spline, derivative, float(grid[0]), float(values[0]),
                 float(derivative(float(grid[0]))), limit)
            )
            angular = int(orbital["l"])
            angular_list.append(angular)
            starts.append(cursor)
            cursor += 2 * angular + 1
        orbital_l.append(angular_list)
        function_starts.append(starts)
    return {
        "natom": coords.shape[0],
        "n_functions": n_functions,
        "atom_offsets": atom_offsets,
        "positions": coords,
        "atom_basis": mapping,
        "basis_rcuts": basis_rcuts,
        "cell": np.zeros((3, 3), dtype=np.float64) if lattice is None else np.asarray(lattice, dtype=np.float64),
        "evaluators": evaluators,
        "radial_offsets": radial_offsets,
        "orbital_l": orbital_l,
        "function_starts": function_starts,
    }


def _eval_atom(
    context: dict,
    atom: int,
    displacements: np.ndarray,
    *,
    need_grad: bool = True,
) -> tuple[np.ndarray, np.ndarray | None]:
    """在给定位移点上求 ``φ``（及按需 ``∇φ``）；``need_grad=False`` 不分配梯度表。"""
    basis_index = int(context["atom_basis"][atom])
    n_points = displacements.shape[0]
    n_func = int(context["atom_offsets"][atom + 1] - context["atom_offsets"][atom])
    phi = np.empty((n_points, n_func), dtype=np.float64)
    dphi = np.empty((n_points, n_func, 3), dtype=np.float64) if need_grad else None
    radii = np.linalg.norm(displacements, axis=1)
    safe_r = np.where(radii > _ZERO_GUARD, radii, 1.0)
    unit = np.divide(displacements, safe_r[:, None])
    unit *= (radii > _ZERO_GUARD)[:, None]
    angular_list = context["orbital_l"][basis_index]
    function_starts = context["function_starts"][basis_index]
    radial_offset = context["radial_offsets"][basis_index]
    harmonic_cache: dict[int, tuple[np.ndarray, np.ndarray | None]] = {}
    for angular in set(angular_list):
        values, gradients = [], [] if need_grad else None
        for magnetic in range(-angular, angular + 1):
            if need_grad:
                value, gradient = _harmonic_gradient(angular, magnetic, displacements)
                gradients.append(gradient)
            else:
                value = _harmonic_value(angular, magnetic, displacements)
            values.append(value)
        harmonic_cache[angular] = (
            np.stack(values, axis=1),
            np.stack(gradients, axis=1) if need_grad else None,
        )
    for orbital_index, angular in enumerate(angular_list):
        spline, derivative, first_r, first_val, first_deriv, limit = context["evaluators"][
            radial_offset + orbital_index
        ]
        radial = np.asarray(spline(safe_r), dtype=np.float64)
        if first_r > 0.0:
            radial = np.where(radii < first_r, first_val, radial)
        radial = np.nan_to_num(radial, nan=0.0)
        outside = radii > limit
        radial[outside] = 0.0
        harmonic, harmonic_grad = harmonic_cache[angular]
        start = function_starts[orbital_index]
        end = start + 2 * angular + 1
        phi[:, start:end] = radial[:, None] * harmonic
        if need_grad:
            radial_deriv = np.asarray(derivative(safe_r), dtype=np.float64)
            if first_r > 0.0:
                radial_deriv = np.where(radii < first_r, first_deriv, radial_deriv)
            radial_deriv = np.nan_to_num(radial_deriv, nan=0.0)
            radial_deriv[outside] = 0.0
            dphi[:, start:end, :] = (
                radial_deriv[:, None, None] * harmonic[:, :, None] * unit[:, None, :]
                + radial[:, None, None] * harmonic_grad
            )
    return phi, dphi


def _atom_limit(context: dict, atom: int) -> float:
    """返回该原子轨道严格非零所需的距离上界 ``min(rcut, grid[-1])``（含端点）。"""
    radial_offset = int(context["radial_offsets"][int(context["atom_basis"][atom])])
    return float(context["evaluators"][radial_offset][5])


def _make_atom_cache(budget: int = _CACHE_BUDGET_BYTES):
    """返回跨 ``bra_shift`` 轮次共享的 LRU 镜像缓存取用函数，键为全局镜像 ``(atom, global_offset)``。"""
    entries: OrderedDict[
        tuple[int, tuple[int, int, int]], tuple[np.ndarray, np.ndarray | None, np.ndarray | None]
    ] = OrderedDict()
    used = 0

    def get_atom(context, atom, offset, points, *, need_grad):
        nonlocal used
        key = (atom, offset)
        if key in entries:
            entries.move_to_end(key)
            return entries[key]
        disp = points - context["positions"][atom] - np.asarray(offset, dtype=np.float64) @ context["cell"]
        active = np.flatnonzero(np.linalg.norm(disp, axis=1) <= _atom_limit(context, atom))
        phi, dphi = _eval_atom(context, atom, disp[active], need_grad=need_grad) if active.size else (None, None)
        entry = (active, phi, dphi)
        size = sum(item.nbytes for item in entry if item is not None)
        if size <= budget:
            while used + size > budget:
                used -= sum(item.nbytes for item in entries.popitem(last=False)[1] if item is not None)
            entries[key] = entry
            used += size
        return entry

    return get_atom


def _common_rows(active_i: np.ndarray, active_j: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """两个已排序活动点索引集的交集，以及各自在局部 ``phi`` 中的行号。"""
    common = np.intersect1d(active_i, active_j, assume_unique=True)
    return common, np.searchsorted(active_i, common), np.searchsorted(active_j, common)


def _validate_points_lattice(
    points: np.ndarray, lattice: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray | None]:
    coords = np.asarray(points, dtype=np.float64)
    if coords.ndim != 2 or coords.shape[1] != 3 or not np.all(np.isfinite(coords)):
        raise ValueError(f"points must be finite (npts, 3), got shape {coords.shape}")
    if lattice is None:
        return np.ascontiguousarray(coords), None
    cell = np.asarray(lattice, dtype=np.float64)
    if cell.shape != (3, 3) or not np.all(np.isfinite(cell)) or abs(float(np.linalg.det(cell))) <= 0.0:
        raise ValueError(f"lattice must be finite invertible (3, 3), got {lattice!r}")
    return np.ascontiguousarray(coords), cell


def _validate_key(key: object, natom: int) -> tuple[int, int, tuple[int, int, int]]:
    if not isinstance(key, tuple) or len(key) != 3:
        raise ValueError(f"block key must be (atom_i, atom_j, offset_tuple), got {key!r}")
    atom_i, atom_j, offset = key
    if not (isinstance(atom_i, (int, np.integer)) and isinstance(atom_j, (int, np.integer))):
        raise ValueError(f"block key atoms must be integers, got {key!r}")
    if atom_i < 0 or atom_i >= natom or atom_j < 0 or atom_j >= natom:
        raise ValueError(f"block key atom index out of range, got {key!r}")
    if len(offset) != 3 or any(int(value) != value for value in offset):
        raise ValueError(f"block key offset must be integer triple, got {key!r}")
    return int(atom_i), int(atom_j), tuple(int(value) for value in offset)


def _bra_image_shifts(
    context: dict,
    points: np.ndarray,
    ket_offsets: list[tuple[int, int, int]],
) -> list[tuple[int, int, int]]:
    """枚举使 ``φ_μ^{(0)}(r_g − S)`` 在任意点与任意原子上非零的 bra 镜像平移 ``S``。

    密度/回积的周期和显式含 ``S``：``n(r) = Σ_S Σ_R Σ_{μν} D(R)_{μν}
    φ_μ^{(0)}(r−S) φ_ν^{(0)}(r−S−R)``，从而 ``n(r+L) = n(r)`` 严格成立；
    当点全部落在原胞内部且轨道支撑不跨边界时仅 ``S = (0,0,0)`` 非零。
    """
    del ket_offsets
    cell = context["cell"]
    if np.all(cell == 0.0):
        return [(0, 0, 0)]
    inv_cell = np.linalg.inv(cell)
    spacings = 1.0 / np.linalg.norm(inv_cell, axis=0)
    candidates: set[tuple[int, int, int]] = set()
    for atom in range(context["natom"]):
        rcut = float(context["basis_rcuts"][int(context["atom_basis"][atom])])
        frac = (points - context["positions"][atom]) @ inv_cell.T
        margin = rcut / spacings
        lower = np.floor(frac.min(axis=0) - margin).astype(np.int64)
        upper = np.ceil(frac.max(axis=0) + margin).astype(np.int64)
        axes = [np.arange(lower[axis], upper[axis] + 1) for axis in range(3)]
        for shift in np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3):
            disp = (frac - shift) @ cell
            if float(np.min(np.einsum("ij,ij->i", disp, disp))) < rcut * rcut:
                candidates.add(tuple(int(value) for value in shift))
    return sorted(candidates)


def _add_offset(
    first: tuple[int, int, int], second: tuple[int, int, int]
) -> tuple[int, int, int]:
    return tuple(first[index] + second[index] for index in range(3))


def _image_shifts(image_shell: int, cell: np.ndarray | None) -> np.ndarray:
    if cell is None:
        raise ValueError("image_shell requires a lattice")
    if isinstance(image_shell, bool) or int(image_shell) != image_shell or int(image_shell) < 0:
        raise ValueError(f"image_shell must be a non-negative integer, got {image_shell!r}")
    shell = int(image_shell)
    grid = np.stack(
        np.meshgrid(
            np.arange(-shell, shell + 1, dtype=np.int64),
            np.arange(-shell, shell + 1, dtype=np.int64),
            np.arange(-shell, shell + 1, dtype=np.int64),
            indexing="ij",
        ),
        axis=-1,
    ).reshape(-1, 3)
    return grid.astype(np.float64) @ cell


def _harmonic_value(angular: int, magnetic: int, vectors: np.ndarray) -> np.ndarray:
    """实球谐 ``y_lm(r̂)`` 的值（与 :func:`_harmonic_gradient` 的值列同式，不分配 jet）。"""
    coords = np.asarray(vectors, dtype=np.float64)
    radii = np.linalg.norm(coords, axis=1)
    safe_r = np.where(radii > _ZERO_GUARD, radii, 1.0)
    cos_theta = np.divide(coords[:, 2], safe_r)
    sin_theta = np.sqrt(np.maximum(1.0 - cos_theta * cos_theta, 0.0))
    azimuth = abs(magnetic) * np.arctan2(coords[:, 1], coords[:, 0])
    trig = np.cos(azimuth) if magnetic >= 0 else np.sin(azimuth)
    order = abs(magnetic)
    legendre = _legendre_value(order, angular, cos_theta, sin_theta)
    total = (legendre * trig) * _harmonic_norm(angular, magnetic, order)
    total[radii <= _ZERO_GUARD] = 0.0
    return total


def _legendre_value(order: int, degree: int, cos_theta: np.ndarray, sin_theta: np.ndarray) -> np.ndarray:
    """``P_l^m(cosθ)`` 的值（与 :func:`_dual_legendre` 的值列同递推）。"""
    double_factorial = 1.0
    for factor in range(1, order + 1):
        double_factorial *= 2.0 * factor - 1.0
    previous = (sin_theta**order) * double_factorial
    if degree == order:
        return previous
    current = (cos_theta * previous) * (2.0 * order + 1.0)
    if degree == order + 1:
        return current
    for level in range(order + 2, degree + 1):
        first = (cos_theta * current) * (2.0 * level - 1.0)
        following = (first - previous * (level + order - 1.0)) / (level - order)
        previous, current = current, following
    return current


def _harmonic_gradient(angular: int, magnetic: int, vectors: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """实球谐 ``y_lm(r̂)`` 的值与对笛卡尔坐标的解析梯度（前向 jet 链式，非有限差分）。

    与 :func:`adm.scf.spherical_harmonic.calc_real_spherical_harmonic` 同一闭式递推，
    仅把每个中间量扩展为 ``[value, ∂x, ∂y, ∂z]``；测试对拍两者值并做梯度 FD 校验。
    """
    coords = np.asarray(vectors, dtype=np.float64)
    n_points = coords.shape[0]
    radii = np.linalg.norm(coords, axis=1)
    safe_r = np.where(radii > _ZERO_GUARD, radii, 1.0)
    unit = np.divide(coords, safe_r[:, None])
    unit *= (radii > _ZERO_GUARD)[:, None]
    zeros = np.zeros(n_points, dtype=np.float64)
    ones = np.ones(n_points, dtype=np.float64)
    z_jet = _jet_from(coords[:, 2], np.column_stack((zeros, zeros, ones)))
    r_jet = _jet_from(radii, unit)
    cos_jet = _jet_div(z_jet, r_jet)
    sin_sq = _jet_sub(_jet_const(1.0, n_points), _jet_mul(cos_jet, cos_jet))
    sin_jet = _jet_sqrt(sin_sq)
    rho_sq = coords[:, 0] ** 2 + coords[:, 1] ** 2
    denom = np.maximum(rho_sq, _ZERO_GUARD**2)
    phi_value = np.arctan2(coords[:, 1], coords[:, 0])
    phi_grad = np.column_stack(
        (-coords[:, 1] / denom, coords[:, 0] / denom, np.zeros(n_points))
    )
    phi_grad[rho_sq <= _ZERO_GUARD**2] = 0.0
    phi_jet = _jet_from(phi_value, phi_grad)
    order = abs(magnetic)
    legendre = _dual_legendre(order, angular, cos_jet, sin_jet)
    azimuth = _jet_scale(phi_jet, float(order))
    trig = _jet_cos(azimuth) if magnetic >= 0 else _jet_sin(azimuth)
    total = _jet_scale(_jet_mul(legendre, trig), _harmonic_norm(angular, magnetic, order))
    gradient = total[:, 1:]
    gradient[radii <= _ZERO_GUARD] = 0.0
    return total[:, 0], gradient


def _dual_legendre(order: int, degree: int, cos_jet: np.ndarray, sin_jet: np.ndarray) -> np.ndarray:
    """``P_l^m(cosθ)`` 的 jet 值/梯度（与核心球谐同一递推）。"""
    double_factorial = 1.0
    for factor in range(1, order + 1):
        double_factorial *= 2.0 * factor - 1.0
    previous = _jet_scale(_jet_power(sin_jet, order), double_factorial)
    if degree == order:
        return previous
    current = _jet_scale(_jet_mul(cos_jet, previous), 2.0 * order + 1.0)
    if degree == order + 1:
        return current
    for level in range(order + 2, degree + 1):
        first = _jet_scale(_jet_mul(cos_jet, current), 2.0 * level - 1.0)
        following = _jet_scale(_jet_sub(first, _jet_scale(previous, level + order - 1.0)), 1.0 / (level - order))
        previous, current = current, following
    return current


def _harmonic_norm(angular: int, magnetic: int, order: int) -> float:
    """``√[(2l+1)/(4π)·(l−|m|)!/(l+|m|)!]·√(2−δ_m0)``（核约定，连乘避免大数）。"""
    ratio = 1.0
    for divisor in range(angular - order + 1, angular + order + 1):
        ratio /= divisor
    diagonal = 1.0 if magnetic == 0 else 0.0
    return float(np.sqrt((2.0 * angular + 1.0) / (4.0 * np.pi) * ratio * (2.0 - diagonal)))


def _jet_from(value: np.ndarray, gradient: np.ndarray) -> np.ndarray:
    return np.column_stack((value, gradient))


def _jet_const(value: float, n_points: int) -> np.ndarray:
    return np.tile(np.array([value, 0.0, 0.0, 0.0], dtype=np.float64), (n_points, 1))


def _jet_scale(jet: np.ndarray, scale: float) -> np.ndarray:
    return jet * scale


def _jet_add(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    return first + second


def _jet_sub(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    return first - second


def _jet_mul(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    out = np.empty_like(first)
    out[:, 0] = first[:, 0] * second[:, 0]
    out[:, 1:] = (
        first[:, 0, None] * second[:, 1:] + second[:, 0, None] * first[:, 1:]
    )
    return out


def _jet_div(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    out = np.empty_like(first)
    quotient = first[:, 0] / second[:, 0]
    out[:, 0] = quotient
    out[:, 1:] = (first[:, 1:] - quotient[:, None] * second[:, 1:]) / second[:, 0, None]
    return out


def _jet_sqrt(jet: np.ndarray) -> np.ndarray:
    out = np.empty_like(jet)
    value = np.sqrt(np.maximum(jet[:, 0], 0.0))
    out[:, 0] = value
    out[:, 1:] = jet[:, 1:] / np.maximum(2.0 * value, _ZERO_GUARD)[:, None]
    return out


def _jet_cos(jet: np.ndarray) -> np.ndarray:
    out = np.empty_like(jet)
    out[:, 0] = np.cos(jet[:, 0])
    out[:, 1:] = -np.sin(jet[:, 0])[:, None] * jet[:, 1:]
    return out


def _jet_sin(jet: np.ndarray) -> np.ndarray:
    out = np.empty_like(jet)
    out[:, 0] = np.sin(jet[:, 0])
    out[:, 1:] = np.cos(jet[:, 0])[:, None] * jet[:, 1:]
    return out


def _jet_power(jet: np.ndarray, power: int) -> np.ndarray:
    out = _jet_const(1.0, jet.shape[0])
    for _ in range(power):
        out = _jet_mul(out, jet)
    return out
