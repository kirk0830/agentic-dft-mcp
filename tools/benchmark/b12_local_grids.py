"""B12 统一局部点集/AO/W1 装配适配器（bench-only 实验调用方，非生产实现）。

三个点集（原子中心球、原子中心独立均匀方盒、s=1 全局对齐局部 restriction）共享同一套
点值/AO 预缓存与 W1 加权内积装配路径；几何、AO 在 setup 期建一次，场刷新只重建场句柄与
目标采样。消费既有实现：SphericalGridCache、_orbital_values/_radial_evaluators、
BoxLocalGrid/calc_box_grid_shape/_local_deltas、W2 build/interpolate_grid、W1 integrate_boxes。
不新增生产接口/类/第二套几何或积分机器；所有数组由本调用方分配/持有（CPU 本进程）。
"""

from __future__ import annotations

import numpy as np

from adm.ao.potential import SphericalGridCache, _orbital_values, _radial_evaluators
from adm.scf.box_local_grid import (
    BoxLocalGrid,
    _local_deltas,
    build_box_local_grids,
    calc_box_grid_shape,
)
from adm.scf.periodic_grid import build_interpolator, interpolate_grid
from adm.scf.quadrature import integrate_boxes

CELL_SIZE = 14.0
RCUT = 6.0
POSITIONS = np.array([[4.0, 7.0, 7.0], [5.3, 7.4, 6.8]], dtype=np.float64)
_SHIFTED_SHIFT = np.array([9.0, 0.0, 0.0], dtype=np.float64)
SHIFTED_POSITIONS = np.ascontiguousarray((POSITIONS + _SHIFTED_SHIFT) % CELL_SIZE)
SOURCE_GRIDS = (33, 65, 125)
SPHERE_ORDERS = ((40, 23), (62, 41), (104, 101))
BOX_SPACINGS = (0.35, 0.2, 0.1)
MEMORY_LIMIT_BYTES = 2 * 1024 * 1024 * 1024


def make_cell(size: float = CELL_SIZE) -> np.ndarray:
    """(3, 3) 立方胞（Bohr，C 连续）。"""
    return np.ascontiguousarray(np.diag([float(size)] * 3), dtype=np.float64)


def make_quadrature() -> tuple[object, object]:
    """W1 句柄 + 通讯域引用（setup 一次，生命周期由调用方持有）。"""
    import adm  # noqa: PLC0415

    comm = adm.parallel.CommunicationDomain()
    return adm.pw.BoxQuadrature(comm), comm


def make_box_descriptors(
    positions: np.ndarray, spacing: float, cutoff_radius: float = RCUT
) -> list[BoxLocalGrid]:
    """真实原子中心独立均匀方盒描述：显式 spacing、既有 shape 助手、半宽留一个格距余量。"""
    coords = np.atleast_2d(np.asarray(positions, dtype=np.float64))
    step = float(spacing)
    shape = calc_box_grid_shape([float(cutoff_radius) + step] * 3, [step] * 3)
    halfwidth = shape.astype(np.float64) * step * 0.5
    if float(np.min(halfwidth)) < float(cutoff_radius) + step - 1e-12:
        raise ValueError("box halfwidth must cover rcut plus one spacing")
    grids: list[BoxLocalGrid] = []
    for index in range(coords.shape[0]):
        center = coords[index].copy()
        origin = center - (shape // 2).astype(np.float64) * step
        grid = BoxLocalGrid(
            atom_index=index,
            center=center,
            rc=float(cutoff_radius),
            origin=origin,
            spacing=np.full(3, step, dtype=np.float64),
            shape=shape.copy(),
            halfwidth=halfwidth.copy(),
        )
        low = origin - center
        high = origin + (shape.astype(np.float64) - 1.0) * step - center
        if np.any(low > -float(cutoff_radius) + 1e-12) or np.any(high < float(cutoff_radius) - 1e-12):
            raise ValueError("box nodes must cover both sides of the support domain")
        grids.append(grid)
    return grids


def _count(counters: dict, key: str, amount: int = 1) -> None:
    counters[key] = int(counters.get(key, 0)) + int(amount)


def build_sphere_points(
    positions: np.ndarray,
    lattice: np.ndarray | None,
    cutoffs: np.ndarray,
    radial_order: int,
    angular_order: int,
    counters: dict,
) -> dict:
    """球点集：消费 SphericalGridCache（setup 一次），点相对原子中心。"""
    coords = np.atleast_2d(np.asarray(positions, dtype=np.float64))
    cache = SphericalGridCache()
    grids = cache.get(
        coords, lattice, np.asarray(cutoffs, dtype=np.float64), int(radial_order), int(angular_order)
    )
    _count(counters, "geometry_builds")
    counters["sphere_cache_build_count"] = int(cache.build_count)
    atoms: list[dict] = []
    for index in range(coords.shape[0]):
        radius = float(cutoffs[index])
        table = grids[radius]
        local = np.ascontiguousarray(table.points, dtype=np.float64)
        weights = np.ascontiguousarray(table.weights, dtype=np.float64)
        global_points = np.ascontiguousarray(local + coords[index], dtype=np.float64)
        atoms.append({"local": local, "weights": weights, "global": global_points})
    return {"route": "sphere", "atoms": atoms, "coords": coords}


def build_box_points(
    positions: np.ndarray, spacing: float, cutoff_radius: float, counters: dict
) -> dict:
    """独立方盒点集：真实的原子中心、显式 spacing、C-order z 最快；权重为自有 ΔV=spacing³。"""
    grids = make_box_descriptors(positions, spacing, cutoff_radius)
    coords = np.atleast_2d(np.asarray(positions, dtype=np.float64))
    atoms: list[dict] = []
    for grid in grids:
        local = np.ascontiguousarray(_local_deltas(grid), dtype=np.float64)
        weights = np.full(local.shape[0], float(np.prod(grid.spacing)), dtype=np.float64)
        global_points = np.ascontiguousarray(local + grid.center, dtype=np.float64)
        atoms.append({"local": local, "weights": weights, "global": global_points, "grid": grid})
    _count(counters, "geometry_builds")
    _count(counters, "box_geometry_builds")
    return {
        "route": "box",
        "atoms": atoms,
        "coords": coords,
        "box_spacing": float(spacing),
        "box_shapes": [grid.shape.tolist() for grid in grids],
    }


def build_restriction_points(
    positions: np.ndarray,
    grid_shape: tuple[int, int, int],
    grid_spacing: np.ndarray,
    cell_lengths: np.ndarray,
    cutoff_radius: float,
    counters: dict,
) -> dict:
    """s=1 全局对齐局部子块：既有 builder 声明 refine=1、margin 明确；整数索引周期规约。"""
    coords = np.atleast_2d(np.asarray(positions, dtype=np.float64))
    shape_tuple = tuple(int(value) for value in grid_shape)
    step = np.asarray(grid_spacing, dtype=np.float64).reshape(-1)
    margin = 2.0 * float(np.max(step))
    grids = build_box_local_grids(
        coords,
        np.array([float(cutoff_radius)], dtype=np.float64),
        np.zeros(coords.shape[0], dtype=np.int64),
        shape_tuple,
        step,
        np.asarray(cell_lengths, dtype=np.float64).reshape(-1),
        np.ones(1, dtype=np.int64),
        margin,
    )
    shape_array = np.asarray(shape_tuple, dtype=np.int64)
    atoms: list[dict] = []
    max_distance = 0.0
    for grid in grids:
        if not np.allclose(grid.spacing, step, rtol=0.0, atol=1e-14):
            raise ValueError("s=1 restriction grid spacing must equal global spacing")
        local = np.ascontiguousarray(_local_deltas(grid), dtype=np.float64)
        weights = np.full(local.shape[0], float(np.prod(grid.spacing)), dtype=np.float64)
        global_points = np.ascontiguousarray(local + grid.center, dtype=np.float64)
        scaled = global_points / step
        nearest = np.rint(scaled)
        distance = float(np.max(np.abs(scaled - nearest)) * float(np.max(step)))
        max_distance = max(max_distance, distance)
        indices = np.mod(nearest.astype(np.int64), shape_array)
        atoms.append(
            {
                "local": local,
                "weights": weights,
                "global": global_points,
                "indices": np.ascontiguousarray(indices, dtype=np.int64),
                "grid": grid,
            }
        )
    _count(counters, "geometry_builds")
    _count(counters, "restriction_geometry_builds")
    return {
        "route": "restriction",
        "atoms": atoms,
        "coords": coords,
        "mesh_shape": list(shape_tuple),
        "node_max_distance": max_distance,
        "box_shapes": [grid.shape.tolist() for grid in grids],
    }


def build_geometry(
    route: str,
    positions: np.ndarray,
    lattice: np.ndarray | None,
    cell: np.ndarray,
    grid_shape: tuple[int, int, int],
    sphere_orders: tuple[int, int] | None,
    box_spacing: float | None,
    cutoff_radius: float,
    counters: dict,
) -> dict:
    """三点集统一入口：按 route 建几何点/权重/全局坐标（AO/W1 由后续统一适配器消费）。"""
    coords = np.atleast_2d(np.asarray(positions, dtype=np.float64))
    cutoffs = np.full(coords.shape[0], float(cutoff_radius), dtype=np.float64)
    if route == "sphere":
        if sphere_orders is None:
            raise ValueError("sphere route requires sphere_orders")
        state = build_sphere_points(
            coords, lattice, cutoffs, int(sphere_orders[0]), int(sphere_orders[1]), counters
        )
        state["sphere_orders"] = [int(sphere_orders[0]), int(sphere_orders[1])]
        return state
    if route == "box":
        if box_spacing is None:
            raise ValueError("box route requires box_spacing")
        return build_box_points(coords, float(box_spacing), float(cutoff_radius), counters)
    if route == "restriction":
        cell_matrix = np.asarray(cell, dtype=np.float64)
        lengths = np.ascontiguousarray(np.diag(cell_matrix), dtype=np.float64)
        shape_tuple = tuple(int(value) for value in grid_shape)
        spacing = np.ascontiguousarray(lengths / np.asarray(shape_tuple, dtype=np.float64))
        return build_restriction_points(coords, shape_tuple, spacing, lengths, float(cutoff_radius), counters)
    raise ValueError(f"unknown route {route!r}")


def prepare_orbital_cache(
    state: dict,
    bases: tuple | list,
    atom_basis: np.ndarray,
    cell: np.ndarray,
    pairs: tuple[np.ndarray, np.ndarray, np.ndarray],
    cutoffs: np.ndarray,
    counters: dict,
) -> dict:
    """统一 AO 预缓存：ket 按原子、bra 按 pair 在 setup 一次求值；后续 act 只乘求和。"""
    coords = state["coords"]
    mapping = np.asarray(atom_basis, dtype=np.int64)
    cell_matrix = np.asarray(cell, dtype=np.float64)
    evaluators, radial_offsets = _radial_evaluators(bases)
    first, second, offsets = pairs
    ket_cache: dict[int, np.ndarray] = {}
    bra_cache: dict[tuple, np.ndarray] = {}
    pair_list: list[dict] = []
    for pair_index in range(first.size):
        atom_i = int(first[pair_index])
        atom_j = int(second[pair_index])
        offset = offsets[pair_index]
        vector = (
            coords[atom_j] + offset.astype(np.float64) @ cell_matrix - coords[atom_i]
        )
        if float(np.linalg.norm(vector)) >= cutoffs[atom_i] + cutoffs[atom_j]:
            continue
        key = (atom_i, atom_j, tuple(int(value) for value in offset))
        basis_i = int(mapping[atom_i])
        basis_j = int(mapping[atom_j])
        local = state["atoms"][atom_j]["local"]
        ket_values = ket_cache.get(atom_j)
        if ket_values is None:
            ket_values = _orbital_values(
                bases[basis_j], evaluators, radial_offsets[basis_j], local
            )
            _count(counters, "ao_calls")
            ket_cache[atom_j] = ket_values
        bra_values = bra_cache.get(key)
        if bra_values is None:
            bra_points = np.ascontiguousarray(local + vector, dtype=np.float64)
            bra_values = _orbital_values(
                bases[basis_i], evaluators, radial_offsets[basis_i], bra_points
            )
            _count(counters, "ao_calls")
            bra_cache[key] = bra_values
        pair_list.append(
            {
                "key": key,
                "atom_i": atom_i,
                "atom_j": atom_j,
                "vector": vector,
                "bra_values": bra_values,
                "ket_values": ket_values,
                "local_points": local,
                "weights": state["atoms"][atom_j]["weights"],
            }
        )
    return {"pairs": pair_list, "ket_cache": ket_cache, "bra_cache": bra_cache}


def build_field_handle(
    field_grid: np.ndarray, cell: np.ndarray, route: str, counters: dict
) -> object | None:
    """按场刷新 W2 句柄：sphere/box 建一次；restriction 不需 W2 返回 None。"""
    if route == "restriction":
        return None
    handle = build_interpolator(
        np.ascontiguousarray(field_grid, dtype=np.float64),
        np.ascontiguousarray(cell, dtype=np.float64),
    )
    _count(counters, "field_handle_builds")
    return handle


def sample_field_values(
    state: dict,
    field_grid: np.ndarray,
    handle: object | None,
    counters: dict,
) -> dict[int, np.ndarray]:
    """目标点场采样：sphere/box 走 W2；restriction 走整数索引周期规约。"""
    values_by_atom: dict[int, np.ndarray] = {}
    for atom_index, atom in enumerate(state["atoms"]):
        if state["route"] == "restriction":
            indices = atom["indices"]
            values = field_grid[indices[:, 0], indices[:, 1], indices[:, 2]]
        else:
            if handle is None:
                raise ValueError("sphere/box field sampling requires an interpolator handle")
            values = interpolate_grid(handle, atom["global"])
        values_by_atom[atom_index] = np.ascontiguousarray(values, dtype=np.float64)
        _count(counters, "field_sample_calls")
    _count(counters, "field_sample_sets")
    return values_by_atom


def assemble_blocks(
    orbital_cache: dict,
    field_values: dict[int, np.ndarray],
    quadrature: object,
    counters: dict,
) -> dict[tuple[int, int, tuple[int, int, int]], np.ndarray]:
    """统一 W1 装配：三点集同一路径，按 pair 逐列调用既有 integrate_boxes。"""
    blocks: dict[tuple[int, int, tuple[int, int, int]], np.ndarray] = {}
    for pair in orbital_cache["pairs"]:
        field_row = field_values[pair["atom_j"]]
        bra_values = pair["bra_values"]
        ket_values = pair["ket_values"]
        local = pair["local_points"]
        weights = pair["weights"]
        block = np.zeros((bra_values.shape[0], ket_values.shape[0]), dtype=np.float64)
        for column in range(ket_values.shape[0]):
            weighted = np.ascontiguousarray(field_row * ket_values[column], dtype=np.float64)
            block[:, column] = integrate_boxes(
                quadrature, [local], [weights], [bra_values], [weighted]
            )[0]
            _count(counters, "w1_calls")
        blocks[pair["key"]] = block
    _count(counters, "act_calls")
    return blocks


def block_error(
    computed: dict, reference: dict
) -> dict[str, float | int | bool | None]:
    """块集对照：max|Δ| 与 max|Δ|/max|ref| 分列；缺键显式计数。"""
    keys = sorted(set(computed) | set(reference))
    max_diff = 0.0
    max_scale = 0.0
    missing = 0
    finite = True
    for key in keys:
        if key not in computed or key not in reference:
            missing += 1
            continue
        left = np.asarray(computed[key], dtype=np.float64)
        right = np.asarray(reference[key], dtype=np.float64)
        finite = finite and bool(np.all(np.isfinite(left)) and np.all(np.isfinite(right)))
        if left.size:
            max_diff = max(max_diff, float(np.max(np.abs(left - right))))
            max_scale = max(max_scale, float(np.max(np.abs(right))))
    relative = max_diff / max_scale if max_scale > 0.0 else None
    return {
        "max_abs": max_diff,
        "max_rel": relative,
        "max_reference_abs": max_scale,
        "missing_keys": int(missing),
        "finite": finite,
    }


def field_error(computed: dict[int, np.ndarray], analytic: dict[int, np.ndarray]) -> dict:
    """目标点值对照：max|Δ| 与 max|Δ|/max|analytic| 分列。"""
    max_diff = 0.0
    max_scale = 0.0
    finite = True
    for atom_index in sorted(computed):
        left = np.asarray(computed[atom_index], dtype=np.float64)
        right = np.asarray(analytic[atom_index], dtype=np.float64)
        finite = finite and bool(np.all(np.isfinite(left)) and np.all(np.isfinite(right)))
        if left.size:
            max_diff = max(max_diff, float(np.max(np.abs(left - right))))
            max_scale = max(max_scale, float(np.max(np.abs(right))))
    relative = max_diff / max_scale if max_scale > 0.0 else None
    return {
        "max_abs": max_diff,
        "max_rel": relative,
        "max_analytic_abs": max_scale,
        "finite": finite,
    }


def array_memory_report(
    state: dict,
    orbital_cache: dict | None,
    field_values: dict[int, np.ndarray] | None,
    field_grid: np.ndarray,
    handle_count_estimate: int,
    cumulative_handle_builds: int,
) -> dict:
    """报告点数组 nbytes（同对象 id 去重，非活跃峰值）+ W2 句柄估计 + 进程高水位。"""
    arrays: list[np.ndarray] = [np.asarray(field_grid)]
    for atom in state.get("atoms", []):
        for key in ("local", "weights", "global", "indices"):
            item = atom.get(key)
            if item is not None:
                arrays.append(np.asarray(item))
    if orbital_cache is not None:
        for pair in orbital_cache.get("pairs", []):
            arrays.extend(
                [
                    np.asarray(pair["bra_values"]),
                    np.asarray(pair["ket_values"]),
                    np.asarray(pair["local_points"]),
                    np.asarray(pair["weights"]),
                ]
            )
    if field_values is not None:
        arrays.extend(np.asarray(values) for values in field_values.values())
    seen_ids: set[int] = set()
    owned: list[np.ndarray] = []
    duplicates = 0
    for array in arrays:
        identifier = id(array)
        if identifier in seen_ids:
            duplicates += 1
            continue
        seen_ids.add(identifier)
        owned.append(array)
    owned_bytes = int(sum(array.nbytes for array in owned))
    source_npt = int(np.asarray(field_grid).size)
    handle_estimate = int(handle_count_estimate * source_npt * 8 * 4)
    peak_memory_kb = process_memory_watermark_kb()
    return {
        "owned_array_count": len(owned),
        "owned_array_nbytes": owned_bytes,
        "owned_array_scope": "report point (id-deduped); not live peak",
        "duplicate_alias_count": duplicates,
        "handle_count_estimate": int(handle_count_estimate),
        "cumulative_handle_builds_disclosed": int(cumulative_handle_builds),
        "w2_handle_estimate_nbytes": handle_estimate,
        "w2_handle_estimate_basis": "peak-live-handle estimate x 4 float64 coefficients per source node (actual C++ handle size unknown; build count != live count)",
        "process_peak_rss_kb": peak_memory_kb,
        "note": "owned_array_nbytes is a report point, not live peak; cumulative build count is not live handles; RSS is cumulative process high-water, not exact case peak or memcpy bytes",
    }


def process_memory_watermark_kb() -> int | None:
    """读取 /proc/self/status VmHWM（kB）；不可用时回退 resource。"""
    try:
        with open("/proc/self/status", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1])
    except OSError:
        pass
    try:
        import resource  # noqa: PLC0415

        usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(usage)
    except Exception:
        return None


def case_budget_estimate(
    route: str,
    positions: np.ndarray,
    grid_shape: tuple[int, int, int],
    sphere_orders: tuple[int, int] | None,
    box_spacing: float | None,
    cutoff_radius: float = RCUT,
    orbital_count: int = 1,
    witness_probe_points: int = 8,
) -> dict:
    """先算后跑：按实际点集尺寸估算单 case 工作集（含源场/见证/句柄/诊断暂存）。"""
    coords = np.atleast_2d(np.asarray(positions, dtype=np.float64))
    natom = int(coords.shape[0])
    if route == "sphere":
        if sphere_orders is None:
            raise ValueError("sphere route requires sphere_orders")
        from adm.scf.quadrature import build_lebedev_grid  # noqa: PLC0415

        directions, _ = build_lebedev_grid(int(sphere_orders[1]))
        npts = int(sphere_orders[0]) * int(directions.shape[0])
        shape_list = [int(npts)] * natom
    elif route == "box":
        if box_spacing is None:
            raise ValueError("box route requires box_spacing")
        shape = calc_box_grid_shape([float(cutoff_radius) + float(box_spacing)] * 3, [float(box_spacing)] * 3)
        npts = int(np.prod(shape))
        shape_list = [int(npts)] * natom
    elif route == "restriction":
        shape_tuple = tuple(int(value) for value in grid_shape)
        lengths = np.full(3, CELL_SIZE, dtype=np.float64)
        spacing = lengths / np.asarray(shape_tuple, dtype=np.float64)
        grids = build_box_local_grids(
            coords,
            np.array([float(cutoff_radius)], dtype=np.float64),
            np.zeros(natom, dtype=np.int64),
            shape_tuple,
            spacing,
            lengths,
            np.ones(1, dtype=np.int64),
            2.0 * float(np.max(spacing)),
        )
        shape_list = [int(np.prod(grid.shape)) for grid in grids]
        npts = max(shape_list)
    else:
        raise ValueError(f"unknown route {route!r}")
    total_points = int(sum(shape_list))
    source_npt = int(np.prod(tuple(int(value) for value in grid_shape)))
    context_fields = 2 * sum(int(n) ** 3 for n in SOURCE_GRIDS) * 8
    points_weights = int(total_points * (2 * 3 * 8 + 8))
    ao_values = int(orbital_count * total_points * 8 * 3)
    indices = int(total_points * 3 * 8) if route == "restriction" else 0
    pair_bound = int(natom * natom * 27)
    witness_bytes = int(
        2 * pair_bound * orbital_count * orbital_count * 8
        + 2 * (witness_probe_points * 3 * 8 + 2 * witness_probe_points * 8)
        + 2 * (6 * witness_probe_points * 8 + 2 * witness_probe_points * 8)
    )
    handle_count_est = 0 if route == "restriction" else 2
    handle_bytes = int(handle_count_est * source_npt * 8 * 4)
    shared = points_weights + ao_values + indices + context_fields + witness_bytes
    accuracy = shared + 3 * total_points * 8 + source_npt * 8 + handle_bytes
    lifecycle = shared + 2 * total_points * 8 + source_npt * 8 + handle_bytes
    peak = int(max(accuracy, lifecycle))
    estimated = {
        "points_and_weights_nbytes": points_weights,
        "ao_values_nbytes": ao_values,
        "field_samples_nbytes": int(2 * total_points * 8),
        "restriction_indices_nbytes": indices,
        "context_source_fields_nbytes": int(context_fields),
        "lifecycle_work_field_nbytes": int(source_npt * 8),
        "constant_field_nbytes": int(source_npt * 8),
        "witness_and_diagnostic_nbytes": witness_bytes,
        "w2_handle_estimate_nbytes": handle_bytes,
        "accuracy_path_estimate_nbytes": int(accuracy),
        "lifecycle_path_estimate_nbytes": int(lifecycle),
    }
    estimated["total_estimate_nbytes"] = peak
    estimated["limit_nbytes"] = MEMORY_LIMIT_BYTES
    estimated["within_limit"] = peak <= MEMORY_LIMIT_BYTES
    estimated["points_per_atom"] = int(npts)
    estimated["points_per_atom_list"] = [int(value) for value in shape_list]
    estimated["estimate_scope"] = "estimated peak-concurrent working set before run; not a measured live peak"
    return estimated
