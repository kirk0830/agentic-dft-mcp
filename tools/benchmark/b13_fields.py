"""B13 同源场、FFT 零填充适配、现役盒谱核适配与分配前预算（bench-only 研究调用方）。

tools 显式研究例外：只提供数据构造、现役 FFT/W2/BoxSpectral 调用适配与静态内存估算，
不新建插值/积分/谱求和核，不改生产路径。数据集：
- low_mode：复用 B12 固定解析周期场 V1/V2（原样，不替换为更平滑场）。
- nonsparse：固定可分离一维实 Fourier 多项式（±1..±8 模 + 非零常数、seed 相位、
  幂律衰减尾）的三轴乘积；同一固定物理场对在 N=17/33/65 上采样。可分离式仅用于
  造场与独立参照，timed mapping 只消费真实全局数组与全部 N³ 系数。
"""

from __future__ import annotations

import hashlib
import time
from collections.abc import Callable

import numpy as np

from adm.scf.box_local_grid import calc_box_grid_shape
from adm.scf.planewave import fft_g_to_grid, fft_grid_to_g
from adm.scf.quadrature import build_lebedev_grid
from tools.benchmark.b12_local_grids import (
    CELL_SIZE, MEMORY_LIMIT_BYTES, RCUT, assemble_blocks, build_field_handle, make_cell,
    process_memory_watermark_kb, sample_field_values,
)
from tools.benchmark.b12_reference import (
    build_grid_field, calc_field_primary, calc_field_secondary,
)

NONSPARSE_MODE_LIMIT, NONSPARSE_DECAY, NONSPARSE_FIRST_AMPLITUDE = 8, 1.5, 0.6
NONSPARSE_SEEDS = {"primary": 20261221, "secondary": 20261222}
BUDGET_MARGIN, SPECTRAL_WINDOW_POINTS, FFT_PLAN_COUNT = 1.10, 16384, 4
SHARED_MODES = tuple((kx, ky, kz) for kx in range(-8, 9) for ky in range(-8, 9) for kz in range(-8, 9))


def sha256_array(array: np.ndarray) -> str:
    """C 连续 float64 数组字节 sha256（源场输入一致性见证）。"""
    return hashlib.sha256(np.ascontiguousarray(array, dtype=np.float64).tobytes()).hexdigest()


def build_nonsparse_source(seed: int) -> dict:
    """固定 seed 随机相位 + 明确幂律衰减尾的三轴一维 Fourier 多项式系数集。"""
    phases = np.random.default_rng(int(seed)).uniform(0.0, 2.0 * np.pi, size=(3, NONSPARSE_MODE_LIMIT))
    terms = [[(float(NONSPARSE_FIRST_AMPLITUDE / (k ** NONSPARSE_DECAY)), int(k), float(phases[a, k - 1]))
              for k in range(1, NONSPARSE_MODE_LIMIT + 1)] for a in range(3)]
    return {"seed": int(seed), "terms": terms, "constants": [1.0, 1.05, 0.95]}


def evaluate_nonsparse_field(source: dict, points: np.ndarray, cell: np.ndarray) -> np.ndarray:
    """可分离三轴实 Fourier 多项式乘积在笛卡尔点 (n,3) 上的解析值（独立参照）。"""
    fractions = np.asarray(points, dtype=np.float64) @ np.linalg.inv(np.asarray(cell, dtype=np.float64))
    total = np.ones(fractions.shape[0], dtype=np.float64)
    for axis in range(3):
        poly = np.full(fractions.shape[0], float(source["constants"][axis]), dtype=np.float64)
        for amplitude, mode, phase in source["terms"][axis]:
            poly = poly + float(amplitude) * np.cos(2.0 * np.pi * float(mode) * fractions[:, axis] + float(phase))
        total = total * poly
    return np.asarray(total, dtype=np.float64)


def dataset_field_functions(dataset: str) -> tuple[dict[str, Callable], dict]:
    """数据集解析场函数对与可序列化元数据（low_mode 复用 B12 V1/V2）。"""
    if dataset == "low_mode":
        return {"primary": calc_field_primary, "secondary": calc_field_secondary}, {
            "dataset": "low_mode", "modes": "B11 FIELD_MODES + B12 SECONDARY_MODES"}
    if dataset == "nonsparse":
        sources = {name: build_nonsparse_source(seed) for name, seed in NONSPARSE_SEEDS.items()}
        functions = {name: (lambda points, cell, src=source: evaluate_nonsparse_field(src, points, cell))
                     for name, source in sources.items()}
        return functions, {"dataset": "nonsparse", "sources": sources}
    raise ValueError(f"unknown dataset {dataset!r}")


def build_field_context(base_context: dict, nonsparse_grids: tuple[int, ...] = (17, 33, 65)) -> dict:
    """复用 B12 low-mode 场上下文并补建同源非稀疏场；附源数组 hash。"""
    cell = np.ascontiguousarray(base_context["cell"], dtype=np.float64)
    fields = {("low_mode", int(g), n): np.ascontiguousarray(base_context["fields"][(int(g), n)], dtype=np.float64)
              for g in (65, 125) for n in ("primary", "secondary")}
    functions, metadata = dataset_field_functions("nonsparse")
    for grid in nonsparse_grids:
        shape = (int(grid),) * 3
        for name, function in functions.items():
            fields[("nonsparse", int(grid), name)] = build_grid_field(shape, cell, function)
    hashes = {f"{k[0]}|{k[1]}|{k[2]}": sha256_array(v) for k, v in sorted(fields.items())}
    return {"cell": cell, "positions": base_context["positions"], "pairs": base_context["pairs"],
            "fields": fields, "hashes": hashes,
            "dataset_metadata": {"low_mode": dataset_field_functions("low_mode")[1], "nonsparse": metadata}}


def source_coefficients(field_grid: np.ndarray) -> np.ndarray:
    """原始工作场 → 全部原生网格 Fourier 系数（fftn/npt，C 序展平 complex128）。"""
    grid = np.ascontiguousarray(field_grid, dtype=np.float64)
    return np.asarray(fft_grid_to_g(np.ascontiguousarray(grid.reshape(-1)), grid.shape), dtype=np.complex128)


def build_g_vectors(grid_shape: tuple[int, int, int], cell: np.ndarray) -> np.ndarray:
    """完整 fftfreq 整数网格 × 倒格矢：float64 (ng,3)，C 序（z 最快）。"""
    reciprocal = 2.0 * np.pi * np.linalg.inv(np.asarray(cell, dtype=np.float64)).T
    axes = [np.rint(np.fft.fftfreq(int(n)) * int(n)).astype(np.int64) for n in grid_shape]
    triples = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    return np.ascontiguousarray(triples.astype(np.float64) @ reciprocal, dtype=np.float64)


def build_embedding_index(source_n: int, factor: int) -> dict:
    """奇原始网格 → 更大目标网格的整数 Fourier 模索引嵌入表（按真实 fftfreq）。"""
    if int(source_n) % 2 == 0:
        raise ValueError("zero-fill adapter supports odd source grids only")
    source_n, target_n = int(source_n), int(source_n) * int(factor)
    src_freq = np.rint(np.fft.fftfreq(source_n) * source_n).astype(np.int64)
    tgt_freq = np.rint(np.fft.fftfreq(target_n) * target_n).astype(np.int64)
    lookup = {int(v): i for i, v in enumerate(tgt_freq)}
    dst_axes = np.asarray([lookup[int(v)] for v in src_freq], dtype=np.int64)
    if np.unique(src_freq).size != source_n or np.unique(dst_axes).size != source_n:
        raise ValueError("fftfreq integer mapping is not one-to-one")
    return {"source_n": source_n, "factor": int(factor), "target_n": target_n,
            "target_parity": "even" if target_n % 2 == 0 else "odd", "dst_axes": dst_axes,
            "source_nyquist": int(np.max(np.abs(src_freq))), "target_nyquist": int(np.max(np.abs(tgt_freq))),
            "source_modes_retained": int(src_freq.size)}


def embed_coefficients(coefficients: np.ndarray, index: dict) -> np.ndarray:
    """将源网格全系数原样嵌入目标网格（不丢 Nyquist、不做阈值裁剪、不乘缩放）。"""
    source_n, target_n = int(index["source_n"]), int(index["target_n"])
    cube = np.asarray(coefficients, dtype=np.complex128).reshape(source_n, source_n, source_n)
    target = np.zeros((target_n, target_n, target_n), dtype=np.complex128)
    axes = np.asarray(index["dst_axes"], dtype=np.int64)
    target[np.ix_(axes, axes, axes)] = cube
    return np.ascontiguousarray(target.reshape(-1), dtype=np.complex128)


def inverse_fft_dense_complex(target_coefficients: np.ndarray, target_shape: tuple[int, int, int]) -> np.ndarray:
    """目标全系数 → 复数 dense 场（M³·ifftn 约定由现役 fft_g_to_grid 提供）。"""
    return np.asarray(fft_g_to_grid(np.ascontiguousarray(target_coefficients, dtype=np.complex128), target_shape),
                      dtype=np.complex128).reshape(target_shape)


def dense_real_and_residual(complex_field: np.ndarray) -> tuple[np.ndarray, float, float | None]:
    """取实部 dense 场并记录虚部残差（绝对值 + 相对实部最大绝对值）。"""
    values = np.asarray(complex_field)
    real_max = float(np.max(np.abs(values.real))) if values.size else 0.0
    imag_max = float(np.max(np.abs(values.imag))) if values.size else 0.0
    return np.ascontiguousarray(values.real, dtype=np.float64), imag_max, (float(imag_max / real_max) if real_max > 0 else None)


def spectral_box_geometry(state: dict) -> dict:
    """从统一 state 的 atom['grid'] 读 origin/spacing/shape，offsets 为累计 npts，核验点序。"""
    origins, spacings, shapes, offsets, order_max = [], [], [], [0], 0.0
    for atom in state["atoms"]:
        grid = atom["grid"]
        origin, spacing, shape = np.asarray(grid.origin, np.float64), np.asarray(grid.spacing, np.float64), np.asarray(grid.shape, np.int64)
        origins.append(origin); spacings.append(spacing); shapes.append(shape.astype(np.float64))
        offsets.append(offsets[-1] + int(np.prod(shape)))
        axes = [origin[a] + np.arange(int(shape[a]), dtype=np.float64) * spacing[a] for a in range(3)]
        mesh = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
        if mesh.size:
            order_max = max(order_max, float(np.max(np.abs(mesh - atom["global"]))))
    return {"origin": np.ascontiguousarray(np.concatenate(origins)), "spacing": np.ascontiguousarray(np.concatenate(spacings)),
            "shape": np.ascontiguousarray(np.concatenate(shapes)), "offsets": np.ascontiguousarray(offsets, dtype=np.int64),
            "point_order_max_abs": order_max, "atom_count": len(state["atoms"])}


def prepare_spectral(width: int, geometry: dict) -> dict:
    """CommunicationDomain + 现役 BoxSpectral prepare（setup 一次，调用方持有 comm 寿命）。"""
    import adm  # noqa: PLC0415

    comm = adm.parallel.CommunicationDomain()
    handle = adm.pw.BoxSpectral(comm)
    handle.prepare(geometry["origin"], geometry["spacing"], geometry["shape"], geometry["offsets"], int(width))
    return {"comm": comm, "handle": handle, "window_bytes": int(handle.window_bytes), "plan_bytes": int(handle.plan_bytes),
            "padded_shapes": np.asarray(handle.padded_shapes, dtype=np.int64).tolist(),
            "worker_count": int(handle.worker_count), "window_build_count": int(handle.window_build_count)}


def spread_spectral(resources: dict, geometry: dict, coefficients: np.ndarray, g_vectors: np.ndarray) -> np.ndarray:
    """现役 spread_g_to_boxes：完整 (1,ng) 系数 + (ng,3) G → 新分配 complex128 (1,Σnb)。"""
    import adm  # noqa: PLC0415

    row = np.ascontiguousarray(np.asarray(coefficients, dtype=np.complex128).reshape(1, -1))
    vectors = np.ascontiguousarray(g_vectors, dtype=np.float64)
    output = adm.pw.spread_g_to_boxes(resources["handle"], geometry["origin"], geometry["spacing"],
                                      geometry["shape"], geometry["offsets"], row, 1, int(vectors.shape[0]), vectors)
    return np.asarray(output, dtype=np.complex128)


def split_spectral_values(complex_output: np.ndarray, geometry: dict) -> tuple[dict[int, np.ndarray], float, float | None]:
    """按 offsets 切盒点 complex128、记录真实虚部残差并转换 real float64（转换成本单列计时）。"""
    row = np.asarray(complex_output, dtype=np.complex128).reshape(-1)
    offsets = np.asarray(geometry["offsets"], dtype=np.int64)
    imag_max, real_max, values = 0.0, 0.0, {}
    for atom in range(int(geometry["atom_count"])):
        segment = row[int(offsets[atom]):int(offsets[atom + 1])]
        if segment.size:
            imag_max = max(imag_max, float(np.max(np.abs(segment.imag))))
            real_max = max(real_max, float(np.max(np.abs(segment.real))))
        values[atom] = np.ascontiguousarray(segment.real, dtype=np.float64)
    return values, imag_max, (float(imag_max / real_max) if real_max > 0 else None)


def spectral_sum_probe(coefficients: np.ndarray, g_vectors: np.ndarray, points: np.ndarray) -> np.ndarray:
    """少量点独立谱参考：现役 spectral_sum（仅诊断/小点核验，不进正式生命周期）。"""
    import adm  # noqa: PLC0415

    row = np.ascontiguousarray(np.asarray(coefficients, dtype=np.complex128).reshape(1, -1))
    return np.asarray(adm.pw.spectral_sum(row, np.ascontiguousarray(g_vectors, np.float64),
                                          np.ascontiguousarray(points, np.float64)), dtype=np.complex128)


def nonsparse_spectrum_witness(fields: dict, grids: tuple[int, ...] = (17, 33, 65)) -> dict:
    """非稀疏同源场对谱见证：真实非零模数、最大模、谱尾、Nyquist 比例、跨网格共模一致性。"""
    witness: dict = {}
    for name in ("primary", "secondary"):
        coefficients = {int(n): source_coefficients(fields[("nonsparse", int(n), name)]) for n in grids}
        base, base_triples = coefficients[int(grids[0])], np.asarray(SHARED_MODES, dtype=np.int64)
        base_max = float(np.max(np.abs(base))) if base.size else 0.0
        base_index = np.mod(base_triples[:, 0], int(grids[0])) * int(grids[0]) ** 2 + np.mod(base_triples[:, 1], int(grids[0])) * int(grids[0]) + np.mod(base_triples[:, 2], int(grids[0]))
        base_values = base[base_index]
        consistency = {}
        for n in grids[1:]:
            n, target = int(n), coefficients[int(n)]
            indices = np.mod(base_triples[:, 0], n) * n * n + np.mod(base_triples[:, 1], n) * n + np.mod(base_triples[:, 2], n)
            diff = float(np.max(np.abs(target[indices] - base_values))) if base_values.size else 0.0
            consistency[str(n)] = {"shared_mode_max_abs_diff_vs_17": diff,
                                   "shared_mode_max_rel_diff_vs_17": diff / base_max if base_max > 0 else None}
        per_grid = {}
        for n in grids:
            n, values = int(n), coefficients[int(n)]
            scale = float(np.max(np.abs(values))) if values.size else 0.0
            axes = [np.rint(np.fft.fftfreq(n) * n).astype(np.int64) for _ in range(3)]
            triples = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
            nonzero = np.flatnonzero(np.abs(values) > 1e-14 * scale)
            nonzero_triples = triples[nonzero]
            edge = np.max(np.abs(nonzero_triples), axis=1) == NONSPARSE_MODE_LIMIT if nonzero.size else np.zeros(0, dtype=bool)
            tail = float(np.max(np.abs(values[nonzero][edge]))) if np.any(edge) else 0.0
            per_grid[str(n)] = {"total_modes": int(values.size), "nonzero_mode_count": int(nonzero.size),
                                "max_nonzero_mode_component": int(np.max(np.abs(nonzero_triples))) if nonzero.size else 0,
                                "tail_max_abs": tail, "tail_ratio_vs_peak": tail / scale if scale > 0 else None,
                                "nyquist": n // 2, "max_mode_over_nyquist": float(NONSPARSE_MODE_LIMIT) / float(n // 2)}
        witness[name] = {"per_grid": per_grid, "shared_mode_consistency": consistency}
    return witness


def layout_point_counts(route: str, sphere_orders: tuple[int, int] | None, box_spacing: float | None,
                        cutoff_radius: float = RCUT) -> dict:
    """分配前按布局参数得到目标点规模（不分配目标点集）。"""
    if route == "sphere":
        if sphere_orders is None:
            raise ValueError("sphere route requires sphere_orders")
        npts = int(sphere_orders[0]) * int(build_lebedev_grid(int(sphere_orders[1]))[0].shape[0])
        return {"route": "sphere", "npts_per_atom": npts, "total_points": 2 * npts, "box_shapes": None}
    if route == "box":
        if box_spacing is None:
            raise ValueError("box route requires box_spacing")
        shape = calc_box_grid_shape([float(cutoff_radius) + float(box_spacing)] * 3, [float(box_spacing)] * 3)
        shape_list = [int(v) for v in shape]
        return {"route": "box", "npts_per_atom": int(np.prod(shape)), "total_points": 2 * int(np.prod(shape)),
                "box_shapes": [shape_list, shape_list]}
    raise ValueError(f"unknown route {route!r}")


def spectral_bytes_estimate(box_shapes: list[list[int]], width: int, workers: int) -> dict:
    """按 BoxSpectral/BoxFft 现役资源公式静态估算 window_bytes + plan_bytes。"""
    total_points, total_padded, padded_shapes = 0, 0, []
    for shape in box_shapes:
        padded = [max(2 * int(n), 2 * int(width)) for n in shape]
        total_points += int(np.prod(shape))
        total_padded += int(np.prod(padded))
        padded_shapes.append(padded)
    window_bytes = (SPECTRAL_WINDOW_POINTS + 1) * 8 + total_points * 16 + workers * 2 * total_padded * 16
    plan_bytes = workers * 2 * total_padded * 16 + workers * FFT_PLAN_COUNT * 8 * len(box_shapes) + workers * 3 * total_padded * 16
    return {"workers": int(workers), "padded_shapes": padded_shapes, "total_points": int(total_points),
            "total_padded_points": int(total_padded), "window_bytes_estimate": int(window_bytes),
            "plan_bytes_estimate": int(plan_bytes), "total_bytes_estimate": int(window_bytes + plan_bytes)}


def estimate_case_budget(case: dict, context_fields_nbytes: int, pairs_count: int, workers: int) -> dict:
    """分配前静态工作集估算：源场/目标点/AO/FFT 临时/8 表 W2 句柄+pad 临时/谱资源。"""
    route = case["route"]
    layout = layout_point_counts(route, None if case.get("sphere_orders") is None else tuple(case["sphere_orders"]), case.get("box_spacing"))
    npts, grid, candidate = int(layout["npts_per_atom"]), int(case["source_grid"]), str(case["candidate"])
    nodes = grid ** 3
    geometry = 2 * 7 * 8 * npts + (2 + int(pairs_count)) * 8 * npts + 2 * 3 * 8 * npts + npts * 8
    base = int(context_fields_nbytes) + nodes * 8 + geometry
    constant_grid = nodes * 8
    if candidate == "w2":
        handle, pad_temp = 8 * ((grid + 1) ** 3) * 8, ((grid + 1) ** 3) * 8
        components, peak = {"w2_build_peak": handle + pad_temp}, base + constant_grid + handle + pad_temp
    elif candidate.startswith("zero_fill"):
        target = grid * int(candidate[-1])
        transform_stage = nodes * 16 + target ** 3 * 16 + target ** 3 * 16 + target ** 3 * 8 + target ** 3 * 8
        handle, pad_temp = 8 * ((target + 1) ** 3) * 8, ((target + 1) ** 3) * 8
        build_stage = target ** 3 * 8 + handle + pad_temp
        components = {"fft_transform_stage": transform_stage, "w2_build_stage": build_stage}
        peak = base + constant_grid + max(transform_stage, build_stage)
    elif candidate.startswith("spectral"):
        spec = spectral_bytes_estimate(layout["box_shapes"], int(candidate.split("w")[-1]), int(workers))
        coeffs, g_vectors, spread_output = nodes * 16, nodes * 3 * 8, int(layout["total_points"]) * 16
        components = {"coefficients_nbytes": coeffs, "g_vectors_nbytes": g_vectors, "spread_output_nbytes": spread_output,
                      "spectral_window_bytes_estimate": spec["window_bytes_estimate"],
                      "spectral_plan_bytes_estimate": spec["plan_bytes_estimate"]}
        peak = base + constant_grid + coeffs + g_vectors + spread_output + spec["total_bytes_estimate"]
    else:
        raise ValueError(f"unknown candidate {candidate!r}")
    peak = int(peak); estimate = int(peak * BUDGET_MARGIN)
    return {"route": route, "candidate": candidate, "source_grid": grid, "points_per_atom": npts,
            "total_points": int(layout["total_points"]), "workers": int(workers), "budget_margin": float(BUDGET_MARGIN),
            "components": components, "context_fields_nbytes": int(context_fields_nbytes),
            "geometry_arrays_estimate_nbytes": int(geometry), "peak_working_set_estimate_nbytes": peak,
            "with_margin_nbytes": estimate, "limit_nbytes": int(MEMORY_LIMIT_BYTES),
            "within_limit": bool(estimate <= MEMORY_LIMIT_BYTES),
            "estimate_scope": "static pre-allocation peak working-set estimate with 10% margin; not a measured live peak"}


def increment_counter(counters: dict, key: str, amount: int = 1) -> None:
    counters[key] = int(counters.get(key, 0)) + int(amount)


def record_timing(timings: dict | None, key: str, start: float) -> None:
    if timings is not None:
        timings[key] = (time.perf_counter() - start) * 1000.0


def release_retained(retained: list, counters: dict) -> None:
    if retained:
        retained.clear()
        increment_counter(counters, "mapping_release_calls")


def mapping_round(candidate: str, field_grid: np.ndarray, state: dict, orbital_cache: dict, cell: np.ndarray,
                  resources: dict, quadrature: object, counters: dict, timings: dict | None = None,
                  prefix: str = "primary") -> dict:
    """单候选一轮映射（变换/构建→采样→统一 W1）；返回映射值、块与待显式释放对象。"""
    route, info, retained = state["route"], {}, []
    if candidate == "w2":
        start = time.perf_counter(); handle = build_field_handle(field_grid, cell, route, counters); record_timing(timings, f"{prefix}_w2_build_ms", start)
        start = time.perf_counter(); values = sample_field_values(state, field_grid, handle, counters); record_timing(timings, f"{prefix}_sample_ms", start)
        retained.append(handle)
    elif candidate.startswith("zero_fill"):
        index = resources["embedding_index"]
        start = time.perf_counter(); coeff = source_coefficients(field_grid); increment_counter(counters, "fft_coeff_calls"); record_timing(timings, f"{prefix}_fft_coeff_ms", start)
        start = time.perf_counter(); target_coeff = embed_coefficients(coeff, index); increment_counter(counters, "zero_fill_embed_calls"); record_timing(timings, f"{prefix}_embed_ms", start)
        info.update({"coefficient_count": int(coeff.size), "retained_all_coefficients": bool(int(coeff.size) == int(field_grid.size)), "target_coefficient_count": int(target_coeff.size)})
        del coeff; target_shape = (int(index["target_n"]),) * 3
        start = time.perf_counter(); complex_field = inverse_fft_dense_complex(target_coeff, target_shape); increment_counter(counters, "ifft_calls"); record_timing(timings, f"{prefix}_ifft_ms", start)
        del target_coeff
        start = time.perf_counter(); dense, imag_max, imag_rel = dense_real_and_residual(complex_field); increment_counter(counters, "real_conversion_calls"); record_timing(timings, f"{prefix}_real_convert_ms", start)
        del complex_field
        info.update({"imag_max_abs": imag_max, "imag_rel": imag_rel, "dense_shape": list(target_shape)})
        start = time.perf_counter(); handle = build_field_handle(dense, cell, route, counters); record_timing(timings, f"{prefix}_w2_build_ms", start)
        start = time.perf_counter(); values = sample_field_values(state, dense, handle, counters); record_timing(timings, f"{prefix}_sample_ms", start)
        retained.extend([handle, dense])
    elif candidate.startswith("spectral"):
        geometry = resources["box_geometry"]
        start = time.perf_counter(); coeff = source_coefficients(field_grid); increment_counter(counters, "fft_coeff_calls"); record_timing(timings, f"{prefix}_fft_coeff_ms", start)
        start = time.perf_counter(); complex_output = spread_spectral(resources, geometry, coeff.reshape(1, -1), resources["g_vectors"]); increment_counter(counters, "spectral_spread_calls"); record_timing(timings, f"{prefix}_spectral_spread_ms", start)
        start = time.perf_counter(); values, imag_max, imag_rel = split_spectral_values(complex_output, geometry); increment_counter(counters, "real_conversion_calls"); record_timing(timings, f"{prefix}_real_convert_ms", start)
        info.update({"imag_max_abs": imag_max, "imag_rel": imag_rel, "coefficient_count": int(coeff.size), "retained_all_coefficients": bool(int(coeff.size) == int(field_grid.size))})
        retained.extend([coeff, complex_output])
    else:
        raise ValueError(f"unknown candidate {candidate!r}")
    start = time.perf_counter(); blocks = assemble_blocks(orbital_cache, values, quadrature, counters); record_timing(timings, f"{prefix}_w1_ms", start)
    return {"values": values, "blocks": blocks, "retained": retained, "info": info}


def memory_record(state: dict, orbital_cache: dict, field_values: dict | None, case: dict, resources: dict) -> dict:
    """报告点 owned 字节（id 去重，非 live 峰值）+ 句柄估计/精确 reported + 进程 HWM。"""
    arrays: list[np.ndarray] = []
    for atom in state.get("atoms", []):
        arrays.extend(np.asarray(atom[k]) for k in ("local", "weights", "global", "indices") if atom.get(k) is not None)
    for pair in orbital_cache.get("pairs", []):
        arrays.extend(np.asarray(pair[k]) for k in ("bra_values", "ket_values", "local_points", "weights"))
    if field_values:
        arrays.extend(np.asarray(v) for v in field_values.values())
    seen: set[int] = set()
    owned = 0
    for array in arrays:
        identifier = id(array)
        if identifier not in seen:
            seen.add(identifier)
            owned += int(array.nbytes)
    candidate = case["candidate"]
    handle_grid = int(case["source_grid"]) * int(case["zero_fill_factor"] or 1)
    handle_estimate = 0 if candidate.startswith("spectral") else 8 * ((handle_grid + 1) ** 3) * 8
    reported = None if not candidate.startswith("spectral") else {
        "window_bytes": int(resources["window_bytes"]), "plan_bytes": int(resources["plan_bytes"]),
        "padded_shapes": resources["padded_shapes"], "worker_count": int(resources["worker_count"])}
    return {"case_owned_array_nbytes": owned, "owned_array_scope": "report point (id-deduped); not live peak",
            "w2_handle_8table_estimate_nbytes": int(handle_estimate),
            "w2_handle_estimate_basis": "8 Hermite tables x (grid+1)^3 x 8 B (C++ handle size not reported)",
            "spectral_reported_bytes": reported, "process_peak_rss_kb": process_memory_watermark_kb(),
            "note": "owned report point, handle estimate and cumulative HWM are distinct; not live peak/memcpy"}


def symmetry_residual(blocks: dict) -> dict:
    """未经人工对称化的 (I,J,R) ↔ (J,I,-R) 块对称残差。"""
    max_diff = max_scale = 0.0
    missing = checked = 0
    finite = True
    for key, block in blocks.items():
        partner = (key[1], key[0], tuple(-int(v) for v in key[2]))
        if partner not in blocks:
            missing += 1
            continue
        left, right = np.asarray(block, np.float64), np.asarray(blocks[partner], np.float64).T
        finite = finite and bool(np.all(np.isfinite(left)) and np.all(np.isfinite(right)))
        if left.size:
            max_diff = max(max_diff, float(np.max(np.abs(left - right))))
            max_scale = max(max_scale, float(np.max(np.abs(right))))
        checked += 1
    return {"max_abs": max_diff, "max_rel": max_diff / max_scale if max_scale > 0 else None,
            "max_reference_abs": max_scale, "checked_keys": checked, "missing_partner_keys": missing, "finite": finite}


def support_domain_record(state: dict) -> dict:
    """支持域覆盖检查记录（球半径/盒半宽来自统一几何 state）。"""
    if state["route"] == "box":
        widths = [float(np.min(atom["grid"].halfwidth)) for atom in state["atoms"]]
        return {"route": "box", "support_domain_ok": bool(all(w >= RCUT - 1e-12 for w in widths)),
                "min_box_halfwidth_bohr": min(widths), "box_shapes": [a["grid"].shape.tolist() for a in state["atoms"]]}
    max_radius = max(float(np.max(np.linalg.norm(atom["local"], axis=1))) for atom in state["atoms"])
    return {"route": "sphere", "support_domain_ok": bool(max_radius <= RCUT + 1e-12),
            "max_sphere_point_radius_bohr": max_radius, "sphere_orders": state.get("sphere_orders")}


def expected_lifecycle_counts(case: dict, orbital_cache: dict) -> dict:
    """派生正式两轮生命周期的真实调用计数期望（与实际 counters 逐项核对）。"""
    pairs = len(orbital_cache["pairs"])
    expected = {"geometry_builds": 1, "ao_calls": 2 + pairs, "act_calls": 6, "w1_calls": 6 * pairs,
                "input_copy_calls": 1, "intervention_write_calls": 1, "mapping_release_calls": 1}
    candidate = case["candidate"]
    if candidate.startswith("spectral"):
        expected.update({"spectral_prepare_calls": 1, "spectral_spread_calls": 2, "fft_coeff_calls": 2,
                         "real_conversion_calls": 2, "g_vector_builds": 1, "box_geometry_calls": 1})
    else:
        expected.update({"field_handle_builds": 2, "field_sample_sets": 2, "field_sample_calls": 4})
        if candidate.startswith("zero_fill"):
            expected.update({"embedding_index_builds": 1, "fft_coeff_calls": 2, "zero_fill_embed_calls": 2,
                             "ifft_calls": 2, "real_conversion_calls": 2})
    return expected


def run_tool_selftest() -> dict:
    """工具内小输入正确性检查：FFT 回环、零填充节点复现、常数、谱核少量点 oracle。"""
    cell, n = make_cell(CELL_SIZE), 9
    shape = (n,) * 3
    axes = [np.arange(count, dtype=np.float64) / float(count) for count in shape]
    mesh = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    analytic = (1.0 + 0.4 * np.cos(2.0 * np.pi * mesh[:, 0] + 0.3)
                + 0.25 * np.cos(2.0 * np.pi * (mesh[:, 1] + mesh[:, 2]) + 1.1)
                + 0.1 * np.cos(4.0 * np.pi * mesh[:, 0] + 0.7))
    field = np.ascontiguousarray(analytic.reshape(shape), dtype=np.float64)
    coefficients = source_coefficients(field)
    roundtrip = np.asarray(fft_g_to_grid(coefficients, shape), dtype=np.complex128).reshape(shape)
    checks = {"fft_roundtrip_max_rel": float(np.max(np.abs(roundtrip - field))) / float(np.max(np.abs(field)))}
    failures = [] if checks["fft_roundtrip_max_rel"] <= 1e-12 else ["fft_roundtrip"]
    rng = np.random.default_rng(20261221)
    random_field = np.ascontiguousarray(rng.normal(size=shape), dtype=np.float64)
    random_back = np.asarray(fft_g_to_grid(source_coefficients(random_field), shape), dtype=np.complex128).reshape(shape)
    checks["random_real_fft_roundtrip_max_rel"] = float(np.max(np.abs(random_back - random_field))) / float(np.max(np.abs(random_field)))
    if checks["random_real_fft_roundtrip_max_rel"] > 1e-12:
        failures.append("random_fft_roundtrip")
    g_small = build_g_vectors(shape, cell)
    for factor in (2, 3):
        index = build_embedding_index(n, factor)
        target_shape = (int(index["target_n"]),) * 3
        dense, imag_max, _ = dense_real_and_residual(inverse_fft_dense_complex(embed_coefficients(coefficients, index), target_shape))
        target_mesh = np.stack(np.meshgrid(*[np.arange(m, dtype=np.float64) / float(m) for m in target_shape], indexing="ij"), axis=-1).reshape(-1, 3)
        expected = spectral_sum_probe(coefficients, g_small, target_mesh @ cell)[0].real
        node_err = float(np.max(np.abs(dense.reshape(-1) - expected))) / float(np.max(np.abs(expected)))
        checks.update({f"zero_fill{factor}_node_max_rel": node_err, f"zero_fill{factor}_imag_max_abs": float(imag_max),
                       f"zero_fill{factor}_target_shape": list(target_shape),
                       f"zero_fill{factor}_source_nyquist": int(index["source_nyquist"]),
                       f"zero_fill{factor}_target_nyquist": int(index["target_nyquist"])})
        if node_err > 1e-10 or float(imag_max) > 1e-10 or int(index["source_modes_retained"]) != n:
            failures.append(f"zero_fill{factor}_node")
    index = build_embedding_index(n, 2)
    const_dense, const_imag, _ = dense_real_and_residual(inverse_fft_dense_complex(embed_coefficients(source_coefficients(np.full(shape, 1.3)), index), (int(index["target_n"]),) * 3))
    checks["constant_zero_fill_max_abs"] = float(np.max(np.abs(const_dense - 1.3)))
    checks["constant_zero_fill_imag_max_abs"] = float(const_imag)
    if checks["constant_zero_fill_max_abs"] > 1e-12 or float(const_imag) > 1e-12:
        failures.append("constant_zero_fill")
    box_shape = [5, 6, 7]
    geometry = {"origin": np.asarray([0.13, -0.27, 0.51]), "spacing": np.asarray([0.35, 0.33, 0.41]),
                "shape": np.asarray(box_shape, dtype=np.float64), "offsets": np.asarray([0, int(np.prod(box_shape))], dtype=np.int64), "atom_count": 1}
    box_axes = [geometry["origin"][a] + np.arange(box_shape[a], dtype=np.float64) * geometry["spacing"][a] for a in range(3)]
    box_points = np.stack(np.meshgrid(*box_axes, indexing="ij"), axis=-1).reshape(-1, 3)
    ng, scale = 40, 0.9 * np.pi / np.min(geometry["spacing"])
    g_vectors = rng.uniform(-1.0, 1.0, size=(ng, 3)) * scale
    coeff_row = rng.normal(size=(1, ng)) + 1j * rng.normal(size=(1, ng))
    expected_row = spectral_sum_probe(coeff_row, g_vectors, box_points)
    for width in (8, 12):
        resources = prepare_spectral(width, geometry)
        output = spread_spectral(resources, geometry, coeff_row, g_vectors)
        error = float(np.max(np.abs(output - expected_row))) / max(1.0, float(np.max(np.abs(expected_row))))
        checks[f"spectral_w{width}_oracle_max_rel"] = error
        if error > (1e-8 if width == 8 else 1e-12):
            failures.append(f"spectral_w{width}_oracle")
    return {"checks": checks, "failures": failures, "passed": not failures}
