"""B11 act 级路线基准（会话级口径 ADR-0065 + B7/B10 先例；bench-only，不改生产代码）。

三条路线同场 buffer 同 AO 基对照：

1. ``sphere_interp``：球求积 + 均匀→球 W2 样条插值（A2 现役 ``assemble_potential_blocks``）；
2. ``collocation``：均匀 collocation 最小原型（``b11_prototypes.collocation_potential_blocks``，
   无 mapping，全网格乘积）；
3. ``sphere_domain_split``：球求积 + 域分离最小原型（短程核径向解析上球 + 平滑成分网格插值）。

精度口径：对同场 buffer 的 PW canonical oracle（复用 ``tests/python/test_ao/a3_helpers.py``）
``rel_err = max|Δ|/max|ref|``；纯势块 rel_err 与全 H 稀释 rel_err/本征值误差分列。
硬核分辨代价：真实 ``H.LDA.UPF`` + 平滑合成赝势，网格倍率扫（cutoff 扫 → 网格 size）与
球阶扫；同场对 oracle 为数值门，跨网格以最高分辨参考测分辨率收敛。
环境字段由 ``b11_bench`` 补齐；所有数组由调用方持有并显式传参（无隐式拷贝回路）。
"""

from __future__ import annotations

import hashlib
import importlib.util
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from adm.ao import run_potential_loop
from adm.ao.neighbors import build_neighbor_pairs
from adm.ao.potential import SphericalGridCache, assemble_potential_blocks
from adm.ao.rho import calc_orbital_grid_values
from adm.ao.solve import solve_dense_generalized
from adm.io import read_upf
from tools.benchmark.b11_mapping import timed_call
from tools.benchmark.b11_prototypes import (
    collocation_potential_blocks,
    domain_split_potential_blocks,
    compact_blocks_dense,
    smooth_core_potential,
    upf_core_potential,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
TEST_AO_DIR = REPO_ROOT / "tests" / "python" / "test_ao"
H_UPF_PATH = REPO_ROOT / "tests" / "data" / "H.LDA.UPF"

#: 体系配置：网格倍率扫 cutoffs（Hartree，ecutrho=4× 固定）；固定球阶（高于 A2 规则下限的
#: 保守档，把网格分辨率与求积误差分离）；球阶扫所在 cutoff。
SYSTEM_CONFIG = {
    "smooth": {
        "cutoffs": (6.0, 12.0, 24.0, 54.0),
        "fixed_orders": (104, 101),
        "order_cutoff": 54.0,
    },
    "real_h": {
        "cutoffs": (6.0, 12.0, 24.0, 48.0, 96.0),
        "fixed_orders": (186, 131),
        "order_cutoff": 24.0,
    },
}
ORDER_SWEEP = ((40, 23), (40, 25), (40, 27), (62, 41), (62, 59), (104, 101))
ECUTRHO_FACTOR = 4.0


def load_reference_modules() -> dict:
    """按路径载入 A3 共享夹具（只读复用 PW canonical oracle / 合成赝势 / 高斯 basis）。"""
    if str(TEST_AO_DIR) not in sys.path:
        sys.path.append(str(TEST_AO_DIR))

    def load(name: str, path: Path):
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    return {
        "helpers": load("b11_a3_helpers", TEST_AO_DIR / "a3_helpers.py"),
        "conftest": load("b11_ao_conftest", TEST_AO_DIR / "conftest.py"),
    }


def _relative_error(computed: np.ndarray, reference: np.ndarray) -> float | None:
    if not (np.all(np.isfinite(computed)) and np.all(np.isfinite(reference))):
        return None
    scale = float(np.max(np.abs(reference)))
    if scale <= 0.0:
        return None
    return float(np.max(np.abs(computed - reference))) / scale


def _upf_sha256() -> str:
    return hashlib.sha256(H_UPF_PATH.read_bytes()).hexdigest()


def build_system(
    name: str, references: dict, basis_folder: Path, cell_size: float | None = None
) -> dict:
    """构造体系（basis、赝势、几何、短程核求值器）；``cell_size`` 可覆盖立方胞边长。"""
    helpers = references["helpers"]
    conftest = references["conftest"]
    basis = conftest.gaussian_basis(
        basis_folder / f"{name}-basis.npz", [0], alpha=helpers.ALPHA,
        step=helpers.STEP, rcut=helpers.RCUT,
    )
    cell = (
        np.ascontiguousarray(np.diag([float(cell_size)] * 3))
        if cell_size is not None else helpers.get_cell()
    )
    positions = np.asarray(helpers.POSITIONS, dtype=np.float64)
    if name == "smooth":
        pseudopotential = helpers.smooth_pseudopotential()
        core = smooth_core_potential(
            positions, cell, helpers.SMOOTH_AMPLITUDE, helpers.SMOOTH_WIDTH
        )
    else:
        pseudopotential = read_upf(H_UPF_PATH)
        core = upf_core_potential(
            positions,
            cell,
            np.asarray(pseudopotential["mesh"]["r"], dtype=np.float64),
            np.asarray(pseudopotential["local"], dtype=np.float64),
            float(pseudopotential["header"]["z_valence"]),
        )
    return {
        "name": name,
        "basis": basis,
        "pseudopotential": pseudopotential,
        "cell": cell,
        "positions": positions,
        "core": core,
        "cutoffs": np.full(positions.shape[0], float(helpers.RCUT), dtype=np.float64),
    }


def run_field_scf(system: dict, cutoff: float, orders: tuple[int, int]) -> dict:
    """用 A3 现役 ``run_potential_loop`` 在同一网格上求收敛场 buffer（Hartree）。"""
    positions = system["positions"]
    cell = system["cell"]
    mapping = np.zeros(positions.shape[0], dtype=np.int64)
    start = time.perf_counter()
    result = run_potential_loop(
        [system["basis"]],
        mapping,
        positions,
        cell,
        cutoff,
        system["pseudopotential"],
        2.0,
        lattice=cell,
        n_bands=2,
        smearing_sigma=1e-3,
        method="dense",
        radial_order=int(orders[0]),
        angular_order=int(orders[1]),
        max_iter=50,
        tol_drho=1e-10,
    )
    wall = time.perf_counter() - start
    return {
        "result": result,
        "scf_seconds": float(wall),
        "field": np.ascontiguousarray(np.asarray(result["v_total_grid"], dtype=np.float64)),
        "grid_shape": tuple(int(c) for c in result["grid_shape"]),
        "orders": [int(orders[0]), int(orders[1])],
    }


def _oracle_matrices(system: dict, grid_shape: tuple, field: np.ndarray, references: dict) -> dict:
    helpers = references["helpers"]
    overlap, kinetic, potential = helpers.canonical_ao_matrices(
        system["basis"], system["positions"], system["cell"], grid_shape, field
    )
    oracle = solve_dense_generalized(kinetic + 2.0 * potential, overlap, 2)
    return {
        "overlap": overlap,
        "kinetic": kinetic,
        "potential": potential,
        "eigenvalues_ha": 0.5 * np.asarray(oracle.eigenvalues, dtype=np.float64),
    }


def _route_accuracy(blocks: dict, oracle: dict, system: dict) -> dict:
    mapping = np.zeros(system["positions"].shape[0], dtype=np.int64)
    folded = compact_blocks_dense(blocks, [system["basis"]], mapping, system["cell"])
    potential_ref = oracle["potential"]
    hamiltonian = oracle["kinetic"] + 2.0 * folded
    pair = solve_dense_generalized(hamiltonian, oracle["overlap"], 2)
    eigenvalues_ha = 0.5 * np.asarray(pair.eigenvalues, dtype=np.float64)
    hamiltonian_ref = oracle["kinetic"] + 2.0 * potential_ref
    return {
        "potential_rel_err": _relative_error(folded, potential_ref),
        "full_h_diluted_rel_err": _relative_error(hamiltonian, hamiltonian_ref),
        "eigenvalue_max_abs_ha": float(
            np.max(np.abs(eigenvalues_ha - oracle["eigenvalues_ha"]))
        ),
        "potential_scale_abs_max": float(np.max(np.abs(potential_ref))),
        "folded_potential": folded,
    }


def evaluate_routes(
    system: dict,
    scene: dict,
    references: dict,
    orders: tuple[int, int],
    repeats: int,
    measure_domain: bool,
) -> dict:
    """同场 buffer 下三路线计时 + 精度（act = 单次势矩阵元装配中位）。"""
    positions = system["positions"]
    cell = system["cell"]
    field = scene["field"]
    shape = scene["grid_shape"]
    field_grid = np.ascontiguousarray(field.reshape(shape))
    mapping = np.zeros(positions.shape[0], dtype=np.int64)
    pairs = build_neighbor_pairs(positions, cell, system["cutoffs"])

    sphere_cache = SphericalGridCache()
    start = time.perf_counter()
    sphere_cache.get(positions, cell, system["cutoffs"], int(orders[0]), int(orders[1]))
    sphere_setup_s = time.perf_counter() - start
    start = time.perf_counter()
    orbital_values = calc_orbital_grid_values(
        [system["basis"]], mapping, positions, cell, pairs, shape, cell
    )
    orbital_setup_s = time.perf_counter() - start

    oracle = _oracle_matrices(system, shape, field, references)
    routes: dict[str, object] = {}

    sphere_fn = lambda: assemble_potential_blocks(
        [system["basis"]], mapping, positions, cell, pairs, field_grid, cell,
        sphere_cache, int(orders[0]), int(orders[1]),
    )
    median_ms, min_ms, sphere_blocks = timed_call(sphere_fn, repeats)
    sphere_acc = _route_accuracy(sphere_blocks, oracle, system)
    folded = {"sphere_interp": sphere_acc.pop("folded_potential").tolist()}
    routes["sphere_interp"] = {
        "median_ms": median_ms, "min_ms": min_ms, **sphere_acc,
    }

    coll_fn = lambda: collocation_potential_blocks(
        [system["basis"]], mapping, positions, pairs, field, cell, orbital_values
    )
    median_ms, min_ms, coll_blocks = timed_call(coll_fn, repeats)
    coll_acc = _route_accuracy(coll_blocks, oracle, system)
    folded["collocation"] = coll_acc.pop("folded_potential").tolist()
    routes["collocation"] = {
        "median_ms": median_ms, "min_ms": min_ms, **coll_acc,
    }
    if measure_domain:
        domain_fn = lambda: domain_split_potential_blocks(
            [system["basis"]], mapping, positions, cell, pairs, field_grid, cell,
            system["core"], sphere_cache, int(orders[0]), int(orders[1]),
        )
        median_ms, min_ms, domain_blocks = timed_call(domain_fn, repeats)
        domain_acc = _route_accuracy(domain_blocks, oracle, system)
        folded["sphere_domain_split"] = domain_acc.pop("folded_potential").tolist()
        routes["sphere_domain_split"] = {
            "median_ms": median_ms, "min_ms": min_ms, **domain_acc,
        }
    return {
        "grid_shape": list(shape),
        "npt": int(field.size),
        "orders": [int(orders[0]), int(orders[1])],
        "sphere_table_setup_s": float(sphere_setup_s),
        "orbital_values_setup_s": float(orbital_setup_s),
        "oracle_potential_scale_abs_max": float(np.max(np.abs(oracle["potential"]))),
        "oracle_eigenvalues_ha": [float(v) for v in oracle["eigenvalues_ha"]],
        "routes": routes,
        "folded_potentials": folded,
        "oracle_folded_potential": np.asarray(oracle["potential"]).tolist(),
    }


def run_order_sweep(
    system: dict,
    scene: dict,
    references: dict,
    repeats: int,
    measure_domain: bool,
) -> list[dict]:
    """固定场 buffer 下的球阶扫（球求积路线；collocation 与球阶无关）。"""
    entries = []
    for radial, angular in ORDER_SWEEP:
        entry = evaluate_routes(
            system, scene, references, (radial, angular), repeats, measure_domain
        )
        entries.append(
            {
                "radial_order": int(radial),
                "angular_order": int(angular),
                "routes": {k: v for k, v in entry["routes"].items() if k != "collocation"},
            }
        )
    return entries


def run_routes_bench(config: dict) -> dict:
    """按体系跑网格倍率扫 + 球阶扫；返回 JSON-ready 结果。"""
    references = load_reference_modules()
    repeats = int(config.get("repeats", 5))
    systems = config.get("systems", ["smooth", "real_h"])
    measure_domain = bool(config.get("domain_split", True))
    output: dict[str, object] = {
        "caliber": "act_level_session_caliber_single_potential_block_assembly",
        "ecutrho_factor": ECUTRHO_FACTOR,
        "repeats": repeats,
        "systems": {},
    }
    with tempfile.TemporaryDirectory(prefix="adm-b11-basis-") as directory:
        basis_folder = Path(directory)
        for system_name in systems:
            system = build_system(system_name, references, basis_folder)
            system_entry: dict[str, object] = {
                "positions": system["positions"].tolist(),
                "cell": system["cell"].tolist(),
                "rcut": float(system["cutoffs"][0]),
                "upf_sha256": _upf_sha256() if system_name == "real_h" else None,
                "grid_sweep": {},
                "order_sweep": [],
            }
            finest_potential = None
            grids = []
            for cutoff in SYSTEM_CONFIG[system_name]["cutoffs"]:
                orders = SYSTEM_CONFIG[system_name]["fixed_orders"]
                scene = run_field_scf(system, float(cutoff), orders)
                entry = evaluate_routes(
                    system, scene, references, orders, repeats, measure_domain
                )
                entry["cutoff_hartree"] = float(cutoff)
                entry["scf_seconds"] = scene["scf_seconds"]
                entry["scf_iterations"] = int(scene["result"]["n_iterations"])
                entry["scf_drho"] = float(scene["result"]["drho"])
                entry["scf_total_energy_ha"] = float(scene["result"]["total_energy"])
                system_entry["grid_sweep"][str(cutoff)] = entry
                grids.append((float(cutoff), entry))
                if abs(float(cutoff) - SYSTEM_CONFIG[system_name]["order_cutoff"]) < 1e-12:
                    sweep_scene = {
                        "field": scene["field"],
                        "grid_shape": scene["grid_shape"],
                    }
                    system_entry["order_sweep"] = run_order_sweep(
                        system, sweep_scene, references, repeats, measure_domain
                    )
                finest_potential = entry["oracle_folded_potential"]
            finest = np.asarray(finest_potential, dtype=np.float64)
            finest_npt = int(grids[-1][1]["npt"])
            finest_side = int(grids[-1][1]["grid_shape"][0])
            for _, entry in grids:
                entry["oracle_vs_finest_rel_err"] = _relative_error(
                    np.asarray(entry["oracle_folded_potential"], dtype=np.float64), finest
                )
                entry["grid_side_ratio_to_finest"] = float(
                    entry["grid_shape"][0] / float(finest_side)
                )
                entry["npt_ratio_to_finest"] = float(entry["npt"] / float(finest_npt))
                entry["route_vs_finest_rel_err"] = {
                    name: _relative_error(
                        np.asarray(matrix, dtype=np.float64), finest
                    )
                    for name, matrix in entry["folded_potentials"].items()
                }
            output["systems"][system_name] = system_entry
        output["vacuum_sweep"] = _run_vacuum_sweep(
            references, basis_folder, config, repeats, measure_domain
        )
    return output


def _run_vacuum_sweep(
    references: dict,
    basis_folder: Path,
    config: dict,
    repeats: int,
    measure_domain: bool,
) -> dict:
    """真空占有率扫（smooth 合成体系，cutoff 24 固定，胞边长 14/20/28 Bohr）。"""
    entries: list[dict] = []
    for cell_size in (14.0, 20.0, 28.0):
        system = build_system(
            "smooth", references, basis_folder, cell_size=cell_size
        )
        scene = run_field_scf(system, 24.0, SYSTEM_CONFIG["smooth"]["fixed_orders"])
        entry = evaluate_routes(
            system, scene, references, SYSTEM_CONFIG["smooth"]["fixed_orders"],
            repeats, measure_domain,
        )
        entry.pop("folded_potentials", None)
        entry.pop("oracle_folded_potential", None)
        cell_volume = float(abs(np.linalg.det(system["cell"])))
        sphere_volume = 4.0 / 3.0 * float(np.pi) * float(system["cutoffs"][0]) ** 3
        entry["cell_size_bohr"] = float(cell_size)
        entry["cell_volume_bohr3"] = cell_volume
        entry["sphere_volume_fraction"] = float(
            system["positions"].shape[0] * sphere_volume / cell_volume
        )
        entry["scf_seconds"] = scene["scf_seconds"]
        entries.append(entry)
    return {
        "system": "smooth",
        "cutoff_hartree": 24.0,
        "orders": list(SYSTEM_CONFIG["smooth"]["fixed_orders"]),
        "entries": entries,
    }
