"""多离子步链基准（wave-23/B10）：positions 变/声明不变，量化 C2/H23 setup-once 收益。

bench-only：复用 ``tools/bench_box_fft.py`` 的会话准备/测量原语（由调用方传入 helpers），
不改任何生产代码。两种对照链：
- ``setup_once``：HEAD 离子步增量更新（set_positions_charges + init_gplusk_ekin_kb +
  allocate_boxes + init_box_cache + rho/staging + init_vloc_lr_g）；球表 build/重推/重算应 +0，
  uniform S2 +1。
- ``full_rebuild``：每步在同一会话重放完整 setup 链（含 setup/allocate/init_*/allocate_boxes/
  init_box_cache/…），并清 `_spherical_grid_memo` 模拟 pre-H23 重算；球表/重推/重算应 +1/步。
两链并列：计数（deltas）证 hoist 生效，计时（阶段 + act 中位）证收益。
"""

from __future__ import annotations

import contextlib
import time
from copy import deepcopy

import numpy as np


def _counter_snapshot(session: object, context: object) -> dict:
    """取会话/上下文计数器快照（缺属性记 None，不抛）。"""
    def safe(obj: object, attr: str):
        try:
            value = getattr(obj, attr)
            return value() if callable(value) else value
        except Exception:
            return None
    snap = {"box_table_build_count": safe(session, "box_table_build_count"),
            "box_spline_build_count": safe(session, "box_spline_build_count"),
            "spherical_table_build_count": safe(context, "spherical_table_build_count"),
            "spherical_table_ready": safe(context, "spherical_table_ready"),
            "vloc_lr_g_build_count": safe(session, "vloc_lr_g_build_count")}
    return snap


def _delta(after: dict, before: dict) -> dict:
    return {(k + "_delta"): (None if after.get(k) is None or before.get(k) is None
                             else (after[k] - before[k]) if isinstance(after[k], (int, float)) and not isinstance(after[k], bool)
                             else after[k]) for k in before}


@contextlib.contextmanager
def _spies():
    """临时计数 Python 侧球几何重算与球表重推次数；退出即还原。"""
    from adm.session._boxes import geometry as geom, residency as resid

    counts = {"spherical_geometry_entry_calls": 0, "spherical_grid_memo_misses": 0, "push_spherical_threads_calls": 0}
    orig_build = resid._build_spherical
    orig_push = resid._push_spherical_threads

    def build_spy(*args, **kwargs):
        counts["spherical_geometry_entry_calls"] += 1
        return orig_build(*args, **kwargs)

    def push_spy(*args, **kwargs):
        counts["push_spherical_threads_calls"] += 1
        return orig_push(*args, **kwargs)

    resid._build_spherical = build_spy
    resid._push_spherical_threads = push_spy
    try:
        yield counts
    finally:
        resid._build_spherical = orig_build
        resid._push_spherical_threads = orig_push


def _chain_stages(session: object, helpers: dict, *, upf: dict, rc: np.ndarray, angular: np.ndarray,
                  species_index: np.ndarray, z_valence: np.ndarray, positions: np.ndarray,
                  lengths: np.ndarray, cutoff: float, nband: int, mesh_size: int, presence: np.ndarray,
                  orders: tuple[int, int], refine: int, mode: str) -> dict[str, float]:
    """执行一条离子步 setup 链并逐阶段计时（秒）。"""
    from adm.session import (
        Session, calc_vh_vloc_vxc, init_box_cache, init_gplusk_ekin_kb, init_kbproj_vloc_core_tables,
        init_rho_from_atomic, init_vloc_lr_g, set_positions_charges,
    )
    from adm.session._layout import density_rows, scatter_rows

    timings: dict[str, float] = {}

    def staged(label: str, action) -> None:
        start = time.perf_counter()
        action()
        timings[label] = time.perf_counter() - start

    natom = int(positions.shape[0])
    npt = int(session.ngrid_x) * int(session.ngrid_y) * int(session.ngrid_z)
    if mode == "full_rebuild":
        staged("setup", lambda: session.setup(np.diag(lengths).ravel(), cutoff, np.zeros((1, 3))))
        staged("allocate", lambda: (session.allocate_eigensolve(nband, 2), session.allocate_kb(angular, natom),
            session.allocate_rho(), session.allocate_potential(),
            session.allocate_forces(natom, [angular], [mesh_size], presence, species_index, 4.0 * cutoff)))
        staged("init_kb_pwproj", lambda: init_gplusk_ekin_kb(session, [upf], species_index, positions, np.zeros((1, 3))))
        staged("init_tables_rho", lambda: (init_kbproj_vloc_core_tables(session, [upf]),
                                          init_rho_from_atomic(session, [upf], species_index, positions)))
        staged("set_positions_charges", lambda: set_positions_charges(session, positions, z_valence))
        staged("allocate_boxes_uniform", lambda: session.allocate_boxes(rc, eta=15.0, box_refine_by_species=[refine]))
        staged("allocate_boxes_spherical", lambda: session.allocate_boxes(
            rc, eta=15.0, spherical_radial_order=int(orders[0]), spherical_angular_order=int(orders[1]),
            box_refine_by_species=[refine]))
        staged("init_box_rank_plan", lambda: session.init_box_rank_plan())
        staged("init_box_cache", lambda: init_box_cache(session, [upf]))
    else:
        staged("set_positions_charges", lambda: set_positions_charges(session, positions, z_valence))
        staged("init_gplusk_ekin_kb", lambda: init_gplusk_ekin_kb(session, [upf], species_index, positions, np.zeros((1, 3))))
        staged("allocate_boxes", lambda: session.allocate_boxes(
            rc, eta=15.0, spherical_radial_order=int(orders[0]), spherical_angular_order=int(orders[1]),
            box_refine_by_species=[refine]))
        staged("init_box_cache", lambda: init_box_cache(session, [upf]))
        staged("init_rho_from_atomic", lambda: init_rho_from_atomic(session, [upf], species_index, positions))
    rho_realspace = np.real(scatter_rows(np.asarray(session.rho_grid()), density_rows(session), npt))
    staged("potential_staging", lambda: (
        calc_vh_vloc_vxc(session, rho_realspace, [upf], species_index, positions), session.potential_grid()))
    staged("init_vloc_lr_g", lambda: init_vloc_lr_g(session))
    timings["total"] = sum(timings.values())
    return timings


def _run_chain(ctx: dict, helpers: dict, meta: dict, mode: str, spec: dict) -> dict:
    """在已备会话上跑 N 离子步链（计数 + 阶段/act 计时 + 每步数值 rel_err）。"""
    session = ctx["session"]
    context = getattr(getattr(session, "_impl", None), "_context", None)
    steps = int(spec["n_steps"]); shift = np.asarray(spec["shift"], dtype=np.float64).reshape(3)
    p0 = np.asarray(meta["positions"], dtype=np.float64)
    routes = list(spec["routes"]); reps = int(spec["reps"]); refine = int(spec["refine"])
    records = []
    for step in range(1, steps + 1):
        positions = p0 + float(step) * shift
        if mode == "full_rebuild":
            from adm.session._boxes import geometry as geom
            with contextlib.suppress(Exception):
                geom._spherical_grid_memo.cache_clear()
        with _spies() as spies:
            from adm.session._boxes import geometry as geom
            memo_before = geom._spherical_grid_memo.cache_info().misses if hasattr(geom._spherical_grid_memo, "cache_info") else 0
            before_cnt = _counter_snapshot(session, context)
            before_spy = dict(spies)
            timings = _chain_stages(session, helpers, positions=positions, mode=mode,
                upf=meta["upf"], rc=meta["rc"], angular=meta["angular"], species_index=meta["species_index"],
                z_valence=meta["z_valence"], lengths=meta["lengths"], cutoff=meta["cutoff"],
                nband=int(spec["nband"]), mesh_size=meta["mesh_size"], presence=meta["presence"],
                orders=tuple(ctx["orders"]), refine=refine)
            after_cnt = _counter_snapshot(session, context)
            memo_after = geom._spherical_grid_memo.cache_info().misses if hasattr(geom._spherical_grid_memo, "cache_info") else 0
            spies["spherical_grid_memo_misses"] += memo_after - memo_before
            after_spy = dict(spies)
        deltas = _delta(after_cnt, before_cnt)
        spy_deltas = {k: after_spy[k] - before_spy[k] for k in before_spy}
        act = helpers["measure_routes"](ctx, routes, reps)
        act_view = {}
        for name, entry in act.items():
            if isinstance(entry, dict) and "median_ms" in entry:
                act_view[name] = {"median_ms": entry["median_ms"], "min_ms": entry.get("min_ms"),
                                  "rel_err": entry.get("rel_err"), "reference": entry.get("reference"),
                                  "finite": entry.get("finite")}
            else:
                act_view[name] = entry
        records.append({"step": step, "positions": positions.tolist(), "counters_before": before_cnt,
                        "counters_after": after_cnt, "deltas": deltas, "spy_deltas": spy_deltas,
                        "timings_s": timings, "act": act_view})
    totals = {}
    for key in ("box_table_build_count_delta", "box_spline_build_count_delta",
                "spherical_table_build_count_delta", "vloc_lr_g_build_count_delta"):
        vals = [r["deltas"].get(key) for r in records if r["deltas"].get(key) is not None]
        totals[key] = int(sum(vals)) if vals else None
    for key in ("spherical_geometry_entry_calls", "spherical_grid_memo_misses", "push_spherical_threads_calls"):
        totals[key] = int(sum(r["spy_deltas"].get(key, 0) for r in records))
    stage_means = {}
    labels = sorted({k for r in records for k in r["timings_s"]})
    for label in labels:
        vals = [r["timings_s"][label] for r in records if label in r["timings_s"]]
        stage_means[label] = float(np.mean(vals))
    return {"mode": mode, "steps": records, "totals": totals, "stage_mean_s": stage_means}


def run_ion_chain(spec: dict, helpers: dict) -> dict:
    """入口（worker 内调用）：对每个体系×Ecut 跑 setup_once 与 full_rebuild 两链并返回结果。"""
    from adm.session import init_box_cache  # noqa: F401  (确保导入面与生产一致)
    output: dict[str, object] = {}
    pp_dir = spec["pp_dir"]; workaround = bool(spec.get("workaround"))
    tables = helpers["SYSTEM_TABLE"]
    for element in spec["systems"]:
        output[element] = {}
        for ecut in spec["ecuts"]:
            ecut = float(ecut)
            pp = helpers["load_pseudopotential"](element, pp_dir, workaround)
            upf = pp["upf"]
            side, positions = helpers["system_geometry"](element)
            lengths = np.full(3, float(side), dtype=np.float64)
            cutoff = ecut / 2.0
            angular = np.array([int(b["angular_momentum"]) for b in upf["nonlocal"]["beta"]], dtype=np.int32)
            rc = np.array([max(float(b["cutoff_radius"]) for b in upf["nonlocal"]["beta"])], dtype=np.float64)
            mesh_size = int(np.asarray(upf["mesh"]["r"]).size)
            presence = np.array([1 if upf["nlcc"] is not None else 0], dtype=np.uint8)
            natom = int(positions.shape[0])
            species_index = np.zeros(natom, dtype=np.int32)
            z_valence = np.full(natom, float(upf["header"]["z_valence"]))
            orders = tuple(int(v) for v in tables[element]["orders"])
            meta = {"upf": upf, "rc": rc, "angular": angular, "species_index": species_index,
                    "z_valence": z_valence, "positions": positions, "lengths": lengths, "cutoff": cutoff,
                    "mesh_size": mesh_size, "presence": presence}
            element_block: dict[str, object] = {"pp_sha256": pp["sha256"], "orders": list(orders),
                                                "ecut_ry": ecut, "n_steps": int(spec["n_steps"]),
                                                "shift_bohr_per_step": [float(v) for v in spec["shift"]],
                                                "refine": int(spec["refine"]), "modes": {}}
            for mode in ("setup_once", "full_rebuild"):
                local = dict(spec, orders={}, refine=int(spec["refine"]),
                             threads=int(spec["level"]) if spec.get("backend", "threads") == "threads" else 1)
                ctx = None
                try:
                    ctx = helpers["prepare_session"]("threads", element, ecut, orders, int(spec["nband"]), local, pp_dir)
                    element_block["geometry"] = ctx["geometry"]
                    element_block["initial_setup_s"] = {k: float(v) for k, v in ctx["timings"].items()}
                    element_block["modes"][mode] = _run_chain(ctx, helpers, meta, mode, spec)
                except Exception as exc:
                    element_block["modes"][mode] = {"error": f"{type(exc).__name__}: {exc}"}
                finally:
                    if ctx is not None:
                        with contextlib.suppress(Exception):
                            ctx["session"].close()
            output[element][str(ecut)] = element_block
    return output
