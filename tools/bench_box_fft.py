#!/usr/bin/env python3
"""硬赝势性能基准：小盒策略（kb ``box_uniform``/``box_spherical`` + ``vloc_sr``/``vloc_lr``）
对倒空间 canonical 路线（wave-21/P1；ADR-0062/0063，A1 教训：计时断言禁入单测）。

本脚本是**手动 slow 基准**（不进 fast 测试门、无计时断言）：写基准脚本 + 跑实测 + 诚实报告。
只消费既有公开原语/表达式面，**不改任何核/策略/reader 实现**；发现的瓶颈只在报告里写。

## 用法（在 abk-py 环境；MPI 轨须先 `module load adm` 以获得 adm-deps 的 mpirun/库）

    python tools/bench_box_fft.py --out ~/scratch/adm-bench-pp/results.json
    python tools/bench_box_fft.py --systems Si,Fe --ecuts 60,100 --tracks threads,mpi \\
        --routes kb_reciprocal,kb_box_uniform,kb_box_spherical --out ...
    python tools/bench_box_fft.py --order-scan --out ~/scratch/adm-bench-pp/scan.json

父进程按 (轨, 线程/rank 档) 逐档 spawn 子进程（每个子进程只读 env 线程配额 = thread_policy 出口：
``OMP_NUM_THREADS``/``OPENBLAS_NUM_THREADS``/``MKL_NUM_THREADS`` 同值），子进程内依次跑全部体系×Ecut
并回传 JSON（stdout 的 ``###BENCH_JSON###`` 标记行之后）。threads 轨 ``Session(n_threads)`` 固定缺省 1
（FFTW planner 线程属独立显式参数，不混入 OMP/thread_policy 档）；MPI 轨统一 parallel server 二进制
（``mpirun -n P``，P=1/2/4 同二进制可比缩放），每 rank 线程固定 1（显式注入 ``Session(env={三键=1})``，
配额 P×1×1 ≤ budget），测得的是**纯盒划分 rank 缩放**。

## 对照口径（与任务卡一致）

- 体系（阶段 A 边界：Γ 点 + 正交胞）：STRINGENT PseudoDojo nc-sr-05 PBE UPF（Si/Fe/Cu/Au）。
  卡面「Si 金刚石 2 原子 / Fe bcc 1 / Cu fcc 1 / Au fcc 1」的**原胞是非正交的**，阶段 A 只收正交胞
  （``_require_stage_a`` 强制），故这里用**正交立方胞 + 卡面原子数**，胞边长按该晶体每原子体积定
  （Si 2 原子、Fe/Cu/Au 1 原子），Si 两原子保持金刚石近邻距离（0 与 a/4）。物理量（rc 取 UPF
  ``cutoff_radius``、z_valence、l 通道、nlcc）全部来自真实 UPF。
- 路线（单次 ``session.hpsi(0, psi, out)``，显式 psi/result 数组，排除 wfc fetch/hpsi_apply 写回）：
  - kb：``kb_reciprocal``（canonical）vs ``kb_box_uniform`` vs ``kb_box_spherical``；
  - vloc：``vloc_reciprocal`` vs ``vloc_sr_lr``（``vloc_sr``+``vloc_lr`` 势组表达式）；
  - full_h 代理（可选整 SCF 每迭代替代）：``full_h_default``（默认 fast-path）vs
    ``full_h_kb_uniform`` / ``full_h_vloc_split`` / ``full_h_box``（全小盒组合）。
- 计量：单次 hpsi act 时间（中位数 × reps≥5，先 1 次 warmup）+ setup 一次性成本（逐阶段）+
  精度（对同路线族倒空间参考的相对差 ``max|Δ|/max|ref|``，与时间并列）。**匹配精度下才谈提速**。
- 球格点阶数：按 `SYSTEM_TABLE[*]["orders"]`（阶数扫描收敛到均匀盒取样混叠地板以下；见
  ``--order-scan`` 输出与报告）。``spherical_radial_order`` 径向点数、``spherical_angular_order``
  Lebedev order。
- 赝势 KNOWN BLOCKER（停报项，禁私改 reader/核）：PseudoDojo/ONCV UPF2 的径向网格 ``r[0]=0`` 会让
  kb 小盒路线在 ``atom_box._species_splines``（``block / nodes`` 0/0）→ 全体 NaN（threads 与 server
  ``box_kernels.cpp`` 同式）。默认**如实跑原数据**（结果记 ``finite=False``）；显式
  ``--radial-node-zero-workaround`` 只在内存里把 r[0]=0 换成 1e-6·r[1] 并线性外推第一点（不改任何仓库
  代码/文件），用于评估路线速度；报告同时给出两者并标明。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from copy import deepcopy
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
PP_DIR_DEFAULT = Path(os.path.expanduser("~/data/adm-bench-pp/nc-sr-05_pbe_stringent_upf"))
OUT_MARKER = "###BENCH_JSON###"
DEFAULT_ECUTS = (60.0, 80.0, 100.0)
DEFAULT_NBAND, DEFAULT_REPS = 4, 5
DEFAULT_OMP, DEFAULT_RANKS = (1, 4, 12), (1, 2, 4)
DEFAULT_SCAN_ORDERS = ((12, 17), (16, 21), (24, 29), (32, 41), (40, 41))
MPI_RANK_ENV = {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}

#: 体系表：a_bohr = 对应晶体常规晶格常数（Bohr）；cell_atoms = 正交立方胞内原子数（= 卡面原子数）；
#: orders = 收敛到的球格点阶数（径向点数, Lebedev order）。
SYSTEM_TABLE = {
    "Si": {"a_bohr": 10.26, "cell_atoms": 2, "orders": (40, 41)},
    "Fe": {"a_bohr": 5.42, "cell_atoms": 1, "orders": (24, 29)},
    "Cu": {"a_bohr": 6.83, "cell_atoms": 1, "orders": (24, 29)},
    "Au": {"a_bohr": 7.72, "cell_atoms": 1, "orders": (24, 29)},
}
DEFAULT_ITEMS = ("kinetic", "vloc", "vh", "vxc", "kb")
_KINETIC, _VLOC, _VH, _VXC = [(name + "_leaf", name, None) for name in ("kinetic", "vloc", "vh", "vxc")]
_KB_RECIP, _KB_UNIF, _KB_SPH = [(("kb_leaf", "kb", strat)) for strat in ("reciprocal", "box_uniform", "box_spherical")]
_VLOC_SR, _VLOC_LR = ("vloc_sr_leaf", "vloc_sr", None), ("vloc_lr_leaf", "vloc_lr", None)
_FULL_HEAD = [_KINETIC, _VLOC, _VH, _VXC]
_FULL_SPLIT_HEAD = [_KINETIC, _VLOC_SR, _VLOC_LR, _VH, _VXC]

#: 路线定义：值 = 表达式项列表（None = reset 默认表达式即 fast-path）。
ROUTE_SPECS = {
    "kb_reciprocal": [_KB_RECIP],
    "kb_box_uniform": [_KB_UNIF],
    "kb_box_spherical": [_KB_SPH],
    "vloc_reciprocal": [_VLOC],
    "vloc_sr_lr": [_VLOC_SR, _VLOC_LR],
    "full_h_default": None,
    "full_h_kb_uniform": [*_FULL_HEAD, _KB_UNIF],
    "full_h_kb_spherical": [*_FULL_HEAD, _KB_SPH],
    "full_h_vloc_split": [*_FULL_SPLIT_HEAD, _KB_RECIP],
    "full_h_box": [*_FULL_SPLIT_HEAD, _KB_UNIF],
}
#: 精度参考路线（同族倒空间 canonical / 默认快路径）。
ROUTE_REFERENCE = {
    "kb_box_uniform": "kb_reciprocal", "kb_box_spherical": "kb_reciprocal",
    "vloc_sr_lr": "vloc_reciprocal", "full_h_kb_uniform": "full_h_default",
    "full_h_kb_spherical": "full_h_default", "full_h_vloc_split": "full_h_default",
    "full_h_box": "full_h_default",
}
DEFAULT_ROUTES = (
    "kb_reciprocal", "kb_box_uniform", "kb_box_spherical", "vloc_reciprocal", "vloc_sr_lr",
    "full_h_default", "full_h_kb_uniform", "full_h_vloc_split", "full_h_box",
)


def system_geometry(element: str) -> tuple[float, np.ndarray]:
    """正交立方胞边长（Bohr）与原子位置（Bohr）：保每原子体积 + 卡面原子数（见模块 docstring）。"""
    a_bohr = float(SYSTEM_TABLE[element]["a_bohr"])
    if element == "Si":
        side = a_bohr / (4.0 ** (1.0 / 3.0))  # 8 原子/常规胞 → 2 原子胞每原子体积
        return side, np.array([[0.0, 0.0, 0.0], [a_bohr / 4.0, a_bohr / 4.0, a_bohr / 4.0]])
    side = a_bohr / (2.0 ** (1.0 / 3.0)) if element == "Fe" else a_bohr / (4.0 ** (1.0 / 3.0))
    return side, np.zeros((1, 3), dtype=np.float64)


def _normalize_radial_zero(upf: dict) -> dict:
    """基准输入归一化（不改文件名/不改仓库代码）：r[0]=0 → r[0]=1e-6·r[1]，r·β 第一点线性外推。"""
    fixed = deepcopy(upf)
    nodes = np.asarray(fixed["mesh"]["r"], dtype=np.float64).copy()
    if float(nodes[0]) != 0.0:
        return fixed
    for beta in fixed["nonlocal"]["beta"]:
        radial = np.asarray(beta["radial"], dtype=np.float64).copy()
        radial[0] = radial[1] * 1e-6
        beta["radial"] = radial
    nodes[0] = nodes[1] * 1e-6
    fixed["mesh"]["r"] = nodes
    return fixed


def load_pseudopotential(element: str, pp_dir: str, workaround: bool) -> dict:
    """读 UPF（+可选径向零节点归一化），返回 {upf, path, sha256, radial_zero_node, note}。"""
    from adm.io import read_upf

    path = Path(pp_dir) / f"{element}.upf"
    raw = read_upf(path)
    zero_node = bool(float(np.asarray(raw["mesh"]["r"], dtype=np.float64)[0]) == 0.0)
    upf, note = raw, ""
    if zero_node and workaround:
        upf = _normalize_radial_zero(raw)
        note = "workaround: r[0]=0 -> 1e-6*r[1] with linear r*beta extrapolation (benchmark input only)"
    elif zero_node:
        note = "raw r[0]=0 mesh: kb box beta spline divides by node r=0 -> NaN"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return {"upf": upf, "path": str(path), "sha256": digest,
            "radial_zero_node": zero_node, "note": note}


def _server_binary(ranks: int) -> str:
    """MPI 轨 server 二进制：P=1/2/4 统一 parallel 构建（缺时退回 serial），保 rank 缩放可比。"""
    parallel = REPO_ROOT / "build-server/server/adm_compute_server"
    serial = REPO_ROOT / "build-server-off/server/adm_compute_server"
    return str(parallel if (parallel.exists() or ranks > 1) else serial)


def _apply_expression(session: object, items: list[tuple[str, str, str | None]] | None) -> None:
    """把会话表达式设成给定项列表（None = reset 回默认 fast-path）。"""
    session.edit_operator_expression("reset")
    if items is None:
        return
    for name, kind, strategy in items:
        session.edit_operator_expression("add", name=name, kind=kind, strategy=strategy)
    for name in DEFAULT_ITEMS:
        session.edit_operator_expression("remove", name=name)


def _timed_act(session: object, psi: np.ndarray, out: np.ndarray, reps: int) -> tuple[np.ndarray, list[float]]:
    """一次 warmup + reps 次 ``session.hpsi(0, psi, out)``；返回结果副本与逐次秒数。"""
    session.hpsi(0, psi, out)
    result = np.array(out, dtype=np.complex128, copy=True)
    samples: list[float] = []
    for _ in range(reps):
        start = time.perf_counter()
        session.hpsi(0, psi, out)
        samples.append(time.perf_counter() - start)
    return result, samples


def _rel_err(computed: np.ndarray, reference: np.ndarray) -> float | None:
    if not (np.all(np.isfinite(computed)) and np.all(np.isfinite(reference))):
        return None
    scale = float(np.max(np.abs(reference)))
    return None if scale <= 0.0 else float(np.max(np.abs(computed - reference))) / scale


def _prepare_session(backend: str, element: str, ecut_ry: float, orders: tuple[int, int],
                     nband: int, spec: dict, pp_dir: str) -> dict:
    """建会话 + 逐阶段计时 setup + 填势 + 随机 ψ（返回会话与上下文；异常由调用方清）。"""
    from adm.session import (
        Session, calc_vh_vloc_vxc, init_gplusk_ekin_kb, init_kbproj_vloc_core_tables,
        init_rho_from_atomic, set_positions_charges,
    )
    from adm.session._layout import density_rows, scatter_rows

    pp = load_pseudopotential(element, pp_dir, bool(spec.get("workaround")))
    upf = pp["upf"]
    side, positions = system_geometry(element)
    natom, cutoff = int(positions.shape[0]), float(ecut_ry) / 2.0
    angular = np.array([int(b["angular_momentum"]) for b in upf["nonlocal"]["beta"]], dtype=np.int32)
    rc = np.array([max(float(b["cutoff_radius"]) for b in upf["nonlocal"]["beta"])], dtype=np.float64)
    mesh_size = int(np.asarray(upf["mesh"]["r"]).size)
    presence = np.array([1 if upf["nlcc"] is not None else 0], dtype=np.uint8)
    species_index = np.zeros(natom, dtype=np.int32)
    z_valence = np.full(natom, float(upf["header"]["z_valence"]), dtype=np.float64)
    timings: dict[str, float] = {}
    spawned = time.perf_counter()
    if backend == "threads":
        session = Session(backend="threads")  # n_threads 缺省 1；线程档只经 thread_policy env 三键
    else:
        ranks = int(spec.get("ranks", 1))
        session = Session(backend="mpi", n_ranks=ranks, n_threads=1, env=dict(MPI_RANK_ENV),
                          server_binary=_server_binary(ranks))
    timings["session_spawn"] = time.perf_counter() - spawned

    def staged(label: str, action) -> None:
        start = time.perf_counter()
        action()
        timings[label] = time.perf_counter() - start

    staged("setup", lambda: session.setup((np.eye(3) * side).ravel(), cutoff, np.zeros((1, 3))))
    staged("allocate", lambda: (
        session.allocate_eigensolve(nband, 2), session.allocate_kb(angular, natom),
        session.allocate_rho(), session.allocate_potential(),
        session.allocate_forces(natom, [angular], [mesh_size], presence, species_index, 4.0 * cutoff),
    ))
    staged("init_kb_pwproj", lambda: init_gplusk_ekin_kb(
        session, [upf], species_index, positions, np.zeros((1, 3))))
    staged("init_tables_rho", lambda: (
        init_kbproj_vloc_core_tables(session, [upf]),
        init_rho_from_atomic(session, [upf], species_index, positions),
    ))
    staged("set_positions_charges", lambda: set_positions_charges(session, positions, z_valence))
    staged("allocate_boxes_uniform", lambda: session.allocate_boxes(rc, eta=15.0))
    staged("allocate_boxes_spherical", lambda: session.allocate_boxes(
        rc, eta=15.0, spherical_radial_order=int(orders[0]), spherical_angular_order=int(orders[1])))

    ngrid = (int(session.ngrid_x), int(session.ngrid_y), int(session.ngrid_z))
    npt = ngrid[0] * ngrid[1] * ngrid[2]
    rows = np.asarray(session.map_wave(0).g_index_glb, dtype=np.int64).reshape(-1)
    ng = int(rows.size)
    rng = np.random.default_rng(20261219)
    psi = rng.normal(size=(nband, ng)) + 1j * rng.normal(size=(nband, ng))
    psi = np.ascontiguousarray(psi / np.linalg.norm(psi, axis=1, keepdims=True), dtype=np.complex128)
    rho_realspace = np.real(scatter_rows(np.asarray(session.rho_grid()), density_rows(session), npt))
    staged("potential_staging", lambda: (
        calc_vh_vloc_vxc(session, rho_realspace, [upf], species_index, positions),
        session.potential_grid(),
    ))
    descriptor = session.boxes_descriptor()
    spherical = descriptor.get("spherical_grid") or {}
    geometry = {
        "cell_side_bohr": side, "natom": natom, "rc_bohr": [float(x) for x in rc],
        "grid_shape": list(ngrid), "npt": npt, "ng": ng, "kb_rank": int(session.kb_rank),
        "npts_box": [int(x) for x in descriptor["npt"]], "npoint_sph": int(spherical.get("npoint", 0)),
        "spherical_npoint_by_species": [int(x) for x in spherical.get("npoint_by_species", [])],
        "upf_path": pp["path"], "upf_sha256": pp["sha256"], "radial_zero_node": pp["radial_zero_node"],
        "radial_zero_workaround": bool(spec.get("workaround")), "pseudopotential_note": pp["note"],
        "psi_shape": [nband, ng],
    }
    return {"session": session, "psi": psi, "out": np.zeros_like(psi), "timings": timings,
            "geometry": geometry, "orders": [int(orders[0]), int(orders[1])]}


def _measure_routes(ctx: dict, route_names: list[str], reps: int) -> dict:
    """逐路线求表达式 act 时间（中位数×reps）+ 相对参考路线的精度。"""
    session, psi, out = ctx["session"], ctx["psi"], ctx["out"]
    results: dict[str, object] = {name: None for name in route_names}
    for name in route_names:
        if name not in ROUTE_SPECS:
            results[name] = {"error": f"unknown route {name!r}"}
            continue
        try:
            _apply_expression(session, ROUTE_SPECS[name])
            values, samples = _timed_act(session, psi, out, reps)
            results[name] = {
                "median_ms": float(np.median(samples) * 1000.0),
                "times_ms": [float(v * 1000.0) for v in samples],
                "finite": bool(np.all(np.isfinite(values))), "values": values,
            }
        except Exception as exc:  # 路线级失败记录而不中断其他路线
            results[name] = {"error": f"{type(exc).__name__}: {exc}"}
    values_by_route = {
        name: entry["values"] for name, entry in results.items()
        if isinstance(entry, dict) and "values" in entry
    }
    for name in route_names:
        entry = results[name]
        if not isinstance(entry, dict) or "values" not in entry:
            continue
        reference_name = ROUTE_REFERENCE.get(name)
        reference = values_by_route.get(reference_name) if reference_name else entry["values"]
        entry["reference"] = reference_name or name
        entry["rel_err"] = None if reference is None else _rel_err(entry["values"], reference)
        entry.pop("values", None)
    session.edit_operator_expression("reset")
    return results


def _run_case(spec: dict, backend: str, element: str, ecut_ry: float) -> dict:
    """一个 (轨, 档) 下的单个体系×Ecut：准备 + 测全部指定路线 + 清理。"""
    orders = tuple(int(v) for v in spec["orders"].get(element, SYSTEM_TABLE[element]["orders"]))
    local = dict(spec, **({"threads": int(spec["level"])} if backend == "threads" else {"ranks": int(spec["level"])}))
    ctx = None
    try:
        ctx = _prepare_session(backend, element, ecut_ry, orders, int(spec["nband"]), local, spec["pp_dir"])
        routes = _measure_routes(ctx, list(spec["routes"]), int(spec["reps"]))
        return {"geometry": ctx["geometry"], "setup_s": {k: float(v) for k, v in ctx["timings"].items()},
                "orders": ctx["orders"], "routes": routes}
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}
    finally:
        if ctx is not None:
            try:
                ctx["session"].close()
            except Exception:
                pass


def _run_order_scan(spec: dict) -> dict:
    """球格点阶数收敛扫描（threads 轨；逐阶数报 kb 三路线相对差与时间）。"""
    output: dict[str, dict[str, list]] = {}
    for element in spec["systems"]:
        output[element] = {}
        for ecut in spec["ecuts"]:
            rows: list[dict] = []
            for pair in spec["scan_orders"]:
                orders = (int(pair[0]), int(pair[1]))
                local = dict(spec, threads=int(spec.get("scan_threads", 1)),
                             workaround=bool(spec.get("workaround")), orders={})
                ctx = None
                try:
                    ctx = _prepare_session("threads", element, ecut, orders, int(spec["nband"]),
                                           local, spec["pp_dir"])
                    routes = _measure_routes(
                        ctx, ["kb_reciprocal", "kb_box_uniform", "kb_box_spherical"],
                        int(spec.get("scan_reps", 1)))
                    rows.append({
                        "orders": [orders[0], orders[1]],
                        "npoint_sph": ctx["geometry"]["npoint_sph"],
                        "npts_box": ctx["geometry"]["npts_box"],
                        "kb_reciprocal_ms": routes["kb_reciprocal"].get("median_ms"),
                        "kb_box_uniform": {k: routes["kb_box_uniform"].get(k) for k in ("median_ms", "rel_err")},
                        "kb_box_spherical": {k: routes["kb_box_spherical"].get(k) for k in ("median_ms", "rel_err")},
                    })
                except Exception as exc:
                    rows.append({"orders": [orders[0], orders[1]], "error": f"{type(exc).__name__}: {exc}"})
                finally:
                    if ctx is not None:
                        try:
                            ctx["session"].close()
                        except Exception:
                            pass
            output[element][str(float(ecut))] = rows
    return output


def _json_default(value: object) -> object:
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"not JSON serializable: {type(value).__name__}")


def _worker_main() -> int:
    """子进程入口：读 stdin 的 spec JSON，回传结果（错误进 JSON 不抛栈）。"""
    spec = json.loads(sys.stdin.read())
    mode = spec.get("mode", "measure")
    try:
        if mode == "order_scan":
            payload: dict[str, object] = {"mode": mode, "results": _run_order_scan(spec)}
        else:
            backend = spec["backend"]
            cases: dict[str, dict[str, dict]] = {
                element: {str(float(ecut)): _run_case(spec, backend, element, float(ecut)) for ecut in spec["ecuts"]}
                for element in spec["systems"]
            }
            payload = {"mode": mode, "backend": backend, "level": spec["level"], "cases": cases}
    except Exception as exc:  # pragma: no cover - 顶层防御
        payload = {"mode": mode, "error": f"{type(exc).__name__}: {exc}"}
    print(OUT_MARKER)
    print(json.dumps(payload, allow_nan=False, default=_json_default))
    return 0


def _spawn_worker(spec: dict, env_overrides: dict[str, str] | None = None) -> dict:
    """spawn 子进程 worker（线程配额经 env 注入）；解析 stdout JSON，失败回错误 dict。"""
    env = dict(os.environ)
    env.update(env_overrides or {})
    try:
        proc = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--worker"], input=json.dumps(spec),
            capture_output=True, text=True, env=env, cwd=str(REPO_ROOT), timeout=7200, check=False)
    except Exception as exc:
        return {"error": f"worker spawn failed: {type(exc).__name__}: {exc}"}
    index = proc.stdout.find(OUT_MARKER)
    if index < 0:
        return {"error": "worker produced no benchmark JSON", "returncode": proc.returncode,
                "stderr_tail": proc.stderr[-2000:]}
    try:
        payload = json.loads(proc.stdout[index + len(OUT_MARKER):].strip())
    except json.JSONDecodeError as exc:
        return {"error": f"worker JSON decode failed: {exc}", "stderr_tail": proc.stderr[-2000:]}
    payload["returncode"] = proc.returncode
    if proc.stderr.strip():
        payload["stderr_tail"] = proc.stderr[-1500:]
    return payload


def _mpi_ready() -> str | None:
    """MPI 轨前置检查：server 二进制 + mpirun；不可用返回原因字符串。"""
    parallel = REPO_ROOT / "build-server/server/adm_compute_server"
    if not parallel.exists():
        return f"缺 server 二进制 {parallel}"
    if shutil.which("mpirun") is None:
        return "PATH 上无 mpirun（先 module load adm）"
    listing = subprocess.run(["ldd", str(parallel)], capture_output=True, text=True, check=False)
    return "server 动态库不可解析（须 module load adm / 依赖环境）" if "not found" in listing.stdout else None


def _environment_info(elements: list[str], pp_dir: str) -> dict:
    """钉死环境的元数据（CPU/负载/uptime/commit/版本/赝势 sha256）。"""
    cpu_model = "unknown"
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.lower().startswith("model name"):
                cpu_model = line.split(":", 1)[1].strip()
                break
        uptime_s = float(Path("/proc/uptime").read_text().split()[0])
    except (OSError, ValueError, IndexError):
        uptime_s = None
    git_head = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
                              capture_output=True, text=True, check=False).stdout.strip()
    branch = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "--abbrev-ref", "HEAD"],
                            capture_output=True, text=True, check=False).stdout.strip()
    pseudopotentials = {}
    for element in elements:
        path = Path(pp_dir) / f"{element}.upf"
        if path.exists():
            pseudopotentials[element] = {
                "path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "size_bytes": path.stat().st_size,
            }
    return {
        "timestamp_local": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "hostname": platform.node(),
        "cpu_model": cpu_model, "cpu_count": os.cpu_count(),
        "loadavg_1_5_15": list(os.getloadavg()) if hasattr(os, "getloadavg") else None,
        "uptime_s": uptime_s, "git_commit": git_head, "git_branch": branch,
        "python": sys.version.split()[0], "numpy": np.__version__, "platform": platform.platform(),
        "pp_dir": str(pp_dir), "pseudopotentials": pseudopotentials,
        "adm_module_loaded": "ADM_DEPS_ROOT" in os.environ,
        "ld_library_path_set": "LD_LIBRARY_PATH" in os.environ,
    }


def _print_summary(results: dict) -> None:
    """把收集结果打成一览（人眼可读；完整数据在 JSON）。"""
    for track in ("threads", "mpi"):
        for level_name, level_data in (results.get(track) or {}).items():
            if not isinstance(level_data, dict) or "error" in level_data:
                error = level_data.get("error") if isinstance(level_data, dict) else level_data
                print(f"== {track} {level_name}: {error}")
                continue
            for element, by_ecut in level_data.get("cases", {}).items():
                for ecut, case in by_ecut.items():
                    if "error" in case:
                        print(f"== {track} {level_name} {element} {ecut}Ry ERROR {case['error']}")
                        continue
                    parts = []
                    for name, entry in case["routes"].items():
                        if "error" in entry:
                            parts.append(f"{name}=ERROR")
                        elif not entry.get("finite", True):
                            parts.append(f"{name}=NaN({entry.get('median_ms', 0.0):.2f}ms)")
                        else:
                            err = entry.get("rel_err")
                            err_text = "ref" if err == 0.0 else (f"{err:.2e}" if err is not None else "?")
                            parts.append(f"{name}={entry['median_ms']:.3f}ms/{err_text}")
                    print(f"-- {track} {level_name} {element} {ecut}Ry ng={case['geometry']['ng']} "
                          f"npt={case['geometry']['npt']} | " + "  ".join(parts))


def _parse_scan_orders(text: str) -> list[list[int]]:
    return [[int(v) for v in item.split(",")] for item in text.split(";") if item.strip()]


def main() -> int:
    parser = argparse.ArgumentParser(description="Small-box FFT vs reciprocal benchmark (wave-21/P1)")
    parser.add_argument("--worker", action="store_true", help="internal worker mode (JSON spec on stdin)")
    parser.add_argument("--systems", default=",".join(SYSTEM_TABLE), help="elements to benchmark")
    parser.add_argument("--ecuts", default=",".join(str(v) for v in DEFAULT_ECUTS), help="Ecut scan (Rydberg)")
    parser.add_argument("--tracks", default="threads,mpi", help="threads,mpi")
    parser.add_argument("--omp", default=",".join(str(v) for v in DEFAULT_OMP), help="threads OMP levels")
    parser.add_argument("--ranks", default=",".join(str(v) for v in DEFAULT_RANKS), help="MPI rank levels")
    parser.add_argument("--nband", type=int, default=DEFAULT_NBAND)
    parser.add_argument("--reps", type=int, default=DEFAULT_REPS)
    parser.add_argument("--routes", default=",".join(DEFAULT_ROUTES))
    parser.add_argument("--pp-dir", default=str(PP_DIR_DEFAULT))
    parser.add_argument("--radial-node-zero-workaround", action="store_true")
    parser.add_argument("--order-scan", action="store_true")
    parser.add_argument("--scan-orders", default=";".join(f"{r},{a}" for r, a in DEFAULT_SCAN_ORDERS))
    parser.add_argument("--out", default="")
    args = parser.parse_args()
    if args.worker:
        return _worker_main()

    split = lambda text: [item.strip() for item in text.split(",") if item.strip()]  # noqa: E731
    systems, tracks, routes = split(args.systems), split(args.tracks), split(args.routes)
    ecuts = [float(item) for item in split(args.ecuts)]
    omp_levels, rank_levels = [int(v) for v in split(args.omp)], [int(v) for v in split(args.ranks)]
    base_spec = {
        "systems": systems, "ecuts": ecuts, "nband": int(args.nband), "reps": int(args.reps),
        "routes": routes, "pp_dir": args.pp_dir, "workaround": bool(args.radial_node_zero_workaround),
        "orders": {},
    }
    results: dict[str, object] = {
        "environment": _environment_info(systems, args.pp_dir),
        "config": {**base_spec, "tracks": tracks, "omp_levels": omp_levels, "rank_levels": rank_levels,
                   "orders": {el: list(SYSTEM_TABLE[el]["orders"]) for el in systems},
                   "threads_session_n_threads": 1, "mpi_rank_threads": 1,
                   "mpi_server_binary": "build-server (parallel, mpirun -n P)"},
        "threads": {}, "mpi": {},
    }
    if args.order_scan:
        scan_spec = {**base_spec, "mode": "order_scan", "scan_orders": _parse_scan_orders(args.scan_orders),
                     "scan_threads": 1, "scan_reps": 1}
        results["order_scan"] = _spawn_worker(scan_spec, {"OMP_NUM_THREADS": "1",
                                                          "OPENBLAS_NUM_THREADS": "1",
                                                          "MKL_NUM_THREADS": "1"})
    if "threads" in tracks:
        for level in omp_levels:
            spec = {**base_spec, "mode": "measure", "backend": "threads", "level": level}
            key = {"OMP_NUM_THREADS": str(level), "OPENBLAS_NUM_THREADS": str(level), "MKL_NUM_THREADS": str(level)}
            results["threads"][f"omp_{level}"] = _spawn_worker(spec, key)
    if "mpi" in tracks:
        reason = _mpi_ready()
        for level in rank_levels:
            if reason is not None:
                results["mpi"][f"ranks_{level}"] = {"error": f"mpi unavailable: {reason}"}
                continue
            spec = {**base_spec, "mode": "measure", "backend": "mpi", "level": level}
            results["mpi"][f"ranks_{level}"] = _spawn_worker(spec, dict(MPI_RANK_ENV, ADM_THREAD_BUDGET="12"))
    _print_summary(results)
    if args.out:
        out_path = Path(args.out).expanduser()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=1, allow_nan=False, default=_json_default))
        print(f"\nJSON written to {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
