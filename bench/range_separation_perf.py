#!/usr/bin/env python3
"""W6-4 范围分离性能实测脚本（ADR-0085 A3.5.2；墙钟只报告，非 CI 断言）。

测量内容（三轨：threads / gpu / 纯 ``$D`` MPI ranks 1/2）：

- 内置 ``vloc``/``vkb`` 在 ``canonical`` 与 ``box``（``box_uniform`` / ``box_spherical``）策略下的
  ``hpsi``、``calc_energy``、``forces``、``calc_stress`` 单次墙钟（预热 ``--warmup`` 次、计时
  ``--repeat`` 次，报中位数与 min–max / IQR）；
- MPI 通信计量：读 ``OP_BOX_DOMAIN_STATS``（槽 2 全网格集合通信字节、槽 5/6 窄 halo 平面交换字节）；
- GPU 显存观测（cupy 内存池 + ``memGetInfo`` 差值）与 D2H/H2D 字节观测（临时包装
  ``cupy.asnumpy`` / ``ndarray.get`` / ``cupy.asarray``）；
- 随 ``r_c``（默认 2.0 / 2.5 / 3.5）变化的能量偏差（盒 vs canonical）与耗时/通信折中。

用法::

    PYTHONPATH=python python bench/range_separation_perf.py --backend threads --out /tmp/w6_5_perf_threads.json
    PYTHONPATH=python python bench/range_separation_perf.py --backend gpu --out /tmp/w6_5_perf_gpu.json
    PYTHONPATH=python python bench/range_separation_perf.py --backend mpi --ranks 2 --out /tmp/w6_5_perf_mpi2.json

脚本不做任何墙钟大小断言；所有数字原样打印为 JSON（--out）与 markdown 摘要（stdout）。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))

from adm.mcp._values import resolve_array  # noqa: E402
from adm.mcp.server import _SPEC  # noqa: E402

PP_PATH = REPO_ROOT / "tests" / "data" / "Si.pz-n-nc.UPF"
CUTOFF = 8.0
ETA = 15.0
NBAND = 8
LATTICE_ANGSTROM = 5.43
SPHERICAL_ORDERS = (6, 7)
STRATEGIES = ("canonical", "box_uniform", "box_spherical")
DEFAULT_RC = (2.0, 2.5, 3.5)


def call(name: str, **arguments: object) -> dict:
    """直调 ``_SPEC`` 里的公开 ``@wired`` 工具函数（不经 fastmcp 传输层）。"""
    record = _SPEC[name][0](**arguments)
    if "error" in record:
        raise RuntimeError(f"{name} 失败：{record['error']}")
    return record


def field_arg(record: dict, slot: str) -> object:
    """驻留场级 record：小数组内联在 ``data``，超限回 ``handles[slot]``。"""
    if record.get("data") is not None:
        return record["data"]
    return str(record["handles"][slot])


def _geometry() -> tuple[np.ndarray, np.ndarray]:
    from adm.scf.input import prepare_input  # noqa: PLC0415

    half = LATTICE_ANGSTROM / 2.0
    prepared = prepare_input(
        {
            "cell": [[0.0, half, half], [half, 0.0, half], [half, half, 0.0]],
            "atoms": {
                "symbols": ["Si", "Si"],
                "positions": [[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]],
                "fractional": True,
            },
            "kmesh": [1, 1, 1],
            "cutoff": CUTOFF,
            "xc": "lda_pz",
            "pp_path": str(PP_PATH),
        }
    )
    return (
        np.asarray(prepared["cell"], dtype=np.float64),
        np.asarray(prepared["atom_positions"], dtype=np.float64),
    )


def _prepare(
    bridge_session: dict,
    cell: np.ndarray,
    positions: np.ndarray,
    rc: float,
    kb_strategy: str,
) -> dict:
    """顺序 setup 链（内置盒策略入口；纯公开 MCP 工具调用）。"""
    upf = call("read_upf", path=str(PP_PATH))
    upf_ref = str(upf["handles"]["artifact"])
    species = upf["diagnostics"]
    natom = int(positions.shape[0])
    charges = [float(species["z_valence"])] * natom
    angular_species = [int(value) for value in species["angular_momenta"]]
    presence = [0]
    kmesh = call("make_mp_kmesh", cell=cell.tolist(), divisions=[1, 1, 1])
    k_cart = kmesh["data"]["k_cart"]
    kweights = kmesh["data"]["weights"]
    vnn = call(
        "calc_vnn",
        cell=cell.tolist(),
        atom_positions=positions.tolist(),
        charges=charges,
        cutoff_rho_hartree=4.0 * CUTOFF,
    )
    ewald = float(vnn["data"])
    alpha = float(vnn["diagnostics"]["alpha"])
    opened = call("init_session", **bridge_session)
    session_id = str(opened["context"]["session_id"])
    call("setup", session_id=session_id, lattice=cell.ravel().tolist(), cutoff=CUTOFF, k_cart=k_cart)
    call("allocate_eigensolve", session_id=session_id, nband=NBAND, expansion_factor=2)
    call("allocate_kb", session_id=session_id, angular_momenta=angular_species * natom, natom=1)
    call("allocate_rho", session_id=session_id)
    call("allocate_potential", session_id=session_id)
    call(
        "allocate_forces",
        session_id=session_id,
        natom=natom,
        angular_by_species=[angular_species],
        radial_sizes=[int(species["mesh_size"])],
        presence=presence,
        species_index=[0] * natom,
        cutoff_rho_hartree=4.0 * CUTOFF,
    )
    call(
        "set_positions_charges",
        session_id=session_id,
        positions=positions.tolist(),
        charges=charges,
    )
    call("init_pwproj_tables", session_id=session_id, pseudopotential=upf_ref)
    call("allocate_stress", session_id=session_id, alpha=alpha)
    call("init_kbproj_vloc_core_tables", session_id=session_id, pseudopotential=upf_ref)
    call(
        "init_gplusk_ekin_kb",
        session_id=session_id,
        pseudopotential=upf_ref,
        species_index=[0] * natom,
        positions=positions.tolist(),
        k_cart=k_cart,
    )
    atomic = call(
        "init_rho_from_atomic",
        session_id=session_id,
        pseudopotential=upf_ref,
        species_index=[0] * natom,
        positions=positions.tolist(),
    )
    rho_in = str(atomic["handles"]["rho_in"])
    call("init_wfc", session_id=session_id, ik=0, nband=NBAND)
    spherical = kb_strategy == "box_spherical"
    call(
        "allocate_boxes",
        session_id=session_id,
        rc_by_species=[float(rc)],
        eta=ETA,
        spherical_radial_order=SPHERICAL_ORDERS[0] if spherical else None,
        spherical_angular_order=SPHERICAL_ORDERS[1] if spherical else None,
    )
    cache_record = call("init_box_cache", session_id=session_id, pseudopotential=upf_ref)
    call(
        "calc_vh_vloc_vxc",
        session_id=session_id,
        rho_val_grid=rho_in,
        pseudopotential=upf_ref,
        species_index=[0] * natom,
        positions=positions.tolist(),
    )
    call("potential_grid", session_id=session_id)
    call("init_vloc_lr_g", session_id=session_id)
    from adm.session import wave_rows as _wave_rows  # noqa: PLC0415
    from adm.mcp import get_session  # noqa: PLC0415

    session = get_session(session_id)
    shape = (int(session.ngrid_x), int(session.ngrid_y), int(session.ngrid_z))
    ctx = {
        "grid_shape": list(shape),
        "grid_points": int(np.prod(np.asarray(shape))),
        "wave_rows": int(np.asarray(_wave_rows(session, 0)).reshape(-1).size),
        "box_cache": {
            key: cache_record["data"].get(key)
            for key in (
                "vloc_sr_point_count",
                "stencil_entry_count",
                "cache_bytes",
                "box_points_bytes",
                "box_short_gradient_bytes",
                "coupling_cache_bytes",
                "spherical_cache_bytes",
            )
            if key in cache_record["data"]
        },
        "session_id": session_id,
        "upf_ref": upf_ref,
        "cell": cell,
        "positions": positions,
        "charges": charges,
        "angular_species": angular_species,
        "presence": presence,
        "species_index": [0] * natom,
        "kweights": kweights,
        "ewald": ewald,
        "alpha": alpha,
        "natom": natom,
        "rc": float(rc),
        "kb_strategy": kb_strategy,
    }
    return ctx


def _converged_state(ctx: dict, kb_strategy: str, *, eig_strategy: str = "box") -> dict:
    """一次 eigensolve + 占据 + 密度一步 + 势刷新，得到能量/力/应力的公共输入。"""
    sid = ctx["session_id"]
    eig = call(
        "eigensolve",
        session_id=sid,
        ik=0,
        strategy=eig_strategy,
        kb_strategy=kb_strategy,
    )
    evals = field_arg(eig, "evals")
    occ = call(
        "calc_occupation",
        session_id=sid,
        kweights=ctx["kweights"],
        n_electrons=float(sum(ctx["charges"])),
        sigma=0.0,
        evals_by_k=[evals],
    )
    occ_ref = str(occ["handles"]["occupation"])
    accumulated = call(
        "accumulate_rho",
        session_id=sid,
        occupations_by_k=occ_ref,
        kweights=ctx["kweights"],
    )
    rho_out = str(accumulated["handles"]["rho_out"])
    call("push_field", session_id=sid, field="rho_grid", data=rho_out)
    call(
        "calc_vh_vloc_vxc",
        session_id=sid,
        rho_val_grid=rho_out,
        pseudopotential=ctx["upf_ref"],
        species_index=ctx["species_index"],
        positions=ctx["positions"].tolist(),
    )
    call("potential_grid", session_id=sid)
    call("init_vloc_lr_g", session_id=sid)
    ctx["occ_ref"] = occ_ref
    ctx["entropy"] = float(occ["data"]["entropy"])
    ctx["number_of_bands"] = occ["data"]["number_of_bands"]
    return ctx


def _operations(ctx: dict, strategy: str, kb_strategy: str) -> dict:
    """四个被计时操作的 callable（参数齐备；``calc_stress`` 的 ``energies`` 取同口径能量）。"""
    sid = ctx["session_id"]
    kb = kb_strategy if strategy == "box" else "box_uniform"

    def hpsi() -> dict:
        return call("hpsi", session_id=sid, ik=0, strategy=strategy, kb_strategy=kb)

    def energy() -> dict:
        return _energy_record(ctx, strategy, kb)

    def forces() -> dict:
        return call(
            "forces",
            session_id=sid,
            species_index=ctx["species_index"],
            angular_by_species=[ctx["angular_species"]],
            presence=ctx["presence"],
            occupations_by_k=ctx["occ_ref"],
            kweights=ctx["kweights"],
            alpha=ctx["alpha"],
            strategy=strategy,
            kb_strategy=kb,
        )

    energy_data = energy()["data"]

    def stress() -> dict:
        return call(
            "calc_stress",
            session_id=sid,
            occupations=ctx["occ_ref"],
            kweights=ctx["kweights"],
            energies=energy_data,
            angular_by_species=[ctx["angular_species"]],
            pseudopotential=ctx["upf_ref"],
            positions=ctx["positions"].tolist(),
            charges=ctx["charges"],
            cutoff_rho_hartree=4.0 * CUTOFF,
            use_nlcc=False,
            strategy=strategy,
            kb_strategy=kb,
        )

    return {"hpsi": hpsi, "calc_energy": energy, "forces": forces, "calc_stress": stress}


def _run_all(ops: dict) -> dict:
    return {name: fn() for name, fn in ops.items()}


def _energy_record(ctx: dict, strategy: str, kb_strategy: str) -> dict:
    """``calc_energy`` 一次调用（``strategy`` 显式；力/应力计时共用同一口径的输入）。"""
    return call(
        "calc_energy", session_id=ctx["session_id"], occupations_by_k=ctx["occ_ref"],
        kweights=ctx["kweights"], ewald_energy=ctx["ewald"], entropy=ctx["entropy"],
        smearing_sigma=0.0, number_of_bands=ctx["number_of_bands"],
        strategy=strategy, kb_strategy=kb_strategy,
    )


def _canonical_energy(ctx: dict) -> dict:
    """同状态 canonical 能量（与盒能量同一 wfc/rho；偏差 = 纯离散泛函偏差）。"""
    return _strip(_energy_record(ctx, "canonical", "box_uniform"))


def _frozen_state_snapshot(ctx: dict) -> dict[str, tuple[np.ndarray, str]]:
    """冻结 canonical 参考态的 wfc/rho 副本与逐位指纹。"""
    sid = ctx["session_id"]
    snapshot: dict[str, tuple[np.ndarray, str]] = {}
    for field in ("wfc", "rho_grid"):
        kwargs: dict[str, object] = {"session_id": sid, "field": field}
        if field == "wfc":
            kwargs["kpoint"] = 0
        record = call("inspect_field", **kwargs)
        values = np.asarray(resolve_array(field_arg(record, field), sid, from_resident=True)).copy()
        digest = hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest()
        snapshot[field] = (values, digest)
    return snapshot


def _assert_frozen_state(ctx: dict, snapshot: dict[str, tuple[np.ndarray, str]], label: str) -> bool:
    """逐位核验 wfc/rho 未被被测算子改写，避免把态差异混入能量偏差。"""
    sid = ctx["session_id"]
    for field, (expected, digest) in snapshot.items():
        kwargs: dict[str, object] = {"session_id": sid, "field": field}
        if field == "wfc":
            kwargs["kpoint"] = 0
        record = call("inspect_field", **kwargs)
        values = np.asarray(resolve_array(field_arg(record, field), sid, from_resident=True))
        actual = hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest()
        if actual != digest or not np.array_equal(values, expected):
            raise RuntimeError(f"冻结态被 {label} 改写（{field} 逐位指纹不符）")
    return True


def _frozen_canonical_energies(
    ctx: dict, snapshot: dict[str, tuple[np.ndarray, str]]
) -> dict[str, dict[str, float]]:
    """同一冻结 canonical 态下三策略 calc_energy 分项（每一项后立即逐位校验）。"""
    energies: dict[str, dict[str, float]] = {}
    for strategy in STRATEGIES:
        op_strategy = "canonical" if strategy == "canonical" else "box"
        kb = "box_uniform" if strategy == "canonical" else strategy
        energies[strategy] = _strip(_energy_record(ctx, op_strategy, kb))
        _assert_frozen_state(ctx, snapshot, strategy)
    return energies


def _timed(ops: dict, repeat: int) -> tuple[dict, dict[str, list[float]]]:
    """逐操作计时（warmup 由调用方先做），返回中位数 + min/max/q1/q3。"""
    buckets: dict[str, list[float]] = {name: [] for name in ops}
    for _ in range(repeat):
        for name, fn in ops.items():
            start = time.perf_counter()
            fn()
            buckets[name].append(time.perf_counter() - start)
    summary = {}
    for name, values in buckets.items():
        ordered = sorted(values)
        summary[name] = {
            "median_s": statistics.median(ordered),
            "min_s": ordered[0],
            "max_s": ordered[-1],
            "q1_s": ordered[len(ordered) // 4],
            "q3_s": ordered[(3 * len(ordered)) // 4],
            "n": len(ordered),
        }
    return summary, buckets


def _mpi_stats(session_id: str, reset: bool = False) -> list[int]:
    from adm.mcp import get_session  # noqa: PLC0415
    from adm.rpc import ops  # noqa: PLC0415

    impl = getattr(get_session(session_id), "_impl", None)
    status, reply = impl._open(ops.OP_BOX_DOMAIN_STATS, [int(reset)])
    if int(status) != 0:
        raise RuntimeError(f"OP_BOX_DOMAIN_STATS status=0x{int(status):04x}")
    return [int(value) for value in np.asarray(reply[0], dtype=np.int64).reshape(-1)]


class _GpuProbe:
    """GPU 显存与 D2H/H2D 字节观测（临时包装 cupy 传输入口；退出时恢复）。"""

    def __init__(self) -> None:
        import cupy as cp  # noqa: PLC0415

        self.cp = cp
        self.pool = cp.get_default_memory_pool()
        self.d2h: list[int] = []
        self.h2d: list[int] = []
        self._orig_asnumpy = cp.asnumpy
        self._orig_get = cp.ndarray.get
        self._orig_asarray = cp.asarray
        self._in_asnumpy = 0

    @property
    def used_bytes(self) -> int:
        return int(self.pool.used_bytes())

    def device_mem(self) -> dict[str, int]:
        free, total = self.cp.cuda.runtime.memGetInfo()
        return {"free_bytes": int(free), "total_bytes": int(total)}

    def __enter__(self) -> "_GpuProbe":
        cp = self.cp
        orig_asnumpy, orig_get, orig_asarray = self._orig_asnumpy, self._orig_get, self._orig_asarray

        def wrapped_asnumpy(arr, *args, **kwargs):
            self.d2h.append(int(getattr(arr, "nbytes", 0)))
            self._in_asnumpy += 1
            try:
                return orig_asnumpy(arr, *args, **kwargs)
            finally:
                self._in_asnumpy -= 1

        def wrapped_get(arr, *args, **kwargs):
            if self._in_asnumpy == 0:
                self.d2h.append(int(getattr(arr, "nbytes", 0)))
            return orig_get(arr, *args, **kwargs)

        def wrapped_asarray(obj, *args, **kwargs):
            array = orig_asarray(obj, *args, **kwargs)
            if not isinstance(obj, cp.ndarray):
                try:
                    self.h2d.append(int(array.nbytes))
                except Exception:  # noqa: BLE001 - 观测包装不得影响计时路径
                    pass
            return array

        cp.asnumpy = wrapped_asnumpy
        cp.asarray = wrapped_asarray
        try:
            cp.ndarray.get = wrapped_get  # type: ignore[method-assign]
        except (TypeError, AttributeError):
            pass
        return self

    def __exit__(self, *_exc: object) -> None:
        cp = self.cp
        cp.asnumpy = self._orig_asnumpy
        cp.asarray = self._orig_asarray
        try:
            cp.ndarray.get = self._orig_get  # type: ignore[method-assign]
        except (TypeError, AttributeError):
            pass


def _strip(record: dict) -> dict:
    """只保留 JSON 可序列化的小标量摘要（``calc_energy`` 的能量分项在 ``data``）。"""
    energy = record.get("data") or {}
    return {str(key): float(value) for key, value in energy.items()} if isinstance(energy, dict) else {}


def _close(session_id: str) -> None:
    from adm.mcp import default_registry  # noqa: PLC0415

    table = default_registry()
    if session_id in table.session_ids():
        table.close(session_id)


def _measure_backend(args: argparse.Namespace) -> dict:
    cell, positions = _geometry()
    session_options: dict[str, object] = {"backend": args.backend, "n_threads": int(args.threads)}
    if args.backend == "mpi":
        serial = os.environ.get("ADM_SERVER_BIN_SERIAL")
        binary = args.server_binary
        if int(args.ranks) == 1 and serial and Path(serial).exists():
            binary = serial
        session_options = {"backend": "mpi", "n_ranks": int(args.ranks), "server_binary": binary or None}
    result: dict = {
        "backend": args.backend, "ranks": int(args.ranks), "warmup": int(args.warmup),
        "repeat": int(args.repeat), "cutoff": CUTOFF, "eta": ETA, "nband": NBAND,
        "state_mode": "shared_frozen_canonical_state",
        "timing_state_mode": "per_strategy_box_eigensolve_state",
        "frozen_state_checks": {},
        "rc_scan": [],
    }
    if args.backend == "gpu":
        probe = _GpuProbe()
        result["gpu_mem_before"], result["gpu_pool_before"] = probe.device_mem(), probe.used_bytes
    else:
        probe = None
    try:
        for rc in args.rc:
            row: dict = {"rc": float(rc), "strategies": {}}
            # 唯一共享 canonical 参考收敛态：先建好本 r_c 全部盒缓存（含球格点），再冻结 wfc/rho。
            frozen_ctx = _prepare(session_options, cell, positions, rc, "box_spherical")
            try:
                frozen_ctx = _converged_state(frozen_ctx, "box_uniform", eig_strategy="canonical")
                snapshot = _frozen_state_snapshot(frozen_ctx)
                frozen = _frozen_canonical_energies(frozen_ctx, snapshot)
            finally:
                _close(frozen_ctx["session_id"])
            result["frozen_state_checks"][f"rc={float(rc)}"] = True
            for strategy in ("canonical", "box_uniform", "box_spherical"):
                kb_strategy = "box_uniform" if strategy == "canonical" else strategy
                ctx = _prepare(session_options, cell, positions, rc, kb_strategy)
                try:
                    ctx = _converged_state(ctx, kb_strategy)
                    ops = _operations(ctx, "canonical" if strategy == "canonical" else "box", kb_strategy)
                    reference = _run_all(ops)
                    for _ in range(int(args.warmup)):
                        _run_all(ops)
                    if args.backend == "mpi":
                        _mpi_stats(ctx["session_id"], reset=True)
                    summary, _raw = _timed(ops, int(args.repeat))
                    stats_before = (
                        _mpi_stats(ctx["session_id"], reset=False) if args.backend == "mpi" else None
                    )
                    entry: dict = {
                        "grid_shape": ctx["grid_shape"],
                        "grid_points": ctx["grid_points"],
                        "wave_rows": ctx["wave_rows"],
                        "box_cache": ctx["box_cache"],
                        "timings": summary,
                        "energy_scalars": dict(frozen[strategy]),
                        "frozen_state_unchanged": True,
                        "force_max_abs": float(
                            np.max(
                                np.abs(
                                    np.asarray(reference["forces"]["data"]["forces"], dtype=np.float64)
                                )
                            )
                        ),
                    }
                    entry["canonical_energy_same_state"] = dict(frozen["canonical"])
                    if stats_before is not None:
                        entry["mpi_domain_stats"] = stats_before
                    if probe is not None:
                        probe.d2h.clear()
                        probe.h2d.clear()
                        with probe:
                            _run_all(ops)
                        entry["gpu_d2h_bytes"] = {
                            "calls": len(probe.d2h),
                            "max_call": max(probe.d2h) if probe.d2h else 0,
                            "sum": int(sum(probe.d2h)),
                        }
                        entry["gpu_h2d_bytes"] = {
                            "calls": len(probe.h2d),
                            "max_call": max(probe.h2d) if probe.h2d else 0,
                            "sum": int(sum(probe.h2d)),
                        }
                        entry["gpu_pool_used_bytes"] = probe.used_bytes
                    row["strategies"][strategy] = entry
                finally:
                    _close(ctx["session_id"])
            for strategy in ("box_uniform", "box_spherical"):
                base = row["strategies"][strategy]["canonical_energy_same_state"]
                own = row["strategies"][strategy]["energy_scalars"]
                common = sorted(set(base) & set(own))
                row["strategies"][strategy]["energy_diff_vs_canonical"] = {
                    key: float(own[key] - base[key]) for key in common
                }
            result["rc_scan"].append(row)
            print(f"[prof] rc={rc} 完成", flush=True)
    finally:
        if probe is not None:
            result["gpu_mem_after"] = probe.device_mem()
            result["gpu_pool_after"] = probe.used_bytes
    return result


def _markdown(result: dict) -> str:
    lines = [
        f"### backend={result['backend']} ranks={result['ranks']} "
        f"(warmup={result['warmup']}, repeat={result['repeat']})",
        "",
        "| r_c | strategy | hpsi (ms) | calc_energy (ms) | forces (ms) | calc_stress (ms) |",
        "|---|---|---|---|---|---|",
    ]
    for row in result["rc_scan"]:
        for strategy, entry in row["strategies"].items():
            timings = entry["timings"]
            lines.append(
                f"| {row['rc']:.2f} | {strategy} | "
                + " | ".join(
                    f"{1000.0 * timings[name]['median_s']:.3f} "
                    f"[{1000.0 * timings[name]['min_s']:.3f}, {1000.0 * timings[name]['max_s']:.3f}]"
                    for name in ("hpsi", "calc_energy", "forces", "calc_stress")
                )
                + " |"
            )
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="adm 范围分离性能实测（ADR-0085 A3.5.2）")
    parser.add_argument("--backend", choices=("threads", "gpu", "mpi"), default="threads")
    parser.add_argument("--ranks", type=int, default=1)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--server-binary", default=os.environ.get("ADM_SERVER_BIN"))
    parser.add_argument("--rc", type=float, nargs="+", default=list(DEFAULT_RC))
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeat", type=int, default=10)
    parser.add_argument("--out", default="")
    args = parser.parse_args()
    result = _measure_backend(args)
    text = json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    print(_markdown(result))
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
