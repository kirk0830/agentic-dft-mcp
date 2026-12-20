"""act 双口径并列（wave-23/B10 stretch）：显式 psi/out vs 驻留 wfc/result 槽。

bench-only；复用 ``tools/bench_box_fft.py`` 的会话准备原语（helpers 传入），不改生产代码。
每次 ``session.hpsi(0)``（psi=None, result=None）走驻留 wfc front 与驻留 result 槽；
显式口径为 ``session.hpsi(0, psi, out)``（B7 同口径）。两口径分别报中位/min 与相对参考 rel_err，
并报「显式 vs 驻留」逐元素最大相对差（验证同一数值）。
"""

from __future__ import annotations

import contextlib
import time

import numpy as np


def _rel_err(computed: np.ndarray, reference: np.ndarray):
    if not (np.all(np.isfinite(computed)) and np.all(np.isfinite(reference))):
        return None
    scale = float(np.max(np.abs(reference)))
    return None if scale <= 0.0 else float(np.max(np.abs(computed - reference))) / scale


def _timed(session: object, psi: np.ndarray, out: np.ndarray, reps: int, mode: str):
    """计时并返回结果副本与逐次秒数（warmup 1 + reps）；mode = explicit / resident。"""
    def call() -> None:
        if mode == "resident":
            session.hpsi(0)
        else:
            session.hpsi(0, psi, out)
    call()
    result = (np.array(session.hpsi_apply(0), dtype=np.complex128, copy=True) if mode == "resident"
              else np.array(out, dtype=np.complex128, copy=True))
    samples = []
    for _ in range(reps):
        start = time.perf_counter()
        call()
        samples.append(time.perf_counter() - start)
    return result, samples


def run_act_caliber(spec: dict, helpers: dict) -> dict:
    """对每个体系×Ecut 逐路线并测显式 psi/out 与驻留 wfc/result 两口径。"""
    output: dict[str, object] = {}
    apply_expr = helpers["apply_expression"]
    for element in spec["systems"]:
        output[element] = {}
        for ecut in spec["ecuts"]:
            ecut = float(ecut)
            orders = tuple(int(v) for v in helpers["SYSTEM_TABLE"][element]["orders"])
            local = dict(spec, orders={}, threads=int(spec["level"]), refine=int(spec.get("refine", 1)))
            ctx = None
            try:
                ctx = helpers["prepare_session"]("threads", element, ecut, orders, int(spec["nband"]), local, spec["pp_dir"])
                session, psi, out = ctx["session"], ctx["psi"], ctx["out"]
                routes = list(spec["routes"])
                vals = {"explicit": {}, "resident": {}}
                entries: dict[str, object] = {}
                for name in routes:
                    if name not in helpers["ROUTE_SPECS"]:
                        entries[name] = {"error": f"unknown route {name!r}"}; continue
                    apply_expr(session, helpers["ROUTE_SPECS"][name])
                    with contextlib.suppress(Exception):
                        session.push_wfc(0, psi)
                    res_e, samp_e = _timed(session, psi, out, int(spec["reps"]), "explicit")
                    res_r, samp_r = _timed(session, psi, out, int(spec["reps"]), "resident")
                    vals["explicit"][name] = res_e; vals["resident"][name] = res_r
                    entries[name] = {
                        "explicit": {"median_ms": float(np.median(samp_e) * 1000.0), "min_ms": float(np.min(samp_e) * 1000.0),
                                     "times_ms": [float(v * 1000.0) for v in samp_e], "finite": bool(np.all(np.isfinite(res_e)))},
                        "resident": {"median_ms": float(np.median(samp_r) * 1000.0), "min_ms": float(np.min(samp_r) * 1000.0),
                                     "times_ms": [float(v * 1000.0) for v in samp_r], "finite": bool(np.all(np.isfinite(res_r)))},
                        "caliber_rel_diff": _rel_err(res_r, res_e)}
                for name in routes:
                    entry = entries.get(name)
                    if not isinstance(entry, dict) or "explicit" not in entry:
                        continue
                    ref_name = helpers["ROUTE_REFERENCE"].get(name)
                    for mode in ("explicit", "resident"):
                        ref = vals[mode].get(ref_name) if ref_name else vals[mode].get(name)
                        entry[mode]["reference"] = ref_name or name
                        entry[mode]["rel_err"] = None if ref is None else _rel_err(vals[mode][name], ref)
                session.edit_operator_expression("reset")
                output[element][str(ecut)] = {"orders": list(orders), "geometry": ctx["geometry"],
                                              "setup_s": {k: float(v) for k, v in ctx["timings"].items()},
                                              "routes": entries}
            except Exception as exc:
                output[element][str(ecut)] = {"error": f"{type(exc).__name__}: {exc}"}
            finally:
                if ctx is not None:
                    with contextlib.suppress(Exception):
                        ctx["session"].close()
    return output
