"""代表性 SCF 子进程驱动（火焰图采样目标；ADR-0075 D7.1 路径 a）。

**独立子进程、与 MCP 驻留会话解耦**：本模块只作为 ``py-spy record -- ... -m
adm.mcp._profiling.scf_driver`` 的子进程入口被 spawn；它自己开一个 fresh ``threads``
``Session(n_threads=1)`` 跑**真实 SCF 原语链**（代表体系 si-cubic：正交 2 原子 Si 4.5 Å、
Γ-only、8.0 Ha、lda_pz；``tests/data/Si.pz-n-nc.UPF``，不触用户 ``Si.pbe-hgh.UPF``），
**不碰 agent 当前会话**（不读写 default_registry 任何会话态），不照搬进 MCP 会话主环。

复用 B19 ``b19_scf_driver`` 的驱动逻辑（``configure_route`` / 逐轮原语循环）作为唯一实现；
有界：``--max-iter``（步数上限）＋ ``--max-seconds``（墙钟上限，迭代间检查）＋ py-spy
``--duration`` 外限。无计时断言；输出仅供热点汇总，不是测试门。
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from adm.scf.davidson import (
    DEFAULT_ENERGY_TOLERANCE,
    DEFAULT_EXPANSION_FACTOR,
    DEFAULT_MAX_ITERATIONS,
    DEFAULT_RESIDUAL_TOLERANCE,
)
from adm.scf.input import prepare_input
from adm.scf.driver._matrixfree import _eigen_info, _summarize_eigen
from adm.scf.driver._setup import DEFAULT_NBAND_SMEARING_FACTOR
from adm.session import (
    Session,
    _reference,
    accumulate_rho,
    calc_drho,
    calc_energy,
    calc_occupation,
    calc_vh_vloc_vxc,
    check_rho_e_conv,
    init_box_cache,
    mix_rho,
    solve_warm,
)

from .flamegraph import (
    REPRESENTATIVE_SYSTEM,
    ROUTES,
    SCF_MAX_ITER_CAP,
    SCF_MAX_ITER_DEFAULT,
    SCF_MAX_SECONDS_DEFAULT,
)

__all__ = [
    "CUBIC_CELL_ANGSTROM",
    "BOX_ROUTES",
    "N_BAND",
    "configure_route",
    "main",
    "representative_input",
    "representative_pp_path",
    "run",
]

#: 代表体系（与 B19 si-cubic 同口径）：正交 2 原子 Si 4.5 Å、Γ-only、8.0 Ha、lda_pz。
CUBIC_CELL_ANGSTROM = 4.5
CUBIC_POSITIONS_FRACTIONAL = [[0.25, 0.25, 0.25], [0.75, 0.75, 0.75]]
CUBIC_SYMBOLS = ["Si", "Si"]
N_BAND = 4
SPHERICAL_ORDERS = (40, 41)
BOX_ROUTES = ("kb_box_uniform", "kb_box_spherical", "vloc_sr_lr", "full_h_box")
#: 本地基准赝势（不触用户 UPF 文件）；相对仓库根。
PP_RELATIVE = ("tests", "data", "Si.pz-n-nc.UPF")


def representative_pp_path() -> Path:
    """代表体系赝势路径（仓库树 ``tests/data/Si.pz-n-nc.UPF``；缺失即报错不伪造）。"""
    for root in (Path(__file__).resolve().parents[4], Path.cwd()):
        candidate = root.joinpath(*PP_RELATIVE)
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        "representative SCF pseudopotential tests/data/Si.pz-n-nc.UPF not found "
        "(run from the adm repository tree)"
    )


def representative_input() -> dict:
    """代表体系输入 dict（与 B19 si-cubic 同口径；真实 SCF，非合成 microbenchmark）。"""
    return {
        "cell": (np.eye(3) * CUBIC_CELL_ANGSTROM).tolist(),
        "atoms": {
            "symbols": list(CUBIC_SYMBOLS),
            "positions": [list(item) for item in CUBIC_POSITIONS_FRACTIONAL],
            "fractional": True,
        },
        "kmesh": [1, 1, 1],
        "cutoff": 8.0,
        "xc": "lda_pz",
        "pp_path": str(representative_pp_path()),
    }


def _stage_kwargs() -> dict:
    """与 B19 ``stage_kwargs(nband)`` 同口径的备料参数。"""
    return {
        "energy_tolerance": DEFAULT_ENERGY_TOLERANCE,
        "residual_tolerance": DEFAULT_RESIDUAL_TOLERANCE,
        "max_eigen_iterations": DEFAULT_MAX_ITERATIONS,
        "expansion_factor": DEFAULT_EXPANSION_FACTOR,
        "use_nlcc": True,
        "smearing_sigma": 0.0,
        "smearing_method": "fermi-dirac",
        "nband": N_BAND,
        "nband_smearing_factor": DEFAULT_NBAND_SMEARING_FACTOR,
    }


def configure_route(session: Session, staged: dict, route: str) -> bool:
    """在已备料会话上套路线表达式/盒（B19 同逻辑）；返回是否需 init_vloc_lr_g。"""
    if route in ("default", "reciprocal"):
        session.edit_operator_expression("reset")
        if route == "reciprocal":
            session.edit_operator_expression("remove", name="kb")
            session.edit_operator_expression("add", name="kb_recip", kind="kb", strategy="reciprocal")
            session.edit_operator_expression("remove", name="vloc")
            session.edit_operator_expression("add", name="vloc_recip", kind="vloc")
        return False
    if route not in BOX_ROUTES:
        raise ValueError(f"unknown route {route!r}")
    species = staged["species"]
    rc = np.array(
        [max(float(beta["cutoff_radius"]) for beta in pp["nonlocal"]["beta"]) for pp in species],
        dtype=np.float64,
    )
    session.allocate_boxes(rc, eta=15.0, box_refine_by_species=[1])
    session.allocate_boxes(
        rc,
        eta=15.0,
        spherical_radial_order=SPHERICAL_ORDERS[0],
        spherical_angular_order=SPHERICAL_ORDERS[1],
        box_refine_by_species=[1],
    )
    session.init_box_rank_plan()
    init_box_cache(session, species)
    session.edit_operator_expression("reset")
    if route == "kb_box_uniform":
        session.edit_operator_expression("remove", name="kb")
        session.edit_operator_expression("add", name="kb_box", kind="kb", strategy="box_uniform")
        return False
    if route == "kb_box_spherical":
        session.edit_operator_expression("remove", name="kb")
        session.edit_operator_expression("add", name="kb_box", kind="kb", strategy="box_spherical")
        return False
    session.edit_operator_expression("remove", name="vloc")
    session.edit_operator_expression("add", name="vloc_sr", kind="vloc_sr")
    session.edit_operator_expression("add", name="vloc_lr", kind="vloc_lr")
    if route == "full_h_box":
        session.edit_operator_expression("remove", name="kb")
        session.edit_operator_expression("add", name="kb_box", kind="kb", strategy="box_uniform")
    return True


def run(route: str, max_iter: int, max_seconds: float) -> dict:
    """跑一次有界代表性 SCF（逐轮原语循环，B19 agent 形态；去掉力与多体系表）。"""
    config = prepare_input(representative_input())
    session = Session(backend="threads", n_threads=1)
    try:
        staged = _reference._stage(session, config, **_stage_kwargs())
        needs_vloc_lr = configure_route(session, staged, route)
        vloc_lr_ready = False
        rho_grid = np.asarray(staged["rho_grid"], dtype=np.float64)
        history: list = []
        previous_free_energy = None
        converged = False
        terms: dict | None = None
        drho = None
        iterations = 0
        started = time.perf_counter()
        for iteration in range(1, int(max_iter) + 1):
            if time.perf_counter() - started >= float(max_seconds):
                break
            iterations = iteration
            rho_xc_total, exc_grid, _vxc_single = calc_vh_vloc_vxc(
                session,
                rho_grid,
                staged["species"],
                staged["species_index"],
                staged["positions"],
                staged["rho_core_grid"],
                xc=staged["xc"],
            )
            session.potential_grid()
            if needs_vloc_lr and not vloc_lr_ready:
                session.init_vloc_lr_g()
                vloc_lr_ready = True
            evals_all = []
            eigen_infos = []
            for ik in range(int(session.nk)):
                evals, _status, _used_rr, converged, residual_norms, niter = solve_warm(
                    session,
                    ik,
                    nband=staged["nband"],
                    energy_tolerance=staged["energy_tolerance"],
                    max_iterations=staged["max_eigen_iterations"],
                    expansion_factor=staged["expansion_factor"],
                )
                evals_all.append(evals[: staged["nband"]])
                eigen_infos.append(_eigen_info(converged, residual_norms, niter))
            eigen_summary = _summarize_eigen(eigen_infos)
            occupations, number_of_bands, fermi_energy, entropy = calc_occupation(
                session,
                staged["kweights"],
                staged["number_of_electrons"],
                staged["smearing_sigma"],
                evals_all,
                staged["smearing_method"],
            )
            rho_new = accumulate_rho(session, occupations, staged["kweights"])
            terms = calc_energy(
                session,
                occupations,
                staged["kweights"],
                staged["ewald_energy"],
                entropy,
                staged["smearing_sigma"],
                rho_val_grid=rho_grid,
                rho_total_grid=rho_xc_total,
                exc_grid=exc_grid,
                number_of_bands=number_of_bands,
            )
            drho = calc_drho(session, rho_new, rho_grid, staged["number_of_electrons"])
            converged = bool(
                check_rho_e_conv(
                    drho, terms["free_energy"], previous_free_energy, 1e-8, 1e-8
                )
            )
            previous_free_energy = terms["free_energy"]
            if converged:
                break
            rho_grid, history = mix_rho(rho_new, rho_grid, history, "pulay", 0.4, 8)
        return {
            "driver": "adm.mcp._profiling.scf_driver",
            "system": REPRESENTATIVE_SYSTEM,
            "route": route,
            "iterations": iterations,
            "converged": bool(converged),
            "energy": float(terms["energy"]) if terms else None,
            "free_energy": float(terms["free_energy"]) if terms else None,
            "final_drho": float(drho) if drho is not None else None,
            "max_iter": int(max_iter),
            "max_seconds": float(max_seconds),
            "nband": N_BAND,
            "nk": int(session.nk),
            "ng": int(session.wave_count(0)),
            "npt": int(session.ngrid_x) * int(session.ngrid_y) * int(session.ngrid_z),
            "eigen": eigen_summary,
        }
    finally:
        session.close()


def main(argv: list[str] | None = None) -> int:
    """子进程入口：解析有界参数，跑代表性 SCF，打印（并可选落盘）摘要 JSON。"""
    parser = argparse.ArgumentParser(description="adm representative SCF driver (flamegraph target)")
    parser.add_argument("--route", default="default", choices=ROUTES)
    parser.add_argument("--max-iter", type=int, default=SCF_MAX_ITER_DEFAULT)
    parser.add_argument("--max-seconds", type=float, default=SCF_MAX_SECONDS_DEFAULT)
    parser.add_argument("--meta-out", default="")
    args = parser.parse_args(argv)
    max_iter = max(1, min(int(args.max_iter), SCF_MAX_ITER_CAP))
    max_seconds = max(0.1, float(args.max_seconds))
    text = json.dumps(run(args.route, max_iter, max_seconds), indent=1)
    print(text)
    if args.meta_out:
        out_path = Path(args.meta_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
