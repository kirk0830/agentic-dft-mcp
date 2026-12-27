"""ADR-0085 D4（W4-2）盒力测试共享夹具与独立能量 helper（不含断言）。

只承载会话准备、盒 SCF 循环、固定场分项能量与盒力调用；物理公式全部复用
``adm.session`` / ``adm.scf`` 既有原语（与生产同源），测试本体见 ``test_box_force*.py``。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from adm.io import read_upf
from adm.scf.ewald import _select_alpha, calc_ewald_energy
from adm.scf.hamiltonian import apply_kb_d_blocks
from adm.session import (
    Session,
    accumulate_rho,
    calc_density_residual_energy,
    calc_energy,
    init_box_cache,
    init_gplusk_ekin_kb,
    init_kbproj_vloc_core_tables,
    init_vloc_lr_g,
    mix_rho,
    set_positions_charges,
)
from adm.session._box_cache import require_box_cache
from adm.session._box_energy import _band_weights, _counts_of
from adm.session._box_hpsi import prepare_box_operator
from adm.session._boxes import require_boxes
from adm.session._boxes.kb_pair import assemble_bra
from adm.session._expression_box import (
    _kb_integrate,
    _kb_spherical_blocks,
    _kb_uniform_blocks,
    _psi_boxes,
    _psi_spherical,
)
from adm.session._kb_blocks import kb_c_block_layout
from adm.session._layout import (
    density_g_rows,
    scatter_rows,
    wave_rows,
)
from adm.session._staging import calc_vh_vloc_vxc

REPO_ROOT = Path(__file__).resolve().parents[2]
SI_UPF = REPO_ROOT / "tests" / "data" / "Si.pz-n-nc.UPF"
LATTICE = 8.0
CUTOFF = 1.0
RC = 2.5
ETA = 15.0
ORDERS = (10, 13)
NBAND = 4
SHEAR = np.array([[8.0, 0.5, 0.0], [0.0, 8.0, 0.0], [0.0, 0.0, 8.0]], dtype=np.float64)
POSITIONS = np.array([[3.2, 3.5, 3.7], [5.0, 4.8, 5.2]], dtype=np.float64)
OCC = np.array([2.0, 2.0, 2.0, 2.0], dtype=np.float64)
KWEIGHTS = np.array([1.0], dtype=np.float64)
CHARGES = np.array([4.0, 4.0], dtype=np.float64)
SPECIES = np.zeros(2, dtype=np.int32)


def angular(upf: dict) -> np.ndarray:
    return np.array(
        [int(beta["angular_momentum"]) for beta in upf["nonlocal"]["beta"]], dtype=np.int32
    )


def alpha_of(session: Session) -> float:
    """Ewald 分裂参数（与能量侧 ``_select_alpha`` 同规则；GPU 轨校验一致）。"""
    charges = np.asarray(session.charges(), dtype=np.float64)
    g_max = np.sqrt(2.0 * float(session.forces_cutoff_rho_hartree))
    return float(_select_alpha(float(np.sum(charges)), g_max))


def two_atom_setup(
    session: Session,
    upf: dict,
    *,
    cell: np.ndarray | None = None,
    positions: np.ndarray = POSITIONS,
    refine: int = 1,
    orders: tuple[int, int] = ORDERS,
    spherical: bool = True,
) -> np.ndarray:
    """两原子 Si 会话准备链（Γ-only），返回初始均匀密度 ``rho0``；播最低动能 PW 初猜。"""
    ang = angular(upf)
    nmesh = int(np.asarray(upf["mesh"]["r"]).size)
    sides = np.eye(3) * LATTICE if cell is None else np.asarray(cell, dtype=np.float64)
    session.setup(sides.ravel(), CUTOFF, np.zeros((1, 3)))
    session.allocate_eigensolve(NBAND, 2)
    session.allocate_kb(ang, 2)
    session.allocate_potential()
    session.allocate_rho()
    session.allocate_forces(
        2, [ang], [nmesh], np.array([0], dtype=np.uint8), SPECIES, 4.0 * CUTOFF
    )
    set_positions_charges(session, positions, CHARGES)
    init_kbproj_vloc_core_tables(session, [upf])
    init_gplusk_ekin_kb(session, [upf], SPECIES, positions, np.zeros((1, 3)))
    kwargs = {}
    if spherical:
        kwargs = {
            "spherical_radial_order": int(orders[0]),
            "spherical_angular_order": int(orders[1]),
        }
    session.allocate_boxes(
        np.array([RC], dtype=np.float64),
        eta=ETA,
        box_refine_by_species=np.full(1, int(refine), dtype=np.int64),
        box_margin=2.0,
        **kwargs,
    )
    npt = int(session.ngrid_x * session.ngrid_y * session.ngrid_z)
    rho0 = np.full(npt, 8.0 / float(session.volume), dtype=np.float64)
    calc_vh_vloc_vxc(session, rho0, [upf], SPECIES, positions)
    session.potential_grid()
    init_box_cache(session, [upf])
    init_vloc_lr_g(session, "mask")
    ng = int(wave_rows(session, 0).size)
    picks = np.argsort(np.asarray(session.kinetic(0)), kind="stable")[:NBAND]
    front = np.zeros((NBAND, ng), dtype=np.complex128)
    front[np.arange(NBAND), picks] = 1.0 + 0.0j
    session.push_wfc(0, front)
    return rho0


def run_scf(
    session: Session,
    upf: dict,
    positions: np.ndarray,
    rho_init: np.ndarray,
    kb_strategy: str,
    *,
    occ: np.ndarray = OCC,
    kweights: np.ndarray = KWEIGHTS,
    max_iter: int = 80,
) -> tuple[np.ndarray, float, float, int]:
    """盒 SCF 循环（Pulay 混合）；收敛判据 ``dr2 < 1e-11`` 且（``dE < 1e-11`` 或 dr2 机器零）。"""
    set_positions_charges(session, positions, CHARGES)
    rho = np.asarray(rho_init, dtype=np.float64).copy()
    history: list = []
    previous: float | None = None
    dr2 = denergy = float("inf")
    rho_new = rho
    used = 0
    for step in range(max_iter):
        calc_vh_vloc_vxc(session, rho, [upf], SPECIES, positions)
        session.potential_grid()
        init_box_cache(session, [upf])
        init_vloc_lr_g(session, "mask")
        status, converged, _nit, _res = session.eigensolve(
            0, NBAND, 1e-9, 300, 2, 12, residual_tolerance=1e-10,
            strategy="box", kb_strategy=kb_strategy,
        )
        assert status.name == "OK" and bool(np.all(converged)), (status, converged)
        energy = float(np.dot(occ, np.asarray(session.evals(0))[: occ.size]))
        session.rho_from_wfc(0, None, occ)
        rho_new = accumulate_rho(session, [occ], kweights)
        dr2 = calc_density_residual_energy(session, rho_new, rho)
        denergy = abs(energy - previous) if previous is not None else float("inf")
        previous = energy
        used = step + 1
        if dr2 < 1e-11 and (denergy < 1e-11 or (dr2 < 1e-14 and denergy < 1e-9)):
            break
        rho, history = mix_rho(rho_new, rho, history, "pulay", 0.4, 8)
    return np.asarray(rho_new, dtype=np.float64), float(dr2), float(denergy), int(used)


def box_scf_energy(
    session: Session,
    upf: dict,
    positions: np.ndarray,
    rho: np.ndarray,
    kb_strategy: str,
    *,
    occ: np.ndarray = OCC,
    kweights: np.ndarray = KWEIGHTS,
    count: int | None = None,
) -> float:
    """在给定 ``positions``/密度上同步驻留势场并返回盒总能（含实时 Ewald 能）。"""
    set_positions_charges(session, positions, CHARGES)
    calc_vh_vloc_vxc(session, rho, [upf], SPECIES, positions)
    session.potential_grid()
    init_box_cache(session, [upf])
    init_vloc_lr_g(session, "mask")
    cell = np.asarray(session.lattice(), dtype=np.float64).reshape(3, 3)
    ewald = calc_ewald_energy(cell, positions, CHARGES, float(session.forces_cutoff_rho_hartree))
    bands = [int(count if count is not None else occ.size)]
    return float(
        calc_energy(
            session, [occ], kweights, ewald, strategy="box", kb_strategy=kb_strategy,
            number_of_bands=bands,
        )["energy"]
    )


def box_force(
    session: Session,
    upf: dict,
    kb_strategy: str,
    alpha: float,
    *,
    occ: np.ndarray = OCC,
    kweights: np.ndarray = KWEIGHTS,
) -> np.ndarray:
    """一次 box 力调用（断言 OK；返回 ``(natom, 3)``）。"""
    status, force = session.forces(
        SPECIES, [angular(upf)], np.array([0], dtype=np.uint8), [occ], kweights, float(alpha),
        strategy="box", kb_strategy=kb_strategy,
    )
    assert status.name == "OK", status
    return np.asarray(force, dtype=np.float64)


def box_force_parts(
    session: Session, upf: dict, kb_strategy: str, alpha: float, *, occ: np.ndarray = OCC
) -> dict[str, np.ndarray]:
    """threads 分项调试：返回 ``{sr, kb, lr, ewald, total}`` 各 ``(natom,3)``。"""
    kb_spherical, layout = prepare_box_operator(session, 0, kb_strategy)
    weights = _band_weights([occ], KWEIGHTS, _counts_of([occ], None))
    context = getattr(session, "_impl", session)._open_context()
    code, total, short, kb, long_part, ewald = context.box_hamiltonian_forces_parts(
        0, kb_spherical, layout, weights, float(alpha)
    )
    assert int(code) == 0, code
    keys = ("total", "sr", "kb", "lr", "ewald")
    values = (total, short, kb, long_part, ewald)
    return {key: np.asarray(value, dtype=np.float64).reshape(-1, 3) for key, value in zip(keys, values)}


def fixed_field_energies(
    session: Session, upf: dict, kb_strategy: str, psi: np.ndarray, occ: np.ndarray,
    *, include_lr: bool = True,
) -> tuple[float, float, float]:
    """固定 ψ 的三分项能量 ``(E_sr_box, E_kb_box, E_lr)``（Python 叶与 resident vloc_lr_g 同源）。"""
    descriptor = require_box_cache(session)
    boxes = require_boxes(session)
    owner = getattr(session, "_impl", session)
    volume = float(session.volume)
    psi = np.ascontiguousarray(psi, dtype=np.complex128)
    if kb_strategy == "box_spherical":
        psi_kb = _psi_spherical(session, owner, 0, psi, descriptor)
        rows, counts, f_blocks, w_blocks = _kb_spherical_blocks(
            session, descriptor, np.asarray(session.box_spherical_weights(), dtype=np.float64)
        )
        del rows
    else:
        psi_kb = _psi_boxes(session, owner, 0, psi, descriptor)
        rows, counts, f_blocks, w_blocks = _kb_uniform_blocks(
            session, descriptor, boxes, np.asarray(session.box_grid_weights(), dtype=np.float64)
        )
        del rows
    psi_boxes = _psi_boxes(session, owner, 0, psi, descriptor)
    v_sr = np.asarray(session.box_short_values(), dtype=np.float64)
    w_grid = np.asarray(session.box_grid_weights(), dtype=np.float64)
    weights = _band_weights([occ], KWEIGHTS, _counts_of([occ], None))
    per_band = _kb_integrate(session, psi_kb, counts, f_blocks, w_blocks)
    bra = assemble_bra(descriptor, per_band)
    blocks, offsets = kb_c_block_layout(session)
    d_a = apply_kb_d_blocks(bra, blocks, offsets)
    es_n = np.sum(w_grid[None, :] * v_sr[None, :] * np.abs(psi_boxes) ** 2, axis=1) / volume
    ek_n = np.real(np.sum(bra.conj() * d_a, axis=1)) / volume
    npt = int(np.prod([int(session.ngrid_x), int(session.ngrid_y), int(session.ngrid_z)]))
    e_lr = float("nan")
    if include_lr:
        rho_g_full = scatter_rows(np.asarray(session.rho_g()), density_g_rows(session), npt)
        vloc_full = scatter_rows(np.asarray(session.vloc_lr_g()), density_g_rows(session), npt)
        e_lr = float(volume * np.real(np.vdot(rho_g_full, vloc_full)))
    return float(np.dot(weights, es_n)), float(np.dot(weights, ek_n)), e_lr


def read_upf_si() -> dict:
    return read_upf(str(SI_UPF))
