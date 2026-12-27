"""ADR-0085 D5（W5）盒应力测试共享夹具与独立能量 helper（不含断言）。

只承载会话准备、分数声明重放腿、盒 SCF 收敛循环、固定场分项能量与盒应力调用；物理公式全部复用
``adm.session`` / ``adm.scf`` 既有原语（与生产同源），测试本体见 ``test_box_stress*.py``。
"""

from __future__ import annotations

import numpy as np

from adm.scf.ewald import calc_ewald_energy
from adm.scf.hamiltonian import apply_kb_d_blocks
from adm.scf.stress import STRAIN_COMPONENTS, calc_strained_geometry
from adm.scf.stress_analytic import ewald_reference
from adm.session import (
    Session,
    accumulate_rho,
    allocate_stress,
    calc_density_residual_energy,
    calc_energy,
    calc_stress,
    init_box_cache,
    init_gplusk_ekin_kb,
    init_kbproj_vloc_core_tables,
    init_stress_staging,
    init_vloc_lr_g,
    mix_rho,
    set_positions_charges,
    stress_terms,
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
from adm.session._layout import density_g_rows, scatter_rows, wave_rows
from adm.session._staging import calc_vh_vloc_vxc
from box_force_state import (
    CHARGES,
    CUTOFF,
    ETA,
    KWEIGHTS,
    LATTICE,
    NBAND,
    OCC,
    ORDERS,
    POSITIONS,
    RC,
    SHEAR,
    SPECIES,
    SI_UPF,
    alpha_of,
    angular,
    read_upf_si,
)

UPF = read_upf_si()


def cell_of(name: str) -> np.ndarray:
    """测试晶胞：``ortho`` = 8·I，``shear`` = 非正交剪切胞。"""
    if name == "ortho":
        return np.eye(3) * LATTICE
    if name == "shear":
        return SHEAR.copy()
    raise ValueError(name)


def strain_geometry(
    cell: np.ndarray, positions: np.ndarray, component: str, strain: float
) -> tuple[np.ndarray, np.ndarray]:
    """对称应变 ``(component, h)`` → 变形晶胞与原子位置（``calc_strained_geometry`` 唯一实现）。"""
    index = ("xx", "yy", "zz", "yz", "xz", "xy").index(component)
    return calc_strained_geometry(cell, positions, STRAIN_COMPONENTS[index], float(strain))


def strain_deformation(cell0: np.ndarray, cell: np.ndarray) -> np.ndarray:
    """由晶胞恢复对称应变矩阵 ``F = inv(cell0) @ cell``。"""
    return np.linalg.inv(np.asarray(cell0, dtype=np.float64)) @ np.asarray(cell, dtype=np.float64)


def prepare_session(
    upf: dict,
    cell: np.ndarray,
    positions: np.ndarray,
    *,
    refine: int = 1,
    declaration: object = None,
    spherical: bool = True,
    session: Session | None = None,
) -> Session:
    """建立盒会话（缺省 threads；``session`` 给则在其上备料）；``declaration`` 给出即重放腿。"""
    if session is None:
        session = Session(backend="threads")
    ang = angular(upf)
    nmesh = int(np.asarray(upf["mesh"]["r"]).size)
    sides = np.asarray(cell, dtype=np.float64).reshape(3, 3)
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
    kwargs = (
        {
            "spherical_radial_order": int(ORDERS[0]),
            "spherical_angular_order": int(ORDERS[1]),
        }
        if spherical
        else {}
    )
    session.allocate_boxes(
        np.array([RC], dtype=np.float64),
        eta=ETA,
        box_refine_by_species=np.full(1, int(refine), dtype=np.int64),
        box_margin=2.0,
        fractional_geometry=declaration,
        **kwargs,
    )
    seed_guess(session)
    return session


def seed_guess(session: Session) -> None:
    """播最低动能 PW 初猜（与 ``box_force_state.two_atom_setup`` 同口径）。"""
    ng = int(session.wave_count(0))
    picks = np.argsort(np.asarray(session.kinetic(0)), kind="stable")[:NBAND]
    front = np.zeros((NBAND, ng), dtype=np.complex128)
    front[np.arange(NBAND), picks] = 1.0 + 0.0j
    session.push_wfc(0, front)


def finish_session(
    session: Session, upf: dict, positions: np.ndarray, rho0: np.ndarray
) -> np.ndarray:
    """势场 + S2 盒缓存 + vloc_lr 备料 + 播初猜；返回传入密度。"""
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


def build_reference(
    upf: dict,
    cell: np.ndarray,
    positions: np.ndarray,
    *,
    refine: int = 1,
    spherical: bool = True,
) -> tuple[Session, np.ndarray]:
    """参考态完整备料（含初始密度）并返回 ``(session, rho0)`` + 声明存于 ``session``。"""
    session = prepare_session(upf, cell, positions, refine=refine, spherical=spherical)
    npt = int(session.ngrid_x * session.ngrid_y * session.ngrid_z)
    rho0 = np.full(npt, 8.0 / float(session.volume), dtype=np.float64)
    finish_session(session, upf, positions, rho0)
    return session, rho0


def box_declaration(session: Session) -> object:
    return session.boxes_descriptor()["fractional_geometry_declaration"]


def run_scf(
    session: Session,
    upf: dict,
    positions: np.ndarray,
    rho_init: np.ndarray,
    kb_strategy: str,
    *,
    max_iter: int = 80,
    dr2_floor: float = 1e-11,
    denergy_floor: float = 1e-11,
) -> tuple[np.ndarray, float, float, int]:
    """盒 SCF 循环（Pulay 混合）；收敛判据 ``dr2 < dr2_floor`` 且（``dE < denergy_floor``）。"""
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
        energy = float(np.dot(OCC, np.asarray(session.evals(0))[: OCC.size]))
        session.rho_from_wfc(0, None, OCC)
        rho_new = accumulate_rho(session, [OCC], KWEIGHTS)
        dr2 = calc_density_residual_energy(session, rho_new, rho)
        denergy = abs(energy - previous) if previous is not None else float("inf")
        previous = energy
        used = step + 1
        if dr2 < dr2_floor and (
            denergy < denergy_floor or (dr2 < 1e-14 and denergy < 1e-9)
        ):
            break
        rho, history = mix_rho(rho_new, rho, history, "pulay", 0.4, 8)
    return np.asarray(rho_new, dtype=np.float64), float(dr2), float(denergy), int(used)


def sync_fields(
    session: Session, upf: dict, positions: np.ndarray, rho: np.ndarray
) -> np.ndarray:
    """在给定 ``positions``/密度上同步驻留势场与盒表（返回盒总能 dict）。"""
    set_positions_charges(session, positions, CHARGES)
    calc_vh_vloc_vxc(session, rho, [upf], SPECIES, positions)
    session.potential_grid()
    init_box_cache(session, [upf])
    init_vloc_lr_g(session, "mask")
    cell = np.asarray(session.lattice(), dtype=np.float64).reshape(3, 3)
    ewald_energy = calc_ewald_energy(cell, positions, CHARGES, float(session.forces_cutoff_rho_hartree))
    return {"ewald_energy": float(ewald_energy), "cell": cell}


def box_energy_dict(
    session: Session, upf: dict, positions: np.ndarray, rho: np.ndarray, kb_strategy: str
) -> dict:
    """盒总能 dict（``calc_energy(strategy="box")``，含实时 Ewald 能）。"""
    context = sync_fields(session, upf, positions, rho)
    ewald_energy = context["ewald_energy"]
    bands = [int(OCC.size)]
    return calc_energy(
        session, [OCC], KWEIGHTS, ewald_energy, strategy="box", kb_strategy=kb_strategy,
        number_of_bands=bands,
    )


def stress_inputs(
    session: Session, upf: dict, energy: dict | None = None
) -> tuple[dict, dict]:
    """应力 staging + ``energies``/``ewald`` 字典（canonical 保留四项与盒应力共用）。"""
    positions = np.asarray(session.positions(), dtype=np.float64).reshape(-1, 3)
    charges = np.asarray(session.charges(), dtype=np.float64).ravel()
    cell = np.asarray(session.lattice(), dtype=np.float64).reshape(3, 3)
    volume = float(session.volume)
    ewald = ewald_reference(
        cell, positions, charges, float(session.forces_cutoff_rho_hartree), volume
    )
    allocate_stress(session, float(ewald["alpha"]))
    init_stress_staging(session, upf, positions, charges, ewald)
    energies = {}
    if energy is not None:
        energies = {
            "hartree": float(energy["hartree"]),
            "xc": float(energy["xc"]),
            "vloc": float(energy["vloc"]),
        }
    return energies, ewald


def box_stress_parts(
    session: Session, kb_strategy: str, weights: np.ndarray | None = None
) -> dict[str, np.ndarray]:
    """threads 分项调试：返回 ``{sr, kb, lr, total}`` 各 ``(3, 3)``。"""
    kb_spherical, layout = prepare_box_operator(session, 0, kb_strategy)
    band_weights = (
        _band_weights([OCC], KWEIGHTS, _counts_of([OCC], None)) if weights is None else weights
    )
    context = getattr(session, "_impl", session)._open_context()
    code, total, short, kb, long_part = context.box_hamiltonian_stress_parts(
        0, kb_spherical, layout, np.ascontiguousarray(band_weights, dtype=np.float64)
    )
    assert int(code) == 0, code
    names = ("total", "sr", "kb", "lr")
    values = (total, short, kb, long_part)
    result = {}
    for name, value in zip(names, values):
        vec = np.asarray(value, dtype=np.float64).reshape(-1)
        matrix = np.zeros((3, 3))
        for entry, (row, column) in zip(vec, STRAIN_COMPONENTS):
            matrix[row, column] = entry
            matrix[column, row] = entry
        result[name] = matrix
    return result


def fixed_field_energies(
    session: Session, kb_strategy: str, psi: np.ndarray
) -> tuple[float, float, float]:
    """固定 ψ 的三分项能量 ``(E_sr_box, E_kb_box, E_lr)``（与 ``box_force_state`` 同源）。"""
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
    weights = _band_weights([OCC], KWEIGHTS, _counts_of([OCC], None))
    per_band = _kb_integrate(session, psi_kb, counts, f_blocks, w_blocks)
    bra = assemble_bra(descriptor, per_band)
    blocks, offsets = kb_c_block_layout(session)
    d_a = apply_kb_d_blocks(bra, blocks, offsets)
    es_n = np.sum(w_grid[None, :] * v_sr[None, :] * np.abs(psi_boxes) ** 2, axis=1) / volume
    ek_n = np.real(np.sum(bra.conj() * d_a, axis=1)) / volume
    npt = int(np.prod([int(session.ngrid_x), int(session.ngrid_y), int(session.ngrid_z)]))
    rho_g_full = scatter_rows(np.asarray(session.rho_g()), density_g_rows(session), npt)
    vloc_full = scatter_rows(np.asarray(session.vloc_lr_g()), density_g_rows(session), npt)
    e_lr = float(volume * np.real(np.vdot(rho_g_full, vloc_full)))
    return float(np.dot(weights, es_n)), float(np.dot(weights, ek_n)), e_lr


def voigt6(matrix: np.ndarray) -> np.ndarray:
    """``(3, 3)`` → Voigt 6（``xx, yy, zz, yz, xz, xy``，无因子 2）。"""
    return np.array([matrix[row, column] for row, column in STRAIN_COMPONENTS], dtype=np.float64)


def box_stress(
    session: Session, upf: dict, kb_strategy: str, rho: np.ndarray | None = None
) -> np.ndarray:
    """同步驻留势场后一次 box ``calc_stress``（返回 ``(3, 3)``）。"""
    positions = np.asarray(session.positions(), dtype=np.float64).reshape(-1, 3)
    if rho is not None:
        energy = box_energy_dict(session, upf, positions, rho, kb_strategy)
    else:
        cell = np.asarray(session.lattice(), dtype=np.float64).reshape(3, 3)
        ewald_energy = calc_ewald_energy(
            cell, positions, np.asarray(session.charges(), dtype=np.float64).ravel(),
            float(session.forces_cutoff_rho_hartree),
        )
        energy = calc_energy(
            session, [OCC], KWEIGHTS, float(ewald_energy), strategy="box",
            kb_strategy=kb_strategy, number_of_bands=[int(OCC.size)],
        )
    cell = np.asarray(session.lattice(), dtype=np.float64).reshape(3, 3)
    charges = np.asarray(session.charges(), dtype=np.float64).ravel()
    volume = float(session.volume)
    ewald = ewald_reference(
        cell, positions, charges, float(session.forces_cutoff_rho_hartree), volume
    )
    allocate_stress(session, float(ewald["alpha"]))
    init_stress_staging(session, upf, positions, charges, ewald)
    energies = {
        "hartree": float(energy["hartree"]),
        "xc": float(energy["xc"]),
        "vloc": float(energy["vloc"]),
    }
    return np.asarray(
        calc_stress(
            session, [OCC], KWEIGHTS, energies, [angular(upf)], ewald=ewald,
            strategy="box", kb_strategy=kb_strategy,
        ),
        dtype=np.float64,
    )


def box_stress_terms(session: Session, upf: dict, kb_strategy: str):
    """box ``stress_terms``（返回 ``StressAnalytic``）。"""
    positions = np.asarray(session.positions(), dtype=np.float64).reshape(-1, 3)
    cell = np.asarray(session.lattice(), dtype=np.float64).reshape(3, 3)
    charges = np.asarray(session.charges(), dtype=np.float64).ravel()
    volume = float(session.volume)
    ewald = ewald_reference(
        cell, positions, charges, float(session.forces_cutoff_rho_hartree), volume
    )
    allocate_stress(session, float(ewald["alpha"]))
    init_stress_staging(session, upf, positions, charges, ewald)
    energy = calc_energy(
        session, [OCC], KWEIGHTS, calc_ewald_energy(
            cell, positions, charges, float(session.forces_cutoff_rho_hartree)
        ),
        strategy="box", kb_strategy=kb_strategy, number_of_bands=[int(OCC.size)],
    )
    energies = {
        "hartree": float(energy["hartree"]),
        "xc": float(energy["xc"]),
        "vloc": float(energy["vloc"]),
    }
    return stress_terms(
        session, [OCC], KWEIGHTS, energies, [angular(upf)], ewald=ewald,
        strategy="box", kb_strategy=kb_strategy,
    )
