"""W6-1（ADR-0085 增补 A5 / A5.1）``nspin=2`` 盒 E/F/S 测试共享夹具。

只承载会话准备、按通道盒 SCF 循环、盒能量/力/应力调用与应变几何；物理公式全部复用
``adm.session`` / ``adm.scf`` 既有原语（与生产同源）。测试本体见 ``test_box_spin*.py``。

自旋态口径（固定占据的严格不动点）：两通道各自解盒 Davidson 本征态（同一 ``H_box`` 的
``V_xc^σ`` 不同），占据固定在 :data:`OCC_NESTED`（通道 0 四带满占、通道 1 五带不同占据，
总电子数 8 与中性胞一致）；密度按 ``[ispin][ik]`` 累加后总密度/磁化两路 Pulay 混合。
"""

from __future__ import annotations

import numpy as np

from adm.scf.ewald import calc_ewald_energy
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
from adm.session._staging import calc_vh_vloc_vxc, fill_forces_staging
from box_force_state import (
    CHARGES,
    CUTOFF,
    ETA,
    KWEIGHTS,
    LATTICE,
    ORDERS,
    POSITIONS,
    RC,
    SHEAR,
    SPECIES,
    angular,
)

#: 每通道求解带数（驻留容量 = 2 × 该值，容纳两通道拼接带宽）。
NB_CH = 5
CAPACITY = 2 * NB_CH
#: 两通道固定占据：通道 0 前 4 带满占（第 5 带 0），通道 1 五带不同分数占据（Σ=4，总 8 e）。
OCC0 = np.array([1.0, 1.0, 1.0, 1.0, 0.0], dtype=np.float64)
OCC1 = np.full(5, 0.8, dtype=np.float64)
OCC_NESTED = [[OCC0], [OCC1]]
#: 平坦拼接占据（``forces`` 口径：通道 0 的 4 个占据带 + 通道 1 的 5 个占据带）。
OCC_FLAT = np.array([1.0, 1.0, 1.0, 1.0, 0.8, 0.8, 0.8, 0.8, 0.8], dtype=np.float64)


def cell_of(name: str) -> np.ndarray:
    if name == "ortho":
        return np.eye(3) * LATTICE
    if name == "shear":
        return SHEAR.copy()
    raise ValueError(name)


def spin_session(
    upf: dict,
    cell: np.ndarray | None = None,
    *,
    positions: np.ndarray = POSITIONS,
    spherical: bool = True,
    declaration: object = None,
    refine: int = 1,
    session: Session | None = None,
    backend: str = "threads",
) -> Session:
    """``nspin=2`` 盒会话（SCF 容量 ``NB_CH``，两通道各解 ``NB_CH`` 带；播初猜）。

    ``session`` 给出即在其上备料（MPI / GPU 轨）；``backend`` 只在新建会话时用。
    """
    ang = angular(upf)
    nmesh = int(np.asarray(upf["mesh"]["r"]).size)
    sides = np.eye(3) * LATTICE if cell is None else np.asarray(cell, dtype=np.float64)
    if session is None:
        session = Session(backend=backend)
    session.setup(np.asarray(sides, dtype=np.float64).reshape(3, 3).ravel(), CUTOFF, np.zeros((1, 3)))
    session.allocate_eigensolve(NB_CH, 2)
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
        {"spherical_radial_order": int(ORDERS[0]), "spherical_angular_order": int(ORDERS[1])}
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
    track = str(getattr(getattr(session, "_impl", session), "backend", ""))
    if track == "mpi" and callable(getattr(session, "init_box_rank_plan", None)):
        session.init_box_rank_plan()
    seed_spin_wfc(session)
    return session


def expand_for_outputs(
    session: Session, upf: dict, positions: np.ndarray, rho_spin: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """扩容驻留 eigensolve/KB 容量到 ``CAPACITY``（两通道拼接带需要 ``n0+n1`` 行）并重同步场。

    镜像 canonical ``_reference_spin._push_concatenated_bands``：``allocate_eigensolve`` 换掉
    ``nband``，而 KB 投影 scratch 在 ``allocate_forces`` 时按当时 ``nband`` 定长，故须重调
    ``allocate_forces`` + ``fill_forces_staging``（位置 / UPF 表按同一份事实重填，值不变）；
    重填后驻留势场 / S2 盒缓存 / ``vloc_lr_g`` 写点代际须重同步（同 :func:`sync_spin_fields`）。
    返回 ``calc_vh_vloc_vxc`` 的三张显式网格。
    """
    ang = angular(upf)
    nmesh = int(np.asarray(upf["mesh"]["r"]).size)
    session.allocate_eigensolve(CAPACITY, 2)
    session.allocate_forces(
        2, [ang], [nmesh], np.array([0], dtype=np.uint8), SPECIES, 4.0 * CUTOFF
    )
    fill_forces_staging(session, [upf], SPECIES, positions)
    return sync_spin_fields(session, upf, positions, rho_spin)


def seed_spin_wfc(session: Session) -> np.ndarray:
    """播两通道初猜：每行点一个最低动能 PW（行互异，供逐通道 Davidson 起步）。"""
    ng = int(session.wave_count(0))
    rows = int(session.nband)
    picks = np.argsort(np.asarray(session.kinetic(0)), kind="stable")[:rows]
    front = np.zeros((rows, ng), dtype=np.complex128)
    front[np.arange(rows), picks] = 1.0 + 0.0j
    session.push_wfc(0, front)
    return front


def initial_density(session: Session, *, polarized: bool = True) -> np.ndarray:
    """初始价密度 ``(npt, 2)``：总密度均匀 8 e，磁化取 0.05 e / Ω（破对称用；退化对照取 0）。"""
    npt = int(session.ngrid_x * session.ngrid_y * session.ngrid_z)
    total = np.full(npt, 8.0 / float(session.volume), dtype=np.float64)
    moment = np.full(npt, 0.0 if not polarized else 0.05 / float(session.volume))
    return np.stack([0.5 * (total + moment), 0.5 * (total - moment)], axis=-1)


def solve_channels(
    session: Session,
    upf: dict,
    positions: np.ndarray,
    rho_spin: np.ndarray,
    kb_strategy: str,
    *,
    nband_ch: int = NB_CH,
) -> tuple[list, list, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """逐通道盒 Davidson（``H_box`` 的 ``V_xc^σ`` 不同）：返回 ``(wfc[ispin][ik], evals[ispin][ik], grids)``。"""
    wfc_all: list = []
    evals_all: list = []
    grids = None
    for ispin in range(2):
        grids = calc_vh_vloc_vxc(
            session, rho_spin, [upf], SPECIES, positions, spin_index=ispin
        )
        session.potential_grid()
        init_box_cache(session, [upf])
        init_vloc_lr_g(session, "mask")
        for _attempt in range(3):
            status, converged, _nit, _res = session.eigensolve(
                0, nband_ch, 1e-10, 400, 2, 2 * nband_ch + 2,
                residual_tolerance=1e-11, strategy="box", kb_strategy=kb_strategy,
            )
            if status.name == "OK" and bool(np.all(converged)):
                break
            # 既有 Davidson 在"初猜已是精确本征矢"（暖启动恰好不动）时会 RANK_DEFICIENT：
            # 重播初猜再解（测试夹具行为，不改 canonical 求解器）。
            seed_spin_wfc(session)
        assert status.name == "OK" and bool(np.all(converged)), (status, converged)
        wfc_all.append([np.ascontiguousarray(np.array(session.wfc(0))[:nband_ch])])
        evals_all.append([np.array(session.evals(0))[:nband_ch]])
    return wfc_all, evals_all, grids


def sync_spin_fields(
    session: Session, upf: dict, positions: np.ndarray, rho_spin: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """同步势场与盒表到 ``rho_spin``/``positions``（返回 ``calc_vh_vloc_vxc`` 三网格）。"""
    rho_xc, exc, vxc = calc_vh_vloc_vxc(
        session, rho_spin, [upf], SPECIES, positions, spin_index=1
    )
    session.potential_grid()
    init_box_cache(session, [upf])
    init_vloc_lr_g(session, "mask")
    return rho_xc, exc, vxc


def spin_energy(
    session: Session,
    upf: dict,
    positions: np.ndarray,
    rho_spin: np.ndarray,
    evals_all: list,
    wfc_all: list,
    kb_strategy: str,
    *,
    occ_nested=OCC_NESTED,
) -> dict:
    """同步驻留势场后一次盒总能 dict（含实时 Ewald 能）。"""
    rho_xc, exc, vxc = sync_spin_fields(session, upf, positions, rho_spin)
    cell = np.asarray(session.lattice(), dtype=np.float64).reshape(3, 3)
    ewald_energy = calc_ewald_energy(
        cell, positions, CHARGES, float(session.forces_cutoff_rho_hartree)
    )
    return calc_energy(
        session, occ_nested, KWEIGHTS, float(ewald_energy), nspin=2, strategy="box",
        kb_strategy=kb_strategy, rho_val_grid=rho_spin, rho_total_grid=rho_xc,
        exc_grid=exc, vxc_grid=vxc, evals_by_channel=evals_all, wfc_by_channel=wfc_all,
    )


def spin_run_scf(
    session: Session,
    upf: dict,
    positions: np.ndarray,
    rho_init: np.ndarray,
    kb_strategy: str,
    *,
    occ_nested=OCC_NESTED,
    max_iter: int = 80,
    dr2_floor: float = 1e-11,
    with_energy: bool = True,
) -> dict:
    """按通道盒 SCF（总密度 / 磁化两路 Pulay 混合，收敛判据 ``dr2 < dr2_floor``）。

    收敛窗口（``dr2 < 1e-4``）内每代记一次盒总能：``denergy`` = 末两代能量差（电子收敛误差
    实测入账）。返回时驻留势场 / 盒表停在末代输出密度与 ``positions``。``with_energy=False``
    时不算能量（MPI 轨 SCF 期驻留容量仅单通道 ``NB_CH``，能量要在扩容到拼接容量后再算）。
    """
    set_positions_charges(session, positions, CHARGES)
    rho = np.asarray(rho_init, dtype=np.float64).copy()
    history: list = []
    history_m: list = []
    dr2 = float("inf")
    rho_new = rho
    energy: dict = {}
    seen: list[float] = []
    used = 0
    for step in range(max_iter):
        wfc_all, evals_all, _grids = solve_channels(
            session, upf, positions, rho, kb_strategy
        )
        rho_new = accumulate_rho(session, occ_nested, KWEIGHTS, wfc_by_channel=wfc_all)
        dr2 = calc_density_residual_energy(session, rho_new, rho)
        used = step + 1
        if with_energy and dr2 < 1e-4:
            energy = spin_energy(
                session, upf, positions, rho_new, evals_all, wfc_all, kb_strategy,
                occ_nested=occ_nested,
            )
            seen.append(float(energy["energy"]))
        if dr2 < dr2_floor:
            break
        total_next, history = mix_rho(
            rho_new.sum(axis=-1), rho.sum(axis=-1), history, "pulay", 0.4, 8
        )
        moment_new = rho_new[:, 0] - rho_new[:, 1]
        moment = rho[:, 0] - rho[:, 1]
        moment_next, history_m = mix_rho(
            moment_new, moment, history_m, "pulay", 0.4, 8
        )
        rho = np.stack(
            [0.5 * (total_next + moment_next), 0.5 * (total_next - moment_next)], axis=-1
        )
    if with_energy and not energy:
        energy = spin_energy(
            session, upf, positions, rho_new, evals_all, wfc_all, kb_strategy,
            occ_nested=occ_nested,
        )
        seen.append(float(energy["energy"]))
    denergy = float("nan") if len(seen) < 2 else abs(seen[-1] - seen[-2])
    return {
        "rho": rho_new,
        "wfc": wfc_all,
        "evals": evals_all,
        "energy": energy,
        "dr2": float(dr2),
        "denergy": denergy,
        "iters": int(used),
    }


def channel_rows_for_force(wfc_all: list) -> list:
    """盒力 ``wfc_by_channel`` 契约：第 σ 项是通道 σ 占据带行块 ``(n_occ_σ, ng)``。"""
    return [
        np.ascontiguousarray(wfc_all[0][0][: int(np.count_nonzero(OCC0))]),
        np.ascontiguousarray(wfc_all[1][0][: int(np.count_nonzero(OCC1))]),
    ]


def spin_force(
    session: Session,
    upf: dict,
    kb_strategy: str,
    alpha: float,
    *,
    wfc_by_channel: object = None,
    occ_flat: np.ndarray = OCC_FLAT,
) -> np.ndarray:
    """一次 ``nspin=2`` 盒力调用（断言 OK；返回 ``(natom, 3)``）。"""
    status, force = session.forces(
        SPECIES, [angular(upf)], np.array([0], dtype=np.uint8), [occ_flat], KWEIGHTS, float(alpha),
        strategy="box", kb_strategy=kb_strategy, wfc_by_channel=wfc_by_channel,
    )
    assert status.name == "OK", status
    return np.asarray(force, dtype=np.float64)


def spin_stress_state(
    rho_spin: np.ndarray, vxc: np.ndarray, wfc_all: list
) -> dict:
    """``nspin=2`` 应力取数面（与 canonical ``stress_fields`` 同形；LDA 不需 GGA 通量入参）。"""
    return {
        "nspin": 2,
        "xc": "lda_pz",
        "rho_spin_grid": np.asarray(rho_spin, dtype=np.float64),
        "vxc_spin": np.asarray(vxc, dtype=np.float64),
        "wfc": [[np.ascontiguousarray(channel[0])] for channel in wfc_all],
    }


def spin_stress_inputs(session: Session, upf: dict, energy: dict):
    """应力 staging + ``energies``/``ewald``（canonical 保留四项与盒应力共用）。"""
    positions = np.asarray(session.positions(), dtype=np.float64).reshape(-1, 3)
    charges = np.asarray(session.charges(), dtype=np.float64).ravel()
    cell = np.asarray(session.lattice(), dtype=np.float64).reshape(3, 3)
    ewald = ewald_reference(
        cell, positions, charges, float(session.forces_cutoff_rho_hartree), float(session.volume)
    )
    allocate_stress(session, float(ewald["alpha"]))
    init_stress_staging(session, upf, positions, charges, ewald)
    energies = {
        "hartree": float(energy["hartree"]),
        "xc": float(energy["xc"]),
        "vloc": float(energy["vloc"]),
    }
    return energies, ewald


def spin_box_stress(
    session: Session,
    upf: dict,
    kb_strategy: str,
    energy: dict,
    stress_state: dict,
    *,
    occ_nested=OCC_NESTED,
) -> np.ndarray:
    """一次 ``nspin=2`` 盒 ``calc_stress``（返回 ``(3, 3)``）。"""
    energies, ewald = spin_stress_inputs(session, upf, energy)
    return np.asarray(
        calc_stress(
            session, occ_nested, KWEIGHTS, energies, [angular(upf)], ewald=ewald,
            stress_state=stress_state, strategy="box", kb_strategy=kb_strategy,
        ),
        dtype=np.float64,
    )


def spin_box_stress_terms(session: Session, upf: dict, kb_strategy: str, energy: dict,
                          stress_state: dict):
    """``nspin=2`` 盒 ``stress_terms``（返回 ``StressAnalytic``）。"""
    energies, ewald = spin_stress_inputs(session, upf, energy)
    return stress_terms(
        session, OCC_NESTED, KWEIGHTS, energies, [angular(upf)], ewald=ewald,
        stress_state=stress_state, strategy="box", kb_strategy=kb_strategy,
    )


def strain_geometry(
    cell: np.ndarray, positions: np.ndarray, component: str, strain: float
) -> tuple[np.ndarray, np.ndarray]:
    """对称应变 ``(component, h)`` → 变形晶胞与原子位置（canonical 唯一实现）。"""
    index = ("xx", "yy", "zz", "yz", "xz", "xy").index(component)
    return calc_strained_geometry(cell, positions, STRAIN_COMPONENTS[index], float(strain))


def voigt6(matrix: np.ndarray) -> np.ndarray:
    """``(3, 3)`` → Voigt 6（``xx, yy, zz, yz, xz, xy``，无因子 2）。"""
    return np.array([matrix[row, column] for row, column in STRAIN_COMPONENTS], dtype=np.float64)
