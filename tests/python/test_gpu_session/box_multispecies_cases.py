"""GB-T1：GPU 轨「多物种×自旋×盒力/盒能量/盒态应力」数值门的共享夹具/构造（不含断言）。

只承载配置构造、会话备料（stage/box/stress）、同态回放与读数 helper；测试本体见
:mod:`test_gpu_box_multispecies` / :mod:`test_gpu_box_spin` /
:mod:`test_gpu_box_spin_species` / :mod:`test_gpu_box_pbe_force`。本文件不实现任何生产
数值，全部复用既有 ``adm.session`` / ``adm.scf`` 原语与既有测试模式（ADR-0056 §3.2：
测试 push/对拍属合法显式路径）。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from gpu_cases import Session

from adm.io import read_upf
from adm.scf import BOHR_PER_ANGSTROM
from adm.scf.ewald import _select_alpha
from adm.scf.stress_analytic import ewald_reference
from adm.session import (
    allocate_stress,
    fill_forces_staging,
    init_box_cache,
    init_kbproj_vloc_core_tables,
    init_pwproj_tables,
    init_rho_from_atomic,
    init_stress_staging,
    set_positions_charges,
    stress_terms,
)
from adm.session._layout import (
    density_g_rows,
    density_rows,
    gather_rows,
    mesh_point_count,
    scatter_rows,
)

DATA = Path(__file__).resolve().parents[2] / "data"
PP_H = DATA / "H.LDA.UPF"
PP_SI = DATA / "Si.pz-n-nc.UPF"
PP_SI_PBE = DATA / "Si_ONCV_PBE-1.0.upf"
PP_C_PBE = DATA / "C_ONCV_PBE-1.0.upf"
CUTOFF = 4.0
SIGMA = 0.02
TOL = 1e-12
BOX_ETA = 15.0
BOX_WIDTH = 8
SPH_BASIC = (40, 59)
SPH_REFINED = (60, 89)


def make_config(
    symbols: list[str],
    positions_bohr: np.ndarray,
    pp_path: object,
    length: float,
    *,
    cutoff: float = CUTOFF,
    xc: str = "lda_pz",
    nspin: int = 1,
) -> dict:
    """构造 ``run`` 输入 dict（Å 契约；positions 入参为 Bohr）。``nspin=2`` 缺省 ζ=0 播种。"""
    config: dict = {
        "cell": np.diag([length / BOHR_PER_ANGSTROM] * 3),
        "atoms": {
            "symbols": list(symbols),
            "positions": (np.asarray(positions_bohr, dtype=np.float64) / BOHR_PER_ANGSTROM).tolist(),
            "fractional": False,
        },
        "kmesh": [1, 1, 1],
        "cutoff": float(cutoff),
        "xc": str(xc),
        "pp_path": pp_path,
    }
    if int(nspin) == 2:
        config["nspin"] = 2
        config["initial_magnetization"] = [0.0] * len(symbols)
    return config


def species_facts(prepared: dict) -> dict:
    """从 ``prepare_input`` 结果派生多物种元数据（袋/角动量/presence/电荷/平铺秩/径向长）。"""
    bags = [read_upf(path) for path in prepared["pp_paths"]]
    angular = [
        np.array(
            [int(beta["angular_momentum"]) for beta in bag["nonlocal"]["beta"]], dtype=np.int32
        )
        for bag in bags
    ]
    presence = np.array(
        [1 if bag["nlcc"] is not None else 0 for bag in bags], dtype=np.uint8
    )
    species_index = np.asarray(prepared["species_index"], dtype=np.int32)
    valence = np.array(
        [float(bag["header"]["z_valence"]) for bag in bags], dtype=np.float64
    )
    charges = valence[species_index]
    counts = [int(np.sum(species_index == kappa)) for kappa in range(len(bags))]
    flat = np.concatenate(
        [np.tile(angular[kappa], counts[kappa]) for kappa in range(len(bags))]
    ).astype(np.int32)
    radial = [int(np.asarray(bag["mesh"]["r"]).size) for bag in bags]
    return {
        "bags": bags,
        "angular": angular,
        "presence": presence,
        "species_index": species_index,
        "charges": charges,
        "flat_angular": flat,
        "radial": radial,
    }


def stage_session(
    session: Session, prepared: dict, facts: dict, *, use_nlcc: bool = False, nband: int = 4
) -> tuple[np.ndarray, np.ndarray | None]:
    """备料链（setup + allocate_* + 形状因子/pwproj 表 + 初始原子密度）；返回 C-order ρ 与芯密度。"""
    cutoff = float(prepared["cutoff_hartree"])
    positions = np.asarray(prepared["atom_positions"], dtype=np.float64)
    session.setup(np.asarray(prepared["cell"], dtype=np.float64).ravel(), cutoff, np.zeros((1, 3)))
    session.allocate_eigensolve(int(nband), 2)
    session.allocate_kb(facts["flat_angular"], 1)
    session.allocate_rho()
    session.allocate_potential()
    session.allocate_forces(
        positions.shape[0],
        facts["angular"],
        facts["radial"],
        facts["presence"],
        facts["species_index"],
        4.0 * cutoff,
    )
    fill_forces_staging(session, facts["bags"], facts["species_index"], positions)
    init_pwproj_tables(session, facts["bags"])
    core = None
    if bool(use_nlcc) and bool(np.any(facts["presence"] != 0)):
        core = np.zeros(mesh_point_count(session), dtype=np.float64)
    init_rho_from_atomic(session, facts["bags"], facts["species_index"], positions, core)
    rho = gather_rows(np.asarray(session.rho_grid(), dtype=np.float64), density_rows(session))
    return rho, core


def normal_occupations(reference: dict) -> list[np.ndarray]:
    """``nspin=1`` 的 ``reference["occupation"]`` → 逐 k 一维数组列表。"""
    items = reference["occupation"]
    if isinstance(items, np.ndarray) and items.ndim == 1:
        return [np.asarray(items, dtype=np.float64)]
    return [np.asarray(item, dtype=np.float64) for item in items]


def spin_channels(reference: dict) -> list[list[np.ndarray]]:
    """``nspin=2`` 的 ``reference["occupation"]`` → ``[ispin][ik]`` 嵌套。"""
    items = reference["occupation"]
    if isinstance(items[0], (list, tuple)):
        return [[np.asarray(value, dtype=np.float64) for value in channel] for channel in items]
    return [[np.asarray(value, dtype=np.float64)] for value in items]


def concat_spin_occupations(channels: list[list[np.ndarray]], nk: int) -> list[np.ndarray]:
    """逐通道占据按 k 拼成一维前缀（力的 KB 项对占据线性；同 ``_spin_force_occupations``）。"""
    return [
        np.concatenate([channels[ispin][ik] for ispin in range(len(channels))])
        for ik in range(int(nk))
    ]


def alpha_for(session: Session) -> float:
    """Ewald 分裂参数（与能量侧 ``_select_alpha`` 同一规则）。"""
    charges = np.asarray(session.charges(), dtype=np.float64)
    cutoff_rho = np.sqrt(2.0 * float(session.forces_cutoff_rho_hartree))
    return float(_select_alpha(float(np.sum(charges)), cutoff_rho))


def box_setup(
    session: Session,
    facts: dict,
    rc_by_species: np.ndarray,
    refine: int,
    orders: tuple[int, int],
    width: int = BOX_WIDTH,
) -> None:
    """盒几何（逐物种 rc）＋盒缓存（含球格点）＋BoxSpectral 窗装载。"""
    nspecies = len(facts["bags"])
    session.allocate_boxes(
        np.asarray(rc_by_species, dtype=np.float64),
        eta=BOX_ETA,
        spherical_radial_order=int(orders[0]),
        spherical_angular_order=int(orders[1]),
        box_refine_by_species=np.full(nspecies, int(refine), dtype=np.int64),
        box_margin=0.0,
    )
    init_box_cache(session, facts["bags"])
    session.init_box_spectral(int(width))


def run_box_force(
    session: Session,
    facts: dict,
    occupations: list[np.ndarray],
    kweights: np.ndarray,
    alpha: float,
    *,
    strategy: str = "box",
) -> np.ndarray:
    """一次 ``forces`` 调用（断言 status OK，返回 host ``(natom, 3)``）。"""
    status, forces = session.forces(
        facts["species_index"],
        facts["angular"],
        facts["presence"],
        occupations,
        kweights,
        float(alpha),
        strategy=strategy,
    )
    assert status.name == "OK", status
    return np.asarray(forces, dtype=np.float64)


def replay_box_force(
    source: Session,
    prepared: dict,
    facts: dict,
    occupations: list[np.ndarray],
    kweights: np.ndarray,
    alpha: float,
    rc_by_species: np.ndarray,
    refine: int,
    orders: tuple[int, int],
) -> np.ndarray:
    """同态回放：把 source（GPU 收敛态）的驻留量推到 threads 会话跑 box 力（叶子返 host）。"""
    cutoff = float(prepared["cutoff_hartree"])
    positions = np.asarray(source.positions(), dtype=np.float64)
    charges = np.asarray(source.charges(), dtype=np.float64)
    cell = np.asarray(source.lattice(), dtype=np.float64).ravel()
    wave = np.asarray(source.wfc(0), dtype=np.complex128)
    rho_g = np.asarray(source.rho_g(), dtype=np.complex128)
    vxc = np.asarray(source.vxc_grid(), dtype=np.float64)
    blocks = [
        np.asarray(source.kb_c_block(kappa), dtype=np.float64)
        for kappa in range(len(facts["bags"]))
    ]
    cpu = Session(backend="threads")
    try:
        cpu.setup(cell, cutoff, np.zeros((1, 3)))
        cpu.allocate_eigensolve(int(wave.shape[0]), 2)
        cpu.allocate_kb(facts["flat_angular"], 1)
        cpu.allocate_rho()
        cpu.allocate_potential()
        cpu.allocate_forces(
            positions.shape[0],
            facts["angular"],
            facts["radial"],
            facts["presence"],
            facts["species_index"],
            4.0 * cutoff,
        )
        cpu.push_positions(positions)
        set_positions_charges(cpu, positions, charges)
        init_kbproj_vloc_core_tables(cpu, facts["bags"])
        init_pwproj_tables(cpu, facts["bags"])
        cpu.push_wfc(0, wave)
        cpu.push_rho_g(rho_g)
        if bool(np.any(facts["presence"] != 0)):
            npt = mesh_point_count(cpu)
            cpu.push_vxc_grid(scatter_rows(vxc, density_rows(cpu), npt))
        face = cpu._impl._context
        for kappa, block in enumerate(blocks):
            face.push_kb_c_block(kappa, block.reshape(-1))
        box_setup(cpu, facts, rc_by_species, refine, orders)
        return run_box_force(cpu, facts, occupations, kweights, alpha)
    finally:
        cpu.clean()


def stress_total(
    session: Session,
    prepared: dict,
    facts: dict,
    occupations: object,
    kweights: np.ndarray,
    energy_terms: dict,
    *,
    use_nlcc: bool = False,
    stress_state: dict | None = None,
) -> np.ndarray:
    """七项应力总装（单物种走既有单袋路径、多物种走逐物种槽位路径；canonical device 面）。"""
    positions = np.asarray(session.positions(), dtype=np.float64).reshape(-1, 3)
    charges = np.asarray(session.charges(), dtype=np.float64).ravel()
    cell = np.asarray(session.lattice(), dtype=np.float64).reshape(3, 3)
    cutoff = float(prepared["cutoff_hartree"])
    ewald = ewald_reference(cell, positions, charges, 4.0 * cutoff, float(session.volume))
    allocate_stress(session, float(ewald["alpha"]))
    bags = facts["bags"]
    if len(bags) == 1:
        init_stress_staging(session, bags[0], positions, charges, ewald, use_nlcc=use_nlcc)
    else:
        init_stress_staging(
            session,
            bags,
            positions,
            charges,
            ewald,
            use_nlcc=use_nlcc,
            species_index=facts["species_index"],
        )
    terms = stress_terms(
        session,
        occupations,
        kweights,
        energy_terms,
        facts["angular"],
        ewald=ewald,
        use_nlcc=use_nlcc,
        stress_state=stress_state,
    )
    return np.asarray(terms.total, dtype=np.float64)


def scatter_g_fields(session: Session) -> dict[str, np.ndarray]:
    """density 倒空间行序的 ``rho_g``/``vh_g``/``vloc_g`` → C-order 全网格。"""
    npt = mesh_point_count(session)
    rows = np.asarray(density_g_rows(session), dtype=np.int64)
    return {
        name: scatter_rows(np.asarray(getattr(session, name)(), dtype=np.complex128), rows, npt)
        for name in ("rho_g", "vh_g", "vloc_g")
    }


def scatter_vxc(session: Session) -> np.ndarray:
    """density 实空间行序的 ``vxc_grid`` → C-order 全网格。"""
    npt = mesh_point_count(session)
    rows = np.asarray(density_rows(session), dtype=np.int64)
    return scatter_rows(np.asarray(session.vxc_grid(), dtype=np.float64), rows, npt)


def box_floor_errors(
    session: Session,
    facts: dict,
    occupations: list[np.ndarray],
    kweights: np.ndarray,
    alpha: float,
    rc_by_species: np.ndarray,
    orders: tuple[int, int],
) -> tuple[np.ndarray, dict[int, float]]:
    """同一收敛态上的 box vs canonical 力误差（s=1/2；返回 canonical 力与逐 refine 误差）。"""
    canonical = run_box_force(session, facts, occupations, kweights, alpha, strategy="canonical")
    errors: dict[int, float] = {}
    for refine in (1, 2):
        box_setup(session, facts, rc_by_species, refine, orders)
        box = run_box_force(session, facts, occupations, kweights, alpha)
        errors[refine] = float(np.max(np.abs(box - canonical)))
    return canonical, errors
