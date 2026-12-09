"""填充原语：把既有 ``abk.scf`` 数值写进 T4 驻留视图（ADR-0039 T5a）。

三条契约：① 写驻留视图**零拷贝**、不返回大数组（唯一出参是调用方自备的 caller-owned 缓冲）；
② 物理公式一律复用既有 ``abk.scf`` 实现（ADR-0019 戒重复），本模块只做逐物种装配与布局桥；
③ **禁 fusion**：三势各写各的 staging，assembly 是 ``Session.potential_grid()`` 的独立一步。

调用前提（视图存在性由 T4 ``prepare_*`` 决定）：cache/势 staging 需 ``prepare_eigensolve`` /
``prepare_kb`` / ``prepare_potential``；逐物种 ragged 表需 ``prepare_forces``。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from abk.scf.density import calc_rho_from_atomic, calc_rho_from_core
from abk.scf.hamiltonian import calc_kb_factorization
from abk.scf.planewave import fft_g_to_grid
from abk.scf.potential import (
    calc_exc_vxc_lda_pz,
    calc_structure_factor,
    calc_vhartree,
    calc_vloc,
)

from ._layout import density_g_rows, density_rows, gather_rows, mesh_point_count, scatter_rows

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

    from ._facade import Session


def _g_cart_grid(session: Session) -> NDArray[np.float64]:
    """density G 布局逐点的 ``G`` 矢量，按 numpy C-order 摊平（``(npt, 3)``，Bohr⁻¹）。"""
    triples = np.asarray(session.map_density().g_miller_index, dtype=np.float64).reshape(-1, 3)
    reciprocal = np.asarray(session.reciprocal(), dtype=np.float64).reshape(3, 3)
    return scatter_rows(triples @ reciprocal, density_g_rows(session), mesh_point_count(session))


def _kb_factorization(
    species_bag: Sequence[dict],
    species_index: NDArray[np.integer],
    positions: NDArray[np.float64],
    gk_cart: NDArray[np.float64],
) -> tuple[NDArray[np.complex128], NDArray[np.float64]]:
    """``P = hstack([P_κ])`` / ``C = blockdiag([C_κ])``（物种-major 列序，ADR-0033 决策5）。

    物种 ``κ`` 只喂自己的原子位置（kernel 内的原子编号因此是物种局部编号）与自己的
    betas/dij/mesh。``C`` 的跨物种块恒 0 ⇒ ``(1/Ω)·P·C·P†`` 恰为 ``Σ_κ (1/Ω)·P_κ·C_κ·P_κ†``。
    """
    index = np.asarray(species_index)
    points = np.asarray(positions, dtype=np.float64)
    blocks = [
        calc_kb_factorization(
            pseudopotential["nonlocal"]["beta"],
            pseudopotential["nonlocal"]["dij"],
            points[index == kappa],
            gk_cart,
            pseudopotential["mesh"]["r"],
            pseudopotential["mesh"]["rab"],
        )
        for kappa, pseudopotential in enumerate(species_bag)
    ]
    offsets = np.cumsum([0] + [coupling.shape[0] for _, coupling in blocks])
    coupling_all = np.zeros((int(offsets[-1]), int(offsets[-1])), dtype=np.float64)
    for kappa, (_, coupling) in enumerate(blocks):
        span = slice(int(offsets[kappa]), int(offsets[kappa + 1]))
        coupling_all[span, span] = coupling
    return np.hstack([projectors for projectors, _ in blocks]), coupling_all


def fill_band_cache(
    session: Session,
    species_bag: Sequence[dict],
    species_index: NDArray[np.integer],
    positions: NDArray[np.float64],
    k_cart: NDArray[np.float64],
) -> None:
    """逐 k 填 ``kinetic = |G+k|²/2``、``g_shifted = G+k``、``kb_p(ik)``、``kb_c()``。

    ``g_shifted`` 是 KB 投影子的自变量（**不是** ``G``），也是动能的直接来源；先写驻留视图再
    从视图读回喂 kernel，故下游消费的正是这里填的值（零拷贝）。KB 静态量只依赖几何与赝势，
    每次 setup 后填一次即可。
    """
    reciprocal = np.asarray(session.reciprocal(), dtype=np.float64).reshape(3, 3)
    vectors = np.asarray(k_cart, dtype=np.float64)
    if vectors.shape != (int(session.nk), 3):
        raise ValueError(f"k_cart must be ({int(session.nk)}, 3), got {vectors.shape}")
    for ik in range(int(session.nk)):
        triples = np.asarray(session.map_wave(ik).g_miller_index, dtype=np.float64).reshape(-1, 3)
        session.push_g_shifted(ik, triples @ reciprocal + vectors[ik])
        shifted = np.asarray(session.g_shifted(ik))
        session.push_kinetic(ik, 0.5 * np.einsum("ij,ij->i", shifted, shifted))
        projectors, coupling = _kb_factorization(
            species_bag, species_index, positions, shifted
        )
        session.push_kb_p(ik, projectors)
        session.push_kb_c(coupling)


def _fill_radial_tables(session: Session, kappa: int, pseudopotential: dict) -> None:
    """逐物种 ragged flat 表：β 径向（``r·β(r)`` 原样串联）、``D_ij``、径向网格/权重。"""
    mesh = pseudopotential["mesh"]
    session.push_beta_radial(
        kappa,
        np.concatenate(
            [
                np.asarray(item["radial"], dtype=np.float64).ravel()
                for item in pseudopotential["nonlocal"]["beta"]
            ]
        ),
    )
    session.push_projector_coupling(
        kappa, np.asarray(pseudopotential["nonlocal"]["dij"], dtype=np.float64).ravel()
    )
    session.push_grid_radius(kappa, np.asarray(mesh["r"], dtype=np.float64))
    session.push_grid_weights(kappa, np.asarray(mesh["rab"], dtype=np.float64))


def _fill_form_factors(
    session: Session,
    kappa: int,
    pseudopotential: dict,
    g_cart: NDArray[np.float64],
    g_rows: NDArray[np.integer],
) -> None:
    """逐物种**单原子**形状因子与 NLCC 芯形状因子，按 density G 布局行序写入。

    两者都用**单位**结构因子求值（``S_κ`` 留给 :func:`fill_potential` 逐物种乘上），
    与 ``run_scf`` 的 ``Σ_κ calc_vloc(S_κ, …)`` 是同一物理量的两项分解。
    """
    npt = int(g_cart.shape[0])
    unit_factor = np.ones(npt, dtype=np.complex128)
    mesh = pseudopotential["mesh"]
    volume = float(session.volume)
    local = calc_vloc(
        g_cart,
        unit_factor,
        mesh["r"],
        mesh["rab"],
        pseudopotential["local"],
        volume,
        float(pseudopotential["header"]["z_valence"]),
    )
    session.push_vloc_form_factor(kappa, gather_rows(local, g_rows))
    # presence=0（该物种无 NLCC）时 C++ 不分配芯形状因子槽（视图长度 0）；仍按 UPF 判据求值，
    # 有芯就写、无槽就跳——两条判据一致时视图长度恰好等于 density 网格点数。
    core = np.zeros(npt, dtype=np.complex128)
    if pseudopotential["nlcc"] is not None:
        core = calc_rho_from_core(
            np.linalg.norm(g_cart, axis=1),
            unit_factor,
            mesh["r"],
            mesh["rab"],
            np.asarray(pseudopotential["nlcc"], dtype=np.float64),
            volume,
        )
    if session.core_form_factor(kappa).size:
        session.push_core_form_factor(kappa, gather_rows(core, g_rows))


def fill_species_tables(session: Session, species_bag: Sequence[dict]) -> None:
    """逐物种填 ragged flat 表与形状因子表（setup 期一次，须在 ``prepare_forces`` 之后）。"""
    g_rows = density_g_rows(session)
    g_cart = _g_cart_grid(session)
    for kappa, pseudopotential in enumerate(species_bag):
        _fill_radial_tables(session, kappa, pseudopotential)
        _fill_form_factors(session, kappa, pseudopotential, g_cart, g_rows)


def _vloc_from_tables(
    session: Session,
    species_bag: Sequence[dict],
    species_index: NDArray[np.integer],
    positions: NDArray[np.float64],
    g_cart: NDArray[np.float64],
) -> NDArray[np.complex128]:
    """``V_loc(G) = Σ_κ form_factor_κ(G)·S_κ(G)``（G 空间 C-order，Hartree）。"""
    npt = int(g_cart.shape[0])
    g_rows = density_g_rows(session)
    index = np.asarray(species_index)
    vloc_g = np.zeros(npt, dtype=np.complex128)
    for kappa, _ in enumerate(species_bag):
        factor = calc_structure_factor(
            g_cart, positions, weights=(index == kappa).astype(np.float64)
        )
        vloc_g += scatter_rows(np.asarray(session.vloc_form_factor(kappa)), g_rows, npt) * factor
    return vloc_g


def fill_potential(
    session: Session,
    rho_val_grid: NDArray[np.float64],
    species_bag: Sequence[dict],
    species_index: NDArray[np.integer],
    positions: NDArray[np.float64],
    rho_core_grid: NDArray[np.float64] | None = None,
) -> None:
    """三势 staging：``rho_complex/rho_g → vh_g()``、``vloc_g()``、``vxc_grid()``。

    Hartree 只用**价**密度；XC 的输入是 ``ρ_val + ρ_core``（NLCC 芯只进 XC、不进 Hartree，
    与 ``run_scf._potential._calc_xc_grids`` 同一口径）。``vloc_g`` 用
    :func:`fill_species_tables` 摊好的逐物种形状因子乘各自 ``S_κ``（故须先调它，setup 期一次）。

    三势**不**在这里合并成总势：``Session.potential_grid()`` 是独立原语，由编排层组合（禁 fusion）。
    """
    g_rows = density_g_rows(session)
    real_rows = density_rows(session)
    npt = mesh_point_count(session)
    g_cart = _g_cart_grid(session)
    session.push_rho_complex(gather_rows(np.asarray(rho_val_grid), real_rows))
    session.grid_to_g(None, None)
    rho_g = scatter_rows(np.asarray(session.rho_g()), g_rows, npt)
    g2 = np.einsum("ij,ij->i", g_cart, g_cart)
    session.push_vh_g(gather_rows(calc_vhartree(rho_g, g2), g_rows))
    vloc_g = _vloc_from_tables(session, species_bag, species_index, positions, g_cart)
    session.push_vloc_g(gather_rows(vloc_g, g_rows))
    rho_xc = np.asarray(rho_val_grid, dtype=np.float64)
    if rho_core_grid is not None:
        rho_xc = rho_xc + np.asarray(rho_core_grid, dtype=np.float64)
    _, vxc_grid = calc_exc_vxc_lda_pz(rho_xc)
    session.push_vxc_grid(gather_rows(vxc_grid, real_rows))


def _initial_rho_g(
    species_bag: Sequence[dict],
    species_index: NDArray[np.integer],
    positions: NDArray[np.float64],
    g_cart: NDArray[np.float64],
    volume: float,
    want_core: bool,
) -> tuple[NDArray[np.complex128], NDArray[np.complex128]]:
    """逐物种原子赝密度叠加的 ``ρ(G)`` 与（可选）NLCC 芯 ``ρ_core(G)``，G 空间 C-order。"""
    g_norm = np.linalg.norm(g_cart, axis=1)
    index = np.asarray(species_index)
    rho_g = np.zeros(int(g_cart.shape[0]), dtype=np.complex128)
    core_g = np.zeros(int(g_cart.shape[0]), dtype=np.complex128)
    for kappa, pseudopotential in enumerate(species_bag):
        mesh = pseudopotential["mesh"]
        factor = calc_structure_factor(
            g_cart, positions, weights=(index == kappa).astype(np.float64)
        )
        if pseudopotential["rhoatom"] is None:
            raise ValueError(
                "pseudopotential has no PP_RHOATOM section (needed for the initial guess)"
            )
        rho_g += calc_rho_from_atomic(
            g_norm, factor, mesh["r"], mesh["rab"], pseudopotential["rhoatom"], volume
        )
        if want_core and pseudopotential["nlcc"] is not None:
            core_g += calc_rho_from_core(
                g_norm,
                factor,
                mesh["r"],
                mesh["rab"],
                np.asarray(pseudopotential["nlcc"], dtype=np.float64),
                volume,
            )
    return rho_g, core_g


def fill_initial_rho(
    session: Session,
    species_bag: Sequence[dict],
    species_index: NDArray[np.integer],
    positions: NDArray[np.float64],
    rho_core_grid: NDArray[np.float64] | None = None,
) -> None:
    """初始猜测价密度写 ``rho_grid()``；给定 ``rho_core_grid`` 时同时填 NLCC 芯密度。

    芯密度只参与 XC（不进 Hartree、混合与收敛判据），驻留视图没有它的槽位，故由调用方持有
    caller-owned 缓冲（与 ``run_scf`` 的 ``rho_core_grid`` 同一角色）。
    """
    g_cart = _g_cart_grid(session)
    grid_shape = (int(session.ngrid_x), int(session.ngrid_y), int(session.ngrid_z))
    rho_g, core_g = _initial_rho_g(
        species_bag, species_index, positions, g_cart, float(session.volume),
        rho_core_grid is not None,
    )
    session.push_rho_grid(
        gather_rows(np.real(fft_g_to_grid(rho_g, grid_shape)), density_rows(session))
    )
    if rho_core_grid is not None:
        rho_core_grid[:] = np.real(fft_g_to_grid(core_g, grid_shape))


def fill_positions_charges(
    session: Session,
    positions: NDArray[np.float64],
    charges: NDArray[np.float64],
) -> None:
    """写离子位置 ``(natom, 3)``（Bohr）与逐原子价电荷 ``(natom,)``。"""
    session.push_positions(np.asarray(positions, dtype=np.float64))
    session.push_charges(np.asarray(charges, dtype=np.float64))


def fill_forces_staging(
    session: Session,
    species_bag: Sequence[dict],
    species_index: NDArray[np.integer],
    positions: NDArray[np.float64],
) -> None:
    """力的 D-staging：位置/电荷 + 逐物种 ragged 表 + 形状因子（须在 ``prepare_forces`` 之后）。

    逐原子电荷 ``Z_κ(a)`` 由物种价电子数按 ``species_index`` 取（ADR-0033 决策8，与
    ``run_scf._setup._setup_ewald`` 同一口径）；``presence``/``angular``/``occupations_by_k`` 等
    整数元数据是 ``Session.forces`` 的 caller-owned 入参，不由本原语填。
    """
    index = np.asarray(species_index)
    z_per_species = np.array(
        [float(pseudopotential["header"]["z_valence"]) for pseudopotential in species_bag]
    )
    fill_positions_charges(session, positions, z_per_species[index])
    fill_species_tables(session, species_bag)
