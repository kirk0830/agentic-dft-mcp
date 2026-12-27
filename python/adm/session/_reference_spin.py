"""参考 SCF 环的**自旋（``nspin=2``）**分段（ADR-0032；wave-7/18f 体量门拆分）。

本模块只装 :func:`adm.session._reference.reference_scf` 的自旋专用步骤——播种、双通道求解、
双路残差、力的两通道占据带拼接、以及收敛态的应力取数面；主循环与 ``nspin=1`` 路径仍在
:mod:`adm.session._reference`。拆分是**纯搬移**（公式、调用序、数值零改），动机是 500 行
代码行硬门（ADR-0028 §1）。

**自旋的驻留面约束**（与主模块文档同一段）：``vxc_grid()`` / ``wfc(ik)`` 是**单通道槽**，故两
通道顺序求解——每通道先写自己那道的 ``v_xc^σ`` 再 ``solve_warm``，本征矢/本征值由 caller-owned
容器跨代携带；占据一次求根（共享 Fermi 能级）、密度按 ``[ispin][ik]`` 累加成 ``(npt, 2)``；
混合走**两路**（总密度 α、磁矩 α）后按 :func:`_split_density_by_magnetization` 重组。

力的占据带是**每 k 一维拼接**口径（KB 项对占据线性），故收敛后重调
``allocate_eigensolve(2·nband)`` 再把两通道占据带拼成前缀（其余行补零）。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from adm.scf.driver._convergence import _calc_spin_drho
from adm.scf.driver._matrixfree import _eigen_info, _summarize_eigen
from adm.scf.driver._density import (
    _split_density_by_magnetization,
    _split_density_equally,
    _split_total_and_magnetization,
)
from adm.scf.driver._setup import (
    _magnetization_factors_from_species,
    _rho_grid_from_species,
)

from ._evals_batch import read_evals_batch
from ._layout import density_rows, mesh_point_count, scatter_rows
from ._reduce import accumulate_rho, calc_energy, calc_occupation
from ._staging import calc_vh_vloc_vxc, fill_forces_staging
from ._stress import _stress_device_face
from ._warmstart import solve_warm

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from ._facade import Session


def _initial_spin_density(staged: dict, config: dict) -> NDArray[np.float64]:
    """``nspin=2`` 初始密度 ``(npt, 2)``：无播种均分、非零播种按逐物种磁矩结构因子破对称。

    与 ``driver._driver`` 的播种段同一路线（BL-spin-06b）：``ρ_mag = F_κ(G)·S_m,κ(G)/Ω`` 复用
    :func:`adm.scf.density.calc_rho_from_atomic`，再按 ``(ρ_total, m)`` 拆通道；``ζ = 0`` 时
    ``_split_density_equally`` 与 ``nspin=1`` 逐位退化。
    """
    magnetization = config.get("initial_magnetization")
    if magnetization is None or not np.any(np.asarray(magnetization, dtype=np.float64)):
        return _split_density_equally(staged["rho_total_grid"], 2)
    pws = staged["pws"]
    g_cart = np.asarray(pws["g_cart"], dtype=np.float64)
    factors = _magnetization_factors_from_species(
        g_cart,
        staged["positions"],
        np.asarray(magnetization, dtype=np.float64),
        staged["atom_charges"],
        staged["species_index"],
    )
    magnetization_grid = _rho_grid_from_species(
        np.linalg.norm(g_cart, axis=1),
        factors,
        staged["species"],
        float(staged["volume"]),
        tuple(int(value) for value in pws["grid_shape"]),
    )
    return _split_density_by_magnetization(staged["rho_total_grid"], magnetization_grid, 2)


def _solve_channels(
    session: Session,
    staged: dict,
    rho_grid: NDArray[np.float64],
    wfc_start,
    energy_tolerance: float | None = None,
) -> tuple[list, list, NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], dict]:
    """自旋通道循环：逐通道写 ``v_xc^σ`` → assemble → 逐 k 暖启动，返回势/谱/波函数容器。

    ``energy_tolerance`` 是本代 Davidson 的 ``|Δε|`` 门（ADR-0083 D11：主循环按 QE ethr 律逐代
    调度）；``None`` ⇒ 退回 ``staged["energy_tolerance"]`` 锚值（既有直接调用方兼容）。

    Returns
        ``(evals_all, wfc_all, rho_xc_total, exc_grid, vxc_spin, eigen)``；
        ``wfc_start[ispin][ik]`` 是上一代该通道的本征矢（首代 = :func:`init_wfc` 的播种），
        ``None`` 即播种；``eigen`` 是本代本征诊断汇总（逐 k 收敛位/残差范数/NOT_CONVERGED 标志，
        ADR-0083 D7；未收敛不硬停）。
    """
    nspin = staged["nspin"]
    nk = int(session.nk)
    real_rows = density_rows(session)
    seeds = staged["wfc_seed"] if wfc_start is None else wfc_start
    solver_tolerance = (
        float(staged["energy_tolerance"])
        if energy_tolerance is None
        else float(energy_tolerance)
    )
    evals_all: list[list[NDArray[np.float64]]] = [[] for _ in range(nspin)]
    wfc_all: list[list[NDArray[np.complex128]]] = [[] for _ in range(nspin)]
    eigen_infos: list[list[dict]] = [[] for _ in range(nspin)]
    rho_xc_total = np.zeros(mesh_point_count(session))
    exc_grid = np.zeros(mesh_point_count(session))
    vxc_spin = np.zeros((mesh_point_count(session), nspin))
    for ispin in range(nspin):
        rho_xc_total, exc_grid, vxc_spin = calc_vh_vloc_vxc(
            session,
            rho_grid,
            staged["species"],
            staged["species_index"],
            staged["positions"],
            staged["rho_core_grid"],
            xc=staged["xc"],
            spin_index=ispin,
        )
        session.push_vxc_grid(scatter_rows(vxc_spin[:, ispin], real_rows, mesh_point_count(session)))
        session.potential_grid()
        for ik in range(nk):
            session.push_wfc(ik, np.asarray(seeds[ispin][ik], dtype=np.complex128))
            _evals, _status, _used_rr, converged, residual_norms, niter = solve_warm(
                session,
                ik,
                nband=staged["nband"],
                energy_tolerance=solver_tolerance,
                residual_tolerance=staged["residual_tolerance"],
                max_iterations=staged["max_eigen_iterations"],
                expansion_factor=staged["expansion_factor"],
                fetch_evals=False,  # 本通道 k 循环后一次批量取全 k（ADR-0080 A4）
            )
            eigen_infos[ispin].append(_eigen_info(converged, residual_norms, niter))
            wfc_all[ispin].append(np.array(session.wfc(ik)))
        evals_all[ispin].extend(read_evals_batch(session, staged["nband"]))
    face = _stress_device_face(session)
    if face is not None:
        # 25e-2e 装填点：双通道 v_xc (npt, 2) → GPU 驻留 vxc_spin 槽（stress 取数面同源场）。
        face.push_spin_potential(vxc_spin)
    return evals_all, wfc_all, rho_xc_total, exc_grid, vxc_spin, _summarize_eigen(eigen_infos)


def _run_generation_spin(
    session: Session,
    staged: dict,
    rho_grid: NDArray[np.float64],
    wfc_start,
    energy_tolerance: float | None = None,
) -> dict:
    """``nspin=2`` 一代 SCF：两通道顺序求解、共享 Fermi 一次求根、双路残差（同 ``_driver``）。

    ``energy_tolerance`` 是本代 Davidson 的 ``|Δε|`` 门；``None`` ⇒ ``staged`` 锚值。
    """
    nspin = staged["nspin"]
    npt = mesh_point_count(session)
    rho_spin = np.asarray(rho_grid, dtype=np.float64)
    rho_total_in, moment_in = _split_total_and_magnetization(rho_spin)
    evals_all, wfc_all, rho_xc_total, exc_grid, vxc_spin, eigen = _solve_channels(
        session, staged, rho_spin, wfc_start, energy_tolerance
    )
    occupations, number_of_bands, fermi_energy, entropy = calc_occupation(
        session,
        staged["kweights"],
        staged["number_of_electrons"],
        staged["smearing_sigma"],
        evals_all,
        staged["smearing_method"],
        nspin=nspin,
    )
    rho_new = accumulate_rho(
        session, occupations, staged["kweights"], wfc_by_channel=wfc_all
    )
    face = _stress_device_face(session)
    if face is not None:
        # 25e-2e 装填点：双通道价密度 (npt, 2) → GPU 驻留 rho_spin_grid 槽（与 stress_fields 同源）。
        face.push_spin_density(rho_new)
    terms = calc_energy(
        session,
        occupations,
        staged["kweights"],
        staged["ewald_energy"],
        entropy,
        staged["smearing_sigma"],
        rho_val_grid=rho_spin,
        rho_total_grid=rho_xc_total,
        exc_grid=exc_grid,
        number_of_bands=number_of_bands,
        nspin=nspin,
        vxc_grid=vxc_spin,
        evals_by_channel=evals_all,
        wfc_by_channel=wfc_all,
    )
    rho_total_new = rho_new.sum(axis=-1)
    _, moment_new = _split_total_and_magnetization(rho_new)
    drho = _calc_spin_drho(
        rho_total_new - rho_total_in,
        moment_new - moment_in,
        float(session.volume) / float(npt),
        staged["number_of_electrons"],
    )
    return {
        "evals": evals_all,
        "wfc": wfc_all,
        "occupations": occupations,
        "number_of_bands": number_of_bands,
        "fermi_energy": fermi_energy,
        "entropy": entropy,
        "rho_new": rho_new,
        "rho_total_new": rho_total_new,
        "rho_total_in": rho_total_in,
        "moment_new": moment_new,
        "moment_in": moment_in,
        "vxc_spin": vxc_spin,
        "terms": terms,
        "drho": drho,
        "eigen": eigen,
    }


def _spin_force_occupations(generation: dict) -> list[NDArray[np.float64]]:
    """两通道占据带拼成每 k 一维前缀（``driver._assemble_force_bands`` 同一口径）。"""
    occupations = generation["occupations"]
    counts = generation["number_of_bands"]
    flat = []
    for ik in range(len(occupations[0])):
        flat.append(
            np.concatenate(
                [
                    np.asarray(occupations[spin][ik])[: int(counts[spin][ik])]
                    for spin in range(len(occupations))
                ]
            )
        )
    return flat


def _push_concatenated_bands(session: Session, staged: dict, generation: dict) -> None:
    """把两通道占据带写进**扩容后**的驻留 ``wfc(ik)``（前缀拼接，其余行补零）。

    扩容是必要的：``context_eigensolve`` / ``context_forces`` 都要求 ``wfc(ik)`` 的容量 ≥
    本 k 的拼接占据带数，而 SCF 期的容量等于单通道求解带数。零行不进 ``occupied`` 前缀。

    ``allocate_eigensolve`` 换掉了 ``nband``，而力的 KB 投影 scratch 在 ``allocate_forces``
    （C++ ``prepare_forces``）里按**当时**的 ``nband`` 定长，故扩容后须**重调**
    ``allocate_forces`` + ``fill_forces_staging`` 让 scratch 跟上新容量（位置/UPF 表按同一
    份 staged 事实重填，值不变）。
    """
    capacity = 2 * int(staged["nband"])
    session.allocate_eigensolve(capacity, staged["expansion_factor"])
    session.allocate_forces(
        staged["positions"].shape[0],
        staged["angular_by_species"],
        [int(pseudopotential["mesh"]["r"].size) for pseudopotential in staged["species"]],
        staged["presence"],
        staged["species_index"],
        4.0 * float(staged["cutoff_hartree"]),
    )
    fill_forces_staging(
        session, staged["species"], staged["species_index"], staged["positions"]
    )
    wfc_all = generation["wfc"]
    counts = generation["number_of_bands"]
    for ik in range(int(session.nk)):
        rows = np.zeros((capacity, int(session.map_wave(ik).ngmax)), dtype=np.complex128)
        offset = 0
        for spin in range(staged["nspin"]):
            count = int(counts[spin][ik])
            rows[offset: offset + count] = np.asarray(wfc_all[spin][ik])[:count]
            offset += count
        session.push_wfc(ik, rows)


def _stress_fields(session: Session, staged: dict, generation: dict, rho_grid) -> dict | None:
    """收敛态的应力取数面（自旋/GGA 才有；供 ``calc_stress`` 的 ``spin_state``）。

    内容与 :func:`adm.scf.stress_run.stress_state_from_result` 同一口径：per-channel 价密度、
    per-channel ``v_xc``、逐通道波函数（动能/KB 项的球内系数来源）、全网格谱入参。``nspin=1``
    的 LDA 不需要它（返回 ``None``），既有返回契约不变。

    ``rho_grid`` 必须与驻留 ``rho_grid()`` 是**同一态**（``reference_scf`` 传最后一代 ``ρ_out``，
    与 ``_calc_forces`` 写回驻留的是同一个数组）：应力各项的取数面因此自洽，不混两代密度。
    """
    nspin = staged["nspin"]
    if nspin == 1 and staged["xc"] == "lda_pz":
        return None
    pws = staged["pws"]
    total = np.asarray(rho_grid, dtype=np.float64)
    total = total if total.ndim == 1 else total.sum(axis=-1)
    potential = generation.get("vxc_spin")
    if potential is not None and nspin == 1:
        # 三势核的 nspin=1 返回 ``(npt,)``；取数面契约是通道末轴 ``(npt, nspin)``（与
        # ``adm.session._stress._stress_state_grids`` 的形状守卫一致），故在此补通道轴。
        potential = np.asarray(potential, dtype=np.float64).reshape(-1, 1)
    return {
        "nspin": nspin,
        "xc": staged["xc"],
        "rho_grid": total,
        "rho_spin_grid": None if nspin == 1 else np.asarray(rho_grid, dtype=np.float64),
        # ``vxc_spin``：nspin=2 是 ``(npt, 2)``，nspin=1 的 GGA 是 ``(npt, 1)``（完整 ``v_xc``，
        # 含 GGA 通量散度）；LDA 的 nspin=1 走上面的 None 早退。
        "vxc_spin": None if potential is None else np.asarray(potential, dtype=np.float64),
        "wfc": generation["wfc"],
        "grid_g_cart": np.asarray(pws["g_cart"], dtype=np.float64),
        "grid_shape": tuple(int(value) for value in pws["grid_shape"]),
        "volume": float(session.volume),
    }
