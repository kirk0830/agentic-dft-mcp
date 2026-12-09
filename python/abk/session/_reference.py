"""参考 SCF 环：T4/T5a 原语 + :mod:`._warmstart` 的**可选组合**（ADR-0039:126-127）。

本模块镜像 :func:`abk.scf.run_scf.run_scf` 的控制流（nspin=1 / LDA-PZ / 无对称），把
``abk.session`` 已逐个暴露的原语按同一顺序串起来，供常规快跑与对 oracle 的容差对照：:

    setup → prepare_* → fill_initial_rho
    [每代：fill_potential → potential_grid → solve_warm(逐 k) → calc_occupation_resident
           → accumulate_rho → assemble_energy → calc_drho → check_convergence → mix_step]
    → fill_forces_staging 期已备的 D-staging → Session.forces

**它不是产品入口、不是隐藏 monolith**（ADR-0039:126）：原语始终逐个可见（``eigensolve`` /
``hpsi`` / ``rayleigh_ritz`` / ``fill_*`` / ``calc_*`` / ``mix_step`` / ``solve_warm``…），agent 可
完全绕过本模块逐轮自己编排（见 ``docs/design/agent-scf-orchestration.md``）。本模块只做"串步骤"：
数值一律复用 ``abk.scf`` 既有实现与 T5a 填充/归约原语（ADR-0019 戒重复），禁 fusion、禁 ng×ng。

``run_scf`` 是冻结的 oracle（F-SEAM(i)，一字不改）；这里只**只读 import** 它的纯函数/常量
（结果装配、Ewald 拆分、带数策略），SCF 循环本体是驻留原语的组合。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from abk import _core
from abk.io import read_upf
from abk.scf.davidson import (
    DEFAULT_ENERGY_TOLERANCE,
    DEFAULT_EXPANSION_FACTOR,
    DEFAULT_MAX_ITERATIONS,
)
from abk.scf.ewald import _select_alpha, calc_ewald_energy
from abk.scf.kpoints import enumerate_kpoints
from abk.scf.planewave import enumerate_planewaves
from abk.scf.run_scf._result import _assemble_result
from abk.scf.run_scf._setup import (
    DEFAULT_NBAND_SMEARING_FACTOR,
    _calc_number_of_bands,
    _check_number_of_bands,
    _check_occupied_bands,
    _setup_ewald,
)

from ._layout import density_rows, gather_rows, mesh_point_count
from ._reduce import (
    accumulate_rho,
    assemble_energy,
    calc_drho,
    calc_occupation_resident,
    check_convergence,
    mix_step,
)
from ._staging import fill_band_cache, fill_forces_staging, fill_initial_rho, fill_potential
from ._warmstart import seed_initial_guess, solve_warm

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

    from ._facade import Session


def _check_reference_supported(config: dict) -> None:
    """本参考环的物理边界：``nspin=1`` / ``lda_pz``（自旋、GGA、对称约化的驻留形状是后续卡）。"""
    if int(config["nspin"]) != 1:
        raise NotImplementedError(
            f"reference_scf 只实现 nspin=1（收到 {config['nspin']}）：自旋驻留环是后续卡"
        )
    if str(config["xc"]) != "lda_pz":
        raise NotImplementedError(
            f"reference_scf 只实现 lda_pz（收到 {config['xc']!r}）：GGA 驻留环是后续卡"
        )


def _angular_by_species(species: Sequence[dict]) -> list[NDArray[np.int32]]:
    """逐物种投影子角动量序列（``kb`` 与力的 D-staging 共用同一份 UPF 事实）。"""
    return [
        np.array(
            [int(beta["angular_momentum"]) for beta in pseudopotential["nonlocal"]["beta"]],
            dtype=np.int32,
        )
        for pseudopotential in species
    ]


def _flat_angular(angular_by_species: Sequence[NDArray[np.int32]], species_index) -> NDArray[np.int32]:
    """逐**原子**投影子角动量平铺（``natom=1`` 喂 ``prepare_kb`` 得到全系统 KB 列秩）。

    ``prepare_kb`` 的秩 = ``natom · Σ_l channel_l·(2l+1)``；多物种的逐原子投影子数可以不同
    （Si: 1+3、C: 2+6），故把每个原子的角动量串起来、``natom`` 取 1，秩恰是全部列数和。
    """
    index = np.asarray(species_index)
    return np.concatenate([angular_by_species[int(kappa)] for kappa in index])


def _stage(
    session: Session,
    config: dict,
    *,
    energy_tolerance: float,
    max_eigen_iterations: int,
    expansion_factor: int,
    use_nlcc: bool,
    smearing_sigma: float,
    smearing_method: str,
    nband: int | None,
    nband_smearing_factor: float,
) -> dict:
    """备料一次：setup + 四组 prepare + 静态填表 + 初始 ρ，返回逐代不变的部分。

    与 ``run_scf`` 的 setup 段同源：k 点/Ewald/带数策略复用其纯函数，几何与赝势事实只读
    ``read_upf``/``enumerate_planewaves``。返回的 dict 是 caller-owned plain data（不捆绑行为）。
    """
    species = [read_upf(path) for path in config["pp_paths"]]
    pws = enumerate_planewaves(config["cell"], config["cutoff_hartree"])
    kpoints = enumerate_kpoints(config["kmesh"], pws["reciprocal"])
    positions = np.asarray(config["atom_positions"], dtype=np.float64)
    species_index = np.asarray(config["species_index"], dtype=np.int32)
    kweights = np.asarray(kpoints["weights"], dtype=np.float64)
    angular_by_species = _angular_by_species(species)
    presence = np.array(
        [1 if pseudopotential["nlcc"] is not None else 0 for pseudopotential in species],
        dtype=np.uint8,
    )
    ewald_energy, atom_charges = _setup_ewald(
        config, positions, species, species_index, calc_ewald_energy
    )
    number_of_electrons = float(atom_charges.sum())
    cutoff_rho_hartree = 4.0 * float(config["cutoff_hartree"])

    session.setup(np.asarray(config["cell"]).ravel(), config["cutoff_hartree"], kpoints["k_cart"])
    if int(session.nk) != len(kpoints["k_cart"]):
        raise ValueError(f"session.nk {int(session.nk)} != kpoints {len(kpoints['k_cart'])}")
    spheres = [{"ng": int(session.map_wave(ik).ngmax)} for ik in range(int(session.nk))]
    number_of_occupied = _check_occupied_bands(
        number_of_electrons, spheres, kpoints, 1, smearing_sigma
    )
    band_count = _calc_number_of_bands(
        number_of_electrons, smearing_sigma, nband, nband_smearing_factor, 1
    )
    _check_number_of_bands(band_count, spheres, number_of_occupied, kpoints)

    session.prepare_eigensolve(band_count, expansion_factor)
    session.prepare_kb(_flat_angular(angular_by_species, species_index), 1)
    session.prepare_rho()
    session.prepare_potential()
    session.prepare_forces(
        positions.shape[0],
        angular_by_species,
        [int(pseudopotential["mesh"]["r"].size) for pseudopotential in species],
        presence,
        species_index,
        cutoff_rho_hartree,
    )
    fill_forces_staging(session, species, species_index, positions)
    fill_band_cache(session, species, species_index, positions, kpoints["k_cart"])
    has_core = use_nlcc and any(pseudopotential["nlcc"] is not None for pseudopotential in species)
    rho_core_grid = np.zeros(mesh_point_count(session)) if has_core else None
    fill_initial_rho(session, species, species_index, positions, rho_core_grid)
    for ik in range(int(session.nk)):
        seed_initial_guess(session, ik, band_count)
    return {
        "pws": pws,
        "kpoints": kpoints,
        "kweights": kweights,
        "species": species,
        "species_index": species_index,
        "positions": positions,
        "angular_by_species": angular_by_species,
        "presence": presence,
        "ewald_energy": ewald_energy,
        "atom_charges": atom_charges,
        "number_of_electrons": number_of_electrons,
        "number_of_occupied": number_of_occupied,
        "nband": band_count,
        "energy_tolerance": energy_tolerance,
        "max_eigen_iterations": max_eigen_iterations,
        "expansion_factor": expansion_factor,
        "smearing_sigma": smearing_sigma,
        "smearing_method": smearing_method,
        "rho_core_grid": rho_core_grid,
        "rho_grid": gather_rows(
            np.asarray(session.rho_grid()), density_rows(session)
        ),
    }


def _run_generation(
    session: Session, staged: dict, rho_grid: NDArray[np.float64]
) -> dict:
    """一代 SCF：势 → 逐 k 暖启动本征 → 占据 → 密度 → 能量 → 残差（顺序同 ``_driver``）。

    每步都是一次独立原语调用（禁 fusion）；``rho_grid`` 是本代**输入**密度（caller-owned），
    ``rho_new`` 是 caller-owned 新数组（混合历史只引用不改写，故每代新数组）。
    """
    species = staged["species"]
    species_index = staged["species_index"]
    positions = staged["positions"]
    rho_core_grid = staged["rho_core_grid"]
    rho_total = (
        np.asarray(rho_grid) if rho_core_grid is None else np.asarray(rho_grid) + rho_core_grid
    )
    fill_potential(session, rho_grid, species, species_index, positions, rho_core_grid)
    session.potential_grid()
    evals_all = [
        solve_warm(
            session,
            ik,
            nband=staged["nband"],
            energy_tolerance=staged["energy_tolerance"],
            max_iterations=staged["max_eigen_iterations"],
            expansion_factor=staged["expansion_factor"],
        )[0]
        for ik in range(int(session.nk))
    ]
    occupations, number_of_bands, fermi_energy, entropy = calc_occupation_resident(
        session,
        staged["kweights"],
        staged["number_of_electrons"],
        staged["smearing_sigma"],
        evals_all,
        staged["smearing_method"],
    )
    rho_new = accumulate_rho(session, occupations, staged["kweights"])
    terms = assemble_energy(
        session,
        occupations,
        staged["kweights"],
        staged["ewald_energy"],
        entropy,
        staged["smearing_sigma"],
        rho_val_grid=rho_grid,
        rho_total_grid=rho_total,
        number_of_bands=number_of_bands,
    )
    return {
        "evals": evals_all,
        "occupations": occupations,
        "number_of_bands": number_of_bands,
        "fermi_energy": fermi_energy,
        "entropy": entropy,
        "rho_new": rho_new,
        "terms": terms,
        "drho": calc_drho(session, rho_new, rho_grid, staged["number_of_electrons"]),
    }


def _calc_forces(session: Session, staged: dict, generation: dict) -> NDArray[np.float64]:
    """收敛态 Hellmann-Feynman 力：把最后一代 ``ρ_out`` 写回驻留 real-space 密度后调原语。

    ``run_scf`` 的力取最后一代 ``ρ_out``（不是返回的 ``ρ_in``），``v_xc`` 取最后一代 staging
    的驻留视图；Ewald 分裂参数按能量侧同一规则（``_select_alpha``）显式给出。
    """
    session.push_rho_grid(gather_rows(generation["rho_new"], density_rows(session)))
    charges = np.asarray(session.charges())
    alpha = _select_alpha(
        float(np.sum(charges)), np.sqrt(2.0 * 4.0 * float(session.forces_cutoff_rho_hartree))
    )
    status, forces = session.forces(
        staged["species_index"],
        staged["angular_by_species"],
        staged["presence"],
        [
            np.asarray(values)[: int(count)]
            for values, count in zip(generation["occupations"], generation["number_of_bands"])
        ],
        staged["kweights"],
        alpha,
    )
    if status != _core.binding.ForcesStatus.OK:
        raise RuntimeError(f"session.forces 失败：{status}")
    return np.asarray(forces)


def reference_scf(
    session: Session,
    config: dict,
    *,
    max_iter: int = 100,
    tol_drho: float = 1e-8,
    tol_energy: float = 1e-8,
    mix_method: str = "pulay",
    mix_alpha: float = 0.4,
    history_size: int = 8,
    use_nlcc: bool = True,
    smearing_sigma: float = 0.0,
    smearing_method: str = "fermi-dirac",
    energy_tolerance: float = DEFAULT_ENERGY_TOLERANCE,
    max_eigen_iterations: int = DEFAULT_MAX_ITERATIONS,
    expansion_factor: int = DEFAULT_EXPANSION_FACTOR,
    nband: int | None = None,
    nband_smearing_factor: float = DEFAULT_NBAND_SMEARING_FACTOR,
) -> dict:
    """跑一次参考 SCF 环（nspin=1 / LDA-PZ / 无对称），返回与 ``run_scf`` 同形的收敛量 dict。

    Args
        session: 调用方持有的 :class:`abk.session.Session`（backend 透传：threads 与 M3b 的 mpi
            同一原语面，本函数不感知差异——它只调 transport-agnostic 原语与 ``push_*`` 写点）。
            本函数自行 ``setup`` + ``prepare_*`` 并消耗它；生命周期仍归调用方，``clean()`` 不由
            本函数调用。
        config: :func:`abk.scf.input.prepare_input` 的归一化输出（Bohr / Hartree）。赝势路径由
            ``config["pp_paths"]`` 逐物种读入。
        max_iter / tol_drho / tol_energy / mix_method / mix_alpha / history_size / use_nlcc /
            smearing_sigma / smearing_method / nband / nband_smearing_factor: 语义与
            :func:`abk.scf.run_scf.run_scf` 的同名参数一致（同一批 ``abk.scf`` 纯函数/常量）。
        energy_tolerance / max_eigen_iterations / expansion_factor: 传给 Davidson 的逐带收敛
            阈值 / 迭代上限 / 子空间倍数（缺省 = :func:`abk.scf.davidson.davidson` 的缺省）。

    Returns
        与 ``run_scf`` 同键的 dict（能量项/自由能/熵/Fermi 能/力/逐 k 本征值与占据/drho 轨迹/
        迭代数/收敛位/电荷/末代输入密度/电子数/pws/config）。迭代数可与 oracle 不同，收敛量
        （能量、力、电荷、drho）在容差内一致。

    Raises
        NotImplementedError: ``config`` 的 ``nspin != 1`` 或 ``xc != "lda_pz"``。
        ValueError: 带数/容量不合法（复用 ``run_scf`` 的同一批校验），或 ``session.forces`` 失败。
    """
    _check_reference_supported(config)
    if int(max_iter) < 1:
        raise ValueError(f"max_iter 至少为 1（收到 {max_iter}）")
    staged = _stage(
        session,
        config,
        energy_tolerance=energy_tolerance,
        max_eigen_iterations=max_eigen_iterations,
        expansion_factor=expansion_factor,
        use_nlcc=use_nlcc,
        smearing_sigma=smearing_sigma,
        smearing_method=smearing_method,
        nband=nband,
        nband_smearing_factor=nband_smearing_factor,
    )
    rho_grid = staged["rho_grid"]
    history = []
    drho_history = []
    energy_history = []
    previous_free_energy = None
    generation = None
    for _iteration in range(1, int(max_iter) + 1):
        generation = _run_generation(session, staged, rho_grid)
        drho_history.append(generation["drho"])
        energy_history.append(generation["terms"]["energy"])
        free_energy = generation["terms"]["free_energy"]
        converged = check_convergence(
            generation["drho"], free_energy, previous_free_energy, tol_drho, tol_energy
        )
        previous_free_energy = free_energy
        if converged:
            break
        rho_grid, history = mix_step(
            generation["rho_new"], rho_grid, history, mix_method, mix_alpha, history_size
        )
    forces = _calc_forces(session, staged, generation)
    return _assemble_result(
        generation["terms"]["energy"],
        generation["terms"]["free_energy"],
        generation["entropy"],
        generation["fermi_energy"],
        generation["terms"],
        forces,
        generation["evals"],
        generation["occupations"],
        staged["kpoints"],
        drho_history,
        energy_history,
        converged,
        float(
            float(session.volume) / float(mesh_point_count(session)) * np.sum(np.asarray(rho_grid))
        ),
        np.asarray(rho_grid),
        staged["number_of_electrons"],
        staged["pws"],
        config,
        1,
        int(session.nk) == 1,
        None,
        0.0,
    )
