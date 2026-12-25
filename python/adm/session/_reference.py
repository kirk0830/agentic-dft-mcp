"""参考 SCF 环：T4/T5a 原语 + :mod:`._warmstart` 的**可选组合**（ADR-0039:126-127）。

本模块镜像 :func:`adm.scf.driver.run` 的控制流（``nspin ∈ {1, 2}`` ×
``xc ∈ {lda_pz, pbe}`` / 无对称），把 ``adm.session`` 已逐个暴露的原语按同一顺序串起来，供常规快跑
与对 oracle 的容差对照::

    setup → allocate_* → init_rho_from_atomic
    [每代：calc_vh_vloc_vxc(逐通道) → potential_grid → solve_warm(逐通道逐 k) → calc_occupation
           → accumulate_rho → calc_energy → calc_drho → check_rho_e_conv → mix_rho(总密度/磁矩两路)]
    → fill_forces_staging 期已备的 D-staging → Session.forces

**它不是产品入口、不是隐藏 monolith**（ADR-0039:126）：原语始终逐个可见（``eigensolve`` /
``hpsi`` / ``rayleigh_ritz`` / ``init_*`` / ``set_*`` / ``calc_*`` / ``mix_rho`` / ``solve_warm``…），agent 可
完全绕过本模块逐轮自己编排（见 ``.qoder/docs/design/agent-scf-orchestration.md``）。本模块只做"串步骤"：
数值一律复用 ``adm.scf`` 既有实现与 T5a 填充/归约原语（ADR-0019 戒重复），禁 fusion、禁 ng×ng。
本征阈值调度（ADR-0083 D8/D11）也在此串进循环：每代 ``dr2 = calc_density_residual_energy`` →
``ethr = get_davidson_conv_thr(ethr_prev, dr2, n_electrons, floor=SCF_SCHEDULE_FLOOR)`` →
``solve_warm(energy_tolerance=ethr)``，``ethr_prev`` 是循环局部值（锚值 = ``energy_tolerance``
入参，只收紧不放宽；下限 :data:`adm.scf.schedule.SCF_SCHEDULE_FLOOR` = 5e-12 Ha，避开冻结
Davidson 秩亏护栏）——本模块因此也是 agent 可读的编排提示词（F-ORCH affordance）。

**自旋**（``nspin=2``，ADR-0032）：驻留面的 ``vxc_grid()`` / ``wfc(ik)`` 是**单通道槽**，故两通道
顺序求解——每通道先写自己那道的 ``v_xc^σ``（``calc_vh_vloc_vxc`` 的 ``spin_index``）再 ``solve_warm``，
本征矢/本征值由本模块的 caller-owned 容器跨代携带；占据一次求根（共享 Fermi 能级）、密度按
``[ispin][ik]`` 累加成 ``(npt, nspin)``；混合走**两路**（总密度 α、磁矩 α）后按
``_split_density_by_magnetization`` 重组（与 ``driver._driver`` 同一记账）。

**力**（自旋）：``context_forces`` 的占据带是**每 k 一维拼接**口径（KB 项对占据线性）。驻留
``wfc(ik)`` 的容量在 SCF 期等于求解带数，放不下两通道拼接行，故收敛后**重调**
``allocate_eigensolve(2·nband)`` 再把两通道占据带拼成前缀（其余行补零）、占据拼接后调同一
``session.forces``——零填充行不进 ``occupied`` 前缀，力核行为与 ``driver._assemble_force_bands``
逐位同源。

``run`` 是冻结的 oracle（F-SEAM(i)，**数值语义**一字不改——改名波次 R1 只改名字，ADR-0024 增补）〔部分豁免 by ADR-0083 D11，2026-12-25：本征收敛行为故意变更，vs-HEAD 逐位不变量废〕；
这里只**只读 import** 它的纯函数/常量
（结果装配、Ewald 拆分、带数策略、密度拆分、自旋残差、初猜播种、XC 注入解析），SCF 循环本体是
驻留原语的组合。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from adm import _core
from adm.scf.davidson import (
    DEFAULT_ENERGY_TOLERANCE,
    DEFAULT_EXPANSION_FACTOR,
    DEFAULT_MAX_ITERATIONS,
    DEFAULT_RESIDUAL_TOLERANCE,
)
from adm.scf.ewald import _select_alpha
from adm.scf.driver._density import _split_density_by_magnetization
from adm.scf.driver._matrixfree import _eigen_info, _summarize_eigen
from adm.scf.driver._result import _assemble_result
from adm.scf.driver._setup import (
    DEFAULT_NBAND_SMEARING_FACTOR,
    _check_spin_seeding,
)
from adm.scf.schedule import SCF_SCHEDULE_FLOOR, get_davidson_conv_thr

from ._evals_batch import read_evals_batch
from ._layout import density_rows, gather_rows, mesh_point_count, scatter_rows
from ._prep import (
    _species_atom_charges,
    calc_vnn,
    estimate_nbands,
    generate_gbas_k,
    make_mp_kmesh,
    read_upf,
)
from ._reduce import (
    accumulate_rho,
    calc_density_residual_energy,
    calc_energy,
    calc_drho,
    calc_occupation,
    check_rho_e_conv,
    mix_rho,
)
from ._reference_spin import (
    _initial_spin_density,
    _push_concatenated_bands,
    _run_generation_spin,
    _spin_force_occupations,
    _stress_fields,
)
from ._staging import (
    _mapping_channels,
    _species_mapping,
    calc_vh_vloc_vxc,
    fill_forces_staging,
    init_gplusk_ekin_kb,
    init_pwproj_tables,
    init_rho_from_atomic,
)
from ._warmstart import init_wfc, solve_warm

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

    from ._atomic_radial_mapping import AtomicRadialFlattenedMapping
    from ._facade import Session

#: 本参考环支持的物理范围（``nspin`` / ``xc``）：超出即 ``NotImplementedError``。
SUPPORTED_NSPIN = (1, 2)
SUPPORTED_XC = ("lda_pz", "pbe")


def _check_reference_supported(config: dict) -> None:
    """本参考环的物理边界：``nspin ∈ {1, 2}`` × ``xc ∈ {lda_pz, pbe}``（对称约化仍未接入）。"""
    if int(config["nspin"]) not in SUPPORTED_NSPIN:
        raise NotImplementedError(
            f"reference_scf 只实现 nspin∈{SUPPORTED_NSPIN}（收到 {config['nspin']}）"
        )
    if str(config["xc"]) not in SUPPORTED_XC:
        raise NotImplementedError(
            f"reference_scf 只实现 xc∈{SUPPORTED_XC}（收到 {config['xc']!r}）"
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


def _flat_angular(mapping: AtomicRadialFlattenedMapping) -> NDArray[np.int32]:
    """从 mapping 显式派生逐**原子**投影子角动量平铺（``natom=1`` 喂 ``allocate_kb`` 得全系统列秩）。

    ``allocate_kb`` 的秩 = ``natom · Σ_l channel_l·(2l+1)``；多物种的逐原子投影子数可以不同
    （Si: 1+3、C: 2+6），故按 mapping 的 (ityp, iat) 聚簇序（``atoms_per_type``，原子全局升序）
    逐原子平铺该物种的通道 l 表（``_mapping_channels``：l 升序，每 l 重复 ``nrdl`` 次），
    ``natom`` 取 1，秩恰是全部列数和。输出与旧隐式平铺逐位相同（升序 β 袋同序同值）。
    """
    parts: list[NDArray[np.int32]] = []
    for ityp in range(mapping.ntyp):
        channel_l = np.asarray(_mapping_channels(mapping, ityp)[0], dtype=np.int32)
        parts.append(np.tile(channel_l, int(mapping.atoms_per_type[ityp])))
    return np.concatenate(parts)


def _stage(
    session: Session,
    config: dict,
    *,
    energy_tolerance: float,
    residual_tolerance: float,
    max_eigen_iterations: int,
    expansion_factor: int,
    use_nlcc: bool,
    smearing_sigma: float,
    smearing_method: str,
    nband: int | None,
    nband_smearing_factor: float,
) -> dict:
    """备料一次：setup + 四组 prepare + 静态填表 + 初始 ρ，返回逐代不变的部分。

    与 ``run`` 的 setup 段同源：五个**备料原语**（``_prep``）逐个调用——``read_upf``（赝势袋）、
    ``make_mp_kmesh``（全 MP 网格）、``generate_gbas_k``（G 球）、``calc_vnn``（离子静电能）、
    ``estimate_nbands``（带数策略 + 容量守卫）。它们都是既有核的薄包装（禁 fusion、禁复制公式），
    故此处的数值与逐位不变；返回的 dict 是 caller-owned plain data（不捆绑行为）。
    """
    nspin = int(config["nspin"])
    xc = str(config["xc"])
    species = [read_upf(path)[0] for path in config["pp_paths"]]
    kpoints, _ = make_mp_kmesh(config["cell"], config["kmesh"])
    positions = np.asarray(config["atom_positions"], dtype=np.float64)
    species_index = np.asarray(config["species_index"], dtype=np.int32)
    kweights = np.asarray(kpoints["weights"], dtype=np.float64)
    angular_by_species = _angular_by_species(species)
    mapping = _species_mapping(species, species_index)
    presence = np.array(
        [1 if pseudopotential["nlcc"] is not None else 0 for pseudopotential in species],
        dtype=np.uint8,
    )
    atom_charges = _species_atom_charges(species, species_index)
    cutoff_rho_hartree = 4.0 * float(config["cutoff_hartree"])
    ewald_energy, _ = calc_vnn(
        config["cell"], positions, atom_charges, cutoff_rho_hartree
    )
    number_of_electrons = float(atom_charges.sum())
    pws = generate_gbas_k(config["cell"], config["cutoff_hartree"], kpoints["k_cart"])[0]["pws"]
    _check_spin_seeding(nspin, config.get("initial_magnetization"), atom_charges)

    session.setup(np.asarray(config["cell"]).ravel(), config["cutoff_hartree"], kpoints["k_cart"])
    if int(session.nk) != len(kpoints["k_cart"]):
        raise ValueError(f"session.nk {int(session.nk)} != kpoints {len(kpoints['k_cart'])}")
    spheres = [{"ng": int(session.wave_count(ik))} for ik in range(int(session.nk))]
    band_plan, _ = estimate_nbands(
        number_of_electrons,
        nspin=nspin,
        smearing_sigma=smearing_sigma,
        nband=nband,
        smearing_factor=nband_smearing_factor,
        k_bases=spheres,
        k_cart=kpoints["k_cart"],
    )
    band_count = band_plan["nband"]
    number_of_occupied = band_plan["number_of_occupied"]

    session.allocate_eigensolve(band_count, expansion_factor)
    session.allocate_kb(_flat_angular(mapping), 1)
    session.allocate_rho()
    session.allocate_potential()
    session.allocate_forces(
        positions.shape[0],
        angular_by_species,
        [int(pseudopotential["mesh"]["r"].size) for pseudopotential in species],
        presence,
        species_index,
        cutoff_rho_hartree,
    )
    fill_forces_staging(session, species, species_index, positions)
    # 三轨（threads 25d-3b / MPI 25e-1b / GPU 25e-2b）应力/力径向表消费 pwproj F 组：参考环
    # 也须备好 F 组 A 路线表，调用序 allocate_forces → allocate_pwproj（本函数内）→ allocate_stress。
    # 25e-3b：参考环切驻留算 P（旧 Python 算 P 路径删除闭合）⇒ F 组表备料无条件化。
    init_pwproj_tables(session, species)
    init_gplusk_ekin_kb(session, species, species_index, positions, kpoints["k_cart"])
    has_core = use_nlcc and any(pseudopotential["nlcc"] is not None for pseudopotential in species)
    rho_core_grid = np.zeros(mesh_point_count(session)) if has_core else None
    init_rho_from_atomic(session, species, species_index, positions, rho_core_grid)
    wfc_seed: list[list[NDArray[np.complex128] | None]] = [
        [None] * int(session.nk) for _ in range(nspin)
    ]
    for ik in range(int(session.nk)):
        init_wfc(session, ik, band_count)
        guess = np.array(session.wfc(ik))
        for ispin in range(nspin):
            wfc_seed[ispin][ik] = guess.copy()
    staged = {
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
        "nspin": nspin,
        "xc": xc,
        "cutoff_hartree": float(config["cutoff_hartree"]),
        "volume": float(session.volume),
        "energy_tolerance": energy_tolerance,
        "residual_tolerance": residual_tolerance,
        "max_eigen_iterations": max_eigen_iterations,
        "expansion_factor": expansion_factor,
        "smearing_sigma": smearing_sigma,
        "smearing_method": smearing_method,
        "use_nlcc": use_nlcc,
        "rho_core_grid": rho_core_grid,
        "wfc_seed": wfc_seed,
        "rho_total_grid": gather_rows(
            np.asarray(session.rho_grid()), density_rows(session)
        ),
    }
    staged["rho_grid"] = (
        staged["rho_total_grid"] if nspin == 1 else _initial_spin_density(staged, config)
    )
    return staged


def _run_generation(
    session: Session,
    staged: dict,
    rho_grid: NDArray[np.float64],
    wfc_start=None,
    energy_tolerance: float | None = None,
) -> dict:
    """一代 SCF：势 → 逐 k 暖启动本征 → 占据 → 密度 → 能量 → 残差（顺序同 ``_driver``）。

    每步都是一次独立原语调用（禁 fusion）；``rho_grid`` 是本代**输入**密度（caller-owned），
    ``rho_new`` 是 caller-owned 新数组（混合历史只引用不改写，故每代新数组）。
    ``energy_tolerance`` 是本代 Davidson 的 ``|Δε|`` 门（ADR-0083 D11：主循环按 QE ethr 律逐代
    调度）；``None`` ⇒ 退回 ``staged["energy_tolerance"]`` 锚值（既有直接调用方兼容）。
    """
    if staged["nspin"] == 1:
        return _run_generation_single(session, staged, rho_grid, energy_tolerance)
    return _run_generation_spin(session, staged, rho_grid, wfc_start, energy_tolerance)


def _run_generation_single(
    session: Session,
    staged: dict,
    rho_grid: NDArray[np.float64],
    energy_tolerance: float | None = None,
) -> dict:
    """``nspin=1`` 一代 SCF（既有路径逐位不变：单通道驻留视图 + LDA/GGA 单势）。"""
    species = staged["species"]
    species_index = staged["species_index"]
    positions = staged["positions"]
    rho_core_grid = staged["rho_core_grid"]
    rho_xc_total, exc_grid, vxc_single = calc_vh_vloc_vxc(
        session,
        rho_grid,
        species,
        species_index,
        positions,
        rho_core_grid,
        xc=staged["xc"],
    )
    session.potential_grid()
    solver_tolerance = (
        float(staged["energy_tolerance"])
        if energy_tolerance is None
        else float(energy_tolerance)
    )
    eigen_infos = []
    for ik in range(int(session.nk)):
        _evals, status, _used_rr, converged, residual_norms, niter = solve_warm(
            session,
            ik,
            nband=staged["nband"],
            energy_tolerance=solver_tolerance,
            residual_tolerance=staged["residual_tolerance"],
            max_iterations=staged["max_eigen_iterations"],
            expansion_factor=staged["expansion_factor"],
            fetch_evals=False,  # join 点一次批量取全 k（ADR-0080 A4）
        )
        del status  # status 语义由 converged/NOT_CONVERGED 标志（_eigen_info）如实承载
        eigen_infos.append(_eigen_info(converged, residual_norms, niter))
    evals_all = read_evals_batch(session, staged["nband"])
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
        evals_by_channel=[evals_all],  # 复用本代 join 批量值（nspin=1 单通道嵌套），免逐 k 重读
    )
    return {
        "evals": evals_all,
        "wfc": None,
        "occupations": occupations,
        "number_of_bands": number_of_bands,
        "fermi_energy": fermi_energy,
        "entropy": entropy,
        "rho_new": rho_new,
        # 单通道势 ``(npt, 1)``：nspin=1 的 GGA 应力取数面要用完整 ``v_xc``（含通量散度）；
        # LDA 的应力取数面返回 None（既有返回契约不变），故这里只留数据、不改任何数值路径。
        "vxc_spin": vxc_single,
        "terms": terms,
        "drho": calc_drho(session, rho_new, rho_grid, staged["number_of_electrons"]),
        "eigen": _summarize_eigen(eigen_infos),
    }


def _alpha(session: Session) -> float:
    """Ewald 分裂参数：与能量侧同一规则 ``_select_alpha(ΣZ, √(2·cutoff_rho_hartree))``。

    〔superseded by ADR-0030 A2，2026-12-13：旧陈述写的 ``√(2·4·cutoff_ρ)`` 把 NCPP 约定的
    4×（密度截断 = 4·波函数截断）**又乘了一次**——``forces_cutoff_rho_hartree`` 本身已是密度截断
    （输入制备层只施加一次），下游 convention-agnostic。双重套用会选到 α=2.9 而力核仍按
    g_max=√(2·cutoff_ρ) 截断 ⇒ 落进 (2.9, 8) 坏对，非对称几何力带 ~2e-3 截断误差。
    Si 体系正确值为 (α, g_max) = (0.8, 8)，与 ``ewald.py`` 能量侧同参数对。〕
    """
    charges = np.asarray(session.charges())
    return _select_alpha(
        float(np.sum(charges)), np.sqrt(2.0 * float(session.forces_cutoff_rho_hartree))
    )


def _calc_forces(session: Session, staged: dict, generation: dict) -> NDArray[np.float64]:
    """收敛态 Hellmann-Feynman 力：把最后一代 ``ρ_out`` 写回驻留 real-space 密度后调原语。

    ``run`` 的力取最后一代 ``ρ_out``（不是返回的 ``ρ_in``），``v_xc`` 取最后一代 staging
    的驻留视图；Ewald 分裂参数按能量侧同一规则（``_select_alpha``）显式给出。
    """
    rho_out = np.asarray(generation["rho_new"], dtype=np.float64)
    total = rho_out if rho_out.ndim == 1 else rho_out.sum(axis=-1)
    session.push_rho_grid(scatter_rows(total, density_rows(session), mesh_point_count(session)))
    alpha = _alpha(session)
    if staged["nspin"] == 1:
        occupations = [
            np.asarray(values)[: int(count)]
            for values, count in zip(generation["occupations"], generation["number_of_bands"])
        ]
    else:
        session.push_vxc_grid(
            scatter_rows(
                np.asarray(generation["vxc_spin"], dtype=np.float64).mean(axis=-1),
                density_rows(session),
                mesh_point_count(session),
            )
        )
        _push_concatenated_bands(session, staged, generation)
        occupations = _spin_force_occupations(generation)
    status, forces = session.forces(
        staged["species_index"],
        staged["angular_by_species"],
        staged["presence"],
        occupations,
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
    residual_tolerance: float = DEFAULT_RESIDUAL_TOLERANCE,
    max_eigen_iterations: int = DEFAULT_MAX_ITERATIONS,
    expansion_factor: int = DEFAULT_EXPANSION_FACTOR,
    nband: int | None = None,
    nband_smearing_factor: float = DEFAULT_NBAND_SMEARING_FACTOR,
) -> dict:
    """跑一次参考 SCF 环（``nspin ∈ {1, 2}`` × ``xc ∈ {lda_pz, pbe}`` / 无对称），返回与
    ``run`` 同形的收敛量 dict。

    Args
        session: 调用方持有的 :class:`adm.session.Session`（backend 透传：threads 与 M3b 的 mpi
            同一原语面，本函数不感知差异——它只调 transport-agnostic 原语与 ``push_*`` 写点）。
            本函数自行 ``setup`` + ``allocate_*`` 并消耗它；生命周期仍归调用方，``clean()`` 不由
            本函数调用。
        config: :func:`adm.scf.input.prepare_input` 的归一化输出（Bohr / Hartree）。赝势路径由
            ``config["pp_paths"]`` 逐物种读入。
        max_iter / tol_drho / tol_energy / mix_method / mix_alpha / history_size / use_nlcc /
            smearing_sigma / smearing_method / nband / nband_smearing_factor: 语义与
            :func:`adm.scf.driver.run` 的同名参数一致（同一批 ``adm.scf`` 纯函数/常量）。
        energy_tolerance / residual_tolerance / max_eigen_iterations / expansion_factor: 传给
            Davidson 的逐带能量阈值 / 真残差范数阈值（ADR-0083 D1/D10）/ 迭代上限 / 子空间倍数
            （缺省 = :func:`adm.scf.davidson.davidson` 的缺省）。``energy_tolerance`` 是
            **首轮锚值**（``ethr_prev`` 初值）：每代另按 QE ``ethr`` 律
            （:func:`adm.scf.schedule.get_davidson_conv_thr`，下限
            :data:`adm.scf.schedule.SCF_SCHEDULE_FLOOR`）从
            :func:`adm.session.calc_density_residual_energy` 的 ``dr2`` 单调收紧下一轮
            ``energy_tolerance``；``residual_tolerance`` 保持静态可达档不联动（ADR-0083
            D8/D11）。用 **对本模块逐轮原语编排** 复现同一 schedule 见
            ``tests/python/test_session/test_reference/test_primitive_independence.py``。

    Returns
        与 ``run`` 同键的 dict（能量项/自由能/熵/Fermi 能/力/逐 k 本征值与占据/drho 轨迹/
        迭代数/收敛位/电荷/末代输入密度/电子数/pws/config）。迭代数可与 oracle 不同，收敛量
        （能量、力、电荷、drho）在容差内一致。**自旋或 GGA** 时另附只读诊断键 ``stress_fields``
        （收敛态 per-channel 密度 / ``v_xc`` / 波函数 / 全网格谱入参，供应力取数；
        ``nspin=1`` 的 LDA 不附此键，既有返回契约逐键不变）。

    Raises
        NotImplementedError: ``config`` 的 ``nspin`` / ``xc`` 超出 :data:`SUPPORTED_NSPIN` /
            :data:`SUPPORTED_XC`。
        ValueError: 带数/容量不合法（复用 ``run`` 的同一批校验），或 ``session.forces`` 失败。
    """
    _check_reference_supported(config)
    if int(max_iter) < 1:
        raise ValueError(f"max_iter 至少为 1（收到 {max_iter}）")
    staged = _stage(
        session,
        config,
        energy_tolerance=energy_tolerance,
        residual_tolerance=residual_tolerance,
        max_eigen_iterations=max_eigen_iterations,
        expansion_factor=expansion_factor,
        use_nlcc=use_nlcc,
        smearing_sigma=smearing_sigma,
        smearing_method=smearing_method,
        nband=nband,
        nband_smearing_factor=nband_smearing_factor,
    )
    nspin = staged["nspin"]
    rho_grid = staged["rho_grid"]
    history = []
    history_spin = []
    drho_history = []
    energy_history = []
    previous_free_energy = None
    generation = None
    wfc_start = None
    # 自适应本征阈值（ADR-0083 D8/D11）：ethr_prev 同 previous_free_energy/history 是循环局部值；
    # 首轮锚值 = ``energy_tolerance`` 入参，每代由 dr2 经 QE ethr 律只收紧。
    ethr_prev = float(staged["energy_tolerance"])
    for _iteration in range(1, int(max_iter) + 1):
        generation = _run_generation(session, staged, rho_grid, wfc_start, ethr_prev)
        drho_history.append(generation["drho"])
        energy_history.append(generation["terms"]["energy"])
        # dr2 = E_H[ρ_out − ρ_in]（总密度口径；自旋磁化分量 λ=1 项延后登记），喂 QE ethr 律。
        dr2 = calc_density_residual_energy(session, generation["rho_new"], rho_grid)
        ethr_prev = get_davidson_conv_thr(
            ethr_prev, dr2, staged["number_of_electrons"], floor=SCF_SCHEDULE_FLOOR
        )
        free_energy = generation["terms"]["free_energy"]
        converged = check_rho_e_conv(
            generation["drho"], free_energy, previous_free_energy, tol_drho, tol_energy
        )
        previous_free_energy = free_energy
        if converged:
            break
        if nspin == 1:
            rho_grid, history = mix_rho(
                generation["rho_new"], rho_grid, history, mix_method, mix_alpha, history_size
            )
        else:
            total_next, history = mix_rho(
                generation["rho_total_new"],
                generation["rho_total_in"],
                history,
                mix_method,
                mix_alpha,
                history_size,
            )
            moment_next, history_spin = mix_rho(
                generation["moment_new"],
                generation["moment_in"],
                history_spin,
                mix_method,
                mix_alpha,
                history_size,
            )
            rho_grid = _split_density_by_magnetization(total_next, moment_next, nspin)
        wfc_start = generation["wfc"]
    forces = _calc_forces(session, staged, generation)
    total = np.asarray(rho_grid, dtype=np.float64)
    total = total if total.ndim == 1 else total.sum(axis=-1)
    rho_spin = None if nspin == 1 else np.asarray(rho_grid, dtype=np.float64)
    total_moment = (
        0.0
        if rho_spin is None
        else float(
            float(session.volume)
            / float(mesh_point_count(session))
            * np.sum(rho_spin[..., 0] - rho_spin[..., 1])
        )
    )
    result = _assemble_result(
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
            float(session.volume) / float(mesh_point_count(session)) * np.sum(total)
        ),
        total,
        staged["number_of_electrons"],
        staged["pws"],
        config,
        nspin,
        int(session.nk) == 1,
        rho_spin,
        total_moment,
        {"eigen": generation.get("eigen")},
    )
    # 应力取数面必须与驻留 ``rho_grid()`` 同一态：``_calc_forces`` 写回的是最后一代 ``ρ_out``，
    # 故这里传 ``generation["rho_new"]``（不是主循环的 ``ρ_in``）——两项取数面自洽，不混两代密度。
    fields = _stress_fields(session, staged, generation, generation["rho_new"])
    if fields is not None:
        result["stress_fields"] = fields
    return result
