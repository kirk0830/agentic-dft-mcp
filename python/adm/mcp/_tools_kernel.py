"""MCP tool 族：热点核（11 个）——求解器、FFT 对、力、解析应力。

**薄包装纪律**（ADR-0042 D2）：入参只做"JSON → numpy/句柄"解析，数值全部由
:class:`adm.session.Session` 的方法或 :mod:`adm.session` 的自由函数给出。本层不加公式、不做 fusion
（三势不合并、密度不做隐式 k 求和）。

返回一律是**五要素 metadata**：成功时尽可能给"这一核产出的那个驻留场"的字段级快照
（:func:`adm.mcp._wiring.field_meta`，大数组只回句柄）；只有显式传了 caller-owned 输出数组时
才退化成 tool 级摘要（驻留槽没被写，读它反而是错的）。
"""

from __future__ import annotations

from time import perf_counter
from typing import Any

import numpy as np

from adm.scf.davidson import (
    DEFAULT_ENERGY_TOLERANCE,
    DEFAULT_EXPANSION_FACTOR,
    DEFAULT_MAX_ITERATIONS,
    DEFAULT_RESIDUAL_TOLERANCE,
)
from adm.scf.stress_analytic import ewald_reference
from adm.session import Session
from adm.session import calc_stress as stress_of
from adm.session import init_stress_staging
from adm.session._pwproj import pwproj_p_readable

from ._custom_act import (
    applied_block,
    awaiting_block,
    custom_items,
    resolve_contributions,
    structured_block,
    structured_items,
)
from ._data import exact_shape
from ._fields import spec_of_field
from ._performance import meter_for
from ._registry import RegistryError, make_handle
from ._values import BAD_ARGUMENT, force_wfc_kwargs, resolve_array, resolve_channels, resolve_kweights
from ._metadata import build_metadata, hint_entries
from ._wiring import (
    field_meta,
    materialise,
    occupations_of,
    resolve_artifact,
    session_of,
    status_block,
    tool_meta,
    wired,
)

__all__ = [
    "eigensolve",
    "hpsi",
    "rayleigh_ritz",
    "accept_wfc",
    "rho_from_wfc",
    "potential_grid",
    "grid_to_g",
    "g_to_grid",
    "forces",
    "calc_stress",
    "pwproj",
]


def _band_count(session: object, nband: int | None) -> int:
    """带数缺省 = 该会话 ``allocate_eigensolve`` 时定下的 ``nband``（不猜）。"""
    return int(session.nband) if not nband else int(nband)


def _operand(reference: object, session_id: str) -> np.ndarray | None:
    """原语操作数：驻留场句柄按该场布局行序取（threads 零拷贝视图即原切片），内联值直转。"""
    return resolve_array(reference, session_id, from_resident=True)


def _species_artifact(reference: object) -> object:
    """赝势入参：单个备料产物，或**逐物种**产物列表/元组（多物种 ``init_stress_staging`` 口径）。"""
    if isinstance(reference, (list, tuple)):
        return [resolve_artifact(item) for item in reference]
    return resolve_artifact(reference)


#: ``stress_state`` 里按"元素数组"解析的键（标量/元组键另处理）。
_STRESS_STATE_ARRAYS = ("rho_grid", "rho_spin_grid", "vxc_spin", "grid_g_cart")


def _stress_state_of(reference: object, session_id: str) -> dict | None:
    """``calc_stress`` 的自旋 / GGA 取数面：句柄图 → 精确的 numpy 场（形状/键不猜）。

    入参形是 ``run_to_convergence`` 回的 ``values.stress_state``（``buf://session/...`` 句柄
    或内联数组均可）：``nspin`` / ``xc`` / ``grid_shape`` 标量原样保留；``rho_grid`` /
    ``rho_spin_grid`` / ``vxc_spin`` / ``grid_g_cart`` 逐键解析；``wfc`` 与 ``occupations`` 是
    ``[ispin][ik]`` 的句柄嵌套，逐元素解析。``volume`` 不给（取 session 的驻留体积，避免与核
    求和域不一致）。``None`` 原样返回（= 既有 ``nspin=1`` / LDA 路径）。
    """
    if reference is None:
        return None
    state = dict(reference)
    for key in _STRESS_STATE_ARRAYS:
        if state.get(key) is not None:
            state[key] = _operand(state[key], session_id)
    for key in ("wfc", "occupations"):
        channels = state.get(key)
        if channels is not None:
            state[key] = [
                [_operand(item, session_id) for item in channel] for channel in channels
            ]
    state["nspin"] = int(state.get("nspin", 1))
    state["xc"] = str(state.get("xc", "lda_pz"))
    if state.get("grid_shape") is not None:
        state["grid_shape"] = tuple(
            int(value) for value in np.asarray(state["grid_shape"]).reshape(-1)
        )
    state.pop("volume", None)
    return state


def _field(tool: str, session_id: str, name: str, *, kpoint: int | None = None) -> dict:
    """字段级 metadata + 该工具的下一步可供性。"""
    record = field_meta(tool, session_id, name, kpoint=kpoint)
    record["affordances"] = hint_entries(_NEXT.get(tool, ("inspect_field", "session_status")))
    return record


#: 每族产出的"下一步"（判据全在物理核里，这里只是导航）。
_NEXT: dict[str, tuple[str, ...]] = {
    "eigensolve": ("solve_warm", "calc_occupation", "inspect_field"),
    "hpsi": ("rayleigh_ritz", "inspect_field"),
    "rayleigh_ritz": ("accept_wfc", "calc_occupation", "inspect_field"),
    "accept_wfc": ("solve_warm", "eigensolve", "inspect_field"),
    "rho_from_wfc": ("accumulate_rho", "calc_drho", "inspect_field"),
    "potential_grid": ("solve_warm", "hpsi", "inspect_field"),
    "grid_to_g": ("calc_energy", "inspect_field"),
    "g_to_grid": ("calc_energy", "inspect_field"),
    "forces": ("symmetrize_forces", "calc_stress", "validate_forces_fd", "session_status"),
    "calc_stress": ("validate_stress_fd", "session_status"),
    "pwproj": ("inspect_field", "session_status"),
    "calc_density_residual_energy": ("get_davidson_conv_thr", "check_rho_e_conv"),
    "get_davidson_conv_thr": ("eigensolve", "solve_warm"),
}


@wired
def eigensolve(
    session_id: str,
    ik: int = 0,
    nband: int | None = None,
    energy_tolerance: float = DEFAULT_ENERGY_TOLERANCE,
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
    expansion_factor: int = DEFAULT_EXPANSION_FACTOR,
    max_subspace: int | None = None,
    residual_tolerance: float = DEFAULT_RESIDUAL_TOLERANCE,
    strategy: str = "canonical",
    kb_strategy: str = "box_uniform",
) -> dict:
    """见 ``adm.session.Session.eigensolve``（``strategy="box"`` 走 D7 盒 Davidson applier；Γ-only、``use_nlcc=False``、nspin=1 全门 / nspin=2 基本门）。

    ``diagnostics`` 把 ``status``（``ok`` / ``not_converged`` 等）、逐带 ``converged_per_band``
    与逐带真残差范数 ``residual_norms``（Hartree）交给 agent 自决下一步（续迭代/调容差/中止；
    ADR-0083 D3 F-ORCH：server 不硬报错、不自动续停）。
    """
    session = session_of(session_id)
    band = _band_count(session, nband)
    subspace = int(session.wave_count(int(ik))) if max_subspace is None else int(max_subspace)
    status, converged, niter, residual_norms = session.eigensolve(
        int(ik),
        band,
        float(energy_tolerance),
        int(max_iterations),
        int(expansion_factor),
        subspace,
        residual_tolerance=float(residual_tolerance),
        strategy=strategy,
        kb_strategy=kb_strategy,
    )
    record = _field("eigensolve", session_id, "evals", kpoint=int(ik))
    record["diagnostics"].update(
        status_block(
            status,
            niter=int(niter),
            nband=band,
            converged_bands=int(np.count_nonzero(converged)),
            converged_per_band=[bool(value) for value in np.asarray(converged).reshape(-1)],
            residual_norms=[float(value) for value in np.asarray(residual_norms).reshape(-1)],
            residual_tolerance=float(residual_tolerance),
            max_subspace=subspace,
        )
    )
    return record


#: phase 1 metadata 的下一步指引（card 语言：跑你自己的代码 → 提交贡献 → 再调 hpsi）。
_HPSI_CUSTOM_GUIDE = (
    "phase 1 已导出本表达式各项的操作数（diagnostics.custom_act.items[*].operands 的 transport "
    "描述符，attach 后只读）：在 agent 进程用自己的代码算贡献（(nband, ng_w(ik)) complex128，"
    "与 hpsi 输出同布局），再带 custom_contribution={项名: 句柄或内联/shm 载荷} 调一次 hpsi"
)


def _hpsi_record(session: object, session_id: str, ik: int, explicit: object) -> dict:
    """hpsi 的 metadata 基线：显式 ``result`` 时驻留槽没被写，只能回 tool 级摘要。"""
    if explicit is None:
        return _field("hpsi", session_id, "hpsi_apply", kpoint=int(ik))
    return tool_meta(
        "hpsi",
        Session.hpsi,
        session,
        session_id,
        quantity="hpsi_apply",
        symbol="Hψ",
        units="Hartree·系数",
        diagnostics={"nband": int(np.asarray(explicit).shape[0]), "wrote": "caller_owned"},
        handles={"hpsi_apply": materialise(session_id, "hpsi_apply", explicit)},
        actions=_NEXT["hpsi"],
    )


@wired
def hpsi(
    session_id: str,
    ik: int = 0,
    psi: Any = None,
    result: Any = None,
    custom_contribution: dict | None = None,
    strategy: str | None = None,
    kb_strategy: str = "box_uniform",
) -> dict:
    """见 ``adm.session.Session.hpsi``（含自定义项两轮协议与结构快路径；``strategy="box"`` 走自洽盒 Hψ，与自定义表达式二选一；Γ-only、``use_nlcc=False``、nspin=1 全门 / nspin=2 基本门）。

    表达式含 **``kind='custom'`` 代理项**（契约无 ``structure``）时本 tool 就是两轮协议的边界：

    - **phase 1**（``custom_contribution=None``）：内置项照常参考组合，每个代理项的操作数经
      bulk transport 导出，metadata ``status="awaiting_custom_contribution"`` +
      ``diagnostics.custom_act``（操作数描述符 + pending 视图 + 浮点口径）；
    - **phase 2**（``custom_contribution={项名: 句柄/内联/shm 载荷}``）：契约校验（shape / dtype /
      布局与单位声明）后按表达式项序左结合累加，metadata ``status="custom_contribution_applied"``。
      校验失败回同构 ``error.code="contract_violation"``，pending 保留可重交。

    表达式只有**结构快路径项**（契约带 ``structure``）时**单轮完成**：server 侧直接算
    ``table(G)·ψ``，metadata ``status="structured_fast_path"``（无 awaiting、无 client 往返）。
    """
    session = session_of(session_id)
    explicit = _operand(result, session_id)
    coefficients = _operand(psi, session_id)
    items = custom_items(session)
    structured = structured_items(session)
    resolved = None
    resolve_ms = 0.0
    if custom_contribution is not None:
        act_shape = np.shape(
            session.wfc(int(ik)) if coefficients is None else coefficients
        )
        begin = perf_counter()
        resolved = resolve_contributions(custom_contribution, session_id, act_shape)
        resolve_ms = (perf_counter() - begin) * 1000.0
    session.hpsi(int(ik), coefficients, explicit, custom_contribution=resolved, strategy=strategy, kb_strategy=kb_strategy)
    if resolved is not None:
        meter_for(str(session_id)).round_phase2(resolve_ms, applied=True)
    record = _hpsi_record(session, session_id, int(ik), explicit)
    if structured:
        record["diagnostics"]["structured_act"] = structured_block(structured)
        if not items:
            record["status"] = record["diagnostics"]["structured_act"]["status"]
    if not items:
        return record
    record["diagnostics"]["custom_act"] = (
        awaiting_block(session, session_id, int(ik), items, coefficients)
        if resolved is None
        else applied_block(int(ik), items, resolved)
    )
    record["status"] = record["diagnostics"]["custom_act"]["status"]
    if resolved is None:
        record["affordances"] = [
            {"action": "hpsi", "rationale": _HPSI_CUSTOM_GUIDE}
        ] + [entry for entry in record["affordances"] if entry.get("action") != "hpsi"]
    return record


@wired
def rayleigh_ritz(session_id: str, ik: int = 0, nband: int | None = None) -> dict:
    """见 ``adm.session.Session.rayleigh_ritz``。"""
    session = session_of(session_id)
    band = _band_count(session, nband)
    status, evals, _evals_all, evecs = session.rayleigh_ritz(int(ik), band)
    record = _field("rayleigh_ritz", session_id, "evals", kpoint=int(ik))
    record["diagnostics"].update(
        status_block(
            status,
            nband=band,
            ritz_evals=[float(value) for value in np.asarray(evals)],
            rotation_shape=list(np.asarray(evecs).shape),
            accepted=False,
        )
    )
    return record


@wired
def accept_wfc(session_id: str, ik: int = 0) -> dict:
    """见 ``adm.session.Session.accept_wfc``。"""
    session = session_of(session_id)
    session.accept_wfc(int(ik))
    return _field("accept_wfc", session_id, "wfc", kpoint=int(ik))


@wired
def rho_from_wfc(
    session_id: str, ik: int = 0, wfc_borrowed: Any = None, occupation: Any = None
) -> dict:
    """见 ``adm.session.Session.rho_from_wfc``。"""
    if occupation is None:
        raise RegistryError(
            BAD_ARGUMENT,
            "rho_from_wfc 需要 occupation（逐带占据数，已含自旋简并、未乘 w_k）："
            "用 calc_occupation 回传的 buf://prep/... 句柄或内联一维数组",
        )
    session = session_of(session_id)
    weights = np.asarray(_operand(occupation, session_id), dtype=np.float64).reshape(-1)
    session.rho_from_wfc(int(ik), _operand(wfc_borrowed, session_id), weights)
    record = _field("rho_from_wfc", session_id, "rho_grid")
    record["diagnostics"].update({"kpoint": int(ik), "bands": int(weights.size)})
    return record


@wired
def potential_grid(session_id: str) -> dict:
    """见 ``adm.session.Session.potential_grid``。"""
    session = session_of(session_id)
    session.potential_grid()
    return _field("potential_grid", session_id, "potential_grid_field")


@wired
def grid_to_g(session_id: str, field_grid: Any = None, field_g: Any = None) -> dict:
    """见 ``adm.session.Session.grid_to_g``。"""
    session = session_of(session_id)
    source = _operand(field_grid, session_id)
    target = _operand(field_g, session_id)
    session.grid_to_g(source, target)
    if target is not None:
        return tool_meta(
            "grid_to_g",
            Session.grid_to_g,
            session,
            session_id,
            quantity="field_g",
            symbol="A(G)",
            units="见输入场",
            diagnostics={"wrote": "caller_owned"},
            actions=_NEXT["grid_to_g"],
        )
    return _field("grid_to_g", session_id, "rho_g")


@wired
def g_to_grid(session_id: str, field_g: Any = None, field_grid: Any = None) -> dict:
    """见 ``adm.session.Session.g_to_grid``。"""
    session = session_of(session_id)
    source = _operand(field_g, session_id)
    target = _operand(field_grid, session_id)
    session.g_to_grid(source, target)
    if target is not None:
        return tool_meta(
            "g_to_grid",
            Session.g_to_grid,
            session,
            session_id,
            quantity="field_grid",
            symbol="A(r)",
            units="见输入场",
            diagnostics={"wrote": "caller_owned"},
            actions=_NEXT["g_to_grid"],
        )
    return _field("g_to_grid", session_id, "rho_complex")


@wired
def forces(
    session_id: str,
    species_index: Any = None,
    angular_by_species: Any = None,
    presence: Any = None,
    occupations_by_k: Any = None,
    kweights: Any = None,
    alpha: float = 0.0,
    strategy: str = "canonical",
    kb_strategy: str = "box_uniform", wfc_by_channel: Any = None,
) -> dict:
    """见 ``adm.session.Session.forces``（``strategy="box"`` 透传；``alpha`` 须显式给且与能量侧同值；Γ-only、``use_nlcc=False``、nspin=1 全门 / nspin=2 基本门）。

    ``strategy="box"`` 的 ``nspin=2`` 基本门：``occupations_by_k`` 为两通道占据带按序平坦拼接，
    ``wfc_by_channel`` 为长度 2 的逐通道占据带行块 ``[(n_occ_σ, ng)]``（句柄或内联数组）。
    """
    session = session_of(session_id)
    weights = resolve_kweights(kweights, session_id)
    angular = [
        np.asarray(_operand(item, session_id), dtype=np.int32).reshape(-1)
        for item in (angular_by_species or [])
    ]
    status, values = session.forces(
        np.asarray(_operand(species_index, session_id), dtype=np.int32).reshape(-1),
        angular,
        np.asarray(_operand(presence, session_id), dtype=np.uint8).reshape(-1),
        occupations_of(occupations_by_k),
        weights,
        float(alpha),
        strategy=strategy,
        kb_strategy=kb_strategy,
        **force_wfc_kwargs(session_id, wfc_by_channel),
    )
    return tool_meta(
        "forces",
        Session.forces,
        session,
        session_id,
        quantity="forces",
        symbol="F",
        units="Hartree/Bohr",
        values={"forces": np.asarray(values, dtype=np.float64)},
        diagnostics=status_block(
            status,
            shape=list(np.asarray(values).shape),
            force_projection_note=(
                "ir-k 路力产出后 symmetrize_forces（力投影）必需——否则理想位假力"
                "（k 求和协变性缺失）；kernel 不自动投影，agent 据 affordance 手动调度"
            ),
        ),
        actions=_NEXT["forces"],
    )


@wired
def calc_stress(
    session_id: str,
    occupations: Any = None,
    kweights: Any = None,
    energies: dict | None = None,
    angular_by_species: Any = None,
    pseudopotential: Any = None,
    positions: Any = None,
    charges: Any = None,
    cutoff_rho_hartree: float = 0.0,
    use_nlcc: bool = False,
    rho_core_grid: Any = None,
    species_index: Any = None,
    stress_state: Any = None,
    strategy: str = "canonical",
    kb_strategy: str = "box_uniform",
) -> dict:
    """见 ``adm.session.calc_stress``（``strategy="box"`` 透传；box 时 ``energies`` 应取 ``calc_energy(strategy="box", ...)`` 的同口径分量，``ewald``/``alpha`` 与能量侧一致；Γ-only、``use_nlcc=False``、nspin=1 全门 / nspin=2 基本门）。"""
    session = session_of(session_id)
    weights = resolve_kweights(kweights, session_id)
    species = _species_artifact(pseudopotential)
    points = np.asarray(_operand(positions, session_id), dtype=np.float64).reshape(-1, 3)
    ions = np.asarray(_operand(charges, session_id), dtype=np.float64).reshape(-1)
    state = _stress_state_of(stress_state, session_id)
    channel_occupations = (
        resolve_channels(occupations, session_id)
        if state is not None and int(state["nspin"]) == 2
        else occupations_of(occupations)
    )
    if state is not None and state.get("occupations") is not None:
        channels = state.pop("occupations")
        channel_occupations = (
            channels[0] if int(state["nspin"]) == 1 else channels
        )
    ewald = ewald_reference(
        np.asarray(session.lattice(), dtype=np.float64).reshape(3, 3),
        points,
        ions,
        float(cutoff_rho_hartree),
        float(session.volume),
        alpha=float(session.stress_alpha),
    )
    init_stress_staging(
        session,
        species,
        points,
        ions,
        ewald,
        use_nlcc=bool(use_nlcc),
        rho_core_grid=_operand(rho_core_grid, session_id),
        species_index=None
        if species_index is None
        else np.asarray(_operand(species_index, session_id), dtype=np.int32).reshape(-1),
    )
    matrix = np.asarray(
        stress_of(
            session,
            channel_occupations,
            weights,
            {str(key): float(value) for key, value in (energies or {}).items()},
            angular_by_species,
            ewald=ewald,
            use_nlcc=bool(use_nlcc),
            stress_state=state,
            strategy=strategy,
            kb_strategy=kb_strategy,
        ),
        dtype=np.float64,
    )
    diagnostics = {
        "alpha": float(session.stress_alpha),
        "use_nlcc": bool(use_nlcc),
    }
    if state is not None:
        diagnostics.update({"nspin": int(state["nspin"]), "xc": str(state["xc"])})
    return tool_meta(
        "calc_stress",
        stress_of,
        session,
        session_id,
        quantity="stress",
        symbol="σ",
        units="Hartree/Bohr^3",
        values={"stress": matrix, "voigt": matrix.reshape(9)[[0, 4, 8, 5, 2, 1]]},
        diagnostics=diagnostics,
        actions=_NEXT["calc_stress"],
    )


def _pwproj_record(session: object, session_id: str, ik: int) -> dict:
    """P 驻留视图的字段级 metadata（``data`` 恒 ``None``，不读系数）。"""
    spec = spec_of_field("pwproj_p")
    shape = exact_shape(session, "pwproj_p", int(ik))
    nspecies = int(session.pwproj_nspecies)
    record = build_metadata(
        spec,
        None,
        session_id=str(session_id),
        backend=str(getattr(session, "backend", "")),
        tool="pwproj",
        inputs=(make_handle(str(session_id), spec.name),),
        kpoint=int(ik),
        diagnostics={
            "ik": int(ik),
            "shape": [int(size) for size in shape],
            "ncol": int(shape[1]),
            "natom": int(session.pwproj_natom),
            "columns_by_species": [int(session.pwproj_columns(kappa)) for kappa in range(nspecies)],
            "angular_by_species": [
                np.asarray(session.pwproj_angular_momenta(kappa), dtype=np.int32).tolist()
                for kappa in range(nspecies)
            ],
            "radial_indices_by_species": [
                np.asarray(session.pwproj_radial_indices(kappa), dtype=np.int32).tolist()
                for kappa in range(nspecies)
            ],
            "column_order": "(l,ζ)→m→atom；物种升序相接",
        },
        shape=shape,
        inline=False,
    )
    record["affordances"] = hint_entries(_NEXT["pwproj"])
    return record


def _pwproj_kb_record(session: object, session_id: str, ik: int) -> dict:
    """GPU 不可还原全 P 列块时的 ``kb_p`` 结果 metadata（``data=None``，不造 public map）。"""
    spec = spec_of_field("kb_p")
    shape = exact_shape(session, "kb_p", int(ik))
    rows, rank = int(shape[0]), int(shape[1])
    offsets = [int(value) for value in session.kb_c_block_offsets()]
    record = build_metadata(
        spec,
        None,
        session_id=str(session_id),
        backend=str(getattr(session, "backend", "")),
        tool="pwproj",
        inputs=(),
        kpoint=int(ik),
        diagnostics={
            "ik": int(ik),
            "shape": [rows, rank],
            "ncol": rank,
            "natom": int(session.pwproj_natom),
            "kb_block_offsets": offsets,
            "kb_columns_by_species": [
                offsets[index + 1] - offsets[index] for index in range(len(offsets) - 1)
            ],
            "column_order": "KB 列序（物种升序→l升序去重→m=-l..+l升序→同物种atom全局升序→irdl/ζ升序）",
        },
        shape=[rows, rank],
        inline=False,
    )
    record["affordances"] = hint_entries(_NEXT["pwproj"])
    return record


@wired
def pwproj(session_id: str, ik: int = 0) -> dict:
    """见 ``adm.session.Session.pwproj``（独立原语，禁与 hpsi/rho/forces fusion）。

    逐 k 算 ⟨G+k|f⟩ 并覆盖写驻留投影系数槽：threads 与可还原全列的 GPU 回 ``pwproj_p(ik)``
    的 ``buf://`` 句柄 + 形状/列块元数据；其余 GPU（多物种全 P 列块不可由 KB 逆列序还原）
    回真实驻留 ``kb_p(ik)`` 句柄 + 该矩阵形状/KB 列块小元数据（不读回系数、``data=None``）；
    MPI 无独立原语。均不返回 P 数组本体（ADR-0053 D1）。取数走既有数据平面
    ``inspect_field``（句柄语义：threads 零拷贝视图 / mpi 快照 / gpu 副本）。
    """
    session = session_of(session_id)
    key = int(ik)
    if str(getattr(session, "backend", "")) == "gpu" and bool(session.setup_done):
        nk = int(session.nk)
        if not 0 <= key < nk:
            raise ValueError(f"pwproj 的 k 下标 {key} 越界（nk = {nk}）")
    session.pwproj(key)
    if str(getattr(session, "backend", "")) == "gpu" and not pwproj_p_readable(session):
        return _pwproj_kb_record(session, session_id, key)
    return _pwproj_record(session, session_id, key)
