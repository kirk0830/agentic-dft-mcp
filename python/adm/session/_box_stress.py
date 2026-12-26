"""``calc_stress`` / ``stress_terms`` 的 box 策略编排（ADR-0085 D5，W5 三轨同核）。

box 分支的分项契约（:class:`~adm.scf.stress_analytic.StressAnalytic` 字段映射）：

- ``kinetic`` / ``hartree`` / ``xc`` / ``ewald``：**直接复用 canonical 分项原语**（``stress_kinetic``
  逐 k / ``_stress._global_terms``）——与 ``E_box`` 中这四项同源、逐位配对，不先算完整 canonical
  再丢弃 ``local``/``nonlocal_kb``；
- ``local = S_sr_box + S_lr``（对应能量 ``vloc = E_sr_box + E_lr``）；
- ``nonlocal_kb = S_kb_box``；``nlcc = zeros((3,3))``（守卫拒 NLCC）；``volume = Ω``。

三项盒应力（``S_sr_box``/``S_kb_box``/``S_lr``，``σ = +(1/Ω₀)∂E/∂ε`` 拉伸正、Hartree/Bohr³）
三轨同物理核：threads = C++ ``context.box_hamiltonian_stress_parts``、MPI = server 一次
``OP_BOX_STRESS`` RPC（只回三个 Voigt 6 小数组 = 18 f64）、GPU = :mod:`adm.session._gpu.box_stress`
（device cupy 收缩，只回 18 f64 到 host）。

自旋（``nspin=2``，ADR-0085 增补 A5 / A5.1）：``occupations`` 经 ``_stress._channel_occupations``
归一为 ``[ispin][ik]`` 嵌套（与 canonical ``stress_terms`` 同一归一化），两通道有效带按通道序
**行拼接**成 ``n0+n1`` 行 + 同长带权后**一次**调既有盒核（SR/KB 只算一次、``S_lr`` 用总电荷密度
算一次，不翻倍）；通道波函数取 ``stress_state["wfc"]``（``[ispin][ik]``，与 canonical ``nspin=2``
应力同一取数面）；保留 ``kinetic`` 用两通道动能和；``xc`` 由 ``_stress.spin_xc_term`` 从
``stress_state`` 的 per-channel 场算（与 canonical ``nspin=2`` 同源）。threads 需临时复用驻留
``wfc(0)``（C++ 核读该槽），经 :func:`_box_spin.resident_rows` 在 ``finally`` 逐位写回；MPI 轨
把拼接带作为显式输入操作数随请求下推，server 端本地 RAII 恢复（零 client ``wfc`` 往返）。
"""

from __future__ import annotations

import numpy as np

from ._box_energy import _band_weights, _counts_of
from ._box_hpsi import prepare_box_operator, validate_strategy
from ._box_spin import (
    concat_occ,
    concat_rows,
    concat_weights,
    resident_rows,
    spin_channels,
    spin_counts,
    temp_wfc_operand,
)

_NLCC_NOT_IMPL = "calc_stress 的 box 策略不支持核芯（presence 非零 / use_nlcc=True，ADR-0085 D5）"
_SPIN_STATE_HINT = (
    "calc_stress 的 box 策略在 nspin=2 下需要 stress_state（与 canonical nspin=2 应力同一取数面）："
    "stress_state={'nspin': 2, 'xc': 'lda_pz', 'rho_spin_grid': (npt, 2), 'vxc_spin': (npt, 2), "
    "'wfc': [[wfc(ik)] per ispin], ...}"
)


def _box_weights(occupations_by_k, kweights) -> np.ndarray:
    """有效带权 ``f_eff``（与 ``_box_energy``/``_forces_box`` 同源口径）。"""
    counts = _counts_of(occupations_by_k, None)
    return np.asarray(_band_weights(occupations_by_k, kweights, counts), dtype=np.float64)


def _spin_mode(session: object, stress_state: object) -> int:
    """box 应力自旋判定：``stress_state['nspin']`` 为主，会话自旋模式缺 ``stress_state`` 即报错。"""
    from . import _stress  # noqa: PLC0415

    if stress_state is not None and int(stress_state.get("nspin", 1)) == 2:
        return 2
    state = _stress._guard_state(session)
    if state is not None and int(state.get("nspin", 1)) == 2 and stress_state is None:
        raise ValueError(_SPIN_STATE_HINT)
    return 1


def _box_stress_guards(session: object, use_nlcc: bool, stress_state: object) -> int:
    """box 应力守卫：拒 NLCC（``use_nlcc=True`` / 有芯物种）；返回自旋通道数 ``nspin``。"""
    from . import _stress  # noqa: PLC0415
    from ._pwproj import forces_presence  # noqa: PLC0415

    if bool(use_nlcc):
        raise NotImplementedError(_NLCC_NOT_IMPL)
    nspin = _spin_mode(session, stress_state)
    recorded = forces_presence(session)
    if recorded is not None and bool(np.any(recorded != 0)):
        raise NotImplementedError(_NLCC_NOT_IMPL)
    owner = getattr(session, "_impl", session)
    if str(getattr(owner, "backend", "")) == "mpi":
        # MPI 轨 ``core_form_factor`` 走大场 FETCH_FIELD；小 ``presence`` 掩码已在 allocate_forces
        # 记录（上一步判完），不再拉字段快照。
        return nspin
    backend = _stress._backend(session)
    nspecies = int(getattr(backend, "stress_nspecies", 1))
    for kappa in range(nspecies):
        if int(np.asarray(session.core_form_factor(kappa)).size) > 0:  # type: ignore[attr-defined]
            raise NotImplementedError(_NLCC_NOT_IMPL)
    return nspin


def _kinetic_terms(session: object, occupations, kweights) -> np.ndarray:
    """① 动能 canonical 分项（复用 ``stress_kinetic`` 原语；逐位同 canonical 求和序）。"""
    from . import _stress  # noqa: PLC0415

    kinetic = np.zeros((3, 3))
    for ik, occupation in enumerate(occupations):
        occupied = np.asarray(occupation, dtype=np.float64)
        weight = float(kweights[ik])
        status, stress_6 = session.stress_kinetic(ik, occupied)  # type: ignore[attr-defined]
        _stress._require_status(status, "stress_kinetic")
        kinetic += weight * _stress.voigt_to_matrix(stress_6)
    return kinetic


def _kinetic_terms_gpu_spin(
    owner: object, rows: np.ndarray, occupations: np.ndarray, kweights
) -> np.ndarray:
    """GPU 轨 ``nspin=2`` 动能项：显式拼接 ψ 入同一 device 核（不碰驻留槽、无大数组 D2H）。"""
    from adm.scf import stress_gpu  # noqa: PLC0415

    workspace = owner._open_workspace()  # type: ignore[attr-defined]
    cupy = workspace.cupy
    matrix = stress_gpu.calc_kinetic(
        cupy.asarray(np.ascontiguousarray(rows, dtype=np.complex128)),
        cupy.asarray(np.ascontiguousarray(occupations, dtype=np.float64)),
        workspace.array("g_shifted", 0),
        1.0,  # k 权重只在 Python 乘（与 stress_kinetic 同一口径）
        float(owner._layout.volume),  # type: ignore[attr-defined]
    )
    return float(np.asarray(kweights, dtype=np.float64).reshape(-1)[0]) * np.asarray(
        matrix, dtype=np.float64
    )


def _kinetic_terms_mpi_spin(
    owner: object, rows: np.ndarray, occupations: np.ndarray, kweights, volume: float
) -> np.ndarray:
    """MPI 轨 ``nspin=2`` 动能项：显式拼接 ψ + canonical 动能应力原语（零 server ``wfc`` 读取）。"""
    from adm.scf.stress_analytic import calc_stress_kinetic_analytic  # noqa: PLC0415

    return calc_stress_kinetic_analytic(
        [
            {
                "coefficients": np.ascontiguousarray(rows, dtype=np.complex128),
                "occupation": np.ascontiguousarray(occupations, dtype=np.float64),
                "g_shifted": np.asarray(owner.g_shifted(0), dtype=np.float64),  # type: ignore[attr-defined]
                "k_weight": float(np.asarray(kweights, dtype=np.float64).reshape(-1)[0]),
            }
        ],
        float(volume),
    )


def _box_three_threads(owner: object, kb_spherical: bool, layout: dict, weights) -> list:
    """threads 轨：C++ 盒应力三项（一次 12 元 SR/KB 归约 + 逐物种 S_lr）。"""
    context = owner._open_context()  # type: ignore[attr-defined]
    code, _total, short, kb, long_part = context.box_hamiltonian_stress_parts(
        0, bool(kb_spherical), layout, np.ascontiguousarray(weights, dtype=np.float64)
    )
    if int(code) != 0:
        raise RuntimeError(f"box_hamiltonian_stress_parts 内核返回非 OK 状态（{int(code)}）")
    return [
        np.asarray(short, dtype=np.float64),
        np.asarray(kb, dtype=np.float64),
        np.asarray(long_part, dtype=np.float64),
    ]


def _box_three_mpi(
    owner: object, kb_spherical: bool, layout: dict, weights,
    temp_rows: np.ndarray | None = None,
) -> list:
    """MPI 轨：server 侧一次 ``OP_BOX_STRESS`` RPC（只回 18 个 float64 小数组）。"""
    from adm.rpc import ops  # noqa: PLC0415

    if not callable(getattr(owner, "_open", None)):
        raise NotImplementedError("calc_stress box MPI 轨需要 server _open RPC 通道")
    n_rows, operand = (
        (0, None)
        if temp_rows is None
        else temp_wfc_operand(owner, temp_rows, int(owner.nband))
    )
    status, reply = owner._open(
        ops.OP_BOX_STRESS,
        [
            0,
            int(bool(kb_spherical)),
            np.ascontiguousarray(weights, dtype=np.float64),
            layout["flat_index"],
            layout["row_offsets"],
            layout["row_counts"],
            n_rows,
            operand,
        ],
    )
    if int(status) != 0 or len(reply) != len(ops.REPLY_SCHEMA[ops.OP_BOX_STRESS]):
        raise RuntimeError(f"OP_BOX_STRESS 回复异常：status=0x{int(status):04x}，字段数 {len(reply)}")
    values = np.asarray(reply[0], dtype=np.float64)
    if values.shape != (18,):
        raise RuntimeError(f"OP_BOX_STRESS 回复应力数组形状 {values.shape} 与期望 (18,) 不符")
    return [values[0:6], values[6:12], values[12:18]]


def _box_three_gpu(
    session: object, owner: object, kb_spherical: bool, layout: dict, weights, psi=None
) -> list:
    """GPU 轨：device 收缩只回 18 个 float64（零大数组 D2H；``psi`` 显式给时直入 device 核）。"""
    from ._gpu.box_stress import box_stress_device  # noqa: PLC0415

    return box_stress_device(
        session, owner, bool(kb_spherical), layout,
        np.ascontiguousarray(weights, dtype=np.float64), psi=psi,
    )


def _spin_band_inputs(session: object, occupations, kweights, stress_state) -> tuple:
    """``nspin=2`` 的（拼接行、拼接占据、拼接带权）三件套（channels 归一化 + 行/权拼接）。"""
    from . import _stress  # noqa: PLC0415

    channels = spin_channels(_stress._channel_occupations(occupations, 2), int(session.nk))
    counts = spin_counts(channels, None, int(session.nk))
    wfc_by_channel = None if stress_state is None else stress_state.get("wfc")
    if wfc_by_channel is None:
        raise ValueError(_SPIN_STATE_HINT)
    rows = concat_rows(wfc_by_channel, counts, 0, int(session.wave_count(0)))
    return rows, concat_occ(channels, counts), concat_weights(channels, kweights, counts)


def _box_stress_spin(
    session: object,
    owner: object,
    backend: object,
    track: str,
    kb_spherical: bool,
    layout: dict,
    occupations,
    kweights,
    energies: dict,
    ewald: dict,
    stress_state,
):
    """``nspin=2`` 盒应力装配（两通道拼接一次调核；``xc`` 走 canonical 自旋取数面）。"""
    from . import _stress  # noqa: PLC0415

    rows, flat_occ, weights = _spin_band_inputs(session, occupations, kweights, stress_state)
    terms = _stress._global_terms(backend, energies, ewald)
    terms["xc"] = _stress.spin_xc_term(backend, energies, stress_state)
    if track == "gpu":
        kinetic = _kinetic_terms_gpu_spin(owner, rows, flat_occ, kweights)
        short, kb, long_part = _box_three_gpu(
            session, owner, kb_spherical, layout, weights, psi=rows
        )
    elif track == "threads":
        with resident_rows(session, 0, rows):
            kinetic = _kinetic_terms(backend, [flat_occ], kweights)
            short, kb, long_part = _box_three_threads(owner, kb_spherical, layout, weights)
    else:
        kinetic = _kinetic_terms_mpi_spin(
            owner, rows, flat_occ, kweights, float(backend.volume)
        )
        short, kb, long_part = _box_three_mpi(
            owner, kb_spherical, layout, weights, temp_rows=rows
        )
    return _stress.StressAnalytic(
        volume=float(backend.volume),  # type: ignore[attr-defined]
        kinetic=kinetic,
        hartree=terms["hartree"],
        xc=terms["xc"],
        local=_stress.voigt_to_matrix(short + long_part),
        nonlocal_kb=_stress.voigt_to_matrix(kb),
        ewald=terms["ewald"],
        nlcc=np.zeros((3, 3)),
    )


def box_stress_terms(
    session: object,
    occupations,
    kweights,
    energies: dict,
    angular_by_species,
    *,
    ewald: dict,
    use_nlcc: bool = False,
    stress_state=None,
    strategy: str = "box",
    kb_strategy: str = "box_uniform",
):
    """``strategy="box"`` 的 ``stress_terms``：返回 :class:`StressAnalytic`（七项 + total）。"""
    from . import _stress  # noqa: PLC0415
    from ._vloc_lr import _track  # noqa: PLC0415

    validate_strategy(strategy, kb_strategy, default_strategy="box")
    nspin = _box_stress_guards(session, use_nlcc, stress_state)
    owner = getattr(session, "_impl", session)
    backend = _stress._backend(session)
    track = _track(owner)
    if track not in ("threads", "mpi", "gpu"):
        raise ValueError(f"calc_stress box 不支持的 backend track={track!r}")
    kb_spherical, layout = prepare_box_operator(session, 0, kb_strategy)
    if nspin == 2:
        return _box_stress_spin(
            session, owner, backend, track, kb_spherical, layout, occupations, kweights,
            energies, ewald, stress_state,
        )
    kinetic = _kinetic_terms(backend, occupations, kweights)
    terms = _stress._global_terms(backend, energies, ewald)
    if stress_state is not None:
        terms["xc"] = _stress.spin_xc_term(backend, energies, stress_state)
    weights = _box_weights(occupations, kweights)
    if track == "threads":
        short, kb, long_part = _box_three_threads(owner, kb_spherical, layout, weights)
    elif track == "mpi":
        short, kb, long_part = _box_three_mpi(owner, kb_spherical, layout, weights)
    else:
        short, kb, long_part = _box_three_gpu(session, owner, kb_spherical, layout, weights)
    volume = float(backend.volume)
    return _stress.StressAnalytic(
        volume=volume,
        kinetic=kinetic,
        hartree=terms["hartree"],
        xc=terms["xc"],
        local=_stress.voigt_to_matrix(short + long_part),
        nonlocal_kb=_stress.voigt_to_matrix(kb),
        ewald=terms["ewald"],
        nlcc=np.zeros((3, 3)),
    )
