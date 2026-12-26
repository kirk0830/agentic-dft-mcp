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
"""

from __future__ import annotations

import numpy as np

from ._box_energy import _band_weights, _counts_of
from ._box_hpsi import prepare_box_operator, validate_strategy

_NSPIN_NOT_IMPL = (
    "calc_stress 的 box 策略 nspin=2 自旋分辨应力基本门归 ADR-0085 D11 W6，当前仅支持 nspin=1"
)
_NLCC_NOT_IMPL = "calc_stress 的 box 策略不支持核芯（presence 非零 / use_nlcc=True，ADR-0085 D5）"


def _box_weights(occupations_by_k, kweights) -> np.ndarray:
    """有效带权 ``f_eff``（与 ``_box_energy``/``_forces_box`` 同源口径）。"""
    counts = _counts_of(occupations_by_k, None)
    return np.asarray(_band_weights(occupations_by_k, kweights, counts), dtype=np.float64)


def _box_stress_guards(session: object, use_nlcc: bool, stress_state: object) -> None:
    """box 应力首期边界：拒 NLCC（``use_nlcc=True`` / 有芯物种）与 ``nspin=2``（归 W6）。"""
    from . import _stress  # noqa: PLC0415
    from ._pwproj import forces_presence  # noqa: PLC0415

    if bool(use_nlcc):
        raise NotImplementedError(_NLCC_NOT_IMPL)
    state = _stress._guard_state(session)
    nspin = int(state.get("nspin", 1)) if state is not None else 1
    if stress_state is not None and int(stress_state.get("nspin", 1)) == 2:
        nspin = 2
    if nspin == 2:
        raise NotImplementedError(_NSPIN_NOT_IMPL)
    recorded = forces_presence(session)
    if recorded is not None and bool(np.any(recorded != 0)):
        raise NotImplementedError(_NLCC_NOT_IMPL)
    owner = getattr(session, "_impl", session)
    if str(getattr(owner, "backend", "")) == "mpi":
        # MPI 轨 ``core_form_factor`` 走大场 FETCH_FIELD；小 ``presence`` 掩码已在 allocate_forces
        # 记录（上一步判完），不再拉字段快照。
        return
    backend = _stress._backend(session)
    nspecies = int(getattr(backend, "stress_nspecies", 1))
    for kappa in range(nspecies):
        if int(np.asarray(session.core_form_factor(kappa)).size) > 0:  # type: ignore[attr-defined]
            raise NotImplementedError(_NLCC_NOT_IMPL)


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


def _box_three_mpi(owner: object, kb_spherical: bool, layout: dict, weights) -> list:
    """MPI 轨：server 侧一次 ``OP_BOX_STRESS`` RPC（只回 18 个 float64 小数组）。"""
    from adm.rpc import ops  # noqa: PLC0415

    if not callable(getattr(owner, "_open", None)):
        raise NotImplementedError("calc_stress box MPI 轨需要 server _open RPC 通道")
    status, reply = owner._open(
        ops.OP_BOX_STRESS,
        [
            0,
            int(bool(kb_spherical)),
            np.ascontiguousarray(weights, dtype=np.float64),
            layout["flat_index"],
            layout["row_offsets"],
            layout["row_counts"],
        ],
    )
    if int(status) != 0 or len(reply) != len(ops.REPLY_SCHEMA[ops.OP_BOX_STRESS]):
        raise RuntimeError(f"OP_BOX_STRESS 回复异常：status=0x{int(status):04x}，字段数 {len(reply)}")
    values = np.asarray(reply[0], dtype=np.float64)
    if values.shape != (18,):
        raise RuntimeError(f"OP_BOX_STRESS 回复应力数组形状 {values.shape} 与期望 (18,) 不符")
    return [values[0:6], values[6:12], values[12:18]]


def _box_three_gpu(session: object, owner: object, kb_spherical: bool, layout: dict, weights) -> list:
    """GPU 轨：device 收缩只回 18 个 float64（零大数组 D2H）。"""
    from ._gpu.box_stress import box_stress_device  # noqa: PLC0415

    return box_stress_device(
        session, owner, bool(kb_spherical), layout,
        np.ascontiguousarray(weights, dtype=np.float64),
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
    _box_stress_guards(session, use_nlcc, stress_state)
    owner = getattr(session, "_impl", session)
    backend = _stress._backend(session)
    track = _track(owner)
    if track not in ("threads", "mpi", "gpu"):
        raise ValueError(f"calc_stress box 不支持的 backend track={track!r}")
    kb_spherical, layout = prepare_box_operator(session, 0, kb_strategy)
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
