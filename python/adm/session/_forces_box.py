"""``Session.forces`` 策略分派（ADR-0085 D4 自洽盒力 + canonical 直通）。

canonical 分支逐字委托 C++ ``context.forces``（逐位不变）；``box`` 分支按 backend 分三轨调用
同一物理核：threads 调 C++ ``box_hamiltonian_forces``、MPI 调 server ``OP_BOX_FORCES``、GPU 走
device 链 :mod:`adm.session._gpu.box_force`。三者共享同一构造（``prepare_box_operator`` 守卫 +
``_counts_of`` / ``_band_weights`` 带权口径 + 梯度块/耦合块复用），无借场、无第二套力公式。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ._box_energy import _band_weights, _counts_of
from ._box_hpsi import prepare_box_operator, validate_strategy
from ._vloc_lr import _track

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

__all__ = ["ForcesOps", "forces_dispatch"]

_NSPIN_NOT_IMPL = (
    "forces 的 box 策略 nspin=2 自旋分辨力基本门归 ADR-0085 D11 W6，当前仅支持 nspin=1"
)
_NLCC_NOT_IMPL = "forces 的 box 策略不支持核芯（presence 非零 / use_nlcc=True，ADR-0085 D4）"


def _status_from_code(code: int) -> object:
    """C++ ``BoxForceStatus`` 整数码 → 同一 ``ForcesStatus`` 枚举对象。"""
    from adm import _core  # noqa: PLC0415（延迟：仅 threads 轨需要）

    names = {0: "OK", 1: "BAD_SHAPE", 2: "BAD_VALUE"}
    name = names.get(int(code), "KERNEL_FAILED")
    return getattr(_core.binding.ForcesStatus, name)


def _box_force_guards(session: object, presence: object, occupations_by_k: object) -> None:
    """box 力首期边界：拒 NLCC（presence 非零）与 nspin=2（归 W6）。"""
    if np.any(np.asarray(presence, dtype=np.uint8) != 0):
        raise NotImplementedError(_NLCC_NOT_IMPL)
    from . import _stress  # noqa: PLC0415

    state = _stress._guard_state(session)
    if state is not None and int(state.get("nspin", 1)) == 2:
        raise NotImplementedError(_NSPIN_NOT_IMPL)
    if len(occupations_by_k) == 1 and isinstance(occupations_by_k[0], (list, tuple)):
        raise NotImplementedError(_NSPIN_NOT_IMPL)


def _box_weights(occupations_by_k, kweights) -> NDArray[np.float64]:
    """有效带权 ``f_eff``（与 ``_box_energy`` 同源：占据已含简并因子 2，不再乘 2）。"""
    counts = _counts_of(occupations_by_k, None)
    return np.asarray(_band_weights(occupations_by_k, kweights, counts), dtype=np.float64)


def _box_force_threads(
    session: object, owner: object, kb_spherical: bool, layout: dict, weights, alpha: float
) -> tuple[object, NDArray[np.float64]]:
    """threads 轨：C++ 自洽盒力核（读驻留几何/盒表/ψ/密度谱；零 Python 大数组往返）。"""
    context = owner._open_context()  # type: ignore[attr-defined]
    code, forces = context.box_hamiltonian_forces(
        0, bool(kb_spherical), layout, np.ascontiguousarray(weights, dtype=np.float64),
        float(alpha),
    )
    return _status_from_code(int(code)), np.asarray(forces, dtype=np.float64).reshape(-1, 3)


def _box_force_mpi(
    session: object, owner: object, kb_spherical: bool, layout: dict, weights, alpha: float
) -> tuple[object, NDArray[np.float64]]:
    """MPI 轨：server 侧一次 ``OP_BOX_FORCES`` RPC（只回 ``(natom,3)`` f64 小数组）。"""
    from adm.rpc import ops  # noqa: PLC0415

    if not callable(getattr(owner, "_open", None)):
        raise NotImplementedError("forces box MPI 轨需要 server _open RPC 通道")
    status, reply = owner._open(
        ops.OP_BOX_FORCES,
        [
            0,
            int(bool(kb_spherical)),
            np.ascontiguousarray(weights, dtype=np.float64),
            layout["flat_index"],
            layout["row_offsets"],
            layout["row_counts"],
            float(alpha),
        ],
    )
    if int(status) != 0 or len(reply) != len(ops.REPLY_SCHEMA[ops.OP_BOX_FORCES]):
        raise RuntimeError(
            f"OP_BOX_FORCES 回复异常：status=0x{int(status):04x}，字段数 {len(reply)}"
        )
    natom = int(owner.forces_natom)
    values = np.asarray(reply[0], dtype=np.float64)
    if values.shape != (3 * natom,):
        raise RuntimeError(
            f"OP_BOX_FORCES 回复力数组形状 {values.shape} 与期望 ({3 * natom},) 不符"
        )
    return _status_from_code(0), values.reshape(natom, 3)


def _box_force_gpu(
    session: object, owner: object, kb_spherical: bool, layout: dict, weights, alpha: float
):
    """GPU 轨：device 链自洽盒力（仅最终 ``(natom,3)`` 小数组 D2H）。"""
    from ._gpu.box_force import box_forces_device  # noqa: PLC0415

    return box_forces_device(
        session, owner, bool(kb_spherical), layout,
        np.ascontiguousarray(weights, dtype=np.float64), float(alpha),
    )


def forces_dispatch(
    session: object,
    strategy: str,
    species_index: NDArray[np.int32],
    angular_by_species: object,
    presence: NDArray[np.uint8],
    occupations_by_k: object,
    kweights: NDArray[np.float64],
    alpha: float,
    kb_strategy: str = "box_uniform",
) -> tuple[object, NDArray[np.float64]]:
    """``Session.forces`` 的策略分派（缺省 canonical 逐位不变；box 走 D4 自洽盒力三轨）。"""
    resolved = validate_strategy(strategy, kb_strategy, default_strategy="canonical")
    if resolved == "canonical":
        return session._impl.forces(  # type: ignore[attr-defined]
            species_index, angular_by_species, presence, occupations_by_k, kweights, alpha
        )
    _box_force_guards(session, presence, occupations_by_k)
    kb_spherical, layout = prepare_box_operator(session, 0, kb_strategy)
    weights = _box_weights(occupations_by_k, kweights)
    owner = getattr(session, "_impl", session)
    track = _track(owner)
    if track == "threads":
        return _box_force_threads(session, owner, kb_spherical, layout, weights, alpha)
    if track == "mpi":
        return _box_force_mpi(session, owner, kb_spherical, layout, weights, alpha)
    if track == "gpu":
        return _box_force_gpu(session, owner, kb_spherical, layout, weights, alpha)
    raise ValueError(f"forces box 不支持的 backend track={track!r}")


class ForcesOps:
    """``Session.forces`` 策略分派 mixin（缺省 canonical 逐位不变；box 走 D4 自洽盒力）。"""

    def forces(
        self,
        species_index: NDArray[np.int32],
        angular_by_species: Sequence[NDArray[np.int32]],
        presence: NDArray[np.uint8],
        occupations_by_k: Sequence[NDArray[np.float64]],
        kweights: NDArray[np.float64],
        alpha: float,
        strategy: str = "canonical",
        kb_strategy: str = "box_uniform",
    ) -> tuple[object, NDArray[np.float64]]:
        """总 Hellmann-Feynman 力，返回 ``(status, forces)``：``forces`` ``(natom, 3)`` **Hartree/Bohr**。

        物理：``F_a = −dE/dR_a``（Hellmann-Feynman + 非局域 KB + 局域赝势 + NLCC + 离子-离子 Ewald 全
        含在内；公式唯一实现在 C++/``adm.scf.forces``）。``status`` = ``ForcesStatus``，**非 OK 则不
        返回可信力**（mpi 轨给全 0 占位）。

        参数：
            species_index: ``(natom,)`` int32 原子→物种索引（caller-owned，不驻留）。
            angular_by_species: 逐物种投影子角动量（须与 ``allocate_forces`` 时一致）。
            presence: ``(nspecies,)`` uint8，1 = 有 NLCC 芯。
            occupations_by_k: 逐 k 占据（长度 ≤ ``nband``；力只用占据加权，不重算 μ）。
            kweights: ``(nk,)`` float64，``Σ_k w_k = 1``（漏乘会让力整体偏 ``nk`` 倍）。
            alpha: Ewald 分裂参数（Bohr⁻¹）：惯例由 ``ΣZ`` 与 ``cutoff_rho``（密度截断，
                ``g_max=√(2·cutoff_rho)``；见 ``forces_cutoff_rho_hartree``）选；GPU 轨校验它与该
                规则一致，不一致即 ``ValueError``（不静默忽略）。
                〔superseded by ADR-0030 A2，2026-12-13：旧文档写的「与 ``4·cutoff`` 选」把 NCPP
                的 4×（密度截断 = 4·波函数截断）在 caller 侧又乘了一次，与能量侧
                （``ewald.py`` ``g_max=√(2·cutoff_rho)``）分裂；``cutoff_rho`` 已是密度截断，
                下游禁再乘 NCPP 因子。〕
            strategy: 力核策略枚举 ``"canonical"``（缺省，全局倒空间整套精确力，逐位不变）或
                ``"box"``（ADR-0085 D4 自洽盒力，三轨同核；首期限 Γ-only、``use_nlcc=False``、
                ``nspin=1``）。未知策略值抛 ``ValueError``。
            kb_strategy: box 档 KB 盒格点策略 ``"box_uniform"``（缺省）或 ``"box_spherical"``。

        前置：``allocate_forces`` + staging 已填（位置/电荷/形状因子）+ 收敛态 ``rho_grid`` 与
        ``vxc_grid`` 就位（力核读驻留，不读 push 数组）。自旋（``nspin=2``）守卫：驻留
        ``vxc_grid()`` 单槽必须是两道均值势且与当前密度同代（``calc_vh_vloc_vxc`` 后 ``push_vxc_grid``
        均值），否则 ``RuntimeError``；``nspin=1`` 不受此守卫限制。
        """
        from . import _stress  # noqa: PLC0415

        _stress._guard_vxc(self, "forces")
        return forces_dispatch(
            self, strategy, species_index, angular_by_species, presence, occupations_by_k,
            kweights, alpha, kb_strategy,
        )
