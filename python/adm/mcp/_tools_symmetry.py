"""MCP tool 族：对称性（4 个）——空间群探测（备料）+ ir-k 折叠（备料）+ 统一密度对称化（会话）
+ 力投影（会话）。

四半分工（ADR-0018；ADR-0081 D2/D3/D4/D5/D9/D10）：

- ``calc_symmetry_ops``（**无会话**）：spglib 探测空间群操作，只回旋转/平移 + **逐 op** 时间反演
  数组 + 溯源自检量，大产物存 ``buf://prep/`` 句柄。这是把**几何**变成操作表的唯一入口
  （setup 之前可调）。``time_reversal`` 契约是 ``(nops,)`` bool 数组（ADR-0018 增补 D2：原标量
  bool 已废；非磁全 True，磁群逐 op θ）。可选 ``magnetization`` 喂共线**种子**磁矩
  （(natom,) μ_B）；缺省/全零＝非磁分支（向后兼容，既有调用逐位不变），非零＝磁群分支。
- ``calc_ir_kpoints``（**无会话**）：消费 ``adm.scf.symmetry.calc_ir_kpoints`` 把完整 MP 网格
  折叠成不可约 k（9 键 dict；``weights`` Σw=1、``mapping`` 全网格→ir 回映、``orbit_sizes`` 含
  Θ 携 −k、``n_ops_used`` 偶数网格<全群正常）；权重流动路线＝agent 拿同一 dict 喂
  ``setup(k_cart)`` 与装配 tool 的 ``kweights``。**薄包装禁重实现物理**。
- ``symmetrize_rho_g``（**会话，统一密度对称化**；ADR-0081 D4 用户裁统一＋A 基）：A (ρ_total, m)
  对角基、逐通道按 time-reversal character 取 signs——nspin=1 ``(npt,)`` 标量 ρ_total（signs=+1，
  逐位不变）；nspin=2 ``(npt, 2) = (ρ_total, m)``，channel 0 total（signs=+1）、channel 1 m
  （signs=(−1)^θ；灰群容器 ⇒ m≡0）。数值与布局在 ``adm.session._symmetry``（复用既有
  ``calc_symmetrized_rho_g`` / ``calc_symmetrized_magnetization_g`` 共享唯一群平均核），本层只做
  入参解析与 metadata 打包（**无物理**）。**禁**新增独立磁化对称化 tool（同核不暴露两遍）。
- ``symmetrize_forces``（**会话，手动 affordance**；ADR-0081 D5）：消费
  ``adm.scf.symmetry.calc_symmetrized_forces`` 的力投影 ``(★★) F_a ← (1/N) Σ_g M_g^T F_{g(a)}``。
  ir-k 路力产出后**必需**（否则理想位假力）；nspin=2 公式逐字不变仅 op 集换磁群（θ 不进 (★★)）。
  kernel **不**自动投影（agent 据 ``forces`` 回传 affordance 手动调度，ADR-0021 §3）。

**布局口径**（禁假设行序）：驻留 ``rho_g`` 是 C++ density G 布局行序，群平均的
``integer_triples`` 按 numpy C-order 展平网格解释。两边的桥由
:func:`adm.session.density_g_triples` / ``scatter_rows`` 承担；本层不自己拼下标公式。

**缓存生命周期**（D10，ADR-0056 §11）：``calc_symmetry_ops`` 探测与 ``calc_ir_kpoints`` 折叠都套
:func:`adm.mcp._prep_cache.cached_prep`（键＝函数名＋参数哈希，几何变⇒自然失效；``clean`` 清空）。

**spglib 是可选依赖**：缺包时 ``calc_symmetry_ops`` 回显式 ``error.code = missing_dependency``
（不是静默降级，也不把 spglib 变成硬依赖）。
"""

from __future__ import annotations

from typing import Any

import numpy as np

from adm.scf.symmetry import (
    calc_ir_kpoints as ir_kpoints_primitive,
)
from adm.scf.symmetry import calc_symmetrized_forces as forces_primitive
from adm.scf.symmetry import calc_symmetry_ops as symmetry_ops_primitive
from adm.session import (
    CHARACTER_MAGNETIZATION,
    CHARACTER_TOTAL,
    density_g_rows,
    density_g_triples,
    gather_rows,
    scatter_rows,
    symmetrize_channels,
)
from adm.session._prep import (
    IR_K_FMT,
    IR_K_TRAJECTORY_NOTE,
    IR_K_UNITS,
    _reciprocal_from_cell,
)

from ._data import push_field as data_push_field, read_field, require_group, resident_handles
from ._fields import FIELDS, SPACE_RECIPROCAL
from ._prep_cache import cached_prep
from ._registry import RegistryError
from ._tools_prep import _array
from ._values import BAD_ARGUMENT, RESIDENT_AS_ARG, prep_book, resolve_array
from ._wiring import (
    global_meta,
    materialise,
    session_of,
    symmetry_ops_of,
    tool_error,
    tool_meta,
    wired,
)

__all__ = [
    "SPEC",
    "calc_symmetry_ops",
    "calc_ir_kpoints",
    "symmetrize_rho_g",
    "symmetrize_channels",
    "symmetrize_forces",
    "density_g_triples",
]

#: 群平均结果的会话槽名（caller-owned C-order 全网格；写回驻留之外的副本）。
RHO_G_SYM = "rho_g_sym"
#: nspin=2 A 基里 m 通道的 caller-owned 会话槽名（驻留 ``rho_g`` 单槽只写 total；不新增 C++ 槽）。
RHO_M_SYM = "rho_m_sym"
#: 力投影结果的 caller-owned 会话槽名（无驻留 ``forces`` 槽，力不入驻留）。
FORCES_SYM = "forces_sym"

#: spglib 探测容差缺省（Bohr；ADR-0018 沿用 spglib 默认值，1e-5 Bohr = 5.3e-6 Å）。
DEFAULT_SYMPREC = 1e-5

#: 密度对称化的入参基口径（A (ρ_total, m) 对角基；metadata fmt 明示）。
BASIS_NOTE = (
    "(ρ_total, m) 对角基（按 Θ character 不可约分解）：nspin=1 (npt,) 单通道 ρ_total；"
    "nspin=2 (npt, 2) = 通道 0 ρ_total + 通道 1 m（**非** (ρ↑, ρ↓)）；nspin=4/GKS/spinor 的 "
    "(total, m_x, m_y, m_z) 是同一 character 分解的推广（未实装）"
)
#: 逐通道 character 的符号口径（metadata fmt 明示）。
CHARACTER_NOTE = (
    "逐通道 time-reversal character：total signs=+1（calc_symmetrized_rho_g，Θ 恒等）；"
    "magnetization signs=(−1)^θ（calc_symmetrized_magnetization_g）；灰群容器（Θ 恒在）⇒ m≡0；"
    "对角对称化，通道间无 Θ 混合"
)
#: 灰群 m→0 口径（metadata fmt 明示）。
GREY_GROUP_NOTE = (
    "灰群容器（time_reversal 逐 op 全 True，非磁紧凑编码）含纯 Θ ⇒ m 的不变子空间 {0}："
    "m_sym ≡ 0（由 calc_symmetrized_magnetization_g 保证）"
)


def _labels(symbols: Any) -> list[str]:
    """元素符号入参 → 逐原子标签（裸字符串只当单原子体系；其余逐项取 ``str``）。"""
    if symbols is None:
        raise RegistryError(BAD_ARGUMENT, "calc_symmetry_ops 需要 symbols（逐原子元素符号）")
    if isinstance(symbols, str):
        return [symbols]
    return [str(symbol) for symbol in symbols]


# 只缓存原语结果，不缓存带 prep 句柄的 tool 返回（与 _tools_prep 同一口径：prep_book 清空后
# 命中缓存不会拿到失效句柄）。
@cached_prep
def _cached_symmetry_ops(
    lattice: np.ndarray,
    cartesian: np.ndarray,
    labels: list[str],
    tolerance: float,
    moments: np.ndarray | None,
) -> dict:
    return symmetry_ops_primitive(lattice, cartesian, labels, tolerance, moments)


@cached_prep
def _cached_ir_kpoints(mesh: tuple[int, ...], reciprocal: np.ndarray, ops: dict) -> dict:
    return ir_kpoints_primitive(mesh, reciprocal, ops)


@wired
def calc_symmetry_ops(
    cell: Any = None,
    positions: Any = None,
    symbols: Any = None,
    symprec: float | None = None,
    magnetization: Any = None,
) -> dict:
    """见 ``adm.scf.symmetry.calc_symmetry_ops``（缺 spglib 时回 ``missing_dependency``）。"""
    lattice = np.asarray(_array(cell), dtype=np.float64).reshape(3, 3)
    cartesian = np.asarray(_array(positions), dtype=np.float64).reshape(-1, 3)
    labels = _labels(symbols)
    tolerance = DEFAULT_SYMPREC if symprec is None else float(symprec)
    moments = None
    if magnetization is not None:
        moments = np.asarray(_array(magnetization), dtype=np.float64).reshape(-1)
        if not bool(np.any(moments)):
            # 全零种子 ≡ 缺省非磁（同一分支、同一缓存键）：它只决定探测哪个群，非被对称化量。
            moments = None
    try:
        ops = _cached_symmetry_ops(lattice, cartesian, labels, tolerance, moments)
    except ImportError as error:
        # ``@wired`` 只同构化 RegistryError/ValueError 族：缺包要在这里显式转成错误 metadata，
        # 否则异常会穿透 MCP 框架（agent 拿不到 ``error.code``）。
        return tool_error("calc_symmetry_ops", "missing_dependency", str(error))
    magnetic = moments is not None
    branch = (
        "magnetic（get_magnetic_symmetry, is_axial=False；time_reversal 逐 op θ 由种子磁矩选出）"
        if magnetic
        else "nonmagnetic（get_symmetry；time_reversal 全 True，Θ 恒在）"
    )
    magnetic_meta = (
        {"uni_number": int(ops["uni_number"]), "bns_number": str(ops["bns_number"])}
        if magnetic
        else {}
    )
    record = global_meta(
        "calc_symmetry_ops",
        symmetry_ops_primitive,
        quantity="symmetry_operations",
        symbol="R, τ",
        fmt={
            "rotations": "(nops, 3, 3) int64 分数坐标旋转（f' = R f + τ）",
            "translations": "(nops, 3) float64 分数坐标平移（同一约定，非简并平移含 glide）",
            "time_reversal": (
                "(nops,) bool 逐 op 时间反演标签 θ（True＝该操作携 Θ：k→−k、m 翻号）；"
                "非磁分支全 True，磁群分支逐 op 由种子磁矩按 m_{g(a)}=(−1)^θ m_a 选出"
            ),
        },
        diagnostics={
            "n_operations": int(np.asarray(ops["rotations"]).shape[0]),
            "number": int(ops["number"]),
            "international": str(ops["international"]),
            "symprec": float(ops["symprec"]),
            "n_time_reversal": int(np.count_nonzero(ops["time_reversal"])),
            "natom": int(cartesian.shape[0]),
            "magnetic": magnetic,
            "branch": branch,
            **magnetic_meta,
        },
        values={
            "rotations": ops["rotations"],
            "translations": ops["translations"],
            "time_reversal": ops["time_reversal"],
        },
        actions=("calc_ir_kpoints", "symmetrize_rho_g", "symmetrize_forces"),
    )
    inputs = ["cell", "positions", "symbols"] + (["magnetization"] if magnetic else [])
    record["provenance"] = {"tool": "calc_symmetry_ops", "inputs": inputs}
    record["handles"] = {"artifact": prep_book().put("symmetry", ops)}
    return record


@wired
def calc_ir_kpoints(
    kmesh: Any = None,
    reciprocal: Any = None,
    cell: Any = None,
    symmetry_ops: Any = None,
) -> dict:
    """见 ``adm.scf.symmetry.calc_ir_kpoints``（备料族无会话；9 键 ir-k dict + 权重）。

    ``reciprocal``（(3,3) Bohr⁻¹）或 ``cell``（(3,3) Bohr，倒格矢由同一几何约定派生）二选一；
    ``symmetry_ops`` 是 ``calc_symmetry_ops`` 回传的 ``buf://prep/...`` 句柄或内联 dict（需含
    **逐 op** ``time_reversal``）。9 键 dict 完整存 ``buf://prep/ir_kpoints<n>``；小表内联在 ``data``。
    """
    mesh = tuple(int(value) for value in np.asarray(_array(kmesh)).reshape(-1))
    if reciprocal is not None:
        vectors = np.asarray(_array(reciprocal), dtype=np.float64).reshape(3, 3)
    elif cell is not None:
        vectors = _reciprocal_from_cell(np.asarray(_array(cell), dtype=np.float64).reshape(3, 3))
    else:
        raise RegistryError(
            BAD_ARGUMENT,
            "calc_ir_kpoints 需要 reciprocal (3,3) Bohr⁻¹ 或 cell (3,3) Bohr（二选一；cell 派生倒格矢）",
        )
    ops = symmetry_ops_of(symmetry_ops, tool="calc_ir_kpoints")
    folded = _cached_ir_kpoints(mesh, vectors, ops)
    record = global_meta(
        "calc_ir_kpoints",
        ir_kpoints_primitive,
        quantity="ir_kpoints",
        symbol="K_ir",
        units=IR_K_UNITS,
        fmt=dict(IR_K_FMT),
        diagnostics={
            "kmesh": [int(value) for value in folded["kmesh"]],
            "nk": int(folded["nk"]),
            "nk_full": int(folded["nk_full"]),
            "n_ops_used": int(folded["n_ops_used"]),
            "reduction_factor": int(folded["nk_full"] // folded["nk"]),
            "weights_sum": float(np.sum(folded["weights"])),
            "mapping_rule": "mapping (nk_full,)：完整网格下标 i → ir-k 下标（展开/回映射唯一契约）",
            "trajectory_note": IR_K_TRAJECTORY_NOTE,
        },
        values={key: folded[key] for key in IR_K_FMT},
        actions=("setup", "accumulate_rho", "calc_energy"),
    )
    record["provenance"] = {
        "tool": "calc_ir_kpoints",
        "inputs": ["kmesh", "reciprocal|cell", "symmetry_ops"],
    }
    record["handles"] = {"artifact": prep_book().put("ir_kpoints", folded)}
    return record


def _grid(session: object) -> tuple[tuple[int, int, int], int]:
    """padded FFT 网格形状与全网格点数（群平均的 C-order 基准）。"""
    shape = (int(session.ngrid_x), int(session.ngrid_y), int(session.ngrid_z))
    return shape, shape[0] * shape[1] * shape[2]


def _density(session: object, session_id: str, reference: Any, npt: int) -> tuple[np.ndarray, str]:
    """待对称化密度 → ``(C-order (npt,) / (npt,nspin), 来源标签)``。

    ``reference is None`` = 读驻留 ``rho_g``（density G 行序 → C-order 经布局桥）；否则按
    caller-owned C-order 口径解析会话槽/内联载荷（驻留句柄经 ``rho_g`` 缺省路径，不在这里二次解释）。
    """
    if reference is None:
        require_group(session, FIELDS["rho_g"])
        row_order = np.asarray(read_field(session, FIELDS["rho_g"], None))
        if row_order.size != npt:
            raise ValueError(f"驻留 rho_g 有 {row_order.size} 个元素，但网格点数 {npt}")
        return (
            scatter_rows(row_order.astype(np.complex128), density_g_rows(session), npt),
            "resident rho_g",
        )
    try:
        values = np.asarray(resolve_array(reference, session_id), dtype=np.complex128)
    except RegistryError as error:
        if error.code == RESIDENT_AS_ARG:
            raise RegistryError(
                BAD_ARGUMENT,
                "rho_g 不传即读驻留 rho_g；显式传入请用会话槽句柄（buf://session/<id>/<槽名>）"
                "或内联 {real, imag}",
            ) from error
        raise
    return values, "caller-owned C-order"


def _g_rows(session: object) -> np.ndarray:
    """density 倒空间行序 → C-order 展平下标（布局桥的唯一来源，禁本地重算）。"""
    return np.asarray(density_g_rows(session))


def _basis_characters(density: np.ndarray) -> tuple[str, ...]:
    """C-order 密度形状 → A (ρ_total, m) 对角基的逐通道 character。

    ``(npt,)`` / ``(npt, 1)`` ⇒ 单通道 ``total``；``(npt, 2)`` ⇒ ``("total", "magnetization")``。
    其余通道数显式 ``BAD_ARGUMENT``（不静默按全标量处理，免得磁化通道漏 (−1)^θ）。
    """
    if density.ndim == 1:
        return (CHARACTER_TOTAL,)
    if density.ndim != 2:
        raise ValueError(f"rho_g 须为 (npt,) 或 (npt, nspin)，收到 shape {density.shape}")
    channels = int(density.shape[-1])
    if channels == 1:
        return (CHARACTER_TOTAL,)
    if channels == 2:
        return (CHARACTER_TOTAL, CHARACTER_MAGNETIZATION)
    raise RegistryError(
        BAD_ARGUMENT,
        f"rho_g 通道轴长度 {channels}：A (ρ_total, m) 对角基只支持 nspin=1 (npt,) 与 "
        "nspin=2 (npt, 2)=(ρ_total, m)；nspin=4/GKS/spinor 的 (total, m_x, m_y, m_z) 基未实装",
    )


def _write_density_back(
    session: object,
    session_id: str,
    symmetrized: np.ndarray,
    spin: int,
    scf_step: int | None,
    diagnostics: dict,
) -> None:
    """把对称化后的总密度通道写回驻留 ``rho_g``（D4 写回口径）。

    单通道（nspin=1 或 (npt,1)）写回整条；A 基双通道 ``(ρ_total, m)`` 只写 channel 0（total），
    m 通道由调用方以 caller-owned 槽 ``rho_m_sym`` 句柄取（驻留 ``rho_g`` 单槽，不新增 C++ 槽）。
    """
    pair = symmetrized.ndim == 2 and symmetrized.shape[-1] == 2
    channel = symmetrized[..., 0] if symmetrized.ndim == 2 else symmetrized
    row_order = gather_rows(channel, _g_rows(session))
    written = data_push_field(session_id, "rho_g", row_order, scf_step=scf_step, spin=int(spin))
    if "error" in written:
        raise RegistryError(str(written["error"]["code"]), str(written["error"]["message"]))
    if pair:
        diagnostics["write_back"] = (
            "resident rho_g ← channel 0 (total)（经 density G 行序布局桥）；"
            "channel 1 (m) 回 caller-owned 槽 rho_m_sym（驻留 rho_g 单槽，不新增 C++ 驻留槽）"
        )
    else:
        diagnostics["write_back"] = "resident rho_g（单通道，经 density G 行序布局桥）"
    diagnostics["written_elements"] = int(np.asarray(row_order).size)


@wired
def symmetrize_rho_g(
    session_id: str,
    symmetry_ops: Any = None,
    rho_g: Any = None,
    spin: int = 0,
    scf_step: int | None = None,
    write_back: bool = True,
) -> dict:
    """见 ``adm.session.symmetrize_channels``（本 tool 负责读驻留/写回与句柄）。"""
    session = session_of(session_id)
    ops = symmetry_ops_of(symmetry_ops)
    grid_shape, npt = _grid(session)
    density, source = _density(session, session_id, rho_g, npt)
    characters = _basis_characters(density)
    triples = density_g_triples(session)
    symmetrized, diagnostics = symmetrize_channels(
        density, ops, triples, grid_shape, characters=characters
    )
    result = np.asarray(symmetrized)
    pair = result.ndim == 2 and result.shape[-1] == 2
    diagnostics.update(
        {
            "source": source,
            "grid_shape": list(grid_shape),
            "elements": int(result.size),
            "g_list": "map_density().g_miller_index 经 density_g_rows 散射到 C-order（禁假设行序）",
            "basis": BASIS_NOTE,
            "basis_form": "A (ρ_total, m) 对角基",
            "nspin2_seed_hint": (
                "nspin=2 磁群约化须在 calc_symmetry_ops 喂共线种子 magnetization=[...]；"
                "非磁 ops 是灰群容器（time_reversal 全 True）⇒ m 通道投影恒 0"
            ),
        }
    )

    if not write_back:
        diagnostics["write_back"] = "disabled by caller"
    else:
        _write_density_back(session, session_id, result, spin, scf_step, diagnostics)

    handles = {
        **resident_handles(session, str(session_id)),
        RHO_G_SYM: materialise(session_id, RHO_G_SYM, result),
    }
    if pair:
        handles[RHO_M_SYM] = materialise(session_id, RHO_M_SYM, result[..., 1])
    return tool_meta(
        "symmetrize_rho_g",
        symmetrize_channels,
        session,
        session_id,
        quantity="rho_val_g",
        symbol="ρ_sym(G)",
        units="dimensionless",
        fmt={
            "dtype": "complex128",
            "shape": list(np.shape(result)),
            "layout": "C-order 全网格（会话槽口径）；写回驻留经 density G 行序布局桥",
            "space": SPACE_RECIPROCAL,
            "normalization": "ρ(G)=(1/Ω)∫ρ(r)e^{-iG·r}dr，与 grid_to_g 的 1/npt 约定配对",
            "basis": BASIS_NOTE,
            "characters": CHARACTER_NOTE,
            "grey_group_m_zero": GREY_GROUP_NOTE,
            "trajectory_note": IR_K_TRAJECTORY_NOTE,
        },
        diagnostics=diagnostics,
        handles=handles,
        inputs=(
            "symmetry_ops=buf://prep/...",
            f"rho_g={source}",
        ),
        values=None,
        actions=("calc_symmetry_ops", "push_field", "calc_vh_vloc_vxc", "inspect_field"),
    )


@wired
def symmetrize_forces(
    session_id: str,
    symmetry_ops: Any = None,
    forces: Any = None,
    scf_step: int | None = None,
    write_back: bool = True,
) -> dict:
    """见 ``adm.scf.symmetry.calc_symmetrized_forces``（力投影；ir-k 路必需，手动 affordance）。"""
    session = session_of(session_id)
    ops = symmetry_ops_of(symmetry_ops, tool="symmetrize_forces")
    if forces is None:
        raise RegistryError(
            BAD_ARGUMENT,
            "symmetrize_forces 需要 forces (natom, 3) Hartree/Bohr：把 forces tool 回传的 "
            "data.forces 内联传入，或传会话槽句柄（buf://session/<id>/<槽名>）——"
            "力不入驻留场（无驻留 forces 槽）",
        )
    try:
        cartesian = np.asarray(resolve_array(forces, session_id), dtype=np.float64)
    except RegistryError as error:
        if error.code == RESIDENT_AS_ARG:
            raise RegistryError(
                BAD_ARGUMENT,
                "forces 是 caller-owned (natom, 3) 数组：请传 forces tool 的 data.forces 内联值"
                "或会话槽句柄（buf://session/<id>/<槽名>）；驻留场句柄不是 caller-owned 数组",
            ) from error
        raise
    require_group(session, FIELDS["positions"])
    lattice = np.asarray(session.lattice(), dtype=np.float64).reshape(3, 3)
    positions = np.asarray(session.positions(), dtype=np.float64).reshape(-1, 3)
    projected = np.asarray(
        forces_primitive(cartesian, lattice, positions, ops), dtype=np.float64
    )
    symprec = float(ops.get("symprec", DEFAULT_SYMPREC))
    diagnostics = {
        "natom": int(projected.shape[0]) if projected.ndim == 2 else 0,
        "n_operations": int(np.asarray(ops["rotations"]).shape[0]),
        "symprec": symprec,
        "tol": 10.0 * symprec,
        "scf_step": scf_step,
        "max_abs_in": float(np.max(np.abs(cartesian))) if cartesian.size else 0.0,
        "max_abs_out": float(np.max(np.abs(projected))) if projected.size else 0.0,
        "max_abs_delta": (
            float(np.max(np.abs(projected - cartesian))) if projected.size else 0.0
        ),
        "force_projection_note": (
            "ir-k 路力投影必需（否则理想位假力）；nspin=2 公式不变仅 op 集换磁群（θ 不进 (★★)）；"
            "本 tool 是手动 affordance，kernel 不自动投影"
        ),
    }
    handles = dict(resident_handles(session, str(session_id)))
    if write_back:
        handles[FORCES_SYM] = materialise(session_id, FORCES_SYM, projected)
        diagnostics["write_back"] = (
            "caller-owned 槽 forces_sym（无驻留 forces 槽：力不入驻留，输入 forces 不改写）"
        )
    else:
        diagnostics["write_back"] = "disabled by caller"
    return tool_meta(
        "symmetrize_forces",
        forces_primitive,
        session,
        session_id,
        quantity="forces",
        symbol="F_proj",
        units="Hartree/Bohr",
        fmt={
            "dtype": "float64",
            "shape": list(np.shape(projected)),
            "formula": (
                "(★★) F_a ← (1/N) Σ_g M_g^T F_{g(a)}（M_g = A^T R_g A^{-T}；g(a) 原子置换"
                "最近像校验 tol = 10·symprec）"
            ),
            "spin": "nspin=2 公式逐字不变，仅 op 集换磁群（θ 不进 (★★)：Θ 不动矢量力）",
            "ir_k_trajectory_note": IR_K_TRAJECTORY_NOTE,
        },
        diagnostics=diagnostics,
        handles=handles,
        inputs=(
            "symmetry_ops=buf://prep/...",
            "forces=caller-owned（内联/会话槽句柄；无驻留槽）",
        ),
        values={"forces": projected},
        actions=("validate_forces_fd", "calc_stress", "inspect_field"),
    )


#: ``server._SPEC`` 的登记（与 server.py 的表同形：tool 名 → (实现, 描述来源, 可供性, 组名)）。
#: 登记行由本模块自持（server.py 代码行数硬门；同 ``_tools_grid`` / ``_tools_box`` 口径）。
#: SI-2 D5：``symmetrize_forces`` 会话组（scf，与 ``symmetrize_rho_g`` 同组），追加在末尾
#: （TOOL_NAMES 注册序＝清单序，冻结面测试同步追加）。
SPEC: dict[str, tuple[Any, Any, tuple[str, ...], str]] = {
    "calc_symmetry_ops": (
        calc_symmetry_ops,
        symmetry_ops_primitive,
        ("calc_ir_kpoints", "symmetrize_rho_g", "symmetrize_forces"),
        "prep",
    ),
    "calc_ir_kpoints": (
        calc_ir_kpoints,
        ir_kpoints_primitive,
        ("setup", "accumulate_rho", "calc_energy"),
        "prep",
    ),
    "symmetrize_forces": (
        symmetrize_forces,
        forces_primitive,
        ("validate_forces_fd", "calc_stress", "inspect_field"),
        "scf",
    ),
}
