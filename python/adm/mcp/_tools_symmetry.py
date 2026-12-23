"""MCP tool 族：对称性（2 个）——空间群探测（备料）+ 倒空间密度群平均（会话）。

两半分工（ADR-0018；本卡 19d）：

- ``calc_symmetry_ops``（**无会话**）：spglib 探测空间群操作，只回旋转/平移 + **逐 op** 时间反演
  数组 + 溯源自检量，大产物存 ``buf://prep/`` 句柄。这是把**几何**变成操作表的唯一入口
  （setup 之前可调）。``time_reversal`` 契约是 ``(nops,)`` bool 数组（ADR-0018 增补 D2：原标量
  bool 已废；非磁全 True，磁群逐 op θ）。本 tool 面不喂种子磁矩 ⇒ 恒非磁分支。
- ``symmetrize_rho_g``（**会话**）：读驻留 ``rho_g``（或调用方给的 C-order 密度），用
  :func:`adm.session.symmetrize_channels` 做逐通道群平均，再经数据平面写回驻留 ``rho_g``。
  数值与布局在 ``adm.session._symmetry``，本层只做入参解析与 metadata 打包（**无物理**）。

**布局口径**（禁假设行序）：驻留 ``rho_g`` 是 C++ density G 布局行序，群平均的
``integer_triples`` 按 numpy C-order 展平网格解释。两边的桥由
:func:`adm.session.density_g_triples` / ``scatter_rows`` 承担；本层不自己拼下标公式。

**spglib 是可选依赖**：缺包时 ``calc_symmetry_ops`` 回显式 ``error.code = missing_dependency``
（不是静默降级，也不把 spglib 变成硬依赖）。
"""

from __future__ import annotations

from typing import Any

import numpy as np

from adm.scf.symmetry import calc_symmetry_ops as symmetry_ops_primitive
from adm.session import (
    density_g_rows,
    density_g_triples,
    gather_rows,
    scatter_rows,
    symmetrize_channels,
)

from ._data import push_field as data_push_field, read_field, require_group, resident_handles
from ._fields import FIELDS, SPACE_RECIPROCAL
from ._registry import RegistryError
from ._tools_prep import _array
from ._values import BAD_ARGUMENT, RESIDENT_AS_ARG, prep_book, resolve_array
from ._wiring import (
    global_meta,
    materialise,
    resolve_artifact,
    session_of,
    tool_error,
    tool_meta,
    wired,
)

__all__ = ["calc_symmetry_ops", "symmetrize_rho_g", "symmetrize_channels", "density_g_triples"]

#: 群平均结果的会话槽名（caller-owned C-order 全网格；写回驻留之外的副本）。
RHO_G_SYM = "rho_g_sym"

#: spglib 探测容差缺省（Bohr；ADR-0018 沿用 spglib 默认值，1e-5 Bohr = 5.3e-6 Å）。
DEFAULT_SYMPREC = 1e-5


def _labels(symbols: Any) -> list[str]:
    """元素符号入参 → 逐原子标签（裸字符串只当单原子体系；其余逐项取 ``str``）。"""
    if symbols is None:
        raise RegistryError(BAD_ARGUMENT, "calc_symmetry_ops 需要 symbols（逐原子元素符号）")
    if isinstance(symbols, str):
        return [symbols]
    return [str(symbol) for symbol in symbols]


@wired
def calc_symmetry_ops(
    cell: Any = None,
    positions: Any = None,
    symbols: Any = None,
    symprec: float | None = None,
) -> dict:
    """见 ``adm.scf.symmetry.calc_symmetry_ops``（缺 spglib 时回 ``missing_dependency``）。"""
    lattice = np.asarray(_array(cell), dtype=np.float64).reshape(3, 3)
    cartesian = np.asarray(_array(positions), dtype=np.float64).reshape(-1, 3)
    labels = _labels(symbols)
    tolerance = DEFAULT_SYMPREC if symprec is None else float(symprec)
    try:
        ops = symmetry_ops_primitive(lattice, cartesian, labels, tolerance)
    except ImportError as error:
        # ``@wired`` 只同构化 RegistryError/ValueError 族：缺包要在这里显式转成错误 metadata，
        # 否则异常会穿透 MCP 框架（agent 拿不到 ``error.code``）。
        return tool_error("calc_symmetry_ops", "missing_dependency", str(error))
    record = global_meta(
        "calc_symmetry_ops",
        symmetry_ops_primitive,
        quantity="symmetry_operations",
        symbol="R, τ",
        fmt={
            "rotations": "(nops, 3, 3) int64 分数坐标旋转（f' = R f + τ）",
            "translations": "(nops, 3) float64 分数坐标平移（同一约定，非简并平移含 glide）",
            "time_reversal": "(nops,) bool 逐 op 时间反演标签 θ（True＝该操作携 Θ：k→−k、m 翻号）",
        },
        diagnostics={
            "n_operations": int(np.asarray(ops["rotations"]).shape[0]),
            "number": int(ops["number"]),
            "international": str(ops["international"]),
            "symprec": float(ops["symprec"]),
            "n_time_reversal": int(np.count_nonzero(ops["time_reversal"])),
            "natom": int(cartesian.shape[0]),
        },
        values={
            "rotations": ops["rotations"],
            "translations": ops["translations"],
            "time_reversal": ops["time_reversal"],
        },
        actions=("symmetrize_rho_g",),
    )
    record["provenance"] = {"tool": "calc_symmetry_ops", "inputs": ["cell", "positions", "symbols"]}
    record["handles"] = {"artifact": prep_book().put("symmetry", ops)}
    return record


def _ops(reference: Any) -> dict:
    """对称性操作入参 → ``{"rotations", "translations", (time_reversal)}``（只收敛类型）。

    ``time_reversal`` 是容器的逐 op 数组（ADR-0018 增补 D2）：有就校验形状并原样带下去（标量密度
    的群平均不用 Θ，但容器契约完整性不许丢键）；内联手搓 ``{rotations, translations}`` 仍可用
    于标量密度（Θ 对总密度恒等）。
    """
    if reference is None:
        raise RegistryError(
            BAD_ARGUMENT,
            "symmetrize_rho_g 需要 symmetry_ops：先调 calc_symmetry_ops，把它回传的 "
            "buf://prep/... 句柄传进来（或内联 {rotations, translations}）",
        )
    artifact = resolve_artifact(reference)
    if not isinstance(artifact, dict) or "rotations" not in artifact or "translations" not in artifact:
        raise RegistryError(
            BAD_ARGUMENT,
            "symmetry_ops 须是 calc_symmetry_ops 的产物（含 rotations / translations 的 dict）",
        )
    rotations = np.asarray(artifact["rotations"], dtype=np.int64)
    if rotations.ndim != 3 or rotations.shape[1:] != (3, 3):
        raise ValueError(f"rotations 须为 (nops, 3, 3)，收到 {rotations.shape}")
    translations = np.asarray(artifact["translations"], dtype=np.float64)
    if translations.shape != (rotations.shape[0], 3):
        raise ValueError(
            f"translations {translations.shape} 与 rotations ({rotations.shape[0]}, 3) 不符"
        )
    narrowed = {"rotations": rotations, "translations": translations}
    if "time_reversal" in artifact:
        flags = np.asarray(artifact["time_reversal"])
        if flags.shape != (rotations.shape[0],):
            raise ValueError(
                f"time_reversal 须为 ({rotations.shape[0]},) 逐 op 数组，收到 {flags.shape}"
            )
        narrowed["time_reversal"] = flags.astype(bool)
    return narrowed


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
    ops = _ops(symmetry_ops)
    grid_shape, npt = _grid(session)
    density, source = _density(session, session_id, rho_g, npt)
    triples = density_g_triples(session)
    symmetrized, diagnostics = symmetrize_channels(density, ops, triples, grid_shape)
    diagnostics.update(
        {
            "source": source,
            "grid_shape": list(grid_shape),
            "elements": int(np.asarray(symmetrized).size),
            "g_list": "map_density().g_miller_index 经 density_g_rows 散射到 C-order（禁假设行序）",
        }
    )

    written = None
    if not write_back:
        diagnostics["write_back"] = "disabled by caller"
    elif np.asarray(symmetrized).ndim == 1:
        row_order = gather_rows(np.asarray(symmetrized), _g_rows(session))
        written = data_push_field(
            session_id, "rho_g", row_order, scf_step=scf_step, spin=int(spin)
        )
        if "error" in written:
            raise RegistryError(
                str(written["error"]["code"]), str(written["error"]["message"])
            )
        diagnostics["write_back"] = "resident rho_g（单通道，经 density G 行序布局桥）"
        diagnostics["written_elements"] = int(np.asarray(row_order).size)
    else:
        # 驻留 rho_g 是单通道槽：多通道结果只回呼叫方槽句柄，逐通道各调一次并给 spin 才写驻留。
        diagnostics["write_back"] = (
            "skipped: 多通道密度不能写单槽驻留 rho_g（逐通道各调一次并给 spin）"
        )

    handles = {
        **resident_handles(session, str(session_id)),
        RHO_G_SYM: materialise(session_id, RHO_G_SYM, symmetrized),
    }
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
            "shape": list(np.shape(symmetrized)),
            "layout": "C-order 全网格（会话槽口径）；写回驻留经 density G 行序布局桥",
            "space": SPACE_RECIPROCAL,
            "normalization": "ρ(G)=(1/Ω)∫ρ(r)e^{-iG·r}dr，与 grid_to_g 的 1/npt 约定配对",
        },
        diagnostics=diagnostics,
        handles=handles,
        inputs=(
            "symmetry_ops=buf://prep/...",
            f"rho_g={source}",
        ),
        values=None,
        actions=("push_field", "calc_vh_vloc_vxc", "inspect_field"),
    )
