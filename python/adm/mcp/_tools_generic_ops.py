"""MCP tool 族：去算符语义通用收缩原语（3 个，``adm.session`` 同名函数薄封装）。

ADR-0085 A3.3 G-C/G-D：只做 JSON/会话槽句柄 → numpy 解析、参数校验与小结果 metadata 打包，
零物理公式、零 KB/UPF 驻留表依赖。``normalization`` 显式透传（缺省 1.0，不藏 1/Ω 或 −2）。

数组入参全部经既有 :func:`adm.mcp._values.resolve_array`（内联 JSON 或 caller-owned 会话槽句柄），
输出仅 ``(natom, ncomp)`` / ``(natom, 3)`` 小力数组与能量标量，内联进 ``data``。
"""

from __future__ import annotations

from typing import Any

import numpy as np

from adm.session import (
    field_form_factor_force as session_field_form_factor_force,
    quadratic_form_contract as session_quadratic_form_contract,
    quadratic_form_value as session_quadratic_form_value,
)

from ._registry import RegistryError
from ._tools_box import _array_of, _count
from ._values import BAD_ARGUMENT, resolve_array
from ._wiring import session_of, tool_meta, wired

__all__ = [
    "SPEC",
    "field_form_factor_force",
    "quadratic_form_contract",
    "quadratic_form_value",
]


def _index_array(reference: object, session_id: str, name: str, dtype: Any) -> np.ndarray:
    """整数索引/偏移表：内联列表或会话槽句柄 → 1-D 指定整型数组。"""
    array = np.asarray(_array_of(reference, session_id, name)).reshape(-1)
    return np.ascontiguousarray(array, dtype=dtype)


@wired
def quadratic_form_contract(
    session_id: str,
    projection: Any = None,
    projection_gradient: Any = None,
    block_data: Any = None,
    block_offsets: Any = None,
    atom_of_column: Any = None,
    band_weights: Any = None,
    normalization: float = 1.0,
    natom: int | None = None,
    ncomp: int = 3,
) -> dict:
    """见 ``adm.session.quadratic_form_contract``（G-C 通用二次型导数收缩）。

    ``projection`` = ``A`` ``(nband, rank)`` complex128；``projection_gradient`` = ``u``
    ``(nband, rank, ncomp)`` complex128；``block_data`` = 逐实对称块行主序平铺 float64；
    ``block_offsets`` = 长 ``nblocks+1`` 的列偏移前缀和（首 0 末 rank）；``atom_of_column`` =
    长 ``rank`` 的列→原子归属；``band_weights`` 长 ``nband``；``normalization`` 显式透传
    （缺省 1.0，不隐式乘 1/Ω 或 −2）；``ncomp`` 默认 3，支持 1/3/6 等任意正整数。
    输出 ``(natom, ncomp)`` float64 力/导数，内联进 ``data.force``。
    """
    session = session_of(session_id)
    proj = np.ascontiguousarray(_array_of(projection, session_id, "projection"), dtype=np.complex128)
    grad = np.ascontiguousarray(
        _array_of(projection_gradient, session_id, "projection_gradient"), dtype=np.complex128
    )
    data = np.ascontiguousarray(_array_of(block_data, session_id, "block_data"), dtype=np.float64)
    offsets = _index_array(block_offsets, session_id, "block_offsets", np.int64)
    columns = _index_array(atom_of_column, session_id, "atom_of_column", np.int32)
    weights = np.ascontiguousarray(_array_of(band_weights, session_id, "band_weights"), dtype=np.float64)
    atom_count = None if natom is None else _count(natom, "natom")
    components = _count(ncomp, "ncomp")
    if components < 1:
        raise RegistryError(BAD_ARGUMENT, "ncomp 须为正整数")
    force = session_quadratic_form_contract(
        session, proj, grad, data, offsets, columns, weights, float(normalization), atom_count,
        components,
    )
    return tool_meta(
        "quadratic_form_contract",
        session_quadratic_form_contract,
        session,
        session_id,
        quantity="quadratic_form_contract",
        symbol="F_q",
        units="按 normalization 显式约定（缺省 Hartree/Bohr 量纲）",
        fmt={"dtype": "float64", "shape": [int(dim) for dim in force.shape]},
        diagnostics={
            "ncomp": components,
            "normalization": float(normalization),
            "rank": int(proj.shape[1]) if proj.ndim == 2 else None,
        },
        values={"force": np.asarray(force, dtype=np.float64).tolist()},
        actions=("quadratic_form_value", "field_form_factor_force", "inspect_field"),
    )


@wired
def quadratic_form_value(
    session_id: str,
    projection: Any = None,
    block_data: Any = None,
    block_offsets: Any = None,
    band_weights: Any = None,
    normalization: float = 1.0,
) -> dict:
    """见 ``adm.session.quadratic_form_value``（G-C 通用二次型能量）。

    与 ``quadratic_form_contract`` 共享 ``D`` 块/偏移/带权/``normalization`` 契约；
    能量 ``E = normalization · Σ_n f_n Re(A_n† D A_n)``，标量内联进 ``data.energy``。
    """
    session = session_of(session_id)
    proj = np.ascontiguousarray(_array_of(projection, session_id, "projection"), dtype=np.complex128)
    data = np.ascontiguousarray(_array_of(block_data, session_id, "block_data"), dtype=np.float64)
    offsets = _index_array(block_offsets, session_id, "block_offsets", np.int64)
    weights = np.ascontiguousarray(_array_of(band_weights, session_id, "band_weights"), dtype=np.float64)
    energy = session_quadratic_form_value(
        session, proj, data, offsets, weights, float(normalization)
    )
    return tool_meta(
        "quadratic_form_value",
        session_quadratic_form_value,
        session,
        session_id,
        quantity="quadratic_form_value",
        symbol="E_q",
        units="Hartree × normalization",
        diagnostics={"normalization": float(normalization)},
        values={"energy": float(energy)},
        actions=("quadratic_form_contract", "field_form_factor_force", "inspect_field"),
    )


@wired
def field_form_factor_force(
    session_id: str,
    field_g: Any = None,
    terms: Any = None,
    natom: int | None = None,
    volume: float | None = None,
    g_cart: Any = None,
    normalization: float = 1.0,
    positions: Any = None,
) -> dict:
    """见 ``adm.session.field_form_factor_force``（G-D 通用 G 空间形式因子力与能量）。

    ``field_g`` = ``(npt,)`` complex128（MPI 轨为串行密度序全数组，由客户端按 server 各 rank
    本地 G 块顺序拼接下发）；``terms`` = 子集列表，每项 ``{"atom_indices": [...], "form_factor":
    (npt,) complex128, "subset_positions": optional (n_sub,3)}``（``form_factor`` 支持内联或句柄）；
    ``natom`` / ``volume`` 显式；``g_cart`` 在 threads/GPU 轨必填 ``(npt,3)``；``positions`` 在
    threads/GPU/MPI 三轨均作为显式原子位置 ``(natom,3)`` 生效：MPI 下优先用各 term 自带
    ``subset_positions``，否则用 ``positions`` 按 ``atom_indices`` 取行，二者都缺省时 server 端
    须已 ``allocate_forces`` + ``set_positions_charges`` 准备驻留 ``positions``（否则返回可恢复
    ``error`` 而非崩溃）。``normalization`` 显式透传（缺省 1.0）；
    能量 ``E = −normalization·volume·Re Σ_G conj(field_g)·form_factor·Σ_a e^{−iG·R_a}`` 与力
    ``F_a = −∂E/∂R_a`` 精确配对。多物种时由 agent按 ``atom_indices`` 回写行自行合并。
    """
    session = session_of(session_id)
    if not isinstance(terms, (list, tuple)) or not terms:
        raise RegistryError(BAD_ARGUMENT, "terms 须为非空子集列表")
    atom_count = _count(natom, "natom")
    if volume is None or not np.isfinite(float(volume)) or float(volume) <= 0.0:
        raise RegistryError(BAD_ARGUMENT, "volume 须为正有限数")
    field = np.ascontiguousarray(_array_of(field_g, session_id, "field_g"), dtype=np.complex128)
    vectors = (
        np.ascontiguousarray(_array_of(g_cart, session_id, "g_cart"), dtype=np.float64)
        if g_cart is not None else None
    )
    pos = (
        np.ascontiguousarray(_array_of(positions, session_id, "positions"), dtype=np.float64)
        if positions is not None else None
    )
    parsed_terms: list[dict[str, Any]] = []
    for item in terms:
        if not isinstance(item, dict) or "atom_indices" not in item or "form_factor" not in item:
            raise RegistryError(BAD_ARGUMENT, "terms 每项须含 atom_indices 与 form_factor")
        resolved = resolve_array(item["form_factor"], session_id)
        if resolved is None:
            raise RegistryError(BAD_ARGUMENT, "form_factor 不得解析为空")
        entry: dict[str, Any] = {
            "atom_indices": _index_array(item["atom_indices"], session_id, "atom_indices", np.int64),
            "form_factor": np.ascontiguousarray(resolved, dtype=np.complex128).reshape(-1),
        }
        if item.get("subset_positions") is not None:
            entry["subset_positions"] = np.ascontiguousarray(
                _array_of(item["subset_positions"], session_id, "subset_positions"), dtype=np.float64
            )
        parsed_terms.append(entry)
    force, energy = session_field_form_factor_force(
        session, field, parsed_terms, atom_count, float(volume), vectors, float(normalization), pos
    )
    return tool_meta(
        "field_form_factor_force",
        session_field_form_factor_force,
        session,
        session_id,
        quantity="field_form_factor_force",
        symbol="F_G",
        units="Hartree/Bohr × normalization; Hartree × normalization",
        fmt={"dtype": "float64", "shape": [int(dim) for dim in np.asarray(force).shape]},
        diagnostics={
            "nterms": len(parsed_terms),
            "volume": float(volume),
            "normalization": float(normalization),
        },
        values={"force": np.asarray(force, dtype=np.float64).tolist(), "energy": float(energy)},
        actions=("quadratic_form_contract", "quadratic_form_value", "inspect_field"),
    )


#: ``server._SPEC`` 的登记（tool 名 → (实现, docstring 来源, 可供性, 组名)）；组名取 ``kernel``。
SPEC: dict[str, tuple[Any, Any, tuple[str, ...], str]] = {
    "quadratic_form_contract": (
        quadratic_form_contract,
        session_quadratic_form_contract,
        ("quadratic_form_value", "field_form_factor_force", "inspect_field"),
        "kernel",
    ),
    "quadratic_form_value": (
        quadratic_form_value,
        session_quadratic_form_value,
        ("quadratic_form_contract", "field_form_factor_force", "inspect_field"),
        "kernel",
    ),
    "field_form_factor_force": (
        field_form_factor_force,
        session_field_form_factor_force,
        ("quadratic_form_contract", "quadratic_form_value", "inspect_field"),
        "kernel",
    ),
}
