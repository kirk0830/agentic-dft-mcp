"""MCP tool 族：通用任意点集 stencil ``W``/``Wᵀ`` 与通用径向/基函数值/梯度表（5 个）。

ADR-0085 A3.3 G-A / G-B：本层只做 JSON/句柄 → numpy 解析、参数校验与 metadata 打包；
零物理公式、零内置球格点/盒元数据依赖（点集完全由调用方给的笛卡尔坐标决定）、零 KB/UPF 语义
（新函数与参数名不含 ``kb``/``vloc``/``v_sr``）。三个新组归 ``kernel``。
"""

from __future__ import annotations

from typing import Any

import numpy as np

from adm.session import (
    build_point_stencil as session_build_point_stencil,
    point_stencil_tables as session_point_stencil_tables,
    radial_basis_table as session_radial_basis_table,
    stencil_gather_points as session_stencil_gather_points,
    stencil_scatter_points as session_stencil_scatter_points,
)

from ._registry import RegistryError
from ._tools_box import _array_of, _count, _store_large
from ._tools_grid import _as_real
from ._values import BAD_ARGUMENT
from ._wiring import session_of, tool_meta, wired

__all__ = [
    "SPEC",
    "build_point_stencil",
    "point_stencil_tables",
    "radial_basis_table",
    "stencil_gather_points",
    "stencil_scatter_points",
]

POINT_VALUES_SLOT = "stencil_point_values"
STENCIL_COEFF_SLOT = "stencil_g_coefficients"
POINT_STENCIL_WEIGHTS_SLOT = "point_stencil_weights"
POINT_STENCIL_BASES_SLOT = "point_stencil_bases"
RADIAL_BASIS_SLOT = "radial_basis_table"

_STENCIL_ACTIONS = (
    "build_point_stencil",
    "stencil_gather_points",
    "stencil_scatter_points",
    "point_stencil_tables",
)


def _index_list(reference: object, name: str) -> list[int]:
    """可选整数列表入参（内联列表或 None；布尔元素显式拒绝）。"""
    if reference is None:
        return []
    items = np.asarray(reference).reshape(-1).tolist()
    if any(isinstance(item, bool) for item in items):
        raise RegistryError(BAD_ARGUMENT, f"{name} 须为整数列表（布尔不是整数）")
    return [int(item) for item in items]


@wired
def build_point_stencil(
    session_id: str,
    points: Any = None,
    atom_of_point: Any = None,
    grid_shape: Any = None,
    cell: Any = None,
    mode: str = "lagrange8",
) -> dict:
    """见 ``adm.session.build_point_stencil``（G-A 任意点集紧凑 Lagrange 8 节点表）。

    ``points`` = ``(npoints, 3)`` 笛卡尔坐标（Bohr，内联或句柄；非有限坐标显式拒绝）；
    ``grid_shape`` 缺省 = 会话全局网格（每轴 ≥ 8，显式给出须等于会话网格）；``cell`` 缺省 =
    会话晶格；``mode`` 仅 ``"lagrange8"``（节点精确命中自动退化为单权 1）。
    返回小 descriptor（``data.stencil``）：``token``／``resident_bytes``（精确紧凑表字节账
    ``24·N·8 + 3·N·8``）／下标与布局约定；紧凑表驻留会话注册表（MPI 轨另存 server token），
    显式读回走 ``point_stencil_tables``。
    """
    session = session_of(session_id)
    coordinates = _as_real(_array_of(points, session_id, "points (npoints, 3)"), "points")
    shape = (
        None
        if grid_shape is None
        else [int(_count(axis, "grid_shape")) for axis in np.asarray(grid_shape).reshape(-1)]
    )
    matrix = (
        None
        if cell is None
        else _as_real(_array_of(cell, session_id, "cell"), "cell").reshape(3, 3)
    )
    descriptor = session_build_point_stencil(
        session,
        coordinates,
        atom_of_point=None if atom_of_point is None else _index_list(atom_of_point, "atom_of_point"),
        grid_shape=shape,
        cell=matrix,
        mode=str(mode),
    )
    return tool_meta(
        "build_point_stencil",
        session_build_point_stencil,
        session,
        session_id,
        quantity="point_stencil",
        symbol="W/Wᵀ",
        units="权无量纲 / 基格点整数下标",
        fmt={"weights": [descriptor["npoints"], 24], "base_index": [descriptor["npoints"], 3]},
        diagnostics={
            "resident_bytes": descriptor["resident_bytes"],
            "axis_nodes": descriptor["axis_nodes"],
            "server_token": descriptor["server_token"],
        },
        values={"stencil": descriptor},
        actions=_STENCIL_ACTIONS,
    )


@wired
def point_stencil_tables(session_id: str, stencil: Any = None) -> dict:
    """见 ``adm.session.point_stencil_tables``（ADR-0056 显式读回紧凑表小数组）。

    ``stencil`` = ``build_point_stencil`` 回的 token 字符串或 descriptor dict；返回
    ``weights (N,24) float64`` 与 ``base_index (N,3) int64``（超内联阈值落会话槽并回句柄）。
    """
    session = session_of(session_id)
    weights, bases = session_point_stencil_tables(session, stencil)
    handles = {}
    _store_large(session_id, handles, POINT_STENCIL_WEIGHTS_SLOT, weights)
    _store_large(session_id, handles, POINT_STENCIL_BASES_SLOT, bases)
    return tool_meta(
        "point_stencil_tables",
        session_point_stencil_tables,
        session,
        session_id,
        quantity="point_stencil_tables",
        symbol="W, b0",
        units="权无量纲 / 基格点整数下标",
        fmt={"weights": list(weights.shape), "base_index": list(bases.shape)},
        diagnostics={
            "npoints": int(weights.shape[0]),
            "weights_bytes": int(weights.nbytes),
            "base_bytes": int(bases.nbytes),
        },
        handles=handles or None,
        values={"weights": weights, "base_index": bases},
        actions=_STENCIL_ACTIONS,
    )


@wired
def stencil_gather_points(
    session_id: str,
    stencil: Any = None,
    batch: Any = None,
    ik: int = 0,
    input_space: str = "g",
) -> dict:
    """见 ``adm.session.stencil_gather_points``（G-A 点采样 ``W``：``ψ_points = W ψ``）。

    ``input_space="g"``：``batch`` = ``(nband, ng_w(ik))`` G 系数 → 既有 G→网格 FFT
    （``field_r = Σ_G c_G e^{iG·r}``，无 ``1/√volume``）→ 紧凑 gather；``input_space="grid"``：
    ``batch`` = ``(nband, nx·ny·nz)`` C-order 网格直接 gather（MPI 轨只支持 ``"g"``）。
    输出 ``(nband, npoints)`` complex128（≤ 内联阈值进 ``data.point_values``，超限落会话槽）。
    """
    session = session_of(session_id)
    values = np.ascontiguousarray(_array_of(batch, session_id, "batch"), dtype=np.complex128)
    result = np.asarray(
        session_stencil_gather_points(
            session, stencil, values, int(_count(ik, "ik")), str(input_space)
        ),
        dtype=np.complex128,
    )
    handles = {}
    _store_large(session_id, handles, POINT_VALUES_SLOT, result)
    return tool_meta(
        "stencil_gather_points",
        session_stencil_gather_points,
        session,
        session_id,
        quantity="point_values",
        symbol="ψ(r_p)",
        units="波函数点值（与输入同归一：grid 场无 1/√Ω；g 档 = fft_g_to_grid 口径）",
        fmt={"dtype": "complex128", "shape": [int(dim) for dim in result.shape]},
        diagnostics={
            "ik": int(ik),
            "input_space": str(input_space),
            "npoints": int(result.shape[1]),
        },
        handles=handles or None,
        values={"point_values": result},
        actions=_STENCIL_ACTIONS,
    )


@wired
def stencil_scatter_points(
    session_id: str,
    stencil: Any = None,
    point_values: Any = None,
    ik: int = 0,
    output_space: str = "g",
    scale: float | None = None,
) -> dict:
    """见 ``adm.session.stencil_scatter_points``（G-A 回散 ``Wᵀ``：精确转置）。

    ``point_values`` = ``(nband, npoints)``；``output_space="g"`` 返回
    ``scale · fft_grid_to_g(scatter(φ))`` 的球内行 ``(nband, ng_w(ik))``，``scale`` 缺省 =
    ``prod(grid_shape)`` ⇒ ``<Wψ, φ>_points == <ψ, W†φ>_G``（无权重内积）逐位成立；
    ``output_space="grid"`` 返回新分配网格增量 ``(nband, nx·ny·nz)``（调用方自行累加）。
    MPI 轨只支持 ``output_space="g"``。
    """
    session = session_of(session_id)
    values = np.ascontiguousarray(
        _array_of(point_values, session_id, "point_values (nband, npoints)"), dtype=np.complex128
    )
    result = np.asarray(
        session_stencil_scatter_points(
            session,
            stencil,
            values,
            int(_count(ik, "ik")),
            str(output_space),
            None if scale is None else float(scale),
        ),
        dtype=np.complex128,
    )
    handles = {}
    slot = POINT_VALUES_SLOT if str(output_space) == "grid" else STENCIL_COEFF_SLOT
    _store_large(session_id, handles, slot, result)
    return tool_meta(
        "stencil_scatter_points",
        session_stencil_scatter_points,
        session,
        session_id,
        quantity="scatter_points",
        symbol="Wᵀφ",
        units="grid 档 = 网格累加量；g 档 = scale 显式约定（缺省 prod(grid_shape)）",
        fmt={"dtype": "complex128", "shape": [int(dim) for dim in result.shape]},
        diagnostics={
            "ik": int(ik),
            "output_space": str(output_space),
            "scale": None if scale is None else float(scale),
        },
        handles=handles or None,
        values={"result": result},
        actions=_STENCIL_ACTIONS,
    )


@wired
def radial_basis_table(
    session_id: str,
    radial_nodes: Any = None,
    radial_values: Any = None,
    channel_angular: Any = None,
    cutoff_radius: float = 1.0,
    quantity: str = "values",
    radii: Any = None,
    unit: Any = None,
    offsets: Any = None,
    boundary: str = "not_a_knot",
) -> dict:
    """见 ``adm.session.radial_basis_table``（G-B 通用径向/基函数值与 ``∇_r`` 梯度表）。

    ``radial_nodes``/``radial_values`` 为纯数据（(n,) 或 (nchannel,n)）；``channel_angular`` 空 ⇒
    纯径向档（``nrows = 1``）；否则 ``nrows = Σ(2l+1)``（行序 = 通道序 → ``m = −l..+l``）。
    ``quantity ∈ {"values","gradient"}`；梯度输出 ``(3·nrows, npoint)``（行 =
    ``3·table_row + component``，即 ``∇_r``；原子位置导数按 ``∂/∂R_a f(r_p−R_a) = −∇_r f``
    由消费方取负号，核内不偷乘 −1）。点集自变量 = ``offsets (npoint,3)`` 或 ``radii``＋``unit``
    （二选一）；``radii > cutoff_radius`` 严格 0。
    """
    session = session_of(session_id)
    nodes = _as_real(
        _array_of(radial_nodes, session_id, "radial_nodes (n,)"), "radial_nodes"
    ).reshape(-1)
    functions = _as_real(
        _array_of(radial_values, session_id, "radial_values (n,) or (nchannel, n)"),
        "radial_values",
    )
    angular = _index_list(channel_angular, "channel_angular")
    point_radii = None if radii is None else _as_real(_array_of(radii, session_id, "radii"), "radii")
    point_unit = None if unit is None else _as_real(_array_of(unit, session_id, "unit"), "unit")
    point_offsets = (
        None if offsets is None else _as_real(_array_of(offsets, session_id, "offsets"), "offsets")
    )
    table = np.asarray(
        session_radial_basis_table(
            session,
            nodes,
            functions,
            angular,
            float(cutoff_radius),
            str(quantity),
            point_radii,
            point_unit,
            point_offsets,
            str(boundary),
        ),
        dtype=np.float64,
    )
    handles = {}
    _store_large(session_id, handles, RADIAL_BASIS_SLOT, table)
    return tool_meta(
        "radial_basis_table",
        session_radial_basis_table,
        session,
        session_id,
        quantity="radial_basis_table",
        symbol="f(r)·Y_lm 或 ∇_r f",
        units="f(r) 单位 × 球谐（无量纲）/ (f 单位 / Bohr)；∇_r 为对自变量导数（原子位置导数取 −∇_r）",
        fmt={"dtype": "float64", "shape": [int(dim) for dim in table.shape]},
        diagnostics={
            "quantity": str(quantity),
            "nrows": int(table.shape[0] // (3 if str(quantity) == "gradient" else 1)),
            "npoints": int(table.shape[1]),
            "channels": len(angular),
            "cutoff_radius": float(cutoff_radius),
        },
        handles=handles or None,
        values={"table": table},
        actions=("build_point_stencil", "stencil_gather_points", "inspect_field"),
    )


#: ``server._SPEC`` 的登记（tool 名 → (实现, docstring 来源, 可供性, 组名)）；组名取 ``kernel``。
SPEC: dict[str, tuple[Any, Any, tuple[str, ...], str]] = {
    "build_point_stencil": (
        build_point_stencil,
        session_build_point_stencil,
        _STENCIL_ACTIONS,
        "kernel",
    ),
    "point_stencil_tables": (
        point_stencil_tables,
        session_point_stencil_tables,
        _STENCIL_ACTIONS,
        "kernel",
    ),
    "stencil_gather_points": (
        stencil_gather_points,
        session_stencil_gather_points,
        _STENCIL_ACTIONS,
        "kernel",
    ),
    "stencil_scatter_points": (
        stencil_scatter_points,
        session_stencil_scatter_points,
        _STENCIL_ACTIONS,
        "kernel",
    ),
    "radial_basis_table": (
        radial_basis_table,
        session_radial_basis_table,
        ("build_point_stencil", "stencil_gather_points", "inspect_field"),
        "kernel",
    ),
}
