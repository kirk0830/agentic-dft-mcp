"""MCP tool 族：盒原语（6 个）——盒↔全局耦合 ``upload_wave_to_boxes`` /
``accumulate_boxes_to_grid``、盒局域 FFT ``box_fft_to_g`` / ``box_fft_g_to_boxes``、
盒局域 KB 窗 NUFFT ``spread_g_to_boxes`` / ``gather_boxes_to_g``。

**薄包装纪律**：公式全在 :mod:`adm.session._box_coupling`、:mod:`adm.session._box_fft`、
:mod:`adm.session._box_spectral` 与原语 docstring 里；本层只做 **JSON/句柄 → numpy** 的
入参解析、大输出落会话槽与 metadata 打包，不加物理、不做 fusion、不改原语契约/签名。

数据面（与既有数据平面完全同源，不新造通道）：

- 数组入参经 :func:`adm.mcp._values.resolve_array` 解析（内联 JSON / 备料句柄 /
  caller-owned 会话槽句柄；驻留字段句柄按既有契约拒绝）；边界只做 C 连续/dtype 规范化
  （已是 C 连续 complex128 时零拷贝返回同一对象，``accumulate_boxes_to_grid`` 的 ``+=``
  就地语义因此对会话槽句柄成立）。
- 大输出（> :data:`adm.mcp._metadata.INLINE_ELEMENT_LIMIT`）落既有会话槽（:func:`materialise`）
  并回句柄，小输出内联进 ``data``；回传句柄可作后续 tool 的数组入参复用。

三轨（ADR-0062 K3/K5）：threads 轨实装；MPI 轨显式拒绝（原语 ``NotImplementedError`` 指路
计算服务器编排层 B6）；GPU 轨 declare-unsupported（:mod:`adm.session._gpu.unsupported` 同形桩）。
description 单一来源（ADR-0042 D5）：tool description 由 :func:`adm.mcp._wiring.describe_tool`
取目标原语 docstring，本文件不另写一份描述。
"""

from __future__ import annotations

from typing import Any

import numpy as np

from adm.session import Session
from adm.session._box_coupling import accumulate_boxes_to_grid as coupling_accumulate
from adm.session._box_coupling import upload_wave_to_boxes as coupling_upload

from ._metadata import INLINE_ELEMENT_LIMIT
from ._registry import RegistryError
from ._tools_grid import _as_real, _as_scalar, _handles_of
from ._values import BAD_ARGUMENT, resolve_array
from ._wiring import materialise, session_of, tool_meta, wired

__all__ = [
    "SPEC",
    "accumulate_boxes_to_grid",
    "box_fft_g_to_boxes",
    "box_fft_to_g",
    "gather_boxes_to_g",
    "spread_g_to_boxes",
    "upload_wave_to_boxes",
]

#: 会话槽名（caller-owned 大输出；不与 :data:`adm.mcp._fields.FIELDS` 重名）。
BOX_VALUES_SLOT = "box_values"
BOX_GRID_SLOT = "box_grid_values"
BOX_FFT_COEFF_SLOT = "box_fft_coeff"
BOX_FFT_VALUES_SLOT = "box_fft_values"
BOX_SPREAD_SLOT = "box_spread_values"
BOX_GATHER_SLOT = "box_gather_coefficients"


def _count(value: object, name: str) -> int:
    """MCP 边界计数入参：必填非负整数（布尔/负数/非整数显式拒绝）。"""
    if value is None:
        raise RegistryError(BAD_ARGUMENT, f"{name} 必填（非负整数）")
    if isinstance(value, (bool, np.bool_)):
        raise RegistryError(BAD_ARGUMENT, f"{name} 须为非负整数（布尔不是计数）")
    try:
        integer = int(value)
    except (TypeError, ValueError) as error:
        raise RegistryError(BAD_ARGUMENT, f"{name} 须为非负整数，收到 {value!r}") from error
    if integer < 0:
        raise RegistryError(BAD_ARGUMENT, f"{name} 须为非负整数，收到 {value!r}")
    return integer


def _array_of(reference: object, session_id: str, name: str) -> np.ndarray:
    """必填入参数组 → 原始 numpy 数组（保留 dtype，供原语按契约拒绝/接受）。"""
    if reference is None:
        raise RegistryError(BAD_ARGUMENT, f"{name} 必填")
    resolved = resolve_array(reference, session_id)
    if resolved is None:
        raise RegistryError(BAD_ARGUMENT, f"{name} 不得解析为空")
    return np.ascontiguousarray(np.asarray(resolved))


def _scalar_array(reference: object, session_id: str, name: str) -> np.ndarray:
    """复/实标量档入参：complex → complex128，实数 → float64（C 连续；边界规范化）。"""
    return _as_scalar(_array_of(reference, session_id, name))


def _real_array(reference: object, session_id: str, name: str) -> np.ndarray:
    """实数入参：复数显式拒绝，float64 C 连续。"""
    return _as_real(_array_of(reference, session_id, name), name)


def _store_large(
    session_id: str, handles: dict[str, str], slot: str, result: np.ndarray
) -> None:
    """超内联阈值的输出落既有会话槽（≤ 阈值内联进 ``data``，不产生槽句柄）。"""
    if int(result.size) > INLINE_ELEMENT_LIMIT:
        handles[slot] = materialise(session_id, slot, result)


@wired
def upload_wave_to_boxes(
    session_id: str,
    ik: int = 0,
    batch: Any = None,
    route: str = "grid_gather",
) -> dict:
    """见 :func:`adm.session._box_coupling.upload_wave_to_boxes`（ψ_G → 盒自有格点值）。

    ``route ∈ {"grid_gather","grid_refine","spline","spectral","box_nufft"}``（枚举单维分派）；
    其中 ``spectral`` **仅 oracle/小例验证，禁生产**（返回 ``diagnostics.oracle_only=true``）。
    ``batch`` 经既有 :func:`resolve_array` 数据面解析，按原语契约须 complex128（不做隐式转换）。
    输出 (nband, Σnb) complex128：≤ 内联阈值进 ``data.box_values``；超限落会话槽
    ``box_values`` 并回 ``handles.box_values``（可复用作后续原语的数组入参）。
    """
    session = session_of(session_id)
    values = _array_of(batch, session_id, "batch (nband, ng) complex128")
    result = np.asarray(session.upload_wave_to_boxes(_count(ik, "ik"), values, str(route)))
    handles = _handles_of(session, session_id)
    _store_large(session_id, handles, BOX_VALUES_SLOT, result)
    oracle_only = str(route) == "spectral"
    diagnostics: dict[str, Any] = {
        "route": str(route),
        "oracle_only": oracle_only,
        "nbands": int(result.shape[0]),
        "ng": int(values.shape[1]),
        "box_point_count": int(result.shape[1]),
    }
    if oracle_only:
        diagnostics["route_note"] = "spectral 路线仅 oracle/小例验证，禁生产（B5 生产策略禁选）"
    return tool_meta(
        "upload_wave_to_boxes",
        coupling_upload,
        session,
        session_id,
        quantity=BOX_VALUES_SLOT,
        symbol="ψ(r_box)",
        units="波函数系数的实空间盒格点值（本原语不含 1/√Ω）",
        fmt={
            "dtype": "complex128",
            "shape": [int(dimension) for dimension in result.shape],
            "layout": "(nband, Σnb) C 连续（逐盒按 box_grid_* 顺序拼接）",
            "space": "r",
            "normalization": "无 1/√Ω（属算符层）",
        },
        diagnostics=diagnostics,
        handles=handles,
        values={BOX_VALUES_SLOT: result},
        actions=("accumulate_boxes_to_grid", "box_fft_to_g", "gather_boxes_to_g"),
    )


@wired
def accumulate_boxes_to_grid(
    session_id: str,
    box_values: Any = None,
    nbands: int | None = None,
    grid_values: Any = None,
) -> dict:
    """见 :func:`adm.session._box_coupling.accumulate_boxes_to_grid`（C3 返回耦合的真离散伴随 Wᵀ）。

    ``box_values`` (nband, Σnb) 与 ``grid_values`` (nband, prod(stencil_grid_shape)) 均为
    complex128，经既有 :func:`resolve_array` 数据面解析；**就地 += 并返回同一
    ``grid_values``**（传入会话槽句柄时槽内数组原地更新）。输出超内联阈值落会话槽
    ``box_grid_values`` 并回句柄；随后返回 G 的全局 FFT 由调用方消费既有原语（禁第二套 FFT）。
    """
    session = session_of(session_id)
    box_array = _scalar_array(box_values, session_id, "box_values (nband, Σnb) complex128")
    grid_array = _scalar_array(
        grid_values, session_id, "grid_values (nband, prod(stencil_grid_shape)) complex128"
    )
    count = _count(nbands, "nbands")
    result = np.asarray(session.accumulate_boxes_to_grid(box_array, count, grid_array))
    handles = _handles_of(session, session_id)
    _store_large(session_id, handles, BOX_GRID_SLOT, result)
    return tool_meta(
        "accumulate_boxes_to_grid",
        coupling_accumulate,
        session,
        session_id,
        quantity=BOX_GRID_SLOT,
        symbol="Wᵀf",
        units="与输入盒值/网格同单位（本原语不含 1/Ω）",
        fmt={
            "dtype": "complex128",
            "shape": [int(dimension) for dimension in result.shape],
            "layout": "(nband, prod(stencil_grid_shape)) C 连续",
            "space": "r",
            "normalization": "无 1/Ω（属算符层）",
        },
        diagnostics={
            "nbands": count,
            "grid_point_count": int(result.shape[-1]),
            "accumulate": "in_place_add",
            "returns_input_buffer": True,
        },
        handles=handles,
        values={BOX_GRID_SLOT: result},
        actions=("grid_to_g", "inspect_field"),
    )


@wired
def box_fft_to_g(session_id: str, values: Any = None, nbands: int | None = None) -> dict:
    """见 :meth:`adm.session.Session.box_fft_to_g`（threads 轨盒局部 FFT 正变换）。

    ``values`` (nbands, Σnb) 经既有 :func:`resolve_array` 数据面解析（float64 或 complex128）；
    消费 ``init_box_fft`` 驻留 plan（重复 act 零重建）；输出 complex128 (nbands, Σnb)：
    ≤ 内联阈值进 ``data.box_fft_coeff``，超限落会话槽 ``box_fft_coeff`` 并回句柄。
    """
    session = session_of(session_id)
    array = _scalar_array(values, session_id, "values (nbands, Σnb) float64/complex128")
    count = _count(nbands, "nbands")
    result = np.asarray(session.box_fft_to_g(array, count))
    handles = _handles_of(session, session_id)
    _store_large(session_id, handles, BOX_FFT_COEFF_SLOT, result)
    return tool_meta(
        "box_fft_to_g",
        Session.box_fft_to_g,
        session,
        session_id,
        quantity=BOX_FFT_COEFF_SLOT,
        symbol="ψ̃(G_box)",
        units="盒局部 FFT 系数（正变换每盒 fftn/nb）",
        fmt={
            "dtype": "complex128",
            "shape": [int(dimension) for dimension in result.shape],
            "layout": "(nbands, Σnb) C 连续（逐盒分块）",
            "space": "g",
            "normalization": "逐盒正 FFT 除以盒点数 nb（见原语）",
        },
        diagnostics={
            "nbands": count,
            "box_point_count": int(result.shape[-1]),
        },
        handles=handles,
        values={BOX_FFT_COEFF_SLOT: result},
        actions=("box_fft_g_to_boxes", "inspect_field"),
    )


@wired
def box_fft_g_to_boxes(session_id: str, coeff: Any = None, nbands: int | None = None) -> dict:
    """见 :meth:`adm.session.Session.box_fft_g_to_boxes`（threads 轨盒局部 FFT 逆变换）。

    ``coeff`` (nbands, Σnb) complex128 经既有 :func:`resolve_array` 数据面解析；消费
    ``init_box_fft`` 驻留 plan（重复 act 零重建）；输出 complex128 (nbands, Σnb)：
    ≤ 内联阈值进 ``data.box_fft_values``，超限落会话槽 ``box_fft_values`` 并回句柄。
    """
    session = session_of(session_id)
    array = _scalar_array(coeff, session_id, "coeff (nbands, Σnb) complex128")
    count = _count(nbands, "nbands")
    result = np.asarray(session.box_fft_g_to_boxes(array, count))
    handles = _handles_of(session, session_id)
    _store_large(session_id, handles, BOX_FFT_VALUES_SLOT, result)
    return tool_meta(
        "box_fft_g_to_boxes",
        Session.box_fft_g_to_boxes,
        session,
        session_id,
        quantity=BOX_FFT_VALUES_SLOT,
        symbol="ψ(r_box)",
        units="盒局部逆 FFT 的盒格点值（逆变换乘 nb）",
        fmt={
            "dtype": "complex128",
            "shape": [int(dimension) for dimension in result.shape],
            "layout": "(nbands, Σnb) C 连续（逐盒分块）",
            "space": "r",
            "normalization": "逐盒逆 FFT 乘盒点数 nb（见原语；与正变换互逆）",
        },
        diagnostics={
            "nbands": count,
            "box_point_count": int(result.shape[-1]),
        },
        handles=handles,
        values={BOX_FFT_VALUES_SLOT: result},
        actions=("box_fft_to_g", "accumulate_boxes_to_grid", "inspect_field"),
    )


@wired
def spread_g_to_boxes(
    session_id: str,
    coefficients: Any = None,
    nbands: int | None = None,
    ng: int | None = None,
    g_vectors: Any = None,
) -> dict:
    """见 :meth:`adm.session.Session.spread_g_to_boxes`（threads 轨 type-2 KB 窗 NUFFT）。

    ``kernel_width`` 不是本 tool 入参：它在 setup 期由 ``init_box_spectral(kernel_width)``
    声明（描述符可见；容差档 w=8 ≤1e-8、w=12 ≤1e-12）。``coefficients`` (nbands, ng) complex128、
    ``g_vectors`` (ng, 3) float64 走既有 :func:`resolve_array` 数据面；输出 (nbands, Σnb)
    complex128：≤ 内联阈值进 ``data.box_spread_values``，超限落会话槽 ``box_spread_values``。
    """
    session = session_of(session_id)
    coefficient_array = _scalar_array(coefficients, session_id, "coefficients (nbands, ng) complex128")
    vector_array = _real_array(g_vectors, session_id, "g_vectors (ng, 3) float64")
    band_count = _count(nbands, "nbands")
    vector_count = _count(ng, "ng")
    result = np.asarray(
        session.spread_g_to_boxes(coefficient_array, band_count, vector_count, vector_array)
    )
    handles = _handles_of(session, session_id)
    _store_large(session_id, handles, BOX_SPREAD_SLOT, result)
    descriptor = session.box_spectral_descriptor()
    return tool_meta(
        "spread_g_to_boxes",
        Session.spread_g_to_boxes,
        session,
        session_id,
        quantity=BOX_SPREAD_SLOT,
        symbol="ψ(r_box)",
        units="波函数系数的实空间盒点值（KB 窗 NUFFT type-2；无 1/√Ω）",
        fmt={
            "dtype": "complex128",
            "shape": [int(dimension) for dimension in result.shape],
            "layout": "(nbands, Σnb) C 连续（逐盒按 box_grid_* 顺序拼接）",
            "space": "r",
            "normalization": "无 1/√Ω（属算符层）",
        },
        diagnostics={
            "nbands": band_count,
            "ng": vector_count,
            "box_point_count": int(result.shape[-1]),
            "kernel_width": int(descriptor["kernel_width"]),
        },
        handles=handles,
        values={BOX_SPREAD_SLOT: result},
        actions=("gather_boxes_to_g", "upload_wave_to_boxes", "inspect_field"),
    )


@wired
def gather_boxes_to_g(
    session_id: str,
    values: Any = None,
    nbands: int | None = None,
    ng: int | None = None,
    g_vectors: Any = None,
) -> dict:
    """见 :meth:`adm.session.Session.gather_boxes_to_g`（threads 轨 type-1 KB 窗 NUFFT，C2 备选）。

    ``kernel_width`` 不是本 tool 入参：它在 setup 期由 ``init_box_spectral(kernel_width)``
    声明（描述符可见；容差档 w=8 ≤1e-8、w=12 ≤1e-12）。``values`` (nbands, Σnb) complex128、
    ``g_vectors`` (ng, 3) float64 走既有 :func:`resolve_array` 数据面；输出 (nbands, ng)
    complex128：≤ 内联阈值进 ``data.box_gather_coefficients``，超限落会话槽
    ``box_gather_coefficients``。C2 是返回耦合备选路线（不是必胜路线；生产缺省为 C3）。
    """
    session = session_of(session_id)
    values_array = _scalar_array(values, session_id, "values (nbands, Σnb) complex128")
    vector_array = _real_array(g_vectors, session_id, "g_vectors (ng, 3) float64")
    band_count = _count(nbands, "nbands")
    vector_count = _count(ng, "ng")
    result = np.asarray(
        session.gather_boxes_to_g(values_array, band_count, vector_count, vector_array)
    )
    handles = _handles_of(session, session_id)
    _store_large(session_id, handles, BOX_GATHER_SLOT, result)
    descriptor = session.box_spectral_descriptor()
    return tool_meta(
        "gather_boxes_to_g",
        Session.gather_boxes_to_g,
        session,
        session_id,
        quantity=BOX_GATHER_SLOT,
        symbol="ψ_G",
        units="倒空间系数（KB 窗 NUFFT type-1，spread 的离散伴随）",
        fmt={
            "dtype": "complex128",
            "shape": [int(dimension) for dimension in result.shape],
            "layout": "(nbands, ng) C 连续",
            "space": "g",
            "normalization": "与 spread_g_to_boxes 伴随配对（无额外归一化）",
        },
        diagnostics={
            "nbands": band_count,
            "ng": vector_count,
            "kernel_width": int(descriptor["kernel_width"]),
        },
        handles=handles,
        values={BOX_GATHER_SLOT: result},
        actions=("spectral_sum", "inspect_field"),
    )


#: ``server._SPEC`` 的六条登记（与 server.py 的表同形：tool 名 → (实现, 描述来源, 可供性, 组名)）。
#: 独立成表只为让 server.py 的代码行数硬门（ADR-0028 §1）不因新增登记而超限。
SPEC: dict[str, tuple[Any, Any, tuple[str, ...], str]] = {
    "upload_wave_to_boxes": (
        upload_wave_to_boxes,
        coupling_upload,
        ("accumulate_boxes_to_grid", "box_fft_to_g", "gather_boxes_to_g"),
        "kernel",
    ),
    "accumulate_boxes_to_grid": (
        accumulate_boxes_to_grid,
        coupling_accumulate,
        ("grid_to_g", "inspect_field"),
        "kernel",
    ),
    "box_fft_to_g": (
        box_fft_to_g,
        Session.box_fft_to_g,
        ("box_fft_g_to_boxes", "inspect_field"),
        "kernel",
    ),
    "box_fft_g_to_boxes": (
        box_fft_g_to_boxes,
        Session.box_fft_g_to_boxes,
        ("box_fft_to_g", "accumulate_boxes_to_grid", "inspect_field"),
        "kernel",
    ),
    "spread_g_to_boxes": (
        spread_g_to_boxes,
        Session.spread_g_to_boxes,
        ("gather_boxes_to_g", "upload_wave_to_boxes", "inspect_field"),
        "kernel",
    ),
    "gather_boxes_to_g": (
        gather_boxes_to_g,
        Session.gather_boxes_to_g,
        ("spectral_sum", "inspect_field"),
        "kernel",
    ),
}
