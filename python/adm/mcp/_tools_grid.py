"""MCP tool 族：通用网格与谱原语（4 个）——盒加权内积 ``integrate_boxes`` / 周期网格插值
``interpolate_grid`` / 任意点集 ψ 取值 ``spectral_sum`` / 球格点构造 ``build_spherical_grid``。

**薄包装纪律**：公式全在 :mod:`adm.scf.quadrature`（setup 格点构造 + W1 核接线）、
:mod:`adm.scf.periodic_grid`（W2 核接线）与 :mod:`adm.pw`（W4 谱求和热点核）里；本层只做
**JSON/句柄 → numpy** 的入参解析、两相句柄协议与 metadata 打包，不加物理、不做 fusion。

数据面（与既有数据平面完全同源，不新造通道）：

- 数组入参经 :func:`adm.mcp._values.resolve_array` 解析：内联 JSON 数组、备料句柄
  （``buf://prep/...``）或 caller-owned 会话槽句柄（``buf://session/<id>/<name>``，如
  ``accumulate_rho`` 回传的 C-order 全网格）。**驻留字段句柄**（布局行序）按既有契约被拒，
  避免静默错序；agent 的读/改/写回仍走既有 ``inspect_field`` / ``push_field``。
- 大输出（> :data:`adm.mcp._metadata.INLINE_ELEMENT_LIMIT`）落既有会话槽（:func:`materialise`）
  并回句柄，小输出内联进 ``data``。
- ``interpolate_grid`` 的两相协议（D10 数据存在性单维分派，无布尔旗标）：给 ``values`` + ``cell``
  时构一次 W2 句柄并登记进既有备料槽（``buf://prep/interpolator<N>``），返回的
  ``handles.interpolator`` 可在后续调用里作为 ``interpolator`` 入参复用——**不重建样条句柄**；
  两路互斥，同时给或都不给显式回 ``bad_argument`` 错误 metadata。
"""

from __future__ import annotations

from typing import Any

import numpy as np

import adm

from adm.scf.periodic_grid import build_interpolator, interpolate_grid as grid_interpolate
from adm.scf.quadrature import build_spherical_grid as spherical_grid
from adm.scf.quadrature import integrate_boxes as box_integrate

from ._metadata import INLINE_ELEMENT_LIMIT
from ._registry import RegistryError
from ._values import BAD_ARGUMENT, PREP_PREFIX, is_handle, prep_book, resolve_array
from ._wiring import materialise, session_of, tool_meta, wired

__all__ = ["SPEC", "build_spherical_grid", "integrate_boxes", "interpolate_grid", "spectral_sum"]

#: 会话槽名：大输出的 caller-owned 数组（与既有槽表同名覆盖语义一致）。
BOX_INTEGRALS_SLOT = "box_integrals"
INTERPOLATED_SLOT = "interpolated_grid"
SPECTRAL_VALUES_SLOT = "spectral_values"
SPHERICAL_POINTS_SLOT = "spherical_points"
SPHERICAL_WEIGHTS_SLOT = "spherical_weights"


def _handles_of(session: object, session_id: str) -> dict[str, str]:
    """当前可取驻留场句柄表（显式给 ``handles`` 时补这一份，同 ``_tools_numeric`` 口径）。"""
    from ._data import resident_handles  # noqa: PLC0415

    return resident_handles(session, str(session_id))


def _as_real(array: np.ndarray, name: str) -> np.ndarray:
    """MCP 边界实数组：复数拒绝、float64 C 连续（编码转换在边界，核内仍零拷贝借用）。"""
    if np.iscomplexobj(array):
        raise RegistryError(BAD_ARGUMENT, f"{name} 必须是实数数组，收到复数 dtype")
    return np.ascontiguousarray(array, dtype=np.float64)


def _as_scalar(array: np.ndarray) -> np.ndarray:
    """MCP 边界场值数组：复数 → complex128，实数 → float64（C 连续）。"""
    if np.iscomplexobj(array):
        return np.ascontiguousarray(array, dtype=np.complex128)
    return np.ascontiguousarray(array, dtype=np.float64)


def _box_items(reference: object, name: str) -> list[object]:
    """逐盒数组入参 → 逐项引用列表（支持单个句柄/数组 = 单盒；列表/元组 = 逐盒）。"""
    if reference is None:
        raise RegistryError(BAD_ARGUMENT, f"{name} 必须给出（逐盒数组列表；单盒也写成一项列表）")
    if isinstance(reference, (list, tuple)):
        return list(reference)
    if is_handle(reference) and str(reference).startswith(PREP_PREFIX):
        item = prep_book().get(str(reference))
        if isinstance(item, (list, tuple)):
            return list(item)
    return [reference]


def _box_tables(reference: object, session_id: str, name: str, *, real: bool) -> list[np.ndarray]:
    """把逐盒入参解析成 numpy 数组列表（内联 / 备料句柄 / caller-owned 会话槽句柄）。"""
    tables: list[np.ndarray] = []
    for item in _box_items(reference, name):
        if item is None:
            raise RegistryError(BAD_ARGUMENT, f"{name} 的逐盒项不得为 None")
        resolved = resolve_array(item, session_id)
        if resolved is None:
            raise RegistryError(BAD_ARGUMENT, f"{name} 的逐盒项解析为空")
        array = np.asarray(resolved)
        tables.append(_as_real(array, name) if real else _as_scalar(array))
    return tables


def _cell_array(reference: object, session_id: str) -> np.ndarray:
    """晶格矢入参：(3, 3) float64 C 连续（行 = 晶格矢，Bohr）。"""
    resolved = resolve_array(reference, session_id)
    if resolved is None:
        raise RegistryError(BAD_ARGUMENT, "cell 不得为空")
    cell = _as_real(np.asarray(resolved), "cell")
    if cell.shape != (3, 3):
        raise RegistryError(BAD_ARGUMENT, f"cell 必须是 (3, 3) float64，收到形状 {cell.shape}")
    return cell


def _values_array(reference: object, session_id: str) -> np.ndarray:
    """网格场值入参：(nx, ny, nz) C 连续 float64/complex128（形状由 W2 绑定显式校验）。"""
    resolved = resolve_array(reference, session_id)
    if resolved is None:
        raise RegistryError(BAD_ARGUMENT, "values 不得为空")
    return _as_scalar(np.asarray(resolved))


def _interpolator_of(reference: object) -> object:
    """从既有备料槽取回已构建的 W2 句柄（只接受备料槽句柄，类型不符显式拒绝）。"""
    if not is_handle(reference) or not str(reference).startswith(PREP_PREFIX):
        raise RegistryError(
            BAD_ARGUMENT,
            f"interpolator 须是 interpolate_grid 前次返回的 buf://prep/... 句柄，收到 {reference!r}",
        )
    item = prep_book().get(str(reference))
    if not isinstance(item, adm.pw.PeriodicGridInterpolator):
        raise RegistryError(
            BAD_ARGUMENT,
            f"{str(reference)!r} 指向的不是网格插值句柄（{type(item).__name__}）",
        )
    return item


@wired
def integrate_boxes(
    session_id: str,
    points: Any = None,
    weights: Any = None,
    f_values: Any = None,
    g_values: Any = None,
) -> dict:
    """见 :func:`adm.scf.quadrature.integrate_boxes`（盒加权内积 ⟨f|g⟩ = Σ conj(f)·g·w）。

    入参均为**逐盒数组列表**（单盒也写成一项列表）；每项可以是内联 JSON 数组、备料句柄或
    caller-owned 会话槽句柄（C-order；驻留字段句柄按既有契约拒绝）。``f_values``/``g_values``
    支持复数（内联 ``{"real": [...], "imag": [...]}`` 或复数句柄），两表须同标量档。
    输出 (nbox,) 标量数组：≤ 内联阈值进 ``data.box_integrals``；超限落会话槽
    ``box_integrals`` 并回 ``handles.box_integrals``。
    """
    session = session_of(session_id)
    points_tables = _box_tables(points, session_id, "points", real=True)
    weights_tables = _box_tables(weights, session_id, "weights", real=True)
    f_tables = _box_tables(f_values, session_id, "f_values", real=False)
    g_tables = _box_tables(g_values, session_id, "g_values", real=False)
    # BoxQuadrature 只是通讯域引用的 O(1) 包装句柄（不持有、不拷贝任何格点/权重表）；
    # 表由调用方传入并复用（setup 期构造一次，求值期反复消费）。
    quadrature = adm.pw.BoxQuadrature(adm.parallel.CommunicationDomain())
    result = box_integrate(quadrature, points_tables, weights_tables, f_tables, g_tables)
    handles = _handles_of(session, session_id)
    if int(result.size) > INLINE_ELEMENT_LIMIT:
        handles[BOX_INTEGRALS_SLOT] = materialise(session_id, BOX_INTEGRALS_SLOT, result)
    scalar_kind = "complex128" if np.iscomplexobj(result) else "float64"
    return tool_meta(
        "integrate_boxes",
        box_integrate,
        session,
        session_id,
        quantity=BOX_INTEGRALS_SLOT,
        symbol="⟨f|g⟩_box",
        units="f·g·w 的乘积单位（本原语不含 1/Ω）",
        fmt={
            "dtype": scalar_kind,
            "shape": [int(result.size)],
            "layout": "逐盒一维 (nbox,) C 连续",
            "space": "table",
            "normalization": "不含 1/Ω 等归一化因子（属算符层）",
        },
        diagnostics={
            "box_count": int(result.size),
            "scalar_kind": scalar_kind,
            "conjugation": "first_argument",
        },
        handles=handles,
        values={BOX_INTEGRALS_SLOT: result},
        actions=("inspect_field",),
    )


@wired
def interpolate_grid(
    session_id: str,
    points: Any = None,
    values: Any = None,
    cell: Any = None,
    interpolator: Any = None,
) -> dict:
    """见 :func:`adm.scf.periodic_grid.interpolate_grid`（周期均匀 3D 网格 →

    目标点的批量插值；值周期、缝处导数不连续、复场可达、不含 1/Ω）。

    两相句柄协议（数据存在性单维分派，无布尔旗标）：

    - **建句柄 + 求值**：给 ``values``（(nx, ny, nz) C 连续 float64/complex128）与 ``cell``
      （(3, 3) 行 = 晶格矢 Bohr），本调用构造一次 W2 句柄并登记进备料槽，返回的
      ``handles.interpolator`` 可复用；
    - **复用句柄求值**：给 ``interpolator``（前次返回的 ``buf://prep/...`` 句柄）时不重建表；
      此时再给 ``values``/``cell`` 会被显式拒绝（换网格须重建句柄）。

    ``points`` 恒必填（(n, 3) float64 目标点，Bohr；内联或槽句柄）。输出 (n,) 数组：
    ≤ 内联阈值进 ``data.interpolated_values``；超限落会话槽 ``interpolated_grid`` 并回
    ``handles.interpolated_grid``（可用既有 ``push_field`` 写回驻留场）。
    """
    session = session_of(session_id)
    if points is None:
        raise RegistryError(BAD_ARGUMENT, "points 恒必填（(n, 3) float64 目标点，Bohr）")
    resolved_points = resolve_array(points, session_id)
    if resolved_points is None:
        raise RegistryError(BAD_ARGUMENT, "points 不得为空")
    target_points = _as_real(np.asarray(resolved_points), "points")
    if interpolator is not None:
        if values is not None or cell is not None:
            raise RegistryError(
                BAD_ARGUMENT,
                "给了 interpolator 句柄时不得再给 values/cell（两路互斥；换网格须重建句柄）",
            )
        handle = _interpolator_of(interpolator)
        handle_ref = str(interpolator)
        handle_source = "reused"
    else:
        if values is None or cell is None:
            raise RegistryError(
                BAD_ARGUMENT,
                "须给 values + cell（新建句柄）或 interpolator（复用已有句柄），两者不可都缺",
            )
        handle = build_interpolator(
            _values_array(values, session_id), _cell_array(cell, session_id)
        )
        handle_ref = prep_book().put("interpolator", handle)
        handle_source = "built"
    result = grid_interpolate(handle, target_points)
    handles = _handles_of(session, session_id)
    handles["interpolator"] = handle_ref
    if int(result.size) > INLINE_ELEMENT_LIMIT:
        handles[INTERPOLATED_SLOT] = materialise(session_id, INTERPOLATED_SLOT, result)
    scalar_kind = "complex128" if np.iscomplexobj(result) else "float64"
    return tool_meta(
        "interpolate_grid",
        grid_interpolate,
        session,
        session_id,
        quantity=INTERPOLATED_SLOT,
        symbol="f(r_target)",
        units="同网格场值单位（本原语不含 1/Ω）",
        fmt={
            "dtype": scalar_kind,
            "shape": [int(result.size)],
            "layout": "(n,) C 连续",
            "space": "r",
            "normalization": "不含 1/Ω 等归一化因子（属算符层）",
        },
        diagnostics={
            "n_points": int(result.size),
            "scalar_kind": scalar_kind,
            "handle_source": handle_source,
            "components": 2 if scalar_kind == "complex128" else 1,
        },
        handles=handles,
        values={INTERPOLATED_SLOT: result},
        actions=("push_field", "inspect_field"),
    )


@wired
def spectral_sum(
    session_id: str,
    coefficients: Any = None,
    g_vectors: Any = None,
    points: Any = None,
) -> dict:
    """见 :func:`adm.pw.spectral_sum`（任意点集波函数取值 ψ_b(r_p)=Σ_G c_{b,G}·exp(+iG·r_p)）。

    **无 1/√Ω**（归一化属算符层）；``g_vectors`` 是 G+k 笛卡尔矢量（Bohr⁻¹，G 行序由调用方
    给定、核不重排）。三数组经既有 :func:`resolve_array` 数据面（内联 / 备料句柄 / 会话槽
    句柄）；``coefficients`` 须 complex128（标量档沿 W4 绑定），``g_vectors``/``points`` 为
    float64（形状/dtype 拒绝沿绑定层）。输出 (nbands, n) complex128：≤ 内联阈值进
    ``data.spectral_values``；超限落会话槽 ``spectral_values`` 并回 ``handles.spectral_values``。
    """
    session = session_of(session_id)
    if coefficients is None or g_vectors is None or points is None:
        raise RegistryError(
            BAD_ARGUMENT,
            "coefficients (nbands, ng)、g_vectors (ng, 3)、points (n, 3) 均必填",
        )
    resolved_coefficients = resolve_array(coefficients, session_id)
    resolved_vectors = resolve_array(g_vectors, session_id)
    resolved_points = resolve_array(points, session_id)
    if resolved_coefficients is None or resolved_vectors is None or resolved_points is None:
        raise RegistryError(BAD_ARGUMENT, "coefficients/g_vectors/points 不得解析为空")
    coefficient_array = _as_scalar(np.asarray(resolved_coefficients))
    vector_array = _as_real(np.asarray(resolved_vectors), "g_vectors")
    point_array = _as_real(np.asarray(resolved_points), "points")
    result = adm.pw.spectral_sum(coefficient_array, vector_array, point_array)
    handles = _handles_of(session, session_id)
    if int(result.size) > INLINE_ELEMENT_LIMIT:
        handles[SPECTRAL_VALUES_SLOT] = materialise(session_id, SPECTRAL_VALUES_SLOT, result)
    return tool_meta(
        "spectral_sum",
        adm.pw.spectral_sum,
        session,
        session_id,
        quantity=SPECTRAL_VALUES_SLOT,
        symbol="ψ_b(r_p)",
        units="波函数系数单位（本原语不含 1/√Ω）",
        fmt={
            "dtype": "complex128",
            "shape": [int(dimension) for dimension in result.shape],
            "layout": "(nbands, n) C 连续",
            "space": "r",
            "normalization": "无 1/√Ω（属算符层）",
        },
        diagnostics={
            "nbands": int(coefficient_array.shape[0]),
            "ng": int(coefficient_array.shape[1]),
            "n_points": int(point_array.shape[0]),
        },
        handles=handles,
        values={SPECTRAL_VALUES_SLOT: result},
        actions=("integrate_boxes",),
    )


@wired
def build_spherical_grid(
    session_id: str,
    radial_order: int,
    angular_order: int,
    outer_radius: float,
) -> dict:
    """见 :func:`adm.scf.quadrature.build_spherical_grid`（整球求积格点构造）。

    径向 = Treutler-M4 **简化变体**（ξ = 1/ln2、α = 0.6、内端钉 r = 0，单边界简化，非完整
    M4 调参）+ Fejér-1 权重（对次数 ≤ order−1 精确，**不是** order 阶）；角度 = Lebedev
    （Σw = 4π）；**r² 在组合层乘入**权重（Bohr³）。1D 径向权重和与 ``outer_radius`` 有
    ~5e-7 量级系统偏差（α < 1 端点可积发散；3D 含 r² 积分不受影响）。输出 points (n, 3)
    与 weights (n,)：各自 ≤ 内联阈值内联，超限落会话槽 ``spherical_points`` /
    ``spherical_weights`` 并回同名句柄（句柄可作后续原语的数组入参复用）。
    """
    session = session_of(session_id)
    points, weights = spherical_grid(radial_order, angular_order, outer_radius)
    handles = _handles_of(session, session_id)
    if int(points.size) > INLINE_ELEMENT_LIMIT:
        handles[SPHERICAL_POINTS_SLOT] = materialise(session_id, SPHERICAL_POINTS_SLOT, points)
    if int(weights.size) > INLINE_ELEMENT_LIMIT:
        handles[SPHERICAL_WEIGHTS_SLOT] = materialise(session_id, SPHERICAL_WEIGHTS_SLOT, weights)
    return tool_meta(
        "build_spherical_grid",
        spherical_grid,
        session,
        session_id,
        quantity="spherical_grid",
        symbol="(r_p, w_p)",
        units="points: Bohr；weights: Bohr³（含 r² 体积元）",
        fmt={
            "dtype": "float64",
            "points_shape": [int(points.shape[0]), int(points.shape[1])],
            "weights_shape": [int(weights.shape[0])],
            "layout": "points (n, 3) / weights (n,) C 连续（径向在外、角度在内）",
            "space": "r",
            "normalization": "权重含 r² 体积元（Bohr³）；Treutler 简化变体 + Fejér-1 + Lebedev",
        },
        diagnostics={
            "radial_order": int(radial_order),
            "angular_order": int(angular_order),
            "outer_radius": float(outer_radius),
            "point_count": int(points.shape[0]),
        },
        handles=handles,
        values={SPHERICAL_POINTS_SLOT: points, SPHERICAL_WEIGHTS_SLOT: weights},
        actions=("spectral_sum", "integrate_boxes"),
    )


#: ``server._SPEC`` 的四条登记（与 server.py 的表同形：tool 名 → (实现, 描述来源, 可供性, 组名)）。
#: 独立成表只为让 server.py 的代码行数硬门（ADR-0028 §1）不因新增登记而超限。
SPEC: dict[str, tuple[Any, Any, tuple[str, ...], str]] = {
    "integrate_boxes": (integrate_boxes, box_integrate, ("inspect_field",), "kernel"),
    "interpolate_grid": (
        interpolate_grid,
        grid_interpolate,
        ("push_field", "inspect_field"),
        "kernel",
    ),
    "spectral_sum": (spectral_sum, adm.pw.spectral_sum, ("integrate_boxes",), "kernel"),
    "build_spherical_grid": (
        build_spherical_grid,
        spherical_grid,
        ("spectral_sum", "integrate_boxes"),
        "kernel",
    ),
}
