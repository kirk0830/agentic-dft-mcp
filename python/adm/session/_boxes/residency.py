"""小盒几何驻留原语（``allocate_boxes`` / 守卫 / 读写访问）：盒几何统一 owner。

**一句话**：setup 期在 Python 构造盒几何（盒自有格点五表，见
:mod:`adm.session._boxes.geometry`），**一次性下推**各轨驻留槽；Python / 表达式侧只留
**描述符**（plain dict：nbox、rc、positions 与格点声明指纹、自有格点标量元数据、字段名）。
agent 经既有 ``inspect_field`` / ``push_field`` 显式读写盒数组（本模块不新造数据面）。

**各轨驻留 owner**（ADR-0056 §3.1 既定 setup 一次性下推例外 + 默认消费）：

- **threads**：``CpuCalculationContext`` 的 f64 ``Buffer<double>`` 槽（``prepare_boxes`` 定尺 +
  一次性拷贝；setup / clean 经 ``release_prepared`` 一并作废）；``box_*`` 访问器返回零拷贝驻留
  视图（act 消费驻留 span，零搬运）。
- **mpi**：计算服务器经既有 Field wire（``OP_PREPARE_BOXES`` 定尺 + ``FIELD_BOX_*`` 的
  ``PUSH_FIELD`` 下行，replicated 分段）；客户端访问器经 ``FETCH_FIELD`` 归并快照（显式数据面；
  默认 act 由 W6 server 侧重接线直读驻留槽）。
- **gpu**：declare-unsupported 显式拒绝（ADR-0060 D11 默认项；CuPy 后置）。

**指纹失效（D10，无布尔 stale 旗标）**：槽存构建时的 ``positions_fingerprint`` 与
``grid_declaration_fingerprint``（= sha256(positions ‖ rc ‖ eta ‖ refine ‖ margin ‖ 全局
mesh_shape)）；任一变化 ⇒ 任何消费入口（:func:`require_boxes` / ``boxes_descriptor`` /
``box_*`` / ``push_box_*`` / 表达式 ``requires=("boxes",)`` 守卫）显式 ``RuntimeError`` 指路
重新 ``allocate_boxes``；禁静默重建。clean / 重 setup 由既有就绪位（C++ ``boxes_ready`` / wire
``READY_BOXES``）作废槽与描述符。

〔wave-22/B5-del（ADR-0064 D6.5）：旧全局子集几何四场与旧盒通信计划（wave-21/W5b 计划指纹
过期守卫、计划两表下推、``resident_boxes`` 的旧数组读取）随其退役删去；盒通信计划新语义（盒→
rank 分派 + 上盒路由表）归 B6 重建。〕

**球格点 setup（wave-21/E4）**：``allocate_boxes(..., spherical_radial_order=,
spherical_angular_order=)`` 在 setup 期用 W3 :func:`adm.scf.quadrature.build_spherical_grid`
逐物种构建一次，下推两张驻留表（``box_spherical_points`` / ``box_spherical_weights``；threads
C++ Buffer / mpi server ``OP_PREPARE_BOX_SPHERICAL`` + Field 槽）；描述符 ``spherical_grid`` 记
标量声明而不是大数组。省略阶数则 ``spherical_grid = None``。

**类型审问结论（ADR-0010）**：不新建数据/容器/资源类型本体——描述符为 plain dict；``BoxOps``
是无状态接口 mixin（只做 1:1 委托，无实例状态、无内存、无 RAII），与既有 ``PwprojOps`` 同形态；
C++ 侧复用既有 ``Buffer``/``CpuCalculationContext``，零新类。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .geometry import (
    _LOCAL_FIELD_OF,
    _VECTOR_FIELDS,
    _build_geometry,
    _build_spherical,
    _current_positions,
    grid_declaration_fingerprint,
    positions_fingerprint,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

    from numpy.typing import NDArray

__all__ = [
    "_boxes_ready",
    "allocate_boxes",
    "boxes_descriptor",
    "positions_fingerprint",
    "require_boxes",
    "resident_boxes",
    "spherical_grid_descriptor",
]

#: 会话实现对象上的描述符槽名（Python 小元数据；大数组在驻留侧）。
_DESCRIPTOR_ATTR = "_boxes_descriptor"


def _owner(session: object) -> object:
    """取 backend 实现对象（facade → ``_impl``；实现对象原样返回）。"""
    return getattr(session, "_impl", session)


def _track(owner: object) -> str:
    return str(getattr(owner, "backend", ""))


def _unsupported_gpu() -> NotImplementedError:
    return NotImplementedError(
        "GPU 轨小盒几何 declare-unsupported（ADR-0062 K3 / ADR-0060 D11：CuPy 后置）："
        "allocate_boxes 与 box_* 驻留访问器只服务 threads / mpi 轨"
    )


def _boxes_ready(owner: object) -> bool:
    """盒几何槽就绪探测（threads = C++ context 就绪位；mpi = wire ``READY_BOXES``；gpu 恒 False）。"""
    track = _track(owner)
    if track == "threads":
        context = getattr(owner, "_context", None)
        return bool(getattr(context, "boxes_ready", False)) if context is not None else False
    if track == "mpi":
        metadata = getattr(owner, "_metadata", None)
        return bool(metadata().boxes_ready) if callable(metadata) else False
    return False


def _store_descriptor(owner: object, descriptor: dict[str, object]) -> None:
    setattr(owner, _DESCRIPTOR_ATTR, descriptor)


def _descriptor_or_error(owner: object) -> dict[str, object]:
    """取已下推的描述符；缺槽/未下推显式报错并指路 ``allocate_boxes``（不静默重建）。"""
    if _track(owner) == "gpu":
        raise _unsupported_gpu()
    if not _boxes_ready(owner):
        raise RuntimeError(
            "缺少盒几何槽（boxes 组未就绪）：先调 allocate_boxes(rc_by_species, eta=15.0)"
            "（setup + allocate_forces + set_positions_charges 之后）"
        )
    descriptor = getattr(owner, _DESCRIPTOR_ATTR, None)
    if not isinstance(descriptor, dict):
        raise RuntimeError(
            "盒几何槽已分配但描述符缺失（上次下推可能中途失败）：请重新调 "
            "allocate_boxes(rc_by_species, eta=15.0)"
        )
    return descriptor


def require_boxes(session: object) -> dict[str, object]:
    """盒几何消费守卫（E2 ``requires=("boxes",)`` 与 box_* 访问器共用）。

    数据存在性 + 指纹单维分派（D10 无布尔旗标）：缺槽 ⇒ ``RuntimeError`` 指路
    ``allocate_boxes``；positions 指纹不符 ⇒ ``RuntimeError`` 要求重建；格点声明指纹
    （positions ‖ rc ‖ eta ‖ refine ‖ margin ‖ 全局 mesh_shape）不符 ⇒ 同上（禁陈旧几何消费）。
    通过时返回描述符。
    """
    owner = _owner(session)
    descriptor = _descriptor_or_error(owner)
    current_positions = _current_positions(owner)
    if positions_fingerprint(current_positions) != descriptor["positions_fingerprint"]:
        raise RuntimeError(
            "盒几何槽的 positions 指纹与当前 positions 不符（set_positions_charges 后几何已变）："
            "请重新调 allocate_boxes(rc_by_species, eta=15.0) 重建盒几何（禁静默重建/陈旧几何消费）"
        )
    from adm.scf.atom_box import _session_grid  # noqa: PLC0415（避开 adm.scf ↔ adm.session 导入环）

    current_declaration = grid_declaration_fingerprint(
        current_positions,
        np.asarray(descriptor["rc_by_species"], dtype=np.float64),
        float(descriptor["eta"]),
        np.asarray(descriptor["box_refine_by_species"], dtype=np.int64),
        float(descriptor["box_margin"]),
        _session_grid(owner)[0],
    )
    if current_declaration != descriptor["grid_declaration_fingerprint"]:
        raise RuntimeError(
            "盒几何槽的格点声明指纹与当前声明不符（positions / rc / eta / refine / margin / 全局"
            "网格任一变化）：请重新调 allocate_boxes(rc_by_species, eta=15.0, "
            "box_refine_by_species=…, box_margin=…) 重建盒几何（禁静默重建/陈旧几何消费）"
        )
    return descriptor


def _declaration_matches(
    owner: object,
    rc_by_species: object,
    eta: float,
    box_refine_by_species: object,
    box_margin: object,
    spherical_radial_order: object,
    spherical_angular_order: object,
) -> bool:
    """驻留盒几何是否**就是**这份声明将产出的同一套（wave-23/C2 F3d 同值短路判据）。

    **真实输入全集**：``positions`` / ``rc_by_species`` / ``eta`` / ``box_refine_by_species`` /
    ``box_margin`` / 全局 mesh_shape（六维全进 ``grid_declaration_fingerprint``）+ 球格点阶数
    声明 + ``species_index``（``allocate_forces`` 后固定，经 ``_session_grid`` 的网格同源）+
    **驻留几何内容**（``box_grid_origin/spacing/shape`` 指纹 == 声明蕴含几何指纹，与
    ``adm.session._box_cache._geometry_key`` 同口径）。最后一维使「agent 直改几何表后再调
    ``allocate_boxes``」仍走完整重建（否则守卫会一直指路一个不再真正重建的 ``allocate_boxes``）。

    入参非法与 :func:`adm.session._boxes.geometry._build_geometry` **同序同型**抛错（短路
    不放宽校验）。全部相符 ⇒ ``True``（调用方跳过 Python 全量重建与 C++ ``prepare_boxes``
    级联：S2/耦合/rank 计划/vloc_lr/BoxFft/BoxSpectral 均不被作废）。
    """
    descriptor = getattr(owner, _DESCRIPTOR_ATTR, None)
    if not _boxes_ready(owner) or not isinstance(descriptor, dict):
        return False
    from adm.scf.atom_box import _session_grid  # noqa: PLC0415（避开 adm.scf ↔ adm.session 导入环）
    from adm.scf.box_local_grid import (  # noqa: PLC0415
        build_box_local_grids,
        resolve_box_declarations,
    )

    from .._pwproj import species_meta  # noqa: PLC0415（延迟：避开导入环）

    radii = np.asarray(rc_by_species, dtype=np.float64).reshape(-1)
    if radii.size < 1 or not np.all(np.isfinite(radii)) or not np.all(radii > 0.0):
        raise ValueError(f"rc_by_species 须为非空有限正数数组（Bohr），收到 {rc_by_species!r}")
    if not bool(getattr(owner, "forces_ready", False)):
        raise RuntimeError(
            "allocate_boxes 需要 positions 与 species_index：先 setup + allocate_forces + "
            "set_positions_charges"
        )
    species_index, natom, nspecies = species_meta(owner)
    if radii.size != int(nspecies):
        raise ValueError(
            f"rc_by_species 长度 {radii.size} != nspecies {int(nspecies)}（allocate_forces 的物种数）"
        )
    shape, spacing, lengths = _session_grid(owner)
    refine, margin = resolve_box_declarations(
        int(nspecies), spacing, box_refine_by_species, box_margin
    )
    positions = _current_positions(owner)
    if positions_fingerprint(positions) != descriptor["positions_fingerprint"]:
        return False
    if (
        grid_declaration_fingerprint(positions, radii, float(eta), refine, margin, shape)
        != descriptor["grid_declaration_fingerprint"]
    ):
        return False
    spherical = descriptor.get("spherical_grid")
    if spherical_radial_order is None:
        if isinstance(spherical, dict):
            return False
    else:
        if not isinstance(spherical, dict):
            return False
        if int(spherical.get("radial_order", -1)) != int(spherical_radial_order):
            return False
        if int(spherical.get("angular_order", -1)) != int(spherical_angular_order):
            return False
    local_grids = build_box_local_grids(
        positions, radii, species_index, shape, spacing, lengths, refine, margin
    )
    expected_geometry = _declaration_geometry_key(local_grids)
    from .._box_cache import _geometry_key  # noqa: PLC0415（延迟：避开导入环）

    try:
        current_geometry = int(_geometry_key(owner))
    except RuntimeError:
        return False
    return current_geometry == expected_geometry


def _declaration_geometry_key(local_grids: list[object]) -> int:
    """声明蕴含的盒格点几何指纹（origin‖spacing‖shape；与 ``_box_cache._geometry_key`` 同口径）。"""
    from .._box_cache import _digest  # noqa: PLC0415（延迟：避开导入环）

    def _flat(values: object) -> np.ndarray:
        return np.ascontiguousarray(
            np.asarray(values, dtype=np.float64).reshape(-1, 3)
        ).reshape(-1)

    return int(
        _digest(
            [
                _flat([grid.origin for grid in local_grids]),  # type: ignore[attr-defined]
                _flat([grid.spacing for grid in local_grids]),  # type: ignore[attr-defined]
                _flat([grid.shape for grid in local_grids]),  # type: ignore[attr-defined]
            ],
            b"adm-box-geometry-v1",
        )
    )


def allocate_boxes(
    session: object,
    rc_by_species: object,
    eta: float = 15.0,
    spherical_radial_order: object = None,
    spherical_angular_order: object = None,
    box_refine_by_species: object = None,
    box_margin: object = None,
) -> None:
    """构建盒几何（盒自有格点）并一次性下推驻留槽（threads / mpi；gpu 显式拒绝）。

    盒自有格点声明（ADR-0064 D2/D6.3，wave-22/B1）：``box_refine_by_species`` 给每物种公度
    整数加密倍数 ``s ≥ 1``（缺省 1；盒格距 ``h = 全局 dx/s``，原点吸附到加密格点、原子居中
    确定性，尺寸每轴向上取 5-smooth 且 ≥ 4）；``box_margin`` 是盒半宽余量（Bohr，标量，缺省
    ``≥ 2·h``）。半声明/非法显式 ``ValueError``（不建槽）。**非公度任意格距接口本卡禁实装**。
    ``spherical_radial_order`` / ``spherical_angular_order`` 省略 = 不建球格点；只给一个显式
    ``ValueError``。

    **同值短路（wave-23/C2 F3d，与 ``init_box_rank_plan`` 同型）**：声明指纹 + 球格点阶数 +
    驻留几何内容指纹全同（见 :func:`_declaration_matches`）⇒ **直接返回**（不重建 Python 数组、
    不调 C++ ``prepare_boxes``：S2/耦合/rank 计划/vloc_lr/BoxFft/BoxSpectral 均不作废）。
    ``box_grid_weights/mask`` 是活表（不参与 S2/样条派生，改写即时生效）：直接改写它们后再
    同声明重入本函数保留该改写；改写 ``origin/spacing/shape`` 则几何内容指纹不符 ⇒ 走完整重建。
    """
    owner = _owner(session)
    track = _track(owner)
    if track == "gpu":
        raise _unsupported_gpu()
    if track not in ("threads", "mpi"):
        raise NotImplementedError(f"allocate_boxes 不支持的 backend {track!r}（只 threads / mpi）")
    if (spherical_radial_order is None) != (spherical_angular_order is None):
        raise ValueError(
            "球格点 setup 须同时给 spherical_radial_order 与 spherical_angular_order"
            "（只给一个 = 半 setup，显式拒绝；要启用 box_spherical 策略请两者都给）"
        )
    if _declaration_matches(
        owner,
        rc_by_species,
        float(eta),
        box_refine_by_species,
        box_margin,
        spherical_radial_order,
        spherical_angular_order,
    ):
        return
    descriptor, arrays, _boxes = _build_geometry(
        owner, rc_by_species, float(eta), box_refine_by_species, box_margin
    )
    spherical_points = None
    spherical_weights = None
    if spherical_radial_order is not None:
        radii = np.asarray(descriptor["rc_by_species"], dtype=np.float64)
        spherical_points, spherical_weights, counts = _build_spherical(
            radii, spherical_radial_order, spherical_angular_order
        )
        descriptor["spherical_grid"] = {
            "radial_order": int(spherical_radial_order),
            "angular_order": int(spherical_angular_order),
            "npoint_by_species": counts,
            "npoint": int(spherical_weights.size),
            "outer_radius": [float(value) for value in radii],
            "fields": {"points": "box_spherical_points", "weights": "box_spherical_weights"},
        }
    if track == "threads":
        context = getattr(owner, "_context", None)
        if context is None:
            raise RuntimeError("threads 轨会话缺 CpuCalculationContext（未完成构造？）")
        context.prepare_boxes(
            np.ascontiguousarray(arrays["box_grid_offsets"], dtype=np.int64),
            np.ascontiguousarray(arrays["box_grid_origin"], dtype=np.float64).reshape(-1),
            np.ascontiguousarray(arrays["box_grid_spacing"], dtype=np.float64).reshape(-1),
            np.ascontiguousarray(arrays["box_grid_shape"], dtype=np.float64).reshape(-1),
            np.ascontiguousarray(arrays["box_grid_weights"], dtype=np.float64),
            np.ascontiguousarray(arrays["box_grid_mask"], dtype=np.float64),
        )
        if spherical_points is not None:
            context.prepare_box_spherical(
                np.ascontiguousarray(spherical_points, dtype=np.float64).reshape(-1),
                np.ascontiguousarray(spherical_weights, dtype=np.float64),
            )
    else:
        _push_boxes_mpi(owner, descriptor, arrays)
        if spherical_points is not None:
            _push_spherical_mpi(
                owner,
                np.ascontiguousarray(spherical_points, dtype=np.float64).reshape(-1),
                np.ascontiguousarray(spherical_weights, dtype=np.float64),
            )
    _store_descriptor(owner, descriptor)


def _push_boxes_mpi(
    owner: object, descriptor: Mapping[str, object], arrays: Mapping[str, object],
) -> None:
    """MPI 轨下推：``OP_PREPARE_BOXES`` 定尺 + 五张 ``FIELD_BOX_*`` 的 ``PUSH_FIELD``（一次）。

    wave-22/B1：盒自有格点五张场（``box_grid_origin`` / ``box_grid_spacing`` /
    ``box_grid_shape`` / ``box_grid_weights`` / ``box_grid_mask``）与 ``OP_PREPARE_BOXES`` 载荷
    的 ``box_grid_offsets``（prefix sum of ``prod(n_a)``；缩 schema 不 bump ``VERSION``——见
    ``adm/rpc/ops.py`` 的锚点注释）。
    """
    from adm.rpc import ops  # noqa: PLC0415（延迟：仅 mpi 轨需要）

    owner._open(  # type: ignore[attr-defined]
        ops.OP_PREPARE_BOXES,
        [
            int(descriptor["nbox"]),
            np.ascontiguousarray(arrays["box_grid_offsets"], dtype=np.int64),
        ],
    )
    owner._invalidate()  # type: ignore[attr-defined]
    for field in _LOCAL_FIELD_OF.values():
        owner._write(field, None, np.asarray(arrays[field], dtype=np.float64))  # type: ignore[attr-defined]


def _push_spherical_mpi(
    owner: object, points: NDArray[np.float64], weights: NDArray[np.float64]
) -> None:
    """MPI 轨球格点表下推：``OP_PREPARE_BOX_SPHERICAL``（points 展平 + weights，setup 期一次）。"""
    from adm.rpc import ops  # noqa: PLC0415（延迟：仅 mpi 轨需要）

    owner._open(  # type: ignore[attr-defined]
        ops.OP_PREPARE_BOX_SPHERICAL,
        [
            np.ascontiguousarray(points, dtype=np.float64).reshape(-1),
            np.ascontiguousarray(weights, dtype=np.float64),
        ],
    )
    owner._invalidate()  # type: ignore[attr-defined]


def spherical_grid_descriptor(session: object) -> dict[str, object]:
    """球格点 setup 声明（无球格点 setup 时显式报错指路 ``allocate_boxes`` 的阶数入参）。"""
    descriptor = require_boxes(session)
    spherical = descriptor.get("spherical_grid")
    if not isinstance(spherical, dict):
        raise RuntimeError(
            "球格点未 setup（box_spherical 策略需要）：请重新调 "
            "allocate_boxes(rc_by_species, eta=15.0, spherical_radial_order=…, "
            "spherical_angular_order=…)"
        )
    return spherical


def resident_boxes(session: object) -> list[object]:
    """由盒几何驻留槽重建逐盒几何声明 ``AtomBox``（atom_index / center / rc；单一 owner）。

    positions 取当前快照（threads 零拷贝视图 / mpi ``_positions_snapshot`` 或 ``FETCH_FIELD``），
    ``rc`` 取描述符；只做几何对象装配，**不重建任何几何**（盒自有格点消费 ``box_grid_*``
    驻留表）。
    """
    from adm.scf.atom_box import AtomBox  # noqa: PLC0415（避开 adm.scf ↔ adm.session 导入环）

    descriptor = require_boxes(session)
    owner = _owner(session)
    positions = _current_positions(owner)
    return [
        AtomBox(
            atom_index=index,
            center=np.asarray(positions[index], dtype=np.float64),
            rc=float(descriptor["rc"][index]),
        )
        for index in range(int(descriptor["nbox"]))
    ]


def _read_box_array(session: object, field: str) -> NDArray[np.float64]:
    """读一张盒几何驻留数组（threads 零拷贝视图 / mpi 归并快照；消费守卫含指纹校验）。"""
    require_boxes(session)
    owner = _owner(session)
    if _track(owner) == "threads":
        view = getattr(owner._context, field)()  # type: ignore[attr-defined]
        flat = np.asarray(view, dtype=np.float64).reshape(-1)
        return flat.reshape(-1, 3) if field in _VECTOR_FIELDS else flat
    flat = np.asarray(owner._read(field), dtype=np.float64).reshape(-1)  # type: ignore[attr-defined]
    return flat.reshape(-1, 3) if field in _VECTOR_FIELDS else flat


def _write_box_array(session: object, field: str, values: object) -> NDArray[np.float64]:
    """写一张盒几何驻留数组（threads 零拷贝视图写 / mpi PUSH_FIELD；消费守卫含指纹校验）。"""
    require_boxes(session)
    owner = _owner(session)
    array = np.asarray(values, dtype=np.float64)
    if _track(owner) == "threads":
        view = getattr(owner._context, field)()  # type: ignore[attr-defined]
        if field in _VECTOR_FIELDS:
            target = np.asarray(view, dtype=np.float64).reshape(-1, 3)
            target[...] = array.reshape(-1, 3)
            return target
        flat = np.asarray(view, dtype=np.float64).reshape(-1)
        flat[...] = array.reshape(-1)
        return flat
    payload = array.reshape(-1)
    owner._write(field, None, payload)  # type: ignore[attr-defined]
    if field in _VECTOR_FIELDS:
        return array.reshape(-1, 3)
    return np.asarray(payload, dtype=np.float64)


def boxes_descriptor(session: object) -> dict[str, object]:
    """盒几何描述符副本（nbox/rc + 自有格点标量元数据 + 指纹 + 字段名）；缺槽报错。

    自有格点元数据键：``grid_shape`` / ``grid_origin`` / ``grid_spacing`` / ``grid_halfwidth``
    （逐盒 (3,) 列表）、``grid_npt``（逐盒点数 = ``prod(shape)``）、``grid_npoint``（总点数）、
    ``box_refine_by_species`` / ``box_margin``（解析后的声明）、
    ``grid_declaration_fingerprint``（格点声明 sha256）。
    """
    descriptor = require_boxes(session)
    copied = dict(descriptor)
    scalar_keys = ("rc", "rc_by_species", "mesh_shape", "box_refine_by_species", "grid_npt")
    matrix_keys = ("fields", "grid_shape", "grid_origin", "grid_spacing", "grid_halfwidth")
    for key in scalar_keys:
        copied[key] = list(descriptor[key])  # type: ignore[arg-type]
    for key in matrix_keys:
        value = descriptor[key]
        copied[key] = [list(row) for row in value] if key != "fields" else dict(value)  # type: ignore[union-attr]
    return copied
