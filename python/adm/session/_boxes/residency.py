"""小盒几何驻留原语（``allocate_boxes`` / 守卫 / 读写访问）：盒几何统一 owner。

**一句话**：setup 期在 Python 构造盒几何（legacy 全局子集四表 + 新盒自有格点五表，见
:mod:`adm.session._boxes.geometry`），**一次性下推**各轨驻留槽；Python / 表达式侧只留
**描述符**（plain dict：nbox、每盒 npts、rc、positions 与格点声明指纹、字段名/句柄）。agent 经
既有 ``inspect_field`` / ``push_field`` 显式读写盒数组（本模块不新造数据面）。

**各轨驻留 owner**（ADR-0056 §3.1 既定 setup 一次性下推例外 + 默认消费）：

- **threads**：``CpuCalculationContext`` 的 f64 ``Buffer<double>`` 槽（``prepare_boxes`` 定尺 +
  一次性拷贝；setup / clean 经 ``release_prepared`` 一并作废）；``box_*`` 访问器返回零拷贝驻留
  视图（act 消费驻留 span，零搬运）。
- **mpi**：计算服务器经既有 Field wire（``OP_PREPARE_BOXES`` 定尺 + ``FIELD_BOX_*`` 的
  ``PUSH_FIELD`` 下行，replicated 分段）；客户端访问器经 ``FETCH_FIELD`` 归并快照（显式数据面；
  默认 act 由 W5 server 侧盒 act 核直读驻留槽）。**盒通信计划**（wave-21/W5）同址 setup 期一次
  下推：既有 Python ``build_box_communication_plan`` 单一实现构建 → 两张 ``FIELD_BOX_PLAN_*``
  ``PUSH_FIELD``（逐点 npoint 规模、rank 无关；两场都写后 ``READY_BOX_PLAN`` 置位）。
- **gpu**：declare-unsupported 显式拒绝（ADR-0060 D11 默认项；CuPy 后置）。

**指纹失效（D10，无布尔 stale 旗标）**：槽存构建时的 ``positions_fingerprint`` 与
``grid_declaration_fingerprint``（= sha256(positions ‖ rc ‖ eta ‖ refine ‖ margin ‖ 全局
mesh_shape)）；任一变化 ⇒ 任何消费入口（:func:`require_boxes` / ``boxes_descriptor`` /
``box_*`` / ``push_box_*`` / 表达式 ``requires=("boxes",)`` 守卫）显式 ``RuntimeError`` 指路
重新 ``allocate_boxes``；禁静默重建。clean / 重 setup 由既有就绪位（C++ ``boxes_ready`` / wire
``READY_BOXES``）作废槽与描述符。

**通信计划过期守卫（wave-21/W5b）**：MPI 轨的盒通信计划两表在 setup 期按当时
``box_grid_indices`` 一次性构建下推（C++ 侧禁第二套推导 ⇒ server 无法自行检测几何漂移）。
客户端记账两份 ``box_grid_indices`` 指纹：计划指纹（``allocate_boxes`` 下推时）与当前指纹
（``push_box_grid_indices`` 成功写回后刷新）；两者不符 ⇒ :func:`require_boxes` 显式
``RuntimeError`` 指路重新 ``allocate_boxes``（禁静默消费过期计划）。同值抖动不改指纹（不误报）；
threads 轨无计划表（act 每次读驻留表），不设该守卫。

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
    _FIELD_OF,
    _LOCAL_FIELD_OF,
    _VECTOR_FIELDS,
    _array_fingerprint,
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

#: 盒通信计划构建时的 ``box_grid_indices`` 指纹键（MPI 轨 setup 期下推时记录）。
_PLAN_FINGERPRINT_KEY = "plan_grid_indices_fingerprint"
#: 当前驻留 ``box_grid_indices`` 表的指纹键（写点成功刷新；与计划指纹比对判过期）。
_GRID_FINGERPRINT_KEY = "grid_indices_fingerprint"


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
    （positions ‖ rc ‖ eta ‖ refine ‖ margin ‖ 全局 mesh_shape）不符 ⇒ 同上（禁陈旧几何消费）；
    MPI 轨通信计划指纹与当前 ``box_grid_indices`` 不符 ⇒ ``RuntimeError`` 要求重建。通过时返回
    描述符。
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
    plan_fingerprint = descriptor.get(_PLAN_FINGERPRINT_KEY)
    if plan_fingerprint is not None and descriptor.get(_GRID_FINGERPRINT_KEY) != plan_fingerprint:
        raise RuntimeError(
            "盒通信计划槽的 box_grid_indices 指纹与当前几何表不符（push_box_grid_indices 改写了"
            "盒格点下标）：请重新调 allocate_boxes(rc_by_species, eta=15.0) 重建盒几何与计划"
            "（禁静默消费过期计划）"
        )
    return descriptor


def allocate_boxes(
    session: object,
    rc_by_species: object,
    eta: float = 15.0,
    spherical_radial_order: object = None,
    spherical_angular_order: object = None,
    box_refine_by_species: object = None,
    box_margin: object = None,
) -> None:
    """构建盒几何（legacy + 盒自有格点）并一次性下推驻留槽（threads / mpi；gpu 显式拒绝）。

    盒自有格点声明（ADR-0064 D2/D6.3，wave-22/B1）：``box_refine_by_species`` 给每物种公度
    整数加密倍数 ``s ≥ 1``（缺省 1；盒格距 ``h = 全局 dx/s``，原点吸附到加密格点、原子居中
    确定性，尺寸每轴向上取 5-smooth 且 ≥ 4）；``box_margin`` 是盒半宽余量（Bohr，标量，缺省
    ``≥ 2·h``）。半声明/非法显式 ``ValueError``（不建槽）。**非公度任意格距接口本卡禁实装**。
    ``spherical_radial_order`` / ``spherical_angular_order`` 省略 = 不建球格点；只给一个显式
    ``ValueError``。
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
    descriptor, arrays, boxes = _build_geometry(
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
    if track == "mpi":
        # MPI 轨盒通信计划两表就在本轮 setup 下推（由同批几何表构建）：记录计划指纹与当前
        # 指纹，供 push_box_grid_indices 改写几何后 require_boxes 判过期。
        plan_fingerprint = _array_fingerprint(arrays["box_grid_indices"])
        descriptor[_PLAN_FINGERPRINT_KEY] = plan_fingerprint
        descriptor[_GRID_FINGERPRINT_KEY] = plan_fingerprint
    if track == "threads":
        context = getattr(owner, "_context", None)
        if context is None:
            raise RuntimeError("threads 轨会话缺 CpuCalculationContext（未完成构造？）")
        context.prepare_boxes(
            np.ascontiguousarray(arrays["box_offsets"], dtype=np.int64),
            np.ascontiguousarray(arrays["box_grid_indices"], dtype=np.float64),
            np.ascontiguousarray(arrays["box_quadrature_weights"], dtype=np.float64),
            np.ascontiguousarray(arrays["box_periodic_images"], dtype=np.float64),
            np.ascontiguousarray(arrays["box_mask"], dtype=np.float64),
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
        _push_boxes_mpi(owner, descriptor, arrays, boxes)
        if spherical_points is not None:
            _push_spherical_mpi(
                owner,
                np.ascontiguousarray(spherical_points, dtype=np.float64).reshape(-1),
                np.ascontiguousarray(spherical_weights, dtype=np.float64),
            )
    _store_descriptor(owner, descriptor)


def _push_boxes_mpi(
    owner: object, descriptor: Mapping[str, object], arrays: Mapping[str, object],
    boxes: list[object],
) -> None:
    """MPI 轨下推：``OP_PREPARE_BOXES`` 定尺 + 九张 ``FIELD_BOX_*`` 的 ``PUSH_FIELD``（一次）。

    wave-22/B1：同一 setup 流程追加**盒自有格点**五张场（``box_grid_origin`` / ``box_grid_spacing``
    / ``box_grid_shape`` / ``box_grid_weights`` / ``box_grid_mask``）与 ``OP_PREPARE_BOXES`` 载荷
    的盒自有格点 ``box_grid_offsets``（prefix sum of ``prod(n_a)``；wire 纯追加不 bump ``VERSION``
    ——见 ``adm/rpc/ops.py`` 的锚点注释）。同一流程继续下推**盒通信计划两表**
    （``FIELD_BOX_PLAN_OWNER`` / ``FIELD_BOX_PLAN_OFFSET``，逐点 npoint 规模、rank 无关；计划本体
    由既有 :func:`adm.session._mpi.box_comm.build_box_communication_plan` 单一实现构建）。
    """
    from adm.rpc import ops  # noqa: PLC0415（延迟：仅 mpi 轨需要）

    owner._open(  # type: ignore[attr-defined]
        ops.OP_PREPARE_BOXES,
        [
            int(descriptor["nbox"]),
            np.ascontiguousarray(arrays["box_offsets"], dtype=np.int64),
            int(descriptor["nimage_total"]),
            np.ascontiguousarray(arrays["box_grid_offsets"], dtype=np.int64),
        ],
    )
    owner._invalidate()  # type: ignore[attr-defined]
    fields = (*_FIELD_OF.values(), *_LOCAL_FIELD_OF.values())
    for field in fields:
        owner._write(field, None, np.asarray(arrays[field], dtype=np.float64))  # type: ignore[attr-defined]
    _push_box_plan_mpi(owner, descriptor, arrays, boxes)


def _push_box_plan_mpi(
    owner: object, descriptor: Mapping[str, object], arrays: Mapping[str, object],
    boxes: list[object],
) -> None:
    """盒通信计划两表 setup 期一次下推（``FIELD_BOX_PLAN_*``，各 rank 同值 replicated）。"""
    from types import SimpleNamespace  # noqa: PLC0415

    from .._mpi.box_comm import build_box_communication_plan  # noqa: PLC0415（仅 mpi 轨）

    layout = owner._layout()  # type: ignore[attr-defined]
    partition = SimpleNamespace(
        ns_total=int(layout.nstick),
        nplane_per_rank=np.asarray(layout.nplane, dtype=np.int64),
        plane_start=np.asarray(layout.plane_start, dtype=np.int64),
        nrank=int(layout.nrank),
    )
    shape = tuple(int(axis) for axis in descriptor["mesh_shape"])  # type: ignore[attr-defined]
    plan = build_box_communication_plan(boxes, partition, 0, int(layout.nrank), shape)
    if not np.array_equal(
        np.asarray(plan.box_offsets, dtype=np.int64),
        np.asarray(arrays["box_offsets"], dtype=np.int64),
    ):
        raise ValueError(
            "盒通信计划的 box_offsets 与盒几何定尺不一致（计划构建器与几何表漂移，禁静默下推）"
        )
    owner._write(  # type: ignore[attr-defined]
        "box_plan_owner", None, np.asarray(plan.point_owner, dtype=np.float64)
    )
    owner._write(  # type: ignore[attr-defined]
        "box_plan_offset", None, np.asarray(plan.point_offset, dtype=np.float64)
    )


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
    """由盒几何驻留槽重建逐盒 legacy ``AtomBox``（数组为驻留视图/快照的零拷贝切片，单一 owner）。

    threads 轨：四张表是驻留 Buffer 视图的切片（act 消费即驻留 span，零搬运）；mpi 轨：经
    ``FETCH_FIELD`` 归并快照。只做几何对象装配（中心/半径/镜像/权重），**不重建任何几何**。
    """
    from adm.scf.atom_box import AtomBox  # noqa: PLC0415（避开 adm.scf ↔ adm.session 导入环）

    descriptor = require_boxes(session)
    owner = _owner(session)
    indices = _read_box_array(session, "box_grid_indices").reshape(-1)
    weights = _read_box_array(session, "box_quadrature_weights").reshape(-1)
    images = _read_box_array(session, "box_periodic_images").reshape(-1, 3)
    positions = _current_positions(owner)
    offset = np.concatenate(
        [[0], np.cumsum(np.asarray(descriptor["npt"], dtype=np.int64))],
    ).astype(np.int64)
    image_offset = np.concatenate(
        [[0], np.cumsum(np.asarray(descriptor["nimage"], dtype=np.int64))],
    ).astype(np.int64)
    boxes: list[object] = []
    for index in range(int(descriptor["nbox"])):
        first_image = int(image_offset[index])
        shifts = tuple(
            images[first_image + step] for step in range(int(descriptor["nimage"][index]))
        )
        boxes.append(
            AtomBox(
                atom_index=index,
                center=np.asarray(positions[index], dtype=np.float64),
                rc=float(descriptor["rc"][index]),
                # 驻留表以 f64 精确保存整数语义（< 2^53）；索引运算须整型 ⇒ 切片即转 int64
                # （O(npts) 索引派生，不重建几何；单项 act 需要整型下标做 numpy 花式索引）。
                grid_indices=np.asarray(
                    indices[int(offset[index]) : int(offset[index + 1])], dtype=np.int64
                ),
                periodic_images=shifts,
                quadrature_weights=weights[int(offset[index]) : int(offset[index + 1])],
            )
        )
    return boxes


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
    descriptor = require_boxes(session)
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
    if field == "box_grid_indices":  # MPI 轨计划按 setup 期几何构建 ⇒ 刷新当前指纹判过期
        descriptor[_GRID_FINGERPRINT_KEY] = _array_fingerprint(payload)
    if field in _VECTOR_FIELDS:
        return array.reshape(-1, 3)
    return np.asarray(payload, dtype=np.float64)


def boxes_descriptor(session: object) -> dict[str, object]:
    """盒几何描述符副本（legacy npts/rc + 自有格点标量元数据 + 指纹 + 字段名）；缺槽报错。

    MPI 轨另含计划指纹两键（``plan_grid_indices_fingerprint`` / ``grid_indices_fingerprint``）。
    自有格点元数据键：``grid_shape`` / ``grid_origin`` / ``grid_spacing`` / ``grid_halfwidth``
    （逐盒 (3,) 列表）、``grid_npt``（逐盒点数 = ``prod(shape)``）、``grid_npoint``（总点数）、
    ``box_refine_by_species`` / ``box_margin``（解析后的声明）、
    ``grid_declaration_fingerprint``（格点声明 sha256）。
    """
    descriptor = require_boxes(session)
    copied = dict(descriptor)
    scalar_keys = ("npt", "rc", "rc_by_species", "nimage", "mesh_shape", "box_refine_by_species",
                   "grid_npt")
    matrix_keys = ("fields", "grid_shape", "grid_origin", "grid_spacing", "grid_halfwidth")
    for key in scalar_keys:
        copied[key] = list(descriptor[key])  # type: ignore[arg-type]
    for key in matrix_keys:
        value = descriptor[key]
        copied[key] = [list(row) for row in value] if key != "fields" else dict(value)  # type: ignore[union-attr]
    return copied
