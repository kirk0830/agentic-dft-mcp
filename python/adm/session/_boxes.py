"""小盒几何驻留原语 ``allocate_boxes``：盒几何统一 owner（wave-21/E3，ADR-0062 K3 / ADR-0056 §9）。

**一句话**：setup 期在 Python 用既有 :func:`adm.scf.atom_box.build_atom_boxes` /
:func:`adm.scf.atom_box.build_mask` / :func:`adm.scf.atom_box.calc_mask_values` 构造盒几何，
把四张大数组（``grid_indices`` / ``quadrature_weights`` / ``periodic_images`` / ``mask``）
**一次性下推**各轨驻留槽；Python / 表达式侧只留**描述符**（plain dict：nbox、每盒 npts、rc、
positions 指纹、字段名/句柄）。agent 经既有 ``inspect_field`` / ``push_field`` 显式读写盒数组
（本模块不新造数据面）。

**各轨驻留 owner**（ADR-0056 §3.1 既定 setup 一次性下推例外 + 默认消费）：

- **threads**：``CpuCalculationContext`` 的四条 ``Buffer<double>`` 槽（``prepare_boxes`` 定尺 +
  一次性拷贝；setup / clean 经 ``release_prepared`` 一并作废）；``box_*`` 访问器返回零拷贝驻留
  视图（act 消费驻留 span，零搬运）。
- **mpi**：计算服务器经既有 Field wire（``OP_PREPARE_BOXES`` 定尺 + 四张 ``FIELD_BOX_*`` 的
  ``PUSH_FIELD`` 下行，replicated 分段）；客户端访问器经 ``FETCH_FIELD`` 归并快照（显式数据面；
  默认 act 由 W5 server 侧盒 act 核直读驻留槽）。**盒通信计划**（wave-21/W5）同址 setup 期一次
  下推：既有 Python ``build_box_communication_plan`` 单一实现构建 → 两张 ``FIELD_BOX_PLAN_*``
  ``PUSH_FIELD``（逐点 npoint 规模、rank 无关；两场都写后 ``READY_BOX_PLAN`` 置位），此后
  server 侧盒 act 核直读，act 期零几何 fetch。
- **gpu**：declare-unsupported 显式拒绝（ADR-0060 D11 默认项；CuPy 后置）。

**指纹失效（D10，无布尔 stale 旗标）**：槽存构建时的 positions sha256 指纹（形状 + float64
字节）；``set_positions_charges`` 改变位置后缓存指纹与当前不符 ⇒ 任何消费入口
（:func:`require_boxes` / ``boxes_descriptor`` / ``box_*`` / ``push_box_*`` / 表达式
``requires=("boxes",)`` 守卫）显式 ``RuntimeError`` 指路重新 ``allocate_boxes``；禁静默重建。
clean / 重 setup 由既有就绪位（C++ ``boxes_ready`` / wire ``READY_BOXES``）作废槽与描述符。

**通信计划过期守卫（wave-21/W5b）**：MPI 轨的盒通信计划两表在 setup 期按当时
``box_grid_indices`` 一次性构建下推（C++ 侧禁第二套推导 ⇒ server 无法自行检测几何漂移）。
客户端记账两份 ``box_grid_indices`` 指纹：计划指纹（``allocate_boxes`` 下推时）与当前指纹
（``push_box_grid_indices`` 成功写回后刷新）；两者不符 ⇒ :func:`require_boxes` 显式
``RuntimeError`` 指路重新 ``allocate_boxes``（禁静默消费过期计划）。同值抖动不改指纹（不误报）；
threads 轨无计划表（act 每次读驻留表），不设该守卫。

**复用与反目标**：盒几何只由 ``build_atom_boxes`` 构造、mask 只由 ``build_mask`` +
``calc_mask_values`` 采样（禁第二套）；大数组槽位复用既有 ``Buffer`` 与 Field wire（几何表
语义沿 ``_mpi/box_comm`` 的盒升序 C-order 拼接口径）；本模块**不**注册 ``box_*`` 策略/kind
（注册表归 :mod:`adm.session._expression_kinds`，E4/ADR-0062）。

**球格点 setup（wave-21/E4 填写本接口位）**：``allocate_boxes(..., spherical_radial_order=,
spherical_angular_order=)`` 在 setup 期用 W3 :func:`adm.scf.quadrature.build_spherical_grid`
（Treutler-M4 简化变体 + Fejér-1 + Lebedev，r² 组合层乘）逐物种构建一次，下推两张驻留表
（``box_spherical_points`` / ``box_spherical_weights``；threads C++ Buffer / mpi server
``OP_PREPARE_BOX_SPHERICAL`` + Field 槽）；描述符 ``spherical_grid`` 记标量声明（径向/角度
阶数、逐物种点数与外端半径）而不是大数组。省略阶数则 ``spherical_grid = None``，
``box_spherical`` 策略在消费时显式报错指路 ``allocate_boxes``。

**类型审问结论（ADR-0010，如有）**：不新建数据/容器/资源类型本体——描述符为 plain dict；
``BoxOps`` 是无状态接口 mixin（只做 1:1 委托，无实例状态、无内存、无 RAII），与既有
``PwprojOps`` 同形态；C++ 侧复用既有 ``Buffer``/``CpuCalculationContext``，零新类。
"""

from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING

import numpy as np

from ._pwproj import species_meta

if TYPE_CHECKING:
    from collections.abc import Mapping

    from numpy.typing import NDArray

__all__ = [
    "BoxOps",
    "allocate_boxes",
    "boxes_descriptor",
    "positions_fingerprint",
    "require_boxes",
    "resident_boxes",
    "spherical_grid_descriptor",
]

#: mask 径向网格点数（build_mask 推荐 M=200；每物种一张径向表，setup 一次）。
_MASK_RADIAL_POINTS = 200

#: 会话实现对象上的描述符槽名（Python 小元数据；大数组在驻留侧）。
_DESCRIPTOR_ATTR = "_boxes_descriptor"

#: 四张盒几何驻留场（descriptor 的短名 → 数据平面/驻留场名）。
_FIELD_OF: dict[str, str] = {
    "grid_indices": "box_grid_indices",
    "quadrature_weights": "box_quadrature_weights",
    "periodic_images": "box_periodic_images",
    "mask": "box_mask",
}

#: 逐点三元组的驻留场（读回后 reshape (-1, 3)；其余盒场为一维）。
_VECTOR_FIELDS: frozenset[str] = frozenset({"box_periodic_images", "box_spherical_points"})

#: 球格点求积两场（descriptor 的 ``spherical_grid["fields"]``；W3 ``build_spherical_grid`` 口径）。
_SPHERICAL_POINT_FIELD = "box_spherical_points"
_SPHERICAL_WEIGHT_FIELD = "box_spherical_weights"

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


def _array_fingerprint(values: object) -> str:
    """数组指纹：sha256(shape 字符串 + float64 C 连续字节)（精确、跨轨一致）。"""
    data = np.ascontiguousarray(np.asarray(values, dtype=np.float64))
    digest = hashlib.sha256()
    digest.update(str(data.shape).encode("ascii"))
    digest.update(data.tobytes())
    return digest.hexdigest()


def positions_fingerprint(positions: NDArray[np.float64]) -> str:
    """positions 指纹：sha256(shape 字符串 + float64 C 连续字节)（精确、跨轨一致）。"""
    return _array_fingerprint(positions)


def _current_positions(owner: object) -> NDArray[np.float64]:
    """当前 positions 快照（threads 零拷贝视图；mpi 优先用最近写点快照，无则 FETCH_FIELD）。

    wave-21/W5（零几何 fetch 门）：MPI 轨 ``MpiSession`` 在 ``_write("positions", …)`` 成功后把
    O(natom) 的 positions 快照记在 ``_positions_snapshot``（``setup``/``clean``/
    ``allocate_forces`` 作废）；消费守卫的指纹比对优先用它，**不再每次 act 触发一次
    ``FETCH_FIELD``**。server 侧 positions 只经客户端写点（``push_positions``/
    ``set_positions_charges``）变更，故快照与驻留值同源；无快照（如刚 ``allocate_forces``
    未写点）才退回 ``FETCH_FIELD``。
    """
    if not bool(getattr(owner, "forces_ready", False)):
        raise RuntimeError(
            "盒几何需要 positions：先 setup + allocate_forces + set_positions_charges"
        )
    snapshot = getattr(owner, "_positions_snapshot", None)
    values = snapshot if snapshot is not None else owner.positions()  # type: ignore[attr-defined]
    return np.asarray(values, dtype=np.float64).reshape(-1, 3)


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

    数据存在性 + 指纹单维分派（D10 无布尔旗标）：
    缺槽 ⇒ ``RuntimeError`` 指路 ``allocate_boxes``；positions 指纹不符 ⇒ ``RuntimeError``
    要求重建（``set_positions_charges`` 后禁消费陈旧几何，禁静默重建）；MPI 轨通信计划指纹
    与当前 ``box_grid_indices`` 不符 ⇒ ``RuntimeError`` 要求重建（``push_box_grid_indices``
    改了盒格点而下推计划仍是旧几何，禁静默消费过期计划）。通过时返回描述符。
    """
    owner = _owner(session)
    descriptor = _descriptor_or_error(owner)
    current = positions_fingerprint(_current_positions(owner))
    if current != descriptor["positions_fingerprint"]:
        raise RuntimeError(
            "盒几何槽的 positions 指纹与当前 positions 不符（set_positions_charges 后几何已变）："
            "请重新调 allocate_boxes(rc_by_species, eta=15.0) 重建盒几何（禁静默重建/陈旧几何消费）"
        )
    plan_fingerprint = descriptor.get(_PLAN_FINGERPRINT_KEY)
    if plan_fingerprint is not None and descriptor.get(_GRID_FINGERPRINT_KEY) != plan_fingerprint:
        raise RuntimeError(
            "盒通信计划槽的 box_grid_indices 指纹与当前几何表不符（push_box_grid_indices 改写了"
            "盒格点下标）：请重新调 allocate_boxes(rc_by_species, eta=15.0) 重建盒几何与计划"
            "（禁静默消费过期计划）"
        )
    return descriptor


def _build_geometry(
    owner: object, rc_by_species: object, eta: float
) -> tuple[dict[str, object], dict[str, NDArray[np.generic]], list[object]]:
    """构建盒几何四张大数组与描述符（**只消费既有** build_atom_boxes/build_mask/calc_mask_values）。"""
    from adm.scf.atom_box import (  # noqa: PLC0415（避开 adm.scf ↔ adm.session 导入环）
        _session_grid,
        build_atom_boxes,
        build_mask,
        calc_mask_values,
    )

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
    positions = _current_positions(owner)
    shape, spacing, lengths = _session_grid(owner)
    boxes = build_atom_boxes(positions, radii, species_index, shape, spacing, lengths)
    if not boxes:
        raise ValueError("allocate_boxes 至少需要 1 个盒（natom >= 1）")
    npts = [int(box.grid_indices.size) for box in boxes]
    offsets = np.zeros(len(boxes) + 1, dtype=np.int64)
    offsets[1:] = np.cumsum(np.asarray(npts, dtype=np.int64))
    npoint = int(offsets[-1])
    grid_indices = _concat([np.asarray(box.grid_indices, dtype=np.int64) for box in boxes])
    weights = _concat([np.asarray(box.quadrature_weights, dtype=np.float64) for box in boxes])
    image_list = [np.asarray(shift, dtype=np.int64) for box in boxes for shift in box.periodic_images]
    images = (
        np.stack(image_list, axis=0).reshape(-1).astype(np.float64)
        if image_list
        else np.zeros(0, dtype=np.float64)
    )
    counts = [len(box.periodic_images) for box in boxes]
    mask_parts: list[np.ndarray] = []
    radial_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for box in boxes:
        kappa = int(species_index[int(box.atom_index)])
        if kappa not in radial_cache:
            radius = float(radii[kappa])
            mesh = radius * np.arange(1, _MASK_RADIAL_POINTS + 1, dtype=np.float64) / float(
                _MASK_RADIAL_POINTS
            )
            radial_cache[kappa] = (mesh, build_mask(float(eta), radius, mesh))
        mesh, table = radial_cache[kappa]
        if box.grid_indices.size:
            sampled = calc_mask_values(table, mesh, [box], shape, spacing, lengths)[0]
            mask_parts.append(np.asarray(sampled, dtype=np.float64))
        else:
            mask_parts.append(np.zeros(0, dtype=np.float64))
    mask = _concat(mask_parts)
    descriptor: dict[str, object] = {
        "nbox": len(boxes),
        "npt": npts,
        "npoint": npoint,
        "rc": [float(box.rc) for box in boxes],
        "rc_by_species": [float(value) for value in radii],
        "eta": float(eta),
        "nimage": counts,
        "nimage_total": int(sum(counts)),
        "mesh_shape": [int(axis) for axis in shape],
        "positions_fingerprint": positions_fingerprint(positions),
        "fingerprint_algorithm": "sha256",
        "fields": dict(_FIELD_OF),
        "spherical_grid": None,  # E4 接口位：球格点 setup 参数（本卡禁实装 box_spherical）
    }
    arrays: dict[str, NDArray[np.generic]] = {
        "box_offsets": offsets,
        "box_grid_indices": np.ascontiguousarray(grid_indices.astype(np.float64)),
        "box_quadrature_weights": np.ascontiguousarray(weights, dtype=np.float64),
        "box_periodic_images": np.ascontiguousarray(images, dtype=np.float64),
        "box_mask": np.ascontiguousarray(mask, dtype=np.float64),
    }
    return descriptor, arrays, boxes


def _concat(parts: list[NDArray[np.generic]]) -> NDArray[np.generic]:
    """逐盒数组拼接成单张全局表（全空时给长度 0 的空表）。"""
    arrays = [np.asarray(part).reshape(-1) for part in parts]
    return np.concatenate(arrays) if arrays else np.zeros(0, dtype=np.float64)


def _build_spherical(
    radii: NDArray[np.float64], radial_order: object, angular_order: object
) -> tuple[NDArray[np.float64], NDArray[np.float64], list[int]]:
    """球格点求积表（逐物种：外端半径 = 该物种 rc；W3 ``build_spherical_grid`` 口径）。

    两张表按物种号升序串联：``points`` = (npoint_sph, 3) 相对原子中心的偏移（Bohr）、
    ``weights`` = (npoint_sph,)（含 Jacobian 与 r² 体积元，Bohr^3）。setup 期 Python 一次构造
    （ADR-0056 §3.1 既定例外），随后一次性下推驻留槽；act 期不再重建。
    """
    from adm.scf.quadrature import build_spherical_grid  # noqa: PLC0415（避开导入环）

    if isinstance(radial_order, bool) or int(radial_order) != radial_order:
        raise ValueError(f"spherical_radial_order 须为正整数，收到 {radial_order!r}")
    if isinstance(angular_order, bool) or int(angular_order) != angular_order:
        raise ValueError(f"spherical_angular_order 须为正整数（Lebedev order），收到 {angular_order!r}")
    point_parts: list[np.ndarray] = []
    weight_parts: list[np.ndarray] = []
    counts: list[int] = []
    for radius in np.asarray(radii, dtype=np.float64).reshape(-1):
        offsets, weights = build_spherical_grid(
            int(radial_order), int(angular_order), float(radius)
        )
        point_parts.append(np.ascontiguousarray(offsets, dtype=np.float64))
        weight_parts.append(np.ascontiguousarray(weights, dtype=np.float64))
        counts.append(int(weights.size))
    points = np.ascontiguousarray(np.concatenate(point_parts, axis=0), dtype=np.float64)
    weights_all = np.ascontiguousarray(np.concatenate(weight_parts, axis=0), dtype=np.float64)
    return points, weights_all, counts


def allocate_boxes(
    session: object,
    rc_by_species: object,
    eta: float = 15.0,
    spherical_radial_order: object = None,
    spherical_angular_order: object = None,
) -> None:
    """构建盒几何并一次性下推驻留槽（threads C++ context / mpi server；gpu 显式拒绝）。

    ``spherical_radial_order`` / ``spherical_angular_order`` 省略（或两个都 None）= 不建球格点
    （``box_spherical`` 策略在 act 期显式报错指路本原语）；给出则按 W3 ``build_spherical_grid``
    （Treutler-M4 简化变体 + Fejér-1 + Lebedev，r² 组合层乘）逐物种构建一次并下推驻留槽。
    只给一个（半 setup）显式 ``ValueError``（分支闭合，无未定义支）。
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
    descriptor, arrays, boxes = _build_geometry(owner, rc_by_species, float(eta))
    spherical_points: NDArray[np.float64] | None = None
    spherical_weights: NDArray[np.float64] | None = None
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
            "fields": {"points": _SPHERICAL_POINT_FIELD, "weights": _SPHERICAL_WEIGHT_FIELD},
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
    """MPI 轨下推：``OP_PREPARE_BOXES`` 定尺 + 四张 ``FIELD_BOX_*`` 的 ``PUSH_FIELD``（一次）。

    wave-21/W5（ADR-0063 D2）：同一 setup 流程追加**盒通信计划两表**的 ``PUSH_FIELD``
    （``FIELD_BOX_PLAN_OWNER`` / ``FIELD_BOX_PLAN_OFFSET``，逐点 npoint 规模、rank 无关）；
    计划本体由既有 :func:`adm.session._mpi.box_comm.build_box_communication_plan` 单一实现
    构建（禁 C++ 第二套推导），此后 act 期 server 侧直读驻留计划；exchange RPC 既有路径不变。
    """
    from adm.rpc import ops  # noqa: PLC0415（延迟：仅 mpi 轨需要）

    owner._open(  # type: ignore[attr-defined]
        ops.OP_PREPARE_BOXES,
        [
            int(descriptor["nbox"]),
            np.ascontiguousarray(arrays["box_offsets"], dtype=np.int64),
            int(descriptor["nimage_total"]),
        ],
    )
    owner._invalidate()  # type: ignore[attr-defined]
    for key, field in _FIELD_OF.items():
        owner._write(field, None, np.asarray(arrays[field], dtype=np.float64))  # type: ignore[attr-defined]
    _push_box_plan_mpi(owner, descriptor, arrays, boxes)


def _push_box_plan_mpi(
    owner: object, descriptor: Mapping[str, object], arrays: Mapping[str, object],
    boxes: list[object],
) -> None:
    """盒通信计划两表 setup 期一次下推（``FIELD_BOX_PLAN_*``，各 rank 同值 replicated）。"""
    from types import SimpleNamespace  # noqa: PLC0415

    from ._mpi.box_comm import build_box_communication_plan  # noqa: PLC0415（仅 mpi 轨）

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
    """由盒几何驻留槽重建逐盒 ``AtomBox``（数组为驻留视图/快照的零拷贝切片，单一 owner 不变）。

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
    """盒几何描述符副本（nbox / 每盒 npts / rc / positions 指纹 / 字段名）；缺槽或指纹不符报错。

    MPI 轨另含计划指纹两键（``plan_grid_indices_fingerprint``：setup 期计划构建所用几何表；
    ``grid_indices_fingerprint``：当前驻留表；不等 ⇒ 计划过期，消费入口报错要求重建）。
    """
    descriptor = require_boxes(session)
    copied = dict(descriptor)
    copied["npt"] = list(descriptor["npt"])  # type: ignore[arg-type]
    copied["rc"] = list(descriptor["rc"])  # type: ignore[arg-type]
    copied["rc_by_species"] = list(descriptor["rc_by_species"])  # type: ignore[arg-type]
    copied["nimage"] = list(descriptor["nimage"])  # type: ignore[arg-type]
    copied["mesh_shape"] = list(descriptor["mesh_shape"])  # type: ignore[arg-type]
    copied["fields"] = dict(descriptor["fields"])  # type: ignore[arg-type]
    return copied


class BoxOps:
    """盒几何驻留面的 1:1 委托 mixin（公开入口是 ``Session`` facade；与 ``PwprojOps`` 同形态）。"""

    @property
    def boxes_ready(self) -> bool:
        """盒几何槽就绪位（allocate_boxes 完成且槽有效；setup/clean 后为假）。"""
        return _boxes_ready(_owner(self))

    def allocate_boxes(
        self,
        rc_by_species: object,
        eta: float = 15.0,
        spherical_radial_order: object = None,
        spherical_angular_order: object = None,
    ) -> None:
        """分配盒几何驻留槽并一次性下推（**setup 期一次性**；allocate_* 家族纪律）。

        消费既有 :func:`adm.scf.atom_box.build_atom_boxes` 构造小盒几何（每原子一盒：格点
        展平下标、周期镜像、均匀求积权重 ΔV）与 :func:`adm.scf.atom_box.build_mask` /
        :func:`calc_mask_values` 采样盒格点上的 Wang mask；四张大数组（``grid_indices`` /
        ``quadrature_weights`` / ``periodic_images`` / ``mask``）**一次性下推**到驻留槽：
        threads 轨 = ``CpuCalculationContext`` 的 Buffer 槽（setup/clean 作废），MPI 轨 =
        计算服务器经 ``OP_PREPARE_BOXES`` + 四张 ``FIELD_BOX_*`` 的 Field wire 下行，GPU 轨
        declare-unsupported 显式拒绝（CuPy 后置）。

        参数：
            rc_by_species: 每物种截断半径 ``r_c``（Bohr，长度 = ``allocate_forces`` 的物种数；
                有限正数）。盒几何只依赖标量声明，不含数组入参。
            eta: Wang mask 参数 ``η = q_c·r_c``（推荐 15.0；无量纲正数）。

        前置：``setup`` + ``allocate_forces`` + ``set_positions_charges``（positions 与物种序
        来源）。Python 侧只留**描述符**（``boxes_descriptor``：nbox、每盒 npts、rc、positions
        指纹、字段名）；agent 用既有 ``inspect_field`` / ``push_field`` 读写四张盒数组
        （``box_grid_indices`` / ``box_quadrature_weights`` / ``box_periodic_images`` /
        ``box_mask``）。槽存构建时 positions 指纹：``set_positions_charges`` 后任何消费入口
        显式报错要求重新 ``allocate_boxes``（禁静默重建/禁布尔 stale 旗标）；``setup`` /
        ``clean`` 重入作废旧槽与描述符。球格点阶数（``spherical_radial_order``/
        ``spherical_angular_order``，两者同时给或同时省）给出时，按 W3 ``build_spherical_grid``
        逐物种构建一次球面求积表并下推驻留槽（``box_spherical`` 策略消费），描述符
        ``spherical_grid`` 记标量声明；本原语不注册算符策略/kind（注册表归
        :mod:`adm.session._expression_kinds`）。
        """
        allocate_boxes(
            self, rc_by_species, float(eta), spherical_radial_order, spherical_angular_order
        )

    def boxes_descriptor(self) -> dict[str, object]:
        """当前盒几何描述符（nbox / 每盒 npts / rc / positions 指纹 / 字段名；缺槽或指纹不符报错）。"""
        return boxes_descriptor(self)

    def box_grid_indices(self) -> NDArray[np.float64]:
        """小盒格点展平下标表（全局 C-order，盒升序串联；f64 精确保存，< 2^53）。

        MPI 轨：``push_box_grid_indices`` 改写了该表后，setup 期下推的盒通信计划与几何不符 ⇒
        本访问器与所有消费入口显式报错指路重新 ``allocate_boxes``（禁静默消费过期计划）。
        """
        return _read_box_array(self, "box_grid_indices")

    def box_quadrature_weights(self) -> NDArray[np.float64]:
        """小盒均匀求积权重表（每盒自带 ΔV = dx·dy·dz，盒升序串联；Bohr³）。"""
        return _read_box_array(self, "box_quadrature_weights")

    def box_periodic_images(self) -> NDArray[np.float64]:
        """小盒周期镜像偏移表（逐盒 (nimg, 3) 展平为 (nimage_total, 3)；晶格整数系数）。"""
        return _read_box_array(self, "box_periodic_images")

    def box_mask(self) -> NDArray[np.float64]:
        """小盒格点上的 Wang mask 采样表（盒升序串联，无量纲；(npoint,)）。"""
        return _read_box_array(self, "box_mask")

    def box_spherical_points(self) -> NDArray[np.float64]:
        """球格点相对偏移表（(npoint_sph, 3) 物种升序串联，Bohr；需 spherical 阶数 setup）。"""
        spherical_grid_descriptor(self)
        return _read_box_array(self, _SPHERICAL_POINT_FIELD)

    def box_spherical_weights(self) -> NDArray[np.float64]:
        """球格点求积权重（(npoint_sph,) 含 r² 体积元与 Jacobian，Bohr³；物种升序串联）。"""
        spherical_grid_descriptor(self)
        return _read_box_array(self, _SPHERICAL_WEIGHT_FIELD)

    def push_box_grid_indices(self, values: object) -> NDArray[np.float64]:
        """写 ``box_grid_indices``（(npoint,) f64 精确整数下标），返回写入的视图/数组。

        **MPI 轨计划过期守卫（wave-21/W5b）**：盒通信计划两表是 setup 期按当时
        ``box_grid_indices`` 一次性下推的（C++ 侧禁第二套推导）；本写点改了几何表后，后续任何
        消费入口（``require_boxes`` / ``box_*`` / 小盒 act）显式报错指路重新
        ``allocate_boxes(rc_by_species, eta=15.0)`` 重建几何与计划——禁静默消费过期计划。写回
        与建计划时逐字节同值的表不触发（同值不改几何）。threads 轨无计划表（本地路径每次读
        驻留表），不受此限。
        """
        return _write_box_array(self, "box_grid_indices", values)

    def push_box_quadrature_weights(self, values: object) -> NDArray[np.float64]:
        """写 ``box_quadrature_weights``（(npoint,) Bohr³ 权重），返回写入的视图/数组。"""
        return _write_box_array(self, "box_quadrature_weights", values)

    def push_box_periodic_images(self, values: object) -> NDArray[np.float64]:
        """写 ``box_periodic_images``（(nimage, 3) 镜像偏移），返回写入的视图/数组。"""
        return _write_box_array(self, "box_periodic_images", values)

    def push_box_mask(self, values: object) -> NDArray[np.float64]:
        """写 ``box_mask``（(npoint,) mask 采样），返回写入的视图/数组。"""
        return _write_box_array(self, "box_mask", values)

    def push_box_spherical_points(self, values: object) -> NDArray[np.float64]:
        """写 ``box_spherical_points``（(npoint_sph, 3) 偏移表），返回写入的视图/数组。"""
        spherical_grid_descriptor(self)
        return _write_box_array(self, _SPHERICAL_POINT_FIELD, values)

    def push_box_spherical_weights(self, values: object) -> NDArray[np.float64]:
        """写 ``box_spherical_weights``（(npoint_sph,) 球格点权重），返回写入的视图/数组。"""
        spherical_grid_descriptor(self)
        return _write_box_array(self, _SPHERICAL_WEIGHT_FIELD, values)
