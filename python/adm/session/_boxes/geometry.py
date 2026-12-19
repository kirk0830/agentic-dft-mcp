"""盒几何构建（legacy 全局子集 + 新盒自有格点；wave-21/E3 + wave-22/B1）。

**唯一几何构建口径**：legacy 四张表只消费既有 :func:`adm.scf.atom_box.build_atom_boxes` /
``calc_mask_values``；新自有格点只消费 :func:`adm.scf.box_local_grid.build_box_local_grids` /
``calc_local_grid_mask``（同一 mask 径向表与样条，禁第二套）。本模块不含驻留下推（归
:mod:`adm.session._boxes.residency`）。

**新旧共存 = 卡绑定临时态**（AGENTS.md 机制 G，ADR-0064 D6.5）：旧全局子集场
``box_grid_indices`` / ``box_periodic_images``（连同旧 ``box_offsets`` / ``box_mask`` /
``box_quadrature_weights`` 语义）本卡**原样保留**（旧消费方未迁，B5-del 取代卡删除）；
新自有格点场为 ``box_grid_origin/spacing/shape/weights/mask`` 五张 + ``box_grid_offsets``
（prefix sum of ``prod(n_a)``，随 ``OP_PREPARE_BOXES`` 扩展载荷定尺，不进 Field wire）。
"""

from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING

import numpy as np

from .._pwproj import species_meta

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from adm.scf.box_local_grid import BoxLocalGrid

__all__ = [
    "box_fields",
    "grid_declaration_fingerprint",
    "positions_fingerprint",
]

#: mask 径向网格点数（build_mask 推荐 M=200；每物种一张径向表，setup 一次）。
_MASK_RADIAL_POINTS = 200


def mask_radial_table(eta: float, rc: float) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """物种 Wang mask 径向表 ``(mesh, table)``（setup 特征值问题一次；唯一 mesh 约定）。

    ``mesh = rc·(1..M)/M``（M = ``_MASK_RADIAL_POINTS`` = 200；末节点恰为 rc），
    ``table = build_mask(eta, rc, mesh)``（``atom_box.build_mask`` 唯一实现；``r > rc`` 严格 0）。
    同一张表同时供 B1 ``calc_local_grid_mask`` 与 S1 v_sr 构建（``adm.session._box_cache``）——
    禁第二套 mask 径向网格约定 / 第二套 mask 构造。
    """
    from adm.scf.atom_box import build_mask  # noqa: PLC0415（避开 adm.scf ↔ adm.session 导入环）

    radius = float(rc)
    points = int(_MASK_RADIAL_POINTS)
    mesh = radius * np.arange(1, points + 1, dtype=np.float64) / float(points)
    return mesh, np.asarray(build_mask(float(eta), radius, mesh), dtype=np.float64)

#: legacy 四张盒几何驻留场（descriptor 的短名 → 驻留场名）。
_FIELD_OF: dict[str, str] = {
    "grid_indices": "box_grid_indices",
    "quadrature_weights": "box_quadrature_weights",
    "periodic_images": "box_periodic_images",
    "mask": "box_mask",
}

#: 新盒自有格点五张驻留场（wave-22/B1；descriptor 短名 → 驻留场名）。
_LOCAL_FIELD_OF: dict[str, str] = {
    "grid_origin": "box_grid_origin",
    "grid_spacing": "box_grid_spacing",
    "grid_shape": "box_grid_shape",
    "grid_weights": "box_grid_weights",
    "grid_mask": "box_grid_mask",
}

#: 逐点三元组的驻留场（读回后 reshape (-1, 3)；其余盒场为一维）。
_VECTOR_FIELDS: frozenset[str] = frozenset(
    {
        "box_periodic_images",
        "box_spherical_points",
        "box_grid_origin",
        "box_grid_spacing",
        "box_grid_shape",
    }
)

#: 球格点求积两场（descriptor 的 ``spherical_grid["fields"]``；W3 ``build_spherical_grid`` 口径）。
_SPHERICAL_POINT_FIELD = "box_spherical_points"
_SPHERICAL_WEIGHT_FIELD = "box_spherical_weights"


def box_fields() -> dict[str, str]:
    """descriptor 的 ``fields`` 总表（legacy 四场 + 自有格点五场；插入序稳定）。"""
    return {**_FIELD_OF, **_LOCAL_FIELD_OF}


def _array_fingerprint(values: object) -> str:
    """数组指纹：sha256(shape 字符串 + float64 C 连续字节)（精确、跨轨一致）。"""
    data = np.ascontiguousarray(np.asarray(values, dtype=np.float64))
    digest = hashlib.sha256()
    digest.update(str(data.shape).encode("ascii"))
    digest.update(data.tobytes())
    return digest.hexdigest()


def positions_fingerprint(positions: object) -> str:
    """positions 指纹：sha256(shape 字符串 + float64 C 连续字节)（精确、跨轨一致）。"""
    return _array_fingerprint(positions)


def grid_declaration_fingerprint(
    positions: object,
    rc_by_species: object,
    eta: float,
    box_refine_by_species: object,
    box_margin: float,
    mesh_shape: object,
) -> str:
    """格点声明指纹：``sha256(positions ‖ rc ‖ eta ‖ refine ‖ margin ‖ 全局 mesh_shape)``。

    任一项变化都改变指纹 ⇒ :func:`adm.session._boxes.require_boxes` 与一切消费入口显式
    ``RuntimeError`` 指路重建（禁布尔 stale 旗标，D10）。纯 Python 复算，跨轨（threads/mpi）
    逐位一致；数组以 float64/int64 C 连续字节入哈希（``-0.0`` 归一化为 ``+0.0``）。

    Args:
        positions: (natom, 3) 当前原子位置（Bohr）。
        rc_by_species: (nspecies,) 截断半径声明（Bohr）。
        eta: Wang mask 参数。
        box_refine_by_species: (nspecies,) int64 公度加密倍数声明。
        box_margin: 解析后的盒半宽余量（Bohr）。
        mesh_shape: 全局网格形状 (nx, ny, nz)。

    Returns:
        64 位十六进制 sha256 指纹。
    """
    digest = hashlib.sha256()
    digest.update(_array_fingerprint(positions).encode("ascii"))
    digest.update(_array_fingerprint(rc_by_species).encode("ascii"))
    digest.update(np.asarray([float(eta) + 0.0], dtype=np.float64).tobytes())
    digest.update(np.asarray([float(box_margin) + 0.0], dtype=np.float64).tobytes())
    digest.update(np.ascontiguousarray(np.asarray(box_refine_by_species, dtype=np.int64)).tobytes())
    digest.update(np.ascontiguousarray(np.asarray(mesh_shape, dtype=np.int64)).tobytes())
    return digest.hexdigest()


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


def _concat(parts: list[np.ndarray]) -> np.ndarray:
    """逐盒数组拼接成单张全局表（全空时给长度 0 的空表）。"""
    arrays = [np.asarray(part).reshape(-1) for part in parts]
    return np.concatenate(arrays) if arrays else np.zeros(0, dtype=np.float64)


def _build_local_arrays(
    local_grids: list[BoxLocalGrid],
    species_index: np.ndarray,
    radial_cache: dict[int, tuple[np.ndarray, np.ndarray]],
) -> tuple[dict[str, np.ndarray], dict[str, object]]:
    """盒自有格点五张驻留表 + ``box_grid_offsets`` + descriptor 标量元数据（setup 一次）。

    点坐标隐式（``origin + i·h``），**不物化**；权重 = 逐点 ``ΔV = hx·hy·hz``（每盒常数，保留
    逐点形态兼容 W1 求积核）；mask = 自有格点半径上的 Wang mask 采样（同一径向表/样条）。
    ``box_grid_shape`` 以 f64 精确保存整数语义（E3 口径，< 2^53）。
    """
    from adm.scf.box_local_grid import calc_local_grid_mask  # noqa: PLC0415（避开导入环）

    mask_parts: list[np.ndarray] = []
    for grid in local_grids:
        mesh, table = radial_cache[int(species_index[grid.atom_index])]
        mask_parts.append(calc_local_grid_mask(table, mesh, [grid])[0])
    counts = [int(np.prod(grid.shape)) for grid in local_grids]
    offsets = np.zeros(len(local_grids) + 1, dtype=np.int64)
    offsets[1:] = np.cumsum(np.asarray(counts, dtype=np.int64))
    weights = _concat(
        [
            np.full(count, float(np.prod(grid.spacing)), dtype=np.float64)
            for grid, count in zip(local_grids, counts, strict=True)
        ]
    )
    arrays: dict[str, np.ndarray] = {
        "box_grid_offsets": offsets,
        "box_grid_origin": np.ascontiguousarray(
            np.asarray([grid.origin for grid in local_grids], dtype=np.float64).reshape(-1, 3)
        ),
        "box_grid_spacing": np.ascontiguousarray(
            np.asarray([grid.spacing for grid in local_grids], dtype=np.float64).reshape(-1, 3)
        ),
        "box_grid_shape": np.ascontiguousarray(
            np.asarray([grid.shape for grid in local_grids], dtype=np.float64).reshape(-1, 3)
        ),
        "box_grid_weights": np.ascontiguousarray(weights, dtype=np.float64),
        "box_grid_mask": np.ascontiguousarray(_concat(mask_parts), dtype=np.float64),
    }
    metadata: dict[str, object] = {
        "grid_shape": [[int(value) for value in grid.shape] for grid in local_grids],
        "grid_origin": [[float(value) for value in grid.origin] for grid in local_grids],
        "grid_spacing": [[float(value) for value in grid.spacing] for grid in local_grids],
        "grid_halfwidth": [[float(value) for value in grid.halfwidth] for grid in local_grids],
        "grid_npt": counts,
        "grid_npoint": int(offsets[-1]),
    }
    return arrays, metadata


def _build_geometry(
    owner: object,
    rc_by_species: object,
    eta: float,
    box_refine_by_species: object = None,
    box_margin: object = None,
) -> tuple[dict[str, object], dict[str, np.ndarray], list[object]]:
    """构建盒几何全部数组与描述符（legacy 四表 + 自有格点五表 + offsets）。

    只消费既有构建器：legacy = ``build_atom_boxes`` / ``calc_mask_values``；自有格点 =
    ``build_box_local_grids`` / ``calc_local_grid_mask``（同一 mask 径向表 ``build_mask``）。
    """
    from adm.scf.atom_box import (  # noqa: PLC0415（避开 adm.scf ↔ adm.session 导入环）
        _session_grid,
        build_atom_boxes,
        calc_mask_values,
    )
    from adm.scf.box_local_grid import (  # noqa: PLC0415
        build_box_local_grids,
        resolve_box_declarations,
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
    shape, spacing, lengths = _session_grid(owner)
    # 声明校验先于任何槽位/数组构造（非法/半声明显式拒绝，不建槽）。
    refine, margin = resolve_box_declarations(
        int(nspecies), spacing, box_refine_by_species, box_margin
    )
    positions = _current_positions(owner)
    boxes = build_atom_boxes(positions, radii, species_index, shape, spacing, lengths)
    if not boxes:
        raise ValueError("allocate_boxes 至少需要 1 个盒（natom >= 1）")
    local_grids = build_box_local_grids(
        positions, radii, species_index, shape, spacing, lengths, refine, margin
    )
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
            radial_cache[kappa] = mask_radial_table(float(eta), float(radii[kappa]))
        mesh, table = radial_cache[kappa]
        if box.grid_indices.size:
            sampled = calc_mask_values(table, mesh, [box], shape, spacing, lengths)[0]
            mask_parts.append(np.asarray(sampled, dtype=np.float64))
        else:
            mask_parts.append(np.zeros(0, dtype=np.float64))
    mask = _concat(mask_parts)
    local_arrays, local_metadata = _build_local_arrays(local_grids, species_index, radial_cache)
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
        "fields": box_fields(),
        "spherical_grid": None,  # E4 接口位：球格点 setup 参数（本卡禁实装 box_spherical）
        "box_refine_by_species": [int(value) for value in refine],
        "box_margin": float(margin),
        "grid_declaration_fingerprint": grid_declaration_fingerprint(
            positions, radii, eta, refine, margin, shape
        ),
        **local_metadata,
    }
    arrays: dict[str, np.ndarray] = {
        "box_offsets": offsets,
        "box_grid_indices": np.ascontiguousarray(grid_indices.astype(np.float64)),
        "box_quadrature_weights": np.ascontiguousarray(weights, dtype=np.float64),
        "box_periodic_images": np.ascontiguousarray(images, dtype=np.float64),
        "box_mask": np.ascontiguousarray(mask, dtype=np.float64),
        **local_arrays,
    }
    return descriptor, arrays, boxes


def _build_spherical(
    radii: np.ndarray, radial_order: object, angular_order: object
) -> tuple[np.ndarray, np.ndarray, list[int]]:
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
    weights_all = np.ascontiguousarray(np.concatenate(weight_parts), dtype=np.float64)
    return points, weights_all, counts
