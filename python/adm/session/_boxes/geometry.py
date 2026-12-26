"""盒几何构建（盒自有格点；wave-22/B1）。

**唯一几何构建口径**：逐原子几何声明消费 :func:`adm.scf.atom_box.build_atom_boxes`
（原子号/中心/截断半径）；盒自有格点消费 :func:`adm.scf.box_local_grid.build_box_local_grids` /
``calc_local_grid_mask``（同一 mask 径向表与样条，禁第二套）。本模块不含驻留下推（归
:mod:`adm.session._boxes.residency`）。

盒自有格点五场为 ``box_grid_origin/spacing/shape/weights/mask`` + ``box_grid_offsets``
（prefix sum of ``prod(n_a)``，随 ``OP_PREPARE_BOXES`` 载荷定尺，不进 Field wire）。

〔wave-22/B5-del（ADR-0064 D6.5，机制 G 取代卡）：旧全局子集几何四场（全局展平下标 / 均匀
求积权重 / 周期镜像偏移 / 盒格点 mask 采样）与旧盒格点前缀和语义一并退役删去。〕
"""

from __future__ import annotations

import hashlib
from functools import lru_cache
from typing import TYPE_CHECKING

import numpy as np

from .._pwproj import species_meta

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from adm.scf.box_local_grid import BoxLocalGrid

__all__ = [
    "box_fields",
    "box_geometry_version_of",
    "bump_box_geometry_version",
    "bump_declaration_version",
    "bump_positions_version",
    "bump_sphere_version",
    "declaration_version_of",
    "fractional_declaration",
    "grid_declaration_fingerprint",
    "positions_fingerprint",
    "positions_version_of",
    "replay_deformation",
    "reset_box_versions",
    "reset_positions_version",
    "sphere_version_of",
]

#: mask 径向网格点数（build_mask 推荐 M=200；每物种一张径向表，setup 一次）。
_MASK_RADIAL_POINTS = 200

#: 会话实现对象上的 positions 版本槽名（进程内小 dict；沿 ``_wfc_versions`` 先例，零大数组）。
_POSITIONS_VERSION_ATTR = "_positions_version"

#: 会话实现对象上的盒守卫三计数器槽名（process-wide 小 dict；沿 ``_positions_version`` 先例）。
#: ``setup`` / ``clean`` 作废（与盒就绪位同位）；``allocate_forces`` / ``allocate_potential``
#: **不**作废（不改其内容，且盒就绪位不在这两点重置 ⇒ 无 ABA 先拦，wave-23/C6b §0.1）。
_BOX_VERSION_ATTR = "_box_versions"

#: 入 ``box_geometry_version`` 计数的盒几何三表（weights/mask 是活表不入计数不守卫，C2 语义）。
_GEOMETRY_VERSION_FIELDS: frozenset[str] = frozenset(
    {"box_grid_origin", "box_grid_spacing", "box_grid_shape"}
)

#: ``s``（盒网格加密档 ``box_refine_by_species``）在接口面的精度旋钮标注（ADR-0067 D2/D4）。
#: 明示：代数收敛、永远到不了 1e-14（非机器精度）、不是速度旋钮；s=3 未实测。
BOX_REFINE_PRECISION_NOTE = (
    "box_refine_by_species 的 s（盒网格加密档）是精度旋钮，不是速度旋钮：相对倒空间 "
    "canonical 的误差随 s 代数收敛、永远到不了 1e-14（不是机器精度）；缺省 s=1，"
    "s=2 为显式精度档（实测误差降约 6.9×，时间 4–5×、缓存约 5×）；s=3 未实测"
)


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

#: 盒自有格点五张驻留场（wave-22/B1；descriptor 短名 → 驻留场名）。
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
        "box_spherical_points",
        "box_grid_origin",
        "box_grid_spacing",
        "box_grid_shape",
    }
)

#: 球格点求积两场（descriptor 的 ``spherical_grid["fields"]``；W3 ``build_spherical_grid`` 口径）。
_SPHERICAL_POINT_FIELD = "box_spherical_points"
_SPHERICAL_WEIGHT_FIELD = "box_spherical_weights"

#: 入 ``sphere_version`` 计数的球格点两表（闭 I11 风险 1.1 盲区；不入 s2_key/C1 键）。
_SPHERICAL_VERSION_FIELDS: frozenset[str] = frozenset(
    {_SPHERICAL_POINT_FIELD, _SPHERICAL_WEIGHT_FIELD}
)


def box_fields() -> dict[str, str]:
    """descriptor 的 ``fields`` 总表（盒自有格点五场；插入序稳定）。"""
    return dict(_LOCAL_FIELD_OF)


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


def positions_version_of(owner: object) -> int | None:
    """当前 positions 版本号（``None`` = 槽未接线/已作废 ⇒ 消费侧走既有内容哈希回退，ADR-0072 D3）。

    进程内单调标量（住 owner 实现对象小 dict，沿 ``_wfc_versions`` 先例）；写点 = ``push_positions``
    内容变化才 bump，作废点 = ``setup`` / ``clean`` / ``allocate_forces``（与 ``_positions_snapshot``
    同位）。只增小元数据，零新大数组、零寿命延长。
    """
    versions = getattr(owner, _POSITIONS_VERSION_ATTR, None)
    if not isinstance(versions, dict):
        return None
    value = versions.get("positions")
    return None if value is None else int(value)


def bump_positions_version(owner: object) -> None:
    """``positions`` 写点内容变化事件 ⇒ 版本递增（调用方先与内容快照逐位比对，同值不调）。"""
    versions = getattr(owner, _POSITIONS_VERSION_ATTR, None)
    if not isinstance(versions, dict):
        versions = {}
        setattr(owner, _POSITIONS_VERSION_ATTR, versions)
    versions["positions"] = int(versions.get("positions", 0)) + 1


def reset_positions_version(owner: object) -> None:
    """``setup`` / ``clean`` / ``allocate_forces``：版本槽作废（``None``，回退分支承接）。"""
    setattr(owner, _POSITIONS_VERSION_ATTR, None)


def _box_version(owner: object, key: str) -> int | None:
    versions = getattr(owner, _BOX_VERSION_ATTR, None)
    if not isinstance(versions, dict):
        return None
    value = versions.get(key)
    return None if value is None else int(value)


def _bump_box_version(owner: object, key: str) -> None:
    versions = getattr(owner, _BOX_VERSION_ATTR, None)
    if not isinstance(versions, dict):
        versions = {}
        setattr(owner, _BOX_VERSION_ATTR, versions)
    versions[key] = int(versions.get(key, 0)) + 1


def declaration_version_of(owner: object) -> int | None:
    """盒几何声明版本（``None`` = 槽未接线/已作废 ⇒ 守卫走 D3 内容哈希回退）。

    写点 = ``allocate_boxes`` 完整重建路径（``_store_descriptor``）；同值短路不 bump；
    作废点 = ``setup`` / ``clean``（与 ``boxes_ready`` 同位 ⇒ 就绪位先拦 ABA）。
    """
    return _box_version(owner, "declaration")


def bump_declaration_version(owner: object) -> None:
    """``allocate_boxes`` 完整重建 ⇒ 声明版本递增（调用方随后把现值记入描述符）。"""
    _bump_box_version(owner, "declaration")


def box_geometry_version_of(owner: object) -> int | None:
    """盒几何表版本（origin/spacing/shape 三维；``None`` ⇒ 守卫走 D3 内容哈希回退）。"""
    return _box_version(owner, "box_geometry")


def bump_box_geometry_version(owner: object) -> None:
    """盒几何三表内容变化 / ``allocate_boxes`` 重建 ⇒ 几何版本递增。"""
    _bump_box_version(owner, "box_geometry")


def sphere_version_of(owner: object) -> int | None:
    """球格点两表版本（points/weights；``None`` ⇒ 球守卫走 D3 内容回退）。"""
    return _box_version(owner, "sphere")


def bump_sphere_version(owner: object) -> None:
    """球格点两表内容变化 / 球表下推 ⇒ 球版本递增（不入 s2_key/C1 键）。"""
    _bump_box_version(owner, "sphere")


def reset_box_versions(owner: object) -> None:
    """``setup`` / ``clean``：三计数器槽作废（``None``，回退分支承接；与盒就绪位同位）。

    ``allocate_forces`` / ``allocate_potential`` **不**调用本函数（不触动盒几何/球表/声明表）。
    """
    setattr(owner, _BOX_VERSION_ATTR, None)


def grid_declaration_fingerprint(
    rc_by_species: object,
    eta: float,
    box_refine_by_species: object,
    box_margin: float,
    mesh_shape: object,
    cell: object,
) -> str:
    """几何锚声明指纹：``sha256(rc ‖ eta ‖ refine ‖ margin ‖ 全局 mesh_shape ‖ cell)``。

    **不含实时 positions**（ADR-0085 D4 固定锚解耦）：盒几何在 ``allocate_boxes`` 一次锚定，
    原子移动不使几何声明失效（S2 数值失效走 ``s2_key`` 的 positions 分量）。任一纯几何输入
    变化都改变指纹 ⇒ :func:`adm.session._boxes.require_boxes` 与一切消费入口显式
    ``RuntimeError`` 指路重建（禁布尔 stale 旗标，D10）。纯 Python 复算，跨轨（threads/mpi）
    逐位一致；数组以 float64/int64 C 连续字节入哈希（``-0.0`` 归一化为 ``+0.0``）。

    Args:
        rc_by_species: (nspecies,) 截断半径声明（Bohr）。
        eta: Wang mask 参数。
        box_refine_by_species: (nspecies,) int64 公度加密倍数声明。
        box_margin: 解析后的盒半宽余量（Bohr）。
        mesh_shape: 全局网格形状 (nx, ny, nz)。
        cell: (3, 3) 晶格矩阵（行 = 晶格矢量；D8 非正交）。

    Returns:
        64 位十六进制 sha256 指纹。
    """
    digest = hashlib.sha256()
    digest.update(_array_fingerprint(np.asarray(cell, dtype=np.float64).reshape(3, 3)).encode("ascii"))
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
    cell: np.ndarray,
    fractional_replay: object = None,
) -> tuple[dict[str, np.ndarray], dict[str, object]]:
    """盒自有格点五张驻留表 + ``box_grid_offsets`` + descriptor 标量元数据（setup 一次）。

    点坐标隐式（``origin + Σ_j i_j·v_j``；正交退化为 ``origin + i·h``），**不物化**；权重 =
    逐点求积体积元（正交 = ``hx·hy·hz`` 逐位不变；非正交 = ``|det(cell)|·du_1·du_2·du_3``，每盒
    常数，保留逐点形态兼容 W1 求积核）；``fractional_replay`` 非 ``None``（固定分数声明重放，
    ADR-0085 D5）⇒ 权重按线性映射雅可比 ``|det step_matrix|`` 给出（保证 ``w_p(h)/Ω(h)`` 不变量）；
    mask = 自有格点半径上的 Wang mask 采样（同一径向表/样条）。``box_grid_shape`` 以 f64 精确保存
    整数语义（E3 口径，< 2^53）。
    """
    from adm.scf.box_local_grid import calc_local_grid_mask  # noqa: PLC0415（避开导入环）

    mask_parts: list[np.ndarray] = []
    for grid in local_grids:
        mesh, table = radial_cache[int(species_index[grid.atom_index])]
        mask_parts.append(calc_local_grid_mask(table, mesh, [grid])[0])
    counts = [int(np.prod(grid.shape)) for grid in local_grids]
    offsets = np.zeros(len(local_grids) + 1, dtype=np.int64)
    offsets[1:] = np.cumsum(np.asarray(counts, dtype=np.int64))
    cell_volume = abs(float(np.linalg.det(np.asarray(cell, dtype=np.float64).reshape(3, 3))))
    weight_parts: list[np.ndarray] = []
    for grid, count in zip(local_grids, counts, strict=True):
        matrix = np.asarray(grid.step_matrix, dtype=np.float64).reshape(3, 3)
        if fractional_replay is not None:
            element = abs(float(np.linalg.det(matrix)))
        elif np.all(matrix == np.diag(np.diag(matrix))):
            element = float(np.prod(grid.spacing))
        else:
            fractional = np.asarray(grid.fractional_step, dtype=np.float64).reshape(3)
            element = cell_volume * float(np.prod(fractional))
        weight_parts.append(np.full(count, element, dtype=np.float64))
    weights = _concat(weight_parts)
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
        "box_step_matrix": [
            [[float(value) for value in row] for row in grid.step_matrix]
            for grid in local_grids
        ],
        # ADR-0085 D4：球格点固定锚中心 = 分配时该盒原子 positions 快照（C++ prepare_box_cache 消费）。
        "box_anchor_centers": [
            [float(value) for value in grid.center] for grid in local_grids
        ],
        "grid_npt": counts,
        "grid_npoint": int(offsets[-1]),
    }
    return arrays, metadata


def fractional_declaration(
    cell: object,
    local_grids: list[BoxLocalGrid],
    rc_by_species: object,
    eta: float,
    box_margin: float,
) -> dict[str, object]:
    """参考态固定分数盒声明（ADR-0085 D5）：逐盒 ``frac_origin``/``frac_step``/``dims``/
    ``anchor0`` + ``cell0``/``volume0``/``rc_by_species``/``eta``。

    纯 O(nbox) 小数据（不进大表）；可原样传给 ``allocate_boxes(..., fractional_geometry=...)``
    做应变重放（纯分数重建 ``origin = frac_origin @ cell``、``step_matrix = frac_step @ cell``，
    整数 ``dims`` 不变、禁 Bohr 原点重吸附与 5-smooth 尺寸重算）。
    """
    cell_rows = np.asarray(cell, dtype=np.float64).reshape(3, 3)
    inverse = np.linalg.inv(cell_rows)
    boxes: list[dict[str, object]] = []
    for grid in local_grids:
        matrix = np.asarray(grid.step_matrix, dtype=np.float64).reshape(3, 3)
        origin = np.asarray(grid.origin, dtype=np.float64).reshape(3)
        if grid.fractional_step is not None:
            frac_step = np.diag(np.asarray(grid.fractional_step, dtype=np.float64).reshape(3))
        else:
            frac_step = matrix @ inverse
        boxes.append(
            {
                "frac_origin": (origin @ inverse).tolist(),
                "frac_step": frac_step.tolist(),
                "dims": [int(value) for value in np.rint(grid.shape)],
                "anchor0": [
                    float(value)
                    for value in np.asarray(grid.anchor_center, dtype=np.float64).reshape(3)
                ],
            }
        )
    return {
        "version": 1,
        "cell0": cell_rows.tolist(),
        "volume0": abs(float(np.linalg.det(cell_rows))),
        "boxes": boxes,
        "rc_by_species": [float(value) for value in np.asarray(rc_by_species).reshape(-1)],
        "eta": float(eta),
        "box_margin": float(box_margin),
        "spherical_reference": None,
    }


def replay_deformation(declaration: object, cell: object) -> np.ndarray:
    """由晶胞恢复对称应变矩阵 ``F``（``cell(h) = cell0 @ F.T`` ⇒ ``F = inv(cell0) @ cell(h)``）。

    Raises:
        ValueError: 重放声明缺字段 / ``F`` 非对称（``max|F − F.T| > 1e-14``）或 ``det F ≤ 0``。
    """
    if not isinstance(declaration, dict) or "cell0" not in declaration:
        raise ValueError("fractional_geometry 须为 allocate_boxes 描述符的 fractional_geometry_declaration")
    cell0 = np.asarray(declaration["cell0"], dtype=np.float64).reshape(3, 3)
    cell_now = np.asarray(cell, dtype=np.float64).reshape(3, 3)
    deformation = np.linalg.inv(cell0) @ cell_now
    if float(np.max(np.abs(deformation - deformation.T))) > 1e-14:
        raise ValueError("fractional_geometry 重放只支持对称小应变（F 不对称）")
    if float(np.linalg.det(deformation)) <= 0.0:
        raise ValueError("fractional_geometry 重放要求 det F > 0（禁镜像/反演）")
    return deformation


def _replay_local_grids(
    declaration: object, cell: object, positions: object, deformation: np.ndarray
) -> list[BoxLocalGrid]:
    """固定分数盒声明重放（ADR-0085 D5）：纯分数重建，整数 ``dims`` 不变（禁重吸附/重算尺寸）。"""
    from adm.scf.box_local_grid import BoxLocalGrid  # noqa: PLC0415（避开导入环）

    cell_rows = np.asarray(cell, dtype=np.float64).reshape(3, 3)
    sites = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
    inverse = np.linalg.inv(cell_rows)
    normals = np.linalg.norm(inverse, axis=0)
    boxes = declaration["boxes"]  # type: ignore[index]
    if len(boxes) != int(sites.shape[0]):
        raise ValueError(
            f"fractional_geometry 的盒数 {len(boxes)} != 当前原子数 {int(sites.shape[0])}"
        )
    grids: list[BoxLocalGrid] = []
    for atom, box in enumerate(boxes):
        frac_origin = np.asarray(box["frac_origin"], dtype=np.float64).reshape(3)
        frac_step = np.asarray(box["frac_step"], dtype=np.float64).reshape(3, 3)
        dims = np.asarray(box["dims"], dtype=np.int64).reshape(3)
        anchor0 = np.asarray(box["anchor0"], dtype=np.float64).reshape(3)
        origin = frac_origin @ cell_rows
        step_matrix = frac_step @ cell_rows
        if np.all(step_matrix == np.diag(np.diag(step_matrix))):
            spacing = np.diag(step_matrix).astype(np.float64).copy()
            halfwidth = dims.astype(np.float64) * spacing * 0.5
        else:
            spacing = np.linalg.norm(step_matrix, axis=1)
            halfwidth = 0.5 * (dims - 1).astype(np.float64) * np.diag(frac_step) / normals
        grids.append(
            BoxLocalGrid(
                atom_index=atom,
                center=sites[atom].copy(),
                rc=0.0,
                origin=origin,
                spacing=spacing,
                shape=dims,
                halfwidth=halfwidth,
                step_matrix=step_matrix,
                anchor_center=anchor0 @ deformation.T,
                fractional_step=np.diag(frac_step),
            )
        )
    return grids


def _build_geometry(
    owner: object,
    rc_by_species: object,
    eta: float,
    box_refine_by_species: object = None,
    box_margin: object = None,
    fractional_geometry: object = None,
) -> tuple[dict[str, object], dict[str, np.ndarray], list[object]]:
    """构建盒几何全部数组与描述符（盒自有格点五表 + offsets）。

    只消费既有构建器：逐原子声明 = ``build_atom_boxes``；自有格点 = ``build_box_local_grids`` /
    ``calc_local_grid_mask``（同一 mask 径向表 ``build_mask``）。
    ``fractional_geometry`` 非 ``None`` ⇒ 固定分数盒声明重放（ADR-0085 D5）：跳过
    ``build_box_local_grids`` 的 Bohr 原点重吸附/5-smooth 尺寸重算，纯分数重建几何。
    """
    from adm.scf.atom_box import (  # noqa: PLC0415（避开 adm.scf ↔ adm.session 导入环）
        _session_grid,
        build_atom_boxes,
        session_cell,
    )
    from adm.scf.box_local_grid import (  # noqa: PLC0415
        build_box_local_grids,
        resolve_box_declarations,
        single_box_refine,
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
    cell = session_cell(owner)
    # 声明校验先于任何槽位/数组构造（非法/半声明显式拒绝，不建槽）。
    refine, margin = resolve_box_declarations(
        int(nspecies), spacing, box_refine_by_species, box_margin
    )
    refine_single = single_box_refine(refine)
    positions = _current_positions(owner)
    boxes = build_atom_boxes(positions, radii, species_index, shape, spacing, lengths)
    if not boxes:
        raise ValueError("allocate_boxes 至少需要 1 个盒（natom >= 1）")
    if fractional_geometry is None:
        local_grids = build_box_local_grids(
            positions, radii, species_index, shape, spacing, lengths, refine, margin, cell=cell
        )
        declaration = fractional_declaration(cell, local_grids, radii, float(eta), float(margin))
    else:
        declaration = fractional_geometry
        deformation = replay_deformation(declaration, cell)
        if "rc_by_species" in declaration:
            stored_radii = np.asarray(declaration["rc_by_species"], dtype=np.float64).reshape(-1)
            if stored_radii.shape != radii.shape or not np.array_equal(stored_radii, radii):
                raise ValueError("fractional_geometry 重放要求 rc_by_species 与参考声明一致")
        if "eta" in declaration and float(declaration["eta"]) != float(eta):
            raise ValueError("fractional_geometry 重放要求 eta 与参考声明一致")
        if "box_margin" in declaration and float(declaration["box_margin"]) != float(margin):
            raise ValueError("fractional_geometry 重放要求 box_margin 与参考声明一致")
        local_grids = _replay_local_grids(declaration, cell, positions, deformation)
    radial_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for grid in local_grids:
        kappa = int(species_index[int(grid.atom_index)])
        if kappa not in radial_cache:
            radial_cache[kappa] = mask_radial_table(float(eta), float(radii[kappa]))
    local_arrays, local_metadata = _build_local_arrays(
        local_grids, species_index, radial_cache, cell, fractional_replay=declaration
        if fractional_geometry is not None
        else None,
    )
    descriptor: dict[str, object] = {
        "nbox": len(boxes),
        "rc": [float(box.rc) for box in boxes],
        "rc_by_species": [float(value) for value in radii],
        "box_species": [int(value) for value in species_index],
        "eta": float(eta),
        "mesh_shape": [int(axis) for axis in shape],
        "cell": [[float(value) for value in row] for row in cell],
        # ADR-0085 D4：分配时 positions 快照（只作记录，**不再**作为几何有效性判据）。
        "positions_fingerprint": positions_fingerprint(positions),
        "fingerprint_algorithm": "sha256",
        "fields": box_fields(),
        "spherical_grid": None,  # E4 接口位：球格点 setup 参数（由 residency.allocate_boxes 填）
        "box_refine_by_species": [int(value) for value in refine],
        "box_refine": int(refine_single),
        "box_refine_precision_knob": True,
        "box_refine_precision_note": BOX_REFINE_PRECISION_NOTE,
        "box_margin": float(margin),
        "grid_declaration_fingerprint": grid_declaration_fingerprint(
            radii, eta, refine, margin, shape, cell
        ),
        "fractional_geometry_declaration": declaration,
        **local_metadata,
    }
    arrays: dict[str, np.ndarray] = dict(local_arrays)
    return descriptor, arrays, boxes


def _build_spherical(
    radii: np.ndarray, radial_order: object, angular_order: object
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """球格点求积表（逐物种：外端半径 = 该物种 rc；W3 ``build_spherical_grid`` 口径）。

    两张表按物种号升序串联：``points`` = (npoint_sph, 3) 相对原子中心的偏移（Bohr）、
    ``weights`` = (npoint_sph,)（含 Jacobian 与 r² 体积元，Bohr^3）。setup 期 Python 一次构造
    （ADR-0056 §3.1 既定例外），随后一次性下推驻留槽；act 期不再重建。

    **重算跳过（wave-23/H23 H3）**：本函数是纯函数 of ``(radial_order, angular_order, rc-tuple)``
    （无外部可变输入 ⇒ 无失效面，**不属失效机制**）；同键命中由 :data:`_spherical_grid_memo`
    直接返回已算表（免 Fejér/Treutler/Lebedev 重算），返回前拷贝 ⇒ 调用方拿到独立可写数组。
    """
    if isinstance(radial_order, bool) or int(radial_order) != radial_order:
        raise ValueError(f"spherical_radial_order 须为正整数，收到 {radial_order!r}")
    if isinstance(angular_order, bool) or int(angular_order) != angular_order:
        raise ValueError(f"spherical_angular_order 须为正整数（Lebedev order），收到 {angular_order!r}")
    radii_tuple = tuple(float(value) for value in np.asarray(radii, dtype=np.float64).reshape(-1))
    points, weights, counts = _spherical_grid_memo(
        int(radial_order), int(angular_order), radii_tuple
    )
    return points.copy(), weights.copy(), list(counts)


def _spherical_grid_table(
    radial_order: int, angular_order: int, radii: tuple[float, ...]
) -> tuple[np.ndarray, np.ndarray, tuple[int, ...]]:
    """球格点求积表纯函数本体（逐物种 rc → 串联 points/weights/counts；唯一累加点）。"""
    from adm.scf.quadrature import build_spherical_grid  # noqa: PLC0415（避开导入环）

    point_parts: list[np.ndarray] = []
    weight_parts: list[np.ndarray] = []
    counts: list[int] = []
    for radius in radii:
        offsets, weights = build_spherical_grid(radial_order, angular_order, float(radius))
        point_parts.append(np.ascontiguousarray(offsets, dtype=np.float64))
        weight_parts.append(np.ascontiguousarray(weights, dtype=np.float64))
        counts.append(int(weights.size))
    points = np.ascontiguousarray(np.concatenate(point_parts, axis=0), dtype=np.float64)
    weights_all = np.ascontiguousarray(np.concatenate(weight_parts), dtype=np.float64)
    return points, weights_all, tuple(counts)


#: 球格点纯函数 memo（有界 LRU 防无界缓存；键 = (radial_order, angular_order, rc-tuple)）。
#: 命中即免重算；返回数组由调用方拷贝（缓存本体不外泄，杜绝就地改写污染）。
_spherical_grid_memo = lru_cache(maxsize=8)(_spherical_grid_table)
