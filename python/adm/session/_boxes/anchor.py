"""固定锚几何（ADR-0085 D4/D8）：盒点生成、包含裕度守卫、几何锚指纹与 S2 期望键。

**一句话**：盒几何在 ``allocate_boxes`` 一次锚定（固定盒点 ``box_points``、固定锚中心
``box_anchor_centers``、步进矢量 ``box_step_matrix``）；此后原子移动**不**改盒点（D4 几何生命
周期），S2 表值随相对位移 ``box_points − positions_now`` 重建（S2 键含 positions 内容指纹）。
几何有效性判据只吃纯几何锚输入（不含实时 positions）。

本模块承载 ``_box_cache.py`` / ``residency.py`` 的行数预算外的新逻辑（ADR-0028 §1 尺寸门）；
全部为纯函数 + 显式 owner 参数，无实例状态、无 RAII。
"""

from __future__ import annotations

import numpy as np

from adm.scf.box_local_grid import grid_points

__all__ = [
    "anchor_box_points",
    "build_s2_key",
    "check_box_containment",
    "require_cached_positions",
]

#: 盒包含守卫的容差（Bohr）：浮点舍入级，只防「恰好落在边界」误报。
_CONTAINMENT_TOLERANCE = 1e-12


def anchor_box_points(descriptor: object) -> np.ndarray:
    """由几何描述符生成固定盒点绝对坐标 ``(Σnb, 3)``（**唯一** S2 期盒点生成入口）。

    点序 = 盒升序、盒内 C-order（``i3`` 最快），与驻留 ``box_grid_*`` 同序。
    """
    origins = np.asarray(descriptor["grid_origin"], dtype=np.float64).reshape(-1, 3)  # type: ignore[index]
    spacings = np.asarray(descriptor["grid_spacing"], dtype=np.float64).reshape(-1, 3)  # type: ignore[index]
    shapes = np.rint(
        np.asarray(descriptor["grid_shape"], dtype=np.float64)  # type: ignore[index]
    ).astype(np.int64).reshape(-1, 3)
    matrices = np.asarray(descriptor["box_step_matrix"], dtype=np.float64).reshape(-1, 3, 3)  # type: ignore[index]
    chunks: list[np.ndarray] = []
    for box in range(origins.shape[0]):
        chunks.append(
            grid_points(origins[box], spacings[box], shapes[box], matrices[box])
        )
    if not chunks:
        return np.zeros((0, 3), dtype=np.float64)
    return np.ascontiguousarray(np.concatenate(chunks, axis=0), dtype=np.float64)


def check_box_containment(descriptor: object, cell: object, positions_now: object) -> None:
    """包含裕度守卫（D4 ``margin_safety``）：当前原子须留在固定锚盒的 rc+margin 安全区内。

    判据（向量化，nbox 很小，仅 setup/S2 重建时调）：对每盒 ``b`` 与其原子 ``b``（一盒一原子
    契约），相对盒几何中心的分数偏移 ``df = (R_b − anchor_b) @ inv_cell``，到面 ``j`` 的垂直
    距离 ``clearance_j = (hf_j − |df_j|) / ||inv_cell[:, j]||``（``hf_j = 0.5·(N_j−1)·du_j``，
    ``du_j`` 由步进矢量行 ``v_j`` 解出：``du_j = v_j @ inv_cell[:, j]``）；要求
    ``clearance_j ≥ rc_b + box_margin``。

    Raises:
        RuntimeError: 任一盒任一轴越界；消息含实测最小 clearance、所需 ``rc + margin`` 与
            ``allocate_boxes`` 重建指引（禁静默容忍）。
    """
    origins = np.asarray(descriptor["grid_origin"], dtype=np.float64).reshape(-1, 3)  # type: ignore[index]
    matrices = np.asarray(descriptor["box_step_matrix"], dtype=np.float64).reshape(-1, 3, 3)  # type: ignore[index]
    shapes = np.rint(
        np.asarray(descriptor["grid_shape"], dtype=np.float64)  # type: ignore[index]
    ).astype(np.int64).reshape(-1, 3)
    species = np.asarray(descriptor["box_species"], dtype=np.int64).reshape(-1)  # type: ignore[index]
    radii = np.asarray(descriptor["rc_by_species"], dtype=np.float64).reshape(-1)  # type: ignore[index]
    margin = float(descriptor["box_margin"])  # type: ignore[arg-type]
    positions = np.asarray(positions_now, dtype=np.float64).reshape(-1, 3)
    inverse = np.linalg.inv(np.asarray(cell, dtype=np.float64).reshape(3, 3))
    normals = np.linalg.norm(inverse, axis=0)
    clearance = np.empty((shapes.shape[0], 3), dtype=np.float64)
    for box in range(shapes.shape[0]):
        matrix = matrices[box]
        # du_j = v_j · inv_cell[:, j]（分数步长；正交 = spacing[j] / L_j）
        du = np.einsum("jc,cj->j", matrix, inverse)
        # 盒 = N_j 个格胞张成的平行六面体：几何中心 = origin + Σ_j ⌊N_j/2⌋·v_j，
        # 半厚度 = 0.5·N_j·du_j（正交偶数 N 时中心 = origin+(N//2)·h = 吸附节点）。
        center = origins[box] + (shapes[box] // 2).astype(np.float64) @ matrix
        half = 0.5 * shapes[box].astype(np.float64) * du
        fractional = (positions[box] - center) @ inverse
        clearance[box] = (half - np.abs(fractional)) / normals
    required = radii[species] + margin
    worst = clearance.min(axis=1) - required
    failed = np.flatnonzero(worst < -_CONTAINMENT_TOLERANCE)
    if failed.size:
        box = int(failed[int(np.argmin(worst[failed]))])
        measured = float(clearance.min(axis=1)[box])
        needed = float(required[box])
        raise RuntimeError(
            f"盒 {box} 的当前原子位置超出固定锚盒的 rc+margin 安全裕度：最小到面 clearance = "
            f"{measured:.6g} Bohr < 所需 r_c + margin = {needed:.6g} Bohr（r_c="
            f"{float(radii[int(species[box])]):.6g}, margin={margin:.6g}）。请重新调用 "
            f"allocate_boxes(...) 锚定盒几何，或增大 box_margin / r_c"
        )


def build_s2_key(
    descriptor: object,
    s1_key: int,
    spherical_offsets: object,
    geometry: object,
    positions_fingerprint: str,
) -> int:
    """S2 缓存键：锚几何指纹 ∪ s1_key ∪ 球格点偏移 ∪ 盒几何三表 ∪ **当前 positions 指纹**。

    几何锚（不含实时 positions）与 positions 内容各自入键（D4：positions 变 ⇒ S2 数值失效重建，
    纯几何重跑不变 ⇒ 缓存命中）。
    """
    from .._box_cache import _digest  # noqa: PLC0415（延迟：避开导入环）

    parts: list[object] = [
        str(descriptor["grid_declaration_fingerprint"]),  # type: ignore[index]
        np.asarray([float(s1_key)], dtype=np.float64),
        np.asarray(spherical_offsets, dtype=np.float64),
        *(np.asarray(part, dtype=np.float64) for part in geometry),  # type: ignore[union-attr]
        np.asarray(descriptor["box_anchor_centers"], dtype=np.float64),  # type: ignore[index]
        np.asarray(descriptor["box_step_matrix"], dtype=np.float64),  # type: ignore[index]
        str(positions_fingerprint),
    ]
    return _digest(parts, b"adm-box-s2-v2")


def require_cached_positions(owner: object, stored: object) -> None:
    """S2 缓存代际守卫（positions 维）：positions 变 ⇒ ``RuntimeError`` 指路 ``init_box_cache``。

    先比 O(1) 的 ``positions_version``（写点内容变化才 bump）；版本槽缺/混则退回 positions 内容
    指纹（D3 回退口径）。几何锚（盒点/锚中心）不变 ⇒ **不**指路 ``allocate_boxes``。
    """
    from .geometry import (
        _current_positions,
        positions_fingerprint,
        positions_version_of,
    )

    current_version = positions_version_of(owner)
    recorded_version = stored.get("positions_version")  # type: ignore[union-attr]
    if current_version is not None and recorded_version is not None:
        if int(recorded_version) == int(current_version):
            return
    elif positions_fingerprint(_current_positions(owner)) == stored.get(  # type: ignore[union-attr]
        "positions_fingerprint"
    ):
        return
    raise RuntimeError(
        "盒缓存表（S2）positions 指纹与当前 positions 代际不符（原子位置已变）：固定锚盒几何"
        "不变（box_points 仍有效），请重新调 init_box_cache(species_bag) 刷新 S2 数值（禁静默"
        "消费过期缓存）"
    )
