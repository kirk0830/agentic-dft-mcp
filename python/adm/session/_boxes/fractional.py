"""固定分数盒声明的球格点重放 helper（ADR-0085 D5；自 ``residency.py`` 抽出以守行数硬门）。

只承载参考球格点表记录与应变重放（相对偏移仿射拉伸 ``u(h) = u0@F.T``、权重乘 ``det F``），
数值与原 ``residency`` 内联实现逐位相同。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Mapping

    from numpy.typing import NDArray


def replay_spherical(
    descriptor: Mapping[str, object], owner: object, radial_order: object, angular_order: object
) -> tuple[NDArray[np.float64], NDArray[np.float64], list[int]]:
    """固定分数重放的球格点两表（ADR-0085 D5 裁决 2）：相对偏移仿射拉伸 ``u(h) = u0@F.T``、
    权重乘 ``det F``（``w_sp/Ω`` 不变量）；参考表取自声明的 ``spherical_reference``。
    """
    from adm.scf.atom_box import session_cell  # noqa: PLC0415（避开 adm.scf ↔ adm.session 导入环）

    from .geometry import replay_deformation  # noqa: PLC0415（避开导入环）

    declaration = descriptor.get("fractional_geometry_declaration")
    reference = (
        declaration.get("spherical_reference") if isinstance(declaration, dict) else None
    )
    if not isinstance(reference, dict):
        raise ValueError(
            "fractional_geometry 重放需要参考声明含 spherical_reference（先以同一球格点阶数建参考表）"
        )
    if int(reference["radial_order"]) != int(radial_order) or int(
        reference["angular_order"]
    ) != int(angular_order):
        raise ValueError("fractional_geometry 重放的球格点阶数须与参考声明一致")
    deformation = replay_deformation(declaration, session_cell(owner))
    points0 = np.asarray(reference["points0"], dtype=np.float64).reshape(-1, 3)
    weights0 = np.asarray(reference["weights0"], dtype=np.float64).reshape(-1)
    points = np.ascontiguousarray(points0 @ deformation.T, dtype=np.float64)
    weights = np.ascontiguousarray(weights0 * float(np.linalg.det(deformation)), dtype=np.float64)
    return points, weights, [int(value) for value in reference["counts"]]


def spherical_tables(
    descriptor: Mapping[str, object],
    owner: object,
    radii: object,
    radial_order: object,
    angular_order: object,
    fractional_geometry: object,
) -> tuple[NDArray[np.float64], NDArray[np.float64], list[int]]:
    """取球格点两表：参考态建表并记 ``spherical_reference``；重放腿按 ``F`` 仿射拉伸。"""
    if fractional_geometry is not None:
        return replay_spherical(descriptor, owner, radial_order, angular_order)
    from .residency import _build_spherical  # noqa: PLC0415（避开循环导入）

    points, weights, counts = _build_spherical(radii, radial_order, angular_order)
    declaration = descriptor["fractional_geometry_declaration"]
    if isinstance(declaration, dict):
        declaration["spherical_reference"] = {
            "radial_order": int(radial_order),
            "angular_order": int(angular_order),
            "points0": points,
            "weights0": weights,
            "counts": list(counts),
        }
    return points, weights, counts
