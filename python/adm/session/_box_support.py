"""β 通道支撑半径 r_0 提取（UPF ``PP_BETA`` 原生 ``cutoff_radius``；RS-C1a）。"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

__all__ = ["beta_support_radii"]


def beta_support_radii(session: object, species_bag: Sequence[object]) -> NDArray[np.float64]:
    """逐物种逐通道 β 支撑半径 r_0（UPF ``PP_BETA`` 原生 ``cutoff_radius``；Bohr）。

    通道序权威 = ``session.pwproj_angular_momenta(kappa)``（``(l, ζ)`` 非降）：UPF betas 按
    ``(angular_momentum, index)`` 稳定排序后逐通道比对 l 序列，长度/序不符即显式 ``ValueError``
    （禁静默错位）。逐通道 r_0 优先取 ``cutoff_radius``；缺省时用 ``cutoff_radius_index``
    （1-based）查 ``mesh["r"][idx-1]``；两者皆缺或越界显式 ``ValueError``（禁浮点阈值猜支撑尾）。
    扁平化为一维 float64 数组：物种升序、物种内通道序。
    """
    radii: list[float] = []
    for kappa in range(int(getattr(session, "pwproj_nspecies"))):
        bag = species_bag[kappa]
        nonlocal_section = bag.get("nonlocal") if isinstance(bag, dict) else None
        betas = nonlocal_section.get("beta") if isinstance(nonlocal_section, dict) else None
        if not isinstance(betas, list) or not betas:
            raise ValueError(
                f"species_bag[{kappa}] 缺 PP_BETA（nonlocal.beta）表，无法取逐通道支撑半径 r_0"
            )
        ordered: list[dict[str, object]] = []
        for beta in betas:
            if not isinstance(beta, dict) or "angular_momentum" not in beta or "index" not in beta:
                raise ValueError(
                    f"species_bag[{kappa}] 的 PP_BETA 项缺 angular_momentum/index，无法定通道序"
                )
            ordered.append(beta)
        ordered.sort(key=lambda item: (int(item["angular_momentum"]), int(item["index"])))
        momenta = np.asarray(session.pwproj_angular_momenta(kappa), dtype=np.int64).reshape(-1)
        if len(ordered) != int(momenta.size):
            raise ValueError(
                f"物种 {kappa} 的 PP_BETA 通道数 {len(ordered)} != pwproj 角动量表长 {momenta.size}"
            )
        if [int(item["angular_momentum"]) for item in ordered] != [
            int(value) for value in momenta
        ]:
            raise ValueError(
                f"物种 {kappa} 的 PP_BETA 通道序（按 (l, index) 排序）与 pwproj_angular_momenta "
                "的 l 序列不一致（禁静默错位）"
            )
        mesh_radius: NDArray[np.float64] | None = None
        for item in ordered:
            cutoff = item.get("cutoff_radius")
            if cutoff is not None:
                value = float(cutoff)
            else:
                index = item.get("cutoff_radius_index")
                if index is None:
                    raise ValueError(
                        f"物种 {kappa} 的 β 通道缺 cutoff_radius 与 cutoff_radius_index，"
                        "禁止以浮点阈值/非零尾点猜支撑半径"
                    )
                if mesh_radius is None:
                    mesh_radius = np.asarray(bag["mesh"]["r"], dtype=np.float64).reshape(-1)
                position = int(index) - 1
                if position < 0 or position >= int(mesh_radius.size):
                    raise ValueError(
                        f"物种 {kappa} 的 cutoff_radius_index={index} 越界（mesh r 长 "
                        f"{mesh_radius.size}）"
                    )
                value = float(mesh_radius[position])
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(
                    f"物种 {kappa} 的 β 支撑半径 r_0={value!r} 须为有限正数（Bohr）"
                )
            radii.append(value)
    return np.ascontiguousarray(np.asarray(radii, dtype=np.float64))
