"""``vloc_lr_g`` 方法参数归一（U1；ADR-0087 增补 A2）。

**一句话**：``method`` 归一（``"erfc"`` → ``"erf"``）、标量参数校验、盒声明优先的 ``eta`` /
逐物种 ``mask_rc``、逐物种价电荷 ``Z_κ``（与 ``calc_vloc`` 同源）——``_vloc_lr.py`` 的
setup 参数解析单点（无状态纯函数 + 一处会话读取）。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray

__all__ = [
    "DEFAULT_ETA",
    "DEFAULT_MASK_RC",
    "METHOD_CANONICAL",
    "normalize_vloc_method",
    "resolve_parameters",
    "species_valence",
]

#: 无盒模式（未接线，见披露）下 ``eta`` / ``mask_rc`` 的过渡默认值。
DEFAULT_ETA = 15.0
DEFAULT_MASK_RC = 4.0
#: ``method`` 别名表：``"erfc"`` 是 ``"erf"`` 配对的显式别名（同值同 key 同 build_count）。
METHOD_CANONICAL = {"mask": "mask", "erf": "erf", "erfc": "erf"}


def normalize_vloc_method(method: object) -> tuple[str, str | None]:
    """``method`` 归一到规范值 ``"mask"`` / ``"erf"``；返回 ``(规范值, requested_method)``。

    ``method=None`` ⇒ ``("erf", None)``（最终默认，ADR-0087 增补 A4，PW 与 AO 同为 ``"erf"``）；
    ``"erfc"`` ⇒ ``("erf", "erfc")``；非法取值抛清晰 ``ValueError``（不崩 server）。
    """
    if method is None:
        return "erf", None
    if not isinstance(method, str):
        raise ValueError(
            f"init_vloc_lr_g 的 method 须为字符串（\"mask\" / \"erf\" / \"erfc\"）或 None，"
            f"收到 {type(method).__name__}"
        )
    canonical = METHOD_CANONICAL.get(method)
    if canonical is None:
        raise ValueError(
            f"init_vloc_lr_g 的 method 非法（收到 {method!r}）：合法取值 \"mask\"（修复版 Wang "
            "mask 卷积分离）、\"erf\"（erf/erfc 屏蔽库仑分裂）、\"erfc\"（\"erf\" 的别名，"
            "入口即归一为 \"erf\"）"
        )
    return canonical, ("erfc" if method == "erfc" else None)


def _positive(value: object, name: str, *, allow_zero: bool = False) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"init_vloc_lr_g 的 {name} 须为有限实数，收到 {value!r}") from error
    if not np.isfinite(number) or (number < 0.0 if allow_zero else number <= 0.0):
        limit = "非负" if allow_zero else "正"
        raise ValueError(f"init_vloc_lr_g 的 {name} 须为有限{limit}数，收到 {value!r}")
    return number


def species_valence(session: object, nspecies: int) -> list[float]:
    """逐物种价电荷 ``Z_κ``（与 ``calc_vloc`` 同源：``set_positions_charges`` 的逐原子 Z）。"""
    from ._pwproj import species_meta  # noqa: PLC0415（避开导入环）

    species_index, _natom, _count = species_meta(session)
    charges = np.asarray(session.charges(), dtype=np.float64).reshape(-1)  # type: ignore[attr-defined]
    index = np.asarray(species_index, dtype=np.int64).reshape(-1)
    if charges.size != index.size:
        raise RuntimeError(
            f"init_vloc_lr_g 需要逐原子价电荷（{index.size} 项），实际 charges 长 {charges.size}"
        )
    valence = [0.0] * int(nspecies)
    seen = [False] * int(nspecies)
    for atom, kappa in enumerate(index):
        slot = int(kappa)
        if not 0 <= slot < int(nspecies):
            raise RuntimeError(f"species_index[{atom}] = {slot} 越界（nspecies = {nspecies}）")
        if not seen[slot]:
            valence[slot] = float(charges[atom])
            seen[slot] = True
        elif abs(valence[slot] - float(charges[atom])) > 1e-12:
            raise RuntimeError(
                f"物种 {slot} 的原子价电荷不一致（{valence[slot]} vs {charges[atom]}）："
                "z_valence 须逐物种同源"
            )
    if not all(seen):
        raise RuntimeError(f"物种价电荷表不完整（缺物种 {[k for k, ok in enumerate(seen) if not ok]}）")
    return valence


def resolve_parameters(
    session: object,
    geometry: dict | None,
    method: str,
    *,
    beta_er: object,
    rmax_sr: object,
    tol_sr_boundary: object,
    tol_mask_boundary: object,
    sr_dr: object,
    eta: object,
    mask_rc: object,
) -> dict[str, object]:
    """归一方法参数（盒声明优先的 ``eta`` / 逐物种 ``mask_rc`` + 标量 + 逐物种 Z_κ）。

    非盒模式（``geometry=None``）以 :data:`DEFAULT_ETA` / :data:`DEFAULT_MASK_RC` 为缺省，
    逐物种数取 ``species_meta``（与 ``species_valence`` 同源）。
    """
    from ._pwproj import species_meta  # noqa: PLC0415（避开导入环）

    _index, _natom, nspecies = species_meta(session)
    if geometry is None:
        radii = np.full(int(nspecies), DEFAULT_MASK_RC, dtype=np.float64)
        box_eta = DEFAULT_ETA
    else:
        radii = np.asarray(geometry["rc_by_species"], dtype=np.float64).reshape(-1)
        if radii.size < 1:
            raise RuntimeError("盒几何描述符缺 rc_by_species（须先 allocate_boxes）")
        box_eta = float(geometry["eta"]) if "eta" in geometry else DEFAULT_ETA
    if eta is None:
        eta_value = box_eta
    else:
        eta_value = _positive(eta, "eta")
    if mask_rc is None:
        mask_rc_values = [float(value) for value in radii]
        mask_rc_source = "box" if geometry is not None else "default"
    else:
        mask_rc_values = [float(_positive(mask_rc, "mask_rc"))] * int(radii.size)
        mask_rc_source = "explicit"
    return {
        "method": method,
        "beta_er": _positive(beta_er, "beta_er"),
        "rmax_sr": _positive(rmax_sr, "rmax_sr"),
        "tol_sr_boundary": _positive(tol_sr_boundary, "tol_sr_boundary", allow_zero=True),
        "tol_mask_boundary": _positive(tol_mask_boundary, "tol_mask_boundary", allow_zero=True),
        "sr_dr": _positive(sr_dr, "sr_dr"),
        "eta": float(eta_value),
        "mask_rc": mask_rc_values,
        "mask_rc_source": mask_rc_source,
        "z_valence": species_valence(session, int(radii.size)),
        "box_rc": [float(value) for value in radii],
        "box_eta": float(box_eta),
    }


