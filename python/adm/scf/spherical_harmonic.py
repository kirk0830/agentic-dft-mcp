"""一般 l 实球谐（numpy 参考实现，ADR-0052 D2）。

convention 唯一权威 = ADR-0052 D2：无 Condon-Shortley（P_l^m 不含 (−1)^m）、
``m>0`` 取 cos(mφ)、``m<0`` 取 sin(|m|φ) 且**全正号**、``m`` 升序、正交归一
（∫y_lm·y_l'm' dΩ = δδ）。

    y_lm = √[(2l+1)/(4π)·(l−|m|)!/(l+|m|)!]·√(2−δ_m0)
           ·P_l^{|m|}(cosθ)·{ cos(mφ)  m≥0 ; sin(|m|φ)  m<0 }

``P_l^{|m|}`` 用数值稳定递推（从 ``P_m^m=(2m−1)!!·sin^mθ`` 起步爬到 l），
阶乘比用连乘避免大数；``l≤1`` 输出与 ``kb.py`` 的私有 helper 逐值一致（≤1e-15）。

本模块是交叉验证基准；``kb.py`` 的私有 helper 留待 25d KB 迁移卡统一（本卡一字不动）。
"""

from __future__ import annotations

import numpy as np


def calc_real_spherical_harmonic(
    angular_momentum: int, magnetic: int, unit_vectors: np.ndarray
) -> np.ndarray:
    """实球谐 ``y_lm(r̂)``（一般 l，正交归一；convention 见模块 docstring）。

    Args
        angular_momentum: ``l ≥ 0``。
        magnetic: ``m ∈ [−l, l]``（含 0；升序由调用方负责）。
        unit_vectors: (n, 3) 单位方向 r̂（**G+k 方向**，由调用方按 safe_norm 归一化）；
            若有零向量，其 l≥1 谐波为 0、l=0 为各向同性常数。

    Returns
        (n,) float64 实球谐值。

    Raises
        ValueError: ``l < 0``、``|m| > l`` 或 ``unit_vectors`` 形状非 (n, 3)。
    """
    if angular_momentum < 0 or abs(magnetic) > angular_momentum:
        raise ValueError(
            f"need l>=0 and |m|<=l, got l={angular_momentum}, m={magnetic}"
        )
    directions = np.asarray(unit_vectors, dtype=np.float64)
    if directions.ndim != 2 or directions.shape[1] != 3:
        raise ValueError(f"unit_vectors must be (n, 3), got {directions.shape}")
    cos_theta = directions[:, 2]
    sin_theta = np.sqrt(np.clip(1.0 - cos_theta**2, 0.0, None))
    phi = np.arctan2(directions[:, 1], directions[:, 0])
    order = abs(magnetic)
    legendre = _associated_legendre(order, angular_momentum, cos_theta, sin_theta)
    azimuthal = np.cos(order * phi) if magnetic >= 0 else np.sin(order * phi)
    values = _real_harmonic_norm(angular_momentum, magnetic, order) * legendre * azimuthal
    if angular_momentum >= 1:
        # 零向量（G+k=0，取向无定义）：l≥1 → 0（C++ 防御置零为权威契约，wave-14/25b-1 裁决）；
        # l=0 的各向同性常数不受影响。原递推在零向量处会给出非零的极值，故在此显式补齐。
        values[np.all(directions == 0.0, axis=1)] = 0.0
    return values


def _associated_legendre(
    order: int, angular_momentum: int, cos_theta: np.ndarray, sin_theta: np.ndarray
) -> np.ndarray:
    """不含 CS 相位的连带勒让德 ``P_l^m(cosθ)``（从 ``P_m^m`` 起步向上爬 l）。

    ``P_m^m = (2m−1)!!·sin^mθ``；``P_{m+1}^m = (2m+1)·cosθ·P_m^m``；
    ``(l−m)P_l^m = (2l−1)·cosθ·P_{l−1}^m − (l+m−1)·P_{l−2}^m``。
    """
    double_factorial = 1.0
    for factor in range(1, order + 1):
        double_factorial *= 2.0 * factor - 1.0
    previous = double_factorial * sin_theta**order
    if angular_momentum == order:
        return previous
    current = (2.0 * order + 1.0) * cos_theta * previous
    if angular_momentum == order + 1:
        return current
    for degree in range(order + 2, angular_momentum + 1):
        following = (
            (2.0 * degree - 1.0) * cos_theta * current - (degree + order - 1.0) * previous
        ) / (degree - order)
        previous, current = current, following
    return current


def _real_harmonic_norm(angular_momentum: int, magnetic: int, order: int) -> float:
    """归一常数 ``√[(2l+1)/(4π)·(l−|m|)!/(l+|m|)!]·√(2−δ_m0)``（阶乘比连乘）。"""
    ratio = 1.0
    for divisor in range(angular_momentum - order + 1, angular_momentum + order + 1):
        ratio /= divisor
    diagonal = 1.0 if magnetic == 0 else 0.0
    return float(
        np.sqrt((2.0 * angular_momentum + 1.0) / (4.0 * np.pi) * ratio * (2.0 - diagonal))
    )
