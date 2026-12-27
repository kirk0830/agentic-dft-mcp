"""AO 角向积分：实 Gaunt 系数与正则立体谐（**唯一**角向实现）。

- 实球谐本体**复用**仓库唯一核 :func:`adm.scf.spherical_harmonic.calc_real_spherical_harmonic`
  （ADR-0052 D2 约定：无 Condon-Shortley、m 升序 ``−l..+l``、正交归一）。本模块不写第二套球谐。
- Gaunt 系数 ``G(l1,m1,l2,m2,l3,m3) = ∫ y_{l1m1} y_{l2m2} y_{l3m3} dΩ`` 用 **Lebedev 求积**
  （``scipy.integrate.lebedev_rule``，经 :func:`adm.scf.quadrature.build_lebedev_grid`）生成：
  被积函数是总次数 ``≤ l1+l2+l3`` 的球面多项式，Lebedev order ``q`` 精确到 ``q`` 次（实测，
  见 ``tests/python/test_ao/test_gaunt.py``），故取满足 ``q ≥ l1+l2+l3`` 的最小档即可**精确**。
  系数自动继承本仓球谐约定，零跨约定换算（I6d 路线 C）。
- 选择规则显式置零：三角条件 ``|l1−l2| ≤ l3 ≤ l1+l2``（由 :func:`build_gaunt_table` 的枚举保证）、
  宇称 ``l1+l2+l3`` 偶（同上）、``|m3| ∈ {|m1|+|m2|, ||m1|−|m2||}``（见 :func:`_apply_selection_rule`）。

``calc_solid_harmonic`` 给出正则立体谐 ``r^l·y_lm(r̂)``（齐次多项式，零向量处 l≥1 为 0），
双中心展开用它而非 ``R^l``×方向分离（I6d 表第 5 项）。
"""

from __future__ import annotations

import numpy as np

from adm.scf.quadrature import build_lebedev_grid
from adm.scf.spherical_harmonic import calc_real_spherical_harmonic

__all__ = [
    "LEBEDEV_ORDERS",
    "GAUNT_ZERO_TOL",
    "build_gaunt_table",
    "calc_solid_harmonic",
    "GauntTableCache",
]

#: scipy ``lebedev_rule`` 支持的 order（升序）。order ``q`` 的多项式精确次数 = ``q``（实测）。
LEBEDEV_ORDERS = (
    3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31,
    35, 41, 47, 53, 59, 65, 71, 77, 83, 89, 95, 101, 107, 113, 119, 125, 131,
)
#: Gaunt 数值零阈值：Lebedev 是精确求积，对称禁止的元只余 roundoff（实测 l ≤ 4 全表 ≤ 5.2e-16），
#: 而最小真非零元 ≥ 3.3e-3（l ≤ 4，且 (1e-12, 1e-3) 区间里没有值）⇒ 1e-12 把两者完全分开。
GAUNT_ZERO_TOL = 1e-12


def calc_solid_harmonic(angular_momentum: int, vectors: np.ndarray) -> np.ndarray:
    """正则立体谐 ``r^l·y_lm(r)``（齐次多项式；列序 ``m = −l..+l``）。

    Args
        angular_momentum: ``l ≥ 0``。
        vectors: (n, 3) 笛卡尔向量（任意长度，Bohr）。

    Returns
        (n, 2l+1) float64；零向量处 l≥1 全 0（``0^l = 0``），l=0 为 ``1/√(4π)``。

    Raises
        ValueError: ``l < 0`` 或 ``vectors`` 形状不是 (n, 3)。
    """
    if angular_momentum < 0:
        raise ValueError(f"angular_momentum must be >= 0, got {angular_momentum}")
    cartesian = np.atleast_2d(np.asarray(vectors, dtype=np.float64))
    if cartesian.ndim != 2 or cartesian.shape[1] != 3:
        raise ValueError(f"vectors must be (n, 3), got {cartesian.shape}")
    radii = np.linalg.norm(cartesian, axis=1)
    unit = np.zeros_like(cartesian)
    nonzero = radii > 0.0
    unit[nonzero] = cartesian[nonzero] / radii[nonzero, np.newaxis]
    harmonics = np.stack(
        [calc_real_spherical_harmonic(angular_momentum, m, unit)
         for m in range(-angular_momentum, angular_momentum + 1)],
        axis=-1,
    )
    return harmonics * radii[:, np.newaxis] ** angular_momentum


class GauntTableCache:
    """Gaunt 表按 ``lmax`` 键控的缓存（与几何无关，setup 一次建、同 ``lmax`` 复用）。

    生命周期 = ``lmax``；``lmax`` 变化即重建并替换。本对象由调用方显式持有（非全局单例）；
    :attr:`build_count` 记录实际构建次数。
    """

    def __init__(self) -> None:
        self._lmax: int | None = None
        self._value: dict[tuple[int, int, int], np.ndarray] | None = None
        self.build_count = 0

    @property
    def lmax(self) -> int | None:
        """当前缓存条目对应的 ``lmax``；尚未构建时为 ``None``。"""
        return self._lmax

    def get(self, max_angular_momentum: int) -> dict[tuple[int, int, int], np.ndarray]:
        """按 ``lmax`` 返回 Gaunt 表；键未变则复用，键变化（或首次）则重建。"""
        if isinstance(max_angular_momentum, bool) or int(max_angular_momentum) != max_angular_momentum:
            raise ValueError(
                f"max_angular_momentum must be an integer, got {max_angular_momentum!r}"
            )
        limit = int(max_angular_momentum)
        if limit < 0:
            raise ValueError(f"max_angular_momentum must be >= 0, got {limit}")
        if self._lmax is not None and limit == self._lmax:
            return self._value  # type: ignore[return-value]
        value = build_gaunt_table(limit)
        self._lmax = limit
        self._value = value
        self.build_count += 1
        return value


def build_gaunt_table(max_angular_momentum: int) -> dict[tuple[int, int, int], np.ndarray]:
    """构建 Gaunt 块表：``(l1,l2,l3) → (2l1+1, 2l2+1, 2l3+1)`` 实系数数组。

    只枚举允许三元组（三角条件 + 偶宇称），其余组合不在表中（消费方按同规则循环）。
    ``max_angular_momentum`` 是**轨道** ``l`` 上限（``l1, l2 ≤ lmax``，``l3 ≤ l1+l2``）。

    Args
        max_angular_momentum: 轨道角动量上限（≥ 0 的整数）。

    Returns
        dict：键 ``(l1, l2, l3)``，值按 ``(m1+l1, m2+l2, m3+l3)`` 索引的 float64 数组。

    Raises
        ValueError: ``max_angular_momentum`` 非整数或类型非法（bool 亦拒绝）。
    """
    if isinstance(max_angular_momentum, bool) or int(max_angular_momentum) != max_angular_momentum:
        raise ValueError(f"max_angular_momentum must be an integer, got {max_angular_momentum!r}")
    limit = int(max_angular_momentum)
    if limit < 0:
        raise ValueError(f"max_angular_momentum must be >= 0, got {limit}")
    table: dict[tuple[int, int, int], np.ndarray] = {}
    for l1 in range(limit + 1):
        for l2 in range(limit + 1):
            for l3 in range(abs(l1 - l2), l1 + l2 + 1, 2):
                table[(l1, l2, l3)] = _calc_gaunt_block(l1, l2, l3)
    return table


def _calc_gaunt_block(l1: int, l2: int, l3: int) -> np.ndarray:
    """单个 ``(l1,l2,l3)`` 的实 Gaunt 块（Lebedev，order ≥ l1+l2+l3）。"""
    order = _calc_lebedev_order(l1 + l2 + l3)
    points, weights = build_lebedev_grid(order)
    first = np.stack([calc_real_spherical_harmonic(l1, m, points) for m in range(-l1, l1 + 1)])
    second = np.stack([calc_real_spherical_harmonic(l2, m, points) for m in range(-l2, l2 + 1)])
    third = np.stack([calc_real_spherical_harmonic(l3, m, points) for m in range(-l3, l3 + 1)])
    block = np.einsum("am,bm,cm,m->abc", first, second, third, weights)
    return _apply_selection_rule(block, l1, l2, l3)


def _calc_lebedev_order(degree: int) -> int:
    """满足多项式精确次数 ``≥ degree`` 的最小 Lebedev order。"""
    for order in LEBEDEV_ORDERS:
        if order >= degree:
            return order
    raise ValueError(f"degree {degree} exceeds the largest Lebedev order {LEBEDEV_ORDERS[-1]}")


def _apply_selection_rule(block: np.ndarray, l1: int, l2: int, l3: int) -> np.ndarray:
    """把对称禁止的数值零（roundoff ~1e-16）钉成**精确** 0（稀疏性判据）。

    两条叠加：① 实 Gaunt 的 m 三角必要条件
    ``|m3| ∈ {|m1|+|m2|, ||m1|−|m2||}``；② 数值零阈值 :data:`GAUNT_ZERO_TOL`（cos/sin 型混搭
    等"必要非充分"的情形——如 ``y_{1,1}·y_{1,−1}·y_{0,0}``——只靠 ① 抓不住）。
    """
    magnetic_first = np.arange(-l1, l1 + 1)[:, None, None]
    magnetic_second = np.arange(-l2, l2 + 1)[None, :, None]
    magnetic_third = np.arange(-l3, l3 + 1)[None, None, :]
    allowed = np.abs(magnetic_third) == np.abs(
        np.abs(magnetic_first) + np.abs(magnetic_second)
    )
    allowed |= np.abs(magnetic_third) == np.abs(
        np.abs(magnetic_first) - np.abs(magnetic_second)
    )
    return np.where(allowed & (np.abs(block) > GAUNT_ZERO_TOL), block, 0.0)
