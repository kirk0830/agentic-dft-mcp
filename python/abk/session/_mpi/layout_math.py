"""客户端侧**确定性划分复算**：C++ 划分算法的逐函数镜像（ADR-0041 D7 + M3b 卡 R2 裁决）。

**为什么客户端要复算**：`FETCH_METADATA` 的 15 项只带**逐 rank 计数**（``rank_nplane`` /
``wave_ngmax``），wire 上没有索引表（M1 §B 冻结 schema ⇒ R2 裁决：client 本地重算同一张表，再用
计数交叉校验，不符即 fail-fast）。故本模块是 C++ 划分算法的**逐函数镜像**，不是新算法：

- ``src/pw/planewave_enumeration.cpp`` — 球内枚举 ``calc_k_sphere_indices``（平铺下标升序）、
  跨 k 并集棒表 ``calc_stick_union_table``（棒主序、点数 = 去重 iz 数）。
- ``src/parallel/fft_grid_rank_partition.cpp`` — z-slab 计数 ``zplane_counts``、平衡贪心
  ``build_fft_partition_balanced``、密度继承 ``build_fft_partition_inherit``。
- ``src/geometry/reciprocal_space_partition_scheme.cpp`` — ``calc_reciprocal_lattice``（倒格矢）。

本模块只产**划分数学**（数组/计数），归并与置换表在 :mod:`abk.session._mpi.layout`（``Layout``）。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

#: 与 C++ 同口径的单精度修正：恰在球面的分量不因舍入被丢掉。
SPHERE_TOLERANCE = 1e-12
_PLANE_TOLERANCE = 1.0 + SPHERE_TOLERANCE


def signed_frequencies(size: int) -> NDArray[np.int32]:
    """``0..size-1`` 位置上的整数网格指标（对齐 numpy ``rint(fftfreq(size)*size)``）。

    偶数网格的 Nyquist 取最负 ``-size/2``（与 C++ ``signed_frequency`` 同口径）。
    """
    positions = np.arange(int(size), dtype=np.int64)
    half = (int(size) - 1) // 2
    return np.where(positions <= half, positions, positions - int(size)).astype(np.int32)


def _determinant(cell: NDArray[np.float64]) -> float:
    """3x3 行主序行列式（与 C++ ``determinant`` 同一分组/求和序）。"""
    values = [float(value) for value in cell]
    c0, c1, c2, c3, c4, c5, c6, c7, c8 = values
    return c0 * (c4 * c8 - c5 * c7) - c1 * (c3 * c8 - c5 * c6) + c2 * (c3 * c7 - c4 * c6)


def reciprocal_lattice(lattice: NDArray[np.float64]) -> NDArray[np.float64]:
    """倒格基矢 9 项（行主序，Bohr^-1）：镜像 C++ ``calc_reciprocal_lattice``。

    wire 上没有 ``reciprocal`` 场（26 项场表不含它），而球枚举必须用它 ⇒ 只能本地按**同一算式**
    复算。缩放行列式 + ``frexp``/``ldexp`` 的组合也与 C++ 一致，避免尺度极端时溢出。
    """
    cell = np.asarray(lattice, dtype=np.float64).reshape(9)
    scale = float(np.max(np.abs(cell)))
    if not scale > 0.0:
        raise ValueError("lattice 奇异（最大绝对元素不为正）：无法复算倒格矢")
    normalized = cell / scale
    determinant = _determinant(normalized)
    if not np.isfinite(determinant) or determinant == 0.0:
        raise ValueError("lattice 奇异（归一化行列式为 0）：无法复算倒格矢")
    adjugate = np.empty(9, dtype=np.float64)
    adjugate[0] = normalized[4] * normalized[8] - normalized[5] * normalized[7]
    adjugate[1] = normalized[2] * normalized[7] - normalized[1] * normalized[8]
    adjugate[2] = normalized[1] * normalized[5] - normalized[2] * normalized[4]
    adjugate[3] = normalized[5] * normalized[6] - normalized[3] * normalized[8]
    adjugate[4] = normalized[0] * normalized[8] - normalized[2] * normalized[6]
    adjugate[5] = normalized[2] * normalized[3] - normalized[0] * normalized[5]
    adjugate[6] = normalized[3] * normalized[7] - normalized[4] * normalized[6]
    adjugate[7] = normalized[1] * normalized[6] - normalized[0] * normalized[7]
    adjugate[8] = normalized[0] * normalized[4] - normalized[1] * normalized[3]
    scale_mantissa, scale_exponent = np.frexp(scale)
    determinant_mantissa, determinant_exponent = np.frexp(determinant)
    divisor = float(scale_mantissa) * float(determinant_mantissa)
    divisor_exponent = int(scale_exponent) + int(determinant_exponent)
    result = np.empty(9, dtype=np.float64)
    for row in range(3):
        for column in range(3):
            inverse = float(np.ldexp(adjugate[column * 3 + row] / divisor, -divisor_exponent))
            result[row * 3 + column] = 2.0 * np.pi * inverse
    return result


def sphere_rows(
    ngrid: Sequence[int],
    reciprocal: NDArray[np.float64],
    cutoff: float,
    k_cart: NDArray[np.float64],
) -> tuple[list[NDArray[np.int32]], list[NDArray[np.int32]]]:
    """逐 k 枚举球内行：返回 ``(glb_per_k, miller_per_k)``（平铺下标升序，与 C++ 同序）。

    遍历序恒为 ``column_x`` 外层 / ``column_y`` 中层 / ``plane_z`` 内层（z 最快），故平铺下标
    ``(x*ny + y)*nz + z`` 天然严格升序 —— 这正是 ``calc_k_sphere_indices`` 的第二遍写入序。
    判据（``0.5|G+k|^2 <= cutoff*(1+1e-12)``）与累加顺序逐项镜像，避免边界点舍入漂移。
    """
    ngrid_x, ngrid_y, ngrid_z = (int(axis) for axis in ngrid)
    cell = np.asarray(reciprocal, dtype=np.float64).reshape(3, 3)
    frequency_x = signed_frequencies(ngrid_x)
    frequency_y = signed_frequencies(ngrid_y)
    frequency_z = signed_frequencies(ngrid_z)
    limit = float(cutoff) * _PLANE_TOLERANCE
    points = np.asarray(k_cart, dtype=np.float64).reshape(-1, 3)
    glb_per_k: list[NDArray[np.int32]] = []
    miller_per_k: list[NDArray[np.int32]] = []
    for point in points:
        glb_parts: list[NDArray[np.int32]] = []
        miller_parts: list[NDArray[np.int32]] = []
        for column_x in range(ngrid_x):
            factor_x = float(frequency_x[column_x])
            # 形状 (ny, nz)：y 升序外层、z 内层 ⇒ 展平后仍是平铺下标升序。
            gx = (
                factor_x * cell[0, 0]
                + frequency_y[:, None] * cell[1, 0]
                + frequency_z[None, :] * cell[2, 0]
            )
            gy = (
                factor_x * cell[0, 1]
                + frequency_y[:, None] * cell[1, 1]
                + frequency_z[None, :] * cell[2, 1]
            )
            gz = (
                factor_x * cell[0, 2]
                + frequency_y[:, None] * cell[1, 2]
                + frequency_z[None, :] * cell[2, 2]
            )
            shifted_x = gx + float(point[0])
            shifted_y = gy + float(point[1])
            shifted_z = gz + float(point[2])
            kinetic = 0.5 * (
                shifted_x * shifted_x + shifted_y * shifted_y + shifted_z * shifted_z
            )
            inside = kinetic <= limit
            if not inside.any():
                continue
            rows_y, rows_z = np.nonzero(inside)
            glb_parts.append(
                ((column_x * ngrid_y + rows_y) * ngrid_z + rows_z).astype(np.int32)
            )
            miller_parts.append(
                np.stack(
                    [
                        np.full(rows_y.size, frequency_x[column_x], dtype=np.int32),
                        frequency_y[rows_y],
                        frequency_z[rows_z],
                    ],
                    axis=1,
                )
            )
        if not glb_parts:
            raise ValueError("球内为空：cutoff/k 点与网格不匹配（server 侧同样拒绝）")
        glb_per_k.append(np.concatenate(glb_parts))
        miller_per_k.append(np.concatenate(miller_parts, axis=0))
    return glb_per_k, miller_per_k


def stick_union(
    ngrid: Sequence[int], glb_per_k: Sequence[NDArray[np.int32]]
) -> tuple[NDArray[np.int32], NDArray[np.int64], NDArray[np.int32]]:
    """跨 k 并集棒表：返回 ``(union_columns(ns,2), union_len(ns), parent_stick(nstick))``。

    镜像 ``calc_stick_union_table`` + ``calc_parent_stick_table``：棒号 ``istick = index/nz`` 的
    点数 = 跨全部 k **去重**后的 iz 个数；并集按棒号升序（不是首次出现序）。
    """
    ngrid_x, ngrid_y, ngrid_z = (int(axis) for axis in ngrid)
    nstick = ngrid_x * ngrid_y
    marked = np.zeros(nstick * ngrid_z, dtype=bool)
    for glb in glb_per_k:
        marked[np.asarray(glb, dtype=np.int64)] = True
    stick_len_all = marked.reshape(nstick, ngrid_z).sum(axis=1).astype(np.int64)
    present = np.nonzero(stick_len_all)[0]
    if present.size == 0:
        raise ValueError("并集棒表为空")
    parent_stick = np.full(nstick, -1, dtype=np.int32)
    parent_stick[present] = np.arange(present.size, dtype=np.int32)
    union_columns = np.stack([present // ngrid_y, present % ngrid_y], axis=1).astype(np.int32)
    return union_columns, stick_len_all[present], parent_stick


def plane_counts(ngrid_z: int, nrank: int) -> NDArray[np.int64]:
    """z 向连续切段：前 ``ngrid_z % nrank`` 个 rank 多一层（与 ``zplane_counts`` 同）。"""
    counts = np.full(int(nrank), int(ngrid_z) // int(nrank), dtype=np.int64)
    counts[: int(ngrid_z) % int(nrank)] += 1
    return counts


def _pick_least_loaded(load: Sequence[int], count: Sequence[int]) -> int:
    """累计平面波数最少者；并列时交棒数最少者；再并列取最小 rank（确定性）。"""
    best = 0
    for jrank in range(1, len(load)):
        lighter = load[jrank] < load[best]
        tie = load[jrank] == load[best] and count[jrank] < count[best]
        if lighter or tie:
            best = jrank
    return best


def balanced_owner(stick_len: NDArray[np.int64], nrank: int) -> NDArray[np.int32]:
    """``build_fft_partition_balanced``：stable 降序逐棒分配给最轻 rank。"""
    owner = np.zeros(len(stick_len), dtype=np.int32)
    load = [0] * int(nrank)
    count = [0] * int(nrank)
    for istick in np.argsort(-np.asarray(stick_len, dtype=np.int64), kind="stable"):
        best = _pick_least_loaded(load, count)
        owner[istick] = best
        load[best] += int(stick_len[istick])
        count[best] += 1
    return owner


def inherit_owner(
    stick_len: NDArray[np.int64],
    parent_stick: NDArray[np.int32],
    wave_owner: NDArray[np.int32],
    nrank: int,
) -> NDArray[np.int32]:
    """``build_fft_partition_inherit``：密度棒继承父（并集）棒的 wave owner，余下贪心填。"""
    owner = np.zeros(len(stick_len), dtype=np.int32)
    load = [0] * int(nrank)
    count = [0] * int(nrank)
    pending: list[int] = []
    for istick in range(len(stick_len)):
        parent = int(parent_stick[istick])
        if 0 <= parent < len(wave_owner):
            target = int(wave_owner[parent])
            owner[istick] = target
            load[target] += int(stick_len[istick])
            count[target] += 1
        else:
            pending.append(istick)
    ordered = sorted(pending, key=lambda slot: -int(stick_len[slot]))
    for istick in ordered:
        best = _pick_least_loaded(load, count)
        owner[istick] = best
        load[best] += int(stick_len[istick])
        count[best] += 1
    return owner
