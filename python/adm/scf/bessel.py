"""球贝塞尔函数 ``j_l(x)``（numpy 参考实现）。

只覆盖本波次需要的 ``l = 0, 1``：局域势的 ``j₀`` 傅里叶变换与 KB 投影子的 ``j₀``/``j₁``
（Si 的 LDA 赝势只有 s、p 通道）。更高 ``l`` 若将来需要，在此显式加分支与解析式，不做通用级数。
"""

from __future__ import annotations

import numpy as np


def calc_spherical_bessel(angular_momentum, x):
    """球贝塞尔函数 ``j_l(x)``。

    Args
        angular_momentum: ``l``，支持 0 / 1。
        x: 无量纲自变量（实数数组，``x ≥ 0``）。

    Returns
        与 ``x`` 同形状的 float64 数组；``x = 0`` 处取解析极限（``j₀(0) = 1``、``j₁(0) = 0``）。

    Raises
        NotImplementedError: ``l`` 不在 {0, 1} 内（当前参考实现不臆造通用级数）。
    """
    values = np.asarray(x, dtype=np.float64)
    if angular_momentum == 0:
        # np.sinc(y) = sin(πy)/(πy)，故 sin(x)/x = sinc(x/π)，自动在 x=0 取 1。
        return np.sinc(values / np.pi)
    if angular_momentum == 1:
        near_zero = np.abs(values) < 1e-8
        safe = np.where(near_zero, 1.0, values)  # 避免 0/0 的 warning
        result = np.sin(safe) / safe**2 - np.cos(safe) / safe
        result[near_zero] = values[near_zero] / 3.0  # j₁(x) ≈ x/3
        return result
    raise NotImplementedError(f"spherical Bessel j_l not implemented for l={angular_momentum}")


def calc_radial_bessel_transform(integrand, mesh_r, angular_momentum, g_norm, chunk=2048):
    """离散球贝塞尔变换 ``f(q) = Σ_k integrand_k · j_l(q·r_k)``。

    UPF 的径向网格自带积分权重 ``rab``（docs/design/upf-parser.md §5），调用方把权重（以及
    ``r`` 的幂次、r× 约定补偿）**并入 integrand**，本函数只做求和。

    Args
        integrand: (nmesh,) 已含积分权重与 r 因子的被积函数。
        mesh_r: (nmesh,) 径向网格（Bohr）。
        angular_momentum: ``l``。
        g_norm: (npt,) 自变量 ``q``（Bohr⁻¹）。
        chunk: 分块大小——``j_l`` 稠密矩阵是 (chunk, nmesh)，分块控制内存峰值。

    Returns
        (npt,) float64。
    """
    values = np.asarray(g_norm, dtype=np.float64)
    radial = np.asarray(mesh_r, dtype=np.float64)
    source = np.asarray(integrand, dtype=np.float64)
    if radial.shape != source.shape:
        raise ValueError(f"integrand shape {source.shape} != mesh_r shape {radial.shape}")
    result = np.empty(values.shape[0], dtype=np.float64)
    for start in range(0, values.shape[0], chunk):
        block = values[start : start + chunk]
        bessel = calc_spherical_bessel(angular_momentum, np.outer(block, radial))
        result[start : start + chunk] = bessel @ source
    return result
