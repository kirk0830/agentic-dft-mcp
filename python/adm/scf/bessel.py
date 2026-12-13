"""球贝塞尔函数 ``j_l(x)`` 与离散球贝塞尔变换（numpy 参考实现）。

``calc_spherical_bessel`` 覆盖一般非负整数 ``l``（ADR-0052 D3 解除旧波次「只 l=0,1」
的 scope 陈述）：``l=0,1`` 的既有分支逐位保留（已验收 golden 路径不动），``l≥2`` 走
`include/adm/scf/bessel.h` 的受控分支策略——``x<l`` 幂级数、``x≥l`` 向上递推
（ADR-0022 决策 2）。``x=0`` 取解析极限（j₀(0)=1，l≥1 为 0）。

``calc_radial_bessel_transform`` 保持 UPF 网格离散求和契约不变（rab/r 折入 integrand、
无 sqrt(2/π)、``chunk`` 分块禁物化 (ng,nmesh)）；它委托 j_l，故自动获得一般 l。
"""

from __future__ import annotations

import numpy as np


def calc_spherical_bessel(angular_momentum: int, x: np.ndarray) -> np.ndarray:
    """球贝塞尔函数 ``j_l(x)``（一般非负整数 l）。

    Args
        angular_momentum: ``l ≥ 0``；``l=0,1`` 走逐位保留的旧路径，``l≥2`` 走通用分支。
        x: 无量纲自变量（实数数组，``x ≥ 0``）。

    Returns
        与 ``x`` 同形状的 float64 数组；``x=0`` 处取解析极限（``j₀(0)=1``、``j_l>0(0)=0``）。

    Raises
        ValueError: ``l < 0`` 或 ``x`` 含负值（本仓库消费者恒给 ``|G|·r ≥ 0``）。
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
    if angular_momentum < 0 or np.any(values < 0.0):
        raise ValueError(f"spherical Bessel needs l>=0 and x>=0, got l={angular_momentum}")
    return _spherical_bessel_general(angular_momentum, values)


def _spherical_bessel_general(angular_momentum: int, values: np.ndarray) -> np.ndarray:
    """``l≥2`` 的分支调度：``x<l`` 级数（稳定区外），``x≥l`` 向上递推。"""
    result = np.zeros_like(values)
    positive = values > 0.0
    if not np.any(positive):
        return result  # x=0：l≥1 解析极限为 0
    arguments = values[positive]
    output = np.empty_like(arguments)
    series = arguments < angular_momentum
    if np.any(series):
        output[series] = _spherical_bessel_series(angular_momentum, arguments[series])
    if np.any(~series):
        output[~series] = _spherical_bessel_recurrence(angular_momentum, arguments[~series])
    result[positive] = output
    return result


def _spherical_bessel_series(angular_momentum: int, x: np.ndarray) -> np.ndarray:
    """``x<l`` 区幂级数：首项 ``x^l/(2l+1)!!`` 连乘，逐项比 ``−x²/(2k(2l+2k+1))``。

    终止判据 ``|term| ≤ 1e-17·|sum|``（相对机器精度留一倍余量，同 C++ 契约）。
    """
    lead = np.ones_like(x)
    for step in range(angular_momentum):
        lead *= x / (2.0 * step + 1.0)
    lead /= 2.0 * angular_momentum + 1.0
    term = lead.copy()
    total = term.copy()
    index = 1
    while np.any(np.abs(term) > 1e-17 * np.abs(total)) and index < 500:
        denominator = 2.0 * index * (2.0 * angular_momentum + 2.0 * index + 1.0)
        term = term * (-x * x) / denominator
        total += term
        index += 1
    return total


def _spherical_bessel_recurrence(angular_momentum: int, x: np.ndarray) -> np.ndarray:
    """``x≥l`` 区向上递推：j₀=sin x/x、j₁=(j₀−cos x)/x，再 j_n=(2n−1)/x·j_{n−1}−j_{n−2}。"""
    previous = np.sin(x) / x
    current = (previous - np.cos(x)) / x
    for order in range(2, angular_momentum + 1):
        following = (2.0 * order - 1.0) / x * current - previous
        previous, current = current, following
    return current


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
