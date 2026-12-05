"""密度混合（numpy 参考实现）：线性混合与简单 Pulay/DIIS。

命名依据 docs/design/scf-algorithms.md：公共泛名 ``mix_rho`` 按方法 dispatch 到
``mix_linear`` / ``mix_pulay``（同量多法；将来 broyden 同型扩展）。
"""

from __future__ import annotations

import numpy as np


def mix_linear(rho_out, rho_in, alpha):
    """``ρ_next = ρ_in + α(ρ_out - ρ_in)``。"""
    return np.asarray(rho_in) + alpha * (np.asarray(rho_out) - np.asarray(rho_in))


def mix_pulay(rho_out, rho_in, history, alpha):
    """简单 Pulay/DIIS：在残差 ``R_i = ρ_out,i - ρ_in,i`` 上最小化范数并保持权重和为 1。

    ``ρ_next = Σ_i c_i ρ_out,i``（等价于 ``ρ_in + Σ c_i R_i``，``Σc = 1``）。
    ``history`` 为先前迭代的 ``(ρ_out,i, R_i)`` 列表（不含本次），最多由调用方限制长度。
    线性方程退化（首个迭代、残差全 0）时**降级为线性混合**，不做伪逆。
    """
    residual = np.asarray(rho_out) - np.asarray(rho_in)
    candidates = [(np.asarray(out), np.asarray(res)) for out, res in history]
    candidates.append((np.asarray(rho_out), residual))
    if len(candidates) < 2:
        return mix_linear(rho_out, rho_in, alpha)

    residuals = np.array([item[1] for item in candidates])
    outputs = np.array([item[0] for item in candidates])
    gram = residuals @ residuals.T
    scale = np.mean(np.diag(gram))
    if not np.isfinite(scale) or scale <= 0.0:
        return mix_linear(rho_out, rho_in, alpha)
    gram = gram + 1e-12 * scale * np.eye(len(candidates))  # 近线性相关时保数值可解

    size = len(candidates)
    system = np.zeros((size + 1, size + 1))
    system[:size, :size] = gram
    system[:size, size] = 1.0
    system[size, :size] = 1.0
    right = np.zeros(size + 1)
    right[size] = 1.0
    try:
        solution = np.linalg.solve(system, right)
    except np.linalg.LinAlgError:
        return mix_linear(rho_out, rho_in, alpha)
    weights = solution[:size]
    if not np.all(np.isfinite(weights)):
        return mix_linear(rho_out, rho_in, alpha)
    return weights @ outputs


def mix_rho(rho_out, rho_in, history=None, method="pulay", alpha=0.4):
    """密度混合入口（dispatch）。

    Args
        rho_out: 新密度（实空间网格）。
        rho_in: 混合前的输入密度（同形）。
        history: ``method="pulay"`` 时需要先前迭代的 ``(ρ_out, R)`` 列表。
        method: ``"pulay"`` 或 ``"linear"``。
        alpha: 线性混合系数；Pulay 降级时也用它。

    Returns
        混合后的密度（实空间网格，同形）。
    """
    if method == "linear":
        return mix_linear(rho_out, rho_in, alpha)
    if method == "pulay":
        return mix_pulay(rho_out, rho_in, history or [], alpha)
    raise ValueError(f"unknown mixing method {method!r}; expected 'linear' or 'pulay'")
