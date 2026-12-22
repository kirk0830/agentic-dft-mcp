"""GPU 轨盒局域 KB 窗 NUFFT 的 device 表（wave-25/G3；ADR-0078 D5/D3）。

**一句话**：``init_box_spectral`` 的 GPU 支在 setup 链里**一次**在 device 上建 KB 窗值表
（``BOX_SPECTRAL_WINDOW_POINTS + 1`` 点 I₀ 查表，与 C++ ``src/pw/box_spectral.cpp`` 同式）、
逐盒去卷积表（解析 ``Φ(ω)`` 之积的倒数）与 padded 索引表、居中 origin 表，并按 padded 盒
尺寸预热 ``cupy.fft`` 内部 plan 缓存；全表 device 驻留（不入 Field 数据面），Python 只留
描述符（nbox / kernel_width / padded shapes / window_bytes / plan_bytes / 计数 / 完整几何键）。

**失效（D10 无布尔 stale 旗标）**：完整几何键 = ``_box_spectral._spectral_key(geometry_key,
kernel_width)``（origin/spacing/shape 内容 + kernel_width）；键变 ⇒ 整组重建（计数 +1）；
同键重入跳过；setup/clean 经 :func:`reset_box_spectral_state` 作废。与 BoxFft 的**尺寸键**不同：
BoxSpectral 的居中 origin 参与 act，故 origin/spacing 变必须重建。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ..workspace import GpuWorkspace

__all__ = [
    "TABLE_POINTS",
    "WIDTH_LIMIT",
    "prepare_box_spectral",
    "reset_box_spectral_state",
]

#: KB 窗值表点数（同 ``BOX_SPECTRAL_WINDOW_POINTS``）。
TABLE_POINTS = 16384
#: kernel_width 防御上界（同 ``BOX_SPECTRAL_WIDTH_LIMIT``）。
WIDTH_LIMIT = 64
_PI = 3.141592653589793238462643383279502884


def reset_box_spectral_state(workspace: GpuWorkspace) -> None:
    """setup/clean 作废 BoxSpectral device 表状态（device 数组随 ``_data`` 复用/清空）。"""
    workspace.box_spectral_ready = False
    workspace.box_spectral_key = 0
    workspace.box_spectral_kernel_width = 0
    workspace.box_spectral_padded_shapes = []
    workspace.box_spectral_build_count = 0
    workspace.box_spectral_window_bytes = 0
    workspace.box_spectral_plan_bytes = 0


def _kb_fourier(cupy, omega, half_width: float, beta: float):
    """连续 Fourier 变换 ``Φ(ω) = ∫_{-K}^{K} I₀(β√(1−(v/K)²)) e^{2πivω} dv``（同 C++ ``kb_fourier``）。"""
    lam = 2.0 * _PI * half_width * omega
    argument = beta * beta - lam * lam
    near = cupy.abs(argument) < 1e-8
    positive = argument > 0.0
    safe_pos = cupy.where(positive & ~near, argument, 1.0)
    safe_neg = cupy.where(~positive & ~near, -argument, 1.0)
    root_pos = cupy.sqrt(safe_pos)
    root_neg = cupy.sqrt(safe_neg)
    near_value = 2.0 * half_width * (
        1.0 + argument / 6.0 + argument * argument / 120.0
        + argument * argument * argument / 5040.0
    )
    pos_value = 2.0 * half_width * cupy.sinh(root_pos) / root_pos
    neg_value = 2.0 * half_width * cupy.sin(root_neg) / root_neg
    return cupy.where(near, near_value, cupy.where(positive, pos_value, neg_value))


def _window_table(cupy, half_width: float, beta: float):
    """KB 窗值表：``N+1`` 点覆盖 ``[-K, K]``（``v = -K + i·step``，同 C++ ``prepare``）。"""
    step = 2.0 * half_width / float(TABLE_POINTS)
    index = cupy.arange(TABLE_POINTS + 1, dtype=cupy.float64)
    value = -half_width + index * step
    ratio = value / half_width
    profile = cupy.maximum(0.0, 1.0 - ratio * ratio)
    return cupy.i0(beta * cupy.sqrt(profile))


def _signed_wrapped(cupy, count: int, padded: int, shift: int):
    """单轴居中下标 ``m = i − n//2`` 与环绕下标 ``(m mod M)``（同 C++ ``prepare``）。"""
    signed = cupy.arange(count, dtype=cupy.int64) - int(shift)
    wrapped = cupy.mod(cupy.mod(signed, int(padded)) + int(padded), int(padded))
    return signed, wrapped


def _axis_factors(cupy, dims: Sequence[int], padded: Sequence[int],
                  half_width: float, beta: float):
    """逐轴 ``Φ(m'_a / M_a)`` 与环绕下标（C++ 每盒去卷积/索引表）。"""
    factors = []
    wraps = []
    for axis in range(3):
        count = int(dims[axis])
        width = int(padded[axis])
        signed, wrapped = _signed_wrapped(cupy, count, width, count // 2)
        omega = signed.astype(cupy.float64) / float(width)
        factors.append(_kb_fourier(cupy, omega, half_width, beta))
        wraps.append(wrapped)
    return factors, wraps


def _deconv_and_index(cupy, dims: Sequence[int], padded: Sequence[int],
                      half_width: float, beta: float):
    """单盒去卷积表 ``1/(Φ_x Φ_y Φ_z)``（``(nb,)`` f64）与 padded 线性下标 ``(nb,)`` int64。"""
    factors, wraps = _axis_factors(cupy, dims, padded, half_width, beta)
    product = (
        factors[0][:, None, None] * factors[1][None, :, None] * factors[2][None, None, :]
    )
    if bool(cupy.asnumpy(cupy.any(~cupy.isfinite(product) | (product == 0.0)))):
        raise ValueError("box_spectral: 去卷积因子退化（kernel_width/padded 几何不合法）")
    deconv = (1.0 / product).reshape(-1)
    padded_x, padded_y, padded_z = (int(value) for value in padded)
    flat = (
        (wraps[0][:, None, None] * padded_y + wraps[1][None, :, None]) * padded_z
        + wraps[2][None, None, :]
    )
    return deconv, flat.astype(cupy.int64).reshape(-1)


def _padded_extent(dims: Sequence[int], kernel_width: int) -> tuple[int, int, int]:
    """每轴 padded = ``max(2·n_a, 2w)``（同 C++ ``prepare``；每轴 ≥ 2w）。"""
    return tuple(max(2 * int(dims[axis]), 2 * int(kernel_width)) for axis in range(3))  # type: ignore[return-value]


def prepare_box_spectral(
    session: object,
    workspace: GpuWorkspace,
    *,
    kernel_width: int,
    key: int,
) -> tuple[int, int, int, list[list[int]]]:
    """GPU 轨 ``init_box_spectral`` 的 device 入口（返回计数/字节/padded 形状）。

    Returns
        ``(window_build_count, window_bytes, plan_bytes, padded_shapes)``；
        ``window_bytes`` = 窗表 + 逐盒去卷积表 + padded 索引表 + shifted origin 的 device 字节；
        ``plan_bytes`` = 逐盒 padded plan 工作缓冲字节（``16·Σ padded_nb``，线性于 padded 点数，
        禁 ``ng×ng``）。
    """
    width = int(kernel_width)
    if width < 1 or width > WIDTH_LIMIT:
        raise ValueError(f"box_spectral: kernel_width 须在 [1, {WIDTH_LIMIT}]（收到 {width}）")
    rebuild = not (
        workspace.box_spectral_ready and int(workspace.box_spectral_key) == int(key)
    )
    if rebuild:
        cupy = workspace.cupy
        origins = np.asarray(session.box_grid_origin(), dtype=np.float64).reshape(-1, 3)  # type: ignore[attr-defined]
        spacings = np.asarray(session.box_grid_spacing(), dtype=np.float64).reshape(-1, 3)  # type: ignore[attr-defined]
        shapes_array = np.asarray(session.box_grid_shape(), dtype=np.float64).reshape(-1, 3)  # type: ignore[attr-defined]
        shapes = [[int(round(value)) for value in row] for row in shapes_array]
        if origins.shape[0] != len(shapes) or spacings.shape[0] != len(shapes):
            raise ValueError("box_spectral: 盒几何表长度不一致（origin/spacing/shape）")
        half_width = 0.5 * float(width) + 1.5
        beta = _PI * half_width * (2.0 - 0.5)
        table = _window_table(cupy, half_width, beta)
        deconvs: list[object] = []
        indices: list[object] = []
        plans: list[object] = []
        padded_shapes: list[list[int]] = []
        shifted = origins + np.floor_divide(shapes_array, 2.0) * spacings
        for dims in shapes:
            padded = _padded_extent(dims, width)
            deconv, index = _deconv_and_index(cupy, dims, padded, half_width, beta)
            deconvs.append(deconv)
            indices.append(index)
            padded_shapes.append(list(padded))
            work = cupy.zeros((1, *padded), dtype=cupy.complex128)
            cupy.fft.fftn(work, axes=(-3, -2, -1))  # 预热 padded cuFFT plan 缓存
            plans.append(work)
        shifted_origin = cupy.asarray(shifted, dtype=cupy.float64)
        workspace._data["box_spectral_window_table"] = table  # type: ignore[attr-defined]
        workspace._data["box_spectral_deconv"] = deconvs  # type: ignore[attr-defined]
        workspace._data["box_spectral_padded_index"] = indices  # type: ignore[attr-defined]
        workspace._data["box_spectral_shifted_origin"] = shifted_origin  # type: ignore[attr-defined]
        workspace._data["box_spectral_plan_work"] = plans  # type: ignore[attr-defined]
        workspace.box_spectral_padded_shapes = [tuple(row) for row in padded_shapes]
        workspace.box_spectral_key = int(key)
        workspace.box_spectral_kernel_width = width
        workspace.box_spectral_window_bytes = int(
            table.nbytes
            + sum(int(item.nbytes) for item in deconvs)
            + sum(int(item.nbytes) for item in indices)
            + shifted_origin.nbytes
        )
        workspace.box_spectral_plan_bytes = int(sum(int(item.nbytes) for item in plans))
        workspace.box_spectral_build_count += 1
        workspace.box_spectral_ready = True
    return (
        int(workspace.box_spectral_build_count),
        int(workspace.box_spectral_window_bytes),
        int(workspace.box_spectral_plan_bytes),
        [list(row) for row in workspace.box_spectral_padded_shapes],
    )
