"""解析应力的自旋 / GGA 三项 cupy device 核（25e-2e，ADR-0052 A3.5 扩围③ 路线 (a)）。

本模块是冻结参考 :mod:`adm.scf.stress_xc_spin` 三个解析应力核的 **cupy device 对应物**
（公式权威 = 冻结核；**逐式同构、禁改**；ζ=0 退化 / 均匀气零通量 / 纯对角语义保持）：

- :func:`calc_xc_spin`（镜像 ``calc_stress_xc_spin``）：``σ_ij = +δ_ij·(E_xc − Ω/npt·Σ_rΣ_s
  v_xc^s ρ_s)/Ω``（纯对角，套 :func:`adm.scf.stress_gpu.calc_xc` 范式）；
- :func:`calc_gga_flux`（镜像 ``calc_stress_gga_flux``）：``σ_ij = −(1/npt)·Σ_r A_i ∂_jρ``
  （逐点张量收缩，套 ``_strain_flux`` 的 device matmul 范式）；
- :func:`calc_flux_spin`（镜像 ``calc_stress_flux_spin``）：``σ_ij = −(1/npt)·Σ_rΣ_s
  A_{s,i} ∂_jρ_s``（交叉通道通量）。

**路线 (a)（用户 2026-12-16 裁决）**：三核只消费调用方给的 per-channel 场（``(npt, 2)`` /
``(npt, 3)`` / ``(npt, 2, 3)``，device 数组零拷贝或 host 数组上传），**不做谱梯度/散度**；
通量/梯度场由既有 host XC 链（:func:`adm.scf.stress_xc_spin.gga_flux_field` 同源 helper）
算好后上传（禁路线 (b) 用 cupy 重建通量场；libxc host 绑定与 XC/势链整体 device 化是
已登记未来义务）。``npt`` 由调用方给（GPU session 原语按场自己的点数取，216 点直连 golden
钉前提；``npt`` = 全局网格点数，``1/npt`` 是离散测度 ``Ω/npt`` 与 ``1/Ω`` 的对消）。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .stress_gpu import _import_cupy

if TYPE_CHECKING:
    import cupy as cp

__all__ = ["calc_flux_spin", "calc_gga_flux", "calc_xc_spin"]


def _channel_density_device(cupy, values, label: str) -> cp.ndarray:
    """``(npt, nspin)`` 每通道密度场 + 有限性校验（同冻结 ``_channel_density``）。"""
    field = cupy.asarray(values, dtype=cupy.float64)
    if field.ndim != 2 or int(field.shape[-1]) not in (1, 2):
        raise ValueError(
            f"{label} must be (npt, nspin) with nspin in (1, 2), got {tuple(field.shape)}"
        )
    if not bool(cupy.all(cupy.isfinite(field))):
        raise ValueError(f"{label} contains non-finite values")
    return field


def _cartesian_field_device(cupy, values, label: str, *, channels: bool = False) -> cp.ndarray:
    """``(npt, 3)``（或 ``channels=True`` 时 ``(npt, nspin, 3)``）矢量场 + 有限性校验（device）。"""
    field = cupy.asarray(values, dtype=cupy.float64)
    expected = 3 if channels else 2
    if field.ndim != expected or int(field.shape[-1]) != 3:
        shape = "(npt, nspin, 3)" if channels else "(npt, 3)"
        raise ValueError(f"{label} must be {shape}, got {tuple(field.shape)}")
    if not bool(cupy.all(cupy.isfinite(field))):
        raise ValueError(f"{label} contains non-finite values")
    return field


def calc_xc_spin(
    xc_energy: float,
    vxc_spin: cp.ndarray | np.ndarray,
    rho_spin: cp.ndarray | np.ndarray,
    volume: float,
    npt: int,
) -> np.ndarray:
    """③′ 自旋（nspin=2 共线）per-channel 对角项（device；同 ``calc_stress_xc_spin``）。

    ``σ^xc,spin_ij = +δ_ij·(E_xc − Ω/npt·Σ_r Σ_s v_xc^s(r)·ρ_s(r))/Ω``——**纯对角**（非对角精确 0）；
    ``Σ_s v_s ρ_s`` 用离散测度 ``Ω/npt`` 求和后只除一次 ``Ω``。
    """
    cupy = _import_cupy()
    potential = _channel_density_device(cupy, vxc_spin, "vxc_spin")
    density = _channel_density_device(cupy, rho_spin, "rho_spin")
    points = int(npt)
    if points <= 0:
        raise ValueError(f"npt must be positive, got {npt}")
    if potential.shape != density.shape:
        raise ValueError(
            f"vxc_spin {tuple(potential.shape)} and rho_spin {tuple(density.shape)} differ"
        )
    energy = float(xc_energy)
    cell_volume = float(volume)
    if not np.isfinite(energy):
        raise ValueError("xc_energy and rho_vxc_integral must be finite")
    if not np.isfinite(cell_volume) or cell_volume <= 0.0:
        raise ValueError(f"volume must be positive and finite, got {volume}")
    integral = cell_volume / float(points) * float(cupy.asnumpy(cupy.sum(potential * density)))
    if not np.isfinite(integral):
        raise ValueError("xc_energy and rho_vxc_integral must be finite")
    return cupy.asnumpy(cupy.eye(3) * (energy - integral) / cell_volume)


def calc_gga_flux(
    flux_cart: cp.ndarray | np.ndarray,
    gradient_cart: cp.ndarray | np.ndarray,
    npt: int,
) -> np.ndarray:
    """③″ GGA 通量项（device；同 ``calc_stress_gga_flux``）：``σ_ij = −(1/npt)Σ_r A_i·(∂_jρ)``。

    逐点张量收缩（``flux.T @ gradient``，套 ``_strain_flux`` 的 device matmul 范式）；**无新谱
    算子、无 FFT**。``∇ρ = 0``（均匀气）时逐位输出 0；对角项不在此核。
    """
    cupy = _import_cupy()
    flux = _cartesian_field_device(cupy, flux_cart, "flux_cart")
    gradient = _cartesian_field_device(cupy, gradient_cart, "gradient_cart")
    points = int(npt)
    if points <= 0:
        raise ValueError(f"npt must be positive, got {npt}")
    if flux.shape != gradient.shape:
        raise ValueError(
            f"flux {tuple(flux.shape)} and gradient {tuple(gradient.shape)} shapes differ"
        )
    return cupy.asnumpy(-(flux.T @ gradient) / float(points))


def calc_flux_spin(
    flux_spin: cp.ndarray | np.ndarray,
    gradient_spin: cp.ndarray | np.ndarray,
    npt: int,
) -> np.ndarray:
    """③‴ 自旋 GGA 交叉通道通量项（device；同 ``calc_stress_flux_spin``）。

    ``σ^flux,spin_ij = −(1/npt)Σ_r Σ_s A_{s,i}·(∂_jρ_s)``；``nspin = 1``（``(npt, 1, 3)``）时
    逐位退化回 :func:`calc_gga_flux`（ζ=0 退化锚点）。
    """
    cupy = _import_cupy()
    flux = _cartesian_field_device(cupy, flux_spin, "flux_spin", channels=True)
    gradient = _cartesian_field_device(cupy, gradient_spin, "gradient_spin", channels=True)
    points = int(npt)
    if points <= 0:
        raise ValueError(f"npt must be positive, got {npt}")
    if flux.shape != gradient.shape:
        raise ValueError(
            f"flux {tuple(flux.shape)} and gradient {tuple(gradient.shape)} shapes differ"
        )
    return cupy.asnumpy(-cupy.einsum("nsa,nsb->ab", flux, gradient) / float(points))
