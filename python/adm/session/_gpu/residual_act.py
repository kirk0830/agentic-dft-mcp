"""GPU 轨 dr2 能量型密度残差（ADR-0083 D9）：Δρ → 正 FFT → ``calc_vhartree`` device 镜像 → 标量。

公式核是 scf 层共享纯函数 :func:`adm.scf.residual_energy.calc_density_residual_energy` 的
device 镜像（机制 G：同一 ``½·Ω·Re⟨Δρ(G), vh_Δρ(G)⟩`` 二次型，host/device 逐式对应）。

**device 驻留（ADR-0056）**：Δρ 上一次下推（caller 给的 host 入参，显式数据面）、正 FFT 走
:func:`adm.scf.planewave_gpu.fft_grid_to_g`（cuFFT device 镜像，与 ``session.grid_to_g`` 同契约）、
``V_H(G) = 4πΔρ(G)/|G|²``（``G=0→0``）复用 :func:`_gpu.potential_act._vh_from_squared`、
E_H 二次型 ``½·Ω·Re⟨Δρ(G), vh(G)⟩`` 用 ``cupy.vdot`` 在设备上折叠——只把**标量**取回 host
（零 device→host 大往返）。``g²`` 从 setup 期已在 host 的几何表算（``layout.g_cart``，
一次性上传 ``(npt,)``），故**不**依赖 forces 组的 device ``g_cart`` 槽。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from adm.scf.planewave_gpu import fft_grid_to_g

from .potential_act import _vh_from_squared

if TYPE_CHECKING:
    from numpy.typing import NDArray

__all__ = ["calc_density_residual_energy_device"]


def calc_density_residual_energy_device(
    session: object, difference: NDArray[np.float64]
) -> float:
    """dr2 的 GPU device 支：输入已是 host ``Δρ``（C-order 全网格 float64），返回 Hartree 标量。

    复用与 host 轨同一 E_H 二次型（``½·Ω·Re⟨ρ(G), vh(G)⟩``，分子分母口径一致）；
    cuFFT 与 pocketfft 只在浮点舍入上不同，跨轨对照按 ``1e-12`` 量级容差（同 GPU FFT 契约）。
    """
    owner = getattr(session, "_impl", session)
    workspace = owner._open_workspace()
    cupy = workspace.cupy
    layout = workspace.layout
    delta = cupy.asarray(np.asarray(difference, dtype=np.float64), dtype=cupy.complex128)
    spectrum = fft_grid_to_g(delta, layout.grid_shape)
    g2 = cupy.asarray(np.einsum("ij,ij->i", layout.g_cart, layout.g_cart))
    vh = _vh_from_squared(cupy, spectrum, g2)
    return 0.5 * float(layout.volume) * float(cupy.real(cupy.vdot(spectrum, vh)))
