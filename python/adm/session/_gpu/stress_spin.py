"""``GpuSession`` 的自旋 / GGA 应力原语段（25e-2e；mixin，同 ``_threads_stress.py`` 拆分先例）。

三项 18f 原语（``stress_xc_spin`` / ``stress_gga_flux`` / ``stress_flux_spin``）**本体在 device
上算**（:mod:`adm.scf.stress_spin_gpu` 的 ``calc_xc_spin`` / ``calc_gga_flux`` /
``calc_flux_spin``，逐式同构冻结参考 :mod:`adm.scf.stress_xc_spin`；冻结参考保留作交叉验证，
禁删）。**原语保留场入参签名**（216 点直连 golden 前提，25e-2e-i 取证 Q4）：host numpy 显式
上传，驻留 device 视图（session 层经 :class:`adm.session._gpu.stress_staging.GpuStressDevice`
的 ``fill_spin_xc`` 供 forces 组驻留槽 ``vxc_spin``/``rho_spin_grid``/``flux_spin``/
``gradient_spin``）**零拷贝消费**——路线 (a) host 产场 + staging 上传 + device 收缩。

拆分理由：``_gpu/stress.py`` 贴 ADR-0028 §1 的 500 代码行硬门（同 ``_threads_stress.py`` 把
18f 新增三条原语独立成 mixin）；``GpuSession`` 多重继承本类，公开方法面与签名不变。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from adm.scf import stress_spin_gpu
from adm.scf.stress_analytic import voigt

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from .workspace import GpuWorkspace


def _field_device(workspace: GpuWorkspace, values, name: str):
    """场入参 → device float64 数组：cupy 输入零搬运（驻留槽设备视图），host 输入显式上传。"""
    cupy = workspace.cupy
    if isinstance(values, cupy.ndarray):
        return values
    array = np.ascontiguousarray(np.asarray(values, dtype=np.float64))
    if array.ndim == 0:
        raise ValueError(f"{name} 不能是标量（须为 per-channel 场）")
    return cupy.asarray(array)


def _spin_pair(workspace: GpuWorkspace, values, name: str):
    """``(npt, 2)`` 每通道场（device；驻留视图零拷贝，host 输入上传）。"""
    array = _field_device(workspace, values, name)
    if array.ndim != 2 or int(array.shape[1]) != 2:
        raise ValueError(f"{name} 的形状必须是 (npt, 2)，实际 {tuple(array.shape)}")
    return array


def _cartesian_3(workspace: GpuWorkspace, values, name: str):
    """``(npt, 3)`` 三分量场（device；驻留视图零拷贝，host 输入上传）。"""
    array = _field_device(workspace, values, name)
    if array.ndim != 2 or int(array.shape[1]) != 3:
        raise ValueError(f"{name} 的形状必须是 (npt, 3)，实际 {tuple(array.shape)}")
    return array


def _spin_cartesian(workspace: GpuWorkspace, values, name: str):
    """``(npt, 2, 3)`` 每通道三分量场（device；驻留视图零拷贝，host 输入上传）。"""
    array = _field_device(workspace, values, name)
    if array.ndim != 3 or tuple(array.shape[1:]) != (2, 3):
        raise ValueError(f"{name} 的形状必须是 (npt, 2, 3)，实际 {tuple(array.shape)}")
    return array


class SpinStressOps:
    """自旋 / GGA 应力原语 mixin（**不持状态、不加公式**；依赖由 ``GpuSession`` 提供）。"""

    if TYPE_CHECKING:  # 运行期由 GpuSession 提供（mixin 只声明依赖，不复制实现）
        def _stress_context(self) -> tuple[GpuWorkspace, object]: ...

        def _stress_ok(self) -> object: ...

        @property
        def volume(self) -> float: ...

    def stress_xc_spin(
        self,
        exchange_correlation_energy: float,
        vxc_spin: NDArray[np.float64],
        rho_spin: NDArray[np.float64],
    ) -> tuple[object, NDArray[np.float64]]:
        """③′ 自旋 XC per-channel 对角项；``vxc_spin``/``rho_spin`` 形如 ``(npt, 2)``。

        场入参保留原签名：host numpy（216 点直连 golden 前提）显式上传，驻留 device 视图
        （session 层经 ``GpuStressDevice`` 供槽）零拷贝消费；``npt`` 取场的点数（与 threads 同一
        离散测度定义）。数值走 device 核 :func:`adm.scf.stress_spin_gpu.calc_xc_spin`
        （逐式同构冻结参考核；纯对角语义保持）。
        """
        workspace, _staging = self._stress_context()
        potential = _spin_pair(workspace, vxc_spin, "vxc_spin")
        density = _spin_pair(workspace, rho_spin, "rho_spin")
        if potential.shape != density.shape:
            raise ValueError(
                f"vxc_spin {tuple(potential.shape)} 与 rho_spin {tuple(density.shape)} 形状不符"
            )
        matrix = stress_spin_gpu.calc_xc_spin(
            float(exchange_correlation_energy), potential, density, float(self.volume),
            int(potential.shape[0]),
        )
        return self._stress_ok(), voigt(matrix)

    def stress_gga_flux(
        self, flux_cart: NDArray[np.float64], gradient_cart: NDArray[np.float64]
    ) -> tuple[object, NDArray[np.float64]]:
        """③″ GGA 通量项；``flux_cart``/``gradient_cart`` 形如 ``(npt, 3)``（device 核）。

        场入参同 :meth:`stress_xc_spin`（host 上传 / 驻留 device 视图零拷贝）；数值走
        :func:`adm.scf.stress_spin_gpu.calc_gga_flux`（均匀气零通量语义保持）。
        """
        workspace, _staging = self._stress_context()
        flux = _cartesian_3(workspace, flux_cart, "flux_cart")
        gradient = _cartesian_3(workspace, gradient_cart, "gradient_cart")
        matrix = stress_spin_gpu.calc_gga_flux(flux, gradient, int(flux.shape[0]))
        return self._stress_ok(), voigt(matrix)

    def stress_flux_spin(
        self, flux_spin: NDArray[np.float64], gradient_spin: NDArray[np.float64]
    ) -> tuple[object, NDArray[np.float64]]:
        """③‴ 自旋 GGA 交叉通道通量项；``flux_spin``/``gradient_spin`` 形如 ``(npt, 2, 3)``。

        场入参同 :meth:`stress_xc_spin`；数值走 :func:`adm.scf.stress_spin_gpu.calc_flux_spin`。
        """
        workspace, _staging = self._stress_context()
        flux = _spin_cartesian(workspace, flux_spin, "flux_spin")
        gradient = _spin_cartesian(workspace, gradient_spin, "gradient_spin")
        if flux.shape != gradient.shape:
            raise ValueError(
                f"flux_spin {tuple(flux.shape)} 与 gradient_spin {tuple(gradient.shape)} 形状不符"
            )
        matrix = stress_spin_gpu.calc_flux_spin(flux, gradient, int(flux.shape[0]))
        return self._stress_ok(), voigt(matrix)
