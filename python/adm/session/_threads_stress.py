"""``ThreadsSession`` 的 18f 应力面：自旋 / GGA 的 XC 三项（mixin，不持状态）。

为什么单文件：``_threads.py`` 已贴 ADR-0028 §1 的 500 代码行硬门，故把**新增**的三条原语
放在同一 mixin 包内（与 ``_mpi/hotops.py``、``_gpu/stress.py`` 的 mixin 拆分同形），
``ThreadsSession`` 只多重继承一次，公开方法面（``dir()``）与签名不变。

三个方法都**只搬参**：``channel_major`` 把 ``(npt, 2)`` / ``(npt, 3)`` / ``(npt, 2, 3)`` 的
C-order 场转成 C++ 借用的行主序（``[up, down]`` / ``[x, y, z]`` / ``[up_xyz, down_xyz]``），
数值全在 ``context_stress_*``（公式零改，契约见 ``include/adm/scf/stress.h:152-262``）。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ._stress import channel_major as _channel_major

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray


class ThreadsStressOps:
    """18f 应力原语：自旋 per-channel 对角 / GGA 通量 / 自旋交叉通道通量。

    运行期依赖（由 ``ThreadsSession`` 提供，mixin 只声明不复制实现）：
    ``_require_stress(name)`` 前置守卫与 ``_open_context()`` 的原生绑定对象。
    """

    if TYPE_CHECKING:  # pragma: no cover - 仅类型检查
        def _require_stress(self, name: str, *, needs_pwproj: bool = False) -> None: ...
        def _open_context(self) -> Any: ...

    def stress_xc_spin(
        self,
        exchange_correlation_energy: float,
        vxc_spin: NDArray[np.float64],
        rho_spin: NDArray[np.float64],
    ) -> tuple[object, NDArray[np.float64]]:
        """③′ 自旋 XC per-channel 对角项；``vxc_spin``/``rho_spin`` 形如 ``(npt, 2)``。"""
        self._require_stress("stress_xc_spin")
        return self._open_context().stress_xc_spin(
            float(exchange_correlation_energy),
            _channel_major(vxc_spin, 2, "vxc_spin"),
            _channel_major(rho_spin, 2, "rho_spin"),
        )

    def stress_gga_flux(
        self, flux_cart: NDArray[np.float64], gradient_cart: NDArray[np.float64]
    ) -> tuple[object, NDArray[np.float64]]:
        """③″ GGA 通量项；``flux_cart``/``gradient_cart`` 形如 ``(npt, 3)``。"""
        self._require_stress("stress_gga_flux")
        return self._open_context().stress_gga_flux(
            _channel_major(flux_cart, 3, "flux_cart"),
            _channel_major(gradient_cart, 3, "gradient_cart"),
        )

    def stress_flux_spin(
        self, flux_spin: NDArray[np.float64], gradient_spin: NDArray[np.float64]
    ) -> tuple[object, NDArray[np.float64]]:
        """③‴ 自旋 GGA 交叉通道通量项；``flux_spin``/``gradient_spin`` 形如 ``(npt, 2, 3)``。"""
        self._require_stress("stress_flux_spin")
        return self._open_context().stress_flux_spin(
            _channel_major(flux_spin, 6, "flux_spin"),
            _channel_major(gradient_spin, 6, "gradient_spin"),
        )
