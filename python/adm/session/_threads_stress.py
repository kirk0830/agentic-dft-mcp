"""``ThreadsSession`` 的应力面原语（mixin，不持状态）：七个应力分项 + 自旋 / GGA 的 XC 三项。

为什么单文件：``_threads.py`` 已贴 ADR-0028 §1 的 500 代码行硬门，故应力面原语放在同一
mixin 包内（与 ``_mpi/hotops.py``、``_gpu/stress.py`` 的 mixin 拆分同形），
``ThreadsSession`` 只多重继承一次，公开方法面（``dir()``）与签名不变。

七个应力分项（T3c-4b；逐 k 两项 + 全局五项，k 权重/求和留调用方）与 18f 三条自旋/GGA 项
同属 threads 应力原语面；``_threads.py`` 仍持 ``_require_stress`` 前置守卫（本 mixin 声明依赖）。

三个方法都**只搬参**：``channel_major`` 把 ``(npt, 2)`` / ``(npt, 3)`` / ``(npt, 2, 3)`` 的
C-order 场转成 C++ 借用的行主序（``[up, down]`` / ``[x, y, z]`` / ``[up_xyz, down_xyz]``），
数值全在 ``context_stress_*``（公式零改，契约见 ``include/adm/scf/stress.h:152-262``）。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ._stress import channel_major as _channel_major

if TYPE_CHECKING:
    import numpy as np
    from collections.abc import Sequence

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

    def stress_kinetic(
        self, ik: int, occupation: NDArray[np.float64]
    ) -> tuple[object, NDArray[np.float64]]:
        """① 动能单 k 项；返回 (status, stress_6[6] Hartree/Bohr³)。``occupation`` = f_nk（未乘 k 权重）。"""
        self._require_stress("stress_kinetic")
        return self._open_context().stress_kinetic(ik, occupation)

    def stress_nonlocal(
        self,
        ik: int,
        occupation: NDArray[np.float64],
        angular_by_species: Sequence[NDArray[np.int32]],
        kb_overlap: NDArray[np.complex128],
        kappa: int = 0,
    ) -> tuple[object, NDArray[np.float64]]:
        """⑤ KB 非局域单 k 项（物种 ``kappa``）；``kb_overlap`` = becp_κ ``(nb_occ, rank_κ)``。

        径向表取 pwproj F 组（须 ``allocate_pwproj``）；``angular_by_species`` 单元素 = 该物种
        投影子角动量，**行序唯一来源是 mapping 通道序**（``init_pwproj_tables`` 从
        ``AtomicRadialFlattenedMapping`` 显式下行并驻留的 F 组通道表：l 升序 → 每 l 的 nrdl
        个 irdl；绑定层按 F 组通道表校验，长度或行序不符 ``ValueError``）。
        """
        self._require_stress("stress_nonlocal", needs_pwproj=True)
        return self._open_context().stress_nonlocal(
            ik, occupation, angular_by_species, kb_overlap, int(kappa)
        )

    def stress_hartree(self, hartree_energy: float) -> tuple[object, NDArray[np.float64]]:
        """② Hartree 全局项（``hartree_energy`` = E_H，Hartree）；返回 (status, stress_6[6])。"""
        self._require_stress("stress_hartree")
        return self._open_context().stress_hartree(hartree_energy)

    def stress_xc(self, exchange_correlation_energy: float) -> tuple[object, NDArray[np.float64]]:
        """③ XC(LDA) 全局项（``exchange_correlation_energy`` = E_xc）；返回 (status, stress_6[6])。"""
        self._require_stress("stress_xc")
        return self._open_context().stress_xc(exchange_correlation_energy)

    def stress_local(
        self, local_energy: float, kappa: int = 0
    ) -> tuple[object, NDArray[np.float64]]:
        """④ 局域赝势全局项（物种 ``kappa``，``local_energy`` = **E_loc,κ**）；返回 (status, 6)。

        径向网格取 pwproj F 组（须 ``allocate_pwproj``；25d-3b）。
        """
        self._require_stress("stress_local", needs_pwproj=True)
        return self._open_context().stress_local(local_energy, int(kappa))

    def stress_nlcc(
        self, nlcc_energy: float, kappa: int = 0
    ) -> tuple[object, NDArray[np.float64]]:
        """⑦ NLCC 芯密度全局项（实验性，物种 ``kappa``，``nlcc_energy`` = E_cc,κ）；返回 (status, 6)。

        径向网格取 pwproj F 组（须 ``allocate_pwproj``；25d-3b）。
        """
        self._require_stress("stress_nlcc", needs_pwproj=True)
        return self._open_context().stress_nlcc(nlcc_energy, int(kappa))

    def stress_ewald(
        self,
        ewald_reciprocal_energy: float,
        total_charge: float,
        g_count: int,
        pair_count: int,
    ) -> tuple[object, NDArray[np.float64]]:
        """⑥ Ewald 全局项；``g_count``/``pair_count`` 是本 rank 表实际填充条目数。"""
        self._require_stress("stress_ewald")
        return self._open_context().stress_ewald(
            ewald_reciprocal_energy, total_charge, g_count, pair_count
        )
