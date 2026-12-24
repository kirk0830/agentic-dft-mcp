"""GPU 应力驱动能力面（25e-2d）：共享驱动 ``_stress`` / ``_stress_species`` 的设备分支。

**能力判据（机制 G：能力分支统一实现，禁按 backend 名判轨）**：``GpuSession`` 暴露私有方法
``_stress_device_face()`` 返回本面对象；共享驱动用 :func:`adm.session._stress._stress_device_face`
鸭子判据取面（沿 :func:`adm.session._staging._kb_resident_context` 的 ``_kb_resident_face``
先例）。缺该面（threads/MPI：C++ 核消费 host 值）⇒ ``None``，走既有 host 段（**逐位不变**）。

本面承载两类设备侧供给（ADR-0052 A3.5 扩围裁决①②）：

- **热路径**（scope 1-5）：驱动把 ``stress_*`` 原语的 becp / 能量标量实参传 ``None`` ⇒ 设备核
  从驻留场自供（``stress_nonlocal`` 的 becp = c†P；``stress_hartree``/``stress_xc``/
  ``stress_local``/``stress_nlcc``/``stress_ewald`` 的内部重算标量），驱动不再为这些量做
  G 规模 host 计算/快照（``wfc``/``kb_p``/``rho_g``/``stress_g_cart``/``stress_vxc_g``/
  ``stress_structure_factor``）。
- **staging 期**（scope 6）：``fill_g_cart()`` 把 staging ``g_cart`` 从 forces 组驻留 device
  ``g_cart`` 槽就地拷入（零 host matmul/push）；``fill_vxc_g(rho_core_grid, front)`` 在 device 上算
  ``ρ_val + ρ_core`` 的 PZ 势并 cuFFT（:mod:`adm.scf.planewave_gpu`）写 staging ``vxc_g``
  （零 host FFT/铺回；GPU 轨 density 实/倒空间行序恒等，故免 ``scatter_rows``/``density_g_rows``）。

**未纳入本面（scope 6 未列，保留 host 逐位不变）**：``g_squared`` 与逐物种 ``S_κ`` 仍由共享
驱动在 host 算后 push（``stress_g_cart_rows`` 的 GPU 分支取 setup 枚举元数据 ``GpuLayout.g_cart``
——零 host matmul，逐位等于旧 ``triples @ reciprocal``）；设备算 ``S_κ`` 会偏离既有 GPU 逐位
断言（``test_gpu_stress_species_staging``），本卡不改测试。

**自旋/GGA per-channel 驻留场（25e-2e 路线 (a)）**：``push_spin_density`` / ``push_spin_potential``
是 SCF 装填点（``accumulate_rho`` / ``_solve_channels`` 后双通道 push），``fill_spin_xc`` 是
``_stress.spin_xc_term`` 的应力装配上传点。**wave-36/N3b（B4）**：``pbe`` 的通量/梯度改由
:meth:`GpuStressDevice.gga_flux_field` 在 **device** 上算（device 谱梯度＋device libxc/掩码/
ζ=0 对称化，:mod:`adm.scf.potential_gga_gpu`，逐式同构 host 同名核），结果直接写驻留槽并交回
槽本体 device 数组（零 H2D、零 host FFT/libxc）；``lda_pz`` 与 threads/MPI 轨的 host 产场路径
逐位不变。三原语消费**槽本体 device 数组**（零拷贝收缩；禁路线 (b) 重建场）。
"""

from __future__ import annotations

import numpy as np

from adm.scf import planewave_gpu, potential_gga_gpu, stress_gpu

from .._nlcc_guard import _require_nlcc_stress_supported

__all__ = ["GpuStressDevice"]


class GpuStressDevice:
    """GPU 应力驱动能力面（由 ``GpuSession._stress_device_face`` 交出；不持状态、不加公式）。"""

    def __init__(self, session: object) -> None:
        self._session = session

    def g_cart_rows(self) -> np.ndarray:
        """密度倒空间行序的 ``G``（host，Bohr⁻¹）：取 setup 枚举元数据 ``GpuLayout.g_cart``。

        ``GpuLayout.g_cart`` 就是 ``integer_triples @ reciprocal`` 的一次性 setup 结果
        （ADR-0053 D2 容忍的一次性下推；forces 组驻留 ``g_cart`` 槽即它的 device 副本）⇒
        与 threads/MPI 的同一算式逐位同值，且不再重做 ng×3 host matmul。
        """
        layout = self._session._require_layout()
        return np.array(layout.g_cart, dtype=np.float64, copy=True)

    def fill_g_cart(self) -> None:
        """staging ``g_cart`` 设备就地填（forces 组驻留 device ``g_cart`` 槽 → staging 槽）。

        值与 setup 元数据 ``GpuLayout.g_cart``（== 旧 ``triples @ reciprocal``）逐位同值；零
        host matmul、零 host→device 搬运。
        """
        workspace, staging = self._session._stress_context()
        source = workspace.array("g_cart")
        if tuple(source.shape) != tuple(staging.g_cart.shape):
            raise ValueError(
                f"驻留 g_cart 形状 {tuple(source.shape)} 与 staging 表 "
                f"{tuple(staging.g_cart.shape)} 不符"
            )
        staging.g_cart[...] = source

    def fill_vxc_g(self, rho_core_grid, front=None) -> None:
        """staging ``vxc_g``（NLCC 自变量）设备就地填：``ρ_val + ρ_core`` 的 PZ 势 + cuFFT。

        复用 :func:`adm.scf.stress_gpu.calc_lda_pz`（device 泛函核，无第二套公式）与
        :func:`adm.scf.planewave_gpu.fft_grid_to_g`（cuFFT）；``rho_core_grid`` 是 caller-owned
        C-order 芯密度（一次性下推）。GPU 轨 density 行序恒等 ⇒ 免 ``scatter_rows``/gather。
        ``front`` 是调用方持有的 facade/前端口（run 级守卫状态槽所在）；本 face/impl 不另存
        状态。入口先过 NLCC 应力守卫（nspin=2 / 非 ``lda_pz`` 拒，I55c）。
        """
        _require_nlcc_stress_supported(front, "fill_vxc_g")
        session = self._session
        workspace, staging = session._stress_context()
        cupy = workspace.cupy
        rho_value = workspace.array("rho_grid")
        core = cupy.asarray(np.asarray(rho_core_grid, dtype=np.float64))
        if tuple(core.shape) != tuple(rho_value.shape):
            raise ValueError(
                f"rho_core_grid 形状 {tuple(core.shape)} 与驻留 rho_grid "
                f"{tuple(rho_value.shape)} 不符（须为 C-order 全网格 npt 点）"
            )
        _, vxc_grid = stress_gpu.calc_lda_pz(rho_value + core)
        shape = (int(session.ngrid_x), int(session.ngrid_y), int(session.ngrid_z))
        spectrum = planewave_gpu.fft_grid_to_g(vxc_grid, shape)
        if tuple(spectrum.shape) != tuple(staging.vxc_g.shape):
            raise ValueError(
                f"vxc_g 频谱形状 {tuple(spectrum.shape)} 与 staging 表 "
                f"{tuple(staging.vxc_g.shape)} 不符"
            )
        staging.vxc_g[...] = spectrum

    # ---- 自旋/GGA per-channel 驻留槽（25e-2e 路线 (a)） --------------------------------
    def push_spin_density(self, rho_spin) -> None:
        """SCF 装填点：双通道价密度 ``(npt, 2)`` → 驻留 ``rho_spin_grid``（``accumulate_rho`` 后）。"""
        self._store_spin_field("rho_spin_grid", rho_spin)

    def push_spin_potential(self, vxc_spin) -> None:
        """SCF 装填点：双通道完整 ``v_xc`` ``(npt, 2)`` → 驻留 ``vxc_spin``（``_solve_channels`` 后）。"""
        self._store_spin_field("vxc_spin", vxc_spin)

    def gga_flux_field(self, rho_spin):
        """GGA（PBE）通量场与每通道梯度：**device 侧**从密度求（wave-36/N3b，B4）。

        与共享驱动层 host 路径 :func:`adm.scf.stress_xc_spin.gga_flux_field` **逐式同构**
        （同一批 σ/coupling/掩码/ζ=0 对称化 helper 的 device 对物），差别只在执行侧：谱梯度、
        σ、libxc device 求值与 coupling 全在设备（:mod:`adm.scf.potential_gga_gpu`），**无 host
        FFT、无 host libxc**；全网格 G 取驻留 ``grid_g_cart`` 槽（setup 一次下推）。

        ``rho_spin`` 是 caller 的 host ``(npt, nspin)`` 价密度（``stress_state`` 口径，一次性下推
        —— 与既有 ``fill_spin_xc`` 上传同类的显式入参，非冗余快照）。返回 ``(gradient, flux)``
        **device 数组**，形状与 host ``gga_flux_field`` 同形 ``(npt, nspin, 3)``；驻留槽由
        :meth:`fill_spin_xc` 写（设备数组就地写槽，零 H2D）。
        """
        session = self._session
        workspace = session._open_workspace()
        density = np.asarray(rho_spin, dtype=np.float64)
        if density.ndim != 2 or int(density.shape[-1]) not in (1, 2):
            raise ValueError(
                f"rho_spin 必须是 (npt, nspin ∈ {{1, 2}})，实际 {density.shape}"
            )
        grid_shape = tuple(int(axis) for axis in workspace.layout.grid_shape)
        return potential_gga_gpu.gga_flux_field(
            workspace.cupy.asarray(density), workspace.array("grid_g_cart"), grid_shape
        )

    def fill_spin_xc(self, vxc_spin, rho_spin, flux=None, gradient=None):
        """应力装配上传点：per-channel 场 → 驻留槽，返回 **驻留槽 device 数组本体**。

        ``vxc_spin``/``rho_spin`` 形如 ``(npt, 2)``（nspin=1 已做 ζ=0 两通道视图）；``flux`` /
        ``gradient`` 为 ``None``（LDA）或 ``(npt, 3)``（nspin=1 GGA）/``(npt, 2, 3)``（nspin=2 GGA）
        ——可由共享驱动层的 host ``gga_flux_field`` 算好后在此上传，或（GPU 轨 pbe，wave-36/N3b）
        由 :meth:`gga_flux_field` 在 device 上算好直接给**设备数组**（零 H2D，:meth:`_store_spin_field`
        按设备数组就地写槽）。返回值按 :func:`adm.session._stress.spin_xc_terms` 的形参序
        ``(vxc, rho, flux, gradient)`` 交回，供三原语零拷贝消费（驻留场由 session 层供，原语层
        场入参签名不变）。
        """
        potential = self._store_spin_field("vxc_spin", vxc_spin)
        density = self._store_spin_field("rho_spin_grid", rho_spin)
        if flux is None and gradient is None:
            return potential, density, None, None
        if flux is None or gradient is None:
            raise ValueError("fill_spin_xc: flux 与 gradient 须成对给（或同为 None）")
        flux_device = self._store_spin_field("flux_spin", flux)
        gradient_device = self._store_spin_field("gradient_spin", gradient)
        if flux_device.shape != gradient_device.shape:
            raise ValueError(
                f"flux_spin {tuple(flux_device.shape)} 与 gradient_spin "
                f"{tuple(gradient_device.shape)} 形状不符"
            )
        return potential, density, flux_device, gradient_device

    def _store_spin_field(self, name: str, values):
        """写 forces 组自旋/GGA 驻留槽（形状按场语义守卫；槽形随 nspin 变时重分配）。

        host numpy 输入显式上传；**cupy 设备数组**输入就地写槽（D2D，零 host 往返——
        :meth:`gga_flux_field` 的 device 产场走这条路）。
        """
        workspace = self._session._open_workspace()
        workspace.require("forces")
        npt = int(workspace.npt)
        allowed = ((npt, 2),) if name in ("rho_spin_grid", "vxc_spin") else ((npt, 3), (npt, 2, 3))
        if isinstance(values, workspace.cupy.ndarray):
            shape = tuple(int(size) for size in values.shape)
            if shape not in allowed:
                raise ValueError(
                    f"{name} 的形状必须是 "
                    + " 或 ".join(str(item) for item in allowed)
                    + f"，实际 {shape}"
                )
            target = workspace.array(name)
            if tuple(target.shape) != shape:
                workspace.reshape_field(name, shape)
                target = workspace.array(name)
            target[...] = values
            return target
        array = np.asarray(values, dtype=np.float64)
        if array.shape not in allowed:
            raise ValueError(
                f"{name} 的形状必须是 "
                + " 或 ".join(str(shape) for shape in allowed)
                + f"，实际 {array.shape}"
            )
        target = workspace.array(name)
        if tuple(target.shape) != array.shape:
            workspace.reshape_field(name, array.shape)
            target = workspace.array(name)
        target[...] = workspace.cupy.asarray(array)
        return target
