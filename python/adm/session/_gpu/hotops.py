"""``GpuSession`` 的 9 个热点核原语（ADR-0030 增补 A1 契约 1「同形原语面」）。

本模块是 mixin：**不持状态、不加数值**，只把既有 cupy 原语（``davidson_gpu`` /
``rayleigh_ritz_gpu`` / ``hamiltonian_gpu`` / ``planewave_gpu`` / ``forces_gpu``）包装成
threads 轨同名的 ik/句柄式原语，并把结果写回驻留 device 槽。cupy 原语的物理公式一行不改
（F-SEAM）；会话内唯一的数值组合是两段没有 C++/cupy 对应 entry 的胶水（``rho_from_wfc`` 的
``Σ f|ψ|²`` 与 ``potential_grid`` 的 ``V(G) = (vh + fft(vxc)) + vloc``），逐行对照冻结实现并在
方法 docstring 注明锚点。``forces``（25e-2c）消费驻留 device 场（``kb_p``/形状因子/密度）与
F 组径向槽，在 device 上跑 :mod:`adm.scf.forces_gpu` 的导数类新核（局域/NLCC form factor 力、
KB ``(G+k)`` 梯度收缩）；冻结的 numpy 参考 :func:`adm.scf.forces.calc_forces` 保留作交叉验证
与 Ewald 力项（几何小表）。

入口守卫统一走 :meth:`adm.session._gpu.session.GpuSession._open_workspace`（返回
:class:`adm.session._gpu.workspace.GpuWorkspace`）；需要 cupy 构造/搬运函数的调用点从
``workspace.cupy`` 取句柄——两个语义不混用。
"""

from __future__ import annotations

import math
import warnings
from typing import TYPE_CHECKING

import numpy as np

from adm.scf import forces_gpu
from adm.scf.davidson import DEFAULT_RESIDUAL_TOLERANCE
from adm.scf.davidson_gpu import davidson as davidson_gpu
from adm.scf.ewald import _select_alpha
from adm.scf.forces import calc_force_ewald
from adm.scf.hamiltonian_gpu import hpsi as hpsi_gpu
from adm.scf.planewave_gpu import fft_g_to_grid, fft_grid_to_g
from adm.scf.rayleigh_ritz_gpu import rayleigh_ritz as rayleigh_ritz_gpu

from .._box_hpsi import validate_strategy
from .._guard import require_pwproj_a_route, require_pwproj_ready
from .._pwproj import session_mapping
from .box_hpsi import gpu_box_hpsi, make_box_hpsi_device
from .pwproj import species_channel_layout

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from numpy.typing import NDArray

    from .layout import GpuLayout
    from .workspace import GpuWorkspace

#: 逐带密度累加的 band 分块（``rho_from_wfc`` 一次只物化 ``chunk × npt``，控制显存峰值）。
RHO_BAND_CHUNK = 8


class HotOps:
    """9 个热点核原语 mixin（成功路径与 threads 轨同一物理，差别只在执行体）。"""

    if TYPE_CHECKING:  # 运行期由 GpuSession 提供（mixin 只声明依赖，不复制实现）
        _layout: GpuLayout | None
        _workspace: GpuWorkspace | None

        def _open_workspace(self) -> GpuWorkspace: ...
        def _check_ik(self, ik: int, what: str) -> int: ...
        def _check_points(self, size: int, what: str) -> None: ...
        def _operator(self, ik: int): ...
        def _refresh(self, name: str, index: int | None = None) -> None: ...
        def _status(self, enum_name: str, member: str) -> object: ...
        def accept_wfc(self, ik: int) -> None: ...
        def wfc(self, ik: int) -> NDArray[np.complex128]: ...
        def g_shifted(self, ik: int) -> NDArray[np.float64]: ...
        def rho_grid(self) -> NDArray[np.float64]: ...
        def vxc_grid(self) -> NDArray[np.float64]: ...
        def positions(self) -> NDArray[np.float64]: ...
        def charges(self) -> NDArray[np.float64]: ...
        def vloc_form_factor(self, kappa: int) -> NDArray[np.complex128]: ...
        def core_form_factor(self, kappa: int) -> NDArray[np.complex128]: ...

    def eigensolve(
        self,
        ik: int,
        nband: int,
        energy_tolerance: float,
        max_iterations: int,
        expansion_factor: int,
        max_subspace: int,
        *,
        hpsi_ready: bool = False,
        residual_tolerance: float = DEFAULT_RESIDUAL_TOLERANCE,
        strategy: str = "canonical",
        kb_strategy: str = "box_uniform",
    ) -> tuple[object, NDArray[np.bool_], int, NDArray[np.float64]]:
        """一次 block Davidson；返回 (status, converged[nband], niter, residual_norms[nband])。

        ``status`` 由内核逐带双门收敛位如实映射（全带收敛 ⇒ ``OK``，否则 ``NOT_CONVERGED``）；
        **两者都在内部已 accept**（末轮 Ritz 矢量有效）。``residual_tolerance`` = 逐带真残差范数
        阈值（Hartree，ADR-0083 D1/D10）。

        ``psi_init`` = 驻留 ``wfc(ik)``（front），Ritz 矢量写 ``wfc_back(ik)``；与 threads 轨同一
        ping-pong 语义。内核护栏失败（残差线性相关，``davidson_gpu`` 的 ``ValueError``）映射成
        ``DavidsonStatus.RANK_DEFICIENT`` 并**显式告警**（不静默把失败当成功）。

        ``hpsi_ready=True``（可选提示，缺省 False ＝本函数自己算首轮 ``Hψ``）：调用方声明驻留
        ``hpsi_apply(ik)`` 已是当前 ``wfc(ik)`` front 的 ``Hψ``（同一次默认算符作用的结果）⇒
        首轮直接消费它、省一次重复 ``Hψ``（值逐位同）。算符表达式**非默认**时不复用（表达式参考
        路的 ``hpsi`` 与这里的默认 ``_operator`` 不同值 ⇒ 诚实地重算，不混用）。

        ``strategy="box"`` 用与 ``hpsi(strategy="box")`` 同一 ``make_box_hpsi_device`` 闭包跑
        ``davidson_gpu``（Γ-only、``use_nlcc=False``）；box 下忽略 ``hpsi_ready``（保守重算首轮
        ``Hψ``，不与 canonical 驻留 ``hpsi_apply`` 混用），其余 Davidson 参数与状态映射不变。
        """
        workspace = self._open_workspace()
        cupy = workspace.cupy
        resolved = validate_strategy(strategy, kb_strategy, default_strategy="canonical")
        box_apply = make_box_hpsi_device(self, int(ik), kb_strategy) if resolved == "box" else None
        key = self._check_ik(ik, "eigensolve")
        band = int(nband)
        if band != workspace.nband:
            raise ValueError(f"eigensolve 的 nband 必须等于 allocate_eigensolve 的 {workspace.nband}")
        factor = int(expansion_factor)
        if factor != workspace.expansion_factor:
            raise ValueError(
                "eigensolve 的 expansion_factor 必须等于 allocate_eigensolve 的 "
                f"{workspace.expansion_factor}"
            )
        if not float(energy_tolerance) > 0.0:
            raise ValueError("energy_tolerance 必须为正（Hartree）")
        iterations = int(max_iterations)
        if iterations < 1:
            raise ValueError("max_iterations 至少为 1")
        guard = factor * band
        if int(max_subspace) <= guard:
            raise ValueError(
                f"nbase_x {guard} >= max_subspace {int(max_subspace)}: "
                "the Davidson subspace would exceed the full plane-wave space"
            )
        if resolved == "box":
            options = {}
            apply_h = box_apply
        else:
            if hpsi_ready and not self._expression.is_default:
                hpsi_ready = False  # 表达式非默认 ⇒ 不复用（表达式路的 hpsi ≠ 默认 _operator）
            options = (
                {"hpsi_init": workspace.array("hpsi_apply", key)} if hpsi_ready else {}
            )  # 只在复用命中时传（缺省不传 ⇒ 其它调用方/展示驱动逐字不变）
            apply_h = self._operator(key)
        try:
            evals, psi_ritz, hpsi_ritz, niter, converged, residual_norms = davidson_gpu(
                apply_h,
                workspace.array("wfc", key),
                band,
                workspace.array("kinetic", key),
                energy_tolerance=float(energy_tolerance),
                residual_tolerance=float(residual_tolerance),
                max_iterations=iterations,
                expansion_factor=factor,
                max_subspace=int(max_subspace),
                **options,
            )
        except ValueError as error:
            warnings.warn(
                f"GPU Davidson 秩亏护栏触发（映射为 DavidsonStatus.RANK_DEFICIENT）：{error}",
                RuntimeWarning,
                stacklevel=2,
            )
            return (
                self._status("DavidsonStatus", "RANK_DEFICIENT"),
                np.zeros(band, dtype=bool),
                0,
                np.zeros(band, dtype=np.float64),
            )
        workspace.array("wfc_back", key)[...] = psi_ritz
        workspace.array("hpsi_rotated", key)[...] = hpsi_ritz
        workspace.array("evals", key)[...] = evals
        self._refresh("wfc_back", key)
        self._refresh("hpsi_rotated", key)
        self._refresh("evals", key)
        self.accept_wfc(key)
        converged_host = cupy.asnumpy(converged).astype(bool)
        residual_host = cupy.asnumpy(residual_norms).astype(np.float64)
        status_name = "OK" if bool(converged_host.all()) else "NOT_CONVERGED"
        return (
            self._status("DavidsonStatus", status_name),
            converged_host,
            int(niter),
            residual_host,
        )

    def hpsi(
        self,
        ik: int,
        psi: NDArray[np.complex128] | None = None,
        result: NDArray[np.complex128] | None = None,
        custom_contribution: Mapping[str, object] | None = None,
        *,
        strategy: str | None = None,
        kb_strategy: str = "box_uniform",
    ) -> None:
        """result ← H·psi（两者 (nband, ng_w(ik)) complex128 C 连续，不得别名）。

        ``psi=None`` ⇒ 驻留 ``wfc(ik)``（front）；``result=None`` ⇒ 驻留 ``hpsi_apply(ik)``
        （与 threads/MPI 轨同一 None 哨兵语义）。显式 ``result`` 时**只**写调用方数组（threads
        轨同一行为：``hpsi_apply`` 不动）。**语义 = 求值当前算符表达式**（ADR-0046 D2）：默认
        表达式整段委托 cupy ``hpsi``（逐位）；非默认表达式走 ``_expression_act`` 的 numpy
        参考组合（host 侧，与 threads/mpi 同一 free function）。``custom_contribution`` 非 None
        ⇒ 进两轮协议第二段（wave-9/20c：表达式含 ``kind="custom"`` 项时 agent 客户端提交贡献）。
        """
        workspace = self._open_workspace()
        cupy = workspace.cupy
        resolved = validate_strategy(strategy, kb_strategy, default_strategy="canonical")
        if resolved == "box":
            if custom_contribution is not None or not self._expression.is_default:
                raise ValueError("strategy='box' 与自定义表达式 / custom_contribution 二选一")
            gpu_box_hpsi(self, int(ik), psi, result, kb_strategy)
            return
        if strategy == "canonical" and custom_contribution is not None:
            raise ValueError("strategy='canonical' 与 custom_contribution 二选一")
        key = self._check_ik(ik, "hpsi")
        if strategy is None and (custom_contribution is not None or not self._expression.is_default):
            self._expression_act(key, psi, result, custom_contribution)
            return
        coefficients = (
            workspace.array("wfc", key)
            if psi is None
            else cupy.asarray(psi, dtype=cupy.complex128)
        )
        applied = self._operator(key)(coefficients)
        if result is None:
            workspace.array("hpsi_apply", key)[...] = applied
            self._refresh("hpsi_apply", key)
            return
        np.copyto(np.asarray(result), cupy.asnumpy(applied))

    def rayleigh_ritz(
        self, ik: int, nband: int
    ) -> tuple[object, NDArray[np.float64], NDArray[np.float64], NDArray[np.complex128]]:
        """一次子空间 RR（hpsi 须先填好 ``hpsi_apply(ik)``）；不自动 accept。

        Ritz 矢量写 ``wfc_back(ik)``、旋转后的 ``Hψ`` 写 ``hpsi_rotated(ik)``（threads 轨同一
        槽位）；``evals_all`` 与 ``evals`` 同为 ``nband``（serial 的 ``nstart == nband``）。
        ``evals`` 只做**一次** device→host 传输，两返回值由该 host 副本复制（同值契约不变；
        ADR-0080 A3 去重）。
        """
        workspace = self._open_workspace()
        cupy = workspace.cupy
        key = self._check_ik(ik, "rayleigh_ritz")
        band = int(nband)
        if band != workspace.nband:
            raise ValueError(
                f"rayleigh_ritz 的 nband 必须等于 allocate_eigensolve 的 {workspace.nband}"
            )
        evals, psi_rotated, hpsi_rotated, vcc = rayleigh_ritz_gpu(
            workspace.array("wfc", key), workspace.array("hpsi_apply", key), band
        )
        workspace.array("wfc_back", key)[...] = psi_rotated
        workspace.array("hpsi_rotated", key)[...] = hpsi_rotated
        self._refresh("wfc_back", key)
        self._refresh("hpsi_rotated", key)
        evals_host = cupy.asnumpy(evals)
        return (
            self._status("RayleighRitzStatus", "OK"),
            evals_host,
            evals_host.copy(),
            cupy.asnumpy(vcc),
        )

    def accept_wfc(self, ik: int) -> None:
        """把 wfc_back(ik) 提升为 front（换 device 指针）；之后 wfc(ik) 快照须重取。"""
        workspace = self._open_workspace()
        key = self._check_ik(ik, "accept_wfc")
        workspace.swap("wfc", "wfc_back", key)
        self._refresh("wfc", key)
        self._refresh("wfc_back", key)

    def rho_from_wfc(
        self,
        ik: int,
        wfc_borrowed: NDArray[np.complex128] | None = None,
        occupation: NDArray[np.float64] | None = None,
    ) -> None:
        """单 k 价密度覆盖写 ``rho_grid()``；``wfc_borrowed=None`` ⇒ 驻留 ``wfc(ik)[:nb_occ]``。

        数值 = ``adm.scf.density.calc_rho_from_wfc`` 的逐行镜像
        （``ψ(r) = fft_g_to_grid(ψ_G)/√Ω``、``ρ = Σ_i f_i|ψ_i|²``），FFT 走冻结的 cuFFT 原语；
        逐带按 :data:`RHO_BAND_CHUNK` 分块累加（显存峰值 ``chunk×npt``，8 GB 预算约束）。
        """
        workspace = self._open_workspace()
        cupy = workspace.cupy
        key = self._check_ik(ik, "rho_from_wfc")
        if occupation is None:
            raise TypeError("rho_from_wfc 需要 occupation（None 只放宽 wfc_borrowed 操作数）")
        weights = cupy.asarray(np.asarray(occupation, dtype=np.float64).reshape(-1))
        bands = int(weights.size)
        if bands < 1:
            raise ValueError("occupation 不能为空")
        if wfc_borrowed is None:
            coefficients = workspace.array("wfc", key)[:bands]
        else:
            coefficients = cupy.asarray(wfc_borrowed, dtype=cupy.complex128)
        layout = self._layout
        ng = layout.ng(key)
        if coefficients.shape != (bands, ng):
            raise ValueError(
                f"wfc_borrowed shape {coefficients.shape} != (nb, ng) = ({bands}, {ng})"
            )
        sphere = workspace.array("sphere_index", key)
        scale = cupy.sqrt(float(layout.volume))
        total = cupy.zeros(layout.npt, dtype=cupy.float64)
        for start in range(0, bands, RHO_BAND_CHUNK):
            stop = min(start + RHO_BAND_CHUNK, bands)
            block = cupy.zeros((stop - start, layout.npt), dtype=cupy.complex128)
            block[:, sphere] = coefficients[start:stop]
            psi_grid = fft_g_to_grid(block, layout.grid_shape) / scale
            total += cupy.sum(weights[start:stop, None] * cupy.abs(psi_grid) ** 2, axis=0)
        workspace.array("rho_grid")[...] = total
        self._refresh("rho_grid")

    def potential_grid(self) -> None:
        """三势 assembly：``V(G) = (vh_g + fft(vxc_grid)) + vloc_g`` → ``V(r)``（全驻留，无参数）。

        逐行镜像 ``src/scf/potential.cpp::calc_potential_grid`` 的 ①-④（含左结合求和序）与
        ``driver._potential._assemble_potential`` 的同一表达式：``vxc_grid`` 实→复 → 正 FFT →
        ``(vh + vxc) + vloc`` → 逆 FFT。驻留 ``potential_g``（V(G)，hpsi 的操作数）与
        ``potential_grid_field``（V(r)，访问器/诊断）都由这两步给出。
        """
        workspace = self._open_workspace()
        workspace.require("potential")
        layout = self._layout
        vxc_complex = workspace.array("vxc_complex")
        vxc_complex[...] = workspace.array("vxc_grid")
        vxc_g = workspace.array("vxc_g")
        vxc_g[...] = fft_grid_to_g(vxc_complex, layout.grid_shape)
        vxc_g[...] = (workspace.array("vh_g") + vxc_g) + workspace.array("vloc_g")
        workspace.array("potential_g")[...] = vxc_g
        workspace.array("potential_grid_field")[...] = fft_g_to_grid(vxc_g, layout.grid_shape)
        self._refresh("potential_grid_field")
        self._refresh("vxc_complex")
        self._refresh("vxc_g")

    def grid_to_g(
        self,
        field_grid: NDArray[np.complex128] | None = None,
        field_g: NDArray[np.complex128] | None = None,
    ) -> None:
        """density 布局实空间 → 倒空间（缺省 ``rho_complex()`` → ``rho_g()``）。"""
        workspace = self._open_workspace()
        cupy = workspace.cupy
        if field_grid is None:
            workspace.require("rho")
            grid = workspace.array("rho_complex")
        else:
            grid = cupy.asarray(field_grid, dtype=cupy.complex128).reshape(-1)
            self._check_points(grid.size, "field_grid")
        transformed = fft_grid_to_g(grid, self._layout.grid_shape)
        if field_g is None:
            workspace.array("rho_g")[...] = transformed
            self._refresh("rho_g")
            return
        np.copyto(np.asarray(field_g), cupy.asnumpy(transformed))

    def g_to_grid(
        self,
        field_g: NDArray[np.complex128] | None = None,
        field_grid: NDArray[np.complex128] | None = None,
    ) -> None:
        """density 布局倒空间 → 实空间（缺省 ``rho_g()`` → ``rho_complex()``）。"""
        workspace = self._open_workspace()
        cupy = workspace.cupy
        if field_g is None:
            spectral = workspace.array("rho_g")
        else:
            spectral = cupy.asarray(field_g, dtype=cupy.complex128).reshape(-1)
            self._check_points(spectral.size, "field_g")
        transformed = fft_g_to_grid(spectral, self._layout.grid_shape)
        if field_grid is None:
            workspace.require("rho")
            workspace.array("rho_complex")[...] = transformed
            self._refresh("rho_complex")
            return
        np.copyto(np.asarray(field_grid), cupy.asnumpy(transformed))

    def forces(
        self,
        species_index: NDArray[np.int32],
        angular_by_species: Sequence[NDArray[np.int32]],
        presence: NDArray[np.uint8],
        occupations_by_k: Sequence[NDArray[np.float64]],
        kweights: NDArray[np.float64],
        alpha: float,
    ) -> tuple[object, NDArray[np.float64]]:
        """总 Hellmann-Feynman 力；返回 (status, force_result[natom, 3] Hartree/Bohr)。

        25e-2c 起**全程 device 链**（ADR-0052 A3.5；路线 (b) 消费驻留 P + F 组径向槽 + 驻留
        形状因子/密度，零 host G 规模重算）：

        - 局域/NLCC form-factor 力：``density_g``/``vxc_g`` 用 cuFFT 就地填 device 槽（G3，复用
          :func:`adm.scf.planewave_gpu.fft_grid_to_g`），乘驻留 ``vloc_form_factor``/``core_form_factor``
          走 :func:`adm.scf.forces_gpu.calc_form_factor_force`（G2）；
        - KB 非局域力：消费驻留 ``kb_p(ik)`` 的物种列块（KB 列序）+ 逐物种耦合块 ``kb_c_block`` +
          ``g_shifted``/``wfc``，``(G+k)`` 梯度收缩走
          :func:`adm.scf.forces_gpu.calc_nonlocal_force_at_k`（G1；**不重算 β̂/SBT/球谐/相位**）；
        - Ewald 项：几何小表（cell/positions/charges）委托**冻结** numpy 参考
          :func:`adm.scf.forces.calc_force_ewald`（小表豁免；不属 device 快照→host 重算面）。

        通道布局（l 升序 → m −l..+l → atom 升序 → projector）与原子聚簇序由 mapping 元数据
        （:func:`adm.session._gpu.pwproj.species_channel_layout`）给出；l≥2 消费侧拒绝
        （A3.6）。``alpha`` 按 ``_select_alpha(ΣZ, √(2·cutoff_rho_hartree))`` 自动选取（与
        ``_reference._calc_forces`` 同一规则）。``alpha <= 0``（含 MCP tool 缺省 0.0）= **自动
        哨兵**，精确镜像 C++ ``src/scf/ewald.cpp:526`` 的 ``!(splitting > 0.0)``（threads/mpi
        同语义）：直接解析为上述规则值，不另校验；只有 ``alpha > 0`` 才要求与规则值
        ``isclose``（rel_tol=1e-12），不匹配即 ``ValueError``（**不静默忽略**一个会改变 Ewald
        分裂的参数）。

        〔superseded by ADR-0030 A2，2026-12-13：旧陈述的 ``√(2·4·cutoff_rho)`` 把 NCPP 的
        4×（密度截断 = 4·波函数截断）在 caller 侧又乘了一次——``cutoff_rho_hartree`` 已是密度
        截断，下游 convention-agnostic。本轨与能量侧/线程轨同规则 ⇒ 同一 (α, g_max) 参数对。〕
        """
        workspace = self._open_workspace()
        workspace.require("setup", "eigensolve", "kb", "forces")
        require_pwproj_ready(self.pwproj_ready, "forces")
        require_pwproj_a_route(self, "forces")
        mapping = session_mapping(self)
        layout = self._layout
        cupy = workspace.cupy
        cutoff_rho = float(workspace.cutoff_rho_hartree)
        charges = np.asarray(self.charges(), dtype=np.float64)
        expected = float(_select_alpha(float(np.sum(charges)), math.sqrt(2.0 * cutoff_rho)))
        # 自动哨兵：alpha<=0（含 MCP forces tool 缺省 0.0）镜像 C++ ewald.cpp:526 的
        # !(splitting > 0.0) → 取规则值；threads/mpi 已如此，gpu 对齐后跨轨一致（A2.6）。
        # 正 alpha 仍走原 isclose 校验（rel_tol=1e-12），逐位哨兵不放松。
        if not (float(alpha) > 0.0):
            alpha = expected
        if not math.isclose(float(alpha), expected, rel_tol=1e-12, abs_tol=0.0):
            raise ValueError(
                f"alpha={alpha!r} 与 GPU 轨的 Ewald 分裂规则 {expected!r} 不符"
                "（calc_forces 按 _select_alpha(ΣZ, √(2·cutoff_rho_hartree)) 自动选取）"
            )
        index = np.asarray(species_index, dtype=np.int32).reshape(-1)
        momenta = [np.asarray(item, dtype=np.int32).reshape(-1) for item in angular_by_species]
        species_count = int(workspace.nspecies)
        if len(momenta) != species_count:
            raise ValueError(
                f"angular_by_species 的物种数 {len(momenta)} 须等于 allocate_forces 的 "
                f"{species_count}"
            )
        occupied_by_k = [np.asarray(item, dtype=np.float64).reshape(-1) for item in occupations_by_k]
        weights_by_k = np.asarray(kweights, dtype=np.float64).reshape(-1)
        if not len(occupied_by_k) == int(layout.nk) == int(weights_by_k.size):
            raise ValueError(
                f"occupations_by_k({len(occupied_by_k)}) / kweights({weights_by_k.size}) / "
                f"nk({int(layout.nk)}) 须同长"
            )
        # mapping 是通道序/原子聚簇序权威（ADR-0055 D1）：species_index 与逐投影子 l 表须对账。
        cluster = np.concatenate(
            [np.full(count, kappa, dtype=np.int32) for kappa, count in enumerate(mapping.atoms_per_type)]
        )
        if not np.array_equal(index, cluster):
            raise ValueError(
                "species_index 与 mapping 物种聚簇序不一致（kb_p 物种列块前提；禁错位读 P）"
            )
        layouts = [species_channel_layout(mapping, kappa) for kappa in range(species_count)]
        for kappa, (_atoms, _channels, levels) in enumerate(layouts):
            if not np.array_equal(momenta[kappa], levels):
                raise ValueError(
                    f"物种 {kappa} 的 angular_by_species {momenta[kappa].tolist()} != "
                    f"mapping 通道 l 表 {levels.tolist()}"
                )
        volume = float(layout.volume)
        grid_shape = layout.grid_shape
        presence_mask = np.asarray(workspace.presence, dtype=np.uint8)
        needs_vxc = bool(np.any(presence_mask))
        if needs_vxc:
            workspace.require("potential")
        positions = cupy.asnumpy(workspace.array("positions"))  # 小表 (natom, 3)
        force = np.zeros((positions.shape[0], 3), dtype=np.float64)
        # G3：驻留 rho_grid/vxc_grid 的 cuFFT 就地落 device 中间量槽（零 G 规模搬运）。
        density_g = workspace.array("density_g")
        density_g[...] = fft_grid_to_g(workspace.array("rho_grid"), grid_shape)
        if needs_vxc:
            workspace.array("vxc_g_forces")[...] = fft_grid_to_g(
                workspace.array("vxc_grid"), grid_shape
            )
        g_cart = workspace.array("g_cart")
        for kappa, (atom_count, _channels, _levels) in enumerate(layouts):
            mask = index == kappa
            subset = positions[mask]
            force[mask] += forces_gpu.calc_form_factor_force(
                subset, g_cart, density_g, workspace.array("vloc_form_factor", kappa), volume
            )
            if int(presence_mask[kappa]) != 0:
                force[mask] += forces_gpu.calc_form_factor_force(
                    subset,
                    g_cart,
                    workspace.array("vxc_g_forces"),
                    workspace.array("core_form_factor", kappa),
                    volume,
                )
        # G1/G6：KB 非局域力（逐 k × 逐物种，消费驻留 P 的物种列块 + 耦合块）。
        offsets = mapping.type_column_offsets
        for ik, occupied in enumerate(occupied_by_k):
            if occupied.size == 0:
                continue
            coefficients = workspace.array("wfc", ik)[: occupied.size]
            projectors = workspace.array("kb_p", ik)
            q_cart = workspace.array("g_shifted", ik)
            occupation = cupy.asarray(occupied)
            weight = float(weights_by_k[ik])
            for kappa, (atom_count, channels, _levels) in enumerate(layouts):
                begin, stop = int(offsets[kappa]), int(offsets[kappa + 1])
                rank = stop - begin
                coupling = workspace.array("kb_c_block", kappa).reshape(rank, rank)
                force[index == kappa] += forces_gpu.calc_nonlocal_force_at_k(
                    coefficients,
                    projectors[:, begin:stop],
                    coupling,
                    q_cart,
                    atom_count,
                    channels,
                    occupation,
                    weight,
                    volume,
                )
        force += calc_force_ewald(layout.lattice, positions, charges, cutoff_rho)
        return self._status("ForcesStatus", "OK"), force
