"""``MpiSession`` 的 9 个热点核原语（M3b 卡「transport-agnostic 契约面」段）。

本模块是 ``MpiSession`` 的 mixin：**不持状态、不加数值**，只把 threads 轨同名的热点原语翻成
锁步 RPC（``_open``）+ 失败路径的形状正确占位值（wire 非 OK 回复不带结果数组，见
:mod:`adm.session._mpi.session` 模块 docstring）。

:func:`_kernel_status` 负责 F9 的枚举同一性：调用侧以 ``status == 枚举.OK`` 判定成功，wire 只带
整型，故必须映射回 serial ``_core`` 的同一枚举对象。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from adm import _BUILD_HINT, _core
from adm.rpc import ops
from adm.scf.davidson import DEFAULT_RESIDUAL_TOLERANCE

from .._guard import guard_message
from .._potential_group import note_potential_grid
from .._stress import channel_major
from .transport import RpcStatusError

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from numpy.typing import NDArray

#: 热点原语的 wire 状态整型 → serial ``_core`` 枚举类型名（M3b 卡「status 经 serial _core 枚举映射」）。
_STATUS_ENUM_BY_OP = {
    ops.OP_EIGENSOLVE: "DavidsonStatus",
    ops.OP_BOX_EIGENSOLVE: "DavidsonStatus",
    ops.OP_RAYLEIGH_RITZ: "RayleighRitzStatus",
    ops.OP_FORCES: "ForcesStatus",
    # 应力七分项共用 `StressStatus`（`include/adm/scf/stress.h` 的返回码；值域 0..2）。
    ops.OP_STRESS_KINETIC: "StressStatus",
    ops.OP_STRESS_NONLOCAL: "StressStatus",
    ops.OP_STRESS_HARTREE: "StressStatus",
    ops.OP_STRESS_XC: "StressStatus",
    ops.OP_STRESS_LOCAL: "StressStatus",
    ops.OP_STRESS_NLCC: "StressStatus",
    ops.OP_STRESS_EWALD: "StressStatus",
    ops.OP_STRESS_XC_SPIN: "StressStatus",
    ops.OP_STRESS_GGA_FLUX: "StressStatus",
    ops.OP_STRESS_FLUX_SPIN: "StressStatus",
}


def _kernel_status(op: int, status: int) -> object:
    """wire 上的核状态整型 → serial ``_core`` 枚举成员（F9 许可的枚举同一性）。

    wire 只带整型，故必须映射回 threads 轨交出的同一枚举对象（否则调用方的枚举比较会变成
    「整数 vs pybind11 枚举」恒不等）。调用侧消费口径（ADR-0083 D3/D7）：``OK`` 与
    ``NOT_CONVERGED`` 都是有效核结果态（带结果字段，``converged``/残差诊断由调用方自决）；
    其余非 OK 是内核失败态（无结果字段，调用方按枚举语义处理）。
    """
    if _core is None:
        raise ImportError(f"MpiSession 的状态映射需要 C++ 扩展 adm._core。构建方式：{_BUILD_HINT}")
    enum_type = getattr(_core.binding, _STATUS_ENUM_BY_OP[op])
    return enum_type(int(status))


class HotOps:
    """9 个热点核原语 mixin（成功路径与 threads 逐位相同；非 OK 返回形状正确占位值）。"""

    if TYPE_CHECKING:  # 运行期由 MpiSession 提供（mixin 只声明依赖，不复制实现）
        forces_natom: int

        def _open(self, op: int, payload: Sequence[object] = ()) -> tuple[int, list[object]]: ...
        def _refresh(self, name: str, index: int | None = None) -> None: ...
        def hpsi_apply(self, ik: int) -> NDArray[np.complex128]: ...
        def rho_g(self) -> NDArray[np.complex128]: ...
        def rho_complex(self) -> NDArray[np.complex128]: ...
        def _wave_operand(
            self, ik: int, values: NDArray[np.complex128]
        ) -> NDArray[np.complex128]: ...
        def _slab_operand(self, values: NDArray[np.complex128]) -> NDArray[np.complex128]: ...
        def _density_operand(self, values: NDArray[np.complex128]) -> NDArray[np.complex128]: ...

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

        ``OK`` 与 ``NOT_CONVERGED`` 都带结果字段（wire 核结果态；**两者内部已 accept**）；
        其余非 OK 时 wire 不带结果数组 ⇒ 返回 ``converged`` 全 False、``niter=0``、
        ``residual_norms`` 全 0 的占位值（见模块 docstring 的口径差异说明）；``status`` 是内核
        枚举透传值。``residual_tolerance`` = 逐带真残差范数阈值（Hartree，ADR-0083 D1/D10）。

        ``hpsi_ready``（可选提示，语义见 :meth:`adm.session.Session.eigensolve`）：**本轨忽略它、
        照常重算首轮 ``Hψ``（＝既有行为）**——server 驻留侧的 C++ 本征核自己算 ``Hψ``，wire 上
        没有「hpsi_apply 已就绪」的复用缝（诚实回退，不是静默零桩；不进 RPC 帧）。

        ``strategy="box"`` 走 server 端与 threads 同源的盒 Hψ applier（``kb_strategy`` 选
        ``box_uniform``/``box_spherical``；W2 用全量盒归约，D6 空间分治归 W3）。缺省
        ``"canonical"`` 走原 ``OP_EIGENSOLVE`` 路径不变。
        """
        del hpsi_ready  # MPI 轨照常重算（见 docstring；不进 RPC 帧）
        from .._box_hpsi import prepare_box_operator, validate_strategy  # noqa: PLC0415

        resolved = validate_strategy(strategy, kb_strategy, default_strategy="canonical")
        op = ops.OP_EIGENSOLVE
        payload: list[object] = [
            int(ik), int(nband), float(energy_tolerance), int(max_iterations),
            int(expansion_factor), int(max_subspace), float(residual_tolerance),
        ]
        if resolved == "box":
            kb_spherical, box_layout = prepare_box_operator(self, int(ik), kb_strategy)
            payload.extend([
                int(kb_spherical), box_layout["flat_index"],
                box_layout["row_offsets"], box_layout["row_counts"],
            ])
            op = ops.OP_BOX_EIGENSOLVE
        status, reply = self._open(op, payload)
        band = int(nband)
        code = int(status)
        mapped = _kernel_status(op, code)
        result_status = str(getattr(mapped, "name", "")) in ("OK", "NOT_CONVERGED")
        if result_status and len(reply) == 3:
            converged = np.asarray(reply[0], dtype=bool).reshape(band)
            niter = int(reply[1])
            residual_norms = np.asarray(reply[2], dtype=np.float64).reshape(band)
        else:
            converged = np.zeros(band, dtype=bool)
            niter = 0
            residual_norms = np.zeros(band, dtype=np.float64)
        self._refresh("wfc", ik)
        self._refresh("wfc_back", ik)
        self._refresh("evals", ik)
        self._refresh("hpsi_apply", ik)
        from .._psinkr import record_eigensolve_status  # noqa: PLC0415（避开模块级导入环）

        record_eigensolve_status(self, int(ik), mapped)
        return mapped, converged, niter, residual_norms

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
        """result ← H·psi（两者 (nband, ng_w(ik)) complex128，不得别名）。

        ``psi=None`` ⇒ 驻留 ``wfc(ik)``；``result=None`` ⇒ 驻留 ``hpsi_apply(ik)``。显式 ``result``
        按「驻留默认缓冲 + 回读拷贝」实现（P>1 无输出回传通道，见模块 docstring）。**语义 = 求值
        当前算符表达式**（ADR-0046 D2）：默认表达式整段委托 RPC ``HPSI``（与 threads 逐位，P=1）；
        非默认表达式走 ``_expression_act`` 的 numpy 参考组合（host 侧，操作数经
        ``FETCH_FIELD`` 归并取，结果经 ``PUSH_FIELD`` 写回——**零新 wire op**）。
        ``custom_contribution`` 非 None ⇒ 进两轮协议第二段（wave-9/20c：表达式含
        ``kind="custom"`` 项时 agent 客户端提交贡献，server 只做契约校验 + 按项序左结合）。
        ``strategy="box"`` 在客户端完成盒 setup/指纹守卫后调 ``OP_BOX_HPSI``（结果写 server
        驻留 ``hpsi_apply`` 后按原口径回读；W2 全量盒归约，D6 空间分治归 W3）。
        ``strategy="canonical"`` 强制原 ``OP_HPSI``；``None``（缺省）保持原表达式分派不变。
        """
        from .._box_hpsi import prepare_box_operator, validate_strategy  # noqa: PLC0415

        resolved = validate_strategy(strategy, kb_strategy, default_strategy="canonical")
        if resolved == "box":
            if custom_contribution is not None or not self._expression.is_default:
                raise ValueError("strategy='box' 与自定义表达式 / custom_contribution 二选一")
            kb_spherical, box_layout = prepare_box_operator(self, int(ik), kb_strategy)
            operand = None if psi is None else self._wave_operand(ik, psi)
            self._open(ops.OP_BOX_HPSI, [
                int(ik), operand, int(kb_spherical),
                box_layout["flat_index"], box_layout["row_offsets"], box_layout["row_counts"],
            ])
        else:
            if strategy == "canonical" and custom_contribution is not None:
                raise ValueError("strategy='canonical' 与 custom_contribution 二选一")
            if strategy is None and (custom_contribution is not None or not self._expression.is_default):
                self._expression_act(ik, psi, result, custom_contribution)
                return
            operand = None if psi is None else self._wave_operand(ik, psi)
            self._open(ops.OP_HPSI, [int(ik), operand, None])
        self._refresh("hpsi_apply", ik)
        if result is not None:
            np.copyto(np.asarray(result), self.hpsi_apply(ik))

    def rayleigh_ritz(
        self, ik: int, nband: int
    ) -> tuple[object, NDArray[np.float64], NDArray[np.float64], NDArray[np.complex128]]:
        """一次子空间 RR（hpsi 须先填好 hpsi_apply）；不自动 accept。

        非 OK 时返回占位值（``evals``/``evals_all`` 全 0、``evecs_all`` 单位阵），见模块 docstring。
        """
        status, reply = self._open(ops.OP_RAYLEIGH_RITZ, [int(ik), int(nband)])
        band = int(nband)
        code = int(status)
        if code == 0 and len(reply) == 3:
            evals = np.asarray(reply[0], dtype=np.float64).reshape(band)
            evals_all = np.asarray(reply[1], dtype=np.float64).reshape(band)
            evecs_all = np.asarray(reply[2], dtype=np.complex128).reshape(band, band)
        else:
            evals = np.zeros(band, dtype=np.float64)
            evals_all = np.zeros(band, dtype=np.float64)
            evecs_all = np.eye(band, dtype=np.complex128)
        self._refresh("wfc_back", ik)
        self._refresh("hpsi_rotated", ik)
        return _kernel_status(ops.OP_RAYLEIGH_RITZ, code), evals, evals_all, evecs_all

    def accept_wfc(self, ik: int) -> None:
        """把 wfc_back(ik) 提升为 front（换指针）；之后 wfc(ik) 快照须重取。"""
        self._open(ops.OP_ACCEPT_WFC, [int(ik)])
        self._refresh("wfc", ik)
        self._refresh("wfc_back", ik)
        from .._psinkr import bump_wfc_version  # noqa: PLC0415（避开模块级导入环）

        bump_wfc_version(self, int(ik))

    def rho_from_wfc(
        self,
        ik: int,
        wfc_borrowed: NDArray[np.complex128] | None = None,
        occupation: NDArray[np.float64] | None = None,
    ) -> None:
        """单 k 价密度覆盖写 rho_grid()；``wfc_borrowed=None`` ⇒ 驻留 ``wfc(ik)[:nb_occ]``。"""
        if occupation is None:
            raise TypeError("rho_from_wfc 需要 occupation（None 只放宽 wfc_borrowed 操作数）")
        weights = np.ascontiguousarray(np.asarray(occupation, dtype=np.float64).reshape(-1))
        operand = None if wfc_borrowed is None else self._wave_operand(ik, wfc_borrowed)
        self._open(ops.OP_RHO_FROM_WFC, [int(ik), operand, weights])
        self._refresh("rho_grid")

    def potential_grid(self) -> None:
        """三势 assembly：V(r) ← V_H(G) + V_loc(G) + V_xc(r)（全驻留，无参数）。"""
        self._open(ops.OP_POTENTIAL_GRID, [])
        self._refresh("potential_grid_field")
        self._refresh("vxc_complex")
        self._refresh("vxc_g")
        note_potential_grid(self)  # C14/T2：组装写点戳（借路新鲜度门）

    def grid_to_g(
        self,
        field_grid: NDArray[np.complex128] | None = None,
        field_g: NDArray[np.complex128] | None = None,
    ) -> None:
        """density 布局实空间 → 倒空间（缺省 ``rho_complex()`` → ``rho_g()``）。"""
        grid = None if field_grid is None else self._slab_operand(field_grid)
        self._open(ops.OP_GRID_TO_G, [grid, None])
        self._refresh("rho_g")
        if field_g is not None:
            np.copyto(np.asarray(field_g).reshape(-1), self.rho_g())

    def g_to_grid(
        self,
        field_g: NDArray[np.complex128] | None = None,
        field_grid: NDArray[np.complex128] | None = None,
    ) -> None:
        """density 布局倒空间 → 实空间（缺省 ``rho_g()`` → ``rho_complex()``）。"""
        spectral = None if field_g is None else self._density_operand(field_g)
        self._open(ops.OP_G_TO_GRID, [spectral, None])
        self._refresh("rho_complex")
        if field_grid is not None:
            np.copyto(np.asarray(field_grid).reshape(-1), self.rho_complex())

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

        非 OK 时返回全 0 力（wire 不带结果数组，见模块 docstring）。
        """
        angular = [
            np.ascontiguousarray(np.asarray(item, dtype=np.int32).reshape(-1))
            for item in angular_by_species
        ]
        occupations = [
            np.ascontiguousarray(np.asarray(item, dtype=np.float64).reshape(-1))
            for item in occupations_by_k
        ]
        index = np.ascontiguousarray(np.asarray(species_index, dtype=np.int32).reshape(-1))
        mask = np.ascontiguousarray(np.asarray(presence, dtype=np.uint8).reshape(-1))
        weights = np.ascontiguousarray(np.asarray(kweights, dtype=np.float64).reshape(-1))
        status, reply = self._open(
            ops.OP_FORCES, [index, angular, mask, occupations, weights, float(alpha)]
        )
        code = int(status)
        natom = int(self.forces_natom)
        mapped = _kernel_status(ops.OP_FORCES, code)
        if code == 0 and len(reply) == 1:
            return mapped, np.asarray(reply[0], dtype=np.float64).reshape(natom, 3)
        return mapped, np.zeros((natom, 3), dtype=np.float64)

    # ---- 七个应力分项原语（T3c-4b 绑定面的 RPC 化；k 循环/权重/求和留 Python）-------------
    def _open_stress(
        self, name: str, op: int, payload: Sequence[object] = ()
    ) -> tuple[int, list[object]]:
        """应力 op 的开帧：语义拒绝消息统一过转译表（16c-4c 项2）。

        server 的守卫文案是内部帧名（``STRESS_* 须在 SETUP + 各 PREPARE_* + PREPARE_STRESS 之后``），
        且四个全局项共用一个 dispatch 分支只回通用令牌 ``STRESS`` —— 故 ``name`` 由各方法自带，
        消息里换成该 op 的公开名（``stress_hartree`` 等）。C++ 消息本体不动。
        """
        try:
            return self._open(op, payload)
        except RpcStatusError as error:
            raise RpcStatusError(
                error.op, error.status, guard_message(error.message, name)
            ) from None

    def _stress_status(
        self, op: int, reply: Sequence[object], status: int
    ) -> tuple[object, NDArray[np.float64]]:
        """应力 op 的共同收尾：OK 时回 `(枚举, stress_6[6])`，非 OK 回零占位（wire 不带结果）。"""
        mapped = _kernel_status(op, int(status))
        if int(status) == 0 and len(reply) == 1:
            return mapped, np.asarray(reply[0], dtype=np.float64).reshape(6)
        return mapped, np.zeros(6, dtype=np.float64)

    def stress_kinetic(
        self, ik: int, occupation: NDArray[np.float64]
    ) -> tuple[object, NDArray[np.float64]]:
        """① 动能单 k 项；``occupation`` = f_nk（未乘 k 权重）。返回 (status, stress_6[6])。"""
        occupied = np.ascontiguousarray(np.asarray(occupation, dtype=np.float64).reshape(-1))
        status, reply = self._open_stress(
            "stress_kinetic", ops.OP_STRESS_KINETIC, [int(ik), occupied]
        )
        return self._stress_status(ops.OP_STRESS_KINETIC, reply, int(status))

    def stress_nonlocal(
        self,
        ik: int,
        occupation: NDArray[np.float64],
        angular_by_species: Sequence[NDArray[np.int32]],
        kb_overlap: NDArray[np.complex128],
        kappa: int = 0,
    ) -> tuple[object, NDArray[np.float64]]:
        """⑤ KB 非局域单 k 项；``kb_overlap`` = becp_κ ``(nb_occ, rank_κ)``（该物种的列块）。

        ``angular_by_species`` 与 threads 轨同形：单元素序列 = 该次调用的物种（``kappa`` 指它），
        元素是该物种每投影子的角动量 ``l``（KB 列序约定）。物种循环在驱动层
        （``adm.session._stress_species``），本方法一次只算一个物种的贡献。
        """
        occupied = np.ascontiguousarray(np.asarray(occupation, dtype=np.float64).reshape(-1))
        angular = np.ascontiguousarray(
            np.asarray(angular_by_species[0], dtype=np.int32).reshape(-1)
        )
        overlap = np.ascontiguousarray(np.asarray(kb_overlap, dtype=np.complex128).reshape(-1))
        status, reply = self._open_stress(
            "stress_nonlocal",
            ops.OP_STRESS_NONLOCAL,
            [int(ik), occupied, angular, overlap, int(kappa)],
        )
        return self._stress_status(ops.OP_STRESS_NONLOCAL, reply, int(status))

    def _stress_energy(
        self, name: str, op: int, energy: float, kappa: int = 0
    ) -> tuple[object, NDArray[np.float64]]:
        """全局能量型应力项的共同路径（Hartree/XC/局域/NLCC 差在 op 码、公开名与是否逐物种）。"""
        payload: list[object] = [float(energy)]
        if op in (ops.OP_STRESS_LOCAL, ops.OP_STRESS_NLCC):
            payload.append(int(kappa))  # ④⑦ 是逐物种项：核内的 G=0 对角用**该物种**的能量
        status, reply = self._open_stress(name, op, payload)
        return self._stress_status(op, reply, int(status))

    def stress_hartree(self, hartree_energy: float) -> tuple[object, NDArray[np.float64]]:
        """② Hartree 全局项（``hartree_energy`` = E_H，Hartree）。"""
        return self._stress_energy("stress_hartree", ops.OP_STRESS_HARTREE, hartree_energy)

    def stress_xc(
        self, exchange_correlation_energy: float
    ) -> tuple[object, NDArray[np.float64]]:
        """③ XC(LDA) 全局项（``exchange_correlation_energy`` = E_xc）。"""
        return self._stress_energy("stress_xc", ops.OP_STRESS_XC, exchange_correlation_energy)

    def stress_local(
        self, local_energy: float, kappa: int = 0
    ) -> tuple[object, NDArray[np.float64]]:
        """④ 局域赝势项（**逐物种**，``local_energy`` = 该物种的 E_loc,κ）。"""
        return self._stress_energy("stress_local", ops.OP_STRESS_LOCAL, local_energy, kappa)

    def stress_nlcc(
        self, nlcc_energy: float, kappa: int = 0
    ) -> tuple[object, NDArray[np.float64]]:
        """⑦ NLCC 芯密度项（实验性；**逐物种**，``nlcc_energy`` = 该物种的 E_cc,κ）。"""
        return self._stress_energy("stress_nlcc", ops.OP_STRESS_NLCC, nlcc_energy, kappa)

    def stress_ewald(
        self,
        ewald_reciprocal_energy: float,
        total_charge: float,
        g_count: int,
        pair_count: int,
    ) -> tuple[object, NDArray[np.float64]]:
        """⑥ Ewald 全局项；``g_count``/``pair_count`` 是**全局**条目数（本 rank 条目数由 server
        按 ``total·r/nrank`` 块切分推出，与该 rank 的 staging 前缀一致）。"""
        status, reply = self._open_stress(
            "stress_ewald",
            ops.OP_STRESS_EWALD,
            [float(ewald_reciprocal_energy), float(total_charge), int(g_count), int(pair_count)],
        )
        return self._stress_status(ops.OP_STRESS_EWALD, reply, int(status))

    # ---- 自旋 / GGA 的 XC 三项（18f；per-channel 场走显式输入操作数 + scatterv）------------
    def _stress_operand(self, values, width: int, name: str) -> NDArray[np.float64]:
        """``(npt, width[, …])`` C-order 全网格场 → **rank 序分段整块**（同 ``_slab_operand``）。

        P=1 原样返回（形状 = ``width·slab``）；P>1 时每个 rank 的段是
        ``[comp_0 slab, comp_1 slab, …]`` 的行主序拼接（server 侧与 binding 的借用序一致）。
        核只做逐点收缩 ⇒ 点序无关，这里只换打包方式。
        """
        packed = channel_major(values, width, name)
        if self._nranks == 1:
            return packed.reshape(-1)
        layout = self._layout()
        columns = [layout.split_slab(np.ascontiguousarray(packed[c])) for c in range(int(width))]
        return np.concatenate(
            [
                np.concatenate([columns[c][rank] for c in range(int(width))])
                for rank in range(self._nranks)
            ]
        )

    def stress_xc_spin(
        self,
        exchange_correlation_energy: float,
        vxc_spin: NDArray[np.float64],
        rho_spin: NDArray[np.float64],
    ) -> tuple[object, NDArray[np.float64]]:
        """③′ 自旋 XC per-channel 对角项；``vxc_spin``/``rho_spin`` 形如 ``(npt, 2)``。"""
        status, reply = self._open_stress(
            "stress_xc_spin",
            ops.OP_STRESS_XC_SPIN,
            [
                float(exchange_correlation_energy),
                self._stress_operand(vxc_spin, 2, "vxc_spin"),
                self._stress_operand(rho_spin, 2, "rho_spin"),
            ],
        )
        return self._stress_status(ops.OP_STRESS_XC_SPIN, reply, int(status))

    def stress_gga_flux(
        self, flux_cart: NDArray[np.float64], gradient_cart: NDArray[np.float64]
    ) -> tuple[object, NDArray[np.float64]]:
        """③″ GGA 通量项；``flux_cart``/``gradient_cart`` 形如 ``(npt, 3)``。"""
        status, reply = self._open_stress(
            "stress_gga_flux",
            ops.OP_STRESS_GGA_FLUX,
            [
                self._stress_operand(flux_cart, 3, "flux_cart"),
                self._stress_operand(gradient_cart, 3, "gradient_cart"),
            ],
        )
        return self._stress_status(ops.OP_STRESS_GGA_FLUX, reply, int(status))

    def stress_flux_spin(
        self, flux_spin: NDArray[np.float64], gradient_spin: NDArray[np.float64]
    ) -> tuple[object, NDArray[np.float64]]:
        """③‴ 自旋 GGA 交叉通道通量项；``flux_spin``/``gradient_spin`` 形如 ``(npt, 2, 3)``。"""
        status, reply = self._open_stress(
            "stress_flux_spin",
            ops.OP_STRESS_FLUX_SPIN,
            [
                self._stress_operand(flux_spin, 6, "flux_spin"),
                self._stress_operand(gradient_spin, 6, "gradient_spin"),
            ],
        )
        return self._stress_status(ops.OP_STRESS_FLUX_SPIN, reply, int(status))
