"""``MpiSession`` 的 9 个热点核原语（M3b 卡「transport-agnostic 契约面」段）。

本模块是 ``MpiSession`` 的 mixin：**不持状态、不加数值**，只把 threads 轨同名的热点原语翻成
锁步 RPC（``_open``）+ 失败路径的形状正确占位值（wire 非 OK 回复不带结果数组，见
:mod:`abk.session._mpi.session` 模块 docstring）。

:func:`_kernel_status` 负责 F9 的枚举同一性：调用侧以 ``status == 枚举.OK`` 判定成功，wire 只带
整型，故必须映射回 serial ``_core`` 的同一枚举对象。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from abk import _BUILD_HINT, _core
from abk.rpc import ops

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

#: 热点原语的 wire 状态整型 → serial ``_core`` 枚举类型名（M3b 卡「status 经 serial _core 枚举映射」）。
_STATUS_ENUM_BY_OP = {
    ops.OP_EIGENSOLVE: "DavidsonStatus",
    ops.OP_RAYLEIGH_RITZ: "RayleighRitzStatus",
    ops.OP_FORCES: "ForcesStatus",
}


def _kernel_status(op: int, status: int) -> object:
    """wire 上的核状态整型 → serial ``_core`` 枚举成员（F9 许可的枚举同一性）。

    调用侧（``_warmstart.solve_warm`` / ``_reference._calc_forces``）以 ``status == 枚举.OK``
    判定成功；wire 只带整型，故必须映射回 threads 轨交出的同一枚举对象，否则相等的判定会变成
    「整数 vs pybind11 枚举」（恒不等 ⇒ RR 旁路丢失 / forces 误报失败）。
    """
    if _core is None:
        raise ImportError(f"MpiSession 的状态映射需要 C++ 扩展 abk._core。构建方式：{_BUILD_HINT}")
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
    ) -> tuple[object, NDArray[np.bool_], int]:
        """一次 block Davidson；返回 (status, converged[nband], niter)。**仅 OK 时内部已 accept**。

        非 OK 时 wire 不带结果数组 ⇒ 返回 ``converged`` 全 False、``niter=0`` 的占位值（见模块
        docstring 的口径差异说明）；``status`` 是内核枚举透传值。
        """
        status, reply = self._open(
            ops.OP_EIGENSOLVE,
            [int(ik), int(nband), float(energy_tolerance), int(max_iterations),
             int(expansion_factor), int(max_subspace)],
        )
        band = int(nband)
        code = int(status)
        if code == 0 and len(reply) == 2:
            converged = np.asarray(reply[0], dtype=bool).reshape(band)
            niter = int(reply[1])
        else:
            converged = np.zeros(band, dtype=bool)
            niter = 0
        self._refresh("wfc", ik)
        self._refresh("wfc_back", ik)
        self._refresh("evals", ik)
        self._refresh("hpsi_apply", ik)
        return _kernel_status(ops.OP_EIGENSOLVE, code), converged, niter

    def hpsi(
        self,
        ik: int,
        psi: NDArray[np.complex128] | None = None,
        result: NDArray[np.complex128] | None = None,
    ) -> None:
        """result ← H·psi（两者 (nband, ng_w(ik)) complex128，不得别名）。

        ``psi=None`` ⇒ 驻留 ``wfc(ik)``；``result=None`` ⇒ 驻留 ``hpsi_apply(ik)``。显式 ``result``
        按「驻留默认缓冲 + 回读拷贝」实现（P>1 无输出回传通道，见模块 docstring）。
        """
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
