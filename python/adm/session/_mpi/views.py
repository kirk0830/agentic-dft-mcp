"""``MpiSession`` 的视图访问器（M3b 卡「视图访问器 → FETCH_FIELD + 规范全序归并快照」段）。

本模块是 ``MpiSession`` 的 mixin：**不持状态、不加数值**，每个访问器都经
:meth:`adm.session._mpi.session.MpiSession._read` 现取一次 ``FETCH_FIELD`` 并做规范全序归并，
形状/行序与 threads 轨零拷贝驻留视图逐位一致（ADR-0041 D7）。别名可见性（先取视图、后由核写入、
再读同一视图）由 ``_read`` 里的 ``_remember`` 登记 + 原语后的 ``_refresh`` 就地刷新复现。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from .layout import Layout


class ViewAccessors:
    """视图访问器 mixin（每次新取，无场数据缓存）。"""

    if TYPE_CHECKING:  # 运行期由 MpiSession 提供（mixin 只声明依赖，不复制实现）
        nband: int
        kb_rank: int
        forces_natom: int

        def _layout(self) -> Layout: ...
        def _geometry_values(
            self,
        ) -> tuple[NDArray[np.float64], float, NDArray[np.float64]]: ...
        def _read(
            self,
            name: str,
            index: int | None = None,
            *,
            rows: int = 0,
            width: int = 0,
            remember: bool = True,
        ) -> NDArray[np.generic]: ...

    def reciprocal(self) -> NDArray[np.float64]:
        """倒格基矢 9 项（客户端由 setup 的 lattice 按 C++ 同算式复算，wire 上没有该场）。"""
        return self._layout().reciprocal.copy()

    def lattice(self) -> NDArray[np.float64]:
        """晶格矢量 9 项（setup 入参的副本）。"""
        return self._geometry_values()[0].copy()

    def stick_columns_wave(self) -> NDArray[np.int32]:
        """波函数布局并集棒表 ``(ix, iy)`` 平铺（客户端复算，wire 上没有该场）。"""
        return self._layout().union_columns.reshape(-1).copy()

    def stick_columns_density(self) -> NDArray[np.int32]:
        """密度布局棒表 ``(ix, iy)``（fullmesh ⇒ 全局棒号 0..nx·ny-1 的固定序）。"""
        layout = self._layout()
        ngrid_y = layout.ngrid[1]
        sticks = np.arange(layout.nstick, dtype=np.int32)
        return np.stack([sticks // ngrid_y, sticks % ngrid_y], axis=1).reshape(-1)

    def wfc(self, ik: int) -> NDArray[np.complex128]:
        return self._read("wfc", ik, rows=int(self.nband))

    def wfc_back(self, ik: int) -> NDArray[np.complex128]:
        return self._read("wfc_back", ik, rows=int(self.nband))

    def evals(self, ik: int) -> NDArray[np.float64]:
        return self._read("evals", ik)

    def hpsi_apply(self, ik: int) -> NDArray[np.complex128]:
        return self._read("hpsi_apply", ik, rows=int(self.nband))

    def kinetic(self, ik: int) -> NDArray[np.float64]:
        return self._read("kinetic", ik, width=1)

    def g_shifted(self, ik: int) -> NDArray[np.float64]:
        return self._read("g_shifted", ik, width=3)

    def kb_p(self, ik: int) -> NDArray[np.complex128]:
        return self._read("kb_p", ik, width=int(self.kb_rank))

    def kb_c(self) -> NDArray[np.float64]:
        rank = int(self.kb_rank)
        return self._read("kb_c").reshape(rank, rank)

    def rho_grid(self) -> NDArray[np.float64]:
        return self._read("rho_grid")

    def rho_complex(self) -> NDArray[np.complex128]:
        return self._read("rho_complex")

    def rho_g(self) -> NDArray[np.complex128]:
        return self._read("rho_g")

    def potential_grid_field(self) -> NDArray[np.complex128]:
        """驻留实空间势 V(r)（``potential_grid()`` 是 assembly 原语，故本访问器带 _field 后缀）。"""
        return self._read("potential_grid_field")

    def vh_g(self) -> NDArray[np.complex128]:
        return self._read("vh_g")

    def vloc_g(self) -> NDArray[np.complex128]:
        return self._read("vloc_g")

    def vxc_grid(self) -> NDArray[np.float64]:
        return self._read("vxc_grid")

    def vxc_complex(self) -> NDArray[np.complex128]:
        return self._read("vxc_complex")

    def vxc_g(self) -> NDArray[np.complex128]:
        return self._read("vxc_g")

    def positions(self) -> NDArray[np.float64]:
        return self._read("positions").reshape(int(self.forces_natom), 3)

    def charges(self) -> NDArray[np.float64]:
        return self._read("charges")

    def beta_radial(self, kappa: int) -> NDArray[np.float64]:
        return self._read("beta_radial", kappa)

    def projector_coupling(self, kappa: int) -> NDArray[np.float64]:
        return self._read("projector_coupling", kappa)

    def grid_radius(self, kappa: int) -> NDArray[np.float64]:
        return self._read("grid_radius", kappa)

    def grid_weights(self, kappa: int) -> NDArray[np.float64]:
        return self._read("grid_weights", kappa)

    def vloc_form_factor(self, kappa: int) -> NDArray[np.complex128]:
        return self._read("vloc_form_factor", kappa)

    def core_form_factor(self, kappa: int) -> NDArray[np.complex128]:
        return self._read("core_form_factor", kappa)

    # ---- 25e-1b：pwproj F 组径向三场 + 逐物种 Dij 块（物种索引槽 = kappa）----------------
    def pwproj_radial(self, kappa: int = 0) -> NDArray[np.float64]:
        """物种 ``kappa`` 的 pwproj 径向通道表（``nchan_κ·nmesh_κ``，r·f 串联；replicated）。"""
        return self._read("pwproj_radial", int(kappa))

    def pwproj_grid_radius(self, kappa: int = 0) -> NDArray[np.float64]:
        """物种 ``kappa`` 的 pwproj 径向网格 ``r``（``nmesh_κ``，Bohr；replicated）。"""
        return self._read("pwproj_grid_radius", int(kappa))

    def pwproj_grid_weights(self, kappa: int = 0) -> NDArray[np.float64]:
        """物种 ``kappa`` 的 pwproj 径向求积权重（``nmesh_κ``；replicated）。"""
        return self._read("pwproj_grid_weights", int(kappa))

    def kb_c_block(self, kappa: int = 0) -> NDArray[np.float64]:
        """物种 ``kappa`` 的 KB 耦合块 ``D_κ``（只读快照 ``(rank_κ, rank_κ)``；25f-4 块契约）。

        走 ``_read`` 的默认 ``remember=True`` 语义：与 threads 驻留视图同别名可见性（原语写入后
        仍存活的旧快照由 ``_refresh`` 就地刷新）。只读位只加在返回的二维视图上，基数组仍可刷新。
        """
        offsets = self.kb_c_block_offsets()
        key = int(kappa)
        if not 0 <= key < max(len(offsets) - 1, 0):
            raise IndexError(f"kb_c_block: 物种块 {key} 越界（块数 {max(len(offsets) - 1, 0)}）")
        width = offsets[key + 1] - offsets[key]
        values = self._read("kb_c_block", key).reshape(width, width)
        values.setflags(write=False)
        return values

    # ---- 应力 staging（T3c-4b 的 12 张表 + 18d 的 3 张逐物种结构表）--------------------
    # 形状与 threads/GPU 轨的驻留视图同形：三张「三元组」表为 ``(行数, 3)``，其余一维。
    # 逐物种表的索引槽 = ``kappa``（wire 的 ``ik`` 槽复用；server 侧按 ``nspecies`` 校验）。
    def stress_g_cart(self) -> NDArray[np.float64]:
        """密度球内 G ``(ng_density, 3)``（Bohr⁻¹；density 行序归并）。"""
        return self._read("stress_g_cart", width=3)

    def stress_g_squared(self) -> NDArray[np.float64]:
        """``|G|²``（Bohr⁻²，density 行序）。"""
        return self._read("stress_g_squared")

    def stress_structure_factor(self, kappa: int = 0) -> NDArray[np.complex128]:
        """物种 ``kappa`` 的单位权重结构因子 ``S_κ(G)``（density 行序）。"""
        return self._read("stress_structure_factor", kappa)

    def stress_vxc_g(self) -> NDArray[np.complex128]:
        """**纯** ``v_xc(G)``（NLCC 项自变量；density 行序）。"""
        return self._read("stress_vxc_g")

    def stress_ewald_g_cart(self) -> NDArray[np.float64]:
        """Ewald G 球 ``(本 rank 条目数, 3)``（块序 = 全局行序；未填 staging 前为空）。"""
        return self._read("stress_ewald_g_cart", width=3)

    def stress_ewald_g_squared(self) -> NDArray[np.float64]:
        """Ewald G 球的 ``|G|²``（块序 = 全局行序）。"""
        return self._read("stress_ewald_g_squared")

    def stress_ewald_structure_factor(self) -> NDArray[np.complex128]:
        """Ewald 电荷权重结构因子 ``S_Z(G)``（块序 = 全局行序）。"""
        return self._read("stress_ewald_structure_factor")

    def stress_pair_vectors(self) -> NDArray[np.float64]:
        """Ewald pair 矢量 ``R+τ_a−τ_b`` ``(条目数, 3)``（Bohr；块序 = 全局行序）。"""
        return self._read("stress_pair_vectors", width=3)

    def stress_pair_distances(self) -> NDArray[np.float64]:
        """pair 距离 ``r``（Bohr；块序 = 全局行序）。"""
        return self._read("stress_pair_distances")

    def stress_pair_charge_products(self) -> NDArray[np.float64]:
        """pair 电荷积 ``Z_a·Z_b``（块序 = 全局行序）。"""
        return self._read("stress_pair_charge_products")

    def stress_local_radial(self, kappa: int = 0) -> NDArray[np.float64]:
        """物种 ``kappa`` 的 ``V_loc,κ(r)``（长 nmesh_κ，Hartree；逐 rank 同值）。"""
        return self._read("stress_local_radial", kappa)

    def stress_core_radial(self, kappa: int = 0) -> NDArray[np.float64]:
        """物种 ``kappa`` 的 NLCC **体**密度 ``ρ_c,κ(r)``（长 nmesh_κ，Bohr⁻³；逐 rank 同值）。"""
        return self._read("stress_core_radial", kappa)

    def stress_positions(self, kappa: int = 0) -> NDArray[np.float64]:
        """物种 ``kappa`` 的原子子集坐标 ``(natom_κ, 3)`` 平铺（Bohr；逐 rank 同值）。"""
        return self._read("stress_positions", kappa)

    def stress_valence_charge(self, kappa: int = 0) -> NDArray[np.float64]:
        """物种 ``kappa`` 的价电荷 ``Z_κ`` 标量槽（长 1，无量纲）。"""
        return self._read("stress_valence_charge", kappa)

    def stress_kb_coupling(self, kappa: int = 0) -> NDArray[np.float64]:
        """物种 ``kappa`` 的 ``D_κ`` 块（``rank_κ²`` 行主序；``kb_c()`` 的物种对角块）。"""
        return self._read("stress_kb_coupling", kappa)
