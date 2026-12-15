"""``MpiSession`` 的 ``push_X`` 写点（M3b 卡「push_X → 逆置换 + PUSH_FIELD」段）。

本模块是 ``MpiSession`` 的 mixin：**不持状态、不加数值**。wire 上没有「可写远端视图」这回事，
故每次写都是一次显式下发：客户端做**逆**归并（串行全序 → 逐 rank 分段）后 ``PUSH_FIELD``，
返回值是本次下发的串行数组（与 threads 轨 ``push_X`` 的返回值同口径）。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray


class WriteAccessors:
    """``push_X`` 写点 mixin（返回值 = 本次下发的串行数组）。"""

    if TYPE_CHECKING:  # 运行期由 MpiSession 提供（mixin 只声明依赖，不复制实现）
        nband: int
        kb_rank: int

        def _write(
            self,
            name: str,
            index: int | None,
            values: NDArray[np.generic],
            *,
            rows: int = 0,
            width: int = 0,
        ) -> NDArray[np.generic]: ...

    def push_g_shifted(self, ik: int, values: NDArray[np.float64]) -> NDArray[np.float64]:
        return self._write("g_shifted", ik, values, width=3)

    def push_kinetic(self, ik: int, values: NDArray[np.float64]) -> NDArray[np.float64]:
        return self._write("kinetic", ik, values, width=1)

    def push_kb_p(self, ik: int, values: NDArray[np.complex128]) -> NDArray[np.complex128]:
        return self._write("kb_p", ik, values, width=int(self.kb_rank))

    def push_kb_c(self, values: NDArray[np.float64]) -> NDArray[np.float64]:
        return self._write("kb_c", None, values)

    def push_beta_radial(self, kappa: int, values: NDArray[np.float64]) -> NDArray[np.float64]:
        return self._write("beta_radial", kappa, values)

    def push_projector_coupling(
        self, kappa: int, values: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        return self._write("projector_coupling", kappa, values)

    def push_grid_radius(self, kappa: int, values: NDArray[np.float64]) -> NDArray[np.float64]:
        return self._write("grid_radius", kappa, values)

    def push_grid_weights(self, kappa: int, values: NDArray[np.float64]) -> NDArray[np.float64]:
        return self._write("grid_weights", kappa, values)

    def push_vloc_form_factor(
        self, kappa: int, values: NDArray[np.complex128]
    ) -> NDArray[np.complex128]:
        return self._write("vloc_form_factor", kappa, values)

    def push_core_form_factor(
        self, kappa: int, values: NDArray[np.complex128]
    ) -> NDArray[np.complex128]:
        return self._write("core_form_factor", kappa, values)

    # ---- 25e-1b：pwproj F 组径向三场 + 逐物种 Dij 块（物种索引槽 = kappa）----------------
    def push_pwproj_radial(
        self, kappa: int, values: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """写物种 ``kappa`` 的 pwproj 径向通道表（``nchan_κ·nmesh_κ``，r·f 串联）。"""
        return self._write("pwproj_radial", int(kappa), values)

    def push_pwproj_grid_radius(
        self, kappa: int, values: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """写物种 ``kappa`` 的 pwproj 径向网格 ``r``（``nmesh_κ``，Bohr）。"""
        return self._write("pwproj_grid_radius", int(kappa), values)

    def push_pwproj_grid_weights(
        self, kappa: int, values: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """写物种 ``kappa`` 的 pwproj 径向求积权重（``nmesh_κ``）。"""
        return self._write("pwproj_grid_weights", int(kappa), values)

    def push_kb_c_block(self, kappa: int, values: NDArray[np.float64]) -> NDArray[np.float64]:
        """写物种 ``kappa`` 的 KB 耦合块 ``D_κ``（``rank_κ²`` 行主序；25f-4 块存储直推面）。"""
        return self._write("kb_c_block", int(kappa), values)

    def push_rho_complex(self, values: NDArray[np.complex128]) -> NDArray[np.complex128]:
        return self._write("rho_complex", None, values)

    def push_rho_grid(self, values: NDArray[np.float64]) -> NDArray[np.float64]:
        return self._write("rho_grid", None, values)

    def push_rho_g(self, values: NDArray[np.complex128]) -> NDArray[np.complex128]:
        return self._write("rho_g", None, values)

    def push_vh_g(self, values: NDArray[np.complex128]) -> NDArray[np.complex128]:
        return self._write("vh_g", None, values)

    def push_vloc_g(self, values: NDArray[np.complex128]) -> NDArray[np.complex128]:
        return self._write("vloc_g", None, values)

    def push_vxc_grid(self, values: NDArray[np.float64]) -> NDArray[np.float64]:
        return self._write("vxc_grid", None, values)

    def push_wfc(self, ik: int, values: NDArray[np.complex128]) -> NDArray[np.complex128]:
        return self._write("wfc", ik, values, rows=int(self.nband))

    def push_evals(self, ik: int, values: NDArray[np.float64]) -> NDArray[np.float64]:
        return self._write("evals", ik, values)

    def push_positions(self, values: NDArray[np.float64]) -> NDArray[np.float64]:
        return self._write("positions", None, values)

    def push_charges(self, values: NDArray[np.float64]) -> NDArray[np.float64]:
        return self._write("charges", None, values)

    # ---- 应力 staging（T3c-4b 的 12 张表 + 18d 的 3 张逐物种结构表）--------------------
    # 逐物种写点的参数序与 threads/GPU 轨逐项相同（``S_κ``/``V_loc,κ``/``ρ_c,κ`` 是 values 在前、
    # ``kappa`` 缺省 0；三张结构表是 ``kappa`` 在前），故 ``_stress.py`` / ``_stress_species.py``
    # 三轨共用同一批调用。
    def push_stress_g_cart(self, values: NDArray[np.float64]) -> NDArray[np.float64]:
        return self._write("stress_g_cart", None, values, width=3)

    def push_stress_g_squared(self, values: NDArray[np.float64]) -> NDArray[np.float64]:
        return self._write("stress_g_squared", None, values)

    def push_stress_structure_factor(
        self, values: NDArray[np.complex128], kappa: int = 0
    ) -> NDArray[np.complex128]:
        return self._write("stress_structure_factor", int(kappa), values)

    def push_stress_vxc_g(self, values: NDArray[np.complex128]) -> NDArray[np.complex128]:
        return self._write("stress_vxc_g", None, values)

    def push_stress_ewald_g_cart(self, values: NDArray[np.float64]) -> NDArray[np.float64]:
        return self._write("stress_ewald_g_cart", None, values, width=3)

    def push_stress_ewald_g_squared(self, values: NDArray[np.float64]) -> NDArray[np.float64]:
        return self._write("stress_ewald_g_squared", None, values)

    def push_stress_ewald_structure_factor(
        self, values: NDArray[np.complex128]
    ) -> NDArray[np.complex128]:
        return self._write("stress_ewald_structure_factor", None, values)

    def push_stress_pair_vectors(self, values: NDArray[np.float64]) -> NDArray[np.float64]:
        return self._write("stress_pair_vectors", None, values, width=3)

    def push_stress_pair_distances(self, values: NDArray[np.float64]) -> NDArray[np.float64]:
        return self._write("stress_pair_distances", None, values)

    def push_stress_pair_charge_products(
        self, values: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        return self._write("stress_pair_charge_products", None, values)

    def push_stress_local_radial(
        self, values: NDArray[np.float64], kappa: int = 0
    ) -> NDArray[np.float64]:
        return self._write("stress_local_radial", int(kappa), values)

    def push_stress_core_radial(
        self, values: NDArray[np.float64], kappa: int = 0
    ) -> NDArray[np.float64]:
        return self._write("stress_core_radial", int(kappa), values)

    def push_stress_positions(
        self, kappa: int, values: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """写物种 ``kappa`` 的原子子集坐标（``(natom_κ, 3)`` Bohr）。"""
        return self._write("stress_positions", int(kappa), values)

    def push_stress_valence_charge(self, kappa: int, value: float) -> NDArray[np.float64]:
        """写物种 ``kappa`` 的 ``Z_κ`` 标量槽（长 1；线序上仍是一次整槽下发）。"""
        return self._write(
            "stress_valence_charge", int(kappa), np.asarray([float(value)], dtype=np.float64)
        )

    def push_stress_kb_coupling(
        self, kappa: int, values: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """写物种 ``kappa`` 的 ``D_κ`` 块（``rank_κ²`` 行主序）。"""
        return self._write("stress_kb_coupling", int(kappa), values)
