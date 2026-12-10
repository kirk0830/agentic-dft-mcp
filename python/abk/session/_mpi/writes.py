"""``MpiSession`` 的 ``push_X`` 写点（M3b 卡「push_X → 逆置换 + PUSH_FIELD」段）。

本模块是 ``MpiSession`` 的 mixin：**不持状态、不加数值**。wire 上没有「可写远端视图」这回事，
故每次写都是一次显式下发：客户端做**逆**归并（串行全序 → 逐 rank 分段）后 ``PUSH_FIELD``，
返回值是本次下发的串行数组（与 threads 轨 ``push_X`` 的返回值同口径）。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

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

    def push_rho_complex(self, values: NDArray[np.complex128]) -> NDArray[np.complex128]:
        return self._write("rho_complex", None, values)

    def push_rho_grid(self, values: NDArray[np.float64]) -> NDArray[np.float64]:
        return self._write("rho_grid", None, values)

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

    # ---- 应力 staging（T3c-4b 的 12 张表）--------------------------------------------
    def push_stress_g_cart(self, values: NDArray[np.float64]) -> NDArray[np.float64]:
        return self._write("stress_g_cart", None, values, width=3)

    def push_stress_g_squared(self, values: NDArray[np.float64]) -> NDArray[np.float64]:
        return self._write("stress_g_squared", None, values)

    def push_stress_structure_factor(
        self, values: NDArray[np.complex128]
    ) -> NDArray[np.complex128]:
        return self._write("stress_structure_factor", None, values)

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

    def push_stress_local_radial(self, values: NDArray[np.float64]) -> NDArray[np.float64]:
        return self._write("stress_local_radial", None, values)

    def push_stress_core_radial(self, values: NDArray[np.float64]) -> NDArray[np.float64]:
        return self._write("stress_core_radial", None, values)
