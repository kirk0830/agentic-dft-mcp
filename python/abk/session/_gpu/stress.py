"""``GpuSession`` 的应力原语段（T3c-4b 同形面）：驻留/staging 快照 → 冻结的 numpy 解析核。

GPU 轨**没有 cupy 应力核**（卡面明令，勿建）：七个 ``stress_*`` 原语按 ``hotops.forces`` 的同一
模式组织——把驻留量与 host staging 取成 numpy 快照，交给 :mod:`abk.scf.stress_analytic` 的冻结
解析核，物理仍只有那一份实现（ADR-0019 不复制公式）。与 threads/MPI 轨的差别只有边角量来源：

- **能量标量**（E_H / E_xc / E_loc / E_rec / E_cc）由调用方给（与本 session 同一 ρ 场）。C++ 核
  只把它们放**对角**（``−E/Ω``，XC 为 ``+(E_xc−∫v_xcρ_val)/Ω``）；参考核会从场重算同一标量，
  故本层按 ``σ += I·(E_given − E_internal)·s/Ω`` 做**对角替换**（``s`` = ＋1 仅 XC）——两个标量
  相同时逐位无差，不同时以调用方为准（与 threads 轨同一口径）。
- **becp**（``kb_overlap``）：参考核自己从 ``kb_p`` 重算 ``becp = c†P``（无注入口），故本层把调用
  方给的值与重算值对照，不一致即 ``ValueError``——不静默忽略一个会改变结果的入参（与
  ``hotops.forces`` 的 α 一致性检查同一条纪律）。

staging 是 **host numpy**（``GpuWorkspace.stress``，见 ``_gpu/workspace.py``）：没有设备侧消费者，
放设备只会多一次搬运；``stress_ewald_*_capacity`` 因此给 ``None``（表按 push 增长，无预分配上界）。

**范围**（同 ``stress.h``）：``nspin=1`` / LDA（``lda_pz``）/ NCPP **单物种**；NLCC 项实验性。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from abk.scf.hamiltonian_gpu import calc_kb_factorization
from abk.scf.potential import calc_exc_vxc_lda_pz, calc_vloc
from abk.scf.stress_analytic import (
    _local_radial,
    calc_stress_ewald_analytic,
    calc_stress_hartree_analytic,
    calc_stress_kinetic_analytic,
    calc_stress_local_analytic,
    calc_stress_nlcc_analytic,
    calc_stress_nonlocal_analytic,
    calc_stress_xc_analytic,
    voigt,
)

from .._stress import _ewald_reciprocal_energy, core_radial_tables

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

    from .layout import GpuLayout
    from .workspace import GpuWorkspace, StressStaging

#: becp 自检的容差：调用方 becp 与 ``c†P`` 重算值的相对偏差上限（同源同式 ⇒ 实测 ~1e-16）。
_OVERLAP_TOL = 1e-8


def _band_occupation(occupation: NDArray[np.float64], nband: int) -> NDArray[np.float64]:
    """占据数守卫：一维、带数只给上界（``evals`` 升序前缀），与 binding 的 ``band_occupation`` 同。"""
    values = np.asarray(occupation, dtype=np.float64)
    if values.ndim != 1:
        raise ValueError(f"occupation 必须是一维数组（收到 {values.ndim} 维）")
    if values.size > int(nband):
        raise ValueError(f"occupation 的带数 {values.size} 不得超过 nband（{int(nband)}）")
    return values


def _single_species(angular_by_species: Sequence[NDArray[np.int32]], projectors: int) -> NDArray:
    """单物种角动量表守卫：长度必须等于 ``allocate_forces`` 登记的投影子数（同 binding）。"""
    species = [np.asarray(item, dtype=np.int32).reshape(-1) for item in angular_by_species]
    if len(species) != 1:
        raise ValueError(
            f"angular_by_species 必须是单元素 list（应力只实现单物种），收到 {len(species)} 个"
        )
    if species[0].size != int(projectors):
        raise ValueError(
            f"angular_by_species[0] 长度必须为 nproj（{int(projectors)}），实际 {species[0].size}"
        )
    return species[0]


def _kb_overlap(values: NDArray[np.complex128], occupied: int, rank: int) -> NDArray:
    """becp 形状守卫 ``(nb_occ, kb_rank)``（同 binding 的 ``kb_overlap_span``）。"""
    overlap = np.asarray(values, dtype=np.complex128)
    if overlap.shape != (int(occupied), int(rank)):
        raise ValueError(
            f"kb_overlap 形状必须为 (nb_occ, kb_rank) = ({int(occupied)}, {int(rank)})，"
            f"收到 {overlap.shape}"
        )
    return overlap


def _write_fixed(view: NDArray, values: NDArray) -> NDArray:
    """定长 staging 表的写入：形状须与表逐维相同（同 threads 轨 ``_write`` 的显式口径）。"""
    array = np.asarray(values, dtype=view.dtype)
    if array.shape != view.shape:
        raise ValueError(f"写入形状 {array.shape} 与 staging 表 {view.shape} 不符")
    view[:] = array
    return view


def _write_growable(table: NDArray, values: NDArray) -> NDArray:
    """可增长表（Ewald/pair）的写入：不够长就换同形新数组，再覆盖前缀。

    同长的后续写入落在**同一块**数组上 ⇒ 早先取得的视图仍看到新内容（threads 轨别名语义）。
    """
    array = np.asarray(values, dtype=table.dtype)
    if array.ndim != table.ndim or (array.ndim > 1 and array.shape[1:] != table.shape[1:]):
        raise ValueError(f"写入形状 {array.shape} 与 staging 表 {tuple(table.shape)} 不符")
    grown = np.zeros(array.shape, dtype=table.dtype) if array.shape[0] > table.shape[0] else table
    grown[: array.shape[0]] = array
    return grown


def _diagonal_swap(matrix: NDArray, given: float, internal: float, volume: float,
                   sign: float) -> NDArray:
    """把参考核重算的对角能量标量替换成调用方给的（核只在对角消费能量标量）。"""
    return matrix + np.eye(3) * (float(given) - float(internal)) * float(sign) / float(volume)


def _hartree_energy(rho_g: NDArray, g_cart: NDArray, volume: float) -> float:
    """``E_H = 2πΩΣ_{G≠0}|ρ(G)|²/G²``（``stress.h`` 口径；``G = 0`` 由背景中性化吸收）。"""
    squared = np.einsum("gi,gi->g", g_cart, g_cart)
    alive = squared > 0.0
    return float(
        2.0 * np.pi * float(volume) * np.sum(np.abs(rho_g[alive]) ** 2 / squared[alive])
    )


def _xc_energy(rho_grid: NDArray, volume: float) -> float:
    """``E_xc = (Ω/npt)Σ ε_xc(ρ)·ρ``（生产口径 ``_calc_energy_terms`` 的 ``xc`` 键）。"""
    valence = np.asarray(rho_grid, dtype=np.float64)
    exc, _ = calc_exc_vxc_lda_pz(valence)
    return float(float(volume) / float(valence.size) * np.sum(exc * valence))


class StressOps:
    """应力原语 mixin（**不持状态、不加公式**：状态在 ``GpuSession.__init__`` / 工作区）。"""

    if TYPE_CHECKING:  # 运行期由 GpuSession 提供（mixin 只声明依赖，不复制实现）
        _layout: GpuLayout | None
        _workspace: GpuWorkspace | None

        def _open_workspace(self) -> GpuWorkspace: ...

        def _snapshot(self, name: str, index: int | None = None) -> NDArray: ...

        def _status(self, enum_name: str, member: str) -> object: ...

        def _check_ik(self, ik: int, what: str) -> int: ...

    # ---- 生命周期 -----------------------------------------------------------------
    def allocate_stress(self, alpha: float) -> None:
        """应力 staging 预分配（C++ ``prepare_stress`` 的 GPU 对应物）——只 own 存储，内容 Python 填。"""
        self._open_workspace().allocate_stress(float(alpha))

    # ---- 标量访问器 ---------------------------------------------------------------
    @property
    def stress_ready(self) -> bool:
        return self._workspace is not None and self._workspace.stress is not None

    @property
    def stress_alpha(self) -> float:
        staging = None if self._workspace is None else self._workspace.stress
        return 0.0 if staging is None else float(staging.alpha)

    @property
    def stress_ewald_g_capacity(self) -> int | None:
        """``None`` = 本 backend 的 Ewald 表**可增长**（GPU 轨 host staging，无预分配上界）。"""
        return None

    @property
    def stress_ewald_pair_capacity(self) -> int | None:
        """``None`` = pair 表可增长（同上）。"""
        return None

    @property
    def stress_projector_count(self) -> int:
        workspace = self._workspace
        if workspace is None or not workspace.ready("forces") or int(workspace.nspecies) != 1:
            return 0
        size = int(workspace.radial_sizes[0])
        return 0 if size < 1 else int(workspace.array("beta_radial", 0).size) // size

    @property
    def stress_radial_size(self) -> int:
        workspace = self._workspace
        if workspace is None or not workspace.ready("forces"):
            return 0
        return int(workspace.radial_sizes[0])

    # ---- staging 视图访问器（12 张表；host numpy，无快照搬运）----------------------
    def stress_g_cart(self) -> NDArray[np.float64]:
        return self._stress_staging().g_cart

    def stress_g_squared(self) -> NDArray[np.float64]:
        return self._stress_staging().g_squared

    def stress_structure_factor(self) -> NDArray[np.complex128]:
        return self._stress_staging().structure_factor

    def stress_vxc_g(self) -> NDArray[np.complex128]:
        return self._stress_staging().vxc_g

    def stress_ewald_g_cart(self) -> NDArray[np.float64]:
        return self._stress_staging().ewald_g_cart

    def stress_ewald_g_squared(self) -> NDArray[np.float64]:
        return self._stress_staging().ewald_g_squared

    def stress_ewald_structure_factor(self) -> NDArray[np.complex128]:
        return self._stress_staging().ewald_structure_factor

    def stress_pair_vectors(self) -> NDArray[np.float64]:
        return self._stress_staging().pair_vectors

    def stress_pair_distances(self) -> NDArray[np.float64]:
        return self._stress_staging().pair_distances

    def stress_pair_charge_products(self) -> NDArray[np.float64]:
        return self._stress_staging().pair_charge_products

    def stress_local_radial(self) -> NDArray[np.float64]:
        return self._stress_staging().local_radial

    def stress_core_radial(self) -> NDArray[np.float64]:
        return self._stress_staging().core_radial

    # ---- staging 写点（12 个；Ewald/pair 表写前 ``count`` 行，表可增长）-------------
    def push_stress_g_cart(self, values: NDArray[np.float64]) -> NDArray[np.float64]:
        """写 ``stress_g_cart()``（密度球内 G，Bohr⁻¹），返回写入的表。"""
        staging = self._stress_staging()
        staging.g_cart[...] = _write_fixed(staging.g_cart, values)
        return staging.g_cart

    def push_stress_g_squared(self, values: NDArray[np.float64]) -> NDArray[np.float64]:
        """写 ``stress_g_squared()``（``|G|²``，Bohr⁻²），返回写入的表。"""
        staging = self._stress_staging()
        staging.g_squared[...] = _write_fixed(staging.g_squared, values)
        return staging.g_squared

    def push_stress_structure_factor(
        self, values: NDArray[np.complex128]
    ) -> NDArray[np.complex128]:
        """写 ``stress_structure_factor()``（单位权重 ``S(G)``），返回写入的表。"""
        staging = self._stress_staging()
        staging.structure_factor[...] = _write_fixed(staging.structure_factor, values)
        return staging.structure_factor

    def push_stress_vxc_g(self, values: NDArray[np.complex128]) -> NDArray[np.complex128]:
        """写 ``stress_vxc_g()``（**纯** ``v_xc(G)``，NLCC 项自变量），返回写入的表。"""
        staging = self._stress_staging()
        staging.vxc_g[...] = _write_fixed(staging.vxc_g, values)
        return staging.vxc_g

    def push_stress_ewald_g_cart(self, values: NDArray[np.float64]) -> NDArray[np.float64]:
        """写 ``stress_ewald_g_cart()``（Ewald G 球；表按写值增长），返回写入的表。"""
        staging = self._stress_staging()
        staging.ewald_g_cart = _write_growable(staging.ewald_g_cart, values)
        return staging.ewald_g_cart

    def push_stress_ewald_g_squared(self, values: NDArray[np.float64]) -> NDArray[np.float64]:
        """写 ``stress_ewald_g_squared()``（同上）。"""
        staging = self._stress_staging()
        staging.ewald_g_squared = _write_growable(staging.ewald_g_squared, values)
        return staging.ewald_g_squared

    def push_stress_ewald_structure_factor(
        self, values: NDArray[np.complex128]
    ) -> NDArray[np.complex128]:
        """写 ``stress_ewald_structure_factor()``（电荷权重 ``S_Z``）。"""
        staging = self._stress_staging()
        staging.ewald_structure_factor = _write_growable(
            staging.ewald_structure_factor, values
        )
        return staging.ewald_structure_factor

    def push_stress_pair_vectors(self, values: NDArray[np.float64]) -> NDArray[np.float64]:
        """写 ``stress_pair_vectors()``（Ewald pair 矢量）。"""
        staging = self._stress_staging()
        staging.pair_vectors = _write_growable(staging.pair_vectors, values)
        return staging.pair_vectors

    def push_stress_pair_distances(self, values: NDArray[np.float64]) -> NDArray[np.float64]:
        """写 ``stress_pair_distances()``（pair 距离 r）。"""
        staging = self._stress_staging()
        staging.pair_distances = _write_growable(staging.pair_distances, values)
        return staging.pair_distances

    def push_stress_pair_charge_products(
        self, values: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """写 ``stress_pair_charge_products()``（``Z_a·Z_b``）。"""
        staging = self._stress_staging()
        staging.pair_charge_products = _write_growable(staging.pair_charge_products, values)
        return staging.pair_charge_products

    def push_stress_local_radial(self, values: NDArray[np.float64]) -> NDArray[np.float64]:
        """写 ``stress_local_radial()``（单物种 ``V_loc(r)``，Hartree）。"""
        staging = self._stress_staging()
        staging.local_radial[...] = _write_fixed(staging.local_radial, values)
        return staging.local_radial

    def push_stress_core_radial(self, values: NDArray[np.float64]) -> NDArray[np.float64]:
        """写 ``stress_core_radial()``（单物种 NLCC **体**密度 ``ρ_c(r)``）。"""
        staging = self._stress_staging()
        staging.core_radial[...] = _write_fixed(staging.core_radial, values)
        return staging.core_radial

    # ---- 七个应力分项原语（逐 k 两项 + 全局五项；k 权重/求和留调用方）---------------
    def stress_kinetic(
        self, ik: int, occupation: NDArray[np.float64]
    ) -> tuple[object, NDArray[np.float64]]:
        """① 动能单 k 项；返回 (status, stress_6[6] Hartree/Bohr³)。``occupation`` = f_nk（未乘 k 权重）。"""
        workspace, _staging = self._stress_context()
        key = self._check_ik(ik, "stress_kinetic")
        occupied = _band_occupation(occupation, workspace.nband)
        state = {
            "coefficients": self._snapshot("wfc", key)[: occupied.size],
            "occupation": occupied,
            "g_shifted": self._snapshot("g_shifted", key),
            # k 权重只在 Python 乘（C++ 核内不含）⇒ 单 k 口径 k_weight = 1。
            "k_weight": 1.0,
        }
        matrix = calc_stress_kinetic_analytic([state], float(self.volume))
        return self._stress_ok(), voigt(matrix)

    def stress_nonlocal(
        self,
        ik: int,
        occupation: NDArray[np.float64],
        angular_by_species: Sequence[NDArray[np.int32]],
        kb_overlap: NDArray[np.complex128],
    ) -> tuple[object, NDArray[np.float64]]:
        """⑤ KB 非局域单 k 项；``kb_overlap`` = becp ``(nb_occ, kb_rank)`` **全局量**（调用方给）。

        参考核无 becp 注入口（自己由 ``kb_p`` 重算），故这里把调用方值与重算值对照，不一致即
        ``ValueError``（不静默忽略）。
        """
        workspace, _staging = self._stress_context()
        key = self._check_ik(ik, "stress_nonlocal")
        occupied = _band_occupation(occupation, workspace.nband)
        angular = _single_species(angular_by_species, self.stress_projector_count)
        overlap = _kb_overlap(kb_overlap, occupied.size, workspace.kb_rank)
        kb_data = _kb_data(workspace, angular)
        coefficients = self._snapshot("wfc", key)[: occupied.size]
        shifted = self._snapshot("g_shifted", key)
        betas, coupling, positions, radius, weights, _momenta = kb_data
        projectors, _ = calc_kb_factorization(betas, coupling, positions, shifted, radius, weights)
        recomputed = coefficients @ np.conj(np.asarray(projectors, dtype=np.complex128))
        scale = max(float(np.max(np.abs(recomputed))) if recomputed.size else 0.0, 1.0)
        if float(np.max(np.abs(overlap - recomputed))) > _OVERLAP_TOL * scale:
            raise ValueError(
                "kb_overlap 与驻留 kb_p/wfc 重算的 becp 不一致（becp = c†P 须由本 session 的驻留量"
                "收缩得到；GPU 轨的参考核对 becp 无注入口）"
            )
        state = {
            "coefficients": coefficients,
            "occupation": occupied,
            "g_shifted": shifted,
            "k_weight": 1.0,
        }
        matrix = calc_stress_nonlocal_analytic([state], kb_data, float(self.volume))
        return self._stress_ok(), voigt(matrix)

    def stress_hartree(self, hartree_energy: float) -> tuple[object, NDArray[np.float64]]:
        """② Hartree 全局项（``hartree_energy`` = E_H，Hartree）；返回 (status, stress_6[6])。"""
        workspace, staging = self._stress_context()
        workspace.require("setup")
        volume = float(self.volume)
        rho_g = self._snapshot("rho_g")
        matrix = calc_stress_hartree_analytic(rho_g, staging.g_cart, volume)
        internal = _hartree_energy(rho_g, staging.g_cart, volume)
        return self._stress_ok(), voigt(
            _diagonal_swap(matrix, hartree_energy, internal, volume, -1.0)
        )

    def stress_xc(self, exchange_correlation_energy: float) -> tuple[object, NDArray[np.float64]]:
        """③ XC(LDA) 全局项（``exchange_correlation_energy`` = E_xc）；返回 (status, stress_6[6])。

        GPU 轨没有芯密度驻留槽位（NLCC 的 ``E_xc`` 需 ``ρ_total``），故本原语按**无 NLCC** 的
        ``ρ_val`` 口径算积分（与 ``init_stress_staging(use_nlcc=True)`` 不混用）。
        """
        workspace, _staging = self._stress_context()
        workspace.require("potential")
        volume = float(self.volume)
        rho_grid = self._snapshot("rho_grid")
        matrix = calc_stress_xc_analytic(rho_grid, volume)
        internal = _xc_energy(rho_grid, volume)
        return self._stress_ok(), voigt(
            _diagonal_swap(matrix, exchange_correlation_energy, internal, volume, 1.0)
        )

    def stress_local(self, local_energy: float) -> tuple[object, NDArray[np.float64]]:
        """④ 局域赝势全局项（``local_energy`` = E_loc）；返回 (status, stress_6[6])。"""
        workspace, staging = self._stress_context()
        workspace.require("setup")
        volume = float(self.volume)
        mesh_r = _species_table(workspace, "grid_radius")
        mesh_rab = _species_table(workspace, "grid_weights")
        charge = float(_host(workspace, "charges")[0])
        radial = _local_radial(
            {
                "grid_radius": mesh_r,
                "grid_weights": mesh_rab,
                "local_radial": staging.local_radial,
                "valence_charge": charge,
            }
        )
        rho_g = self._snapshot("rho_g")
        matrix = calc_stress_local_analytic(
            staging.g_cart, rho_g, staging.structure_factor, radial, volume
        )
        internal = _local_energy(
            staging.g_cart,
            rho_g,
            staging.structure_factor,
            mesh_r,
            mesh_rab,
            staging.local_radial,
            volume,
            charge,
        )
        return self._stress_ok(), voigt(
            _diagonal_swap(matrix, local_energy, internal, volume, -1.0)
        )

    def stress_nlcc(self, nlcc_energy: float) -> tuple[object, NDArray[np.float64]]:
        """⑦ NLCC 芯密度全局项（实验性，``nlcc_energy`` = E_cc）；返回 (status, stress_6[6])。"""
        workspace, staging = self._stress_context()
        core = core_radial_tables(
            _species_table(workspace, "grid_radius"),
            _species_table(workspace, "grid_weights"),
            staging.core_radial,
        )
        matrix = calc_stress_nlcc_analytic(
            staging.g_cart,
            staging.vxc_g,
            staging.structure_factor,
            core,
            float(nlcc_energy),
            float(self.volume),
        )
        return self._stress_ok(), voigt(matrix)

    def stress_ewald(
        self,
        ewald_reciprocal_energy: float,
        total_charge: float,
        g_count: int,
        pair_count: int,
    ) -> tuple[object, NDArray[np.float64]]:
        """⑥ Ewald 全局项；``g_count``/``pair_count`` 是本 route 表实际填充条目数（同 threads）。"""
        workspace, staging = self._stress_context()
        g_rows = int(g_count)
        pair_rows = int(pair_count)
        if g_rows > staging.ewald_g_cart.shape[0]:
            raise ValueError(
                f"g_count {g_rows} 超出 staging 表长 {staging.ewald_g_cart.shape[0]}"
                "（表由 init_stress_staging 按 ewald 参考填）"
            )
        if pair_rows > staging.pair_distances.size:
            raise ValueError(
                f"pair_count {pair_rows} 超出 staging 表长 {staging.pair_distances.size}"
                "（表由 init_stress_staging 按 ewald 参考填）"
            )
        volume = float(self.volume)
        reference = {
            "alpha": float(staging.alpha),
            "g_cart": staging.ewald_g_cart[:g_rows],
            "g_squared": staging.ewald_g_squared[:g_rows],
            "s_ion": staging.ewald_structure_factor[:g_rows],
            "pair_vectors": staging.pair_vectors[:pair_rows],
            "pair_distances": staging.pair_distances[:pair_rows],
            "pair_charge_products": staging.pair_charge_products[:pair_rows],
            "total_charge": float(total_charge),
            "volume": volume,
        }
        matrix = calc_stress_ewald_analytic(reference)
        internal = _ewald_reciprocal_energy(reference)
        return self._stress_ok(), voigt(
            _diagonal_swap(matrix, ewald_reciprocal_energy, internal, volume, -1.0)
        )

    # ---- 内部 ---------------------------------------------------------------------
    def _stress_staging(self) -> StressStaging:
        """staging 守卫（未 ``allocate_stress`` 即 RuntimeError）。"""
        return self._open_workspace().require_stress()

    def _stress_context(self) -> tuple[GpuWorkspace, StressStaging]:
        """七个原语的前置组守卫（同 binding 的 ``require_stress``：setup/eigensolve/kb/forces/stress）。"""
        workspace = self._open_workspace()
        workspace.require("setup", "eigensolve", "kb", "forces")
        return workspace, workspace.require_stress()

    def _stress_ok(self) -> object:
        """本层走冻结的 numpy 参考核（无状态码）⇒ 成功即 ``StressStatus.OK``（与另一轨同一枚举）。"""
        return self._status("StressStatus", "OK")


def _host(workspace: GpuWorkspace, name: str, index: int | None = None) -> NDArray:
    """驻留 device 槽 → host numpy 副本（冻结解析核吃 numpy；同 ``ViewAccessors`` 的快照口径）。"""
    return np.asarray(workspace.cupy.asnumpy(workspace.array(name, index)), dtype=np.float64)


def _species_table(workspace: GpuWorkspace, name: str) -> NDArray:
    """逐物种场取第 0 个物种（应力只实现单物种）。"""
    return _host(workspace, name, 0)


def _kb_data(workspace: GpuWorkspace, angular: NDArray[np.int32]) -> tuple:
    """KB 入参 ``(betas, coupling, positions, radius, weights, momenta)``（同 ``forces`` 的取法）。"""
    size = int(workspace.radial_sizes[0])
    flat = _host(workspace, "beta_radial", 0)
    betas = [
        {"radial": flat[slot * size: (slot + 1) * size], "angular_momentum": int(angular[slot])}
        for slot in range(int(angular.size))
    ]
    coupling = _host(workspace, "projector_coupling", 0).reshape(
        int(angular.size), int(angular.size)
    )
    return (
        betas,
        coupling,
        _host(workspace, "positions").reshape(-1, 3),
        _species_table(workspace, "grid_radius"),
        _species_table(workspace, "grid_weights"),
        [int(value) for value in angular],
    )


def _local_energy(g_cart, rho_g, structure_factor, mesh_r, mesh_rab, local_radial, volume,
                  valence_charge) -> float:
    """``E_loc = Ω·Re⟨ρ, V_loc⟩``（生产口径 ``_calc_energy_terms`` 的 ``vloc`` 键）。

    ``V_loc(G)`` 由冻结的 :func:`abk.scf.potential.calc_vloc` 给（含 ``G = 0`` 的 α_Z 分量）——
    与 SCF 哈密顿量用的是同一个函数，故这也就是 C++ 核内部那个对角标量。
    """
    local_g = calc_vloc(
        g_cart,
        structure_factor,
        np.asarray(mesh_r, dtype=np.float64),
        np.asarray(mesh_rab, dtype=np.float64),
        np.asarray(local_radial, dtype=np.float64),
        float(volume),
        float(valence_charge),
    )
    return float(float(volume) * np.real(np.sum(np.conj(rho_g) * local_g)))
