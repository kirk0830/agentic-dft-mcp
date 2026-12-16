"""``GpuSession`` 的应力原语段（同形面）：逐物种 device staging → 冻结的 numpy 解析核。

GPU 轨**没有 cupy 应力核**（卡面明令，勿建）：七个 ``stress_*`` 原语按 ``hotops.forces`` 的同一
模式组织——staging 表在 device 驻留（``GpuWorkspace.stress``，逐物种槽位），消费时经**显式**
``cupy.asnumpy`` 取 host 副本交给 :mod:`adm.scf.stress_analytic` 的冻结解析核，物理仍只有那一份
实现（ADR-0019 不复制公式）。与 threads/MPI 轨的差别只有边角量来源：

- **能量标量**（E_H / E_xc / E_loc,κ / E_rec / E_cc,κ）由调用方给（与本 session 同一 ρ 场）。C++ 核
  只把它们放**对角**（``−E/Ω``，XC 为 ``+(E_xc−∫v_xcρ_val)/Ω``）；参考核会从场重算同一标量，
  故本层按 ``σ += I·(E_given − E_internal)·s/Ω`` 做**对角替换**（``s`` = ＋1 仅 XC）——两个标量
  相同时逐位无差，不同时以调用方为准（与 threads 轨同一口径）。
- **becp**（``kb_overlap``）：参考核自己从 ``kb_p`` 重算 ``becp = c†P``（无注入口），故本层把调用
  方给的值与重算值对照，不一致即 ``ValueError``——不静默忽略一个会改变结果的入参（与
  ``hotops.forces`` 的 α 一致性检查同一条纪律）。

**多物种**（18c，ADR-0042 D7）：逐物种访问器/写点带 ``kappa``（缺省 0 = 单物种退化，既有调用逐字
不变），与 threads 轨逐项同形（ADR-0030 A1）；逐物种调核累加在共享驱动层
:mod:`adm.session._stress_species`（``stress_terms`` 按物种数分派）。两条纪律：

- **④ 局域项取该物种自己的** ``Z_κ``（``stress_valence_charge(kappa)``）——**禁**取原子 0 的电荷
  （单物种遗留隐患：混合 Z 构型下会把 Si 的 4 当 H 的 1，对角与 ``V_loc,κ`` 的 ``G = 0`` 分量
  同时错）；
- **⑦ NLCC 无芯物种跳过**：无 ``PP_NLCC`` 的物种 ``stress_core_radial(kappa)`` 槽留全 0，驱动层
  据此跳过（贡献 0、不报错）。

**范围**（同 ``stress.h``）：``nspin=1`` / LDA（``lda_pz``）/ NCPP / 任意物种数；NLCC 项实验性。
18f 起另有三项**自旋/GGA XC** 原语（``stress_xc_spin`` / ``stress_gga_flux`` / ``stress_flux_spin``，
per-channel 场由调用方给），同样委托 :mod:`adm.scf.stress_xc_spin` 的冻结 numpy 参考核。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from adm.scf.hamiltonian_gpu import calc_kb_factorization
from adm.scf.potential import calc_exc_vxc_lda_pz, calc_vloc
from adm.scf.stress_analytic import (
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
from adm.scf.stress_xc_spin import (
    calc_stress_flux_spin as calc_stress_flux_spin_kernel,
    calc_stress_gga_flux as calc_stress_gga_flux_kernel,
    calc_stress_xc_spin as calc_stress_xc_spin_kernel,
)

from .._guard import require_pwproj_a_route, require_pwproj_ready
from .._pwproj import session_mapping
from .._stress import _ewald_reciprocal_energy, core_radial_tables
from .pwproj import channel_count, species_kb_data, species_kb_rank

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


def _species_angular(
    angular_by_species: Sequence[NDArray[np.int32]], projectors: int, kappa: int
) -> NDArray:
    """物种 ``kappa`` 的角动量表守卫：单元素 list，长度须为该物种的投影子数（同 binding 逐物种槽）。"""
    species = [np.asarray(item, dtype=np.int32).reshape(-1) for item in angular_by_species]
    if len(species) != 1:
        raise ValueError(
            f"angular_by_species 必须是单元素 list（逐物种调核，物种 {int(kappa)}），"
            f"收到 {len(species)} 个"
        )
    if species[0].size != int(projectors):
        raise ValueError(
            f"angular_by_species[0] 长度必须为物种 {int(kappa)} 的 nproj（{int(projectors)}），"
            f"实际 {species[0].size}"
        )
    return species[0]


def _kb_overlap(values: NDArray[np.complex128], occupied: int, rank: int) -> NDArray[np.complex128]:
    """becp 形状守卫 ``(nb_occ, rank_κ)``（同 binding 的 ``kb_overlap_span``）。"""
    overlap = np.asarray(values, dtype=np.complex128)
    if overlap.shape != (int(occupied), int(rank)):
        raise ValueError(
            f"kb_overlap 形状必须为 (nb_occ, rank_κ) = ({int(occupied)}, {int(rank)})，"
            f"收到 {overlap.shape}"
        )
    return overlap


def _spin_pair(values: NDArray[np.float64], name: str) -> NDArray[np.float64]:
    """``(npt, 2)`` 每通道场（host numpy；GPU 轨的冻结 numpy 核在同一 host 数组上工作）。"""
    array = np.ascontiguousarray(np.asarray(values, dtype=np.float64))
    if array.ndim != 2 or array.shape[1] != 2:
        raise ValueError(f"{name} 的形状必须是 (npt, 2)，实际 {array.shape}")
    return array


def _cartesian_3(values: NDArray[np.float64], name: str) -> NDArray[np.float64]:
    """``(npt, 3)`` 三分量场。"""
    array = np.ascontiguousarray(np.asarray(values, dtype=np.float64))
    if array.ndim != 2 or array.shape[1] != 3:
        raise ValueError(f"{name} 的形状必须是 (npt, 3)，实际 {array.shape}")
    return array


def _spin_cartesian(values: NDArray[np.float64], name: str) -> NDArray[np.float64]:
    """``(npt, 2, 3)`` 每通道三分量场。"""
    array = np.ascontiguousarray(np.asarray(values, dtype=np.float64))
    if array.ndim != 3 or array.shape[1:] != (2, 3):
        raise ValueError(f"{name} 的形状必须是 (npt, 2, 3)，实际 {array.shape}")
    return array


def _to_host(workspace: GpuWorkspace, values: NDArray, dtype: object = np.float64) -> NDArray:
    """device 槽 → host numpy 副本（**显式** ``asnumpy``；禁 cupy 隐式转换，16c-4b 修复先例）。"""
    return np.asarray(workspace.cupy.asnumpy(values), dtype=dtype)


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
        """``None`` = 本 backend 的 Ewald 表**可增长**（GPU 轨 device staging，无预分配上界）。"""
        return None

    @property
    def stress_ewald_pair_capacity(self) -> int | None:
        """``None`` = pair 表可增长（同上）。"""
        return None

    @property
    def stress_projector_count(self) -> int:
        """物种 0 的投影子数（mapping 通道元数据；逐物种用 :meth:`stress_species_projector_count`）。"""
        workspace = self._workspace
        if workspace is None or not workspace.ready("forces") or not workspace.ready("pwproj"):
            return 0
        return channel_count(session_mapping(self), 0)

    @property
    def stress_radial_size(self) -> int:
        """物种 0 的径向网格点数（F 组径向表元数据；逐物种用 :meth:`stress_species_radial_size`）。"""
        workspace = self._workspace
        if workspace is None or not workspace.ready("forces") or not workspace.ready("pwproj"):
            return 0
        return int(workspace.pwproj_radial_sizes[0])

    @property
    def stress_nspecies(self) -> int:
        """``allocate_stress`` 的逐物种槽数（= ``allocate_forces`` 的物种数）。"""
        workspace = self._workspace
        if workspace is None or workspace.stress is None:
            return 0
        return int(len(workspace.stress.structure_factor))

    def _pwproj_species_meta(self, kappa: int, what: str) -> tuple[GpuWorkspace, object, int]:
        """F 组/mapping 计数槽守卫：不依赖 stress staging（元数据可先于 allocate_stress 查）。"""
        workspace = self._open_workspace()
        mapping = session_mapping(self)
        key = int(kappa)
        if not 0 <= key < int(mapping.ntyp):
            raise ValueError(f"{what} 的物种序号 {key} 越界（mapping ntyp = {mapping.ntyp}）")
        require_pwproj_ready(self.pwproj_ready, what)
        return workspace, mapping, key

    def stress_species_projector_count(self, kappa: int) -> int:
        """物种 ``kappa`` 的投影子数 ``nproj_κ``（mapping 通道元数据 ``Σ_l nrdl``，禁 D 槽反推）。"""
        _workspace, mapping, key = self._pwproj_species_meta(kappa, "stress_species_projector_count")
        return channel_count(mapping, key)

    def stress_species_radial_size(self, kappa: int) -> int:
        """物种 ``kappa`` 的径向网格点数 ``nmesh_κ``（F 组径向表元数据；各物种可不同长）。"""
        workspace, _mapping, key = self._pwproj_species_meta(kappa, "stress_species_radial_size")
        return int(workspace.pwproj_radial_sizes[key])

    def stress_species_kb_rank(self, kappa: int) -> int:
        """物种 ``kappa`` 的 KB 列秩（mapping 列块偏移差；``Σ_κ`` 恰为全系统 ``kb_rank``）。"""
        _workspace, mapping, key = self._pwproj_species_meta(kappa, "stress_species_kb_rank")
        return species_kb_rank(mapping, key)

    # ---- staging 视图访问器（device → host 显式桥；逐物种表带 kappa）----------------
    def stress_g_cart(self) -> NDArray[np.float64]:
        return self._stress_table("g_cart", 0, np.float64)

    def stress_g_squared(self) -> NDArray[np.float64]:
        return self._stress_table("g_squared", 0, np.float64)

    def stress_structure_factor(self, kappa: int = 0) -> NDArray[np.complex128]:
        return self._stress_table("structure_factor", kappa, np.complex128)

    def stress_vxc_g(self) -> NDArray[np.complex128]:
        return self._stress_table("vxc_g", 0, np.complex128)

    def stress_ewald_g_cart(self) -> NDArray[np.float64]:
        return self._stress_table("ewald_g_cart", 0, np.float64)

    def stress_ewald_g_squared(self) -> NDArray[np.float64]:
        return self._stress_table("ewald_g_squared", 0, np.float64)

    def stress_ewald_structure_factor(self) -> NDArray[np.complex128]:
        return self._stress_table("ewald_structure_factor", 0, np.complex128)

    def stress_pair_vectors(self) -> NDArray[np.float64]:
        return self._stress_table("pair_vectors", 0, np.float64)

    def stress_pair_distances(self) -> NDArray[np.float64]:
        return self._stress_table("pair_distances", 0, np.float64)

    def stress_pair_charge_products(self) -> NDArray[np.float64]:
        return self._stress_table("pair_charge_products", 0, np.float64)

    def stress_local_radial(self, kappa: int = 0) -> NDArray[np.float64]:
        return self._stress_table("local_radial", kappa, np.float64)

    def stress_core_radial(self, kappa: int = 0) -> NDArray[np.float64]:
        return self._stress_table("core_radial", kappa, np.float64)

    def stress_positions(self, kappa: int = 0) -> NDArray[np.float64]:
        return self._stress_table("positions", kappa, np.float64)

    def stress_valence_charge(self, kappa: int = 0) -> NDArray[np.float64]:
        return self._stress_table("valence_charge", kappa, np.float64)

    def stress_kb_coupling(self, kappa: int = 0) -> NDArray[np.float64]:
        return self._stress_table("kb_coupling", kappa, np.float64)

    # ---- staging 写点（Ewald/pair 表写前 ``count`` 行，表可增长）---------------------
    def push_stress_g_cart(self, values: NDArray[np.float64]) -> NDArray[np.float64]:
        """写 ``stress_g_cart()``（密度球内 G，Bohr⁻¹），返回写入的 host 副本。"""
        return self._stress_write("g_cart", 0, values, np.float64)

    def push_stress_g_squared(self, values: NDArray[np.float64]) -> NDArray[np.float64]:
        """写 ``stress_g_squared()``（``|G|²``，Bohr⁻²），返回写入的 host 副本。"""
        return self._stress_write("g_squared", 0, values, np.float64)

    def push_stress_structure_factor(
        self, values: NDArray[np.complex128], kappa: int = 0
    ) -> NDArray[np.complex128]:
        """写 ``stress_structure_factor(kappa)``（单位权重 ``S_κ(G)``），返回写入的 host 副本。"""
        return self._stress_write("structure_factor", kappa, values, np.complex128)

    def push_stress_vxc_g(self, values: NDArray[np.complex128]) -> NDArray[np.complex128]:
        """写 ``stress_vxc_g()``（**纯** ``v_xc(G)``，NLCC 项自变量），返回写入的 host 副本。"""
        return self._stress_write("vxc_g", 0, values, np.complex128)

    def push_stress_ewald_g_cart(self, values: NDArray[np.float64]) -> NDArray[np.float64]:
        """写 ``stress_ewald_g_cart()``（Ewald G 球；表按写值增长），返回写入的 host 副本。"""
        return self._stress_grow("ewald_g_cart", values)

    def push_stress_ewald_g_squared(self, values: NDArray[np.float64]) -> NDArray[np.float64]:
        """写 ``stress_ewald_g_squared()``（同上）。"""
        return self._stress_grow("ewald_g_squared", values)

    def push_stress_ewald_structure_factor(
        self, values: NDArray[np.complex128]
    ) -> NDArray[np.complex128]:
        """写 ``stress_ewald_structure_factor()``（电荷权重 ``S_Z``）。"""
        return self._stress_grow("ewald_structure_factor", values)

    def push_stress_pair_vectors(self, values: NDArray[np.float64]) -> NDArray[np.float64]:
        """写 ``stress_pair_vectors()``（Ewald pair 矢量）。"""
        return self._stress_grow("pair_vectors", values)

    def push_stress_pair_distances(self, values: NDArray[np.float64]) -> NDArray[np.float64]:
        """写 ``stress_pair_distances()``（pair 距离 r）。"""
        return self._stress_grow("pair_distances", values)

    def push_stress_pair_charge_products(
        self, values: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """写 ``stress_pair_charge_products()``（``Z_a·Z_b``）。"""
        return self._stress_grow("pair_charge_products", values)

    def push_stress_local_radial(
        self, values: NDArray[np.float64], kappa: int = 0
    ) -> NDArray[np.float64]:
        """写 ``stress_local_radial(kappa)``（物种 ``V_loc,κ(r)``，Hartree），返回写入的 host 副本。"""
        return self._stress_write("local_radial", kappa, values, np.float64)

    def push_stress_core_radial(
        self, values: NDArray[np.float64], kappa: int = 0
    ) -> NDArray[np.float64]:
        """写 ``stress_core_radial(kappa)``（物种 NLCC **体**密度 ``ρ_c,κ(r)``）。"""
        return self._stress_write("core_radial", kappa, values, np.float64)

    def push_stress_positions(
        self, kappa: int, values: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """写 ``stress_positions(kappa)``（物种原子子集 ``(natom_κ, 3)``，Bohr）。"""
        return self._stress_write("positions", kappa, values, np.float64)

    def push_stress_valence_charge(self, kappa: int, value: float) -> NDArray[np.float64]:
        """写 ``stress_valence_charge(kappa)``（``Z_κ`` 标量槽，长 1），返回写入的 host 副本。"""
        workspace, key = self._stress_slot(kappa)
        target = workspace.stress.valence_charge[key]
        target[0] = float(value)
        return _to_host(workspace, target, np.float64)

    def push_stress_kb_coupling(
        self, kappa: int, values: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """写 ``stress_kb_coupling(kappa)``（``D_κ`` 块，``rank_κ²`` 行主序）。"""
        return self._stress_write("kb_coupling", kappa, values, np.float64)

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
        kappa: int = 0,
    ) -> tuple[object, NDArray[np.float64]]:
        """⑤ KB 非局域单 k 项（物种 ``kappa``）；``kb_overlap`` = becp_κ ``(nb_occ, rank_κ)``。

        参考核无 becp 注入口（自己由 ``kb_p`` 重算），故这里把调用方值与重算值对照，不一致即
        ``ValueError``（不静默忽略）。重算只用**该物种**的原子子集/β/D_κ（与 ``kb_p`` 的物种-major
        列块同序），故物种间不串相位。
        """
        workspace, _staging = self._stress_context()
        key = self._check_ik(ik, "stress_nonlocal")
        slot = int(kappa)
        require_pwproj_ready(self.pwproj_ready, "stress_nonlocal")
        require_pwproj_a_route(self, "stress_nonlocal")
        occupied = _band_occupation(occupation, workspace.nband)
        angular = _species_angular(
            angular_by_species, self.stress_species_projector_count(slot), slot
        )
        overlap = _kb_overlap(kb_overlap, occupied.size, self.stress_species_kb_rank(slot))
        positions = _to_host(workspace, workspace.stress.slot("positions", slot), np.float64)
        kb_data = species_kb_data(
            workspace, session_mapping(self), angular, slot, positions
        )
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
        workspace, _staging = self._stress_context()
        workspace.require("setup")
        volume = float(self.volume)
        g_cart = self.stress_g_cart()
        rho_g = self._snapshot("rho_g")
        matrix = calc_stress_hartree_analytic(rho_g, g_cart, volume)
        internal = _hartree_energy(rho_g, g_cart, volume)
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

    def stress_local(
        self, local_energy: float, kappa: int = 0
    ) -> tuple[object, NDArray[np.float64]]:
        """④ 局域赝势全局项（物种 ``kappa``，``local_energy`` = **E_loc,κ**）；返回 (status, 6)。

        ``Z`` 取**该物种**的 ``stress_valence_charge(kappa)``（``V_loc,κ`` 的 ``G = 0`` 分量与
        ``E_loc,κ`` 同源）——禁取原子 0 的电荷（混合 Z 构型下是错值）。
        """
        workspace, _staging = self._stress_context()
        workspace.require("setup")
        slot = int(kappa)
        require_pwproj_ready(self.pwproj_ready, "stress_local")
        require_pwproj_a_route(self, "stress_local")
        volume = float(self.volume)
        mesh_r = _host(workspace, "pwproj_grid_radius", slot)
        mesh_rab = _host(workspace, "pwproj_grid_weights", slot)
        radial = self.stress_local_radial(slot)
        factor = self.stress_structure_factor(slot)
        charge = float(self.stress_valence_charge(slot).ravel()[0])
        table = _local_radial(
            {
                "grid_radius": mesh_r,
                "grid_weights": mesh_rab,
                "local_radial": radial,
                "valence_charge": charge,
            }
        )
        rho_g = self._snapshot("rho_g")
        g_cart = self.stress_g_cart()
        matrix = calc_stress_local_analytic(g_cart, rho_g, factor, table, volume)
        internal = _local_energy(
            g_cart, rho_g, factor, mesh_r, mesh_rab, radial, volume, charge
        )
        return self._stress_ok(), voigt(
            _diagonal_swap(matrix, local_energy, internal, volume, -1.0)
        )

    def stress_nlcc(
        self, nlcc_energy: float, kappa: int = 0
    ) -> tuple[object, NDArray[np.float64]]:
        """⑦ NLCC 芯密度全局项（实验性，物种 ``kappa``，``nlcc_energy`` = E_cc,κ）；返回 (status, 6)。"""
        workspace, _staging = self._stress_context()
        slot = int(kappa)
        require_pwproj_ready(self.pwproj_ready, "stress_nlcc")
        require_pwproj_a_route(self, "stress_nlcc")
        core = core_radial_tables(
            _host(workspace, "pwproj_grid_radius", slot),
            _host(workspace, "pwproj_grid_weights", slot),
            self.stress_core_radial(slot),
        )
        matrix = calc_stress_nlcc_analytic(
            self.stress_g_cart(),
            self.stress_vxc_g(),
            self.stress_structure_factor(slot),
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
        if g_rows > int(staging.ewald_g_cart.shape[0]):
            raise ValueError(
                f"g_count {g_rows} 超出 staging 表长 {int(staging.ewald_g_cart.shape[0])}"
                "（表由 init_stress_staging 按 ewald 参考填）"
            )
        if pair_rows > int(staging.pair_distances.size):
            raise ValueError(
                f"pair_count {pair_rows} 超出 staging 表长 {int(staging.pair_distances.size)}"
                "（表由 init_stress_staging 按 ewald 参考填）"
            )
        volume = float(self.volume)
        reference = {
            "alpha": float(staging.alpha),
            "g_cart": _to_host(workspace, staging.ewald_g_cart[:g_rows], np.float64).reshape(-1, 3),
            "g_squared": _to_host(workspace, staging.ewald_g_squared[:g_rows], np.float64),
            "s_ion": _to_host(workspace, staging.ewald_structure_factor[:g_rows], np.complex128),
            "pair_vectors": _to_host(workspace, staging.pair_vectors[:pair_rows], np.float64),
            "pair_distances": _to_host(workspace, staging.pair_distances[:pair_rows], np.float64),
            "pair_charge_products": _to_host(
                workspace, staging.pair_charge_products[:pair_rows], np.float64
            ),
            "total_charge": float(total_charge),
            "volume": volume,
        }
        matrix = calc_stress_ewald_analytic(reference)
        internal = _ewald_reciprocal_energy(reference)
        return self._stress_ok(), voigt(
            _diagonal_swap(matrix, ewald_reciprocal_energy, internal, volume, -1.0)
        )

    # ---- 自旋 / GGA 的 XC 三项（18f；三轨同形面，委托冻结的 numpy 参考核）-----------------
    def stress_xc_spin(
        self,
        exchange_correlation_energy: float,
        vxc_spin: NDArray[np.float64],
        rho_spin: NDArray[np.float64],
    ) -> tuple[object, NDArray[np.float64]]:
        """③′ 自旋 XC per-channel 对角项；``vxc_spin``/``rho_spin`` 形如 ``(npt, 2)``。

        ``npt`` 取场的点数（GPU 轨与 threads 同一离散测度定义）；数值走冻结的 numpy 参考核
        （与 C++ ``calc_stress_xc_spin`` 逐位同式，1e-12 级）。
        """
        self._stress_context()
        potential = _spin_pair(vxc_spin, "vxc_spin")
        density = _spin_pair(rho_spin, "rho_spin")
        if potential.shape != density.shape:
            raise ValueError(f"vxc_spin {potential.shape} 与 rho_spin {density.shape} 形状不符")
        matrix = calc_stress_xc_spin_kernel(
            float(exchange_correlation_energy), potential, density, float(self.volume),
            int(potential.shape[0]),
        )
        return self._stress_ok(), voigt(matrix)

    def stress_gga_flux(
        self, flux_cart: NDArray[np.float64], gradient_cart: NDArray[np.float64]
    ) -> tuple[object, NDArray[np.float64]]:
        """③″ GGA 通量项；``flux_cart``/``gradient_cart`` 形如 ``(npt, 3)``（冻结 numpy 核）。"""
        self._stress_context()
        matrix = calc_stress_gga_flux_kernel(
            _cartesian_3(flux_cart, "flux_cart"),
            _cartesian_3(gradient_cart, "gradient_cart"),
            int(np.asarray(flux_cart).shape[0]),
        )
        return self._stress_ok(), voigt(matrix)

    def stress_flux_spin(
        self, flux_spin: NDArray[np.float64], gradient_spin: NDArray[np.float64]
    ) -> tuple[object, NDArray[np.float64]]:
        """③‴ 自旋 GGA 交叉通道通量项；``flux_spin``/``gradient_spin`` 形如 ``(npt, 2, 3)``。"""
        self._stress_context()
        flux = _spin_cartesian(flux_spin, "flux_spin")
        gradient = _spin_cartesian(gradient_spin, "gradient_spin")
        if flux.shape != gradient.shape:
            raise ValueError(f"flux_spin {flux.shape} 与 gradient_spin {gradient.shape} 形状不符")
        matrix = calc_stress_flux_spin_kernel(flux, gradient, int(flux.shape[0]))
        return self._stress_ok(), voigt(matrix)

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

    def _stress_slot(self, kappa: int) -> tuple[GpuWorkspace, int]:
        """逐物种槽守卫：staging 已分配 且 ``kappa`` 落在 ``[0, nspecies)``（越界即 IndexError）。"""
        workspace = self._open_workspace()
        staging = self._stress_staging()
        key = int(kappa)
        if not 0 <= key < len(staging.structure_factor):
            raise IndexError(
                f"应力物种槽 {key} 越界（allocate_stress 定了 {len(staging.structure_factor)} 槽）"
            )
        return workspace, key

    def _stress_table(self, name: str, kappa: int, dtype: object) -> NDArray:
        """staging 表 → host numpy 副本（逐物种表按 ``kappa`` 取槽，共用表忽略之）。"""
        workspace = self._open_workspace()
        staging = self._stress_staging()
        return _to_host(workspace, staging.slot(name, kappa), dtype)

    def _stress_write(
        self, name: str, kappa: int, values: NDArray, dtype: object
    ) -> NDArray:
        """定长 staging 表的写入（形状须与表逐维相同；显式 ``cupy.asarray`` 下发）。"""
        workspace = self._open_workspace()
        target = self._stress_staging().slot(name, kappa)
        array = np.asarray(values, dtype=np.dtype(dtype))
        if array.shape != target.shape:
            raise ValueError(
                f"push_stress_{name} 的形状 {array.shape} 与 staging 表 {tuple(target.shape)} 不符"
            )
        target[...] = workspace.cupy.asarray(array)
        return array

    def _stress_grow(self, name: str, values: NDArray) -> NDArray:
        """可增长表（Ewald/pair）的写入：不够长就换同形新 device 数组，再覆盖前缀。

        同长的后续写入落在**同一块**数组上 ⇒ 早先取得的 device 槽仍看到新内容（threads 轨别名
        语义）；换表时 ``StressStaging`` 的该槽被替换（``vram_bytes`` 随之更新）。
        """
        workspace = self._open_workspace()
        staging = self._stress_staging()
        current = getattr(staging, name)
        array = np.asarray(values, dtype=current.dtype)
        if array.ndim != current.ndim or (
            array.ndim > 1 and array.shape[1:] != tuple(current.shape[1:])
        ):
            raise ValueError(
                f"push_stress_{name} 的形状 {array.shape} 与 staging 表 {tuple(current.shape)} 不符"
            )
        target = current
        if array.shape[0] > int(current.shape[0]):
            target = workspace.cupy.zeros(array.shape, dtype=current.dtype)
        if array.shape[0]:
            target[: array.shape[0]] = workspace.cupy.asarray(array)
        setattr(staging, name, target)
        return array


def _host(workspace: GpuWorkspace, name: str, index: int | None = None) -> NDArray:
    """驻留 device 槽 → host numpy 副本（冻结解析核吃 numpy；同 ``ViewAccessors`` 的快照口径）。"""
    return _to_host(workspace, workspace.array(name, index), np.float64)


def _local_energy(g_cart, rho_g, structure_factor, mesh_r, mesh_rab, local_radial, volume,
                  valence_charge) -> float:
    """``E_loc,κ = Ω·Re⟨ρ, V_loc,κ(G)·S_κ(G)⟩``（生产口径 ``_calc_energy_terms`` 的 ``vloc`` 逐物种分解）。

    ``V_loc,κ(G)`` 由冻结的 :func:`adm.scf.potential.calc_vloc` 给（含 ``G = 0`` 的 ``α_Z,κ`` 分量）——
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
