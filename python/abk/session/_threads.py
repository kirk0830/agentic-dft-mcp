"""threads 轨 Session：把 T010 驻留 scope + 9 热点核原语包成 backend-agnostic facade。

设计（ADR-0039 D1-D5）：
- Session 只持一个 `_core.binding.CpuCalculationContext`（RAII 驻留资源），**1:1 委托**：
  不新增数值、不做编排（暖启动旁路 / psi_init 选择 / 残差护栏比较留调用方）。
- 原语方法面 = transport-agnostic 契约；视图访问器是 threads 轨专属 affordance（模块 docstring）。
- 生命周期：`clean()` 后除 `setup()` 外的入口一律 RuntimeError；`setup()` 可重入（F7 重建链
  ⇒ 已 prepare 的组失效，须重 prepare；已导出的 numpy 视图自那时起悬垂——文档化借用契约）。
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from abk import _BUILD_HINT, _core

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

_CLOSED_MESSAGE = "Session 已 clean：驻留资源已释放，须重新 setup + prepare_* 后再用"


class Session:
    """threads 轨（in-process 多线程 FFTW/OpenBLAS）SCF 原语 facade。

    典型顺序：构造 → setup → prepare_eigensolve / prepare_kb / prepare_rho /
    prepare_potential / prepare_forces → 原语循环 → clean。

    参数：
        backend: 只有 "threads" 已实现（MPI/RPC 轨归 Stage M，ADR-0038/0039）。
        n_threads: 传给 FFTW 全局 planner 的线程数（进程一次初始化，T1 契约：多 session
            共享同一全局配置，后构造的 session 的取值不重新配置）。

    视图借用契约：任何返回 numpy 数组的访问器都是**零拷贝驻留视图**，其 base 链持有本
    session 的 scope（scope 不会因 Python 侧引用消失而释放）。但 `clean()`/`setup()`/
    `prepare_*` 会重建驻留缓冲，`accept_wfc`/`eigensolve`-OK 会奇偶换 wfc 指针 ⇒ 之后
    必须重新取视图，旧视图内容未定义。
    """

    def __init__(self, backend: str = "threads", n_threads: int = 1) -> None:
        if backend != "threads":
            raise NotImplementedError(
                f"backend={backend!r} 尚未实现：T4 只提供 in-process threads 轨；"
                "MPI/RPC 轨归 Stage M（ADR-0038:73 / ADR-0039:38），届时以 RPC 实现同一原语面"
            )
        if _core is None:
            raise ImportError(f"abk.session 需要 C++ 扩展 abk._core。构建方式：{_BUILD_HINT}")
        if n_threads < 1:
            raise ValueError(f"n_threads 至少为 1（收到 {n_threads}）")
        self._backend = backend
        self._n_threads = int(n_threads)
        self._closed = False
        self._context = _core.binding.CpuCalculationContext()
        self._context.init(self._n_threads)

    # ---- 生命周期 -----------------------------------------------------------------
    def setup(
        self,
        lattice: NDArray[np.float64],
        cutoff: float,
        k_cart: NDArray[np.float64],
    ) -> None:
        """备料一次：几何 → 两布局划分/映射/棒表 → FFT 工作区/plans → 场存储（可重入）。"""
        self._context.setup(lattice, cutoff, k_cart)
        self._closed = False

    def clean(self) -> None:
        """释放驻留资源；之后的原语/视图入口抛 RuntimeError（setup 可重新打开）。"""
        self._context.clean()
        self._closed = True

    def prepare_eigensolve(self, nband: int, expansion_factor: int) -> None:
        self._open_context().prepare_eigensolve(nband, expansion_factor)

    def prepare_kb(self, angular_momenta: NDArray[np.int32], natom: int) -> None:
        self._open_context().prepare_kb(angular_momenta, natom)

    def prepare_rho(self) -> None:
        self._open_context().prepare_rho()

    def prepare_potential(self) -> None:
        self._open_context().prepare_potential()

    def prepare_forces(
        self,
        natom: int,
        angular_by_species: Sequence[NDArray[np.int32]],
        radial_sizes: Sequence[int],
        presence: NDArray[np.uint8],
        species_index: NDArray[np.int32],
        cutoff_rho_hartree: float,
    ) -> None:
        self._open_context().prepare_forces(
            natom, angular_by_species, radial_sizes, presence, species_index, cutoff_rho_hartree
        )

    # ---- 9 热点核原语（transport-agnostic 契约面）----------------------------------
    def eigensolve(
        self,
        ik: int,
        nband: int,
        energy_tolerance: float,
        max_iterations: int,
        expansion_factor: int,
        max_subspace: int,
    ) -> tuple[object, NDArray[np.bool_], int]:
        """一次 block Davidson；返回 (status, converged[nband], niter)。**仅 OK 时内部已 accept**。"""
        return self._open_context().eigensolve(
            ik, nband, energy_tolerance, max_iterations, expansion_factor, max_subspace
        )

    def hpsi(self, ik: int, psi: NDArray[np.complex128], result: NDArray[np.complex128]) -> None:
        """result ← H·psi（两者 (nband, ng_w(ik)) complex128 C 连续，不得别名）。"""
        self._open_context().hpsi(ik, psi, result)

    def rayleigh_ritz(
        self, ik: int, nband: int
    ) -> tuple[object, NDArray[np.float64], NDArray[np.float64], NDArray[np.complex128]]:
        """一次子空间 RR（hpsi 须先由 hpsi(ik, wfc(ik), hpsi_apply(ik)) 填好）；不自动 accept。"""
        return self._open_context().rayleigh_ritz(ik, nband)

    def accept_wfc(self, ik: int) -> None:
        """把 wfc_back(ik) 提升为 front（换指针）；之后 wfc(ik) 视图须重取。"""
        self._open_context().accept_wfc(ik)

    def rho_from_wfc(
        self,
        ik: int,
        wfc_borrowed: NDArray[np.complex128],
        occupation: NDArray[np.float64],
    ) -> None:
        """单 k 价密度覆盖写 rho_grid()；wfc_borrowed 典型 = wfc(ik)[:nb_occ] 零拷切片。"""
        self._open_context().rho_from_wfc(ik, wfc_borrowed, occupation)

    def potential_grid(self) -> None:
        """三势 assembly：V(r) ← V_H(G) + V_loc(G) + V_xc(r)（全驻留，无参数）。"""
        self._open_context().potential_grid()

    def grid_to_g(
        self, field_grid: NDArray[np.complex128], field_g: NDArray[np.complex128]
    ) -> None:
        """density 布局实空间 → 倒空间（典型 rho_complex() → rho_g()）。"""
        self._open_context().grid_to_g(field_grid, field_g)

    def g_to_grid(
        self, field_g: NDArray[np.complex128], field_grid: NDArray[np.complex128]
    ) -> None:
        """density 布局倒空间 → 实空间（典型 rho_g() → rho_complex()）。"""
        self._open_context().g_to_grid(field_g, field_grid)

    def forces(
        self,
        species_index: NDArray[np.int32],
        angular_by_species: Sequence[NDArray[np.int32]],
        presence: NDArray[np.uint8],
        occupations_by_k: Sequence[NDArray[np.float64]],
        kweights: NDArray[np.float64],
        alpha: float,
    ) -> tuple[object, NDArray[np.float64]]:
        """总 Hellmann-Feynman 力；返回 (status, force_result[natom, 3] Hartree/Bohr)。"""
        return self._open_context().forces(
            species_index, angular_by_species, presence, occupations_by_k, kweights, alpha
        )

    # ---- 标量访问器 ---------------------------------------------------------------
    @property
    def backend(self) -> str:
        return self._backend

    @property
    def n_threads(self) -> int:
        return self._n_threads

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def ngrid_x(self) -> int:
        return self._context.ngrid_x

    @property
    def ngrid_y(self) -> int:
        return self._context.ngrid_y

    @property
    def ngrid_z(self) -> int:
        return self._context.ngrid_z

    @property
    def volume(self) -> float:
        return self._context.volume

    @property
    def nk(self) -> int:
        return self._context.nk

    @property
    def nband(self) -> int:
        return self._context.nband

    @property
    def expansion_factor(self) -> int:
        return self._context.expansion_factor

    @property
    def kb_rank(self) -> int:
        return self._context.kb_rank

    @property
    def nplane_local(self) -> int:
        return self._context.nplane_local

    @property
    def ng_local_density(self) -> int:
        return self._context.ng_local_density

    @property
    def setup_done(self) -> bool:
        return self._context.setup_done

    @property
    def eigensolve_ready(self) -> bool:
        return self._context.eigensolve_ready

    @property
    def kb_ready(self) -> bool:
        return self._context.kb_ready

    @property
    def rho_ready(self) -> bool:
        return self._context.rho_ready

    @property
    def potential_ready(self) -> bool:
        return self._context.potential_ready

    @property
    def forces_ready(self) -> bool:
        return self._context.forces_ready

    @property
    def forces_natom(self) -> int:
        return self._context.forces_natom

    @property
    def forces_nspecies(self) -> int:
        return self._context.forces_nspecies

    @property
    def forces_cutoff_rho_hartree(self) -> float:
        return self._context.forces_cutoff_rho_hartree

    # ---- 对象访问器（复用已绑类型，threads 轨可直达）-------------------------------
    @property
    def comm(self) -> object:
        return self._context.comm

    @property
    def partition_wave(self) -> object:
        return self._context.partition_wave

    @property
    def partition_density(self) -> object:
        return self._context.partition_density

    def map_wave(self, ik: int) -> object:
        return self._open_context().map_wave(ik)

    def map_density(self) -> object:
        return self._open_context().map_density()

    # ---- 零拷贝驻留视图（threads 轨专属 affordance）-------------------------------
    def reciprocal(self) -> NDArray[np.float64]:
        return self._open_context().reciprocal()

    def lattice(self) -> NDArray[np.float64]:
        return self._open_context().lattice()

    def stick_columns_wave(self) -> NDArray[np.int32]:
        return self._open_context().stick_columns_wave()

    def stick_columns_density(self) -> NDArray[np.int32]:
        return self._open_context().stick_columns_density()

    def wfc(self, ik: int) -> NDArray[np.complex128]:
        return self._open_context().wfc(ik)

    def wfc_back(self, ik: int) -> NDArray[np.complex128]:
        return self._open_context().wfc_back(ik)

    def evals(self, ik: int) -> NDArray[np.float64]:
        return self._open_context().evals(ik)

    def hpsi_apply(self, ik: int) -> NDArray[np.complex128]:
        return self._open_context().hpsi_apply(ik)

    def kinetic(self, ik: int) -> NDArray[np.float64]:
        return self._open_context().kinetic(ik)

    def g_shifted(self, ik: int) -> NDArray[np.float64]:
        return self._open_context().g_shifted(ik)

    def kb_p(self, ik: int) -> NDArray[np.complex128]:
        return self._open_context().kb_p(ik)

    def kb_c(self) -> NDArray[np.float64]:
        return self._open_context().kb_c()

    def rho_grid(self) -> NDArray[np.float64]:
        return self._open_context().rho_grid()

    def rho_complex(self) -> NDArray[np.complex128]:
        return self._open_context().rho_complex()

    def rho_g(self) -> NDArray[np.complex128]:
        return self._open_context().rho_g()

    def potential_grid_field(self) -> NDArray[np.complex128]:
        """驻留实空间势 V(r)（`potential_grid()` 是 assembly 原语，故本访问器带 _field 后缀）。"""
        return self._open_context().potential_grid_field()

    def vh_g(self) -> NDArray[np.complex128]:
        return self._open_context().vh_g()

    def vloc_g(self) -> NDArray[np.complex128]:
        return self._open_context().vloc_g()

    def vxc_grid(self) -> NDArray[np.float64]:
        return self._open_context().vxc_grid()

    def vxc_complex(self) -> NDArray[np.complex128]:
        return self._open_context().vxc_complex()

    def vxc_g(self) -> NDArray[np.complex128]:
        return self._open_context().vxc_g()

    def positions(self) -> NDArray[np.float64]:
        return self._open_context().positions()

    def charges(self) -> NDArray[np.float64]:
        return self._open_context().charges()

    def beta_radial(self, kappa: int) -> NDArray[np.float64]:
        return self._open_context().beta_radial(kappa)

    def projector_coupling(self, kappa: int) -> NDArray[np.float64]:
        return self._open_context().projector_coupling(kappa)

    def grid_radius(self, kappa: int) -> NDArray[np.float64]:
        return self._open_context().grid_radius(kappa)

    def grid_weights(self, kappa: int) -> NDArray[np.float64]:
        return self._open_context().grid_weights(kappa)

    def vloc_form_factor(self, kappa: int) -> NDArray[np.complex128]:
        return self._open_context().vloc_form_factor(kappa)

    def core_form_factor(self, kappa: int) -> NDArray[np.complex128]:
        return self._open_context().core_form_factor(kappa)

    # ---- 内部 ---------------------------------------------------------------------
    def _open_context(self) -> Any:
        if self._closed:
            raise RuntimeError(_CLOSED_MESSAGE)
        return self._context
