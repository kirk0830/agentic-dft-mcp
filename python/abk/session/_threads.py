"""threads 轨 Session：把 T010 驻留 scope + 9 热点核原语包成 backend-agnostic 原语面。

设计（ADR-0039 D1-D5、ADR-0041 D7/F7/F-SEAM）：
- ``ThreadsSession`` 只持一个 `_core.binding.CpuCalculationContext`（RAII 驻留资源），**1:1 委托**：
  不新增数值、不做编排（暖启动旁路 / psi_init 选择 / 残差护栏比较留调用方）。
- 原语方法面 = transport-agnostic 契约；视图访问器是 threads 轨专属 affordance（模块 docstring）。
- 生命周期：`clean()` 后除 `setup()` 外的入口一律 RuntimeError；`setup()` 可重入（F7 重建链
  ⇒ 已 prepare 的组失效，须重 prepare；已导出的 numpy 视图自那时起悬垂——文档化借用契约）。
- **seam 两段（ADR-0041 D7）**：① 4 个热点的**输出操作数**收 ``None`` 哨兵 ⇒ 驻留默认视图
  （与 server 同语义：HPSI ``wfc front → hpsi_apply`` / GRID_TO_G ``rho_complex → rho_g`` /
  G_TO_GRID ``rho_g → rho_complex`` / RHO_FROM_WFC ``wfc front 前 nb_occ 行``）；② 非热点写点
  一律走 ``push_X(ik, values)`` 而非 ``view[:] = values``——threads 的 push 就是零拷贝视图写，
  MPI 轨的同名方法在 M3b 里换成 scatterv。**公式零改（F-SEAM）**：两种写形态数值逐位相同。
- 公开入口仍是 :class:`abk.session.Session`（facade，逐方法委托到本类）；``Session`` 这个名字
  在本模块保留为别名（``tools/benchmark/timing.py`` 以 monkeypatch ``_threads.Session`` 计时）。
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from abk import _BUILD_HINT, _core

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

_CLOSED_MESSAGE = "Session 已 clean：驻留资源已释放，须重新 setup + allocate_* 后再用"


def _write(view: Any, values: Any) -> Any:
    """把 ``values`` 写进驻留视图（零拷贝）并返回该视图——threads 轨 push 的返回契约。"""
    view[:] = values
    return view


class ThreadsSession:
    """threads 轨（in-process 多线程 FFTW/OpenBLAS）SCF 原语面。

    典型顺序：构造 → setup → allocate_eigensolve / allocate_kb / allocate_rho /
    allocate_potential / allocate_forces → 原语循环 → clean。

    参数：
        backend: 只有 "threads" 已实现（MPI/RPC 轨归 Stage M M3b，ADR-0038/0039）。
        n_threads: 传给 FFTW 全局 planner 的线程数（进程一次初始化，T1 契约：多 session
            共享同一全局配置，后构造的 session 的取值不重新配置）。

    视图借用契约：任何返回 numpy 数组的访问器都是**零拷贝驻留视图**，其 base 链持有本
    session 的 scope（scope 不会因 Python 侧引用消失而释放）。但 `clean()`/`setup()`/
    `allocate_*` 会重建驻留缓冲，`accept_wfc`/`eigensolve`-OK 会奇偶换 wfc 指针 ⇒ 之后
    必须重新取视图，旧视图内容未定义。`push_X` 写的是**同样这些视图**，故同样适用借用契约。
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

    def allocate_eigensolve(self, nband: int, expansion_factor: int) -> None:
        """eigensolve 组预分配（C++ 侧方法名仍为 ``prepare_eigensolve``，此处只是 Python 名）。"""
        self._open_context().prepare_eigensolve(nband, expansion_factor)

    def allocate_kb(self, angular_momenta: NDArray[np.int32], natom: int) -> None:
        """KB 组预分配（C++ ``prepare_kb``）：列秩 = ``natom · Σ_l channel_l·(2l+1)``。"""
        self._open_context().prepare_kb(angular_momenta, natom)

    def allocate_rho(self) -> None:
        """ρ 组预分配（C++ ``prepare_rho``）：``rho_complex`` 复数加宽缓冲。"""
        self._open_context().prepare_rho()

    def allocate_potential(self) -> None:
        """三势组预分配（C++ ``prepare_potential``）：``vh_g``/``vloc_g``/``vxc_grid`` + scratch。"""
        self._open_context().prepare_potential()

    def allocate_forces(
        self,
        natom: int,
        angular_by_species: Sequence[NDArray[np.int32]],
        radial_sizes: Sequence[int],
        presence: NDArray[np.uint8],
        species_index: NDArray[np.int32],
        cutoff_rho_hartree: float,
    ) -> None:
        """力的 D-staging 组预分配（C++ ``prepare_forces``）：位置/电荷/逐物种 ragged 表。"""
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

    def hpsi(
        self,
        ik: int,
        psi: NDArray[np.complex128] | None = None,
        result: NDArray[np.complex128] | None = None,
    ) -> None:
        """result ← H·psi（两者 (nband, ng_w(ik)) complex128 C 连续，不得别名）。

        ``psi=None`` ⇒ 驻留 ``wfc(ik)``（front）；``result=None`` ⇒ 驻留 ``hpsi_apply(ik)``
        （M2c HPSI 的 None 哨兵语义，threads 轨零跨界同形）。
        """
        context = self._open_context()
        context.hpsi(
            ik,
            self.wfc(ik) if psi is None else psi,
            self.hpsi_apply(ik) if result is None else result,
        )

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
        wfc_borrowed: NDArray[np.complex128] | None = None,
        occupation: NDArray[np.float64] | None = None,
    ) -> None:
        """单 k 价密度覆盖写 rho_grid()；wfc_borrowed 典型 = wfc(ik)[:nb_occ] 零拷切片。

        ``wfc_borrowed=None`` ⇒ 驻留 ``wfc(ik)[: nb_occ]``（nb_occ = ``occupation.size``，
        M2c RHO_FROM_WFC 的 None 哨兵语义）；``occupation`` 仍是显式入参（None 时 TypeError）。
        """
        context = self._open_context()
        if occupation is None:
            raise TypeError("rho_from_wfc 需要 occupation（None 只放宽 wfc_borrowed 操作数）")
        if wfc_borrowed is None:
            wfc_borrowed = self.wfc(ik)[: len(occupation)]
        context.rho_from_wfc(ik, wfc_borrowed, occupation)

    def potential_grid(self) -> None:
        """三势 assembly：V(r) ← V_H(G) + V_loc(G) + V_xc(r)（全驻留，无参数）。"""
        self._open_context().potential_grid()

    def grid_to_g(
        self,
        field_grid: NDArray[np.complex128] | None = None,
        field_g: NDArray[np.complex128] | None = None,
    ) -> None:
        """density 布局实空间 → 倒空间（典型 rho_complex() → rho_g()）。

        两操作数均可传 ``None`` ⇒ 驻留 ``rho_complex()`` / ``rho_g()``（M2c GRID_TO_G 的
        None 哨兵语义）。
        """
        context = self._open_context()
        context.grid_to_g(
            self.rho_complex() if field_grid is None else field_grid,
            self.rho_g() if field_g is None else field_g,
        )

    def g_to_grid(
        self,
        field_g: NDArray[np.complex128] | None = None,
        field_grid: NDArray[np.complex128] | None = None,
    ) -> None:
        """density 布局倒空间 → 实空间（典型 rho_g() → rho_complex()）。

        两操作数均可传 ``None`` ⇒ 驻留 ``rho_g()`` / ``rho_complex()``（与 M2c G_TO_GRID
        同一默认口径）。
        """
        context = self._open_context()
        context.g_to_grid(
            self.rho_g() if field_g is None else field_g,
            self.rho_complex() if field_grid is None else field_grid,
        )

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

    # ---- push 写点（ADR-0041 D7 seam：threads push = 零拷贝视图写，返回写入的视图）--------
    # 为什么有这一层：非热点原语（_staging/_reduce/_warmstart/_reference）原先直接
    # ``session.X(ik)[:] = values``；MPI 轨没有可写的远端视图，写必须是一次显式 push（scatterv）。
    # 故写点统一成 ``session.push_X(ik, values)``：threads 的实现就是"取视图 + 整片赋值"，数值
    # 逐位相同（F-SEAM 公式零改），调用侧只换形态不换公式。
    def push_g_shifted(self, ik: int, values: NDArray[np.float64]) -> NDArray[np.float64]:
        """写 ``g_shifted(ik)``（G+k 三元组），返回写入的视图。"""
        return _write(self.g_shifted(ik), values)

    def push_kinetic(self, ik: int, values: NDArray[np.float64]) -> NDArray[np.float64]:
        """写 ``kinetic(ik)``（|G+k|²/2），返回写入的视图。"""
        return _write(self.kinetic(ik), values)

    def push_kb_p(self, ik: int, values: NDArray[np.complex128]) -> NDArray[np.complex128]:
        """写 ``kb_p(ik)``（KB 投影子），返回写入的视图。"""
        return _write(self.kb_p(ik), values)

    def push_kb_c(self, values: NDArray[np.float64]) -> NDArray[np.float64]:
        """写 ``kb_c()``（KB 耦合块对角），返回写入的视图。"""
        return _write(self.kb_c(), values)

    def push_beta_radial(self, kappa: int, values: NDArray[np.float64]) -> NDArray[np.float64]:
        """写 ``beta_radial(kappa)``（物种 κ 的 β 径向 ragged flat 表），返回写入的视图。"""
        return _write(self.beta_radial(kappa), values)

    def push_projector_coupling(
        self, kappa: int, values: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """写 ``projector_coupling(kappa)``（``D_ij``），返回写入的视图。"""
        return _write(self.projector_coupling(kappa), values)

    def push_grid_radius(self, kappa: int, values: NDArray[np.float64]) -> NDArray[np.float64]:
        """写 ``grid_radius(kappa)``（径向网格 r），返回写入的视图。"""
        return _write(self.grid_radius(kappa), values)

    def push_grid_weights(self, kappa: int, values: NDArray[np.float64]) -> NDArray[np.float64]:
        """写 ``grid_weights(kappa)``（径向求积权重 r·Δr），返回写入的视图。"""
        return _write(self.grid_weights(kappa), values)

    def push_vloc_form_factor(
        self, kappa: int, values: NDArray[np.complex128]
    ) -> NDArray[np.complex128]:
        """写 ``vloc_form_factor(kappa)``（本地赝势形状因子），返回写入的视图。"""
        return _write(self.vloc_form_factor(kappa), values)

    def push_core_form_factor(
        self, kappa: int, values: NDArray[np.complex128]
    ) -> NDArray[np.complex128]:
        """写 ``core_form_factor(kappa)``（NLCC 芯形状因子），返回写入的视图。"""
        return _write(self.core_form_factor(kappa), values)

    def push_rho_complex(self, values: NDArray[np.complex128]) -> NDArray[np.complex128]:
        """写 ``rho_complex()``（实空间密度 FFT 缓冲），返回写入的视图。"""
        return _write(self.rho_complex(), values)

    def push_rho_grid(self, values: NDArray[np.float64]) -> NDArray[np.float64]:
        """写 ``rho_grid()``（实空间价密度），返回写入的视图。"""
        return _write(self.rho_grid(), values)

    def push_vh_g(self, values: NDArray[np.complex128]) -> NDArray[np.complex128]:
        """写 ``vh_g()``（Hartree 势 G 空间），返回写入的视图。"""
        return _write(self.vh_g(), values)

    def push_vloc_g(self, values: NDArray[np.complex128]) -> NDArray[np.complex128]:
        """写 ``vloc_g()``（本地赝势 G 空间），返回写入的视图。"""
        return _write(self.vloc_g(), values)

    def push_vxc_grid(self, values: NDArray[np.float64]) -> NDArray[np.float64]:
        """写 ``vxc_grid()``（XC 势实空间），返回写入的视图。"""
        return _write(self.vxc_grid(), values)

    def push_wfc(self, ik: int, values: NDArray[np.complex128]) -> NDArray[np.complex128]:
        """写 ``wfc(ik)``（front 波函数系数），返回写入的视图。"""
        return _write(self.wfc(ik), values)

    def push_evals(self, ik: int, values: NDArray[np.float64]) -> NDArray[np.float64]:
        """写 ``evals(ik)``（本征值），返回写入的视图。"""
        return _write(self.evals(ik), values)

    def push_positions(self, values: NDArray[np.float64]) -> NDArray[np.float64]:
        """写 ``positions()``（原子位置 Bohr），返回写入的视图。"""
        return _write(self.positions(), values)

    def push_charges(self, values: NDArray[np.float64]) -> NDArray[np.float64]:
        """写 ``charges()``（逐原子价电荷），返回写入的视图。"""
        return _write(self.charges(), values)

    # ---- 内部 ---------------------------------------------------------------------
    def _open_context(self) -> Any:
        if self._closed:
            raise RuntimeError(_CLOSED_MESSAGE)
        return self._context


#: 旧名别名（ADR-0041 F7）：``tools/benchmark/timing.py`` 以 monkeypatch ``_threads.Session``
#: 的方法做计时包装，删掉这个名字会静默废掉 T6/M4 harness 的 C++ 驻留计时。公开入口是
#: :class:`abk.session.Session`（facade），本别名只服务 monkeypatch/类型注解。
Session = ThreadsSession
