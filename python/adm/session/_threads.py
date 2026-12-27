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
- 公开入口仍是 :class:`adm.session.Session`（facade，逐方法委托到本类）；``Session`` 这个名字
  在本模块保留为别名（``tools/benchmark/timing.py`` 以 monkeypatch ``_threads.Session`` 计时）。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from adm import _BUILD_HINT, _core
from adm.scf.davidson import DEFAULT_RESIDUAL_TOLERANCE

from ._box_hpsi import dispatch_threads_eigensolve, dispatch_threads_hpsi
from ._box_cache import BoxCacheOps
from ._box_coupling import BoxCouplingOps
from ._box_fft import BoxFftOps
from ._box_spectral import BoxSpectralOps
from ._boxes import BoxOps, bump_positions_version, reset_box_versions, reset_positions_version
from ._expression import ExpressionOps, OperatorExpression
from ._guard import require_pwproj_a_route, require_pwproj_ready, require_stress_entry
from ._kb_blocks import KbBlockOps
from ._potential_group import note_potential_grid, note_potential_write, reset_potential_slot, reset_potential_state, reset_potential_versions
from ._psinkr import PsinkrOps, bump_wfc_version, record_eigensolve_status, record_wfc_reset
from ._pwproj import PwprojOps, record_species_meta
from ._threads_stress import ThreadsStressOps
from ._vloc_lr import VlocLrOps, record_vloc_g_write

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    import numpy as np
    from numpy.typing import NDArray

_CLOSED_MESSAGE = "Session 已 clean：驻留资源已释放，须重新 setup + allocate_* 后再用"


def _write(view: Any, values: Any) -> Any:
    """把 ``values`` 写进驻留视图（零拷贝）并返回**只读**视图——threads 轨 push 的返回契约。

    写入在本 helper 内完成（内部合法写句柄，ADR-0072 D5：对外递出的驻留视图一律只读）；
    返回前收口 writeable，故 push 返回值不能再被就地改写。
    """
    view[:] = values
    view.setflags(write=False)
    return view


class ThreadsSession(
    ExpressionOps,
    ThreadsStressOps,
    KbBlockOps,
    PwprojOps,
    BoxOps, BoxCacheOps, BoxCouplingOps,
    BoxFftOps, BoxSpectralOps,
    PsinkrOps,
    VlocLrOps,
):
    """threads 轨（in-process 多线程 FFTW/OpenBLAS）SCF 原语面。

    典型顺序：构造 → setup → allocate_eigensolve / allocate_kb / allocate_rho /
    allocate_potential / allocate_forces → 原语循环 → clean。

    参数：
        backend: 只有 "threads" 已实现（MPI/RPC 轨归 Stage M M3b，ADR-0038/0039）。
        n_threads: 传给 FFTW 全局 planner 的线程数（进程一次初始化，T1 契约：多 session
            共享同一全局配置，后构造的 session 的取值不重新配置）。

    视图借用契约：任何返回 numpy 数组的访问器都是**零拷贝驻留视图**，其 base 链持有本
    session 的 scope（scope 不会因 Python 侧引用消失而释放）。**对外递出恒只读**
    （ADR-0072 D5）：就地写物理上抛 ``ValueError``，写必须经 ``push_X``（写在本 helper 内完成，
    返回值同样是只读视图）。但 `clean()`/`setup()`/`allocate_*` 会重建驻留缓冲，
    `accept_wfc`/`eigensolve`-OK 会奇偶换 wfc 指针 ⇒ 之后必须重新取视图，旧视图内容未定义。
    """

    def __init__(self, backend: str = "threads", n_threads: int = 1) -> None:
        if backend != "threads":
            raise NotImplementedError(
                f"backend={backend!r} 尚未实现：T4 只提供 in-process threads 轨；"
                "MPI/RPC 轨归 Stage M（ADR-0038:73 / ADR-0039:38），届时以 RPC 实现同一原语面"
            )
        if _core is None:
            raise ImportError(f"adm.session 需要 C++ 扩展 adm._core。构建方式：{_BUILD_HINT}")
        if n_threads < 1:
            raise ValueError(f"n_threads 至少为 1（收到 {n_threads}）")
        self._backend = backend
        self._n_threads = int(n_threads)
        self._closed = False
        self._context = _core.binding.CpuCalculationContext()
        self._context.init(self._n_threads)
        # 算符表达式是会话状态（type-register T018）：默认 `[K, Vloc, Vh, Vxc, KB]`，惰性。
        self._expression = OperatorExpression()
        # 两轮自定义项协议的 pending 态（wave-9/20c）：至多一个，第二段提交后清空。
        self._expression_pending: dict[str, object] | None = None
        # 写点记录槽（wave-23/C5；参照 MPI 先例，小摘要/3×natom 快照，不存 npt 镜像）：
        # vloc_lr 消费守卫已读记录摘要/positions_version（C6a 事件化）；盒守卫（declaration/
        # box_geometry/sphere）消费版本槽同型住 owner 小 dict（``_box_versions``，C6b，惰性建）。
        self._positions_snapshot: NDArray[np.float64] | None = None
        self._vloc_g_fingerprint: str | None = None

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
        self._positions_snapshot = None
        self._vloc_g_fingerprint = None
        reset_positions_version(self)
        reset_box_versions(self)  # 盒守卫三计数器作废（与盒就绪位同位；allocate_forces/potential 不作废）
        reset_potential_state(self)  # 势写点三版本 + 势组会话槽作废（C7/ADR-0074；与盒就绪位同位防 ABA）
        record_wfc_reset(self)

    def clean(self) -> None:
        """释放驻留资源；之后的原语/视图入口抛 RuntimeError（setup 可重新打开）。"""
        self._context.clean()
        self._closed = True
        self._positions_snapshot = None
        self._vloc_g_fingerprint = None
        reset_positions_version(self)
        reset_box_versions(self)  # 盒守卫三计数器作废（与盒就绪位同位）
        reset_potential_state(self)  # 势写点三版本 + 势组会话槽作废
        record_wfc_reset(self)

    def allocate_eigensolve(self, nband: int, expansion_factor: int) -> None:
        """eigensolve 组预分配（C++ 侧方法名仍为 ``prepare_eigensolve``，此处只是 Python 名）。"""
        self._open_context().prepare_eigensolve(nband, expansion_factor)
        record_wfc_reset(self)

    def allocate_kb(self, angular_momenta: NDArray[np.int32], natom: int) -> None:
        """KB 组预分配（C++ ``prepare_kb``）：列秩 = ``natom · Σ_l channel_l·(2l+1)``。"""
        self._open_context().prepare_kb(angular_momenta, natom)

    def allocate_rho(self) -> None:
        """ρ 组预分配（C++ ``prepare_rho``）：``rho_complex`` 复数加宽缓冲。"""
        self._open_context().prepare_rho()

    def allocate_potential(self) -> None:
        """三势组预分配（C++ ``prepare_potential``）：``vh_g``/``vloc_g``/``vxc_grid`` + scratch。"""
        self._open_context().prepare_potential()
        self._vloc_g_fingerprint = None  # vloc_g 槽重建（零初始化）⇒ 写点指纹记录作废
        reset_potential_versions(self, ("vh", "vxc"))  # vh_g/vxc_grid 槽重建零初始化 ⇒ 版本作废
        reset_potential_slot(self)  # 势组会话槽作废（C7/ADR-0074）

    def allocate_forces(
        self,
        natom: int,
        angular_by_species: Sequence[NDArray[np.int32]],
        radial_sizes: Sequence[int],
        presence: NDArray[np.uint8],
        species_index: NDArray[np.int32],
        cutoff_rho_hartree: float,
    ) -> None:
        """力的 D-staging 组预分配（C++ ``prepare_forces``）：位置/电荷/逐物种 ragged 表。

        同时把 ``species_index`` 的聚簇序小元数据记到 Python session 层（25f-2）：``init_pwproj_tables``
        构建 ``AtomicRadialFlattenedMapping`` 时用它校验原子聚簇前提（C++ 不驻留该数组）。
        """
        record_species_meta(self, species_index, natom, len(angular_by_species), presence=presence)
        self._open_context().prepare_forces(natom, angular_by_species, radial_sizes, presence,
                                            species_index, cutoff_rho_hartree)
        self._positions_snapshot = None  # 新 forces 槽位（positions 须重新写点）
        reset_positions_version(self)  # 版本槽与快照同位作废（回退分支承接）

    def allocate_stress(self, alpha: float) -> None:
        """应力的 E-staging 组预分配（C++ ``prepare_stress``）——**只 own 存储**，内容由 Python 填。

        ``alpha``（Bohr⁻²）是 Ewald 分裂参数：只用于 pair 列表容量上界，并驻留供 Ewald 项复用
        （参考胞选定后视为常数，不随应变重选，否则会多出 ∂α/∂ε 项）。须 setup +
        ``allocate_eigensolve`` + ``allocate_kb`` + ``allocate_forces`` 之后（应力与力共享同一份
        UPF 表/positions/charges，只在最后一层微分分叉）。逐物种槽位数取自 ``allocate_forces``
        的物种数（多物种逐物种调核的循环在 Python 驱动层，本层不做任何求和）。

        **F 组径向表（25d-3b / 25e-3b）**：threads 轨应力径向表消费 pwproj F 组，故固定调用序
        ``allocate_forces`` → ``allocate_pwproj``（或经 ``init_pwproj_tables``）→
        ``allocate_stress``；逐物种槽位计数取自 F 组（nmesh_κ/nproj_κ）。25e-3b 删 D 径向四槽后
        反推兜底退役 ⇒ 未 ``allocate_pwproj`` 即报错（C++ ``prepare_stress`` 断言兜底）。
        """
        context = self._open_context()
        require_pwproj_ready(bool(context.pwproj_ready), "allocate_stress")
        context.prepare_stress(float(alpha), int(context.forces_nspecies))

    # ---- 9 热点核原语（transport-agnostic 契约面）----------------------------------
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

        ``status`` ∈ ``{OK, NOT_CONVERGED, RANK_DEFICIENT, ...}``：**OK 与 NOT_CONVERGED 都在
        内部已 accept**（末轮 Ritz 矢量是有效最佳估计，``NOT_CONVERGED`` 只是如实标志，
        ``converged``/``residual_norms`` 如实）；其余非 OK 保持 front 不动、结果不可信。
        ``residual_tolerance`` = 逐带真残差范数阈值（Hartree，ADR-0083 D1/D10）；首轮只接受残差 ~0
        （``FIRST_ROUND_EXACT_NORM``＝精确本征基，D13），第二轮起才是残差安全网 + |Δε| 精度门。

        ``hpsi_ready``（可选提示，语义见 :meth:`adm.session.Session.eigensolve`）：**本轨忽略它、
        照常重算首轮 ``Hψ``（＝既有行为）**——C++ 本征核自己算 ``Hψ``，没有消费宿主驻留
        ``hpsi_apply`` 的缝（诚实回退，不是静默零桩）。
        ``strategy="box"`` 走与 ``hpsi(strategy="box")`` 同一 C++ 盒 applier（Γ-only，
        ``use_nlcc=False``；``kb_strategy`` ∈ box_uniform/box_spherical）；``rayleigh_ritz`` 免 strategy。
        """
        # hpsi_ready 本轨忽略（照常重算首轮 Hψ，见 docstring）；eigensolve 多传 residual_tolerance
        return dispatch_threads_eigensolve(self, ik, nband, energy_tolerance, max_iterations,
            expansion_factor, max_subspace, hpsi_ready=hpsi_ready,
            residual_tolerance=float(residual_tolerance), strategy=strategy, kb_strategy=kb_strategy)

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
        （M2c HPSI 的 None 哨兵语义，threads 轨零跨界同形）。**语义 = 求值当前算符表达式**
        （ADR-0046 D2）：默认表达式整段委托 C++ ``hpsi``（逐位）；非默认表达式走
        ``_expression_act`` 的 numpy 参考组合（host 侧，与 gpu/mpi 轨同一 free function）。
        ``custom_contribution`` 非 None ⇒ 进两轮协议第二段（wave-9/20c：表达式含
        ``kind="custom"`` 项时由 agent 客户端提交贡献，server 只做契约校验 + 按项序左结合）。
        ``strategy="box"`` 走 C++ 盒 applier（Γ-only、``use_nlcc=False``，与自定义表达式二选一）；
        ``strategy="canonical"`` 强制 canonical 快路径；``rayleigh_ritz`` 直接消费 ``hpsi_apply`` 免 strategy。
        """
        dispatch_threads_hpsi(self, ik, psi, result, custom_contribution, strategy, kb_strategy)

    def _expression_store(self, ik: int, values: NDArray[np.complex128]) -> None:
        """act 结果写回驻留 ``hpsi_apply(ik)``（threads 轨 = 零拷贝视图写）。"""
        _write(self._writeable("hpsi_apply", ik), values)

    def rayleigh_ritz(
        self, ik: int, nband: int
    ) -> tuple[object, NDArray[np.float64], NDArray[np.float64], NDArray[np.complex128]]:
        """一次子空间 RR（hpsi 须先由 hpsi(ik, wfc(ik), hpsi_apply(ik)) 填好）；不自动 accept。"""
        return self._open_context().rayleigh_ritz(ik, nband)

    def accept_wfc(self, ik: int) -> None:
        """把 wfc_back(ik) 提升为 front（换指针）；之后 wfc(ik) 视图须重取。"""
        self._open_context().accept_wfc(ik)
        bump_wfc_version(self, ik)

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
        note_potential_grid(self)  # C14/T2：组装写点戳（借路新鲜度门）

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
        context.grid_to_g(self.rho_complex() if field_grid is None else field_grid, self._writeable("rho_g") if field_g is None else field_g)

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
        context.g_to_grid(self.rho_g() if field_g is None else field_g, self._writeable("rho_complex") if field_grid is None else field_grid)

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

        **resample 门**：pwproj 表处于重采样态时拒绝（裁决④ pin A 路线；见
        :func:`adm.session.init_pwproj_tables`）。
        """
        require_pwproj_a_route(self, "forces")
        return self._open_context().forces(species_index, angular_by_species, presence, occupations_by_k, kweights, alpha)

    # ---- 应力面前置守卫（七个分项原语见 ``ThreadsStressOps``，同一 mixin 包）-------------
    def _require_stress(self, name: str, *, needs_pwproj: bool = False) -> None:
        """应力面统一前置守卫（16c-4c 项2）：C++ 侧只有 pybind assert（文案含 ``prepare_stress``），
        在 Python 边界先拦下 ⇒ 用户只见公开名 ``allocate_stress``（措辞归 ``adm.session._guard``）。

        ``needs_pwproj`` = 该原语消费 pwproj F 组径向表（25d-3b：threads 应力径向统一消费 F 组）
        ⇒ 额外要求 ``allocate_pwproj`` 已完成；所有应力入口在 pwproj 重采样态一律拒绝
        （裁决④ pin A 路线）。
        """
        require_stress_entry(self, self._open_context(), name, needs_pwproj=needs_pwproj)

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

    @property
    def stress_ready(self) -> bool:
        return self._context.stress_ready

    @property
    def stress_alpha(self) -> float:
        return self._context.stress_alpha

    @property
    def stress_ewald_g_capacity(self) -> int:
        return self._context.stress_ewald_g_capacity

    @property
    def stress_ewald_pair_capacity(self) -> int:
        return self._context.stress_ewald_pair_capacity

    @property
    def stress_projector_count(self) -> int:
        """物种 0 的投影子数（单物种退化口径；逐物种用 :meth:`stress_species_projector_count`）。"""
        return self._context.stress_projector_count(0)

    @property
    def stress_radial_size(self) -> int:
        """物种 0 的径向网格点数（单物种退化口径；逐物种用 :meth:`stress_species_radial_size`）。"""
        return self._context.stress_radial_size(0)

    @property
    def stress_nspecies(self) -> int:
        """``allocate_stress`` 的逐物种槽数（= ``allocate_forces`` 的物种数）。"""
        return self._context.stress_nspecies

    def stress_species_projector_count(self, kappa: int) -> int:
        """物种 ``kappa`` 的投影子数 ``nproj_κ``（逐物种标量槽）。"""
        return self._context.stress_projector_count(int(kappa))

    def stress_species_radial_size(self, kappa: int) -> int:
        """物种 ``kappa`` 的径向网格点数 ``nmesh_κ``（逐物种标量槽；各物种可不同长）。"""
        return self._context.stress_radial_size(int(kappa))

    def stress_species_kb_rank(self, kappa: int) -> int:
        """物种 ``kappa`` 的 KB 列秩（becp 列块长；``Σ_κ`` 恰为全系统 ``kb_rank``）。"""
        return self._context.stress_kb_rank(int(kappa))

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

    def wave_count(self, ik: int) -> int:
        """第 ``ik`` 个 k 的全局球内平面波数（threads 只拒负下标，越界交布局映射拒绝）。"""
        key = int(ik)
        if key < 0:
            raise ValueError(f"wave_count 的 k 下标 {key} 不能为负")
        return int(self._open_context().map_wave(key).ngmax)

    def map_density(self) -> object:
        return self._open_context().map_density()

    # ---- 零拷贝驻留视图（threads 轨专属 affordance；对外恒只读，ADR-0072 D5）-------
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

    def vloc_form_factor(self, kappa: int) -> NDArray[np.complex128]:
        return self._open_context().vloc_form_factor(kappa)

    def core_form_factor(self, kappa: int) -> NDArray[np.complex128]:
        return self._open_context().core_form_factor(kappa)

    # 应力 E-staging 视图（T3c-4b）：内容由 Python 填（``_stress.init_stress_staging``），
    # Ewald 三张表按容量上界长度给出，只有前 ``g_count``/``pair_count`` 行有效。
    # 逐物种表带 ``kappa``（缺省 0 = 单物种退化，既有调用逐字不变）。
    def stress_g_cart(self) -> NDArray[np.float64]:
        return self._open_context().stress_g_cart()

    def stress_g_squared(self) -> NDArray[np.float64]:
        return self._open_context().stress_g_squared()

    def stress_structure_factor(self, kappa: int = 0) -> NDArray[np.complex128]:
        return self._open_context().stress_structure_factor(int(kappa))

    def stress_vxc_g(self) -> NDArray[np.complex128]:
        return self._open_context().stress_vxc_g()

    def stress_ewald_g_cart(self) -> NDArray[np.float64]:
        return self._open_context().stress_ewald_g_cart()

    def stress_ewald_g_squared(self) -> NDArray[np.float64]:
        return self._open_context().stress_ewald_g_squared()

    def stress_ewald_structure_factor(self) -> NDArray[np.complex128]:
        return self._open_context().stress_ewald_structure_factor()

    def stress_pair_vectors(self) -> NDArray[np.float64]:
        return self._open_context().stress_pair_vectors()

    def stress_pair_distances(self) -> NDArray[np.float64]:
        return self._open_context().stress_pair_distances()

    def stress_pair_charge_products(self) -> NDArray[np.float64]:
        return self._open_context().stress_pair_charge_products()

    def stress_local_radial(self, kappa: int = 0) -> NDArray[np.float64]:
        return self._open_context().stress_local_radial(int(kappa))

    def stress_core_radial(self, kappa: int = 0) -> NDArray[np.float64]:
        return self._open_context().stress_core_radial(int(kappa))

    def stress_positions(self, kappa: int = 0) -> NDArray[np.float64]:
        return self._open_context().stress_positions(int(kappa))

    def stress_valence_charge(self, kappa: int = 0) -> NDArray[np.float64]:
        return self._open_context().stress_valence_charge(int(kappa))

    # ---- push 写点（ADR-0041 D7 seam：threads push = 零拷贝内部写，返回只读视图）--------
    # 为什么有这一层：非热点原语（_staging/_reduce/_warmstart/_reference）原先直接
    # ``session.X(ik)[:] = values``；MPI 轨没有可写的远端视图，写必须是一次显式 push（scatterv）。
    # 故写点统一成 ``session.push_X(ik, values)``：threads 的实现就是"取内部写句柄 + 整片赋值"，
    # 数值逐位相同（F-SEAM 公式零改），调用侧只换形态不换公式。对外访问器只读（ADR-0072 D5），
    # 返回视图收口只读（写入已在 push 内完成）。
    def push_g_shifted(self, ik: int, values: NDArray[np.float64]) -> NDArray[np.float64]:
        """写 ``g_shifted(ik)``（G+k 三元组），返回只读视图。"""
        return _write(self._writeable("g_shifted", ik), values)

    def push_kinetic(self, ik: int, values: NDArray[np.float64]) -> NDArray[np.float64]:
        """写 ``kinetic(ik)``（|G+k|²/2），返回只读视图。"""
        return _write(self._writeable("kinetic", ik), values)

    def push_vloc_form_factor(
        self, kappa: int, values: NDArray[np.complex128]
    ) -> NDArray[np.complex128]:
        """写 ``vloc_form_factor(kappa)``（本地赝势形状因子），返回只读视图。"""
        return _write(self._writeable("vloc_form_factor", kappa), values)

    def push_core_form_factor(
        self, kappa: int, values: NDArray[np.complex128]
    ) -> NDArray[np.complex128]:
        """写 ``core_form_factor(kappa)``（NLCC 芯形状因子），返回只读视图。"""
        return _write(self._writeable("core_form_factor", kappa), values)

    def push_rho_complex(self, values: NDArray[np.complex128]) -> NDArray[np.complex128]:
        """写 ``rho_complex()``（实空间密度 FFT 缓冲），返回只读视图。"""
        return _write(self._writeable("rho_complex"), values)

    def push_rho_grid(self, values: NDArray[np.float64]) -> NDArray[np.float64]:
        """写 ``rho_grid()``（实空间价密度），返回只读视图。"""
        return _write(self._writeable("rho_grid"), values)

    def push_rho_g(self, values: NDArray[np.complex128]) -> NDArray[np.complex128]:
        """写 ``rho_g()``（倒空间价密度），返回只读视图。"""
        return _write(self._writeable("rho_g"), values)

    def push_vh_g(self, values: NDArray[np.complex128]) -> NDArray[np.complex128]:
        """写 ``vh_g()``（Hartree 势 G 空间），返回只读视图；内容变化才 bump ``vh_version``。"""
        view = _write(self._writeable("vh_g"), values)
        note_potential_write(self, "vh", view)  # C7/ADR-0074 D5 写事件（同值重入不 bump）
        return view

    def push_vloc_g(self, values: NDArray[np.complex128]) -> NDArray[np.complex128]:
        """写 ``vloc_g()``（本地赝势 G 空间），返回只读视图；成功后记写点摘要。

        写点记录消费既有 :func:`adm.session._vloc_lr.record_vloc_g_write`（小摘要、不存 npt
        镜像；同值写仍付一次指纹扫描）。消费守卫 ``_vloc_g_fingerprint`` 两轨统一读该记录摘要
        （wave-23/C6a 事件化，不再每 act 现算内容哈希）。
        """
        view = _write(self._writeable("vloc_g"), values)
        record_vloc_g_write(self, view)
        return view

    def push_vxc_grid(self, values: NDArray[np.float64]) -> NDArray[np.float64]:
        """写 ``vxc_grid()``（XC 势实空间），返回只读视图；内容变化才 bump ``vxc_version``。"""
        view = _write(self._writeable("vxc_grid"), values)
        note_potential_write(self, "vxc", view)  # C7/ADR-0074 D5 写事件（impl 层，独立于 facade 代际）
        return view

    def push_wfc(self, ik: int, values: NDArray[np.complex128]) -> NDArray[np.complex128]:
        """写 ``wfc(ik)``（front 波函数系数），返回只读视图。"""
        bump_wfc_version(self, int(ik))
        return _write(self._writeable("wfc", ik), values)

    def push_evals(self, ik: int, values: NDArray[np.float64]) -> NDArray[np.float64]:
        """写 ``evals(ik)``（本征值），返回只读视图。"""
        return _write(self._writeable("evals", ik), values)

    def push_positions(self, values: NDArray[np.float64]) -> NDArray[np.float64]:
        """写 ``positions()``（原子位置 Bohr），返回只读视图；成功后记 positions 快照与版本。

        写点记录沿 MPI 先例（``_mpi/session.py:573-576``）：3×natom copy 小快照
        ``_positions_snapshot``（setup/clean/allocate_forces 作废）。事件化（wave-23/C6a）：
        先与既有快照逐位比对，**内容变化才 bump** ``positions_version``（同值重入不误报、不 bump）。
        """
        view = _write(self._writeable("positions"), values)
        snapshot = np.asarray(view, dtype=np.float64).reshape(-1).copy()
        previous = self._positions_snapshot
        if previous is None or not np.array_equal(snapshot, previous):
            bump_positions_version(self)
        self._positions_snapshot = snapshot
        return view

    def push_charges(self, values: NDArray[np.float64]) -> NDArray[np.float64]:
        """写 ``charges()``（逐原子价电荷），返回只读视图。"""
        return _write(self._writeable("charges"), values)

    # 应力 staging 写点（12 个；Ewald 三表写前 ``count`` 行，表尾留旧值即"未填充"）。
    def push_stress_g_cart(self, values: NDArray[np.float64]) -> NDArray[np.float64]:
        """写 ``stress_g_cart()``（密度球内 G，Bohr⁻¹），返回只读视图。"""
        return _write(self._writeable("stress_g_cart"), values)

    def push_stress_g_squared(self, values: NDArray[np.float64]) -> NDArray[np.float64]:
        """写 ``stress_g_squared()``（``|G|²``，Bohr⁻²），返回只读视图。"""
        return _write(self._writeable("stress_g_squared"), values)

    def push_stress_structure_factor(
        self, values: NDArray[np.complex128], kappa: int = 0
    ) -> NDArray[np.complex128]:
        """写 ``stress_structure_factor(kappa)``（单位权重 ``S_κ(G)``），返回只读视图。"""
        return _write(self._writeable("stress_structure_factor", kappa), values)

    def push_stress_vxc_g(self, values: NDArray[np.complex128]) -> NDArray[np.complex128]:
        """写 ``stress_vxc_g()``（**纯** ``v_xc(G)``，NLCC 项自变量），返回只读视图。"""
        return _write(self._writeable("stress_vxc_g"), values)

    def push_stress_ewald_g_cart(self, values: NDArray[np.float64]) -> NDArray[np.float64]:
        """写 ``stress_ewald_g_cart()`` 的前 ``len(values)`` 行（Ewald G 球），返回只读视图。"""
        view = self._writeable("stress_ewald_g_cart")
        view[: values.shape[0]] = values
        view.setflags(write=False)
        return view

    def push_stress_ewald_g_squared(self, values: NDArray[np.float64]) -> NDArray[np.float64]:
        """写 ``stress_ewald_g_squared()`` 的前 ``len(values)`` 行，返回只读视图。"""
        view = self._writeable("stress_ewald_g_squared")
        view[: values.size] = values
        view.setflags(write=False)
        return view

    def push_stress_ewald_structure_factor(
        self, values: NDArray[np.complex128]
    ) -> NDArray[np.complex128]:
        """写 ``stress_ewald_structure_factor()`` 的前 ``len(values)`` 行（电荷权重 ``S_Z``）。"""
        view = self._writeable("stress_ewald_structure_factor")
        view[: values.size] = values
        view.setflags(write=False)
        return view

    def push_stress_pair_vectors(self, values: NDArray[np.float64]) -> NDArray[np.float64]:
        """写 ``stress_pair_vectors()`` 的前 ``len(values)`` 行（Ewald pair 矢量），返回只读视图。"""
        view = self._writeable("stress_pair_vectors")
        view[: values.shape[0]] = values
        view.setflags(write=False)
        return view

    def push_stress_pair_distances(self, values: NDArray[np.float64]) -> NDArray[np.float64]:
        """写 ``stress_pair_distances()`` 的前 ``len(values)`` 行（pair 距离 r），返回只读视图。"""
        view = self._writeable("stress_pair_distances")
        view[: values.size] = values
        view.setflags(write=False)
        return view

    def push_stress_pair_charge_products(
        self, values: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """写 ``stress_pair_charge_products()`` 的前 ``len(values)`` 行（``Z_a·Z_b``）。"""
        view = self._writeable("stress_pair_charge_products")
        view[: values.size] = values
        view.setflags(write=False)
        return view

    def push_stress_local_radial(
        self, values: NDArray[np.float64], kappa: int = 0
    ) -> NDArray[np.float64]:
        """写 ``stress_local_radial(kappa)``（物种 ``V_loc,κ(r)``，Hartree），返回只读视图。"""
        return _write(self._writeable("stress_local_radial", kappa), values)

    def push_stress_core_radial(
        self, values: NDArray[np.float64], kappa: int = 0
    ) -> NDArray[np.float64]:
        """写 ``stress_core_radial(kappa)``（物种 NLCC **体**密度 ``ρ_c,κ(r)``），返回只读视图。"""
        return _write(self._writeable("stress_core_radial", kappa), values)

    def push_stress_positions(
        self, kappa: int, values: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """写 ``stress_positions(kappa)``（物种原子子集 ``(natom_κ, 3)``，Bohr），返回只读视图。"""
        return _write(self._writeable("stress_positions", kappa), values)

    def push_stress_valence_charge(self, kappa: int, value: float) -> NDArray[np.float64]:
        """写 ``stress_valence_charge(kappa)``（``Z_κ`` 标量槽，长 1），返回只读视图。"""
        view = self._writeable("stress_valence_charge", kappa)
        view[0] = float(value)
        view.setflags(write=False)
        return view

    # ---- 内部 ---------------------------------------------------------------------
    def _writeable(self, name: str, *args: Any) -> Any:
        """内部写句柄：取 C++ 驻留槽的可写零拷贝视图（仅 push/``_expression_store`` 内部用）。

        对外访问器（``self.<name>``）恒递出只读视图（ADR-0072 D5）；本 helper 是 threads 轨
        内部写路径的单一入口（pybind ``writeable=True`` 关键字），不对外暴露。
        """
        return getattr(self._open_context(), name)(*args, writeable=True)

    def _open_context(self) -> Any:
        if self._closed:
            raise RuntimeError(_CLOSED_MESSAGE)
        return self._context


#: 旧名别名（ADR-0041 F7）：``tools/benchmark/timing.py`` 以 monkeypatch ``_threads.Session``
#: 的方法做计时包装，删掉这个名字会静默废掉 T6/M4 harness 的 C++ 驻留计时。公开入口是
#: :class:`adm.session.Session`（facade），本别名只服务 monkeypatch/类型注解。
Session = ThreadsSession
