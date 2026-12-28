"""adm.session 的 backend 分派 facade（ADR-0041 D7 / F7）。

**为什么需要它**：原语面（名字/参数/返回 tuple 形状）必须与 backend 无关——编排层（agent）写的
SCF 步骤不随 backend 改写。故公开的 :class:`Session` 只是一个**薄组合**：它持一个 ``_impl``
（``"threads"`` ⇒ :class:`adm.session._threads.ThreadsSession`；``"mpi"`` ⇒ Stage M M3b 的
``MpiSession``；``"gpu"`` ⇒ cupy 驻留的 :class:`adm.session._gpu.session.GpuSession`），每个公开
方法/访问器**逐方法 1:1 委托**，自己不持计算状态、不加数值、不做编排（仅持布局缓存与
``_vxc_state`` 守卫记账——后者不存任何场数组）。

**入口不变**：``Session(backend="threads", n_threads=1)`` 仍是唯一公开构造方式（缺省 threads），
``adm.session.Session`` 仍是公开具体类（无 ``isinstance(Session)`` 消费点，故不引入 ABC）。

**三轨惰性加载**：``mpi``/``gpu`` 分支在构造时才 ``import`` 对应实现类，于是 threads-only 用户不付
mpi/cupy 依赖，``_mpi``/``_gpu`` 包在 import 期也不碰任何资源（``mpirun`` 拉起与 GPU 设备探测都发生
在构造实现类的时刻）。

**布局缓存单一 owner**（26n / ADR-0056 setup 一次性例外）：facade 持 ``_layout_cache``（布局缓存
的状态槽），``setup`` 成功后一次性算齐 ``density_rows``/``density_g_rows``/``wave_rows[ik]``/
``g_cart``（全为只读 host numpy），``setup``/``clean``/``close`` 失效；``_layout``/``_staging``
的布局桥函数命中即返回，未 setup 或 cache-miss 走原计算路径。另有 ``_vxc_state``（26q）：仅记
vxc 守卫的密度代际/自旋模式/最近一次写点元数据（不存场数组），``setup``/``clean``/``close`` 重置。

**命名与文档契约**（ADR-0042 D3/D4/D5）：公开面名字按 D3（``allocate_*`` 备料 / ``init_*`` 内容初始化
/ ``set_*`` 纯赋值 / ``calc_*`` 每迭代重算），空间按 D4（实空间裸名、倒空间 ``_g`` 后缀），本文件的
docstring 是 **MCP tool description 的单一权威来源**（D5）——MCP 层只引用 + 追加 affordances，不另写
物理语义。故每个公开成员的 docstring 必须写全：物理量/符号/单位（RULES §5 Hartree / Bohr）/shape/
dtype/空间/前置条件/返回 vs 写驻留/status 口径/三轨视图语义差异。

**Python 名 ≠ C++ 名**：``allocate_*`` 在 C++ 侧仍是 ``CpuCalculationContext.prepare_*``（绑定缝未动，
零 C++ 变更）；看到 C++ ``prepare_*`` 不要误以为 Python 还有旧名。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from adm.scf.davidson import DEFAULT_RESIDUAL_TOLERANCE

from . import _layout, _stress
from ._box_cache import BoxCacheOps
from ._box_coupling import BoxCouplingOps
from ._box_fft import BoxFftOps
from ._hartree_multipole import HartreeMultipoleOps
from ._box_spectral import BoxSpectralOps
from ._boxes import BoxOps
from ._forces_box import ForcesOps
from ._kb_blocks import KbBlockOps
from ._psinkr import PsinkrOps
from ._pwproj import PwprojOps
from ._vloc_lr import VlocLrOps

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from numpy.typing import NDArray


class Session(
    ForcesOps,
    KbBlockOps,
    PwprojOps,
    BoxOps,
    BoxCacheOps,
    BoxCouplingOps,
    BoxFftOps,
    BoxSpectralOps,
    PsinkrOps,
    VlocLrOps,
    HartreeMultipoleOps,
):
    """backend-agnostic SCF 原语 facade（组合委托，见模块 docstring）。

    参数：
        backend: ``"threads"``（in-process 多线程 FFTW/OpenBLAS）、``"mpi"``（Stage M RPC 计算
            服务器客户端，纯 socket 零 MPI）、``"gpu"``（cupy device 驻留）之一。
        n_threads: threads 轨的 FFTW 线程数（进程一次初始化；多 session 共享全局配置）。
            mpi 轨为每 rank FFTW planner 线程数（默认 1，并入默认线程配额
            ``P × blas × n_threads ≤ ADM_THREAD_BUDGET``/``os.cpu_count()``）。GPU 轨只记录数值，
            不对应 CUDA 配置。
        n_ranks / rpc_timeout / server_binary / env: mpi 轨构造参数（其余轨忽略）。

    **记号约定**（本文件其余 docstring 共用；全部原子单位 RULES §5）：

    - ``npt`` = ``ngrid_x·ngrid_y·ngrid_z``，抗混叠 padded FFT 网格点数；
    - ``ng_w(ik)`` = 第 ``ik`` 个 k 的球内平面波数（``map_wave(ik).ngmax``）；
    - ``ng_d`` = density 倒空间行数（= ``npt``，含 padding 的全网格）；
    - ``kb_rank`` = ``natom·Σ_l channel_l·(2l+1)``，KB 投影子列秩；
    - ``nk`` / ``nband`` = k 点数 / 能带数；``natom`` = 原子数；``Ω`` = ``volume``。

    **空间约定**（ADR-0042 D4）：实空间量用**裸名**（``rho_grid`` 即 ρ(r)、``vxc_grid`` 即
    v_xc(r)），倒空间量带 ``_g`` 后缀（``rho_g`` 即 ρ(G)）。

    **status 口径**：热点核返回 pybind11 枚举（``DavidsonStatus`` / ``RayleighRitzStatus`` /
    ``ForcesStatus``，三轨同一对象）。**Davidson 的 ``OK`` 与 ``NOT_CONVERGED`` 都是有效核结果态**
    （ADR-0083 D3：后者是达 max_iterations 未全收敛的如实标志——输出仍是末轮最佳估计、带逐带
    ``converged`` 与 ``residual_norms`` 诊断，内部已 accept；**不是致命错误**，调用方/agent 自决）；
    其余非 OK 才是失败。**失败时的返回值三轨不同**：threads 是内核写下的残留值；mpi 是**形状正确的
    占位值**（wire 上失败回复不带结果数组：``converged`` 全 False、``niter=0``、``residual_norms``
    全 0、``evals`` 全 0、``evecs_all`` 单位阵、``forces`` 全 0）；gpu 基本同 threads，仅 Davidson
    秩亏护栏映射为 ``RANK_DEFICIENT`` + 全 False/0。故**先判 status、再看数据**。

    **视图语义三轨差异**（同一 API 取数形态不同）：threads = **零拷贝驻留视图**（写入即被核看见，但
    ``setup``/``allocate_*``/``clean``/``accept_wfc`` 后须重取）；mpi = ``FETCH_FIELD`` 归并**快照**
    （每次调用新取；存活的旧快照在核写入后就地刷新）；gpu = ``cupy.asnumpy`` **副本** + ``_refresh``
    就地刷新（复现 threads 的别名可见性）。完整对照见 ``docs/design/agent-scf-orchestration.md`` §4。
    """

    def __init__(
        self,
        backend: str = "threads",
        n_threads: int = 1,
        *,
        n_ranks: int | None = None,
        rpc_timeout: float | None = None,
        server_binary: str | None = None,
        env: dict[str, str] | None = None,
        meter_server: bool = False,
    ) -> None:
        """按 ``backend`` 惰性构造实现类；未知 backend 抛 ``NotImplementedError``，依赖缺失抛
        ``ImportError``（信息里点名缺哪个实现类）。构造 mpi 轨即起 server 子进程并握手。

        ``meter_server``（wave-9/20d，mpi 轨有效）：打开 server 核内耗时的**客户端估计**
        （往返总耗时 − 空转基线）；缺省关，wire 帧逐位不变。client 往返墙钟始终计量。"""
        self._layout_cache: dict[str, Any] | None = None
        self._vxc_state: dict[str, Any] = {
            "generation": 0,
            "nspin": 1,
            "meta": None,
            "xc": None,
        }
        if backend == "threads":
            from ._threads import ThreadsSession

            self._impl: Any = ThreadsSession(backend=backend, n_threads=n_threads)
            return
        if backend == "mpi":
            try:
                from ._mpi.session import MpiSession
            except ImportError as error:
                raise ImportError(f"backend='mpi' 需要 adm.session._mpi.session.MpiSession（RPC 计算服务器客户端，Stage M M3b）加载失败：{error}") from error
            self._impl = MpiSession(
                n_ranks=n_ranks,
                rpc_timeout=rpc_timeout,
                server_binary=server_binary,
                env=env,
                n_threads=n_threads,
                meter_server=bool(meter_server),
            )
            return
        if backend == "gpu":
            try:
                from ._gpu.session import GpuSession
            except ImportError as error:
                raise ImportError(f"backend='gpu' 需要 adm.session._gpu.session.GpuSession（cupy 驻留轨，ADR-0030 增补 A1）加载失败：{error}") from error
            self._impl = GpuSession(backend=backend, n_threads=n_threads)
            return
        raise NotImplementedError(f"backend={backend!r} 尚未实现：只有 'threads'（in-process）、'mpi'（Stage M M3b）与 'gpu'（cupy 驻留轨）")

    # ---- 生命周期 -----------------------------------------------------------------
    def setup(
        self,
        lattice: NDArray[np.float64],
        cutoff: float,
        k_cart: NDArray[np.float64],
    ) -> None:
        """备料一次几何相关的一切（可重入；纯分配无数值）：划分/映射/棒表/FFT 计划/场存储。

        参数：
            lattice: ``(3, 3)`` 行主序晶格矢量 ``a_i``，单位 **Bohr**（``Ω = |det A|``）。
            cutoff: 动能截断 ``|G+k|²/2 ≤ cutoff``，单位 **Hartree**（ħ²/2m=1；球心在该 k 上）。
            k_cart: ``(nk, 3)`` 笛卡尔 k 点，单位 **Bohr⁻¹**；``nk`` 由本参数行数决定。

        副作用：重建布局/棒表/FFT 工作区/全部场存储 ⇒ 所有 ``allocate_*`` 组与已取出的视图失效（须
        重 allocate、重取视图）；``clean()`` 之后调本方法可重新打开 session。三轨同形（数值内容仍
        由 ``allocate_*`` + ``init_*``/``set_*`` 填）。
        """
        self._layout_cache = _layout.clear_layout_caches(self._impl)
        _stress._reset_vxc_guard(self)
        self._impl.setup(lattice, cutoff, k_cart)
        self._populate_layout_cache(k_cart)

    def _populate_layout_cache(self, k_cart: NDArray[np.float64]) -> None:
        """setup 成功后一次性算齐布局缓存（只读 host 数组共享；可重入 setup 先行置 None）。

        经 ``_impl`` 取映射（facade 逐方法 1:1 委托，值同 facade ``map_*``）：填充恒走计算路径，
        不触发 facade 层的调用计量/拦截（setup 是备料，不是 SCF 迭代窗口）。
        """
        import numpy as np
        from . import _staging

        self._layout_cache = _layout.install_layout_cache(self._impl, {
            "npt": _layout.mesh_point_count(self._impl),
            "density_rows": _layout._readonly(_layout.density_rows(self._impl)),
            "density_g_rows": _layout._readonly(_layout.density_g_rows(self._impl)),
            "wave_rows": {ik: _layout._readonly(_layout.wave_rows(self._impl, ik)) for ik in range(len(k_cart))},
            "g_cart": _layout._readonly(_staging._g_cart_grid(self._impl)),
        })
        rows = (self._layout_cache["density_rows"], self._layout_cache["density_g_rows"])
        if not all(np.array_equal(np.sort(r), np.arange(self._layout_cache["npt"])) for r in rows):
            raise RuntimeError("布局行序不是 0..npt-1 排列，C++/Python 线性化可能漂移")

    def clean(self) -> None:
        """释放驻留资源（幂等）：之后除 ``setup()`` 外的原语/视图入口一律 ``RuntimeError``。

        只清**计算上下文**的驻留（场存储/FFT/plans），不关 mpi 轨的 server 子进程与连接。``closed``
        属性反映本状态。
        """
        self._layout_cache = _layout.clear_layout_caches(self._impl)
        _stress._reset_vxc_guard(self)
        self._impl.clean()

    def close(self) -> None:
        """结束本 session 并交还全部系统资源（幂等；**不是** SCF 步骤，是收尾路径的入口）。

        与 :meth:`clean` 的区别在**范围**：``clean`` 只清计算上下文（mpi 轨的 server 子进程与
        连接仍活着，故可再次 ``setup()`` 重开）；``close`` 连会话载体一起收：

        - threads / gpu：委托 ``clean()``（释放驻留缓冲与 FFT plan；本对象仍可 ``setup()`` 重开）；
        - mpi：``clean()`` 之外还关 transport 并停 server 子进程、回收其临时目录 ⇒ 之后本对象
          不可再用（进程退出前或释放集群名额时的最后一步）。

        单位/物理量：无（生命周期操作，不产生数值）。幂等：重复调用不报错。
        """
        self._layout_cache = _layout.clear_layout_caches(self._impl)
        _stress._reset_vxc_guard(self)
        self._impl.close() if self.backend == "mpi" else self._impl.clean()

    def allocate_eigensolve(self, nband: int, expansion_factor: int) -> None:
        """分配 eigensolve 组（**纯内存，无数值**）：逐 k 的波函数/本征值驻留缓冲。

        分配内容：``wfc(ik)`` / ``wfc_back(ik)`` / ``hpsi_apply(ik)`` 三块 ``(nband, ng_w(ik))``
        complex128（front/back 奇偶 ping-pong），``evals(ik)`` ``(nband,)`` float64；GPU 轨另加内部
        ``hpsi_rotated`` 槽与 Davidson 工作区。**内容**由 ``init_wfc`` + 求解流程填。

        参数：
            nband: 能带数（≥1；非磁性闭壳层每带容纳 2 电子，故典型 ``ceil(1.4·N_e/2)``）。
            expansion_factor: Davidson 子空间扩增倍数（≥2；子空间维 ``factor·nband`` 不得超该 k 球
                容量 ``ng_w(ik)``）。

        前置：``setup``（与 ``allocate_kb`` 顺序可互换）。就绪位 ``eigensolve_ready`` 置真。C++ 侧
        方法名仍是 ``prepare_eigensolve``（绑定缝不变）。
        """
        self._impl.allocate_eigensolve(nband, expansion_factor)

    def allocate_kb(self, angular_momenta: NDArray[np.int32], natom: int) -> None:
        """分配 KB 组（**纯内存，无数值**）：逐 k 的动能/``G+k``/投影子与逐物种耦合块存储。

        分配内容：``kinetic(ik)`` ``(ng_w(ik),)`` float64（Hartree）、``g_shifted(ik)``
        ``(ng_w(ik), 3)`` float64（Bohr⁻¹）、``kb_p(ik)`` ``(ng_w(ik), kb_rank)`` complex128、
        逐物种耦合块 ``D_κ``（``allocate_forces`` 后按物种划分；观测面 :meth:`kb_c_block`）。
        **内容**由 :func:`adm.session.init_gplusk_ekin_kb` 填（本方法只分配，不算）。

        参数：
            angular_momenta: 每个投影子通道的角动量 ``l``（int32 一维）。列秩 =
                ``natom·Σ_l channel_l·(2l+1)``（Si 单原子 ``[0,1]`` → 4；C ``[0,0,1,1]`` → 8；
                SiC → 12；H.LDA ``[0,0,1]`` → 5）。
            natom: 只参与上述秩计算。**多物种**惯例：把各原子角动量串起来、传 ``natom=1``。

        前置：``setup``。就绪位 ``kb_ready`` 置真。C++ 侧方法名仍是 ``prepare_kb``。
        """
        self._impl.allocate_kb(angular_momenta, natom)

    def allocate_rho(self) -> None:
        """分配 ρ 组（**纯内存，无数值**）：``rho_complex()`` 实空间复数密度 FFT 缓冲。

        分配的 ``rho_complex()`` 是 ``(npt,)`` complex128，作为 ``grid_to_g`` 的缺省实空间操作数
        （ρ(r) 的复数加宽）。实数价密度 ``rho_grid()`` 属 setup 组，不在此。
        前置：``setup``。就绪位 ``rho_ready`` 置真。C++ 侧方法名仍是 ``prepare_rho``。
        """
        self._impl.allocate_rho()

    def allocate_potential(self) -> None:
        """分配三势组（**纯内存，无数值**）：三个势分量**各自独立**的驻留槽。

        分配内容：``vh_g()`` / ``vloc_g()``（``(ng_d,)`` complex128，倒空间 Hartree）与
        ``vxc_grid()``（``(npt,)`` float64，实空间 Hartree）；GPU 轨另加内部 scratch ``vxc_complex``/
        ``vxc_g``。**内容**由 :func:`adm.session.calc_vh_vloc_vxc` 每迭代填（本方法只分配）。三势不
        合并成总势（禁 fusion，F-RHO）。

        前置：``setup``。就绪位 ``potential_ready`` 置真。C++ 侧方法名仍是 ``prepare_potential``。
        """
        self._impl.allocate_potential()

    def allocate_forces(
        self,
        natom: int,
        angular_by_species: Sequence[NDArray[np.int32]],
        radial_sizes: Sequence[int],
        presence: NDArray[np.uint8],
        species_index: NDArray[np.int32],
        cutoff_rho_hartree: float,
    ) -> None:
        """分配力的 D-staging 组（**纯内存，无数值**）：位置/电荷 + 逐物种 ragged 表 + 形状因子槽。

        分配内容：``positions()`` ``(natom, 3)`` float64（Bohr）、``charges()`` ``(natom,)`` float64，
        以及逐物种（``kappa`` 序 == ``species_index`` 取值域）的 ``vloc_form_factor`` /
        ``core_form_factor`` 槽（D 组径向四槽 25e-3b 已删：径向表统一走 pwproj F 组
        ``allocate_pwproj``/``init_pwproj_tables``）。``core_form_factor`` 在 ``presence=0`` 的
        物种上**槽长为 0**（"无 NLCC"的表示，staging 以 ``.size`` 判分支）。

        参数：
            natom: 原子数（≥1）。
            angular_by_species: 逐物种投影子角动量数组（物种序 == ``species_index`` 取值域）。
            radial_sizes: 逐物种赝势径向网格点数 ``nmesh``（Bohr 网格长度）。
            presence: ``(nspecies,)`` uint8，1 = 该物种有 NLCC 芯表。
            species_index: ``(natom,)`` int32，逐原子 → 物种号（长度须为 ``natom``，或 0 表示单物种
                退化）。C++ 侧仅驻留逐原子物种号副本供非盒 ``prepare_vloc_lr`` 复用（U1 收尾）；threads 轨 Python session
                仅缓存其聚簇序小元数据供 ``init_pwproj_tables`` 构建 ``AtomicRadialFlattenedMapping``
                校验；GPU 轨留存同一份事实，供 ``allocate_stress`` 派生逐物种 ``positions_κ`` 槽长
                （不对外暴露成视图）。
            cutoff_rho_hartree: 电荷密度截断，单位 **Hartree**（惯例 ``4·cutoff``）；Ewald 分裂与力核
                的密度 FFT 网格据此定。

        前置：``setup``（内容填写须在 :func:`adm.session.fill_forces_staging` 或
        ``set_positions_charges`` + ``init_kbproj_vloc_core_tables`` 之前）。就绪位 ``forces_ready``
        置真。C++ 侧方法名仍是 ``prepare_forces``。
        """
        self._impl.allocate_forces(natom, angular_by_species, radial_sizes, presence, species_index, cutoff_rho_hartree)

    # ---- 9 热点核原语（None 哨兵语义见 ThreadsSession/MpiSession 实现）-----------------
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
        """一次 block Davidson 本征求解（``ψ_init = wfc(ik)`` front，Ritz 矢量写 ``wfc_back(ik)``）。

        返回 ``(status, converged, niter, residual_norms)``：``status`` = ``DavidsonStatus``
        （``OK`` = 逐带双门全收敛；``NOT_CONVERGED`` = 达 ``max_iterations`` 仍有带未收敛，**如实
        暴露不是失败**，调用方自决续/调容差/中止）；``converged`` = ``(nband,)`` bool（逐带双门
        ``‖(H−εS)ψ_Ritz‖ < residual_tolerance`` 且 ``|Δε| < energy_tolerance``，首轮只接受残差 ~0
        （``FIRST_ROUND_EXACT_NORM``）、第二轮起才是残差安全网 + |Δε| 精度门，ADR-0083 D1/D13）；
        ``niter`` = 迭代次数；``residual_norms`` =
        ``(nband,)`` float64 末轮逐带真残差范数（Hartree，诊断用）。**OK 与 NOT_CONVERGED 都在内部已
        ``accept_wfc``**（front/back 奇偶换指针 ⇒ 之后 ``wfc(ik)`` 视图须重取），``evals(ik)`` 同步
        更新；其余非 OK 保持 front 不动。``residual_tolerance``（关键字参，缺省
        ``DEFAULT_RESIDUAL_TOLERANCE`` = 1e-5 Ha）= 逐带真残差范数阈值（ADR-0083 D1/D10）。

        参数：
            ik: k 下标（``0..nk-1``）。
            nband: 本次求解带数（GPU 轨须等于 ``allocate_eigensolve`` 的 ``nband``）。
            energy_tolerance: 逐带能量收敛阈值，单位 **Hartree**。
            max_iterations: Davidson 迭代上限（≥1）。
            expansion_factor: 子空间扩增倍数（GPU 轨须等于 allocate 时值）。
            max_subspace: 子空间维上限；须 ``> expansion_factor·nband`` 且 ≤ 该 k 球容量
                ``ng_w(ik)``。
            hpsi_ready: 可选提示（缺省 ``False`` ＝本原语自己算首轮 ``Hψ``，即既有行为）。``True``
                ⇒ 调用方声明**驻留 ``hpsi_apply(ik)`` 已经是当前 ``wfc(ik)`` front 的 ``Hψ``**
                （同一 ``hpsi`` 作用的结果，且自那次写入起无人再写 ``wfc``/``hpsi_apply``）。
                GPU 轨据它免掉首轮一次重复 ``Hψ``（值逐位同——消费的是同一次算符作用的同一份结果）；
                算符表达式非默认时不复用（诚实地重算：表达式参考路与这里默认算符不同值）。
                **threads／MPI 轨忽略该提示、照常重算（＝既有行为）**：该复用只在有设备驻留槽的 GPU
                轨有意义，其余轨无此消费缝。传错前提（旧 ``hpsi_apply``）会静默得到错的本征值。

        前置：``allocate_eigensolve``（wfc/evals）+ ``allocate_kb``（动能/KB）已就绪，``wfc(ik)`` 已播种
        （首代 :func:`adm.session.init_wfc`，之后用上一代 front）；哈密顿量所需的 ``rho_g``/三势/
        ``potential_grid_field`` 已由上一轮原语写好（本原语不读外部 push 数组）。
        ``strategy="box"`` 走与 ``hpsi(strategy="box")`` 同一盒 Hψ 执行体（Γ-only、
        ``use_nlcc=False``）；``kb_strategy`` 选均匀/球格点；``rayleigh_ritz`` 免 strategy。
        """
        if strategy == "canonical" and kb_strategy == "box_uniform":
            return self._impl.eigensolve(ik, nband, energy_tolerance, max_iterations, expansion_factor, max_subspace, hpsi_ready=hpsi_ready, residual_tolerance=float(residual_tolerance))
        return self._impl.eigensolve(ik, nband, energy_tolerance, max_iterations, expansion_factor, max_subspace, hpsi_ready=hpsi_ready, residual_tolerance=float(residual_tolerance), strategy=strategy, kb_strategy=kb_strategy)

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
        """矩阵自由 ``H·ψ`` 作用（不物化 ng×ng 稠密 H），结果覆盖写 ``result``，**无返回**。

        物理：``(Hψ)_n(G) = (|G+k|²/2)·ψ_n(G) + FFT[V(r)·ψ_n(r)] + KB 项``（``Hψ`` 单位同 ``ψ``，
        即 Hartree·系数）。``psi``/``result`` 均 ``(nband, ng_w(ik))`` complex128 C 连续且**不得别名**。

        操作数缺省（None 哨兵，三轨同义）：``psi=None`` ⇒ 驻留 ``wfc(ik)`` front；``result=None`` ⇒
        驻留 ``hpsi_apply(ik)``（显式传数组时驻留槽不动）。mpi 轨 P>1 时显式 ``result`` 走「写驻留
        默认缓冲 → FETCH_FIELD → 拷进调用方数组」（server 无回传通道）。

        **语义 = 求值当前算符表达式**（ADR-0046 D2，惰性求值的边界）：默认表达式
        ``[K, Vloc, Vh, Vxc, KB]`` 整段委托快路径（``potential_grid()`` 合并势 → 单次 IFFT →
        薄 sum kinetic→potential→kb），三轨**逐位**；被编辑过的非默认表达式走 **numpy 参考组合**
        （host 侧，势项按项序左结合后单次 FFT 往返，复用 ``adm.scf.hamiltonian`` 参考核）——
        数值与快路径不等（多 FFT 往返），自身对照容差 1e-12。表达式视图见 :meth:`expression_view`，
        增删项见 :meth:`edit_operator_expression`（要逐位请 ``op='reset'`` 回默认）。

        **自定义项两轮协议**（wave-9/20c，``kind="custom"``）：
        ① 第一段（``custom_contribution=None`` 且表达式含自定义项）⇒ 内置项照常 numpy 参考组合，
        每个自定义项的操作数经 bulk transport 导出（MCP 层给描述符），``result`` 里**不含**自定义
        项贡献，会话留下 pending 态（同 ik 至多一个，重复第一段走「替换 + 元数据注明」）；② 第二段
        （``custom_contribution={项名: 数组}``）⇒ 按声明契约校验（shape / dtype / layout / units）后
        按表达式项序**左结合**累加到内置参考结果上。代码永不进 server：agent 自己跑代码算贡献。

        ``strategy`` ∈ ``{None, 'canonical', 'box'}``（缺省 None 维持既有表达式语义；
        ``'box'`` 走自洽盒 Hψ 执行体，Γ-only、``use_nlcc=False`` 且与自定义表达式二选一）；
        ``kb_strategy`` ∈ ``{box_uniform, box_spherical}``；``rayleigh_ritz`` 免 strategy。
        """
        if strategy is None and kb_strategy == "box_uniform":
            self._impl.hpsi(ik, psi, result, custom_contribution)
        else:
            self._impl.hpsi(ik, psi, result, custom_contribution, strategy=strategy, kb_strategy=kb_strategy)

    # ---- 算符表达式（会话状态数据；ADR-0046 D2，type-register T018） -----------------
    def expression_view(self) -> dict[str, object]:
        """当前算符表达式视图：项名 / kind / 顺序 / 每项契约 / 是否默认 / act 路径。

        表达式是 ``H = K + Vloc + Vh + Vxc + KB + …`` 的**声明**（只加号），会话状态数据而非物理量：
        默认项序 ``[K, Vloc, Vh, Vxc, KB]`` 只是 ``hpsi`` 舍入误差内等价的一种物理分解（introspection
        用）。``is_default`` 为真 ⇒ act 走 fast-path（整段委托 ``hpsi``，**逐位**）；为假 ⇒ act 走
        reference-composition（numpy 参考组合，数值与快路径不等，要逐位请 ``reset``）。

        返回：``items`` 每项 = ``name`` / ``kind`` / ``order`` / 五要素契约（``quantity`` / ``symbol`` /
        ``physical_description`` / ``units`` / ``format``）+ ``operands``（读哪些驻留操作数）+
        ``act``（该项在 act 里怎么作用）+ 内置项的 ``strategy``（当前选路）/ ``canonical``（省略
        策略时的成文缺省）/ ``strategies``（该 kind 的合法策略词表）；另含 ``is_default`` /
        ``act_path`` / ``act_description`` / ``default_names`` / ``builtin_kinds`` /
        ``custom_kind_support``。不触驻留资源（``setup`` 前可读）。
        """
        return self._impl.expression_view()

    def edit_operator_expression(
        self,
        op: str,
        name: str | None = None,
        kind: str | None = None,
        contract: Mapping[str, object] | None = None,
        table: object = None,
        strategy: str | None = None,
    ) -> dict[str, object]:
        """编辑算符表达式（``op='add' | 'remove' | 'reset'``），返回编辑后的表达式视图。

        物理：表达式是 ``H = K + Vloc + Vh + Vxc + KB + …`` 的**算符和声明**（只加号；每项带五要素
        契约）。**编辑是声明式的（惰性）**：只改项列表，不改变任何驻留量、不触发求值；下一次
        :meth:`hpsi` 才按新表达式作用（act 是求值边界，kernel 可在 act 内合并可精确合并的项）。

        参数：
            op: ``add`` 追加一项（需 ``name`` + ``kind``）；``remove`` 按项名删一项（需 ``name``）；
                ``reset`` 回默认表达式 ``[K, Vloc, Vh, Vxc, KB]``（⇒ act 逐位回快路径）。
            name: 项名（**唯一**；默认项名 = ``kinetic`` / ``vloc`` / ``vh`` / ``vxc`` / ``kb``）。
            kind: 内置算符 kind：``kinetic``（G 空间对角 |G+k|²/2）/ ``vloc``（局域赝势）/
                ``vh``（Hartree）/ ``vxc``（XC，实空间 v_xc(r) 升 G 空间）/ ``kb``（KB 非局域）/
                ``custom``（agent 客户端自写算符，**须**配 ``contract``）。
                同一 kind 可重复出现（加法语义下即该项的倍数）。
            contract: ``kind='custom'`` 的契约声明（wave-9/20c）：``inputs``（驻留操作数名列表，
                可含 ``psi``）/ ``output``（``shape`` / ``dtype`` / ``units`` / ``layout`` 四键）+
                可选 ``physical_description``。契约只存元数据，**代码永不进 server**。内置 kind 禁带
                ``contract``。契约里加 ``structure="g_diagonal"`` 即声明**结构快路径**（server 侧
                单轮执行，对角表由 ``table`` 传入）。
            table: 结构项的对角表（``g_diagonal`` 的 ``table(G)``，一维、长度 = ``ng_w(ik)``；
                表驻留会话槽，不进 JSON metadata）。MCP 层负责解析句柄/内联后传入。
            strategy: 内置 kind 的实现策略（枚举字符串；合法值 = 该项契约的 ``strategies`` 词表，
                省略 ⇒ 固定成文的 ``canonical``，非启发式）；仅 ``op='add'`` 有效。未知策略 /
                该 kind 无此策略 / 当前会话轨不在该策略 ``tracks`` 支持集 ⇒ add 边界显式
                ``ValueError``（禁静默降级到 canonical）；``kind='custom'`` 无 strategy 维。

        前置：无（表达式是会话状态；``setup`` 之前也可编辑）。act 需要对应组就绪：``kinetic``/ψ 要
        ``eigensolve`` 组，``vloc``/``vh``/``vxc`` 要 ``potential`` 组 + 三势驻留，``kb`` 要 ``kb`` 组，
        自定义项要其 ``inputs`` 声明的操作数所属组（结构项要 ``eigensolve`` 组的 ψ）。重名 / 未知项名 /
        删到空 / 契约残缺 / 非法 strategy 一律显式报错；编辑会使已有 pending 态失效（元数据注明）。
        """
        return self._impl.edit_operator_expression(op, name=name, kind=kind, contract=contract, table=table, strategy=strategy)

    def rayleigh_ritz(
        self, ik: int, nband: int
    ) -> tuple[object, NDArray[np.float64], NDArray[np.float64], NDArray[np.complex128]]:
        """一次 Rayleigh-Ritz 子空间对角化（须先用 :meth:`hpsi` 填好 ``hpsi_apply(ik)``）。

        物理：在 ``ψ`` 张成的子空间解 ``hcc·c = ε·scc·c``，得 Ritz 值 ``ε_nk``（Hartree）与旋转矢量。
        返回 ``(status, evals, evals_all, evecs_all)``：``evals``/``evals_all`` 均 ``(nband,)`` float64
        （serial 下 ``nstart == nband``），``evecs_all`` = 旋转矩阵 ``vcc`` ``(nband, nband)``
        complex128（列矢，``ψ ← vccᵀ·ψ``）。Ritz 矢量写 ``wfc_back(ik)``、旋转后的 ``Hψ`` 写内部
        ``hpsi_rotated``。

        **不自动 accept**：要把它变成 front 须显式 :meth:`accept_wfc`。前置：
        ``allocate_eigensolve`` + 上一次 :meth:`hpsi`。
        """
        return self._impl.rayleigh_ritz(ik, nband)

    def accept_wfc(self, ik: int) -> None:
        """把 ``wfc_back(ik)`` 提升为 front（奇偶换指针，无数值运算）。

        语义：本 k 的 ``wfc`` 与 ``wfc_back`` 交换句柄 ⇒ ``eigensolve``-OK 或 ``rayleigh_ritz`` 写进
        back 的本征矢成为下一次哈密顿量作用的 ``ψ_init``。accept 之后旧 ``wfc(ik)``/``wfc_back(ik)``
        视图语义互换，**视图须重取**。
        """
        self._impl.accept_wfc(ik)

    def rho_from_wfc(
        self,
        ik: int,
        wfc_borrowed: NDArray[np.complex128] | None = None,
        occupation: NDArray[np.float64] | None = None,
    ) -> None:
        """单 k 价密度 ``ρ(r) = Σ_n f_nk|ψ_nk(r)|²``，**覆盖写**驻留 ``rho_grid()``（无返回）。

        ``rho_grid()`` 是**实空间**价密度（Bohr⁻³，C++ density 布局行序）；**单 k 覆盖写**，故跨 k 求和
        是调用方的事（:func:`adm.session.accumulate_rho`，禁 fusion）。

        参数：
            wfc_borrowed: ``(nb, ng_w(ik))`` complex128 球内系数；``None`` ⇒ 驻留
                ``wfc(ik)[: occupation.size]``（RHO_FROM_WFC 的 None 哨兵语义）。
            occupation: ``(nb,)`` float64 占据数（已含自旋简并，**未**乘 ``w_k``）；**必填**——传
                ``None`` 抛 ``TypeError``（None 只放宽 ``wfc_borrowed`` 操作数）。

        前置：``allocate_eigensolve``（wfc）+ ``setup``（``rho_grid``）。
        """
        _stress._bump_density_generation(self, self._impl.rho_from_wfc(ik, wfc_borrowed, occupation))

    def potential_grid(self) -> None:
        """三势 assembly（全驻留、无参数、无返回）：``V(G) ← V_H(G) + FFT[v_xc(r)] + V_loc(G)``。

        写出 ``potential_grid_field()``（V(r)，``(npt,)`` complex128 实空间 Hartree）与内部
        ``potential_g``（V(G)，下次 :meth:`hpsi` 的操作数）。**不把三势合并进**
        :func:`adm.session.calc_vh_vloc_vxc`（禁 fusion，F-RHO）。

        前置：``allocate_potential`` + 三分量已由 ``calc_vh_vloc_vxc`` 填好（``potential_ready``）。
        """
        self._impl.potential_grid()

    def grid_to_g(
        self,
        field_grid: NDArray[np.complex128] | None = None,
        field_g: NDArray[np.complex128] | None = None,
    ) -> None:
        """density 布局实空间 → 倒空间（正 FFT，``/npt`` 归一）：典型 ``rho_complex() → rho_g()``。

        物理：``A(G) = (1/npt)Σ_r A(r)e^{-iG·r}``。两操作数均可传 ``None`` ⇒ 驻留 ``rho_complex()`` /
        ``rho_g()``（GRID_TO_G 的 None 哨兵语义）；显式 ``field_g`` 时驻留 ``rho_g()`` 不动（mpi P>1
        语义见类 docstring）。
        前置：缺省操作数需 ``allocate_rho``。
        """
        _stress._bump_density_generation(self, self._impl.grid_to_g(field_grid, field_g))

    def g_to_grid(
        self,
        field_g: NDArray[np.complex128] | None = None,
        field_grid: NDArray[np.complex128] | None = None,
    ) -> None:
        """density 布局倒空间 → 实空间（逆 FFT，``×npt``）：典型 ``rho_g() → rho_complex()``。

        物理：``A(r) = Σ_G A(G)e^{iG·r}``（系数上的 ``1/Ω`` 归一是调用方约定，本原语只做 FFT 对）。
        两操作数均可传 ``None`` ⇒ 驻留 ``rho_g()`` / ``rho_complex()``。
        前置：缺省操作数需 ``allocate_rho``。
        """
        _stress._bump_density_generation(self, self._impl.g_to_grid(field_g, field_grid))

    # ---- 标量访问器 ---------------------------------------------------------------
    @property
    def backend(self) -> str:
        """本 session 的 backend 名（``"threads"`` / ``"mpi"`` / ``"gpu"``；构造时定，永不变）。"""
        return self._impl.backend

    @property
    def n_threads(self) -> int:
        """FFTW 全局 planner 的线程数（进程级一次初始化；多 session 共享，不随 session 变）。

        GPU 轨只回读构造参数（并行度由设备决定，本值不对应 CUDA 配置）。
        """
        return self._impl.n_threads

    @property
    def closed(self) -> bool:
        """``clean()`` 后为 True（驻留资源已释放；除 ``setup()`` 外入口均 ``RuntimeError``）。"""
        return self._impl.closed

    @property
    def n_ranks(self) -> int:
        """并行 rank 数（无量纲计数）：mpi 轨 = server 子进程的 ``mpirun -n P``；其余轨恒 1。

        threads 轨的并行维度是 ``n_threads``（进程内 FFTW/OpenBLAS 线程），gpu 轨是单设备，
        两者都不是 rank 并行，故为 1。用途：判断 ``nplane_local`` / ``ng_local_density`` 是
        **全局等价量**（mpi 轨按 ADR-0041 D7 给串行等价量）还是本进程真值。
        """
        return int(self._impl.n_ranks) if self.backend == "mpi" else 1

    @property
    def residency_bytes(self) -> int:
        """驻留缓冲字节账（单位 **byte**；内存/显存预算诊断，**不是**物理量、不做单位换算）。

        口径按 backend（账在 Python 侧算，零 C++ 改动）：

        - threads：registry 驱动逐已就绪组的已暴露场累加 ``nbytes``（含逐 k / 逐物种槽；视图零
          拷贝故测量近乎免费）；
        - gpu：device 侧既有真值（``GpuSession.residency_bytes``）；
        - mpi：registry 形状规则估算（layout 尺寸场精确；逐物种 ragged 径向表尺寸只在 server
          侧，本层**不**为了诊断发起数据平面传输 ⇒ 该口径是下界）。

        ``clean()`` 之后为 0。非物理量：不要拿它参与能量/力的任何换算。
        """
        from ._bytes import resident_bytes  # 惰性：adm.session 只下沉到 adm.mcp._fields/_registry 叶子

        return resident_bytes(self)

    @property
    def ngrid_x(self) -> int:
        """padded FFT 网格 x 轴点数（抗混叠 ``4·hmax+1``；wave/density 两布局共用）。"""
        return self._impl.ngrid_x

    @property
    def ngrid_y(self) -> int:
        """padded FFT 网格 y 轴点数（抗混叠；与 ``ngrid_x``/``ngrid_z`` 相乘得 ``npt``）。"""
        return self._impl.ngrid_y

    @property
    def ngrid_z(self) -> int:
        """padded FFT 网格 z 轴点数（抗混叠；与 ``ngrid_x``/``ngrid_y`` 相乘得 ``npt``）。"""
        return self._impl.ngrid_z

    @property
    def volume(self) -> float:
        """原胞体积 ``Ω = |det A|``，单位 **Bohr³**（由 setup 的 ``lattice`` 定，与 cutoff 无关）。"""
        return self._impl.volume

    @property
    def nk(self) -> int:
        """k 点数（= setup 传入 ``k_cart`` 的行数；本库不做对称性约化，全为显式 k）。"""
        return self._impl.nk

    @property
    def nband(self) -> int:
        """能带数（``allocate_eigensolve`` 时定；逐 k 驻留的球内带维）。"""
        return self._impl.nband

    @property
    def expansion_factor(self) -> int:
        """Davidson 子空间扩增倍数（``allocate_eigensolve`` 时定；子空间维 ``factor·nband``）。"""
        return self._impl.expansion_factor

    @property
    def kb_rank(self) -> int:
        """KB 投影子列秩 ``natom·Σ_l channel_l·(2l+1)``（无量纲计数；同时是 ``kb_p`` 的列数）。"""
        return self._impl.kb_rank

    @property
    def nplane_local(self) -> int:
        """本 rank 拥有的 z-pencil（stick）数（无量纲计数）；threads 轨 P=1 即全局 stick 数。"""
        return self._impl.nplane_local

    @property
    def ng_local_density(self) -> int:
        """本 rank 拥有的 density 布局行数（无量纲计数）；threads 轨 P=1 即 ``npt``。"""
        return self._impl.ng_local_density

    @property
    def setup_done(self) -> bool:
        """``setup`` 就绪位（几何/布局/场存储已建）；False 时 ``allocate_*`` 与原语都非法。"""
        return self._impl.setup_done

    @property
    def eigensolve_ready(self) -> bool:
        """eigensolve 组就绪位（``allocate_eigensolve`` 已分配 wfc/evals 缓冲）。"""
        return self._impl.eigensolve_ready

    @property
    def kb_ready(self) -> bool:
        """KB 组就绪位（``allocate_kb`` 已分配 kinetic/g_shifted/kb_p + 逐物种耦合块）。"""
        return self._impl.kb_ready

    @property
    def rho_ready(self) -> bool:
        """ρ 组就绪位（``allocate_rho`` 已分配 ``rho_complex``）。"""
        return self._impl.rho_ready

    @property
    def potential_ready(self) -> bool:
        """三势组就绪位（``allocate_potential`` 已分配 vh_g/vloc_g/vxc_grid）。"""
        return self._impl.potential_ready

    @property
    def forces_ready(self) -> bool:
        """力的 D-staging 组就绪位（``allocate_forces`` 已分配位置/电荷/ragged 表/形状因子槽）。"""
        return self._impl.forces_ready

    @property
    def forces_natom(self) -> int:
        """``allocate_forces`` 登记的原子数（未 allocate 时为 0）。"""
        return self._impl.forces_natom

    @property
    def forces_nspecies(self) -> int:
        """``allocate_forces`` 登记的物种数（未 allocate 时为 0；``kappa`` 取值域大小）。"""
        return self._impl.forces_nspecies

    @property
    def forces_cutoff_rho_hartree(self) -> float:
        """力的电荷密度截断（**Hartree**，惯例 ``4·cutoff``）；Ewald 分裂与密度 FFT 网格据此定。"""
        return self._impl.forces_cutoff_rho_hartree

    # ---- 对象访问器（map/comm/partition）--------------------------------------------
    @property
    def comm(self) -> object:
        """通讯域句柄（plain data）：mpi 轨为 server 侧通讯域描述，threads 轨 P=1 退化。

        **GPU 轨显式不支持**（``NotImplementedError``：单设备无 MPI 通讯域）。
        """
        return self._impl.comm

    @property
    def partition_wave(self) -> object:
        """波函数（wave）布局的跨 rank 划分描述符（stick/带维如何分给各 rank）。

        threads 轨 P=1 即全量；**GPU 轨显式不支持**（``NotImplementedError``）。
        """
        return self._impl.partition_wave

    @property
    def partition_density(self) -> object:
        """密度（density slab）布局的跨 rank 划分描述符（z 平面如何分给各 rank）。

        threads 轨 P=1 即全量；**GPU 轨显式不支持**（``NotImplementedError``）。
        """
        return self._impl.partition_density

    def map_wave(self, ik: int) -> object:
        """第 ``ik`` 个 k 的 wave 布局映射（plain data）：球内行序 ↔ 全局 G 下标。

        用途：取该 k 球容量 ``map_wave(ik).ngmax``（= ``ng_w(ik)``）与重构 ``G+k``（Miller 下标 ×
        ``reciprocal()``）。只读几何描述，不含场数据。
        """
        return self._impl.map_wave(ik)

    def wave_count(self, ik: int) -> int:
        """第 ``ik`` 个 k 的全局球内平面波数：消费既有布局的该 k 全局球长，MPI 首次仍可惰性建布局。"""
        return self._impl.wave_count(ik)

    def map_density(self) -> object:
        """density 布局映射（plain data）：实空间行序 ↔ C-order 网格、倒空间 Miller 三元组。

        布局桥（``adm.session.density_rows`` / ``density_g_rows``）的唯一来源：实空间与倒空间用**不同**
        的 FFTW 线性化（互为转置关系），故不能互相复用行序。只读几何描述。
        """
        return self._impl.map_density()

    # ---- 驻留视图（threads = 零拷贝视图；mpi = fetch 快照；gpu = 副本 + 就地刷新）------
    def reciprocal(self) -> NDArray[np.float64]:
        """倒格基矢 ``b_j``：``(3, 3)`` float64，单位 **Bohr⁻¹**（``a_i·b_j = 2πδ_ij``）。

        threads 轨零拷贝视图；mpi/gpu 轨是**副本**（客户端复算 / device 快照）。
        """
        return self._impl.reciprocal()

    def lattice(self) -> NDArray[np.float64]:
        """晶格矢量 ``a_i``：行主序 ``(3, 3)`` float64，单位 **Bohr**（setup 入参的回读）。"""
        return self._impl.lattice()

    def stick_columns_wave(self) -> NDArray[np.int32]:
        """wave 布局并集棒表：``(2·nstick,)`` int32，逐 stick 展平的 ``(ix, iy)``。

        FFT 的 z-pencil 几何（无量纲整数网格下标），不含物理量。
        """
        return self._impl.stick_columns_wave()

    def stick_columns_density(self) -> NDArray[np.int32]:
        """density 布局棒表：``(2·nx·ny,)`` int32，fullmesh 下全局棒号的固定序 ``(ix, iy)``。

        density 布局是整张网格（不做球截断），故棒号覆盖全部 ``nx·ny`` 列。
        """
        return self._impl.stick_columns_density()

    def wfc(self, ik: int) -> NDArray[np.complex128]:
        """``ψ_nk(G)`` 的 **front** 系数：``(nband, ng_w(ik))`` complex128，倒空间球内系数。

        归一约定 ``Σ_G|ψ_nk(G)|² = 1``（``ψ(r)=(1/√Ω)Σ_G ψ_G e^{iGr}``）。别名契约：
        ``eigensolve``-OK / ``accept_wfc`` 会奇偶换 front ⇄ back 指针，之后本视图须**重取**（旧视图
        此时指向 back，内容未定义）。只取前 ``nb_occ`` 行参与密度累加是合法零拷切片。
        """
        return self._impl.wfc(ik)

    def wfc_back(self, ik: int) -> NDArray[np.complex128]:
        """``wfc(ik)`` 的另一半 ping-pong 缓冲：``(nband, ng_w(ik))`` complex128，同归一约定。

        Davidson/RR 把 Ritz 矢量写到 back，``accept_wfc`` 才提升为 front；写前的 back 是上一代本征矢
        （不是零），故不要把它当 scratch 读。
        """
        return self._impl.wfc_back(ik)

    def evals(self, ik: int) -> NDArray[np.float64]:
        """本征值 ``ε_nk``：``(nband,)`` float64，单位 **Hartree**（升序，最低带在前）。

        ``eigensolve``-OK / ``solve_warm`` 的 RR 旁路会重写它（后者经 ``push_evals``）。
        """
        return self._impl.evals(ik)

    def hpsi_apply(self, ik: int) -> NDArray[np.complex128]:
        """``H·ψ`` 的驻留结果槽：``(nband, ng_w(ik))`` complex128（``hpsi`` 的 ``result=None`` 目标）。

        内容只在最近一次 ``hpsi(ik, ..., None)`` 后有效；未算过时是分配残留值（scratch 角色，不是
        物理可观测量）。
        """
        return self._impl.hpsi_apply(ik)

    def kinetic(self, ik: int) -> NDArray[np.float64]:
        """动能对角 ``|G+k|²/2``：``(ng_w(ik),)`` float64，单位 **Hartree**（ħ²/2m=1）。

        内容由 :func:`adm.session.init_gplusk_ekin_kb` 填（每 setup 一次）；同一数组也是 Teter 预条件
        器与 Davidson 的输入。
        """
        return self._impl.kinetic(ik)

    def g_shifted(self, ik: int) -> NDArray[np.float64]:
        """球内波矢 ``G+k``：``(ng_w(ik), 3)`` float64，单位 **Bohr⁻¹**。

        注意它**不是** ``G``：KB 投影子自变量与动能都从这个量来（非 Γ 点 k 下二者不同）。
        """
        return self._impl.g_shifted(ik)

    def kb_p(self, ik: int) -> NDArray[np.complex128]:
        """KB 投影子矩阵 ``P``：``(ng_w(ik), kb_rank)`` complex128，
        ``P[G,(a,i)] = β̃_i(G+k)·e^{-i(G+k)·R_a}``。

        与逐物种耦合块 ``kb_c_block(kappa)``（+ 块列偏移 ``kb_c_block_offsets``）合起来给出
        ``H_KB = (1/Ω)·P·C·P†``（矩阵自由，不物化 ng×ng；25f-4 块契约）。
        """
        return self._impl.kb_p(ik)

    def rho_grid(self) -> NDArray[np.float64]:
        """**实空间**价密度 ``ρ_val(r)``：``(npt,)`` float64，单位 **Bohr⁻³**，C++ density slab 布局。

        **不是** C-order 网格（slab flat 偏移 ``z*nx*ny+y*nx+x``，x 最快）：读成 C-order 须经布局桥
        ``gather_rows(rho_grid(), density_rows(session))``（零拷等价视图
        ``rho_grid().reshape(nz,ny,nx).transpose(2,1,0)``）；C-order→slab 写向是 ``scatter_rows``
        （见 :meth:`push_rho_grid`）。且 ``rho_from_wfc`` 每 k **覆盖写**它，故它不能当累加器
        （跨 k 求和用 ``accumulate_rho``）。
        """
        return self._impl.rho_grid()

    def rho_complex(self) -> NDArray[np.complex128]:
        """ρ(r) 的**复数加宽** FFT 缓冲：``(npt,)`` complex128，同 density 实空间 slab 行序。

        角色：``grid_to_g`` 的缺省实空间操作数（实数密度到场 FFT 输入的加宽），虚部物理上应为 0。
        由 ``push_rho_complex`` 写、``g_to_grid`` 可覆盖写。读写方向同 :meth:`rho_grid`
        （``gather_rows`` 读出 C-order / ``scatter_rows`` 写入 slab）。
        """
        return self._impl.rho_complex()

    def rho_g(self) -> NDArray[np.complex128]:
        """**倒空间**密度 ``ρ(G)``：``(npt,)`` complex128，density G 布局行序（含 padding 全网格）。

        归一：``ρ(G)=(1/Ω)∫ρ(r)e^{-iG·r}dr`` 的离散对应（与 ``grid_to_g`` 的 ``/npt`` 约定配对；
        ``G=0`` 分量即 ``N_e/Ω``）。
        """
        return self._impl.rho_g()

    def potential_grid_field(self) -> NDArray[np.complex128]:
        """**实空间**总势 ``V(r)``：``(npt,)`` complex128（物理上实），单位 **Hartree**。

        由 :meth:`potential_grid` 的 assembly 写出（``V_H+V_loc+V_xc``）；名字带 ``_field`` 以区别于
        同名**原语** ``potential_grid()``（一个算、一个取）。虚部是 FFT 舍入误差（≤1e-16 量级）。
        """
        return self._impl.potential_grid_field()

    def vh_g(self) -> NDArray[np.complex128]:
        """**倒空间** Hartree 势 ``V_H(G)``：``(npt,)`` complex128，单位 **Hartree**。

        ``V_H(G)=4πρ_val(G)/G²``（``G=0`` 置 0，库仑发散由背景中性化吸收）；只由**价**密度产生
        （NLCC 芯不进 Hartree）。内容由 :func:`adm.session.calc_vh_vloc_vxc` 每迭代填。
        """
        return self._impl.vh_g()

    def vloc_g(self) -> NDArray[np.complex128]:
        """**倒空间**局域赝势 ``V_loc(G)``：``(npt,)`` complex128，单位 **Hartree**。

        ``V_loc(G)=Σ_κ Ṽ_κ(G)·S_κ(G)``，含**有限**的 ``G=0`` 分量（``α_Z``，必须留在 H 里）。与 ρ 无关，
        但每离子步重算（结构因子随位置变）。
        """
        return self._impl.vloc_g()

    def vxc_grid(self) -> NDArray[np.float64]:
        """**实空间** XC 势 ``v_xc(r)``：``(npt,)`` float64，单位 **Hartree**（同 density 实空间行序）。

        输入密度是 ``ρ_val+ρ_core``（NLCC 芯只进 XC）；本视图只是势分量（能量侧的 ``ε_xc`` 由
        ``calc_energy`` 内部取）。
        """
        return self._impl.vxc_grid()

    def vxc_complex(self) -> NDArray[np.complex128]:
        """``v_xc(r)`` 的复数加宽 scratch：``(npt,)`` complex128（``potential_grid`` assembly 的中间量）。

        GPU 轨是驻留 scratch 的第一类槽，threads/mpi 轨由 C++ context 内部持有；语义同 ``vxc_grid``
        （虚部应为 0）。不是独立物理量，审计/诊断用途。
        """
        return self._impl.vxc_complex()

    def vxc_g(self) -> NDArray[np.complex128]:
        """**倒空间** XC 势 ``V_xc(G)``：``(npt,)`` complex128，单位 **Hartree**。

        在 assembly 里中间量与结果共用同一槽（GPU 轨）：``fft(vxc_grid)`` 之后会被
        ``(vh+vxc)+vloc`` 覆盖写。故读它之前须确认最近一次 assembly 的意图。
        """
        return self._impl.vxc_g()

    def positions(self) -> NDArray[np.float64]:
        """离子位置 ``R_a``：``(natom, 3)`` float64，单位 **Bohr**（笛卡尔坐标）。

        内容由 :func:`adm.session.set_positions_charges`（或 ``fill_forces_staging``）填；每离子步可重调。
        """
        return self._impl.positions()

    def charges(self) -> NDArray[np.float64]:
        """逐原子价电荷 ``Z_κ(a)``：``(natom,)`` float64（**无量纲**，价电子数）。

        ``N_e = Σ_a Z_κ(a)`` 是 SCF 守恒量；Ewald 与力共用同一口径。
        """
        return self._impl.charges()

    def vloc_form_factor(self, kappa: int) -> NDArray[np.complex128]:
        """物种 ``kappa`` 的局域赝势形状因子 ``Ṽ_κ(G)``：``(npt,)`` complex128（**Hartree**，density G 行序）。

        **单位结构因子**求值（``S_κ ≡ 1``），故是逐物种量；总 ``V_loc(G)`` 由
        :func:`adm.session.calc_vh_vloc_vxc` 乘上各自 ``S_κ`` 后求和。
        """
        return self._impl.vloc_form_factor(kappa)

    def core_form_factor(self, kappa: int) -> NDArray[np.complex128]:
        """物种 ``kappa`` 的 NLCC 芯密度形状因子：``(npt,)`` complex128（density G 行序）。

        ``presence=0`` 的物种上**长度为 0**（空表即"无芯"，与 C++ 不分配该槽同形）——读侧须以
        ``.size`` 判分支，不能假设非空。
        """
        return self._impl.core_form_factor(kappa)

    # ---- push 写点（seam：threads = 视图写，MPI = scatterv；见 ADR-0041 D7）------------
    def push_g_shifted(self, ik: int, values: NDArray[np.float64]) -> NDArray[np.float64]:
        """写 ``g_shifted(ik)``（``(ng_w(ik),3)`` **Bohr⁻¹** 的 ``G+k``），返回写入的数组。

        三轨差异：threads = 零拷贝视图整片赋值并返回视图本身；mpi = 逆置换 + ``PUSH_FIELD``
        （scatterv）并返回调用方数组；gpu = 下发 device 槽 + 刷新存活快照。调用侧不看返回值。
        """
        return self._impl.push_g_shifted(ik, values)

    def push_kinetic(self, ik: int, values: NDArray[np.float64]) -> NDArray[np.float64]:
        """写 ``kinetic(ik)``（``(ng_w(ik),)`` **Hartree** 的 ``|G+k|²/2``），返回写入的数组。"""
        return self._impl.push_kinetic(ik, values)

    def push_vloc_form_factor(
        self, kappa: int, values: NDArray[np.complex128]
    ) -> NDArray[np.complex128]:
        """写 ``vloc_form_factor(kappa)``（``(npt,)`` complex128 **Hartree** 的 ``Ṽ_κ(G)``），返回写入的数组。"""
        return self._impl.push_vloc_form_factor(kappa, values)

    def push_core_form_factor(
        self, kappa: int, values: NDArray[np.complex128]
    ) -> NDArray[np.complex128]:
        """写 ``core_form_factor(kappa)``（``(npt,)`` complex128 的 NLCC 芯形状因子），返回写入的数组。

        ``presence=0`` 的物种槽长为 0，此时只接受空数组（形状逐维相同是 gpu/mpi 轨的硬校验）。
        """
        return self._impl.push_core_form_factor(kappa, values)

    def push_rho_complex(self, values: NDArray[np.complex128]) -> NDArray[np.complex128]:
        """写 ``rho_complex()``（``(npt,)`` complex128 的实空间密度 FFT 缓冲），返回写入的数组。"""
        return _stress._bump_density_generation(self, self._impl.push_rho_complex(values))

    def push_rho_grid(self, values: NDArray[np.float64]) -> NDArray[np.float64]:
        """写 ``rho_grid()``（``(npt,)`` float64 **Bohr⁻³** 的实空间价密度），返回写入的数组。

        典型用途：把 caller-owned C-order 密度经布局桥 ``scatter_rows``（C-order→slab）后写回驻留
        （收敛后算力，或混合后推进下一代）。
        """
        return _stress._bump_density_generation(self, self._impl.push_rho_grid(values))

    def push_rho_g(self, values: NDArray[np.complex128]) -> NDArray[np.complex128]:
        """写 ``rho_g()``（``(npt,)`` complex128 的**倒空间**价密度系数），返回写入的数组。

        归一化同 :meth:`rho_g`（``ρ(G)=(1/Ω)∫ρ(r)e^{-iG·r}dr`` 的离散对应）。典型用途：把
        群平均后的对称密度写回，使下一代势由对称密度产生（``grid_to_g`` 之外的显式注入点）。
        """
        return _stress._bump_density_generation(self, self._impl.push_rho_g(values))

    def push_vh_g(self, values: NDArray[np.complex128]) -> NDArray[np.complex128]:
        """写 ``vh_g()``（``(npt,)`` complex128 **Hartree** 的 ``V_H(G)``），返回写入的数组。"""
        return self._impl.push_vh_g(values)

    def push_vloc_g(self, values: NDArray[np.complex128]) -> NDArray[np.complex128]:
        """写 ``vloc_g()``（``(npt,)`` complex128 **Hartree** 的 ``V_loc(G)``），返回写入的数组。"""
        return self._impl.push_vloc_g(values)

    def push_vxc_grid(self, values: NDArray[np.float64]) -> NDArray[np.float64]:
        """写 ``vxc_grid()``（``(npt,)`` float64 **Hartree** 的 ``v_xc(r)``），返回写入的数组。"""
        return _stress._note_vxc_grid_write(self, self._impl.push_vxc_grid(values))

    def push_wfc(self, ik: int, values: NDArray[np.complex128]) -> NDArray[np.complex128]:
        """写 ``wfc(ik)``（``(nband, ng_w(ik))`` complex128 **front** 系数），返回写入的数组。

        典型用途：首代播种（``init_wfc``）或暖启动重启写上一代本征矢。没有 ``push_wfc_back``：back
        只由内核写。
        """
        return self._impl.push_wfc(ik, values)

    def push_evals(self, ik: int, values: NDArray[np.float64]) -> NDArray[np.float64]:
        """写 ``evals(ik)``（``(nband,)`` float64 **Hartree** 的本征值），返回写入的数组。"""
        return self._impl.push_evals(ik, values)

    def push_positions(self, values: NDArray[np.float64]) -> NDArray[np.float64]:
        """写 ``positions()``（``(natom, 3)`` float64 **Bohr** 的离子位置），返回写入的数组。"""
        return self._impl.push_positions(values)

    def push_charges(self, values: NDArray[np.float64]) -> NDArray[np.float64]:
        """写 ``charges()``（``(natom,)`` float64 **无量纲**的逐原子价电荷 ``Z_κ``），返回写入的数组。"""
        return self._impl.push_charges(values)

    # ---- 应力 E-staging（T3c-4b 绑定 + 16c-4c 三轨同形公开面）-------------------------
    def allocate_stress(self, alpha: float) -> None:
        """分配应力的 E-staging 组（**纯内存，无数值**）：12 张表 + 17 条 scratch + Ewald 表容量。

        物理：``alpha`` 是 Ewald 分裂参数（Bohr⁻²，与能量侧**同一值**；参考胞选定后视为常数，故
        pair 列表容量与反空间阻尼共用它）。**取法指路**：``alpha`` 须与 ``calc_vnn`` 回的
        ``diagnostics.alpha`` 同一值（``kernel_auto`` 时 calc_vnn 已按统一规则回显解析实值，直接
        引用即可）；缺省 ``0.0`` 三轨均报错（不隐式默认，须显式传）。分配内容 = 密度球内
        ``G``/``|G|²``/``S(G)``、纯
        ``v_xc(G)``、UPF 的 ``V_loc(r)`` 与 ``ρ_c(r)``、Ewald 的 G 球与 pair 列表（三表各一对）。
        范围：``nspin=1`` / LDA（``lda_pz``）/ NCPP **单物种**（``stress.h`` 假设；多物种会在服务
        端被拒）。

        前置：``setup`` + ``allocate_eigensolve`` + ``allocate_kb`` + ``allocate_forces`` +
        ``allocate_pwproj``（或 ``init_pwproj_tables``）——逐物种槽位定尺取自 pwproj F 组径向表
        （25e-3b 删 D 径向四槽后无第二来源；threads 轨未备料即 ``RuntimeError`` 点明
        ``allocate_pwproj``）。应力与力共享同一份 UPF 表/positions/charges，只在最后一层微分
        分叉。就绪位 ``stress_ready`` 置真。C++ 侧方法名仍是 ``prepare_stress``。
        """
        self._impl.allocate_stress(float(alpha))

    def stress_kinetic(
        self, ik: int, occupation: NDArray[np.float64]
    ) -> tuple[object, NDArray[np.float64]]:
        """① 动能项的**单 k** 分量，返回 ``(status, stress_6)``：``stress_6`` 长 6（Voigt 序
        ``xx,yy,zz,yz,xz,xy``，**Hartree/Bohr³**，拉伸为正）。

        物理：``σ^kin_ij = −(1/Ω)Σ_n f_nk Σ_G |c_nk(G)|²·q_i q_j``（``q = G+k``，无 ``δ`` 项）。
        ``occupation`` = ``f_nk``（**未乘 k 权重**：k 权重与跨 k 求和留调用方，禁内核编排）。
        前置：staging 已填（``init_stress_staging``）。非 OK 时 ``stress_6`` 不可信（mpi 轨给全 0
        占位）。
        """
        return self._impl.stress_kinetic(int(ik), occupation)

    def stress_nonlocal(
        self,
        ik: int,
        occupation: NDArray[np.float64],
        angular_by_species: Sequence[NDArray[np.int32]],
        kb_overlap: NDArray[np.complex128],
    ) -> tuple[object, NDArray[np.float64]]:
        """⑤ KB 非局域项的**单 k** 分量，返回 ``(status, stress_6)``。

        物理：投影子径向导数通量 ``σ^nl_ij = −(1/Ω)Σ_n f_nk Σ_{ab} becp*_na·D_ab·becp_nb·(∂…``；
        ``kb_overlap`` = ``becp = c^T·conj(P)``（即 ``P†c`` 的 (band,projector) 形，⟨β_a|ψ_n⟩）
        ``(nb_occ, kb_rank)`` 是**调用方给的全局量**（Python 由驻留
        ``wfc(ik)`` 与 ``kb_p(ik)`` 收缩，核不重算）。``angular_by_species`` 单元素 = 单物种（每投影
        子的 ``l``，行序须等于 mapping 通道序——``init_pwproj_tables`` 显式下行并驻留的 F 组通道表）。
        """
        return self._impl.stress_nonlocal(int(ik), occupation, angular_by_species, kb_overlap)

    def stress_hartree(self, hartree_energy: float) -> tuple[object, NDArray[np.float64]]:
        """② Hartree 项（**全局**），返回 ``(status, stress_6)``。

        物理：``σ^har_ij = −δ_ij·E_H/Ω + 4π Σ_{G≠0}|ρ(G)|²G_iG_j/G⁴``；``hartree_energy`` = ``E_H``
        （Hartree，与驻留 ``rho_g()`` 同一 G 集合算得）。
        """
        return self._impl.stress_hartree(float(hartree_energy))

    def stress_xc(
        self, exchange_correlation_energy: float
    ) -> tuple[object, NDArray[np.float64]]:
        """③ XC(LDA-PZ) 项（**全局**），返回 ``(status, stress_6)``。纯对角。

        物理：``σ^xc_ij = +δ_ij·(E_xc − ∫v_xc ρ_val)/Ω``；读驻留 ``vxc_grid()``/``rho_grid()``。
        """
        return self._impl.stress_xc(float(exchange_correlation_energy))

    def stress_local(self, local_energy: float) -> tuple[object, NDArray[np.float64]]:
        """④ 局域赝势项（**全局**），返回 ``(status, stress_6)``。

        物理：``σ^loc_ij = −δ_ij·E_loc/Ω − 2Σ_G (dṽ/dG²)Re[ρ*S]G_iG_j``；读 staging 的 ``V_loc(r)``。
        """
        return self._impl.stress_local(float(local_energy))

    def stress_nlcc(self, nlcc_energy: float) -> tuple[object, NDArray[np.float64]]:
        """⑦ NLCC 芯密度项（**全局，实验性**），返回 ``(status, stress_6)``。

        物理：``σ^cc_ij = −δ_ij·E_cc/Ω + Σ_{G≠0}(dρ_c/dG) 通量``；读 staging 的纯 ``v_xc(G)`` 与
        ``ρ_c(r)``（**不是** potential 组组装后的总 ``V(G)``）。
        """
        return self._impl.stress_nlcc(float(nlcc_energy))

    def stress_ewald(
        self,
        ewald_reciprocal_energy: float,
        total_charge: float,
        g_count: int,
        pair_count: int,
    ) -> tuple[object, NDArray[np.float64]]:
        """⑥ Ewald（离子-离子）项（**全局**），返回 ``(status, stress_6)``。

        物理：倒空间阻尼和 + 实空间 pair 和的应变导数；``ewald_reciprocal_energy`` = ``E_rec``（Ewald
        总能的倒空间那一半），``total_charge`` = ``ΣZ``。``g_count``/``pair_count`` 是 staging 表的
        **全局**条目数（MPI 轨由服务端按块切分推出本 rank 条目数）。G 球与 pair 列表必须**分布**
        在各 rank（复制会按 P 倍重复计数）。
        """
        return self._impl.stress_ewald(
            float(ewald_reciprocal_energy), float(total_charge), int(g_count), int(pair_count)
        )

    # ---- 自旋 / GGA 的 XC 三项（18f；per-channel 场由调用方给，三轨同形）------------------
    def stress_xc_spin(
        self,
        exchange_correlation_energy: float,
        vxc_spin: NDArray[np.float64],
        rho_spin: NDArray[np.float64],
    ) -> tuple[object, NDArray[np.float64]]:
        """③′ 自旋（nspin=2）XC **per-channel 对角**项（**全局**），返回 ``(status, stress_6)``。

        物理：``σ^xc,spin_ij = +δ_ij·(E_xc_total − Σ_s∫v_xc^s ρ_s)/Ω``（纯对角）。``vxc_spin``/
        ``rho_spin`` 是 ``(npt, 2)`` 实空间场（通道末轴，C-order 全网格），``v_xc^s`` 必须是**完整**
        GGA 自旋势（含通量散度；只喂 ``vrho`` 会漏项）；``exchange_correlation_energy`` = 全局
        ``E_xc_total``（Hartree，与两块 slab 同一胞）。ζ=0 时与 :meth:`stress_xc` 机器精度一致。
        """
        return self._impl.stress_xc_spin(
            float(exchange_correlation_energy), vxc_spin, rho_spin
        )

    def stress_gga_flux(
        self, flux_cart: NDArray[np.float64], gradient_cart: NDArray[np.float64]
    ) -> tuple[object, NDArray[np.float64]]:
        """③″ GGA XC 的 vsigma **通量项**（**全局**），返回 ``(status, stress_6)``。

        物理：``σ^flux_ij = −(1/npt)Σ_r A_i·(∂_jρ)``，``A = 2·vsigma·∇ρ`` 由势管线算好（本原语不
        重算 vsigma、无 FFT）。``flux_cart``/``gradient_cart`` 是 ``(npt, 3)`` 实空间场（分量末轴）。
        完整 GGA XC 应力 = 对角项（:meth:`stress_xc` / :meth:`stress_xc_spin`）**加**本项。
        """
        return self._impl.stress_gga_flux(flux_cart, gradient_cart)

    def stress_flux_spin(
        self, flux_spin: NDArray[np.float64], gradient_spin: NDArray[np.float64]
    ) -> tuple[object, NDArray[np.float64]]:
        """③‴ 自旋 GGA XC 的**交叉通道通量项**（**全局**），返回 ``(status, stress_6)``。

        物理：``σ^flux,spin_ij = −(1/npt)Σ_r[A_up,i·∂_jρ_up + A_down,i·∂_jρ_down]``，``A_up``/
        ``A_down`` 是 ``calc_gga_flux_spin`` 已算好的通量场（交叉通道 ``vsigma_ud`` 无因子 2）。
        ``flux_spin``/``gradient_spin`` 是 ``(npt, 2, 3)`` 实空间场。
        """
        return self._impl.stress_flux_spin(flux_spin, gradient_spin)

    @property
    def stress_ready(self) -> bool:
        """应力 staging 是否已 ``allocate_stress``（对应 C++ ``prepare_stress`` 的就绪位）。"""
        return self._impl.stress_ready

    @property
    def stress_alpha(self) -> float:
        """``allocate_stress`` 的 Ewald 分裂参数 ``alpha``（Bohr⁻²）。"""
        return self._impl.stress_alpha

    @property
    def stress_ewald_g_capacity(self) -> int | None:
        """Ewald G 球表容量上界（行数）；``None`` = 「无上界」（该 backend 的表按 push 增长）。"""
        return self._impl.stress_ewald_g_capacity

    @property
    def stress_ewald_pair_capacity(self) -> int | None:
        """Ewald pair 表容量上界（条目数）；``None`` = 「无上界」（同上）。"""
        return self._impl.stress_ewald_pair_capacity

    @property
    def stress_projector_count(self) -> int:
        """单物种投影子数 ``nproj``（KB 列秩的构成量）。"""
        return self._impl.stress_projector_count

    @property
    def stress_radial_size(self) -> int:
        """单物种赝势径向网格点数 ``nmesh``（径向表长度）。"""
        return self._impl.stress_radial_size

    def stress_g_cart(self) -> NDArray[np.float64]:
        """密度球内 ``G`` ``(ng_density, 3)``（Bohr⁻¹；行序 = 核的求和序），Python 填。"""
        return self._impl.stress_g_cart()

    def stress_g_squared(self) -> NDArray[np.float64]:
        """``|G|²`` ``(ng_density,)``（Bohr⁻²，与 ``stress_g_cart`` 同序），Python 填。"""
        return self._impl.stress_g_squared()

    def stress_structure_factor(self, kappa: int = 0) -> NDArray[np.complex128]:
        """物种 ``kappa`` 的单位权重结构因子 ``S_κ(G)`` ``(ng_density,)``，Python 填。"""
        return self._impl.stress_structure_factor(int(kappa))

    def stress_vxc_g(self) -> NDArray[np.complex128]:
        """**纯** ``v_xc(G)`` ``(ng_density,)``（NLCC 项自变量；不是组装后的总 ``V(G)``），Python 填。"""
        return self._impl.stress_vxc_g()

    def stress_ewald_g_cart(self) -> NDArray[np.float64]:
        """Ewald G 球 ``(g_count, 3)``（Bohr⁻¹；前 ``g_count`` 行有效），Python 填。"""
        return self._impl.stress_ewald_g_cart()

    def stress_ewald_g_squared(self) -> NDArray[np.float64]:
        """Ewald G 球的 ``|G|²`` ``(g_count,)``，Python 填。"""
        return self._impl.stress_ewald_g_squared()

    def stress_ewald_structure_factor(self) -> NDArray[np.complex128]:
        """Ewald 电荷权重结构因子 ``S_Z(G)`` ``(g_count,)``，Python 填。"""
        return self._impl.stress_ewald_structure_factor()

    def stress_pair_vectors(self) -> NDArray[np.float64]:
        """Ewald pair 矢量 ``R+τ_a−τ_b`` ``(pair_count, 3)``（Bohr），Python 填。"""
        return self._impl.stress_pair_vectors()

    def stress_pair_distances(self) -> NDArray[np.float64]:
        """Ewald pair 距离 ``r`` ``(pair_count,)``（Bohr，已排除 ``r → 0``），Python 填。"""
        return self._impl.stress_pair_distances()

    def stress_pair_charge_products(self) -> NDArray[np.float64]:
        """Ewald pair 电荷积 ``Z_a·Z_b`` ``(pair_count,)``（无量纲），Python 填。"""
        return self._impl.stress_pair_charge_products()

    def stress_local_radial(self, kappa: int = 0) -> NDArray[np.float64]:
        """物种 ``kappa`` 的 ``V_loc,κ(r)`` ``(nmesh_κ,)``（Hartree，UPF ``local`` 原样），Python 填。"""
        return self._impl.stress_local_radial(int(kappa))

    def stress_core_radial(self, kappa: int = 0) -> NDArray[np.float64]:
        """物种 ``kappa`` 的 NLCC **体**密度 ``ρ_c,κ(r)`` ``(nmesh_κ,)``（Bohr⁻³），Python 填。"""
        return self._impl.stress_core_radial(int(kappa))

    def stress_positions(self, kappa: int = 0) -> NDArray[np.float64]:
        """物种 ``kappa`` 的原子子集坐标 ``(natom_κ, 3)`` 平铺（Bohr），Python 填。"""
        return self._impl.stress_positions(int(kappa))

    def stress_valence_charge(self, kappa: int = 0) -> NDArray[np.float64]:
        """物种 ``kappa`` 的价电荷 ``Z_κ`` 标量槽（长 1，无量纲），Python 填。"""
        return self._impl.stress_valence_charge(int(kappa))

    def push_stress_g_cart(self, values: NDArray[np.float64]) -> NDArray[np.float64]:
        """写 ``stress_g_cart()``（``(ng_density, 3)`` Bohr⁻¹），返回写入的数组。"""
        return self._impl.push_stress_g_cart(values)

    def push_stress_g_squared(self, values: NDArray[np.float64]) -> NDArray[np.float64]:
        """写 ``stress_g_squared()``（``(ng_density,)`` Bohr⁻²），返回写入的数组。"""
        return self._impl.push_stress_g_squared(values)

    def push_stress_structure_factor(
        self, kappa: int, values: NDArray[np.complex128]
    ) -> NDArray[np.complex128]:
        """写物种 ``kappa`` 的 ``S_κ(G)``（``(ng_density,)`` 无量纲）。

        逐物种写点的参数序在本层统一为 ``(kappa, values)``（与数据平面 ``write_field`` 的
        「索引在前」契约一致）；backend 的 ``push_stress_structure_factor`` 沿用 18b 的
        ``(values, kappa)`` 序，故这里做一次显式换位。
        """
        return self._impl.push_stress_structure_factor(values, int(kappa))

    def push_stress_vxc_g(self, values: NDArray[np.complex128]) -> NDArray[np.complex128]:
        """写 ``stress_vxc_g()``（``(ng_density,)`` Hartree 的纯 ``v_xc(G)``），返回写入的数组。"""
        return self._impl.push_stress_vxc_g(values)

    def push_stress_ewald_g_cart(self, values: NDArray[np.float64]) -> NDArray[np.float64]:
        """写 ``stress_ewald_g_cart()`` 的前 ``len(values)`` 行（Ewald G 球），返回写入的数组。"""
        return self._impl.push_stress_ewald_g_cart(values)

    def push_stress_ewald_g_squared(self, values: NDArray[np.float64]) -> NDArray[np.float64]:
        """写 ``stress_ewald_g_squared()`` 的前 ``len(values)`` 行，返回写入的数组。"""
        return self._impl.push_stress_ewald_g_squared(values)

    def push_stress_ewald_structure_factor(
        self, values: NDArray[np.complex128]
    ) -> NDArray[np.complex128]:
        """写 ``stress_ewald_structure_factor()`` 的前 ``len(values)`` 行（``S_Z(G)``）。"""
        return self._impl.push_stress_ewald_structure_factor(values)

    def push_stress_pair_vectors(self, values: NDArray[np.float64]) -> NDArray[np.float64]:
        """写 ``stress_pair_vectors()`` 的前 ``len(values)`` 行（pair 矢量），返回写入的数组。"""
        return self._impl.push_stress_pair_vectors(values)

    def push_stress_pair_distances(self, values: NDArray[np.float64]) -> NDArray[np.float64]:
        """写 ``stress_pair_distances()`` 的前 ``len(values)`` 条（pair 距离），返回写入的数组。"""
        return self._impl.push_stress_pair_distances(values)

    def push_stress_pair_charge_products(
        self, values: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """写 ``stress_pair_charge_products()`` 的前 ``len(values)`` 条（``Z_a·Z_b``）。"""
        return self._impl.push_stress_pair_charge_products(values)

    def push_stress_local_radial(
        self, kappa: int, values: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """写物种 ``kappa`` 的 ``V_loc,κ(r)``（``(nmesh_κ,)`` Hartree；参数序同 S_κ 那条说明）。"""
        return self._impl.push_stress_local_radial(values, int(kappa))

    def push_stress_core_radial(
        self, kappa: int, values: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """写物种 ``kappa`` 的 ``ρ_c,κ(r)``（``(nmesh_κ,)`` Bohr⁻³；参数序同 S_κ 那条说明）。"""
        return self._impl.push_stress_core_radial(values, int(kappa))

    def push_stress_positions(
        self, kappa: int, values: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """写物种 ``kappa`` 的原子子集坐标（``(natom_κ, 3)`` Bohr）。"""
        return self._impl.push_stress_positions(int(kappa), values)

    def push_stress_valence_charge(self, kappa: int, value: float) -> NDArray[np.float64]:
        """写物种 ``kappa`` 的 ``Z_κ``（标量槽长 1）。"""
        return self._impl.push_stress_valence_charge(int(kappa), float(value))
