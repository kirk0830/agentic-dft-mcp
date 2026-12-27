"""``GpuSession``：GPU 驻留轨的第三 backend（wave-4/07a，ADR-0030 增补 A1）。

**同形镜像**：本类逐方法镜像 :class:`adm.session._threads.ThreadsSession` 的**原语面**（生命周期 /
9 个热点核原语 / 标量访问器 / 对象访问器 / 视图访问器 / 20 个 ``push_X`` 写点），使
``adm.session.Session`` 的编排代码在三个 backend 之间不换形态。差别只在**执行体**：

- 驻留句柄 → :class:`adm.session._gpu.workspace.GpuWorkspace`（cupy device 数组，C++
  ``CpuCalculationContext`` 的 GPU 对应物）；同形缓冲**跨运行复用**（重入 ``setup`` 不清空
  device 内存，``clean()`` 才整批释放）。
- 9 个热点原语 → **只消费**既有 cupy 原语（ADR-0019 不复制公式）：``hamiltonian_gpu.hpsi``
  （矩阵自由 H 作用；KB 耦合按逐物种 Dij 块分块施加，25f-4 contract 的 cupy 落点）、``rayleigh_ritz_gpu.rayleigh_ritz``、``davidson_gpu.davidson``、
  ``planewave_gpu.fft_grid_to_g`` / ``fft_g_to_grid``；包装见 ``_gpu/hotops.py``。
- 会话内**唯一**的数值组合是三个 C++ 核在 GPU 上没有对应 entry 的两段胶水
  （``rho_from_wfc`` 的 ``Σ f|ψ|²`` 与 ``potential_grid`` 的 ``V(G) = (vh + fft(vxc)) + vloc``
  → ``V(r)``）；两段各自逐行对照冻结实现并在方法 docstring 注明锚点。
- ``forces``（25e-2c，ADR-0052 A3.5）消费驻留设备场（``kb_p``/形状因子/密度）与 F 组径向槽，
  在 device 上跑 :mod:`adm.scf.forces_gpu` 的导数类新核（局域/NLCC form factor 力、KB
  ``(G+k)`` 梯度收缩）；冻结的 numpy 参考 ``adm.scf.forces`` 保留作交叉验证与 Ewald 几何小表项。
- 七个 ``stress_*`` 在 device 上就地消费 staging/驻留场（:mod:`adm.scf.stress_gpu` 设备核）；
  能量标量由调用方给并按对角替换，见 ``_gpu/stress.py``；冻结的 numpy 解析核
  （``adm.scf.stress_analytic``）保留作交叉验证基准。

**视图 = 快照 + 别名刷新**（与 MPI 轨同源）：访问器每次 ``cupy.asnumpy`` 交出**新 numpy 副本**，
仍存活的副本登记在 ``self._live``（weakref），驻留场被核写入后就地刷新——从而复现 threads 轨
「先取视图、后由核写入、再读同一视图」的别名语义（``_warmstart._calc_guarded_residual`` 依赖它）。

**入口语义（唯一）**：除 ``setup()`` 外的原语/访问器一律先过 :meth:`GpuSession._open_workspace`
——它做「已 setup 且未 clean」的守卫并返回**驻留工作区**（:class:`GpuWorkspace`）；需要 cupy
构造/搬运函数的调用点从 ``workspace.cupy`` 取模块句柄，两者不混用（历史 bug：同一入口既当
工作区又当 cupy 模块用）。

**cuSOLVER 回退非静默**（ADR-0030 增补 A1 契约 4）：``rayleigh_ritz_gpu`` 在缺 cuSOLVER 时把
``nstart×nstart`` 小本征问题交回 host 原语——该回退属每次 RR 都会走到的**正常路径**，其可用性由
``rayleigh_ritz_gpu._cusolver_available()`` 显式探询（本模块不吞、不改）。

**不是 GPU 版 run**（F-ORCH）：本类只暴露原语；参考环 ``reference_scf(session, ...)`` 仍由
``adm.session._reference`` 逐原语编排，仅供对照 oracle。

**实现拆分（ADR-0028 尺寸门）**：本模块只留核心 + 生命周期 + 内部守卫/读写；9 个热点原语见
``_gpu/hotops.py``，标量/对象/几何访问器见 ``_gpu/scalars.py``，视图访问器与 ``push_X`` 写点见
``_gpu/accessors.py``，七个应力原语与 12 张 staging 表的读写见 ``_gpu/stress.py``。mixin 不持
状态，状态仍全在本类 ``__init__``（应力 host staging 归 ``GpuWorkspace.stress``）；自旋 / GGA
三个 ``stress_*`` 原语见 ``_gpu/stress_spin.py``（25e-2e，device 核在 ``adm.scf.stress_spin_gpu``）。
"""

from __future__ import annotations

import weakref
from typing import TYPE_CHECKING

import numpy as np

from adm import _BUILD_HINT, _core
from adm.scf.hamiltonian_gpu import hpsi as hpsi_cupy

from .._box_cache import BoxCacheOps
from .._box_coupling import BoxCouplingOps
from .._box_fft import BoxFftOps
from .._box_spectral import BoxSpectralOps
from .._boxes import (
    BoxOps,
    bump_positions_version,
    reset_box_versions,
    reset_positions_version,
)
from .._expression import ExpressionOps, OperatorExpression
from .._potential_group import (
    reset_potential_slot,
    reset_potential_state,
    reset_potential_versions,
)
from .._psinkr import bump_wfc_version, record_wfc_reset
from .._pwproj import record_species_meta
from .accessors import ViewAccessors, WriteAccessors
from .hotops import HotOps
from .layout import GpuLayout
from .psinkr import PsinkrOps, reset_psinkr
from .pwproj import GpuPwprojOps, _GpuKbResident
from .scalars import ObjectAccessors, ScalarAccessors
from .stress import StressOps
from .stress_spin import SpinStressOps
from .stress_staging import GpuStressDevice
from .unsupported import UnsupportedWave22Ops
from .workspace import GpuWorkspace, _import_cupy

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

_CLOSED_MESSAGE = "Session 已 clean：驻留资源已释放，须重新 setup + allocate_* 后再用"
_NO_CORE_MESSAGE = (
    "backend='gpu' 需要 C++ 扩展 adm._core 的**状态枚举**（DavidsonStatus / RayleighRitzStatus / "
    "ForcesStatus）：冻结编排层（_warmstart / _reference）以 `status == _core.binding.*.OK` 判定"
    f"成功（与 threads/mpi 轨同一枚举对象）。构建方式：{_BUILD_HINT}"
)


class GpuSession(
    HotOps,
    StressOps,
    SpinStressOps,
    UnsupportedWave22Ops,
    PsinkrOps,
    BoxOps,
    BoxCacheOps,
    BoxCouplingOps,
    BoxFftOps,
    BoxSpectralOps,
    ExpressionOps,
    ScalarAccessors,
    ObjectAccessors,
    ViewAccessors,
    WriteAccessors,
    GpuPwprojOps,
):
    """GPU 驻留轨（cupy CLI）SCF 原语面。

    典型顺序：构造 → setup → allocate_eigensolve / allocate_kb / allocate_rho /
    allocate_potential / allocate_forces / allocate_stress → 原语循环 → clean。

    参数：
        backend: 固定 ``"gpu"``（facade 传名用）。
        n_threads: 与 threads 轨同名的构造参数；GPU 轨的并行度由设备/W 决定，本参数只做记录
            与 ``n_threads`` 属性回读（不对应任何 CUDA 配置）。

    ``clean()`` 后除 ``setup()`` 外的入口一律 ``RuntimeError``；``setup()`` 可重入（**保留同形
    device 缓冲**、重建布局 ⇒ 已 ``allocate_*`` 的组失效，须重 allocate；见 ``GpuWorkspace.rebind``）。
    """

    def __init__(self, backend: str = "gpu", n_threads: int = 1) -> None:
        if backend != "gpu":
            raise NotImplementedError(f"GpuSession 只服务 backend='gpu'（收到 {backend!r}）")
        if int(n_threads) < 1:
            raise ValueError(f"n_threads 至少为 1（收到 {n_threads}）")
        if _core is None:
            raise ImportError(_NO_CORE_MESSAGE)
        cupy = _import_cupy()
        try:
            devices = int(cupy.cuda.runtime.getDeviceCount())
        except Exception as error:  # noqa: BLE001  （驱动/运行时不可用一律按无设备处理）
            raise RuntimeError(f"backend='gpu' 无法访问 CUDA 运行时：{error}") from error
        if devices <= 0:
            raise RuntimeError("backend='gpu' 没有可用的 CUDA 设备（getDeviceCount() == 0）")
        self._backend = backend
        self._n_threads = int(n_threads)
        self._closed = False
        self._layout: GpuLayout | None = None
        self._workspace: GpuWorkspace | None = None
        self._live: dict[tuple[str, int], list[weakref.ref]] = {}
        # 算符表达式是会话状态（type-register T018）：默认 `[K, Vloc, Vh, Vxc, KB]`，惰性。
        self._expression = OperatorExpression()
        # 两轮自定义项协议的 pending 态（wave-9/20c）：至多一个，第二段提交后清空。
        self._expression_pending: dict[str, object] | None = None
        # 结构快路径（wave-9/20d）的对角表 device 副本：按原表对象 id 缓存（表达式编辑即换表）。
        self._device_tables: dict[int, object] = {}
        # positions 写点快照/版本（盒几何守卫用；setup/clean/allocate_forces 作废，沿 CPU 先例）。
        self._positions_snapshot: NDArray[np.float64] | None = None

    # ---- 生命周期 -----------------------------------------------------------------
    def setup(
        self,
        lattice: NDArray[np.float64],
        cutoff: float,
        k_cart: NDArray[np.float64],
    ) -> None:
        """备料一次：几何 → 球/网格枚举（numpy 参考实现）→ device 驻留标量场（可重入）。

        重入时**复用同一 workspace**（跨 SCF 运行的 device 缓冲保留，``allocate_*`` 逐场按
        shape/dtype zero-fill 复用；形状变才重分配），不先整批 release——整批释放只发生在
        ``clean()``。已 ``allocate_*`` 的组在重入后失效（须重 allocate）。
        """
        layout = GpuLayout(lattice, cutoff, k_cart)
        workspace = self._workspace
        if workspace is None:
            workspace = GpuWorkspace(layout)
        else:
            workspace.rebind(layout)
        workspace.allocate_setup()
        self._layout = layout
        self._workspace = workspace
        self._live.clear()
        self._closed = False
        self._positions_snapshot = None
        reset_positions_version(self)
        reset_box_versions(self)  # 盒守卫三计数器作废（与盒就绪位同位）
        reset_potential_state(self)  # 势写点三版本 + 势组会话槽作废（与 threads 轨同口径防 ABA）
        record_wfc_reset(self)  # psinkr 脏事件版本表清空
        reset_psinkr(workspace)  # psinkr device 槽/标签/计数作废（重入 setup 不继承旧块）

    def clean(self) -> None:
        """释放驻留资源；之后的原语/视图入口抛 RuntimeError（setup 可重新打开）。"""
        if self._workspace is not None:
            reset_psinkr(self._workspace)  # psinkr 槽/标签/计数作废
            self._workspace.release()
        self._workspace = None
        self._layout = None
        self._live.clear()
        self._device_tables.clear()
        self._closed = True
        self._positions_snapshot = None
        reset_positions_version(self)
        reset_box_versions(self)  # 盒守卫三计数器作废（与盒就绪位同位）
        reset_potential_state(self)  # 势写点三版本 + 势组会话槽作废
        record_wfc_reset(self)  # psinkr 脏事件版本表清空（device 槽由 release 作废）

    def allocate_eigensolve(self, nband: int, expansion_factor: int) -> None:
        workspace = self._open_workspace()
        workspace.allocate_eigensolve(nband, expansion_factor)
        reset_psinkr(workspace)  # psinkr 槽标签/计数随 eigensolve 组重备料作废
        record_wfc_reset(self)
        self._live.clear()

    def allocate_kb(self, angular_momenta: NDArray[np.int32], natom: int) -> None:
        self._open_workspace().allocate_kb(angular_momenta, natom)
        self._live.clear()

    def allocate_rho(self) -> None:
        self._open_workspace().allocate_rho()
        self._live.clear()

    def allocate_potential(self) -> None:
        self._open_workspace().allocate_potential()
        self._live.clear()
        reset_potential_versions(self, ("vh", "vxc"))  # vh_g/vxc_grid 槽重建零初始化 ⇒ 版本作废
        reset_potential_slot(self)  # 势组会话槽作废（沿 threads 轨先例）

    def allocate_forces(
        self,
        natom: int,
        angular_by_species: Sequence[NDArray[np.int32]],
        radial_sizes: Sequence[int],
        presence: NDArray[np.uint8],
        species_index: NDArray[np.int32],
        cutoff_rho_hartree: float,
    ) -> None:
        index = (
            np.zeros(0, dtype=np.int64)
            if species_index is None
            else np.asarray(species_index, dtype=np.int64).reshape(-1)
        )
        record_species_meta(
            self, index, int(natom), len(list(angular_by_species)), presence=presence
        )
        self._open_workspace().allocate_forces(
            natom,
            list(angular_by_species),
            list(radial_sizes),
            presence,
            cutoff_rho_hartree,
            index,
        )
        self._live.clear()
        self._positions_snapshot = None  # 新 forces 槽位（positions 须重新写点）
        reset_positions_version(self)  # 版本槽与快照同位作废（回退分支承接）

    def push_positions(self, values: NDArray[np.float64]) -> NDArray[np.float64]:
        """写 ``positions()``（(natom, 3) Bohr）；成功后记 positions 快照与版本。

        与 threads/MPI 轨同事件化口径：内容变化才 bump ``positions_version``（同值重入不误报）。
        """
        view = self._store("positions", None, values)
        snapshot = np.asarray(view, dtype=np.float64).reshape(-1).copy()
        previous = self._positions_snapshot
        if previous is None or not np.array_equal(snapshot, previous):
            bump_positions_version(self)
        self._positions_snapshot = snapshot
        return view

    def accept_wfc(self, ik: int) -> None:
        """把 ``wfc_back(ik)`` 提升为 front（HotOps 原语）＋该 k 的 ``wfc_version`` 递增。

        psinkr 自动脏事件（沿 CPU threads/MPI 同口径）：换指针后旧实空间 ψ 块即刻失配，
        下次 ``ensure_psinkr`` / kb act s=1 命中路重建（禁静默陈旧）。
        """
        super().accept_wfc(int(ik))
        bump_wfc_version(self, int(ik))

    # ---- GPU 轨 affordance（facade 之外，供审计/诊断） -----------------------------
    def residency_bytes(self) -> int:
        """当前 device 驻留字节数（显存预算审计；含应力 staging 的逐物种槽位，``clean()`` 后为 0）。"""
        if self._workspace is None:
            return 0
        return int(self._workspace.vram_bytes())

    # ---- 内部：状态 / 守卫 / 读写 --------------------------------------------------
    def _status(self, enum_name: str, member: str) -> object:
        """``_core.binding`` 的枚举成员（与 threads/mpi 轨**同一枚举对象**，F9 枚举同一性）。"""
        if _core is None:  # pragma: no cover - 构造期已拦；防御性保留
            raise ImportError(_NO_CORE_MESSAGE)
        return getattr(getattr(_core.binding, enum_name), member)

    def _require_layout(self) -> GpuLayout:
        layout = self._layout
        if layout is None or self._workspace is None:
            raise RuntimeError("须先 setup：几何/球/网格尚未备料")
        return layout

    def _open_workspace(self) -> GpuWorkspace:
        """除 setup 外的一律入口守卫：未 setup / 已 clean ⇒ RuntimeError；返回驻留工作区。

        **唯一语义**：返回 :class:`GpuWorkspace`（device 驻留句柄）。需要 cupy 模块的调用点用
        ``self._open_workspace().cupy`` 取句柄——同一入口不再兼作「cupy 模块」。
        """
        workspace = self._workspace
        if workspace is None or self._closed:
            raise RuntimeError(_CLOSED_MESSAGE)
        self._require_layout()
        return workspace

    def _check_ik(self, ik: int, what: str) -> int:
        key = int(ik)
        if not 0 <= key < int(self._layout.nk):
            raise IndexError(f"{what} 的 k 下标 {key} 越界（nk = {int(self._layout.nk)}）")
        return key

    def _check_points(self, size: int, what: str) -> None:
        if int(size) != int(self._layout.npt):
            raise ValueError(f"{what} 长度 {int(size)} != npt {int(self._layout.npt)}")

    def _operator(self, ik: int):
        """``Hψ`` 的算符闭包（全部操作数是驻留 device 数组 ⇒ hpsi 零跨界）。"""
        workspace = self._open_workspace()
        layout = self._require_layout()
        basis = {
            "kinetic": workspace.array("kinetic", ik),
            "sphere_index": workspace.array("sphere_index", ik),
        }
        potential_g = workspace.array("potential_g")
        kb_p = workspace.array("kb_p", ik)
        kb_blocks = workspace.arrays("kb_c_block")
        kb_offsets = workspace.kb_c_block_offsets
        grid_shape = layout.grid_shape
        volume = float(layout.volume)
        return lambda coefficients: hpsi_cupy(
            coefficients, basis, potential_g, kb_p, kb_blocks, kb_offsets, grid_shape, volume
        )

    def _kb_resident_face(self) -> _GpuKbResident:
        """GPU 驻留算 P 的三接口对象（``_staging._init_kb_resident`` 用；内部名不撑公开面）。"""
        return _GpuKbResident(self)

    def _stress_device_face(self) -> GpuStressDevice:
        """GPU 应力驱动能力面（25e-2d；共享驱动 ``_stress._stress_device_face`` 鸭子判据取面）。"""
        return GpuStressDevice(self)

    def _snapshot(self, name: str, index: int | None = None) -> NDArray:
        """访问器：device → 新 numpy 副本，并登记（供后续 ``_refresh`` 复现别名可见性）。"""
        workspace = self._open_workspace()
        values = workspace.cupy.asnumpy(workspace.array(name, index))
        self._remember(name, index, values)
        return values

    def _remember(self, name: str, index: int | None, array: NDArray) -> None:
        """登记手交出去的快照（weakref：调用方丢引用即自然摘除，不持内存；同 MPI 轨口径）。"""
        key = (name, -1 if index is None else int(index))
        refs = [ref for ref in self._live.get(key, []) if ref() is not None]
        if not any(ref() is array for ref in refs):
            refs.append(weakref.ref(array))
        self._live[key] = refs

    def _store(self, name: str, index: int | None, values: NDArray) -> NDArray:
        """``push_X``：调用方 numpy → 驻留 device 槽（形状须与驻留槽逐维相同）。"""
        workspace = self._open_workspace()
        target = workspace.array(name, index)
        array = np.asarray(values, dtype=np.dtype(target.dtype))
        if array.shape != target.shape:
            raise ValueError(
                f"push_{name} 的形状 {array.shape} 与驻留槽 {tuple(target.shape)} 不符"
            )
        target[...] = workspace.cupy.asarray(array)
        self._refresh(name, index)
        return array

    def _expression_store(self, ik: int, values: NDArray) -> None:
        """act 结果写回驻留 ``hpsi_apply(ik)``（GPU 轨 = host numpy → device 槽 + 快照刷新）。"""
        self._store("hpsi_apply", ik, values)

    def _structured_diag(self, coefficients: NDArray, table: NDArray) -> NDArray:
        """结构快路径的 device 对角乘（wave-9/20d）：``table(G)·ψ`` 在 GPU 上算。

        act 的操作数与结果都是 host numpy 口径，故 ψ 上传/结果拷回不可避免；**对角乘本身在
        device 上**（cupy），表按**原表对象 id** 缓存上 device（同一表达式反复 act 只上传一次；
        表达式编辑换表对象即自然失效，``clean`` 清空）。跨 act 复用是这里唯一的缓存，无物理状态。
        """
        workspace = self._open_workspace()
        cupy = workspace.cupy
        key = int(id(table))
        cached = self._device_tables.get(key)
        if cached is None:
            values = np.asarray(table).astype(np.complex128, copy=False).reshape(1, -1)
            cached = cupy.asarray(values)
            self._device_tables[key] = cached
        return cupy.asnumpy(cupy.asarray(np.asarray(coefficients, dtype=np.complex128)) * cached)

    def _refresh(self, name: str, index: int | None = None) -> None:
        """驻留场被写入后，把仍存活的 numpy 快照就地刷新（复现 threads 视图别名语义）。"""
        key = (name, -1 if index is None else int(index))
        refs = [ref for ref in self._live.get(key, []) if ref() is not None]
        if not refs:
            self._live.pop(key, None)
            return
        self._live[key] = refs
        workspace = self._workspace
        fresh = workspace.cupy.asnumpy(workspace.array(name, index))
        for ref in refs:
            array = ref()
            if array is None or array.shape != fresh.shape or array.dtype != fresh.dtype:
                continue
            np.copyto(array, fresh)


#: 旧名别名（与 ``_threads.Session`` / ``_mpi.Session`` 同形，供按 backend 分支的调用侧使用）。
Session = GpuSession
