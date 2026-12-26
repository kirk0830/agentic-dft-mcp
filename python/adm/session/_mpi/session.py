"""``MpiSession``：MPI 计算服务器客户端（Stage M M3b，ADR-0041 D7/F7/F-SEAM）。

**同形镜像**：本类逐方法镜像 :class:`adm.session._threads.ThreadsSession` 的**原语面**（生命周期
/ 9 个热点原语 / 标量访问器 / 对象访问器 / 视图访问器 / ``push_X`` 写点），使 ``adm.session.Session``
的编排代码在两种 backend 之间不换形态。差别只在**传输**：

- 生命周期与热点原语 → 锁步 RPC（``_mpi.process.ServerProcess`` + ``_mpi.transport.Transport``），
  **纯 socket 零 MPI**（客户端不 import mpi4py）。
- 视图访问器 → ``FETCH_FIELD`` + 规范全序归并（``_mpi.layout``）的**快照**；每次调用都新取
  （无场数据缓存），``push_X`` 之后重取即为最新驻留态。
- ``push_X`` → 逆置换 + ``PUSH_FIELD``（wire 无「可写远端视图」这回事，写必须是一次显式下发）。
- 标量访问器 → ``FETCH_METADATA`` 缓存（setup / allocate_* / clean 失效）。

**实现拆分（ADR-0028 尺寸门）**：访问器段按 mixin 分文件，本模块只留核心 + 生命周期 + 热点原语
+ 内部 RPC 与读写原语：标量/对象访问器见 ``_mpi/scalars.py``，视图访问器见 ``_mpi/views.py``，
``push_X`` 写点见 ``_mpi/writes.py``。mixin 不持状态，状态仍全在本类 ``__init__``。

**别名可见性（与 threads 逐位对齐的关键）**：threads 轨的视图是零拷贝驻留视图，调用侧有依赖
「先取视图、后由核写入、再读同一视图」的既有写法（``_warmstart._calc_guarded_residual`` 先取
``hpsi_apply(ik)`` 再 ``hpsi(...)`` 再拿它算旋转残差）。MPI 轨手交的快照因此登记在
``self._live``（weakref 表）：当对应的驻留场被原语写入后，仍存活的快照**就地刷新**，从而复现
同一别名语义。这不是场数据缓存——访问器每次调用仍重新 ``FETCH_FIELD``，刷新只是把「核写完
之后旧视图能看到新值」这一 threads 事实补齐。

**已知口径差异（仅失败路径）**：热点原语的**非 OK** 回复在 wire 上不带结果数组（M2c/M2d 冻结：
``[status, message]``），故 ``eigensolve`` / ``rayleigh_ritz`` 失败时无法带回内核写出的
``converged`` / ``niter`` / ``evals_all`` / ``evecs_all``（threads 轨拿到的是内核残留值）。这里返回
**形状正确的占位值**（``converged`` 全 False、``niter=0``、``evals``/``evals_all`` 全 0、
``evecs_all`` 单位阵、``forces`` 全 0），并在各方法 docstring 注明。成功路径与 threads 逐位相同。

**线序差异（唯一允许的接口分歧）**：显式**输出**操作数（``hpsi(result=...)`` / ``grid_to_g(field_g)``
/ ``g_to_grid(field_grid)``）在 P>1 时 server 无回传通道（这些 op 的回复是 void），故本类一律
「按 None 走驻留默认缓冲 → FETCH_FIELD → 拷进调用方数组」，即语义等价而 resident 默认缓冲也被
写（server 侧 P>1 的既定语义）。冻结调用侧（``_staging`` / ``_reduce`` / ``_warmstart`` /
``_reference``）一律传 ``None``，不受影响。
"""

from __future__ import annotations

import os
import weakref
from time import perf_counter
from typing import TYPE_CHECKING, Any

import numpy as np

from adm.rpc import codec, ops

from .._box_cache import BoxCacheOps
from .._box_coupling import BoxCouplingOps
from .._box_fft import BoxFftOps
from .._box_spectral import BoxSpectralOps
from .._boxes import BoxOps, bump_positions_version, reset_box_versions, reset_positions_version
from .._expression import ExpressionOps, OperatorExpression
from .._guard import guard_message
from .._layout import clear_layout_caches
from .._potential_group import (
    note_potential_write,
    reset_potential_slot,
    reset_potential_state,
    reset_potential_versions,
)
from .._psinkr import PsinkrOps, record_wfc_reset
from .._pwproj import record_species_meta
from .._vloc_lr import VlocLrOps, record_vloc_g_write
from . import fields
from .hotops import HotOps
from .layout import Layout
from .metadata import Metadata, fetch_metadata
from .process import ServerProcess
from .pwproj import PwprojOps
from .scalars import ObjectAccessors, ScalarAccessors
from .transport import RpcStatusError, require_status_ok
from .views import ViewAccessors
from .writes import WriteAccessors

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

_CLOSED_MESSAGE = "Session 已 clean：驻留资源已释放，须重新 setup + allocate_* 后再用"
_CLOSED_PROCESS_MESSAGE = "server 已关闭（close）：须新建 Session"
#: 缺省 rank 数（``Session(backend="mpi", n_ranks=...)`` 未给时读它，再缺省 1）。
RANKS_ENV = "ADM_MPI_RANKS"

#: wire 操作码 → 报告里的短名（``OP_HPSI`` → ``hpsi``；从 :mod:`adm.rpc.ops` 机械生成，无手写表）。
_RPC_OP_NAMES = {
    int(value): name[3:].lower()
    for name, value in vars(ops).items()
    if name.startswith("OP_") and isinstance(value, int)
}


class MpiSession(
    HotOps,
    ExpressionOps,
    ScalarAccessors,
    ObjectAccessors,
    ViewAccessors,
    WriteAccessors,
    PwprojOps,
    BoxOps,
    BoxCacheOps,
    BoxCouplingOps,
    BoxFftOps,
    BoxSpectralOps,
    PsinkrOps,
    VlocLrOps,
):
    """MPI 轨（RPC 计算服务器客户端）SCF 原语面。

    典型顺序：构造（起 server + HELLO + INIT）→ setup → allocate_eigensolve / allocate_kb /
    allocate_rho / allocate_potential / allocate_forces → 原语循环 → clean → close。

    参数：
        n_ranks: server 的 rank 数（``mpirun -n P``；``None`` 时读 ``ADM_MPI_RANKS``，再缺省 1）。
        rpc_timeout: 单次 RPC 超时（秒；``None`` 用 transport 缺省）。
        server_binary: server 可执行文件（``None`` 用 ``ADM_SERVER_BIN`` 或构建目录缺省）。
        env: 注入**各 rank** 的环境变量（``P×BLAS×FFTW`` 配额等，ADR-0041 D6/D8）；
            显式线程键覆盖默认配额（默认由 :mod:`adm.thread_policy` 按
            ``P × blas × n_threads ≤ ADM_THREAD_BUDGET``/``os.cpu_count()`` 注入三键）。
        n_threads: 每个 rank 内 FFTW 全局 planner 的线程数（``INIT`` 只在进程内生效一次）；
            同时计入默认 BLAS 线程配额 ``P × blas × n_threads ≤ budget``。
        backend: 固定 ``"mpi"``（facade 传名用）。

    ``clean()`` 只清 server 的驻留资源（``Session`` 语义，可再 ``setup``）；``close()`` 关进程与连接
    （本类不是 facade 方法，测试/脚本自行调用；``with`` 语句等价）。
    """

    def __init__(
        self,
        n_ranks: int | None = None,
        rpc_timeout: float | None = None,
        server_binary: str | None = None,
        env: dict[str, str] | None = None,
        *,
        n_threads: int = 1,
        meter_server: bool = False,
        backend: str = "mpi",
    ) -> None:
        if backend != "mpi":
            raise NotImplementedError(f"MpiSession 只服务 backend='mpi'（收到 {backend!r}）")
        if int(n_threads) < 1:
            raise ValueError(f"n_threads 至少为 1（收到 {n_threads}）")
        ranks = int(n_ranks) if n_ranks is not None else int(os.environ.get(RANKS_ENV, "1"))
        options: dict[str, Any] = {}
        if rpc_timeout is not None:
            options["rpc_timeout"] = float(rpc_timeout)
        self._backend = "mpi"
        self._n_threads = int(n_threads)
        self._nranks = ranks
        self._closed = False
        self._geometry: tuple[NDArray[np.float64], float, NDArray[np.float64]] | None = None
        self._metadata_cache: Metadata | None = None
        self._layout_cache: Layout | None = None
        self._bridge_cache: dict[str, object] | None = None
        self._kb_rank = 0
        self._forces_cutoff = 0.0
        self._stress_alpha = 0.0
        self._stress_projectors = 0
        self._stress_radial = 0
        self._stress_nspecies = 0
        self._stress_projectors_by_species: list[int] = []
        self._stress_radial_by_species: list[int] = []
        self._stress_rank_by_species: list[int] = []
        self._block_rows: dict[str, int] = {}
        self._live: dict[tuple[str, int], list[weakref.ref]] = {}
        #: 最近一次成功写回的 positions 快照（O(natom) 元数据；wave-21/W5 零几何 fetch 门用：
        #: 消费守卫的指纹比对不再每次 act 触发 ``FETCH_FIELD``；``setup``/``clean``/
        #: ``allocate_forces`` 作废，``_write("positions")`` 成功后刷新）。server 侧 positions
        #: 只经客户端写点变更，故该快照与驻留值同源。
        self._positions_snapshot: NDArray[np.float64] | None = None
        #: 最近一次成功写回的 ``vloc_g`` 内容指纹（wave-22/B2b：vloc_lr_g 失效 key 的零 fetch 来源，
        #: 沿 positions 快照先例；``setup``/``clean``/``allocate_potential`` 作废）。
        self._vloc_g_fingerprint: str | None = None
        self._reset_pwproj_meta()
        # 算符表达式是会话状态（type-register T018）：默认 `[K, Vloc, Vh, Vxc, KB]`，惰性。
        self._expression = OperatorExpression()
        # 两轮自定义项协议的 pending 态（wave-9/20c）：至多一个，第二段提交后清空。
        self._expression_pending: dict[str, object] | None = None
        # RPC 计量（wave-9/20d）：client 往返墙钟必报；server 核内耗时靠 opt-in 客户端估计。
        self._meter_server = bool(meter_server)
        self._rpc_meter: dict[str, object] = {"calls": 0, "ms": 0.0, "by_op": {}, "baseline_ms": None}
        #: wave-17 批量子回复单槽（`prime_sub_reply` 装入、下一次 `_call` 消费）：仅批量执行路径
        #: 用——子请求已在 `batch_call` 那一帧里执行过，重放时不再发 RPC。
        self._primed: tuple[int, bytes, tuple[int, list[object], str]] | None = None
        self._process: ServerProcess | None = ServerProcess(
            ranks=ranks,
            server_binary=server_binary,
            env=env,
            n_threads=self._n_threads,
            **options,
        )
        try:
            self._process.start()
            self._ok(ops.OP_INIT, [self._n_threads])
            if self._meter_server:
                self._rpc_baseline()
        except Exception:
            self._process.close()
            self._process = None
            raise

    # ---- 进程/连接收尾（非 facade：Session 只有 clean） ---------------------------
    @property
    def n_ranks(self) -> int:
        """server 的 rank 数（HELLO 已按它校验）。"""
        return self._nranks

    def close(self) -> None:
        """优雅停机（SHUTDOWN → 回收进程与临时目录）；幂等。"""
        process, self._process = self._process, None
        if process is None:
            return
        try:
            process.shutdown()
        except Exception:  # 收尾路径：只能退回 kill 升级，别把进程留在后台
            process.close()

    def __enter__(self) -> MpiSession:
        return self

    def __exit__(self, *_exc_info: object) -> None:
        self.close()

    # ---- 生命周期 -----------------------------------------------------------------
    def setup(
        self,
        lattice: NDArray[np.float64],
        cutoff: float,
        k_cart: NDArray[np.float64],
    ) -> None:
        """备料一次：几何 → 两布局划分/映射/棒表 → FFT 工作区/plans → 场存储（可重入）。"""
        cell = np.ascontiguousarray(np.asarray(lattice, dtype=np.float64).reshape(-1))
        if cell.size != 9:
            raise ValueError(f"lattice 须恰 9 项（行主序，Bohr），收到 {cell.size}")
        vectors = np.ascontiguousarray(np.asarray(k_cart, dtype=np.float64).reshape(-1, 3))
        if vectors.shape[0] < 1:
            raise ValueError("k_cart 不能为空（至少一个 k 点）")
        self._ok(ops.OP_SETUP, [cell, float(cutoff), vectors.reshape(-1)])
        self._geometry = (cell.copy(), float(cutoff), vectors.copy())
        self._closed = False
        clear_layout_caches(self)
        self._positions_snapshot = None
        self._vloc_g_fingerprint = None
        reset_positions_version(self)
        reset_box_versions(self)  # 盒守卫三计数器作废（与盒就绪位同位）
        reset_potential_state(self)  # 势写点三版本 + 势组会话槽作废（C7/ADR-0074）
        self._invalidate()
        self._reset_pwproj_meta()
        record_wfc_reset(self)

    def clean(self) -> None:
        """释放驻留资源；之后的原语/视图入口抛 RuntimeError（setup 可重新打开）。"""
        self._ok(ops.OP_CLEAN, [])
        self._closed = True
        self._geometry = None
        clear_layout_caches(self)
        self._positions_snapshot = None
        self._vloc_g_fingerprint = None
        reset_positions_version(self)
        reset_box_versions(self)  # 盒守卫三计数器作废（与盒就绪位同位）
        reset_potential_state(self)  # 势写点三版本 + 势组会话槽作废（C7/ADR-0074）
        self._invalidate()
        self._reset_pwproj_meta()
        record_wfc_reset(self)

    def allocate_eigensolve(self, nband: int, expansion_factor: int) -> None:
        self._open(ops.OP_PREPARE_EIGENSOLVE, [int(nband), int(expansion_factor)])
        self._invalidate()
        record_wfc_reset(self)

    def allocate_kb(self, angular_momenta: NDArray[np.int32], natom: int) -> None:
        """KB 列秩 = ``natom · Σ_l channel_l·(2l+1)``（客户端缓存，wire 上没有该项）。"""
        momenta = np.ascontiguousarray(np.asarray(angular_momenta, dtype=np.int32).reshape(-1))
        self._open(ops.OP_PREPARE_KB, [momenta, int(natom)])
        channels = {int(value): int(np.count_nonzero(momenta == value)) for value in np.unique(momenta)}
        self._kb_rank = int(natom) * sum(count * (2 * momentum + 1) for momentum, count in channels.items())
        self._invalidate()

    def allocate_rho(self) -> None:
        self._open(ops.OP_PREPARE_RHO, [])
        self._invalidate()

    def allocate_potential(self) -> None:
        self._open(ops.OP_PREPARE_POTENTIAL, [])
        self._vloc_g_fingerprint = None  # vloc_g 槽重建（零初始化）⇒ 指纹快照作废
        reset_potential_versions(self, ("vh", "vxc"))  # vh_g/vxc_grid 槽重建零初始化 ⇒ 版本作废
        reset_potential_slot(self)  # 势组会话槽作废（C7/ADR-0074）
        self._invalidate()

    def allocate_forces(
        self,
        natom: int,
        angular_by_species: Sequence[NDArray[np.int32]],
        radial_sizes: Sequence[int],
        presence: NDArray[np.uint8],
        species_index: NDArray[np.int32],
        cutoff_rho_hartree: float,
    ) -> None:
        """forces 备料：``radial_sizes`` 逐物种 1 元素数组承载 nmesh 计数（M2c 同形）。"""
        angular = [
            np.ascontiguousarray(np.asarray(item, dtype=np.int32).reshape(-1))
            for item in angular_by_species
        ]
        mesh = [
            np.array([int(size)], dtype=np.int32) for size in radial_sizes
        ]
        index = np.ascontiguousarray(np.asarray(species_index, dtype=np.int32).reshape(-1))
        mask = np.ascontiguousarray(np.asarray(presence, dtype=np.uint8).reshape(-1))
        self._open(
            ops.OP_PREPARE_FORCES,
            [int(natom), angular, mesh, mask, index, float(cutoff_rho_hartree)],
        )
        record_species_meta(self, species_index, natom, len(angular_by_species), presence=mask)
        self._forces_cutoff = float(cutoff_rho_hartree)
        # 应力面的逐物种标量在 wire 上没有独立槽位：投影子数 = Σ_l channel_l·(2l+1) 的列数、
        # nmesh_κ = 该物种径向网格点数、rank_κ = atoms_κ·每原子列数，三者都由 allocate_forces
        # 的入参唯一确定（与 C++ 的 prepare_stress 同式），故客户端一次算定并缓存。
        widths = [int(sum(2 * int(moment) + 1 for moment in item)) for item in angular]
        counts = [int(np.count_nonzero(index == kappa)) for kappa in range(len(angular))]
        self._stress_nspecies = len(angular)
        self._stress_projectors_by_species = [int(item.size) for item in angular]
        self._stress_radial_by_species = [int(size) for size in radial_sizes]
        self._stress_rank_by_species = [
            atoms * width for atoms, width in zip(counts, widths)
        ]
        self._stress_projectors = int(sum(item.size for item in angular))
        self._stress_radial = int(radial_sizes[0]) if len(radial_sizes) == 1 else 0
        self._positions_snapshot = None  # 新 forces 槽位（positions 须重新写点）
        reset_positions_version(self)  # 版本槽与快照同位作废（回退分支承接）
        self._invalidate()

    def allocate_stress(self, alpha: float) -> None:
        """应力 E-staging 预分配（C++ ``prepare_stress``）：α 须与能量侧同一值（Bohr⁻²）。

        逐物种槽数 ``nspecies`` 随 α 一起下发（18d）：它只能等于 ``allocate_forces`` 的物种数，
        server 侧不一致即回可恢复的 ``BAD_REQUEST``（不是 assert）。

        守卫措辞：服务端消息里的内部帧名（``PREPARE_*``/``SETUP``）在此经
        :func:`adm.session._guard.guard_message` 换成公开原语名（16c-4c 措辞统一；server 侧消息
        本体不变）。
        """
        try:
            self._open(ops.OP_PREPARE_STRESS, [float(alpha), int(self._stress_nspecies)])
        except RpcStatusError as error:
            raise RpcStatusError(error.op, error.status, guard_message(error.message)) from None
        self._stress_alpha = float(alpha)
        self._invalidate()

    # ---- 内部：RPC 分层 -----------------------------------------------------------
    def _call(self, op: int, payload: Sequence[object] = ()) -> tuple[int, list[object], str]:
        """锁步请求（传输层故障升级为 ``ServerDeadError``，见 ``process.ServerProcess.call``）。

        每次往返都记进 RPC 计量（wave-9/20d：client 往返墙钟**必报**，是 honest 计量的下限）。
        wave-17：若 `prime_sub_reply` 装入了**请求编码逐字节相同**的批量子回复，则直接消费、
        不发 RPC（该子调用已计入批量帧那一次往返的计量）；编码不匹配即报错（不静默重发）。
        """
        process = self._process
        if process is None:
            raise RuntimeError(_CLOSED_PROCESS_MESSAGE)
        primed = self._primed
        if primed is not None:
            self._primed = None
            want_op, want_payload, reply = primed
            if want_op != int(op) or codec.encode_payload(int(op), list(payload)) != want_payload:
                raise RuntimeError(
                    f"批量子回复与请求不匹配：预取 op 0x{want_op:04x}，实际 op 0x{int(op):04x}"
                )
            return reply
        start = perf_counter()
        try:
            return process.call(op, payload)
        finally:
            self._note_rpc(int(op), (perf_counter() - start) * 1000.0)

    def _note_rpc(self, op: int, ms: float) -> None:
        """一次 RPC 往返记进双时钟视图（``by_op`` 逐操作码累计；无分配、无锁）。"""
        meter = self._rpc_meter
        meter["calls"] = int(meter["calls"]) + 1
        meter["ms"] = float(meter["ms"]) + float(ms)
        name = _RPC_OP_NAMES.get(op, f"op{op:#06x}")
        record = meter["by_op"].setdefault(name, {"op": name, "calls": 0, "ms": 0.0})
        record["calls"] += 1
        record["ms"] += float(ms)

    def _rpc_baseline(self) -> None:
        """opt-in 计量基线：空转往返（``FETCH_METADATA``）3 次均值。

        用途只有一个：把「server 核内耗时」估成 ``往返总耗时 − 基线×调用数``。这是**客户端估计**
        （``exact=False``），因为 wire 回复没有计时字段、server 侧没有计时设施（本卡零 C++ 改动）。
        """
        process = self._process
        if process is None:
            return
        samples: list[float] = []
        for _ in range(3):
            start = perf_counter()
            process.call(ops.OP_FETCH_METADATA, [])
            samples.append((perf_counter() - start) * 1000.0)
        self._rpc_meter["baseline_ms"] = float(np.mean(samples))

    def rpc_view(self) -> dict[str, object]:
        """MPI 双时钟视图（``performance_report`` 消费）：client 往返必报 + server 核内估计。"""
        meter = self._rpc_meter
        calls = int(meter["calls"])
        total = float(meter["ms"])
        baseline = meter.get("baseline_ms")
        by_op = sorted(
            (dict(record) for record in meter["by_op"].values()),
            key=lambda item: float(item["ms"]),
            reverse=True,
        )
        view: dict[str, object] = {
            "clock": "client_rpc_roundtrip",
            "calls": calls,
            "total_ms": round(total, 4),
            "mean_ms": round(total / calls, 4) if calls else 0.0,
            "by_op": by_op,
        }
        if self._meter_server and baseline is not None:
            view["server_clock"] = {
                "opt_in": True,
                "source": "client_estimate",
                "exact": False,
                "baseline_ms": round(float(baseline), 4),
                "estimate_ms": round(max(0.0, total - float(baseline) * calls), 4),
                "note": (
                    "server 核内耗时 = 往返总耗时 − 空转基线×调用数（客户端估计，exact=false）："
                    "精确值需要 wire 计时字段 + server 侧计时设施，本卡零 C++ 改动 ⇒ 只给估计；"
                    "client 往返墙钟（clock/total_ms/mean_ms）是逐次实测，不受旗标影响"
                ),
            }
        else:
            view["server_clock"] = {
                "opt_in": False,
                "source": "unavailable",
                "exact": False,
                "note": (
                    "server 核内耗时未采集：需 init_session(meter_server=True) 打开 opt-in 估计；"
                    "精确值待 wire 计时扩展（本卡零 C++ 改动）"
                ),
            }
        return view

    def _ok(self, op: int, payload: Sequence[object] = ()) -> tuple[int, list[object]]:
        """请求 + 状态判定（可恢复语义拒绝 → ``RpcStatusError``；热点核状态透传）。"""
        return require_status_ok(op, self._call(op, payload))

    def _open(self, op: int, payload: Sequence[object] = ()) -> tuple[int, list[object]]:
        self._require_open()
        return self._ok(op, payload)

    def _require_open(self) -> None:
        if self._process is None:
            raise RuntimeError(_CLOSED_PROCESS_MESSAGE)
        if self._closed:
            raise RuntimeError(_CLOSED_MESSAGE)

    # ---- 批量序列 RPC（wave-17）：N 个热点原语请求 = 1 次往返 ------------------------
    def batch_call(self, calls: Sequence[tuple[int, bytes]]) -> list[bytes]:
        """批量调用：N 个热点原语请求打包成 1 帧 ``OP_EXEC_SEQUENCE``，返回逐项子回复 payload。

        参数：
            calls: 逐项 ``(op, payload)``——``payload`` 是该子 op 的**完整请求 payload 字节**
                （= ``adm.rpc.encode_payload(op, fields)``）；子 op 只允许已登记热点原语
                （``OP_EIGENSOLVE``..``OP_KB_FROM_PWPROJ``）。

        返回：逐项子回复的**完整回复 payload 字节**（含子回复自己的 ``[status, …]`` 信封，用
        ``adm.rpc.decode_reply(op, payload)`` 解）。服务端遇语义拒绝（status ≥ 0x0100）提前停手
        ⇒ 列表比 ``calls`` 短：末尾元素即失败子回复，其后子调用未执行；内核枚举非 OK
        （status ≤ 6）是结果不是失败，继续执行。

        子 payload 结构不符 / 非法序列 ⇒ 外层 ``RpcStatusError``（0x0101）或协议错，与单发同口径。
        整个批量只产生**一次** RPC 往返（计量记在 ``exec_sequence``）。
        """
        self._require_open()
        status, fields = self._open(ops.OP_EXEC_SEQUENCE, [list(calls)])
        if int(status) != 0 or len(fields) != 1:
            raise RuntimeError(
                f"OP_EXEC_SEQUENCE 回复异常：status=0x{int(status):04x}，字段数 {len(fields)}"
            )
        return list(fields[0])  # type: ignore[arg-type]

    def prime_sub_reply(
        self, op: int, fields: Sequence[object], reply: tuple[int, list[object], str]
    ) -> None:
        """装入一条批量子回复，供下一次 ``_call`` 直接消费（不再发 RPC）。

        仅 ``batch_call`` 的消费方（MCP ``execute_sequence`` 批量路径）使用：重放已被批量帧
        执行过的子调用时，把该子调用的解码回复按原请求编码装回，调用侧即可复用原 tool 实现。
        单槽、不可嵌套；下一次 ``_call`` 的 op/编码必须逐字节相同，否则报错（不静默重发）。
        """
        if self._primed is not None:
            raise RuntimeError("已有未消费的批量子回复（单槽，不可嵌套）")
        self._primed = (int(op), codec.encode_payload(int(op), list(fields)), reply)

    def clear_sub_reply(self) -> bool:
        """清空预取子回复槽；返回是否**未被消费**（True ⇒ 子调用没走该 RPC，调用方应视为异常）。"""
        leftover = self._primed is not None
        self._primed = None
        return leftover

    def _geometry_values(
        self,
    ) -> tuple[NDArray[np.float64], float, NDArray[np.float64]]:
        if self._geometry is None:
            raise RuntimeError("须先 setup：几何/k 点尚未下发，布局桥无法复算")
        return self._geometry

    def _metadata(self) -> Metadata:
        """FETCH_METADATA 快照（缓存；setup/allocate_*/clean 失效）。"""
        if self._metadata_cache is None:
            metadata = fetch_metadata(self._call)
            metadata.check_rank_count(self._nranks)
            self._metadata_cache = metadata
        return self._metadata_cache

    def _layout(self) -> Layout:
        """客户端复算的布局表（setup 后惰性建一次；逐 rank 计数与 server 交叉校验）。"""
        self._require_open()
        if self._layout_cache is not None:
            return self._layout_cache
        metadata = self._metadata()
        if not metadata.setup_done:
            raise RuntimeError("布局桥需要先 setup（FETCH_METADATA 的 READY_SETUP 未置位）")
        lattice, cutoff, k_cart = self._geometry_values()
        layout = Layout(
            (metadata.ngrid_x, metadata.ngrid_y, metadata.ngrid_z),
            lattice,
            cutoff,
            k_cart,
            self._nranks,
        )
        if layout.k_cart.shape[0] != metadata.nk:
            raise ValueError(
                f"setup 的 k 点数 {layout.k_cart.shape[0]} 与 FETCH_METADATA 的 nk "
                f"{metadata.nk} 不符"
            )
        layout.check_counts(
            metadata.rank_nplane,
            metadata.wave_ngmax,
            metadata.nplane_local,
            metadata.ng_local_density,
        )
        self._layout_cache = layout
        return layout

    def _invalidate(self) -> None:
        """生命周期变更：丢元数据/布局缓存与全部快照登记（threads 轨此时视图已悬垂）。"""
        self._metadata_cache = None
        self._layout_cache = None
        self._block_rows.clear()
        self._live.clear()

    # ---- 内部：视图读 / 写 / 别名刷新 ----------------------------------------------
    def _read(
        self,
        name: str,
        index: int | None = None,
        *,
        rows: int = 0,
        width: int = 0,
        remember: bool = True,
    ) -> NDArray[np.generic]:
        layout = self._layout()
        segments = fields.fetch_segments(self._call, name, index)
        if fields.FIELDS[name].kind == fields.BLOCKS:
            rows = self._block_rows.get(name, 0)  # 块分段场：全局行数 = 上次下发的行数
        values = fields.merge(layout, name, index, segments, rows=int(rows), width=int(width))
        if remember:
            self._remember(name, index, values)
        return values

    def _write(
        self,
        name: str,
        index: int | None,
        values: NDArray[np.generic],
        *,
        rows: int = 0,
        width: int = 0,
    ) -> NDArray[np.generic]:
        layout = self._layout()
        segments = fields.split(layout, name, index, values, rows=int(rows), width=int(width))
        fields.push_segments(self._call, name, index, segments)
        if name == "positions":  # wave-21/W5：positions 写点成功后刷新消费守卫快照
            snapshot = np.asarray(values, dtype=np.float64).reshape(-1).copy()
            previous = self._positions_snapshot
            if previous is None or not np.array_equal(snapshot, previous):
                bump_positions_version(self)  # wave-23/C6a：内容变化才 bump（同值重入不 bump）
            self._positions_snapshot = snapshot
        if name == "vloc_g":  # wave-22/B2b：vloc_lr_g 失效 key 的 vloc_g 内容指纹快照
            record_vloc_g_write(self, values)
        if name == "vh_g":  # wave-23/C7：势写点事件（内容变化才 bump；同值重入不 bump）
            note_potential_write(self, "vh", values)
        if name == "vxc_grid":  # wave-23/C7：impl 层 vxc 版本（独立于 facade 代际戳）
            note_potential_write(self, "vxc", values)
        if fields.FIELDS[name].kind == fields.BLOCKS:
            self._block_rows[name] = int(np.asarray(values).reshape(-1, max(int(width), 1)).shape[0])
        self._refresh(name, index)
        return np.asarray(values)

    def _expression_store(self, ik: int, values: NDArray[np.generic]) -> None:
        """act 结果写回驻留 ``hpsi_apply(ik)``（MPI 轨 = 逆置换 + ``PUSH_FIELD`` 显式下发）。"""
        self._write("hpsi_apply", ik, values, rows=int(self.nband))

    def _remember(self, name: str, index: int | None, array: NDArray[np.generic]) -> None:
        """登记手交出去的快照（weakref：调用方丢引用即自然摘除，不持内存）。"""
        key = (name, -1 if index is None else int(index))
        refs = [ref for ref in self._live.get(key, []) if ref() is not None]
        if not any(ref() is array for ref in refs):
            refs.append(weakref.ref(array))
        self._live[key] = refs

    def _refresh(self, name: str, index: int | None = None) -> None:
        """驻留场被写入后，把仍存活的快照就地刷新（复现 threads 视图的别名可见性）。"""
        key = (name, -1 if index is None else int(index))
        refs = [ref for ref in self._live.get(key, []) if ref() is not None]
        if not refs:
            self._live.pop(key, None)
            return
        self._live[key] = refs
        sample = refs[0]()
        if sample is None:  # pragma: no cover - 上面已过滤，防御性
            return
        spec = fields.FIELDS[name]
        rows = int(sample.shape[0]) if spec.wave_order == fields.BANDS else 0
        width = 1 if sample.ndim == 1 else int(np.prod(sample.shape[1:], dtype=np.int64))
        fresh = self._read(name, index, rows=rows, width=width, remember=False)
        for ref in refs:
            array = ref()
            if array is None or array.shape != fresh.shape or array.dtype != fresh.dtype:
                continue
            np.copyto(array, fresh)

    # ---- 内部：热点原语的操作数编码 ------------------------------------------------
    def _wave_operand(self, ik: int, values: NDArray[np.complex128]) -> NDArray[np.complex128]:
        """球内显式**输入**操作数：P=1 原样（形状须与 server 期望一致）；P>1 rank 序分段整块。"""
        array = np.ascontiguousarray(np.asarray(values, dtype=np.complex128))
        if self._nranks == 1:
            return array
        return np.concatenate(self._layout().split_wave_bands(int(ik), array))

    def _slab_operand(self, values: NDArray[np.complex128]) -> NDArray[np.complex128]:
        """实空间显式**输入**操作数（density slab）：P=1 原样；P>1 rank 序分段整块。"""
        array = np.ascontiguousarray(np.asarray(values, dtype=np.complex128).reshape(-1))
        if self._nranks == 1:
            return array
        return np.concatenate(self._layout().split_slab(array))

    def _density_operand(self, values: NDArray[np.complex128]) -> NDArray[np.complex128]:
        """倒空间显式**输入**操作数（``ng_density`` 行）：P=1 原样；P>1 rank 序分段整块。"""
        array = np.ascontiguousarray(np.asarray(values, dtype=np.complex128).reshape(-1))
        if self._nranks == 1:
            return array
        return np.concatenate(self._layout().split_density(array))


#: 旧名别名（与 ``_threads.Session`` 同形，供按 backend 分支的调用侧/类型注解使用）。
Session = MpiSession
