"""``GpuSession`` 的视图访问器与 ``push_X`` 写点（原语面同形段）。

本模块是 mixin：**不持状态、不加数值**，只把「驻留 device 数组」翻成 threads 轨同形的 numpy
快照 / 写点。两个口径差异（与 MPI 轨同源，理由相同）：

- **视图 = 快照**：驻留本体是 cupy device 数组（热点核零拷贝消费），而冻结调用侧
  （``_staging`` / ``_reduce`` / ``_warmstart`` / ``_reference``）以 numpy 运算消费视图，故访问器
  每次 ``cupy.asnumpy`` 交出一份**新副本**。线程/MPI 轨的「先取视图、后由核写入、再读同一视图」
  别名语义由 :meth:`GpuSession._remember` / :meth:`GpuSession._refresh` 就地刷新复现（见
  ``session`` 模块 docstring）。唯一例外是静态场 ``kb_p``：host 快照缓存在 workspace 的显式
  驻留槽（版本键失效，ADR-0080 A1），每次仍交出新副本（调用方可改，不污染缓存）。
- **写入 = 显式下发**：``push_X`` 把调用方的 numpy 写进 device 槽（``slot[...] = values``），
  返回调用方数组（threads 轨返回视图本身的等价物；``_staging`` 不看返回值）。

``core_form_factor`` 在 presence=0 的物种上槽长 0（与 threads 轨空视图同形，staging 以 ``.size``
判分支），故快照/写入都不做非空假设。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .._potential_group import note_potential_write
from .._psinkr import bump_wfc_version
from .._vloc_lr import record_vloc_g_write
from .kb_cache import kb_p_host_slot, store_kb_p_host

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from .workspace import GpuWorkspace


class ViewAccessors:
    """视图访问器 mixin（每次新取 numpy 快照；仅静态场 ``kb_p`` 走 workspace 显式缓存）。"""

    if TYPE_CHECKING:  # 运行期由 GpuSession 提供（mixin 只声明依赖，不复制实现）
        def _open_workspace(self) -> GpuWorkspace: ...
        def _check_ik(self, ik: int, what: str) -> int: ...
        def _snapshot(self, name: str, index: int | None = None) -> NDArray: ...
        def _remember(self, name: str, index: int | None, array: NDArray) -> None: ...

    def wfc(self, ik: int) -> NDArray:
        return self._snapshot("wfc", ik)

    def wfc_back(self, ik: int) -> NDArray:
        return self._snapshot("wfc_back", ik)

    def evals(self, ik: int) -> NDArray:
        return self._snapshot("evals", ik)

    def _evals_batch_snapshot(self, nband: int) -> list[NDArray]:
        """全 k ``evals[:nband]`` 的 host 副本（**一次** D2H；ADR-0080 A4 的 GPU 能力面）。

        内部能力面（:func:`adm.session._evals_batch.read_evals_batch` 鸭子判据消费，非公开访问器）：
        各 k 的 ``evals[:nband]`` 在 device 上 ``cupy.stack`` 拼接（纯搬运、无算术）后**单次**
        ``cupy.asnumpy`` ⇒ 全 k 合成一个同步钉；按 k 切成独立副本（与逐 k ``cupy.asnumpy`` 的
        拼接逐位同值）。**不**登记别名刷新表：与 ``np.array(session.evals(ik))`` 的副本口径一致
        （登记用中间快照当拍即亡，旧副本不随后续写入刷新）。
        """
        workspace = self._open_workspace()
        cupy = workspace.cupy
        band = int(nband)
        nk = int(workspace.layout.nk)
        stacked = cupy.stack([workspace.array("evals", ik)[:band] for ik in range(nk)])
        host = cupy.asnumpy(stacked)
        return [np.array(row, copy=True) for row in host]

    def hpsi_apply(self, ik: int) -> NDArray:
        return self._snapshot("hpsi_apply", ik)

    def kinetic(self, ik: int) -> NDArray:
        return self._snapshot("kinetic", ik)

    def g_shifted(self, ik: int) -> NDArray:
        return self._snapshot("g_shifted", ik)

    def kb_p(self, ik: int) -> NDArray:
        """驻留 ``kb_p(ik)`` 的 host 快照（几何/备料静态：跨代缓存，ADR-0080 A1）。

        ``kb_p`` 只随几何/重 setup/clean/重备料（kb_p 设备写入）变；首个读者做一次 D2H 存进
        workspace 的显式 host 快照槽（版本键失效），之后每次返回**该槽的独立副本**（调用方可改，
        不污染缓存；写回入口仍是 ``pwproj(ik)``/重备料原语）。返回值照旧登记存活表（别名刷新语义）。
        """
        workspace = self._open_workspace()
        key = self._check_ik(ik, "kb_p")
        cached = kb_p_host_slot(workspace, key)
        if cached is None:
            cached = workspace.cupy.asnumpy(workspace.array("kb_p", key))
            cached.setflags(write=False)
            store_kb_p_host(workspace, key, cached)
        values = np.array(cached, copy=True)
        self._remember("kb_p", key, values)
        return values

    def kb_c_block(self, kappa: int = 0) -> NDArray:
        """物种 ``kappa`` 的 KB 耦合块 ``D_κ``（只读副本 ``(rank_κ, rank_κ)``；25f-4 块契约）。"""
        workspace = self._open_workspace()
        offsets = [int(value) for value in workspace.kb_c_block_offsets]
        key = int(kappa)
        if not 0 <= key < max(len(offsets) - 1, 0):
            raise IndexError(
                f"kb_c_block: 物种块 {key} 越界（块数 {max(len(offsets) - 1, 0)}）"
            )
        width = offsets[key + 1] - offsets[key]
        values = workspace.cupy.asnumpy(workspace.array("kb_c_block", key)).reshape(width, width)
        values.setflags(write=False)
        return values

    @property
    def kb_c_block_count(self) -> int:
        """KB 耦合块数（``kb`` 组就绪后：``allocate_forces`` 后 = 物种数；否则单块 1；未就绪 0）。"""
        workspace = self._workspace
        if workspace is None or not workspace.ready("kb"):
            return 0
        return max(len(workspace.kb_c_block_offsets) - 1, 0)

    def kb_c_block_offsets(self) -> list[int]:
        """KB 耦合块列偏移前缀和（长 ``nblocks+1``：首 0、末 ``kb_rank``）。"""
        return [int(value) for value in self._open_workspace().kb_c_block_offsets]

    def rho_grid(self) -> NDArray:
        return self._snapshot("rho_grid")

    def rho_complex(self) -> NDArray:
        return self._snapshot("rho_complex")

    def rho_g(self) -> NDArray:
        return self._snapshot("rho_g")

    def potential_grid_field(self) -> NDArray:
        """驻留实空间势 V(r)（``potential_grid()`` 是 assembly 原语，故本访问器带 _field 后缀）。"""
        return self._snapshot("potential_grid_field")

    def vh_g(self) -> NDArray:
        return self._snapshot("vh_g")

    def vloc_g(self) -> NDArray:
        return self._snapshot("vloc_g")

    def vxc_grid(self) -> NDArray:
        return self._snapshot("vxc_grid")

    def vxc_complex(self) -> NDArray:
        return self._snapshot("vxc_complex")

    def vxc_g(self) -> NDArray:
        return self._snapshot("vxc_g")

    def positions(self) -> NDArray:
        return self._snapshot("positions")

    def charges(self) -> NDArray:
        return self._snapshot("charges")

    def vloc_form_factor(self, kappa: int) -> NDArray:
        return self._snapshot("vloc_form_factor", kappa)

    def core_form_factor(self, kappa: int) -> NDArray:
        return self._snapshot("core_form_factor", kappa)


class WriteAccessors:
    """``push_X`` 写点 mixin（20 个写点，与 threads/MPI 轨同名同参）。"""

    if TYPE_CHECKING:  # 运行期由 GpuSession 提供
        def _store(
            self, name: str, index: int | None, values: NDArray
        ) -> NDArray: ...

    def push_g_shifted(self, ik: int, values: NDArray) -> NDArray:
        return self._store("g_shifted", ik, values)

    def push_kinetic(self, ik: int, values: NDArray) -> NDArray:
        return self._store("kinetic", ik, values)

    def push_vloc_form_factor(self, kappa: int, values: NDArray) -> NDArray:
        return self._store("vloc_form_factor", kappa, values)

    def push_core_form_factor(self, kappa: int, values: NDArray) -> NDArray:
        return self._store("core_form_factor", kappa, values)

    def push_rho_complex(self, values: NDArray) -> NDArray:
        return self._store("rho_complex", None, values)

    def push_rho_grid(self, values: NDArray) -> NDArray:
        return self._store("rho_grid", None, values)

    def push_rho_g(self, values: NDArray) -> NDArray:
        return self._store("rho_g", None, values)

    def push_vh_g(self, values: NDArray) -> NDArray:
        """写 ``vh_g()``；内容变化才 bump ``vh`` 写点版本（与 threads 轨同事件化口径）。"""
        view = self._store("vh_g", None, values)
        note_potential_write(self, "vh", view)
        return view

    def push_vloc_g(self, values: NDArray) -> NDArray:
        """写 ``vloc_g()``；内容摘要记入写点记录（供 ``vloc_lr_g`` 失效守卫，同 threads/mpi 轨）。"""
        view = self._store("vloc_g", None, values)
        record_vloc_g_write(self, view)
        return view

    def push_vxc_grid(self, values: NDArray) -> NDArray:
        """写 ``vxc_grid()``；内容变化才 bump ``vxc`` 写点版本（借用 token 的新鲜度分量）。"""
        view = self._store("vxc_grid", None, values)
        note_potential_write(self, "vxc", view)
        return view

    def push_wfc(self, ik: int, values: NDArray) -> NDArray:
        """写 ``wfc(ik)``；该 k 的 ``wfc_version`` 递增（psinkr 自动脏事件，沿 threads 轨）。"""
        view = self._store("wfc", ik, values)
        bump_wfc_version(self, int(ik))
        return view

    def push_evals(self, ik: int, values: NDArray) -> NDArray:
        return self._store("evals", ik, values)

    def push_positions(self, values: NDArray) -> NDArray:
        return self._store("positions", None, values)

    def push_charges(self, values: NDArray) -> NDArray:
        return self._store("charges", None, values)
