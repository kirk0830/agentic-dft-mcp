"""``GpuSession`` 的视图访问器与 ``push_X`` 写点（原语面同形段）。

本模块是 mixin：**不持状态、不加数值**，只把「驻留 device 数组」翻成 threads 轨同形的 numpy
快照 / 写点。两个口径差异（与 MPI 轨同源，理由相同）：

- **视图 = 快照**：驻留本体是 cupy device 数组（热点核零拷贝消费），而冻结调用侧
  （``_staging`` / ``_reduce`` / ``_warmstart`` / ``_reference``）以 numpy 运算消费视图，故访问器
  每次 ``cupy.asnumpy`` 交出一份**新副本**。线程/MPI 轨的「先取视图、后由核写入、再读同一视图」
  别名语义由 :meth:`GpuSession._remember` / :meth:`GpuSession._refresh` 就地刷新复现（见
  ``session`` 模块 docstring）。
- **写入 = 显式下发**：``push_X`` 把调用方的 numpy 写进 device 槽（``slot[...] = values``），
  返回调用方数组（threads 轨返回视图本身的等价物；``_staging`` 不看返回值）。

``core_form_factor`` 在 presence=0 的物种上槽长 0（与 threads 轨空视图同形，staging 以 ``.size``
判分支），故快照/写入都不做非空假设。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from numpy.typing import NDArray


class ViewAccessors:
    """视图访问器 mixin（每次新取 numpy 快照，无场数据缓存）。"""

    if TYPE_CHECKING:  # 运行期由 GpuSession 提供（mixin 只声明依赖，不复制实现）
        def _snapshot(self, name: str, index: int | None = None) -> NDArray: ...

    def wfc(self, ik: int) -> NDArray:
        return self._snapshot("wfc", ik)

    def wfc_back(self, ik: int) -> NDArray:
        return self._snapshot("wfc_back", ik)

    def evals(self, ik: int) -> NDArray:
        return self._snapshot("evals", ik)

    def hpsi_apply(self, ik: int) -> NDArray:
        return self._snapshot("hpsi_apply", ik)

    def kinetic(self, ik: int) -> NDArray:
        return self._snapshot("kinetic", ik)

    def g_shifted(self, ik: int) -> NDArray:
        return self._snapshot("g_shifted", ik)

    def kb_p(self, ik: int) -> NDArray:
        return self._snapshot("kb_p", ik)

    def kb_c(self) -> NDArray:
        """KB 耦合矩阵观测重建（从逐物种块重建全矩阵，只读副本；热路径禁物化）。"""
        return self._open_workspace().kb_c_observation()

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

    def beta_radial(self, kappa: int) -> NDArray:
        return self._snapshot("beta_radial", kappa)

    def projector_coupling(self, kappa: int) -> NDArray:
        return self._snapshot("projector_coupling", kappa)

    def grid_radius(self, kappa: int) -> NDArray:
        return self._snapshot("grid_radius", kappa)

    def grid_weights(self, kappa: int) -> NDArray:
        return self._snapshot("grid_weights", kappa)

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

    def push_kb_p(self, ik: int, values: NDArray) -> NDArray:
        return self._store("kb_p", ik, values)

    def push_kb_c(self, values: NDArray) -> NDArray:
        """全矩阵耦合**适配器**（卡绑定临时态，25e-3 删）：按块列偏移切块存入块存储。"""
        return self._open_workspace().push_kb_c_full(values)

    def push_beta_radial(self, kappa: int, values: NDArray) -> NDArray:
        return self._store("beta_radial", kappa, values)

    def push_projector_coupling(self, kappa: int, values: NDArray) -> NDArray:
        return self._store("projector_coupling", kappa, values)

    def push_grid_radius(self, kappa: int, values: NDArray) -> NDArray:
        return self._store("grid_radius", kappa, values)

    def push_grid_weights(self, kappa: int, values: NDArray) -> NDArray:
        return self._store("grid_weights", kappa, values)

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
        return self._store("vh_g", None, values)

    def push_vloc_g(self, values: NDArray) -> NDArray:
        return self._store("vloc_g", None, values)

    def push_vxc_grid(self, values: NDArray) -> NDArray:
        return self._store("vxc_grid", None, values)

    def push_wfc(self, ik: int, values: NDArray) -> NDArray:
        return self._store("wfc", ik, values)

    def push_evals(self, ik: int, values: NDArray) -> NDArray:
        return self._store("evals", ik, values)

    def push_positions(self, values: NDArray) -> NDArray:
        return self._store("positions", None, values)

    def push_charges(self, values: NDArray) -> NDArray:
        return self._store("charges", None, values)
