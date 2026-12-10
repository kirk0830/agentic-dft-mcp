"""``GpuWorkspace``：GPU 轨的驻留句柄（device 数组 + 分组生命周期）。

它是 C++ ``CpuCalculationContext``（RAII 驻留内存）的 **GPU 对应物**（ADR-0030 增补 A1 契约 2）：
一次 SCF 的驻留缓冲全部在 ``setup`` / ``prepare_*`` 时按组分配，``clean()`` 时整批释放；跨 SCF
复用（换几何再 setup 时保留同形缓冲）与 k 并行设备驻留是 **07b 卡**，本卡只做单次 SCF 驻留。

本类只做**存储与就绪记账**，不含任何物理：分配形状来自 :class:`abk.session._gpu.layout.GpuLayout`
（球长/网格），数值一律由 ``session`` 的热点核与 ``push_X`` 写点填。所有数组是 **cupy device
数组**（零拷贝路径的前提：``hamiltonian_gpu`` / ``rayleigh_ritz_gpu`` / ``davidson_gpu`` 收到
cupy 数组时全程留在设备上，ADR-0014/0017）。

显存纪律（8.52 GB sm_120 预算，卡面「禁一次性物化巨量数组」）：本类从不分配 ``ng×ng`` 稠密
矩阵，驻留总量是 ``O(npt)`` 个标量场 + ``O(nband·ng)`` 个球内场；``vram_bytes()`` 交出实测
驻留字节数供审计（单测按体系上界钉住）。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from . import fields

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from .layout import GpuLayout


def _import_cupy():
    """延迟导入 cupy：本模块必须在没有 cupy 的环境里也能被导入（abk-py 无 cupy）。"""
    try:
        import cupy
    except ImportError as error:  # pragma: no cover - 仅无 cupy 的环境走到
        raise ImportError(
            "backend='gpu' 需要 cupy（GPU 驻留轨为 opt-in）："
            "pip install cupy-cuda12x -i https://pypi.tuna.tsinghua.edu.cn/simple"
        ) from error
    return cupy


def kb_column_rank(angular_momenta: NDArray[np.integer], natom: int) -> int:
    """KB 列秩 = ``natom · Σ_l channel_l·(2l+1)``（镜像 C++ ``kb_column_rank``）。"""
    momenta = np.asarray(angular_momenta, dtype=np.int64).reshape(-1)
    if momenta.size == 0:
        raise ValueError("angular_momenta 不能为空（至少一个投影子）")
    total = 0
    for value in np.unique(momenta):
        channels = int(np.count_nonzero(momenta == value))
        total += channels * (2 * int(value) + 1)
    return int(natom) * int(total)


class GpuWorkspace:
    """一次 SCF 的 device 驻留缓冲 + 就绪记账（不含物理，见模块 docstring）。"""

    def __init__(self, layout: GpuLayout) -> None:
        self._cupy = _import_cupy()
        self.layout = layout
        self.npt = int(layout.npt)
        self._data: dict[str, Any] = {}
        self._ready: dict[str, bool] = {name: False for name in fields.GROUPS}
        self.nband = 0
        self.expansion_factor = 0
        self.kb_rank = 0
        self.natom = 0
        self.nspecies = 0
        self.angular_by_species: list[NDArray[np.int32]] = []
        self.radial_sizes: list[int] = []
        self.presence = np.zeros(0, dtype=np.uint8)
        self.cutoff_rho_hartree = 0.0

    @property
    def cupy(self):
        """本工作区所用的 cupy 模块句柄（``setup`` 时就已延迟导入的同一对象）。

        消费方（``GpuSession`` 的热点核与读写原语）需要 cupy 的构造/搬运函数时从这里取，
        避免二次 ``import cupy`` 与「同一入口返回工作区还是模块」的语义混用。
        """
        return self._cupy

    # ---- 分组分配 -----------------------------------------------------------------
    def allocate_setup(self) -> None:
        """``setup``：整网格标量场（实空间密度 / 密度 G / 实空间势 / 内部 V(G)）。"""
        cupy = self._cupy
        npt = self.npt
        self._data["rho_grid"] = cupy.zeros(npt, dtype=cupy.float64)
        self._data["rho_g"] = cupy.zeros(npt, dtype=cupy.complex128)
        self._data["potential_grid_field"] = cupy.zeros(npt, dtype=cupy.complex128)
        self._data["potential_g"] = cupy.zeros(npt, dtype=cupy.complex128)
        self._ready["setup"] = True

    def allocate_eigensolve(self, nband: int, expansion_factor: int) -> None:
        """``prepare_eigensolve``：逐 k 的 ``nband×ng(ik)`` 驻留（front/back/apply/rotated）+ evals。"""
        cupy = self._cupy
        band = int(nband)
        factor = int(expansion_factor)
        if band < 1:
            raise ValueError(f"nband 至少为 1（收到 {nband}）")
        if factor < 2:
            raise ValueError(f"expansion_factor 至少为 2（收到 {expansion_factor}）")
        ng_per_k = self.layout.ng_per_k()
        for name in ("wfc", "wfc_back", "hpsi_apply", "hpsi_rotated"):
            self._data[name] = [
                cupy.zeros((band, ng), dtype=cupy.complex128) for ng in ng_per_k
            ]
        self._data["evals"] = [cupy.zeros(band, dtype=cupy.float64) for _ in ng_per_k]
        self.nband = band
        self.expansion_factor = factor
        self._ready["eigensolve"] = True

    def allocate_kb(self, angular_momenta: NDArray[np.int32], natom: int) -> None:
        """``prepare_kb``：逐 k 的 ``kinetic`` / ``g_shifted`` / ``kb_p`` + 全局 ``kb_c``。"""
        cupy = self._cupy
        rank = kb_column_rank(angular_momenta, natom)
        ng_per_k = self.layout.ng_per_k()
        self._data["kinetic"] = [cupy.zeros(ng, dtype=cupy.float64) for ng in ng_per_k]
        self._data["g_shifted"] = [cupy.zeros((ng, 3), dtype=cupy.float64) for ng in ng_per_k]
        self._data["kb_p"] = [cupy.zeros((ng, rank), dtype=cupy.complex128) for ng in ng_per_k]
        self._data["kb_c"] = cupy.zeros((rank, rank), dtype=cupy.float64)
        self.kb_rank = rank
        self._ready["kb"] = True

    def allocate_rho(self) -> None:
        """``prepare_rho``：``rho_complex``（grid_to_g 的缺省实空间操作数）。"""
        self._data["rho_complex"] = self._cupy.zeros(self.npt, dtype=self._cupy.complex128)
        self._ready["rho"] = True

    def allocate_potential(self) -> None:
        """``prepare_potential``：三势独立输入（``vh_g`` / ``vloc_g`` / ``vxc_grid``）+ scratch。"""
        cupy = self._cupy
        npt = self.npt
        self._data["vh_g"] = cupy.zeros(npt, dtype=cupy.complex128)
        self._data["vloc_g"] = cupy.zeros(npt, dtype=cupy.complex128)
        self._data["vxc_grid"] = cupy.zeros(npt, dtype=cupy.float64)
        self._data["vxc_complex"] = cupy.zeros(npt, dtype=cupy.complex128)
        self._data["vxc_g"] = cupy.zeros(npt, dtype=cupy.complex128)
        self._ready["potential"] = True

    def allocate_forces(
        self,
        natom: int,
        angular_by_species: NDArray[np.int32] | list[NDArray[np.int32]],
        radial_sizes: list[int],
        presence: NDArray[np.uint8],
        cutoff_rho_hartree: float,
    ) -> None:
        """``prepare_forces``：D-staging 的驻留槽（形状逐项镜像 C++ ``prepare_forces``）。"""
        cupy = self._cupy
        momenta = [np.asarray(item, dtype=np.int32).reshape(-1) for item in angular_by_species]
        sizes = [int(item) for item in radial_sizes]
        mask = np.asarray(presence, dtype=np.uint8).reshape(-1)
        if len(momenta) != len(sizes) or len(momenta) != mask.size:
            raise ValueError(
                f"angular_by_species({len(momenta)}) / radial_sizes({len(sizes)}) / "
                f"presence({mask.size}) 三者须同长"
            )
        if int(natom) < 1:
            raise ValueError(f"natom 至少为 1（收到 {natom}）")
        if not float(cutoff_rho_hartree) > 0.0:
            raise ValueError(f"cutoff_rho_hartree 必须为正（收到 {cutoff_rho_hartree}）")
        self._data["positions"] = cupy.zeros((int(natom), 3), dtype=cupy.float64)
        self._data["charges"] = cupy.zeros(int(natom), dtype=cupy.float64)
        self._data["beta_radial"] = [
            cupy.zeros(int(item.size) * size, dtype=cupy.float64)
            for item, size in zip(momenta, sizes)
        ]
        self._data["projector_coupling"] = [
            cupy.zeros(int(item.size) ** 2, dtype=cupy.float64) for item in momenta
        ]
        self._data["grid_radius"] = [
            cupy.zeros(size, dtype=cupy.float64) for size in sizes
        ]
        self._data["grid_weights"] = [
            cupy.zeros(size, dtype=cupy.float64) for size in sizes
        ]
        self._data["vloc_form_factor"] = [
            cupy.zeros(self.npt, dtype=cupy.complex128) for _ in sizes
        ]
        # presence=0（该物种无 NLCC）⇒ 槽长度 0（threads 轨同为空视图，staging 以 .size 判分支）。
        self._data["core_form_factor"] = [
            cupy.zeros(self.npt if int(flag) else 0, dtype=cupy.complex128) for flag in mask
        ]
        self.natom = int(natom)
        self.nspecies = len(sizes)
        self.angular_by_species = momenta
        self.radial_sizes = sizes
        self.presence = mask.copy()
        self.cutoff_rho_hartree = float(cutoff_rho_hartree)
        self._ready["forces"] = True

    # ---- 生命周期 -----------------------------------------------------------------
    def release(self) -> None:
        """整批释放（``clean()`` / 重入 ``setup()``）；之后 ``array`` 入口一律 RuntimeError。"""
        self._data.clear()
        self._ready = {name: False for name in fields.GROUPS}
        self.nband = 0
        self.expansion_factor = 0
        self.kb_rank = 0
        self.natom = 0
        self.nspecies = 0
        self.angular_by_species = []
        self.radial_sizes = []
        self.presence = np.zeros(0, dtype=np.uint8)
        self.cutoff_rho_hartree = 0.0

    def require(self, *groups: str) -> None:
        """组就绪守卫：未 ``prepare_*`` 就调热核是调用方的顺序错误（``RuntimeError``）。"""
        for group in groups:
            if not self._ready.get(group, False):
                raise RuntimeError(f"驻留组 {group!r} 尚未分配：须先完成对应的 setup/prepare_*")

    def ready(self, group: str) -> bool:
        return bool(self._ready.get(group, False))

    # ---- 存储访问 -----------------------------------------------------------------
    def array(self, name: str, index: int | None = None):
        """按场名取 device 数组（逐 k/逐物种场取列表项；缺索引/未分配即报错）。"""
        spec = fields.spec_of(name)
        key = fields.require_index(spec, index)
        try:
            stored = self._data[name]
        except KeyError as error:
            raise RuntimeError(
                f"驻留场 {name!r} 尚未分配（组 {spec.group!r}）：须先完成对应 prepare_*"
            ) from error
        if key is None:
            return stored
        if not isinstance(stored, list):
            raise TypeError(f"场 {name!r} 不是逐索引场，但收到索引 {key}")
        if not 0 <= key < len(stored):
            raise IndexError(f"场 {name!r} 的索引 {key} 越界（共 {len(stored)} 项）")
        return stored[key]

    def arrays(self, name: str) -> list:
        """逐 k/逐物种场的全部项（只读消费用；非列表场即 TypeError）。"""
        fields.spec_of(name)
        stored = self._data.get(name)
        if not isinstance(stored, list):
            raise TypeError(f"场 {name!r} 不是逐索引场")
        return stored

    def swap(self, name: str, other: str, index: int) -> None:
        """逐 k 场在两槽间换指针（``accept_wfc`` 的 ping-pong：front ⇄ back）。"""
        left = self._data[name]
        right = self._data[other]
        key = int(index)
        left[key], right[key] = right[key], left[key]

    # ---- 审计 ---------------------------------------------------------------------
    def vram_bytes(self) -> int:
        """当前驻留的 device 字节数（显存预算审计；``clean()`` 后为 0）。"""
        total = 0
        for stored in self._data.values():
            items = stored if isinstance(stored, list) else [stored]
            total += sum(int(item.nbytes) for item in items)
        return total
