"""``GpuWorkspace``：GPU 轨的驻留句柄（device 数组 + 分组生命周期）。

它是 C++ ``CpuCalculationContext``（RAII 驻留内存）的 **GPU 对应物**（ADR-0030 增补 A1 契约 2）：
一次 SCF 的驻留缓冲全部在 ``setup`` / ``allocate_*`` 时按组分配，``clean()`` 时整批释放。

**跨运行复用（07b-1）**：``allocate_*`` 幂等——同 shape/dtype 的同名槽**原地 zero-fill 复用**
（device 指针不变，不重新分配），异形槽才重新分配；``rebind`` 换几何时只更新布局尺寸并让已
``allocate_*`` 的组失效，**不释放** device 内存 ⇒ 同一 session 连跑两次 SCF 不再整体重分配。
复用必须清零：残留值漏进下一次运行会让结果静默偏离，故每个复用槽都先 ``fill(0)``。
``clean()`` 仍是显式整批 teardown（``release``）。k 点 stream 并行按 ADR-0037 后置（profiling 驱动）。

本类只做**存储与就绪记账**，不含任何物理：分配形状来自 :class:`adm.session._gpu.layout.GpuLayout`
（球长/网格），数值一律由 ``session`` 的热点核与 ``push_X`` 写点填。所有数组是 **cupy device
数组**（零拷贝路径的前提：``hamiltonian_gpu`` / ``rayleigh_ritz_gpu`` / ``davidson_gpu`` 收到
cupy 数组时全程留在设备上，ADR-0014/0017）。

显存纪律（8.52 GB sm_120 预算，卡面「禁一次性物化巨量数组」）：本类从不分配 ``ng×ng`` 稠密
矩阵，驻留总量是 ``O(npt)`` 个标量场 + ``O(nband·ng)`` 个球内场；``vram_bytes()`` 交出实测
驻留字节数供审计（单测按体系上界钉住）。

**应力 staging 也是 device 驻留**（:class:`StressStaging`，``allocate_stress``）：25e-2c 起
七个 ``stress_*`` 原语在 device 上就地消费 staging 表（``_gpu/stress.py`` → :mod:`adm.scf.stress_gpu`
设备核），访问器只在观测/快照路径经**显式** ``cupy.asnumpy`` 取 host 副本（禁 cupy 隐式转换）。
表放在设备上的理由是**显存预算可见**（8 GB 预算）：逐物种槽位（``nspecies`` 倍的
``S_κ``/``V_loc,κ``/``ρ_c,κ``/``positions_κ``/``Z_κ``/``D_κ``）随物种数增长，经 :meth:`vram_bytes`
计入 ``GpuSession.residency_bytes`` 诊断，而不是藏在一块 host 内存里无人记账。
"""

from __future__ import annotations

from dataclasses import dataclass, fields as dataclass_fields
from typing import TYPE_CHECKING, Any, Mapping

import numpy as np

from . import fields
from .box_fft import reset_box_fft_state
from .box_spectral import reset_box_spectral_state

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


#: 逐物种应力表名（各物种一槽，长度/宽度可逐物种不同；其余表为全体系共用）。
SPECIES_TABLES = (
    "structure_factor",
    "local_radial",
    "core_radial",
    "positions",
    "valence_charge",
)


@dataclass
class StressStaging:
    """应力 staging 表（**cupy device 驻留**，逐表同义于 C++ ``prepare_stress`` 的 E 组）。

    内容由 Python 备料填（``adm.session._stress.init_stress_staging``，经 ``push_stress_*``），
    消费方是 :mod:`adm.session._gpu.stress` 的七个设备原语（25e-2c：device 上就地消费，
    核在 :mod:`adm.scf.stress_gpu`）；观测/快照访问器仍经**显式** ``cupy.asnumpy``（禁隐式
    转换）。这些表计入 :meth:`GpuWorkspace.vram_bytes`（显存预算诊断：逐物种槽位随
    ``nspecies`` 增长）。

    共用表：``g_cart``/``g_squared``/``vxc_g``（密度行序全网格）与 Ewald/pair 六表。
    逐物种表（:data:`SPECIES_TABLES`）：``structure_factor``（``S_κ``）/``local_radial``
    （``V_loc,κ``）/``core_radial``（``ρ_c,κ``，无芯物种留全 0）/``positions``（``(natom_κ, 3)``）/
    ``valence_charge``（``Z_κ`` 标量槽，长 1）。E 组耦合槽 ``kb_coupling`` 25e-3b 已删
    （应力核消费驻留逐物种块 ``kb_c_block``）。

    Ewald 三表与 pair 三表**可增长**：C++ 侧按 ``ewald_g_capacity``/``ewald_pair_capacity`` 预分配
    上界，而 GPU 轨没有对应的计数原语（不复制公式）⇒ 首次 ``push`` 定长，同长后续写只覆盖前缀。
    """

    alpha: float
    g_cart: Any
    g_squared: Any
    vxc_g: Any
    structure_factor: list
    local_radial: list
    core_radial: list
    positions: list
    valence_charge: list
    ewald_g_cart: Any
    ewald_g_squared: Any
    ewald_structure_factor: Any
    pair_vectors: Any
    pair_distances: Any
    pair_charge_products: Any

    def slot(self, name: str, kappa: int = 0) -> Any:
        """按表名取槽：逐物种表取第 ``kappa`` 项（越界即 ``IndexError``），共用表忽略 ``kappa``。"""
        table = getattr(self, name)
        if name not in SPECIES_TABLES:
            return table
        key = int(kappa)
        if not 0 <= key < len(table):
            raise IndexError(
                f"应力 staging 表 {name!r} 的物种槽 {key} 越界（allocate_stress 定了 {len(table)} 槽）"
            )
        return table[key]

    def nbytes(self) -> int:
        """本 staging 占用的 device 字节数（``alpha`` 这类标量字段不计）。"""
        total = 0
        for field in dataclass_fields(self):
            value = getattr(self, field.name)
            items = value if isinstance(value, list) else [value]
            total += sum(int(getattr(item, "nbytes", 0)) for item in items)
        return total


class GpuWorkspace:
    """一次 SCF 的 device 驻留缓冲 + 就绪记账（不含物理，见模块 docstring）。"""

    def __init__(self, layout: GpuLayout) -> None:
        self._cupy = _import_cupy()
        self.layout = layout
        self.npt = int(layout.npt)
        self._data: dict[str, Any] = {}
        self._peak_vram_bytes = 0
        self._reset_state()

    @property
    def cupy(self):
        """本工作区所用的 cupy 模块句柄（``setup`` 时就已延迟导入的同一对象）。

        消费方（``GpuSession`` 的热点核与读写原语）需要 cupy 的构造/搬运函数时从这里取，
        避免二次 ``import cupy`` 与「同一入口返回工作区还是模块」的语义混用。
        """
        return self._cupy

    # ---- 分配工具（同形槽 zero-fill 复用） -----------------------------------------
    def _slot(self, previous: Any, shape: Any, dtype: Any) -> Any:
        """取一个驻留槽：同形同 dtype ⇒ **原地 zero-fill 复用**（device 指针不变），否则新分配。

        复用**必须**清零——上一运行的残留值若被本次运行读到，结果会静默偏离（卡面「跨运行污染」）；
        逐位门只能兜底，正确性不靠兜底。
        """
        wanted = (int(shape),) if isinstance(shape, int) else tuple(int(size) for size in shape)
        if previous is not None and tuple(previous.shape) == wanted and previous.dtype == dtype:
            previous.fill(0)
            return previous
        return self._cupy.zeros(wanted, dtype=dtype)

    def _field(self, name: str, shape: Any, dtype: Any) -> None:
        """无索引场的分配/复用（名即槽键）。"""
        self._data[name] = self._slot(self._data.get(name), shape, dtype)

    def _per_index(self, name: str, shapes: tuple, dtype: Any) -> list:
        """逐 k/逐物种场的逐项分配/复用（项数变即裁/增，形状变只重分配该项）。"""
        previous = self._data.get(name)
        kept = previous if isinstance(previous, list) else []
        slots = [
            self._slot(kept[index] if index < len(kept) else None, shape, dtype)
            for index, shape in enumerate(shapes)
        ]
        self._data[name] = slots
        return slots

    def reshape_field(self, name: str, shape: Any) -> None:
        """按给定形状重定**已登记**字段槽的定尺（``_slot`` 语义：同形 zero-fill 复用，异形新分配）。

        供形状随物理情形而变的场使用：自旋/GGA 通量/梯度槽 ``flux_spin``/``gradient_spin`` 在
        nspin=2 时是 ``(npt, 2, 3)``、nspin=1 时是 ``(npt, 3)``，写点按实际场形定尺；
        ``nbytes`` 记账随之反映实际槽形（8 GB 预算诊断口径）。
        """
        spec = fields.spec_of(name)
        self.require(spec.group)
        self._data[name] = self._slot(self._data.get(name), shape, np.dtype(spec.dtype))

    # ---- 分组分配 -----------------------------------------------------------------
    def allocate_setup(self) -> None:
        """``setup``：整网格标量场 + 逐 k 私有 ``sphere_index``（默认 Hψ/密度共享设备索引）。"""
        cupy = self._cupy
        npt = self.npt
        self._field("rho_grid", npt, cupy.float64)
        self._field("rho_g", npt, cupy.complex128)
        self._field("potential_grid_field", npt, cupy.complex128)
        self._field("potential_g", npt, cupy.complex128)
        ng_per_k = self.layout.ng_per_k()
        slots = self._per_index("sphere_index", [(ng,) for ng in ng_per_k], cupy.int32)
        for ik, slot in enumerate(slots):
            slot.set(self.layout.sphere_index(ik))
        self._ready["setup"] = True

    def allocate_eigensolve(self, nband: int, expansion_factor: int) -> None:
        """``allocate_eigensolve``：逐 k 的 ``nband×ng(ik)`` 驻留（front/back/apply/rotated）+ evals。"""
        cupy = self._cupy
        band = int(nband)
        factor = int(expansion_factor)
        if band < 1:
            raise ValueError(f"nband 至少为 1（收到 {nband}）")
        if factor < 2:
            raise ValueError(f"expansion_factor 至少为 2（收到 {expansion_factor}）")
        ng_per_k = self.layout.ng_per_k()
        shapes = [(band, ng) for ng in ng_per_k]
        for name in ("wfc", "wfc_back", "hpsi_apply", "hpsi_rotated"):
            self._per_index(name, shapes, cupy.complex128)
        self._per_index("evals", [(band,) for _ in ng_per_k], cupy.float64)
        self.nband = band
        self.expansion_factor = factor
        self._ready["eigensolve"] = True

    def allocate_kb(self, angular_momenta: NDArray[np.int32], natom: int) -> None:
        """``allocate_kb``：逐 k 的 ``kinetic`` / ``g_shifted`` / ``kb_p`` + 逐物种 Dij 块。

        耦合存储 = 逐物种 ``kb_c_block`` 块（25f-4 / 25e-2b，块列偏移 ``kb_c_block_offsets``；
        单一权威，全矩阵槽 25e-3b 已删）。``forces`` 已备料且物种列偏移与总秩一致 ⇒ 保持逐物种
        划分；否则单块 ``(rank, rank)``；本入口一律清零重划（25f-4a：``prepare_kb`` 重入清零，
        须重推耦合）。
        """
        cupy = self._cupy
        rank = kb_column_rank(angular_momenta, natom)
        ng_per_k = self.layout.ng_per_k()
        self._per_index("kinetic", [(ng,) for ng in ng_per_k], cupy.float64)
        self._per_index("g_shifted", [(ng, 3) for ng in ng_per_k], cupy.float64)
        self._per_index("kb_p", [(ng, rank) for ng in ng_per_k], cupy.complex128)
        self.kb_rank = rank
        species = self._species_block_offsets()
        single = (0, int(rank))
        offsets = species if species and species[-1] == int(rank) else single
        self._layout_kb_c_blocks(offsets, preserve=False)
        self._ready["kb"] = True

    def _species_block_offsets(self) -> tuple[int, ...]:
        """逐物种 KB 列块偏移前缀和（``forces`` 已登记时）；无从得知时返回空元组。"""
        if not self._ready.get("forces", False) or not self.angular_by_species:
            return ()
        try:
            counts = self._species_atom_counts()
        except ValueError:
            return ()
        offsets = [0]
        for momenta, atoms in zip(self.angular_by_species, counts):
            offsets.append(offsets[-1] + kb_column_rank(momenta, atoms))
        return tuple(offsets)

    def _layout_kb_c_blocks(self, offsets: tuple[int, ...], *, preserve: bool) -> None:
        """重划逐物种耦合块（镜像 25f-4/25f-4a 生命周期契约）。

        ``preserve=True``（``allocate_forces`` 重入）：偏移逐值相同 ⇒ 保留块内容；异偏移 ⇒ 清零
        重划。``preserve=False``（``allocate_kb`` 重入）：一律清零重划（新 KB 分配须重推耦合）。
        """
        wanted = tuple(int(value) for value in offsets)
        if not wanted or wanted[0] != 0:
            raise ValueError(f"KB 耦合块偏移须从 0 起，收到 {wanted}")
        if preserve and self.kb_c_block_offsets == wanted:
            return
        widths = [wanted[k + 1] - wanted[k] for k in range(len(wanted) - 1)]
        if any(width < 0 for width in widths):
            raise ValueError(f"KB 耦合块偏移须非降：{wanted}")
        self._per_index("kb_c_block", [(width * width,) for width in widths], self._cupy.float64)
        self.kb_c_block_offsets = wanted

    def push_kb_c_block(self, kappa: int, values: NDArray[np.float64]) -> NDArray[np.float64]:
        """写逐物种耦合块 ``kb_c_block(kappa)``（``rank_κ²`` 行主序；25f-4 新 push 面）。"""
        self.require("kb")
        offsets = self.kb_c_block_offsets
        key = int(kappa)
        if not 0 <= key < max(len(offsets) - 1, 0):
            raise IndexError(
                f"push_kb_c_block: 物种块 {key} 越界（块数 {max(len(offsets) - 1, 0)}）"
            )
        rank = int(offsets[key + 1] - offsets[key])
        array = np.asarray(values, dtype=np.float64).reshape(-1)
        if array.size != rank * rank:
            raise ValueError(
                f"push_kb_c_block: 物种 {key} 块长 {array.size} != rank_κ² ({rank * rank})"
            )
        target = self.array("kb_c_block", key)
        target[...] = self._cupy.asarray(array)
        return array

    def allocate_rho(self) -> None:
        """``allocate_rho``：``rho_complex``（grid_to_g 的缺省实空间操作数）。"""
        self._field("rho_complex", self.npt, self._cupy.complex128)
        self._ready["rho"] = True

    def allocate_potential(self) -> None:
        """``allocate_potential``：三势独立输入（``vh_g`` / ``vloc_g`` / ``vxc_grid``）+ scratch
        + G6a 长程局域势 G 表槽（``vloc_lr_g``，setup 链 ``init_vloc_lr_g`` 一次填）。"""
        cupy = self._cupy
        npt = self.npt
        self._field("vh_g", npt, cupy.complex128)
        self._field("vloc_g", npt, cupy.complex128)
        self._field("vxc_grid", npt, cupy.float64)
        self._field("vxc_complex", npt, cupy.complex128)
        self._field("vxc_g", npt, cupy.complex128)
        self._field("vloc_lr_g", npt, cupy.complex128)
        # 势组重建 ⇒ vloc_lr_g 槽重建/zero-fill（旧表作废，须 init_vloc_lr_g 重建）
        self.vloc_lr_ready = False
        self.vloc_lr_key = 0
        self._ready["potential"] = True

    def allocate_forces(
        self,
        natom: int,
        angular_by_species: NDArray[np.int32] | list[NDArray[np.int32]],
        radial_sizes: list[int],
        presence: NDArray[np.uint8],
        cutoff_rho_hartree: float,
        species_index: NDArray[np.int32] | None = None,
    ) -> None:
        """``allocate_forces``：D-staging 的驻留槽（形状逐项镜像 C++ ``allocate_forces``）。

        ``species_index`` 是 caller-owned 的 ``(natom,)`` 逐原子物种号：threads 轨同样不把它做成
        可读视图，但 C++ 在 prepare 时保留同一份事实派生出逐物种原子子集；这里也**留存**它，
        因为应力 staging 的逐物种 ``positions_κ`` 槽长 ``natom_κ`` 只能在 ``allocate_stress`` 时由它算。
        """
        cupy = self._cupy
        momenta = [np.asarray(item, dtype=np.int32).reshape(-1) for item in angular_by_species]
        sizes = [int(item) for item in radial_sizes]
        mask = np.asarray(presence, dtype=np.uint8).reshape(-1)
        index = (
            np.zeros(0, dtype=np.int64)
            if species_index is None
            else np.asarray(species_index, dtype=np.int64).reshape(-1)
        )
        if len(momenta) != len(sizes) or len(momenta) != mask.size:
            raise ValueError(
                f"angular_by_species({len(momenta)}) / radial_sizes({len(sizes)}) / "
                f"presence({mask.size}) 三者须同长"
            )
        if int(natom) < 1:
            raise ValueError(f"natom 至少为 1（收到 {natom}）")
        if index.size not in (0, int(natom)):
            raise ValueError(
                f"species_index 长度须为 0（单物种退化）或 natom（{int(natom)}），收到 {index.size}"
            )
        if not float(cutoff_rho_hartree) > 0.0:
            raise ValueError(f"cutoff_rho_hartree 必须为正（收到 {cutoff_rho_hartree}）")
        self._field("positions", (int(natom), 3), cupy.float64)
        self._field("charges", int(natom), cupy.float64)
        self._per_index("vloc_form_factor", [(self.npt,) for _ in sizes], cupy.complex128)
        # presence=0（该物种无 NLCC）⇒ 槽长度 0（threads 轨同为空视图，staging 以 .size 判分支）。
        self._per_index(
            "core_form_factor",
            [(self.npt if int(flag) else 0,) for flag in mask],
            cupy.complex128,
        )
        # 25e-2c G7：forces/stress device 中间量槽（G 规模记账；g_cart 为 setup 一次性下推，
        # 其余每次原语调用覆盖写 ⇒ 无跨运行残值）。
        self._field("g_cart", (self.npt, 3), cupy.float64)
        self._data["g_cart"][...] = cupy.asarray(self.layout.g_cart)
        self._field("density_g", self.npt, cupy.complex128)
        self._field("vxc_g_forces", self.npt, cupy.complex128)
        self._field("stress_g_norm", self.npt, cupy.float64)
        self._field("stress_weights", self.npt, cupy.float64)
        # 25e-2e：自旋/GGA per-channel 驻留场（路线 (a)：host 产场 + staging 上传 + device 收缩）。
        # 归 forces 组（25e-2c G7 先例：G 规模 forces/stress 中间量槽在此组；allocate_forces 先于
        # SCF 调用 ⇒ SCF 装填点 _solve_channels/accumulate_rho 与应力装配上传点均可用）。
        # grid_g_cart = 全网格 G（layout.g_cart，setup 一次性下推，ADR-0053 D2 容忍）；
        # flux/gradient 槽形随 nspin 变（写点按场形 reshape_field：nspin=2 (npt,2,3) / 1 (npt,3)）。
        spin_tails = {"grid_g_cart": (3,), "rho_spin_grid": (2,), "vxc_spin": (2,),
                      "flux_spin": (2, 3), "gradient_spin": (2, 3)}
        for name, tail in spin_tails.items():
            self._field(name, (self.npt, *tail), cupy.float64)
        self._data["grid_g_cart"][...] = cupy.asarray(self.layout.g_cart)
        self.natom = int(natom)
        self.nspecies = len(sizes)
        self.angular_by_species = momenta
        self.radial_sizes = sizes
        self.presence = mask.copy()
        self.species_index = index.copy()
        self.cutoff_rho_hartree = float(cutoff_rho_hartree)
        self._ready["forces"] = True
        if self._ready.get("kb", False):
            offsets = self._species_block_offsets()
            if offsets:
                self._layout_kb_c_blocks(offsets, preserve=True)

    def allocate_pwproj(
        self,
        natom: int,
        angular_by_species: NDArray[np.int32] | list,
        radial_indices_by_species: NDArray[np.int32] | list,
        radial_sizes: list[int],
    ) -> None:
        """``allocate_pwproj``：F 组径向三场 device 槽（小表）+ 通道/列元数据（25e-2b）。

        与 C++ ``prepare_pwproj`` 同形前置：``setup`` + ``kb`` + ``forces``。逐物种槽形状由
        ``(nchan_κ, nmesh_κ)``/``nmesh_κ`` 决定；列块长 ``ncol_κ = natom·Σ(2l+1)``（每物种块含
        全部原子）。通道 ``(l, ζ)`` 须升序（乱序即 ``ValueError``，与绑定备料期同门）。
        """
        self.require("setup", "kb", "forces")
        angular = [np.asarray(item, dtype=np.int32).reshape(-1) for item in angular_by_species]
        indices = [
            np.asarray(item, dtype=np.int32).reshape(-1) for item in radial_indices_by_species
        ]
        sizes = [int(size) for size in radial_sizes]
        if not (len(angular) == len(indices) == len(sizes)):
            raise ValueError(
                f"allocate_pwproj 的物种列表长度须一致（angular {len(angular)} / "
                f"indices {len(indices)} / sizes {len(sizes)}）"
            )
        if len(angular) != int(self.nspecies):
            raise ValueError(
                f"allocate_pwproj 的物种数 {len(angular)} != allocate_forces 的 {int(self.nspecies)}"
            )
        if int(natom) != int(self.natom):
            raise ValueError(f"allocate_pwproj 的 natom {int(natom)} != allocate_forces 的 {int(self.natom)}")
        if any(size < 1 for size in sizes):
            raise ValueError(f"allocate_pwproj 的 radial_sizes 须 >=1（收到 {sizes}）")
        for kappa, (levels, zetas) in enumerate(zip(angular, indices)):
            if levels.size != zetas.size:
                raise ValueError(f"物种 {kappa} 的 (l, ζ) 通道数不一致：{levels.size}/{zetas.size}")
            pairs = list(zip(levels.tolist(), zetas.tolist()))
            if any(level < 0 or zeta < 0 for level, zeta in pairs):
                raise ValueError(f"物种 {kappa} 的 (l, ζ) 须非负：{pairs}")
            if pairs != sorted(pairs):
                raise ValueError(f"物种 {kappa} 的通道序须按 (l, ζ) 升序：{pairs}")
        self._per_index(
            "pwproj_radial",
            [(int(levels.size) * size,) for levels, size in zip(angular, sizes)],
            self._cupy.float64,
        )
        self._per_index("pwproj_grid_radius", [(size,) for size in sizes], self._cupy.float64)
        self._per_index("pwproj_grid_weights", [(size,) for size in sizes], self._cupy.float64)
        self.pwproj_natom = int(natom)
        self.pwproj_nspecies = len(angular)
        self.pwproj_angular_by_species = [item.copy() for item in angular]
        self.pwproj_radial_indices_by_species = [item.copy() for item in indices]
        self.pwproj_radial_sizes = sizes
        self.pwproj_columns_by_species = [
            int(natom) * int(sum(2 * int(level) + 1 for level in levels.tolist()))
            for levels in angular
        ]
        self.pwproj_column_total = int(sum(self.pwproj_columns_by_species))
        self._ready["pwproj"] = True

    def allocate_boxes(self, arrays: Mapping[str, object]) -> None:
        """``allocate_boxes``（G1）：盒几何六槽 device 分配/复用 + 一次性下推（setup 期一次）。

        ``arrays`` = CPU ``box_fields`` 产出的六张表（``box_grid_origin/spacing/shape/weights/
        mask`` + ``box_grid_offsets``）；形状/dtype 沿 CPU（``fields.BOX_GEOMETRY_FIELDS``）。
        同形槽按 ``_slot`` 语义 zero-fill 复用后整片覆盖写，device 指针不变。
        """
        cupy = self._cupy
        for name in fields.BOX_GEOMETRY_FIELDS:
            spec = fields.spec_of(name)
            dtype = np.dtype(spec.dtype)
            values = np.ascontiguousarray(arrays[name], dtype=dtype)
            shape = tuple(int(size) for size in values.shape)
            self._field(name, shape, dtype)
            self._data[name][...] = cupy.asarray(values)
        self._ready["boxes"] = True

    def boxes_bytes(self) -> int:
        """盒几何六槽当前 device 字节数（descriptor 字节入账；未分配为 0）。"""
        total = 0
        for name in fields.BOX_GEOMETRY_FIELDS:
            stored = self._data.get(name)
            if stored is not None:
                total += int(stored.nbytes)
        return total

    # 盒缓存（S1/S2/球表）device 槽的分配/快照/字节记账在 ``_gpu/box_cache.py``（free function；
    # 本类只持槽位状态 ``box_*_ready``/``box_*_key``/计数，见 ``_reset_state``）。

    def peak_vram_bytes(self) -> int:
        """本次生命周期内 ``vram_bytes()`` 观测到的峰值（``setup``/``rebind`` 重置）。"""
        return max(int(self._peak_vram_bytes), int(self.vram_bytes()))

    def allocate_stress(self, alpha: float) -> None:
        """``allocate_stress``：应力 staging（**device 驻留**，逐物种槽位，见 :class:`StressStaging`）。

        与 C++ ``prepare_stress`` 同一前置链（setup + eigensolve + kb + forces：应力与力共享同一份
        UPF 表/positions/charges，只在最后一层微分分叉）。逐物种槽位由 ``allocate_forces`` 登记的
        ``angular_by_species``/``radial_sizes``/``species_index`` 决定（``nspecies`` 任意）：同一个
        调用把各族表的形状从 1 份扩到 ``nspecies`` 份，**槽数与物种数同域**。``alpha``（Bohr⁻²）在
        参考胞选定后视为常数并驻留（不随应变重选，否则会多出 ``∂α/∂ε`` 项）。
        """
        self.require("setup", "eigensolve", "kb", "forces")
        value = float(alpha)
        if not value > 0.0:
            raise ValueError(f"alpha 必须为正（Bohr⁻²，Ewald 分裂参数），收到 {alpha}")
        sizes = [int(item) for item in self.radial_sizes]
        if not sizes:
            raise ValueError(
                "应力 staging 需要逐物种表：allocate_forces 未登记任何物种（radial_sizes 为空）"
            )
        if any(size < 1 for size in sizes):
            raise ValueError(f"径向网格点数至少为 1（收到 {sizes}）")
        cupy = self._cupy
        npt = int(self.npt)
        counts = self._species_atom_counts()
        previous = self.stress
        self.stress = StressStaging(
            alpha=value,
            # 密度行序：GPU 轨 map_density() 恒等 ⇒ 行序即 C-order 展平网格下标（整网格 npt 行）。
            g_cart=self._reuse(previous, "g_cart", (npt, 3), cupy.float64),
            g_squared=self._reuse(previous, "g_squared", npt, cupy.float64),
            vxc_g=self._reuse(previous, "vxc_g", npt, cupy.complex128),
            structure_factor=self._reuse_list(
                previous, "structure_factor", [(npt,)] * len(sizes), cupy.complex128
            ),
            local_radial=self._reuse_list(
                previous, "local_radial", [(size,) for size in sizes], cupy.float64
            ),
            # 无芯物种（无 PP_NLCC）槽留全 0（staging 契约；驱动层据此跳过 ⑦）。
            core_radial=self._reuse_list(
                previous, "core_radial", [(size,) for size in sizes], cupy.float64
            ),
            positions=self._reuse_list(
                previous, "positions", [(atoms, 3) for atoms in counts], cupy.float64
            ),
            valence_charge=self._reuse_list(
                previous, "valence_charge", [(1,)] * len(sizes), cupy.float64
            ),
            ewald_g_cart=self._reuse(previous, "ewald_g_cart", (0, 3), cupy.float64),
            ewald_g_squared=self._reuse(previous, "ewald_g_squared", 0, cupy.float64),
            ewald_structure_factor=self._reuse(
                previous, "ewald_structure_factor", 0, cupy.complex128
            ),
            pair_vectors=self._reuse(previous, "pair_vectors", (0, 3), cupy.float64),
            pair_distances=self._reuse(previous, "pair_distances", 0, cupy.float64),
            pair_charge_products=self._reuse(
                previous, "pair_charge_products", 0, cupy.float64
            ),
        )

    def stress_bytes(self) -> int:
        """应力 staging 的 device 字节数（逐物种槽位随 ``nspecies`` 增长的增量在此可见）。"""
        staging = self.stress
        return 0 if staging is None else int(staging.nbytes())

    def _species_atom_counts(self) -> list[int]:
        """逐物种原子数 ``natom_κ``（``species_index`` 须非降序聚簇；ADR-0033 决策5 的物种-major 前提）。"""
        index = np.asarray(self.species_index, dtype=np.int64).reshape(-1)
        if index.size == int(self.natom):
            return [int(np.count_nonzero(index == kappa)) for kappa in range(int(self.nspecies))]
        if int(self.nspecies) == 1:
            return [int(self.natom)]
        raise ValueError(
            f"多物种应力 staging 需要 species_index (natom = {int(self.natom)},)，"
            f"收到 {index.size} 项（allocate_forces 的物种序与原子分组不同源）"
        )

    def _reuse(self, previous: StressStaging | None, name: str, shape: Any, dtype: Any) -> Any:
        """单一应力表的分配/复用（同形同 dtype ⇒ 原地 zero-fill 复用，否则新分配）。"""
        stored = None if previous is None else getattr(previous, name)
        return self._slot(stored, shape, dtype)

    def _reuse_list(
        self, previous: StressStaging | None, name: str, shapes: list, dtype: Any
    ) -> list:
        """逐物种应力表的分配/复用（槽数变即裁/增，形状变只重分配该槽）。"""
        stored = None if previous is None else getattr(previous, name)
        kept = stored if isinstance(stored, list) else []
        return [
            self._slot(kept[index] if index < len(kept) else None, shape, dtype)
            for index, shape in enumerate(shapes)
        ]

    # ---- 生命周期 -----------------------------------------------------------------
    def rebind(self, layout: GpuLayout) -> None:
        """换一次几何但**保留同形 device 缓冲**（跨 SCF 运行复用；``clean()`` 不走这里）。

        只更新布局/网格尺寸并让已 ``allocate_*`` 的组失效（未重 allocate 前 ``array`` 一律
        ``RuntimeError``，保住「重入 setup ⇒ 须重 allocate」的旧契约）；device 内存**不释放**，
        随后的 ``allocate_*`` 逐场按 shape/dtype 复用并 zero-fill。
        """
        self.layout = layout
        self.npt = int(layout.npt)
        self._reset_state()

    def _reset_state(self) -> None:
        """就绪位 + 几何/尺寸记账归零（**不含** ``_data``：缓冲去留由调用方决定）。"""
        self._ready = {name: False for name in fields.GROUPS}
        self.nband = 0
        self.expansion_factor = 0
        self.kb_rank = 0
        self.kb_c_block_offsets: tuple[int, ...] = ()
        self.natom = 0
        self.nspecies = 0
        self.angular_by_species: list[NDArray[np.int32]] = []
        self.radial_sizes: list[int] = []
        self.species_index = np.zeros(0, dtype=np.int64)
        self.presence = np.zeros(0, dtype=np.uint8)
        self.cutoff_rho_hartree = 0.0
        self.pwproj_natom = 0
        self.pwproj_nspecies = 0
        self.pwproj_angular_by_species: list[NDArray[np.int32]] = []
        self.pwproj_radial_indices_by_species: list[NDArray[np.int32]] = []
        self.pwproj_radial_sizes: list[int] = []
        self.pwproj_columns_by_species: list[int] = []
        self.pwproj_column_total = 0
        # 应力 staging 是 device 驻留（逐物种槽位）；换几何/重入 setup/clean 一律作废，须重 allocate。
        self.stress: StressStaging | None = None
        # 盒缓存（G2，S1 样条 / S2 七表 / 独立球表）就绪位 + 内容键 + 构造计数（与 C++ context
        # 计数器同位：setup/clean 作废，同键重入不增）。
        self.box_spline_ready = False
        self.box_table_ready = False
        self.box_spherical_ready = False
        self.box_cache_ready = False
        self.box_species_key = 0
        self.box_shape_key = 0
        self.box_spherical_key = 0
        self.box_spline_build_count = 0
        self.box_table_build_count = 0
        self.box_spherical_build_count = 0
        self.box_cache_scratch_bytes = 0
        # 长程局域势 G 表（G6a，setup 一次建；setup/clean/allocate_potential 作废，同键重入不增）
        self.vloc_lr_ready = False
        self.vloc_lr_key = 0
        self.vloc_lr_build_count = 0
        # 盒 FFT plan / NUFFT 窗表状态（G3；setup/clean 作废，同键重入不增计数）。
        reset_box_fft_state(self)
        reset_box_spectral_state(self)
        # 盒求积 device 核（G7）瞬态峰值记账（计数法；随峰值显存位在 setup/clean/rebind 归零）
        self._peak_vram_bytes = self.box_quadrature_peak_bytes = 0

    def release(self) -> None:
        """整批释放（``clean()``）；之后 ``array`` 入口一律 RuntimeError。"""
        self._data.clear()
        self._reset_state()

    def require(self, *groups: str) -> None:
        """组就绪守卫：未 ``allocate_*`` 就调热核是调用方的顺序错误（``RuntimeError``）。"""
        for group in groups:
            if not self._ready.get(group, False):
                raise RuntimeError(f"驻留组 {group!r} 尚未分配：须先完成对应的 setup/allocate_*")

    def ready(self, group: str) -> bool:
        return bool(self._ready.get(group, False))

    def require_stress(self) -> StressStaging:
        """应力 staging 守卫：未 ``allocate_stress`` 就调原语是调用方的顺序错误。"""
        staging = self.stress
        if staging is None:
            raise RuntimeError("驻留组 'stress' 尚未分配：须先 allocate_stress(alpha)")
        return staging

    # ---- 存储访问 -----------------------------------------------------------------
    def array(self, name: str, index: int | None = None) -> Any:
        """按场名取 device 数组（逐 k/逐物种场取列表项；缺索引/未分配即报错）。"""
        spec = fields.spec_of(name)
        key = fields.require_index(spec, index)
        if not self._ready.get(spec.group, False):
            # 换几何重入 setup 后缓冲仍在，但其形状只对旧布局成立 ⇒ 未重 allocate 前不得被读。
            raise RuntimeError(
                f"驻留组 {spec.group!r} 未就绪（场 {name!r}）：须先完成对应 setup/allocate_*"
            )
        try:
            stored = self._data[name]
        except KeyError as error:
            raise RuntimeError(
                f"驻留场 {name!r} 尚未分配（组 {spec.group!r}）：须先完成对应 allocate_*"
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
        spec = fields.spec_of(name)
        if not self._ready.get(spec.group, False):
            raise RuntimeError(
                f"驻留组 {spec.group!r} 未就绪（场 {name!r}）：须先完成对应 setup/allocate_*"
            )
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
        """当前驻留的 device 字节数（显存预算审计；含应力 staging，``clean()`` 后为 0）。"""
        total = 0
        for stored in self._data.values():
            items = stored if isinstance(stored, list) else [stored]
            total += sum(int(item.nbytes) for item in items)
        total += self.stress_bytes()
        self._peak_vram_bytes = max(int(self._peak_vram_bytes), int(total))
        return total
