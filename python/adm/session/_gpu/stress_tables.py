"""GPU 应力 staging 表容器（``StressStaging`` + ``SPECIES_TABLES``，从 ``workspace`` 拆出）。

ADR-0028 尺寸门（``_gpu/workspace.py`` 代码部分触及 500 行硬门）：应力 staging 表容器是纯
数据类（**cupy device 驻留**，无分配逻辑），搬到本模块；``workspace`` 只重导出名字，原导入面
（``adm.session._gpu.workspace.StressStaging``）不变。内容/语义/消费方与拆分前逐字相同。
"""

from __future__ import annotations

from dataclasses import dataclass, fields as dataclass_fields
from typing import Any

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
    转换）。这些表计入 ``GpuWorkspace.vram_bytes``（显存预算诊断：逐物种槽位随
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
