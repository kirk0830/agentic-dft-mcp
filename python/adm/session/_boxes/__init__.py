"""小盒几何驻留原语 ``allocate_boxes``：盒几何统一 owner（ADR-0062 K3 / ADR-0056 §9）。

**包化拆分（ADR-0028 §2；导入路径 ``adm.session._boxes`` 不变）**：

- :mod:`adm.session._boxes.geometry` —— 盒几何构建（legacy 全局子集四表 + 盒自有格点五表，
  见 ADR-0064 D2/D6.3）+ positions / 格点声明指纹（纯函数）；
- :mod:`adm.session._boxes.residency` —— 驻留下推/守卫/读写（``allocate_boxes`` /
  ``require_boxes`` / ``boxes_descriptor`` / ``resident_boxes``）；
- :mod:`adm.session._boxes.access` —— ``BoxOps`` 无状态 1:1 委托 mixin（公开入口是 facade）。

**一句话**：setup 期在 Python 构造盒几何，把大数组**一次性下推**各轨驻留槽（threads
``CpuCalculationContext`` Buffer 槽 / mpi server ``OP_PREPARE_BOXES`` + ``FIELD_BOX_*`` /
gpu declare-unsupported），Python / 表达式侧只留**描述符**（plain dict）；agent 经既有
``inspect_field`` / ``push_field`` 显式读写盒数组（不新造数据面）。

**新旧共存 = 卡绑定临时态（机制 G，ADR-0064 D6.5）**：legacy 全局子集场
``box_grid_indices`` / ``box_periodic_images``（连同旧 ``box_offsets`` / ``box_mask`` /
``box_quadrature_weights`` 语义）本卡原样保留（旧消费方未迁，取代卡 B5-del 删除）；
新盒自有格点五场为 ``box_grid_origin`` / ``box_grid_spacing`` / ``box_grid_shape`` /
``box_grid_weights`` / ``box_grid_mask``（+ ``box_grid_offsets`` 随 ``OP_PREPARE_BOXES``
扩展载荷定尺）。

**类型审问结论（ADR-0010）**：不新建数据/容器/资源类型本体——描述符为 plain dict；``BoxOps``
是无状态接口 mixin；C++ 侧复用既有 ``Buffer``/``CpuCalculationContext``（盒自有格点记录
``BoxLocalGrid`` 的审问见 :mod:`adm.scf.box_local_grid`）。
"""

from __future__ import annotations

from .access import BoxOps
from .geometry import (
    _array_fingerprint,
    _current_positions,
    box_fields,
    grid_declaration_fingerprint,
    positions_fingerprint,
)
from .residency import (
    _boxes_ready,
    allocate_boxes,
    boxes_descriptor,
    require_boxes,
    resident_boxes,
    spherical_grid_descriptor,
)

__all__ = [
    "BoxOps",
    "_array_fingerprint",
    "_boxes_ready",
    "_current_positions",
    "allocate_boxes",
    "box_fields",
    "boxes_descriptor",
    "grid_declaration_fingerprint",
    "positions_fingerprint",
    "require_boxes",
    "resident_boxes",
    "spherical_grid_descriptor",
]
