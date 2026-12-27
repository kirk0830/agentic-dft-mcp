"""小盒几何驻留原语 ``allocate_boxes``：盒几何统一 owner（ADR-0062 K3 / ADR-0056 §9）。

**包化拆分（ADR-0028 §2；导入路径 ``adm.session._boxes`` 不变）**：

- :mod:`adm.session._boxes.geometry` —— 盒几何构建（盒自有格点五表，见 ADR-0064 D2/D6.3）
  + positions / 格点声明指纹（纯函数）；
- :mod:`adm.session._boxes.residency` —— 驻留下推/守卫/读写（``allocate_boxes`` /
  ``require_boxes`` / ``boxes_descriptor`` / ``resident_boxes``）；
- :mod:`adm.session._boxes.access` —— ``BoxOps`` 无状态 1:1 委托 mixin（公开入口是 facade）。

**一句话**：setup 期在 Python 构造盒几何，把大数组**一次性下推**各轨驻留槽（threads
``CpuCalculationContext`` Buffer 槽 / mpi server ``OP_PREPARE_BOXES`` + ``FIELD_BOX_*`` /
gpu declare-unsupported），Python / 表达式侧只留**描述符**（plain dict）；agent 经既有
``inspect_field`` / ``push_field`` 显式读写盒数组（不新造数据面）。

**盒自有格点五场**（ADR-0064 D2/D6.5）：``box_grid_origin`` / ``box_grid_spacing`` /
``box_grid_shape`` / ``box_grid_weights`` / ``box_grid_mask``（+ ``box_grid_offsets`` 随
``OP_PREPARE_BOXES`` 载荷定尺）。
〔wave-22/B5-del：旧全局子集几何四场（全局展平下标 / 均匀求积权重 / 周期镜像偏移 / 盒格点
mask 采样）与旧盒格点前缀和语义已在取代卡中退役删去。〕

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
    box_geometry_version_of,
    bump_box_geometry_version,
    bump_declaration_version,
    bump_positions_version,
    bump_sphere_version,
    declaration_version_of,
    grid_declaration_fingerprint,
    positions_fingerprint,
    positions_version_of,
    reset_box_versions,
    reset_positions_version,
    sphere_version_of,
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
    "box_geometry_version_of",
    "boxes_descriptor",
    "bump_box_geometry_version",
    "bump_declaration_version",
    "bump_positions_version",
    "bump_sphere_version",
    "declaration_version_of",
    "grid_declaration_fingerprint",
    "positions_fingerprint",
    "positions_version_of",
    "require_boxes",
    "reset_box_versions",
    "reset_positions_version",
    "resident_boxes",
    "sphere_version_of",
    "spherical_grid_descriptor",
]
