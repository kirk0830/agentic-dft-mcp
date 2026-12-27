"""GPU 轨盒缓存表（S1 样条 + S2 七表 + ∇βY）device 建表包（ADR-0078 D3，wave-25/G2）。

按职责拆两子模块（ADR-0028）：:mod:`.slots` device 槽分配/同值短路/字节记账；
:mod:`.build` cupy 建表与失效键裁决。本 ``__init__`` 只重导出原 ``_gpu/box_cache.py`` 公开面。
"""

from .build import (
    ensure_local_radial,
    prepare_box_cache,
    prepare_box_cache_device,
    spherical_table_key,
)
from .slots import (
    POINT_CHUNK,
    STENCIL_ENTRIES,
    allocate_box_splines,
    allocate_box_tables,
    box_cache_bytes,
    box_spherical_slot_matches,
    clear_box_spherical,
    set_box_spherical,
    spherical_box_bytes,
)

__all__ = [
    "POINT_CHUNK",
    "STENCIL_ENTRIES",
    "allocate_box_splines",
    "allocate_box_tables",
    "box_cache_bytes",
    "box_spherical_slot_matches",
    "clear_box_spherical",
    "ensure_local_radial",
    "prepare_box_cache",
    "prepare_box_cache_device",
    "set_box_spherical",
    "spherical_box_bytes",
    "spherical_table_key",
]
