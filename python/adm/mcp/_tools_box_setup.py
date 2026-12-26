"""MCP tool 族：自洽盒 setup 链薄封装（2 个，``adm.session`` 同名函数透传）。

只做参数解析与 descriptor 筛小，零数值实现、零第二份 ``r_c``/``η`` 状态：
盒几何与缓存表全部消费 ``allocate_boxes`` 已声明的驻留几何。

顺序契约（Γ-only、``use_nlcc=False``；``nspin=1`` 全门，``nspin=2`` 基本门）：
``allocate_boxes`` → ``init_box_cache`` → ``allocate_potential`` 且 ``vloc_g`` 就绪
（``calc_vh_vloc_vxc`` 或 ``push_field``）→ ``init_vloc_lr_g``。
``positions`` 变动后须重跑 ``allocate_boxes`` / ``init_box_cache`` / ``init_vloc_lr_g``。
"""

from __future__ import annotations

from typing import Any

from adm.session import (
    box_cache_descriptor,
    init_box_cache as session_init_box_cache,
    init_vloc_lr_g as session_init_vloc_lr_g,
)

from ._tools_numeric import _species_bag
from ._wiring import session_of, tool_meta, wired

__all__ = ["init_box_cache", "init_vloc_lr_g", "SPEC"]

#: 盒缓存描述符的 JSON 安全小字段（标量元数据/字节账/构建计数；排除全部数组与逐盒列表）。
_CACHE_SCALARS: tuple[str, ...] = (
    "nspecies",
    "nbox",
    "s1_key",
    "s2_key",
    "spline_build_count",
    "table_build_count",
    "grid_declaration_fingerprint",
    "box_geometry_fingerprint",
    "vloc_sr_point_count",
    "stencil_entry_count",
    "cache_bytes",
    "box_points_bytes",
    "box_short_gradient_bytes",
    "beta_y_uniform_gradient_bytes",
    "coupling_cache_bytes",
    "spherical_stencil_entry_count",
    "spherical_cache_bytes",
    "stencil_grid_refine",
    "stencil_grid_npt",
    "stencil_grid_node_aligned",
    "refined_fft_grid_npt",
    "refined_fft_bytes",
)


@wired
def init_box_cache(session_id: str, pseudopotential: Any = None) -> dict:
    """见 ``adm.session.init_box_cache``（前置 ``allocate_boxes``；``r_c``/``η`` 取该步已声明值）。

    顺序：``setup`` → ``allocate_forces`` + ``set_positions_charges`` →
    ``init_pwproj_tables`` → ``allocate_boxes`` → **本工具** → ``calc_vh_vloc_vxc`` →
    ``init_vloc_lr_g``。``positions`` 变动后须重算盒缓存（``s2_key`` 指纹失效）。
    边界：Γ-only、``use_nlcc=False``；``nspin=1`` 全门，``nspin=2`` 基本门。
    """
    session = session_of(session_id)
    species = _species_bag(pseudopotential)
    session_init_box_cache(session, species)
    descriptor = box_cache_descriptor(session)
    values = {key: descriptor[key] for key in _CACHE_SCALARS if key in descriptor}
    return tool_meta(
        "init_box_cache",
        session_init_box_cache,
        session,
        session_id,
        quantity="box_cache",
        units="",
        values=values,
        diagnostics={
            "r_c_eta_owner": "allocate_boxes",
            "cache_hit_semantics": "同 key 不重建，spline_build_count / table_build_count 不增",
        },
        actions=("calc_vh_vloc_vxc", "hpsi", "calc_energy"),
    )


@wired
def init_vloc_lr_g(session_id: str) -> dict:
    """见 ``adm.session.init_vloc_lr_g``（前置 ``allocate_boxes`` → ``init_box_cache`` → ``vloc_g`` 就绪）。

    顺序：``allocate_boxes`` → ``init_box_cache`` → ``allocate_potential`` 且 ``vloc_g`` 就绪
    （``calc_vh_vloc_vxc`` 或 ``push_field``）→ **本工具**。同 key（positions / ``s1_key`` /
    ``vloc_g`` 指纹未变）跳过重算、``build_count`` 不增。边界：``use_nlcc=False``、
    Γ-only；``nspin=1`` 全门，``nspin=2`` 基本门。
    """
    session = session_of(session_id)
    descriptor = session_init_vloc_lr_g(session)
    values = {key: descriptor[key] for key in descriptor if key not in ("layout",)}
    return tool_meta(
        "init_vloc_lr_g",
        session_init_vloc_lr_g,
        session,
        session_id,
        quantity="vloc_lr_g",
        units="Hartree",
        values=values,
        diagnostics={
            "build_count": int(descriptor.get("build_count", 0)),
            "cache_hit_semantics": "同 key 跳过重算，build_count 不增",
        },
        actions=("hpsi", "calc_energy", "forces", "calc_stress"),
    )


#: ``server._SPEC`` 的登记（与 server.py 大表同形：tool 名 → (实现, docstring 来源, 可供性, 组名)）。
#: 组名取 ``scf``，与 ``init_pwproj_tables`` / ``init_kbproj_vloc_core_tables`` 一致（``scf_loop`` 可达）。
SPEC: dict[str, tuple[Any, Any, tuple[str, ...], str]] = {
    "init_box_cache": (
        init_box_cache,
        session_init_box_cache,
        ("calc_vh_vloc_vxc", "hpsi", "calc_energy"),
        "scf",
    ),
    "init_vloc_lr_g": (
        init_vloc_lr_g,
        session_init_vloc_lr_g,
        ("hpsi", "calc_energy", "forces", "calc_stress"),
        "scf",
    ),
}
