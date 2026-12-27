"""MCP tool 族：session 管理与分配（13 个）。

**薄包装纪律**（ADR-0042 D2）：每个函数体只做三件事——解析入参（数组/句柄）、调
:class:`adm.session.Session` 的既有方法、把结果包成自描述 metadata（大数组只回句柄）。
物理公式、单位换算、状态判定都在原语里，本层**禁**任何数值运算。

description 由 :func:`adm.mcp._wiring.describe_tool` 在注册时从**目标原语 docstring** 取
（ADR-0042 D5：单一来源），故本文件的函数体不重复物理说明。
"""

from __future__ import annotations

from typing import Any

import numpy as np

from adm.session import Session, _metering

from ._data import ready_mask_of, session_status as status_of
from ._metadata import hint_entries
from ._performance import meter_for
from ._prep_cache import clear_prep_cache
from ._registry import default_registry, list_sessions as registry_sessions, make_handle
from ._values import resolve_array
from ._wiring import backend_of, global_meta, retarget, tool_meta, wired

__all__ = [
    "init_session",
    "list_sessions",
    "session_status",
    "setup",
    "clean",
    "close",
    "allocate_eigensolve",
    "allocate_kb",
    "allocate_rho",
    "allocate_potential",
    "allocate_forces",
    "allocate_stress",
    "allocate_boxes",
]

def _checkpoint(
    tool: str,
    target: object,
    session_id: str,
    *,
    quantity: str,
    values: dict | None = None,
    actions: tuple[str, ...] = (),
    diagnostics: dict | None = None,
) -> dict:
    """生命周期/分配后的回执：**当前可取句柄表** + 就绪位 + 少量标量（不复制场数据）。"""
    session = default_registry().get(session_id)
    block = {"ready_mask": ready_mask_of(session)}
    if diagnostics:
        block.update(diagnostics)
    record = tool_meta(
        tool,
        target,
        session,
        session_id,
        quantity=quantity,
        values=values,
        actions=actions,
        diagnostics=block,
    )
    record["affordances"] = hint_entries(actions)
    return record


@wired
def init_session(
    backend: str = "threads",
    n_threads: int = 1,
    n_ranks: int | None = None,
    rpc_timeout: float | None = None,
    server_binary: str | None = None,
    env: dict[str, str] | None = None,
    meter_server: bool = False,
) -> dict:
    """见 ``adm.session.Session.__init__``。"""
    options: dict[str, Any] = {"n_threads": int(n_threads)}
    if backend != "threads":
        options.update(
            {
                "n_ranks": n_ranks,
                "rpc_timeout": rpc_timeout,
                "server_binary": server_binary,
                "env": env,
                "meter_server": bool(meter_server),
            }
        )
    session_id = default_registry().open(backend, **options)
    record = retarget(status_of(session_id))
    record["provenance"]["tool"] = "init_session"
    record["affordances"] = hint_entries(("setup", "session_status", "inspect_field"))
    return record


@wired
def list_sessions() -> dict:
    """见 ``adm.mcp._registry.list_sessions``。"""
    table = default_registry()
    entries = [
        {"session_id": session_id, "backend": backend_of(table.get(session_id))}
        for session_id in table.session_ids()
    ]
    return global_meta(
        "list_sessions",
        registry_sessions,
        quantity="sessions",
        units="",
        values={"sessions": entries},
        actions=("session_status", "init_session"),
    )


@wired
def session_status(session_id: str, scf_step: int | None = None) -> dict:
    """见 ``adm.mcp._data.session_status``。"""
    return retarget(status_of(session_id, scf_step=scf_step))


@wired
def setup(session_id: str, lattice: Any = None, cutoff: float = 0.0, k_cart: Any = None) -> dict:
    """见 ``adm.session.Session.setup``。"""
    session = default_registry().get(session_id)
    cell = np.asarray(resolve_array(lattice, session_id), dtype=np.float64).reshape(-1)
    points = np.asarray(resolve_array(k_cart, session_id), dtype=np.float64).reshape(-1, 3)
    session.setup(cell, float(cutoff), points)
    return _checkpoint(
        "setup",
        Session.setup,
        session_id,
        quantity="setup_layout",
        values={
            "nk": int(session.nk),
            "ngrid": [int(session.ngrid_x), int(session.ngrid_y), int(session.ngrid_z)],
            "volume_bohr3": float(session.volume),
            "nplane_local": int(session.nplane_local),
            "ng_local_density": int(session.ng_local_density),
        },
        actions=(
            "allocate_eigensolve",
            "allocate_kb",
            "allocate_rho",
            "allocate_potential",
            "allocate_forces",
        ),
    )


@wired
def clean(session_id: str) -> dict:
    """见 ``adm.session.Session.clean``。"""
    session = default_registry().get(session_id)
    # bulk transport 的 export 段指向即将释放的驻留缓冲：先 unlink 再 clean（ADR-0046 D3）。
    from adm import bulk_transport

    bulk_transport.release_session(str(session_id))
    session.clean()
    clear_prep_cache()  # setup 重入 / clean 时清空 prep 缓存（Wave C / C3）
    # clean 之后会话回到「未分配」：计量环清零（容量不变，schema 声明值不变）。
    meter_for(str(session_id)).clear()
    _metering.clear_meter(getattr(session, "_impl", session))
    record = tool_meta(
        "clean",
        Session.clean,
        session,
        session_id,
        quantity="session_lifecycle",
        values={"session_id": str(session_id), "closed": bool(session.closed)},
        actions=("setup", "close", "list_sessions"),
    )
    record["affordances"] = hint_entries(("setup", "close", "list_sessions"))
    return record


@wired
def close(session_id: str) -> dict:
    """见 ``adm.session.Session.close``。"""
    default_registry().close(session_id)
    return global_meta(
        "close",
        Session.close,
        quantity="session_lifecycle",
        units="",
        values={"session_id": str(session_id), "closed": True},
        actions=("list_sessions", "init_session"),
        diagnostics={"registry_size": len(default_registry())},
    )


@wired
def allocate_eigensolve(session_id: str, nband: int, expansion_factor: int) -> dict:
    """见 ``adm.session.Session.allocate_eigensolve``。"""
    session = default_registry().get(session_id)
    session.allocate_eigensolve(int(nband), int(expansion_factor))
    return _checkpoint(
        "allocate_eigensolve",
        Session.allocate_eigensolve,
        session_id,
        quantity="eigensolve_storage",
        values={"nband": int(session.nband), "expansion_factor": int(session.expansion_factor)},
        actions=("init_wfc", "init_gplusk_ekin_kb", "eigensolve", "solve_warm"),
    )


@wired
def allocate_kb(session_id: str, angular_momenta: Any = None, natom: int = 1) -> dict:
    """分配 KB 组（纯内存，无数值）：``kb_rank = natom · Σ_l channel_l·(2l+1)``。

    多物种生产口径：``angular_momenta`` 传**逐原子所属物种的通道 l 表平铺**（按原子升序）且
    ``natom=1``（缺省即 1），秩 = ``Σ_a Σ_l channel_projectors_l(a)·(2l+1)`` =
    ``Σ_κ natom_κ·Σ_l(2l+1)_κ``；单物种传 ``natom>1`` 是 nspecies==1 退化（逐位同秩）。
    若 ``allocate_forces`` 已备料，本次秩须等于物种列偏移总秩，否则抛 ``ValueError``
    （失败提前在 ``allocate_kb``，不静默退化为单块）。语义见
    ``adm.session.Session.allocate_kb``。
    """
    session = default_registry().get(session_id)
    values = np.asarray(resolve_array(angular_momenta, session_id), dtype=np.int32).reshape(-1)
    session.allocate_kb(values, int(natom))
    return _checkpoint(
        "allocate_kb",
        Session.allocate_kb,
        session_id,
        quantity="kb_storage",
        values={"kb_rank": int(session.kb_rank), "natom": int(natom)},
        actions=("init_gplusk_ekin_kb", "eigensolve"),
    )


@wired
def allocate_rho(session_id: str) -> dict:
    """见 ``adm.session.Session.allocate_rho``。"""
    session = default_registry().get(session_id)
    session.allocate_rho()
    return _checkpoint(
        "allocate_rho",
        Session.allocate_rho,
        session_id,
        quantity="rho_storage",
        actions=("grid_to_g", "g_to_grid", "init_rho_from_atomic"),
    )


@wired
def allocate_potential(session_id: str) -> dict:
    """见 ``adm.session.Session.allocate_potential``。"""
    session = default_registry().get(session_id)
    session.allocate_potential()
    return _checkpoint(
        "allocate_potential",
        Session.allocate_potential,
        session_id,
        quantity="potential_storage",
        actions=("calc_vh_vloc_vxc", "potential_grid"),
    )


@wired
def allocate_forces(
    session_id: str,
    natom: int,
    angular_by_species: Any = None,
    radial_sizes: Any = None,
    presence: Any = None,
    species_index: Any = None,
    cutoff_rho_hartree: float = 0.0,
) -> dict:
    """见 ``adm.session.Session.allocate_forces``。"""
    session = default_registry().get(session_id)
    angular = [
        np.asarray(resolve_array(item, session_id), dtype=np.int32).reshape(-1)
        for item in (angular_by_species or [])
    ]
    sizes = [int(value) for value in np.asarray(resolve_array(radial_sizes, session_id)).reshape(-1)]
    flags = np.asarray(resolve_array(presence, session_id), dtype=np.uint8).reshape(-1)
    index = np.asarray(resolve_array(species_index, session_id), dtype=np.int32).reshape(-1)
    session.allocate_forces(int(natom), angular, sizes, flags, index, float(cutoff_rho_hartree))
    return _checkpoint(
        "allocate_forces",
        Session.allocate_forces,
        session_id,
        quantity="forces_storage",
        values={
            "natom": int(session.forces_natom),
            "nspecies": int(session.forces_nspecies),
            "cutoff_rho_hartree": float(session.forces_cutoff_rho_hartree),
        },
        actions=("set_positions_charges", "init_kbproj_vloc_core_tables", "forces"),
    )


@wired
def allocate_stress(session_id: str, alpha: float = 0.0) -> dict:
    """见 ``adm.session.Session.allocate_stress``。

    ``alpha`` 须与 ``calc_vnn`` 的 ``diagnostics.alpha`` 同一值（``kernel_auto`` 时 calc_vnn 已回显
    解析实值）；缺省 ``0.0`` 三轨均报错（不隐式默认，须显式传）。
    """
    session = default_registry().get(session_id)
    session.allocate_stress(float(alpha))
    return _checkpoint(
        "allocate_stress",
        Session.allocate_stress,
        session_id,
        quantity="stress_storage",
        values={"alpha": float(session.stress_alpha), "ready": bool(session.stress_ready)},
        actions=("calc_stress",),
    )


@wired
def allocate_boxes(
    session_id: str,
    rc_by_species: Any = None,
    eta: float = 15.0,
    spherical_radial_order: int | None = None,
    spherical_angular_order: int | None = None,
    box_refine_by_species: Any = None,
    box_margin: float | None = None,
    fractional_geometry: dict | None = None,
) -> dict:
    """见 ``adm.session.Session.allocate_boxes``（可选球格点阶数 + 盒自有格点声明；``fractional_geometry`` 为纯 JSON 数值 dict，缺省 ``None`` 逐字保持原构建）。"""
    session = default_registry().get(session_id)
    radii = np.asarray(resolve_array(rc_by_species, session_id), dtype=np.float64).reshape(-1)
    refine = (
        None
        if box_refine_by_species is None
        else np.asarray(resolve_array(box_refine_by_species, session_id)).reshape(-1)
    )
    session.allocate_boxes(
        radii,
        float(eta),
        spherical_radial_order,
        spherical_angular_order,
        refine,
        None if box_margin is None else float(box_margin),
        fractional_geometry,
    )
    descriptor = dict(session.boxes_descriptor())
    handles = {
        key: make_handle(session_id, field)
        for key, field in descriptor["fields"].items()
    }
    spherical = descriptor.get("spherical_grid")
    if isinstance(spherical, dict):
        handles.update(
            {
                f"spherical_{key}": make_handle(session_id, field)
                for key, field in spherical["fields"].items()
            }
        )
    descriptor["handles"] = handles
    return _checkpoint(
        "allocate_boxes",
        Session.allocate_boxes,
        session_id,
        quantity="box_geometry",
        values=descriptor,
        actions=("inspect_field", "push_field", "edit_operator_expression"),
        diagnostics={
            "box_refine_precision_knob": True,
            "box_refine_note": str(descriptor["box_refine_precision_note"]),
        },
    )


#: ``server._SPEC`` 的登记（与 server.py 的表同形：tool 名 → (实现, 描述来源, 可供性, 组名)）。
#: 独立成表只为让 server.py 的代码行数硬门（ADR-0028 §1）不因新增登记而超限。
SPEC: dict[str, tuple[Any, Any, tuple[str, ...], str]] = {
    "allocate_boxes": (
        allocate_boxes,
        Session.allocate_boxes,
        ("inspect_field", "push_field", "edit_operator_expression"),
        "core",
    ),
}
