"""MCP server 装配：把 85 个 tool 注册到一个 :class:`fastmcp.FastMCP`（ADR-0042 D1/D2）。

产品形态（F-ORCH / ADR-0021）：**agent 一轮一轮亲自编排**，server 只暴露原语。故本文件**没有**
SCF 流程：它只做三件事——建 server、按族注册 tool（描述取目标原语 docstring，单一来源）、跑 stdio。

工具面渐进式披露（ADR-0057）：85 个 tool 分 8 组，注册时打 ``tags={组名}``；建 server 后全局
``disable`` 非 ``core`` 组，故默认只暴露 14 个 core tool + 导航 tool ``select_tool_group``。
agent 调 ``select_tool_group(groups=[...])`` 走 fastmcp per-session ``ctx.enable_components`` 解锁
更多组（自动发 ``ToolListChangedNotification``）。

tool 分八族 + 两个折叠面（见 ``docs/design/mcp-metadata-schema.md`` §7）：

- session 管理与分配：``init_session`` … ``allocate_stress``
- 算符表达式：``edit_operator_expression``（会话状态；ADR-0046 D2，视图折叠进 ``session_status``）
- admmod 持久化：``save_mod`` / ``load_mod`` / ``list_mods``（RSI persist/reload；ADR-0048 D5）
- setup 备料（无会话）：``read_upf`` / ``make_mp_kmesh`` / ``generate_gbas_k`` /
  ``estimate_nbands`` / ``calc_vnn`` / ``calc_symmetry_ops`` / ``calc_ir_kpoints``
- 热点核：``eigensolve`` … ``calc_stress``
- 非热点数值：``calc_occupation`` … ``set_positions_charges`` / ``symmetrize_rho_g`` / ``symmetrize_forces``
  / ``calc_density_residual_energy`` / ``get_davidson_conv_thr``（自适应本征阈值调度，ADR-0083 D8/D9）
- 数据平面：``inspect_field`` / ``push_field``
- 性能理智：``performance_report``（只读计量报告；ADR-0046 D5，wave-9/20d）
- skill / 验证：``run_to_convergence`` / ``validate_forces_fd`` / ``validate_stress_fd``

**不注册**：``run``（冻结 oracle 非产品入口）、``fill_forces_staging``（等价两步已暴露）、
30 视图 / 20 push / 21 标量的逐个 tool（已折叠进 ``inspect_field`` / ``push_field`` /
``session_status``）。

启动依赖：``fastmcp``（pip extra ``mcp``，依赖 ``mcp`` SDK v2 + pydantic）只在这一层 import；
``adm.mcp`` 其余模块保持零依赖，故无该依赖的环境仍可测 tool 逻辑，只是 :func:`build_server` 会
``ImportError``。

启动方式（agent 侧唯一入口，**stdio** transport）::

    PYTHONPATH=python python -m adm.mcp            # 缺省 stdio
    PYTHONPATH=python python -m adm.mcp stdio      # 显式给 transport（位置参数，无 --flag）

客户端的配置就是一条 ``command``（不需要网络端口、不需要 MPI 参数：**client 零 MPI**，mpi 轨由
server 自己拉起计算子进程）。运行时动态库路径按 backend 分三种：

- **GPU 轨**（abk-gpu env）：cupy / cuSOLVER 走 pip 装的 CUDA 轮子，须先导出（07b 卡「环境」节）::

      NV=~/data/micromamba/envs/abk-gpu/lib/python3.12/site-packages/nvidia
      export CUDA_PATH=~/data/cuda12-pyroot
      export LD_LIBRARY_PATH=$NV/cusolver/lib:$NV/cusparse/lib:$NV/curand/lib:$NV/cublas/lib:$CUDA_PATH/lib64

- **MPI 轨**：``libmpi.so`` 等**由拉起侧**（server 进程环境）提供，见 ``docs/env/08-server-build.md`` §2::

      export LD_LIBRARY_PATH=$HOME/data/micromamba/envs/adm-deps/lib:$LD_LIBRARY_PATH
      export OPAL_PREFIX=$HOME/data/micromamba/envs/adm-deps

- **threads 轨**（缺省）：除 ``PYTHONPATH`` 指向本仓库 ``python/`` 外无需额外环境。

其它说明：进程内状态（:class:`adm.mcp._registry.SessionRegistry`、会话槽表、备料槽表）是**单例**，
一个 server 进程服务多个会话；``close`` 释放驻留后进程仍可继续接活。stdout 归协议帧所有，
诊断信息一律走返回值里的 ``diagnostics``（禁 ``print``）。
"""

from __future__ import annotations

import os
from typing import Any

from adm.session import Session
from adm.session import (
    accumulate_rho,
    calc_drho,
    calc_energy,
    calc_occupation,
    calc_stress,
    calc_vh_vloc_vxc,
    calc_vnn,
    check_rho_e_conv,
    estimate_nbands,
    generate_gbas_k,
    init_gplusk_ekin_kb,
    init_kbproj_vloc_core_tables,
    init_pwproj_tables,
    init_rho_from_atomic,
    init_wfc,
    make_mp_kmesh,
    mix_rho,
    read_upf,
    reference_scf,
    set_positions_charges,
    solve_warm,
)
from adm.validation import validate_forces_fd as force_harness
from adm.validation import validate_stress_fd as stress_harness

from . import (
    _data,
    _resources,
    _tools_box, _tools_box_setup, _tools_data,
    _tools_expression,
    _tools_feedback, _tools_generic_ops, _tools_grid, _tools_point_stencil,
    _tools_kernel,
    _tools_mod,
    _tools_navigation,
    _tools_numeric,
    _tools_performance,
    _tools_prep, _tools_profiling,
    _tools_schedule,
    _tools_sequence,
    _tools_session,
    _tools_skill,
    _tools_symmetry,
    _visibility,
)
from ._registry import list_sessions as registry_sessions
from ._wiring import describe_tool

__all__ = ["TOOL_COUNT", "TOOL_NAMES", "build_server", "register", "main", "SERVER_NAME"]

#: BM25 搜索模式（``search=True``）下始终可见的 tool 名（其余 tool 靠 ``search_tools`` 发现）。
_SEARCH_ALWAYS_VISIBLE: tuple[str, ...] = (
    "select_tool_group",
    "select_stage",
    "submit_feedback",
    "search_tools",
    "list_tools_paged",
)


def _env_flag(name: str) -> bool:
    """环境变量布尔开关（``1/true/yes/on`` 为真，缺省假）。"""
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


def _register_session_state(mcp: Any) -> None:
    """注册 fastmcp ``SessionProvider`` + 偏好读写示例 tool（内存态，per-process）。"""
    from fastmcp.server.dependencies import get_session
    from fastmcp.server.sessions import InvalidSession, SessionId, SessionProvider
    from fastmcp.tools import Tool

    mcp.add_provider(SessionProvider())
    globals()["SessionId"] = SessionId

    async def save_preference(session_id: SessionId, key: str, value: str) -> dict:
        """保存 agent 偏好到会话状态（内存态，per-process）。"""
        try:
            session = await get_session(session_id)
        except InvalidSession:
            return {"error": {"code": "invalid_session", "message": f"未知或已结束的会话：{session_id}"}}
        await session.set(key, value)
        return {"status": "saved", "key": key}

    async def load_preference(session_id: SessionId, key: str, default: str = "") -> dict:
        """从会话状态加载 agent 偏好（内存态，per-process）。"""
        try:
            session = await get_session(session_id)
        except InvalidSession:
            return {"error": {"code": "invalid_session", "message": f"未知或已结束的会话：{session_id}"}}
        return {"key": key, "value": await session.get(key, default)}

    for fn in (save_preference, load_preference):
        mcp.add_tool(Tool.from_function(fn))

SERVER_NAME = "adm-scf"

SERVER_INSTRUCTIONS = (
    "周期性 DFT（LDA-PZ / NCPP）SCF 原语服务器：**你是编排者**，一轮一轮自己调原语（agent 即引擎），"
    "每条都是独立 tool，禁跳步。\n"
    "\n"
    "先解锁再干活（渐进式披露）：默认只见 core 组（会话管理与 allocate_*）+ 导航 tool "
    "select_tool_group。\n"
    "select_tool_group(groups=[\"prep\"]) 解锁备料 tool；组名映射：prep=备料，kernel=热点核，"
    "scf=非热点数值，data=数据平面（inspect_field/push_field），validation=验证/性能，"
    "expression=算符表达式，mod=admmod。\n"
    "典型解锁顺序：prep → kernel+scf → data → validation（解锁自动触发 tool 列表变更通知）。\n"
    "\n"
    "SCF 循环模型（自洽 = 定点迭代，不是线性流水线）：密度 ρ → 势（calc_vh_vloc_vxc → "
    "potential_grid）→ 逐 k 本征求解（solve_warm/eigensolve）→ 占据（calc_occupation）→ "
    "新密度（accumulate_rho）→ 判据 drho 与 |ΔF| 双过（calc_drho + check_rho_e_conv）→ "
    "mix_rho 回到势；收敛后 forces / calc_stress。\n"
    "自适应本征阈值：dr2 = calc_density_residual_energy(rho_out, rho_in) → ethr = "
    "get_davidson_conv_thr(ethr_prev, dr2, n_electrons, floor=5e-12) → eigensolve/solve_warm("
    "energy_tolerance=ethr)；ethr_prev 由你自己跨轮携带（复位用 anchor）。\n"
    "密度振荡：调 mix_rho 的 alpha 或 restart=True；占据异常：查 nbands / sigma / kweights。\n"
    "\n"
    "会话外备料（无 session_id）：read_upf/make_mp_kmesh/generate_gbas_k/estimate_nbands/"
    "calc_vnn/calc_symmetry_ops/calc_ir_kpoints → init_session → setup → allocate_* → "
    "init_gplusk_ekin_kb / "
    "init_kbproj_vloc_core_tables / set_positions_charges / init_rho_from_atomic / "
    "init_wfc（每 k）；⟨G|f⟩ 投影另走 init_pwproj_tables → pwproj(ik)（只回句柄+列块元数据，"
    "不回传 P 本体）。\n"
    "\n"
    "单位：长度 Bohr、能量 Hartree、k 与 G Bohr⁻¹、力 Hartree/Bohr、应力 Hartree/Bohr³。\n"
    "大数组只回句柄 ``buf://session/<id>/<field>``（驻留场）或 ``buf://prep/<kind><n>``："
    "把句柄字符串当参数传回即可，别把几万个数搬进 JSON；元素数 ≤4096 内联在 metadata 的 ``data`` 里。\n"
    "要拿大场到自己的 numpy：``inspect_field(transport=\"shm\"|\"socket\")`` 回传输描述符，"
    "写回用 ``push_field`` 对应载荷；都不可用时回 ``error.code``，不静默降级。\n"
    "每条返回值都是自描述 metadata：``physical_description`` / ``format`` / ``units`` / "
    "``context`` / ``diagnostics`` / ``affordances``（下一步该调谁）/ ``handles`` / "
    "``error``（失败时 ``code`` 机器可读）。\n"
    "失败不是异常而是同构 metadata：**报错先读 ``affordances``** 再改参数或补前置；"
    "**重 setup 后所有旧句柄与视图作废，须重取**。\n"
    "\n"
    "admmod（RSI 持久化环）：算符表达式 + 结构表可存成个人 mod 包（``save_mod`` → "
    "``~/.adm/mods/<name>/``，manifest.json + tables/*.npy + code/*.py），跨会话新进程里 "
    "``load_mod`` 重建表达式与表、把 code 引用回给你自己重挂（``list_mods`` 枚举）。"
    "mod 里写什么算符、怎么组织粒度是**你的创作自由**；机制只保证容器可存载 + 契约校验 + "
    "三轨同形，server 永不执行 mod 代码。"
)

#: 工具名 → (实现函数, 描述来源对象, 可供性, 组名)。
#: 描述**只**来自 ``inspect.getdoc(来源对象)`` + 可供性理由（ADR-0042 D5：禁另写一份）。
#: 组名见 :mod:`adm.mcp._visibility`（ADR-0057 渐进式披露：默认只暴露 ``core`` 组）。
_SPEC: dict[str, tuple[Any, Any, tuple[str, ...], str]] = {
    # ---- session 管理与分配（core 组） ----
    "init_session": (
        _tools_session.init_session,
        Session.__init__,
        ("setup", "session_status"),
        "core",
    ),
    "list_sessions": (_tools_session.list_sessions, registry_sessions, ("session_status",), "core"),
    "session_status": (
        _tools_session.session_status,
        _data.session_status,
        ("inspect_field", "edit_operator_expression", "setup"),
        "core",
    ),
    "setup": (
        _tools_session.setup,
        Session.setup,
        ("allocate_eigensolve", "allocate_kb", "allocate_rho", "allocate_potential", "allocate_forces"),
        "core",
    ),
    "clean": (_tools_session.clean, Session.clean, ("setup", "close"), "core"),
    "close": (_tools_session.close, Session.close, ("list_sessions", "init_session"), "core"),
    "allocate_eigensolve": (
        _tools_session.allocate_eigensolve,
        Session.allocate_eigensolve,
        ("init_wfc", "solve_warm"),
        "core",
    ),
    "allocate_kb": (
        _tools_session.allocate_kb,
        Session.allocate_kb,
        ("init_gplusk_ekin_kb",),
        "core",
    ),
    "allocate_rho": (
        _tools_session.allocate_rho,
        Session.allocate_rho,
        ("init_rho_from_atomic",),
        "core",
    ),
    "allocate_potential": (
        _tools_session.allocate_potential,
        Session.allocate_potential,
        ("calc_vh_vloc_vxc", "potential_grid"),
        "core",
    ),
    "allocate_forces": (
        _tools_session.allocate_forces,
        Session.allocate_forces,
        ("set_positions_charges", "init_kbproj_vloc_core_tables", "forces"),
        "core",
    ),
    "allocate_stress": (
        _tools_session.allocate_stress,
        Session.allocate_stress,
        ("calc_stress",),
        "core",
    ),
    # ---- 批量执行（录制-重放 PoC；core 组） ----
    "execute_sequence": (
        _tools_sequence.execute_sequence, _tools_sequence.execute_sequence,
        ("session_status", "inspect_field"), "core",
    ),
    # ---- 算符表达式（会话状态；ADR-0046 D2；expression 组） ----
    "edit_operator_expression": (
        _tools_expression.edit_operator_expression,
        Session.edit_operator_expression,
        ("hpsi", "session_status"),
        "expression",
    ),
    # ---- admmod 持久化（RSI persist/reload；ADR-0048 D5；mod 组） ----
    "save_mod": (
        _tools_mod.save_mod,
        _tools_mod.save_mod,
        ("load_mod", "edit_operator_expression"),
        "mod",
    ),
    "load_mod": (
        _tools_mod.load_mod,
        _tools_mod.load_mod,
        ("edit_operator_expression", "hpsi", "session_status"),
        "mod",
    ),
    "list_mods": (_tools_mod.list_mods, _tools_mod.list_mods, ("load_mod", "save_mod"), "mod"),
    # ---- setup 备料（无会话；prep 组） ----
    "read_upf": (
        _tools_prep.read_upf,
        read_upf,
        ("allocate_kb", "init_kbproj_vloc_core_tables"),
        "prep",
    ),
    "make_mp_kmesh": (
        _tools_prep.make_mp_kmesh,
        make_mp_kmesh,
        ("setup", "generate_gbas_k"),
        "prep",
    ),
    "generate_gbas_k": (
        _tools_prep.generate_gbas_k,
        generate_gbas_k,
        ("estimate_nbands", "setup"),
        "prep",
    ),
    "estimate_nbands": (
        _tools_prep.estimate_nbands,
        estimate_nbands,
        ("allocate_eigensolve",),
        "prep",
    ),
    "calc_vnn": (_tools_prep.calc_vnn, calc_vnn, ("calc_energy",), "prep"),
    # ---- 热点核（kernel 组） ----
    "eigensolve": (
        _tools_kernel.eigensolve,
        Session.eigensolve,
        ("calc_occupation", "inspect_field"),
        "kernel",
    ),
    "hpsi": (
        _tools_kernel.hpsi,
        Session.hpsi,
        ("rayleigh_ritz", "inspect_field", "edit_operator_expression"),
        "kernel",
    ),
    "rayleigh_ritz": (
        _tools_kernel.rayleigh_ritz,
        Session.rayleigh_ritz,
        ("accept_wfc",),
        "kernel",
    ),
    "accept_wfc": (
        _tools_kernel.accept_wfc,
        Session.accept_wfc,
        ("solve_warm", "eigensolve"),
        "kernel",
    ),
    "rho_from_wfc": (
        _tools_kernel.rho_from_wfc,
        Session.rho_from_wfc,
        ("accumulate_rho", "calc_drho"),
        "kernel",
    ),
    "potential_grid": (
        _tools_kernel.potential_grid,
        Session.potential_grid,
        ("solve_warm", "hpsi"),
        "kernel",
    ),
    "grid_to_g": (
        _tools_kernel.grid_to_g,
        Session.grid_to_g,
        ("calc_energy", "inspect_field"),
        "kernel",
    ),
    "g_to_grid": (
        _tools_kernel.g_to_grid,
        Session.g_to_grid,
        ("calc_energy", "inspect_field"),
        "kernel",
    ),
    "forces": (
        _tools_kernel.forces,
        Session.forces,
        ("symmetrize_forces", "calc_stress", "validate_forces_fd"),
        "kernel",
    ),
    "calc_stress": (
        _tools_kernel.calc_stress,
        calc_stress,
        ("validate_stress_fd", "session_status"),
        "kernel",
    ),
    "pwproj": (_tools_kernel.pwproj, Session.pwproj, ("inspect_field", "session_status"), "kernel"),
    # ---- 非热点数值（scf 组） ----
    "calc_occupation": (
        _tools_numeric.calc_occupation,
        calc_occupation,
        ("accumulate_rho", "calc_energy"),
        "scf",
    ),
    "accumulate_rho": (
        _tools_numeric.accumulate_rho,
        accumulate_rho,
        ("calc_drho", "calc_energy", "calc_vh_vloc_vxc"),
        "scf",
    ),
    "calc_energy": (
        _tools_numeric.calc_energy,
        calc_energy,
        ("calc_drho", "check_rho_e_conv"),
        "scf",
    ),
    "calc_drho": (_tools_numeric.calc_drho, calc_drho, ("check_rho_e_conv", "mix_rho"), "scf"),
    "check_rho_e_conv": (
        _tools_numeric.check_rho_e_conv,
        check_rho_e_conv,
        ("mix_rho", "forces", "calc_stress"),
        "scf",
    ),
    "mix_rho": (_tools_numeric.mix_rho, mix_rho, ("calc_vh_vloc_vxc", "push_field"), "scf"),
    "init_wfc": (_tools_numeric.init_wfc, init_wfc, ("solve_warm", "eigensolve"), "scf"),
    "solve_warm": (
        _tools_numeric.solve_warm,
        solve_warm,
        ("calc_occupation", "inspect_field"),
        "scf",
    ),
    "init_rho_from_atomic": (
        _tools_numeric.init_rho_from_atomic,
        init_rho_from_atomic,
        ("calc_vh_vloc_vxc", "inspect_field"),
        "scf",
    ),
    "init_kbproj_vloc_core_tables": (
        _tools_numeric.init_kbproj_vloc_core_tables,
        init_kbproj_vloc_core_tables,
        ("forces", "calc_vh_vloc_vxc"),
        "scf",
    ),
    "init_pwproj_tables": (
        _tools_numeric.init_pwproj_tables,
        init_pwproj_tables,
        ("pwproj", "inspect_field"),
        "scf",
    ),
    "init_gplusk_ekin_kb": (
        _tools_numeric.init_gplusk_ekin_kb,
        init_gplusk_ekin_kb,
        ("init_wfc", "eigensolve"),
        "scf",
    ),
    "calc_vh_vloc_vxc": (
        _tools_numeric.calc_vh_vloc_vxc,
        calc_vh_vloc_vxc,
        ("potential_grid", "calc_energy"),
        "scf",
    ),
    "set_positions_charges": (
        _tools_numeric.set_positions_charges,
        set_positions_charges,
        ("init_kbproj_vloc_core_tables", "inspect_field"),
        "scf",
    ),
    "symmetrize_rho_g": (
        _tools_symmetry.symmetrize_rho_g,
        _tools_symmetry.symmetrize_channels,
        ("calc_symmetry_ops", "push_field", "calc_vh_vloc_vxc", "inspect_field"),
        "scf",
    ),
    # ---- 数据平面（data 组） ----
    "inspect_field": (
        _tools_data.inspect_field,
        _data.inspect_field,
        ("push_field", "session_status"),
        "data",
    ),
    "push_field": (
        _tools_data.push_field,
        _data.push_field,
        ("inspect_field", "calc_drho"),
        "data",
    ),
    # ---- 性能理智（只读计量报告；ADR-0046 D5，wave-9/20d；validation 组） ----
    "performance_report": (
        _tools_performance.performance_report,
        _tools_performance.performance_report,
        ("session_status", "hpsi"),
        "validation",
    ),
    # ---- skill / 验证（validation 组） ----
    "run_to_convergence": (
        _tools_skill.run_to_convergence,
        reference_scf,
        ("calc_stress", "validate_forces_fd"),
        "validation",
    ),
    "validate_forces_fd": (
        _tools_skill.validate_forces_fd,
        force_harness,
        ("validate_stress_fd", "session_status"),
        "validation",
    ),
    "validate_stress_fd": (
        _tools_skill.validate_stress_fd,
        stress_harness,
        ("validate_forces_fd", "session_status"),
        "validation",
    ),
    # ---- Agent 反馈（无组，始终可见；ADR-0057 后续） ----
    "submit_feedback": (
        _tools_feedback.submit_feedback,
        _tools_feedback.submit_feedback,
        ("select_tool_group", "list_tools_paged"),
        "",
    ),
    # ---- 阶段解锁 / 分页导航（无组，始终可见；Wave C / C2, C4） ----
    "select_stage": (
        _tools_navigation.select_stage,
        _tools_navigation.select_stage,
        ("list_tools_paged", "session_status"),
        "",
    ),
    "list_tools_paged": (
        _tools_navigation.list_tools_paged,
        _tools_navigation.list_tools_paged,
        ("select_tool_group", "session_status"),
        "",
    ),
}

#: 通用网格/盒原语、性能时间维观测与对称性备料的登记行由工具模块自持（server.py 代码行数硬门）。
_SPEC.update({**_tools_session.SPEC, **_tools_grid.SPEC, **_tools_box.SPEC, **_tools_profiling.SPEC, **_tools_symmetry.SPEC, **_tools_schedule.SPEC, **_tools_box_setup.SPEC, **_tools_generic_ops.SPEC, **_tools_point_stencil.SPEC})

#: tool 面清单（顺序即注册顺序；测试与文档都用它当"清单一致"的判据）。
TOOL_NAMES: tuple[str, ...] = tuple(_SPEC)

#: tool 数（85 = 82 个分 8 组的原语 tool + submit_feedback + select_stage + list_tools_paged，
#: 后三枚无组、始终可见）。导航 tool ``select_tool_group`` 不在 _SPEC。
TOOL_COUNT = len(TOOL_NAMES)


def tool_description(name: str) -> str:
    """单个 tool 的 description（目标原语 docstring + 可供性；未登记名即 ``KeyError``）。"""
    _fn, target, actions, _group = _SPEC[name]
    return describe_tool(target, actions)


#: 默认全局隐藏的组（ADR-0057：除 ``core`` 外的全部组；``select_tool_group`` 无 tag 不受影响）。
#: 测试要全量 tool 面时把它 monkeypatch 成空集（见 ``tests/python/test_mcp/conftest.py``）。
_HIDDEN_GROUPS: frozenset[str] = frozenset(set(_visibility.GROUPS) - {"core"})


def register(mcp: Any) -> None:
    """把 85 个 tool + 始终可见的导航 tool 挂到 ``mcp``（:class:`fastmcp.FastMCP`）。"""
    from fastmcp import Context
    from fastmcp.tools import Tool

    # Context 类型在注册前注入模块全局名，供 _SPEC 里的导航 tool（select_stage / list_tools_paged）
    # 与 select_tool_group 的 ctx 注解被解析注入。
    _tools_navigation.bind_context(Context)
    for name, (fn, target, actions, group) in _SPEC.items():
        tool = Tool.from_function(
            fn,
            name=name,
            description=describe_tool(target, actions),
            tags={group} if group else set(),
        )
        mcp.add_tool(tool)
    # 导航 tool 始终可见（不在 _SPEC、无 tag、不受组过滤）。
    mcp.add_tool(
        Tool.from_function(
            _tools_navigation.select_tool_group,
            name="select_tool_group",
            description=describe_tool(
                _tools_navigation.select_tool_group, ("select_stage", "list_tools_paged")
            ),
        )
    )
    _resources.register_resources(mcp)


def build_server(
    name: str = SERVER_NAME,
    version: str = "0.1.0",
    *,
    search: bool | None = None,
    session_state: bool | None = None,
    search_max_results: int = 10,
) -> Any:
    """构造并注册好 tool 的 server（**唯一** import ``fastmcp`` 的地方：无该依赖的环境在此报错）。

    ``search`` / ``session_state`` 为 ``None`` 时读环境变量 ``ADM_MCP_SEARCH`` /
    ``ADM_MCP_SESSION_STATE``（默认关，保持既有 tool 面）；显式 ``True`` 启用
    BM25 tool 搜索（``search_tools`` + ``execute_tool``）或 fastmcp ``SessionProvider``
    （``create_session`` / ``end_session`` + 偏好读写示例 tool）。
    """
    from adm import bulk_transport

    # 崩掉的旧 server 留下的 shm 段 / socket 文件：启动时按命名空间扫一次（ADR-0046 D3）。
    bulk_transport.sweep_orphans()

    from fastmcp import FastMCP
    from fastmcp.server.middleware.logging import LoggingMiddleware
    from fastmcp.server.middleware.timing import TimingMiddleware

    from ._middleware import ToolStatsMiddleware
    from ._otel import auto_setup_otel

    auto_setup_otel()  # 按 ADM_OTEL_EXPORTER 配置 OTel（缺 SDK 时静默 no-op）
    if search is None:
        search = _env_flag("ADM_MCP_SEARCH")
    if session_state is None:
        session_state = _env_flag("ADM_MCP_SESSION_STATE")

    mcp = FastMCP(
        name=name,
        version=version,
        instructions=SERVER_INSTRUCTIONS,
        strict_input_validation=True,
    )
    mcp.add_middleware(LoggingMiddleware(include_payloads=False))
    mcp.add_middleware(TimingMiddleware())
    mcp.add_middleware(ToolStatsMiddleware())
    register(mcp)
    if session_state:
        _register_session_state(mcp)
    # 全局隐藏非 core 组（select_tool_group 无 tag，不受影响）；per-session 解锁见导航 tool。
    # 搜索模式不挂全局 disable：BM25 搜索的目录走 visibility 后的可见集，隐藏组会搜不到。
    if _HIDDEN_GROUPS and not search:
        mcp.disable(tags=set(_HIDDEN_GROUPS))
    if search:
        from fastmcp.server.transforms.search import BM25SearchTransform

        mcp.add_transform(
            BM25SearchTransform(
                max_results=search_max_results,
                always_visible=list(_SEARCH_ALWAYS_VISIBLE),
                search_tool_name="search_tools",
                call_tool_name="execute_tool",
            )
        )
    return mcp


def main(transport: str = "stdio") -> None:
    """跑 server（缺省 stdio：MCP 客户端的常规接法）。"""
    from .compose import build_composed_server

    build_composed_server(name=SERVER_NAME).run(transport)
