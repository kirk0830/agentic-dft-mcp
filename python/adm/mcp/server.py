"""MCP server 装配：把 54 个 SCF 原语 tool 注册到一个 :class:`MCPServer`（ADR-0042 D1/D2）。

产品形态（F-ORCH / ADR-0021）：**agent 一轮一轮亲自编排**，server 只暴露原语。故本文件**没有**
SCF 流程：它只做三件事——建 server、按族注册 tool（描述取目标原语 docstring，单一来源）、跑 stdio。

tool 分八族 + 两个折叠面（见 ``docs/design/mcp-metadata-schema.md`` §7）：

- session 管理与分配：``init_session`` … ``allocate_stress``
- 算符表达式：``edit_operator_expression``（会话状态；ADR-0046 D2，视图折叠进 ``session_status``）
- admmod 持久化：``save_mod`` / ``load_mod`` / ``list_mods``（RSI persist/reload；ADR-0048 D5）
- setup 备料（无会话）：``read_upf`` / ``make_mp_kmesh`` / ``generate_gbas_k`` /
  ``estimate_nbands`` / ``calc_vnn`` / ``calc_symmetry_ops``
- 热点核：``eigensolve`` … ``calc_stress``
- 非热点数值：``calc_occupation`` … ``set_positions_charges`` / ``symmetrize_rho_g``
- 数据平面：``inspect_field`` / ``push_field``
- 性能理智：``performance_report``（只读计量报告；ADR-0046 D5，wave-9/20d）
- skill / 验证：``run_scf_to_convergence`` / ``validate_forces_fd`` / ``validate_stress_fd``

**不注册**：``run_scf``（冻结 oracle 非产品入口）、``fill_forces_staging``（等价两步已暴露）、
30 视图 / 20 push / 21 标量的逐个 tool（已折叠进 ``inspect_field`` / ``push_field`` /
``session_status``）。

启动依赖：``mcp``（+ 其 pydantic）只在这一层 import；``adm.mcp`` 其余模块保持零依赖，故无 ``mcp``
的环境（如 abk-py）仍可测 tool 逻辑，只是 :func:`build_server` 会 ``ImportError``。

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
from adm.scf.symmetry import calc_symmetry_ops
from adm.validation import validate_forces_fd as force_harness
from adm.validation import validate_stress_fd as stress_harness

from . import (
    _data,
    _tools_data,
    _tools_expression,
    _tools_kernel,
    _tools_mod,
    _tools_numeric,
    _tools_performance,
    _tools_prep,
    _tools_session,
    _tools_skill,
    _tools_symmetry,
)
from ._registry import list_sessions as registry_sessions
from ._wiring import describe_tool

__all__ = ["TOOL_COUNT", "TOOL_NAMES", "build_server", "register", "main", "SERVER_NAME"]

SERVER_NAME = "adm-scf"

SERVER_INSTRUCTIONS = (
    "周期性 DFT（LDA-PZ / NCPP）SCF 原语服务器：**你是编排者**，一轮一轮自己调原语（agent 即引擎）。\n"
    "\n"
    "典型顺序（每条都是独立 tool，禁跳步）：\n"
    "read_upf/make_mp_kmesh/generate_gbas_k/estimate_nbands/calc_vnn（备料，无会话；\n"
    "需要密度对称化时另加 calc_symmetry_ops）→ "
    "init_session → setup → allocate_* → init_gplusk_ekin_kb / init_kbproj_vloc_core_tables / "
    "set_positions_charges / init_rho_from_atomic / init_wfc（每 k）→ ⟨G|f⟩ 投影另走 "
    "init_pwproj_tables → pwproj(ik)（threads 独立原语；MPI 生产 init_pwproj_tables 已由 "
    "init_gplusk_ekin_kb 驻留链消费；只回 buf:// 句柄+列块元数据，不回传 P 本体）→ "
    "每代：calc_vh_vloc_vxc → "
    "potential_grid → 逐 k solve_warm → calc_occupation → accumulate_rho → calc_energy → calc_drho → "
    "check_rho_e_conv → mix_rho（写回驻留用 push_field；对称性路径在 push 前可插 symmetrize_rho_g）"
    "→ 收敛后 forces / calc_stress。\n"
    "\n"
    "单位：长度 Bohr、能量 Hartree、k 与 G Bohr⁻¹、力 Hartree/Bohr、应力 Hartree/Bohr³。\n"
    "大数组只回句柄 ``buf://session/<id>/<field>``（驻留场）或 ``buf://prep/<kind><n>``（备料/会话槽）："
    "把句柄字符串当参数传回即可，不要试图把几万个数的 JSON 搬来搬去；元素数 ≤4096 时会内联在 "
    "metadata 的 ``data`` 里。\n"
    "要把 >4096 元素的场拿到 agent 自己的 numpy：``inspect_field(transport=\"shm\")`` 回 transport "
    "描述符（``adm.bulk_transport.attach_export`` 零拷贝映射），写回用 ``push_field`` 的 "
    "``{\"shm\": 段名}`` 载荷或 ``{\"socket\": true}``（socket 模式回 endpoint+token，agent 连接发送）；"
    "shm 与 socket 都不可用时回 ``error.code``，不会静默降级。\n"
    "每条返回值都是自描述 metadata：``physical_description``（是什么）、``format``（dtype/shape/布局）、"
    "``units``、``context``（会话/后端/视图语义）、``diagnostics``（status 枚举字符串 + 诊断量）、"
    "``affordances``（下一步该调谁）、``handles``、``error``（失败时，``code`` 机器可读）。\n"
    "失败不是异常而是同构 metadata（``error.code``）：先读 ``affordances`` 再改参数或补前置。\n"
    "\n"
    "admmod（RSI 持久化环）：算符表达式 + 结构表可存成个人 mod 包（``save_mod`` → ``~/.adm/mods/<name>/``，"
    "manifest.json + tables/*.npy + code/*.py），跨会话新进程里 ``load_mod`` 重建表达式与表、把 code "
    "引用回给你自己重挂（``list_mods`` 枚举）。mod 里写什么算符、怎么组织粒度是**你的创作自由**；"
    "机制只保证容器可存载 + 契约校验 + 三轨同形，server 永不执行 mod 代码。"
)

#: 工具名 → (实现函数, 描述来源对象, 可供性)。
#: 描述**只**来自 ``inspect.getdoc(来源对象)`` + 可供性理由（ADR-0042 D5：禁另写一份）。
_SPEC: dict[str, tuple[Any, Any, tuple[str, ...]]] = {
    # ---- session 管理与分配 ----
    "init_session": (_tools_session.init_session, Session.__init__, ("setup", "session_status")),
    "list_sessions": (_tools_session.list_sessions, registry_sessions, ("session_status",)),
    "session_status": (
        _tools_session.session_status,
        _data.session_status,
        ("inspect_field", "edit_operator_expression", "setup"),
    ),
    "setup": (
        _tools_session.setup,
        Session.setup,
        ("allocate_eigensolve", "allocate_kb", "allocate_rho", "allocate_potential", "allocate_forces"),
    ),
    "clean": (_tools_session.clean, Session.clean, ("setup", "close")),
    "close": (_tools_session.close, Session.close, ("list_sessions", "init_session")),
    "allocate_eigensolve": (
        _tools_session.allocate_eigensolve,
        Session.allocate_eigensolve,
        ("init_wfc", "solve_warm"),
    ),
    "allocate_kb": (_tools_session.allocate_kb, Session.allocate_kb, ("init_gplusk_ekin_kb",)),
    "allocate_rho": (_tools_session.allocate_rho, Session.allocate_rho, ("init_rho_from_atomic",)),
    "allocate_potential": (
        _tools_session.allocate_potential,
        Session.allocate_potential,
        ("calc_vh_vloc_vxc", "potential_grid"),
    ),
    "allocate_forces": (
        _tools_session.allocate_forces,
        Session.allocate_forces,
        ("set_positions_charges", "init_kbproj_vloc_core_tables", "forces"),
    ),
    "allocate_stress": (_tools_session.allocate_stress, Session.allocate_stress, ("calc_stress",)),
    # ---- 算符表达式（会话状态；ADR-0046 D2） ----
    "edit_operator_expression": (
        _tools_expression.edit_operator_expression,
        Session.edit_operator_expression,
        ("hpsi", "session_status"),
    ),
    # ---- admmod 持久化（RSI persist/reload；ADR-0048 D5） ----
    "save_mod": (
        _tools_mod.save_mod,
        _tools_mod.save_mod,
        ("load_mod", "edit_operator_expression"),
    ),
    "load_mod": (
        _tools_mod.load_mod,
        _tools_mod.load_mod,
        ("edit_operator_expression", "hpsi", "session_status"),
    ),
    "list_mods": (_tools_mod.list_mods, _tools_mod.list_mods, ("load_mod", "save_mod")),
    # ---- setup 备料（无会话） ----
    "read_upf": (_tools_prep.read_upf, read_upf, ("allocate_kb", "init_kbproj_vloc_core_tables")),
    "make_mp_kmesh": (_tools_prep.make_mp_kmesh, make_mp_kmesh, ("setup", "generate_gbas_k")),
    "generate_gbas_k": (_tools_prep.generate_gbas_k, generate_gbas_k, ("estimate_nbands", "setup")),
    "estimate_nbands": (_tools_prep.estimate_nbands, estimate_nbands, ("allocate_eigensolve",)),
    "calc_vnn": (_tools_prep.calc_vnn, calc_vnn, ("calc_energy",)),
    "calc_symmetry_ops": (
        _tools_symmetry.calc_symmetry_ops,
        calc_symmetry_ops,
        ("symmetrize_rho_g",),
    ),
    # ---- 热点核 ----
    "eigensolve": (_tools_kernel.eigensolve, Session.eigensolve, ("calc_occupation", "inspect_field")),
    "hpsi": (
        _tools_kernel.hpsi,
        Session.hpsi,
        ("rayleigh_ritz", "inspect_field", "edit_operator_expression"),
    ),
    "rayleigh_ritz": (_tools_kernel.rayleigh_ritz, Session.rayleigh_ritz, ("accept_wfc",)),
    "accept_wfc": (_tools_kernel.accept_wfc, Session.accept_wfc, ("solve_warm", "eigensolve")),
    "rho_from_wfc": (_tools_kernel.rho_from_wfc, Session.rho_from_wfc, ("accumulate_rho", "calc_drho")),
    "potential_grid": (_tools_kernel.potential_grid, Session.potential_grid, ("solve_warm", "hpsi")),
    "grid_to_g": (_tools_kernel.grid_to_g, Session.grid_to_g, ("calc_energy", "inspect_field")),
    "g_to_grid": (_tools_kernel.g_to_grid, Session.g_to_grid, ("calc_energy", "inspect_field")),
    "forces": (_tools_kernel.forces, Session.forces, ("calc_stress", "validate_forces_fd")),
    "calc_stress": (_tools_kernel.calc_stress, calc_stress, ("validate_stress_fd", "session_status")),
    "pwproj": (_tools_kernel.pwproj, Session.pwproj, ("inspect_field", "session_status")),
    # ---- 非热点数值 ----
    "calc_occupation": (
        _tools_numeric.calc_occupation,
        calc_occupation,
        ("accumulate_rho", "calc_energy"),
    ),
    "accumulate_rho": (
        _tools_numeric.accumulate_rho,
        accumulate_rho,
        ("calc_drho", "calc_energy", "calc_vh_vloc_vxc"),
    ),
    "calc_energy": (_tools_numeric.calc_energy, calc_energy, ("calc_drho", "check_rho_e_conv")),
    "calc_drho": (_tools_numeric.calc_drho, calc_drho, ("check_rho_e_conv", "mix_rho")),
    "check_rho_e_conv": (
        _tools_numeric.check_rho_e_conv,
        check_rho_e_conv,
        ("mix_rho", "forces", "calc_stress"),
    ),
    "mix_rho": (_tools_numeric.mix_rho, mix_rho, ("calc_vh_vloc_vxc", "push_field")),
    "init_wfc": (_tools_numeric.init_wfc, init_wfc, ("solve_warm", "eigensolve")),
    "solve_warm": (_tools_numeric.solve_warm, solve_warm, ("calc_occupation", "inspect_field")),
    "init_rho_from_atomic": (
        _tools_numeric.init_rho_from_atomic,
        init_rho_from_atomic,
        ("calc_vh_vloc_vxc", "inspect_field"),
    ),
    "init_kbproj_vloc_core_tables": (
        _tools_numeric.init_kbproj_vloc_core_tables,
        init_kbproj_vloc_core_tables,
        ("forces", "calc_vh_vloc_vxc"),
    ),
    "init_pwproj_tables": (
        _tools_numeric.init_pwproj_tables,
        init_pwproj_tables,
        ("pwproj", "inspect_field"),
    ),
    "init_gplusk_ekin_kb": (
        _tools_numeric.init_gplusk_ekin_kb,
        init_gplusk_ekin_kb,
        ("init_wfc", "eigensolve"),
    ),
    "calc_vh_vloc_vxc": (
        _tools_numeric.calc_vh_vloc_vxc,
        calc_vh_vloc_vxc,
        ("potential_grid", "calc_energy"),
    ),
    "set_positions_charges": (
        _tools_numeric.set_positions_charges,
        set_positions_charges,
        ("init_kbproj_vloc_core_tables", "inspect_field"),
    ),
    "symmetrize_rho_g": (
        _tools_symmetry.symmetrize_rho_g,
        _tools_symmetry.symmetrize_channels,
        ("push_field", "calc_vh_vloc_vxc", "inspect_field"),
    ),
    # ---- 数据平面 ----
    "inspect_field": (_tools_data.inspect_field, _data.inspect_field, ("push_field", "session_status")),
    "push_field": (_tools_data.push_field, _data.push_field, ("inspect_field", "calc_drho")),
    # ---- 性能理智（只读计量报告；ADR-0046 D5，wave-9/20d） ----
    "performance_report": (
        _tools_performance.performance_report,
        _tools_performance.performance_report,
        ("session_status", "hpsi"),
    ),
    # ---- skill / 验证 ----
    "run_scf_to_convergence": (
        _tools_skill.run_scf_to_convergence,
        reference_scf,
        ("calc_stress", "validate_forces_fd"),
    ),
    "validate_forces_fd": (
        _tools_skill.validate_forces_fd,
        force_harness,
        ("validate_stress_fd", "session_status"),
    ),
    "validate_stress_fd": (
        _tools_skill.validate_stress_fd,
        stress_harness,
        ("validate_forces_fd", "session_status"),
    ),
}

#: tool 面清单（顺序即注册顺序；测试与文档都用它当"清单一致"的判据）。
TOOL_NAMES: tuple[str, ...] = tuple(_SPEC)

#: tool 数（54 = 12 session + 1 算符表达式 + 3 admmod 持久化 + 6 备料 + 11 热点核
#: + 15 非热点 + 2 数据平面 + 1 性能理智 + 3 skill/验证；wave-14/25c-2 加 pwproj 两枚）。
TOOL_COUNT = len(TOOL_NAMES)


def tool_description(name: str) -> str:
    """单个 tool 的 description（目标原语 docstring + 可供性；未登记名即 ``KeyError``）。"""
    _fn, target, actions = _SPEC[name]
    return describe_tool(target, actions)


def register(mcp: Any) -> None:
    """把 54 个 tool 逐个挂到 ``mcp``（:class:`mcp.server.mcpserver.MCPServer`）。"""
    for name, (fn, _target, actions) in _SPEC.items():
        mcp.add_tool(fn, name=name, description=describe_tool(_SPEC[name][1], actions))


def build_server(name: str = SERVER_NAME, version: str = "0.1.0") -> Any:
    """构造并注册好 tool 的 server（**唯一** import ``mcp`` 的地方：无该依赖的环境在此报错）。"""
    from adm import bulk_transport

    # 崩掉的旧 server 留下的 shm 段 / socket 文件：启动时按命名空间扫一次（ADR-0046 D3）。
    bulk_transport.sweep_orphans()

    from mcp.server.mcpserver import MCPServer

    mcp = MCPServer(name=name, version=version, instructions=SERVER_INSTRUCTIONS)
    register(mcp)
    return mcp


def main(transport: str = "stdio") -> None:
    """跑 server（缺省 stdio：MCP 客户端的常规接法）。"""
    build_server().run(transport)
