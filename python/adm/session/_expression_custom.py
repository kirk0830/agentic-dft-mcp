"""自定义项（agent 自写算符）的契约声明与两轮 act 状态（ADR-0046 D1/D4；wave-9/20c）。

**代码不上交**：server 只持自定义项的**名字 + 契约声明**（``inputs`` = 所需驻留场名列表 + ``psi``，
``output`` = shape 规则 / dtype / units / layout），agent 的 apply 代码永远留在自己进程
（harness 层）。act 因此是**两轮协议**（F-ORCH：agent 即引擎，多轮天然）：

1. **phase 1**（``hpsi`` 无 ``custom_contribution``）：内置项走 20b numpy 参考组合；每个自定义项
   的操作数按契约经 bulk transport 导出（描述符回传，MCP 层做）；本模块记下 pending
   （:func:`start_pending`）——同一时刻至多一个，新 phase 1 **取代**旧的（``superseded``）。
2. **phase 2**（``hpsi(custom_contribution={项名: 句柄/内联})``）：:func:`require_pending` 查
   pending 有效（ik 相同、表达式未被编辑），:func:`validate_contributions` 逐项校验 shape/dtype，
   :func:`accumulate` 按**表达式项序左结合**把贡献加到内置参考组合结果上。

**错误同构**：注册边界（契约缺项/操作数未知/与 ``hpsi`` 输出不兼容）与 act 边界（错 shape /
错 dtype / 缺项 / 未声明项名 / 无 pending）一律 :class:`ContractViolation`
（``code="contract_violation"``）；MCP 层翻成同构 error metadata，pending 保留可重交。

本模块只放**声明与校验**（纯 numpy，不触驻留资源、不 import ``adm.mcp``）；act 的数值路径在
:mod:`adm.session._expression` 的 ``ExpressionOps._expression_act``。

**声明式结构快路径**（wave-9/20d，ADR-0046 D5）：自定义项契约可扩 ``structure`` 声明，首期一种
``g_diagonal``（G 空间对角乘 ``贡献 = table(G)·ψ``，``table`` 经句柄/内联给出、驻留会话槽）。
结构声明是**数据不是代码**（agent 不上交任何可执行内容）⇒ server 侧直接执行，含结构项的表达式
act **单轮完成**（无 awaiting、无 client 往返）；取代价是该项没有 client 侧执行环的传输/两轮开销。
其余结构类（实空间局域 / 可分离 rank-k / 径向表）不在本期，见 ``.qoder/docs/design/future-plans.md``。
"""

from __future__ import annotations

from collections.abc import Mapping
from time import perf_counter
from typing import TYPE_CHECKING

import numpy as np

from . import _metering
from ._kb_blocks import kb_c_block_layout

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

__all__ = [
    "APPLIED",
    "AWAITING",
    "CONTRACT_VIOLATION",
    "CUSTOM_ACT",
    "CUSTOM_KIND",
    "CUSTOM_OPERANDS",
    "CUSTOM_OUTPUT_DTYPE",
    "CUSTOM_OUTPUT_SHAPE",
    "FLOAT_ORDER_NOTE",
    "GROUP_OF_OPERAND",
    "OPERAND_EXPORT_NOTE",
    "STRUCTURED",
    "STRUCTURED_ACT",
    "STRUCTURES",
    "ContractViolation",
    "accumulate",
    "check_contribution",
    "operand_value",
    "parse_custom_contract",
    "pending_view",
    "require_pending",
    "signature_of",
    "start_pending",
    "structured_contribution",
    "validate_contributions",
]

#: 契约违约的机器可读 code（MCP 错误 metadata 同构返回；pending 保留可重交）。
CONTRACT_VIOLATION = "contract_violation"
#: 自定义项 kind 名（表达式词汇里唯一的非内置 kind）。
CUSTOM_KIND = "custom"
#: 贡献必须与 ``hpsi`` 输出同布局才能累加：``(nband, ng_w(ik))``。
CUSTOM_OUTPUT_SHAPE: tuple[str, ...] = ("nband", "ng_w(ik)")
#: 贡献 dtype（不静默转换：错 dtype 即契约违约）。
CUSTOM_OUTPUT_DTYPE = "complex128"
#: 自定义项在 act 里的动作标签（项契约记录的 ``act`` 字段）。
CUSTOM_ACT = "agent_client_contribution"
#: 结构声明项在 act 里的动作标签（server 侧直接执行：声明是数据，不是代码）。
STRUCTURED_ACT = "server_side_structure_multiply"
#: 首期结构类（``g_diagonal``：G 空间对角乘 ``table(G)·ψ``）。其余结构类在 backlog，未实现即报错。
STRUCTURES: dict[str, dict[str, object]] = {
    "g_diagonal": {
        "quantity": "diagonal_structure_operator",
        "act": STRUCTURED_ACT,
        "operands": ["psi"],
        "description": (
            "G 空间对角结构：贡献 = table(G)·ψ（table 经句柄/内联声明、驻留会话槽；"
            "server 侧单轮执行，无 client 往返；GPU 轨在 device 上对角乘）"
        ),
    },
}
#: 两轮协议的状态标签（进 metadata ``status``；与 ``_generated`` 文档同一词）。
AWAITING = "awaiting_custom_contribution"
APPLIED = "custom_contribution_applied"
#: 结构快路径的状态标签（server 侧单轮执行，无 awaiting；与两轮协议状态并列可读）。
STRUCTURED = "structured_fast_path"

#: 浮点口径（写进 phase 2 metadata：agent 要逐位就得回默认表达式）。
FLOAT_ORDER_NOTE = (
    "内置项 = 20b numpy 参考组合（势项按项序左结合后单次 FFT 往返，组内按首次出现序累加）；"
    "再按表达式项序逐个 += 自定义项贡献（左结合）。与默认 fast-path 数值不等（多 FFT 往返），"
    "自身对照容差 1e-12；要逐位请 op='reset' 回默认表达式"
)

#: phase 1 的操作数取用口径（写进 metadata：段在 /dev/shm 或 socket，agent attach 后只读）。
OPERAND_EXPORT_NOTE = (
    "操作数是**本次 act 之前的驻留值副本**（bulk transport 段，零盘）：用 adm.bulk_transport."
    "attach_export(descriptor['name'], descriptor['shape'], descriptor['dtype']) 取 numpy view，"
    "用完 detach；同一 (session, 操作数) 重复 phase 1 会原地覆盖旧段。逐物种块操作数（kb_c_block）"
    "描述符另带 block_offsets（块列偏移前缀和，长 nblocks+1）：导出数组 = 各块行主序串接，块 κ "
    "起点 Σ_{j<κ} rank_j²、段长 rank_κ²。贡献交付用 hpsi(custom_contribution={项名: 句柄或内联/shm 载荷})"
)

#: 自定义项可声明的操作数（**唯一来源**：注册边界校验 + phase 1 导出 + 契约文档都用它）。
#: ``kpoint=True`` 的操作数按 ``ik`` 取（``accessor(ik)``）；``species=True`` 的操作数按物种取
#: 逐物种块（导出为各块行主序串接的扁平数组，描述符带 ``block_offsets``）；否则取全局槽。
CUSTOM_OPERANDS: dict[str, dict[str, object]] = {
    "psi": {
        "dtype": "complex128",
        "shape": ["nband", "ng_w(ik)"],
        "kpoint": True,
        "units": "dimensionless",
        "description": "当前 ψ 系数（Σ_G|ψ|²=1 的球内系数，与 hpsi 输出同行序）",
    },
    "kinetic": {
        "dtype": "float64",
        "shape": ["ng_w(ik)"],
        "kpoint": True,
        "units": "Hartree",
        "description": "动能对角 |G+k|²/2（agent 可写 α·动能等对角修正）",
    },
    "g_shifted": {
        "dtype": "float64",
        "shape": ["ng_w(ik)", 3],
        "kpoint": True,
        "units": "Bohr^-1",
        "description": "球内波矢 G+k（各向异性修正 / k 依赖算符的输入）",
    },
    "kb_p": {
        "dtype": "complex128",
        "shape": ["ng_w(ik)", "kb_rank"],
        "kpoint": True,
        "units": "dimensionless",
        "description": "KB 投影子矩阵 P（非局域算符类自定义项的操作数）",
    },
    "kb_c_block": {
        "dtype": "float64", "shape": ["sum_kappa_rank_kappa_sq"], "kpoint": False,
        "species": True, "units": "Hartree", "description": (
            "KB 耦合逐物种块 D_κ（25f-4 块契约；与 kb_p 配对分块施加）：导出数组 = 各块行主序串接"
            "（块 κ 段长 rank_κ²、起点 Σ_{j<κ} rank_j²），描述符 block_offsets = 块列偏移前缀和"
            "（长 nblocks+1，首 0 末 kb_rank，块宽 rank_κ = offsets[κ+1]−offsets[κ]）"
        ),
    },
    "vloc_g": {
        "dtype": "complex128",
        "shape": ["npt"],
        "kpoint": False,
        "units": "Hartree",
        "description": "局域赝势 V_loc(G)（density 倒空间行序）",
    },
    "vh_g": {
        "dtype": "complex128",
        "shape": ["npt"],
        "kpoint": False,
        "units": "Hartree",
        "description": "Hartree 势 V_H(G)（density 倒空间行序）",
    },
    "vxc_grid": {
        "dtype": "float64",
        "shape": ["npt"],
        "kpoint": False,
        "units": "Hartree",
        "description": "XC 势 v_xc(r)（density 实空间行序）",
    },
    "rho_g": {
        "dtype": "complex128",
        "shape": ["npt"],
        "kpoint": False,
        "units": "Bohr^-3",
        "description": "价密度 ρ(G)（density 倒空间行序；密度泛函类自定义项的操作数）",
    },
    "rho_grid": {
        "dtype": "float64",
        "shape": ["npt"],
        "kpoint": False,
        "units": "Bohr^-3",
        "description": "价密度 ρ(r)（density 实空间行序）",
    },
}

#: 操作数 → 所属 allocate 组（act 前守卫：缺组时点名先调哪个 ``allocate_*``）。
GROUP_OF_OPERAND: dict[str, str] = {
    "psi": "eigensolve",
    "kinetic": "kb",
    "g_shifted": "kb",
    "kb_p": "kb",
    "kb_c_block": "kb",
    "vloc_g": "potential",
    "vh_g": "potential",
    "vxc_grid": "potential",
    "rho_g": "setup",
    "rho_grid": "setup",
}


class ContractViolation(ValueError):
    """自定义项契约违约（注册边界 / act 边界）：``code`` 进 MCP 错误 metadata（同构）。"""

    code = CONTRACT_VIOLATION


# --------------------------------------------------------------------------------------
# 注册边界：contract 声明 → 项契约记录（五要素 + 操作数 + act）
# --------------------------------------------------------------------------------------


def parse_custom_contract(
    name: str,
    contract: object,
    table: object = None,
) -> dict[str, object]:
    """``kind="custom"`` 的契约声明 → 项契约记录（五要素 metadata，MCP/type-register 同源）。

    契约（缺任何一项即 :class:`ContractViolation`）：

    - ``inputs``：非空场名列表（``CUSTOM_OPERANDS`` 的键；``psi`` 亦在其中），决定 phase 1
      导出哪些操作数（最小必要，显存/带宽预算意识）；声明 ``structure`` 时只有 ``psi``
      （结构项 server 侧执行，不导出操作数）；
    - ``output``：``shape``（必须 = ``["nband", "ng_w(ik)"]``，否则累加不进 ``Hψ``）、``dtype``
      （必须 ``complex128``）、``units``（非空声明）、``layout``（非空声明）；
    - 可选 ``physical_description`` / ``quantity`` / ``symbol``（缺省从项名生成）；
    - 可选 ``structure``：首期只有 ``"g_diagonal"``（需 ``table`` = 对角值数组，由 MCP 层解析
      句柄/内联后传入 ``table``，``table_handle`` 是它的 ``buf://`` 引用）。

    声明 ``structure`` 的项是**结构快路径**：server 侧单轮执行，不进两轮 client 环
    （:func:`signature_of` 也把结构/表指纹算进去，编辑即让旧 pending 失效）。
    """
    key = str(name).strip()
    if not isinstance(contract, Mapping):
        raise ContractViolation(
            f"kind='custom' 的项 {key!r} 需要 contract= 声明（inputs / output；wave-9/20c 契约）："
            "用 edit_operator_expression(op='add', name=..., kind='custom', contract={...})。"
            "server 只持名字与契约，agent 的 apply 代码留在自己进程"
        )
    structure = str(contract.get("structure") or "").strip()
    if structure:
        return _structured_record(key, contract, structure, table)
    inputs = _parse_inputs(key, contract.get("inputs"))
    output = _parse_output(key, contract.get("output"))
    description = str(contract.get("physical_description") or "").strip() or (
        f"自定义算符项 {key!r}：agent 自写在 client 进程求值的叶子（server 只持名字与契约；"
        "act 是两轮协议——操作数经 bulk transport 导出、贡献经 hpsi 提交）"
    )
    return {
        "quantity": str(contract.get("quantity") or "custom_operator"),
        "symbol": str(contract.get("symbol") or key),
        "physical_description": description,
        "units": output["units"],
        "format": {
            "dtype": output["dtype"],
            "shape": list(output["shape"]),
            "layout": output["layout"],
            "units": output["units"],
        },
        "operands": list(inputs),
        "act": CUSTOM_ACT,
        "structure": "",
        "contract": {"inputs": list(inputs), "output": dict(output)},
    }


def _structured_record(
    name: str,
    contract: Mapping[str, object],
    structure: str,
    table: object,
) -> dict[str, object]:
    """``structure`` 声明 → 结构项记录（首期 ``g_diagonal``；表驻留会话槽，只存指纹不存数组）。"""
    spec = STRUCTURES.get(structure)
    if spec is None:
        raise ContractViolation(
            f"自定义项 {name!r} 声明了未实现的 structure={structure!r}：本期只有 "
            f"{', '.join(STRUCTURES)}（g_diagonal = G 空间对角乘）；实空间局域 / 可分离 rank-k / "
            "径向表结构在 backlog（机制同构扩展）。不要传结构声明，去掉 structure 走两轮 client 环"
        )
    declared = contract.get("inputs")
    inputs = tuple(str(item) for item in declared) if isinstance(declared, (list, tuple)) else ()
    if inputs and list(inputs) != ["psi"]:
        raise ContractViolation(
            f"结构项 {name!r} 只接受 inputs=['psi']（结构声明 server 侧执行，不导出操作数）；"
            f"收到 {list(inputs)}"
        )
    output = _parse_output(name, contract.get("output"))
    table_record = _parse_table(name, table, str(contract.get("table") or ""))
    description = str(contract.get("physical_description") or "").strip() or (
        f"结构快路径项 {name!r}（structure='g_diagonal'）：贡献 = table(G)·ψ，"
        "server 侧单轮执行（声明是数据不是代码：无 awaiting、无 client 往返）"
    )
    return {
        "quantity": str(contract.get("quantity") or str(spec["quantity"])),
        "symbol": str(contract.get("symbol") or name),
        "physical_description": description,
        "units": output["units"],
        "format": {
            "dtype": output["dtype"],
            "shape": list(output["shape"]),
            "layout": output["layout"],
            "units": output["units"],
        },
        "operands": list(spec["operands"]),
        "act": str(spec["act"]),
        "structure": structure,
        "contract": {
            "inputs": ["psi"],
            "output": dict(output),
            "structure": structure,
            "table": table_record,
        },
    }


def _parse_table(name: str, table: object, table_handle: str) -> dict[str, object]:
    """``g_diagonal`` 的对角表：一维数值数组（float64/complex128），按 ``ng_w(ik)`` 校验在 act 边界。"""
    if table is None:
        raise ContractViolation(
            f"结构项 {name!r} 需要 table（table(G) 对角值，按 k 一维、长度 = ng_w(ik)）："
            "经会话槽句柄或内联数值给出；MCP 层会把表存进会话槽并回 buf:// 句柄"
        )
    values = np.asarray(table)
    if values.ndim != 1 or int(values.size) < 1:
        raise ContractViolation(
            f"结构项 {name!r} 的 table 必须是一维非空数组（table(G) 长度 = ng_w(ik)），"
            f"收到 shape={tuple(values.shape)}（二维表 = 多个 k 各一行不支持：每个 k 各声明一项）"
        )
    if values.dtype.kind not in "fc":
        raise ContractViolation(
            f"结构项 {name!r} 的 table dtype={values.dtype.name!r} 不是数值类型："
            "用 float64（对角算符）或 complex128"
        )
    return {
        "handle": str(table_handle),
        "shape": [int(size) for size in values.shape],
        "dtype": np.dtype(values.dtype).name,
    }


def _parse_inputs(name: str, declared: object) -> tuple[str, ...]:
    """``inputs``：非空、无重复、全部是已登记操作数（未知名字即报错并列出可用项）。"""
    if isinstance(declared, str):
        declared = [declared]
    if not isinstance(declared, (list, tuple)) or not declared:
        raise ContractViolation(
            f"自定义项 {name!r} 的 contract 缺 inputs（非空场名列表，含 psi 若需要）："
            f"可用 {', '.join(sorted(CUSTOM_OPERANDS))}"
        )
    names: list[str] = []
    for raw in declared:
        operand = str(raw).strip()
        if operand not in CUSTOM_OPERANDS:
            raise ContractViolation(
                f"自定义项 {name!r} 声明了未知操作数 {operand!r}："
                f"可用 {', '.join(sorted(CUSTOM_OPERANDS))}（phase 1 只导出契约里声明的场）"
            )
        if operand in names:
            raise ContractViolation(f"自定义项 {name!r} 重复声明操作数 {operand!r}")
        names.append(operand)
    return tuple(names)


def _parse_output(name: str, declared: object) -> dict[str, object]:
    """``output``：shape/dtype/units/layout 四项必须声明，且 shape/dtype 与 ``Hψ`` 兼容。"""
    if not isinstance(declared, Mapping):
        raise ContractViolation(
            f"自定义项 {name!r} 的 contract 缺 output（shape / dtype / units / layout 四项声明）"
        )
    missing = [key for key in ("shape", "dtype", "units", "layout") if key not in declared]
    if missing:
        raise ContractViolation(
            f"自定义项 {name!r} 的 output 缺声明 {missing}：贡献要累加进 Hψ，必须声明"
            f" shape={list(CUSTOM_OUTPUT_SHAPE)} / dtype={CUSTOM_OUTPUT_DTYPE} / units / layout"
        )
    tokens = [declared["shape"]] if isinstance(declared["shape"], str) else declared["shape"]
    try:
        shape = tuple(str(token).strip() for token in tokens)
    except TypeError as error:
        raise ContractViolation(
            f"自定义项 {name!r} 的 output.shape 不是字符串列表：{declared['shape']!r}"
        ) from error
    if shape != CUSTOM_OUTPUT_SHAPE:
        raise ContractViolation(
            f"自定义项 {name!r} 的 output.shape={list(shape)} 与 hpsi 输出 "
            f"{list(CUSTOM_OUTPUT_SHAPE)} 不兼容（贡献按项序累加进 Hψ，形状必须相同）；"
            "非 Hψ 形状的量（标量/观测量）不放表达式，用独立原语或 inspect_field"
        )
    try:
        dtype = np.dtype(str(declared["dtype"])).name
    except TypeError as error:
        raise ContractViolation(
            f"自定义项 {name!r} 的 output.dtype={declared['dtype']!r} 不是合法 dtype"
        ) from error
    if dtype != CUSTOM_OUTPUT_DTYPE:
        raise ContractViolation(
            f"自定义项 {name!r} 的 output.dtype={dtype!r} 与 Hψ 的 {CUSTOM_OUTPUT_DTYPE} 不符"
            "（贡献要能直接累加；不静默转换）"
        )
    units = str(declared["units"]).strip()
    layout = str(declared["layout"]).strip()
    if not units:
        raise ContractViolation(f"自定义项 {name!r} 的 output.units 为空：交付前必须声明单位")
    if not layout:
        raise ContractViolation(
            f"自定义项 {name!r} 的 output.layout 为空：必须声明贡献的数组布局（行序/连续性）"
        )
    return {
        "shape": list(CUSTOM_OUTPUT_SHAPE),
        "dtype": CUSTOM_OUTPUT_DTYPE,
        "units": units,
        "layout": layout,
    }


# --------------------------------------------------------------------------------------
# phase 1 → phase 2：pending 记录
# --------------------------------------------------------------------------------------


def signature_of(items: Sequence[Mapping[str, object]]) -> tuple[object, ...]:
    """项集合/自定义项的指纹（项名/kind/strategy/结构/操作数/表/output 声明）。

    strategy 进指纹（E2）：策略选择位属于项声明，改策略或编辑表达式即与旧 pending 不一致。
    """
    signature: list[object] = []
    for item in items:
        contract = item.get("contract") or {}
        output = contract.get("output") or {}
        table = contract.get("table") or {}
        signature.append(
            (
                str(item["name"]),
                str(item["kind"]),
                str(item.get("strategy") or ""),
                str(contract.get("structure") or ""),
                tuple(str(operand) for operand in contract.get("inputs", ())),
                str(output.get("dtype", "")),
                tuple(str(token) for token in output.get("shape", ())),
                str(output.get("layout", "")),
                str(output.get("units", "")),
                tuple(int(size) for size in table.get("shape", ())),
                str(table.get("dtype", "")),
            )
        )
    return tuple(signature)


def start_pending(
    previous: Mapping[str, object] | None,
    ik: int,
    items: Sequence[Mapping[str, object]],
) -> dict[str, object]:
    """phase 1 的 pending 记录（新 act **取代**旧 pending；``superseded`` 进 metadata 注明）。"""
    return {
        "ik": int(ik),
        "signature": signature_of(items),
        "items": [dict(item) for item in items],
        "superseded": previous is not None,
    }


def pending_view(pending: Mapping[str, object] | None) -> dict[str, object] | None:
    """pending → JSON 友好视图（``session_status.expression.pending``；无 pending 即 ``None``）。"""
    if pending is None:
        return None
    return {
        "status": AWAITING,
        "ik": int(pending["ik"]),
        "item_names": [str(item["name"]) for item in pending["items"]],
        "superseded": bool(pending.get("superseded")),
        "submission": {
            "tool": "hpsi",
            "argument": "custom_contribution",
            "shape": list(CUSTOM_OUTPUT_SHAPE),
            "dtype": CUSTOM_OUTPUT_DTYPE,
            "note": (
                "在 agent 进程算好贡献（与 hpsi 输出同布局）后提交："
                "hpsi(ik=..., custom_contribution={项名: 句柄或内联})；"
                "大数组用 adm.bulk_transport.import_payload(array) 生成 shm 载荷"
            ),
        },
    }


def require_pending(pending: Mapping[str, object] | None, ik: int) -> None:
    """phase 2 前置：必须有 pending 且 ik 相同（否则显式报错指路重新 phase 1）。"""
    if pending is None:
        raise ContractViolation(
            "没有待提交的自定义项 act（pending 为空）：先**不带** custom_contribution 调 hpsi(ik=...) "
            "做 phase 1（返回 status='awaiting_custom_contribution' 与操作数描述符），"
            "再提交 custom_contribution"
        )
    if int(pending["ik"]) != int(ik):
        raise ContractViolation(
            f"pending act 属于 ik={int(pending['ik'])}，本次提交 ik={int(ik)}："
            "按 pending 的 ik 提交贡献，或重新对该 ik 做 phase 1"
        )


# --------------------------------------------------------------------------------------
# act 边界：贡献校验 + 按项序左结合累加
# --------------------------------------------------------------------------------------


def validate_contributions(
    items: Sequence[Mapping[str, object]],
    contributions: object,
    shape: Sequence[int],
) -> dict[str, NDArray[np.complex128]]:
    """phase 2 契约校验：未声明项名 / 缺项 / 错 shape / 错 dtype 四类同构违约。"""
    if not isinstance(contributions, Mapping) or not contributions:
        raise ContractViolation(
            "custom_contribution 需要非空 {项名: 句柄或内联}："
            f"当前自定义项 = {[str(item['name']) for item in items]}"
        )
    declared = [str(item["name"]) for item in items]
    extra = sorted(str(name) for name in contributions if str(name) not in declared)
    if extra:
        raise ContractViolation(
            f"custom_contribution 含未声明项名 {extra}：当前表达式的自定义项 = {declared}"
            "（贡献只能提交给表达式里 kind='custom' 的项）"
        )
    missing = [name for name in declared if name not in contributions]
    if missing:
        raise ContractViolation(
            f"custom_contribution 缺项 {missing}：每个自定义项都要交贡献（项名 = {declared}）"
        )
    validated: dict[str, NDArray[np.complex128]] = {}
    for item in items:
        name = str(item["name"])
        validated[name] = check_contribution(item, contributions[name], shape)
    return validated


def check_contribution(
    item: Mapping[str, object],
    value: object,
    shape: Sequence[int],
) -> NDArray[np.complex128]:
    """单项贡献的 dtype/shape 校验（不静默转换；布局按 C 连续归一）。"""
    name = str(item["name"])
    array = np.asarray(value)
    expected_dtype = np.dtype(CUSTOM_OUTPUT_DTYPE)
    if array.dtype != expected_dtype:
        raise ContractViolation(
            f"自定义项 {name!r} 的贡献 dtype={array.dtype.name!r}，契约声明 "
            f"{CUSTOM_OUTPUT_DTYPE!r}（不静默转换）：在 agent 进程里 astype(np.complex128)，"
            "或用 {real, imag} 内联载荷 / shm 载荷提交"
        )
    expected_shape = tuple(int(dim) for dim in shape)
    if tuple(array.shape) != expected_shape:
        raise ContractViolation(
            f"自定义项 {name!r} 的贡献 shape={tuple(array.shape)}，契约要求 "
            f"{expected_shape}（= hpsi 输出的 (nband, ng_w(ik))）；"
            f"契约声明的 layout = {str((item.get('format') or {}).get('layout', ''))!r}"
        )
    return np.ascontiguousarray(array, dtype=expected_dtype)


def accumulate(
    base: NDArray[np.complex128],
    items: Sequence[Mapping[str, object]],
    validated: Mapping[str, NDArray[np.complex128]],
) -> NDArray[np.complex128]:
    """内置参考组合结果 + 各项贡献**按表达式项序左结合**（浮点口径见 :data:`FLOAT_ORDER_NOTE`）。"""
    total = np.asarray(base, dtype=np.complex128)
    for item in items:
        total = total + validated[str(item["name"])]
    return total


# --------------------------------------------------------------------------------------
# 操作数取值（phase 1 导出用；三轨都经 facade 访问器，与 act 读同一条路）
# --------------------------------------------------------------------------------------


def operand_value(
    session: object,
    operand: str,
    ik: int,
    coefficients: NDArray[np.complex128] | None,
) -> NDArray[np.generic]:
    """按契约名取操作数当前值：``psi`` → 本次 act 的 ψ；逐物种块操作数 → 各块行主序串接；
    其余走驻留访问器（k 索引或全局槽）。"""
    spec = CUSTOM_OPERANDS[str(operand)]
    if str(operand) == "psi":
        return np.asarray(session.wfc(int(ik)) if coefficients is None else coefficients)
    if bool(spec.get("species")):
        blocks, _offsets = kb_c_block_layout(session)
        return np.concatenate([np.asarray(block).reshape(-1) for block in blocks])
    accessor = getattr(session, str(operand))
    return np.asarray(accessor(int(ik)) if bool(spec["kpoint"]) else accessor())


# --------------------------------------------------------------------------------------
# 结构快路径（声明式：server 侧单轮执行；首期 g_diagonal）
# --------------------------------------------------------------------------------------


def structured_contribution(
    session: object,
    coefficients: NDArray[np.complex128],
    entries: Sequence[Mapping[str, object]],
) -> NDArray[np.complex128] | None:
    """结构项贡献之和（按表达式项序左结合）；无结构项返回 ``None``。

    ``entries`` 是 ``(项记录, 对角表 ndarray)`` 序列——表驻留在 ``OperatorExpression._tables``
    （不进 JSON metadata），故由调用方成对传入。每项耗时记进会话计量（``share="structured"``：
    这是**独占**耗时，含 GPU 轨的 device 对角乘）。
    """
    total: np.ndarray | None = None
    for item, table in entries:
        name = str(item["name"])
        begin = perf_counter()
        term = _diagonal_term(session, coefficients, table, name)
        _metering.note_item_ms(session, name, (perf_counter() - begin) * 1000.0, share="structured")
        total = term if total is None else total + term
    return total


def _diagonal_term(
    session: object,
    coefficients: NDArray[np.complex128],
    table: object,
    name: str,
) -> NDArray[np.complex128]:
    """``table(G)·ψ``：一维表逐行乘（行 = 球内平面波，与 ψ 的行序相同）；GPU 轨交 device 对角乘。"""
    psi = np.asarray(coefficients, dtype=np.complex128)
    values = np.asarray(table)
    width = int(psi.shape[1]) if psi.ndim == 2 else -1
    if values.ndim != 1 or int(values.size) != width:
        raise ContractViolation(
            f"结构项 {name!r} 的 table 长度 {int(values.size)} 与本次 ψ 的 ng_w(ik)={width} 不符："
            "g_diagonal 表按 k 给（每个 k 一份表；不同 ng_w 的 k 请各声明一项）"
        )
    dense = values.astype(np.complex128, copy=False).reshape(1, -1)
    worker = getattr(session, "_structured_diag", None)
    if callable(worker):
        # GPU 轨：把**原表**交给 device 对角乘（表对象跨 act 复用才能命中 device 缓存）。
        return np.asarray(worker(psi, values), dtype=np.complex128)
    return psi * dense
