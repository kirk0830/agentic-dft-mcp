"""MCP tool 层的公共接线（16c-3）：会话解析、metadata 组装、错误同构化、句柄回环。

**这一层只做"翻译"**：把 ``adm.session`` / ``adm.mcp`` 既有原语的返回值翻成**自描述 metadata**
（schema §2 五要素），把它们的异常翻成**同构的错误 metadata**，把大数组换成 ``buf://`` 句柄。
**禁新物理、禁 fusion**（ADR-0021 F-ORCH / ADR-0036）：本层没有公式，只有取值与打包。

三条口径：

1. **description 单一来源**（ADR-0042 D5）：tool description = 目标原语的 docstring（facade 方法或
   ``adm.session`` 自由函数）+ 可供性摘要（:func:`describe_tool`）；tool 级 metadata 的
   ``physical_description`` 是该 docstring 的**首段原文**，不另写一份物理描述。
2. **错误同构**：原语异常（``ValueError`` / ``RuntimeError`` / ``NotImplementedError``）与句柄解析
   失败（:class:`adm.mcp.RegistryError`）都翻成 ``error`` 段 + ``affordances`` 提示的 dict；agent
   读一份 schema 就能区分"算错"与"调错"。
3. **大数组只回句柄**（schema §1）：``jsonable`` 对超过 :data:`adm.mcp.INLINE_ELEMENT_LIMIT` 的数组
   返回 ``None``（调用方必须已给句柄），小数组/标量内联。

不 import ``mcp`` / ``pydantic``（tool 定义模块才 import 它们；本层可在最小环境测）。
"""

from __future__ import annotations

import functools
import inspect
import re

import numpy as np

from ._data import (
    DEFAULT_RESULT_FIELDS,
    ERROR_SUGGESTIONS,
    exact_shape,
    read_field,
    reader_of,
    require_group,
    resident_handles,
)
from ._metadata import (
    AFFORDANCES,
    INLINE_ELEMENT_LIMIT,
    VIEW_SEMANTICS,
    build_metadata,
    describe_quantity,
    error_metadata,
    inline_payload,
    status_diagnostics,
)
from ._registry import (
    UNKNOWN_SESSION,
    RegistryError,
    default_registry,
    make_handle,
    require_index,
)
from ._performance import finish_cost, meter_for, start_cost
from ._values import BAD_ARGUMENT

__all__ = [
    "jsonable",
    "materialise",
    "occupations_of",
    "resolve_artifact",
    "symmetry_ops_of",
    "tool_error",
    "tool_meta",
    "global_meta",
    "field_meta",
    "session_of",
    "hints",
    "retarget",
    "describe_tool",
    "wired",
]


def session_of(session_id: str) -> object:
    """按 id 取 session（未知即 :class:`RegistryError`；tool 边界会翻成错误 metadata）。"""
    return default_registry().get(session_id)


def handle_of(session_id: str, name: str) -> str:
    """会话内名（驻留字段或 caller-owned 槽）→ ``buf://session/<id>/<name>``。"""
    return make_handle(str(session_id), str(name))


def backend_of(session: object) -> str:
    """后端名（``threads`` / ``mpi`` / ``gpu``）。"""
    return str(getattr(session, "backend", ""))


#: 数据平面/解析层仍用 ``open_session`` 这个名字（16c-1 早于 MCP tool 面），tool 面统一成
#: ``init_session``：同一条可供性，只换显示名，不新增语义。
_TOOL_NAMES = {"open_session": "init_session"}


def retarget(record: dict) -> dict:
    """把解析层建议的动作名换成 tool 面的名字（就地改那份 metadata 的 ``affordances``）。"""
    for item in record.get("affordances") or []:
        item["action"] = _TOOL_NAMES.get(str(item.get("action")), str(item.get("action")))
    return record


def hints(actions: tuple[str, ...]) -> list[dict]:
    """可供性条目（``action`` + 物理理由）；未登记理由的动作只列名字（不造理由）。"""
    return [{"action": action, "rationale": AFFORDANCES.get(action, "")} for action in actions]


#: 治理噪声（docstring 给开发者看的编号/墓碑注不进 MCP tool description）：墓碑块、ADR 号、
#: 波次/工单 token。工单 token 限定「两位数字 + 字母」，避免误删 ``1e-5`` / ``2m`` 等物理记号。
_TOMBSTONE = re.compile(r"〔[^〕]*〕")
_ADR_REF = re.compile(r"ADR-\d+")
_WAVE_REF = re.compile(r"wave-\d+/[A-Za-z0-9_.\-]+")
_TASK_REF = re.compile(r"(?<![A-Za-z0-9_.\-])\d{2}[a-z](?:-\d+[a-z]?)?(?![A-Za-z0-9_.\-])")
_BLANK_RUN = re.compile(r"(?:\n[ \t]*){3,}")


def _strip_governance(text: str) -> str:
    """剥掉 tool description 里的治理噪声（墓碑注/ADR/波次/工单编号），保留物理描述。"""
    for pattern in (_TOMBSTONE, _ADR_REF, _WAVE_REF, _TASK_REF):
        text = pattern.sub("", text)
    return _BLANK_RUN.sub("\n\n", text)


def first_paragraph(target: object) -> str:
    """目标原语 docstring 的首段（tool 级 ``physical_description`` 的**唯一**来源）。"""
    text = inspect.getdoc(target) or ""
    for block in text.split("\n\n"):
        if block.strip():
            return _strip_governance(" ".join(line.strip() for line in block.strip().splitlines()))
    return ""


def _unlock_note(action: str) -> str:
    """目标 tool 不在 ``core`` 组时追加解锁提示（延迟 import ``_SPEC`` 避 server ↔ _wiring 环）。"""
    from .server import _SPEC  # noqa: PLC0415

    entry = _SPEC.get(action)
    group = "" if entry is None else str(entry[3])
    return "" if group in ("", "core") else f' (需先 select_tool_group(["{group}"]))'


def describe_tool(target: object, actions: tuple[str, ...] = ()) -> str:
    """tool description = 原语 docstring + 可供性摘要（ADR-0042 D5：禁另写一份描述）。

    可供性指向非 ``core`` 组的 tool 时，在 action 名后标出解锁它的 ``select_tool_group``
    （ADR-0057：默认只暴露 ``core`` 组，文案不能指向 agent 当前看不见的 tool）。
    """
    text = inspect.getdoc(target) or ""
    if not actions:
        return _strip_governance(text)
    lines = [
        f"- {item['action']}{_unlock_note(item['action'])}: {item['rationale']}".rstrip(": ")
        for item in hints(actions)
    ]
    return _strip_governance(
        text + "\n\n可供性（本 tool 产出的数据能喂给谁）：\n" + "\n".join(lines)
    )


def jsonable(value: object) -> object:
    """JSON 友好化：标量/小数组内联，超阈值数组 → ``None``（大数组只走句柄）。"""
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if isinstance(value, (bool, int, float, str)) or value is None:
        return value
    array = np.asarray(value)
    if array.ndim == 0 and not np.iscomplexobj(array):
        return array.item()
    if int(array.size) > INLINE_ELEMENT_LIMIT:
        return None
    return inline_payload(array)


def materialise(session_id: str, name: str, values: object) -> str:
    """把 caller-owned 数组存进会话槽并回句柄（同名覆盖，见 :class:`adm.mcp._values.ValueBook`）。"""
    from ._values import book

    return book().put(str(session_id), str(name), np.asarray(values))


def resolve_artifact(reference: object) -> object:
    """备料**非数组**产物（赝势袋 / G 球表 / k 点表）的入参解析。

    这类产物是 plain dict（内含 ragged 径向表），既不能 ``np.asarray`` 也不能当驻留场读；故只接受
    ``read_upf`` / ``generate_gbas_k`` 回传的 ``buf://prep/...`` 句柄或调用方自己内联的 dict。
    """
    from ._values import PREP_PREFIX, is_handle, prep_book

    if isinstance(reference, dict):
        return reference
    if is_handle(reference) and str(reference).startswith(PREP_PREFIX):
        return prep_book().get(str(reference))
    raise RegistryError(
        "bad_argument",
        "这里要的是备料产物（read_upf / generate_gbas_k / make_mp_kmesh 回传的 buf://prep/... "
        f"句柄或内联 dict），收到 {type(reference).__name__}",
    )


def occupations_of(reference: object) -> list[np.ndarray] | None:
    """占据数入参 → 逐 k 一维列表：``calc_occupation`` 回的备料句柄 / 二维内联 / 一维单 k。

    占据数是**ragged**（逐 k 带数可不同、且长度 ≤ ``nband``），故不能当普通数组塞进
    :func:`adm.mcp._values.resolve_array`（会被折成规整二维而丢 k 边界）。
    """
    from ._values import PREP_PREFIX, is_handle, prep_book

    if reference is None:
        return None
    if is_handle(reference):
        text = str(reference)
        if text.startswith(PREP_PREFIX):
            item = prep_book().get(text)
            if isinstance(item, (list, tuple)):
                return [np.asarray(values, dtype=np.float64) for values in item]
            array = np.asarray(item)
        else:
            raise RegistryError(
                "bad_argument",
                f"占据数不能用驻留场句柄 {text!r}：请用 calc_occupation 回传的 "
                "buf://prep/... 句柄或内联二维数组",
            )
    else:
        array = np.asarray(reference, dtype=np.float64)
    if array.ndim == 1:
        return [array]
    return [array[index] for index in range(array.shape[0])]


def symmetry_ops_of(reference: object, tool: str = "symmetrize_rho_g") -> dict:
    """对称性操作入参 → ``{"rotations", "translations", (time_reversal), (symprec)}``（只收敛类型）。

    唯一实现（DRY）：``calc_symmetry_ops`` / ``symmetrize_rho_g`` / ``symmetrize_forces`` /
    ``calc_ir_kpoints`` / ``make_mp_kmesh`` 共用同一份句柄解析与形状校验。``time_reversal`` 是
    容器的逐 op 数组（ADR-0018 增补 D2）：有就校验形状并原样带下去（标量密度的群平均不用 Θ，但
    容器契约完整性不许丢键）；内联手搓 ``{rotations, translations}`` 仍可用于标量密度（Θ 对总密度
    恒等）；ir-k 折叠/磁化通道需要该键，缺失由下游原语显式报错（不在这里补默认值）。
    ``symprec`` 是探测容差（有就原样带下去）：``symmetrize_forces`` 的 ``tol=None ⇒ 10·symprec``
    依赖它；缺键时下游核按 1e-5 兜底。
    """
    if reference is None:
        raise RegistryError(
            BAD_ARGUMENT,
            f"{tool} 需要 symmetry_ops：先调 calc_symmetry_ops，把它回传的 "
            "buf://prep/... 句柄传进来（或内联 {rotations, translations}）",
        )
    artifact = resolve_artifact(reference)
    if (
        not isinstance(artifact, dict)
        or "rotations" not in artifact
        or "translations" not in artifact
    ):
        raise RegistryError(
            BAD_ARGUMENT,
            "symmetry_ops 须是 calc_symmetry_ops 的产物（含 rotations / translations 的 dict）",
        )
    rotations = np.asarray(artifact["rotations"], dtype=np.int64)
    if rotations.ndim != 3 or rotations.shape[1:] != (3, 3):
        raise ValueError(f"rotations 须为 (nops, 3, 3)，收到 {rotations.shape}")
    translations = np.asarray(artifact["translations"], dtype=np.float64)
    if translations.shape != (rotations.shape[0], 3):
        raise ValueError(
            f"translations {translations.shape} 与 rotations ({rotations.shape[0]}, 3) 不符"
        )
    narrowed = {"rotations": rotations, "translations": translations}
    if "time_reversal" in artifact:
        flags = np.asarray(artifact["time_reversal"])
        if flags.shape != (rotations.shape[0],):
            raise ValueError(
                f"time_reversal 须为 ({rotations.shape[0]},) 逐 op 数组，收到 {flags.shape}"
            )
        narrowed["time_reversal"] = flags.astype(bool)
    if artifact.get("symprec") is not None:
        narrowed["symprec"] = float(artifact["symprec"])
    return narrowed


def resident_rho(session: object) -> np.ndarray:
    """驻留 ``rho_grid()`` → caller-owned **C-order** 全网格（布局桥，无物理）。"""
    from adm.session import density_rows, gather_rows

    return np.asarray(gather_rows(np.asarray(session.rho_grid()), density_rows(session)))


def tool_error(
    tool: str,
    code: str,
    message: str,
    *,
    session_id: str | None = None,
    actions: tuple[str, ...] = ("list_sessions", "session_status"),
    suggestion: str = "",
) -> dict:
    """错误 metadata（与成功路径同构；``error`` 段带机器可读 ``code`` + 下一步建议）。"""
    table = default_registry()
    session = table.find(session_id) if session_id is not None else None
    result = error_metadata(
        quantity=tool,
        code=str(code),
        message=str(message),
        tool=tool,
        session_id=session_id,
        backend="" if session is None else backend_of(session),
        affordances=actions,
    )
    if not suggestion:
        suggestion = ERROR_SUGGESTIONS.get(str(code), "")
    if suggestion:
        result["error"]["suggestion"] = suggestion
    return result


def global_meta(
    tool: str,
    target: object,
    *,
    quantity: str,
    units: str = "",
    symbol: str = "",
    fmt: dict | None = None,
    diagnostics: dict | None = None,
    values: object = None,
    actions: tuple[str, ...] = (),
) -> dict:
    """无会话 tool 的 metadata（方案/验证/列表类：无 ``context``/``handles`` 键，不假装有会话）。"""
    return describe_quantity(
        quantity,
        symbol,
        first_paragraph(target),
        units,
        fmt=fmt,
        provenance={"tool": tool, "inputs": []},
        diagnostics=dict(diagnostics or {}),
        affordances=hints(actions),
        data=jsonable(values),
    )


def tool_meta(
    tool: str,
    target: object,
    session: object,
    session_id: str,
    *,
    quantity: str,
    units: str = "",
    symbol: str = "",
    fmt: dict | None = None,
    diagnostics: dict | None = None,
    handles: dict | None = None,
    inputs: tuple[str, ...] = (),
    values: object = None,
    actions: tuple[str, ...] = (),
) -> dict:
    """tool 级自描述 metadata（句柄 + 小数组内联；物理描述取自 ``target`` 的 docstring 首段）。"""
    backend = backend_of(session)
    return describe_quantity(
        quantity,
        symbol,
        first_paragraph(target),
        units,
        fmt=fmt,
        provenance={"tool": tool, "inputs": list(inputs)},
        diagnostics=dict(diagnostics or {}),
        affordances=hints(actions),
        context={
            "session_id": str(session_id),
            "backend": backend,
            "scf_step": None,
            "kpoint": None,
            "kappa": None,
            "spin": 0,
            "view_semantics": VIEW_SEMANTICS.get(backend, ""),
        },
        handles=handles if handles is not None else resident_handles(session, str(session_id)),
        data=jsonable(values),
    )


def field_meta(
    tool: str,
    session_id: str,
    name: str,
    *,
    kpoint: int | None = None,
    kappa: int | None = None,
    diagnostics: dict | None = None,
    inputs: tuple[str, ...] = (),
) -> dict:
    """驻留字段级 metadata（走 16c-1 的 field builder：物理语义/格式来自权威 registry）。"""
    resolved, spec = default_registry().resolve(session_id, name)
    index = require_index(spec, kpoint, kappa)
    if spec.name in DEFAULT_RESULT_FIELDS:
        shape = exact_shape(resolved, spec.name, index)
        if int(np.prod(shape)) > INLINE_ELEMENT_LIMIT:
            require_group(resolved, spec)
            reader_of(resolved, spec)
            return build_metadata(
                spec,
                None,
                session_id=str(session_id),
                backend=backend_of(resolved),
                tool=tool,
                inputs=inputs or (handle_of(session_id, spec.name),),
                kpoint=kpoint,
                kappa=kappa,
                diagnostics=dict(diagnostics or {}),
                shape=shape,
                inline=False,
            )
    values = read_field(resolved, spec, index)
    return build_metadata(
        spec,
        values,
        session_id=str(session_id),
        backend=backend_of(resolved),
        tool=tool,
        inputs=inputs or (handle_of(session_id, spec.name),),
        kpoint=kpoint,
        kappa=kappa,
        diagnostics=dict(diagnostics or {}),
    )


def status_block(status: object, **extra: object) -> dict:
    """status 枚举 → 进 ``diagnostics`` 的字典（``status`` 字符串 + 占位值口径 + 附加标量）。"""
    block = status_diagnostics(status)
    block.update({str(key): jsonable(value) for key, value in extra.items()})
    return block


def _normalized_error(name: str, error: BaseException, session_id: str | None) -> dict:
    """异常 → 同构错误 metadata（RegistryError 取 code/message，其余异常透传 code 或兜底）。"""
    if isinstance(error, RegistryError):
        return tool_error(name, error.code, error.message, session_id=session_id)
    # 异常自带 ``code`` 时透传（契约同构错误面，如自定义项 ``contract_violation``）：
    # 同一类失败在三轨/各 tool 边界必须是同一 code，agent 才能按 code 分支重试。
    return tool_error(
        name,
        getattr(error, "code", "primitive_error"),
        f"{type(error).__name__}: {error}",
        session_id=session_id,
    )


def _meter_and_cost(
    name: str,
    session: object | None,
    session_id: str | None,
    clock: tuple[float, object],
    result: object,
) -> object:
    """成功与失败共用的收尾：装 ``cost`` 并记进会话计量环。"""
    cost = finish_cost(clock)
    failed = isinstance(result, dict) and bool(result.get("error"))
    meter_for(str(session_id) if session is not None else None).record(
        name,
        cost,
        error=failed,
        backend="" if session is None else backend_of(session),
    )
    if isinstance(result, dict):
        result["cost"] = cost
    return result


def wired(fn):
    """tool 边界装饰器：原语异常 / 句柄解析失败 → 同构错误 metadata（不抛给 MCP 框架）。

    ``session_id`` 是首参的 tool 在错误 metadata 里带上该会话的 backend 与视图语义，agent 才能
    判断"是轨不可达还是参数错"；备料/验证类纯函数无会话，走无会话错误形状。

    **性能理智面**（ADR-0046 D5；wave-9/20d）：成功与失败回传都在这里装 ``cost``
    （``wall_ms`` + GPU 轨 ``device_ms``），并记进会话计量环——agent 读一次返回就知道这一步
    花了多少毫秒，``performance_report`` 消费同一份记录（计量不可伪造：agent 无法写入）。

    按 ``inspect.iscoroutinefunction`` 分同步/async 两条 wrapper 分支，共用同一套错误归一与
    ``_meter_and_cost`` 收尾（navigation/feedback 的 async tool 也走同一契约）。
    """
    name = fn.__name__
    first = next(iter(inspect.signature(fn).parameters), None)

    if inspect.iscoroutinefunction(fn):
        @functools.wraps(fn)
        async def async_wrapper(*args: object, **kwargs: object) -> dict:
            session_id = None
            if first == "session_id":
                session_id = args[0] if args else kwargs.get("session_id")
            session = default_registry().find(session_id) if session_id is not None else None
            clock = start_cost(session)
            try:
                if session_id is not None and session is None:
                    raise RegistryError(
                        UNKNOWN_SESSION,
                        f"session {session_id!r} 不在本 registry"
                        f"（存活：{list(default_registry().session_ids())}）",
                    )
                result = await fn(*args, **kwargs)
            except (
                RegistryError,
                RuntimeError,
                ValueError,
                TypeError,
                NotImplementedError,
            ) as error:
                result = _normalized_error(name, error, session_id)
            return _meter_and_cost(name, session, session_id, clock, result)

        return async_wrapper

    @functools.wraps(fn)
    def wrapper(*args: object, **kwargs: object) -> dict:
        session_id = None
        if first == "session_id":
            session_id = args[0] if args else kwargs.get("session_id")
        session = default_registry().find(session_id) if session_id is not None else None
        clock = start_cost(session)
        try:
            if session_id is not None and session is None:
                raise RegistryError(
                    UNKNOWN_SESSION,
                    f"session {session_id!r} 不在本 registry"
                    f"（存活：{list(default_registry().session_ids())}）",
                )
            result = fn(*args, **kwargs)
        except (
            RegistryError,
            RuntimeError,
            ValueError,
            TypeError,
            NotImplementedError,
        ) as error:
            result = _normalized_error(name, error, session_id)
        return _meter_and_cost(name, session, session_id, clock, result)

    return wrapper
