"""``abk.mcp`` —— MCP tool 层的**原语基础设施**（ADR-0042 D2/D9；16c-1）。

本包只做 metadata/句柄两件事，**不含** MCP server、不含 tool 注册、不 import ``mcp`` /
``pydantic`` / ``fastmcp``（那是 16c-3 的事），故在最小 Python+numpy 环境（abk-py）可全测。

四块内容（对应任务卡的交付构件）：

- :mod:`abk.mcp._fields` —— **单一权威 field registry**（27 项驻留场的格式/语义/三轨可达性/
  可供性；合并 gpu、mpi、rpc 三处既有表并消除 ``potential_g``/``hpsi_rotated`` 不一致）。
- :mod:`abk.mcp._registry` —— session registry + ``buf://session/<id>/<field>`` 句柄解析。
- :mod:`abk.mcp._metadata` —— 五要素自描述 metadata builder、status 枚举→字符串映射表、
  4096 元素内联阈值、affordances 静态表。
- :mod:`abk.mcp._data` —— 数据平面原语 ``inspect_field`` / ``push_field`` / ``session_status``
  + 驻留字节账（threads 实测 / gpu device 真值 / mpi 估算；零 C++ 改动）。

**一条口径**：大数组绝不走 JSON——agent 拿到的永远是自描述 metadata + ``buf://`` 句柄；
小数组（≤ 4096 元素）才内联。F-ORCH 不变：本层不写 SCF 循环，编排是 agent 的事。
"""

from __future__ import annotations

from ._data import (
    SCALAR_NAMES,
    inspect_field,
    push_field,
    resident_bytes,
    session_status,
)
from ._fields import (
    ALL_TRACKS,
    FIELDS,
    GROUPS,
    FieldSpec,
    Sizing,
    element_count,
    exposed_fields,
    internal_names,
    reachable,
    spec_of_field,
)
from ._metadata import (
    AFFORDANCES,
    INLINE_ELEMENT_LIMIT,
    SCHEMA_VERSION,
    STATUS_PLACEHOLDERS,
    STATUS_STRINGS,
    VIEW_SEMANTICS,
    describe_quantity,
    status_diagnostics,
    status_string,
)
from ._registry import (
    RegistryError,
    SessionRegistry,
    close_session,
    default_registry,
    get_session,
    list_sessions,
    make_handle,
    open_session,
    parse_handle,
)

__all__ = [
    "ALL_TRACKS",
    "AFFORDANCES",
    "FIELDS",
    "GROUPS",
    "INLINE_ELEMENT_LIMIT",
    "SCALAR_NAMES",
    "SCHEMA_VERSION",
    "STATUS_PLACEHOLDERS",
    "STATUS_STRINGS",
    "VIEW_SEMANTICS",
    "FieldSpec",
    "RegistryError",
    "SessionRegistry",
    "Sizing",
    "close_session",
    "default_registry",
    "describe_quantity",
    "element_count",
    "exposed_fields",
    "get_session",
    "inspect_field",
    "internal_names",
    "list_sessions",
    "make_handle",
    "open_session",
    "parse_handle",
    "push_field",
    "reachable",
    "resident_bytes",
    "session_status",
    "spec_of_field",
    "status_diagnostics",
    "status_string",
]
