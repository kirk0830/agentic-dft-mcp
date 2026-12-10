"""MCP tool 族：数据平面（2 个）——驻留场的读取与写回。

数据平面是 agent 的"眼睛与手"：``inspect_field`` 取任一驻留场的快照 + 五要素元信息，``push_field``
把 caller-owned 数值写回驻留槽。两者都走 16c-1 的权威登记表（:data:`abk.mcp.FIELDS`）与
:class:`abk.mcp._registry.SessionRegistry`，本层不加任何字段语义。

**布局桥**（唯一的"翻译"）：会话槽里存的是 ``abk.session`` 归约原语口径的 **C-order 全网格**，而驻留
视图是 C++ slab/FFT **行序**。``push_field`` 收会话槽句柄时过
:func:`abk.mcp._values.bridge_to_layout`；若句柄指向**同名驻留场**（回环），则按该场自己的布局读回，
不再二次搬动——这样"读→改→写回"不会静默错序。
"""

from __future__ import annotations

from typing import Any

from ._registry import RegistryError, default_registry, parse_handle, require_index
from ._values import (
    BAD_ARGUMENT,
    PREP_PREFIX,
    array_payload,
    book,
    bridge_to_layout,
    is_handle,
)
from ._data import inspect_field as data_inspect_field, push_field as data_push_field
from ._fields import FIELDS
from ._wiring import retarget, session_of, wired

__all__ = ["inspect_field", "push_field"]


def _push_values(data: Any, session: object, session_id: str, spec: object, index: int | None):
    """``push_field`` 的入参解析：内联载荷 / 会话槽句柄（过布局桥）/ 同名驻留场（原行序读回）。"""
    from ._values import _read_resident

    if not is_handle(data):
        return array_payload(data)
    text = str(data)
    if text.startswith(PREP_PREFIX):
        raise RegistryError(
            BAD_ARGUMENT,
            f"{text!r} 是备料产物（赝势袋/球表），不是数值数组：push_field 要的是会话槽句柄"
            "（accumulate_rho / mix_rho / materialise 回传）或内联数组",
        )
    owner, name = parse_handle(text)
    if owner != str(session_id):
        raise RegistryError(
            BAD_ARGUMENT,
            f"句柄 {text!r} 属于 session {owner!r}，本次是 {session_id!r}（跨会话写回非法）",
        )
    if name in FIELDS:
        return _read_resident(session_id, name, index)
    return bridge_to_layout(book().get(session_id, name), spec, session)


@wired
def inspect_field(
    session_id: str,
    field: str = "",
    kpoint: int | None = None,
    kappa: int | None = None,
    scf_step: int | None = None,
    spin: int = 0,
) -> dict:
    """见 ``abk.mcp._data.inspect_field``。"""
    return retarget(
        data_inspect_field(
            session_id, str(field), kpoint, kappa, scf_step=scf_step, spin=int(spin)
        )
    )


@wired
def push_field(
    session_id: str,
    field: str = "",
    data: Any = None,
    kpoint: int | None = None,
    kappa: int | None = None,
    scf_step: int | None = None,
    spin: int = 0,
) -> dict:
    """见 ``abk.mcp._data.push_field``。"""
    session = session_of(session_id)
    _resolved, spec = default_registry().resolve(session_id, str(field))
    index = require_index(spec, kpoint, kappa)
    values = _push_values(data, session, session_id, spec, index)
    return retarget(
        data_push_field(
            session_id,
            str(field),
            values,
            kpoint,
            kappa,
            scf_step=scf_step,
            spin=int(spin),
        )
    )
