"""MCP tool 族：数据平面（2 个）——驻留场的读取与写回。

数据平面是 agent 的"眼睛与手"：``inspect_field`` 取任一驻留场的快照 + 五要素元信息，``push_field``
把 caller-owned 数值写回驻留槽。两者都走 16c-1 的权威登记表（:data:`adm.mcp.FIELDS`）与
:class:`adm.mcp._registry.SessionRegistry`，本层不加任何字段语义。

**布局桥**（唯一的"翻译"）：会话槽里存的是 ``adm.session`` 归约原语口径的 **C-order 全网格**，而驻留
视图是 C++ slab/FFT **行序**。``push_field`` 收会话槽句柄时过
:func:`adm.mcp._values.bridge_to_layout`；若句柄指向**同名驻留场**（回环），则按该场自己的布局读回，
不再二次搬动——这样"读→改→写回"不会静默错序。
"""

from __future__ import annotations

from typing import Any

import numpy as np

from adm import bulk_transport

from ._registry import RegistryError, default_registry, parse_handle, require_index
from ._values import (
    BAD_ARGUMENT,
    PREP_PREFIX,
    array_payload,
    book,
    bridge_to_layout,
    is_handle,
    transport_payload,
)
from ._data import (
    inspect_field as data_inspect_field,
    push_field as data_push_field,
    push_field_socket as data_push_field_socket,
)
from ._fields import FIELDS
from ._performance import meter_for
from ._wiring import retarget, session_of, tool_error, wired

__all__ = ["inspect_field", "push_field"]


def _shm_values(
    payload: dict, session: object, session_id: str, spec: object, index: int | None
) -> np.ndarray:
    """``{"shm": "<段名>"}`` 载荷 → 数组（attach → 拷出 → 立即 unlink）。

    ``shape`` 缺省时按驻留槽形状解释（threads/gpu 读一次视图近乎免费；MPI 轨建议用
    ``adm.bulk_transport.import_payload`` 自带 shape，省掉那次归并取数）。
    """
    name = str(payload.get(bulk_transport.SHM_KEY, ""))
    declared = payload.get("dtype")
    if declared is not None and np.dtype(str(declared)) != np.dtype(spec.dtype):
        raise bulk_transport.TransportError(
            bulk_transport.MISMATCH,
            f"载荷 dtype {np.dtype(str(declared)).name} 与场 {spec.name!r} 的登记口径 "
            f"{np.dtype(spec.dtype).name} 不符（不静默转换）",
        )
    shape = payload.get("shape")
    if shape is None:
        from ._data import read_field

        shape = np.asarray(read_field(session, spec, index)).shape
    values = bulk_transport.consume_import(name, shape, spec.dtype)
    meter_for(str(session_id)).note_transport("import", "shm", int(values.nbytes), "push_field")
    return values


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
    transport: str | None = None,
) -> dict:
    """见 ``adm.mcp._data.inspect_field``。"""
    return retarget(
        data_inspect_field(
            session_id,
            str(field),
            kpoint,
            kappa,
            scf_step=scf_step,
            spin=int(spin),
            transport=transport,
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
    """见 ``adm.mcp._data.push_field``。"""
    session = session_of(session_id)
    _resolved, spec = default_registry().resolve(session_id, str(field))
    index = require_index(spec, kpoint, kappa)
    bulk = transport_payload(data)
    if bulk is not None:
        mode, payload = bulk
        if mode == bulk_transport.KIND_SOCKET:
            return retarget(
                data_push_field_socket(
                    session_id,
                    str(field),
                    kpoint,
                    kappa,
                    scf_step=scf_step,
                    spin=int(spin),
                )
            )
        try:
            values = _shm_values(payload, session, session_id, spec, index)
        except bulk_transport.TransportError as error:
            return tool_error("push_field", error.code, error.message, session_id=session_id)
        descriptor = {
            "kind": bulk_transport.KIND_SHM,
            "requested": bulk_transport.KIND_SHM,
            "direction": "import",
            "name": str(payload.get(bulk_transport.SHM_KEY, "")),
            "shape": [int(value) for value in values.shape],
            "dtype": np.dtype(values.dtype).name,
            "nbytes": int(values.nbytes),
            "consumed": True,
        }
        return retarget(
            data_push_field(
                session_id,
                str(field),
                values,
                kpoint,
                kappa,
                scf_step=scf_step,
                spin=int(spin),
                transport=descriptor,
            )
        )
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
