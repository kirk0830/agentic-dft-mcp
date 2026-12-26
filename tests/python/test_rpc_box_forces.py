"""ADR-0085 D4（W4-2）：``OP_BOX_FORCES`` 0x021D schema 与请求/回复往返编码。"""

from __future__ import annotations

import numpy as np

from adm import rpc
from adm.rpc import ops


def test_box_forces_schema_and_roundtrip() -> None:
    op = ops.OP_BOX_FORCES
    assert op == 0x021D
    assert ops.REQUEST_SCHEMA[op] == (
        ops.U32, ops.U32, ops.ARRAY, ops.ARRAY, ops.ARRAY, ops.ARRAY, ops.F64,
    )
    assert ops.REPLY_SCHEMA[op] == (ops.ARRAY,)
    fields = [
        0,
        1,
        np.array([2.0, -0.5], dtype=np.float64),
        np.array([0, 2, 1], dtype=np.int64),
        np.array([0, 12], dtype=np.int64),
        np.array([4, 4], dtype=np.int64),
        0.4,
    ]
    payload = rpc.encode_payload(op, fields)
    decoded = rpc.decode_payload(op, payload)
    assert decoded[0] == 0 and decoded[1] == 1 and decoded[6] == 0.4
    for index in (2, 3, 4, 5):
        np.testing.assert_array_equal(decoded[index], fields[index])
    assert rpc.encode_payload(op, decoded) == payload
    reply = [np.arange(6, dtype=np.float64) * 0.25]
    reply_payload = rpc.encode_reply(op, 0, reply, "")
    status, reply_fields, message = rpc.decode_reply(op, reply_payload)
    assert status == 0 and message == ""
    np.testing.assert_array_equal(reply_fields[0], reply[0])
    assert rpc.encode_reply(op, status, reply_fields, message) == reply_payload
