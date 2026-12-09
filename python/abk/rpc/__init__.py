"""abk.rpc —— Stage M RPC codec（帧 + op 枚举 + payload 编解码，ADR-0041 D1/D2/D3）。

纯 Python、零 `_core` 依赖（M3 client 与 16c MCP server 可直接复用）；C++ 侧镜像见
`include/abk/rpc/` + `src/rpc/`。wire 契约的机械证据是 `tests/data/rpc_frames/` 的 golden
语料（两侧 decode 值比对 + encode 逐字节比对 + 跨语言 echo + fuzz）。
"""

from __future__ import annotations

from . import codec, errors, frame, ops
from .codec import (
    check_hello,
    check_hello_ack,
    decode_array,
    decode_error,
    decode_payload,
    decode_reply,
    encode_array,
    encode_error,
    encode_payload,
    encode_reply,
)
from .errors import FrameError, ProtocolError, RpcError
from .frame import frame_payload, read_frame_head, read_frame_length, write_frame

__all__ = [
    "codec",
    "errors",
    "frame",
    "ops",
    "FrameError",
    "ProtocolError",
    "RpcError",
    "check_hello",
    "check_hello_ack",
    "decode_array",
    "decode_error",
    "decode_payload",
    "decode_reply",
    "encode_array",
    "encode_error",
    "encode_payload",
    "encode_reply",
    "frame_payload",
    "read_frame_head",
    "read_frame_length",
    "write_frame",
]
