"""帧编解码（ADR-0041 D1）：`[u64 length][u32 op][payload]`，LE 逐字段（`struct` 显式格式）。

`length = op(4) + payload 字节数`。读方先看 8 字节 length 字段、再校验总长；本模块只处理完整
帧缓冲，不做 socket 读写（transport 归 M3）。
"""

from __future__ import annotations

import struct

from .errors import FrameError
from .ops import DEFAULT_MAX_FRAME_BYTES, FRAME_HEAD_BYTES, FRAME_LENGTH_BYTES, MIN_FRAME_LENGTH


def write_frame(
    op: int, payload: bytes | bytearray | memoryview, max_frame_bytes: int = DEFAULT_MAX_FRAME_BYTES
) -> bytes:
    """整帧编码；`length` 超过 max_frame_bytes 即拒。"""
    length = len(payload) + MIN_FRAME_LENGTH
    if length > max_frame_bytes:
        raise FrameError(f"待编码帧 length={length} 超过上限 {max_frame_bytes}")
    return struct.pack("<QI", length, op) + bytes(payload)


def read_frame_length(
    buffer: bytes | bytearray | memoryview, max_frame_bytes: int = DEFAULT_MAX_FRAME_BYTES
) -> int:
    """流式读取第一步：只解 8 字节 length 字段并校验 4 <= length <= cap。"""
    if len(buffer) < FRAME_LENGTH_BYTES:
        raise FrameError("帧前缀不足 8 字节（length 字段未读全）")
    (length,) = struct.unpack_from("<Q", buffer, 0)
    if length < MIN_FRAME_LENGTH:
        raise FrameError(f"帧 length={length} 小于 op 宽度（4）")
    if length > max_frame_bytes:
        raise FrameError(f"帧 length={length} 超过上限 {max_frame_bytes}")
    return length


def read_frame_head(
    buffer: bytes | bytearray | memoryview, max_frame_bytes: int = DEFAULT_MAX_FRAME_BYTES
) -> tuple[int, memoryview]:
    """整帧解码：返回 `(op, payload)`；半帧/尾随字节即 `FrameError`。"""
    length = read_frame_length(buffer, max_frame_bytes)
    if len(buffer) < FRAME_HEAD_BYTES:
        raise FrameError("帧前缀不足 12 字节（op 字段未读全）")
    (op,) = struct.unpack_from("<I", buffer, FRAME_LENGTH_BYTES)
    if len(buffer) != FRAME_LENGTH_BYTES + length:
        raise FrameError(
            f"帧长度与缓冲不符（半帧或尾随字节）：length={length}，缓冲 {len(buffer)} 字节"
        )
    return op, memoryview(buffer)[FRAME_HEAD_BYTES:]


def frame_payload(
    buffer: bytes | bytearray | memoryview, head: tuple[int, memoryview]
) -> memoryview:
    """`read_frame_head` 已校验的 payload 视图（不解码，供调用方转发）。"""
    return head[1]
