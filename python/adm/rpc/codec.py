"""payload codec（ADR-0041 D2 + 增补 A1）：msgpack 容器 + numpy 数组 ext 胶水。

与 C++ `src/rpc/codec.cpp` **逐字节镜像**。库只替代 payload 层：帧 `[u64 len][u32 op]`
（`frame.py`）、op 表（`ops.py`）、None 哨兵语义、错误协议仍手写。

wire 形态：

- per-op payload = 一个 msgpack **array**，元素按 `ops.REQUEST_SCHEMA`/`ops.REPLY_SCHEMA`
  冻结序排列（禁命名 map）；整数/浮点/str 用 msgpack 原生类型（**最小宽度**规则两侧一致）。
- None 哨兵 = msgpack `nil`；显式数组 = msgpack **ext type 0x01**，载荷
  `[u8 dtype][u8 depth][u8 flags][u8 reserved][u64 shape×depth][raw LE]`。
- 回复 = `[status, 回复字段…]`；`status != 0` 时为 `[status, message]`；ERROR 帧同形。

dtype_code：0=f64, 1=c128, 2=i32, 3=i64, 4=u8, 5=bool。raw 字节**显式小端**（禁主机序
`tobytes()`，一律先 `astype("<f8"/"<c16"/…)` 后再取字节）；C 连续要求保留（F-order 视图编码前
`ascontiguousarray` 物化，双布局行序置换归 M3 布局桥）。**禁 pickle**。
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import msgpack
import numpy as np

from . import ops
from .errors import ProtocolError

if TYPE_CHECKING:
    from numpy.typing import NDArray

#: 数组块的 msgpack ext type code（增补 A1：msgpack 无原生 numpy 类型 ⇒ 薄胶水）。
EXT_TYPE_ARRAY = 0x01

DTYPE_FLOAT64 = 0
DTYPE_COMPLEX128 = 1
DTYPE_INT32 = 2
DTYPE_INT64 = 3
DTYPE_UINT8 = 4
DTYPE_BOOL = 5

ARRAY_FLAG_CONTIGUOUS = 0x01
#: 数组块 ext 载荷的定长表头字节数：`[u8 dtype][u8 depth][u8 flags][u8 reserved]`。
ARRAY_HEADER_BYTES = 4
MAX_ARRAY_DEPTH = 8
MAX_RAGGED_ITEMS = 1 << 16

_DTYPE_SIZE = {0: 8, 1: 16, 2: 4, 3: 8, 4: 1, 5: 1}
_WIRE_DTYPE = {
    0: np.dtype("<f8"),
    1: np.dtype("<c16"),
    2: np.dtype("<i4"),
    3: np.dtype("<i8"),
    4: np.dtype("u1"),
    5: np.dtype("u1"),
}
_NATIVE_DTYPE = {
    0: np.dtype(np.float64),
    1: np.dtype(np.complex128),
    2: np.dtype(np.int32),
    3: np.dtype(np.int64),
    4: np.dtype(np.uint8),
    5: np.dtype(np.bool_),
}
_DTYPE_CODE = {dtype: code for code, dtype in _NATIVE_DTYPE.items()}

#: msgpack 解析失败（截断/格式错）与尾随字节（ExtraData 是 ValueError 子类）都归协议错误。
_UNPACK_ERRORS = (msgpack.exceptions.UnpackException, ValueError)


def _require_int(value: object, low: int, high: int, what: str) -> int:
    """整数域校验（`bool` 是 `int` 子类，必须显式排除）。"""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ProtocolError(f"{what} 需要整数（收到 {type(value).__name__}）")
    if value < low or value > high:
        raise ProtocolError(f"{what} 超出表示范围（{value}）")
    return value


def _require_real(value: object, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ProtocolError(f"{what} 需要实数（收到 {type(value).__name__}）")
    return float(value)


def _require_str(value: object, what: str) -> str:
    if not isinstance(value, str):
        raise ProtocolError(f"{what} 需要 str（收到 {type(value).__name__}）")
    return value


def _element_count(shape: Sequence[int], element: int) -> int:
    """shape 的元素数（含 0 维 = 1）；与 dtype 字节数相乘时先查溢出。"""
    count = 1
    for dim in shape:
        if dim == 0:
            return 0
        count *= int(dim)
    if count > np.iinfo(np.int64).max // max(element, 1):
        raise ProtocolError("数组 raw 字节数溢出")
    return count


def _array_body(value: NDArray[np.generic]) -> bytes:
    """数组块 ext 载荷：descriptor + 显式小端 raw（C 序物化，0 维数组保持 depth 0）。

    注意**不用 `np.ascontiguousarray` 求 shape**：它会把 0 维数组升成 1 维（numpy 文档行为），
    与 C++ 侧的 depth 0 语义漂移。F-order/非连续输入由 `tobytes(order="C")` 直接物化成 C 序。
    """
    array = np.asarray(value)
    code = _DTYPE_CODE.get(array.dtype)
    if code is None:
        raise ProtocolError(f"不支持的 dtype {array.dtype}（只收 f64/c128/i32/i64/u8/bool）")
    shape = tuple(int(dim) for dim in array.shape)
    if len(shape) > MAX_ARRAY_DEPTH:
        raise ProtocolError(f"数组维数 {len(shape)} 超过上限 {MAX_ARRAY_DEPTH}")
    element = _DTYPE_SIZE[code]
    raw = array.astype(_WIRE_DTYPE[code], copy=False).tobytes(order="C")
    expected = _element_count(shape, element) * element
    if len(raw) != expected:
        raise ProtocolError(f"数组 raw 字节数 {len(raw)} 与 dtype/shape {expected} 不符")
    header = bytes([code, len(shape), ARRAY_FLAG_CONTIGUOUS, 0])
    return header + b"".join(int(dim).to_bytes(8, "little") for dim in shape) + raw


def _parse_array_body(body: bytes) -> NDArray[np.generic]:
    """ext 载荷解析：先校验 descriptor 与字节数，通过后才取数（不 OOM）。"""
    if len(body) < ARRAY_HEADER_BYTES:
        raise ProtocolError(f"数组块 ext 载荷不足 {ARRAY_HEADER_BYTES} 字节表头")
    code, depth, flags, reserved = body[0], body[1], body[2], body[3]
    if code not in _DTYPE_SIZE:
        raise ProtocolError(f"未知 dtype_code {code}")
    if depth > MAX_ARRAY_DEPTH:
        raise ProtocolError(f"数组维数 {depth} 超过上限 {MAX_ARRAY_DEPTH}")
    if flags != ARRAY_FLAG_CONTIGUOUS:
        raise ProtocolError("数组必须 C 连续（flags 只能为 1）")
    if reserved != 0:
        raise ProtocolError("数组块描述符 reserved 必须为 0")
    if len(body) - ARRAY_HEADER_BYTES < 8 * depth:
        raise ProtocolError("数组块 shape 截断")
    element = _DTYPE_SIZE[code]
    shape = tuple(
        int.from_bytes(body[4 + 8 * index : 12 + 8 * index], "little") for index in range(depth)
    )
    count = _element_count(shape, element)
    if len(body) - ARRAY_HEADER_BYTES - 8 * depth != count * element:
        raise ProtocolError(f"数组块 raw 字节数与 dtype/shape 不符（{len(body)} 字节载荷）")
    wire = np.frombuffer(
        body, dtype=_WIRE_DTYPE[code], count=count, offset=ARRAY_HEADER_BYTES + 8 * depth
    )
    return wire.astype(_NATIVE_DTYPE[code], copy=True).reshape(shape)


def _object_array(item: object, what: str) -> NDArray[np.generic]:
    if not isinstance(item, msgpack.ExtType):
        raise ProtocolError(f"{what} 需要 msgpack ext，收到 {type(item).__name__}")
    if item.code != EXT_TYPE_ARRAY:
        raise ProtocolError(f"{what} 的 ext type {item.code} 未登记")
    return _parse_array_body(item.data)


def _array_ext(value: object) -> msgpack.ExtType:
    if not isinstance(value, np.ndarray):
        value = np.asarray(value)
    return msgpack.ExtType(EXT_TYPE_ARRAY, _array_body(value))


def encode_array(value: NDArray[np.generic]) -> bytes:
    """单个数组块的 msgpack 字节（= ext type 0x01 对象；F-order 视图在此物化）。"""
    return msgpack.packb(_array_ext(value), use_bin_type=True)


def decode_array(
    buffer: bytes | bytearray | memoryview, offset: int = 0
) -> tuple[NDArray[np.generic], int]:
    """从 `offset` 解一个数组块，返回 `(numpy 数组, 新 offset)`；尾随字节留给调用方。"""
    item, consumed = _unpack_one(buffer, offset)
    return _object_array(item, "数组块"), offset + consumed


def _unpack_one(
    buffer: bytes | bytearray | memoryview, offset: int = 0
) -> tuple[object, int]:
    """解一个 msgpack 对象并返回已消费字节数（容忍尾随字节，供 offset 复用）。"""
    view = memoryview(buffer)
    if offset >= len(view):
        raise ProtocolError(f"payload 截断：偏移 {offset} 处无可解字节")
    unpacker = msgpack.Unpacker(raw=False, strict_map_key=False, max_buffer_size=0)
    unpacker.feed(bytes(view[offset:]))
    try:
        item = unpacker.unpack()
    except _UNPACK_ERRORS as error:
        raise ProtocolError(f"msgpack 解析失败：{error}") from None
    return item, unpacker.tell()


def _unpack_payload(payload: bytes | bytearray | memoryview, what: str) -> list[object]:
    """解一个 msgpack array 并要求 payload 无尾随字节。"""
    try:
        value = msgpack.unpackb(bytes(payload), raw=False, strict_map_key=False)
    except _UNPACK_ERRORS as error:
        raise ProtocolError(f"{what} msgpack 解析失败：{error}") from None
    if type(value) is not list:
        raise ProtocolError(f"{what} 需要 msgpack array，收到 {type(value).__name__}")
    return value


def _encode_field(kind: str, value: object) -> object:
    """payload 字段 → msgpack 原生对象（整数取最小宽度，两侧规则一致）。"""
    if kind == ops.U16:
        return _require_int(value, 0, 0xFFFF, "u16 字段")
    if kind == ops.U32:
        return _require_int(value, 0, 0xFFFFFFFF, "u32 字段")
    if kind == ops.U64:
        return _require_int(value, 0, 2**63 - 1, "u64 字段（codec 只承载 ≤2^63-1）")
    if kind == ops.I32:
        return _require_int(value, -(2**31), 2**31 - 1, "i32 字段")
    if kind == ops.F64:
        return _require_real(value, "f64 字段")
    if kind == ops.STRING:
        return str(value)
    if kind == ops.ARRAY:
        return _array_ext(value)
    if kind == ops.OPTIONAL_ARRAY:
        return None if value is None else _array_ext(value)
    if kind == ops.RAGGED:
        items = list(value)  # type: ignore[call-overload]
        if len(items) > MAX_RAGGED_ITEMS:
            raise ProtocolError(f"ragged 项数超过上限 {MAX_RAGGED_ITEMS}")
        return [_array_ext(item) for item in items]
    if kind == ops.SEQUENCE:
        return _sequence_items(value)
    if kind == ops.RESULTS:
        return _result_items(value)
    raise ProtocolError(f"未知字段种类 {kind!r}")


def _decode_field(kind: str, item: object) -> object:
    """msgpack 对象 → payload 字段（类型不符即协议错误）。"""
    if kind == ops.U16:
        return _require_int(item, 0, 0xFFFF, "u16 字段")
    if kind == ops.U32:
        return _require_int(item, 0, 0xFFFFFFFF, "u32 字段")
    if kind == ops.U64:
        return _require_int(item, 0, 2**63 - 1, "u64 字段（codec 只承载 ≤2^63-1）")
    if kind == ops.I32:
        return _require_int(item, -(2**31), 2**31 - 1, "i32 字段")
    if kind == ops.F64:
        return _require_real(item, "f64 字段")
    if kind == ops.STRING:
        return _require_str(item, "str 字段")
    if kind == ops.ARRAY:
        return _object_array(item, "array 字段")
    if kind == ops.OPTIONAL_ARRAY:
        return None if item is None else _object_array(item, "optional_array 字段")
    if kind == ops.RAGGED:
        if type(item) is not list:
            raise ProtocolError(f"ragged 字段需要 msgpack array，收到 {type(item).__name__}")
        if len(item) > MAX_RAGGED_ITEMS:
            raise ProtocolError(f"ragged 项数超过上限 {MAX_RAGGED_ITEMS}")
        return [_object_array(element, "ragged 项") for element in item]
    if kind == ops.SEQUENCE:
        return _decode_sequence_items(item)
    if kind == ops.RESULTS:
        return _decode_result_items(item)
    raise ProtocolError(f"未知字段种类 {kind!r}")


#: 序列/结果字段项数上限（与 C++ `MAX_SEQUENCE_ITEMS` 一致；先校验后分配，防病态 count）。
MAX_SEQUENCE_ITEMS = 1 << 16


def _sequence_items(value: object) -> list[list[object]]:
    """SEQUENCE 字段 → msgpack 原生嵌套数组（逐项 ``[op, bin payload]``）。"""
    if not isinstance(value, (list, tuple)):
        raise ProtocolError(f"SEQUENCE 字段需要 [op, payload] 列表（收到 {type(value).__name__}）")
    if len(value) > MAX_SEQUENCE_ITEMS:
        raise ProtocolError(f"SEQUENCE 项数超过上限 {MAX_SEQUENCE_ITEMS}")
    items: list[list[object]] = []
    for item in value:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ProtocolError("SEQUENCE 项需要 [op, payload] 两元素")
        op, payload = item
        op = _require_int(op, 0, 0xFFFFFFFF, "序列子 op")
        if not isinstance(payload, (bytes, bytearray, memoryview)):
            raise ProtocolError(f"序列子 payload 需要 bytes（收到 {type(payload).__name__}）")
        items.append([op, bytes(payload)])
    return items


def _decode_sequence_items(value: object) -> list[tuple[int, bytes]]:
    """msgpack 嵌套数组 → SEQUENCE 字段值 ``[(op, payload), ...]``。"""
    if type(value) is not list:
        raise ProtocolError(f"SEQUENCE 字段需要 msgpack array，收到 {type(value).__name__}")
    if len(value) > MAX_SEQUENCE_ITEMS:
        raise ProtocolError(f"SEQUENCE 项数超过上限 {MAX_SEQUENCE_ITEMS}")
    calls: list[tuple[int, bytes]] = []
    for item in value:
        if type(item) is not list or len(item) != 2:
            raise ProtocolError("SEQUENCE 项需要 [op, payload] 两元素 msgpack array")
        op = _require_int(item[0], 0, 0xFFFFFFFF, "序列子 op")
        payload = item[1]
        if not isinstance(payload, bytes):
            raise ProtocolError("序列子 payload 需要 msgpack bin")
        calls.append((op, payload))
    return calls


def _result_items(value: object) -> list[bytes]:
    """RESULTS 字段 → msgpack 原生 bin 列表（逐项子回复 payload）。"""
    if not isinstance(value, (list, tuple)):
        raise ProtocolError(f"RESULTS 字段需要 bytes 列表（收到 {type(value).__name__}）")
    if len(value) > MAX_SEQUENCE_ITEMS:
        raise ProtocolError(f"RESULTS 项数超过上限 {MAX_SEQUENCE_ITEMS}")
    results: list[bytes] = []
    for item in value:
        if not isinstance(item, (bytes, bytearray, memoryview)):
            raise ProtocolError(f"RESULTS 项需要 bytes（收到 {type(item).__name__}）")
        results.append(bytes(item))
    return results


def _decode_result_items(value: object) -> list[bytes]:
    """msgpack bin 列表 → RESULTS 字段值 ``[sub_reply, ...]``。"""
    if type(value) is not list:
        raise ProtocolError(f"RESULTS 字段需要 msgpack array，收到 {type(value).__name__}")
    if len(value) > MAX_SEQUENCE_ITEMS:
        raise ProtocolError(f"RESULTS 项数超过上限 {MAX_SEQUENCE_ITEMS}")
    results: list[bytes] = []
    for item in value:
        if not isinstance(item, bytes):
            raise ProtocolError("RESULTS 项需要 msgpack bin")
        results.append(item)
    return results


def encode_sequence(calls: Sequence[tuple[int, bytes]]) -> bytes:
    """SEQUENCE 字段的独立 msgpack 编码：``[[op, sub_payload], ...]`` → bytes。

    ``sub_payload`` 是该子 op 的**完整请求 payload 字节**（= 单发一次该请求时
    ``encode_payload(op, fields)`` 的结果）；与 C++ ``encode_sequence`` 逐字节镜像。
    """
    return _pack(_sequence_items(calls))


def decode_sequence(data: bytes | bytearray | memoryview) -> list[tuple[int, bytes]]:
    """``encode_sequence`` 的逆：msgpack 字节 → ``[(op, sub_payload), ...]``。"""
    return _decode_sequence_items(_unpack_payload(data, "序列"))


def encode_sequence_results(results: Sequence[bytes]) -> bytes:
    """RESULTS 字段的独立 msgpack 编码：``[sub_reply, ...]`` → bytes（子回复完整 payload 字节）。"""
    return _pack(_result_items(results))


def decode_sequence_results(data: bytes | bytearray | memoryview) -> list[bytes]:
    """``encode_sequence_results`` 的逆：msgpack 字节 → ``[sub_reply, ...]``。"""
    return _decode_result_items(_unpack_payload(data, "序列回复"))


def _schema_for(schema: dict[int, tuple[str, ...]], op: int) -> tuple[str, ...]:
    if ops.is_reply_op(op):
        raise ProtocolError("回复帧请用 encode_reply/decode_reply")
    if op not in schema:
        raise ProtocolError(f"未知 op 0x{op:08x}")
    return schema[op]


def _pack(items: Sequence[object]) -> bytes:
    return msgpack.packb(list(items), use_bin_type=True)


def encode_payload(op: int, fields: Sequence[object]) -> bytes:
    """请求/控制帧 payload：per-op 定序 msgpack array。"""
    schema = _schema_for(ops.REQUEST_SCHEMA, op)
    if len(fields) != len(schema):
        raise ProtocolError(f"payload 字段数不符：schema {len(schema)}，收到 {len(fields)}")
    return _pack([_encode_field(kind, value) for kind, value in zip(schema, fields, strict=True)])


def decode_payload(op: int, payload: bytes | bytearray | memoryview) -> list[object]:
    """请求/控制帧 payload：per-op 定序解码；元素数/类型/尾随字节不符即报错。"""
    schema = _schema_for(ops.REQUEST_SCHEMA, op)
    items = _unpack_payload(payload, "payload")
    if len(items) != len(schema):
        raise ProtocolError(f"payload 元素数不符：schema {len(schema)}，收到 {len(items)}")
    return [
        _decode_field(kind, item) for kind, item in zip(schema, items, strict=True)
    ]


def encode_reply(
    request_op: int, status: int, fields: Sequence[object] = (), message: str = ""
) -> bytes:
    """回复 payload：`[status, 回复字段…]`；status != 0 且无字段时改为 `[status, message]`。

    核状态码（`DavidsonStatus.NOT_CONVERGED` 等，非 0 且 ≤ KERNEL_STATUS_MAX）可以携带结果
    字段：`status != 0` + 字段齐 = 核结果态（无 message）；`status != 0` + 空字段 = 语义拒绝/
    错误文案（`[status, message]`）。两者在线上按「有无结果字段」消歧。
    """
    if ops.is_reply_op(request_op) or request_op < ops.OP_INIT:
        raise ProtocolError("回复信封只用于生命周期/热点/数据请求 op（控制帧不走回复位）")
    schema = _schema_for(ops.REPLY_SCHEMA, request_op)
    status_code = _require_int(status, 0, 0xFFFFFFFF, "status")
    if status_code != 0 and len(fields) == 0:
        return _pack([status_code, str(message)])
    if message:
        raise ProtocolError("非 0 状态带结果字段或 0 状态时不得带 message")
    if len(fields) != len(schema):
        raise ProtocolError(f"回复字段数不符：schema {len(schema)}，收到 {len(fields)}")
    return _pack(
        [status_code]
        + [_encode_field(kind, value) for kind, value in zip(schema, fields, strict=True)]
    )


def decode_reply(
    request_op: int, payload: bytes | bytearray | memoryview
) -> tuple[int, list[object], str]:
    """回复 payload 解码：返回 `(status, fields, message)`。

    `status != 0` 时：`[status, message]`（两元素且次元素 str）= 错误/拒绝（fields 空）；
    `[status, 字段…]`（schema+1 元素）= 核结果态（如 NOT_CONVERGED 带 converged/niter/残差）。
    """
    if ops.is_reply_op(request_op) or request_op < ops.OP_INIT:
        raise ProtocolError("回复信封只用于生命周期/热点/数据请求 op（控制帧不走回复位）")
    schema = _schema_for(ops.REPLY_SCHEMA, request_op)
    items = _unpack_payload(payload, "回复 payload")
    if not items:
        raise ProtocolError("回复 payload 需要非空 msgpack array（首元素 = status）")
    status = _require_int(items[0], 0, 0xFFFFFFFF, "回复 status")
    if status != 0:
        if len(items) == 2 and isinstance(items[1], str):
            return status, [], _require_str(items[1], "回复 message")
        if len(items) != len(schema) + 1:
            raise ProtocolError(
                "status != 0 的回复必须是 [status, message] 两元素或 status+结果字段"
            )
        return status, [
            _decode_field(kind, item) for kind, item in zip(schema, items[1:], strict=True)
        ], ""
    if len(items) != len(schema) + 1:
        raise ProtocolError(
            f"回复元素数不符：schema {len(schema)} + status，收到 {len(items)}"
        )
    return status, [
        _decode_field(kind, item) for kind, item in zip(schema, items[1:], strict=True)
    ], ""


def encode_error(status: int, message: str) -> bytes:
    """ERROR 控制帧 payload：`[status, message]`（status 必须非 0）。"""
    if status == 0:
        raise ProtocolError("ERROR 控制帧的 status 必须非 0")
    return _pack([_require_int(status, 1, 0xFFFFFFFF, "status"), str(message)])


def decode_error(payload: bytes | bytearray | memoryview) -> tuple[int, str]:
    """ERROR 控制帧 payload 解码：返回 `(status, message)`。"""
    items = _unpack_payload(payload, "ERROR payload")
    if len(items) != 2:
        raise ProtocolError("ERROR payload 必须是 [status, message] 两元素 msgpack array")
    return _require_int(items[0], 0, 0xFFFFFFFF, "ERROR status"), _require_str(
        items[1], "ERROR message"
    )


def check_hello(fields: Sequence[object]) -> None:
    """HELLO 语义校验：magic / protocol_version / endian_marker 不符即报错。"""
    if len(fields) != 3:
        raise ProtocolError("HELLO payload 形状不符")
    magic, version, endian = fields
    if _require_int(magic, 0, 0xFFFFFFFF, "HELLO magic") != ops.MAGIC:
        raise ProtocolError(f"HELLO magic 不符（0x{int(magic):08x}）")  # type: ignore[call-overload]
    if _require_int(version, 0, 0xFFFFFFFF, "HELLO protocol_version") != ops.VERSION:
        raise ProtocolError(f"HELLO protocol_version 不符（{int(version)}）")  # type: ignore[call-overload]
    if _require_int(endian, 0, 0xFFFF, "HELLO endian_marker") != ops.ENDIAN_MARKER:
        raise ProtocolError("HELLO endian_marker 不符（对端字节序不是 LE）")


def check_hello_ack(fields: Sequence[object]) -> None:
    """HELLO_ACK 语义校验：version 匹配、nrank ≥ 1、server_flags 无未知位。"""
    if len(fields) != 4:
        raise ProtocolError("HELLO_ACK payload 形状不符")
    version, nrank, server_flags, server_version = fields
    if _require_int(version, 0, 0xFFFFFFFF, "HELLO_ACK version") != ops.VERSION:
        raise ProtocolError(f"HELLO_ACK version 不符（{int(version)}）")  # type: ignore[call-overload]
    if _require_int(nrank, 1, 0xFFFFFFFF, "HELLO_ACK nrank") < 1:
        raise ProtocolError(f"HELLO_ACK nrank 非法（{int(nrank)}）")  # type: ignore[call-overload]
    flags = _require_int(server_flags, 0, 0xFFFFFFFF, "HELLO_ACK server_flags")
    if flags & ~ops.SERVER_FLAG_ENDIAN_MARKER:
        raise ProtocolError(f"HELLO_ACK server_flags 含未知位（0x{flags:08x}）")
    _require_str(server_version, "HELLO_ACK server_version")
