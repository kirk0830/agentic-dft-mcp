"""M1 G2/G3/G4 门（Python 半边）：msgpack codec 与 C++ 侧逐字节镜像。

四类判据：

1. **语料哈希**：`tests/data/rpc_frames/manifest.txt` 的 `sha256` 必须真断言（V1：审计发现
   旧版只解析不比对），并检查目录里没有孤儿 fixture。
2. **镜像**：对每条 golden 帧做「decode → 期望值比对 → re-encode → 逐字节比对」。
3. **跨语言 echo**：Python 编的帧交给 C++ `tests/rpc_frame_echo`（decode → re-encode）往返，
   逐字节必须不变；反向再让 Python 解 C++ 的输出并重编码，同样不变。M1 禁改 bindings，
   故走独立 exe + 文件交换（M2 之前没有别的方式跨语言验证 wire）。
4. **性质/边界**：固定种子随机数组/标量/ragged/None 往返逐字节稳定；F-order 视图物化、
   complex128 interleaved、显式 LE raw、msgpack 标量大端、以及各类畸形载荷的错误类型。
"""

from __future__ import annotations

import hashlib
import os
import struct
import subprocess
from pathlib import Path

import msgpack
import numpy as np
import pytest

from adm import rpc
from adm.rpc import codec, ops

FRAME_DIR = Path(__file__).resolve().parents[1] / "data" / "rpc_frames"
MANIFEST = FRAME_DIR / "manifest.txt"

_EXPECT_DTYPE = {
    "float64": np.float64,
    "complex128": np.complex128,
    "int32": np.int32,
    "int64": np.int64,
    "uint8": np.uint8,
    "bool": np.bool_,
}


# ---- manifest 解析（与 tests/rpc_codec_test.cpp 的解析规则一致） --------------------
def _expect_array(tokens: list[str]) -> dict:
    dtype, depth = tokens[0], int(tokens[1])
    shape = tuple(int(token) for token in tokens[2 : 2 + depth])
    rest = tokens[2 + depth :]
    if dtype == "complex128":
        flat = [complex(float(rest[index]), float(rest[index + 1])) for index in range(0, len(rest), 2)]
    elif dtype == "float64":
        flat = [float(token) for token in rest]
    else:
        flat = [int(token) for token in rest]
    values = np.array(flat, dtype=_EXPECT_DTYPE[dtype]).reshape(shape)
    return {"dtype": dtype, "shape": shape, "values": values}


def _expect_field(tokens: list[str]) -> tuple[str, object]:
    kind = tokens[0]
    if kind == "str":
        return kind, " ".join(tokens[1:])
    if kind in ("array", "optional_array"):
        return kind, _expect_array(tokens[1:])
    if kind == "optional_none":
        return kind, None
    if kind == "ragged":
        return kind, {"count": int(tokens[1]), "items": []}
    if kind in ("sequence", "results"):
        return kind, {"count": int(tokens[1]), "items": []}
    if kind == "f64":
        return kind, float(tokens[1])
    return kind, int(tokens[1])


def _payload_of_blob(token: str) -> bytes:
    """manifest 的 blob 十六进制串（``-`` = 空字节块）。"""
    return b"" if token == "-" else bytes.fromhex(token)


def _parse_manifest() -> list[dict]:
    cases: list[dict] = []
    current: dict | None = None
    for line in MANIFEST.read_text(encoding="utf-8").splitlines():
        tokens = line.split()
        if not tokens or tokens[0].startswith("#"):
            continue
        head = tokens[0]
        if head == "version":
            continue
        if head == "case":
            current = {"name": tokens[1], "fields": [], "status": 0, "message": ""}
            continue
        if head == "end":
            assert current is not None
            for kind, value in current["fields"]:
                if kind in ("ragged", "sequence", "results"):
                    assert value["count"] == len(value["items"]), (
                        f"{current['name']} 的 {kind} declared count 与 item 条目数不符"
                    )
            cases.append(current)
            current = None
            continue
        assert current is not None, f"case 之外出现字段行: {line}"
        if head == "op":
            current["op"] = int(tokens[1], 16)
        elif head == "kind":
            current["kind"] = tokens[1]
        elif head == "status":
            current["status"] = int(tokens[1])
        elif head == "message":
            current["message"] = " ".join(tokens[1:])
        elif head == "file":
            current["file"] = tokens[1]
        elif head == "sha256":
            current["sha256"] = tokens[1]
        elif head == "field":
            current["fields"].append(_expect_field(tokens[1:]))
        elif head == "item":
            # 与 C++ 侧解析规则一致：item 只能跟随 ragged 字段，且 declared count 必须与条目数相等。
            assert current["fields"], f"item 出现在 field 之前: {line}"
            last_kind, last_value = current["fields"][-1]
            assert last_kind == "ragged", f"item 只能跟随 ragged 字段: {line}"
            last_value["items"].append(_expect_array(tokens[1:]))
        elif head == "blob":
            # wave-17：blob 只跟随 sequence（<op 十六进制> <payload 十六进制>）或 results（<reply 十六进制>）。
            assert current["fields"], f"blob 出现在 field 之前: {line}"
            last_kind, last_value = current["fields"][-1]
            if last_kind == "sequence":
                last_value["items"].append(
                    (int(tokens[1], 16), _payload_of_blob(tokens[2] if len(tokens) > 2 else "-"))
                )
            elif last_kind == "results":
                last_value["items"].append(_payload_of_blob(tokens[1] if len(tokens) > 1 else "-"))
            else:
                raise AssertionError(f"blob 只能跟随 sequence/results 字段: {line}")
        else:
            raise AssertionError(f"未识别行: {line}")
    return cases


CASES = _parse_manifest()


def _assert_array(expected: dict, actual: object) -> None:
    assert isinstance(actual, np.ndarray), f"应为 numpy 数组，收到 {type(actual).__name__}"
    assert actual.dtype == np.dtype(_EXPECT_DTYPE[expected["dtype"]]), actual.dtype
    assert actual.shape == expected["shape"], (actual.shape, expected["shape"])
    np.testing.assert_array_equal(actual, expected["values"])


def _assert_fields(expected: list[tuple[str, object]], actual: list[object]) -> None:
    assert len(actual) == len(expected)
    for (kind, want), got in zip(expected, actual, strict=True):
        if kind in ("array", "optional_array"):
            _assert_array(want, got)  # type: ignore[arg-type]
        elif kind == "optional_none":
            assert got is None, got
        elif kind == "ragged":
            assert isinstance(got, list) and len(got) == want["count"], (type(got), want)  # type: ignore[index]
            for single, item in zip(got, want["items"], strict=True):  # type: ignore[index]
                _assert_array(item, single)
        elif kind == "sequence":
            assert isinstance(got, list) and len(got) == want["count"], (type(got), want)  # type: ignore[index]
            assert [(int(op), bytes(payload)) for op, payload in got] == want["items"], (got, want)  # type: ignore[index]
        elif kind == "results":
            assert isinstance(got, list) and len(got) == want["count"], (type(got), want)  # type: ignore[index]
            assert [bytes(item) for item in got] == want["items"], (got, want)  # type: ignore[index]
        elif kind == "f64":
            assert isinstance(got, float) and got == want, (got, want)
        elif kind == "str":
            assert got == want, (got, want)
        else:
            assert isinstance(got, int) and got == want, (got, want)


def _frame_op(case: dict) -> int:
    if case["kind"] == "reply":
        return ops.reply_op(case["op"])
    if case["kind"] == "error":
        return ops.OP_ERROR
    return case["op"]


def _reencode(case: dict) -> bytes:
    frame = (FRAME_DIR / case["file"]).read_bytes()
    op, payload = rpc.read_frame_head(frame)
    assert op == _frame_op(case)
    if case["kind"] == "request":
        fields = rpc.decode_payload(case["op"], payload)
        _assert_fields(case["fields"], fields)
        return frame, op, rpc.encode_payload(case["op"], fields)
    if case["kind"] == "reply":
        status, fields, message = rpc.decode_reply(case["op"], payload)
        assert status == case["status"] and message == case["message"]
        if case["fields"]:
            _assert_fields(case["fields"], fields)
        else:
            assert fields == []
        return frame, op, rpc.encode_reply(case["op"], status, fields, message)
    status, message = rpc.decode_error(payload)
    assert status == case["status"] and message == case["message"]
    return frame, op, rpc.encode_error(status, message)


# ---- G2① 语料哈希 + 覆盖 ----------------------------------------------------------
def test_manifest_digests_match_files() -> None:
    assert CASES, "manifest 为空"
    for case in CASES:
        payload = (FRAME_DIR / case["file"]).read_bytes()
        assert len(case["sha256"]) == 64
        assert hashlib.sha256(payload).hexdigest() == case["sha256"], case["name"]


def test_manifest_covers_every_fixture() -> None:
    registered = {case["file"] for case in CASES}
    on_disk = {path.name for path in FRAME_DIR.glob("*.bin")}
    assert on_disk == registered, f"孤儿 fixture: {sorted(on_disk - registered)}"


# ---- G2② 镜像：decode 值比对 + encode 逐字节比对 -----------------------------------
@pytest.mark.parametrize("case", CASES, ids=[case["name"] for case in CASES])
def test_golden_roundtrip(case: dict) -> None:
    frame, op, payload = _reencode(case)
    assert payload == bytes(rpc.read_frame_head(frame)[1]), f"{case['name']} 重编码漂移"
    assert rpc.write_frame(op, payload) == frame, f"{case['name']} 整帧漂移"


def test_hello_semantics_accept_golden() -> None:
    for case in CASES:
        op, payload = rpc.read_frame_head((FRAME_DIR / case["file"]).read_bytes())
        if op == ops.OP_HELLO:
            rpc.check_hello(rpc.decode_payload(op, payload))
        elif op == ops.OP_HELLO_ACK:
            rpc.check_hello_ack(rpc.decode_payload(op, payload))


# ---- G2③ 跨语言 echo --------------------------------------------------------------
def _echo_binary() -> Path | None:
    override = os.environ.get("ADM_RPC_ECHO")
    if override:
        path = Path(override)
        return path if path.is_file() else None
    root = Path(__file__).resolve().parents[2]
    # 工作区可能有多个历史 build*/ 目录：取最新 mtime 的 echo（旧构建缺新 op 的 schema）。
    candidates = [path for path in root.glob("build*/tests/rpc_frame_echo") if path.is_file()]
    if not candidates:
        return None
    return max(candidates, key=lambda path: path.stat().st_mtime)


ECHO = _echo_binary()


def _run_echo(frame: bytes, work: Path) -> bytes:
    source, target = work / "in.bin", work / "out.bin"
    source.write_bytes(frame)
    completed = subprocess.run(  # noqa: S603 - 路径来自本仓库构建目录
        [str(ECHO), str(source), str(target)], capture_output=True, check=False
    )
    assert completed.returncode == 0, completed.stderr.decode(errors="replace")
    return target.read_bytes()


@pytest.mark.skipif(ECHO is None, reason="未找到 rpc_frame_echo（先构建 C++ 侧）")
@pytest.mark.parametrize("case", CASES, ids=[case["name"] for case in CASES])
def test_cross_language_echo(case: dict, tmp_path: Path) -> None:
    frame = (FRAME_DIR / case["file"]).read_bytes()
    echoed = _run_echo(frame, tmp_path)
    assert echoed == frame, f"{case['name']} 经 C++ 往返后漂移"
    # 反向：Python 解 C++ 的输出并重编码，仍须与原帧逐字节一致。
    _, op, payload = _reencode(case)
    echoed_op, echoed_payload = rpc.read_frame_head(echoed)
    assert echoed_op == op
    assert rpc.write_frame(op, payload) == frame
    assert bytes(echoed_payload) == payload


def test_prepare_box_cache_request_roundtrip_and_echo(tmp_path: Path) -> None:
    """ADR-0085 D4/D8：OP_PREPARE_BOX_CACHE 12 项 payload（尾部 box_points/box_refine/锚中心）往返。"""
    fields: list[object] = [
        np.array([0], dtype=np.int32),
        np.array([2.5], dtype=np.float64),
        np.array([0, 4], dtype=np.int64),
        [np.array([1.0, 2.0]), np.array([1.0])],
        [np.array([1.5, 2.5]), np.array([0.5])],
        123456789,
        987654321,
        15.0,
        np.array([0.75], dtype=np.float64),
        np.arange(6, dtype=np.float64) * 0.5,
        2,
        np.array([4.0, 4.0, 4.0], dtype=np.float64),
    ]
    op = int(ops.OP_PREPARE_BOX_CACHE)
    payload = rpc.encode_payload(op, fields)
    decoded = rpc.decode_payload(op, payload)
    assert len(decoded) == 12
    for position, (want, got) in enumerate(zip(fields, decoded, strict=True)):
        if isinstance(want, np.ndarray):
            np.testing.assert_array_equal(got, want)
        elif isinstance(want, list):
            assert len(got) == len(want)
            for item, value in zip(want, got, strict=True):
                np.testing.assert_array_equal(value, item)
        else:
            assert got == want, (position, got, want)
    frame = rpc.write_frame(op, payload)
    if ECHO is not None:
        echoed = _run_echo(frame, tmp_path)
        assert echoed == frame, "OP_PREPARE_BOX_CACHE 经 C++ echo 往返后漂移"


# ---- G3 布局：ext 头 / 显式 LE / complex interleaved -------------------------------
def test_array_ext_layout_is_explicit_le() -> None:
    block = np.array([1.0, -2.5], dtype=np.float64)
    encoded = rpc.encode_array(block)
    body = struct.pack("<4B", codec.DTYPE_FLOAT64, 1, codec.ARRAY_FLAG_CONTIGUOUS, 0)
    body += struct.pack("<Q", 2) + block.astype("<f8").tobytes()
    assert encoded == msgpack.packb(msgpack.ExtType(codec.EXT_TYPE_ARRAY, body))


def test_complex128_wire_is_interleaved() -> None:
    encoded = rpc.encode_array(np.array([1.0 - 2.0j], dtype=np.complex128))
    assert encoded[-16:] == struct.pack("<dd", 1.0, -2.0), "complex128 必须 interleaved re/im"
    decoded, offset = rpc.decode_array(encoded)
    assert offset == len(encoded)
    assert decoded[0] == 1.0 - 2.0j


def test_msgpack_scalars_are_big_endian() -> None:
    # msgpack 规范：多字节标量大端。且 msgpack-c 会把「整数值浮点」压成整数，Python 不会，
    # 故 f64 字段必须恒为 0xcb + big-endian（volume=512.0 是历史踩坑点）。
    payload = rpc.encode_reply(
        ops.OP_FETCH_METADATA,
        0,
        [4, 4, 5, 512.0, 1, 8, 2, 4, 5, 60, 2, 2, 31,
         np.array([5, 5], dtype=np.int32), np.array([60], dtype=np.int32)],
    )
    assert b"\xcb" + struct.pack(">d", 512.0) in payload


def test_f_order_view_is_materialized() -> None:
    psi = np.array([[1.0 + 0.5j, -2.0 + 0.25j], [0.5 + 0.0j, 3.0 - 2.5j]])
    forder = np.asfortranarray(psi)
    assert not forder.flags["C_CONTIGUOUS"]
    assert rpc.encode_array(forder) == rpc.encode_array(psi)
    decoded, _ = rpc.decode_array(rpc.encode_array(forder))
    np.testing.assert_array_equal(decoded, psi)
    assert decoded.flags["C_CONTIGUOUS"]


def test_g_to_grid_explicit_arrays() -> None:
    field_g = np.array([0.5 + 0.5j, -2.0j])
    field_grid = np.array([1.0, -1.0, 0.25 + 0.75j])
    payload = rpc.encode_payload(ops.OP_G_TO_GRID, [field_g, field_grid])
    # per-op payload 必须是 msgpack **array**（定序），不得是命名 map。
    assert payload[0] & 0xF0 == 0x90
    fields = rpc.decode_payload(ops.OP_G_TO_GRID, payload)
    np.testing.assert_array_equal(fields[0], field_g)
    np.testing.assert_array_equal(fields[1], field_grid)
    assert rpc.encode_payload(ops.OP_G_TO_GRID, fields) == payload


# ---- 性质/边界 -------------------------------------------------------------------
def _random_block(rng: np.random.Generator) -> np.ndarray:
    dtype = rng.choice([np.float64, np.complex128, np.int32, np.int64, np.uint8, np.bool_])
    shape = tuple(int(dim) for dim in rng.integers(0, 4, size=int(rng.integers(0, 4))))
    size = int(np.prod(shape, dtype=np.int64)) if shape else 1
    if np.issubdtype(dtype, np.floating):
        return rng.integers(-1000, 1000, size=size).astype(dtype) / 8.0
    if np.issubdtype(dtype, np.complexfloating):
        real = rng.integers(-1000, 1000, size=size) / 8.0
        imag = rng.integers(-1000, 1000, size=size) / 8.0
        return (real + 1j * imag).astype(dtype)
    if dtype is np.bool_:
        return rng.integers(0, 2, size=size).astype(dtype)
    return rng.integers(-100, 100, size=size).astype(dtype)


def test_random_roundtrip_is_byte_stable() -> None:
    rng = np.random.default_rng(20261209)
    for _ in range(200):
        block = _random_block(rng)
        encoded = rpc.encode_array(block)
        decoded, offset = rpc.decode_array(encoded)
        assert offset == len(encoded)
        np.testing.assert_array_equal(decoded, block.reshape(-1) if block.ndim else block)
        assert rpc.encode_array(decoded) == encoded


def test_random_optional_and_scalar_roundtrip() -> None:
    rng = np.random.default_rng(7)
    for trial in range(120):
        psi = _random_block(rng) if trial % 2 else None
        result = _random_block(rng) if trial % 3 else None
        fields = [trial % 2, psi, result]
        payload = rpc.encode_payload(ops.OP_HPSI, fields)
        decoded = rpc.decode_payload(ops.OP_HPSI, payload)
        assert rpc.encode_payload(ops.OP_HPSI, decoded) == payload
        assert (decoded[1] is None) == (psi is None)
        assert (decoded[2] is None) == (result is None)


def test_zero_dim_and_empty_arrays() -> None:
    # 0 维 = depth 0（scalar）；空数组 = shape (0,)。两者都不能被 numpy 的升维行为改写。
    for block in (np.array(3, dtype=np.int32), np.array([], dtype=np.int32)):
        encoded = rpc.encode_array(block)
        ext = msgpack.unpackb(encoded)
        assert ext.code == codec.EXT_TYPE_ARRAY
        assert ext.data[1] == len(block.shape)
        decoded, _ = rpc.decode_array(encoded)
        assert decoded.shape == block.shape
        np.testing.assert_array_equal(decoded, block)


@pytest.mark.parametrize(
    ("body", "reason"),
    [
        (bytes([9, 1, 1, 0]) + struct.pack("<Q", 0), "未知 dtype_code"),
        (bytes([0, 1, 2, 0]) + struct.pack("<Q", 0), "flags 非 C 连续"),
        (bytes([0, 1, 1, 5]) + struct.pack("<Q", 0), "reserved 非 0"),
        (bytes([0, 9, 1, 0]), "维数超上限"),
        (bytes([0, 2, 1, 0]) + struct.pack("<Q", 1), "shape 截断"),
        (bytes([0, 1, 1, 0]) + struct.pack("<Q", 4) + bytes(8), "raw 截断"),
        (bytes([0, 2, 1, 0]) + struct.pack("<QQ", 2**64 - 1, 2**64 - 1), "元素数溢出"),
    ],
)
def test_bad_descriptors_raise_protocol_error(body: bytes, reason: str) -> None:
    bad = msgpack.packb(msgpack.ExtType(codec.EXT_TYPE_ARRAY, body))
    with pytest.raises(rpc.ProtocolError):
        rpc.decode_array(bad)
    assert reason  # 参数名即断言意图（失败时 pytest 显示元组）


def test_unknown_ext_type_raises_protocol_error() -> None:
    body = bytes([0, 1, 1, 0]) + struct.pack("<Q", 0)
    with pytest.raises(rpc.ProtocolError):
        rpc.decode_array(msgpack.packb(msgpack.ExtType(0x02, body)))


@pytest.mark.parametrize(
    "payload",
    [
        msgpack.packb({"a": 1}),  # 命名 map 禁用于 op payload
        msgpack.packb([]),  # 元素数不足
        msgpack.packb(["not-an-integer"]),  # 类型不符（INIT 需 u32）
        msgpack.packb([2]) + b"\x00",  # 尾随字节
        b"\x91",  # 截断
    ],
)
def test_bad_payloads_raise_protocol_error(payload: bytes) -> None:
    with pytest.raises(rpc.ProtocolError):
        rpc.decode_payload(ops.OP_INIT, payload)


def test_none_for_required_array_raises_protocol_error() -> None:
    with pytest.raises(rpc.ProtocolError):
        rpc.encode_payload(ops.OP_PREPARE_KB, [None, 1])
    with pytest.raises(rpc.ProtocolError):
        rpc.decode_payload(ops.OP_PREPARE_KB, msgpack.packb([None, 1]))


def test_frame_errors_are_frame_error() -> None:
    frame = rpc.write_frame(ops.OP_INIT, rpc.encode_payload(ops.OP_INIT, [2]))
    with pytest.raises(rpc.FrameError):
        rpc.read_frame_head(frame[:8])
    with pytest.raises(rpc.FrameError):
        rpc.read_frame_head(frame + b"\x00")
    with pytest.raises(rpc.FrameError):
        rpc.write_frame(ops.OP_INIT, b"\x91\x02", max_frame_bytes=4)


def test_unknown_op_raises_protocol_error() -> None:
    # 未登记 op（0x0999）两侧都必须 fail-fast，禁用「猜 schema」兜底。
    with pytest.raises(rpc.ProtocolError):
        rpc.encode_payload(0x0999, [])
    with pytest.raises(rpc.ProtocolError):
        rpc.decode_payload(0x0999, msgpack.packb([]))


def test_ragged_count_limit_raises_protocol_error() -> None:
    # ragged 声明超上限项数：先校验后分配（不与 C++ 侧 MAX_RAGGED_ITEMS 漂移），不 OOM。
    declared = codec.MAX_RAGGED_ITEMS + 1
    body = b"\x92\x00" + b"\xdd" + struct.pack(">I", declared) + b"\xc0" * declared
    with pytest.raises(rpc.ProtocolError):
        rpc.decode_reply(ops.OP_FETCH_FIELD, body)


@pytest.mark.parametrize(
    "fields",
    [
        [ops.MAGIC ^ 1, ops.VERSION, ops.ENDIAN_MARKER],  # magic 不符
        [ops.MAGIC, ops.VERSION + 1, ops.ENDIAN_MARKER],  # version 不符（未来版本）
        [ops.MAGIC, ops.VERSION - 1, ops.ENDIAN_MARKER],  # 旧版本（v2 随 25e-3b 删场退休）被拒
        [ops.MAGIC, ops.VERSION, ops.ENDIAN_MARKER ^ 0xFF],  # endian_marker 不符
    ],
)
def test_hello_semantics_reject_mismatch(fields: list[int]) -> None:
    with pytest.raises(rpc.ProtocolError):
        rpc.check_hello(fields)


# ---- wave-17 批量序列（SEQUENCE / RESULTS 字段） ---------------------------------
def test_sequence_roundtrip_and_wire_shape() -> None:
    calls = [
        (ops.OP_ACCEPT_WFC, rpc.encode_payload(ops.OP_ACCEPT_WFC, [0])),
        (ops.OP_POTENTIAL_GRID, rpc.encode_payload(ops.OP_POTENTIAL_GRID, [])),
        (ops.OP_EIGENSOLVE, rpc.encode_payload(ops.OP_EIGENSOLVE, [0, 8, 1e-10, 100, 2, 40, 1e-6])),
    ]
    encoded = codec.encode_sequence(calls)
    # 与 C++ 逐字节镜像：嵌套 array，逐项 [u32 op(最小宽度), bin payload]。
    assert encoded == msgpack.packb(
        [[int(op), bytes(payload)] for op, payload in calls], use_bin_type=True
    )
    assert codec.decode_sequence(encoded) == calls
    payload = rpc.encode_payload(ops.OP_EXEC_SEQUENCE, [calls])
    assert payload[:1] == b"\x91" and payload[1:] == encoded
    fields = rpc.decode_payload(ops.OP_EXEC_SEQUENCE, payload)
    assert [(int(op), bytes(item)) for op, item in fields[0]] == calls
    assert rpc.encode_payload(ops.OP_EXEC_SEQUENCE, fields) == payload


def test_sequence_results_roundtrip() -> None:
    replies = [
        rpc.encode_reply(ops.OP_ACCEPT_WFC, 0, [], ""),
        rpc.encode_reply(ops.OP_EIGENSOLVE, 1, [], "not converged"),
    ]
    encoded = codec.encode_sequence_results(replies)
    assert encoded == msgpack.packb([bytes(reply) for reply in replies], use_bin_type=True)
    assert codec.decode_sequence_results(encoded) == replies
    reply_payload = rpc.encode_reply(ops.OP_EXEC_SEQUENCE, 0, [replies], "")
    status, fields, message = rpc.decode_reply(ops.OP_EXEC_SEQUENCE, reply_payload)
    assert status == 0 and message == ""
    assert [bytes(item) for item in fields[0]] == replies


@pytest.mark.parametrize(
    "calls",
    [
        [(1, "not-bytes")],  # payload 非 bytes
        [(1, b"\x90", 3)],  # 项非两元素
        [(-1, b"\x90")],  # op 越界
        [(2**32, b"\x90")],  # op 越界
        [(True, b"\x90")],  # bool 非整数
        [b"\x90"],  # 项不是序列
    ],
)
def test_bad_sequence_encode_raises_protocol_error(calls: list) -> None:
    with pytest.raises(rpc.ProtocolError):
        codec.encode_sequence(calls)
    with pytest.raises(rpc.ProtocolError):
        rpc.encode_payload(ops.OP_EXEC_SEQUENCE, [calls])


def test_sequence_item_limit_raises_protocol_error() -> None:
    too_many = [(ops.OP_ACCEPT_WFC, b"\x91\x00")] * (codec.MAX_SEQUENCE_ITEMS + 1)
    with pytest.raises(rpc.ProtocolError):
        codec.encode_sequence(too_many)
    with pytest.raises(rpc.ProtocolError):
        codec.encode_sequence_results([b"\x91\x00"] * (codec.MAX_SEQUENCE_ITEMS + 1))


@pytest.mark.parametrize(
    "sequence",
    [
        {"a": 1},  # 非 array
        [[1]],  # 项缺 payload
        [[1, "not-bin"]],  # payload 非 bin
        [[True, b"\x90"]],  # op 非整数
    ],
)
def test_bad_sequence_payloads_raise_protocol_error(sequence: object) -> None:
    payload = msgpack.packb([sequence], use_bin_type=True)
    with pytest.raises(rpc.ProtocolError):
        rpc.decode_payload(ops.OP_EXEC_SEQUENCE, payload)


def test_bad_results_payloads_raise_protocol_error() -> None:
    for results in ("not-array", ["not-bin"], [[1, 2]]):
        payload = msgpack.packb([0, results], use_bin_type=True)
        with pytest.raises(rpc.ProtocolError):
            rpc.decode_reply(ops.OP_EXEC_SEQUENCE, payload)


def test_reply_envelope_rejects_status_message_conflict() -> None:
    with pytest.raises(rpc.ProtocolError):
        rpc.encode_reply(ops.OP_ACCEPT_WFC, 7, [1])  # 零字段 op 带结果字段 ⇒ 字段数不符
    with pytest.raises(rpc.ProtocolError):
        rpc.encode_reply(ops.OP_ACCEPT_WFC, 0, [1], message="boom")  # status == 0 不得带 message
    with pytest.raises(rpc.ProtocolError):
        rpc.decode_reply(ops.OP_EIGENSOLVE, msgpack.packb([0]))  # 缺结果字段（schema 3 项）
    with pytest.raises(rpc.ProtocolError):
        rpc.decode_reply(ops.OP_EIGENSOLVE, msgpack.packb([7, "boom", 1]))  # 字段数不符且非两元素
    with pytest.raises(rpc.ProtocolError):
        rpc.encode_reply(ops.OP_EIGENSOLVE, 7, [None, 1, None, "extra"])
    # 核结果态（NOT_CONVERGED）可携带结果字段；错误态是 [status, message]。
    converged = np.asarray([True, False, True, False], dtype=np.bool_)
    norms = np.asarray([1e-7, 2e-2, 3e-7, 4e-2], dtype=np.float64)
    payload = rpc.encode_reply(ops.OP_EIGENSOLVE, 7, [converged, 100, norms], "")
    status, fields, message = rpc.decode_reply(ops.OP_EIGENSOLVE, payload)
    assert status == 7 and message == ""
    assert np.array_equal(fields[0], converged) and int(fields[1]) == 100
    assert np.allclose(fields[2], norms)
