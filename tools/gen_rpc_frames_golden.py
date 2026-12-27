"""RPC golden 帧语料生成器（ADR-0041 D1/D2/D3 + 增补 A1；M1 的 G2 镜像门数据源）。

用 Python codec 编码「每 op + 边界」的请求/回复/错误帧，落两件产物：

- ``tests/data/rpc_frames/<name>.bin``：完整帧 ``[u64 length][u32 op][payload]``（payload 是
  msgpack container：per-op 定序 array + numpy 数组 ext type 0x01）；
- ``tests/data/rpc_frames/manifest.txt``：可读的期望值清单（op / kind / status / message /
  逐字段值 / sha256），C++ 测试（``tests/rpc_codec_test.cpp``）直接解析并对照。

两侧对同一份 fixture 做「decode → 期望值比对 → re-encode → 逐字节比对」即证 C++/Python
编解码镜像（不依赖 pybind，M1 零 bindings 改动）。重新生成后 manifest 的 sha256 变化必须
在评审中解释。**本脚本是语料唯一来源**：manifest 的 sha256 由两侧测试真断言（V1 修复）。

用法（仓库根目录）::

    micromamba run -n abk-py python tools/gen_rpc_frames_golden.py
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from adm import rpc  # noqa: E402
from adm.rpc import ops  # noqa: E402

DEFAULT_OUTPUT = REPO_ROOT / "tests" / "data" / "rpc_frames"

_DTYPE_NAME = {
    np.dtype(np.float64): "float64",
    np.dtype(np.complex128): "complex128",
    np.dtype(np.int32): "int32",
    np.dtype(np.int64): "int64",
    np.dtype(np.uint8): "uint8",
    np.dtype(np.bool_): "bool",
}


def _f64(values: object) -> np.ndarray:
    return np.asarray(values, dtype=np.float64)


def _c128(values: object) -> np.ndarray:
    return np.asarray(values, dtype=np.complex128)


def _i32(values: object) -> np.ndarray:
    return np.asarray(values, dtype=np.int32)


def _i64(values: object) -> np.ndarray:
    return np.asarray(values, dtype=np.int64)


def _u8(values: object) -> np.ndarray:
    return np.asarray(values, dtype=np.uint8)


def _request(name: str, op: int, fields: list[object]) -> dict:
    return {"name": name, "op": op, "kind": "request", "fields": fields, "status": 0, "message": ""}


def _reply(
    name: str, op: int, fields: list[object], status: int = 0, message: str = ""
) -> dict:
    return {
        "name": name,
        "op": op,
        "kind": "reply",
        "fields": fields,
        "status": status,
        "message": message,
    }


def _error(name: str, status: int, message: str) -> dict:
    return {
        "name": name,
        "op": ops.OP_ERROR,
        "kind": "error",
        "fields": [],
        "status": status,
        "message": message,
    }


def _cases() -> list[dict]:
    """固定用例：每 op 一条 + 边界（空数组/零维/ragged/bool/F-order/None/错误回复）。

    `ABORT` 刻意缺席（卡 §B2）：rank0→workers 内部广播，不上 socket、无 codec schema。
    """
    lattice = _f64([[8.0, 0.0, 0.0], [0.6, 9.0, 0.0], [0.2, 0.4, 10.5]])
    k_cart = _f64([[0.0, 0.0, 0.0], [0.1, -0.2, 0.3]])
    psi = _c128([[1.0 + 0.5j, -2.0 + 0.25j, 0.0 - 1.0j], [0.5 + 0.0j, 0.0 + 0.0j, 3.0 - 2.5j]])
    evecs = _c128([[0.5 + 0.0j, -0.5 + 0.0j], [0.5 + 0.0j, 0.5 + 0.0j]])
    # F-order 视图（列主序）：codec 必须 ascontiguousarray 物化后才上 wire（G2① 边界用例）。
    psi_f_order = np.asfortranarray(psi)
    return [
        _request("hello_request", ops.OP_HELLO, [ops.MAGIC, ops.VERSION, ops.ENDIAN_MARKER]),
        _request(
            "hello_ack",
            ops.OP_HELLO_ACK,
            # 历史 wire fixture 字面量，非生产名（ADR-0043 D1：golden 逐位门硬保留；生产名见
            # server/dispatch_control.cpp 的 SERVER_VERSION）。
            [ops.VERSION, 4, ops.SERVER_FLAG_ENDIAN_MARKER, "abk-0.1.0"],
        ),
        _request("ping_request", ops.OP_PING, [0x1122334455667788]),
        _request("pong", ops.OP_PONG, [0x1122334455667788]),
        _request("shutdown_request", ops.OP_SHUTDOWN, []),
        _request("init_request", ops.OP_INIT, [4]),
        _request("setup_request", ops.OP_SETUP, [lattice, 0.4, k_cart]),
        _request("prepare_eigensolve_request", ops.OP_PREPARE_EIGENSOLVE, [8, 2]),
        _request("prepare_kb_request", ops.OP_PREPARE_KB, [_i32([0, 1, 2]), 2]),
        _request("prepare_kb_request_empty", ops.OP_PREPARE_KB, [_i32([]), 0]),
        _request("prepare_kb_request_zero_dim", ops.OP_PREPARE_KB, [_i32(3), 1]),
        _request("prepare_rho_request", ops.OP_PREPARE_RHO, []),
        _request("prepare_potential_request", ops.OP_PREPARE_POTENTIAL, []),
        _request(
            "prepare_forces_request",
            ops.OP_PREPARE_FORCES,
            [
                2,
                [_i32([0]), _i32([0, 1])],
                [_i64([50]), _i64([60])],
                _u8([1, 1]),
                _i32([0, 1]),
                0.3,
            ],
        ),
        # 25e-1a：pwproj 备料（natom + 逐物种 (l,ζ) ragged + radial_sizes ragged）/
        # KB 列序置换表备料（int32 ARRAY）/ KB 序 P 驻留就地算（逐 k ik）。
        _request(
            "prepare_pwproj_request",
            ops.OP_PREPARE_PWPROJ,
            [2, [_i32([0, 0, 1])], [_i32([0, 1, 0])], [_i32([64])]],
        ),
        _request("prepare_kb_pwproj_request", ops.OP_PREPARE_KB_PWPROJ, [_i32([0, 3, 1, 2])]),
        _request("kb_from_pwproj_request", ops.OP_KB_FROM_PWPROJ, [0]),
        # wave-18/B1：mask 径向表备料（nspecies + 逐物种 1 元素 int32 ragged）。
        _request(
            "prepare_mask_radial_request",
            ops.OP_PREPARE_MASK_RADIAL,
            [2, [_i32([200]), _i32([150])]],
        ),
        _request("clean_request", ops.OP_CLEAN, []),
        _request("eigensolve_request", ops.OP_EIGENSOLVE, [0, 8, 1e-10, 100, 2, 40, 1e-6]),
        _request("hpsi_request_explicit", ops.OP_HPSI, [0, psi, -psi]),
        _request("hpsi_request_none", ops.OP_HPSI, [1, None, None]),
        _request("hpsi_request_mixed", ops.OP_HPSI, [0, psi, None]),
        _request("hpsi_request_f_order", ops.OP_HPSI, [1, psi_f_order, None]),
        _request("rayleigh_ritz_request", ops.OP_RAYLEIGH_RITZ, [0, 2]),
        _request("accept_wfc_request", ops.OP_ACCEPT_WFC, [2]),
        _request(
            "rho_from_wfc_request_explicit",
            ops.OP_RHO_FROM_WFC,
            [0, psi, _f64([1.0, 0.7])],
        ),
        _request("rho_from_wfc_request_none", ops.OP_RHO_FROM_WFC, [0, None, _f64([1.0])]),
        _request("potential_grid_request", ops.OP_POTENTIAL_GRID, []),
        _request("grid_to_g_request_none", ops.OP_GRID_TO_G, [None, None]),
        _request(
            "grid_to_g_request_explicit",
            ops.OP_GRID_TO_G,
            [_c128([1.0 + 0.0j, -0.5 + 2.0j, 0.0 - 1.0j, 3.0 + 3.0j]), _c128([0.5 + 0.5j])],
        ),
        _request("g_to_grid_request_none", ops.OP_G_TO_GRID, [None, None]),
        _request(
            "g_to_grid_request_explicit",
            ops.OP_G_TO_GRID,
            [_c128([0.5 + 0.5j, 0.0 - 2.0j]), _c128([1.0 + 0.0j, -1.0 + 0.0j, 0.25 + 0.75j])],
        ),
        _request(
            "forces_request",
            ops.OP_FORCES,
            [
                _i32([0, 1]),
                [_i32([0]), _i32([0, 1])],
                _u8([1, 1]),
                [_f64([1.0]), _f64([0.7, 0.3])],
                _f64([1.0]),
                1.1,
            ],
        ),
        _request("fetch_metadata_request", ops.OP_FETCH_METADATA, []),
        _request("fetch_field_request", ops.OP_FETCH_FIELD, [ops.FIELD_WFC, 0]),
        # 25e-3b：fetch_field_request_all_k 改用保留场 FIELD_KB_P（per-k、ik=-1 全 k 语义与帧名相符）。
        _request("fetch_field_request_all_k", ops.OP_FETCH_FIELD, [ops.FIELD_KB_P, -1]),
        # 25e-1a：四张新 f64 场（pwproj 径向三场 + 逐物种 Dij 块）的 field_id 字节钉。
        _request(
            "fetch_field_request_pwproj_radial",
            ops.OP_FETCH_FIELD,
            [ops.FIELD_PWPROJ_RADIAL, 0],
        ),
        _request(
            "fetch_field_request_pwproj_radius",
            ops.OP_FETCH_FIELD,
            [ops.FIELD_PWPROJ_GRID_RADIUS, 0],
        ),
        _request(
            "fetch_field_request_pwproj_weights",
            ops.OP_FETCH_FIELD,
            [ops.FIELD_PWPROJ_GRID_WEIGHTS, 0],
        ),
        _request(
            "fetch_field_request_kb_c_block",
            ops.OP_FETCH_FIELD,
            [ops.FIELD_KB_C_BLOCK, 0],
        ),
        _request(
            "push_field_request",
            ops.OP_PUSH_FIELD,
            [ops.FIELD_WFC, -1, [_c128([1.0 + 0.0j, 2.0 + 1.0j]), _c128([-0.5 + 0.5j])]],
        ),
        _request(
            "push_field_request_kb_c_block",
            ops.OP_PUSH_FIELD,
            [ops.FIELD_KB_C_BLOCK, 0, [_f64([1.0, 2.0]), _f64([3.0])]],
        ),
        # wave-18/B1：mask 径向表（FIELD_MASK_RADIAL，物种索引槽）走通用数据平面的读/写帧。
        _request(
            "fetch_field_request_mask_radial",
            ops.OP_FETCH_FIELD,
            [ops.FIELD_MASK_RADIAL, 1],
        ),
        _request(
            "push_field_request_mask_radial",
            ops.OP_PUSH_FIELD,
            [
                ops.FIELD_MASK_RADIAL,
                1,
                [_f64([0.5, 0.25]), _f64([0.5, 0.25])],
            ],
        ),
        # wave-18/B1：slab ↔ 小盒交换（计划三张全局表 + 操作数）。两盒（2 点 / 1 点）。
        _request(
            "slab_to_box_request",
            ops.OP_EXCHANGE_SLAB_TO_BOX,
            [
                _i64([0, 2, 3]),
                _i32([0, 1, 0]),
                _i64([5, 7, 2]),
                _c128([1.0 + 0.0j, 2.0 + 1.0j, -0.5 + 0.5j, 3.0 - 2.0j]),
            ],
        ),
        _request(
            "box_to_slab_request",
            ops.OP_EXCHANGE_BOX_TO_SLAB,
            [
                _i64([0, 2, 3]),
                _i32([0, 1, 0]),
                _i64([5, 7, 2]),
                [_c128([1.0 + 0.0j, 2.0 + 1.0j]), _c128([-0.5 + 0.5j])],
            ],
        ),
        _reply(
            "eigensolve_reply",
            ops.OP_EIGENSOLVE,
            [
                np.asarray([True, True, False, True, False, True, True, True], dtype=np.bool_),
                23,
                np.asarray(
                    [4.2e-7, 6.1e-7, 3.0e-2, 5.5e-7, 1.1e-1, 7.3e-7, 8.8e-7, 9.9e-7],
                    dtype=np.float64,
                ),
            ],
        ),
        # ADR-0083 D3：NOT_CONVERGED（DavidsonStatus=7）是核结果态，可携带结果字段（无 message）。
        _reply(
            "eigensolve_reply_not_converged",
            ops.OP_EIGENSOLVE,
            [
                np.asarray([True, False, False, True, False, False, True, True], dtype=np.bool_),
                100,
                np.asarray(
                    [4.2e-7, 2.0e-2, 5.0e-2, 6.0e-7, 3.3e-2, 8.1e-2, 9.0e-7, 7.0e-7],
                    dtype=np.float64,
                ),
            ],
            status=7,
        ),
        _reply(
            "rayleigh_ritz_reply",
            ops.OP_RAYLEIGH_RITZ,
            [_f64([-0.5, -0.25]), _f64([-0.5, -0.25, -0.1, 0.2]), evecs],
        ),
        _reply("forces_reply", ops.OP_FORCES, [_f64([[0.1, -0.2, 0.3], [-0.4, 0.5, -0.6]])]),
        _reply(
            "fetch_metadata_reply",
            ops.OP_FETCH_METADATA,
            [
                4,
                4,
                5,
                512.0,
                1,
                8,
                2,
                4,
                5,
                60,
                2,
                2,
                31,
                _i32([5, 5]),
                _i32([60]),
            ],
        ),
        _reply(
            "fetch_field_reply",
            ops.OP_FETCH_FIELD,
            [[_c128([1.0 + 0.0j, 2.0 + 1.0j]), _c128([-0.5 + 0.5j])]],
        ),
        _reply("fetch_field_reply_empty", ops.OP_FETCH_FIELD, [[]]),
        # wave-18/B1：slab→box 回复逐盒 ragged；box→slab 回复单个全局 slab 数组。
        _reply(
            "slab_to_box_reply",
            ops.OP_EXCHANGE_SLAB_TO_BOX,
            [[_c128([1.0 + 0.0j, 2.0 + 1.0j]), _c128([-0.5 + 0.5j])]],
        ),
        _reply(
            "box_to_slab_reply",
            ops.OP_EXCHANGE_BOX_TO_SLAB,
            [_c128([1.0 + 0.0j, 2.0 + 1.0j, -0.5 + 0.5j, 3.0 - 2.0j])],
        ),
        _reply(
            "eigensolve_reply_error",
            ops.OP_EIGENSOLVE,
            [],
            status=2,
            message="eigensolve 需要先 prepare_kb",
        ),
        # wave-17：批量序列（OP_EXEC_SEQUENCE）——SEQUENCE = [[op, sub_payload], …] 嵌套数组；
        # sub_payload / sub_reply 是原 op 的**完整 payload 字节**（跨语言逐字节镜像门）。
        _request(
            "exec_sequence_request",
            ops.OP_EXEC_SEQUENCE,
            [
                [
                    (ops.OP_ACCEPT_WFC, rpc.encode_payload(ops.OP_ACCEPT_WFC, [0])),
                    (ops.OP_POTENTIAL_GRID, rpc.encode_payload(ops.OP_POTENTIAL_GRID, [])),
                    (
                        ops.OP_EIGENSOLVE,
                        rpc.encode_payload(ops.OP_EIGENSOLVE, [0, 8, 1e-10, 100, 2, 40, 1e-6]),
                    ),
                ]
            ],
        ),
        _request("exec_sequence_request_empty", ops.OP_EXEC_SEQUENCE, [[]]),
        _reply(
            "exec_sequence_reply",
            ops.OP_EXEC_SEQUENCE,
            [
                [
                    rpc.encode_reply(ops.OP_ACCEPT_WFC, 0, [], ""),
                    rpc.encode_reply(ops.OP_POTENTIAL_GRID, 0, [], ""),
                    rpc.encode_reply(
                        ops.OP_EIGENSOLVE,
                        0,
                        [
                            np.asarray(
                                [True, True, False, True, False, True, True, True], dtype=np.bool_
                            ),
                            23,
                            np.asarray(
                                [4.2e-7, 6.1e-7, 3.0e-2, 5.5e-7, 1.1e-1, 7.3e-7, 8.8e-7, 9.9e-7],
                                dtype=np.float64,
                            ),
                        ],
                        "",
                    ),
                ]
            ],
        ),
        _reply("exec_sequence_reply_empty", ops.OP_EXEC_SEQUENCE, [[]]),
        _reply(
            "exec_sequence_reply_error",
            ops.OP_EXEC_SEQUENCE,
            [],
            status=0x0101,
            message="OP_EXEC_SEQUENCE 只接受已登记热点原语子 op（0x0200..0x0213）",
        ),
        _error("error_frame", 4, "unknown op 0x00000999"),
    ]


def _render_array(prefix: str, array: object) -> str:
    # 不用 ascontiguousarray：它会把 0 维数组升成 1 维（与 codec 的 depth 0 语义漂移）。
    value = np.asarray(array)
    dtype_name = _DTYPE_NAME[value.dtype]
    tokens = [prefix, dtype_name, str(value.ndim), *(str(int(dim)) for dim in value.shape)]
    flat = value.reshape(-1)
    if dtype_name == "complex128":
        for element in flat:
            tokens += [repr(float(element.real)), repr(float(element.imag))]
    elif dtype_name == "float64":
        tokens += [repr(float(element)) for element in flat]
    else:
        tokens += [str(int(element)) for element in flat]
    return " ".join(tokens)


def _render_field(kind: str, value: object) -> list[str]:
    if kind == ops.STRING:
        return [f"field str {value}"]
    if kind == ops.ARRAY:
        return [_render_array("field array", value)]
    if kind == ops.OPTIONAL_ARRAY:
        return ["field optional_none"] if value is None else [
            _render_array("field optional_array", value)
        ]
    if kind == ops.RAGGED:
        lines = [f"field ragged {len(value)}"]  # type: ignore[arg-type]
        lines += [_render_array("item", item) for item in value]  # type: ignore[union-attr]
        return lines
    if kind == ops.SEQUENCE:
        lines = [f"field sequence {len(value)}"]  # type: ignore[arg-type]
        lines += [
            f"blob 0x{int(op):04x} {bytes(payload).hex() or '-'}"
            for op, payload in value  # type: ignore[union-attr]
        ]
        return lines
    if kind == ops.RESULTS:
        lines = [f"field results {len(value)}"]  # type: ignore[arg-type]
        lines += [f"blob {bytes(reply).hex() or '-'}" for reply in value]  # type: ignore[union-attr]
        return lines
    if kind == ops.F64:
        return [f"field f64 {repr(float(value))}"]  # type: ignore[arg-type]
    return [f"field {kind} {int(value)}"]  # type: ignore[arg-type]


def _frame(case: dict) -> bytes:
    if case["kind"] == "request":
        return rpc.write_frame(case["op"], rpc.encode_payload(case["op"], case["fields"]))
    if case["kind"] == "reply":
        payload = rpc.encode_reply(
            case["op"], case["status"], case["fields"], case.get("message", "")
        )
        return rpc.write_frame(ops.reply_op(case["op"]), payload)
    return rpc.write_frame(ops.OP_ERROR, rpc.encode_error(case["status"], case["message"]))


def _render_case(case: dict, filename: str, digest: str) -> list[str]:
    lines = [
        f"case {case['name']}",
        f"op 0x{case['op']:04x}",
        f"kind {case['kind']}",
        f"file {filename}",
        f"sha256 {digest}",
    ]
    if case["kind"] != "request":
        lines.append(f"status {case['status']}")
        lines.append(f"message {case['message']}".rstrip())
    if case["kind"] == "request" or (
        case["kind"] == "reply" and (case["status"] == 0 or bool(case["fields"]))
    ):
        schema = (
            ops.REQUEST_SCHEMA[case["op"]]
            if case["kind"] == "request"
            else ops.REPLY_SCHEMA.get(case["op"], ())
        )
        if len(schema) != len(case["fields"]):
            raise SystemExit(f"{case['name']}: 字段数与 schema 不符")
        for kind, value in zip(schema, case["fields"], strict=True):
            lines += _render_field(kind, value)
    lines.append("end")
    return lines


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=True)

    cases = _cases()
    lines = ["version 1"]
    total_bytes = 0
    written: set[str] = set()
    for case in cases:
        frame = _frame(case)
        filename = f"{case['name']}.bin"
        (args.output / filename).write_bytes(frame)
        written.add(filename)
        digest = hashlib.sha256(frame).hexdigest()
        lines += _render_case(case, filename, digest)
        total_bytes += len(frame)
        print(f"{filename:40s} {len(frame):6d} B  {digest[:16]}")
    # 旧语料作废（增补 A1：raw payload 时代的全套 fixture 不得留在目录里当现役）。
    for stale in sorted(args.output.glob("*.bin")):
        if stale.name not in written:
            stale.unlink()
            print(f"pruned {stale.name}")
    (args.output / "manifest.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"manifest: {args.output / 'manifest.txt'}（{len(cases)} cases, {total_bytes} B）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
