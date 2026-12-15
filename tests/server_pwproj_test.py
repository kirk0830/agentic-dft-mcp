"""25e-1a：pwproj/Dij 块/mapping 置换上 wire 的 server 端到端门。

覆盖两类判据：

1. **新 op 守卫/校验镜像**：`PREPARE_PWPROJ`（SETUP + PREPARE_KB + PREPARE_FORCES 之后）、
   `PREPARE_KB_PWPROJ`（+ PREPARE_PWPROJ 之后）、`KB_FROM_PWPROJ` 的就绪门，参数域拒绝
   走可恢复语义状态（BAD_REQUEST / CONFLICT / NOT_READY），`READY_PWPROJ` 就绪位与
   pwproj 场就绪映射同拍。
2. **新 op 端到端 P=1/2/4（逐位）**：threads 轨驻留态（同一 C++ 核心 in-process）作参考 →
   逐场 PUSH 进 server（P>1 经既有布局桥拆分/归并）→ `PREPARE_PWPROJ` → 推径向三场 +
   逐物种 Dij 块 → `PREPARE_KB_PWPROJ`（mapping 置换表下行）→ 逐 k `KB_FROM_PWPROJ` →
   `FETCH_FIELD kb_p` 与 threads 驻留 `kb_p` **逐位对照**（同 C++ 核同输入；若差即停报）。

harness / 字段助手复用 `tests/server_integration_test.py` 与 `tests/server_hot_support.py`。
"""

from __future__ import annotations

import shutil
import sys
import tempfile
from contextlib import closing
from pathlib import Path

import numpy as np
import pytest

TESTS_DIR = Path(__file__).resolve().parent
PYTHON_DIR = TESTS_DIR.parent / "python"
for _path in (str(TESTS_DIR), str(PYTHON_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from adm import rpc  # noqa: E402
from adm.session import AtomicRadialFlattenedMapping  # noqa: E402
from adm.session._mpi.layout import Layout  # noqa: E402
from server_integration_test import (  # noqa: E402
    ANGULAR,
    CUTOFF,
    EXPANSION,
    K_CART,
    LATTICE,
    MPI_CASE_SKIP,
    NATOM,
    NBAND,
    SERVER_BIN,
    STATUS_BAD_REQUEST,
    STATUS_CONFLICT,
    connect,
    expect_lifecycle,
    hello,
    ping,
    prepare_pwproj_fields,
    server_serial,
    shutdown,
    spawn,
    terminate,
    wait_exit,
)
from server_hot_support import (  # noqa: E402
    EXPECT_NGRID,
    HOT_STATUS_BAD_REQUEST,
    HOT_STATUS_NOT_READY,
    REFERENCE_SKIP,
    expect_hot,
    fetch_field,
    fill_reference_state,
    full_prepare,
    metadata,
    push_field,
    reference_session,
    reference_value,
    try_fetch,
)

pytestmark = [
    pytest.mark.skipif(
        not SERVER_BIN.exists(), reason=f"server 二进制缺失：{SERVER_BIN}（见姊妹模块 docstring）"
    ),
    REFERENCE_SKIP,
]

#: 25e-1a 端到端要推的 replicated 物种索引场（pwproj 径向三场 + 逐物种 Dij 块）。
NEW_FIELDS = (
    rpc.ops.FIELD_PWPROJ_RADIAL,
    rpc.ops.FIELD_PWPROJ_GRID_RADIUS,
    rpc.ops.FIELD_PWPROJ_GRID_WEIGHTS,
    rpc.ops.FIELD_KB_C_BLOCK,
)


def pwproj_mapping_columns() -> np.ndarray:
    """Python 单一权威 mapping 的 pwproj 列序投影表（rank 长 int64；单物种 natom=2）。"""
    mapping = AtomicRadialFlattenedMapping(
        (NATOM,),
        ((0, 1),),
        ({0: 2, 1: 1},),
        species_index=np.zeros(NATOM, dtype=np.int64),
    )
    return np.asarray(mapping.pwproj_column_indices())


def replicated_push(client, field_id: int, values: np.ndarray, ranks: int, ik: int = -1) -> None:
    """replicated 场：逐 rank 段内容相同（PUSH_FIELD 段序 = rank 序）。"""
    flat = np.ascontiguousarray(values, dtype=np.float64).reshape(-1)
    push_field(client, field_id, [flat.copy() for _ in range(ranks)], ik=ik)


# ---- 门 1：新 op 的守卫 / 参数域 / READY_PWPROJ 位 -----------------------------------------


def test_pwproj_lifecycle_guards(server_serial) -> None:
    """生命周期/热点守卫与参数域校验（全部可恢复语义状态，不 ABORT）。"""
    process, socket_path, log = server_serial
    with closing(connect(socket_path)) as client:
        hello(client, expect_nrank=1)
        expect_lifecycle(client, rpc.ops.OP_INIT, [1])
        expect_lifecycle(
            client, rpc.ops.OP_PREPARE_PWPROJ, prepare_pwproj_fields(), STATUS_CONFLICT
        )
        expect_lifecycle(
            client,
            rpc.ops.OP_PREPARE_KB_PWPROJ,
            [pwproj_mapping_columns().astype(np.int32)],
            STATUS_CONFLICT,
        )
        expect_hot(
            client,
            rpc.ops.OP_KB_FROM_PWPROJ,
            [0],
            HOT_STATUS_NOT_READY,
            what="KB_FROM_PWPROJ 未备料",
        )
        expect_lifecycle(client, rpc.ops.OP_SETUP, [LATTICE, CUTOFF, K_CART])
        expect_lifecycle(client, rpc.ops.OP_PREPARE_EIGENSOLVE, [NBAND, EXPANSION])
        expect_lifecycle(client, rpc.ops.OP_PREPARE_KB, [ANGULAR, NATOM])
        # 缺 PREPARE_FORCES：仍 CONFLICT
        expect_lifecycle(
            client, rpc.ops.OP_PREPARE_PWPROJ, prepare_pwproj_fields(), STATUS_CONFLICT
        )
        expect_lifecycle(
            client,
            rpc.ops.OP_PREPARE_FORCES,
            [
                NATOM,
                [ANGULAR],
                [np.array([64], dtype=np.int32)],
                np.array([0], dtype=np.uint8),
                np.array([0, 0], dtype=np.int32),
                1.0,
            ],
        )
        # 未 PREPARE_PWPROJ：pwproj 场 NOT_READY、READY_PWPROJ 位未置、KB_FROM_PWPROJ 未就绪
        status, _values, _message = try_fetch(client, rpc.ops.FIELD_PWPROJ_RADIAL, 0)
        assert status == HOT_STATUS_NOT_READY
        assert not (int(metadata(client)["ready_mask"]) & rpc.ops.READY_PWPROJ)
        expect_hot(
            client,
            rpc.ops.OP_KB_FROM_PWPROJ,
            [0],
            HOT_STATUS_NOT_READY,
            what="KB_FROM_PWPROJ 缺 PREPARE_PWPROJ",
        )
        # 参数域拒绝（可恢复 BAD_REQUEST）：natom 不符 / 乱序通道 / 非正 nmesh / 物种数不符
        zeta = np.array([0, 1, 0], dtype=np.int32)
        radial = np.array([64], dtype=np.int32)
        bad_natom = [NATOM + 1, [ANGULAR], [zeta], [radial]]
        expect_lifecycle(client, rpc.ops.OP_PREPARE_PWPROJ, bad_natom, STATUS_BAD_REQUEST)
        bad_channels = [
            NATOM,
            [np.array([1, 0], dtype=np.int32)],
            [np.array([0, 0], dtype=np.int32)],
            [radial],
        ]
        expect_lifecycle(client, rpc.ops.OP_PREPARE_PWPROJ, bad_channels, STATUS_BAD_REQUEST)
        bad_size = [NATOM, [ANGULAR], [zeta], [np.array([0], dtype=np.int32)]]
        expect_lifecycle(client, rpc.ops.OP_PREPARE_PWPROJ, bad_size, STATUS_BAD_REQUEST)
        bad_species = [NATOM, [ANGULAR, ANGULAR], [zeta], [radial]]
        expect_lifecycle(client, rpc.ops.OP_PREPARE_PWPROJ, bad_species, STATUS_BAD_REQUEST)
        # 合法 PREPARE_PWPROJ → READY_PWPROJ 位置位、pwproj 场可读
        expect_lifecycle(client, rpc.ops.OP_PREPARE_PWPROJ, prepare_pwproj_fields())
        assert int(metadata(client)["ready_mask"]) & rpc.ops.READY_PWPROJ
        (radial_segment,) = fetch_field(client, rpc.ops.FIELD_PWPROJ_RADIAL, 0)
        assert int(radial_segment.size) == ANGULAR.size * 64
        # 未 PREPARE_KB_PWPROJ：KB_FROM_PWPROJ 仍拒绝
        expect_hot(
            client,
            rpc.ops.OP_KB_FROM_PWPROJ,
            [0],
            HOT_STATUS_NOT_READY,
            what="KB_FROM_PWPROJ 缺 PREPARE_KB_PWPROJ",
        )
        columns = pwproj_mapping_columns().astype(np.int32)
        # 参数域拒绝：长度不符 / 值域越界 / 非单射
        expect_lifecycle(client, rpc.ops.OP_PREPARE_KB_PWPROJ, [columns[:-1]], STATUS_BAD_REQUEST)
        beyond = columns.copy()
        beyond[0] = int(columns.size)
        expect_lifecycle(client, rpc.ops.OP_PREPARE_KB_PWPROJ, [beyond], STATUS_BAD_REQUEST)
        duplicated = columns.copy()
        duplicated[1] = duplicated[0]
        expect_lifecycle(
            client, rpc.ops.OP_PREPARE_KB_PWPROJ, [duplicated], STATUS_BAD_REQUEST
        )
        # 合法置换表 → KB_FROM_PWPROJ 走通（g_shifted 全零也是合法退化）
        expect_lifecycle(client, rpc.ops.OP_PREPARE_KB_PWPROJ, [columns])
        expect_hot(client, rpc.ops.OP_KB_FROM_PWPROJ, [0], what="KB_FROM_PWPROJ 合法")
        ping(client, token=1)
        shutdown(client)
    assert wait_exit(process, log) == 0


# ---- 门 2：P=1/2/4 端到端逐位对照 threads 驻留 kb_p ----------------------------------------


def verify_pwproj_chain(client, ranks: int, reference, expected: np.ndarray, columns) -> float:
    """同一连接上走完 新 op 链 → FETCH kb_p → 布局桥归并 → 与 threads 驻留逐位对照。"""
    width = int(reference.kb_rank)
    layout = Layout(EXPECT_NGRID, LATTICE, CUTOFF, K_CART.reshape(1, 3), ranks)
    replicated_push(
        client,
        rpc.ops.FIELD_POSITIONS,
        reference_value(reference, rpc.ops.FIELD_POSITIONS),
        ranks,
    )
    push_field(
        client,
        rpc.ops.FIELD_G_SHIFTED,
        layout.split_wave_rows(0, np.asarray(reference.g_shifted(0)).reshape(-1, 3)),
        ik=0,
    )
    push_field(
        client,
        rpc.ops.FIELD_KINETIC,
        layout.split_wave_rows(0, np.asarray(reference.kinetic(0))),
        ik=0,
    )
    for field_id in NEW_FIELDS:
        replicated_push(client, field_id, reference_value(reference, field_id), ranks, ik=0)
    expect_lifecycle(client, rpc.ops.OP_PREPARE_KB_PWPROJ, [columns.astype(np.int32)])
    expect_hot(client, rpc.ops.OP_KB_FROM_PWPROJ, [0], what="KB_FROM_PWPROJ")
    segments = fetch_field(client, rpc.ops.FIELD_KB_P, 0)
    assert len(segments) == ranks
    merged = np.ascontiguousarray(layout.merge_wave_rows(0, segments, width))
    assert merged.dtype == np.complex128
    max_delta = float(np.max(np.abs(merged - expected)))
    assert merged.tobytes() == expected.tobytes(), (
        f"P={ranks} 归并 kb_p 与 threads 驻留结果不逐位（max|Δ|={max_delta:.3e}）"
    )
    return max_delta


def build_reference() -> tuple[object, np.ndarray, object]:
    """threads 参考：同一 C++ 核心驻留态 + mapping 置换表 + 驻留算 P 的 kb_p。"""
    reference = reference_session()
    fill_reference_state(reference)
    columns = pwproj_mapping_columns()
    assert columns.size == int(reference.kb_rank), (columns.size, int(reference.kb_rank))
    context = reference._impl._context  # noqa: SLF001 - 测试侧取 threads 驻留 context
    context.prepare_kb_from_pwproj(columns)
    context.kb_from_pwproj(0)
    expected = np.ascontiguousarray(reference.kb_p(0)).copy()
    assert np.abs(expected).sum() > 0.0, "参考驻留 kb_p 不应全零"
    return reference, columns, expected


def test_pwproj_chain_serial(server_serial) -> None:
    """P=1 端到端（serial fixture server）：kb_p 与 threads 驻留逐位一致。"""
    process, socket_path, log = server_serial
    reference, columns, expected = build_reference()
    try:
        with closing(connect(socket_path)) as client:
            hello(client, expect_nrank=1)
            full_prepare(client)
            verify_pwproj_chain(client, 1, reference, expected, columns)
            ping(client, token=2)
            shutdown(client)
        assert wait_exit(process, log) == 0
    finally:
        reference.clean()


@MPI_CASE_SKIP
@pytest.mark.parametrize("ranks", [2, 4])
def test_pwproj_chain_mpi(ranks: int) -> None:
    """P=2/4 端到端：布局桥拆分 g_shifted、归并 kb_p，与 threads 驻留逐位一致。"""
    reference, columns, expected = build_reference()
    directory = tempfile.mkdtemp(prefix="adm", dir="/tmp")
    process, socket_path, log = spawn(directory, ranks=ranks)
    try:
        with closing(connect(socket_path)) as client:
            hello(client, expect_nrank=ranks)
            full_prepare(client)
            verify_pwproj_chain(client, ranks, reference, expected, columns)
            ping(client, token=ranks)
            shutdown(client)
        assert wait_exit(process, log) == 0
    finally:
        terminate(process)
        shutil.rmtree(directory, ignore_errors=True)
        reference.clean()
