"""Stage M 数据平面集成测试（M2d 卡：FETCH_FIELD / PUSH_FIELD + 25 field_id + P>1 显式解锁）。

覆盖：25 个 field_id 全覆盖（26 项 M1 §B 冻结表 − 25e-3b 删 5 + 25e-1a 4 项 pwproj/Dij）与 dtype 对表、FETCH∘PUSH 往返**逐位**恒等
（P=1 与 P=2/4，含 gatherv 的逐 rank 段与 scatterv 的分段体）、索引槽三种语义（per-k / 物种
序号 / 非 per-k 的 `ik = -1`）、未备料 → 可恢复 `0x0100`、段长不符 → 可恢复 `0x0101`（驻留态
不被半更新）、未知 field_id → ERROR + ABORT、P>1 显式**输入**操作数经 rank 序分段整块解锁
（与 None 哨兵路径逐位等价）+ 显式**输出**操作数在 P>1 的可恢复拒绝。

数值端到端（PUSH 填驻留 → 九个热点 op → FETCH → 对 threads 参考逐位/容差）在姊妹模块
`tests/server_hot_numeric_test.py`；harness 与几何常量复用 `tests/server_integration_test.py`，
场表与 FETCH/PUSH 助手复用 `tests/server_hot_support.py`（ADR-0028 代码行硬门要求拆分）。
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
from server_integration_test import (  # noqa: E402
    MPI_CASE_SKIP,
    NBAND,
    SERVER_BIN,
    connect,
    hello,
    ping,
    read_reply,
    spawn,
    terminate,
    wait_exit,
    shutdown,
    server_serial,
)
from server_hot_support import (  # noqa: E402
    FIELD_NAMES,
    FIELD_TABLE,
    HOT_STATUS_BAD_REQUEST,
    HOT_STATUS_NOT_READY,
    expect_hot,
    fetch_field,
    full_prepare,
    metadata,
    push_field,
    rho_fields,
    segment_counts,
    slot_index,
    try_fetch,
)

pytestmark = pytest.mark.skipif(
    not SERVER_BIN.exists(), reason=f"server 二进制缺失：{SERVER_BIN}（见姊妹模块 docstring）"
)


def same_bytes(left: np.ndarray, right: np.ndarray) -> bool:
    """逐位相等（同 dtype / 同元素数 / 同字节序）。"""
    left = np.ascontiguousarray(left).reshape(-1)
    right = np.ascontiguousarray(right).reshape(-1)
    return left.dtype == right.dtype and left.tobytes() == right.tobytes()


# ---- 门 1：25 个 field_id 全覆盖（P=1）------------------------------------------------------


def test_all_fields_fetchable(server_serial) -> None:
    """全 25 场：`full_prepare` 之后都备料齐全 ⇒ FETCH 回 status=0 且 dtype 合表、非空。"""
    process, socket_path, log = server_serial
    with closing(connect(socket_path)) as client:
        hello(client, expect_nrank=1)
        full_prepare(client)
        assert len(FIELD_TABLE) == 25, "M1 §B 冻结 26 − 25e-3b 删 5 + 25e-1a pwproj/Dij 4"
        assert sorted(field_id for field_id, _dtype, _slot in FIELD_TABLE) == [
            *range(0x0001, 0x0005),
            *range(0x0006, 0x0015),
            *range(0x0019, 0x001B),
            *range(0x002A, 0x002E),
        ], (
            "field_id 洞（25e-3b 删、id 不复用）：0x0005（全矩阵 KB 耦合）/0x0015..0x0018（D 径向四槽）"
            "/0x0029（E 组耦合槽）；0x001B..0x0028 为应力 staging 保留"
        )
        for field_id, dtype, slot in FIELD_TABLE:
            (segment,) = fetch_field(client, field_id, slot_index(slot))
            assert segment.dtype == np.dtype(dtype), FIELD_NAMES[field_id]
            if field_id == rpc.ops.FIELD_CORE_FORM_FACTOR:
                continue  # 该赝势无 core ⇒ 长度为 0 合法（不是缺料）
            assert segment.size > 0, f"{FIELD_NAMES[field_id]} 段为空"
        ping(client, token=1)
        shutdown(client)
    assert wait_exit(process, log) == 0


def test_field_roundtrip_bitwise(server_serial) -> None:
    """FETCH → PUSH(值 + 常量偏移) → FETCH：数据平面**逐位**保真（P=1）。

    偏移量按 dtype 取（f64: +0.5；c128: +(0.5+0.5j)），既证明 PUSH 真的写进驻留缓冲，
    也证明 FETCH 读的是同一条缓冲（恒等推回只能证明"没坏"，证明不了"落地"）。
    """
    process, socket_path, log = server_serial
    with closing(connect(socket_path)) as client:
        hello(client, expect_nrank=1)
        full_prepare(client)
        for field_id, dtype, slot in FIELD_TABLE:
            index = slot_index(slot)
            (before,) = fetch_field(client, field_id, index)
            offset = np.float64(0.5) if dtype is np.float64 else np.complex128(0.5 + 0.5j)
            pushed = before + offset
            push_field(client, field_id, [pushed], ik=index)
            (after,) = fetch_field(client, field_id, index)
            assert same_bytes(after, pushed), f"{FIELD_NAMES[field_id]} 往返不逐位"
        ping(client, token=2)
        shutdown(client)
    assert wait_exit(process, log) == 0


# ---- 门 2：索引槽语义 + 可恢复语义拒绝（P=1）------------------------------------------------


def test_slot_semantics(server_serial) -> None:
    """三种 `ik` 约定：非 per-k 场要 -1；per-k 场要 0 ≤ ik < nk；物种场复用槽作物种序号。"""
    process, socket_path, log = server_serial
    with closing(connect(socket_path)) as client:
        hello(client, expect_nrank=1)
        full_prepare(client)
        nk = int(metadata(client)["nk"])
        # 非 per-k 场给了 0：语义拒绝 0x0101
        status, _values, message = try_fetch(client, rpc.ops.FIELD_RHO_G, 0)
        assert status == HOT_STATUS_BAD_REQUEST and "非 per-k" in message
        # per-k 场越界：语义拒绝 0x0101
        status, _values, message = try_fetch(client, rpc.ops.FIELD_WFC, nk)
        assert status == HOT_STATUS_BAD_REQUEST and "ik 越界" in message
        # per-k 场给 -1：语义拒绝 0x0101
        status, _values, message = try_fetch(client, rpc.ops.FIELD_KINETIC, -1)
        assert status == HOT_STATUS_BAD_REQUEST and "ik ≥ 0" in message
        # 物种索引场越界：语义拒绝 0x0101
        status, _values, message = try_fetch(client, rpc.ops.FIELD_VLOC_FORM_FACTOR, 7)
        assert status == HOT_STATUS_BAD_REQUEST and "物种序号越界" in message
        # 25e-1a：新物种索引场走同一套索引判定（pwproj 径向表 + 逐物种 Dij 块）。
        for field_id in (rpc.ops.FIELD_PWPROJ_RADIAL, rpc.ops.FIELD_KB_C_BLOCK):
            status, _values, message = try_fetch(client, field_id, 7)
            assert status == HOT_STATUS_BAD_REQUEST and "物种序号越界" in message
        # PUSH 走同一套索引判定（不是只在 FETCH 侧）
        expect_hot(
            client,
            rpc.ops.OP_PUSH_FIELD,
            [rpc.ops.FIELD_RHO_G, 0, [np.zeros(4, dtype=np.complex128)]],
            HOT_STATUS_BAD_REQUEST,
            what="PUSH_FIELD 非 per-k 场给 ik=0",
        )
        ping(client, token=3)
        shutdown(client)
    assert wait_exit(process, log) == 0


def test_unready_field_recover(server_serial) -> None:
    """未 `PREPARE_EIGENSOLVE` 就取 wfc → 0x0100（可恢复：连接与 context 继续可用）。"""
    process, socket_path, log = server_serial
    with closing(connect(socket_path)) as client:
        hello(client, expect_nrank=1)
        expect_hot(client, rpc.ops.OP_INIT, [1], what="INIT")
        status, _values, message = try_fetch(client, rpc.ops.FIELD_WFC, 0)
        assert status == HOT_STATUS_NOT_READY and "备料" in message
        expect_hot(
            client,
            rpc.ops.OP_PUSH_FIELD,
            [rpc.ops.FIELD_WFC, 0, [np.zeros(1, dtype=np.complex128)]],
            HOT_STATUS_NOT_READY,
            what="PUSH_FIELD 未备料",
        )
        ping(client, token=4)
        shutdown(client)
    assert wait_exit(process, log) == 0


def test_push_mismatch_recover(server_serial) -> None:
    """段长与驻留场不符 → 0x0101；驻留内容**不被半更新**；连接继续可用。"""
    process, socket_path, log = server_serial
    with closing(connect(socket_path)) as client:
        hello(client, expect_nrank=1)
        full_prepare(client)
        (before,) = fetch_field(client, rpc.ops.FIELD_RHO_GRID)
        wrong = np.full(before.size + 1, 7.0, dtype=np.float64)
        expect_hot(
            client,
            rpc.ops.OP_PUSH_FIELD,
            [rpc.ops.FIELD_RHO_GRID, -1, [wrong]],
            HOT_STATUS_BAD_REQUEST,
            what="PUSH_FIELD 段长不符",
        )
        (after,) = fetch_field(client, rpc.ops.FIELD_RHO_GRID)
        assert same_bytes(after, before), "拒绝的 PUSH 不得改动驻留场"
        ping(client, token=5)
        shutdown(client)
    assert wait_exit(process, log) == 0


def test_unknown_field_aborts(server_serial) -> None:
    """未知 field_id → 结构不符（协议层）⇒ ERROR 帧 + ABORT（全 rank 同一判定）。"""
    process, socket_path, log = server_serial
    with closing(connect(socket_path)) as client:
        hello(client, expect_nrank=1)
        full_prepare(client)
        client.sendall(
            rpc.write_frame(rpc.ops.OP_FETCH_FIELD, rpc.encode_payload(rpc.ops.OP_FETCH_FIELD, [0x00FF, -1]))
        )
        reply_op, payload = read_reply(client)
        assert reply_op == rpc.ops.OP_ERROR
        status, message = rpc.decode_error(payload)
        assert status != 0 and message
    assert wait_exit(process, log) != 0


# ---- 门 3：P=2/4 的 gatherv/scatterv 往返逐位 ----------------------------------------------


@MPI_CASE_SKIP
@pytest.mark.parametrize("ranks", [2, 4])
def test_mpi_roundtrip_bitwise(ranks: int) -> None:
    """P>1：25 场逐段往返逐位（逐 rank 段长不同 ⇒ 真测 ragged allgather/scatterv）。"""
    directory = tempfile.mkdtemp(prefix="adm", dir="/tmp")
    process, socket_path, log = spawn(directory, ranks=ranks)
    try:
        with closing(connect(socket_path)) as client:
            hello(client, expect_nrank=ranks)
            full_prepare(client)
            for field_id, dtype, slot in FIELD_TABLE:
                index = slot_index(slot)
                segments = fetch_field(client, field_id, index)
                assert len(segments) == ranks, FIELD_NAMES[field_id]
                offset = np.float64(0.5) if dtype is np.float64 else np.complex128(0.5 + 0.5j)
                pushed = [segment + offset for segment in segments]
                push_field(client, field_id, pushed, ik=index)
                after = fetch_field(client, field_id, index)
                assert len(after) == ranks
                for position, ((left), (right)) in enumerate(zip(after, pushed, strict=True)):
                    assert same_bytes(left, right), (
                        f"{FIELD_NAMES[field_id]} 第 {position} 段 P={ranks} 往返不逐位"
                    )
            ping(client, token=ranks)
            shutdown(client)
        assert wait_exit(process, log) == 0
    finally:
        terminate(process)
        shutil.rmtree(directory, ignore_errors=True)


# ---- 门 4：P>1 显式 per-rank 操作数解锁 -----------------------------------------------------


@MPI_CASE_SKIP
@pytest.mark.parametrize("ranks", [2, 4])
def test_mpi_explicit_operand(ranks: int) -> None:
    """P>1 显式**输入**操作数：rank 序分段整块 → scatterv，与 None 哨兵路径逐位等价。

    段长由 FETCH_FIELD 探得（这正是 M1 §B2 让 FETCH 回 ragged 段的用途）；两侧把同一份数据
    用两条路径喂进核（显式整块 vs 驻留默认视图），结果必须逐位相同 —— 这既证明解锁路径
    真的把数据分下去了，也证明它与 None 路径不产生第二套语义。
    """
    directory = tempfile.mkdtemp(prefix="adm", dir="/tmp")
    process, socket_path, log = spawn(directory, ranks=ranks)
    try:
        with closing(connect(socket_path)) as client:
            hello(client, expect_nrank=ranks)
            full_prepare(client)
            nband = int(metadata(client)["nband"])
            # ① 给 wfc(0) 填逐 rank 可分段的确定值，再当显式 psi / wfc 整块发回
            wfc_counts = segment_counts(client, rpc.ops.FIELD_WFC, 0)  # = nband·ng_w(rank)
            assert len(wfc_counts) == ranks
            wave_segments = [
                np.full(count, 1.0 + 0.5j, dtype=np.complex128) for count in wfc_counts
            ]
            push_field(client, rpc.ops.FIELD_WFC, wave_segments, ik=0)
            wave_block = np.concatenate(wave_segments)
            # HPSI：显式 psi 整块 vs None（None ⇒ 驻留 wfc(0) front，两者数据相同）
            expect_hot(client, rpc.ops.OP_HPSI, [0, None, None], what="P>1 HPSI None")
            hpsi_none = fetch_field(client, rpc.ops.FIELD_HPSI_APPLY, 0)
            expect_hot(client, rpc.ops.OP_HPSI, [0, wave_block, None], what="P>1 HPSI 显式 psi")
            hpsi_explicit = fetch_field(client, rpc.ops.FIELD_HPSI_APPLY, 0)
            for left, right in zip(hpsi_none, hpsi_explicit, strict=True):
                assert same_bytes(left, right), f"P={ranks} 显式 psi 与 None 不等价"
            # RHO_FROM_WFC：显式 wfc 整块 vs None（前 nband 行）
            expect_hot(
                client, rpc.ops.OP_RHO_FROM_WFC, rho_fields(), what="P>1 RHO_FROM_WFC None"
            )
            rho_none = fetch_field(client, rpc.ops.FIELD_RHO_GRID)
            expect_hot(
                client,
                rpc.ops.OP_RHO_FROM_WFC,
                [0, wave_block, np.ones(nband, dtype=np.float64)],
                what="P>1 RHO_FROM_WFC 显式 wfc",
            )
            rho_explicit = fetch_field(client, rpc.ops.FIELD_RHO_GRID)
            for left, right in zip(rho_none, rho_explicit, strict=True):
                assert same_bytes(left, right), f"P={ranks} 显式 wfc 与 None 不等价"
            # ② GRID_TO_G：显式实空间整块 vs None（None 默认 = rho_complex 驻留）
            slab_counts = segment_counts(client, rpc.ops.FIELD_RHO_GRID)
            grid_segments = [
                np.full(count, 1.0 + 0.25j, dtype=np.complex128) for count in slab_counts
            ]
            push_field(client, rpc.ops.FIELD_RHO_COMPLEX, grid_segments)
            expect_hot(client, rpc.ops.OP_GRID_TO_G, [None, None], what="P>1 GRID_TO_G None")
            g_none = fetch_field(client, rpc.ops.FIELD_RHO_G)
            expect_hot(
                client,
                rpc.ops.OP_GRID_TO_G,
                [np.concatenate(grid_segments), None],
                what="P>1 GRID_TO_G 显式 grid",
            )
            g_explicit = fetch_field(client, rpc.ops.FIELD_RHO_G)
            for left, right in zip(g_none, g_explicit, strict=True):
                assert same_bytes(left, right), f"P={ranks} 显式 grid 与 None 不等价"
            # ③ G_TO_GRID：显式倒空间整块 vs None（None 默认 = rho_g 驻留）
            g_counts = segment_counts(client, rpc.ops.FIELD_RHO_G)
            g_segments = [
                np.full(count, 0.5 - 0.5j, dtype=np.complex128) for count in g_counts
            ]
            push_field(client, rpc.ops.FIELD_RHO_G, g_segments)
            expect_hot(client, rpc.ops.OP_G_TO_GRID, [None, None], what="P>1 G_TO_GRID None")
            grid_none = fetch_field(client, rpc.ops.FIELD_RHO_COMPLEX)
            expect_hot(
                client,
                rpc.ops.OP_G_TO_GRID,
                [np.concatenate(g_segments), None],
                what="P>1 G_TO_GRID 显式 g",
            )
            grid_explicit = fetch_field(client, rpc.ops.FIELD_RHO_COMPLEX)
            for left, right in zip(grid_none, grid_explicit, strict=True):
                assert same_bytes(left, right), f"P={ranks} 显式 g 与 None 不等价"
            # ④ 元素总数不符 / 非 1-D 整块 → 可恢复 0x0101（不 ABORT）
            expect_hot(
                client,
                rpc.ops.OP_HPSI,
                [0, np.zeros(1, dtype=np.complex128), None],
                HOT_STATUS_BAD_REQUEST,
                what="P>1 HPSI 整块元素数不符",
            )
            expect_hot(
                client,
                rpc.ops.OP_HPSI,
                [0, np.zeros((1, 1), dtype=np.complex128), None],
                HOT_STATUS_BAD_REQUEST,
                what="P>1 HPSI 整块非 1-D",
            )
            # ⑤ 显式**输出**操作数：void reply 无回传通道 ⇒ 仍可恢复拒绝
            for op, fields in (
                (rpc.ops.OP_HPSI, [0, None, wave_block]),
                (
                    rpc.ops.OP_GRID_TO_G,
                    [None, np.zeros(int(sum(g_counts)), dtype=np.complex128)],
                ),
                (
                    rpc.ops.OP_G_TO_GRID,
                    [None, np.zeros(int(sum(slab_counts)), dtype=np.complex128)],
                ),
            ):
                expect_hot(
                    client, op, fields, HOT_STATUS_BAD_REQUEST, what=f"P>1 op 0x{op:04x} 显式输出"
                )
            ping(client, token=ranks)
            shutdown(client)
        assert wait_exit(process, log) == 0, "P>1 数据平面不应触发 ABORT"
    finally:
        terminate(process)
        shutil.rmtree(directory, ignore_errors=True)
