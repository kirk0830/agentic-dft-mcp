"""wave-22/B6a-1a：盒→rank 划分计划驻留槽真 MPI 轨（mpirun 1/2/4 rank，串行）。

覆盖（真 server 子进程；缺 msgpack / server 二进制 / mpirun 时显式 skip）：
1. 1/2/4 rank：``init_box_rank_plan`` 经 ``OP_PREPARE_BOX_RANK`` 一次性下推 owned_range 划分与
   盒→rank 路由表；描述符/读回与 Python 单一构建器 ``build_box_partition(nbox, P)`` 逐位一致；
   各 rank owned 盒集合无重叠无遗漏且路由表与划分一致。
2. setup 一次计量（RPC 见证）：重复消费/重复同值 init 不重下推（``prepare_box_rank`` 恒 1）。
3. positions 指纹变更 ⇒ 消费入口显式错误指路重新 setup/``allocate_boxes``；重建后 build_count 增；
   clean 作废计划槽（就绪位归零）。
4. wire 契约面常量/schema（纯追加、不 bump VERSION）。

本模块 spawn 子进程（mpirun/server），已列在 ``tools/run_python_tests.sh`` 串行分组。
"""

from __future__ import annotations

import contextlib
import os
import shutil
import subprocess
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
pytest.importorskip("msgpack", reason="MPI 骨架需要 msgpack codec（abk-py/mpi 轨）")
try:
    import adm._core  # noqa: F401
except ImportError:  # pragma: no cover - 纯 Python 环境路径
    pytest.skip("需要 C++ 扩展 adm._core", allow_module_level=True)

from adm.rpc import ops  # noqa: E402
from adm.session import Session, set_positions_charges  # noqa: E402
from adm.session._box_rank import build_box_partition  # noqa: E402

LATTICE = 8.0
CUTOFF = 1.0
RC = 2.5
POSITIONS = np.array([[3.5, 3.9, 4.0], [4.6, 4.4, 4.5]])

SERVER_BIN = Path(
    os.environ.get("ADM_SERVER_BIN", str(REPO_ROOT / "build-server" / "server" / "adm_compute_server"))
)
SERIAL_BIN = Path(
    os.environ.get(
        "ADM_SERVER_BIN_SERIAL", str(REPO_ROOT / "build-server-off" / "server" / "adm_compute_server")
    )
)


def _server_problem(ranks: int) -> str | None:
    binary = SERVER_BIN if ranks > 1 else (SERIAL_BIN if SERIAL_BIN.exists() else SERVER_BIN)
    if not binary.exists():
        return f"缺 server 二进制 {binary}"
    listing = subprocess.run(["ldd", str(binary)], capture_output=True, text=True, check=False)
    if "not found" in listing.stdout:
        return "server 动态库不可解析（须运行在依赖环境/runner 下）"
    if ranks > 1 and shutil.which("mpirun") is None:
        return "ranks>1 需要 PATH 上的 mpirun"
    return None


def _server_binary(ranks: int) -> str:
    if ranks > 1 or not SERIAL_BIN.exists():
        return str(SERVER_BIN)
    return str(SERIAL_BIN)


@contextlib.contextmanager
def _mpi_session(ranks: int) -> Iterator[Session]:
    problem = _server_problem(ranks)
    if problem is not None:
        pytest.skip(problem)
    session = Session(backend="mpi", n_ranks=ranks, server_binary=_server_binary(ranks))
    try:
        yield session
    finally:
        impl = session._impl
        try:
            if not impl.closed:
                impl.clean()
        finally:
            close = getattr(impl, "close", None)
            if close is not None:
                close()


def _prepare(session: Session) -> None:
    session.setup((np.eye(3) * LATTICE).ravel(), CUTOFF, np.zeros((1, 3)))
    session.allocate_eigensolve(2, 2)
    session.allocate_kb(np.array([0], dtype=np.int32), 2)
    session.allocate_forces(
        2,
        [np.array([0], dtype=np.int32)],
        [4],
        np.array([0], dtype=np.uint8),
        np.array([0, 0], dtype=np.int32),
        4.0,
    )
    set_positions_charges(session, POSITIONS.copy(), np.array([4.0, 4.0]))


def _rpc_counts(session: Session) -> dict[str, int]:
    return {str(item["op"]): int(item["calls"]) for item in session._impl.rpc_view()["by_op"]}


def _coverage_check(descriptor: dict, nbox: int) -> None:
    ranges = np.asarray(descriptor["owned_ranges"], dtype=np.int64).reshape(-1, 2)
    route = np.asarray(descriptor["route"], dtype=np.int64).reshape(-1)
    assert route.size == nbox
    assert ranges[0, 0] == 0 and ranges[-1, 1] == nbox
    seen: list[int] = []
    for rank, (begin, stop) in enumerate(ranges):
        assert 0 <= begin <= stop <= nbox
        if rank > 0:
            assert begin == ranges[rank - 1, 1]
        seen.extend(range(int(begin), int(stop)))
        assert np.all(route[int(begin) : int(stop)] == rank)
    assert seen == list(range(nbox))


@pytest.mark.parametrize("ranks", [1, 2, 4])
def test_mpi_box_rank_plan_downlink_matches_builder_and_lifecycle(ranks: int) -> None:
    expected_ranges, expected_route = build_box_partition(2, ranks)
    with _mpi_session(ranks) as session:
        _prepare(session)
        session.allocate_boxes(np.array([RC]), eta=15.0)
        assert session.box_rank_ready is False
        with pytest.raises(RuntimeError, match="init_box_rank_plan"):
            session.box_rank_descriptor()
        session.init_box_rank_plan()
        assert session.box_rank_ready is True
        assert session._impl._metadata().box_rank_ready is True
        descriptor = session.box_rank_descriptor()
        assert descriptor["nbox"] == 2
        assert descriptor["nrank"] == ranks
        assert descriptor["owned_ranges"] == expected_ranges.tolist()
        assert descriptor["route"] == expected_route.tolist()
        assert descriptor["build_count"] == 1
        _coverage_check(descriptor, 2)
        assert session.box_rank_ranges().tolist() == expected_ranges.astype(float).tolist()
        assert session.box_rank_route().tolist() == expected_route.astype(float).tolist()
        # setup 一次计量（RPC 见证）：重复读不增 prepare_box_rank；同值 init 不重下推。
        baseline = _rpc_counts(session)
        assert baseline.get("prepare_box_rank", 0) == 1
        for _ in range(3):
            session.box_rank_descriptor()
            session.box_rank_ranges()
            session.box_rank_route()
        after_reads = _rpc_counts(session)
        assert after_reads.get("prepare_box_rank", 0) == 1
        assert after_reads.get("fetch_field", 0) > baseline.get("fetch_field", 0)
        session.init_box_rank_plan()
        assert _rpc_counts(session).get("prepare_box_rank", 0) == 1
        assert session.box_rank_descriptor()["build_count"] == 1
        # positions 指纹变更 ⇒ 显式错误指路重新 setup/allocate_boxes；重建后 build_count 增。
        set_positions_charges(session, POSITIONS.copy() + 0.25, np.array([4.0, 4.0]))
        with pytest.raises(RuntimeError, match="allocate_boxes"):
            session.box_rank_descriptor()
        with pytest.raises(RuntimeError, match="allocate_boxes"):
            session.init_box_rank_plan()
        session.allocate_boxes(np.array([RC]), eta=15.0)
        assert session.box_rank_ready is False
        session.init_box_rank_plan()
        rebuilt = session.box_rank_descriptor()
        assert rebuilt["build_count"] == 2
        assert rebuilt["positions_fingerprint"] != descriptor["positions_fingerprint"]
        _coverage_check(rebuilt, 2)
        # clean 作废计划槽（就绪位归零，随后消费指路重新 setup/allocate_boxes）。
        session.clean()
        assert session._impl._metadata().box_rank_ready is False
        with pytest.raises(RuntimeError, match="allocate_boxes"):
            session.box_rank_descriptor()


def test_mpi_box_rank_wire_constants_and_schemas() -> None:
    assert ops.OP_PREPARE_BOX_RANK == 0x0137
    assert ops.READY_BOX_RANK == 1 << 16
    assert ops.FIELD_BOX_RANK_RANGES == 0x0047
    assert ops.FIELD_BOX_RANK_ROUTE == 0x0048
    assert ops.VERSION == 3
    assert ops.REQUEST_SCHEMA[ops.OP_PREPARE_BOX_RANK] == (
        ops.U32,
        ops.U32,
        ops.U64,
        ops.U64,
        ops.ARRAY,
        ops.ARRAY,
    )
    assert ops.REPLY_SCHEMA[ops.OP_PREPARE_BOX_RANK] == (ops.U64,)
