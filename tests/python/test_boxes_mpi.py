"""wave-21/E3 + wave-22/B1：``allocate_boxes`` 真 MPI 轨下推/消费实证（mpirun 1/2/4 rank，串行）。

覆盖（真 server 子进程；缺 msgpack / server 二进制 / mpirun 时显式 skip）：
1. 1/2/4 rank：``allocate_boxes`` 经 ``OP_PREPARE_BOXES``（4 字段：legacy ``box_offsets`` +
   wave-22/B1 盒自有格点 ``box_grid_offsets``）+ legacy 四张 / 盒自有格点五张 ``FIELD_BOX_*``
   的 ``PUSH_FIELD`` 一次性下推；客户端读回的数组与**串行参考**（legacy = 既有
   ``build_atom_boxes`` / ``build_mask`` / ``calc_mask_values``；盒自有格点 =
   ``box_local_grid.build_box_local_grids`` / ``calc_local_grid_mask``）**逐位一致**（tobytes）。
2. 消费守卫 ``require_boxes`` 通过；显式 ``push_box_mask`` / ``push_box_grid_mask`` 写回后被
   FETCH 读回逐位一致。
3. positions 变更（``set_positions_charges``）⇒ 消费入口显式报错指路 ``allocate_boxes``；
   重建后恢复；s=2 公度加密 + 显式 ``box_margin`` 下推/读回与串行参考逐位一致。
4. 禁每次消费重建/重推计量：多轮消费只增 ``fetch_field``，``prepare_boxes`` 恒 1 次、
   ``push_field`` 不增（消费不触发重下推）。
5. wire 契约面常量/schema 与卡面一致（含 wave-22/B1 五场 0x0039..0x003D 与不 bump VERSION）。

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
from adm.scf.atom_box import (  # noqa: E402
    build_atom_boxes,
    build_mask,
    calc_mask_values,
)
from adm.session import Session, set_positions_charges  # noqa: E402
from adm.session._boxes import require_boxes  # noqa: E402

LATTICE = 8.0
CUTOFF = 1.0
SHAPE = (9, 9, 9)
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


def _reference() -> dict[str, np.ndarray]:
    spacing = (LATTICE / SHAPE[0], LATTICE / SHAPE[1], LATTICE / SHAPE[2])
    lengths = (LATTICE,) * 3
    boxes = build_atom_boxes(
        POSITIONS,
        np.array([RC]),
        np.zeros(2, dtype=np.int64),
        SHAPE,
        spacing,
        lengths,
    )
    mesh = RC * np.arange(1, 201, dtype=np.float64) / 200.0
    table = build_mask(15.0, RC, mesh)
    masks = [calc_mask_values(table, mesh, [box], SHAPE, spacing, lengths)[0] for box in boxes]
    return {
        "grid": np.concatenate([box.grid_indices for box in boxes]).astype(np.float64),
        "weights": np.concatenate([box.quadrature_weights for box in boxes]),
        "images": np.concatenate(
            [np.asarray(shift, dtype=np.float64) for box in boxes for shift in box.periodic_images]
        ),
        "mask": np.concatenate(masks),
    }


def _local_reference(refine: int = 1, margin: float | None = None) -> dict[str, np.ndarray]:
    """盒自有格点串行参考（box_local_grid 几何构建器 + build_mask/calc_local_grid_mask）。"""
    from adm.scf.box_local_grid import (
        build_box_local_grids,
        calc_local_grid_mask,
        resolve_box_declarations,
    )

    spacing_global = LATTICE / SHAPE[0]
    steps = (spacing_global, spacing_global, spacing_global)
    resolved_refine, resolved_margin = resolve_box_declarations(
        1, steps, np.array([refine], dtype=np.int64), margin
    )
    grids = build_box_local_grids(
        POSITIONS,
        np.array([RC]),
        np.zeros(2, dtype=np.int64),
        SHAPE,
        steps,
        (LATTICE,) * 3,
        resolved_refine,
        resolved_margin,
    )
    mesh = RC * np.arange(1, 201, dtype=np.float64) / 200.0
    table = build_mask(15.0, RC, mesh)
    counts = [int(np.prod(grid.shape)) for grid in grids]
    return {
        "origin": np.ascontiguousarray([grid.origin for grid in grids], dtype=np.float64),
        "spacing": np.ascontiguousarray([grid.spacing for grid in grids], dtype=np.float64),
        "shape": np.ascontiguousarray([grid.shape for grid in grids], dtype=np.float64),
        "weights": np.ascontiguousarray(
            np.concatenate(
                [np.full(count, float(np.prod(grid.spacing))) for grid, count in zip(grids, counts)]
            ),
            dtype=np.float64,
        ),
        "mask": np.ascontiguousarray(
            np.concatenate([calc_local_grid_mask(table, mesh, [grid])[0] for grid in grids]),
            dtype=np.float64,
        ),
    }


def _local_arrays(session: Session) -> dict[str, np.ndarray]:
    return {
        "origin": session.box_grid_origin(),
        "spacing": session.box_grid_spacing(),
        "shape": session.box_grid_shape(),
        "weights": session.box_grid_weights(),
        "mask": session.box_grid_mask(),
    }


def _rpc_counts(session: Session) -> dict[str, int]:
    return {str(item["op"]): int(item["calls"]) for item in session._impl.rpc_view()["by_op"]}


def _box_arrays(session: Session) -> dict[str, np.ndarray]:
    return {
        "grid": session.box_grid_indices(),
        "weights": session.box_quadrature_weights(),
        "images": session.box_periodic_images().reshape(-1),
        "mask": session.box_mask(),
    }


@pytest.mark.parametrize("ranks", [1, 2, 4])
def test_mpi_allocate_boxes_downlink_and_consume_matches_serial(ranks: int) -> None:
    reference = _reference()
    with _mpi_session(ranks) as session:
        _prepare(session)
        with pytest.raises(RuntimeError, match="allocate_boxes"):
            require_boxes(session)
        session.allocate_boxes(np.array([RC]), eta=15.0)
        assert session.boxes_ready is True
        assert session._impl._metadata().boxes_ready is True
        require_boxes(session)
        descriptor = session.boxes_descriptor()
        assert descriptor["nbox"] == 2
        assert descriptor["nimage_total"] == int(sum(descriptor["nimage"]))
        arrays = _box_arrays(session)
        for key, expected in reference.items():
            assert arrays[key].shape == expected.shape, key
            assert arrays[key].tobytes() == expected.tobytes(), f"{key} 与串行参考不逐位一致"
        local_reference = _local_reference()
        for key, expected in local_reference.items():
            values = _local_arrays(session)[key]
            assert values.shape == expected.shape, key
            assert values.tobytes() == expected.tobytes(), f"盒自有格点 {key} 与串行参考不逐位一致"
        assert descriptor["box_refine_by_species"] == [1]
        assert descriptor["box_margin"] == float(2.0 * LATTICE / SHAPE[0])
        assert descriptor["grid_shape"] == [
            [int(value) for value in row] for row in local_reference["shape"]
        ]
        assert descriptor["grid_npt"] == [int(np.prod(row)) for row in local_reference["shape"]]
        assert descriptor["grid_npoint"] == int(local_reference["weights"].size)
        baseline = _rpc_counts(session)
        assert baseline.get("prepare_boxes", 0) == 1
        for _ in range(5):
            require_boxes(session)
            session.boxes_descriptor()
            _box_arrays(session)
        after = _rpc_counts(session)
        assert after.get("prepare_boxes", 0) == 1
        assert after.get("push_field", 0) == baseline.get("push_field", 0)
        assert after.get("fetch_field", 0) > baseline.get("fetch_field", 0)


@pytest.mark.parametrize("ranks", [1, 2, 4])
def test_mpi_box_mask_push_consume_and_positions_invalidation(ranks: int) -> None:
    with _mpi_session(ranks) as session:
        _prepare(session)
        session.allocate_boxes(np.array([RC]), eta=15.0)
        original = session.box_mask().copy()
        old_fingerprint = session.boxes_descriptor()["positions_fingerprint"]
        session.push_box_mask(original * 0.5)
        assert session.box_mask().tobytes() == (original * 0.5).tobytes()
        set_positions_charges(session, POSITIONS.copy() + 0.25, np.array([4.0, 4.0]))
        with pytest.raises(RuntimeError, match="positions 指纹"):
            require_boxes(session)
        with pytest.raises(RuntimeError, match="allocate_boxes"):
            session.box_mask()
        session.allocate_boxes(np.array([RC]), eta=15.0)
        assert session.box_mask().size > 0
        assert session.boxes_descriptor()["positions_fingerprint"] != old_fingerprint
        require_boxes(session)


@pytest.mark.parametrize("ranks", [1, 2, 4])
def test_mpi_box_local_grid_refine_s2_downlink_matches_serial(ranks: int) -> None:
    """P=1/2/4：s=2 公度加密 + 显式 margin 下推/读回与串行参考逐位一致（自有格点五场）。"""
    reference = _local_reference(2, 1.25)
    with _mpi_session(ranks) as session:
        _prepare(session)
        session.allocate_boxes(
            np.array([RC]),
            eta=15.0,
            box_refine_by_species=np.array([2], dtype=np.int64),
            box_margin=1.25,
        )
        require_boxes(session)
        descriptor = session.boxes_descriptor()
        assert descriptor["box_refine_by_species"] == [2]
        assert descriptor["box_margin"] == 1.25
        for key, expected in reference.items():
            values = _local_arrays(session)[key]
            assert values.shape == expected.shape, key
            assert values.tobytes() == expected.tobytes(), f"盒自有格点 {key} 与串行参考不逐位一致"
        # 显式数据面：写回自有格点 mask 后 FETCH 读回逐位一致（不重下推）。
        original = session.box_grid_mask().copy()
        session.push_box_grid_mask(original * 0.5)
        assert session.box_grid_mask().tobytes() == (original * 0.5).tobytes()
        assert _rpc_counts(session).get("prepare_boxes", 0) == 1


def test_mpi_wire_constants_and_schemas() -> None:
    assert ops.OP_PREPARE_BOXES == 0x0131
    assert ops.READY_BOXES == 1 << 8
    assert ops.FIELD_BOX_GRID_INDICES == 0x0031
    assert ops.FIELD_BOX_QUADRATURE_WEIGHTS == 0x0032
    assert ops.FIELD_BOX_PERIODIC_IMAGES == 0x0033
    assert ops.FIELD_BOX_MASK == 0x0034
    # wave-22/B1（ADR-0064 D2）：盒自有格点五场（纯追加）+ prepare 载荷扩展（不 bump VERSION）。
    assert ops.FIELD_BOX_GRID_ORIGIN == 0x0039
    assert ops.FIELD_BOX_GRID_SPACING == 0x003A
    assert ops.FIELD_BOX_GRID_SHAPE == 0x003B
    assert ops.FIELD_BOX_GRID_WEIGHTS == 0x003C
    assert ops.FIELD_BOX_GRID_MASK == 0x003D
    assert ops.VERSION == 3
    assert ops.REQUEST_SCHEMA[ops.OP_PREPARE_BOXES] == (
        ops.U32,
        ops.ARRAY,
        ops.U32,
        ops.ARRAY,
    )
    assert ops.REPLY_SCHEMA[ops.OP_PREPARE_BOXES] == ()
