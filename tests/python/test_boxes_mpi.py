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


# ---- wave-22/B2a：S1/S2 盒缓存表真 MPI 轨（1/2/4 rank 逐位对串行参考 + 计量 + 守卫）--------

SI_PP = REPO_ROOT / "tests" / "data" / "Si.pz-n-nc.UPF"


def _prepare_pwproj(session: Session) -> dict:
    """wave-22/B2a 全链准备：setup + forces + positions + pwproj 三表 + 盒几何（未 init 缓存）。"""
    from adm.io import read_upf  # noqa: PLC0415
    from adm.session import init_pwproj_tables  # noqa: PLC0415

    upf = read_upf(SI_PP)
    angular = np.array(
        [int(item["angular_momentum"]) for item in upf["nonlocal"]["beta"]], dtype=np.int32
    )
    nmesh = int(np.asarray(upf["mesh"]["r"]).size)
    session.setup((np.eye(3) * LATTICE).ravel(), CUTOFF, np.zeros((1, 3)))
    session.allocate_eigensolve(2, 2)
    session.allocate_kb(angular, 2)
    session.allocate_forces(
        2,
        [angular],
        [nmesh],
        np.array([0], dtype=np.uint8),
        np.zeros(2, dtype=np.int32),
        4.0,
    )
    set_positions_charges(session, POSITIONS.copy(), np.array([4.0, 4.0]))
    init_pwproj_tables(session, [upf])
    return upf


def _cache_arrays(session: Session) -> dict[str, np.ndarray]:
    return {
        "beta_y_uniform": session.box_beta_y_uniform(),
        "beta_y_spherical": session.box_beta_y_spherical(),
        "short_values": session.box_short_values(),
        "upload_weights": session.box_upload_weights(),
        "upload_offsets": session.box_upload_offsets(),
    }


def _serial_cache_reference() -> dict[str, np.ndarray]:
    """串行参考（threads 轨同 C++ 代码路径）：全套 S2 表 + 描述符标量。"""
    from adm.session import init_box_cache  # noqa: PLC0415

    session = Session()
    try:
        upf = _prepare_pwproj(session)
        session.allocate_boxes(
            np.array([RC]),
            eta=15.0,
            spherical_radial_order=6,
            spherical_angular_order=7,
        )
        init_box_cache(session, [upf])
        descriptor = session.box_cache_descriptor()
        arrays = {key: np.array(value, copy=True) for key, value in _cache_arrays(session).items()}
        return {**arrays, "descriptor": descriptor}
    finally:
        session.close()


@pytest.mark.parametrize("ranks", [1, 2, 4])
def test_mpi_box_cache_tables_match_serial_bitwise_and_counts(ranks: int) -> None:
    """1/2/4 rank：S1/S2 驻留侧构建（OP_PREPARE_BOX_CACHE）+ 五场读回对串行逐位 + 计量。"""
    from adm.session import init_box_cache  # noqa: PLC0415

    reference = _serial_cache_reference()
    with _mpi_session(ranks) as session:
        upf = _prepare_pwproj(session)
        session.allocate_boxes(
            np.array([RC]),
            eta=15.0,
            spherical_radial_order=6,
            spherical_angular_order=7,
        )
        init_box_cache(session, [upf])
        descriptor = session.box_cache_descriptor()
        assert descriptor["nbox"] == 2
        assert descriptor["beta_y_uniform_rows"] == [4, 4]
        assert descriptor["beta_y_spherical_rows"] == [4]
        for key in reference["descriptor"]:
            if key in ("s1_key", "s2_key", "box_geometry_fingerprint", "fields"):
                continue
            if isinstance(reference["descriptor"][key], (int, str, list)):
                assert descriptor[key] == reference["descriptor"][key], key
        arrays = _cache_arrays(session)
        for key, expected in arrays.items():
            assert expected.tobytes() == reference[key].tobytes(), f"{key} 与串行参考不逐位一致"
        # 门 4：MPI setup 一次计量（RPC 见证）：重复缓存读不增 prepare_box_cache、不增计数；
        # 重复 init_box_cache（同 key）不再构造 CubicSpline（计数不变）。
        baseline = _rpc_counts(session)
        assert baseline.get("prepare_box_cache", 0) == 1
        assert descriptor["spline_build_count"] == 2 * descriptor["nspecies"]
        assert descriptor["table_build_count"] == 1
        for _ in range(4):
            session.box_cache_descriptor()
            _cache_arrays(session)
        after_reads = _rpc_counts(session)
        assert after_reads.get("prepare_box_cache", 0) == 1
        assert after_reads.get("fetch_field", 0) > baseline.get("fetch_field", 0)
        init_box_cache(session, [upf])
        repeat = session.box_cache_descriptor()
        assert repeat["spline_build_count"] == descriptor["spline_build_count"]
        assert repeat["table_build_count"] == descriptor["table_build_count"]
        # 显式数据访问：写回缓存表后 FETCH 读回逐位一致。
        original = session.box_short_values().copy()
        session.push_box_short_values(original * 0.5)
        assert session.box_short_values().tobytes() == (original * 0.5).tobytes()
        session.push_box_short_values(original)


@pytest.mark.parametrize("ranks", [1, 2, 4])
def test_mpi_box_cache_positions_rc_invalidation_and_s1_retention(ranks: int) -> None:
    """positions 移动：S1 不重建、S2 失效重建；rc 变更：S1/S2 都失效；缺缓存显式报错。"""
    from adm.session import init_box_cache  # noqa: PLC0415

    with _mpi_session(ranks) as session:
        upf = _prepare_pwproj(session)
        with pytest.raises(RuntimeError, match="allocate_boxes"):
            session.box_cache_descriptor()
        session.allocate_boxes(np.array([RC]), eta=15.0)
        assert session._impl._metadata().stress_ready is False  # 解耦应力门
        init_box_cache(session, [upf])
        first = session.box_cache_descriptor()
        assert first["spline_build_count"] == 2
        set_positions_charges(session, POSITIONS.copy() + 0.25, np.array([4.0, 4.0]))
        with pytest.raises(RuntimeError, match="positions 指纹"):
            session.boxes_descriptor()
        session.allocate_boxes(np.array([RC]), eta=15.0)
        with pytest.raises(RuntimeError, match="init_box_cache"):
            session.box_cache_descriptor()
        init_box_cache(session, [upf])
        moved = session.box_cache_descriptor()
        assert moved["s1_key"] == first["s1_key"]
        assert moved["s2_key"] != first["s2_key"]
        assert moved["spline_build_count"] == first["spline_build_count"]  # S1 β 不失效
        assert moved["table_build_count"] == 2  # S2 失效重建
        session.allocate_boxes(np.array([RC + 0.2]), eta=15.0)
        init_box_cache(session, [upf])
        widened = session.box_cache_descriptor()
        assert widened["s1_key"] != moved["s1_key"]
        assert widened["spline_build_count"] == 4
        assert widened["table_build_count"] == 3
        arrays = _cache_arrays(session)
        assert arrays["short_values"].size == int(session.boxes_descriptor()["grid_npoint"])


def test_mpi_box_cache_wire_constants_and_schemas() -> None:
    """wave-22/B2a wire 契约：op/ready/五场纯追加 + schema + 不 bump VERSION。"""
    assert ops.OP_PREPARE_BOX_CACHE == 0x0133
    assert ops.READY_BOX_CACHE == 1 << 11
    assert ops.FIELD_BOX_BETAY_UNIFORM == 0x003E
    assert ops.FIELD_BOX_BETAY_SPHERICAL == 0x003F
    assert ops.FIELD_BOX_SHORT_VALUES == 0x0040
    assert ops.FIELD_BOX_UPLOAD_WEIGHTS == 0x0041
    assert ops.FIELD_BOX_UPLOAD_OFFSETS == 0x0042
    assert ops.VERSION == 3
    assert ops.REQUEST_SCHEMA[ops.OP_PREPARE_BOX_CACHE] == (
        ops.ARRAY,
        ops.ARRAY,
        ops.ARRAY,
        ops.RAGGED,
        ops.RAGGED,
        ops.U64,
        ops.U64,
    )
    assert ops.REPLY_SCHEMA[ops.OP_PREPARE_BOX_CACHE] == (ops.U64, ops.U64)


@pytest.mark.parametrize("ranks", [1, 2, 4])
def test_mpi_box_coupling_descriptor_parity_and_act_points_to_b6(ranks: int) -> None:
    """wave-22/B4：S2 耦合派生表随既有 OP_PREPARE_BOX_CACHE 构建（描述符/新标量跨轨一致）；
    MPI 轨盒耦合 act 显式指路 B6（本卡只建本地核与 threads 原语）。"""
    from adm.session import accumulate_boxes_to_grid, init_box_cache, upload_wave_to_boxes  # noqa: PLC0415

    reference = _serial_cache_reference()
    with _mpi_session(ranks) as session:
        upf = _prepare_pwproj(session)
        session.allocate_boxes(np.array([RC]), eta=15.0)
        init_box_cache(session, [upf])
        descriptor = session.box_cache_descriptor()
        for key in ("stencil_grid_refine", "stencil_grid_shape", "stencil_grid_npt",
                    "stencil_grid_node_aligned", "coupling_cache_bytes"):
            assert descriptor[key] == reference["descriptor"][key], key
        assert descriptor["stencil_grid_refine"] == 1
        assert descriptor["stencil_grid_shape"] == [9, 9, 9]
        assert descriptor["stencil_grid_node_aligned"] is True
        # MPI 轨 act 原语显式指路 B6（不静默本地算、不走第二套）。
        ng = int(np.asarray(session.map_wave(0).g_index_glb).size)
        batch = np.zeros((1, ng), dtype=np.complex128)
        with pytest.raises(NotImplementedError, match="B6"):
            upload_wave_to_boxes(session, 0, batch, route="grid_gather")
        with pytest.raises(NotImplementedError, match="B6"):
            session.upload_wave_to_boxes(0, batch, route="spline")
        total = int(descriptor["vloc_sr_point_count"])
        box_values = np.zeros((1, total), dtype=np.complex128)
        grid = np.zeros((1, int(np.prod(descriptor["stencil_grid_shape"]))), dtype=np.complex128)
        with pytest.raises(NotImplementedError, match="B6"):
            accumulate_boxes_to_grid(session, box_values, 1, grid)
        with pytest.raises(NotImplementedError, match="B6"):
            session.accumulate_boxes_to_grid(box_values, 1, grid)
