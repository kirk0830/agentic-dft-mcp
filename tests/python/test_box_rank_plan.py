"""wave-22/B6a-1a：盒→rank 划分计划驻留槽（threads 轨生命周期 / 构建器覆盖核验 / 守卫）。

覆盖：
1. 唯一 Python 构建器 ``build_box_partition``：owned_range 语义无重叠无遗漏 + 路由表一致
   （多组 (nbox, nrank)，含 nbox < nrank 空区间）。
2. threads 轨计划槽生命周期：setup 一次 / 同值不重建 / positions 变更显式错误指路重新 setup /
   clean 与重 setup 作废（描述符与就绪位同步）。
3. 分支闭合：非法 nbox/nrank 显式 ValueError；GPU 轨 declare-unsupported 同形桩负例。
4. 数据面：``box_rank_ranges`` / ``box_rank_route`` 读回与描述符一致（f64 精确整数语义）。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np  # noqa: I001

REPO_ROOT = Path(__file__).resolve().parents[2]
for _extra in (REPO_ROOT / "python", REPO_ROOT / "tests" / "python"):
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

import pytest  # noqa: E402

from adm.session import Session, set_positions_charges  # noqa: E402
from adm.session._box_rank import (  # noqa: E402
    build_box_partition,
    init_box_rank_plan,
    require_box_rank_plan,
)

LATTICE = 8.0
CUTOFF = 1.0
RC = 2.5
POSITIONS = np.array([[3.5, 3.9, 4.0], [4.6, 4.4, 4.5]])


def _session() -> Session:
    session = Session()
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
    return session


def _coverage_check(ranges: np.ndarray, route: np.ndarray, nbox: int) -> None:
    """owned 区间无重叠无遗漏 + 路由表与划分一致。"""
    ranges = np.asarray(ranges, dtype=np.int64).reshape(-1, 2)
    route = np.asarray(route, dtype=np.int64).reshape(-1)
    assert route.size == nbox
    assert ranges[0, 0] == 0
    assert ranges[-1, 1] == nbox
    seen: list[int] = []
    for rank, (begin, stop) in enumerate(ranges):
        assert 0 <= begin <= stop <= nbox
        if rank > 0:
            assert begin == ranges[rank - 1, 1], "区间须首尾相接（无重叠无遗漏）"
        seen.extend(range(int(begin), int(stop)))
        assert np.all(route[int(begin) : int(stop)] == rank), "route 与 owned 区间不一致"
    assert seen == list(range(nbox)), "各 rank owned 盒集合无重叠无遗漏且并集为全集"


@pytest.mark.parametrize(
    ("nbox", "nrank", "expected_ranges", "expected_route"),
    [
        (5, 1, [[0, 5]], [0, 0, 0, 0, 0]),
        (5, 2, [[0, 3], [3, 5]], [0, 0, 0, 1, 1]),
        (5, 4, [[0, 2], [2, 3], [3, 4], [4, 5]], [0, 0, 1, 2, 3]),
        (2, 4, [[0, 1], [1, 2], [2, 2], [2, 2]], [0, 1]),
        (1, 3, [[0, 1], [1, 1], [1, 1]], [0]),
        (7, 3, [[0, 3], [3, 5], [5, 7]], [0, 0, 0, 1, 1, 2, 2]),
    ],
)
def test_build_box_partition_owned_range_coverage_and_route(
    nbox: int, nrank: int, expected_ranges: list[list[int]], expected_route: list[int]
) -> None:
    ranges, route = build_box_partition(nbox, nrank)
    assert ranges.tolist() == expected_ranges
    assert route.tolist() == expected_route
    _coverage_check(ranges, route, nbox)


@pytest.mark.parametrize("nbox,nrank", [(0, 1), (1, 0), (-1, 2), (2, -1)])
def test_build_box_partition_rejects_invalid_counts(nbox: int, nrank: int) -> None:
    with pytest.raises(ValueError):
        build_box_partition(nbox, nrank)


@pytest.mark.parametrize("nbox,nrank", [(True, 1), (1, True), (2.0, 1), (1, 1.5)])
def test_build_box_partition_rejects_bool_and_non_integer(nbox, nrank) -> None:
    with pytest.raises(ValueError):
        build_box_partition(nbox, nrank)


def test_threads_plan_lifecycle_same_value_no_rebuild_and_guards() -> None:
    session = _session()
    try:
        with pytest.raises(RuntimeError, match="allocate_boxes"):
            session.box_rank_descriptor()
        session.allocate_boxes(np.array([RC]), eta=15.0)
        assert session.box_rank_ready is False
        with pytest.raises(RuntimeError, match="init_box_rank_plan"):
            require_box_rank_plan(session)
        session.init_box_rank_plan()
        assert session.box_rank_ready is True
        descriptor = session.box_rank_descriptor()
        assert descriptor["nbox"] == 2
        assert descriptor["nrank"] == 1
        assert descriptor["owned_ranges"] == [[0, 2]]
        assert descriptor["route"] == [0, 0]
        assert descriptor["build_count"] == 1
        assert descriptor["fields"] == {
            "ranges": "box_rank_ranges",
            "route": "box_rank_route",
        }
        _coverage_check(session.box_rank_ranges(), session.box_rank_route(), 2)
        assert session.box_rank_ranges().tolist() == [[0.0, 2.0]]
        assert session.box_rank_route().tolist() == [0.0, 0.0]
        # 同值不重建：重复 init 不增 build_count，不重复下推。
        session.init_box_rank_plan()
        assert session.box_rank_descriptor()["build_count"] == 1
        # 格点声明指纹变更（positions 移动）⇒ 消费入口显式错误指路重新 setup/allocate_boxes。
        set_positions_charges(session, POSITIONS.copy() + 0.25, np.array([4.0, 4.0]))
        for call in (session.box_rank_descriptor, session.box_rank_ranges, session.init_box_rank_plan):
            with pytest.raises(RuntimeError, match="allocate_boxes"):
                call()
        session.allocate_boxes(np.array([RC]), eta=15.0)
        assert session.box_rank_ready is False
        session.init_box_rank_plan()
        moved = session.box_rank_descriptor()
        assert moved["build_count"] == 2
        # 重 setup / clean 作废计划槽（就绪位归零）。
        session.setup((np.eye(3) * LATTICE).ravel(), CUTOFF, np.zeros((1, 3)))
        assert session.box_rank_ready is False
        session.clean()
        assert session.box_rank_ready is False
    finally:
        session.close()


def test_gpu_track_rejects_box_rank_plan_declare_unsupported() -> None:
    class _GpuStub:
        backend = "gpu"

    with pytest.raises(NotImplementedError, match="declare-unsupported"):
        init_box_rank_plan(_GpuStub())
    with pytest.raises(NotImplementedError, match="declare-unsupported"):
        require_box_rank_plan(_GpuStub())
    try:
        gpu_session = Session(backend="gpu")
    except Exception as error:  # 缺 cupy/设备：显式 skip，不冒充通过
        pytest.skip(f"GPU 轨不可用（{type(error).__name__}: {error}）")
    try:
        for name in ("init_box_rank_plan", "box_rank_descriptor", "box_rank_ranges", "box_rank_route"):
            with pytest.raises(NotImplementedError, match="declare-unsupported"):
                getattr(gpu_session, name)()
        with pytest.raises(NotImplementedError, match="declare-unsupported"):
            _ = gpu_session.box_rank_ready
    finally:
        gpu_session.close()
