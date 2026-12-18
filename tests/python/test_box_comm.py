"""原子小盒 MPI 通信基础设施验收（wave-18/B1，ADR-0058 D4 阶段 B）。

三块覆盖（全部数值对照，不只看形状）：

1. **通信计划**（串行 mock MPI，无需 server）：``build_box_communication_plan`` 的
   ``box_to_sources`` / 发送-接收计数/位移 / ``point_owner`` / ``point_offset`` 对**独立
   循环参考**逐值一致（单 box 单 rank、单 box 跨 2 rank、多 box 多 rank 含重叠盒）；
   以及串行（P=1 mock ``adm.parallel`` 绑定）下 C++ ``exchange_slab_to_box`` /
   ``exchange_box_to_slab`` 与稠密参考逐值一致（含重叠盒累加）。
2. **MPI 集成**（真 server，P=1/2/4，合成数据）：``exchange_slab_to_box`` 逐盒与串行参考
   逐值一致（容差 1e-14）；``exchange_box_to_slab`` 与串行参考一致且**重叠盒累加**正确。
3. **mask 下行协议**：``OP_PREPARE_MASK_RADIAL`` + ``OP_PUSH_FIELD(FIELD_MASK_RADIAL)``
   的驻留回读逐位一致；未备料/物种越界/长度不符的可恢复拒绝；wire 码值与字段 schema
   跟卡面钉死（golden 帧语料在 ``tests/python/test_rpc_codec.py`` 覆盖）。

**协议名与卡面**：wire 数值与卡面一致（``OP_EXCHANGE_SLAB_TO_BOX`` 0x0230 /
``OP_EXCHANGE_BOX_TO_SLAB`` 0x0231 / ``OP_PREPARE_MASK_RADIAL`` 0x0130 /
``FIELD_MASK_RADIAL`` 0x0030）；op 名按 ADR-0060 D6 还原为 B1 卡契约名（双端同步）。

**C++ 布局口径**（独立参考函数的依据）：密度实空间缓冲 z 外层、平面内 x 最快（``flat =
z·nx·ny + iy·nx + ix``）；``AtomBox.grid_indices`` 是 numpy C-order（z 最快，
``(ix·ny + iy)·nz + iz``）。两套线性化互换需要 ``mesh_shape``（见 ``box_comm`` docstring）。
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
try:  # 无 C++ 扩展（纯 Python CI job）时整个模块显式 skip，不算通过
    import adm.parallel as parallel_binding
except ImportError:  # pragma: no cover - 纯 Python 环境路径
    pytest.skip("需要 C++ 扩展 adm._core（adm.parallel 绑定）", allow_module_level=True)

from adm.rpc import ops  # noqa: E402
from adm.scf.atom_box import build_atom_boxes  # noqa: E402
from adm.session import Session  # noqa: E402
from adm.session._mpi import mask as mask_downlink  # noqa: E402
from adm.session._mpi.box_comm import (  # noqa: E402
    BoxCommunicationPlan,
    build_box_communication_plan,
    exchange_box_to_slab,
    exchange_slab_to_box,
)
from adm.session._mpi.transport import RpcStatusError  # noqa: E402

#: 合成网格：8 Bohr 立方胞 + cutoff 1.0 Hartree ⇒ ngrid (9, 9, 9)（与 server 集成夹具同源）。
LATTICE_LENGTH = 8.0
CUTOFF_HARTREE = 1.0
MESH_SHAPE = (9, 9, 9)

TOL = 1e-14

SERVER_BIN = Path(
    os.environ.get("ADM_SERVER_BIN", str(REPO_ROOT / "build-server" / "server" / "adm_compute_server"))
)
SERIAL_BIN = Path(
    os.environ.get(
        "ADM_SERVER_BIN_SERIAL", str(REPO_ROOT / "build-server-off" / "server" / "adm_compute_server")
    )
)


# --------------------------------------------------------------------------- 独立参考


def _spacing_and_lengths(shape: tuple[int, int, int]) -> tuple[tuple[float, ...], tuple[float, ...]]:
    lengths = (LATTICE_LENGTH,) * 3
    spacing = tuple(LATTICE_LENGTH / float(count) for count in shape)
    return spacing, lengths


def _density_indices(grid_indices: np.ndarray, shape: tuple[int, int, int]) -> np.ndarray:
    """小盒 C-order 展平下标 → density 实空间布局槽位（独立算式：逐轴拆解，不查表）。"""
    nx, ny, nz = shape
    flat = np.asarray(grid_indices, dtype=np.int64)
    ix = flat // (ny * nz)
    iy = (flat // nz) % ny
    iz = flat % nz
    return iz * (nx * ny) + iy * nx + ix


def _density_partition(shape: tuple[int, int, int], n_ranks: int, rank: int = 0):
    """密度（fullmesh）划分：``ns_total = nx·ny``、z 层按 T005 同式连续切段。"""
    nx, ny, nz = shape
    stick_len = [nz] * (nx * ny)
    return parallel_binding.build_fft_partition_contiguous(stick_len, nz, n_ranks, rank)


def _expected_owner_and_offset(
    box, shape: tuple[int, int, int], nplane: np.ndarray, plane_start: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """循环参考实现：逐点求 ``(slab owner, owner slab 内局部偏移)``（与向量化实现独立）。"""
    nx, ny, nz = shape
    owners: list[int] = []
    offsets: list[int] = []
    for value in np.asarray(box.grid_indices, dtype=np.int64):
        iz = int(value) % nz
        plane = int(value) // nz
        iy = plane % ny
        ix = plane // ny
        owner = max(
            index for index in range(int(nplane.size)) if int(plane_start[index]) <= iz
        )
        owners.append(owner)
        offsets.append((iz - int(plane_start[owner])) * (nx * ny) + iy * nx + ix)
    return np.asarray(owners, dtype=np.int32), np.asarray(offsets, dtype=np.int64)


def _boxes(shape: tuple[int, int, int], positions: np.ndarray, radii: np.ndarray) -> list:
    spacing, lengths = _spacing_and_lengths(shape)
    species = np.zeros(positions.shape[0], dtype=np.int64)
    return build_atom_boxes(positions, radii, species, shape, spacing, lengths)


def _two_overlapping_boxes(shape: tuple[int, int, int]) -> list:
    positions = np.array([[3.5, 3.9, 4.0], [4.6, 4.4, 4.5]])
    return _boxes(shape, positions, np.array([3.0, 2.6]))


# --------------------------------------------------------------------------- 1. 计划


def test_plan_single_box_single_rank() -> None:
    """单 box 单 rank：source_ranks=[0]、计数 = 盒点数、偏移 = 独立密度槽位。"""
    shape = (6, 6, 8)
    boxes = _boxes(shape, np.array([[1.5, 1.7, 2.0]]), np.array([2.2]))
    boxes = [box for box in boxes if box.grid_indices.size]
    assert boxes, "测试夹具的盒不应为空"
    partition = _density_partition(shape, 1, 0)
    plan = build_box_communication_plan(boxes, partition, 0, 1, shape)
    npts = int(boxes[0].grid_indices.size)
    assert plan.box_to_sources == {0: [0]}
    assert int(plan.box_offsets[-1]) == npts
    assert np.array_equal(plan.send_counts, np.array([npts], dtype=np.int64))
    assert np.array_equal(plan.recv_counts, np.array([npts], dtype=np.int64))
    assert np.array_equal(plan.send_displacements, np.array([0], dtype=np.int64))
    assert np.array_equal(plan.recv_displacements, np.array([0], dtype=np.int64))
    assert np.all(plan.point_owner == 0)
    expected_offsets = _density_indices(boxes[0].grid_indices, shape)
    assert np.array_equal(plan.point_offset, expected_offsets)


def test_plan_single_box_spans_two_ranks() -> None:
    """单 box 跨 2 rank：source_ranks=[0, 1]；逐 rank 计数/位移与循环参考逐值一致。"""
    shape = (4, 4, 8)
    boxes = _boxes(shape, np.array([[2.0, 2.0, 4.0]]), np.array([3.0]))
    boxes = [box for box in boxes if box.grid_indices.size]
    nplanes = np.array([4, 4], dtype=np.int64)
    starts = np.array([0, 4], dtype=np.int64)
    npts = int(boxes[0].grid_indices.size)
    expected_owner, expected_offset = _expected_owner_and_offset(boxes[0], shape, nplanes, starts)
    assert set(expected_owner.tolist()) == {0, 1}, "夹具盒须真跨 2 rank"
    for rank in (0, 1):
        plan = build_box_communication_plan(boxes, _density_partition(shape, 2, rank), rank, 2, shape)
        assert plan.box_to_sources == {0: [0, 1]}
        assert np.array_equal(plan.point_owner, expected_owner)
        assert np.array_equal(plan.point_offset, expected_offset)
        owned = np.bincount(expected_owner, minlength=2).astype(np.int64)
        assert int(plan.recv_counts.sum()) == npts
        assert np.array_equal(plan.recv_counts, owned)
        assert np.array_equal(plan.recv_displacements, np.array([0, int(owned[0])]))
        assert plan.send_counts.tolist() == [int(owned[rank])] * 2
        assert np.array_equal(plan.send_displacements, np.array([0, int(owned[rank])]))


def test_plan_multi_box_multi_rank() -> None:
    """多 box 多 rank（含重叠盒）：source_ranks 正确、点数/偏移拼接序 = box 升序。"""
    shape = (8, 8, 8)
    boxes = _two_overlapping_boxes(shape)
    assert len(boxes) == 2
    overlap = np.intersect1d(boxes[0].grid_indices, boxes[1].grid_indices)
    assert overlap.size > 0, "夹具两盒须重叠"
    nplanes = np.array([2, 2, 2, 2], dtype=np.int64)
    starts = np.array([0, 2, 4, 6], dtype=np.int64)
    owners: list[np.ndarray] = []
    offsets: list[np.ndarray] = []
    for box in boxes:
        expected_owner, expected_offset = _expected_owner_and_offset(box, shape, nplanes, starts)
        owners.append(expected_owner)
        offsets.append(expected_offset)
    for rank in (0, 2):
        plan = build_box_communication_plan(
            boxes, _density_partition(shape, 4, rank), rank, 4, shape
        )
        concat_owner = np.concatenate(owners)
        concat_offset = np.concatenate(offsets)
        assert np.array_equal(plan.point_owner, concat_owner)
        assert np.array_equal(plan.point_offset, concat_offset)
        cursor = 0
        for index, box in enumerate(boxes):
            stop = cursor + int(box.grid_indices.size)
            assert plan.box_to_sources[index] == sorted(set(owners[index].tolist()))
            assert int(plan.box_offsets[index]) == cursor
            cursor = stop
        assert int(plan.box_offsets[-1]) == cursor
        owned = np.bincount(concat_owner, minlength=4).astype(np.int64)
        assert np.array_equal(plan.recv_counts, owned)
        assert np.array_equal(plan.send_counts, np.full(4, int(owned[rank]), dtype=np.int64))
        assert np.array_equal(plan.recv_displacements, np.concatenate([[0], np.cumsum(owned)[:-1]]))
    # 重叠盒共享的格点 ⇒ 同一 density 槽位（累加语义的前提）
    shared = _density_indices(overlap, shape)
    assert np.unique(shared).size == shared.size


def test_plan_rejects_inconsistent_inputs() -> None:
    """划分/秩参数不自洽立即 ValueError（不静默产出垃圾计划）。"""
    shape = (4, 4, 8)
    boxes = _boxes(shape, np.array([[2.0, 2.0, 2.0]]), np.array([2.0]))
    partition = _density_partition(shape, 2, 0)
    with pytest.raises(ValueError):
        build_box_communication_plan(boxes, partition, 0, 4, shape)  # n_ranks ≠ nrank
    with pytest.raises(ValueError):
        build_box_communication_plan(boxes, partition, 2, 2, shape)  # rank 越界
    with pytest.raises(ValueError):
        build_box_communication_plan(boxes, partition, 0, 2, (8, 8, 8))  # nx·ny ≠ ns_total


# --------------------------------------------------------------------------- 1b. 串行 C++ 交换


def test_serial_binding_exchange_matches_dense_reference() -> None:
    """P=1 mock 域：C++ free function 与稠密参考逐值一致（正向取块 + 反向累加）。"""
    shape = (6, 6, 8)
    boxes = _two_overlapping_boxes(shape)
    npt = int(np.prod(shape))
    partition = _density_partition(shape, 1, 0)
    plan = build_box_communication_plan(boxes, partition, 0, 1, shape)
    cpp_plan = parallel_binding.BoxCommunicationPlan(plan.point_owner, plan.point_offset)
    assert parallel_binding.is_box_plan_valid(partition, cpp_plan, plan.box_offsets)
    domain = parallel_binding.CommunicationDomain()
    generator = np.random.default_rng(20261218)
    slab = generator.normal(size=npt) + 1j * generator.normal(size=npt)
    box_buffer = np.zeros(int(plan.box_offsets[-1]), dtype=np.complex128)
    parallel_binding.exchange_slab_to_box(
        domain, partition, cpp_plan, slab, box_buffer, plan.box_offsets
    )
    reference = np.concatenate([slab[_density_indices(box.grid_indices, shape)] for box in boxes])
    np.testing.assert_allclose(box_buffer, reference, rtol=0, atol=TOL)

    fields = {
        index: generator.normal(size=box.grid_indices.size)
        + 1j * generator.normal(size=box.grid_indices.size)
        for index, box in enumerate(boxes)
    }
    field_buffer = np.concatenate([fields[index] for index in range(len(boxes))])
    accumulated = np.zeros(npt, dtype=np.complex128)
    parallel_binding.exchange_box_to_slab(
        domain, partition, cpp_plan, field_buffer, plan.box_offsets, accumulated
    )
    expected = np.zeros(npt, dtype=np.complex128)
    for index, box in enumerate(boxes):
        np.add.at(expected, _density_indices(box.grid_indices, shape), fields[index])
    np.testing.assert_allclose(accumulated, expected, rtol=0, atol=TOL)


def test_serial_binding_rejects_invalid_plan() -> None:
    """直接绑定路径运行时计划校验：错误计划一律 ValueError（不越界读写，release 也生效）。"""
    shape = (6, 6, 8)
    boxes = _two_overlapping_boxes(shape)
    partition = _density_partition(shape, 1, 0)
    plan = build_box_communication_plan(boxes, partition, 0, 1, shape)
    domain = parallel_binding.CommunicationDomain()
    npt = int(np.prod(shape))
    npoint = int(plan.box_offsets[-1])
    slab = np.zeros(npt, dtype=np.complex128)
    box_buffer = np.zeros(npoint, dtype=np.complex128)
    accumulated = np.zeros(npt, dtype=np.complex128)

    bad_offset = plan.point_offset.copy()
    bad_offset[0] = npt  # >= owner slab 长度 ⇒ 越界计划
    bad_plan = parallel_binding.BoxCommunicationPlan(plan.point_owner, bad_offset)
    with pytest.raises(ValueError):
        parallel_binding.exchange_slab_to_box(
            domain, partition, bad_plan, slab, box_buffer, plan.box_offsets
        )
    with pytest.raises(ValueError):
        parallel_binding.exchange_box_to_slab(
            domain, partition, bad_plan, box_buffer, plan.box_offsets, accumulated
        )

    bad_offsets = plan.box_offsets.copy()
    bad_offsets[-1] += 1  # 末项 != 点数 ⇒ 前缀和/点数不自洽
    with pytest.raises(ValueError):
        parallel_binding.exchange_slab_to_box(
            domain, partition, parallel_binding.BoxCommunicationPlan(
                plan.point_owner, plan.point_offset
            ), slab, box_buffer, bad_offsets
        )

    bad_owner = plan.point_owner.copy()
    bad_owner[0] = 1  # nrank=1 ⇒ owner 越界
    bad_owner_plan = parallel_binding.BoxCommunicationPlan(bad_owner, plan.point_offset)
    with pytest.raises(ValueError):
        parallel_binding.exchange_box_to_slab(
            domain, partition, bad_owner_plan, box_buffer, plan.box_offsets, accumulated
        )

    with pytest.raises(ValueError):  # 操作数长度不符（既有 const_flat_span 界检查）
        parallel_binding.exchange_slab_to_box(
            domain, partition, parallel_binding.BoxCommunicationPlan(
                plan.point_owner, plan.point_offset
            ), slab, box_buffer[:-1], plan.box_offsets
        )


# --------------------------------------------------------------------------- 2/3. 真 server


def _server_problem(ranks: int) -> str | None:
    """server 不可用原因（``None`` = 可用）；缺二进制/缺库/mpirun 一律显式 skip。"""
    binary = SERVER_BIN if ranks > 1 else (SERIAL_BIN if SERIAL_BIN.exists() else SERVER_BIN)
    if not binary.exists():
        return f"缺 server 二进制 {binary}（构建见 docs/env/08-server-build.md）"
    listing = subprocess.run(["ldd", str(binary)], capture_output=True, text=True, check=False)
    if "not found" in listing.stdout:
        return "server 动态库不可解析（须导出依赖根 LD_LIBRARY_PATH）"
    if ranks > 1 and shutil.which("mpirun") is None:
        return f"ranks={ranks} 需要 PATH 上的 mpirun"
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


def _setup_session(session: Session) -> None:
    session.setup(
        np.ravel(np.eye(3) * LATTICE_LENGTH), CUTOFF_HARTREE, np.zeros((1, 3))
    )


@pytest.mark.parametrize("ranks", [1, 2, 4])
def test_mpi_exchange_matches_serial_reference(ranks: int) -> None:
    """P=1/2/4：slab→box 与 box→slab（重叠累加）逐值对串行参考（容差 1e-14）。"""
    with _mpi_session(ranks) as session:
        _setup_session(session)
        shape = (int(session.ngrid_x), int(session.ngrid_y), int(session.ngrid_z))
        assert shape == MESH_SHAPE
        boxes = _two_overlapping_boxes(shape)
        partition = _density_partition(shape, ranks, 0)
        plan = build_box_communication_plan(boxes, partition, 0, ranks, shape)
        if ranks > 1:
            assert max(len(sources) for sources in plan.box_to_sources.values()) > 1, (
                "夹具盒须真跨多个 rank（否则 P>1 交换没被覆盖）"
            )
        npt = int(np.prod(shape))
        generator = np.random.default_rng(7 + ranks)
        slab = generator.normal(size=npt) + 1j * generator.normal(size=npt)

        gathered = exchange_slab_to_box(session, plan, slab, boxes)
        assert sorted(gathered) == [0, 1]
        for index, box in enumerate(boxes):
            expected = slab[_density_indices(box.grid_indices, shape)]
            np.testing.assert_allclose(gathered[index], expected, rtol=0, atol=TOL)

        fields = {
            index: generator.normal(size=box.grid_indices.size)
            + 1j * generator.normal(size=box.grid_indices.size)
            for index, box in enumerate(boxes)
        }
        scattered = exchange_box_to_slab(session, plan, fields, boxes, shape)
        expected_slab = np.zeros(npt, dtype=np.complex128)
        for index, box in enumerate(boxes):
            np.add.at(expected_slab, _density_indices(box.grid_indices, shape), fields[index])
        assert np.asarray(scattered).size == npt
        np.testing.assert_allclose(scattered, expected_slab, rtol=0, atol=TOL)


def test_mpi_exchange_box_inside_one_slab_keeps_other_ranks_participating() -> None:
    """P=4 下盒整个落在 rank 0 的 slab：其余 rank 发送计数为 0，集合调用仍须全 rank 参与。"""
    with _mpi_session(4) as session:
        _setup_session(session)
        shape = MESH_SHAPE
        # z ∈ [0, 2.2) Bohr 只覆盖 rank 0 的 z 层（spacing 8/9，rank 0 持 z 层 0..2）
        boxes = _boxes(shape, np.array([[4.0, 4.0, 1.2]]), np.array([0.8]))
        npts = int(boxes[0].grid_indices.size)
        assert npts > 0
        partition = _density_partition(shape, 4, 0)
        plan = build_box_communication_plan(boxes, partition, 0, 4, shape)
        assert plan.box_to_sources == {0: [0]}
        assert np.array_equal(plan.recv_counts, np.array([npts, 0, 0, 0]))
        assert np.array_equal(plan.send_counts, np.full(4, npts, dtype=np.int64))
        npt = int(np.prod(shape))
        generator = np.random.default_rng(11)
        slab = generator.normal(size=npt) + 1j * generator.normal(size=npt)
        gathered = exchange_slab_to_box(session, plan, slab, boxes)
        expected = slab[_density_indices(boxes[0].grid_indices, shape)]
        np.testing.assert_allclose(gathered[0], expected, rtol=0, atol=TOL)


def test_mpi_exchange_requires_setup() -> None:
    """未 SETUP 的交换请求 ⇒ 可恢复 ``0x0100``（连接与驻留态存活）。"""
    with _mpi_session(1) as session:
        shape = MESH_SHAPE
        partition = _density_partition(shape, 1, 0)
        box = _boxes(shape, np.array([[4.0, 4.0, 4.0]]), np.array([2.0]))[0]
        plan = build_box_communication_plan([box], partition, 0, 1, shape)
        with pytest.raises(RpcStatusError) as caught:
            exchange_slab_to_box(session, plan, np.zeros(int(np.prod(shape))), [box])
        assert caught.value.status == 0x0100
        assert caught.value.recoverable is True


@pytest.mark.parametrize("ranks", [1, 2])
def test_mask_downlink_resident_matches_client(ranks: int) -> None:
    """mask 下行：``prepare_mask_radial`` + ``push_mask_radial`` 后 server 驻留逐位一致。"""
    with _mpi_session(ranks) as session:
        _setup_session(session)
        sizes = [6, 5]
        mask_downlink.prepare_mask_radial(session, 2, sizes)
        tables = {
            0: np.linspace(0.125, 1.0, sizes[0]),
            1: np.linspace(0.5, 0.25, sizes[1]),
        }
        for kappa, table in tables.items():
            returned = mask_downlink.push_mask_radial(session, kappa, table)
            assert returned.tobytes() == np.asarray(table, dtype=np.float64).tobytes()
        for kappa, table in tables.items():
            server_view = np.asarray(session._impl.mask_radial(kappa), dtype=np.float64)
            assert server_view.tobytes() == np.asarray(table, dtype=np.float64).tobytes()
            assert mask_downlink.radial(session, kappa).tobytes() == server_view.tobytes()


def test_mask_downlink_rejections_are_recoverable() -> None:
    """未备料（0x0100）/ 物种越界 / 段长不符（0x0101）都回可恢复拒绝，连接继续可用。"""
    with _mpi_session(1) as session:
        _setup_session(session)
        with pytest.raises(RpcStatusError) as not_ready:
            mask_downlink.push_mask_radial(session, 0, np.ones(4, dtype=np.float64))
        assert not_ready.value.status == 0x0100 and not_ready.value.recoverable
        mask_downlink.prepare_mask_radial(session, 1, [6])
        with pytest.raises(RpcStatusError) as bad_species:
            mask_downlink.push_mask_radial(session, 1, np.ones(6, dtype=np.float64))
        assert bad_species.value.status == 0x0101 and bad_species.value.recoverable
        with pytest.raises(RpcStatusError) as bad_length:
            mask_downlink.push_mask_radial(session, 0, np.ones(4, dtype=np.float64))
        assert bad_length.value.status == 0x0101 and bad_length.value.recoverable
        # 拒绝后驻留态完好：正确长度仍能下行并读回
        table = np.linspace(0.0, 1.0, 6)
        mask_downlink.push_mask_radial(session, 0, table)
        assert mask_downlink.radial(session, 0).tobytes() == table.tobytes()


def test_mask_prepare_client_validation() -> None:
    """客户端前置校验：n_species/mask_sizes 形状不符立即 ValueError（不发 RPC）。"""
    with _mpi_session(1) as session:
        _setup_session(session)
        with pytest.raises(ValueError):
            mask_downlink.prepare_mask_radial(session, 2, [6])
        with pytest.raises(ValueError):
            mask_downlink.prepare_mask_radial(session, 1, [0])
        with pytest.raises(ValueError):
            mask_downlink.prepare_mask_radial(session, 0, [])


def test_wire_constants_and_schemas_match_card() -> None:
    """wire 码值与 per-op 字段 schema（golden 帧语料与之同源）。"""
    assert ops.OP_PREPARE_MASK_RADIAL == 0x0130
    assert ops.FIELD_MASK_RADIAL == 0x0030
    assert ops.OP_EXCHANGE_SLAB_TO_BOX == 0x0230
    assert ops.OP_EXCHANGE_BOX_TO_SLAB == 0x0231
    assert ops.REQUEST_SCHEMA[ops.OP_PREPARE_MASK_RADIAL] == (ops.U32, ops.RAGGED)
    assert ops.REPLY_SCHEMA[ops.OP_PREPARE_MASK_RADIAL] == ()
    assert ops.REQUEST_SCHEMA[ops.OP_EXCHANGE_SLAB_TO_BOX] == (ops.ARRAY,) * 4
    assert ops.REPLY_SCHEMA[ops.OP_EXCHANGE_SLAB_TO_BOX] == (ops.RAGGED,)
    assert ops.REQUEST_SCHEMA[ops.OP_EXCHANGE_BOX_TO_SLAB] == (
        ops.ARRAY,
        ops.ARRAY,
        ops.ARRAY,
        ops.RAGGED,
    )
    assert ops.REPLY_SCHEMA[ops.OP_EXCHANGE_BOX_TO_SLAB] == (ops.ARRAY,)
