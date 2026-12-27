"""wave-25/G1：GPU 盒几何 device 化（五场 + offsets、指纹失效守卫、显存 descriptor）。

覆盖硬门：

1. GPU == CPU 盒几何表**逐位**（五场 + offsets；同后端同代数，无 cuFFT 舍入）。
2. 指纹失效两路：positions / 格点声明变更 ⇒ 显式失效重建（版本 bump + 计数见证，禁计时）；
   同指纹重复 allocate ⇒ 不重建（``_build_geometry`` 与 device 下推计数均不增）。
3. 显存 descriptor 入账：``box_geometry_bytes`` / ``vram_bytes`` / ``peak_vram_bytes``
   （盒几何规模 nbox×维度，小；禁 ng×ng）。
4. 阶段 A 正交胞（非正交胞显式 ValueError 指路阶段 B）；setup/clean 重置就绪位与版本槽。
5. 显式数据面（``box_grid_*`` 读 / ``push_box_grid_*`` 写）与 ``box_geometry_version`` 写点事件。

导入顺序：``numpy`` 先于 ``adm``。
"""

from __future__ import annotations

import numpy as np
import pytest
from gpu_cases import gpu_only, gpu_session

from adm.session import Session, set_positions_charges
from adm.session._boxes import require_boxes
from adm.session._boxes.geometry import (
    box_geometry_version_of,
    declaration_version_of,
    positions_version_of,
)
from adm.session._boxes.residency import _build_geometry

pytestmark = gpu_only

LATTICE = 8.0
CUTOFF = 1.0
RC = 2.5
POSITIONS = np.array([[4.0, 4.0, 4.0]], dtype=np.float64)
CHARGES = np.array([4.0], dtype=np.float64)
GEOMETRY_FIELDS = (
    "box_grid_origin",
    "box_grid_spacing",
    "box_grid_shape",
    "box_grid_weights",
    "box_grid_mask",
)


def _prepare_forces(session: Session, lattice: np.ndarray | None = None) -> None:
    """setup + allocate_forces + set_positions_charges（盒几何前置链的最小合法集）。"""
    cell = (np.eye(3) * LATTICE) if lattice is None else lattice
    session.setup(cell.ravel(), CUTOFF, np.zeros((1, 3)))
    session.allocate_eigensolve(2, 2)
    session.allocate_kb(np.array([0], dtype=np.int32), 1)
    session.allocate_forces(
        1,
        [np.array([0], dtype=np.int32)],
        [4],
        np.array([0], dtype=np.uint8),
        np.array([0], dtype=np.int32),
        4.0,
    )
    set_positions_charges(session, POSITIONS, CHARGES)


def _cpu_offsets(cpu: Session) -> np.ndarray:
    """CPU 驻留 offsets 的公开口径（descriptor ``grid_npt`` 前缀和；与 ``_build_local_arrays`` 同式）。"""
    counts = np.asarray(cpu.boxes_descriptor()["grid_npt"], dtype=np.int64)
    offsets = np.zeros(counts.size + 1, dtype=np.int64)
    offsets[1:] = np.cumsum(counts)
    return offsets


def _gpu_offsets(gpu: Session) -> np.ndarray:
    """GPU 驻留 ``box_grid_offsets`` device 槽快照（显式 ``cupy.asnumpy``）。"""
    workspace = gpu._impl._open_workspace()
    return np.asarray(workspace.cupy.asnumpy(workspace.array("box_grid_offsets")))


@pytest.mark.parametrize("refine", [None, 2])
def test_gpu_box_geometry_tables_bitwise_equal_cpu(refine) -> None:
    """GPU 盒几何五场 + offsets 与 CPU threads 驻留值逐位相等（shape/dtype/bytes 全同）。"""
    extra = {} if refine is None else {"box_refine_by_species": np.array([refine], dtype=np.int64)}
    cpu = Session()
    try:
        _prepare_forces(cpu)
        cpu.allocate_boxes(np.array([RC]), eta=15.0, **extra)
        with gpu_session() as gpu:
            _prepare_forces(gpu)
            gpu.allocate_boxes(np.array([RC]), eta=15.0, **extra)
            for name in GEOMETRY_FIELDS:
                cpu_values = np.asarray(getattr(cpu, name)())
                gpu_values = np.asarray(getattr(gpu, name)())
                assert gpu_values.shape == cpu_values.shape, name
                assert gpu_values.dtype == cpu_values.dtype, name
                assert gpu_values.tobytes() == cpu_values.tobytes(), name
            gpu_offsets = _gpu_offsets(gpu)
            cpu_offsets = _cpu_offsets(cpu)
            assert gpu_offsets.dtype == np.int64
            assert gpu_offsets.shape == cpu_offsets.shape
            assert gpu_offsets.tobytes() == cpu_offsets.tobytes()
            cpu_desc = cpu.boxes_descriptor()
            gpu_desc = gpu.boxes_descriptor()
            for key in (
                "nbox",
                "rc_by_species",
                "mesh_shape",
                "grid_shape",
                "grid_origin",
                "grid_spacing",
                "grid_halfwidth",
                "grid_npt",
                "grid_npoint",
                "positions_fingerprint",
                "grid_declaration_fingerprint",
                "box_refine_by_species",
                "box_margin",
            ):
                assert gpu_desc[key] == cpu_desc[key], key
    finally:
        cpu.close()


def test_gpu_box_geometry_fingerprint_rebuild_and_same_fingerprint_skip(monkeypatch) -> None:
    """指纹失效两条路：变更 ⇒ 重建 + 版本 bump；同指纹重入 ⇒ 构建/下推计数不增。"""
    counts = {"build": 0, "push": 0}
    real_build = _build_geometry

    def count_build(*args, **kwargs):
        counts["build"] += 1
        return real_build(*args, **kwargs)

    with gpu_session() as gpu:
        _prepare_forces(gpu)
        workspace = gpu._impl._open_workspace()
        real_push = workspace.allocate_boxes

        def count_push(arrays):
            counts["push"] += 1
            return real_push(arrays)

        monkeypatch.setattr("adm.session._boxes.residency._build_geometry", count_build)
        monkeypatch.setattr(workspace, "allocate_boxes", count_push)
        gpu.allocate_boxes(np.array([RC]), eta=15.0)
        assert counts == {"build": 1, "push": 1}
        first = gpu.boxes_descriptor()
        for _ in range(3):
            gpu.allocate_boxes(np.array([RC]), eta=15.0)
        assert counts == {"build": 1, "push": 1}
        assert gpu.boxes_descriptor()["declaration_version"] == first["declaration_version"]

        # ADR-0085 D4：positions 移动**不**使几何声明失效（固定锚；盒点/几何原位不动）。
        old_origin = np.asarray(gpu.box_grid_origin(), dtype=np.float64).copy()
        set_positions_charges(gpu, POSITIONS + np.array([[0.4, 0.0, 0.0]]), CHARGES)
        gpu.boxes_descriptor()
        require_boxes(gpu)
        assert np.array_equal(np.asarray(gpu.box_grid_origin()), old_origin)
        assert counts == {"build": 1, "push": 1}
        # 再调 allocate_boxes ⇒ 按新 positions 快照重新锚定（重建计数与版本递增）。
        gpu.allocate_boxes(np.array([RC]), eta=15.0)
        assert counts == {"build": 2, "push": 2}
        second = gpu.boxes_descriptor()
        assert second["positions_fingerprint"] != first["positions_fingerprint"]
        assert second["declaration_version"] > first["declaration_version"]

        # 格点声明（rc）变更 ⇒ 重建（声明指纹 + 声明版本递增）。
        gpu.allocate_boxes(np.array([RC + 0.25]), eta=15.0)
        assert counts == {"build": 3, "push": 3}
        third = gpu.boxes_descriptor()
        assert third["grid_declaration_fingerprint"] != second["grid_declaration_fingerprint"]
        assert third["declaration_version"] > second["declaration_version"]

        # 盒几何表写点事件：内容变化 bump box_geometry_version，同值写不 bump。
        version_before = box_geometry_version_of(gpu._impl)
        origin = np.asarray(gpu.box_grid_origin())
        gpu.push_box_grid_origin(origin + 0.1)
        assert box_geometry_version_of(gpu._impl) == version_before + 1
        gpu.push_box_grid_origin(gpu.box_grid_origin())
        assert box_geometry_version_of(gpu._impl) == version_before + 1


def test_gpu_box_geometry_descriptor_bytes_and_reset_guards() -> None:
    """descriptor 字节入账（无 ng×ng）+ 缺槽指路 + setup/clean 重置 + 阶段 A 正交胞拒绝。"""
    with gpu_session() as gpu:
        assert gpu.boxes_ready is False
        with pytest.raises(RuntimeError, match="allocate_boxes"):
            require_boxes(gpu)
        with pytest.raises(RuntimeError, match="allocate_boxes"):
            gpu.boxes_descriptor()
        _prepare_forces(gpu)
        # G2（wave-25）：球格点两表 GPU device 化（桩已解）；半声明显式 ValueError。
        with pytest.raises(ValueError, match="只给一个"):
            gpu.allocate_boxes(np.array([RC]), eta=15.0, spherical_radial_order=6)
        assert gpu.boxes_ready is False
        gpu.allocate_boxes(
            np.array([RC]), eta=15.0, spherical_radial_order=6, spherical_angular_order=7
        )
        assert gpu.boxes_ready is True
        assert gpu.boxes_descriptor()["box_spherical_bytes"] > 0
        gpu.allocate_boxes(np.array([RC]), eta=15.0)  # 省球格点 ⇒ 两槽作废
        assert gpu.boxes_descriptor()["box_spherical_bytes"] == 0
        descriptor = gpu.boxes_descriptor()
        npoint = int(descriptor["grid_npoint"])
        nbox = int(descriptor["nbox"])
        expected = nbox * 3 * 8 * 3 + 2 * npoint * 8 + (nbox + 1) * 8
        assert descriptor["box_geometry_bytes"] == expected
        assert expected < 2**20  # 盒几何规模 nbox×维度，非 ng×ng
        assert descriptor["vram_bytes"] >= expected
        assert descriptor["peak_vram_bytes"] >= descriptor["vram_bytes"]
        assert gpu.boxes_descriptor()["box_geometry_bytes"] == expected
        mask = np.asarray(gpu.box_grid_mask())
        expected_mask = mask * 0.5
        gpu.push_box_grid_mask(expected_mask)
        assert np.array_equal(np.asarray(gpu.box_grid_mask()), expected_mask)

        assert declaration_version_of(gpu._impl) is not None
        assert box_geometry_version_of(gpu._impl) is not None
        assert positions_version_of(gpu._impl) is not None
        _prepare_forces(gpu)  # 重 setup 作废槽与版本（与盒就绪位同位）
        assert gpu.boxes_ready is False
        assert declaration_version_of(gpu._impl) is None
        assert box_geometry_version_of(gpu._impl) is None
        assert positions_version_of(gpu._impl) == 1  # 新 setup 后 set_positions_charges 重新记版本
        gpu.clean()
        assert gpu.boxes_ready is False
        assert declaration_version_of(gpu._impl) is None
        assert positions_version_of(gpu._impl) is None

    with gpu_session() as triclinic:
        lattice = np.array(
            [[LATTICE, 0.5, 0.0], [0.0, LATTICE, 0.0], [0.0, 0.0, LATTICE]], dtype=np.float64
        )
        _prepare_forces(triclinic, lattice=lattice)
        # ADR-0085 D8：非奇异三斜胞放行（平行六面体盒步进矢量带对角分量；GPU/CPU 同几何）。
        triclinic.allocate_boxes(np.array([RC]), eta=15.0)
        assert triclinic.boxes_ready is True
        matrix = np.asarray(triclinic.boxes_descriptor()["box_step_matrix"], dtype=np.float64)
        assert matrix.shape == (1, 3, 3) and matrix[0, 0, 1] != 0.0
