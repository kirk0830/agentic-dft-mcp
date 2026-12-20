"""wave-22/B6a-3：加密网格（s≥2）分布式 FFT 槽（threads 轨生命周期 + 描述符字节记账）。

覆盖卡面硬门 3：仅 ``box_grid_refine()>1`` 时在 ``init_box_cache``（setup 一次）建立；
同值重入不重建（``refined_fft_build_count`` 不变）；s 变更 / ``setup`` / ``clean`` 显式作废；
**positions 变化 / ``prepare_boxes`` 不连带作废**（wave-23/C2 F3b：槽真实输入 = refine s、setup
网格、maps_wave_、划分，不含 positions）；字节数入盒缓存描述符（s=2 ⇒ 点数 8× 如实记录）。

导入顺序：``numpy`` 先于 ``adm``。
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

pytest.importorskip("adm._core", reason="需要 C++ 扩展 adm._core（cmake --build build-py）")

from adm.io import read_upf  # noqa: E402
from adm.session import Session, init_box_cache, init_pwproj_tables, set_positions_charges  # noqa: E402

DATA = REPO_ROOT / "tests" / "data" / "Si.pz-n-nc.UPF"
LATTICE = 8.0
CUTOFF = 1.0
RC = 2.5
ETA = 15.0
POSITIONS = np.array([[4.0, 4.0, 4.0]])


@pytest.fixture(scope="module")
def si_upf() -> dict:
    return read_upf(DATA)


def _angular(upf: dict) -> np.ndarray:
    return np.array(
        [int(beta["angular_momentum"]) for beta in upf["nonlocal"]["beta"]], dtype=np.int32
    )


def _cached_session(upf: dict, refine: int = 1) -> Session:
    angular = _angular(upf)
    nmesh = int(np.asarray(upf["mesh"]["r"]).size)
    session = Session()
    session.setup((np.eye(3) * LATTICE).ravel(), CUTOFF, np.zeros((1, 3)))
    session.allocate_eigensolve(2, 2)
    session.allocate_kb(angular, 1)
    session.allocate_forces(
        1, [angular], [nmesh], np.array([0], dtype=np.uint8), np.zeros(1, dtype=np.int32), 4.0
    )
    set_positions_charges(session, POSITIONS.copy(), np.array([4.0]))
    init_pwproj_tables(session, [upf])
    declarations = {} if refine == 1 else {"box_refine_by_species": np.array([refine], dtype=np.int64)}
    session.allocate_boxes(np.array([RC]), eta=ETA, **declarations)
    init_box_cache(session, [upf])
    return session


def test_refined_fft_slot_descriptor_lifecycle_and_bytes(si_upf: dict) -> None:
    """加密网格 FFT 槽：仅 s>1 建、同值不重建、指纹/s 变更/clean 作废、字节入描述符。"""
    base = _cached_session(si_upf)
    try:
        base_desc = base.box_cache_descriptor()
        base_context = base._impl._context
        assert base_desc["stencil_grid_refine"] == 1
        assert base_desc["refined_fft_refine"] == 1
        assert base_desc["refined_fft_grid_npt"] == 0
        assert base_desc["refined_fft_bytes"] == 0
        assert base_context.refined_fft_ready is False
        assert base_context.refined_fft_build_count == 0
        assert base_context.refined_fft_bytes == 0
        base_npt = int(base_desc["stencil_grid_npt"])
    finally:
        base.close()

    session = _cached_session(si_upf, refine=2)
    context = session._impl._context
    try:
        descriptor = session.box_cache_descriptor()
        assert descriptor["stencil_grid_refine"] == 2
        # s=2 ⇒ 加密网格点数 8×（s³）如实记录。
        assert descriptor["refined_fft_refine"] == 2
        assert descriptor["refined_fft_grid_npt"] == 8 * base_npt
        assert descriptor["refined_fft_grid_shape"] == descriptor["stencil_grid_shape"]
        assert descriptor["refined_fft_bytes"] == 16 * 8 * base_npt
        assert context.refined_fft_ready is True
        assert context.refined_fft_refine == 2
        assert context.refined_fft_build_count == 1
        slot_bytes = int(context.refined_fft_bytes)
        assert slot_bytes > 0
        # 同值重入：不重建（build_count 不变）。
        init_box_cache(session, [si_upf])
        assert context.refined_fft_build_count == 1
        assert context.refined_fft_bytes == slot_bytes
        # positions 移动（wave-23/C2 F3b）：加密网格 FFT 槽的真实输入 =（refine s、setup 网格、
        # maps_wave_、划分）——**不含 positions** ⇒ S2 重建但槽不重建（build_count/bytes 不变）。
        set_positions_charges(session, POSITIONS.copy() + 0.25, np.array([4.0]))
        session.allocate_boxes(
            np.array([RC]), eta=ETA, box_refine_by_species=np.array([2], dtype=np.int64)
        )
        assert context.refined_fft_ready is True
        assert context.refined_fft_bytes == slot_bytes
        init_box_cache(session, [si_upf])
        assert context.refined_fft_ready is True
        assert context.refined_fft_build_count == 1
        assert context.refined_fft_bytes == slot_bytes
        # s 变更（s=2 → s=1）⇒ 旧加密槽显式作废（不重建；描述符点数/字节归 0）。
        session.allocate_boxes(np.array([RC]), eta=ETA)
        init_box_cache(session, [si_upf])
        assert context.refined_fft_ready is False
        assert context.refined_fft_refine == 1
        assert context.refined_fft_bytes == 0
        downgraded = session.box_cache_descriptor()
        assert downgraded["refined_fft_refine"] == 1
        assert downgraded["refined_fft_grid_npt"] == 0
        assert downgraded["refined_fft_bytes"] == 0
        assert context.refined_fft_build_count == 1
        # s 变更回来（s=1 → s=2）⇒ 键变化，重建（计数 +1）。
        session.allocate_boxes(
            np.array([RC]), eta=ETA, box_refine_by_species=np.array([2], dtype=np.int64)
        )
        init_box_cache(session, [si_upf])
        assert context.refined_fft_ready is True
        assert context.refined_fft_build_count == 2
        assert context.refined_fft_bytes == slot_bytes
    finally:
        session.close()
    # clean 作废。
    session = _cached_session(si_upf, refine=2)
    context = session._impl._context
    try:
        assert context.refined_fft_ready is True
        session.clean()
        assert context.refined_fft_ready is False
        assert context.refined_fft_refine == 1
        assert context.refined_fft_bytes == 0
    finally:
        session.close()
