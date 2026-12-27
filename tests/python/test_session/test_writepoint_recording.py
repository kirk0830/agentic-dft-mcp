"""wave-23/C5：threads vloc_g/positions 写点记录注入（C6a 消费侧已切记录摘要/版本）。

写点记录是 C6 事件化备料（不存 npt 镜像）：
① ``push_vloc_g`` 及 ``_staging`` 内部写（``calc_vh_vloc_vxc`` → ``push_vloc_g``）成功后经既有
   ``record_vloc_g_write`` 记小摘要；同值写仍付一次指纹扫描，改值摘要必变。
② ``push_positions``（含 ``set_positions_charges`` / ``init_gplusk_ekin_kb`` 内部写）成功后记
   3×natom 快照 ``_positions_snapshot``（MPI 先例）；setup/clean/allocate_forces 作废。
③ 消费守卫（C6a 事件化后）：``require_vloc_lr_g`` 读记录摘要/positions 版本（见
   ``test_box_guard_eventification.py``）；``require_boxes`` / ``require_box_cache`` 已由
   wave-23/C6b 事件化（声明/几何/球格点切写点版本，positions 分量保留内容指纹）。
"""

from __future__ import annotations

import numpy as np
import pytest

import resident_blocks_cases as cases
from adm.io import read_upf
from adm.session import (
    calc_vh_vloc_vxc,
    init_gplusk_ekin_kb,
    init_vloc_lr_g,
    set_positions_charges,
)
from adm.session._box_cache import require_box_cache
from adm.session._boxes import require_boxes
from adm.session._vloc_lr import complex_fingerprint, require_vloc_lr_g

pytest.importorskip("adm._core", reason="需要 C++ 扩展 adm._core（cmake --build build-py）")


def _angular(upf: dict) -> np.ndarray:
    return cases.angular(upf)


def _allocate_forces(session, upf: dict) -> None:
    nmesh = int(np.asarray(upf["mesh"]["r"]).size)
    presence = np.array([1 if upf["nlcc"] is not None else 0], dtype=np.uint8)
    session.allocate_forces(
        1, [_angular(upf)], [nmesh], presence, np.zeros(1, dtype=np.int32), 4.0
    )


def test_vloc_g_write_point_records_digest_push_and_staging() -> None:
    """prepare 内 push_vloc_g 已记摘要；同值重入同摘要；改值与 staging 写均更新。"""
    upf = read_upf(cases.SI_UPF)
    session = cases.dense_session(upf)
    try:
        impl = session._impl
        recorded = impl._vloc_g_fingerprint
        assert isinstance(recorded, str) and len(recorded) == 64
        assert recorded == complex_fingerprint(session.vloc_g())

        current = np.asarray(session.vloc_g(), dtype=np.complex128).copy()
        session.push_vloc_g(current)  # 同值写：仍付一次指纹扫描，摘要不变
        assert impl._vloc_g_fingerprint == recorded

        changed = current.copy()
        changed[0] += 1.0
        session.push_vloc_g(changed)  # 改值：摘要必变
        assert impl._vloc_g_fingerprint != recorded
        assert impl._vloc_g_fingerprint == complex_fingerprint(session.vloc_g())

        # staging 内部写（calc_vh_vloc_vxc → push_vloc_g）也必须走记录路径（不漏写点）
        before_staging = impl._vloc_g_fingerprint
        npt = int(session.ngrid_x) * int(session.ngrid_y) * int(session.ngrid_z)
        calc_vh_vloc_vxc(
            session,
            np.zeros(npt, dtype=np.float64),
            [upf],
            np.zeros(1, dtype=np.int32),
            cases.POSITIONS,
        )
        assert impl._vloc_g_fingerprint == complex_fingerprint(session.vloc_g())
        assert impl._vloc_g_fingerprint != before_staging
    finally:
        session.close()


def test_positions_write_point_records_snapshot_and_invalidation_points() -> None:
    """3×natom 快照：push / set_positions_charges / init_gplusk_ekin_kb 记；allocate_forces/setup/clean 作废。"""
    upf = read_upf(cases.SI_UPF)
    session = cases.dense_session(upf)
    try:
        impl = session._impl
        resident = np.asarray(session.positions(), dtype=np.float64).reshape(-1)
        assert impl._positions_snapshot is not None
        assert impl._positions_snapshot.size == 3 * int(session.forces_natom)
        assert np.array_equal(impl._positions_snapshot, resident)

        moved = np.asarray(session.positions(), dtype=np.float64).copy()
        moved[0, 0] += 0.25
        session.push_positions(moved)
        assert np.array_equal(impl._positions_snapshot, moved.reshape(-1))

        set_positions_charges(session, moved + 0.1, np.full(1, 4.0))  # staging 内部写
        assert np.array_equal(impl._positions_snapshot, (moved + 0.1).reshape(-1))

        session.allocate_forces(
            1,
            [_angular(upf)],
            [int(np.asarray(upf["mesh"]["r"]).size)],
            np.array([1 if upf["nlcc"] is not None else 0], dtype=np.uint8),
            np.zeros(1, dtype=np.int32),
            4.0,
        )
        assert impl._positions_snapshot is None  # 新 forces 槽位 ⇒ 快照作废

        session.push_positions(moved)
        assert impl._positions_snapshot is not None
        init_gplusk_ekin_kb(session, [upf], np.zeros(1, dtype=np.int32), moved, np.zeros((1, 3)))
        assert np.array_equal(impl._positions_snapshot, moved.reshape(-1))

        session.clean()
        assert impl._positions_snapshot is None
        session.setup((np.eye(3) * cases.LATTICE).ravel(), cases.CUTOFF, np.zeros((1, 3)))
        assert impl._positions_snapshot is None
    finally:
        session.close()


def test_consumption_guard_reads_recorded_vloc_g_digest() -> None:
    """C6a：消费守卫读 C5 写点记录摘要（唯一写点 ``push_vloc_g`` 改值 ⇒ 摘要变 ⇒ 守卫捕获）。"""
    upf = read_upf(cases.SI_UPF)
    session = cases.dense_session(upf)
    try:
        init_vloc_lr_g(session, "mask")
        require_vloc_lr_g(session)  # 基线放行

        changed = np.asarray(session.vloc_g(), dtype=np.complex128).copy()
        changed[0] += 1.0
        session.push_vloc_g(changed)  # 写点记录摘要变化（threads 现算分支已删）
        with pytest.raises(RuntimeError, match="失效指纹"):
            require_vloc_lr_g(session)
    finally:
        session.close()


def test_s2_cache_guard_detects_positions_change() -> None:
    """D4 固定锚：positions 移动不动盒几何（``require_boxes`` 放行、盒点不变），
    S2 数值缓存由 ``require_box_cache`` 的 positions 代际守卫单独报（指路 ``init_box_cache``）。"""
    upf = read_upf(cases.SI_UPF)
    session = cases.dense_session(upf)
    try:
        before = np.asarray(require_boxes(session)["grid_origin"], dtype=np.float64).copy()
        moved = np.asarray(session.positions(), dtype=np.float64).copy()
        moved[0, 0] += 0.3
        session.push_positions(moved)
        assert np.array_equal(
            np.asarray(require_boxes(session)["grid_origin"], dtype=np.float64), before
        )  # 固定锚盒几何点不变
        with pytest.raises(RuntimeError, match="positions 指纹"):
            require_box_cache(session)
    finally:
        session.close()
