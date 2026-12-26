"""wave-23/H47（H4+H7）：每带 hoist 验收——flat_index 描述符预计算 + 选择阵判定表同批驻留。

覆盖卡面验收硬门（**计数法，禁计时断言**）：

1. 计数：act 期 ``session_mapping`` 取用 = 0（原 1/act）；判定表在既有 ``init_box_cache`` 链
   上重算（= +1/离子步），act 期零 detect 扫描（单一 detect 实现仅在 C++
   ``prepare_box_cache`` 与 oracle 自由函数路两个调用点——静态锚点见卡面记录）。
2. 失效注入：几何改写 ⇒ ``require_box_cache`` 显式报错（重跑链后判定表重算）；直改 stencil
   活表（``push_box_upload_weights`` 非选择阵）⇒ 判定表重算为空（无快路径，数据面保留）。
3. 逐位：flat_index 新旧口径 ``np.array_equal``；``_kb_becp_columns`` 新旧口径逐位；
   快/完整分支（选择阵 vs 直改非选择阵）context accumulate vs oracle ``np.array_equal``。
4. 生命周期不外延：判定表字节与 ``box_grid_index`` 同批（``prepare_boxes`` / ``clean`` 后 = 0）。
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

import adm  # noqa: E402
from adm.io import read_upf  # noqa: E402
from adm.session import (  # noqa: E402
    Session,
    init_box_cache,
    set_positions_charges,
)
from adm.session import _pwproj as pwproj_mod  # noqa: E402
from adm.session._box_cache import require_box_cache  # noqa: E402
from adm.session._expression_box import _kb_becp_columns  # noqa: E402
from adm.session._staging import init_gplusk_ekin_kb  # noqa: E402

DATA = REPO_ROOT / "tests" / "data" / "Si.pz-n-nc.UPF"
LATTICE = 8.0
CUTOFF = 1.0
RC = 2.5
ETA = 15.0
POSITIONS = np.array([[4.0, 4.0, 4.0]])
SPHERICAL_ORDERS = (6, 7)


@pytest.fixture(scope="module")
def si_upf() -> dict:
    return read_upf(DATA)


def _angular(upf: dict) -> np.ndarray:
    return np.array(
        [int(beta["angular_momentum"]) for beta in upf["nonlocal"]["beta"]], dtype=np.int32
    )


def _session(upf: dict) -> Session:
    """完整 setup 链（含球格点两表 + 盒缓存 S1/S2；到 ``init_box_cache``）。"""
    angular = _angular(upf)
    nmesh = int(np.asarray(upf["mesh"]["r"]).size)
    session = Session()
    session.setup((np.eye(3) * LATTICE).ravel(), CUTOFF, np.zeros((1, 3)))
    session.allocate_eigensolve(2, 2)
    session.allocate_kb(angular, 1)
    session.allocate_potential()
    session.allocate_rho()
    session.allocate_forces(
        1, [angular], [nmesh], np.array([0], dtype=np.uint8), np.zeros(1, dtype=np.int32), 4.0
    )
    set_positions_charges(session, POSITIONS.copy(), np.array([4.0]))
    init_gplusk_ekin_kb(session, [upf], np.zeros(1, dtype=np.int32), POSITIONS, np.zeros((1, 3)))
    session.allocate_boxes(
        np.array([RC]),
        eta=ETA,
        spherical_radial_order=SPHERICAL_ORDERS[0],
        spherical_angular_order=SPHERICAL_ORDERS[1],
    )
    init_box_cache(session, [upf])
    return session


def _reference_flat_index(session: Session, descriptor: dict) -> np.ndarray:
    """旧口径（原每 act 现场算）：mapping 元组 + 通道表行基址 → flat_index。"""
    mapping = pwproj_mod.session_mapping(session)
    rows = [int(value) for value in descriptor["beta_y_uniform_rows"]]
    species_of_box = [int(value) for value in descriptor["box_species"]]
    bases: list[tuple[dict[tuple[int, int], int], int]] = []
    for kappa in range(int(session.pwproj_nspecies)):
        momenta = np.asarray(session.pwproj_angular_momenta(kappa), dtype=np.int64).reshape(-1)
        radial = np.asarray(session.pwproj_radial_indices(kappa), dtype=np.int64).reshape(-1)
        table: dict[tuple[int, int], int] = {}
        cursor = 0
        for channel in range(momenta.size):
            angular = int(momenta[channel])
            table[(angular, int(radial[channel]))] = cursor
            cursor += 2 * angular + 1
        bases.append((table, cursor))
    nbox = len(rows)
    row_offsets = np.zeros(nbox + 1, dtype=np.int64)
    row_offsets[1:] = np.cumsum(np.asarray(rows, dtype=np.int64))
    rank = int(mapping.rank)
    flat_index = np.empty(rank, dtype=np.int64)
    for column in range(rank):
        ityp, atom, angular, radial, magnetic = mapping.tuple_of(column)
        assert atom < nbox and species_of_box[atom] == ityp
        table_rows, total = bases[ityp]
        assert total == rows[atom]
        flat_index[column] = row_offsets[atom] + table_rows[(angular, radial)] + (
            magnetic + angular
        )
    return flat_index


def _synthetic_per_band(session: Session, descriptor: dict, nband: int) -> list[list[np.ndarray]]:
    """合成 per_band 输出（W1 结果形状；只验 becp 装配，无物理含义）。"""
    rows = [int(value) for value in descriptor["beta_y_uniform_rows"]]
    total = sum(rows)
    generator = np.random.default_rng(20261220)
    per_band: list[list[np.ndarray]] = []
    for _ in range(nband):
        data = generator.normal(size=total) + 1j * generator.normal(size=total)
        chunks: list[np.ndarray] = []
        cursor = 0
        for count in rows:
            chunks.append(
                np.ascontiguousarray(data[cursor : cursor + count], dtype=np.complex128)
            )
            cursor += count
        per_band.append(chunks)
    return per_band


def _oracle_accumulate(
    session: Session, descriptor: dict, box_values: np.ndarray, nband: int, grid: np.ndarray
) -> np.ndarray:
    """oracle 自由函数路（``adm.pw.accumulate_boxes_to_grid``；自带一次判定计算）。"""
    total = int(descriptor["vloc_sr_point_count"])
    grid_shape = tuple(int(axis) for axis in descriptor["stencil_grid_shape"])
    weights = np.ascontiguousarray(session.box_upload_weights(), dtype=np.float64).reshape(-1)
    offsets = np.rint(
        np.asarray(session.box_upload_offsets(), dtype=np.float64).reshape(-1)
    ).astype(np.int64)
    geometry = (
        np.asarray(session.box_grid_origin(), dtype=np.float64).reshape(-1),
        np.asarray(session.box_grid_spacing(), dtype=np.float64).reshape(-1),
        np.asarray(session.box_grid_shape(), dtype=np.float64).reshape(-1),
        np.array([0, total], dtype=np.int64),
    )
    return adm.pw.accumulate_boxes_to_grid(
        *geometry, *grid_shape, weights, offsets, box_values, nband, grid
    )


# ------------------------------------------------------------------ 门 1/3：预计算 + 计数 + 逐位


def test_flat_index_precomputed_in_descriptor_and_act_reads_it(si_upf: dict, monkeypatch) -> None:
    """H4：描述符预计算 kb_flat_index（新旧口径逐位）；act 期零 ``session_mapping`` 取用。"""
    session = _session(si_upf)
    try:
        descriptor = session.box_cache_descriptor()
        assert "kb_flat_index" in descriptor
        stored = np.asarray(descriptor["kb_flat_index"], dtype=np.int64)
        reference_index = _reference_flat_index(session, descriptor)
        assert np.array_equal(stored, reference_index)
        # 计数：init 链（_build_descriptor）取 mapping 一次；act 期直读 = 0 次。
        calls = {"session_mapping": 0}
        original = pwproj_mod.session_mapping

        def counting_mapping(session_obj: object) -> object:
            calls["session_mapping"] += 1
            return original(session_obj)

        monkeypatch.setattr(pwproj_mod, "session_mapping", counting_mapping)
        init_box_cache(session, [si_upf])
        assert calls["session_mapping"] == 1
        descriptor = session.box_cache_descriptor()
        rows = [int(value) for value in descriptor["beta_y_uniform_rows"]]
        per_band = _synthetic_per_band(session, descriptor, nband=3)
        becp, projectors = _kb_becp_columns(session, 0, descriptor, rows, per_band)
        assert calls["session_mapping"] == 1  # act 期零 mapping 取用（原 1/act）
        # 逐位：新旧口径 becp 装配（concatenate + gather）逐位相同。
        expected = np.empty_like(becp)
        for band, chunks in enumerate(per_band):
            flat = np.concatenate(list(chunks))
            expected[band, :] = flat[reference_index]
        assert np.array_equal(becp, expected)
        assert int(projectors.shape[1]) == int(reference_index.size)
        # 原每带 O(rank) 循环的辅助已随 hoist 删除（机制 G：旧路零残留）。
        import adm.session._expression_box as expression_box  # noqa: PLC0415

        assert not hasattr(expression_box, "_species_row_bases")
    finally:
        session.close()


# ------------------------------------------------------------------ 门 4：生命周期同批


def test_selection_table_lifecycle_same_batch_as_grid_index(si_upf: dict, monkeypatch) -> None:
    """H7：判定表与 ``box_grid_index`` 同批驻留/同批作废（bytes 0 表示空 = 无快路径）。"""
    session = _session(si_upf)
    try:
        context = session._impl._context
        total = int(session.box_cache_descriptor()["vloc_sr_point_count"])
        assert context.box_cache_ready is True
        assert int(context.box_upload_selection_bytes) == total
        assert int(context.box_grid_index().size) == total
        # 计数：判定表重算锚在既有 init 链（每离子步 1 次 prepare_box_cache；act 期 0 次）。
        calls = {"descriptor": 0}
        from adm.session import _box_cache as box_cache_mod  # noqa: PLC0415

        original_build = box_cache_mod.build_descriptor

        def counting_build(*args: object, **kwargs: object) -> object:
            calls["descriptor"] += 1
            return original_build(*args, **kwargs)

        monkeypatch.setattr(box_cache_mod, "build_descriptor", counting_build)
        # 离子步链：positions 变 ⇒ prepare_boxes（clear_box_coupling_tables）+ init_box_cache。
        set_positions_charges(session, POSITIONS + 0.25, np.array([4.0]))
        session.allocate_boxes(
            np.array([RC]),
            eta=ETA,
            spherical_radial_order=SPHERICAL_ORDERS[0],
            spherical_angular_order=SPHERICAL_ORDERS[1],
        )
        assert context.box_cache_ready is False
        assert int(context.box_upload_selection_bytes) == 0  # 与 box_grid_index 同批清零
        init_box_cache(session, [si_upf])
        assert calls["descriptor"] == 1  # 判定表每离子步重算一次
        assert int(context.box_upload_selection_bytes) == total
        # clean（release_prepared）⇒ 同批清零，无寿命外延。
        session.clean()
        assert context.box_cache_ready is False
        assert int(context.box_upload_selection_bytes) == 0
    finally:
        session.close()


# ------------------------------------------------------------------ 门 2：失效注入


def test_geometry_rewrite_requires_explicit_error_and_recomputes_selection(si_upf: dict) -> None:
    """H7 失效注入（几何改写）：``require_box_cache`` 显式报错；重跑链后判定表重算。"""
    session = _session(si_upf)
    try:
        context = session._impl._context
        total = int(session.box_cache_descriptor()["vloc_sr_point_count"])
        assert int(context.box_upload_selection_bytes) == total
        session.push_box_grid_origin(np.asarray(session.box_grid_origin(), np.float64) + 0.13)
        with pytest.raises(RuntimeError, match="init_box_cache"):
            require_box_cache(session)
        # 官方 push 改 origin ⇒ 旧 S2 守卫拦消费；`init_box_cache` 按平移后盒点重建非节点 S2 与选择/stencil 结构
        init_box_cache(session, [si_upf])
        descriptor = session.box_cache_descriptor()
        assert descriptor["stencil_grid_node_aligned"] is False
        # 非节点 Hermite 非选择阵 ⇒ 选择表置空为 0；恢复锚节点对齐后回到选择阵 == total
        assert int(context.box_upload_selection_bytes) == 0
        # 恢复锚：重分配盒并重建缓存 ⇒ 节点对齐、选择阵字节恢复 total。
        session.allocate_boxes(np.array([RC]), eta=ETA)
        init_box_cache(session, [si_upf])
        assert session.box_cache_descriptor()["stencil_grid_node_aligned"] is True
        # 判定表随同批 S2 重建（节点对齐选择阵 ⇒ 字节 = 总点数）。
        assert int(context.box_upload_selection_bytes) == total
    finally:
        session.close()


def test_live_stencil_write_refreshes_selection_and_keeps_data_plane(si_upf: dict) -> None:
    """H7 失效注入（直改 stencil 活表）：判定必重算，且数据面写入按完整链生效（逐位对拍）。"""
    session = _session(si_upf)
    try:
        context = session._impl._context
        descriptor = session.box_cache_descriptor()
        total = int(descriptor["vloc_sr_point_count"])
        nband = 2
        n_grid = int(np.prod(np.asarray(descriptor["stencil_grid_shape"], dtype=np.int64)))
        generator = np.random.default_rng(20261220)
        box_values = np.ascontiguousarray(
            generator.normal(size=(nband, total)) + 1j * generator.normal(size=(nband, total)),
            dtype=np.complex128,
        )
        initial = np.ascontiguousarray(
            generator.normal(size=(nband, n_grid)) + 1j * generator.normal(size=(nband, n_grid)),
            dtype=np.complex128,
        )
        assert int(context.box_upload_selection_bytes) == total
        original_weights = np.array(session.box_upload_weights(), dtype=np.float64, copy=True)
        # (a) 选择阵快路径：context（驻留判定表）与 oracle（自带判定）逐位相同。
        fast_grid = initial.copy()
        session.accumulate_boxes_to_grid(box_values, nband, fast_grid)
        oracle_grid = initial.copy()
        _oracle_accumulate(session, descriptor, box_values, nband, oracle_grid)
        assert fast_grid.tobytes() == oracle_grid.tobytes()
        # (b) 直改 stencil 活表（加一项 table_index 1 权 ⇒ 非选择阵）⇒ 判定重算为空（无快路径）。
        injected = original_weights.copy()
        injected[1] = 0.5
        session.push_box_upload_weights(injected)
        init_box_cache(session, [si_upf])
        assert int(context.box_upload_selection_bytes) == 0
        assert np.array_equal(np.asarray(session.box_upload_weights()), injected)
        full_grid = initial.copy()
        session.accumulate_boxes_to_grid(box_values, nband, full_grid)
        oracle_full = initial.copy()
        _oracle_accumulate(session, descriptor, box_values, nband, oracle_full)
        assert full_grid.tobytes() == oracle_full.tobytes()  # 快/完整分支逐位一致
        assert full_grid.tobytes() != fast_grid.tobytes()  # 活表写入未静默丢弃
        # (c) 写回原表 ⇒ 判定恢复选择阵，结果回到 (a) 逐位。
        session.push_box_upload_weights(original_weights)
        init_box_cache(session, [si_upf])
        assert int(context.box_upload_selection_bytes) == total
        restored = initial.copy()
        session.accumulate_boxes_to_grid(box_values, nband, restored)
        assert restored.tobytes() == fast_grid.tobytes()
    finally:
        session.close()
