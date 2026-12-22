"""R2b：力/应力局域场对能量驻留场的单一会话槽借用（``_box_borrow.get_or_gather``）。

覆盖硬门：
1. rho 档直返驻留 ``rho_g()`` 只读 view（零 gather 零 FFT）＋计量计数（hits/misses）。
2. vxc 档 miss 一次 FFT（驻留 ``vxc_grid`` → density G 行）＋同代 hit 借；单一 fallback
   ``v_xc(ρ_val + ρ_core) + FFT``（取代已删的旧重算路）与独立参考逐位对照。
3. 新鲜/陈旧两路：密度代际 bump / positions 变 / rho_core 条件失配 ⇒ 删旧回退（计数见证）。
4. 预算拒超见证（monkeypatch ``borrow_budget_bytes``）＋峰值计数法记账（禁计时断言）。
5. 接线委托见证：``forces_box`` 消费 ``get_or_gather`` 单一实现（rho/vxc 两档）；
   应力 NLCC staging 借同一实现（threads 轨；GPU 支保留 face.fill_vxc_g）。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
for _extra in (REPO_ROOT / "python", REPO_ROOT / "tests" / "python"):
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

import pytest  # noqa: E402

pytest.importorskip("adm._core", reason="需要 C++ 扩展 adm._core（cmake --build build-py）")

from adm.scf import fft_grid_to_g  # noqa: E402
from adm.scf.potential import calc_exc_vxc_lda_pz  # noqa: E402
from adm.scf.stress_analytic import ewald_reference  # noqa: E402
from adm.session import (  # noqa: E402
    Session,
    init_box_cache,
    init_box_spectral,
    init_pwproj_tables,
    set_positions_charges,
)
from adm.session import _box_borrow  # noqa: E402
from adm.session._box_borrow import box_borrow_descriptor, get_or_gather  # noqa: E402
from adm.session._layout import (  # noqa: E402
    density_g_rows,
    density_rows,
    gather_rows,
    scatter_rows,
)
from adm.session._prep import read_upf  # noqa: E402
from adm.session._staging import calc_vh_vloc_vxc, fill_forces_staging  # noqa: E402
from adm.session._stress import allocate_stress, init_stress_staging  # noqa: E402

PP_H = REPO_ROOT / "tests" / "data" / "H.LDA.UPF"
PP_C = REPO_ROOT / "tests" / "data" / "C.LDA.UPF"
LENGTH = 12.0
CUTOFF = 4.0
POSITIONS = np.array([[3.0, 6.0, 6.0], [9.0, 7.5, 8.0]])


def _bag(path: Path = PP_H) -> dict:
    return read_upf(str(path))[0]


def _angular(bag: dict) -> np.ndarray:
    return np.array(
        [int(item["angular_momentum"]) for item in bag["nonlocal"]["beta"]], dtype=np.int32
    )


def _npt(session: Session) -> int:
    return int(session.ngrid_x) * int(session.ngrid_y) * int(session.ngrid_z)


def _shape(session: Session) -> tuple[int, int, int]:
    return (int(session.ngrid_x), int(session.ngrid_y), int(session.ngrid_z))


def _synthetic_session(
    path: Path = PP_H, *, presence: int = 0
) -> tuple[Session, dict, np.ndarray, np.ndarray]:
    bag = _bag(path)
    angular = _angular(bag)
    index = np.zeros(POSITIONS.shape[0], dtype=np.int32)
    session = Session()
    session.setup((np.eye(3) * LENGTH).ravel(), CUTOFF, np.zeros((1, 3)))
    session.allocate_eigensolve(2, 4)
    session.allocate_kb(angular, int(POSITIONS.shape[0]))
    session.allocate_rho()
    session.allocate_potential()
    session.allocate_forces(
        int(POSITIONS.shape[0]),
        [angular],
        [int(np.asarray(bag["mesh"]["r"]).size)],
        np.array([int(presence)], dtype=np.uint8),
        index,
        4.0 * CUTOFF,
    )
    session.push_positions(POSITIONS)
    set_positions_charges(session, POSITIONS, np.zeros(POSITIONS.shape[0]))
    fill_forces_staging(session, [bag], index, POSITIONS)
    init_pwproj_tables(session, [bag])
    return session, bag, angular, index


def _push_rho(session: Session, values_c_order: np.ndarray) -> None:
    npt = _npt(session)
    session.push_rho_grid(scatter_rows(values_c_order, density_rows(session), npt))


def _gaussian(session: Session, center: np.ndarray, width: float, total: float) -> np.ndarray:
    shape = _shape(session)
    cell = np.diag(np.asarray(session.lattice(), dtype=np.float64).reshape(3, 3))
    axes = [np.arange(count, dtype=np.float64) * (length / count)
            for count, length in zip(shape, cell, strict=True)]
    mesh = np.meshgrid(*axes, indexing="ij")
    coords = np.stack([axis.ravel() for axis in mesh], axis=1)
    diff = (coords - center + cell / 2.0) % cell - cell / 2.0
    values = np.exp(-np.sum(diff * diff, axis=1) / (2.0 * width * width))
    volume = float(np.prod(cell))
    values *= float(total) / (float(values.sum()) * volume / coords.shape[0])
    return values


def _fft_rows(session: Session, grid_c: np.ndarray) -> np.ndarray:
    spectrum = np.asarray(fft_grid_to_g(grid_c, _shape(session)), dtype=np.complex128)
    return np.ascontiguousarray(spectrum[density_g_rows(session)], dtype=np.complex128)


def _vxc_rows(session: Session, core_c_order: np.ndarray | None) -> np.ndarray:
    valence = gather_rows(np.asarray(session.rho_grid(), dtype=np.float64), density_rows(session))
    total = valence if core_c_order is None else valence + core_c_order
    _, vxc_grid = calc_exc_vxc_lda_pz(total)
    return _fft_rows(session, np.asarray(vxc_grid, dtype=np.float64))


# ------------------------------------------------------------------ rho 档：直返驻留只读 view
def test_rho_kind_returns_resident_readonly_view_and_counts() -> None:
    session, _, _, _ = _synthetic_session()
    try:
        density = _gaussian(session, POSITIONS[0], 1.2, 2.0)
        _push_rho(session, density)
        npt = _npt(session)
        session.push_rho_complex(
            scatter_rows(density.astype(np.complex128), density_rows(session), npt)
        )
        session.grid_to_g(None, None)
        before = box_borrow_descriptor(session)
        assert before["enabled"] is True and before["entries"] == 0
        first = get_or_gather(session, "rho")
        assert not first.flags.writeable
        assert first.shape == (npt,)
        assert first.tobytes() == np.asarray(session.rho_g()).tobytes()
        second = get_or_gather(session, "rho")
        assert second is first  # 同键 hit 借同一 view（零重取/零 FFT）
        after = box_borrow_descriptor(session)
        assert after["misses"] == before["misses"] + 1
        assert after["hits"] == before["hits"] + 1
        assert after["fields"] == ["rho_g"]
        assert after["retained_bytes"] == after["field_bytes"] == 16 * npt
        assert after["budget_bytes"] == 2 * 16 * npt
        assert after["peak_retained_bytes"] == after["field_bytes"]
    finally:
        session.clean()


def test_rho_kind_stale_on_generation_and_positions_bump() -> None:
    session, _, _, _ = _synthetic_session()
    try:
        density = _gaussian(session, POSITIONS[0], 1.2, 2.0)
        _push_rho(session, density)
        first = get_or_gather(session, "rho")
        hits_before = box_borrow_descriptor(session)["hits"]
        # 密度代际 bump ⇒ 键失配删旧回退（重取驻留 view），不保留历史。
        session.push_rho_grid(scatter_rows(density, density_rows(session), _npt(session)))
        second = get_or_gather(session, "rho")
        assert second.tobytes() == first.tobytes()
        assert box_borrow_descriptor(session)["hits"] == hits_before  # 未命中旧 entry
        # positions_version 变化 ⇒ 同样陈旧。
        session.push_positions(POSITIONS + 0.1)
        get_or_gather(session, "rho")
        assert box_borrow_descriptor(session)["hits"] == hits_before
    finally:
        session.clean()


# ------------------------------------------------------------------ vxc 档：FFT 一次 / fallback
def test_vxc_kind_resident_fft_matches_reference_and_hits() -> None:
    session, _, _, _ = _synthetic_session()
    try:
        vxc = _gaussian(session, POSITIONS[1], 1.2, 1.0)
        npt = _npt(session)
        session.push_vxc_grid(scatter_rows(vxc, density_rows(session), npt))
        expected = _fft_rows(session, gather_rows(np.asarray(session.vxc_grid()), density_rows(session)))
        first = get_or_gather(session, "vxc")
        assert first.tobytes() == expected.tobytes()  # 同口径 FFT 逐位
        hits_before = box_borrow_descriptor(session)["hits"]
        second = get_or_gather(session, "vxc")
        assert second is first
        assert box_borrow_descriptor(session)["hits"] == hits_before + 1
    finally:
        session.clean()


def test_vxc_kind_borrows_when_energy_fed_same_core_and_falls_back_on_mismatch() -> None:
    session, bag, _, index = _synthetic_session()
    try:
        density = _gaussian(session, POSITIONS[0], 1.2, 2.0)
        _push_rho(session, density)
        core = 0.1 + 0.05 * np.roll(_gaussian(session, POSITIONS[1], 1.0, 1.0), 3)
        calc_vh_vloc_vxc(
            session, density, [bag], index, POSITIONS, rho_core_grid=core, xc="lda_pz"
        )
        expected_resident = _fft_rows(
            session, gather_rows(np.asarray(session.vxc_grid()), density_rows(session))
        )
        expected_old = _vxc_rows(session, core)
        # nspin=1 + 同代 + 同 core + lda_pz ⇒ 前置满足：借驻留 vxc_grid FFT（== 旧重算路）。
        borrowed = get_or_gather(session, "vxc", rho_core_grid=core)
        assert borrowed.tobytes() == expected_resident.tobytes()
        assert borrowed.tobytes() == expected_old.tobytes()
        desc = box_borrow_descriptor(session)
        assert desc["misses"] == 1 and desc["hits"] == 0
        again = get_or_gather(session, "vxc", rho_core_grid=core)
        assert again is borrowed
        assert box_borrow_descriptor(session)["hits"] == 1
        # core 条件失配 ⇒ 删旧回退重算（独立参考 v_xc(ρ_val + core2) + FFT）。
        core2 = 0.2 + 0.03 * _gaussian(session, POSITIONS[0], 1.0, 1.0)
        fallback = get_or_gather(session, "vxc", rho_core_grid=core2)
        assert fallback.tobytes() == _vxc_rows(session, core2).tobytes()
        assert fallback.tobytes() != expected_resident.tobytes()
        desc = box_borrow_descriptor(session)
        assert desc["misses"] == 2 and desc["entries"] == 1
    finally:
        session.clean()


def test_vxc_kind_falls_back_when_energy_generation_is_stale() -> None:
    session, bag, _, index = _synthetic_session()
    try:
        density = _gaussian(session, POSITIONS[0], 1.2, 2.0)
        _push_rho(session, density)
        core = 0.1 + 0.05 * _gaussian(session, POSITIONS[1], 1.0, 1.0)
        calc_vh_vloc_vxc(
            session, density, [bag], index, POSITIONS, rho_core_grid=core, xc="lda_pz"
        )
        # 密度换代（push_rho_grid bump generation）⇒ meta 代际陈旧 ⇒ 前置不满足回退。
        _push_rho(session, density)
        field = get_or_gather(session, "vxc", rho_core_grid=core)
        assert field.tobytes() == _vxc_rows(session, core).tobytes()
    finally:
        session.clean()


def test_vxc_kind_falls_back_when_energy_fed_no_core() -> None:
    session, bag, _, index = _synthetic_session()
    try:
        density = _gaussian(session, POSITIONS[0], 1.2, 2.0)
        _push_rho(session, density)
        calc_vh_vloc_vxc(session, density, [bag], index, POSITIONS, rho_core_grid=None)
        core = 0.1 + 0.05 * _gaussian(session, POSITIONS[1], 1.0, 1.0)
        field = get_or_gather(session, "vxc", rho_core_grid=core)
        assert field.tobytes() == _vxc_rows(session, core).tobytes()
        # 与驻留 vxc_grid（无芯）不同：前置不满足确实走了回退。
        resident = _fft_rows(
            session, gather_rows(np.asarray(session.vxc_grid()), density_rows(session))
        )
        assert field.tobytes() != resident.tobytes()
    finally:
        session.clean()


# ------------------------------------------------------------------ 预算拒超 / 计量
def test_budget_refusal_and_peak_accounting(monkeypatch) -> None:
    session, _, _, _ = _synthetic_session()
    try:
        npt = _npt(session)
        field_bytes = 16 * npt
        monkeypatch.setattr(_box_borrow, "borrow_budget_bytes", lambda _session: field_bytes - 1)
        rho = get_or_gather(session, "rho")
        assert rho.shape == (npt,)  # 拒存仍返回本次值
        desc = box_borrow_descriptor(session)
        assert desc["refused"] == 1
        assert desc["entries"] == 0
        assert desc["retained_bytes"] == 0
        assert desc["peak_retained_bytes"] == 0
        get_or_gather(session, "vxc")
        assert box_borrow_descriptor(session)["refused"] == 2
        assert box_borrow_descriptor(session)["entries"] == 0
    finally:
        session.clean()


# ------------------------------------------------------------------ 接线委托见证
def test_forces_box_consumes_single_get_or_gather(monkeypatch) -> None:
    session, bag, angular, _ = _synthetic_session(PP_C, presence=1)
    try:
        calls: list[str] = []
        original = _box_borrow.get_or_gather

        def spy(target, kind, **kwargs):
            calls.append(kind)
            return original(target, kind, **kwargs)

        monkeypatch.setattr(_box_borrow, "get_or_gather", spy)
        session.allocate_boxes(
            np.array([4.5]), eta=15.0, spherical_radial_order=20, spherical_angular_order=23,
            box_margin=0.0,
        )
        init_box_cache(session, [bag])
        init_box_spectral(session, 8)
        density = _gaussian(session, POSITIONS[0], 1.2, 2.0)
        _push_rho(session, density)
        npt = _npt(session)
        session.push_rho_complex(
            scatter_rows(density.astype(np.complex128), density_rows(session), npt)
        )
        session.grid_to_g(None, None)
        vxc = _gaussian(session, POSITIONS[1], 1.2, 1.0)
        session.push_vxc_grid(scatter_rows(vxc, density_rows(session), npt))
        status, forces = session.forces(
            np.zeros(POSITIONS.shape[0], dtype=np.int32),
            [angular],
            np.array([1], dtype=np.uint8),
            [np.zeros(0, dtype=np.float64)],
            np.array([1.0]),
            0.8,
            strategy="box",
        )
        assert status.name == "OK"
        assert calls == ["rho", "vxc"]
        assert np.asarray(forces).shape == POSITIONS.shape
        desc = box_borrow_descriptor(session)
        assert desc["misses"] >= 2
        assert "rho_g" in desc["fields"] and "vxc_g" in desc["fields"]
    finally:
        session.clean()


def test_stress_nlcc_staging_borrows_same_get_or_gather() -> None:
    session, bag, _, index = _synthetic_session(PP_C, presence=1)
    try:
        density = _gaussian(session, POSITIONS[0], 1.2, 2.0)
        _push_rho(session, density)
        core = 0.1 + 0.05 * _gaussian(session, POSITIONS[1], 1.0, 1.0)
        calc_vh_vloc_vxc(
            session, density, [bag], index, POSITIONS, rho_core_grid=core, xc="lda_pz"
        )
        cell = np.asarray(session.lattice(), dtype=np.float64).reshape(3, 3)
        charges = np.asarray(session.charges(), dtype=np.float64).ravel()
        ewald = ewald_reference(
            cell, POSITIONS, charges, 4.0 * CUTOFF, float(session.volume)
        )
        allocate_stress(session, float(ewald["alpha"]))
        init_stress_staging(
            session, bag, POSITIONS, charges, ewald, use_nlcc=True, rho_core_grid=core
        )
        borrowed = np.asarray(session.stress_vxc_g(), dtype=np.complex128)
        expected = _fft_rows(
            session, gather_rows(np.asarray(session.vxc_grid()), density_rows(session))
        )
        assert borrowed.tobytes() == expected.tobytes()
        desc = box_borrow_descriptor(session)
        assert desc["fields"] == ["vxc_g"] and desc["misses"] == 1 and desc["hits"] == 0
        # 同代再备料 ⇒ 命中同一槽（力/应力共借单一实现）。
        init_stress_staging(
            session, bag, POSITIONS, charges, ewald, use_nlcc=True, rho_core_grid=core
        )
        assert box_borrow_descriptor(session)["hits"] == 1
        # 换 core ⇒ 回退重算（旧重算路口径）。
        core2 = 0.2 + 0.03 * _gaussian(session, POSITIONS[0], 1.0, 1.0)
        init_stress_staging(
            session, bag, POSITIONS, charges, ewald, use_nlcc=True, rho_core_grid=core2
        )
        fallback = np.asarray(session.stress_vxc_g(), dtype=np.complex128)
        assert fallback.tobytes() == _vxc_rows(session, core2).tobytes()
    finally:
        session.clean()
