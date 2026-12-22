"""wave-23/C14：编辑路默认势组借驻留 V(r)（T1/T2 裁决；容差/计数/失效门，无计时断言）。

覆盖：默认势组项序 ("vloc","vh","vxc")+reciprocal 且驻留组装戳新鲜时，槽 miss 借驻留
``potential_grid_field()``（gather 桥 slab→C-order）替代第二份 NumPy IFFT（build 计数 0）；
借路 vs 原 NumPy 编辑路容差按探针实测钉（Hψ rel_norm ≤1e-15、V(r) rel ≤5e-16）；势写点
改值 ⇒ 戳陈旧回落 NumPy 路；同势槽命中逐位重复；非默认项序/缺项仍原 NumPy 路逐位不变；
戳随 reset_potential_* 作废。
"""

from __future__ import annotations

import contextlib
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
for _extra in (REPO_ROOT / "python", REPO_ROOT / "tests" / "python"):
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

pytest.importorskip("adm._core", reason="需要 C++ 扩展 adm._core（cmake --build build-py）")

from adm.io import read_upf  # noqa: E402
from adm.session import density_rows, gather_rows, potential_group_descriptor  # noqa: E402
from adm.session import _expression_kinds as ek  # noqa: E402
from adm.session import _potential_group as pg  # noqa: E402
from box_vloc_cases import PP_PATH, keep_only, problem, random_psi, rel  # noqa: E402

DEFAULT_POT_ITEMS = [
    ("vloc", "vloc", "reciprocal"),
    ("vh", "vh", "reciprocal"),
    ("vxc", "vxc", "reciprocal"),
]
#: 借路命中 vs 原 NumPy 编辑路容差（阶段1探针实测钉，T1 裁决）。
HPSI_TOL = 1e-15
GRID_TOL = 5e-16


@pytest.fixture(scope="module")
def si_upf() -> dict:
    return read_upf(PP_PATH)


@contextlib.contextmanager
def _spy(monkeypatch: pytest.MonkeyPatch):
    """计数钩子：NumPy 逆 FFT 构建次数 + 每次传入的 V(r) 副本。"""
    calls = {"build": 0, "grids": []}
    orig_grid = ek.hpsi_potential_grid
    orig_from = ek.hpsi_potential_from_grid

    def grid_spy(potential_g: object, grid_shape: object) -> object:
        calls["build"] += 1
        return orig_grid(potential_g, grid_shape)

    def from_spy(
        coefficients: object,
        potential_grid: object,
        sphere_index: object,
        grid_shape: object,
        psi_grid: object = None,
    ) -> object:
        calls["grids"].append(np.array(potential_grid, copy=True))
        return orig_from(coefficients, potential_grid, sphere_index, grid_shape, psi_grid=psi_grid)

    monkeypatch.setattr(ek, "hpsi_potential_grid", grid_spy)
    monkeypatch.setattr(ek, "hpsi_potential_from_grid", from_spy)
    try:
        yield calls
    finally:
        monkeypatch.setattr(ek, "hpsi_potential_grid", orig_grid)
        monkeypatch.setattr(ek, "hpsi_potential_from_grid", orig_from)


def _pot_session(si_upf: dict, items: list | None = None):
    case = problem(si_upf, nband=4, kb=False, lr=False)
    session = case.session
    keep_only(session, DEFAULT_POT_ITEMS if items is None else items)
    rng = np.random.default_rng(707)
    npt = int(case.npt)
    session.push_vh_g((rng.normal(size=npt) + 1j * rng.normal(size=npt)).astype(np.complex128))
    session.push_vxc_grid(rng.normal(size=npt).astype(np.float64))
    session.push_vloc_g((rng.normal(size=npt) + 1j * rng.normal(size=npt)).astype(np.complex128))
    return case


def _act(session, psi: np.ndarray) -> np.ndarray:
    out = np.zeros_like(psi)
    session.hpsi(0, psi, out)
    return out


def test_borrow_hits_tolerance_and_slot_hit_repeats(si_upf: dict, monkeypatch) -> None:
    """借路命中容差（钉值）+ 免 NumPy IFFT（build=0）+ 同势槽命中逐位重复。"""
    case = _pot_session(si_upf)
    try:
        session = case.session
        psi = random_psi(int(case.rows.size), nband=4, seed=1)
        with _spy(monkeypatch) as calls:
            numpy_out = _act(session, psi)
            assert calls["build"] == 1
            numpy_grid = calls["grids"][0]
            pg.reset_potential_slot(session._impl)
            session.potential_grid()
            assert pg.potential_grid_fresh(session)
            borrow_out = _act(session, psi)
            assert calls["build"] == 1  # 借路未调 NumPy 逆 FFT
            borrow_grid = calls["grids"][1]
            expected = gather_rows(
                np.asarray(session.potential_grid_field()), density_rows(session)
            )
            assert np.array_equal(borrow_grid, expected)  # 借 = 驻留 V(r) gather 桥
            hit_out = _act(session, psi)
            assert calls["build"] == 1 and len(calls["grids"]) == 3
            assert np.array_equal(calls["grids"][2], borrow_grid)  # 命中复用逐位
            assert np.array_equal(hit_out, borrow_out)
            assert rel(borrow_grid, numpy_grid) <= GRID_TOL
            assert rel(borrow_out, numpy_out) <= HPSI_TOL
            descriptor = potential_group_descriptor(session)
            assert (descriptor["hits"], descriptor["misses"]) == (1, 1)
            assert descriptor["retained_bytes"] == descriptor["entry_bytes"] == 2 * 16 * int(
                case.npt
            )
    finally:
        case.session.clean()


def test_stale_stamp_falls_back_to_numpy_after_writes(si_upf: dict, monkeypatch) -> None:
    """push_vh_g / push_vxc_grid / push_vloc_g 改值 ⇒ 戳陈旧回落原 NumPy 路；重组装随后恢复借路。"""
    case = _pot_session(si_upf)
    try:
        session = case.session
        rng = np.random.default_rng(808)
        npt = int(case.npt)
        psi = random_psi(int(case.rows.size), nband=4, seed=2)
        session.potential_grid()
        with _spy(monkeypatch) as calls:
            first = _act(session, psi)
            assert calls["build"] == 0
            assert pg.potential_grid_fresh(session)

            vh_new = (np.asarray(session.vh_g()) + 0.05 * rng.normal(size=npt)).astype(
                np.complex128
            )
            session.push_vh_g(vh_new)
            assert not pg.potential_grid_fresh(session)
            second = _act(session, psi)
            assert calls["build"] == 1  # 戳陈旧 ⇒ NumPy 逆 FFT
            assert not np.array_equal(first, second)

            pg.reset_potential_slot(session._impl)
            session.potential_grid()
            assert pg.potential_grid_fresh(session)
            third = _act(session, psi)
            assert calls["build"] == 1  # 重组装后借路恢复（无新增 NumPy IFFT）
            assert rel(third, second) <= HPSI_TOL

            session.push_vxc_grid(np.asarray(session.vxc_grid()) + 0.05 * rng.normal(size=npt))
            assert not pg.potential_grid_fresh(session)
            _act(session, psi)
            assert calls["build"] == 2

            session.push_vloc_g((np.asarray(session.vloc_g()) * 1.01).astype(np.complex128))
            assert not pg.potential_grid_fresh(session)
            _act(session, psi)
            assert calls["build"] == 3
    finally:
        case.session.clean()


def test_stamp_reset_points(si_upf: dict) -> None:
    """戳随 reset_potential_slot / reset_potential_versions（含 allocate_potential / clean）作废。"""
    case = _pot_session(si_upf)
    try:
        session = case.session
        impl = session._impl
        session.potential_grid()
        assert pg.potential_grid_fresh(session)
        pg.reset_potential_slot(impl)
        assert not pg.potential_grid_fresh(session)
        session.potential_grid()
        assert pg.potential_grid_fresh(session)
        pg.reset_potential_versions(impl, ("vh",))
        assert not pg.potential_grid_fresh(session)
        session.potential_grid()
        assert pg.potential_grid_fresh(session)
        session.allocate_potential()
        assert not pg.potential_grid_fresh(session)
        session.clean()
        assert not pg.potential_grid_fresh(session)
    finally:
        case.session.clean()


@pytest.mark.parametrize(
    "items",
    [
        pytest.param(
            [
                ("vh", "vh", "reciprocal"),
                ("vxc", "vxc", "reciprocal"),
                ("vloc", "vloc", "reciprocal"),
            ],
            id="reordered",
        ),
        pytest.param(
            [("vloc", "vloc", "reciprocal"), ("vh", "vh", "reciprocal")],
            id="missing-vxc",
        ),
    ],
)
def test_nondefault_potential_group_keeps_numpy_path(
    si_upf: dict, monkeypatch, items: list
) -> None:
    """非默认势组项序/缺项 ⇒ 即使戳新鲜仍走原 NumPy 路（数值逐位不变）。"""
    case = _pot_session(si_upf, items=items)
    try:
        session = case.session
        psi = random_psi(int(case.rows.size), nband=4, seed=3)
        with _spy(monkeypatch) as calls:
            baseline = _act(session, psi)
            assert calls["build"] == 1
            pg.reset_potential_slot(session._impl)
            session.potential_grid()
            assert pg.potential_grid_fresh(session)
            again = _act(session, psi)
            assert calls["build"] == 2  # 不借
            assert np.array_equal(again, baseline)
    finally:
        case.session.clean()
