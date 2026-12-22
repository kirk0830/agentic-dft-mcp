"""wave-23/C7：MPI 轨（P=1）H8 势组会话级寿命槽跨 act 命中 + 逐位等价（ADR-0074 D8 首期入）。

覆盖卡 §3 的 MPI 侧：
- 同势第二 act 命中复用（``hits=1/misses=1``、V(r) 不重建）；
- 命中复用与强制每 act 重建输出**逐位一致**；
- ``push_vh_g`` / ``push_vxc_grid`` 改值 ⇒ 写事件 bump ⇒ 键变重建（impl 层版本，独立于 facade 代际）；
- 命中路径重放 vloc_lr/盒守卫（仅非盒编辑路此处；盒路守卫由 threads 注入门 + P=1/2/4 回归覆盖）。

仅 P=1（serial server 优先）；P>1 由既有 ``test_resident_blocks_mpi.py`` 等回归覆盖。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
for _extra in (REPO_ROOT / "python", REPO_ROOT / "tests" / "python"):
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

pytest.importorskip("msgpack", reason="MPI 轨需要 msgpack codec")
pytest.importorskip("adm._core", reason="需要 C++ 扩展 adm._core")

from adm.io import read_upf  # noqa: E402
from adm.session import (  # noqa: E402
    Session,
    init_box_cache,
    init_pwproj_tables,
    potential_group_descriptor,
    set_positions_charges,
)
from adm.session import _expression_kinds as ek  # noqa: E402
from adm.session import _potential_group as pg  # noqa: E402
from box_vloc_cases import (  # noqa: E402
    CUTOFF,
    ETA,
    LENGTH,
    POSITIONS,
    PP_PATH,
    RC,
    keep_only,
    random_psi,
    rel,
)

NONBOX_POT_ITEMS = [
    ("vloc", "vloc", "reciprocal"),
    ("vh", "vh", "reciprocal"),
    ("vxc", "vxc", "reciprocal"),
]


def _server_binary() -> str:
    serial = REPO_ROOT / "build-server-off" / "server" / "adm_compute_server"
    spmd = REPO_ROOT / "build-server" / "server" / "adm_compute_server"
    for candidate in (serial, spmd):
        if candidate.exists():
            return str(candidate)
    pytest.skip("缺 compute server 二进制（先构建 build-server*/server/adm_compute_server）")


@pytest.fixture(scope="module")
def si_upf() -> dict:
    return read_upf(PP_PATH)


def _mpi_session(si_upf: dict, *, nband: int = 4) -> Session:
    session = Session(backend="mpi", n_ranks=1, server_binary=_server_binary())
    angular = [int(beta["angular_momentum"]) for beta in si_upf["nonlocal"]["beta"]]
    nmesh = int(np.asarray(si_upf["mesh"]["r"]).size)
    session.setup((np.eye(3) * LENGTH).ravel(), CUTOFF, np.zeros((1, 3)))
    session.allocate_eigensolve(nband, 2)
    session.allocate_kb(np.asarray(angular, dtype=np.int32), 1)
    session.allocate_rho()
    session.allocate_potential()
    session.allocate_forces(
        1, [np.asarray(angular, dtype=np.int32)], [nmesh],
        np.array([0], dtype=np.uint8), np.zeros(1, dtype=np.int32), 4.0 * CUTOFF,
    )
    session.push_positions(POSITIONS)
    set_positions_charges(session, POSITIONS, np.array([4.0]))
    init_pwproj_tables(session, [si_upf])
    session.allocate_boxes(np.array([RC]), eta=ETA)
    init_box_cache(session, [si_upf])
    npt = int(session.ngrid_x) * int(session.ngrid_y) * int(session.ngrid_z)
    rng = np.random.default_rng(707)
    session.push_vh_g((rng.normal(size=npt) + 1j * rng.normal(size=npt)).astype(np.complex128))
    session.push_vxc_grid(rng.normal(size=npt).astype(np.float64))
    session.push_vloc_g((rng.normal(size=npt) + 1j * rng.normal(size=npt)).astype(np.complex128))
    keep_only(session, NONBOX_POT_ITEMS)
    return session


def test_mpi_p1_cross_act_hit_and_bitwise_rebuild(si_upf: dict, monkeypatch) -> None:
    """MPI P=1：同势跨 act 命中与强制每 act 重建逐位一致；势写事件改值必 miss。"""
    session = _mpi_session(si_upf)
    try:
        ng = int(session.wave_count(0))
        psi = random_psi(ng, nband=4, seed=11)
        counts = {"build": 0}
        orig_grid = ek.hpsi_potential_grid

        def grid_spy(potential_g: object, grid_shape: object) -> object:
            counts["build"] += 1
            return orig_grid(potential_g, grid_shape)

        monkeypatch.setattr(ek, "hpsi_potential_grid", grid_spy)
        first = np.zeros_like(psi)
        session.hpsi(0, psi, first)
        assert counts["build"] == 1
        assert potential_group_descriptor(session)["entries"] == 1
        # 同势第二 act ⇒ 命中（V(r) 不重建）
        second = np.zeros_like(psi)
        session.hpsi(0, psi, second)
        assert counts["build"] == 1
        descriptor = potential_group_descriptor(session)
        assert (descriptor["hits"], descriptor["misses"]) == (1, 1)
        assert descriptor["retained_bytes"] == descriptor["entry_bytes"] == (
            2 * 16 * int(descriptor["npt"])
        )
        # 命中复用 vs 强制每 act 重建逐位一致
        with monkeypatch.context() as patch:
            patch.setattr(ek, "potential_group_lookup", lambda _session, _key: None)
            rebuilt = np.zeros_like(psi)
            session.hpsi(0, psi, rebuilt)
        assert counts["build"] == 2
        assert np.array_equal(first, rebuilt)
        assert np.array_equal(second, rebuilt)
        # 写事件：改值 ⇒ vh/vxc 版本 bump ⇒ 键变重建
        impl = session._impl
        before_vh = pg.potential_version_of(impl, "vh")
        before_vxc = pg.potential_version_of(impl, "vxc")
        npt = int(descriptor["npt"])
        rng = np.random.default_rng(708)
        session.push_vh_g((rng.normal(size=npt) + 1j * rng.normal(size=npt)).astype(np.complex128))
        session.push_vxc_grid(rng.normal(size=npt).astype(np.float64))
        assert pg.potential_version_of(impl, "vh") == int(before_vh) + 1
        assert pg.potential_version_of(impl, "vxc") == int(before_vxc) + 1
        changed = np.zeros_like(psi)
        session.hpsi(0, psi, changed)
        assert counts["build"] == 3
        assert not np.array_equal(first, changed)
        assert potential_group_descriptor(session)["misses"] == 2
    finally:
        session.clean()
        session._impl.close()


def test_mpi_p1_borrow_resident_potential_grid(si_upf: dict, monkeypatch) -> None:
    """C14/T2：MPI P=1 组装戳接线；槽 miss 借驻留 V(r)（容差钉值、免 NumPy IFFT）；改值回落。"""
    session = _mpi_session(si_upf)
    try:
        ng = int(session.wave_count(0))
        psi = random_psi(ng, nband=4, seed=12)
        counts = {"build": 0, "grids": []}
        orig_grid = ek.hpsi_potential_grid
        orig_from = ek.hpsi_potential_from_grid

        def grid_spy(potential_g: object, grid_shape: object) -> object:
            counts["build"] += 1
            return orig_grid(potential_g, grid_shape)

        def from_spy(
            coefficients: object,
            potential_grid: object,
            sphere_index: object,
            grid_shape: object,
            psi_grid: object = None,
        ) -> object:
            counts["grids"].append(np.array(potential_grid, copy=True))
            return orig_from(coefficients, potential_grid, sphere_index, grid_shape, psi_grid=psi_grid)

        monkeypatch.setattr(ek, "hpsi_potential_grid", grid_spy)
        monkeypatch.setattr(ek, "hpsi_potential_from_grid", from_spy)
        numpy_out = np.zeros_like(psi)
        session.hpsi(0, psi, numpy_out)
        assert counts["build"] == 1
        numpy_grid = counts["grids"][0]
        pg.reset_potential_slot(session._impl)
        session.potential_grid()
        assert pg.potential_grid_fresh(session)
        borrow_out = np.zeros_like(psi)
        session.hpsi(0, psi, borrow_out)
        assert counts["build"] == 1  # 借路未调 NumPy 逆 FFT
        assert rel(counts["grids"][1], numpy_grid) <= 5e-16
        assert rel(borrow_out, numpy_out) <= 1e-15
        # 势写点改值 ⇒ 戳陈旧 ⇒ 回落 NumPy 路
        npt = int(session.ngrid_x) * int(session.ngrid_y) * int(session.ngrid_z)
        session.push_vh_g(np.asarray(session.vh_g()) + 0.01)
        assert not pg.potential_grid_fresh(session)
        changed = np.zeros_like(psi)
        session.hpsi(0, psi, changed)
        assert counts["build"] == 2
    finally:
        session.clean()
        session._impl.close()
