"""U1 收尾：MPI 径向小表显式读回 + 三 method + 干净非盒原语自足门（ADR-0056 / ADR-0087 A2）。

复用 :mod:`test_box_vloc_mpi` 的 server 拉起与 setup 链夹；覆盖：
  - ``session.vloc_sr_radial_tables()`` / ``eval_vloc_sr_on_points`` 与 threads 逐位一致；
  - ``erf`` / ``erfc`` 别名同 key、跨轨一致；
  - 干净非盒 MPI 会话（无盒缓存/无 KB）三 method 全通且与 threads 逐值一致。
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

from adm.io import read_upf  # noqa: E402
from adm.scf import eval_vloc_sr_on_points  # noqa: E402
from adm.session import Session, set_positions_charges  # noqa: E402
from test_box_vloc_mpi import (  # noqa: E402
    CUTOFF,
    LATTICE,
    POSITIONS,
    UPF_PATH,
    _mpi_session,
    _setup,
    _threads_session,
    _vloc_g_values,
)


@pytest.mark.parametrize("ranks", [1, 2])
def test_mpi_vloc_sr_radial_tables_and_methods(ranks: int) -> None:
    """MPI 显式读回 ``v_sr`` 径向表与 threads 逐位一致；erf/erfc 别名同 key、跨轨一致。"""
    upf = read_upf(UPF_PATH)
    with _threads_session() as reference:
        _setup(reference, upf)
        ref_tables = reference.vloc_sr_radial_tables()
        reference.init_vloc_lr_g("erf")
        ref_erf = np.asarray(reference.vloc_lr_g(), dtype=np.complex128).copy()
        ref_erf_desc = reference.vloc_lr_g_descriptor()
        reference.init_vloc_lr_g("erfc")
        assert reference.vloc_lr_g_descriptor()["build_count"] == ref_erf_desc["build_count"]
    with _mpi_session(ranks) as session:
        _setup(session, upf)
        tables = session.vloc_sr_radial_tables()
        for field in ("nodes", "values"):
            assert len(tables[field]) == len(ref_tables[field])
            for got, want in zip(tables[field], ref_tables[field]):
                assert np.array_equal(got, want)
        assert np.array_equal(tables["cutoff_radii"], ref_tables["cutoff_radii"])
        points = np.array([[0.7, 0.9, 1.1], [2.3, 3.1, 1.7]], dtype=np.float64)
        pure = eval_vloc_sr_on_points(
            points, POSITIONS, np.zeros(1, dtype=np.int64), np.eye(3) * LATTICE,
            tables["values"], tables["nodes"], tables["cutoff_radii"],
        )
        assert np.array_equal(session.eval_vloc_sr_on_points(points), pure)
        session.init_vloc_lr_g("erf")
        erf_desc = session.vloc_lr_g_descriptor()
        got_erf = np.asarray(session.vloc_lr_g(), dtype=np.complex128)
        assert erf_desc["build_count"] == ref_erf_desc["build_count"]
        diff = float(np.max(np.abs(got_erf - ref_erf)))
        print(f"MPI_ERF_VS_THREADS ranks={ranks} max={diff:.6e}")
        assert diff < 1e-10
        session.init_vloc_lr_g("erfc")
        assert session.vloc_lr_g_descriptor()["build_count"] == erf_desc["build_count"]
        assert session.vloc_lr_g_descriptor()["key"] == erf_desc["key"]


@pytest.mark.parametrize("ranks", [1, 2])
def test_mpi_clean_nobox_three_methods(ranks: int) -> None:
    """干净非盒 MPI 会话无盒缓存/无 KB 即跑通 mask/erf/erfc，且与 threads 逐值一致。"""
    upf = read_upf(UPF_PATH)
    angular = np.array([0, 1], dtype=np.int32)
    mesh_size = int(np.asarray(upf["mesh"]["r"]).size)
    species = np.zeros(1, dtype=np.int32)

    def _prepare_nobox(session: Session) -> None:
        session.setup((np.eye(3) * LATTICE).ravel(), CUTOFF, np.zeros((1, 3)))
        session.allocate_eigensolve(2, 2)
        session.allocate_forces(
            1, [angular], [mesh_size], np.array([0], dtype=np.uint8), species, 4.0
        )
        set_positions_charges(session, POSITIONS, np.array([4.0]))
        session.allocate_potential()
        ng_density = int(np.asarray(session.map_density().g_miller_index).size // 3)
        session.push_vloc_g(_vloc_g_values(ng_density))

    with _threads_session() as reference:
        _prepare_nobox(reference)
        ref = {}
        for method in ("mask", "erf", "erfc"):
            desc = reference.init_vloc_lr_g(method, species_bag=[upf])
            ref[method] = (desc, np.asarray(reference.vloc_lr_g(), dtype=np.complex128).copy())
    with _mpi_session(ranks) as session:
        _prepare_nobox(session)
        assert session.box_cache_ready is False
        for method in ("mask", "erf", "erfc"):
            desc = session.init_vloc_lr_g(method, species_bag=[upf])
            got = np.asarray(session.vloc_lr_g(), dtype=np.complex128)
            want_desc, want = ref[method]
            diff = float(np.max(np.abs(got - want)))
            print(f"MPI_NOBOX_{method} ranks={ranks} max={diff:.6e}")
            assert desc["method"] == want_desc["method"]
            assert desc["build_count"] == want_desc["build_count"]
            assert diff < 1e-10
        assert len(session.vloc_sr_radial_tables()["values"]) == 1
