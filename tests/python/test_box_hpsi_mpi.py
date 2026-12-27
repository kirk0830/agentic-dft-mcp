"""wave-39/W2-B：MPI server 盒 ``Hψ`` / ``eigensolve``（``OP_BOX_HPSI`` / ``OP_BOX_EIGENSOLVE``）硬门。

覆盖：ranks∈{1,2} Hermiticity、threads↔MPI 跨轨对拍（uniform/spherical/非正交 shear）、D7 内环
同算子残差与 ``rayleigh_ritz`` 消费、MPI 盒 SCF 自洽收敛、客户端守卫零 RPC 且锁步不破、canonical
缺省逐位不变。外层普通 pytest 串行运行（内部自 spawn server/mpirun），已列入 runner 串行组。
"""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import subprocess
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
pytest.importorskip("msgpack", reason="MPI 轨需要 msgpack codec（abk-py/mpi 轨）")
try:
    import adm._core  # noqa: F401
except ImportError:  # pragma: no cover - 纯 Python 环境路径
    pytest.skip("需要 C++ 扩展 adm._core", allow_module_level=True)

from adm.io import read_upf  # noqa: E402
from adm.session import (  # noqa: E402
    Session,
    accumulate_rho,
    calc_density_residual_energy,
    init_box_cache,
    init_gplusk_ekin_kb,
    init_vloc_lr_g,
    mix_rho,
    set_positions_charges,
)
from adm.session._staging import calc_vh_vloc_vxc  # noqa: E402

LATTICE = 8.0
CUTOFF = 1.0
RC = 2.5
ETA = 15.0
SPHERICAL_RADIAL = 6
SPHERICAL_ANGULAR = 7
POSITIONS = np.array([[4.0, 4.0, 4.0]], dtype=np.float64)
SHEAR = np.array([[LATTICE, 0.5, 0.0], [0.0, LATTICE, 0.0], [0.0, 0.0, LATTICE]])
UPF_PATH = REPO_ROOT / "tests" / "data" / "Si.pz-n-nc.UPF"
SERVER_BIN = Path(
    os.environ.get("ADM_SERVER_BIN", str(REPO_ROOT / "build-server" / "server" / "adm_compute_server"))
)
SERIAL_BIN = Path(
    os.environ.get(
        "ADM_SERVER_BIN_SERIAL", str(REPO_ROOT / "build-server-off" / "server" / "adm_compute_server")
    )
)
HPSI_REL_TOL = 1e-11
EIG_TOL = 1e-8

_METRICS: dict[str, object] = {}


def _server_problem(ranks: int) -> str | None:
    binary = SERVER_BIN if ranks > 1 else (SERIAL_BIN if SERIAL_BIN.exists() else SERVER_BIN)
    if not binary.exists():
        return f"缺 server 二进制 {binary}"
    listing = subprocess.run(["ldd", str(binary)], capture_output=True, text=True, check=False)
    if "not found" in listing.stdout:
        return "server 动态库不可解析（须运行在依赖环境/runner 下）"
    if ranks > 1 and shutil.which("mpirun") is None:
        return "ranks>1 需要 PATH 上的 mpirun"
    return None


@contextlib.contextmanager
def _mpi_session(ranks: int) -> Iterator[Session]:
    problem = _server_problem(ranks)
    if problem is not None:
        raise RuntimeError(problem)
    binary = SERVER_BIN if ranks > 1 or not SERIAL_BIN.exists() else SERIAL_BIN
    session = Session(backend="mpi", n_ranks=ranks, server_binary=str(binary))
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


@contextlib.contextmanager
def _threads_session() -> Iterator[Session]:
    session = Session(backend="threads")
    try:
        yield session
    finally:
        session.close()


def _cell(cell_name: str) -> np.ndarray:
    return np.eye(3) * LATTICE if cell_name == "orthogonal" else SHEAR


def _setup(
    session: Session,
    upf: dict,
    *,
    cell_name: str = "orthogonal",
    nband: int = 2,
    box_cache: bool = True,
    vloc_lr: bool = True,
    positions: np.ndarray = POSITIONS,
) -> None:
    angular = np.array(
        [int(beta["angular_momentum"]) for beta in upf["nonlocal"]["beta"]], dtype=np.int32
    )
    nmesh = int(np.asarray(upf["mesh"]["r"]).size)
    species_index = np.zeros(1, dtype=np.int32)
    cell = _cell(cell_name)
    session.setup(cell.ravel(), CUTOFF, np.zeros((1, 3)))
    session.allocate_eigensolve(nband, 2)
    session.allocate_kb(angular, 1)
    session.allocate_potential()
    session.allocate_rho()
    session.allocate_forces(
        1, [angular], [nmesh], np.array([0], dtype=np.uint8), np.zeros(1, dtype=np.int32), 4.0
    )
    set_positions_charges(session, positions, np.array([4.0]))
    init_gplusk_ekin_kb(session, [upf], species_index, positions, np.zeros((1, 3)))
    session.allocate_boxes(
        np.array([RC]),
        eta=ETA,
        spherical_radial_order=SPHERICAL_RADIAL,
        spherical_angular_order=SPHERICAL_ANGULAR,
    )
    session.init_box_rank_plan()
    if box_cache:
        init_box_cache(session, [upf])
    npt = int(session.ngrid_x * session.ngrid_y * session.ngrid_z)
    rho = np.full(npt, 2.0 / float(session.volume))
    calc_vh_vloc_vxc(session, rho, [upf], species_index, positions)
    session.potential_grid()
    if vloc_lr:
        init_vloc_lr_g(session, "mask")


def _random_psi(session: Session, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    ng = int(session.wave_count(0))
    nband = int(session.nband)
    values = rng.normal(size=(nband, ng)) + 1j * rng.normal(size=(nband, ng))
    return values / np.linalg.norm(values, axis=1, keepdims=True)


def _apply_box(session: Session, psi: np.ndarray, kb_strategy: str) -> np.ndarray:
    out = np.empty_like(psi)
    session.hpsi(0, psi, out, strategy="box", kb_strategy=kb_strategy)
    return out


def _seed_wfc(session: Session) -> None:
    ng = int(session.wave_count(0))
    nband = int(session.nband)
    picks = np.argsort(np.asarray(session.kinetic(0)), kind="stable")[:nband]
    front = np.zeros((nband, ng), dtype=np.complex128)
    front[np.arange(nband), picks] = 1.0 + 0.0j
    session.push_wfc(0, front)


def _box_rpc_total(session: Session) -> int:
    return sum(
        int(item["calls"])
        for item in session._impl.rpc_view()["by_op"]
        if str(item["op"]) in ("box_hpsi", "box_eigensolve")
    )


@pytest.mark.parametrize("ranks", [1, 2])
@pytest.mark.parametrize("kb_strategy", ["box_uniform", "box_spherical"])
def test_mpi_box_hpsi_hermiticity(ranks: int, kb_strategy: str) -> None:
    upf = read_upf(UPF_PATH)
    with _mpi_session(ranks) as session:
        _setup(session, upf)
        psi = _random_psi(session, 29)
        phi = _random_psi(session, 130)
        h_psi = _apply_box(session, psi, kb_strategy)
        h_phi = _apply_box(session, phi, kb_strategy)
        assert h_psi.shape == psi.shape and np.all(np.isfinite(h_psi))
        left = np.vdot(phi, h_psi)
        gap = float(abs(left - np.conj(np.vdot(psi, h_phi))) / max(1.0, abs(left)))
        _METRICS[f"herm_r{ranks}_{kb_strategy}"] = gap
        assert gap <= 1e-12


@pytest.mark.parametrize(
    "ranks,kb_strategy,cell_name",
    [
        (1, "box_uniform", "orthogonal"),
        (2, "box_spherical", "orthogonal"),
        (2, "box_uniform", "shear"),
        (2, "box_spherical", "shear"),
    ],
)
def test_mpi_box_hpsi_matches_threads(
    ranks: int, kb_strategy: str, cell_name: str
) -> None:
    upf = read_upf(UPF_PATH)
    with _threads_session() as ref:
        _setup(ref, upf, cell_name=cell_name)
        psi = _random_psi(ref, 77)
        expected = _apply_box(ref, psi, kb_strategy)
    with _mpi_session(ranks) as session:
        _setup(session, upf, cell_name=cell_name)
        computed = _apply_box(session, psi, kb_strategy)
    rel = float(np.linalg.norm(computed - expected) / np.linalg.norm(expected))
    _METRICS[f"hpsi_rel_r{ranks}_{kb_strategy}_{cell_name}"] = rel
    assert rel <= HPSI_REL_TOL


@pytest.mark.parametrize(
    "ranks,kb_strategy,cell_name",
    [(1, "box_uniform", "orthogonal"), (2, "box_uniform", "orthogonal"), (2, "box_spherical", "shear")],
)
def test_mpi_box_eigensolve_matches_threads(
    ranks: int, kb_strategy: str, cell_name: str
) -> None:
    upf = read_upf(UPF_PATH)
    with _threads_session() as ref:
        _setup(ref, upf, cell_name=cell_name, nband=1)
        _seed_wfc(ref)
        status, conv, _nit, _res = ref.eigensolve(
            0, 1, 1e-7, 80, 2, 20, residual_tolerance=1e-8, strategy="box", kb_strategy=kb_strategy
        )
        assert status.name == "OK" and bool(np.all(conv))
        expected = np.asarray(ref.evals(0)).copy()
    with _mpi_session(ranks) as session:
        _setup(session, upf, cell_name=cell_name, nband=1)
        _seed_wfc(session)
        status, conv, _nit, _res = session.eigensolve(
            0, 1, 1e-7, 80, 2, 20, residual_tolerance=1e-8, strategy="box", kb_strategy=kb_strategy
        )
        assert status.name == "OK" and bool(np.all(conv))
        actual = np.asarray(session.evals(0)).copy()
    diff = float(np.max(np.abs(actual[:1] - expected[:1])))
    _METRICS[f"eig_diff_r{ranks}_{kb_strategy}_{cell_name}"] = diff
    assert diff <= EIG_TOL


def test_mpi_box_inner_loop_residual_and_rayleigh_ritz() -> None:
    upf = read_upf(UPF_PATH)
    with _mpi_session(2) as session:
        _setup(session, upf, nband=1)
        _seed_wfc(session)
        status, converged, _niter, residuals = session.eigensolve(
            0, 1, 1e-7, 80, 2, 20, residual_tolerance=1e-8,
            strategy="box", kb_strategy="box_uniform",
        )
        assert status.name == "OK" and bool(np.all(converged))
        evals = np.asarray(session.evals(0)).copy()
        wfc = np.asarray(session.wfc(0)).copy()
        h_psi = _apply_box(session, wfc, "box_uniform")
        residual = float(np.linalg.norm(h_psi - evals[:, None] * wfc) / np.linalg.norm(wfc))
        _METRICS["inner_residual"] = residual
        _METRICS["inner_reported_max_residual"] = float(np.max(residuals))
        assert residual <= max(1e-7, 10.0 * 1e-8)
        session.hpsi(0, strategy="box", kb_strategy="box_uniform")
        rr_status, rr_evals, _all, _hcc = session.rayleigh_ritz(0, 1)
        assert rr_status.name == "OK" and np.all(np.isfinite(rr_evals))
        assert np.allclose(np.sort(rr_evals), np.sort(evals), rtol=1e-6)


def _run_scf(session: Session, upf: dict, iterations: int = 25) -> tuple[int, float, float, float]:
    occ = np.array([2.0])
    kweights = np.array([1.0])
    species_index = np.zeros(1, dtype=np.int32)
    _seed_wfc(session)
    npt = int(session.ngrid_x * session.ngrid_y * session.ngrid_z)
    rho = np.full(npt, 2.0 / float(session.volume))
    history: list = []
    prev_e: float | None = None
    dr2 = denergy = float("inf")
    energy = float("nan")
    used = iterations
    for step in range(iterations):
        calc_vh_vloc_vxc(session, rho, [upf], species_index, POSITIONS)
        session.potential_grid()
        status, converged, _nit, _res = session.eigensolve(
            0, 1, 1e-7, 60, 2, 20, residual_tolerance=1e-8, strategy="box"
        )
        assert status.name == "OK" and bool(np.all(converged))
        energy = float(np.dot(occ, np.asarray(session.evals(0))))
        session.rho_from_wfc(0, None, occ)
        rho_new = accumulate_rho(session, [occ], kweights)
        dr2 = calc_density_residual_energy(session, rho_new, rho)
        denergy = abs(energy - prev_e) if prev_e is not None else float("inf")
        prev_e = energy
        used = step + 1
        if dr2 < 1e-8 and denergy < 1e-8:
            break
        rho, history = mix_rho(rho_new, rho, history, "pulay", 0.4, 8)
    return used, dr2, denergy, energy


@pytest.mark.parametrize("case", ["orthogonal", "shear"])
def test_mpi_box_scf_self_consistent(case: str) -> None:
    upf = read_upf(UPF_PATH)
    with _threads_session() as ref:
        _setup(ref, upf, cell_name=case, nband=1)
        ref_it, ref_dr2, ref_de, ref_e = _run_scf(ref, upf)
    with _mpi_session(2) as session:
        _setup(session, upf, cell_name=case, nband=1)
        iters, dr2, denergy, energy = _run_scf(session, upf)
    _METRICS[f"scf_{case}"] = {
        "mpi_iters": iters, "mpi_dr2": dr2, "mpi_denergy": denergy,
        "threads_iters": ref_it, "threads_dr2": ref_dr2,
        "energy_diff": abs(energy - ref_e),
    }
    assert dr2 < 1e-7 and denergy < 1e-7 and iters < 25
    assert abs(energy - ref_e) < 1e-7 and abs(dr2 - ref_dr2) < 1e-7


def test_mpi_box_client_guards_send_no_rpc_and_server_survives() -> None:
    upf = read_upf(UPF_PATH)
    with _mpi_session(2) as session:
        _setup(session, upf, box_cache=False, vloc_lr=False)
        psi = _random_psi(session, 5)
        before = _box_rpc_total(session)
        with pytest.raises(RuntimeError, match="init_box_cache"):
            session.hpsi(0, psi, strategy="box")
        assert _box_rpc_total(session) == before

        init_box_cache(session, [upf])
        before = _box_rpc_total(session)
        with pytest.raises(RuntimeError, match="init_vloc_lr_g|vloc_lr"):
            session.hpsi(0, psi, strategy="box")
        assert _box_rpc_total(session) == before

        init_vloc_lr_g(session, "mask")
        before = _box_rpc_total(session)
        with pytest.raises(ValueError, match="strategy"):
            session.hpsi(0, psi, strategy="bogus")
        with pytest.raises(ValueError, match="strategy"):
            session.eigensolve(0, 2, 1e-6, 20, 2, 20, strategy="bogus")
        with pytest.raises(ValueError, match="二选一"):
            session.hpsi(0, psi, strategy="box", custom_contribution={"c": psi})
        with pytest.raises(ValueError, match="二选一"):
            session.hpsi(0, psi, strategy="canonical", custom_contribution={"c": psi})
        session.edit_operator_expression("remove", name="vxc")
        with pytest.raises(ValueError, match="二选一"):
            session.hpsi(0, psi, strategy="box")
        session.edit_operator_expression("reset")
        assert _box_rpc_total(session) == before

        impl = session._impl
        setattr(impl, "use_nlcc", True)
        try:
            with pytest.raises(NotImplementedError, match="use_nlcc"):
                session.hpsi(0, psi, strategy="box")
        finally:
            delattr(impl, "use_nlcc")
        assert _box_rpc_total(session) == before

        set_positions_charges(session, POSITIONS + np.array([[0.05, 0.0, 0.0]]), np.array([4.0]))
        moved = _box_rpc_total(session)
        with pytest.raises(RuntimeError, match="positions 指纹"):
            session.hpsi(0, psi, strategy="box")
        with pytest.raises(RuntimeError, match="positions 指纹"):
            session.eigensolve(0, 2, 1e-6, 20, 2, 20, strategy="box")
        assert _box_rpc_total(session) == moved

        out = np.empty_like(psi)
        session.hpsi(0, psi, out, strategy="canonical")
        assert np.all(np.isfinite(out))


def test_mpi_canonical_default_bitwise_unchanged() -> None:
    upf = read_upf(UPF_PATH)
    with _mpi_session(2) as session:
        _setup(session, upf, nband=1)
        psi = _random_psi(session, 91)
        default_out = np.empty_like(psi)
        canonical_out = np.empty_like(psi)
        session.hpsi(0, psi, default_out)
        session.hpsi(0, psi, canonical_out, strategy="canonical")
        assert np.array_equal(default_out, canonical_out)
        _seed_wfc(session)
        first = session.eigensolve(0, 1, 1e-6, 40, 2, 20)
        evals_first = np.asarray(session.evals(0)).copy()
        _seed_wfc(session)
        second = session.eigensolve(0, 1, 1e-6, 40, 2, 20, strategy="canonical")
        assert first[0].name == second[0].name and first[2] == second[2]
        assert np.array_equal(first[1], second[1]) and np.array_equal(first[3], second[3])
        assert np.array_equal(evals_first, np.asarray(session.evals(0)))
        _METRICS["canonical_default_equal"] = True


def test_zz_record_metrics() -> None:
    required = ["herm_r2_box_uniform", "inner_residual", "scf_orthogonal", "canonical_default_equal"]
    assert all(key in _METRICS for key in required)
    print("W2B_METRICS " + json.dumps(_METRICS, ensure_ascii=False, sort_keys=True))
