"""wave-39/W3-C：MPI server 盒能量 ``OP_BOX_ENERGY`` 与跨轨收口硬门测试。

覆盖：ranks∈{1,2,4} × uniform/spherical × 正交/非正交剪切对拍 threads（含非零 entropy/sigma）、
零大数组 RPC 与零快照拉取 monkeypatch、实帧字节上界、盒 SCF 收敛态跨轨 ``energy``、
客户端守卫与 server 存活、canonical 缺省逐位不变。外层普通 pytest 串行运行（内部自 spawn
server/mpirun），已列入 runner 串行组。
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
from adm.rpc import ops  # noqa: E402
from adm.rpc.codec import encode_payload, encode_reply  # noqa: E402
from adm.session import (  # noqa: E402
    Session,
    accumulate_rho,
    calc_density_residual_energy,
    calc_energy,
    init_box_cache,
    init_gplusk_ekin_kb,
    init_vloc_lr_g,
    mix_rho,
    set_positions_charges,
)
from adm.session._box_energy import _band_weights, _counts_of  # noqa: E402
from adm.session._expression_box import (  # noqa: E402
    _normalize_batch,
    kb_box_spherical,
    kb_box_uniform,
    vloc_sr_box,
)
from adm.session._layout import wave_rows  # noqa: E402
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
EMBEDDED = np.array([2.0, 2.0])
KW = np.array([1.0])
EWALD = -2.837297
CANONICAL_KEYS = {
    "kinetic", "vloc", "hartree", "xc", "nonlocal", "ewald",
    "band", "rho_vxc", "energy", "free_energy",
}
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
    set_positions_charges(session, POSITIONS, np.array([4.0]))
    init_gplusk_ekin_kb(session, [upf], species_index, POSITIONS, np.zeros((1, 3)))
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
    calc_vh_vloc_vxc(session, rho, [upf], species_index, POSITIONS)
    session.potential_grid()
    if vloc_lr:
        init_vloc_lr_g(session, "mask")


def _seed_wfc(session: Session) -> None:
    ng = int(session.wave_count(0))
    nband = int(session.nband)
    picks = np.argsort(np.asarray(session.kinetic(0)), kind="stable")[:nband]
    front = np.zeros((nband, ng), dtype=np.complex128)
    front[np.arange(nband), picks] = 1.0 + 0.0j
    session.push_wfc(0, front)


def _box_energy(session: Session, kb_strategy: str, entropy: float = 0.0, sigma: float = 0.0) -> dict:
    occ = np.full(int(session.nband), 2.0)
    return calc_energy(
        session, [occ], KW, EWALD, entropy=entropy, smearing_sigma=sigma,
        strategy="box", kb_strategy=kb_strategy,
    )


def _ref_components(session: Session, kb_strategy: str) -> dict[str, float]:
    """threads 侧用与 W3-A 同源的盒叶独立算 E_sr_box / E_lr / E_kb_box（核对 vloc 分解与 D2）。"""
    occ = np.array([EMBEDDED])
    counts = _counts_of([occ], None)
    weights = _band_weights([occ], KW, counts)
    grid_shape = (int(session.ngrid_x), int(session.ngrid_y), int(session.ngrid_z))
    npt = grid_shape[0] * grid_shape[1] * grid_shape[2]
    psi = _normalize_batch(np.asarray(session.wfc(0))[: counts[0]])[0]
    h_sr = vloc_sr_box(session, 0, psi, grid_shape, npt, wave_rows(session, 0))
    leaf = kb_box_uniform if kb_strategy == "box_uniform" else kb_box_spherical
    h_kb = leaf(session, 0, psi, grid_shape, npt, wave_rows(session, 0))
    e_sr = float(np.dot(weights, np.real(np.sum(psi.conj() * h_sr, axis=1))))
    e_kb = float(np.dot(weights, np.real(np.sum(psi.conj() * h_kb, axis=1))))
    volume = float(session.volume)
    e_lr = float(volume * np.real(np.vdot(session.rho_g(), session.vloc_lr_g())))
    return {"e_sr_box": e_sr, "e_lr": e_lr, "e_kb_box": e_kb}


def _assert_close(got: dict, ref: dict, tag: str) -> float:
    assert set(got) == CANONICAL_KEYS and set(ref) == CANONICAL_KEYS
    assert all(isinstance(value, float) and np.isfinite(value) for value in got.values())
    worst = 0.0
    for key in sorted(CANONICAL_KEYS):
        rel = abs(got[key] - ref[key]) / max(1.0, abs(ref[key]))
        worst = max(worst, rel)
        assert rel <= 1e-10, f"{tag} {key}: MPI={got[key]!r} threads={ref[key]!r} rel={rel:.3e}"
    return worst


CASES = [
    (1, "orthogonal", "box_uniform", 2, 0.0, 0.0),
    (1, "orthogonal", "box_spherical", 2, 0.0, 0.0),
    (1, "shear", "box_uniform", 2, 0.0, 0.0),
    (1, "shear", "box_spherical", 2, 0.03, 0.2),
    (2, "orthogonal", "box_uniform", 2, 0.0, 0.0),
    (2, "orthogonal", "box_spherical", 2, 0.0, 0.0),
    (2, "shear", "box_uniform", 2, 0.0, 0.0),
    (2, "shear", "box_spherical", 2, 0.03, 0.2),
    (4, "orthogonal", "box_uniform", 2, 0.0, 0.0),
    (4, "shear", "box_spherical", 2, 0.03, 0.2),
]


@pytest.mark.parametrize("ranks,cell_name,kb_strategy,nband,entropy,sigma", CASES)
def test_mpi_box_energy_matches_threads(
    ranks: int, cell_name: str, kb_strategy: str, nband: int, entropy: float, sigma: float
) -> None:
    upf = read_upf(UPF_PATH)
    with _threads_session() as ref:
        _setup(ref, upf, cell_name=cell_name, nband=nband)
        _seed_wfc(ref)
        expected = _box_energy(ref, kb_strategy, entropy, sigma)
        canonical = calc_energy(ref, [EMBEDDED], KW, EWALD, strategy="canonical")
        components = _ref_components(ref, kb_strategy)
        assert set(canonical) == CANONICAL_KEYS
    with _mpi_session(ranks) as session:
        _setup(session, upf, cell_name=cell_name, nband=nband)
        _seed_wfc(session)
        actual = _box_energy(session, kb_strategy, entropy, sigma)
    tag = f"r{ranks}-{cell_name}-{kb_strategy}"
    worst = _assert_close(actual, expected, tag)
    _METRICS.setdefault("max_rel_diff", {})[tag] = worst
    vloc_ref = components["e_sr_box"] + components["e_lr"]
    assert abs(actual["vloc"] - vloc_ref) / max(1.0, abs(vloc_ref)) <= 1e-10
    assert abs(actual["nonlocal"] - components["e_kb_box"]) / max(
        1.0, abs(components["e_kb_box"])
    ) <= 1e-10
    free_expected = expected["energy"] - sigma * entropy
    assert abs(actual["free_energy"] - free_expected) <= 1e-10 * max(1.0, abs(free_expected))


@pytest.mark.parametrize("ranks", [2, 4])
def test_mpi_box_energy_zero_snapshot_and_rpc_frame_bytes(ranks: int, monkeypatch) -> None:
    upf = read_upf(UPF_PATH)

    def forbid(*_args, **_kwargs):
        raise AssertionError("box energy 禁止拉快照")

    with _mpi_session(ranks) as session:
        _setup(session, upf, nband=2)
        _seed_wfc(session)
        impl = session._impl
        for name in (
            "rho_g", "rho_grid", "wfc", "kinetic", "kb_p", "vloc_lr_g",
            "vh_g", "vxc_grid", "evals", "_read",
        ):
            monkeypatch.setattr(impl, name, forbid, raising=False)
        calls: list[tuple[int, int, int]] = []
        original_open = impl._open

        def recorded_open(op: int, payload: object = ()) -> tuple[int, list[object]]:
            status, reply = original_open(op, payload)
            calls.append((int(op), len(encode_payload(op, payload)), len(encode_reply(op, status, reply))))
            return status, reply

        monkeypatch.setattr(impl, "_open", recorded_open)
        result = _box_energy(session, "box_spherical", entropy=0.03, sigma=0.2)
        assert np.isfinite(result["energy"])
        energy_calls = [item for item in calls if item[0] == ops.OP_BOX_ENERGY]
        assert len(energy_calls) == 1
        assert set(item[0] for item in calls) <= {ops.OP_FETCH_METADATA, ops.OP_BOX_ENERGY}
        assert all(item[0] != ops.OP_FETCH_FIELD for item in calls)
        req_bytes = energy_calls[0][1]
        reply_bytes = energy_calls[0][2]
        upper = int(impl.nband) * 8 + 3 * 4096 * 8 + 1024
        assert req_bytes <= upper, f"请求帧 {req_bytes} B 超过上界 {upper} B"
        assert reply_bytes <= 128, f"回复帧 {reply_bytes} B 超过 128 B"
        _METRICS[f"frame_bytes_r{ranks}"] = {"request": req_bytes, "reply": reply_bytes}
        assert int(impl._rpc_meter["calls"]) >= len(calls)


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
def test_mpi_box_scf_converged_energy_matches_threads(case: str) -> None:
    upf = read_upf(UPF_PATH)
    with _threads_session() as ref:
        _setup(ref, upf, cell_name=case, nband=1)
        _run_scf(ref, upf)
        ref_energy = _box_energy(ref, "box_uniform")["energy"]
    with _mpi_session(2) as session:
        _setup(session, upf, cell_name=case, nband=1)
        iters, dr2, denergy, _e = _run_scf(session, upf)
        mpi_energy = _box_energy(session, "box_uniform")["energy"]
    assert dr2 < 1e-7 and denergy < 1e-7 and iters < 25
    assert np.isfinite(mpi_energy)
    diff = abs(mpi_energy - ref_energy)
    _METRICS[f"scf_energy_diff_{case}"] = diff
    assert diff <= 1e-9, f"盒 SCF 收敛态跨轨 energy 差 {diff:.3e} Ha"


def test_mpi_box_energy_guards_and_canonical_regression(monkeypatch) -> None:
    upf = read_upf(UPF_PATH)
    with _mpi_session(2) as session:
        _setup(session, upf, nband=2)
        _seed_wfc(session)
        impl = session._impl
        monkeypatch.setattr(impl, "use_nlcc", True, raising=False)
        with pytest.raises(NotImplementedError, match="use_nlcc"):
            _box_energy(session, "box_uniform")
        monkeypatch.undo()
        with pytest.raises(ValueError, match="bogus"):
            calc_energy(session, [EMBEDDED], KW, EWALD, strategy="bogus")
        with pytest.raises(ValueError, match="kb_strategy"):
            calc_energy(session, [EMBEDDED], KW, EWALD, strategy="box", kb_strategy="bogus")
        # nspin=2 正例（W6-1：MPI 轨 [ispin][ik] 嵌套 + 显式通道波函数/本征值 + (npt,2) 网格）
        npt = int(session.ngrid_x * session.ngrid_y * session.ngrid_z)
        rho_spin = np.full((npt, 2), 1.0 / float(session.volume))
        rho_xc, exc, vxc = calc_vh_vloc_vxc(
            session, rho_spin, [upf], np.zeros(1, dtype=np.int32), POSITIONS, spin_index=0
        )
        session.potential_grid()
        init_box_cache(session, [upf])
        init_vloc_lr_g(session, "mask")
        wave = np.array(session.wfc(0))
        spectrum = np.array(session.evals(0))
        spin_energy = calc_energy(
            session, [[np.array([2.0])], [np.array([2.0])]], KW, EWALD,
            strategy="box", nspin=2, rho_val_grid=rho_spin, rho_total_grid=rho_xc,
            exc_grid=exc, vxc_grid=vxc, number_of_bands=[[1], [1]],
            wfc_by_channel=[[wave[:1]], [wave[1:2]]],
            evals_by_channel=[[spectrum[:1]], [spectrum[1:2]]],
        )
        assert np.isfinite(spin_energy["energy"])
        with pytest.raises(ValueError, match="wfc_by_channel"):
            calc_energy(
                session, [[np.array([2.0])], [np.array([2.0])]], KW, EWALD,
                strategy="box", nspin=2, rho_val_grid=rho_spin, rho_total_grid=rho_xc,
                exc_grid=exc, vxc_grid=vxc,
            )
        with pytest.raises(ValueError, match="外部网格覆盖"):
            calc_energy(
                session, [EMBEDDED], KW, EWALD, strategy="box",
                rho_val_grid=np.zeros(int(session.ngrid_x * session.ngrid_y * session.ngrid_z)),
            )
        set_positions_charges(session, POSITIONS + np.array([[0.17, 0.0, 0.0]]), np.array([4.0]))
        with pytest.raises(RuntimeError, match="positions 指纹"):
            _box_energy(session, "box_uniform")
        set_positions_charges(session, POSITIONS, np.array([4.0]))
        init_box_cache(session, [upf])
        init_vloc_lr_g(session, "mask")
        assert np.isfinite(_box_energy(session, "box_uniform")["energy"])
        first = calc_energy(session, [EMBEDDED], KW, EWALD)
        second = calc_energy(session, [EMBEDDED], KW, EWALD, strategy="canonical")
        assert set(first) == CANONICAL_KEYS
        assert all(np.array_equal(first[key], second[key]) for key in CANONICAL_KEYS)
    with _mpi_session(2) as session:
        _setup(session, upf, nband=2, vloc_lr=False)
        with pytest.raises(RuntimeError, match="vloc_lr_g"):
            _box_energy(session, "box_uniform")
        assert np.isfinite(calc_energy(session, [EMBEDDED], KW, EWALD, strategy="canonical")["energy"])


def test_box_energy_optional_prefix_wfc_roundtrip() -> None:
    """``OP_BOX_ENERGY`` 尾部纯追加 ``(n_rows, prefix_wfc_rows)`` 的 nil / 非空往返。"""
    from adm import rpc  # noqa: PLC0415

    op = ops.OP_BOX_ENERGY
    assert op == 0x021C
    assert ops.REQUEST_SCHEMA[op] == (
        ops.U32, ops.U32, ops.ARRAY, ops.ARRAY, ops.ARRAY, ops.ARRAY, ops.U32,
        ops.OPTIONAL_ARRAY,
    )
    assert ops.REPLY_SCHEMA[op] == (ops.ARRAY,)
    for tail in (
        [0, None],
        [2, np.array([[1.0 + 2.0j, -0.5], [0.25, 0.5 - 1.0j]], dtype=np.complex128)],
    ):
        fields = [
            0,
            1,
            np.array([2.0, -0.5], dtype=np.float64),
            np.array([0, 2, 1], dtype=np.int64),
            np.array([0, 12], dtype=np.int64),
            np.array([4, 4], dtype=np.int64),
            *tail,
        ]
        payload = rpc.encode_payload(op, fields)
        decoded = rpc.decode_payload(op, payload)
        assert decoded[6] == tail[0]
        for index in (2, 3, 4, 5):
            np.testing.assert_array_equal(decoded[index], fields[index])
        if tail[1] is None:
            assert decoded[7] is None
        else:
            np.testing.assert_array_equal(decoded[7], tail[1])
        assert rpc.encode_payload(op, decoded) == payload


def test_zz_record_metrics() -> None:
    assert "max_rel_diff" in _METRICS and "frame_bytes_r2" in _METRICS
    assert "scf_energy_diff_orthogonal" in _METRICS
    print("W3C_METRICS " + json.dumps(_METRICS, ensure_ascii=False, sort_keys=True))
