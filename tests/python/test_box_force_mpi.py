"""ADR-0085 D4（W4-2）MPI 轨自洽盒力硬门（``OP_BOX_FORCES`` 0x021D）。

覆盖：跨轨一致性（threads / MPI r1 / r2 ≤1e-12）、盒 SCF 总能 FD 主门（MPI r1/r2）、
RPC 帧字节与零快照/零大场、同态逐位确定、守卫与服务端存活。
"""

from __future__ import annotations

import contextlib
import os
import shutil
import subprocess
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
pytest.importorskip("msgpack", reason="MPI 轨需要 msgpack codec")
try:
    import adm._core  # noqa: F401
except ImportError:  # pragma: no cover
    pytest.skip("需要 C++ 扩展 adm._core", allow_module_level=True)

from adm.rpc import ops  # noqa: E402
from adm.rpc.codec import encode_payload, encode_reply  # noqa: E402
from adm.session import Session, accumulate_rho, init_box_cache, set_positions_charges  # noqa: E402
from adm.session._staging import calc_vh_vloc_vxc  # noqa: E402
from box_force_state import (  # noqa: E402
    KWEIGHTS,
    OCC,
    ORDERS,
    POSITIONS,
    RC,
    SHEAR,
    SPECIES,
    alpha_of,
    angular,
    box_force,
    box_scf_energy,
    read_upf_si,
    run_scf,
    two_atom_setup,
)

UPF = read_upf_si()
SERVER_BIN = Path(
    os.environ.get("ADM_SERVER_BIN", str(REPO_ROOT / "build-server" / "server" / "adm_compute_server"))
)
SERIAL_BIN = Path(
    os.environ.get(
        "ADM_SERVER_BIN_SERIAL", str(REPO_ROOT / "build-server-off" / "server" / "adm_compute_server")
    )
)


def _server_problem(ranks: int) -> str | None:
    binary = SERVER_BIN if ranks > 1 else (SERIAL_BIN if SERIAL_BIN.exists() else SERVER_BIN)
    if not binary.exists():
        return f"缺 server 二进制 {binary}"
    listing = subprocess.run(["ldd", str(binary)], capture_output=True, text=True, check=False)
    if "not found" in listing.stdout:
        return "server 动态库不可解析（须运行在依赖环境）"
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


def _setup_mpi(session: Session, cell: np.ndarray | None = None) -> np.ndarray:
    rho0 = two_atom_setup(session, UPF, cell=cell)
    if callable(getattr(session, "init_box_rank_plan", None)):
        session.init_box_rank_plan()
    return rho0


def _seed_wave(session: Session) -> np.ndarray:
    width = int(session.wave_count(0))
    rng = np.random.default_rng(77)
    wave = rng.standard_normal((4, width)) + 1j * rng.standard_normal((4, width))
    wave /= np.linalg.norm(wave, axis=1, keepdims=True)
    session.push_wfc(0, np.ascontiguousarray(wave))
    return wave


def _threads_state(cell: np.ndarray | None = None) -> tuple[Session, np.ndarray, np.ndarray]:
    session = Session(backend="threads")
    rho0 = two_atom_setup(session, UPF, cell=cell)
    wave = _seed_wave(session)
    return session, rho0, wave


@pytest.mark.parametrize("ranks", [1, 2])
@pytest.mark.parametrize("cell_name", ["ortho", "shear"])
@pytest.mark.parametrize("kb_strategy", ["box_uniform", "box_spherical"])
def test_mpi_box_force_matches_threads_and_determinism(
    ranks: int, cell_name: str, kb_strategy: str
) -> None:
    """固定场跨轨力一致性（≤1e-12）、同态逐位确定、零盒缓存/vloc_lr 重建。"""
    cell = None if cell_name == "ortho" else SHEAR
    cpu, _rho0, wave = _threads_state(cell=cell)
    try:
        alpha = alpha_of(cpu)
        cpu_force = box_force(cpu, UPF, kb_strategy, alpha)
        bc0 = cpu.box_cache_descriptor()
        from adm.session._vloc_lr import vloc_lr_g_descriptor

        lr0 = vloc_lr_g_descriptor(cpu)
        cpu_force_2 = box_force(cpu, UPF, kb_strategy, alpha)
        assert np.array_equal(cpu_force, cpu_force_2)
        assert np.max(np.abs(cpu_force)) > 1e-6
        assert cpu.box_cache_descriptor()["table_build_count"] == bc0["table_build_count"]
        assert vloc_lr_g_descriptor(cpu)["build_count"] == lr0["build_count"]
    finally:
        cpu.clean()
    with _mpi_session(ranks) as session:
        _setup_mpi(session, cell=cell)
        _seed_wave(session)
        alpha_m = alpha_of(session)
        force_a = box_force(session, UPF, kb_strategy, alpha_m)
        force_b = box_force(session, UPF, kb_strategy, alpha_m)
        assert np.array_equal(force_a, force_b)
        diff = float(np.max(np.abs(force_a - cpu_force)))
        print(
            f"BOX_FORCE_MPI r{ranks} {cell_name} {kb_strategy} "
            f"abs_diff={diff:.3e} max|F|={float(np.max(np.abs(force_a))):.6f}"
        )
        assert diff <= 1e-12


@pytest.mark.parametrize("ranks", [1, 2])
@pytest.mark.parametrize("cell_name", ["ortho", "shear"])
@pytest.mark.parametrize("kb_strategy", ["box_uniform", "box_spherical"])
def test_mpi_box_scf_energy_fd(ranks: int, cell_name: str, kb_strategy: str) -> None:
    """硬门 3（MPI）：盒自身 SCF 收敛总能中心差分 vs 解析盒力（代表分量）。"""
    cell = None if cell_name == "ortho" else SHEAR
    with _mpi_session(ranks) as session:
        rho0 = _setup_mpi(session, cell=cell)
        _seed_wave(session)
        rho_new, dr2, denergy, _nit = run_scf(session, UPF, POSITIONS, rho0, kb_strategy)
        box_scf_energy(session, UPF, POSITIONS, rho_new, kb_strategy)
        force = box_force(session, UPF, kb_strategy, alpha_of(session))
        assert float(np.max(np.abs(force))) > 1e-3
        delta = 5e-4
        worst = 0.0
        floors = []
        for atom in range(2):
            comp = atom  # 原子 0 测 x、原子 1 测 y（各自至少 1 个非零分量）
            values = []
            for sign in (1.0, -1.0):
                moved = POSITIONS.copy()
                moved[atom, comp] += sign * delta
                rho_p, dr2p, dep, nitp = run_scf(session, UPF, moved, rho_new, kb_strategy)
                floors.append((dr2p, dep, nitp))
                values.append(box_scf_energy(session, UPF, moved, rho_p, kb_strategy))
            fd = -(values[0] - values[1]) / (2.0 * delta)
            worst = max(worst, float(abs(force[atom, comp] - fd)))
        print(
            f"BOX_FORCE_MPI_SCF_FD r{ranks} {cell_name} {kb_strategy} worst={worst:.3e} "
            f"dr2={dr2:.2e} dE={denergy:.2e} floor_dr2={max(x[0] for x in floors):.2e} "
            f"floor_dE={max(x[1] for x in floors):.2e} iter_max={max(x[2] for x in floors)}"
        )
        assert worst <= 1e-5


def test_mpi_box_force_rpc_frame_bytes_and_zero_snapshot(monkeypatch) -> None:
    """OP_BOX_FORCES 请求/回复一律小帧（力载荷精确 8·3·natom B），无快照/无大场字段。"""
    with _mpi_session(2) as session:
        _setup_mpi(session)
        _seed_wave(session)
        impl = session._impl
        alpha = alpha_of(session)

        def forbid(*_args, **_kwargs):
            raise AssertionError("box 力禁止拉快照")

        for name in (
            "rho_g", "rho_grid", "wfc", "kinetic", "kb_p", "vloc_lr_g",
            "vh_g", "vxc_grid", "evals", "_read",
        ):
            monkeypatch.setattr(impl, name, forbid, raising=False)
        calls: list[tuple[int, int, int]] = []
        original_open = impl._open

        def recorded_open(op: int, payload: object = ()) -> tuple[int, list[object]]:
            status, reply = original_open(op, payload)
            calls.append(
                (int(op), len(encode_payload(op, payload)), len(encode_reply(op, status, reply)))
            )
            return status, reply

        monkeypatch.setattr(impl, "_open", recorded_open)
        force = box_force(session, UPF, "box_spherical", alpha)
        force_calls = [item for item in calls if item[0] == ops.OP_BOX_FORCES]
        assert len(force_calls) == 1
        assert set(item[0] for item in calls) <= {ops.OP_FETCH_METADATA, ops.OP_BOX_FORCES}
        assert all(item[0] != ops.OP_FETCH_FIELD for item in calls)
        req_bytes, reply_bytes = force_calls[0][1], force_calls[0][2]
        assert len(force.tobytes()) == 8 * 3 * 2
        upper = 4 * 8 + 3 * 512 * 8 + 1024
        assert req_bytes <= upper, f"请求帧 {req_bytes} B 超过上界 {upper} B"
        assert reply_bytes <= 256, f"回复帧 {reply_bytes} B 超过 256 B"
        print(f"BOX_FORCE_RPC_FRAMES req={req_bytes} reply={reply_bytes} payload={8 * 3 * 2}")


def test_mpi_box_force_guards_and_server_survival(monkeypatch) -> None:
    """客户端守卫（ValueError/NotImplementedError/RuntimeError）后 server 存活且后续调用正常。"""
    with _mpi_session(2) as session:
        _setup_mpi(session)
        _seed_wave(session)
        alpha = alpha_of(session)
        arrays = (SPECIES, [angular(UPF)], np.array([0], dtype=np.uint8), [OCC], KWEIGHTS)
        with pytest.raises(ValueError, match="bogus"):
            session.forces(*arrays, alpha, strategy="bogus")
        with pytest.raises(ValueError, match="kb_strategy"):
            session.forces(*arrays, alpha, strategy="box", kb_strategy="bogus")
        bad_presence = (
            SPECIES, [angular(UPF)], np.array([1], dtype=np.uint8), [OCC], KWEIGHTS
        )
        with pytest.raises(NotImplementedError, match="NLCC|核芯"):
            session.forces(*bad_presence, alpha, strategy="box")
        session._impl.use_nlcc = True
        with pytest.raises(NotImplementedError, match="use_nlcc"):
            session.forces(*arrays, alpha, strategy="box")
        session._impl.use_nlcc = False
        state = session._vxc_state
        state["nspin"] = 2
        state["meta"] = {"nspin": 2, "generation": int(state["generation"]), "averaged": False}
        # nspin=2 正例（W6-1：平坦拼接占据 + 显式通道行块；盒力零读 vxc_grid ⇒ 不施均值势守卫）
        wave = np.array(session.wfc(0))
        occ_flat = np.array([1.0, 1.0, 0.8, 0.6])
        status2, spin_force = session.forces(
            SPECIES, [angular(UPF)], np.array([0], dtype=np.uint8), [occ_flat], KWEIGHTS, alpha,
            strategy="box", wfc_by_channel=[wave[:2], wave[2:4]],
        )
        assert status2.name == "OK"
        assert np.all(np.isfinite(spin_force)) and float(np.max(np.abs(spin_force))) > 1e-3
        status3, resident_force = session.forces(
            SPECIES, [angular(UPF)], np.array([0], dtype=np.uint8), [occ_flat], KWEIGHTS, alpha,
            strategy="box",
        )
        assert status3.name == "OK" and np.max(np.abs(spin_force - resident_force)) <= 1e-15
        assert np.array_equal(np.array(session.wfc(0)), wave)
        state["nspin"] = 1
        state["meta"] = None
        moved = POSITIONS + np.array([[0.05, 0.0, 0.0], [0.0, 0.0, 0.0]])
        set_positions_charges(session, moved, np.array([4.0, 4.0]))
        with pytest.raises(RuntimeError, match="positions 指纹"):
            session.forces(*arrays, alpha, strategy="box")
        restore = POSITIONS.copy()
        if not np.array_equal(np.asarray(session.positions()), restore):
            set_positions_charges(session, restore, np.array([4.0, 4.0]))
            init_box_cache(session, [UPF])
            from adm.session import init_vloc_lr_g

            init_vloc_lr_g(session, "mask")
        status, canonical = session.forces(*arrays, alpha)
        assert status.name == "OK" and np.all(np.isfinite(canonical))
        force = box_force(session, UPF, "box_uniform", alpha)
        assert np.all(np.isfinite(force))
