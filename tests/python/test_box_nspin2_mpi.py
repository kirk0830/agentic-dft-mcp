"""ADR-0085 增补 A5 / A5.1（W6-1）：``nspin=2`` 盒策略 E/F/S MPI 轨基本门。

覆盖：固定场跨轨一致（threads vs MPI r1/r2 × 双档 ``kb_strategy``，能量/力/应力 ≤1e-12）、
MPI 轨按通道盒 SCF 收敛与跨轨能量一致、RPC 小载荷（回复只回小标量/小数组）+ 零大场快照
（客户端不读写驻留 ``wfc``，显式拼接带随请求下推，server 本地 RAII 恢复）、server 驻留
``wfc`` 逐位不变、守卫后 server 存活。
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
from adm.scf.stress_analytic import ewald_reference  # noqa: E402
from adm.session import Session, calc_energy, calc_stress  # noqa: E402
from box_force_state import (  # noqa: E402
    CHARGES,
    KWEIGHTS,
    POSITIONS,
    SPECIES,
    alpha_of,
    angular,
)
from box_spin_state import (  # noqa: E402
    OCC_FLAT,
    OCC_NESTED,
    channel_rows_for_force,
    expand_for_outputs,
    initial_density,
    spin_box_stress,
    spin_energy,
    spin_force,
    spin_run_scf,
    spin_session,
    spin_stress_state,
    sync_spin_fields,
)
from box_force_state import read_upf_si  # noqa: E402

UPF = read_upf_si()
SERVER_BIN = Path(
    os.environ.get("ADM_SERVER_BIN", str(REPO_ROOT / "build-server" / "server" / "adm_compute_server"))
)
SERIAL_BIN = Path(
    os.environ.get(
        "ADM_SERVER_BIN_SERIAL", str(REPO_ROOT / "build-server-off" / "server" / "adm_compute_server")
    )
)
STRATEGIES = ("box_uniform", "box_spherical")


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


@contextlib.contextmanager
def _threads_session() -> Iterator[Session]:
    session = Session(backend="threads")
    try:
        yield session
    finally:
        session.close()


def _threads_reference(kb_strategy: str) -> dict:
    """threads 轨按通道盒 SCF 收敛态 + 同一状态上的 E/F/S（跨轨对拍基准）。"""
    session = spin_session(UPF)
    try:
        state = spin_run_scf(
            session, UPF, POSITIONS, initial_density(session), kb_strategy
        )
        _rho_xc, _exc, vxc = expand_for_outputs(session, UPF, POSITIONS, state["rho"])
        channels = channel_rows_for_force(state["wfc"])
        energy = spin_energy(
            session, UPF, POSITIONS, state["rho"], state["evals"], state["wfc"], kb_strategy
        )
        force = spin_force(
            session, UPF, kb_strategy, alpha_of(session), wfc_by_channel=channels
        )
        stress_state = spin_stress_state(state["rho"], vxc, state["wfc"])
        stress = spin_box_stress(session, UPF, kb_strategy, state["energy"], stress_state)
        return {
            "state": state,
            "energy": energy,
            "force": force,
            "stress": stress,
            "vxc": vxc,
        }
    finally:
        session.clean()


def _fixed_state_e_f_s(session: Session, kb_strategy: str, state: dict, vxc: np.ndarray):
    """在同一固定 ``(rho, wfc, evals)`` 上算一次 ``nspin=2`` 盒 E/F/S（不改驻留 wfc）。"""
    expand_for_outputs(session, UPF, POSITIONS, state["rho"])
    wave_before = np.array(session.wfc(0), copy=True)
    impl = session._impl
    server_wave_before = np.array(
        impl._read("wfc", 0, rows=int(impl.nband), remember=False), copy=True  # type: ignore[attr-defined]
    )
    channels = channel_rows_for_force(state["wfc"])
    energy = spin_energy(
        session, UPF, POSITIONS, state["rho"], state["evals"], state["wfc"], kb_strategy
    )
    force = spin_force(
        session, UPF, kb_strategy, alpha_of(session), wfc_by_channel=channels
    )
    stress_state = spin_stress_state(state["rho"], vxc, state["wfc"])
    stress = spin_box_stress(session, UPF, kb_strategy, state["energy"], stress_state)
    assert np.array_equal(np.array(session.wfc(0)), wave_before)
    server_wave_after = np.array(
        impl._read("wfc", 0, rows=int(impl.nband), remember=False), copy=True  # type: ignore[attr-defined]
    )
    assert np.array_equal(server_wave_after, server_wave_before), "server 驻留 wfc 被 nspin=2 盒 E/F/S 污染"
    return energy, force, stress


@pytest.mark.parametrize("ranks", [1, 2])
@pytest.mark.parametrize("kb_strategy", STRATEGIES)
def test_mpi_box_nspin2_fixed_state_matches_threads(ranks: int, kb_strategy: str) -> None:
    """固定场（同 rho/wfc/evals）``nspin=2`` 盒能量/力/应力 threads vs MPI ≤1e-12。"""
    ref = _threads_reference(kb_strategy)
    state = ref["state"]
    with _mpi_session(ranks) as session:
        spin_session(UPF, session=session, backend="mpi")
        sync_spin_fields(session, UPF, POSITIONS, state["rho"])
        energy, force, stress = _fixed_state_e_f_s(session, kb_strategy, state, ref["vxc"])
    worst_e = max(abs(energy[key] - ref["energy"][key]) for key in ref["energy"])
    worst_f = float(np.max(np.abs(force - ref["force"])))
    worst_s = float(np.max(np.abs(stress - ref["stress"])))
    print(
        f"BOX_SPIN_MPI r{ranks} {kb_strategy} dE={worst_e:.3e} dF={worst_f:.3e} "
        f"dS={worst_s:.3e} max|F|={float(np.max(np.abs(force))):.6f} "
        f"max|S|={float(np.max(np.abs(stress))):.5e}"
    )
    assert worst_e <= 1e-12
    assert worst_f <= 1e-12
    assert worst_s <= 1e-12
    assert float(np.max(np.abs(force))) > 1e-3
    assert float(np.max(np.abs(stress))) > 1e-6


@pytest.mark.parametrize("ranks", [1, 2])
@pytest.mark.parametrize("kb_strategy", STRATEGIES)
def test_mpi_box_nspin2_scf_converges(ranks: int, kb_strategy: str) -> None:
    """MPI 轨按通道盒 SCF 收敛（dr2 门）+ 与 threads 收敛态能量一致（≤1e-9）。"""
    ref = _threads_reference(kb_strategy)
    with _mpi_session(ranks) as session:
        spin_session(UPF, session=session, backend="mpi")
        state = spin_run_scf(
            session, UPF, POSITIONS, initial_density(session), kb_strategy,
            with_energy=False,
        )
        expand_for_outputs(session, UPF, POSITIONS, state["rho"])
        state["energy"] = spin_energy(
            session, UPF, POSITIONS, state["rho"], state["evals"], state["wfc"], kb_strategy
        )
    diff = abs(float(state["energy"]["energy"]) - float(ref["energy"]["energy"]))
    print(
        f"BOX_SPIN_MPI_SCF r{ranks} {kb_strategy} dr2={state['dr2']:.2e} "
        f"dE={state['denergy']:.2e} iters={state['iters']} "
        f"E_diff={diff:.3e} E={state['energy']['energy']:.8f}"
    )
    assert state["dr2"] < 1e-11
    assert state["iters"] < 80
    assert np.isfinite(state["energy"]["energy"])
    assert diff <= 1e-9


@pytest.mark.parametrize("kb_strategy", STRATEGIES)
def test_mpi_box_nspin2_rpc_small_and_no_big_snapshot(kb_strategy: str, monkeypatch) -> None:
    """RPC 帧：``OP_BOX_*`` 回复只回小标量/小数组；零 ``_read('wfc')``、零 ``push_wfc``，
    显式拼接带随请求尾部下推，除 ``temp_wfc_rows`` 外请求字段仍是小表。"""
    from adm.scf.ewald import calc_ewald_energy  # noqa: PLC0415
    from adm.session import calc_energy as calc_energy_mod  # noqa: PLC0415
    from adm.session import calc_stress as calc_stress_mod  # noqa: PLC0415
    from box_spin_state import spin_stress_inputs  # noqa: PLC0415

    ref = _threads_reference(kb_strategy)
    state = ref["state"]
    with _mpi_session(2) as session:
        spin_session(UPF, session=session, backend="mpi")
        rho_xc, exc, vxc = expand_for_outputs(session, UPF, POSITIONS, state["rho"])
        energies, ewald = spin_stress_inputs(session, UPF, state["energy"])
        alpha = alpha_of(session)
        cell = np.asarray(session.lattice(), dtype=np.float64).reshape(3, 3)
        ewald_energy = float(
            calc_ewald_energy(cell, POSITIONS, CHARGES, float(session.forces_cutoff_rho_hartree))
        )
        channels = channel_rows_for_force(state["wfc"])
        stress_state = spin_stress_state(state["rho"], vxc, state["wfc"])
        impl = session._impl
        calls: list[tuple[int, int, int, object]] = []
        reads: list[str] = []
        writes: list[str] = []
        original_open = impl._open
        original_read = impl._read
        original_write = impl._write

        def recorded_open(op: int, payload: object = ()) -> tuple[int, list[object]]:
            status, reply = original_open(op, payload)
            calls.append(
                (int(op), len(encode_payload(op, payload)), len(encode_reply(op, status, reply)),
                 payload)
            )
            return status, reply

        def recorded_read(name: str, index=None, **kwargs):
            reads.append(str(name))
            return original_read(name, index, **kwargs)

        def recorded_write(name: str, index, values, **kwargs):
            writes.append(str(name))
            return original_write(name, index, values, **kwargs)

        monkeypatch.setattr(impl, "_open", recorded_open)
        monkeypatch.setattr(impl, "_read", recorded_read)
        monkeypatch.setattr(impl, "_write", recorded_write)
        energy = calc_energy_mod(
            session, OCC_NESTED, KWEIGHTS, ewald_energy, nspin=2, strategy="box",
            kb_strategy=kb_strategy, rho_val_grid=state["rho"], rho_total_grid=rho_xc,
            exc_grid=exc, vxc_grid=vxc, wfc_by_channel=state["wfc"],
            evals_by_channel=state["evals"],
        )
        status, force = session.forces(
            SPECIES, [angular(UPF)], np.array([0], dtype=np.uint8), [OCC_FLAT], KWEIGHTS,
            alpha, strategy="box", kb_strategy=kb_strategy, wfc_by_channel=channels,
        )
        assert status.name == "OK"
        stress = calc_stress_mod(
            session, OCC_NESTED, KWEIGHTS, energies, [angular(UPF)], ewald=ewald,
            stress_state=stress_state, strategy="box", kb_strategy=kb_strategy,
        )
    assert np.isfinite(energy["energy"])
    assert np.all(np.isfinite(force)) and np.all(np.isfinite(stress))
    box_ops = [
        item for item in calls
        if item[0] in (ops.OP_BOX_ENERGY, ops.OP_BOX_FORCES, ops.OP_BOX_STRESS)
    ]
    assert len(box_ops) == 3
    for op, request, reply, payload in box_ops:
        limit = 128 if op == ops.OP_BOX_ENERGY else 256
        assert reply <= limit, f"op=0x{op:04x} 回复帧 {reply} B 超过 {limit} B"
        assert len(payload) == len(ops.REQUEST_SCHEMA[op])
        assert int(payload[-2]) > 0 and payload[-1] is not None
        rows_bytes = int(np.asarray(payload[-1], dtype=np.complex128).nbytes)
        small_bytes = sum(
            int(np.asarray(field).nbytes)
            for field in payload[:-1]
            if isinstance(field, np.ndarray)
        )
        assert small_bytes <= 512, f"op=0x{op:04x} 非显式数组字段 {small_bytes} B 超过小表 512 B"
        assert request - rows_bytes <= small_bytes + 128, (
            f"op=0x{op:04x} 除显式 temp_wfc_rows 外请求 {request - rows_bytes} B "
            f"超过小字段上界 {small_bytes + 128} B"
        )
        print(f"BOX_SPIN_MPI_FRAMES op=0x{op:04x} req={request} reply={reply}")
    assert "wfc" not in reads, "nspin=2 盒 E/F/S 不得下载驻留 wfc"
    assert set(reads) <= {"kinetic", "g_shifted"}, f"MPI 客户端拉了不必要快照：{sorted(set(reads))}"
    assert not writes, f"MPI 客户端不得写驻留槽：{sorted(set(writes))}"


def test_mpi_box_nspin2_guards_and_server_survival() -> None:
    """客户端守卫（ValueError / NotImplementedError）后 server 存活且后续正常算。"""
    with _mpi_session(2) as session:
        spin_session(UPF, session=session, backend="mpi")
        state = spin_run_scf(
            session, UPF, POSITIONS, initial_density(session), "box_uniform",
            with_energy=False,
        )
        _rho_xc, _exc, vxc = expand_for_outputs(session, UPF, POSITIONS, state["rho"])
        alpha = alpha_of(session)
        channels = channel_rows_for_force(state["wfc"])
        with pytest.raises(ValueError, match="occupations_by_k"):
            session.forces(
                SPECIES, [angular(UPF)], np.array([0], dtype=np.uint8), [OCC_NESTED], KWEIGHTS,
                alpha, strategy="box",
            )
        with pytest.raises(NotImplementedError, match="NLCC|核芯"):
            session.forces(
                SPECIES, [angular(UPF)], np.array([1], dtype=np.uint8), [OCC_FLAT], KWEIGHTS,
                alpha, strategy="box", wfc_by_channel=channels,
            )
        with pytest.raises(ValueError, match="wfc_by_channel"):
            calc_energy(
                session, OCC_NESTED, KWEIGHTS, -2.8, nspin=2, strategy="box",
                rho_val_grid=state["rho"], exc_grid=_exc, vxc_grid=vxc,
            )
        cell = np.asarray(session.lattice(), dtype=np.float64).reshape(3, 3)
        ewald = ewald_reference(
            cell, POSITIONS, CHARGES, float(session.forces_cutoff_rho_hartree),
            float(session.volume),
        )
        with pytest.raises(ValueError, match="stress_state"):
            calc_stress(
                session, OCC_NESTED, KWEIGHTS,
                {"hartree": 0.0, "xc": 0.0, "vloc": 0.0}, [angular(UPF)], ewald=ewald,
                strategy="box",
            )
        force = spin_force(
            session, UPF, "box_uniform", alpha, wfc_by_channel=channels
        )
        assert float(np.max(np.abs(force))) > 1e-3
        assert np.all(np.isfinite(force))
