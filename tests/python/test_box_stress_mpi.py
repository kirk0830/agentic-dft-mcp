"""ADR-0085 D5（W5）MPI 轨自洽盒应力硬门（``OP_BOX_STRESS`` 0x021E）。

覆盖：RPC schema 往返、跨轨一致性（threads / MPI r1 / r2 ≤1e-12）、盒 SCF 总能 FD 主门
（MPI r1/r2 × 双档 × 正交/剪切）、RPC 帧字节（回复恰 18 float64）、守卫与服务端存活。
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
from adm.session import Session  # noqa: E402
from adm.scf.stress import STRAIN_COMPONENTS  # noqa: E402
from box_stress_state import (  # noqa: E402
    KWEIGHTS,
    OCC,
    POSITIONS,
    UPF,
    angular,
    box_declaration,
    box_energy_dict,
    box_stress,
    build_reference,
    cell_of,
    finish_session,
    prepare_session,
    run_scf,
    strain_geometry,
    voigt6,
)

SERVER_BIN = Path(
    os.environ.get("ADM_SERVER_BIN", str(REPO_ROOT / "build-server" / "server" / "adm_compute_server"))
)
SERIAL_BIN = Path(
    os.environ.get(
        "ADM_SERVER_BIN_SERIAL", str(REPO_ROOT / "build-server-off" / "server" / "adm_compute_server")
    )
)
COMPONENTS = ("xx", "yy", "zz", "yz", "xz", "xy")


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


def test_rpc_box_stress_schema_roundtrip() -> None:
    """``OP_BOX_STRESS`` 0x021E schema 与请求/回复往返编码（回复 18 float64）。"""
    op = ops.OP_BOX_STRESS
    assert op == 0x021E
    assert ops.REQUEST_SCHEMA[op] == (
        ops.U32, ops.U32, ops.ARRAY, ops.ARRAY, ops.ARRAY, ops.ARRAY, ops.U32,
        ops.OPTIONAL_ARRAY,
    )
    assert ops.REPLY_SCHEMA[op] == (ops.ARRAY,)
    for tail in (
        [0, None],
        [1, np.array([[1.0 + 2.0j, -0.5 + 0.25j]], dtype=np.complex128)],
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
        payload = ops_encode(op, fields)
        decoded = ops_decode(op, payload)
        assert decoded[0] == 0 and decoded[1] == 1 and decoded[6] == tail[0]
        for index in (2, 3, 4, 5):
            np.testing.assert_array_equal(decoded[index], fields[index])
        if tail[1] is None:
            assert decoded[7] is None
        else:
            np.testing.assert_array_equal(decoded[7], tail[1])
        assert ops_encode(op, decoded) == payload
    reply = [np.arange(18, dtype=np.float64) * 0.125]
    reply_payload = encode_reply(op, 0, reply, "")
    status, reply_fields, message = ops_decode_reply(op, reply_payload)
    assert status == 0 and message == ""
    np.testing.assert_array_equal(reply_fields[0], reply[0])
    assert encode_reply(op, status, reply_fields, message) == reply_payload


def ops_encode(op: int, fields: list) -> bytes:
    from adm import rpc

    return rpc.encode_payload(op, fields)


def ops_decode(op: int, payload: bytes) -> list:
    from adm import rpc

    return rpc.decode_payload(op, payload)


def ops_decode_reply(op: int, payload: bytes):
    from adm import rpc

    return rpc.decode_reply(op, payload)


@pytest.mark.parametrize("ranks", [1, 2])
@pytest.mark.parametrize("cell_name", ["ortho", "shear"])
@pytest.mark.parametrize("kb_strategy", ["box_uniform", "box_spherical"])
def test_mpi_box_stress_matches_threads_and_determinism(
    ranks: int, cell_name: str, kb_strategy: str
) -> None:
    """固定场跨轨解析盒应力互差（≤1e-12）与同态逐位确定。"""
    cell0 = cell_of(cell_name)
    with_ref = Session(backend="threads")
    try:
        reference = prepare_session(UPF, cell0, POSITIONS, session=with_ref)
        npt = int(reference.ngrid_x * reference.ngrid_y * reference.ngrid_z)
        rho0 = np.full(npt, 8.0 / float(reference.volume), dtype=np.float64)
        finish_session(reference, UPF, POSITIONS, rho0)
        expected = box_stress(reference, UPF, kb_strategy, rho0)
    finally:
        with_ref.close()
    with _mpi_session(ranks) as session:
        prepare_session(UPF, cell0, POSITIONS, session=session)
        actual_first = box_stress(session, UPF, kb_strategy, rho0)
        actual = box_stress(session, UPF, kb_strategy, rho0)
    assert np.array_equal(actual, actual_first)
    worst = float(np.max(np.abs(actual - expected)))
    print(
        f"BOX_STRESS_CROSSTRACK r{ranks} {cell_name} {kb_strategy} worst={worst:.3e} "
        f"max|sigma|={float(np.max(np.abs(expected))):.4e}"
    )
    assert worst <= 1e-12, worst


MPI_FD_CASES = [
    (1, "ortho", "box_uniform"),
    (1, "shear", "box_spherical"),
    (2, "ortho", "box_spherical"),
    (2, "shear", "box_uniform"),
]


@pytest.mark.parametrize("ranks,cell_name,kb_strategy", MPI_FD_CASES)
def test_mpi_box_scf_energy_fd(ranks: int, cell_name: str, kb_strategy: str) -> None:
    """硬门 2（MPI r1/r2）：解析盒应力 vs 盒自身 SCF 收敛总能中心差分（全 6 Voigt 分量）。"""
    cell0 = cell_of(cell_name)
    with _mpi_session(ranks) as session:
        prepare_session(UPF, cell0, POSITIONS, session=session)
        npt = int(session.ngrid_x * session.ngrid_y * session.ngrid_z)
        rho0 = np.full(npt, 8.0 / float(session.volume), dtype=np.float64)
        finish_session(session, UPF, POSITIONS, rho0)
        rho_new, dr2, denergy, nit = run_scf(session, UPF, POSITIONS, rho0, kb_strategy)
        stress = box_stress(session, UPF, kb_strategy, rho_new)
        declaration = box_declaration(session)
        step = 2e-4
        fd = np.zeros((3, 3))
        floors = []
        for component in COMPONENTS:
            values = []
            for sign in (1.0, -1.0):
                cell, positions = strain_geometry(cell0, POSITIONS, component, sign * step)
                leg_session = Session(backend="mpi", n_ranks=ranks, server_binary=str(
                    SERVER_BIN if ranks > 1 or not SERIAL_BIN.exists() else SERIAL_BIN
                ))
                try:
                    prepare_session(
                        UPF, cell, positions, declaration=declaration, session=leg_session
                    )
                    rho_p, dr2p, dep, nitp = run_scf(
                        leg_session, UPF, positions, rho_new, kb_strategy
                    )
                    floors.append((dr2p, dep, nitp))
                    energy = box_energy_dict(leg_session, UPF, positions, rho_p, kb_strategy)
                    values.append(float(energy["energy"]))
                finally:
                    leg_impl = leg_session._impl
                    try:
                        if not leg_impl.closed:
                            leg_impl.clean()
                    finally:
                        close = getattr(leg_impl, "close", None)
                        if close is not None:
                            close()
            index = COMPONENTS.index(component)
            row, column = STRAIN_COMPONENTS[index]
            value = (values[0] - values[1]) / (2.0 * step) / float(session.volume)
            fd[row, column] = fd[column, row] = value
        worst = float(np.max(np.abs(voigt6(stress) - voigt6(fd))))
        print(
            f"BOX_STRESS_MPI_SCF_FD r{ranks} {cell_name} {kb_strategy} worst={worst:.3e} "
            f"max|sigma|={float(np.max(np.abs(voigt6(fd)))):.5e} step={step:.1e} "
            f"dr2={dr2:.2e} dE={denergy:.2e} iters={nit} "
            f"floor_dr2={max(x[0] for x in floors):.2e} floor_dE={max(x[1] for x in floors):.2e}"
        )
        assert worst <= 1e-6, worst


def test_mpi_box_stress_rpc_frame_bytes_and_zero_snapshot(monkeypatch) -> None:
    """``OP_BOX_STRESS`` 请求/回复一律小帧（回复载荷恰 18·8 B），无大场/快照拉取。"""
    cell0 = cell_of("ortho")
    with _mpi_session(2) as session:
        prepare_session(UPF, cell0, POSITIONS, session=session)
        npt = int(session.ngrid_x * session.ngrid_y * session.ngrid_z)
        rho0 = np.full(npt, 8.0 / float(session.volume), dtype=np.float64)
        finish_session(session, UPF, POSITIONS, rho0)
        impl = session._impl
        # 几何/电荷由测试自身在安装禁拉快照守卫**之前**取出（`positions()`/`charges()` 走 `_read`）；
        # 守卫只约束随后盒应力调用链上的场/快照读取。
        positions = np.asarray(session.positions(), dtype=np.float64).reshape(-1, 3)
        cell = np.asarray(session.lattice(), dtype=np.float64).reshape(3, 3)
        charges = np.asarray(session.charges(), dtype=np.float64).ravel()
        from adm.scf.stress_analytic import ewald_reference
        from adm.session import (
            allocate_stress,
            calc_stress as calc_stress_mod,
            init_stress_staging,
        )

        ewald = ewald_reference(
            cell, positions, charges, float(session.forces_cutoff_rho_hartree),
            float(session.volume),
        )

        def forbid(*_args, **_kwargs):
            raise AssertionError("box 应力禁止拉快照")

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
        allocate_stress(session, float(ewald["alpha"]))
        init_stress_staging(session, UPF, positions, charges, ewald)
        energies = {"hartree": 0.0, "xc": 0.0, "vloc": 0.0}
        calls.clear()
        result = calc_stress_mod(
            session, [OCC], KWEIGHTS, energies, [angular(UPF)], ewald=ewald,
            strategy="box", kb_strategy="box_uniform",
        )
        stress_calls = [item for item in calls if item[0] == ops.OP_BOX_STRESS]
        assert len(stress_calls) == 1
        allowed = {
            ops.OP_FETCH_METADATA,
            ops.OP_BOX_STRESS,
            ops.OP_STRESS_KINETIC,
            ops.OP_STRESS_HARTREE,
            ops.OP_STRESS_XC,
            ops.OP_STRESS_EWALD,
        }
        assert set(item[0] for item in calls) <= allowed
        assert all(item[0] != ops.OP_FETCH_FIELD for item in calls)
        request_bytes, reply_bytes = stress_calls[0][1], stress_calls[0][2]
        assert np.asarray(result).shape == (3, 3)
        assert reply_bytes <= 256, f"回复帧 {reply_bytes} B 超过 256 B（须只回 18 个 float64）"
        print(f"BOX_STRESS_RPC_FRAMES req={request_bytes} reply={reply_bytes} payload={18 * 8}")


def test_mpi_box_stress_guards_and_server_survival(monkeypatch) -> None:
    """客户端守卫（ValueError/NotImplementedError/RuntimeError）后 server 存活且后续调用正常。"""
    cell0 = cell_of("ortho")
    with _mpi_session(2) as session:
        prepare_session(UPF, cell0, POSITIONS, session=session)
        npt = int(session.ngrid_x * session.ngrid_y * session.ngrid_z)
        rho0 = np.full(npt, 8.0 / float(session.volume), dtype=np.float64)
        finish_session(session, UPF, POSITIONS, rho0)
        energies = {"hartree": 0.0, "xc": 0.0, "vloc": 0.0}
        positions = np.asarray(session.positions(), dtype=np.float64).reshape(-1, 3)
        cell = np.asarray(session.lattice(), dtype=np.float64).reshape(3, 3)
        charges = np.asarray(session.charges(), dtype=np.float64).ravel()
        from adm.scf.stress_analytic import ewald_reference
        from adm.session import calc_stress as calc_stress_mod

        ewald = ewald_reference(
            cell, positions, charges, float(session.forces_cutoff_rho_hartree),
            float(session.volume),
        )
        with pytest.raises(ValueError, match="bogus"):
            calc_stress_mod(
                session, [OCC], KWEIGHTS, energies, [angular(UPF)], ewald=ewald,
                strategy="bogus",
            )
        with pytest.raises(ValueError, match="kb_strategy"):
            calc_stress_mod(
                session, [OCC], KWEIGHTS, energies, [angular(UPF)], ewald=ewald,
                strategy="box", kb_strategy="bogus",
            )
        with pytest.raises(NotImplementedError, match="NLCC|核芯"):
            calc_stress_mod(
                session, [OCC], KWEIGHTS, energies, [angular(UPF)], ewald=ewald,
                strategy="box", use_nlcc=True,
            )
        result = box_stress(session, UPF, "box_uniform", rho0)
        assert np.all(np.isfinite(result))
        state = session._vxc_state
        state["nspin"] = 2
        try:
            # nspin=2 缺 stress_state → 明确 ValueError
            with pytest.raises(ValueError, match="stress_state"):
                calc_stress_mod(
                    session, [OCC], KWEIGHTS, energies, [angular(UPF)], ewald=ewald,
                    strategy="box",
                )
            # nspin=2 正例（W6-1：嵌套占据 + 合法 stress_state；server 驻留 wfc 先拼接入槽）
            from adm.session import init_box_cache, init_vloc_lr_g  # noqa: PLC0415
            from adm.session._staging import calc_vh_vloc_vxc  # noqa: PLC0415
            from box_force_state import SPECIES  # noqa: PLC0415

            npt = int(session.ngrid_x * session.ngrid_y * session.ngrid_z)
            rho_spin = np.stack([0.5 * rho0, 0.5 * rho0], axis=-1)
            _rho_xc, _exc, vxc_spin = calc_vh_vloc_vxc(
                session, rho_spin, [UPF], SPECIES, POSITIONS, spin_index=0
            )
            session.potential_grid()
            init_box_cache(session, [UPF])
            init_vloc_lr_g(session, "mask")
            wave = np.array(session.wfc(0))
            stress_state = {
                "nspin": 2,
                "xc": "lda_pz",
                "rho_spin_grid": rho_spin,
                "vxc_spin": vxc_spin,
                "wfc": [[wave[:2]], [wave[2:4]]],
            }
            occ_nested = [[np.array([2.0, 2.0])], [np.array([2.0, 2.0])]]
            spin_stress = calc_stress_mod(
                session, occ_nested, KWEIGHTS, energies, [angular(UPF)], ewald=ewald,
                stress_state=stress_state, strategy="box",
            )
            assert np.all(np.isfinite(spin_stress))
            assert float(np.max(np.abs(spin_stress))) > 1e-8
        finally:
            state["nspin"] = 1
            state["meta"] = None
        canonical = calc_stress_mod(
            session, [OCC], KWEIGHTS, energies, [angular(UPF)], ewald=ewald
        )
        assert np.all(np.isfinite(canonical))
