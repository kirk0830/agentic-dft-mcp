"""wave-21/E4：小盒策略（``vloc_sr``/``vloc_lr`` + ``box_spherical`` 下载）在真 MPI 轨（P=1/2/4）。

覆盖（真 server 子进程；缺 msgpack / server 二进制 / mpirun 时显式 skip）：

1. ``allocate_boxes``（含球格点阶数）经 ``OP_PREPARE_BOXES`` + 四张 ``FIELD_BOX_*`` 与
   ``OP_PREPARE_BOX_SPHERICAL`` 一次性下推；客户端读回球格点两表与**独立串行参考**
   （W3 ``build_spherical_grid``）逐位一致。
2. 表达式 act：``vloc_sr`` + ``vloc_lr``（非默认表达式 ⇒ 客户端 ``compose_hpsi`` 参考组合）
   在 P=1/2/4 下与**同一份驻留值的 numpy 参考**一致（≤1e-8）。
3. 禁重下推/禁每 act 重建计量：多次 act 后 ``prepare_boxes`` 恒 1、``prepare_box_spherical`` 恒 1、
   ``push_field`` 不变（act 期不重推几何）；两次 act 的 ``fetch_field`` 增量恒定（无线性增长的
   重取）。**诚实披露**：本卡没有 server 侧小盒消费核（C++ RPC op），非默认表达式 act 的操作数
   含驻留盒几何四表 ⇒ MPI 轨 act 期仍有 ``FETCH_FIELD``（与其它非默认表达式 act 同架构），
   "零 act 期 fetch" 未达（见回传报告）。

本模块 spawn 子进程（mpirun/server），已列在 ``tools/run_python_tests.sh`` 串行分组。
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
pytest.importorskip("msgpack", reason="MPI 骨架需要 msgpack codec（abk-py/mpi 轨）")
try:
    import adm._core  # noqa: F401
except ImportError:  # pragma: no cover - 纯 Python 环境路径
    pytest.skip("需要 C++ 扩展 adm._core", allow_module_level=True)

from adm.scf import enumerate_planewaves  # noqa: E402
from adm.scf.hamiltonian import hpsi_potential  # noqa: E402
from adm.scf.quadrature import build_spherical_grid  # noqa: E402
from adm.session import Session, set_positions_charges  # noqa: E402
from adm.session._layout import density_g_rows, scatter_rows  # noqa: E402

LATTICE = 8.0
CUTOFF = 1.0
RC = 2.5
SPHERICAL_RADIAL = 12
SPHERICAL_ANGULAR = 17
POSITIONS = np.array([[3.5, 3.9, 4.0], [4.6, 4.4, 4.5]])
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
        return "server 动态库不可解析（须运行在依赖环境/runner 下）"
    if ranks > 1 and shutil.which("mpirun") is None:
        return "ranks>1 需要 PATH 上的 mpirun"
    return None


def _server_binary(ranks: int) -> str:
    if ranks > 1 or not SERIAL_BIN.exists():
        return str(SERVER_BIN)
    return str(SERIAL_BIN)


@contextlib.contextmanager
def _mpi_session(ranks: int) -> Iterator[Session]:
    problem = _server_problem(ranks)
    if problem is not None:
        pytest.skip(problem)
    session = Session(backend="mpi", n_ranks=ranks, server_binary=_server_binary(ranks))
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


def _prepare(session: Session) -> None:
    session.setup((np.eye(3) * LATTICE).ravel(), CUTOFF, np.zeros((1, 3)))
    session.allocate_eigensolve(2, 2)
    session.allocate_kb(np.array([0], dtype=np.int32), 2)
    session.allocate_potential()
    session.allocate_forces(
        2,
        [np.array([0], dtype=np.int32)],
        [4],
        np.array([0], dtype=np.uint8),
        np.array([0, 0], dtype=np.int32),
        4.0,
    )
    set_positions_charges(session, POSITIONS.copy(), np.array([4.0, 4.0]))
    session.allocate_boxes(
        np.array([RC]),
        eta=15.0,
        spherical_radial_order=SPHERICAL_RADIAL,
        spherical_angular_order=SPHERICAL_ANGULAR,
    )


def _vloc_payload(npt: int) -> np.ndarray:
    generator = np.random.default_rng(20261219)
    return generator.normal(size=npt) + 1j * generator.normal(size=npt)


def _psi(rows: np.ndarray) -> np.ndarray:
    generator = np.random.default_rng(7)
    values = generator.normal(size=(2, rows.size)) + 1j * generator.normal(size=(2, rows.size))
    return values / np.linalg.norm(values, axis=1, keepdims=True)


def _rpc_counts(session: Session) -> dict[str, int]:
    return {str(item["op"]): int(item["calls"]) for item in session._impl.rpc_view()["by_op"]}


def _act(session: Session, psi: np.ndarray) -> np.ndarray:
    out = np.zeros_like(psi)
    session.hpsi(0, psi, out)
    return out


@pytest.mark.parametrize("ranks", [1, 2, 4])
def test_mpi_box_strategies_act_matches_numpy_reference(ranks: int) -> None:
    """P=1/2/4：sphere 两表逐位对串行参考；``vloc_sr+vloc_lr`` act 与 numpy 参考一致；零重下推。"""
    basis = enumerate_planewaves(np.eye(3) * LATTICE, CUTOFF)
    shape = tuple(int(value) for value in basis["grid_shape"])
    npt = int(np.prod(shape))
    expected_points, expected_weights = build_spherical_grid(
        SPHERICAL_RADIAL, SPHERICAL_ANGULAR, RC
    )
    with _mpi_session(ranks) as session:
        _prepare(session)
        rows = np.asarray(session.map_wave(0).g_index_glb, dtype=np.int64).reshape(-1)
        payload = _vloc_payload(npt)
        session.push_vloc_g(payload)
        assert session.box_spherical_points().tobytes() == expected_points.tobytes()
        assert session.box_spherical_weights().tobytes() == expected_weights.tobytes()
        vloc_full = scatter_rows(np.asarray(session.vloc_g()), density_g_rows(session), npt)
        psi = _psi(rows)
        reference = hpsi_potential(psi, vloc_full, rows, shape)
        session.edit_operator_expression("add", name="vloc_sr", kind="vloc_sr")
        session.edit_operator_expression("add", name="vloc_lr", kind="vloc_lr")
        for name in ("kb", "vxc", "vh", "vloc", "kinetic"):
            session.edit_operator_expression("remove", name=name)
        baseline = _rpc_counts(session)
        first = _act(session, psi)
        middle = _rpc_counts(session)
        second = _act(session, psi)
        after = _rpc_counts(session)
        assert np.max(np.abs(reference)) > 1e-6  # 非平凡
        np.testing.assert_allclose(first, reference, rtol=0.0, atol=1e-8)
        np.testing.assert_allclose(second, reference, rtol=0.0, atol=1e-8)
        assert after.get("prepare_boxes", 0) == 1
        assert after.get("prepare_box_spherical", 0) == 1
        assert after.get("push_field", 0) == baseline.get("push_field", 0)  # 无重下推
        delta_first = middle.get("fetch_field", 0) - baseline.get("fetch_field", 0)
        delta_second = after.get("fetch_field", 0) - middle.get("fetch_field", 0)
        assert delta_first == delta_second and delta_first > 0


def test_mpi_wire_constants_and_schemas() -> None:
    from adm.rpc import ops

    assert ops.OP_PREPARE_BOX_SPHERICAL == 0x0132
    assert ops.READY_BOX_SPHERICAL == 1 << 9
    assert ops.FIELD_BOX_SPHERICAL_POINTS == 0x0035
    assert ops.FIELD_BOX_SPHERICAL_WEIGHTS == 0x0036
    assert ops.REQUEST_SCHEMA[ops.OP_PREPARE_BOX_SPHERICAL] == (ops.ARRAY, ops.ARRAY)
    assert ops.REPLY_SCHEMA[ops.OP_PREPARE_BOX_SPHERICAL] == ()
