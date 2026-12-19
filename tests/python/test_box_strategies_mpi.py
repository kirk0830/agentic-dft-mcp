"""wave-21/E4+W5b：小盒策略（``vloc_sr``/``vloc_lr`` + kb ``box_uniform``/``box_spherical``）真 MPI 轨。

覆盖（真 server 子进程；缺 msgpack / server 二进制 / mpirun 时显式 skip）：

1. ``allocate_boxes``（含球格点阶数）经 ``OP_PREPARE_BOXES`` + 四张 ``FIELD_BOX_*`` 与
   ``OP_PREPARE_BOX_SPHERICAL`` 一次性下推；客户端读回球格点两表与**独立串行参考**
   （W3 ``build_spherical_grid``）逐位一致。
2. 小盒叶子 act 走 **server 侧 RPC 核**（wave-21/W5，``OP_BOX_VLOC_SR``/``OP_BOX_VLOC_LR``/
   ``OP_BOX_KB_UNIFORM``/``OP_BOX_KB_SPHERICAL``）：P=1/2/4 结果对串行参考（vloc：numpy 口令
   ``hpsi_potential``；kb：**threads 轨旧客户端组合**——机制 G 取代前后数值对照）。
3. **零搬运计量（E4 移交门闭合）**：P=1/2/4 纯小盒表达式 act 期零几何 ``FETCH_FIELD`` +
   零重下推（``prepare_boxes``/``prepare_box_spherical`` 恒 1、``push_field``/``fetch_metadata``
   不增）；逐 act 只多该叶子的 ``OP_BOX_*`` 一次。
4. 盒划分 rank 数无关：同一输入 P=1/2/4 结果互相对照（数值容差 = 实测口径，见卡 W5b 记录）。
5. ``EXEC_SEQUENCE`` 白名单上界：0x0214–0x0217 在批量序列内显式拒绝（0x0101，可恢复）。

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

from adm.io import read_upf  # noqa: E402
from adm.scf import enumerate_planewaves  # noqa: E402
from adm.scf.hamiltonian import hpsi_potential  # noqa: E402
from adm.scf.quadrature import build_spherical_grid  # noqa: E402
from adm.session import Session, init_gplusk_ekin_kb, set_positions_charges  # noqa: E402
from adm.session._layout import density_g_rows, scatter_rows  # noqa: E402

LATTICE = 8.0
CUTOFF = 1.0
RC = 2.5
SPHERICAL_RADIAL = 12
SPHERICAL_ANGULAR = 17
POSITIONS = np.array([[3.5, 3.9, 4.0], [4.6, 4.4, 4.5]])
UPF_PATH = REPO_ROOT / "tests" / "data" / "Si.pz-n-nc.UPF"
#: kb 小盒策略的迭代参照容差（实测相对量级见卡 W5b 数值对照表；保守留余量）。
KB_REL_TOL = 1e-11
#: 盒划分 rank 数无关的对照容差（实测见卡 W5b 数值对照表）。
RANK_REL_TOL = 1e-12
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
    """vloc_sr/vloc_lr 问题（2 原子单物种；无 kb 投影子需求）。"""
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


def _prepare_kb(session: Session, upf: dict, orders: tuple[int, int]) -> None:
    """kb 小盒问题（1 原子 Si，l=0 + l=1 通道）：production staging 填 kb 组 + pwproj 径向表。"""
    angular = np.array([0, 1], dtype=np.int32)
    mesh_size = int(np.asarray(upf["mesh"]["r"]).size)
    session.setup((np.eye(3) * LATTICE).ravel(), CUTOFF, np.zeros((1, 3)))
    session.allocate_eigensolve(2, 2)
    session.allocate_kb(angular, 1)
    session.allocate_forces(
        1, [angular], [mesh_size], np.array([0], dtype=np.uint8), np.zeros(1, dtype=np.int32), 4.0
    )
    init_gplusk_ekin_kb(
        session, [upf], np.zeros(1, dtype=np.int32), POSITIONS[:1], np.zeros((1, 3))
    )
    set_positions_charges(session, POSITIONS[:1], np.array([4.0]))
    session.allocate_boxes(
        np.array([RC]),
        eta=15.0,
        spherical_radial_order=orders[0],
        spherical_angular_order=orders[1],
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


def _only_box_expression(session: Session, items: list[tuple[str, str, str | None]]) -> None:
    """默认五项全删 → 只挂给定小盒叶子（纯小盒表达式；零几何 fetch 门 scope）。"""
    session.edit_operator_expression("reset")
    for name in ("kinetic", "vloc", "vh", "vxc"):
        session.edit_operator_expression("remove", name=name)
    for name, kind, strategy in items:
        session.edit_operator_expression("add", name=name, kind=kind, strategy=strategy)
    session.edit_operator_expression("remove", name="kb")  # 最后删：表达式禁删到空


def _relative_error(computed: np.ndarray, reference: np.ndarray) -> float:
    scale = float(np.max(np.abs(reference)))
    assert scale > 1e-9, "参照非平凡（anti-vacuous）"
    return float(np.max(np.abs(np.asarray(computed) - np.asarray(reference)))) / scale


def _threads_vloc_reference(psi: np.ndarray, payload: np.ndarray) -> np.ndarray:
    """旧客户端组合（threads 轨本地路径 = W5 取代前 MPI 轨同款参考代码）。"""
    session = Session()
    try:
        _prepare(session)
        session.push_vloc_g(payload)
        _only_box_expression(session, [("vloc_sr", "vloc_sr", None), ("vloc_lr", "vloc_lr", None)])
        return _act(session, psi)
    finally:
        session.clean()


def _threads_kb_reference(upf: dict, psi: np.ndarray, strategy: str) -> np.ndarray:
    """旧客户端组合：threads 轨 ``hpsi_kb_uniform``/``hpsi_kb_spherical``（W5 取代前 MPI 用同款）。"""
    session = Session()
    try:
        _prepare_kb(session, upf, (SPHERICAL_RADIAL, SPHERICAL_ANGULAR))
        _only_box_expression(session, [("kb_box", "kb", strategy)])
        return _act(session, psi)
    finally:
        session.clean()


def _push_kinetic(session: Session, basis: dict) -> None:
    """填驻留 G 空间动能对角 ``|G|²/2``（两轨同值，混合表达式的非小盒叶子消费）。"""
    triples = np.asarray(session.map_wave(0).g_miller_index, dtype=np.float64).reshape(-1, 3)
    g_cart = triples @ np.asarray(basis["reciprocal"], dtype=np.float64)
    session.push_kinetic(0, 0.5 * np.einsum("ij,ij->i", g_cart, g_cart))


def _mixed_expression(session: Session) -> None:
    """混合表达式：非小盒叶子（``kinetic``/``vloc`` 走既有客户端组合）+ 小盒叶子两条 RPC。"""
    session.edit_operator_expression("reset")
    for name in ("vh", "vxc", "kb"):
        session.edit_operator_expression("remove", name=name)
    session.edit_operator_expression("add", name="vloc_sr", kind="vloc_sr")
    session.edit_operator_expression("add", name="vloc_lr", kind="vloc_lr")


def _mixed_threads_reference(psi: np.ndarray, payload: np.ndarray, basis: dict) -> np.ndarray:
    session = Session()
    try:
        _prepare(session)
        session.push_vloc_g(payload)
        _push_kinetic(session, basis)
        _mixed_expression(session)
        return _act(session, psi)
    finally:
        session.clean()


@pytest.mark.parametrize("ranks", [1, 2, 4])
def test_mpi_box_strategies_act_matches_numpy_reference(ranks: int) -> None:
    """P=1/2/4：sphere 两表逐位对串行参考；``vloc_sr+vloc_lr`` act 对 numpy 参考一致；零搬运。"""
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
        _only_box_expression(session, [("vloc_sr", "vloc_sr", None), ("vloc_lr", "vloc_lr", None)])
        baseline = _rpc_counts(session)
        first = _act(session, psi)
        middle = _rpc_counts(session)
        second = _act(session, psi)
        after = _rpc_counts(session)
        assert np.max(np.abs(reference)) > 1e-4  # 非平凡
        np.testing.assert_allclose(first, reference, rtol=0.0, atol=1e-8)
        np.testing.assert_allclose(second, reference, rtol=0.0, atol=1e-8)
        # 取代前后数值对照：server RPC 结果 vs 旧客户端组合（threads 轨道本地参考路径）。
        replaced = _threads_vloc_reference(psi, payload)
        assert _relative_error(first, replaced) < KB_REL_TOL
        assert after.get("prepare_boxes", 0) == 1
        assert after.get("prepare_box_spherical", 0) == 1
        assert after.get("push_field", 0) == baseline.get("push_field", 0)  # 无重下推
        assert after.get("fetch_field", 0) == baseline.get("fetch_field", 0)  # 零几何 fetch
        assert after.get("fetch_metadata", 0) == baseline.get("fetch_metadata", 0)
        for op_name in ("box_vloc_sr", "box_vloc_lr"):
            assert middle.get(op_name, 0) - baseline.get(op_name, 0) == 1
            assert after.get(op_name, 0) - middle.get(op_name, 0) == 1
        assert after.get("fetch_field", 0) - middle.get("fetch_field", 0) == 0


@pytest.mark.parametrize("ranks", [1, 2, 4])
@pytest.mark.parametrize("strategy", ["box_uniform", "box_spherical"])
def test_mpi_kb_box_act_matches_threads_reference(ranks: int, strategy: str) -> None:
    """P=1/2/4：kb 小盒叶子 RPC 结果 vs 旧客户端组合参考（容差 < KB_REL_TOL）；零搬运。"""
    upf = read_upf(UPF_PATH)
    with _mpi_session(ranks) as session:
        _prepare_kb(session, upf, (SPHERICAL_RADIAL, SPHERICAL_ANGULAR))
        rows = np.asarray(session.map_wave(0).g_index_glb, dtype=np.int64).reshape(-1)
        psi = _psi(rows)
        _only_box_expression(session, [("kb_box", "kb", strategy)])
        baseline = _rpc_counts(session)
        first = _act(session, psi)
        middle = _rpc_counts(session)
        second = _act(session, psi)
        after = _rpc_counts(session)
        op_name = "box_kb_uniform" if strategy == "box_uniform" else "box_kb_spherical"
        assert middle.get(op_name, 0) - baseline.get(op_name, 0) == 1
        assert after.get(op_name, 0) - middle.get(op_name, 0) == 1
        assert after.get("prepare_boxes", 0) == 1
        assert after.get("prepare_box_spherical", 0) == 1
        assert after.get("push_field", 0) == baseline.get("push_field", 0)
        assert after.get("fetch_field", 0) == baseline.get("fetch_field", 0)
        assert after.get("fetch_metadata", 0) == baseline.get("fetch_metadata", 0)
        assert np.array_equal(first, second)  # 同输入确定性
        reference = _threads_kb_reference(upf, psi, strategy)
        assert _relative_error(first, reference) < KB_REL_TOL


def test_mpi_box_act_rank_independence() -> None:
    """盒划分 rank 数无关：同一输入 P=1/2/4 结果互相对照（斜率口径见卡 W5b 记录）。"""
    basis = enumerate_planewaves(np.eye(3) * LATTICE, CUTOFF)
    shape = tuple(int(value) for value in basis["grid_shape"])
    npt = int(np.prod(shape))
    upf = read_upf(UPF_PATH)
    payload = _vloc_payload(npt)
    results: dict[int, dict[str, np.ndarray | None]] = {}
    for ranks in (1, 2, 4):
        with _mpi_session(ranks) as session:
            _prepare(session)
            rows = np.asarray(session.map_wave(0).g_index_glb, dtype=np.int64).reshape(-1)
            session.push_vloc_g(payload)
            psi = _psi(rows)
            _only_box_expression(
                session, [("vloc_sr", "vloc_sr", None), ("vloc_lr", "vloc_lr", None)]
            )
            vloc = _act(session, psi)
            _prepare_kb(session, upf, (SPHERICAL_RADIAL, SPHERICAL_ANGULAR))
            kb: dict[str, np.ndarray] = {}
            for strategy in ("box_uniform", "box_spherical"):
                _only_box_expression(session, [("kb_box", "kb", strategy)])
                kb[strategy] = _act(session, psi)
            results[ranks] = {"vloc": vloc, **kb}
    current = results[1]
    for ranks in (2, 4):
        for key, reference in current.items():
            assert results[ranks][key] is not None
            relative = _relative_error(results[ranks][key], reference)  # type: ignore[arg-type]
            assert relative < RANK_REL_TOL, f"{key} P={ranks} vs P=1 相对差 {relative:.3e}"


def test_mpi_kb_box_spherical_requires_spherical_setup() -> None:
    """客户端边界守卫（MPI 轨）：球格点未 setup ⇒ 显式报错且不发 ``OP_BOX_KB_SPHERICAL``。"""
    upf = read_upf(UPF_PATH)
    with _mpi_session(1) as session:
        angular = np.array([0, 1], dtype=np.int32)
        mesh_size = int(np.asarray(upf["mesh"]["r"]).size)
        session.setup((np.eye(3) * LATTICE).ravel(), CUTOFF, np.zeros((1, 3)))
        session.allocate_eigensolve(2, 2)
        session.allocate_kb(angular, 1)
        session.allocate_forces(
            1, [angular], [mesh_size], np.array([0], dtype=np.uint8),
            np.zeros(1, dtype=np.int32), 4.0,
        )
        init_gplusk_ekin_kb(
            session, [upf], np.zeros(1, dtype=np.int32), POSITIONS[:1], np.zeros((1, 3))
        )
        set_positions_charges(session, POSITIONS[:1], np.array([4.0]))
        session.allocate_boxes(np.array([RC]), eta=15.0)  # 省略球格点阶数
        rows = np.asarray(session.map_wave(0).g_index_glb, dtype=np.int64).reshape(-1)
        psi = _psi(rows)
        _only_box_expression(session, [("kb_box", "kb", "box_spherical")])
        baseline = _rpc_counts(session)
        with pytest.raises(RuntimeError, match="球格点未 setup"):
            _act(session, psi)
        after = _rpc_counts(session)
        assert after.get("box_kb_spherical", 0) == baseline.get("box_kb_spherical", 0)


def test_mpi_mixed_expression_box_leaf_rpc_and_client_composition() -> None:
    """混合表达式边界：小盒叶子走新 RPC；非小盒叶子（``kinetic``/``vloc``）保留既有客户端组合。"""
    basis = enumerate_planewaves(np.eye(3) * LATTICE, CUTOFF)
    shape = tuple(int(value) for value in basis["grid_shape"])
    npt = int(np.prod(shape))
    payload = _vloc_payload(npt)
    with _mpi_session(1) as session:
        _prepare(session)
        rows = np.asarray(session.map_wave(0).g_index_glb, dtype=np.int64).reshape(-1)
        session.push_vloc_g(payload)
        _push_kinetic(session, basis)
        psi = _psi(rows)
        _mixed_expression(session)
        baseline = _rpc_counts(session)
        computed = _act(session, psi)
        after = _rpc_counts(session)
        assert after.get("box_vloc_sr", 0) - baseline.get("box_vloc_sr", 0) == 1
        assert after.get("box_vloc_lr", 0) - baseline.get("box_vloc_lr", 0) == 1
        assert after.get("push_field", 0) == baseline.get("push_field", 0)
        assert after.get("fetch_field", 0) > baseline.get("fetch_field", 0)  # 非小盒叶子既定 fetch
        reference = _mixed_threads_reference(psi, payload, basis)
        assert np.max(np.abs(reference)) > 1e-4  # 非平凡
        assert _relative_error(computed, reference) < KB_REL_TOL


def test_mpi_box_plan_stale_after_push_box_grid_indices() -> None:
    """显式改写 ``box_grid_indices`` 后驻留计划过期 ⇒ 消费守卫显式报错指路重建（禁静默过期）。"""
    with _mpi_session(1) as session:
        _prepare(session)
        indices = np.asarray(session.box_grid_indices(), dtype=np.float64).copy()
        session.push_box_grid_indices(indices)  # 同值写回：计划仍有效（不误报）
        session.boxes_descriptor()
        changed = indices.copy()
        changed[0], changed[1] = changed[1], changed[0]
        session.push_box_grid_indices(changed)
        with pytest.raises(RuntimeError, match="盒通信计划"):
            session.boxes_descriptor()
        with pytest.raises(RuntimeError, match="allocate_boxes"):
            session.box_grid_indices()
        session.allocate_boxes(
            np.array([RC]),
            eta=15.0,
            spherical_radial_order=SPHERICAL_RADIAL,
            spherical_angular_order=SPHERICAL_ANGULAR,
        )
        descriptor = session.boxes_descriptor()
        assert descriptor["plan_grid_indices_fingerprint"] == descriptor[
            "grid_indices_fingerprint"
        ]


def test_exec_sequence_rejects_box_act_ops() -> None:
    """批量序列白名单上界（0x0213）：0x0214–0x0217 在 ``OP_EXEC_SEQUENCE`` 内显式拒绝。"""
    from adm.rpc import codec, ops
    from adm.session._mpi.transport import RpcStatusError

    with _mpi_session(1) as session:
        _prepare(session)
        impl = session._impl
        wave = [0, np.zeros((1, 2), dtype=np.complex128)]
        species = np.zeros(2, dtype=np.int32)
        cases = (
            (ops.OP_BOX_VLOC_SR, wave),
            (ops.OP_BOX_VLOC_LR, [0]),
            (ops.OP_BOX_KB_UNIFORM, wave + [species]),
            (ops.OP_BOX_KB_SPHERICAL, wave + [species]),
        )
        for op, payload in cases:
            encoded = codec.encode_payload(op, payload)
            with pytest.raises(RpcStatusError) as caught:
                impl.batch_call([(op, encoded)])
            assert caught.value.op == ops.OP_EXEC_SEQUENCE
            assert caught.value.status == 0x0101
            assert "热点原语" in caught.value.message
        session.nband  # 拒绝可恢复：连接与驻留态仍可用
        assert session.nband == 2


def test_mpi_wire_constants_and_schemas() -> None:
    from adm.rpc import ops

    assert ops.OP_PREPARE_BOX_SPHERICAL == 0x0132
    assert ops.READY_BOX_SPHERICAL == 1 << 9
    assert ops.FIELD_BOX_SPHERICAL_POINTS == 0x0035
    assert ops.FIELD_BOX_SPHERICAL_WEIGHTS == 0x0036
    assert ops.REQUEST_SCHEMA[ops.OP_PREPARE_BOX_SPHERICAL] == (ops.ARRAY, ops.ARRAY)
    assert ops.REPLY_SCHEMA[ops.OP_PREPARE_BOX_SPHERICAL] == ()
    assert (ops.OP_BOX_VLOC_SR, ops.OP_BOX_VLOC_LR) == (0x0214, 0x0215)
    assert (ops.OP_BOX_KB_UNIFORM, ops.OP_BOX_KB_SPHERICAL) == (0x0216, 0x0217)
