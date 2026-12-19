"""wave-21/E4+W5b：小盒策略（``vloc_sr``/``vloc_lr`` + kb ``box_uniform``/``box_spherical``）真 MPI 轨。

〔wave-22/B5-del（ADR-0064 D6.5，机制 G 两段式第一段）：MPI 轨小盒 act 的 server 侧数值段已删
（B6 重建），数值对照用例随其退役删去（重基线归 B5-impl/B6）；本文件保留**守卫负例**与 wire
契约面用例：

1. ``allocate_boxes``（含球格点阶数）经 ``OP_PREPARE_BOXES`` + 五张 ``FIELD_BOX_*`` 与
   ``OP_PREPARE_BOX_SPHERICAL`` 一次性下推（描述符/表就绪语义）。
2. 客户端边界守卫：球格点未 setup ⇒ 显式报错且**不发** ``OP_BOX_KB_SPHERICAL``。
3. ``EXEC_SEQUENCE`` 白名单上界：0x0214–0x0217 在批量序列内显式拒绝（0x0101，可恢复）。
4. wire 契约面常量/schema 与卡面一致。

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
from adm.session import Session, init_gplusk_ekin_kb, set_positions_charges  # noqa: E402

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


def _psi(rows: np.ndarray) -> np.ndarray:
    generator = np.random.default_rng(7)
    values = generator.normal(size=(2, rows.size)) + 1j * generator.normal(size=(2, rows.size))
    return values / np.linalg.norm(values, axis=1, keepdims=True)


def _act(session: Session, psi: np.ndarray) -> np.ndarray:
    out = np.zeros_like(psi)
    session.hpsi(0, psi, out)
    return out


def _rpc_counts(session: Session) -> dict[str, int]:
    return {str(item["op"]): int(item["calls"]) for item in session._impl.rpc_view()["by_op"]}


def _only_box_expression(session: Session, items: list[tuple[str, str, str | None]]) -> None:
    """默认五项全删 → 只挂给定小盒叶子（纯小盒表达式；零几何 fetch 门 scope）。"""
    session.edit_operator_expression("reset")
    for name in ("kinetic", "vloc", "vh", "vxc"):
        session.edit_operator_expression("remove", name=name)
    for name, kind, strategy in items:
        session.edit_operator_expression("add", name=name, kind=kind, strategy=strategy)
    session.edit_operator_expression("remove", name="kb")  # 最后删：表达式禁删到空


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


# ---- wave-22/B6a-1b：server 骨架协议状态码表 + 零 fetch 计量（P=1/2/4） ------------------

HOT_STATUS_NOT_READY = 0x0100
HOT_STATUS_BAD_REQUEST = 0x0101
BOX_STATUS_NOT_IMPLEMENTED = 0x0102


def _full_box_setup(session: Session, upf: dict, box_refine: int | None = None) -> None:
    """setup 链到盒缓存/vloc_lr/盒→rank 计划全部就绪（骨架"合法请求"行的前提）。"""
    angular = np.array([0, 1], dtype=np.int32)
    mesh_size = int(np.asarray(upf["mesh"]["r"]).size)
    declarations: dict[str, object] = {}
    if box_refine is not None:
        declarations["box_refine_by_species"] = np.full(1, int(box_refine), dtype=np.int64)
    session.setup((np.eye(3) * LATTICE).ravel(), CUTOFF, np.zeros((1, 3)))
    session.allocate_eigensolve(2, 2)
    session.allocate_kb(angular, 1)
    session.allocate_potential()
    session.allocate_forces(
        1, [angular], [mesh_size], np.array([0], dtype=np.uint8), np.zeros(1, dtype=np.int32), 4.0
    )
    init_gplusk_ekin_kb(session, [upf], np.zeros(1, dtype=np.int32), POSITIONS[:1], np.zeros((1, 3)))
    set_positions_charges(session, POSITIONS[:1], np.array([4.0]))
    session.allocate_boxes(
        np.array([RC]),
        eta=15.0,
        spherical_radial_order=SPHERICAL_RADIAL,
        spherical_angular_order=SPHERICAL_ANGULAR,
        **declarations,
    )
    session.init_box_rank_plan()
    session.init_box_cache([upf])
    session.init_vloc_lr_g()


@pytest.mark.parametrize("ranks", [1, 2, 4])
def test_mpi_box_skeleton_not_ready_status(ranks: int) -> None:
    """未就绪行：仅 SETUP（缺 PREPARE_BOXES/BOX_RANK 等）⇒ 四 op 全 0x0100，连接仍可用。"""
    from adm.rpc import ops

    with _mpi_session(ranks) as session:
        session.setup((np.eye(3) * LATTICE).ravel(), CUTOFF, np.zeros((1, 3)))
        impl = session._impl
        ng = int(session.wave_count(0))
        operand = np.ascontiguousarray(impl._wave_operand(0, np.zeros((1, ng), np.complex128)))
        species = np.zeros(1, dtype=np.int32)
        cases = (
            (ops.OP_BOX_VLOC_SR, [0, operand]),
            (ops.OP_BOX_VLOC_LR, [0]),
            (ops.OP_BOX_KB_UNIFORM, [0, operand, species]),
            (ops.OP_BOX_KB_SPHERICAL, [0, operand, species]),
        )
        for op, payload in cases:
            status, reply, message = impl._call(op, payload)
            assert status == HOT_STATUS_NOT_READY, (hex(op), hex(status), message)
            assert reply == []
        assert session.nk == 1


@pytest.mark.parametrize("ranks", [1, 2, 4])
def test_mpi_box_skeleton_status_table_and_zero_fetch(ranks: int) -> None:
    """合法→0x0102 / 多带→0x0101 / 尺寸或 species_index 非法→0x0101；act RPC 零 fetch。"""
    from adm.rpc import ops

    upf = read_upf(UPF_PATH)
    with _mpi_session(ranks) as session:
        _full_box_setup(session, upf)
        impl = session._impl
        ng = int(session.wave_count(0))
        operand = np.ascontiguousarray(impl._wave_operand(0, np.zeros((1, ng), np.complex128)))
        species = np.zeros(1, dtype=np.int32)
        unimplemented = (
            (ops.OP_BOX_VLOC_SR, [0, operand]),
            (ops.OP_BOX_VLOC_LR, [0]),
        )
        implemented = (
            (ops.OP_BOX_KB_UNIFORM, [0, operand, species]),
            (ops.OP_BOX_KB_SPHERICAL, [0, operand, species]),
        )
        legal = unimplemented + implemented
        baseline = _rpc_counts(session)
        for op, payload in unimplemented:
            status, reply, message = impl._call(op, payload)
            assert status == BOX_STATUS_NOT_IMPLEMENTED, (hex(op), hex(status), message)
            assert reply == []
            assert "未实装" in message
        for op, payload in implemented:
            status, reply, message = impl._call(op, payload)
            assert status == 0, (hex(op), hex(status), message)
            assert len(reply) == 1
            values = np.asarray(reply[0])
            assert values.dtype == np.complex128
            assert values.shape == (1, ng)
            assert np.array_equal(values, np.zeros((1, ng), dtype=np.complex128))
        after = _rpc_counts(session)
        # 零 fetch / 零几何上传 / 零重备料（act RPC 只读驻留 context）。
        for name in ("fetch_field", "push_field", "prepare_boxes", "prepare_box_rank",
                     "prepare_box_cache", "prepare_pwproj", "prepare_vloc_lr"):
            assert after.get(name, 0) == baseline.get(name, 0), name
        assert after.get("box_vloc_sr", 0) == baseline.get("box_vloc_sr", 0) + 1
        assert after.get("box_kb_uniform", 0) == baseline.get("box_kb_uniform", 0) + 1
        assert after.get("box_kb_spherical", 0) == baseline.get("box_kb_spherical", 0) + 1

        # 非法行：ik 越界（四 op 全 0x0100）；多带/尺寸/species_index 非法（0x0101）。
        for op, payload in legal:
            status, reply, message = impl._call(op, [1, *payload[1:]])
            assert status == HOT_STATUS_NOT_READY, (hex(op), hex(status), message)
            assert reply == []
        multi = np.ascontiguousarray(impl._wave_operand(0, np.zeros((2, ng), np.complex128)))
        bad_size = np.zeros((1, ng + 1), dtype=np.complex128)
        cases_bad = (
            (ops.OP_BOX_VLOC_SR, [0, multi], "单带"),
            (ops.OP_BOX_KB_UNIFORM, [0, multi, species], "单带"),
            (ops.OP_BOX_KB_SPHERICAL, [0, multi, species], "单带"),
            (ops.OP_BOX_VLOC_SR, [0, bad_size], ""),
            (ops.OP_BOX_KB_UNIFORM, [0, operand, np.zeros(2, dtype=np.int32)], ""),
            (ops.OP_BOX_KB_UNIFORM, [0, operand, np.array([3], dtype=np.int32)], ""),
        )
        for op, payload, fragment in cases_bad:
            status, reply, message = impl._call(op, payload)
            assert status == HOT_STATUS_BAD_REQUEST, (hex(op), hex(status), message)
            assert reply == []
            assert fragment in message
        # 语义拒绝可恢复：连接与驻留态仍可用。
        assert session.nk == 1
        status, meta, _ = impl._call(ops.OP_FETCH_METADATA, [])
        assert status == 0 and meta

        # 集体守卫：植入 nrank != communicator size 的盒→rank 计划 ⇒ 0x0101。
        wrong_nrank = int(ranks) + 1
        ranges = np.zeros((wrong_nrank, 2), dtype=np.int64)
        ranges[0, 1] = 1
        for rank in range(1, wrong_nrank):
            ranges[rank, :] = 1
        route = np.zeros(1, dtype=np.int64)
        status, reply, message = impl._call(
            ops.OP_PREPARE_BOX_RANK,
            [wrong_nrank, 1, 7, 8, ranges.reshape(-1), route],
        )
        assert status == 0, message
        status, reply, message = impl._call(ops.OP_BOX_VLOC_LR, [0])
        assert status == HOT_STATUS_BAD_REQUEST, (hex(status), message)
        assert "集体守卫" in message


@pytest.mark.parametrize("ranks", [1, 2, 4])
def test_mpi_box_skeleton_expression_act_zero_fetch_witness(ranks: int) -> None:
    """真实表达式 act 路径（按带组合）：vloc 落 0x0102，kb 已实装；act 期间零 FETCH/PUSH 几何。"""
    from adm.rpc import ops
    from adm.session._mpi.transport import RpcStatusError

    upf = read_upf(UPF_PATH)
    with _mpi_session(ranks) as session:
        _full_box_setup(session, upf)
        rows = int(session.wave_count(0))
        psi = _psi(np.arange(rows))
        unimplemented = (
            ("vloc_sr_box", "vloc_sr", "box_uniform", ops.OP_BOX_VLOC_SR),
            ("vloc_lr_box", "vloc_lr", "reciprocal", ops.OP_BOX_VLOC_LR),
        )
        implemented = (
            ("kb_box", "kb", "box_uniform", ops.OP_BOX_KB_UNIFORM),
            ("kb_sphere", "kb", "box_spherical", ops.OP_BOX_KB_SPHERICAL),
        )
        for name, kind, strategy, op in unimplemented:
            _only_box_expression(session, [(name, kind, strategy)])
            baseline = _rpc_counts(session)
            with pytest.raises(RpcStatusError) as caught:
                _act(session, psi)
            assert caught.value.status == BOX_STATUS_NOT_IMPLEMENTED, (
                hex(op),
                hex(caught.value.status),
                caught.value.message,
            )
            after = _rpc_counts(session)
            for key in ("fetch_field", "push_field", "prepare_boxes", "prepare_box_rank",
                        "prepare_box_cache", "prepare_pwproj"):
                assert after.get(key, 0) == baseline.get(key, 0), key
            box_names = ("box_vloc_sr", "box_vloc_lr", "box_kb_uniform", "box_kb_spherical")
            assert sum(after.get(key, 0) for key in box_names) > sum(
                baseline.get(key, 0) for key in box_names
            ), hex(op)
        for name, kind, strategy, op in implemented:
            _only_box_expression(session, [(name, kind, strategy)])
            baseline = _rpc_counts(session)
            out = np.zeros_like(psi)
            session.hpsi(0, psi, out)
            assert np.all(np.isfinite(out))
            assert float(np.linalg.norm(out)) > 0.0
            after = _rpc_counts(session)
            for key in ("fetch_field", "push_field", "prepare_boxes", "prepare_box_rank",
                        "prepare_box_cache", "prepare_pwproj", "prepare_vloc_lr"):
                assert after.get(key, 0) == baseline.get(key, 0), key
            assert after.get("box_kb_uniform", 0) + after.get("box_kb_spherical", 0) > (
                baseline.get("box_kb_uniform", 0) + baseline.get("box_kb_spherical", 0)
            ), hex(op)


@pytest.mark.parametrize("ranks", [1, 2, 4])
def test_mpi_kb_box_refine_s2_expression_act_zero_fetch_witness(ranks: int) -> None:
    """s=2 加密网格 kb 表达式 act：P=1/2/4 act 期零 FETCH/PUSH/prepare_*（仅读驻留槽）。"""
    upf = read_upf(UPF_PATH)
    with _mpi_session(ranks) as session:
        _full_box_setup(session, upf, box_refine=2)
        rows = int(session.wave_count(0))
        psi = _psi(np.arange(rows))
        for name, strategy in (("kb_box", "box_uniform"), ("kb_sphere", "box_spherical")):
            _only_box_expression(session, [(name, "kb", strategy)])
            baseline = _rpc_counts(session)
            out = np.zeros_like(psi)
            session.hpsi(0, psi, out)
            assert np.all(np.isfinite(out))
            assert float(np.linalg.norm(out)) > 0.0
            after = _rpc_counts(session)
            for key in ("fetch_field", "push_field", "prepare_boxes", "prepare_box_rank",
                        "prepare_box_cache", "prepare_pwproj", "prepare_vloc_lr"):
                assert after.get(key, 0) == baseline.get(key, 0), (strategy, key)
            assert after.get("box_kb_uniform", 0) + after.get("box_kb_spherical", 0) > (
                baseline.get("box_kb_uniform", 0) + baseline.get("box_kb_spherical", 0)
            ), strategy
