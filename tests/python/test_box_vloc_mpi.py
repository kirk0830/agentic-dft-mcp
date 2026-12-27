"""wave-22/B6b-1：server 侧 vloc 两 handler（``vloc_sr`` / ``vloc_lr``）真 MPI 数值门。

覆盖卡面硬门 1/3 的 MPI 侧：

1. **跨轨数值**：server ``vloc_sr`` P=1/2/4 vs threads ≤1e-12（s=1 与 s=2）；P 间逐位相等。
   ``vloc_lr`` server vs threads（同一 C++ 表 + 同式 C-order 布局桥）逐位，P 间逐位。
2. **分配恒等式**：``V_sr(G) + V_lr(G) ≈ vloc_g(G)``（server 侧 oracle：探针 ψ=δ_{G,0}
   走 ``vloc_sr`` act，``vloc_lr`` 直读叶子；残差 = 盒求积混叠地板，实测钉死）。
3. **零 fetch**：s=2 ``vloc_sr`` 表达式 act P=1/2/4 期 FETCH/PUSH/prepare_* 增量 0。

零 fetch（s=1 四 op）在 ``test_box_strategies_mpi.py`` 覆盖。本模块 spawn 子进程
（mpirun/server），已列在 ``tools/run_python_tests.sh`` 串行分组。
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
pytest.importorskip("msgpack", reason="MPI 轨需要 msgpack codec（abk-py/mpi 轨）")
try:
    import adm._core  # noqa: F401
except ImportError:  # pragma: no cover - 纯 Python 环境路径
    pytest.skip("需要 C++ 扩展 adm._core", allow_module_level=True)

from adm.io import read_upf  # noqa: E402
from adm.session import (  # noqa: E402
    Session,
    density_g_rows,
    init_box_cache,
    init_gplusk_ekin_kb,
    scatter_rows,
    set_positions_charges,
    wave_rows,
)

LATTICE = 8.0
CUTOFF = 1.0
RC = 2.5
SPHERICAL_RADIAL = 12
SPHERICAL_ANGULAR = 17
POSITIONS = np.array([[3.5, 3.9, 4.0]])
UPF_PATH = REPO_ROOT / "tests" / "data" / "Si.pz-n-nc.UPF"
#: server FFTW vs threads pocketfft 差异门（卡面 ≤1e-12；实测 ~e-16）。
CROSS_REL_TOL = 1e-12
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


@contextlib.contextmanager
def _threads_session() -> Iterator[Session]:
    session = Session(backend="threads")
    try:
        yield session
    finally:
        session.close()


def _vloc_g_values(ng_density: int) -> np.ndarray:
    """确定性复数 ``vloc_g`` 表（density 倒空间行序；identity/对照只需同源同值）。"""
    generator = np.random.default_rng(11)
    values = generator.normal(size=ng_density) + 1j * generator.normal(size=ng_density)
    return np.ascontiguousarray(values / max(1, ng_density) ** 0.5, dtype=np.complex128)


def _setup(session: Session, upf: dict, refine: int | None = None) -> np.ndarray:
    """setup 链到盒→rank 计划 + S1/S2 盒缓存 + ``vloc_lr_g``（vloc 两 handler 就绪前提）。"""
    angular = np.array([0, 1], dtype=np.int32)
    mesh_size = int(np.asarray(upf["mesh"]["r"]).size)
    declarations: dict[str, object] = {}
    if refine is not None:
        declarations["box_refine_by_species"] = np.array([int(refine)], dtype=np.int64)
    session.setup((np.eye(3) * LATTICE).ravel(), CUTOFF, np.zeros((1, 3)))
    session.allocate_eigensolve(2, 2)
    session.allocate_kb(angular, 1)
    session.allocate_potential()
    session.allocate_forces(
        1, [angular], [mesh_size], np.array([0], dtype=np.uint8), np.zeros(1, dtype=np.int32), 4.0
    )
    init_gplusk_ekin_kb(session, [upf], np.zeros(1, dtype=np.int32), POSITIONS, np.zeros((1, 3)))
    set_positions_charges(session, POSITIONS, np.array([4.0]))
    session.allocate_boxes(
        np.array([RC]),
        eta=15.0,
        spherical_radial_order=SPHERICAL_RADIAL,
        spherical_angular_order=SPHERICAL_ANGULAR,
        **declarations,
    )
    session.init_box_rank_plan()
    session.init_box_cache([upf])
    ng_density = int(np.asarray(session.map_density().g_miller_index).size // 3)
    values = _vloc_g_values(ng_density)
    session.push_vloc_g(values)
    session.init_vloc_lr_g("mask")
    return values


def _only_box_expression(session: Session, name: str, kind: str, strategy: str) -> None:
    session.edit_operator_expression("reset")
    for member in ("kinetic", "vloc", "vh", "vxc"):
        session.edit_operator_expression("remove", name=member)
    session.edit_operator_expression("add", name=name, kind=kind, strategy=strategy)
    session.edit_operator_expression("remove", name="kb")


def _act(session: Session, psi: np.ndarray) -> np.ndarray:
    out = np.zeros_like(psi)
    session.hpsi(0, psi, out)
    return out


def _psi(rows: int) -> np.ndarray:
    generator = np.random.default_rng(7)
    values = generator.normal(size=(2, rows)) + 1j * generator.normal(size=(2, rows))
    return values / np.linalg.norm(values, axis=1, keepdims=True)


def _rpc_counts(session: Session) -> dict[str, int]:
    return {str(item["op"]): int(item["calls"]) for item in session._impl.rpc_view()["by_op"]}


@pytest.mark.parametrize("refine", [None, 2])
@pytest.mark.parametrize("ranks", [1, 2, 4])
def test_mpi_vloc_sr_matches_threads_and_ranks_bitwise(ranks: int, refine: int | None) -> None:
    """server vloc_sr P=1/2/4 vs threads ≤1e-12（s=1 与 s=2）；P 间逐位相等。"""
    upf = read_upf(UPF_PATH)
    psi = _psi(27)
    with _threads_session() as session:
        _setup(session, upf, refine)
        _only_box_expression(session, "vloc_sr_box", "vloc_sr", "box_uniform")
        reference = _act(session, psi)
    with _mpi_session(ranks) as session:
        _setup(session, upf, refine)
        assert int(session.wave_count(0)) == 27
        _only_box_expression(session, "vloc_sr_box", "vloc_sr", "box_uniform")
        outcome = _act(session, psi)
    diff = float(np.linalg.norm(outcome - reference)) / float(np.linalg.norm(reference))
    assert diff <= CROSS_REL_TOL, (refine, ranks, diff)
    assert float(np.max(np.abs(outcome - reference))) <= CROSS_REL_TOL
    if ranks != 1:
        with _mpi_session(1) as serial_session:
            _setup(serial_session, upf, refine)
            _only_box_expression(serial_session, "vloc_sr_box", "vloc_sr", "box_uniform")
            serial = _act(serial_session, psi)
        assert np.array_equal(outcome, serial), (refine, ranks)


@pytest.mark.parametrize("ranks", [1, 2, 4])
def test_mpi_vloc_lr_matches_threads_and_ranks_bitwise(ranks: int) -> None:
    """server vloc_lr 叶子 = threads ``vloc_lr_g`` 同式布局桥（逐位）；P 间逐位。"""
    from adm.rpc import ops

    upf = read_upf(UPF_PATH)
    with _threads_session() as session:
        _setup(session, upf)
        table = np.asarray(session.vloc_lr_g(), dtype=np.complex128).reshape(-1)
        rows = np.asarray(density_g_rows(session), dtype=np.int64).reshape(-1)
        npt = int(rows.size)
        reference = np.asarray(scatter_rows(table, rows, npt), dtype=np.complex128)
    with _mpi_session(ranks) as session:
        _setup(session, upf)
        impl = session._impl
        status, reply, message = impl._call(ops.OP_BOX_VLOC_LR, [0])
        assert status == 0, message
        assert len(reply) == 1
        outcome = np.asarray(reply[0])
        assert outcome.dtype == np.complex128 and outcome.shape == (npt,)
    diff = float(np.linalg.norm(outcome - reference)) / float(np.linalg.norm(reference))
    assert diff <= CROSS_REL_TOL, (ranks, diff)
    assert np.array_equal(outcome, reference), ranks
    if ranks != 1:
        with _mpi_session(1) as serial_session:
            _setup(serial_session, upf)
            status, reply, message = serial_session._impl._call(ops.OP_BOX_VLOC_LR, [0])
            assert status == 0, message
            serial = np.asarray(reply[0])
        assert np.array_equal(outcome, serial), ranks


@pytest.mark.parametrize("ranks", [1, 2, 4])
def test_mpi_vloc_allocation_identity_probe_oracle(ranks: int) -> None:
    """分配恒等式 ``V_sr(G) + V_lr(G) ≈ vloc_g(G)``（server 侧 oracle：探针 ψ=δ_{G,0}）。"""
    from adm.rpc import ops

    upf = read_upf(UPF_PATH)
    with _mpi_session(ranks) as session:
        pushed = _setup(session, upf)
        impl = session._impl
        ng = int(session.wave_count(0))
        rows = np.asarray(wave_rows(session, 0), dtype=np.int64).reshape(-1)
        assert rows.size == ng and int(rows[0]) == 0
        probe = np.zeros((1, ng), dtype=np.complex128)
        probe[0, 0] = 1.0
        _only_box_expression(session, "vloc_sr_box", "vloc_sr", "box_uniform")
        v_sr_rows = _act(session, probe)[0]
        status, reply, message = impl._call(ops.OP_BOX_VLOC_LR, [0])
        assert status == 0, message
        v_lr_full = np.asarray(reply[0], dtype=np.complex128).reshape(-1)
        npt = int(v_lr_full.size)
        density_rows = np.asarray(density_g_rows(session), dtype=np.int64).reshape(-1)
        vloc_g_full = np.asarray(scatter_rows(pushed, density_rows, npt), dtype=np.complex128)
        residual = v_sr_rows + v_lr_full[rows] - vloc_g_full[rows]
        scale = float(np.linalg.norm(vloc_g_full[rows]))
        rel = float(np.linalg.norm(residual)) / max(scale, 1e-30)
    print(f"VLOC_IDENTITY ranks={ranks} rel={rel:.6e} scale={scale:.6e}")
    # U1 统一 v_sr（mask 修复版 V_loc − m*V_loc，均匀 sr 节点）后 3³ 粗网格盒求积混叠地板
    # 实测 rel=9.668e-3（与 threads test_box_energy 的 dvloc 8.1e-4/1.08e-3 同物理来源），
    # 门留 ~20% 余量；跨 rank 与与 P=1 逐位契约不变。
    assert rel <= 1.2e-2, (ranks, rel, scale)
    if ranks != 1:
        with _mpi_session(1) as serial_session:
            _setup(serial_session, upf)
            impl = serial_session._impl
            ng = int(serial_session.wave_count(0))
            probe = np.zeros((1, ng), dtype=np.complex128)
            probe[0, 0] = 1.0
            _only_box_expression(serial_session, "vloc_sr_box", "vloc_sr", "box_uniform")
            v_sr_serial = _act(serial_session, probe)[0]
            status, reply, message = impl._call(ops.OP_BOX_VLOC_LR, [0])
            assert status == 0, message
            v_lr_serial = np.asarray(reply[0], dtype=np.complex128).reshape(-1)
        assert np.array_equal(v_sr_rows, v_sr_serial), ranks
        assert np.array_equal(v_lr_full, v_lr_serial), ranks


@pytest.mark.parametrize("ranks", [1, 2, 4])
def test_mpi_vloc_sr_s2_expression_act_zero_fetch_witness(ranks: int) -> None:
    """s=2 加密网格 ``vloc_sr`` 表达式 act：P=1/2/4 期零 FETCH/PUSH/prepare_*。"""
    upf = read_upf(UPF_PATH)
    with _mpi_session(ranks) as session:
        _setup(session, upf, refine=2)
        psi = _psi(27)
        _only_box_expression(session, "vloc_sr_box", "vloc_sr", "box_uniform")
        baseline = _rpc_counts(session)
        out = _act(session, psi)
        assert np.all(np.isfinite(out))
        assert float(np.linalg.norm(out)) > 0.0
        after = _rpc_counts(session)
        for key in ("fetch_field", "push_field", "prepare_boxes", "prepare_box_rank",
                    "prepare_box_cache", "prepare_pwproj", "prepare_vloc_lr"):
            assert after.get(key, 0) == baseline.get(key, 0), key
        assert after.get("box_vloc_sr", 0) > baseline.get("box_vloc_sr", 0)


# ---- wave-22/B6b-2：s=1 同带 kb + vloc_sr 共享 psinkr（一次 iFFT）/ 不同 operand 回退 ----
#
# 计量口径：`OP_PSINKR` 回复 `ifft_count` = psinkr ensure iFFT + 盒路径自行 iFFT（`box_fft_count`；
# 同 schema/同 U64 字段）；读计数用当前 tag 的 `OP_PSINKR`（标签相同 ⇒ 零 iFFT、不扰动计数）。


def _psi_seed(seed: int, rows: int) -> np.ndarray:
    generator = np.random.default_rng(int(seed))
    values = generator.normal(size=(2, rows)) + 1j * generator.normal(size=(2, rows))
    return values / np.linalg.norm(values, axis=1, keepdims=True)


def _box_call(session: Session, op: int, payload: list[object]) -> np.ndarray:
    status, reply, message = session._impl._call(op, payload)
    assert status == 0, (hex(op), status, message)
    assert len(reply) == 1
    return np.asarray(reply[0], dtype=np.complex128)


def _psinkr_count(session: Session, ik: int, band: int, version: int) -> int:
    from adm.rpc import ops

    status, reply = session._impl._open(ops.OP_PSINKR, [int(ik), int(band), int(version)])
    assert status == 0
    return int(reply[0])


def _threads_box_act(
    upf: dict, wfc_psi: np.ndarray, operand: np.ndarray, kind: str, strategy: str
) -> np.ndarray:
    with _threads_session() as session:
        _setup(session, upf)
        session.push_wfc(0, np.ascontiguousarray(wfc_psi, dtype=np.complex128))
        _only_box_expression(session, "box_act", kind, strategy)
        return _act(session, np.ascontiguousarray(operand, dtype=np.complex128))


def _zero_fetch_delta(session: Session, baseline: dict[str, int]) -> None:
    after = _rpc_counts(session)
    for key in ("fetch_field", "push_field", "prepare_boxes", "prepare_box_rank",
                "prepare_box_cache", "prepare_pwproj", "prepare_vloc_lr"):
        assert after.get(key, 0) == baseline.get(key, 0), key


@pytest.mark.parametrize("ranks", [1, 2, 4])
def test_mpi_box_leaf_domain_no_psinkr_and_wfc_independent(ranks: int) -> None:
    """R3 域叶直接消费 coefficients 走域插值核：不消费 psinkr、不读 session.wfc，换 wfc 逐位同。"""
    from adm.rpc import ops
    from adm.session._psinkr import wfc_version_of

    upf = read_upf(UPF_PATH)
    psi = _psi_seed(7, 27)
    other = _psi_seed(31, 27)
    assert not np.array_equal(other[0], psi[0])
    assert not np.array_equal(other[1], psi[0])
    operand0 = np.ascontiguousarray(psi[:1, :], dtype=np.complex128)
    kb_ref = _threads_box_act(upf, psi, operand0, "kb", "box_uniform")
    vloc_ref = _threads_box_act(upf, psi, operand0, "vloc_sr", "box_uniform")

    with _mpi_session(ranks) as session:
        _setup(session, upf)
        assert int(session.wave_count(0)) == 27
        session.push_wfc(0, psi)
        impl = session._impl
        version = int(wfc_version_of(impl, 0))
        psinkr_base = _psinkr_count(session, 0, 0, version)  # 预热当前 tag 读基线
        species = np.zeros(1, dtype=np.int32)
        operand = np.ascontiguousarray(impl._wave_operand(0, operand0))
        baseline = _rpc_counts(session)
        kb_out = _box_call(session, ops.OP_BOX_KB_UNIFORM, [0, operand, species])
        vloc_out = _box_call(session, ops.OP_BOX_VLOC_SR, [0, operand])
        _zero_fetch_delta(session, baseline)
        assert _psinkr_count(session, 0, 0, version) == psinkr_base, ranks
        for name, got, ref in (("kb", kb_out, kb_ref), ("vloc", vloc_out, vloc_ref)):
            assert got.shape == ref.shape
            diff = float(np.linalg.norm(got - ref)) / max(float(np.linalg.norm(ref)), 1e-30)
            assert diff <= CROSS_REL_TOL, (name, ranks, diff)
        # 同会话同参数重复调用逐位一致（固定进程数确定）
        assert np.array_equal(kb_out, _box_call(session, ops.OP_BOX_KB_UNIFORM, [0, operand, species])), ranks
        assert np.array_equal(vloc_out, _box_call(session, ops.OP_BOX_VLOC_SR, [0, operand])), ranks
        # 同 operand、wfc 换成不同内容 ⇒ 域叶输出逐位同（不读 session.wfc）
        session.push_wfc(0, other)
        version = int(wfc_version_of(impl, 0))
        psinkr_base = _psinkr_count(session, 0, 0, version)  # 新 tag 预热基线
        operand_same = np.ascontiguousarray(impl._wave_operand(0, operand0))
        fallback_kb = _box_call(session, ops.OP_BOX_KB_UNIFORM, [0, operand_same, species])
        fallback_vloc = _box_call(session, ops.OP_BOX_VLOC_SR, [0, operand_same])
        assert np.array_equal(kb_out, fallback_kb), ranks
        assert np.array_equal(vloc_out, fallback_vloc), ranks
        assert _psinkr_count(session, 0, 0, version) == psinkr_base, ranks
        # 属主分治部分和浮点求和序随进程数变化，跨进程数按 ADR-0085 D6 用 CROSS_REL_TOL
        if ranks != 1:
            with _mpi_session(1) as serial_session:
                _setup(serial_session, upf)
                serial_session.push_wfc(0, psi)
                serial_operand = np.ascontiguousarray(
                    serial_session._impl._wave_operand(0, operand0)
                )
                serial_kb = _box_call(
                    serial_session, ops.OP_BOX_KB_UNIFORM,
                    [0, serial_operand, species],
                )
                serial_vloc = _box_call(serial_session, ops.OP_BOX_VLOC_SR, [0, serial_operand])
            for name, got, ref in (("kb", kb_out, serial_kb), ("vloc", vloc_out, serial_vloc)):
                assert (diff := float(np.linalg.norm(got - ref)) / max(float(np.linalg.norm(ref)), 1e-30)) <= CROSS_REL_TOL, (name, ranks, diff)


@pytest.mark.parametrize("ranks", [1, 2, 4])
def test_mpi_box_leaf_domain_operand_only_and_no_psinkr(ranks: int) -> None:
    """operand ≠ 驻留 wfc：域叶只消费 coefficients，不消费 psinkr、不读 session.wfc（增量严格 0）。"""
    from adm.rpc import ops
    from adm.session._psinkr import wfc_version_of

    upf = read_upf(UPF_PATH)
    wfc = _psi_seed(7, 27)
    operand_a = np.ascontiguousarray(_psi_seed(41, 27)[:1, :])
    operand_b = np.ascontiguousarray(_psi_seed(43, 27)[1:2, :])
    for row in (operand_a, operand_b):
        assert not np.array_equal(row[0], wfc[0])
        assert not np.array_equal(row[0], wfc[1])
    kb_ref = _threads_box_act(upf, wfc, operand_a, "kb", "box_uniform")
    vloc_ref = _threads_box_act(upf, wfc, operand_b, "vloc_sr", "box_uniform")

    with _mpi_session(ranks) as session:
        _setup(session, upf)
        session.push_wfc(0, wfc)
        impl = session._impl
        version = int(wfc_version_of(impl, 0))
        species = np.zeros(1, dtype=np.int32)
        operand_wave_a = np.ascontiguousarray(impl._wave_operand(0, operand_a))
        operand_wave_b = np.ascontiguousarray(impl._wave_operand(0, operand_b))
        # 预热当前 tag 读基线：域叶只消费 coefficients，psinkr 计数增量严格 0
        psinkr_base = _psinkr_count(session, 0, 0, version)
        baseline = _rpc_counts(session)
        kb_out = _box_call(session, ops.OP_BOX_KB_UNIFORM, [0, operand_wave_a, species])
        vloc_out = _box_call(session, ops.OP_BOX_VLOC_SR, [0, operand_wave_b])
        _zero_fetch_delta(session, baseline)
        assert _psinkr_count(session, 0, 0, version) == psinkr_base, ranks
        for name, got, ref in (("kb", kb_out, kb_ref), ("vloc", vloc_out, vloc_ref)):
            assert got.shape == ref.shape
            assert np.all(np.isfinite(got))
            diff = float(np.linalg.norm(got - ref)) / max(float(np.linalg.norm(ref)), 1e-30)
            assert diff <= CROSS_REL_TOL, (name, ranks, diff)
        # 同会话同参数重复调用逐位一致（固定进程数确定）
        assert np.array_equal(kb_out, _box_call(session, ops.OP_BOX_KB_UNIFORM, [0, operand_wave_a, species])), ranks
        assert np.array_equal(vloc_out, _box_call(session, ops.OP_BOX_VLOC_SR, [0, operand_wave_b])), ranks
        # 属主分治部分和浮点求和序随进程数变化，跨进程数按 ADR-0085 D6 用 CROSS_REL_TOL
        if ranks != 1:
            with _mpi_session(1) as serial_session:
                _setup(serial_session, upf)
                serial_session.push_wfc(0, wfc)
                serial_impl = serial_session._impl
                serial_a = np.ascontiguousarray(serial_impl._wave_operand(0, operand_a))
                serial_b = np.ascontiguousarray(serial_impl._wave_operand(0, operand_b))
                serial_kb = _box_call(
                    serial_session, ops.OP_BOX_KB_UNIFORM, [0, serial_a, species]
                )
                serial_vloc = _box_call(serial_session, ops.OP_BOX_VLOC_SR, [0, serial_b])
            for name, got, ref in (("kb", kb_out, serial_kb), ("vloc", vloc_out, serial_vloc)):
                assert (diff := float(np.linalg.norm(got - ref)) / max(float(np.linalg.norm(ref)), 1e-30)) <= CROSS_REL_TOL, (name, ranks, diff)


@pytest.mark.parametrize("ranks", [1, 2])
def test_mpi_box_leaf_domain_ambiguous_wfc_no_psinkr(ranks: int) -> None:
    """多带歧义 wfc：域叶只消费 coefficients，不消费 psinkr、不读 session.wfc；换 wfc 逐位同。"""
    from adm.rpc import ops
    from adm.session._psinkr import wfc_version_of

    upf = read_upf(UPF_PATH)
    row = np.ascontiguousarray(_psi_seed(53, 27)[:1, :])
    ambiguous = np.ascontiguousarray(np.vstack([row, row]), dtype=np.complex128)
    kb_ref = _threads_box_act(upf, ambiguous, row, "kb", "box_uniform")

    with _mpi_session(ranks) as session:
        _setup(session, upf)
        session.push_wfc(0, ambiguous)
        impl = session._impl
        version = int(wfc_version_of(impl, 0))
        species = np.zeros(1, dtype=np.int32)
        operand = np.ascontiguousarray(impl._wave_operand(0, row))
        psinkr_base = _psinkr_count(session, 0, 0, version)  # 预热当前 tag 读基线
        kb_out = _box_call(session, ops.OP_BOX_KB_UNIFORM, [0, operand, species])
        assert _psinkr_count(session, 0, 0, version) == psinkr_base, ranks
        diff = float(np.linalg.norm(kb_out - kb_ref)) / max(float(np.linalg.norm(kb_ref)), 1e-30)
        assert diff <= CROSS_REL_TOL, (ranks, diff)
        other = _psi_seed(61, 27)
        assert not np.array_equal(other, ambiguous)
        session.push_wfc(0, other)
        version = int(wfc_version_of(impl, 0))
        psinkr_base = _psinkr_count(session, 0, 0, version)  # 新 tag 预热基线
        kb_other = _box_call(session, ops.OP_BOX_KB_UNIFORM, [0, operand, species])
        assert np.array_equal(kb_out, kb_other), ranks
        assert _psinkr_count(session, 0, 0, version) == psinkr_base, ranks


# ---- wave-23/C11：vloc_sr 局部容量复用回归（same-P 重复 / 空 owned / s=1,2 / 对齐与非对齐 / 守卫）


@pytest.mark.parametrize("refine", [None, 2])
@pytest.mark.parametrize("ranks", [1, 2, 4])
def test_mpi_vloc_sr_same_ranks_repeat_bitwise(ranks: int, refine: int | None) -> None:
    """同一 rank 数重复建立会话，vloc_sr 表达式 act 逐位可复现（s=1 与 s=2）。"""
    upf = read_upf(UPF_PATH)
    psi = _psi(27)
    outcomes: list[np.ndarray] = []
    for _repeat in range(2):
        with _mpi_session(ranks) as session:
            _setup(session, upf, refine)
            _only_box_expression(session, "vloc_sr_box", "vloc_sr", "box_uniform")
            outcome = _act(session, psi)
            assert np.all(np.isfinite(outcome))
            assert float(np.linalg.norm(outcome)) > 0.0
            outcomes.append(outcome)
    assert np.array_equal(outcomes[0], outcomes[1]), (ranks, refine)


@pytest.mark.parametrize("ranks", [2, 4])
def test_mpi_vloc_sr_empty_owned_rank_matches_serial(ranks: int) -> None:
    """nbox < P（本 fixture nbox=1）⇒ 空 owned 区间 rank 仍与 P=1 逐位相等。"""
    upf = read_upf(UPF_PATH)
    psi = _psi(27)
    with _mpi_session(ranks) as session:
        _setup(session, upf)
        descriptor = session.box_rank_descriptor()
        assert int(descriptor["nbox"]) == 1
        ranges = [tuple(int(v) for v in row) for row in descriptor["owned_ranges"]]
        assert any(begin == stop for begin, stop in ranges), (ranks, ranges)
        _only_box_expression(session, "vloc_sr_box", "vloc_sr", "box_uniform")
        outcome = _act(session, psi)
        assert np.all(np.isfinite(outcome))
    with _mpi_session(1) as serial_session:
        _setup(serial_session, upf)
        _only_box_expression(serial_session, "vloc_sr_box", "vloc_sr", "box_uniform")
        serial = _act(serial_session, psi)
    assert np.array_equal(outcome, serial), ranks


@pytest.mark.parametrize("ranks", [1, 2])
def test_mpi_vloc_sr_aligned_and_unaligned_paths(ranks: int) -> None:
    """节点对齐走 gather，非节点（origin 平移）走 upload；两路均与 threads ≤1e-12。"""
    upf = read_upf(UPF_PATH)
    psi = _psi(27)
    with _threads_session() as session:
        _setup(session, upf)
        assert session.box_cache_descriptor()["stencil_grid_node_aligned"] is True
        _only_box_expression(session, "vloc_sr_box", "vloc_sr", "box_uniform")
        reference_aligned = _act(session, psi)
    with _mpi_session(ranks) as session:
        _setup(session, upf)
        assert session.box_cache_descriptor()["stencil_grid_node_aligned"] is True
        _only_box_expression(session, "vloc_sr_box", "vloc_sr", "box_uniform")
        outcome_aligned = _act(session, psi)
    diff_aligned = float(np.linalg.norm(outcome_aligned - reference_aligned)) / float(
        np.linalg.norm(reference_aligned)
    )
    assert diff_aligned <= CROSS_REL_TOL, (ranks, "aligned", diff_aligned)

    with _threads_session() as session:
        _setup(session, upf)
        session.push_box_grid_origin(np.asarray(session.box_grid_origin()) + 0.13)
        init_box_cache(session, [upf])
        assert session.box_cache_descriptor()["stencil_grid_node_aligned"] is False
        _only_box_expression(session, "vloc_sr_box", "vloc_sr", "box_uniform")
        reference_unaligned = _act(session, psi)
    with _mpi_session(ranks) as session:
        _setup(session, upf)
        session.push_box_grid_origin(np.asarray(session.box_grid_origin()) + 0.13)
        init_box_cache(session, [upf])
        assert session.box_cache_descriptor()["stencil_grid_node_aligned"] is False
        _only_box_expression(session, "vloc_sr_box", "vloc_sr", "box_uniform")
        outcome_unaligned = _act(session, psi)
    assert np.all(np.isfinite(outcome_unaligned))
    diff_unaligned = float(np.linalg.norm(outcome_unaligned - reference_unaligned)) / float(
        np.linalg.norm(reference_unaligned)
    )
    assert diff_unaligned <= CROSS_REL_TOL, (ranks, "unaligned", diff_unaligned)


@pytest.mark.parametrize("ranks", [1, 2])
def test_mpi_vloc_sr_requires_box_cache_guard(ranks: int) -> None:
    """缺 PREPARE_BOX_CACHE 的 setup 链：BOX_VLOC_SR 显式 0x0100 拒绝，连接仍可用。"""
    from adm.rpc import ops

    upf = read_upf(UPF_PATH)
    with _mpi_session(ranks) as session:
        angular = np.array([0, 1], dtype=np.int32)
        mesh_size = int(np.asarray(upf["mesh"]["r"]).size)
        session.setup((np.eye(3) * LATTICE).ravel(), CUTOFF, np.zeros((1, 3)))
        session.allocate_eigensolve(2, 2)
        session.allocate_kb(angular, 1)
        session.allocate_potential()
        session.allocate_forces(
            1, [angular], [mesh_size], np.array([0], dtype=np.uint8),
            np.zeros(1, dtype=np.int32), 4.0,
        )
        init_gplusk_ekin_kb(
            session, [upf], np.zeros(1, dtype=np.int32), POSITIONS, np.zeros((1, 3))
        )
        set_positions_charges(session, POSITIONS, np.array([4.0]))
        session.allocate_boxes(
            np.array([RC]),
            eta=15.0,
            spherical_radial_order=SPHERICAL_RADIAL,
            spherical_angular_order=SPHERICAL_ANGULAR,
        )
        session.init_box_rank_plan()
        impl = session._impl
        ng = int(session.wave_count(0))
        operand = np.ascontiguousarray(impl._wave_operand(0, np.zeros((1, ng), np.complex128)))
        status, reply, message = impl._call(ops.OP_BOX_VLOC_SR, [0, operand])
        assert status == 0x0100, (ranks, hex(status), message)
        assert reply == []
        assert int(session.nk) == 1

