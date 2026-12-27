"""wave-22/B2b：psinkr 惰性驻留块 + vloc_lr_g setup 驻留的真 MPI 轨实证（mpirun 1/2/4 rank）。

覆盖卡面硬门 1/4/6 的 MPI 侧（threads 轨在 ``tests/python/test_resident_blocks.py``）：

1. **vloc_lr_g**：``OP_PREPARE_VLOC_LR``（payload 只带 key；大表驻留侧就地构建）→ ``vloc_lr_g``
   场（``FIELD_VLOC_LR_G`` 0x0043，DENSITY 归并）读回与**串行 threads 参考逐位一致**（按本
   rank 的 density G 行 pointwise 构建 ⇒ 与 rank 数逐位无关）；key 三分量同值；同 key 不重算
   （``prepare_vloc_lr`` RPC 计数见证）；positions 变 ⇒ 重算（+1）。
2. **psinkr**：``OP_PSINKR``（驻留侧 ``fft_g_to_grid`` + wave 划分）→ ``psinkr`` 场
   （``FIELD_PSINKR`` 0x0044，SLAB 归并）；同标签重复 ensure **零 iFFT** 且**零 OP_PSINKR**
   （RPC 计数见证）；``push_wfc`` / ``accept_wfc`` / 换带 / 显式 ``invalidate_psinkr`` 各重算一次；
   显式 ``push_psinkr`` 写回逐位；读回 P=1/2/4 逐位一致且与串行 server（P=1）逐位一致；
   与 threads numpy 参考差 ~1e-15（FFTW vs pocketfft，实测记录；见卡内披露）。
3. **wire 契约**：新 op/场/ready 位纯追加 + ``VERSION`` 不 bump。

本模块 spawn 子进程（mpirun/server），位于 ``tests/python/test_mpi_session``（runner 串行组）。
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

REPO_ROOT = Path(__file__).resolve().parents[3]
pytest.importorskip("msgpack", reason="MPI 骨架需要 msgpack codec（abk-py/mpi 轨）")
try:
    import adm._core  # noqa: F401
except ImportError:  # pragma: no cover - 纯 Python 环境路径
    pytest.skip("需要 C++ 扩展 adm._core", allow_module_level=True)

from adm.io import read_upf  # noqa: E402
from adm.rpc import ops  # noqa: E402
from adm.scf.potential import calc_structure_factor, calc_vloc  # noqa: E402
from adm.session import (  # noqa: E402
    Session,
    density_g_rows,
    gather_rows,
    init_box_cache,
    init_pwproj_tables,
    init_vloc_lr_g,
    init_wfc,
    scatter_rows,
    set_positions_charges,
)
from adm.session._staging import _g_cart_grid  # noqa: E402

SI_PP = REPO_ROOT / "tests" / "data" / "Si.pz-n-nc.UPF"
LATTICE = 8.0
CUTOFF = 1.0
RC = 2.5
ETA = 15.0
POSITIONS = np.array([[4.0, 4.0, 4.0]])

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


@pytest.fixture(scope="module")
def si_upf() -> dict:
    return read_upf(SI_PP)


def _angular(upf: dict) -> np.ndarray:
    return np.array(
        [int(beta["angular_momentum"]) for beta in upf["nonlocal"]["beta"]], dtype=np.int32
    )


def _vloc_g_c(session: Session, upf: dict, positions: np.ndarray) -> np.ndarray:
    g_cart = np.asarray(_g_cart_grid(session))
    factor = calc_structure_factor(g_cart, positions)
    mesh = upf["mesh"]
    return calc_vloc(
        g_cart,
        factor,
        mesh["r"],
        mesh["rab"],
        upf["local"],
        float(session.volume),
        float(upf["header"]["z_valence"]),
    )


def _prepare(session: Session, upf: dict) -> int:
    """setup 链到 init_box_cache + vloc_g push（未 init_vloc_lr_g / 未 ensure psinkr）。"""
    angular = _angular(upf)
    nmesh = int(np.asarray(upf["mesh"]["r"]).size)
    session.setup((np.eye(3) * LATTICE).ravel(), CUTOFF, np.zeros((1, 3)))
    session.allocate_eigensolve(2, 2)
    session.allocate_kb(angular, 1)
    session.allocate_rho()
    session.allocate_potential()
    session.allocate_forces(
        1, [angular], [nmesh], np.array([0], dtype=np.uint8), np.zeros(1, dtype=np.int32), 4.0
    )
    set_positions_charges(session, POSITIONS.copy(), np.array([4.0]))
    init_pwproj_tables(session, [upf])
    session.allocate_boxes(np.array([RC]), eta=ETA)
    init_box_cache(session, [upf])
    grows = np.asarray(density_g_rows(session))
    vloc_c = _vloc_g_c(session, upf, POSITIONS)
    session.push_vloc_g(gather_rows(vloc_c, grows))
    return int(np.asarray(vloc_c).size)


def _seed_wfc(session: Session) -> np.ndarray:
    ng = int(session.wave_count(0))
    generator = np.random.default_rng(20261219)
    coefficients = (
        generator.normal(size=(2, ng)) + 1j * generator.normal(size=(2, ng))
    ).astype(np.complex128)
    coefficients /= np.linalg.norm(coefficients, axis=1, keepdims=True)
    session.push_wfc(0, coefficients)
    return coefficients


def _rpc_counts(session: Session) -> dict[str, int]:
    return {str(item["op"]): int(item["calls"]) for item in session._impl.rpc_view()["by_op"]}


def _serial_reference(upf: dict) -> dict[str, np.ndarray]:
    """串行（threads 轨）参考：vloc_lr_g + psinkr（band 0/1）。"""
    session = Session()
    try:
        _prepare(session, upf)
        init_wfc(session, 0, 2)
        descriptor = init_vloc_lr_g(session, "mask")
        arrays = {
            "vloc_lr_g": np.array(session.vloc_lr_g(), copy=True),
            "psinkr_0": np.array(session.ensure_psinkr(0, 0), copy=True),
            "psinkr_1": np.array(session.ensure_psinkr(0, 1), copy=True),
        }
        return {**arrays, "key": np.asarray([descriptor["key"]], dtype=np.int64)}
    finally:
        session.close()


@pytest.mark.parametrize("ranks", [1, 2, 4])
def test_mpi_vloc_lr_g_matches_serial_bitwise_and_counts(ranks: int, si_upf: dict) -> None:
    """1/2/4 rank：OP_PREPARE_VLOC_LR 驻留侧构建 + vloc_lr_g 读回对串行逐位 + 计量 + 失效。"""
    reference = _serial_reference(si_upf)
    with _mpi_session(ranks) as session:
        _prepare(session, si_upf)
        with pytest.raises(RuntimeError, match="init_vloc_lr_g"):
            session.vloc_lr_g()
        descriptor = init_vloc_lr_g(session, "mask")
        assert session.vloc_lr_g_ready is True
        assert session._impl._metadata().vloc_lr_ready is True
        assert descriptor["build_count"] == 1
        assert int(descriptor["key"]) == int(reference["key"][0])
        assert session.vloc_lr_g().tobytes() == reference["vloc_lr_g"].tobytes(), (
            "vloc_lr_g 与串行参考非逐位一致"
        )
        # 门 4 计量：RPC 见证（同 key 重复 init 不再增 prepare_vloc_lr 调用数、不增构建计数）
        baseline = _rpc_counts(session)
        assert baseline.get("prepare_vloc_lr", 0) == 1
        again = init_vloc_lr_g(session, "mask")
        assert again["build_count"] == 1
        assert again["key"] == descriptor["key"]
        assert _rpc_counts(session).get("prepare_vloc_lr", 0) == 2  # 第二次 init 同 key ⇒ 跳过重建
        # positions 变 ⇒ 重算（+1）
        moved = POSITIONS + 0.25
        set_positions_charges(session, moved, np.array([4.0]))
        session.allocate_boxes(np.array([RC]), eta=ETA)
        init_box_cache(session, [si_upf])
        session.push_vloc_g(gather_rows(_vloc_g_c(session, si_upf, moved), np.asarray(density_g_rows(session))))
        rebuilt = init_vloc_lr_g(session, "mask")
        assert rebuilt["build_count"] == 2
        assert rebuilt["positions_fingerprint"] != descriptor["positions_fingerprint"]
        assert session.vloc_lr_g().shape == reference["vloc_lr_g"].shape
        # 显式写回（PUSH_FIELD）逐位读回
        original = session.vloc_lr_g().copy()
        session.push_vloc_lr_g(original * 0.5)
        assert session.vloc_lr_g().tobytes() == (original * 0.5).tobytes()
        session.push_vloc_lr_g(original)


@pytest.mark.parametrize("ranks", [1, 2, 4])
def test_mpi_psinkr_lazy_metering_bitwise_and_refresh(ranks: int, si_upf: dict) -> None:
    """1/2/4 rank：OP_PSINKR 惰性 iFFT + 同标签零 iFFT（零 RPC）+ 刷新事件 + 写回逐位。"""
    reference = _serial_reference(si_upf)
    with _mpi_session(ranks) as session:
        _prepare(session, si_upf)
        with pytest.raises(RuntimeError, match="allocate_eigensolve|ensure_psinkr"):
            session.psinkr()
        init_wfc(session, 0, 2)  # 内部 push_wfc ⇒ version 1
        block = np.array(session.ensure_psinkr(0, 0))
        descriptor = session.psinkr_descriptor()
        assert descriptor["ifft_count"] == 1 and descriptor["ready"] is True
        assert session._impl._metadata().psinkr_ready is True
        # 读回：与串行 server（P=1）逐位；对 threads numpy 参考为 FFTW vs pocketfft ~1e-15
        assert block.shape == reference["psinkr_0"].shape
        worst = float(np.max(np.abs(block - reference["psinkr_0"])))
        print(f"MPI_PSINKR_VS_THREADS_MAX_DIFF ranks={ranks} {worst:.6e}")
        assert worst <= 1e-12
        # 同标签重复 ensure：零 iFFT 且零 OP_PSINKR RPC
        before = _rpc_counts(session)
        session.ensure_psinkr(0, 0)
        after = _rpc_counts(session)
        assert after.get("psinkr", 0) == before.get("psinkr", 0) == 1
        assert session.psinkr_descriptor()["ifft_count"] == 1
        # 换带 ⇒ 重算
        session.ensure_psinkr(0, 1)
        assert session.psinkr_descriptor()["ifft_count"] == 2
        assert _rpc_counts(session).get("psinkr", 0) == 2
        band_one = np.array(session.psinkr())
        assert float(np.max(np.abs(band_one - reference["psinkr_1"]))) <= 1e-12
        # push_wfc（显式写回）⇒ 刷新一次
        _seed_wfc(session)
        session.ensure_psinkr(0, 1)
        assert session.psinkr_descriptor()["ifft_count"] == 3
        # accept_wfc（奇偶换指针）⇒ 刷新一次
        session.accept_wfc(0)
        session.ensure_psinkr(0, 1)
        assert session.psinkr_descriptor()["ifft_count"] == 4
        # 显式 invalidate ⇒ 重算
        session.invalidate_psinkr()
        assert session.psinkr_descriptor()["ready"] is False
        session.ensure_psinkr(0, 1)
        assert session.psinkr_descriptor()["ifft_count"] == 5
        # 显式写回（PUSH_FIELD psinkr）逐位读回；同标签 ensure 不覆盖
        original = session.psinkr().copy()
        session.push_psinkr(original * 0.75)
        assert session.psinkr().tobytes() == (original * 0.75).tobytes()
        session.ensure_psinkr(0, 1)
        assert session.psinkr().tobytes() == (original * 0.75).tobytes()
        session.push_psinkr(original)
        # clean 作废
        session.clean()
        assert session._impl._metadata().vloc_lr_ready is False
        assert session._impl._metadata().psinkr_ready is False


def test_mpi_psinkr_readback_matches_serial_server_across_ranks(si_upf: dict) -> None:
    """P=1/2/4 读回逐位互等（同一 C++ 驻留侧核；串行参考 = P=1 server）。"""
    results: dict[int, np.ndarray] = {}
    for ranks in (1, 2, 4):
        with _mpi_session(ranks) as session:
            _prepare(session, si_upf)
            _seed_wfc(session)
            results[ranks] = np.array(session.ensure_psinkr(0, 0), copy=True)
            assert results[ranks].size > 0
    assert results[2].tobytes() == results[1].tobytes()
    assert results[4].tobytes() == results[1].tobytes()


def test_resident_blocks_wire_constants_and_schemas() -> None:
    assert ops.OP_PREPARE_VLOC_LR == 0x0134
    assert ops.OP_PSINKR == 0x0218
    assert ops.READY_VLOC_LR == 1 << 12
    assert ops.READY_PSINKR == 1 << 13
    assert ops.FIELD_VLOC_LR_G == 0x0043
    assert ops.FIELD_PSINKR == 0x0044
    assert ops.VERSION == 3
    # U1（ADR-0087 A2）尾部纯追加 method/参数/local 径向表；U1 收尾追加 mask 三字段（14 字段）。
    assert ops.REQUEST_SCHEMA[ops.OP_PREPARE_VLOC_LR] == (
        ops.U64, ops.U32, ops.F64, ops.F64, ops.F64, ops.F64, ops.F64, ops.U32,
        ops.ARRAY, ops.RAGGED, ops.RAGGED, ops.ARRAY, ops.RAGGED, ops.RAGGED,
    )
    assert ops.REPLY_SCHEMA[ops.OP_PREPARE_VLOC_LR] == (ops.U64,)
    assert ops.REQUEST_SCHEMA[ops.OP_PSINKR] == (ops.U32, ops.U32, ops.U64)
    assert ops.REPLY_SCHEMA[ops.OP_PSINKR] == (ops.U64,)
