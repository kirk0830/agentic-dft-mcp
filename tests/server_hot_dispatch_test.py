"""Stage M 热点原语 dispatch 集成测试（M2c 卡：九个热点 op + None 哨兵 + 语义校验镜像 +
FETCH_METADATA 15 字段）。

覆盖：热点 op 的就绪门（`HOT_STATUS_NOT_READY`）、逐项语义校验镜像（`HOT_STATUS_BAD_REQUEST`，
对照 `bindings/binding_kernels.cpp` 的 E1/E2/E3/E4/H2/R2/P3/P4/P5/G2/G3/G6/G7/F2–F6）、None
哨兵驻留默认 vs 显式数组两路径、核状态原样透传（与 threads 轨参考逐项对齐）、wire 层 dtype 不符
→ ERROR + ABORT、FETCH_METADATA 15 字段与 threads 参考一致 + P=2/4 的 rank 布局 allgather
不变量、P=1 时 MPI 与 serial 二进制逐位一致、P>1 的显式 per-rank 操作数确定性拒绝。

诚实边界：本卡尚**无法**做「热点 op 结果 vs Python 参考的数值容差」比较——驻留 cache
（kinetic/g_shifted/kb/wfc/rho/potential staging）在 client 侧 Python 填充，而搬运这些场的
PUSH_FIELD/FETCH_FIELD 属 M2d（当前 UNSUPPORTED）。故此刻可观测数值恒为零（见
`test_hot_kernel_status_matches_threads_reference` 的零态对照），容差比较待 M2d。

harness（`_spawn` / `_connect` / `_call` / 生命周期助手 / `server_serial` fixture / 几何常量）
复用姊妹模块 `tests/server_integration_test.py`（模块化拆分见 ADR-0028 代码行硬门）。
"""

from __future__ import annotations

import os
import shutil
import socket
import sys
import tempfile
from contextlib import closing
from pathlib import Path

import numpy as np
import pytest

TESTS_DIR = Path(__file__).resolve().parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

from abk import rpc  # noqa: E402
from server_integration_test import (  # noqa: E402
    ANGULAR,
    CUTOFF,
    EXPANSION,
    K_CART,
    LATTICE,
    MPI_CASE_SKIP,
    NATOM,
    NBAND,
    SERVER_BIN,
    _call,
    _connect,
    _expect_lifecycle,
    _hello,
    _ping,
    _recv,
    _spawn,
    _terminate,
    _wait_exit,
    _shutdown,
    server_serial,
)

#: serial（`-DABK_HAS_MPI=OFF`）二进制：P=1 时与 MPI 二进制逐位比对用（未设则 skip）。
SERIAL_BIN = (
    Path(os.environ["ABK_SERVER_BIN_SERIAL"]) if os.environ.get("ABK_SERVER_BIN_SERIAL") else None
)

pytestmark = pytest.mark.skipif(
    not SERVER_BIN.exists(), reason=f"server 二进制缺失：{SERVER_BIN}（见姊妹模块 docstring）"
)

from server_hot_support import (  # noqa: E402
    EXPECT_NG_DENSITY,
    EXPECT_NG_W,
    EXPECT_NGRID,
    EXPECT_NPLANE,
    EXPECT_VOLUME,
    HOT_STATUS_BAD_REQUEST,
    HOT_STATUS_NOT_READY,
    METADATA_KEYS,
    REFERENCE_SKIP,
    _complex,
    _eigensolve_fields,
    _expect_hot,
    _forces_fields,
    _full_prepare,
    _hot_call,
    _hot_script,
    _metadata,
    _normalize,
    _reference_session,
    _rho_fields,
)

# ---- M2c 门 1：就绪门（HOT_STATUS_NOT_READY）与 ready_mask 逐位 ---------------------------


def test_hot_ops_not_ready_before_prepare(server_serial) -> None:
    """只 INIT（未 SETUP/PREPARE）⇒ 九个热点 op 全走 0x0100；ready_mask 全 0。"""
    process, socket_path, log = server_serial
    with closing(_connect(socket_path)) as client:
        _hello(client, expect_nrank=1)
        _expect_lifecycle(client, rpc.ops.OP_INIT, [1])
        assert _metadata(client)["ready_mask"] == 0
        for op, fields in (
            (rpc.ops.OP_EIGENSOLVE, _eigensolve_fields()),
            (rpc.ops.OP_HPSI, [0, None, None]),
            (rpc.ops.OP_RAYLEIGH_RITZ, [0, NBAND]),
            (rpc.ops.OP_ACCEPT_WFC, [0]),
            (rpc.ops.OP_RHO_FROM_WFC, _rho_fields()),
            (rpc.ops.OP_POTENTIAL_GRID, []),
            (rpc.ops.OP_GRID_TO_G, [None, None]),
            (rpc.ops.OP_G_TO_GRID, [None, None]),
            (rpc.ops.OP_FORCES, _forces_fields()),
        ):
            _expect_hot(client, op, fields, HOT_STATUS_NOT_READY, what=f"{op:#x} 未 SETUP")
        # SETUP 后 FFT/几何类 op 可用，但依赖 prepare 的组仍拒绝。
        _expect_lifecycle(client, rpc.ops.OP_SETUP, [LATTICE, CUTOFF, K_CART])
        meta = _metadata(client)
        assert meta["ready_mask"] == rpc.ops.READY_SETUP
        assert (meta["ngrid_x"], meta["ngrid_y"], meta["ngrid_z"]) == EXPECT_NGRID
        assert meta["volume"] == EXPECT_VOLUME
        assert meta["nplane_local"] == EXPECT_NPLANE
        assert meta["ng_local_density"] == EXPECT_NG_DENSITY
        assert meta["nk"] == 1
        _expect_hot(client, rpc.ops.OP_EIGENSOLVE, _eigensolve_fields(), HOT_STATUS_NOT_READY)
        _expect_hot(client, rpc.ops.OP_RHO_FROM_WFC, _rho_fields(), HOT_STATUS_NOT_READY)
        _expect_hot(client, rpc.ops.OP_POTENTIAL_GRID, [], HOT_STATUS_NOT_READY)
        _expect_hot(client, rpc.ops.OP_FORCES, _forces_fields(), HOT_STATUS_NOT_READY)
        # 显式数组走 FFT：不依赖任何 PREPARE_*，SETUP 后即可（None 默认视图才依赖 PREPARE_RHO）。
        slab = meta["nplane_local"] * meta["ngrid_x"] * meta["ngrid_y"]
        _expect_hot(
            client,
            rpc.ops.OP_GRID_TO_G,
            [_complex((slab,)), _complex((EXPECT_NG_DENSITY,))],
            what="GRID_TO_G 显式数组（SETUP 后）",
        )
        _expect_lifecycle(client, rpc.ops.OP_PREPARE_EIGENSOLVE, [NBAND, EXPANSION])
        _expect_lifecycle(client, rpc.ops.OP_PREPARE_KB, [ANGULAR, NATOM])
        assert _metadata(client)["ready_mask"] == (
            rpc.ops.READY_SETUP | rpc.ops.READY_EIGENSOLVE | rpc.ops.READY_KB
        )
        _ping(client, token=1)
        _shutdown(client)
    assert _wait_exit(process, log) == 0


def test_hot_default_view_requires_prepare_rho(server_serial) -> None:
    """GRID_TO_G/G_TO_GRID 的 None 默认实空间视图 = rho_complex()，须先 PREPARE_RHO。"""
    process, socket_path, log = server_serial
    with closing(_connect(socket_path)) as client:
        _hello(client, expect_nrank=1)
        _expect_lifecycle(client, rpc.ops.OP_INIT, [1])
        _expect_lifecycle(client, rpc.ops.OP_SETUP, [LATTICE, CUTOFF, K_CART])
        _expect_hot(client, rpc.ops.OP_GRID_TO_G, [None, None], HOT_STATUS_NOT_READY)
        _expect_hot(client, rpc.ops.OP_G_TO_GRID, [None, None], HOT_STATUS_NOT_READY)
        _expect_lifecycle(client, rpc.ops.OP_PREPARE_RHO, [])
        _expect_hot(client, rpc.ops.OP_GRID_TO_G, [None, None], what="GRID_TO_G 默认视图")
        _expect_hot(client, rpc.ops.OP_G_TO_GRID, [None, None], what="G_TO_GRID 默认视图")
        _shutdown(client)
    assert _wait_exit(process, log) == 0


# ---- M2c 门 2：FETCH_METADATA 15 字段与 threads 轨参考逐项一致 --------------------------


@REFERENCE_SKIP
def test_metadata_matches_threads_reference(server_serial) -> None:
    """15 字段两侧一致：server（MPI/RPC 面）vs threads 轨（同一 C++ 核心的 in-process 面）。"""
    process, socket_path, log = server_serial
    reference = _reference_session()
    try:
        with closing(_connect(socket_path)) as client:
            _hello(client, expect_nrank=1)
            _full_prepare(client)
            meta = _metadata(client)
            assert meta["ngrid_x"] == reference.ngrid_x
            assert meta["ngrid_y"] == reference.ngrid_y
            assert meta["ngrid_z"] == reference.ngrid_z
            assert meta["volume"] == reference.volume
            assert meta["nk"] == reference.nk
            assert meta["nband"] == reference.nband
            assert meta["expansion"] == reference.expansion_factor
            assert meta["n_threads"] == reference.n_threads
            assert meta["nplane_local"] == reference.nplane_local
            assert meta["ng_local_density"] == reference.ng_local_density
            assert meta["natom"] == reference.forces_natom
            assert meta["nspecies"] == reference.forces_nspecies
            assert meta["ready_mask"] == (
                rpc.ops.READY_SETUP
                | rpc.ops.READY_EIGENSOLVE
                | rpc.ops.READY_KB
                | rpc.ops.READY_RHO
                | rpc.ops.READY_POTENTIAL
                | rpc.ops.READY_FORCES
            )
            rank_nplane = meta["rank_nplane"]
            wave_ngmax = meta["wave_ngmax"]
            assert rank_nplane.dtype == np.int32 and rank_nplane.shape == (1,)
            assert wave_ngmax.dtype == np.int32 and wave_ngmax.shape == (1,)
            # P=1 布局不变量：本 rank 独占全部 z-slab 与全部平面波。
            assert int(rank_nplane.sum()) == meta["ngrid_z"] == EXPECT_NGRID[2]
            assert int(rank_nplane[0]) == meta["nplane_local"]
            assert int(wave_ngmax.sum()) == int(reference.map_wave(0).ngmax) == EXPECT_NG_W
            _shutdown(client)
        assert _wait_exit(process, log) == 0
    finally:
        reference.clean()


@MPI_CASE_SKIP
@pytest.mark.parametrize("ranks", [2, 4])
def test_mpi_metadata_gathers_rank_layout(ranks: int) -> None:
    """P=2/4：rank_nplane / wave_ngmax 由既有 allgather 拼成 rank 序表，且覆盖全局量。"""
    directory = tempfile.mkdtemp(prefix="abk", dir="/tmp")
    process, socket_path, log = _spawn(directory, ranks=ranks)
    try:
        with closing(_connect(socket_path)) as client:
            _hello(client, expect_nrank=ranks)
            _full_prepare(client)
            meta = _metadata(client)
            rank_nplane = meta["rank_nplane"]
            wave_ngmax = meta["wave_ngmax"]
            assert rank_nplane.shape == (ranks,), rank_nplane
            assert wave_ngmax.shape == (ranks,), wave_ngmax
            # 全局标量与 P=1 相同（布局划分不改变几何/能带元数据）。
            assert (meta["ngrid_x"], meta["ngrid_y"], meta["ngrid_z"]) == EXPECT_NGRID
            assert meta["volume"] == EXPECT_VOLUME
            assert meta["nk"] == 1 and meta["nband"] == NBAND and meta["expansion"] == EXPANSION
            # 密度球按 rank 划分 ⇒ 本 rank 球长严格小于 P=1 的全局球长（每 rank 只持部分 z 层）。
            assert 0 < meta["ng_local_density"] < EXPECT_NG_DENSITY, meta["ng_local_density"]
            assert meta["natom"] == NATOM and meta["nspecies"] == 1
            assert meta["ready_mask"] & rpc.ops.READY_SETUP
            # 本 rank 视角 = rank 0（回复由 rank0 编码）：nplane_local 与表首项一致。
            assert int(meta["nplane_local"]) == int(rank_nplane[0])
            # z-slab 划分覆盖全部 ngrid_z 层，且每 rank 至少一层（setup 契约）。
            assert int(rank_nplane.sum()) == EXPECT_NGRID[2]
            assert bool(np.all(rank_nplane >= 1)), rank_nplane
            # 平面波按 rank 划分：本 rank 球长之和 = P=1 的全局球长。
            assert int(wave_ngmax.sum()) == EXPECT_NG_W, wave_ngmax
            assert bool(np.all(wave_ngmax >= 1)), wave_ngmax
            _shutdown(client)
        assert _wait_exit(process, log) == 0
    finally:
        _terminate(process)
        shutil.rmtree(directory, ignore_errors=True)


# ---- M2c 门 3：逐项语义校验镜像（HOT_STATUS_BAD_REQUEST） ------------------------------


def test_hot_validation_mirror(server_serial) -> None:
    """`bindings/binding_kernels.cpp` 的 value_error 逐项镜像 → 可恢复 0x0101。

    覆盖 E1/E2/E3/E4（nband/expansion/tol/max_iter）、R2、P3/P4/P5、G2/G3/G6/G7、
    F2/F3/F4/F5/F6；另含 ik 越界（0x0100）。
    """
    process, socket_path, log = server_serial
    with closing(_connect(socket_path)) as client:
        _hello(client, expect_nrank=1)
        _full_prepare(client)
        meta = _metadata(client)
        ng_w = int(meta["wave_ngmax"][0])
        slab = int(meta["nplane_local"]) * int(meta["ngrid_x"]) * int(meta["ngrid_y"])
        ng_density = int(meta["ng_local_density"])
        cases: list[tuple[str, int, list[object], int]] = [
            # ---- EIGENSOLVE（E1/E2/E3/E4 + ik 越界） --------------------------------
            ("E1 nband≠prepare", rpc.ops.OP_EIGENSOLVE,
             _eigensolve_fields(nband=NBAND + 1), HOT_STATUS_BAD_REQUEST),
            ("E2 expansion≠prepare", rpc.ops.OP_EIGENSOLVE,
             _eigensolve_fields(expansion=EXPANSION + 1), HOT_STATUS_BAD_REQUEST),
            ("E3 tol≤0", rpc.ops.OP_EIGENSOLVE,
             _eigensolve_fields(tolerance=0.0), HOT_STATUS_BAD_REQUEST),
            ("E4 max_iterations<1", rpc.ops.OP_EIGENSOLVE,
             _eigensolve_fields(iterations=0), HOT_STATUS_BAD_REQUEST),
            ("E ik 越界", rpc.ops.OP_EIGENSOLVE,
             _eigensolve_fields(ik=1), HOT_STATUS_NOT_READY),
            # ---- RAYLEIGH_RITZ（R2 + ik 越界） --------------------------------------
            ("R2 nband≠prepare", rpc.ops.OP_RAYLEIGH_RITZ,
             [0, NBAND + 1], HOT_STATUS_BAD_REQUEST),
            ("R ik 越界", rpc.ops.OP_RAYLEIGH_RITZ, [1, NBAND], HOT_STATUS_NOT_READY),
            # ---- ACCEPT_WFC（A1 + ik 越界） -----------------------------------------
            ("A ik 越界", rpc.ops.OP_ACCEPT_WFC, [1], HOT_STATUS_NOT_READY),
            # ---- HPSI（H2 形状） ---------------------------------------------------
            ("H2 psi 形状", rpc.ops.OP_HPSI,
             [0, _complex((NBAND, ng_w + 1)), None], HOT_STATUS_BAD_REQUEST),
            ("H2 result 形状", rpc.ops.OP_HPSI,
             [0, None, _complex((NBAND + 1, ng_w))], HOT_STATUS_BAD_REQUEST),
            # ---- RHO_FROM_WFC（P3/P4/P5 + ik 越界） --------------------------------
            ("P3 occupation 二维", rpc.ops.OP_RHO_FROM_WFC,
             _rho_fields(occupation=np.ones((1, NBAND), dtype=np.float64)), HOT_STATUS_BAD_REQUEST),
            ("P3 occupation 空", rpc.ops.OP_RHO_FROM_WFC,
             _rho_fields(occupation=np.zeros(0, dtype=np.float64)), HOT_STATUS_BAD_REQUEST),
            ("P4 nb_occ>nband", rpc.ops.OP_RHO_FROM_WFC,
             _rho_fields(occupation=np.ones(NBAND + 1, dtype=np.float64)), HOT_STATUS_BAD_REQUEST),
            ("P5 wfc 形状", rpc.ops.OP_RHO_FROM_WFC,
             _rho_fields(wfc=_complex((1, ng_w))), HOT_STATUS_BAD_REQUEST),
            ("P ik 越界", rpc.ops.OP_RHO_FROM_WFC, [1, None, np.ones(NBAND, dtype=np.float64)],
             HOT_STATUS_NOT_READY),
            # ---- GRID_TO_G / G_TO_GRID（G2/G3/G6/G7） ------------------------------
            ("G2 实空间元素数", rpc.ops.OP_GRID_TO_G,
             [_complex((slab + 1,)), _complex((ng_density,))], HOT_STATUS_BAD_REQUEST),
            ("G3 倒空间元素数", rpc.ops.OP_GRID_TO_G,
             [_complex((slab,)), _complex((ng_density + 1,))], HOT_STATUS_BAD_REQUEST),
            ("G6 倒空间元素数", rpc.ops.OP_G_TO_GRID,
             [_complex((ng_density + 1,)), _complex((slab,))], HOT_STATUS_BAD_REQUEST),
            ("G7 实空间元素数", rpc.ops.OP_G_TO_GRID,
             [_complex((ng_density,)), _complex((slab + 1,))], HOT_STATUS_BAD_REQUEST),
            # ---- FORCES（F2/F3/F4/F5/F6） -----------------------------------------
            ("F2 物种数", rpc.ops.OP_FORCES,
             _forces_fields(angular=[ANGULAR, ANGULAR]), HOT_STATUS_BAD_REQUEST),
            ("F3 presence 长度", rpc.ops.OP_FORCES,
             _forces_fields(presence=np.zeros(2, dtype=np.uint8)), HOT_STATUS_BAD_REQUEST),
            ("F4 species_index 长度", rpc.ops.OP_FORCES,
             _forces_fields(species_index=np.zeros(1, dtype=np.int32)), HOT_STATUS_BAD_REQUEST),
            ("F4 species_index 二维", rpc.ops.OP_FORCES,
             _forces_fields(species_index=np.zeros((1, NATOM), dtype=np.int32)),
             HOT_STATUS_BAD_REQUEST),
            ("F5 occupations 外长", rpc.ops.OP_FORCES,
             _forces_fields(occupations=[np.ones(NBAND), np.ones(NBAND)]),
             HOT_STATUS_BAD_REQUEST),
            ("F5 占据带数>nband", rpc.ops.OP_FORCES,
             _forces_fields(occupations=[np.ones(NBAND + 1)]), HOT_STATUS_BAD_REQUEST),
            ("F6 kweights 长度", rpc.ops.OP_FORCES,
             _forces_fields(kweights=np.ones(2, dtype=np.float64)), HOT_STATUS_BAD_REQUEST),
        ]
        for what, op, fields, expected in cases:
            _expect_hot(client, op, fields, expected, what=what)
        # 拒绝是**可恢复**的：会话仍可服务，且合法请求照常成功。
        _ping(client, token=2)
        _expect_hot(client, rpc.ops.OP_POTENTIAL_GRID, [], what="拒绝后 POTENTIAL_GRID 仍可用")
        _shutdown(client)
    assert _wait_exit(process, log) == 0


# ---- M2c 门 4：None 哨兵驻留默认 vs 显式数组两路径 -------------------------------------


def test_hot_none_and_explicit_paths(server_serial) -> None:
    """HPSI / RHO_FROM_WFC / GRID_TO_G / G_TO_GRID 的 None 默认视图与显式数组两路径都通。"""
    process, socket_path, log = server_serial
    with closing(_connect(socket_path)) as client:
        _hello(client, expect_nrank=1)
        _full_prepare(client)
        meta = _metadata(client)
        ng_w = int(meta["wave_ngmax"][0])
        slab = int(meta["nplane_local"]) * int(meta["ngrid_x"]) * int(meta["ngrid_y"])
        ng_density = int(meta["ng_local_density"])
        wave = _complex((NBAND, ng_w))
        grid = _complex((slab,))
        field_g = _complex((ng_density,))
        for what, fields in (
            ("HPSI None/None（wfc front → hpsi_apply）", [0, None, None]),
            ("HPSI 显式 psi", [0, wave, None]),
            ("HPSI 显式 result（临时缓冲）", [0, None, _complex((NBAND, ng_w))]),
            ("HPSI 双显式", [0, wave, _complex((NBAND, ng_w))]),
        ):
            _expect_hot(client, rpc.ops.OP_HPSI, fields, what=what)
        for what, fields in (
            ("RHO_FROM_WFC None（wfc 前 nb_occ 行）", _rho_fields()),
            ("RHO_FROM_WFC 显式 wfc", _rho_fields(wfc=wave)),
            ("RHO_FROM_WFC 单占据带", [0, None, np.ones(1, dtype=np.float64)]),
        ):
            _expect_hot(client, rpc.ops.OP_RHO_FROM_WFC, fields, what=what)
        for what, fields in (
            ("GRID_TO_G 双 None", [None, None]),
            ("GRID_TO_G 双显式", [grid, field_g]),
            ("GRID_TO_G 显式 grid + 默认 rho_g", [grid, None]),
            ("GRID_TO_G 默认 rho_complex + 显式 g", [None, field_g]),
        ):
            _expect_hot(client, rpc.ops.OP_GRID_TO_G, fields, what=what)
        for what, fields in (
            ("G_TO_GRID 双 None", [None, None]),
            ("G_TO_GRID 双显式", [field_g, grid]),
            ("G_TO_GRID 显式 g + 默认 rho_complex", [field_g, None]),
            ("G_TO_GRID 默认 rho_g + 显式 grid", [None, grid]),
        ):
            _expect_hot(client, rpc.ops.OP_G_TO_GRID, fields, what=what)
        _shutdown(client)
    assert _wait_exit(process, log) == 0


# ---- M2c 门 5：核状态原样透传（与 threads 轨参考逐项对齐） -------------------------------


@REFERENCE_SKIP
def test_hot_kernel_status_matches_threads_reference(server_serial) -> None:
    """零驻留态下各核的状态码与 threads 轨逐项相同（同一 C++ 核心，两轨行为一致）。

    诚实边界：此时驻留 cache 全零（client 侧填充靠 M2d 的 PUSH_FIELD），故可观测数值恒为
    零；本用例比对的是**状态码与形状**，数值容差比较待 M2d。
    """
    process, socket_path, log = server_serial
    reference = _reference_session()
    try:
        with closing(_connect(socket_path)) as client:
            _hello(client, expect_nrank=1)
            _full_prepare(client)
            ng_w = int(_metadata(client)["wave_ngmax"][0])
            # EIGENSOLVE：零 kinetic ⇒ 子空间不正定（DavidsonStatus.BAD_PARAM）。
            status, _values, message = _hot_call(client, rpc.ops.OP_EIGENSOLVE, _eigensolve_fields())
            ref_eig = reference.eigensolve(0, NBAND, 1e-8, 5, EXPANSION, 4)[0]
            assert status == int(ref_eig), (status, int(ref_eig), message)
            # RAYLEIGH_RITZ：hpsi_apply 未填 ⇒ 重叠矩阵不非负定。
            status, _values, message = _hot_call(
                client, rpc.ops.OP_RAYLEIGH_RITZ, [0, NBAND]
            )
            ref_rr = reference.rayleigh_ritz(0, NBAND)[0]
            assert status == int(ref_rr), (status, int(ref_rr), message)
            # FORCES：零态下两侧都 OK，且力为零。
            (force,) = _expect_hot(client, rpc.ops.OP_FORCES, _forces_fields())
            ref_status, ref_force = reference.forces(
                np.zeros(NATOM, dtype=np.int32),
                [ANGULAR],
                np.array([0], dtype=np.uint8),
                [np.ones(NBAND, dtype=np.float64)],
                np.ones(1, dtype=np.float64),
                1.0,
            )
            assert int(ref_status) == 0
            assert force.shape == (NATOM, 3) and force.dtype == np.float64
            assert np.array_equal(force, ref_force), (force, ref_force)
            # 其余核：两侧都成功（形状/状态一致）。
            _expect_hot(client, rpc.ops.OP_HPSI, [0, _complex((NBAND, ng_w)), None])
            _expect_hot(client, rpc.ops.OP_RHO_FROM_WFC, _rho_fields())
            _expect_hot(client, rpc.ops.OP_POTENTIAL_GRID, [])
            _expect_hot(client, rpc.ops.OP_ACCEPT_WFC, [0])
            reference.hpsi(
                0,
                np.zeros((NBAND, ng_w), dtype=np.complex128),
                np.zeros((NBAND, ng_w), dtype=np.complex128),
            )
            reference.rho_from_wfc(0, reference.wfc(0)[:NBAND], np.ones(NBAND, dtype=np.float64))
            reference.potential_grid()
            reference.accept_wfc(0)
            _shutdown(client)
        assert _wait_exit(process, log) == 0
    finally:
        reference.clean()


# ---- M2c 门 6：wire 层结构不符 → ERROR + ABORT（协议带，区别于语义带） -------------------


def test_hot_wire_dtype_mismatch_aborts(server_serial) -> None:
    """数组 dtype 与 op 契约不符（codec 允许、dispatch 拒绝）⇒ RpcProtocolError → ERROR + ABORT。"""
    process, socket_path, log = server_serial
    with closing(_connect(socket_path)) as client:
        _hello(client, expect_nrank=1)
        _full_prepare(client)
        payload = rpc.encode_payload(
            rpc.ops.OP_RHO_FROM_WFC, [0, None, np.ones(NBAND, dtype=np.int32)]
        )
        client.sendall(rpc.write_frame(rpc.ops.OP_RHO_FROM_WFC, payload))
        reply_op, error_payload = _recv(client)
        assert reply_op == rpc.ops.OP_ERROR
        status, message = rpc.decode_error(error_payload)
        assert status != 0 and message
    assert _wait_exit(process, log) != 0, "协议带失败应 ABORT 全 rank 非零退出"


# ---- M2c 门 7：P=1 时 MPI 二进制 vs serial 二进制逐位一致 --------------------------------


@MPI_CASE_SKIP
def test_serial_and_mpi_p1_transcripts_are_bitwise_equal() -> None:
    """同一请求脚本在 serial 与 `mpirun -n 1`（等价地：P=1 MPI 构建）上的回复逐位相同。"""
    if SERIAL_BIN is None or not SERIAL_BIN.exists():
        pytest.skip("需 ABK_SERVER_BIN_SERIAL 指向 serial（ABK_HAS_MPI=OFF）构建")
    transcripts: list[list[object]] = []
    for binary, ranks in ((SERVER_BIN, 1), (SERIAL_BIN, 1)):
        directory = tempfile.mkdtemp(prefix="abk", dir="/tmp")
        process, socket_path, log = _spawn(directory, ranks=ranks, binary=binary)
        try:
            with closing(_connect(socket_path)) as client:
                _hello(client, expect_nrank=1)
                _full_prepare(client)
                records: list[object] = []
                for op, fields in _hot_script(client):
                    status, values, message = _hot_call(client, op, fields)
                    records.append((op, status, _normalize(values), message))
                _shutdown(client)
            assert _wait_exit(process, log) == 0
        finally:
            _terminate(process)
            shutil.rmtree(directory, ignore_errors=True)
        transcripts.append(records)
    server_records, serial_records = transcripts
    assert len(server_records) == len(serial_records)
    for position, (left, right) in enumerate(zip(server_records, serial_records, strict=True)):
        assert left == right, f"第 {position} 条记录不一致：{left} vs {right}"


# ---- M2c 门 8：mpirun -n 2/4 集合 op 无死锁（全 rank 参与） ------------------------------


@MPI_CASE_SKIP
@pytest.mark.parametrize("ranks", [2, 4])
def test_mpi_hot_ops_do_not_deadlock(ranks: int) -> None:
    """P=2/4 下九个热点 op 全部走完（每个 op 内部的多 rank 协作不卡），会话仍可服务。

    另测「显式 per-rank 操作数」在 P>1 的**确定性拒绝**：逐 rank 形状由单 client 无法表达，
    若各 rank 各自判定就会静默分叉（worker 的 status 不上 wire），故统一回 0x0101。
    """
    directory = tempfile.mkdtemp(prefix="abk", dir="/tmp")
    process, socket_path, log = _spawn(directory, ranks=ranks)
    try:
        with closing(_connect(socket_path)) as client:
            _hello(client, expect_nrank=ranks)
            _full_prepare(client)
            meta = _metadata(client)
            for op, fields in _hot_script(client, include_explicit=False):
                status, _values, message = _hot_call(client, op, fields)
                # 走通即证明多 rank 协作无死锁；status 必落在核状态枚举（0..6）内。
                assert status < HOT_STATUS_NOT_READY, (
                    f"op 0x{op:04x} P={ranks} 意外 server 拒绝 {status:#x}：{message}"
                )
            ng_w = int(meta["wave_ngmax"][0])
            slab = int(meta["nplane_local"]) * int(meta["ngrid_x"]) * int(meta["ngrid_y"])
            ng_density = int(meta["ng_local_density"])
            for op, fields in (
                (rpc.ops.OP_HPSI, [0, _complex((NBAND, ng_w)), None]),
                (rpc.ops.OP_RHO_FROM_WFC, _rho_fields(wfc=_complex((NBAND, ng_w)))),
                (rpc.ops.OP_GRID_TO_G, [_complex((slab,)), _complex((ng_density,))]),
                (rpc.ops.OP_G_TO_GRID, [_complex((ng_density,)), _complex((slab,))]),
            ):
                _expect_hot(
                    client,
                    op,
                    fields,
                    HOT_STATUS_BAD_REQUEST,
                    what=f"P={ranks} 显式 per-rank 操作数",
                )
            _ping(client, token=ranks)
            _shutdown(client)
        assert _wait_exit(process, log) == 0, "P>1 的热点 op 不应触发 ABORT"
    finally:
        _terminate(process)
        shutil.rmtree(directory, ignore_errors=True)
