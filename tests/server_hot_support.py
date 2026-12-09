"""M2c 热点面测试的共享支持（参考侧 / 字段构造 / 元数据读取）。

被 `tests/server_hot_dispatch_test.py` 导入；文件名不以 `test_` 开头，pytest 不收集。
纯测试支持代码，不含生产逻辑。
"""

from __future__ import annotations

import socket
from typing import Any

import numpy as np
import pytest

from abk import rpc
from server_integration_test import (
    ANGULAR,
    CUTOFF,
    EXPANSION,
    K_CART,
    LATTICE,
    NATOM,
    NBAND,
    _call,
    _expect_lifecycle,
    _prepare_forces_fields,
)

# ---- M2c 热点面：参考侧 / 字段构造 / 元数据 ------------------------------------------------

#: 热点 dispatch 拒绝带（server/dispatch_hot.h）：与核状态枚举 0..6 不相交，
#: 使 client 能区分「server 拒绝请求」与「核自己失败」。
HOT_STATUS_NOT_READY = 0x0100
HOT_STATUS_BAD_REQUEST = 0x0101

try:  # threads 轨参考 = 同一 C++ 核心的 in-process 入口（两侧一致性对照）
    from abk import _core as _ABK_CORE  # noqa: PLC0415
except ImportError:  # pragma: no cover - 无扩展的环境只能用绝对值
    _ABK_CORE = None

REFERENCE_SKIP = pytest.mark.skipif(
    _ABK_CORE is None, reason="threads 轨参考需要 abk._core 扩展"
)

#: FETCH_METADATA 回复的 15 字段定序（M1 卡 §B2 冻结；与 REPLY_SCHEMA 逐项对应）。
METADATA_KEYS = (
    "ngrid_x",
    "ngrid_y",
    "ngrid_z",
    "volume",
    "nk",
    "nband",
    "expansion",
    "n_threads",
    "nplane_local",
    "ng_local_density",
    "natom",
    "nspecies",
    "ready_mask",
    "rank_nplane",
    "wave_ngmax",
)

#: 参考几何（LATTICE=8 Bohr 立方 + CUTOFF=1.0 Hartree）：threads 轨实测。
EXPECT_NGRID = (9, 9, 9)
EXPECT_VOLUME = 512.0
EXPECT_NPLANE = 9
EXPECT_NG_DENSITY = 729
EXPECT_NG_W = 27


def _complex(shape: tuple[int, ...]) -> np.ndarray:
    return np.zeros(shape, dtype=np.complex128)


def _reference_session() -> Any:
    """threads 轨参考：与 server 走**同一** C++ 核心与同一准备序列（取值对照侧）。"""
    from abk.session import Session  # noqa: PLC0415

    session = Session()
    session.setup(LATTICE, CUTOFF, K_CART.reshape(1, 3))
    _prepare_reference(session)
    return session


def _prepare_reference(session: Any) -> None:
    session.prepare_eigensolve(NBAND, EXPANSION)
    session.prepare_kb(ANGULAR, NATOM)
    session.prepare_rho()
    session.prepare_potential()
    session.prepare_forces(
        NATOM,
        [ANGULAR],
        [64],
        np.array([0], dtype=np.uint8),
        np.array([0, 0], dtype=np.int32),
        1.0,
    )


def _full_prepare(client: socket.socket) -> None:
    """INIT → SETUP → 五个 PREPARE_*（全部 status=0）；热点 op 的就绪前提。"""
    _expect_lifecycle(client, rpc.ops.OP_INIT, [1])
    _expect_lifecycle(client, rpc.ops.OP_SETUP, [LATTICE, CUTOFF, K_CART])
    _expect_lifecycle(client, rpc.ops.OP_PREPARE_EIGENSOLVE, [NBAND, EXPANSION])
    _expect_lifecycle(client, rpc.ops.OP_PREPARE_KB, [ANGULAR, NATOM])
    _expect_lifecycle(client, rpc.ops.OP_PREPARE_RHO, [])
    _expect_lifecycle(client, rpc.ops.OP_PREPARE_POTENTIAL, [])
    _expect_lifecycle(client, rpc.ops.OP_PREPARE_FORCES, _prepare_forces_fields())


def _hot_call(
    client: socket.socket, op: int, fields: list[object]
) -> tuple[int, list[object], str]:
    """发一个热点/元数据请求，返回 `(status, 结果字段, message)`（不用 ==0 断言，便于断言非零）。"""
    reply_op, payload = _call(client, op, fields)
    assert reply_op == rpc.ops.reply_op(op), f"op 0x{op:04x} 回复 op 不符：0x{reply_op:08x}"
    return rpc.decode_reply(op, payload)


def _expect_hot(
    client: socket.socket,
    op: int,
    fields: list[object],
    status: int = 0,
    what: str = "",
) -> list[object]:
    got_status, values, message = _hot_call(client, op, fields)
    assert got_status == status, (
        f"{what or hex(op)} 期望 status={status:#x}，实得 {got_status:#x}：{message}"
    )
    return values


def _metadata(client: socket.socket) -> dict[str, Any]:
    values = _expect_hot(client, rpc.ops.OP_FETCH_METADATA, [], what="FETCH_METADATA")
    assert len(values) == len(METADATA_KEYS), (len(values), len(METADATA_KEYS))
    return dict(zip(METADATA_KEYS, values, strict=True))


def _eigensolve_fields(
    ik: int = 0,
    nband: int = NBAND,
    tolerance: float = 1e-8,
    iterations: int = 5,
    expansion: int = EXPANSION,
    subspace: int = 4,
) -> list[object]:
    return [ik, nband, tolerance, iterations, expansion, subspace]


def _rho_fields(
    occupation: np.ndarray | None = None, wfc: np.ndarray | None = None
) -> list[object]:
    return [0, wfc, np.ones(NBAND, dtype=np.float64) if occupation is None else occupation]


def _forces_fields(
    species_index: np.ndarray | None = None,
    angular: list[np.ndarray] | None = None,
    presence: np.ndarray | None = None,
    occupations: list[np.ndarray] | None = None,
    kweights: np.ndarray | None = None,
) -> list[object]:
    return [
        np.zeros(NATOM, dtype=np.int32) if species_index is None else species_index,
        [ANGULAR] if angular is None else angular,
        np.array([0], dtype=np.uint8) if presence is None else presence,
        [np.ones(NBAND, dtype=np.float64)] if occupations is None else occupations,
        np.ones(1, dtype=np.float64) if kweights is None else kweights,
        1.0,
    ]


def _normalize(value: object) -> object:
    """多层回复值的可比对归一化（数组 → dtype/形状/字节）。"""
    if isinstance(value, np.ndarray):
        return ("array", value.dtype.str, value.shape, value.tobytes())
    if isinstance(value, list):
        return ("list", tuple(_normalize(item) for item in value))
    return value


def _hot_script(
    client: socket.socket, include_explicit: bool = True
) -> list[tuple[int, list[object]]]:
    """覆盖九个热点 op + FETCH_METADATA 的固定请求脚本（P=1 逐位比对与 P>1 无死锁共用）。

    `include_explicit=False`：P>1 时逐 rank 形状的显式操作数不可表达（server 确定性拒绝），
    只留 None 哨兵路径。
    """
    meta = _metadata(client)
    ng_w = int(meta["wave_ngmax"][0])
    slab = int(meta["nplane_local"]) * int(meta["ngrid_x"]) * int(meta["ngrid_y"])
    ng_density = int(meta["ng_local_density"])
    script: list[tuple[int, list[object]]] = [
        (rpc.ops.OP_EIGENSOLVE, _eigensolve_fields()),
        (rpc.ops.OP_RAYLEIGH_RITZ, [0, NBAND]),
        (rpc.ops.OP_HPSI, [0, _complex((NBAND, ng_w)) if include_explicit else None, None]),
        (rpc.ops.OP_RHO_FROM_WFC, _rho_fields()),
        (rpc.ops.OP_POTENTIAL_GRID, []),
        (rpc.ops.OP_GRID_TO_G, [None, None]),
        (rpc.ops.OP_G_TO_GRID, [None, None]),
        (rpc.ops.OP_FORCES, _forces_fields()),
    ]
    if include_explicit:
        script.append((rpc.ops.OP_GRID_TO_G, [_complex((slab,)), _complex((ng_density,))]))
    script.append((rpc.ops.OP_ACCEPT_WFC, [0]))
    script.append((rpc.ops.OP_FETCH_METADATA, []))
    return script
