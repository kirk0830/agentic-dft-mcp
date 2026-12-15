"""M2c 热点面测试的共享支持（参考侧 / 字段构造 / 元数据读取）。

被 `tests/server_hot_dispatch_test.py` 导入；文件名不以 `test_` 开头，pytest 不收集。
纯测试支持代码，不含生产逻辑。
"""

from __future__ import annotations

import socket
from typing import Any

import numpy as np
import pytest

from adm import rpc
from server_integration_test import (
    ANGULAR,
    CUTOFF,
    EXPANSION,
    K_CART,
    LATTICE,
    NATOM,
    NBAND,
    PWPROJ_RADIAL_SIZE,
    PWPROJ_ZETA,
    call,
    expect_lifecycle,
    prepare_forces_fields,
    prepare_pwproj_fields,
)

# ---- M2c 热点面：参考侧 / 字段构造 / 元数据 ------------------------------------------------

#: 热点 dispatch 拒绝带（server/dispatch_hot.h）：与核状态枚举 0..6 不相交，
#: 使 client 能区分「server 拒绝请求」与「核自己失败」。
HOT_STATUS_NOT_READY = 0x0100
HOT_STATUS_BAD_REQUEST = 0x0101

try:  # threads 轨参考 = 同一 C++ 核心的 in-process 入口（两侧一致性对照）
    from adm import _core as _ADM_CORE  # noqa: PLC0415
except ImportError:  # pragma: no cover - 无扩展的环境只能用绝对值
    _ADM_CORE = None

REFERENCE_SKIP = pytest.mark.skipif(
    _ADM_CORE is None, reason="threads 轨参考需要 adm._core 扩展"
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


def complex_zeros(shape: tuple[int, ...]) -> np.ndarray:
    return np.zeros(shape, dtype=np.complex128)


def reference_session() -> Any:
    """threads 轨参考：与 server 走**同一** C++ 核心与同一准备序列（取值对照侧）。"""
    from adm.session import Session  # noqa: PLC0415

    session = Session()
    session.setup(LATTICE, CUTOFF, K_CART.reshape(1, 3))
    allocate_reference(session)
    return session


def allocate_reference(session: Any) -> None:
    session.allocate_eigensolve(NBAND, EXPANSION)
    session.allocate_kb(ANGULAR, NATOM)
    session.allocate_rho()
    session.allocate_potential()
    session.allocate_forces(
        NATOM,
        [ANGULAR],
        [64],
        np.array([0], dtype=np.uint8),
        np.array([0, 0], dtype=np.int32),
        1.0,
    )
    session.allocate_pwproj(NATOM, [ANGULAR], [PWPROJ_ZETA], [PWPROJ_RADIAL_SIZE])


def full_prepare(client: socket.socket) -> None:
    """INIT → SETUP → 六个 PREPARE_*（含 25e-1a pwproj；全部 status=0）；热点 op 的就绪前提。"""
    expect_lifecycle(client, rpc.ops.OP_INIT, [1])
    expect_lifecycle(client, rpc.ops.OP_SETUP, [LATTICE, CUTOFF, K_CART])
    expect_lifecycle(client, rpc.ops.OP_PREPARE_EIGENSOLVE, [NBAND, EXPANSION])
    expect_lifecycle(client, rpc.ops.OP_PREPARE_KB, [ANGULAR, NATOM])
    expect_lifecycle(client, rpc.ops.OP_PREPARE_RHO, [])
    expect_lifecycle(client, rpc.ops.OP_PREPARE_POTENTIAL, [])
    expect_lifecycle(client, rpc.ops.OP_PREPARE_FORCES, prepare_forces_fields())
    expect_lifecycle(client, rpc.ops.OP_PREPARE_PWPROJ, prepare_pwproj_fields())


def hot_call(
    client: socket.socket, op: int, fields: list[object]
) -> tuple[int, list[object], str]:
    """发一个热点/元数据请求，返回 `(status, 结果字段, message)`（不用 ==0 断言，便于断言非零）。"""
    reply_op, payload = call(client, op, fields)
    assert reply_op == rpc.ops.reply_op(op), f"op 0x{op:04x} 回复 op 不符：0x{reply_op:08x}"
    return rpc.decode_reply(op, payload)


def expect_hot(
    client: socket.socket,
    op: int,
    fields: list[object],
    status: int = 0,
    what: str = "",
) -> list[object]:
    got_status, values, message = hot_call(client, op, fields)
    assert got_status == status, (
        f"{what or hex(op)} 期望 status={status:#x}，实得 {got_status:#x}：{message}"
    )
    return values


def metadata(client: socket.socket) -> dict[str, Any]:
    values = expect_hot(client, rpc.ops.OP_FETCH_METADATA, [], what="FETCH_METADATA")
    assert len(values) == len(METADATA_KEYS), (len(values), len(METADATA_KEYS))
    return dict(zip(METADATA_KEYS, values, strict=True))


def eigensolve_fields(
    ik: int = 0,
    nband: int = NBAND,
    tolerance: float = 1e-8,
    iterations: int = 5,
    expansion: int = EXPANSION,
    subspace: int = 4,
) -> list[object]:
    return [ik, nband, tolerance, iterations, expansion, subspace]


def rho_fields(
    occupation: np.ndarray | None = None, wfc: np.ndarray | None = None
) -> list[object]:
    return [0, wfc, np.ones(NBAND, dtype=np.float64) if occupation is None else occupation]


def forces_fields(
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


def normalize(value: object) -> object:
    """多层回复值的可比对归一化（数组 → dtype/形状/字节）。"""
    if isinstance(value, np.ndarray):
        return ("array", value.dtype.str, value.shape, value.tobytes())
    if isinstance(value, list):
        return ("list", tuple(normalize(item) for item in value))
    return value


# ---- M2d 数据平面：26 个 field_id 表 + FETCH/PUSH 助手 --------------------------------------

#: field_id 表（M1 卡 §B 冻结的 26 项）；镜像 `server/field_io.cpp` 的 dtype/索引槽。
#: 槽语义：`"k"` = per-k（ik ≥ 0）；`"species"` = 物种序号（M2d 约定：复用 `ik` 槽）；
#: `None` = 非 per-k（ik 必须 -1）。
FIELD_TABLE: tuple[tuple[int, type, str | None], ...] = (
    (rpc.ops.FIELD_EVALS, np.float64, "k"),
    (rpc.ops.FIELD_KINETIC, np.float64, "k"),
    (rpc.ops.FIELD_G_SHIFTED, np.float64, "k"),
    (rpc.ops.FIELD_KB_P, np.complex128, "k"),
    (rpc.ops.FIELD_KB_C, np.float64, None),
    (rpc.ops.FIELD_RHO_GRID, np.float64, None),
    (rpc.ops.FIELD_RHO_COMPLEX, np.complex128, None),
    (rpc.ops.FIELD_RHO_G, np.complex128, None),
    (rpc.ops.FIELD_VH_G, np.complex128, None),
    (rpc.ops.FIELD_VLOC_G, np.complex128, None),
    (rpc.ops.FIELD_VXC_GRID, np.float64, None),
    (rpc.ops.FIELD_VXC_COMPLEX, np.complex128, None),
    (rpc.ops.FIELD_VXC_G, np.complex128, None),
    (rpc.ops.FIELD_POTENTIAL_GRID_FIELD, np.complex128, None),
    (rpc.ops.FIELD_WFC, np.complex128, "k"),
    (rpc.ops.FIELD_WFC_BACK, np.complex128, "k"),
    (rpc.ops.FIELD_HPSI_APPLY, np.complex128, "k"),
    (rpc.ops.FIELD_HPSI_ROTATED, np.complex128, "k"),
    (rpc.ops.FIELD_POSITIONS, np.float64, None),
    (rpc.ops.FIELD_CHARGES, np.float64, None),
    (rpc.ops.FIELD_BETA_RADIAL, np.float64, "species"),
    (rpc.ops.FIELD_PROJECTOR_COUPLING, np.float64, "species"),
    (rpc.ops.FIELD_GRID_RADIUS, np.float64, "species"),
    (rpc.ops.FIELD_GRID_WEIGHTS, np.float64, "species"),
    (rpc.ops.FIELD_VLOC_FORM_FACTOR, np.complex128, "species"),
    (rpc.ops.FIELD_CORE_FORM_FACTOR, np.complex128, "species"),
    # 25e-1a：pwproj 径向三场 + 逐物种 Dij 块（f64，物种索引槽）。
    (rpc.ops.FIELD_PWPROJ_RADIAL, np.float64, "species"),
    (rpc.ops.FIELD_PWPROJ_GRID_RADIUS, np.float64, "species"),
    (rpc.ops.FIELD_PWPROJ_GRID_WEIGHTS, np.float64, "species"),
    (rpc.ops.FIELD_KB_C_BLOCK, np.float64, "species"),
)

FIELD_NAMES = {
    0x0001: "evals",
    0x0002: "kinetic",
    0x0003: "g_shifted",
    0x0004: "kb_p",
    0x0005: "kb_c",
    0x0006: "rho_grid",
    0x0007: "rho_complex",
    0x0008: "rho_g",
    0x0009: "vh_g",
    0x000A: "vloc_g",
    0x000B: "vxc_grid",
    0x000C: "vxc_complex",
    0x000D: "vxc_g",
    0x000E: "potential_grid_field",
    0x000F: "wfc",
    0x0010: "wfc_back",
    0x0011: "hpsi_apply",
    0x0012: "hpsi_rotated",
    0x0013: "positions",
    0x0014: "charges",
    0x0015: "beta_radial",
    0x0016: "projector_coupling",
    0x0017: "grid_radius",
    0x0018: "grid_weights",
    0x0019: "vloc_form_factor",
    0x001A: "core_form_factor",
    0x002A: "pwproj_radial",
    0x002B: "pwproj_grid_radius",
    0x002C: "pwproj_grid_weights",
    0x002D: "kb_c_block",
}


def slot_index(slot: str | None) -> int:
    """索引槽 → 请求里的 `ik` 实参（per-k 用 0，物种用 0，非 per-k 用 -1）。"""
    return -1 if slot is None else 0


def try_fetch(
    client: socket.socket, field_id: int, ik: int
) -> tuple[int, list[object], str]:
    """FETCH_FIELD 的裸调用（不要求 status=0，便于断言拒绝带）。"""
    return hot_call(client, rpc.ops.OP_FETCH_FIELD, [field_id, ik])


def fetch_field(client: socket.socket, field_id: int, ik: int = -1) -> list[np.ndarray]:
    """FETCH_FIELD → 逐 rank 段（M1 §B2 冻结的 ragged 回复；P=1 只有 1 段）。"""
    status, values, message = try_fetch(client, field_id, ik)
    assert status == 0, (
        f"FETCH_FIELD(0x{field_id:04x}={FIELD_NAMES.get(field_id)}, ik={ik}) "
        f"期望 status=0，实得 {status:#x}：{message}"
    )
    (segments,) = values
    return [np.asarray(segment) for segment in segments]


def push_field(
    client: socket.socket, field_id: int, segments: list[np.ndarray], ik: int = -1
) -> None:
    """PUSH_FIELD（逐 rank 段，段序 = rank 序）；要求 status=0。"""
    expect_hot(
        client,
        rpc.ops.OP_PUSH_FIELD,
        [field_id, ik, [np.ascontiguousarray(segment) for segment in segments]],
        what=f"PUSH_FIELD(0x{field_id:04x}={FIELD_NAMES.get(field_id)}, ik={ik})",
    )


def segment_counts(client: socket.socket, field_id: int, ik: int = -1) -> list[int]:
    """逐 rank 段元素数（由 FETCH_FIELD 的回复形状读出；P>1 构造 rank 序整块的唯一来源）。"""
    return [int(segment.size) for segment in fetch_field(client, field_id, ik)]


# ---- M2d 数值端到端门：threads 参考驻留态的确定性填充 / 读取 / 推送 --------------------------

#: 场 → threads 参考访问器 `(方法名, 是否带索引)`；`None` 项是核工作区（Python 无访问器），
#: 只在数据平面往返里覆盖，不参与参考侧状态比对。
REFERENCE_ACCESSOR: dict[int, tuple[str, bool] | None] = {
    rpc.ops.FIELD_EVALS: ("evals", True),
    rpc.ops.FIELD_KINETIC: ("kinetic", True),
    rpc.ops.FIELD_G_SHIFTED: ("g_shifted", True),
    rpc.ops.FIELD_KB_P: ("kb_p", True),
    rpc.ops.FIELD_KB_C: ("kb_c", False),
    rpc.ops.FIELD_RHO_GRID: ("rho_grid", False),
    rpc.ops.FIELD_RHO_COMPLEX: ("rho_complex", False),
    rpc.ops.FIELD_RHO_G: ("rho_g", False),
    rpc.ops.FIELD_VH_G: ("vh_g", False),
    rpc.ops.FIELD_VLOC_G: ("vloc_g", False),
    rpc.ops.FIELD_VXC_GRID: ("vxc_grid", False),
    rpc.ops.FIELD_VXC_COMPLEX: ("vxc_complex", False),
    rpc.ops.FIELD_VXC_G: ("vxc_g", False),
    rpc.ops.FIELD_POTENTIAL_GRID_FIELD: ("potential_grid_field", False),
    rpc.ops.FIELD_WFC: ("wfc", True),
    rpc.ops.FIELD_WFC_BACK: ("wfc_back", True),
    rpc.ops.FIELD_HPSI_APPLY: ("hpsi_apply", True),
    rpc.ops.FIELD_HPSI_ROTATED: None,  # Davidson/RR 工作区：无 Python 访问器
    rpc.ops.FIELD_POSITIONS: ("positions", False),
    rpc.ops.FIELD_CHARGES: ("charges", False),
    rpc.ops.FIELD_BETA_RADIAL: ("beta_radial", True),
    rpc.ops.FIELD_PROJECTOR_COUPLING: ("projector_coupling", True),
    rpc.ops.FIELD_GRID_RADIUS: ("grid_radius", True),
    rpc.ops.FIELD_GRID_WEIGHTS: ("grid_weights", True),
    rpc.ops.FIELD_VLOC_FORM_FACTOR: ("vloc_form_factor", True),
    rpc.ops.FIELD_CORE_FORM_FACTOR: ("core_form_factor", True),
    # 25e-1a：pwproj 三场走 Session 访问器；kb_c_block 走 threads context 的逐物种块视图。
    rpc.ops.FIELD_PWPROJ_RADIAL: ("pwproj_radial", True),
    rpc.ops.FIELD_PWPROJ_GRID_RADIUS: ("pwproj_grid_radius", True),
    rpc.ops.FIELD_PWPROJ_GRID_WEIGHTS: ("pwproj_grid_weights", True),
    rpc.ops.FIELD_KB_C_BLOCK: ("kb_c_block", True),
}

#: 数值门的固定随机种子（两侧同一份驻留态 ⇒ 逐位可比；换种子不改门的性质）。
STATE_SEED = 20240607


def reference_view(reference: Any, field_id: int) -> np.ndarray:
    """threads 参考该场的驻留数组（标量视图；FIELD_KB_C_BLOCK 走 context 逐物种块视图）。"""
    spec = REFERENCE_ACCESSOR[field_id]
    assert spec is not None, f"{FIELD_NAMES[field_id]} 无 Python 访问器"
    name, wants_index = spec
    if name == "kb_c_block":
        context = getattr(reference, "_impl", reference)._context  # noqa: SLF001 - 测试侧取驻留块
        return np.asarray(context.kb_c_block(0))
    value = getattr(reference, name)(0) if wants_index else getattr(reference, name)()
    return np.asarray(value)


def reference_value(reference: Any, field_id: int) -> np.ndarray:
    """threads 参考该场的驻留内容 → 1-D 数组（展平顺序 = 服务端视图的连续内存顺序）。"""
    return np.ascontiguousarray(reference_view(reference, field_id)).reshape(-1)


def fill_reference_state(reference: Any) -> None:
    """把 threads 参考的驻留态填成**非平凡且确定**（M2d 数值门的两侧同一份输入）。

    `g_shifted` / `kinetic` 取物理值（G+k 与 0.5|G+k|²，由 `map_wave` 的 Miller 三元组重算）；
    `kb_p` / `kb_c` / `wfc` / ρ / 势 staging / species 表 / 位置电荷用固定种子确定性数组。
    物理保真度由既有 `tests/python/test_session` 套件负责；本门只验"搬过去的数据一字不差"。
    """
    rng = np.random.default_rng(STATE_SEED)
    reciprocal = np.asarray(reference.reciprocal(), dtype=np.float64).reshape(3, 3)
    k_cart = np.asarray(K_CART, dtype=np.float64).reshape(-1, 3)
    for ik in range(reference.nk):
        triples = np.asarray(reference.map_wave(ik).g_miller_index).reshape(-1, 3)
        g_cart = triples @ reciprocal + k_cart[ik]
        reference.g_shifted(ik)[:] = g_cart
        reference.kinetic(ik)[:] = 0.5 * np.einsum("ij,ij->i", g_cart, g_cart)
        reference.kb_p(ik)[:] = noise(rng, reference.kb_p(ik).shape)
        reference.wfc(ik)[:] = noise(rng, reference.wfc(ik).shape)
    rank = reference.kb_rank
    coupling = rng.standard_normal((rank, rank))
    reference.push_kb_c(coupling + coupling.T)  # 对称 ⇒ KB 非局部项 Hermitian
    slab = reference.nplane_local * reference.ngrid_x * reference.ngrid_y
    reference.rho_grid()[:] = np.abs(rng.standard_normal(slab))
    reference.rho_complex()[:] = noise(rng, (slab,))
    for name in ("rho_g", "vh_g", "vloc_g", "vxc_g"):
        view = getattr(reference, name)()
        view[:] = noise(rng, view.shape)
    reference.vxc_grid()[:] = np.abs(rng.standard_normal(reference.vxc_grid().size))
    view = reference.vxc_complex()
    view[:] = noise(rng, view.shape)
    reference.positions()[:] = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]], dtype=np.float64)
    reference.charges()[:] = np.array([4.0, 4.0], dtype=np.float64)
    for species in range(reference.forces_nspecies):
        for name in ("beta_radial", "projector_coupling"):  # float64
            view = getattr(reference, name)(species)
            if view.size:
                view[:] = noise(rng, view.shape).real
        for name in ("vloc_form_factor", "core_form_factor"):  # complex128
            view = getattr(reference, name)(species)
            if view.size:
                view[:] = noise(rng, view.shape)
        view = reference.grid_radius(species)
        view[:] = np.linspace(0.1, 2.0, view.size)
        view = reference.grid_weights(species)
        view[:] = np.linspace(1e-3, 2e-3, view.size)
        # 25e-1a：pwproj 径向三场确定性填值（kb_c_block 已由 push_kb_c 适配器落块存储）。
        view = reference.pwproj_radial(species)
        view[:] = noise(rng, view.shape).real
        view = reference.pwproj_grid_radius(species)
        view[:] = np.linspace(0.1, 2.0, view.size)
        view = reference.pwproj_grid_weights(species)
        view[:] = np.linspace(1e-3, 2e-3, view.size)


def noise(rng: np.random.Generator, shape: tuple[int, ...]) -> np.ndarray:
    """确定性实/复噪声（`shape` 的元素数决定取值；dtype 由 shape 的调用点决定成 complex128）。"""
    values = rng.standard_normal(shape)
    return values + 1j * rng.standard_normal(shape)


def push_reference_state(client: socket.socket, reference: Any) -> list[int]:
    """把参考侧驻留态逐场 PUSH 进 server；返回实际推送的 field_id（26 − 无访问器的 1 项）。"""
    pushed: list[int] = []
    for field_id, _dtype, slot in FIELD_TABLE:
        if REFERENCE_ACCESSOR.get(field_id) is None:
            continue
        push_field(client, field_id, [reference_value(reference, field_id)],
                    ik=slot_index(slot))
        pushed.append(field_id)
    return pushed



def hot_script(
    client: socket.socket, include_explicit: bool = True
) -> list[tuple[int, list[object]]]:
    """覆盖九个热点 op + FETCH_METADATA 的固定请求脚本（P=1 逐位比对与 P>1 无死锁共用）。

    `include_explicit=False`：只留 None 哨兵路径（M2d 起 P>1 的显式**输入**操作数可走 rank 序
    分段整块，但逐 rank 段长须先由 FETCH_FIELD 探得；脚本是静态的，故 P>1 的显式路径在
    `tests/server_field_io_test.py` 单测）。
    """
    meta = metadata(client)
    ng_w = int(meta["wave_ngmax"][0])
    slab = int(meta["nplane_local"]) * int(meta["ngrid_x"]) * int(meta["ngrid_y"])
    ng_density = int(meta["ng_local_density"])
    script: list[tuple[int, list[object]]] = [
        (rpc.ops.OP_EIGENSOLVE, eigensolve_fields()),
        (rpc.ops.OP_RAYLEIGH_RITZ, [0, NBAND]),
        (rpc.ops.OP_HPSI, [0, complex_zeros((NBAND, ng_w)) if include_explicit else None, None]),
        (rpc.ops.OP_RHO_FROM_WFC, rho_fields()),
        (rpc.ops.OP_POTENTIAL_GRID, []),
        (rpc.ops.OP_GRID_TO_G, [None, None]),
        (rpc.ops.OP_G_TO_GRID, [None, None]),
        (rpc.ops.OP_FORCES, forces_fields()),
    ]
    if include_explicit:
        script.append((rpc.ops.OP_GRID_TO_G, [complex_zeros((slab,)), complex_zeros((ng_density,))]))
    script.append((rpc.ops.OP_ACCEPT_WFC, [0]))
    script.append((rpc.ops.OP_FETCH_METADATA, []))
    return script
