"""wave-25/G8 GPU box 力测试的共享常量 / helper（单一命名，避免 sibling ``conftest`` 裸名碰撞）。

只承载夹具与构造（会话备料链、合成场、盒几何装载、KB 耦合块推送），不含断言；
测试本体见 :mod:`test_gpu_box_forces` / :mod:`test_gpu_box_force_synthetics`。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from gpu_cases import Session

from adm.io import read_upf
from adm.scf import BOHR_PER_ANGSTROM, HARTREE_TO_EV
from adm.session import (
    init_box_cache,
    init_pwproj_tables,
    set_positions_charges,
)
from adm.session._layout import density_rows, scatter_rows
from adm.session._pwproj import session_mapping
from adm.session._staging import _kb_coupling_blocks, fill_forces_staging

DATA = Path(__file__).resolve().parents[2] / "data"
PP_H = DATA / "H.LDA.UPF"
PP_C = DATA / "C.LDA.UPF"
LATTICE = 24.0
CUTOFF = 4.0
NBAND = 2
ALPHA_SENTINEL = 0.0
TOL = 1e-12
#: 真实 H₂ KB 盒求积实测地板（Ha/Bohr；CPU 先例 s=1 6.77e-7、s=2 8.92e-8）。
REAL_BOX_FLOOR = 2.0e-6
H2_LENGTH = 20.0
H2_POS_BOHR = np.array([[5.0, 10.0, 10.0], [15.0, 11.5, 12.5]])
EV_PER_HARTREE_BOHR = HARTREE_TO_EV * BOHR_PER_ANGSTROM
SYNTH_POSITIONS = np.array([[6.0, 12.0, 12.0], [18.0, 13.5, 14.5]])
SYNTH_DELTA = np.array([[0.7, -0.5, 0.4], [-0.6, 0.8, -0.3]])
SPH_ORDERS = (40, 59)


def angular(bag: dict) -> np.ndarray:
    """UPF 逐投影子角动量（l 表）。"""
    return np.array(
        [int(item["angular_momentum"]) for item in bag["nonlocal"]["beta"]], dtype=np.int32
    )


def empty_occ() -> list[np.ndarray]:
    """零占据（KB 项恒 0 的合成隔离档）。"""
    return [np.zeros(0, dtype=np.float64)]


def same(left: np.ndarray, right: np.ndarray) -> float:
    """相对差（以 max(|right|, 1) 归一；跨轨同代数门用）。"""
    assert left.shape == right.shape, (left.shape, right.shape)
    scale = max(float(np.max(np.abs(right))), 1.0)
    return float(np.max(np.abs(left - right))) / scale


def gaussian(session: Session, centers: np.ndarray, width: float, total: float) -> np.ndarray:
    """C-order 全网格周期高斯和（总积分 = total；与 `test_box_forces` 同式）。"""
    shape = (int(session.ngrid_x), int(session.ngrid_y), int(session.ngrid_z))
    cell = np.diag(np.asarray(session.lattice(), dtype=np.float64).reshape(3, 3))
    axes = [
        np.arange(count, dtype=np.float64) * (length / count)
        for count, length in zip(shape, cell, strict=True)
    ]
    mesh = np.meshgrid(*axes, indexing="ij")
    coords = np.stack([axis.ravel() for axis in mesh], axis=1)
    values = np.zeros(coords.shape[0], dtype=np.float64)
    for center in np.asarray(centers, dtype=np.float64).reshape(-1, 3):
        diff = (coords - center + cell / 2.0) % cell - cell / 2.0
        values += np.exp(-np.sum(diff * diff, axis=1) / (2.0 * width * width))
    volume = float(np.prod(cell))
    values *= float(total) / (float(values.sum()) * volume / coords.shape[0])
    return values


def push_rho(session: Session, values_c_order: np.ndarray) -> None:
    """推实空间密度并同步驻留 rho_g（等价能量侧 `push_rho_complex` + `grid_to_g`）。"""
    npt = int(values_c_order.size)
    session.push_rho_grid(scatter_rows(values_c_order, density_rows(session), npt))
    session.push_rho_complex(
        scatter_rows(values_c_order.astype(np.complex128), density_rows(session), npt)
    )
    session.grid_to_g(None, None)


def synthetic_session(
    session: Session, bag: dict, positions: np.ndarray, *, presence: int = 0
) -> np.ndarray:
    """最小合成会话：setup + allocate_* + staging（位置/形状因子）+ 零电荷（Ewald 0）。"""
    ang = angular(bag)
    natom = int(positions.shape[0])
    index = np.zeros(natom, dtype=np.int32)
    mesh = int(np.asarray(bag["mesh"]["r"]).size)
    session.setup((np.eye(3) * LATTICE).ravel(), CUTOFF, np.zeros((1, 3)))
    session.allocate_eigensolve(NBAND, 2)
    session.allocate_kb(ang, natom)
    session.allocate_rho()
    session.allocate_potential()
    session.allocate_forces(
        natom, [ang], [mesh], np.array([presence], dtype=np.uint8), index, 4.0 * CUTOFF
    )
    session.push_positions(positions)
    set_positions_charges(session, positions, np.zeros(natom))
    fill_forces_staging(session, [bag], index, positions)
    init_pwproj_tables(session, [bag])
    set_positions_charges(session, positions, np.zeros(natom))  # 电荷清零 ⇒ Ewald 0
    return ang


def box_setup(
    session: Session,
    bag: dict,
    *,
    rc: float = 4.5,
    refine: int = 1,
    width: int = 8,
    orders: tuple[int, int] = (20, 23),
) -> None:
    """盒几何 + 盒缓存（含球格点）+ BoxSpectral 窗装载。"""
    session.allocate_boxes(
        np.array([float(rc)]),
        eta=15.0,
        spherical_radial_order=orders[0],
        spherical_angular_order=orders[1],
        box_refine_by_species=np.array([int(refine)], dtype=np.int64),
        box_margin=0.0,
    )
    init_box_cache(session, [bag])
    session.init_box_spectral(int(width))


def box_call(
    session: Session, ang: np.ndarray, presence: int, occupations_list
) -> np.ndarray:
    """一次 ``forces(strategy='box')`` 调用（断言 status OK，返回 host (natom, 3)）。"""
    status, forces = session.forces(
        np.zeros(int(session.forces_natom), dtype=np.int32),
        [ang],
        np.array([int(presence)], dtype=np.uint8),
        occupations_list,
        np.array([1.0]),
        ALPHA_SENTINEL,
        strategy="box",
    )
    assert status.name == "OK", status
    return np.asarray(forces, dtype=np.float64)


def pair(bag_path: Path) -> tuple[Session, Session, dict]:
    """两轨同构会话（调用方负责 clean）。"""
    bag = read_upf(str(bag_path))
    return Session(backend="threads"), Session(backend="gpu"), bag


def push_kb_coupling(session: Session, block: np.ndarray) -> None:
    """推 KB 耦合块（threads = C++ context / gpu = `_kb_resident_face`，同一 push 面）。"""
    owner = getattr(session, "_impl", session)
    face = getattr(owner, "_kb_resident_face", None)
    resident = face() if callable(face) else owner._context
    resident.push_kb_c_block(0, np.asarray(block, dtype=np.float64).reshape(-1))


def random_wave(session: Session, nband: int, seed: int) -> np.ndarray:
    """固定种子随机 ψ（(nband, ng) complex128；两轨同值推送）。"""
    rng = np.random.default_rng(seed)
    width = int(np.asarray(session.map_wave(0).g_index_glb).size)
    return np.ascontiguousarray(
        rng.normal(size=(nband, width)) + 1j * rng.normal(size=(nband, width)),
        dtype=np.complex128,
    )


def kb_only_session(session: Session, bag: dict) -> tuple[np.ndarray, list[np.ndarray]]:
    """KB 盒二次型隔离会话（零电荷/零密度 ⇒ 只剩 KB 项）：返回 (angular, occupations)。"""
    ang = synthetic_session(session, bag, SYNTH_POSITIONS, presence=0)
    block = np.asarray(_kb_coupling_blocks([bag], session_mapping(session))[0], dtype=np.float64)
    push_kb_coupling(session, block)
    session.push_wfc(0, random_wave(session, NBAND, 20261222))
    return ang, [np.full(NBAND, 1.5, dtype=np.float64)]
