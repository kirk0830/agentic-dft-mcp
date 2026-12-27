"""wave-22/B2b 共享测试夹具（**不是**测试模块）：psinkr / vloc_lr_g 的会话准备与独立参考。

被 ``test_psinkr.py`` 与 ``test_vloc_lr.py`` 共用（唯一命名，避免 sibling 裸名碰撞）。物理/数值
口径与生产代码独立：``v̂_sr`` 参考用细网格 Simpson（非生产 Gauss–Legendre）、``V_lr`` 参考用
直接相位求和（非既有结构因子核）。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
for _extra in (REPO_ROOT / "python", REPO_ROOT / "tests" / "python"):
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

from adm.math.spline import CubicSpline1D  # noqa: E402
from adm.scf.atom_box import build_mask  # noqa: E402
from adm.scf.potential import calc_structure_factor, calc_vloc  # noqa: E402
from adm.session import (  # noqa: E402
    Session,
    density_g_rows,
    init_box_cache,
    init_pwproj_tables,
    set_positions_charges,
)
from adm.session._staging import _g_cart_grid  # noqa: E402

__all__ = [
    "C_UPF",
    "CUTOFF",
    "ETA",
    "LATTICE",
    "POSITIONS",
    "RC",
    "SI_UPF",
    "angular",
    "dense_session",
    "prepare",
    "seed_wfc",
    "simpson_vhat",
    "vloc_g_c",
    "vloc_lr_oracle",
    "vsr_spline",
]

SI_UPF = REPO_ROOT / "tests" / "data" / "Si.pz-n-nc.UPF"
C_UPF = REPO_ROOT / "tests" / "data" / "C.LDA.UPF"
LATTICE = 8.0
CUTOFF = 1.0
RC = 2.5
ETA = 15.0
POSITIONS = np.array([[4.0, 4.0, 4.0]])


def angular(upf: dict) -> np.ndarray:
    return np.array(
        [int(beta["angular_momentum"]) for beta in upf["nonlocal"]["beta"]], dtype=np.int32
    )


def vloc_g_c(
    session: Session, bags: list[dict], positions: np.ndarray, species_index: np.ndarray
) -> np.ndarray:
    """参考 ``vloc_g``（C-order）：``Σ_κ calc_vloc(Σ_{a∈κ} e^{-iG·τ_a})``（既有核）。"""
    g_cart = np.asarray(_g_cart_grid(session))
    index = np.asarray(species_index)
    total = np.zeros(g_cart.shape[0], dtype=np.complex128)
    for kappa, bag in enumerate(bags):
        weights = (index == kappa).astype(np.float64)
        factor = calc_structure_factor(g_cart, positions, weights=weights)
        mesh = bag["mesh"]
        total += calc_vloc(
            g_cart,
            factor,
            mesh["r"],
            mesh["rab"],
            bag["local"],
            float(session.volume),
            float(bag["header"]["z_valence"]),
        )
    return total


def prepare(
    session: Session,
    bags: list[dict],
    positions: np.ndarray,
    species_index: np.ndarray,
    *,
    rc: object = None,
    eta: float = ETA,
    cutoff: float = CUTOFF,
    lattice: float = LATTICE,
    k_cart: np.ndarray | None = None,
) -> None:
    """setup 链到 init_box_cache + vloc_g push（未 init_vloc_lr_g / 未 ensure psinkr）。"""
    natom = int(positions.shape[0])
    nspecies = len(bags)
    momenta = [angular(bag) for bag in bags]
    nmesh = [int(np.asarray(bag["mesh"]["r"]).size) for bag in bags]
    present = np.array([1 if bag["nlcc"] is not None else 0 for bag in bags], dtype=np.uint8)
    k_points = np.zeros((1, 3)) if k_cart is None else np.asarray(k_cart, dtype=np.float64)
    session.setup((np.eye(3) * lattice).ravel(), cutoff, k_points)
    session.allocate_eigensolve(2, 2)
    session.allocate_kb(np.concatenate(momenta), natom)
    session.allocate_rho()
    session.allocate_potential()
    session.allocate_forces(natom, momenta, nmesh, present, species_index, 4.0)
    charges = np.array(
        [float(bags[int(species_index[a])]["header"]["z_valence"]) for a in range(natom)]
    )
    set_positions_charges(session, positions.copy(), charges)
    init_pwproj_tables(session, bags)
    radii = np.full(nspecies, RC) if rc is None else np.asarray(rc, dtype=np.float64)
    session.allocate_boxes(radii, eta=eta)
    init_box_cache(session, bags)
    session.push_vloc_g(vloc_g_c(session, bags, positions, species_index))


def dense_session(upf: dict) -> Session:
    """单物种 Si 全准备会话（含 vloc_g push；未 init_vloc_lr_g）。"""
    session = Session()
    prepare(session, [upf], POSITIONS, np.zeros(1, dtype=np.int32))
    return session


def seed_wfc(session: Session, ik: int = 0) -> np.ndarray:
    ng = int(session.wave_count(ik))
    generator = np.random.default_rng(20261219 + ik)
    coefficients = (
        generator.normal(size=(2, ng)) + 1j * generator.normal(size=(2, ng))
    ).astype(np.complex128)
    coefficients /= np.linalg.norm(coefficients, axis=1, keepdims=True)
    session.push_wfc(ik, coefficients)
    return coefficients


def vsr_spline(upf: dict, rc: float, eta: float) -> tuple[CubicSpline1D, np.ndarray]:
    """S1 v_sr 参考样条（= 驻留侧 ``build_short_radial_spline`` 同一 C++ CubicSpline1D）。"""
    nodes = np.asarray(upf["mesh"]["r"], dtype=np.float64)
    mesh = rc * np.arange(1, 201, dtype=np.float64) / 200.0
    table = np.asarray(build_mask(eta, rc, mesh), dtype=np.float64)
    mask_spline = CubicSpline1D(mesh, table, "not_a_knot")
    mask_at_nodes = np.where(nodes <= rc, mask_spline.evaluate(nodes), 0.0)
    values = np.asarray(upf["local"], dtype=np.float64) * mask_at_nodes
    return CubicSpline1D(nodes, values, "not_a_knot"), nodes


def simpson_vhat(spline: CubicSpline1D, rc: float, q_values: np.ndarray) -> np.ndarray:
    """独立高分辨率求积（细网格 Simpson；**不是** Gauss-Legendre，禁同实现互证）。"""
    intervals = 100_000
    grid = np.linspace(0.0, rc, intervals + 1)
    step = grid[1] - grid[0]
    values = spline.evaluate(grid)
    weights = np.ones(intervals + 1)
    weights[1:-1:2] = 4.0
    weights[2:-1:2] = 2.0
    weights *= step / 3.0
    out = np.empty(q_values.size)
    for index, momentum in enumerate(q_values):
        argument = momentum * grid
        safe = np.where(argument == 0.0, 1.0, argument)
        sine_quotient = np.where(argument == 0.0, 1.0, np.sin(argument) / safe)
        out[index] = 4.0 * np.pi * float(np.sum(weights * values * grid**2 * sine_quotient))
    return out


def vloc_lr_oracle(
    session: Session, upf: dict, positions: np.ndarray, rc: float, eta: float
) -> np.ndarray:
    """独立 oracle：``vloc_g − (1/Ω)·Σ_a e^{-iG·τ_a}·v̂_sr(|G|)``（直接相位求和 + Simpson 求积）。"""
    g_cart = np.asarray(_g_cart_grid(session))
    g_norm = np.linalg.norm(g_cart, axis=1)
    q_unique, inverse = np.unique(g_norm, return_inverse=True)
    spline, _nodes = vsr_spline(upf, rc, eta)
    vhat = simpson_vhat(spline, rc, q_unique)[inverse] / float(session.volume)
    phase = np.exp(-1j * (g_cart @ positions.T)).sum(axis=1)
    rows = np.asarray(density_g_rows(session))
    vloc_c = np.zeros(g_cart.shape[0], dtype=np.complex128)
    vloc_c[rows] = np.asarray(session.vloc_g(), dtype=np.complex128)
    return vloc_c - phase * vhat
