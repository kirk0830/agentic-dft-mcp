"""wave-22/B2b 共享测试夹具（**不是**测试模块）：psinkr / vloc_lr_g 的会话准备与独立参考。

被 ``test_psinkr.py`` 与 ``test_vloc_lr.py`` 共用（唯一命名，避免 sibling 裸名碰撞）。物理/数值
口径与生产代码独立：``v̂_sr`` 参考用细网格 Simpson（非生产 Gauss–Legendre）、``V_lr`` 参考用
直接相位求和（非既有结构因子核）。
"""

from __future__ import annotations

import math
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


def _vloc_reference(upf: dict):
    """独立参考 ``V_loc(r)``（UPF 网格样条 + 表外库仑尾 ``−Z/r``；Z = ``z_valence``）。"""
    nodes = np.asarray(upf["mesh"]["r"], dtype=np.float64)
    local = np.asarray(upf["local"], dtype=np.float64)
    charge = float(upf["header"]["z_valence"])
    spline = CubicSpline1D(nodes, local, "not_a_knot")

    def evaluate(radius: object) -> np.ndarray:
        query = np.atleast_1d(np.asarray(radius, dtype=np.float64))
        clipped = np.minimum(query, nodes[-1])
        values = np.asarray(spline.evaluate(clipped), dtype=np.float64)
        values = np.where(query <= nodes[0], float(local[0]), values)
        tail = -charge / np.maximum(query, 1e-30)
        return np.where(query <= nodes[-1], values, tail)

    return evaluate


def _radial_nodes(cutoff: float, step: float) -> np.ndarray:
    count = max(4, int(np.ceil(cutoff / step)))
    return np.arange(count + 1, dtype=np.float64) * step


def vsr_spline(
    upf: dict, rc: float, eta: float, *, dr: float = 0.01
) -> tuple[CubicSpline1D, np.ndarray]:
    """独立参考 ``v_sr``（**修复版 mask**）：``V_loc(r) − (m*V_loc)(r)``（Ha）。

    ADR-0087 增补 A2：旧裸 ``V_loc·m`` 公式构造已删除；本参考与 C++ 被测实现**不同求积
    路线**——角度积分用闭式 ``∫_{−1}^{1} V(√(r²+s²−2rsμ)) dμ = (1/(rs))∫_{|r−s|}^{r+s} t V(t) dt``
    （C++ 用 32 点 cosθ Gauss–Legendre），径向用细网格 Simpson（C++ 用 s 上复合 Simpson）；
    mask 表 = ``adm.scf.atom_box.build_mask`` 唯一源（200 点，``r > rc`` 严格 0）。
    """
    vloc = _vloc_reference(upf)
    mesh = rc * np.arange(1, 201, dtype=np.float64) / 200.0
    mask = np.asarray(build_mask(float(eta), float(rc), mesh), dtype=np.float64)
    mask_spline = CubicSpline1D(mesh, mask, "not_a_knot")

    def mask_at(radius: np.ndarray) -> np.ndarray:
        values = np.asarray(mask_spline.evaluate(np.asarray(radius, dtype=np.float64)),
                            dtype=np.float64)
        return np.where(np.asarray(radius) <= rc, values, 0.0)

    # 累计积分 F(x) = ∫_0^x t·V_loc(t) dt（细网格梯形；x 上界覆盖 r + s ≤ 2rc）。
    top = 2.0 * float(rc) + 1.0
    intervals = 40000
    grid = np.linspace(0.0, top, intervals + 1)
    integrand = grid * vloc(grid)
    cumulative = np.concatenate(
        ([0.0], np.cumsum(0.5 * (integrand[1:] + integrand[:-1]) * np.diff(grid)))
    )

    def antiderivative(x: np.ndarray) -> np.ndarray:
        return np.interp(x, grid, cumulative)

    nodes = _radial_nodes(float(rc), dr)
    s_count = 2000
    s_grid = np.linspace(0.0, float(rc), s_count + 1)
    s_weights = np.ones(s_count + 1)
    s_weights[1:-1:2] = 4.0
    s_weights[2:-1:2] = 2.0
    s_weights *= float(s_grid[1] - s_grid[0]) / 3.0
    s_mask = mask_at(s_grid) * s_grid
    values = np.empty(nodes.size, dtype=np.float64)
    for index, radius in enumerate(nodes):
        if radius > rc:
            values[index] = 0.0
            continue
        if radius == 0.0:
            convolution = 4.0 * np.pi * float(
                np.sum(s_weights * s_grid * s_mask * vloc(s_grid))
            )
        else:
            inner = antiderivative(radius + s_grid) - antiderivative(np.abs(radius - s_grid))
            convolution = (
                2.0 * np.pi / radius * float(np.sum(s_weights * s_mask * inner))
            )
        values[index] = float(vloc(radius)[0]) - convolution
    return CubicSpline1D(nodes, values, "not_a_knot"), nodes


def vsr_spline_erf(
    upf: dict, beta_er: float, rmax_sr: float, *, dr: float = 0.01
) -> tuple[CubicSpline1D, np.ndarray, float]:
    """独立参考 ``v_sr``（``method="erf"``）：``V_loc(r) + Z·erf(β_er r)/r``（Ha）。

    ``r→0`` 用解析极限 ``V_loc(0) + 2Zβ_er/√π``；``Z`` = UPF ``z_valence``（与 ``calc_vloc``
    同源）。返回 ``(样条, 节点, 截断半径 rmax_sr)``。
    """
    vloc = _vloc_reference(upf)
    charge = float(upf["header"]["z_valence"])
    nodes = _radial_nodes(float(rmax_sr), dr)
    radial = np.empty(nodes.size, dtype=np.float64)
    limit = float(vloc(0.0)[0]) + 2.0 * charge * beta_er / np.sqrt(np.pi)
    for index, radius in enumerate(nodes):
        if radius > float(rmax_sr):
            radial[index] = 0.0
        elif radius < 1e-5:
            radial[index] = limit
        else:
            radial[index] = float(vloc(radius)[0]) + charge * math.erf(beta_er * radius) / radius
    return CubicSpline1D(nodes, radial, "not_a_knot"), nodes, float(rmax_sr)


def vsr_reference(
    upf: dict,
    method: str = "mask",
    rc: float = RC,
    eta: float = ETA,
    *,
    beta_er: float = 0.5,
    rmax_sr: float = 20.0,
) -> tuple[CubicSpline1D, float]:
    """按 ``method`` 取独立参考 ``v_sr`` 样条与截断半径（mask / erf）。"""
    if method == "erf":
        spline, _nodes, cutoff = vsr_spline_erf(upf, beta_er, rmax_sr)
        return spline, cutoff
    if method != "mask":
        raise ValueError(f"未知 method {method!r}")
    spline, _nodes = vsr_spline(upf, rc, eta)
    return spline, float(rc)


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
    session: Session,
    upf: dict,
    positions: np.ndarray,
    rc: float,
    eta: float,
    *,
    method: str = "mask",
    beta_er: float = 0.5,
    rmax_sr: float = 20.0,
) -> np.ndarray:
    """独立 oracle：``vloc_g − (1/Ω)·Σ_a e^{-iG·τ_a}·v̂_sr(|G|)``（直接相位求和 + Simpson 求积）。

    ``method="mask"``：``v_sr = V_loc − m*V_loc``（独立解析角积分 + 细网格 Simpson 参考，
    ``vsr_spline``）；``method="erf"``：``v_sr = V_loc + Z erf(β_er r)/r``（``vsr_spline_erf``）。
    """
    g_cart = np.asarray(_g_cart_grid(session))
    g_norm = np.linalg.norm(g_cart, axis=1)
    q_unique, inverse = np.unique(g_norm, return_inverse=True)
    spline, cutoff = vsr_reference(
        upf, method, rc, eta, beta_er=beta_er, rmax_sr=rmax_sr
    )
    vhat = simpson_vhat(spline, cutoff, q_unique)[inverse] / float(session.volume)
    phase = np.exp(-1j * (g_cart @ positions.T)).sum(axis=1)
    rows = np.asarray(density_g_rows(session))
    vloc_c = np.zeros(g_cart.shape[0], dtype=np.complex128)
    vloc_c[rows] = np.asarray(session.vloc_g(), dtype=np.complex128)
    return vloc_c - phase * vhat
