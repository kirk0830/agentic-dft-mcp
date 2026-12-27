"""wave-22/B5b 共享测试夹具（**不是**测试模块）：vloc_sr/vloc_lr threads act 的会话准备与参考。

被 ``test_box_vloc_act.py`` / ``test_box_vloc_lifecycle.py`` 共用。物理/数值口径与生产代码
**独立**：新路 oracle 用 numpy 直接 scatter-add + 既有 ``fft_grid_to_g``（不消费 C++
``accumulate_boxes_to_grid``）；``v_sr`` 参考用 Python ``CubicSpline1D`` 直积样条
（``vsr_spline``）；``V_lr`` 参考用直接相位求和 + 细网格 Simpson（``vloc_lr_oracle``）。
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
for _extra in (REPO_ROOT / "python", REPO_ROOT / "tests" / "python"):
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

from adm.scf import enumerate_planewaves  # noqa: E402
from adm.scf.hamiltonian import hpsi_kb_blocks, hpsi_kinetic, hpsi_potential  # noqa: E402
from adm.scf.hamiltonian_gpu import calc_kb_factorization  # noqa: E402
from adm.scf.planewave import fft_g_to_grid, fft_grid_to_g  # noqa: E402
from adm.session import (  # noqa: E402
    Session,
    density_g_rows,
    init_box_cache,
    init_pwproj_tables,
    init_vloc_lr_g,
    scatter_rows,
    set_positions_charges,
)
from adm.session._kb_blocks import kb_c_block_layout  # noqa: E402
from resident_blocks_cases import simpson_vhat, vloc_g_c, vsr_spline  # noqa: E402

__all__ = [
    "C_PATH",
    "CUTOFF",
    "ETA",
    "LENGTH",
    "POSITIONS",
    "PP_PATH",
    "RC",
    "act",
    "canonical",
    "index_map",
    "keep_only",
    "lr_oracle_multispecies",
    "multispecies_problem",
    "problem",
    "random_psi",
    "rel",
    "synthetic_bag",
    "vsr_oracle",
]

LENGTH = 10.0
CUTOFF = 6.0
RC = 4.0
ETA = 15.0
POSITIONS = np.array([[4.13, 5.27, 4.81]])
PP_PATH = REPO_ROOT / "tests" / "data" / "Si.pz-n-nc.UPF"
C_PATH = REPO_ROOT / "tests" / "data" / "C.LDA.UPF"


#: 合成投影子支撑截断（< rc=4.0 且 < 多原子用例 rc=3.2 ⇒ Wang 前提 r_c > r_0 成立；
#: Gaussian 尾在此截断不改变光滑族精度结论）。
SYNTH_SUPPORT = 3.0


def synthetic_bag(upf: dict) -> dict:
    """合成光滑袋：光滑局域势 + 光滑投影子（l=1 两 ζ；β(r) = e^{-2r²}·r / e^{-3r²}·r，支撑截断 < rc）。

    合成 betas 显式带 ``index`` 与 ``cutoff_radius``（= 合成支撑截断，物理 r_0 语义）。
    """
    mesh_r = np.asarray(upf["mesh"]["r"], dtype=np.float64)
    beta = [
        {"angular_momentum": 1,
         "index": 1,
         "cutoff_radius": SYNTH_SUPPORT,
         "radial": np.where(mesh_r < SYNTH_SUPPORT,
                            mesh_r * np.exp(-2.0 * mesh_r**2) * mesh_r, 0.0)},
        {"angular_momentum": 1,
         "index": 2,
         "cutoff_radius": SYNTH_SUPPORT,
         "radial": np.where(mesh_r < SYNTH_SUPPORT,
                            mesh_r * np.exp(-3.0 * mesh_r**2) * mesh_r, 0.0)},
    ]
    return {
        **upf,
        "local": -3.0 * np.exp(-(mesh_r / 0.9) ** 2),
        "nonlocal": {"beta": beta, "dij": np.array([[0.5, 0.0], [0.0, 0.3]], dtype=np.float64)},
    }


def random_psi(ng: int, nband: int = 2, seed: int = 20261220) -> np.ndarray:
    rng = np.random.default_rng(seed)
    values = rng.normal(size=(nband, ng)) + 1j * rng.normal(size=(nband, ng))
    return values / np.linalg.norm(values, axis=1, keepdims=True)


def rel(values: np.ndarray, reference: np.ndarray) -> float:
    return float(np.linalg.norm(values - reference) / np.linalg.norm(reference))


def problem(
    bag: dict,
    *,
    refine: int | None = None,
    nband: int = 2,
    cache: bool = True,
    kb: bool = False,
    lr: bool = True,
    eta: float = ETA,
) -> SimpleNamespace:
    """setup 链：boxes + pwproj + vloc_g push + init_box_cache (+ init_vloc_lr_g)。"""
    session = Session()
    angular = [int(item["angular_momentum"]) for item in bag["nonlocal"]["beta"]]
    session.setup((np.eye(3) * LENGTH).ravel(), CUTOFF, np.zeros((1, 3)))
    session.allocate_eigensolve(nband, 2)
    session.allocate_kb(np.asarray(angular, dtype=np.int32), 1)
    session.allocate_potential()
    session.allocate_rho()
    session.allocate_forces(
        1, [np.asarray(angular, dtype=np.int32)], [int(np.asarray(bag["mesh"]["r"]).size)],
        np.array([0], dtype=np.uint8), np.zeros(1, dtype=np.int32), 4.0 * CUTOFF,
    )
    session.push_positions(POSITIONS)
    set_positions_charges(session, POSITIONS, np.array([4.0]))
    basis = enumerate_planewaves(np.eye(3) * LENGTH, CUTOFF)
    rows = np.asarray(session.map_wave(0).g_index_glb, dtype=np.int64).reshape(-1)
    blocks: list = []
    offsets: list = []
    if kb:
        triples = np.asarray(session.map_wave(0).g_miller_index).reshape(-1, 3)
        g_cart = triples @ np.asarray(basis["reciprocal"], dtype=np.float64)
        session.push_kinetic(0, 0.5 * np.einsum("ij,ij->i", g_cart, g_cart))
        session.push_g_shifted(0, g_cart)
        projectors, coupling = calc_kb_factorization(
            bag["nonlocal"]["beta"], bag["nonlocal"]["dij"], POSITIONS, g_cart,
            bag["mesh"]["r"], bag["mesh"]["rab"],
        )
        # 无公开 push_kb_p（kb_p 由驻留算 P 内核写）⇒ 夹具经 context 内部写句柄供数。
        session._impl._context.kb_p(0, writeable=True)[:] = projectors
        session._impl._context.push_kb_c_block(0, np.asarray(coupling, dtype=np.float64).reshape(-1))
        blocks, offsets = kb_c_block_layout(session)
    init_pwproj_tables(session, [bag])
    declarations = {} if refine is None else {"box_refine_by_species": np.array([refine])}
    session.allocate_boxes(np.array([RC]), eta=eta, **declarations)
    if cache:
        init_box_cache(session, [bag])
    session.push_vloc_g(vloc_g_c(session, [bag], POSITIONS, np.zeros(1, dtype=np.int32)))
    if lr:
        init_vloc_lr_g(session, "mask")
    return SimpleNamespace(
        session=session, rows=rows, blocks=blocks, offsets=offsets,
        shape=tuple(int(v) for v in basis["grid_shape"]), npt=int(basis["npt"]),
    )


def keep_only(session: Session, items: list[tuple[str, str, str | None]]) -> None:
    """默认项（除 kinetic）删掉后挂给定项（expr = kinetic + items）。"""
    session.edit_operator_expression("reset")
    for name in ("vxc", "vh", "vloc", "kb"):
        session.edit_operator_expression("remove", name=name)
    for name, kind, strategy in items:
        session.edit_operator_expression("add", name=name, kind=kind, strategy=strategy)


def act(session: Session, psi: np.ndarray | None, out: np.ndarray | None = None) -> np.ndarray:
    result = np.zeros_like(psi) if out is None else out
    session.hpsi(0, psi, result)
    return result


def canonical(case: SimpleNamespace, psi: np.ndarray) -> np.ndarray:
    """canonical 倒空间参考：kinetic + V_loc(G)（vloc_g）+ KB 倒空间。"""
    session = case.session
    grows = np.asarray(density_g_rows(session), dtype=np.int64)
    vloc_c = scatter_rows(np.asarray(session.vloc_g(), dtype=np.complex128), grows, case.npt)
    return np.asarray(
        hpsi_kinetic(psi, np.asarray(session.kinetic(0)))
        + hpsi_potential(psi, vloc_c, case.rows, case.shape)
        + hpsi_kb_blocks(psi, session.kb_p(0), case.blocks, case.offsets, float(session.volume)),
        dtype=np.complex128,
    )


def index_map(session: Session, refine: int) -> np.ndarray:
    """独立参考：B1 origin/spacing 公度整数算术 → stencil 网格 C-order 节点下标。"""
    origin = np.asarray(session.box_grid_origin(), dtype=np.float64).reshape(-1, 3)
    spacing = np.asarray(session.box_grid_spacing(), dtype=np.float64).reshape(-1, 3)
    shapes = np.rint(np.asarray(session.box_grid_shape(), dtype=np.float64)).astype(np.int64)
    shapes = shapes.reshape(-1, 3)
    mesh = np.array([session.ngrid_x, session.ngrid_y, session.ngrid_z], dtype=np.int64)
    lattice = np.asarray(session.lattice(), dtype=np.float64).reshape(3, 3)
    step = np.diag(lattice) / mesh
    chunks: list[np.ndarray] = []
    for box in range(origin.shape[0]):
        axes = [
            np.rint(
                (origin[box, axis] + np.arange(int(shapes[box, axis])) * spacing[box, axis])
                * float(refine) / step[axis]
            ).astype(np.int64) % (int(refine) * mesh[axis])
            for axis in range(3)
        ]
        grid_x, grid_y, grid_z = np.meshgrid(axes[0], axes[1], axes[2], indexing="ij")
        chunks.append(
            ((grid_x * (refine * mesh[1]) + grid_y) * (refine * mesh[2]) + grid_z).reshape(-1)
        )
    return np.concatenate(chunks)


def vsr_oracle(
    session: Session, bags: list[dict], rc: np.ndarray, positions: np.ndarray,
    species_index: np.ndarray, psi: np.ndarray, shape: tuple[int, int, int], rows: np.ndarray,
    *, eta: float = ETA,
) -> np.ndarray:
    """新路独立 oracle：盒点 v_sr（Python S1 样条）× ψ(r) → scatter-add → ``fft_grid_to_g``。"""
    nband = int(psi.shape[0])
    npt = int(np.prod(shape))
    index = index_map(session, 1)
    field_g = np.zeros((nband, npt), dtype=np.complex128)
    field_g[:, rows] = psi
    field_r = np.asarray(fft_g_to_grid(field_g, shape), dtype=np.complex128)
    origin = np.asarray(session.box_grid_origin(), dtype=np.float64).reshape(-1, 3)
    spacing = np.asarray(session.box_grid_spacing(), dtype=np.float64).reshape(-1, 3)
    shapes = np.rint(np.asarray(session.box_grid_shape(), dtype=np.float64)).astype(np.int64)
    shapes = shapes.reshape(-1, 3)
    parts: list[np.ndarray] = []
    for box in range(origin.shape[0]):
        kappa = int(species_index[box])
        spline, _nodes = vsr_spline(bags[kappa], float(rc[kappa]), eta)
        axes = [
            origin[box, axis] + np.arange(int(shapes[box, axis])) * spacing[box, axis]
            - positions[box, axis]
            for axis in range(3)
        ]
        grid_x, grid_y, grid_z = np.meshgrid(axes[0], axes[1], axes[2], indexing="ij")
        radii = np.sqrt(grid_x.ravel() ** 2 + grid_y.ravel() ** 2 + grid_z.ravel() ** 2)
        parts.append(np.where(radii <= float(rc[kappa]), spline.evaluate(radii), 0.0))
    box_values = field_r[:, index] * np.concatenate(parts)[None, :]
    grid = np.zeros((nband, npt), dtype=np.complex128)
    for band in range(nband):
        np.add.at(grid[band], index, box_values[band])
    return np.asarray(fft_grid_to_g(grid, shape), dtype=np.complex128)[:, rows]


def lr_oracle_multispecies(
    session: Session, bags: list[dict], positions: np.ndarray, species_index: np.ndarray,
    rc: np.ndarray,
) -> np.ndarray:
    """vloc_lr 独立 oracle（多物种）：``vloc_g − (1/Ω)·Σ_a e^{-iG·τ_a}·v̂_sr(|G|)``（Simpson）。"""
    from adm.session._staging import _g_cart_grid  # noqa: PLC0415

    grows = np.asarray(density_g_rows(session), dtype=np.int64)
    npt = int(session.ngrid_x) * int(session.ngrid_y) * int(session.ngrid_z)
    oracle = scatter_rows(np.asarray(session.vloc_g(), dtype=np.complex128), grows, npt)
    g_cart = np.asarray(_g_cart_grid(session), dtype=np.float64)
    q_unique, inverse = np.unique(np.linalg.norm(g_cart, axis=1), return_inverse=True)
    for kappa, bag in enumerate(bags):
        subset = positions[np.asarray(species_index) == kappa]
        spline, _ = vsr_spline(bag, float(rc[kappa]), ETA)
        vhat = simpson_vhat(spline, float(rc[kappa]), q_unique)[inverse]
        oracle -= np.exp(-1j * (g_cart @ subset.T)).sum(axis=1) * vhat / float(session.volume)
    return oracle


def multispecies_problem(si_upf: dict, c_upf: dict) -> SimpleNamespace:
    """2 物种（Si rc=2.5 / C rc=1.6，nchan 4/8）+ 球格点阶数 + vloc_lr setup 链。"""
    bags = [si_upf, c_upf]
    rc_rows = np.array([2.5, 1.6], dtype=np.float64)
    positions = np.array([[1.5, 1.5, 1.5], [4.0, 4.0, 4.0]])
    species_index = np.array([0, 1], dtype=np.int32)
    momenta = [[int(b["angular_momentum"]) for b in bag["nonlocal"]["beta"]] for bag in bags]
    session = Session()
    session.setup((np.eye(3) * 8.0).ravel(), 1.0, np.zeros((1, 3)))
    session.allocate_eigensolve(2, 2)
    session.allocate_kb(np.asarray(momenta[0] + momenta[1], dtype=np.int32), 2)
    session.allocate_potential()
    session.allocate_rho()
    session.allocate_forces(
        2, [np.asarray(item, dtype=np.int32) for item in momenta],
        [int(np.asarray(bag["mesh"]["r"]).size) for bag in bags],
        np.zeros(2, dtype=np.uint8), species_index, 4.0,
    )
    set_positions_charges(session, positions, np.array([4.0, 4.0]))
    init_pwproj_tables(session, bags)
    session.allocate_boxes(
        rc_rows, eta=ETA, spherical_radial_order=6, spherical_angular_order=7
    )
    init_box_cache(session, bags)
    session.push_vloc_g(vloc_g_c(session, bags, positions, species_index))
    init_vloc_lr_g(session, "mask")
    rows = np.asarray(session.map_wave(0).g_index_glb, dtype=np.int64).reshape(-1)
    shape = (int(session.ngrid_x), int(session.ngrid_y), int(session.ngrid_z))
    return SimpleNamespace(
        session=session, bags=bags, rc=rc_rows, positions=positions,
        species_index=species_index, rows=rows, shape=shape, npt=int(np.prod(shape)),
    )
