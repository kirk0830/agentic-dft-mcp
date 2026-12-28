"""AO-P04 局域势点值/矩阵块硬门测试（U1 统一 vloc_lr 链 + AO-P03 统一回积）。

覆盖卡 §5 全部门禁：
  1. 合成解析 V_loc 与 tracked UPF 两档、method="erf"/"mask" 点势随 g_cut 收敛（独立高 G 参考）；
  2. 矩阵元 Hermitian 与独立加密点集双重积分参考收敛、多 k 共享一次 V(r_g)；
  3. 非轴向单原子位移力中心差分 FD（δ=1e-4/2e-4）与解析导数场积分交叉核对；
  4. 仅用公开原语重组 V_tot 与 H(R) < 1e-12；
  5. push_field 干预 + initialize=False 生效、v_sr 表干预、同参数重复调用缓存不重建；
  6. 非法输入可恢复错误。

Becke 划分显式传自收敛 image_shell=4（atom_radii=3.5, cell=12 Bohr 下实测
shell 4→5 的 p 最大差 2.22e-16 < 1e-11，避开上游默认 shell=2 的 ~1e-2 截断误差）。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.interpolate import CubicSpline
from scipy.special import erf

REPO_ROOT = Path(__file__).resolve().parents[3]
for _extra in (REPO_ROOT / "python", REPO_ROOT / "tests" / "python"):
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

pytest.importorskip("adm._core", reason="需要 C++ 扩展 adm._core")

from adm import _core  # noqa: E402
from adm.ao import (  # noqa: E402
    assemble_vloc_k_blocks,
    assemble_vloc_matrix_blocks,
    calc_co_moving_quadrature_weights,
    calc_system_layout,
    eval_ao_basis_on_points,
    eval_vloc_on_points,
    fold_to_k,
    integrate_field_matrix_blocks,
)
from adm.ao import vloc as vloc_module  # noqa: E402
from adm.ao.co_point_set import (  # noqa: E402
    build_ao_co_moving_point_set,
    co_moving_points,
)
from adm.ao.sparse import calc_dense  # noqa: E402
from adm.io import read_upf  # noqa: E402
from adm.mcp import SessionRegistry, push_field  # noqa: E402
from adm.scf import eval_g_field_on_points, eval_vloc_sr_on_points  # noqa: E402
from adm.scf.potential import calc_structure_factor, calc_vloc  # noqa: E402
from adm.session import (  # noqa: E402
    Session,
    density_g_rows,
    init_vloc_lr_g,
    scatter_rows,
    set_positions_charges,
)
from adm.session._vloc_glist import calc_vloc_lr_on_g_list  # noqa: E402
from .conftest import gaussian_basis  # noqa: E402

A_SMALL = 8.0
CELL_SMALL = np.eye(3) * A_SMALL
POS_SMALL = np.array([[2.0, 2.0, 2.0], [6.0, 6.0, 6.0]])
Z_ION = 4.0
CHARGES = np.array([Z_ION, Z_ION])
PTS = np.array(
    [
        [4.0, 4.0, 4.0],  # 两原子连线中点（重叠区）
        [3.0, 3.0, 3.0],
        [1.0, 1.0, 1.0],
        [0.6, 2.2, 2.7],  # r > 0.5 Bohr 近核
        [4.2, 4.1, 3.9],
        [7.0, 2.0, 1.5],
    ],
    dtype=np.float64,
)
G_CUTS = (3.0, 4.5, 6.0, 8.0)
IMAGE_SHELL = 5  # s=2/radius=3 下 shell 5→6 的单镜像权漂移 3.8e-14（4→5 仍 4.5e-11）


def _g_list(cut: float, lattice: float = A_SMALL) -> np.ndarray:
    """闭球 ``|G| ≤ cut`` 的独立简单立方倒格矢列表（Bohr⁻¹，含 G=0）。"""
    step = 2.0 * np.pi / lattice
    limit = int(np.ceil(cut / step)) + 1
    values = np.arange(-limit, limit + 1, dtype=np.float64)
    triple = np.stack(np.meshgrid(values, values, values, indexing="ij"), axis=-1).reshape(-1, 3)
    vectors = triple * step
    return vectors[np.linalg.norm(vectors, axis=1) <= cut]


def _direct_g_sum(g_cart: np.ndarray, field_g: np.ndarray, points: np.ndarray) -> np.ndarray:
    """独立 numpy 直接级数求和 ``Re Σ field_g·e^{+iG·r}``（不调 eval_g_field_on_points）。"""
    phase = np.exp(1j * (np.asarray(points) @ np.asarray(g_cart).T))
    return np.real(phase @ np.asarray(field_g))


def _reference_potential(
    g_cut: float, cell: float, positions: np.ndarray, radial: tuple, points: np.ndarray
) -> np.ndarray:
    """独立高 G 参考：calc_vloc 系数 + numpy 直接级数（无范围分离）。"""
    r, rab, local = radial
    g = _g_list(g_cut, cell)
    structure = calc_structure_factor(g, positions)
    coeff = calc_vloc(g, structure, r, rab, local, float(cell) ** 3, Z_ION)
    return _direct_g_sum(g, coeff, points)


def _synthetic_bag() -> dict:
    """解析局域势 ``V_loc = −Z erf(β_p r)/r``（β_p=1.0 Bohr⁻¹，有 −Z/r 尾）。"""
    r = np.arange(0.0, 40.0001, 0.04)
    rab = np.full_like(r, 0.04)
    beta_p = 1.0
    local = -Z_ION * erf(beta_p * r) / np.where(r > 0.0, r, 1.0)
    local[0] = -2.0 * Z_ION * beta_p / np.sqrt(np.pi)
    return {"mesh": {"r": r, "rab": rab}, "local": local, "header": {"z_valence": Z_ION}}


def _build_session(
    bag: dict,
    positions: np.ndarray,
    cell: float,
    angular: np.ndarray,
    *,
    charges: np.ndarray | None = None,
) -> Session:
    """干净非盒最小前置：setup + allocate_eigensolve + allocate_forces + vloc_g push。"""
    session = Session()
    nmesh = int(np.asarray(bag["mesh"]["r"]).size)
    species = np.zeros(positions.shape[0], dtype=np.int32)
    session.setup((np.eye(3) * cell).ravel(), 4.0, np.zeros((1, 3)))
    session.allocate_eigensolve(2, 2)
    session.allocate_forces(
        positions.shape[0], [angular], [nmesh], np.array([0], dtype=np.uint8), species, 4.0
    )
    set_positions_charges(
        session, positions.copy(), (CHARGES if charges is None else charges).copy()
    )
    session.allocate_potential()
    _push_vloc_g(session, bag, positions, cell)
    return session


def _push_vloc_g(session: Session, bag: dict, positions: np.ndarray, cell: float) -> None:
    """从显式径向表把 ``vloc_g`` 推进驻留槽（density 倒空间行序）。"""
    rows = np.asarray(density_g_rows(session), dtype=np.int64)
    triples = np.asarray(session.map_density().g_miller_index, dtype=np.float64).reshape(-1, 3)
    reciprocal = np.asarray(session.reciprocal(), dtype=np.float64).reshape(3, 3)
    npt = int(session.ngrid_x) * int(session.ngrid_y) * int(session.ngrid_z)
    g_cart = np.asarray(scatter_rows(triples @ reciprocal, rows, npt)[rows], dtype=np.float64)
    r = np.asarray(bag["mesh"]["r"], dtype=np.float64)
    rab = np.asarray(bag["mesh"]["rab"], dtype=np.float64)
    local = np.asarray(bag["local"], dtype=np.float64)
    coeff = calc_vloc(
        g_cart, calc_structure_factor(g_cart, positions), r, rab, local,
        float(cell) ** 3, float(bag["header"]["z_valence"]),
    )
    session.push_vloc_g(coeff)


@pytest.fixture(scope="module")
def analytic_and_upf():
    """合成解析 V_loc 与 tracked Si.pz-n-nc.UPF 两档会话 + 参考参数。"""
    upf = read_upf(REPO_ROOT / "tests" / "data" / "Si.pz-n-nc.UPF")
    angular = np.asarray(
        [int(beta["angular_momentum"]) for beta in upf["nonlocal"]["beta"]], dtype=np.int32
    )
    bag = _synthetic_bag()
    syn = _build_session(bag, POS_SMALL, A_SMALL, angular)
    upf_session = _build_session(upf, POS_SMALL, A_SMALL, angular)
    try:
        yield {
            "syn": (syn, bag, (bag["mesh"]["r"], bag["mesh"]["rab"], bag["local"]), 5.0, 12.0),
            "upf": (
                upf_session, upf,
                (upf["mesh"]["r"], upf["mesh"]["rab"], upf["local"]), 4.0, 18.0,
            ),
        }
    finally:
        syn.close()
        upf_session.close()


def test_point_potential_convergence_two_tracks_two_methods(analytic_and_upf) -> None:
    """两档 × 两 method 的点势收敛、n_G 与独立高 G 参考误差对比。"""
    for track, (session, bag, radial, mask_rc, g_ref) in analytic_and_upf.items():
        ref_high = _reference_potential(g_ref, A_SMALL, POS_SMALL, radial, PTS)
        ref_check = _reference_potential(g_ref + 2.0, A_SMALL, POS_SMALL, radial, PTS)
        drift = float(np.max(np.abs(ref_high - ref_check)))
        if track == "syn":
            assert drift < 1e-6  # 解析势参考自收敛 7.8e-16 Ha
        else:
            print(f"UPF_REF_DRIFT_{g_ref}_TO_{g_ref+2} {drift:.6e}")
        for method in ("erf", "mask"):
            errors = []
            for cut in G_CUTS:
                res = eval_vloc_on_points(
                    session, PTS, method=method, g_cut_bohr_inv=cut,
                    mask_rc=mask_rc, species_bag=[bag],
                )
                assert res["method"] == method
                assert np.allclose(res["v_total"], res["v_sr"] + res["v_lr"], rtol=0, atol=1e-14)
                # 驻留网格上满足 |G|<=cut 的真实行数（与 vloc_lr_g 逐行对齐）
                g_grid = np.asarray(
                    np.asarray(session.map_density().g_miller_index, dtype=np.float64).reshape(-1, 3)
                    @ np.asarray(session.reciprocal(), dtype=np.float64).reshape(3, 3)
                )
                assert res["n_g_lr"] == int(np.sum(np.linalg.norm(g_grid, axis=1) <= cut))
                err = float(np.max(np.abs(res["v_total"] - ref_high)))
                errors.append(err)
                print(f"POINT_CONV {track} {method} g_cut={cut} n_G={res['n_g_lr']} err={err:.6e}")
            assert errors[-1] <= errors[0] + 1e-6
            if track == "syn":
                assert errors[-1] < 1e-4
            else:
                # UPF 裸 -Z/r 尾的朴素高 G 级数收敛慢（参考自身 18→20 漂移
                # 1.66e-4 Ha；平台误差 9.39e-4 Ha 来自 U1 径向 FT 求积与参考的
                # 1/G² 尾，非本薄组合层；公开重组逐位一致另见 test_public_primitive_recomposition）
                assert errors[-1] < 1.2e-3


def _becke_weights(
    radial_order: int, angular_order: int, positions: np.ndarray, cell: float,
    *, radius: float = 3.0, s: float = 2.0, check_convergence: bool = False,
):
    """AO-P03 共动点集 + 共动单胞积分点权（外扩球覆盖 Becke 非紧支撑尾）。"""
    point_set = build_ao_co_moving_point_set(
        np.full(positions.shape[0], radius),
        radial_order=radial_order,
        angular_order=angular_order,
    )
    points = co_moving_points(point_set, positions)
    lattice = np.eye(3) * cell
    weights = calc_co_moving_quadrature_weights(
        point_set, positions, lattice=lattice, image_shell=IMAGE_SHELL, s=s
    )
    if check_convergence:
        weights_next = calc_co_moving_quadrature_weights(
            point_set, positions, lattice=lattice, image_shell=IMAGE_SHELL + 1, s=s
        )
        drift = float(np.max(np.abs(weights - weights_next)))
        print(f"BECKE_SHELL_{IMAGE_SHELL}_TO_{IMAGE_SHELL+1} {drift:.6e}")
        assert drift < 1e-11
    return points, weights


def test_matrix_blocks_hermitian_reference_and_k_blocks(analytic_and_upf, tmp_path, monkeypatch) -> None:
    """H(k) Hermitian、独立双重积分加密收敛、多 k 共享一次 V(r_g)。"""
    session, bag, radial, mask_rc, _ = analytic_and_upf["syn"]
    angular = np.asarray(
        [int(beta["angular_momentum"]) for beta in
         read_upf(REPO_ROOT / "tests" / "data" / "Si.pz-n-nc.UPF")["nonlocal"]["beta"]],
        dtype=np.int32,
    )
    cell = 12.0
    positions = np.array([[3.0, 3.0, 3.0], [9.0, 9.0, 9.0]])
    basis = gaussian_basis(tmp_path / "vloc-basis.npz", [0, 1], rcut=5.0, step=0.02)
    bases = [basis]
    mapping = np.zeros(2, dtype=np.int64)
    n_functions, _ = calc_system_layout(bases, mapping)
    assert n_functions == 8
    offsets_R = np.array(
        [[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]],
        dtype=np.int64,
    )
    vloc_kw = dict(method="erf", mask_rc=mask_rc, g_cut_bohr_inv=6.0, species_bag=[bag])
    matrix_session = _build_session(bag, positions, cell, angular)
    try:
        points, weights = _becke_weights(12, 11, positions, cell, check_convergence=True)
        blocks = assemble_vloc_matrix_blocks(
            matrix_session, points, weights, bases, mapping, positions,
            np.eye(3) * cell, offsets_R, **vloc_kw,
        )
        k_points = np.array([[0.0, 0.0, 0.0], [0.15, 0.22, -0.31], [-0.4, 0.1, 0.3]])
        hermitian_worst = 0.0
        for k_point in k_points:
            h_k = calc_dense(fold_to_k({"vloc": blocks}, np.eye(3) * cell, k_point, bases, mapping)["vloc"])
            hermitian_worst = max(hermitian_worst, float(np.max(np.abs(h_k - h_k.conj().T))))
        print(f"MATRIX_HERMITIAN_WORST {hermitian_worst:.6e}")
        assert hermitian_worst < 1e-11

        # 独立双重积分参考：加密点集 + 独立高 G 参考场 + 直接 φ_μ V_ref φ_ν 周期求积
        fine_points, fine_weights = _becke_weights(14, 13, positions, cell)
        v_ref = _reference_potential(6.0, cell, positions, radial, fine_points)
        ref_blocks = _direct_matrix_integral(
            fine_points, fine_weights * v_ref, bases, mapping, positions, cell, offsets_R
        )
        err = max(
            float(np.max(np.abs(blocks[key] - ref_blocks[key])))
            for key in blocks
        )
        print(f"MATRIX_VS_DIRECT_REF {err:.6e}")
        assert err < 1e-4

        # 多 k 点共享一次 V(r_g)（monkeypatch 计数）
        calls = {"vloc": 0, "init": 0}
        orig_vloc = vloc_module.eval_vloc_on_points
        orig_init = vloc_module.init_vloc_lr_g

        def counted_vloc(*args, **kwargs):
            calls["vloc"] += 1
            return orig_vloc(*args, **kwargs)

        def counted_init(*args, **kwargs):
            calls["init"] += 1
            return orig_init(*args, **kwargs)

        monkeypatch.setattr(vloc_module, "eval_vloc_on_points", counted_vloc)
        monkeypatch.setattr(vloc_module, "init_vloc_lr_g", counted_init)
        k_blocks = assemble_vloc_k_blocks(
            matrix_session, k_points, points, weights, bases, mapping, positions,
            np.eye(3) * cell, offsets_R, **vloc_kw,
        )
        assert calls["vloc"] == 1 and calls["init"] == 1
        assert set(k_blocks) == {tuple(float(v) for v in k) for k in k_points}
        direct = calc_dense(fold_to_k({"vloc": blocks}, np.eye(3) * cell, k_points[1], bases, mapping)["vloc"])
        assert np.max(np.abs(calc_dense(k_blocks[tuple(float(v) for v in k_points[1])]) - direct)) < 1e-12
    finally:
        matrix_session.close()


def _direct_matrix_integral(
    points: np.ndarray,
    weighted_field: np.ndarray,
    bases: tuple,
    mapping: np.ndarray,
    positions: np.ndarray,
    cell: float,
    offsets_R: np.ndarray,
) -> dict:
    """独立周期双重积分：手工枚举 bra 镜像 + eval_ao_basis_on_points 直积。"""
    lattice = np.eye(3) * cell
    shifts = np.asarray(
        np.stack(np.meshgrid(*([np.arange(-2, 3)] * 3), indexing="ij"), axis=-1).reshape(-1, 3),
        dtype=np.int64,
    )
    _n_functions, atom_offsets = calc_system_layout(bases, mapping)
    cache: dict[tuple[int, tuple[int, int, int]], np.ndarray] = {}

    def phi_at(atom: int, shift_tuple: tuple[int, int, int], offset_tuple: tuple[int, int, int]):
        key = (atom, shift_tuple, offset_tuple)
        if key not in cache:
            cart = (np.asarray(shift_tuple, dtype=np.float64) + np.asarray(offset_tuple, dtype=np.float64)) @ lattice
            all_phi, _ = eval_ao_basis_on_points(
                bases, mapping, np.zeros_like(positions), points - cart - positions[atom]
            )
            cache[key] = all_phi[:, atom_offsets[atom]:atom_offsets[atom + 1]]
        return cache[key]

    result = {}
    for offset in offsets_R:
        offset_tuple = tuple(int(v) for v in offset)
        for atom_i in range(positions.shape[0]):
            for atom_j in range(positions.shape[0]):
                size_i = atom_offsets[atom_i + 1] - atom_offsets[atom_i]
                size_j = atom_offsets[atom_j + 1] - atom_offsets[atom_j]
                row = np.zeros((size_i, size_j), dtype=np.float64)
                for shift in shifts:
                    bra = phi_at(atom_i, tuple(int(v) for v in shift), (0, 0, 0))
                    if not np.any(bra):
                        continue
                    ket = phi_at(atom_j, tuple(int(v) for v in shift), offset_tuple)
                    row += (bra * weighted_field[:, None]).T @ ket
                result[(atom_i, atom_j, offset_tuple)] = row
    return result


def test_force_central_fd_and_analytic_cross_check(analytic_and_upf) -> None:
    """非轴向单原子位移力中心差分 FD 与解析导数场积分对比（δ 自差）。"""
    session, bag, radial, mask_rc, _ = analytic_and_upf["syn"]
    angular = np.asarray(
        [int(beta["angular_momentum"]) for beta in
         read_upf(REPO_ROOT / "tests" / "data" / "Si.pz-n-nc.UPF")["nonlocal"]["beta"]],
        dtype=np.int32,
    )
    direction = np.array([2.0, 1.0, -3.0]) / np.sqrt(14.0)
    layout = np.array([[0.3, 1.1, 0.7], [1.9, 2.3, 1.4], [3.8, 4.2, 3.5],
                       [5.1, 5.0, 5.4], [6.6, 6.1, 5.9], [7.1, 1.3, 2.8]])
    test_weight = np.asarray([0.7, 1.1, 0.5, 1.3, 0.9, 0.6])
    center = np.array([4.0, 4.0, 4.0])
    n_test = np.exp(-np.sum((layout - center) ** 2, axis=1) / 2.0)
    w_times_n = test_weight * n_test

    def energy_at(displacement: float) -> float:
        positions = POS_SMALL.copy()
        positions[0] += displacement * direction
        set_positions_charges(session, positions, CHARGES)
        _push_vloc_g(session, bag, positions, A_SMALL)
        v = eval_vloc_on_points(
            session, layout, method="erf", g_cut_bohr_inv=6.0,
            species_bag=[bag], initialize=True,
        )["v_total"]
        return float(np.dot(w_times_n, v))

    # 解析导数场：∂V_SR/∂τ_0（同源 v_sr 样条导） + ∂V_LR/∂τ_0（显式 G 系数导）
    set_positions_charges(session, POS_SMALL.copy(), CHARGES)
    _push_vloc_g(session, bag, POS_SMALL, A_SMALL)
    tables = session.vloc_sr_radial_tables()
    spline = CubicSpline(tables["nodes"][0], tables["values"][0])
    dspline = spline.derivative()
    cutoff = float(tables["cutoff_radii"][0])
    limit = int(np.ceil((cutoff + 4.0) / A_SMALL))
    grid = np.stack(
        np.meshgrid(*([np.arange(-limit, limit + 1)] * 3), indexing="ij"), axis=-1
    ).reshape(-1, 3)
    images = grid.astype(np.float64) @ (np.eye(3) * A_SMALL)
    delta = layout[:, None, :] - (POS_SMALL[0] + images[None, :, :])
    dist = np.linalg.norm(delta, axis=-1)
    radial_deriv = np.nan_to_num(np.asarray(dspline(dist)), nan=0.0)
    radial_deriv[dist > cutoff] = 0.0
    dvsr = -np.einsum("gi,gij->gj", radial_deriv, delta / np.where(dist > 0.0, dist, 1.0)[:, :, None])

    rows = np.asarray(density_g_rows(session), dtype=np.int64)
    triples = np.asarray(session.map_density().g_miller_index, dtype=np.float64).reshape(-1, 3)
    reciprocal = np.asarray(session.reciprocal(), dtype=np.float64).reshape(3, 3)
    npt = int(session.ngrid_x) * int(session.ngrid_y) * int(session.ngrid_z)
    g_cart = np.asarray(scatter_rows(triples @ reciprocal, rows, npt)[rows], dtype=np.float64)
    volume = A_SMALL ** 3
    # V_LR(G) = S(G)·[F_loc(G) − v̂_sr(|G|)/Ω]，τ_0 仅经 S_0(G)=e^{−iG·τ_0} 进入：
    # ∂V_LR(G)/∂τ_0·u = −i(G·u)·e^{−iG·τ_0}·[F_loc(G) − v̂_sr(|G|)/Ω]
    core_spline = _core.spline.CubicSpline1D(tables["nodes"][0], tables["values"][0], "not_a_knot")
    q_unique = np.unique(np.linalg.norm(g_cart, axis=1))
    vhat = np.asarray(_core.pw.calc_short_radial_fourier(
        core_spline, tables["nodes"][0], cutoff, q_unique
    ), dtype=np.float64)
    q_index = np.searchsorted(q_unique, np.linalg.norm(g_cart, axis=1))
    r, rab, loc = radial
    unit_vloc = calc_vloc(g_cart, np.ones(g_cart.shape[0]), r, rab, loc, volume, Z_ION)
    lr_g = unit_vloc - vhat[q_index] / volume
    lr_zero = calc_vloc_lr_on_g_list(g_cart, POS_SMALL, np.zeros(2, dtype=np.int64),
                                     [bag], tables, volume)
    assert np.max(np.abs(calc_structure_factor(g_cart, POS_SMALL) * lr_g - lr_zero)) < 1e-10
    assert np.max(np.abs(np.asarray(session.vloc_lr_g()) - lr_zero)) < 1e-10
    dcoeff = -1j * (g_cart @ direction) * np.exp(-1j * (g_cart @ POS_SMALL[0])) * lr_g
    dvlr = eval_g_field_on_points(g_cart, dcoeff, layout, prefactor=1.0, take_real=True)
    analytic = float(np.dot(w_times_n, dvsr @ direction + dvlr))

    fd = {}
    for delta_step in (1e-4, 2e-4):
        fd[delta_step] = (energy_at(delta_step) - energy_at(-delta_step)) / (2.0 * delta_step)
        residual = abs(fd[delta_step] - analytic)
        print(f"FORCE_FD delta={delta_step} fd={fd[delta_step]:.8e} analytic={analytic:.8e} resid={residual:.6e}")
        assert residual < 1e-5
    self_diff = abs(fd[1e-4] - fd[2e-4])
    print(f"FORCE_FD_SELF_DIFF {self_diff:.6e}")
    assert self_diff < 1e-5


def test_public_primitive_recomposition(analytic_and_upf, tmp_path) -> None:
    """硬门 4：仅用公开原语在 Python 侧重组 V_tot 与 H(R) < 1e-12。"""
    session, bag, _radial, mask_rc, _ = analytic_and_upf["syn"]
    angular = np.asarray(
        [int(beta["angular_momentum"]) for beta in
         read_upf(REPO_ROOT / "tests" / "data" / "Si.pz-n-nc.UPF")["nonlocal"]["beta"]],
        dtype=np.int32,
    )
    cell = 12.0
    positions = np.array([[3.0, 3.0, 3.0], [9.0, 9.0, 9.0]])
    basis = gaussian_basis(tmp_path / "recompose-basis.npz", [0, 1], rcut=5.0, step=0.02)
    bases = [basis]
    mapping = np.zeros(2, dtype=np.int64)
    offsets_R = np.array([[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0]], dtype=np.int64)
    for method in ("erf", "mask"):
        local_session = _build_session(bag, positions, cell, angular)
        try:
            kw = dict(method=method, g_cut_bohr_inv=6.0, mask_rc=mask_rc, species_bag=[bag])
            init_vloc_lr_g(local_session, method, mask_rc=mask_rc, species_bag=[bag])
            desc = local_session.vloc_lr_g_descriptor()
            assert desc["method"] == method
            points, weights = _becke_weights(6, 5, positions, cell)
            built = eval_vloc_on_points(local_session, points, **kw)
            built_blocks = assemble_vloc_matrix_blocks(
                local_session, points, weights, bases, mapping, positions,
                np.eye(3) * cell, offsets_R, **kw,
            )
            # 公开原语重组：map_density / reciprocal / density_g_rows / scatter_rows
            rows = np.asarray(density_g_rows(local_session), dtype=np.int64)
            triples = np.asarray(local_session.map_density().g_miller_index, dtype=np.float64).reshape(-1, 3)
            reciprocal = np.asarray(local_session.reciprocal(), dtype=np.float64).reshape(3, 3)
            npt = int(local_session.ngrid_x) * int(local_session.ngrid_y) * int(local_session.ngrid_z)
            g_cart = np.asarray(scatter_rows(triples @ reciprocal, rows, npt)[rows], dtype=np.float64)
            selected = np.linalg.norm(g_cart, axis=1) <= 6.0
            v_lr = eval_g_field_on_points(
                g_cart[selected], local_session.vloc_lr_g()[selected], points, prefactor=1.0
            )
            v_sr = local_session.eval_vloc_sr_on_points(points)
            v_recomposed = v_sr + v_lr
            blocks_recomposed = integrate_field_matrix_blocks(
                v_recomposed, weights, bases, mapping, positions,
                np.eye(3) * cell, offsets_R, points=points,
            )
            dv = float(np.max(np.abs(built["v_total"] - v_recomposed)))
            dh = max(float(np.max(np.abs(built_blocks[key] - blocks_recomposed[key]))) for key in built_blocks)
            print(f"PUBLIC_RECOMPOSE {method} dV={dv:.6e} dH={dh:.6e}")
            assert dv < 1e-12 and dh < 1e-12
        finally:
            local_session.close()


def test_push_field_data_plane_and_cache(analytic_and_upf) -> None:
    """push_field 干预 + initialize=False 生效、v_sr 表干预、同参数重复调用不重建。"""
    session, bag, _radial, mask_rc, _ = analytic_and_upf["syn"]
    kw = dict(method="erf", mask_rc=mask_rc, g_cut_bohr_inv=6.0, species_bag=[bag])
    base = eval_vloc_on_points(session, PTS, **kw)
    count_before = session.vloc_lr_g_build_count
    repeated = eval_vloc_on_points(session, PTS, **kw)
    assert session.vloc_lr_g_build_count == count_before
    assert np.array_equal(base["v_total"], repeated["v_total"])

    registry = SessionRegistry()
    session_id = registry.adopt(session)
    original = np.asarray(session.vloc_lr_g(), dtype=np.complex128).copy()
    rows = np.asarray(density_g_rows(session), dtype=np.int64)
    triples = np.asarray(session.map_density().g_miller_index, dtype=np.float64).reshape(-1, 3)
    reciprocal = np.asarray(session.reciprocal(), dtype=np.float64).reshape(3, 3)
    npt = int(session.ngrid_x) * int(session.ngrid_y) * int(session.ngrid_z)
    g_cart = np.asarray(scatter_rows(triples @ reciprocal, rows, npt)[rows], dtype=np.float64)
    zero_index = int(np.flatnonzero(np.linalg.norm(g_cart, axis=1) == 0.0)[0])
    modified = original.copy()
    modified[zero_index] += 0.25
    pushed = push_field(session_id, "vloc_lr_g", modified.tolist(), registry=registry)
    assert "error" not in pushed
    changed = eval_vloc_on_points(session, PTS, initialize=False, g_cut_bohr_inv=6.0)
    selected = np.linalg.norm(g_cart, axis=1) <= 6.0
    expected_lr = eval_g_field_on_points(g_cart[selected], modified[selected], PTS, prefactor=1.0)
    assert np.max(np.abs(changed["v_lr"] - expected_lr)) < 1e-12
    assert np.max(np.abs((changed["v_total"] - base["v_total"]) - 0.25)) < 1e-12
    # 全表倍乘干预
    doubled = original * 1.3
    push_field(session_id, "vloc_lr_g", doubled.tolist(), registry=registry)
    scaled = eval_vloc_on_points(session, PTS, initialize=False, g_cut_bohr_inv=6.0)
    assert np.max(np.abs(scaled["v_lr"] - 1.3 * base["v_lr"])) < 1e-12
    # v_sr 径向表干预（纯函数 eval_vloc_sr_on_points）
    tables = session.vloc_sr_radial_tables()
    pure_sr = eval_vloc_sr_on_points(
        PTS, POS_SMALL, np.zeros(2, dtype=np.int64), CELL_SMALL,
        tables["values"], tables["nodes"], tables["cutoff_radii"],
    )
    modified_tables = dict(tables)
    modified_tables["values"] = [item * 1.1 for item in tables["values"]]
    changed_sr = eval_vloc_sr_on_points(
        PTS, POS_SMALL, np.zeros(2, dtype=np.int64), CELL_SMALL,
        modified_tables["values"], modified_tables["nodes"], modified_tables["cutoff_radii"],
    )
    assert np.allclose(changed_sr, pure_sr * 1.1, rtol=1e-12, atol=1e-12)


def test_input_validation_recoverable(analytic_and_upf) -> None:
    """非法输入与未就绪驻留表均抛可恢复异常，不崩进程。"""
    session, bag, _radial, mask_rc, _ = analytic_and_upf["syn"]
    with pytest.raises(ValueError, match="points"):
        eval_vloc_on_points(session, np.array([[1.0, 2.0]]), method="erf", species_bag=[bag])
    with pytest.raises(ValueError, match="points"):
        eval_vloc_on_points(session, np.array([[1.0, np.nan, 2.0]]), method="erf", species_bag=[bag])
    with pytest.raises(ValueError, match="g_cut_bohr_inv"):
        eval_vloc_on_points(session, PTS, method="erf", g_cut_bohr_inv=-1.0, species_bag=[bag])
    fresh = _build_session(bag, POS_SMALL, A_SMALL, np.array([0], dtype=np.int32))
    try:
        with pytest.raises(RuntimeError, match="vloc_lr_g 未构建"):
            eval_vloc_on_points(fresh, PTS, initialize=False)
    finally:
        fresh.close()
