"""H1 多极 Hartree 生产卡 1 硬门测试（ADR-0089 增补 B1 §2–§8）。

覆盖：
  1. 自由密度恢复（解析高斯）与 tracked UPF Si 单原子电荷 ``q_atom`` vs ``z_valence``；
  2. G 球 ``±G`` 对称与 ``G·L = 2π k``；解析高斯模型点场 vs 解析 G 级数参考；
  3. 矩阵块回积对比参考矩阵；Ewald ``β`` 不变性（总场与基线场）；
  4. 干净 ``Session()`` 自足（未 setup/allocate）、未 init 可恢复错误、非法参数 ``ValueError``；
  5. 驻留 ``build_count`` 指纹（``d_blocks`` 内容哈希 / ``source_key``）、``inspect`` 返回副本、
     ``push`` 干预 1.5× 比例、非 ``force`` 的 ``init`` 抛 ``RuntimeError`` 保护；
  6. ``v_total = v_sr + v_lr`` 逐位、公开 G 级数与 Python 短程重组对拍 ``< 1e-12``。

零点规范（写死）：方法场与参考 ``V_ref`` 同为 G=0 置零零均值规范——``c_bg = −πQ/(β²Ω)`` 精确补回
Ewald 常数，故逐点直接可比，不做额外去均值。模型自由密度用解析高斯 ``ρ = Z(α/π)^{3/2}e^{−αr²}``
（``α_free = 0.25 Bohr⁻²``，价壳尺度；``α_val = 0.35`` 为略紧的合成价密度），全部测试内合成，
不依赖任何未跟踪数据。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
for _extra in (REPO_ROOT / "python", REPO_ROOT / "tests" / "python"):
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

pytest.importorskip("adm._core", reason="需要 C++ 扩展 adm._core")

from adm.session import (  # noqa: E402
    Session,
    hartree_multipole_build_count,
    inspect_hartree_multipole,
    push_hartree_multipole,
)

from .test_hartree_multipole_kernel import python_sr_reference  # noqa: E402

A_SI = 10.2612
LATTICE = (A_SI / 2.0) * np.array([[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]])
POSITIONS = np.array(
    [[0.0, 0.0, 0.0], [A_SI / 4 + 0.07, A_SI / 4 - 0.03, A_SI / 4 + 0.05]], dtype=np.float64
)
Z_S, ALPHA_FREE, ALPHA_VAL = 4.0, 0.25, 0.35
BETA_T = 0.55
FRAGMENT_RADII = (4.2, 4.6)
G_CUT_REF = 8.0
#: 实测（见 PR）：点场 max 2.45e-4 / rms 7.34e-5 / 矩阵块 max 8.31e-6 Ha；
#: β 不变性总场 1.52e-10 / 基线 8.66e-12 Ha。断言留 ≥2 倍裕量。
POINT_ERR_MAX = 6e-4
POINT_RMS_MAX = 2e-4
MATRIX_ERR_MAX = 5e-5
BETA_TOTAL_MAX = 1e-8
BETA_BASE_MAX = 1e-9


def free_mesh() -> np.ndarray:
    """自由原子径向网格（Bohr，步长 0.002：原点线性外推误差 < 1e-5 相对）。"""
    return np.linspace(0.0, 24.0, 12001)


def gaussian_rhoatom(mesh: np.ndarray, alpha: float = ALPHA_FREE, z_val: float = Z_S) -> np.ndarray:
    """解析高斯自由原子径向表 ``4π r² ρ(r)``（Bohr⁻¹）。"""
    density = z_val * (alpha / np.pi) ** 1.5 * np.exp(-alpha * mesh**2)
    return 4.0 * np.pi * mesh**2 * density


def density_value(points: np.ndarray, alpha: float = ALPHA_VAL) -> np.ndarray:
    """解析周期价密度 ``Σ_{L∈[-1,1]³} Σ_a Z(α/π)^{3/2} e^{−α|x−τ_a−L|²}``（Bohr⁻³）。"""
    total = np.zeros(points.shape[0], dtype=np.float64)
    norm = Z_S * (alpha / np.pi) ** 1.5
    for i in (-1, 0, 1):
        for j in (-1, 0, 1):
            for k in (-1, 0, 1):
                shift = np.array([i, j, k], dtype=np.float64) @ LATTICE
                for atom in POSITIONS:
                    dist = np.linalg.norm(points - (atom + shift), axis=1)
                    total += norm * np.exp(-alpha * dist * dist)
    return total


def reciprocal(lattice: np.ndarray = LATTICE) -> np.ndarray:
    return 2.0 * np.pi * np.linalg.inv(lattice).T


def reference_field(points: np.ndarray, g_cut: float = G_CUT_REF) -> np.ndarray:
    """解析价密度的周期 Hartree 势 G 级数参考（零均值规范；高 ``g_cut`` 自收敛）。"""
    from adm.ao._hartree_multipole_tables import g_sphere
    from adm.scf import eval_g_field_on_points
    from adm.scf.potential import calc_vhartree

    omega = abs(float(np.linalg.det(LATTICE)))
    g_cart, _k = g_sphere(reciprocal(), g_cut, LATTICE)
    q2 = np.einsum("gi,gi->g", g_cart, g_cart)
    phase = np.sum(np.exp(-1j * (g_cart @ POSITIONS.T)), axis=1)
    rho_g = Z_S * np.exp(-q2 / (4.0 * ALPHA_VAL)) * phase
    return eval_g_field_on_points(
        g_cart, calc_vhartree(rho_g / omega, q2), points, prefactor=1.0, take_real=True,
        chunk_size=256,
    )


def model_points() -> np.ndarray:
    """测试点：原胞内随机点 + 近核（r = 0.2..6 Bohr）各向点。"""
    rng = np.random.default_rng(7)
    cell = rng.random((120, 3)) @ LATTICE
    radii = np.array([0.2, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    directions = rng.normal(size=(8, 3))
    directions /= np.linalg.norm(directions, axis=1)[:, None]
    near = POSITIONS[0][None, :] + radii[:, None] * directions
    return np.concatenate([cell, near])


def init_kwargs(**overrides: object) -> dict[str, object]:
    mesh = free_mesh()
    kwargs: dict[str, object] = {
        "positions": POSITIONS,
        "lattice": LATTICE,
        "free_mesh_r": mesh,
        "free_rhoatom": gaussian_rhoatom(mesh),
        "fragment_radii": FRAGMENT_RADII,
        "density_fn": density_value,
        "l_max": 10,
        "beta": BETA_T,
        "g_cut_lr": 6.5,
        "n_r": 192,
        "angular_order": 131,
        "L_c": 2,
        "L_sr": 2,
    }
    kwargs.update(overrides)
    return kwargs


@pytest.fixture(scope="module")
def model_session():
    """T_def 参数（l_max=10, β=0.55, g_cut_lr=6.5, n_r=192, order=131, (4.2,4.6), L_c=2, L_sr=2）。"""
    session = Session()
    session.init_hartree_multipole(**init_kwargs())
    return session


def test_free_density_recovery_and_charge():
    from adm.ao import _hartree_multipole_tables as tables

    mesh = free_mesh()
    free = tables.read_free_density(mesh, gaussian_rhoatom(mesh))
    radii = np.linspace(0.0, free["r_eff"], 1000)
    analytic = Z_S * (ALPHA_FREE / np.pi) ** 1.5 * np.exp(-ALPHA_FREE * radii**2)
    relative = np.max(np.abs(tables.rho_free_of_r(free, radii) - analytic)) / analytic.max()
    assert relative < 1e-5
    assert abs(tables.free_atom_charge(free) - Z_S) < 1e-6
    assert tables.rho_free_of_r(free, np.array([free["r_eff"] + 1.0]))[0] == 0.0
    assert free["clamped_count"] == 0


def test_upf_free_charge_matches_z_valence():
    from adm.ao import _hartree_multipole_tables as tables
    from adm.io import read_upf

    data = read_upf(str(REPO_ROOT / "tests" / "data" / "Si.pz-n-nc.UPF"))
    free = tables.read_free_density(data["mesh"]["r"], data["rhoatom"])
    z_val = float(data["header"]["z_valence"])
    assert abs(tables.free_atom_charge(free) - z_val) < 1e-6
    assert free["clamped_count"] == 0


def test_upf_baseline_init_smoke():
    from adm.io import read_upf

    data = read_upf(str(REPO_ROOT / "tests" / "data" / "Si.pz-n-nc.UPF"))
    session = Session()
    descriptor = session.init_hartree_multipole(
        positions=POSITIONS, lattice=LATTICE, free_mesh_r=data["mesh"]["r"],
        free_rhoatom=data["rhoatom"], fragment_radii=FRAGMENT_RADII, density_fn=density_value,
        l_max=2, beta=BETA_T, g_cut_lr=3.0, n_r=24, angular_order=23, L_c=2, L_sr=3,
        L_free_lat=1, g_cut_free_lr=3.0, L_sr_free=3,
    )
    assert abs(descriptor["q_atom_electrons"] - 4.0) < 1e-6
    assert descriptor["c_bg_base"] < 0.0
    out = session.eval_hartree_multipole_on_points(POSITIONS[0][None, :] + np.array([[1.0, 0.2, -0.3]]))
    assert np.all(np.isfinite(out["v_total"]))


def test_g_sphere_symmetry_and_lattice_relation():
    from adm.ao import _hartree_multipole_tables as tables

    g_cart, k_int = tables.g_sphere(reciprocal(), 6.5, LATTICE)
    assert np.allclose(g_cart @ LATTICE.T, 2.0 * np.pi * k_int, atol=1e-12, rtol=0.0)
    assert np.all(np.linalg.norm(g_cart, axis=1) <= 6.5 + 1e-12)
    keys = {tuple(row) for row in k_int.tolist()}
    assert (0, 0, 0) not in keys
    assert {tuple(-value for value in row) for row in keys} == keys


def test_accuracy_against_analytic_g_reference(model_session):
    points = model_points()
    out = model_session.eval_hartree_multipole_on_points(points)
    delta = out["v_total"] - reference_field(points)
    assert float(np.max(np.abs(delta))) < POINT_ERR_MAX
    assert float(np.sqrt(np.mean(delta**2))) < POINT_RMS_MAX
    assert out["method"] == "multipole_ewald_delta_n"
    assert np.array_equal(out["v_total"], out["v_sr"] + out["v_lr"])
    assert {"v_sr_multipole", "v_sr_free", "v_lr_multipole", "v_lr_free"} <= set(out)
    c_bg = out["descriptor"]["c_bg_multipole"] + out["descriptor"]["c_bg_base"]
    np.testing.assert_allclose(
        out["v_sr"], out["v_sr_multipole"] + out["v_sr_free"] + c_bg, atol=1e-13, rtol=0.0
    )


def test_matrix_blocks_error(model_session, tmp_path):
    from adm.ao import integrate_field_matrix_blocks

    from .conftest import gaussian_basis

    count = 24
    grid_one = (np.arange(count) + 0.5) / count
    mesh = np.stack(np.meshgrid(grid_one, grid_one, grid_one, indexing="ij"), axis=-1)
    grid = mesh.reshape(-1, 3) @ LATTICE
    weights = np.full(grid.shape[0], abs(float(np.linalg.det(LATTICE))) / grid.shape[0])
    basis = gaussian_basis(tmp_path / "h1_basis.npz", [0, 1], rcut=5.0)
    atom_basis = np.array([0, 0])
    offsets = np.zeros((1, 3), dtype=np.int64)
    field_m = model_session.eval_hartree_multipole_on_points(grid)["v_total"]
    field_r = reference_field(grid)
    blocks_m = integrate_field_matrix_blocks(
        field_m, weights, [basis], atom_basis, POSITIONS, LATTICE, offsets, points=grid
    )
    blocks_r = integrate_field_matrix_blocks(
        field_r, weights, [basis], atom_basis, POSITIONS, LATTICE, offsets, points=grid
    )
    assert set(blocks_m) == set(blocks_r)
    worst = max(float(np.max(np.abs(blocks_m[key] - blocks_r[key]))) for key in blocks_r)
    assert worst < MATRIX_ERR_MAX


def test_public_recombination_matches_internal(model_session):
    from adm.scf import eval_g_field_on_points

    points = model_points()
    out = model_session.eval_hartree_multipole_on_points(points)
    descriptor = out["descriptor"]
    v_lr_public = eval_g_field_on_points(
        inspect_hartree_multipole(model_session, "g_lr"),
        inspect_hartree_multipole(model_session, "vg_lr"),
        points, prefactor=1.0, take_real=True, chunk_size=256,
    ) + eval_g_field_on_points(
        inspect_hartree_multipole(model_session, "g_base"),
        inspect_hartree_multipole(model_session, "vg_base"),
        points, prefactor=1.0, take_real=True, chunk_size=256,
    )
    np.testing.assert_allclose(out["v_lr"], v_lr_public, atol=1e-12, rtol=0.0)
    subset = points[:25]
    centers = inspect_hartree_multipole(model_session, "sr_centers")
    per_atom = centers.shape[0] // int(descriptor["natom"])
    table_idx = (np.arange(centers.shape[0]) // per_atom).astype(np.int64)
    v_multipole = python_sr_reference(
        subset, centers, table_idx, inspect_hartree_multipole(model_session, "vsr_r_v"),
        inspect_hartree_multipole(model_session, "vsr_coeffs"), int(descriptor["l_max"]),
        float(descriptor["r_cut"]), 0.0,
    )
    np.testing.assert_allclose(out["v_sr_multipole"][: subset.shape[0]], v_multipole, atol=1e-12, rtol=0.0)
    free_centers = inspect_hartree_multipole(model_session, "free_sr_centers")
    v_free = python_sr_reference(
        subset, free_centers, np.zeros(free_centers.shape[0], dtype=np.int64),
        inspect_hartree_multipole(model_session, "free_vsr_r_v"),
        inspect_hartree_multipole(model_session, "free_vsr_coeffs"), 0,
        float(descriptor["r_cut_base"]), 0.0,
    )
    np.testing.assert_allclose(out["v_sr_free"][: subset.shape[0]], v_free, atol=1e-12, rtol=0.0)


def test_inspect_push_cycle_and_protection(model_session):
    original = inspect_hartree_multipole(model_session, "vsr_coeffs")
    edited = original.copy()
    edited[0, 0, 0, 0] += 1.0
    assert np.array_equal(inspect_hartree_multipole(model_session, "vsr_coeffs"), original)
    points = POSITIONS[0][None, :] + np.array([[0.5, 0.3, -0.2], [1.5, -2.0, 1.0], [3.0, 0.5, 0.5]])
    before = model_session.eval_hartree_multipole_on_points(points)["v_sr_multipole"]
    assert float(np.max(np.abs(before))) > 1e-6
    descriptor = push_hartree_multipole(model_session, "vsr_coeffs", 1.5 * original)
    assert descriptor["generation"] == 1
    assert descriptor["externally_modified"] is True
    after = model_session.eval_hartree_multipole_on_points(points)["v_sr_multipole"]
    np.testing.assert_allclose(after, 1.5 * before, atol=1e-12, rtol=0.0)
    with pytest.raises(ValueError):
        push_hartree_multipole(model_session, "vsr_coeffs", original[:-1])
    with pytest.raises(ValueError):
        inspect_hartree_multipole(model_session, "no_such_field")
    with pytest.raises(RuntimeError):
        model_session.init_hartree_multipole(**init_kwargs())
    restored = model_session.init_hartree_multipole(**init_kwargs(force=True))
    assert restored["externally_modified"] is False
    restored_sr = model_session.eval_hartree_multipole_on_points(points)["v_sr_multipole"]
    np.testing.assert_allclose(restored_sr, before, atol=1e-12, rtol=0.0)


def test_beta_invariance():
    points = model_points()
    low, high = Session(), Session()
    low.init_hartree_multipole(**init_kwargs(beta=0.45))
    high.init_hartree_multipole(**init_kwargs(beta=0.65))
    out_low = low.eval_hartree_multipole_on_points(points)
    out_high = high.eval_hartree_multipole_on_points(points)
    assert float(np.max(np.abs(out_low["v_total"] - out_high["v_total"]))) < BETA_TOTAL_MAX

    def base_field(result: dict) -> np.ndarray:
        return result["v_sr_free"] + result["v_lr_free"] + result["descriptor"]["c_bg_base"]

    assert float(np.max(np.abs(base_field(out_low) - base_field(out_high)))) < BETA_BASE_MAX


def test_residency_build_count_fingerprint(tmp_path):
    from .conftest import gaussian_basis

    basis = gaussian_basis(tmp_path / "h1_block_basis.npz", [0], rcut=4.0)
    mesh = free_mesh()
    base = {
        "positions": POSITIONS, "lattice": LATTICE, "free_mesh_r": mesh,
        "free_rhoatom": gaussian_rhoatom(mesh), "fragment_radii": FRAGMENT_RADII,
        "l_max": 2, "beta": BETA_T, "g_cut_lr": 3.0, "n_r": 16, "angular_order": 17,
        "L_c": 2, "L_sr": 1, "L_free_lat": 1, "g_cut_free_lr": 3.0, "L_sr_free": 2,
    }
    blocks = {
        (0, 0, (0, 0, 0)): np.array([[0.3]]),
        (1, 1, (0, 0, 0)): np.array([[0.25]]),
        (0, 1, (0, 0, 0)): np.array([[0.1]]),
    }
    session = Session()
    block_kwargs = {**base, "d_blocks": blocks, "bases": [basis], "atom_basis": np.array([0, 0])}
    assert session.init_hartree_multipole(**block_kwargs)["build_count"] == 1
    assert session.init_hartree_multipole(**block_kwargs)["build_count"] == 1
    assert hartree_multipole_build_count(session) == 1
    assert session.init_hartree_multipole(**{**block_kwargs, "beta": 0.65})["build_count"] == 2
    callable_session = Session()
    callable_kwargs = {**base, "density_fn": density_value, "source_key": "s0"}
    assert callable_session.init_hartree_multipole(**callable_kwargs)["build_count"] == 1
    assert callable_session.init_hartree_multipole(**callable_kwargs)["build_count"] == 1
    assert (
        callable_session.init_hartree_multipole(**{**callable_kwargs, "source_key": "s1"})["build_count"]
        == 2
    )


def test_clean_session_self_sufficiency_and_invalid_parameters():
    session = Session()
    with pytest.raises(RuntimeError):
        session.eval_hartree_multipole_on_points(np.zeros((3, 3)))
    cheap = init_kwargs(
        l_max=2, n_r=16, angular_order=17, g_cut_lr=3.0, g_cut_free_lr=3.0, L_sr=1, L_sr_free=2,
        L_free_lat=1,
    )
    descriptor = session.init_hartree_multipole(**cheap)
    assert descriptor["build_count"] == 1
    probe = POSITIONS[0][None, :] + np.array([[1.0, 0.0, 0.0]])
    out = session.eval_hartree_multipole_on_points(probe)
    assert out["v_total"].shape == (1,)
    assert np.all(np.isfinite(out["v_total"]))
    bad_positions = POSITIONS.copy()
    bad_positions[0, 0] = np.nan
    invalid = [
        {"fragment_radii": (4.6, 4.2)},
        {"fragment_radii": (-1.0, 2.0)},
        {"l_max": -1},
        {"beta": 0.0},
        {"g_cut_lr": 0.0},
        {"density_fn": None},
        {"d_blocks": {(0, 0, (0, 0, 0)): np.array([[0.3]])}},
        {"positions": bad_positions},
        {"min_denom_tol": 1.0e3},
        {"min_denom_tol": 0.0},
    ]
    fresh = Session()
    for override in invalid:
        with pytest.raises(ValueError):
            fresh.init_hartree_multipole(**{**cheap, **override})
